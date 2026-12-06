// Gated DeltaNet (30 recurrent layers) native HIP kernels for Qwen4-35B-A3B (qwen4exp).
//
// Semantics verified line-by-line against vendor/llama.cpp commit 054a1babf3f5 (MIT License):
//   - src/models/qwen4exp.cpp:668-711, 1083-1213 (modulo head-sharing h_qk = h % 16, sigmoid(z) gate)
//   - src/models/delta-net-base.cpp
//   - src/models/models.h:14-18 (build_gdn_l2_norm: x / sqrt(sum(x^2) + eps))
//   - ggml/src/ggml-cpu/ops.cpp:9859-9910, 11105-11202 (state layout M[j][i] = S[i][j])
//   - ggml/src/ggml-cuda/gated_delta_net.cu:1-179 & gated-delta-net-mma.cu:1-510
//   - ggml/src/ggml-cuda/unary.cu:93-95 (softplus threshold 20.0f)
//
// Phase 4A optimizations for RX 7900 XTX (gfx1100, wave32) and RDNA4 (gfx1201, wave32):
//   - Decode (T=1): 2-kernel fused path (zero-LDS float4 conv1d+SiLU+L2norm prep ->
//     single-pass R+W S[32,128,128] recurrence fused with sigmoid(z) gated RMSNorm +
//     optional BlockQ8_1 output quant for ssm_out).
//   - Prefill (T>=32): 2D-parallel float4 conv1d+SiLU+L2norm prep + Chunked (C=32, V=32)
//     Parallel WY WMMA Gated DeltaNet with 2-term FP16 (hi+lo) precision (<1e-5 vs FP32 seq),
//     XOR-swizzled 56.25 KiB LDS, zero VGPR/SGPR spills, and zero compiler warnings.

#include "qwen4_35b_kernels.hpp"
#include "g4/gpu_arch.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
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
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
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

__device__ __forceinline__ float4 dev_load_f4(const void* p) {
    float4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void dev_store_f4(void* p, float4 v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

__device__ __forceinline__ void dev_store_u2(void* p, uint2 v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

__device__ __forceinline__ uint2 dev_pack_f4_to_u2(float4 v) {
    const __half2 h01 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h23 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out;
    __builtin_memcpy(&out.x, &h01, sizeof(uint32_t));
    __builtin_memcpy(&out.y, &h23, sizeof(uint32_t));
    return out;
}

__device__ __forceinline__ uint16_t dev_f32_to_fp16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16_rne(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(uint32_t));
    const uint32_t rounded = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    const uint32_t qnan    = (u >> 16) | 0x0040u;
    return static_cast<uint16_t>(((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rounded);
}

__device__ __forceinline__ float4 dev_unpack_bf16x4(uint2 v) {
    return make_float4(
        dev_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)),
        dev_bf16_to_f32(static_cast<uint16_t>(v.x >> 16)),
        dev_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)),
        dev_bf16_to_f32(static_cast<uint16_t>(v.y >> 16)));
}

__device__ __forceinline__ uint2 dev_pack_f4_to_bf16x4(float4 f) {
    const uint32_t lo = static_cast<uint32_t>(dev_f32_to_bf16_rne(f.x)) |
                       (static_cast<uint32_t>(dev_f32_to_bf16_rne(f.y)) << 16);
    const uint32_t hi = static_cast<uint32_t>(dev_f32_to_bf16_rne(f.z)) |
                       (static_cast<uint32_t>(dev_f32_to_bf16_rne(f.w)) << 16);
    return make_uint2(lo, hi);
}

template <bool StateBf16>
struct GdnStateStorage {
    using Elem = float;
};
template <>
struct GdnStateStorage<true> {
    using Elem = uint16_t;
};

template <bool StateBf16>
__device__ __forceinline__ float4 dev_load_state4(const typename GdnStateStorage<StateBf16>::Elem* __restrict__ row,
                                                  int vec_idx) {
    if constexpr (StateBf16) {
        return dev_unpack_bf16x4(reinterpret_cast<const uint2*>(row)[vec_idx]);
    } else {
        return reinterpret_cast<const float4*>(row)[vec_idx];
    }
}

template <bool StateBf16>
__device__ __forceinline__ void dev_store_state4(typename GdnStateStorage<StateBf16>::Elem* __restrict__ row,
                                                 int vec_idx,
                                                 float4 v) {
    if constexpr (StateBf16) {
        reinterpret_cast<uint2*>(row)[vec_idx] = dev_pack_f4_to_bf16x4(v);
    } else {
        reinterpret_cast<float4*>(row)[vec_idx] = v;
    }
}

template <bool StateBf16>
__device__ __forceinline__ float dev_load_state1(const typename GdnStateStorage<StateBf16>::Elem* __restrict__ ptr,
                                                 size_t idx) {
    if constexpr (StateBf16) {
        return dev_bf16_to_f32(ptr[idx]);
    } else {
        return ptr[idx];
    }
}

template <bool StateBf16>
__device__ __forceinline__ void dev_store_state1(typename GdnStateStorage<StateBf16>::Elem* __restrict__ ptr,
                                                 size_t idx,
                                                 float v) {
    if constexpr (StateBf16) {
        ptr[idx] = dev_f32_to_bf16_rne(v);
    } else {
        ptr[idx] = v;
    }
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

template <int Width>
__device__ __forceinline__ int32_t subwarp_reduce_sum_i32(int32_t v) {
    if constexpr (Width >= 32) v += __shfl_xor(v, 16, 32);
    if constexpr (Width >= 16) v += __shfl_xor(v, 8, 32);
    if constexpr (Width >= 8)  v += __shfl_xor(v, 4, 32);
    if constexpr (Width >= 4)  v += __shfl_xor(v, 2, 32);
    if constexpr (Width >= 2)  v += __shfl_xor(v, 1, 32);
    return v;
}

template <int Width>
__device__ __forceinline__ float subwarp_reduce_max(float v) {
    if constexpr (Width >= 32) v = fmaxf(v, __shfl_xor(v, 16, 32));
    if constexpr (Width >= 16) v = fmaxf(v, __shfl_xor(v, 8, 32));
    if constexpr (Width >= 8)  v = fmaxf(v, __shfl_xor(v, 4, 32));
    if constexpr (Width >= 4)  v = fmaxf(v, __shfl_xor(v, 2, 32));
    if constexpr (Width >= 2)  v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ void quant_wave32_to_q8_1(float v, int lane, g4::quant::BlockQ8_1* dst) {
    const float amax = subwarp_reduce_max<32>(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t qi = __float2int_rn(v * id);
    const int32_t qs_sum = subwarp_reduce_sum_i32<32>(qi);
    dst->qs[lane] = static_cast<int8_t>(qi);
    if (lane == 0) {
        dst->d = dev_f32_to_fp16_bits(d);
        dst->s = dev_f32_to_fp16_bits(d * static_cast<float>(qs_sum));
    }
}

// ============================================================================
// Kernel 1a: Zero-LDS Float4 Decode Prep (T == 1)
// Grid: (64 heads, n_seqs), Block: 32 (1 wave32 per 128-dim head; 4 elems/lane as float4).
// Zero LDS, zero __syncthreads(), 100% 128-bit coalesced R/W.
// Also zeroes optional head_sq/head_done for Kernel 2b fused decode epilogue!
// ============================================================================
template <bool UseSessIds = false>
__global__ __launch_bounds__(32)
void gdn_conv1d_silu_l2norm_prep_decode_kernel(const float* __restrict__ qkv_mixed,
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
                                               float* __restrict__ head_sq_zero,
                                               uint32_t* __restrict__ head_done_zero,
                                               float eps,
                                               size_t conv_session_stride_floats = 3u * kGdnConvChannels,
                                               const uint32_t* __restrict__ d_sess_ids = nullptr) {
    const int head_blk = static_cast<int>(blockIdx.x); // 0..63
    const int seq      = static_cast<int>(blockIdx.y);
    const int lane     = static_cast<int>(threadIdx.x); // 0..31
    const int ch       = head_blk * kGdnHeadDim + lane * 4;
    const size_t sid   = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);

    const float4* cw4 = reinterpret_cast<const float4*>(ssm_conv1d) + ch;
    const float4 w0 = cw4[0];
    const float4 w1 = cw4[1];
    const float4 w2 = cw4[2];
    const float4 w3 = cw4[3];

    float* state_seq = conv_state + sid * conv_session_stride_floats;
    const float4 h0 = dev_load_f4(state_seq + 0u * kGdnConvChannels + ch);
    const float4 h1 = dev_load_f4(state_seq + 1u * kGdnConvChannels + ch);
    const float4 h2 = dev_load_f4(state_seq + 2u * kGdnConvChannels + ch);
    const float4 xc = dev_load_f4(qkv_mixed + static_cast<size_t>(seq) * static_cast<size_t>(qkv_row_stride) + ch);

    float4 val;
    val.x = dev_silu(w0.x * h0.x + w0.y * h1.x + w0.z * h2.x + w0.w * xc.x);
    val.y = dev_silu(w1.x * h0.y + w1.y * h1.y + w1.z * h2.y + w1.w * xc.y);
    val.z = dev_silu(w2.x * h0.z + w2.y * h1.z + w2.z * h2.z + w2.w * xc.z);
    val.w = dev_silu(w3.x * h0.w + w3.y * h1.w + w3.z * h2.w + w3.w * xc.w);

    dev_store_f4(state_seq + 0u * kGdnConvChannels + ch, h1);
    dev_store_f4(state_seq + 1u * kGdnConvChannels + ch, h2);
    dev_store_f4(state_seq + 2u * kGdnConvChannels + ch, xc);

    if (head_blk < 32) {
        const float sq = subwarp_reduce_sum<32>(dot4(val, val));
        const float inv = rsqrtf(sq + eps);
        val.x *= inv;
        val.y *= inv;
        val.z *= inv;
        val.w *= inv;
        if (head_blk < kGdnNumKHeads) {
            dev_store_f4(q_out + (static_cast<size_t>(seq) * kGdnNumKHeads + head_blk) * kGdnHeadDim + lane * 4, val);
        } else {
            const int kh = head_blk - kGdnNumKHeads;
            dev_store_f4(k_out + (static_cast<size_t>(seq) * kGdnNumKHeads + kh) * kGdnHeadDim + lane * 4, val);
        }
        if (head_blk == 0) {
            const float* ba_row = ba_raw + static_cast<size_t>(seq) * (2u * kGdnNumVHeads);
            const size_t bg_idx = static_cast<size_t>(seq) * kGdnNumVHeads + lane;
            beta_out[bg_idx] = dev_sigmoid(ba_row[lane]);
            gate_out[bg_idx] = dev_softplus(ba_row[kGdnNumVHeads + lane] + ssm_dt_bias[lane]) * ssm_a[lane];
            (void)head_sq_zero;
            if (head_done_zero != nullptr) {
                head_done_zero[bg_idx] = 0u;
            }
        }
    } else {
        const int vh = head_blk - 32;
        dev_store_f4(v_out + (static_cast<size_t>(seq) * kGdnNumVHeads + vh) * kGdnHeadDim + lane * 4, val);
    }
}

// ============================================================================
// Kernel 1b: 2D-Parallel Float4 Prefill Prep (T > 1)
// Grid: (64 heads, (tokens + 3) / 4, n_seqs), Block: (32 lanes, 4 tokens/CTA).
// Reads conv_state READ-ONLY for t < 3 -> 100% embarrassingly parallel across all T!
// ============================================================================
template <bool UseSessIds = false>
__global__ __launch_bounds__(128)
void gdn_conv1d_silu_l2norm_prep_prefill_kernel(const float* __restrict__ qkv_mixed,
                                                int qkv_row_stride,
                                                const float* __restrict__ ba_raw,
                                                const float* __restrict__ ssm_conv1d,
                                                const float* __restrict__ ssm_a,
                                                const float* __restrict__ ssm_dt_bias,
                                                const float* __restrict__ conv_state,
                                                float* __restrict__ q_out,
                                                float* __restrict__ k_out,
                                                float* __restrict__ v_out,
                                                float* __restrict__ beta_out,
                                                float* __restrict__ gate_out,
                                                int tokens,
                                                float eps,
                                                float* __restrict__ qkv_stash_out = nullptr,
                                                size_t conv_session_stride_floats = 3u * kGdnConvChannels,
                                                const uint32_t* __restrict__ d_sess_ids = nullptr) {
    const int head_blk = static_cast<int>(blockIdx.x); // 0..63
    const int t        = static_cast<int>(blockIdx.y) * 4 + static_cast<int>(threadIdx.y);
    const int seq      = static_cast<int>(blockIdx.z);
    if (t >= tokens) return;

    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int ch   = head_blk * kGdnHeadDim + lane * 4;
    const size_t sid = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);

    const float4* cw4 = reinterpret_cast<const float4*>(ssm_conv1d) + ch;
    const float4 w0 = cw4[0];
    const float4 w1 = cw4[1];
    const float4 w2 = cw4[2];
    const float4 w3 = cw4[3];

    const float* state_seq = conv_state + sid * conv_session_stride_floats;
    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens);
    const size_t stride = static_cast<size_t>(qkv_row_stride);

    auto load_tap = [&](int tt) -> float4 {
        if (tt < 0) {
            return dev_load_f4(state_seq + static_cast<size_t>(3 + tt) * kGdnConvChannels + ch);
        }
        return dev_load_f4(qkv_mixed + (seq_tok_base + static_cast<size_t>(tt)) * stride + ch);
    };

    const float4 x0 = load_tap(t - 3);
    const float4 x1 = load_tap(t - 2);
    const float4 x2 = load_tap(t - 1);
    const float4 x3 = load_tap(t);

    if (qkv_stash_out != nullptr) {
        dev_store_f4(qkv_stash_out + (seq_tok_base + static_cast<size_t>(t)) * kGdnConvChannels + ch, x3);
    }

    float4 val;
    val.x = dev_silu(w0.x * x0.x + w0.y * x1.x + w0.z * x2.x + w0.w * x3.x);
    val.y = dev_silu(w1.x * x0.y + w1.y * x1.y + w1.z * x2.y + w1.w * x3.y);
    val.z = dev_silu(w2.x * x0.z + w2.y * x1.z + w2.z * x2.z + w2.w * x3.z);
    val.w = dev_silu(w3.x * x0.w + w3.y * x1.w + w3.z * x2.w + w3.w * x3.w);

    const size_t row = seq_tok_base + static_cast<size_t>(t);
    if (head_blk < 32) {
        // Exact B=1 gdn_step_fused_1launch_decode_kernel 4-wave L2-norm reduction tree (0 ULP diff):
        //   4 groups of 8 lanes (32 floats each) reduce offsets 16,8,4,2,1, then (w0+w1)+(w2+w3).
        float s0 = val.x * val.x;
        float s1 = val.y * val.y;
        float s2 = val.z * val.z;
        float s3 = val.w * val.w;
        s0 += __shfl_xor(s0, 4, 32); s1 += __shfl_xor(s1, 4, 32); s2 += __shfl_xor(s2, 4, 32); s3 += __shfl_xor(s3, 4, 32);
        s0 += __shfl_xor(s0, 2, 32); s1 += __shfl_xor(s1, 2, 32); s2 += __shfl_xor(s2, 2, 32); s3 += __shfl_xor(s3, 2, 32);
        s0 += __shfl_xor(s0, 1, 32); s1 += __shfl_xor(s1, 1, 32); s2 += __shfl_xor(s2, 1, 32); s3 += __shfl_xor(s3, 1, 32);
        float sq = (s0 + s2) + (s1 + s3);
        sq += __shfl_xor(sq, 8, 32);
        sq += __shfl_xor(sq, 16, 32);
        sq = __shfl(sq, 0, 32);
        const float inv = rsqrtf(sq + eps);
        val.x *= inv;
        val.y *= inv;
        val.z *= inv;
        val.w *= inv;
        if (head_blk < kGdnNumKHeads) {
            dev_store_f4(q_out + (row * kGdnNumKHeads + head_blk) * kGdnHeadDim + lane * 4, val);
        } else {
            const int kh = head_blk - kGdnNumKHeads;
            dev_store_f4(k_out + (row * kGdnNumKHeads + kh) * kGdnHeadDim + lane * 4, val);
        }
        if (head_blk == 0) {
            const float* ba_row = ba_raw + row * (2u * kGdnNumVHeads);
            beta_out[row * kGdnNumVHeads + lane] = dev_sigmoid(ba_row[lane]);
            gate_out[row * kGdnNumVHeads + lane] =
                dev_softplus(ba_row[kGdnNumVHeads + lane] + ssm_dt_bias[lane]) * ssm_a[lane];
        }
    } else {
        const int vh = head_blk - 32;
        dev_store_f4(v_out + (row * kGdnNumVHeads + vh) * kGdnHeadDim + lane * 4, val);
    }
}

// Kernel 1c: Tiny conv_state shift after 2D-parallel prefill prep.
// Grid: (16, n_seqs), Block: 128 (2048 float4s = 8192 channels).
__global__ __launch_bounds__(128)
void gdn_conv_state_update_prefill_kernel(const float* __restrict__ qkv_mixed,
                                          int qkv_row_stride,
                                          float* __restrict__ conv_state,
                                          int tokens) {
    const int ch4 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (ch4 >= (kGdnConvChannels >> 2)) return;
    const int ch = ch4 * 4;
    const int seq = static_cast<int>(blockIdx.y);

    float* state_seq = conv_state + static_cast<size_t>(seq) * (3u * kGdnConvChannels);
    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens);
    const size_t stride = static_cast<size_t>(qkv_row_stride);

    auto load_end = [&](int idx) -> float4 {
        if (idx < 0) {
            return dev_load_f4(state_seq + static_cast<size_t>(3 + idx) * kGdnConvChannels + ch);
        }
        return dev_load_f4(qkv_mixed + (seq_tok_base + static_cast<size_t>(idx)) * stride + ch);
    };

    const float4 s0 = load_end(tokens - 3);
    const float4 s1 = load_end(tokens - 2);
    const float4 s2 = load_end(tokens - 1);

    dev_store_f4(state_seq + 0u * kGdnConvChannels + ch, s0);
    dev_store_f4(state_seq + 1u * kGdnConvChannels + ch, s1);
    dev_store_f4(state_seq + 2u * kGdnConvChannels + ch, s2);
}

// ============================================================================
// Kernel 2a: Single-Pass Register-Resident Gated DeltaNet Recurrence (T >= 1 fallback / T < 32)
// ============================================================================
template <bool StateBf16 = false, bool WriteBackState = true, bool UseSessIds = false>
__global__ __launch_bounds__(128, 2)
void gdn_recurrence_128_kernel(const float* __restrict__ q,
                               const float* __restrict__ k,
                               const float* __restrict__ v,
                               const float* __restrict__ beta,
                               const float* __restrict__ gate,
                               typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state,
                               float* __restrict__ o_out,
                               int tokens,
                               size_t ssm_session_stride_elems =
                                   static_cast<size_t>(kGdnNumVHeads) * kGdnHeadDim * kGdnHeadDim,
                               const uint32_t* __restrict__ d_sess_ids = nullptr) {
    constexpr int kColsPerWarp  = 4;
    constexpr int kLanesPerCol  = 8;
    constexpr int kWarpsPerCta  = 4;
    constexpr int kColsPerCta   = kColsPerWarp * kWarpsPerCta; // 16
    constexpr float kAttnScale  = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    const int h_v  = static_cast<int>(blockIdx.x); // 0..31
    const int seq  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.z); // 0..7
    const int h_qk = h_v & 15;                     // exact modulo head-sharing h_v % 16

    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int warp        = static_cast<int>(threadIdx.y); // 0..3
    const int tid         = warp * 32 + lane;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int j           = tile * kColsPerCta + warp * kColsPerWarp + col_in_warp;

    const size_t sid = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);
    const size_t state_head_off =
        sid * ssm_session_stride_elems +
        static_cast<size_t>(h_v) * (kGdnHeadDim * kGdnHeadDim);
    auto* s_row = ssm_state + state_head_off + static_cast<size_t>(j) * kGdnHeadDim;

    float4 s0 = dev_load_state4<StateBf16>(s_row, lane_in_col + 0);
    float4 s1 = dev_load_state4<StateBf16>(s_row, lane_in_col + 8);
    float4 s2 = dev_load_state4<StateBf16>(s_row, lane_in_col + 16);
    float4 s3 = dev_load_state4<StateBf16>(s_row, lane_in_col + 24);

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

        float kv_part = 0.0f;
        kv_part += dot4(s0, sk4[lane_in_col + 0]);
        kv_part += dot4(s1, sk4[lane_in_col + 8]);
        kv_part += dot4(s2, sk4[lane_in_col + 16]);
        kv_part += dot4(s3, sk4[lane_in_col + 24]);
        const float kv_col = subwarp_reduce_sum<kLanesPerCol>(kv_part);
        const float delta_col = (v[v_off + j] - g_val * kv_col) * beta_val;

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

    if constexpr (WriteBackState) {
        dev_store_state4<StateBf16>(s_row, lane_in_col + 0,  s0);
        dev_store_state4<StateBf16>(s_row, lane_in_col + 8,  s1);
        dev_store_state4<StateBf16>(s_row, lane_in_col + 16, s2);
        dev_store_state4<StateBf16>(s_row, lane_in_col + 24, s3);
    }
}

// ============================================================================
// Batched 30-Layer Deferred Commit Kernels for Speculative Verify (Overlapped on aux_stream_)
// ============================================================================
// Grid: (32 V-heads, num_layers, 8 col_tiles), Block: (32 lanes, 4 warps).
// Advances S[layer, h_v, :, :] by n = d_n_accept[0] (1..8) steps using stashed (k, v, beta, gate).
// Skips q load, q dot, and o_out store (50% fewer FMAs than verify!).
template <bool StateBf16 = false>
__global__ __launch_bounds__(128, 2)
void gdn_commit_ssm_all_layers_kernel(typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state_base,
                                      size_t ssm_layer_stride_elems,
                                      const float* __restrict__ all_layers_stash,
                                      const int32_t* __restrict__ d_n_accept,
                                      int verify_tokens) {
    constexpr int kColsPerWarp = 4;
    constexpr int kLanesPerCol = 8;
    constexpr int kColsPerCta  = 16;

    const int n_accept = d_n_accept[0];
    if (n_accept <= 0) return;
    const int steps = (n_accept < verify_tokens) ? n_accept : verify_tokens;

    const int h_v   = static_cast<int>(blockIdx.x); // 0..31
    const int layer = static_cast<int>(blockIdx.y); // 0..29
    const int tile  = static_cast<int>(blockIdx.z); // 0..7
    const int h_qk  = h_v & 15;

    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int warp        = static_cast<int>(threadIdx.y); // 0..3
    const int tid         = warp * 32 + lane;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int j           = tile * kColsPerCta + warp * kColsPerWarp + col_in_warp;

    auto* s_row = ssm_state_base +
                  static_cast<size_t>(layer) * ssm_layer_stride_elems +
                  static_cast<size_t>(h_v) * (kGdnHeadDim * kGdnHeadDim) +
                  static_cast<size_t>(j) * kGdnHeadDim;

    float4 s0 = dev_load_state4<StateBf16>(s_row, lane_in_col + 0);
    float4 s1 = dev_load_state4<StateBf16>(s_row, lane_in_col + 8);
    float4 s2 = dev_load_state4<StateBf16>(s_row, lane_in_col + 16);
    float4 s3 = dev_load_state4<StateBf16>(s_row, lane_in_col + 24);

    const float* layer_stash = all_layers_stash + static_cast<size_t>(layer) * kGdnVerifyLayerStashFloats;
    const float* k_base    = layer_stash + kGdnVerifyStashQkvFloats;
    const float* v_base    = k_base + kGdnVerifyStashKFloats;
    const float* beta_base = v_base + kGdnVerifyStashVFloats;
    const float* gate_base = beta_base + kGdnVerifyStashBetaFloats;

    __shared__ alignas(16) float s_k[kGdnHeadDim];
    const float4* sk4 = reinterpret_cast<const float4*>(s_k);

    for (int t = 0; t < steps; ++t) {
        const size_t qk_off = (static_cast<size_t>(t) * kGdnNumKHeads + static_cast<size_t>(h_qk)) * kGdnHeadDim;
        const size_t v_off  = (static_cast<size_t>(t) * kGdnNumVHeads + static_cast<size_t>(h_v)) * kGdnHeadDim;
        const size_t bg_off = static_cast<size_t>(t) * kGdnNumVHeads + static_cast<size_t>(h_v);

        s_k[tid] = k_base[qk_off + tid];
        __syncthreads();

        const float beta_val = beta_base[bg_off];
        const float g_val    = expf(gate_base[bg_off]);

        const float4 k0 = sk4[lane_in_col + 0];
        const float4 k1 = sk4[lane_in_col + 8];
        const float4 k2 = sk4[lane_in_col + 16];
        const float4 k3 = sk4[lane_in_col + 24];

        float kv_part = dot4(s0, k0) + dot4(s1, k1) + dot4(s2, k2) + dot4(s3, k3);
        const float kv_col = subwarp_reduce_sum<kLanesPerCol>(kv_part);
        const float delta_col = (v_base[v_off + j] - g_val * kv_col) * beta_val;

        s0.x = g_val * s0.x + k0.x * delta_col;
        s0.y = g_val * s0.y + k0.y * delta_col;
        s0.z = g_val * s0.z + k0.z * delta_col;
        s0.w = g_val * s0.w + k0.w * delta_col;

        s1.x = g_val * s1.x + k1.x * delta_col;
        s1.y = g_val * s1.y + k1.y * delta_col;
        s1.z = g_val * s1.z + k1.z * delta_col;
        s1.w = g_val * s1.w + k1.w * delta_col;

        s2.x = g_val * s2.x + k2.x * delta_col;
        s2.y = g_val * s2.y + k2.y * delta_col;
        s2.z = g_val * s2.z + k2.z * delta_col;
        s2.w = g_val * s2.w + k2.w * delta_col;

        s3.x = g_val * s3.x + k3.x * delta_col;
        s3.y = g_val * s3.y + k3.y * delta_col;
        s3.z = g_val * s3.z + k3.z * delta_col;
        s3.w = g_val * s3.w + k3.w * delta_col;

        if (t + 1 < steps) {
            __syncthreads();
        }
    }

    dev_store_state4<StateBf16>(s_row, lane_in_col + 0,  s0);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 8,  s1);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 16, s2);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 24, s3);
}

// Grid: (16, num_layers), Block: 128 (2048 float4s = 8192 channels).
__global__ __launch_bounds__(128)
void gdn_commit_conv_all_layers_kernel(float* __restrict__ conv_state_base,
                                       size_t conv_layer_stride_floats,
                                       const float* __restrict__ all_layers_stash,
                                       const int32_t* __restrict__ d_n_accept,
                                       int verify_tokens) {
    const int n_accept = d_n_accept[0];
    if (n_accept <= 0) return;
    const int steps = (n_accept < verify_tokens) ? n_accept : verify_tokens;

    const int ch4   = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (ch4 >= (kGdnConvChannels >> 2)) return;
    const int ch    = ch4 * 4;
    const int layer = static_cast<int>(blockIdx.y);

    float* state_layer = conv_state_base + static_cast<size_t>(layer) * conv_layer_stride_floats;
    const float* qkv_stash = all_layers_stash + static_cast<size_t>(layer) * kGdnVerifyLayerStashFloats;

    auto load_end = [&](int idx) -> float4 {
        if (idx < 0) {
            return dev_load_f4(state_layer + static_cast<size_t>(3 + idx) * kGdnConvChannels + ch);
        }
        return dev_load_f4(qkv_stash + static_cast<size_t>(idx) * kGdnConvChannels + ch);
    };

    const float4 s0 = load_end(steps - 3);
    const float4 s1 = load_end(steps - 2);
    const float4 s2 = load_end(steps - 1);

    dev_store_f4(state_layer + 0u * kGdnConvChannels + ch, s0);
    dev_store_f4(state_layer + 1u * kGdnConvChannels + ch, s1);
    dev_store_f4(state_layer + 2u * kGdnConvChannels + ch, s2);
}

// Multi-session 2-launch deferred commit across (num_layers x n_seqs) with per-session d_n_accept[seq] (1..16).
// Grid: (32 V-heads, num_layers * n_seqs, 8 col_tiles), Block: (32, 4).
template <bool StateBf16 = false>
__global__ __launch_bounds__(128, 2)
void gdn_commit_ssm_all_layers_batch_sessions_kernel(
    typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state_base,
    size_t ssm_layer_stride_elems,
    size_t ssm_session_stride_elems,
    const uint32_t* __restrict__ d_sess_ids,
    const float* __restrict__ all_layers_stash,
    size_t stash_layer_stride_floats,
    int stash_stride_tokens,
    const int32_t* __restrict__ d_n_accept,
    int n_seqs,
    int verify_tokens_per_seq) {
    constexpr int kColsPerWarp = 4;
    constexpr int kLanesPerCol = 8;
    constexpr int kColsPerCta  = 16;

    const int ly_seq = static_cast<int>(blockIdx.y);
    const int layer  = ly_seq / n_seqs;
    const int seq    = ly_seq - layer * n_seqs;

    const int n_accept = d_n_accept[seq];
    if (n_accept <= 0) return;
    const int steps = (n_accept < verify_tokens_per_seq) ? n_accept : verify_tokens_per_seq;

    const uint32_t sid = d_sess_ids[seq];
    const int h_v   = static_cast<int>(blockIdx.x); // 0..31
    const int tile  = static_cast<int>(blockIdx.z); // 0..7
    const int h_qk  = h_v & 15;

    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int warp        = static_cast<int>(threadIdx.y); // 0..3
    const int tid         = warp * 32 + lane;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int j           = tile * kColsPerCta + warp * kColsPerWarp + col_in_warp;

    auto* s_row = ssm_state_base +
                  static_cast<size_t>(sid) * ssm_session_stride_elems +
                  static_cast<size_t>(layer) * ssm_layer_stride_elems +
                  static_cast<size_t>(h_v) * (kGdnHeadDim * kGdnHeadDim) +
                  static_cast<size_t>(j) * kGdnHeadDim;

    float4 s0 = dev_load_state4<StateBf16>(s_row, lane_in_col + 0);
    float4 s1 = dev_load_state4<StateBf16>(s_row, lane_in_col + 8);
    float4 s2 = dev_load_state4<StateBf16>(s_row, lane_in_col + 16);
    float4 s3 = dev_load_state4<StateBf16>(s_row, lane_in_col + 24);

    const size_t st = static_cast<size_t>(stash_stride_tokens);
    const float* layer_stash = all_layers_stash + static_cast<size_t>(layer) * stash_layer_stride_floats;
    const float* k_base    = layer_stash + st * kGdnConvChannels;
    const float* v_base    = k_base + st * (kGdnNumKHeads * kGdnHeadDim);
    const float* beta_base = v_base + st * (kGdnNumVHeads * kGdnHeadDim);
    const float* gate_base = beta_base + st * kGdnNumVHeads;

    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(verify_tokens_per_seq);

    __shared__ alignas(16) float s_k[kGdnHeadDim];
    const float4* sk4 = reinterpret_cast<const float4*>(s_k);

    for (int t = 0; t < steps; ++t) {
        const size_t row    = seq_tok_base + static_cast<size_t>(t);
        const size_t qk_off = (row * kGdnNumKHeads + static_cast<size_t>(h_qk)) * kGdnHeadDim;
        const size_t v_off  = (row * kGdnNumVHeads + static_cast<size_t>(h_v)) * kGdnHeadDim;
        const size_t bg_off = row * kGdnNumVHeads + static_cast<size_t>(h_v);

        s_k[tid] = k_base[qk_off + tid];
        __syncthreads();

        const float beta_val = beta_base[bg_off];
        const float g_val    = expf(gate_base[bg_off]);

        const float4 k0 = sk4[lane_in_col + 0];
        const float4 k1 = sk4[lane_in_col + 8];
        const float4 k2 = sk4[lane_in_col + 16];
        const float4 k3 = sk4[lane_in_col + 24];

        const float kv_part = dot4(s0, k0) + dot4(s1, k1) + dot4(s2, k2) + dot4(s3, k3);
        const float kv_col = subwarp_reduce_sum<kLanesPerCol>(kv_part);
        const float delta_col = (v_base[v_off + j] - g_val * kv_col) * beta_val;

        s0.x = g_val * s0.x + k0.x * delta_col;
        s0.y = g_val * s0.y + k0.y * delta_col;
        s0.z = g_val * s0.z + k0.z * delta_col;
        s0.w = g_val * s0.w + k0.w * delta_col;

        s1.x = g_val * s1.x + k1.x * delta_col;
        s1.y = g_val * s1.y + k1.y * delta_col;
        s1.z = g_val * s1.z + k1.z * delta_col;
        s1.w = g_val * s1.w + k1.w * delta_col;

        s2.x = g_val * s2.x + k2.x * delta_col;
        s2.y = g_val * s2.y + k2.y * delta_col;
        s2.z = g_val * s2.z + k2.z * delta_col;
        s2.w = g_val * s2.w + k2.w * delta_col;

        s3.x = g_val * s3.x + k3.x * delta_col;
        s3.y = g_val * s3.y + k3.y * delta_col;
        s3.z = g_val * s3.z + k3.z * delta_col;
        s3.w = g_val * s3.w + k3.w * delta_col;

        if (t + 1 < steps) {
            __syncthreads();
        }
    }

    dev_store_state4<StateBf16>(s_row, lane_in_col + 0,  s0);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 8,  s1);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 16, s2);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 24, s3);
}

// Grid: (16, num_layers * n_seqs), Block: 128.
__global__ __launch_bounds__(128)
void gdn_commit_conv_all_layers_batch_sessions_kernel(float* __restrict__ conv_state_base,
                                                      size_t conv_layer_stride_floats,
                                                      size_t conv_session_stride_floats,
                                                      const uint32_t* __restrict__ d_sess_ids,
                                                      const float* __restrict__ all_layers_stash,
                                                      size_t stash_layer_stride_floats,
                                                      const int32_t* __restrict__ d_n_accept,
                                                      int n_seqs,
                                                      int verify_tokens_per_seq) {
    const int ch4 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (ch4 >= (kGdnConvChannels >> 2)) return;
    const int ch = ch4 * 4;

    const int ly_seq = static_cast<int>(blockIdx.y);
    const int layer  = ly_seq / n_seqs;
    const int seq    = ly_seq - layer * n_seqs;

    const int n_accept = d_n_accept[seq];
    if (n_accept <= 0) return;
    const int steps = (n_accept < verify_tokens_per_seq) ? n_accept : verify_tokens_per_seq;

    const uint32_t sid = d_sess_ids[seq];
    float* state_layer = conv_state_base +
                         static_cast<size_t>(sid) * conv_session_stride_floats +
                         static_cast<size_t>(layer) * conv_layer_stride_floats;
    const float* qkv_stash = all_layers_stash +
                             static_cast<size_t>(layer) * stash_layer_stride_floats +
                             static_cast<size_t>(seq) * static_cast<size_t>(verify_tokens_per_seq) * kGdnConvChannels;

    auto load_end = [&](int idx) -> float4 {
        if (idx < 0) {
            return dev_load_f4(state_layer + static_cast<size_t>(3 + idx) * kGdnConvChannels + ch);
        }
        return dev_load_f4(qkv_stash + static_cast<size_t>(idx) * kGdnConvChannels + ch);
    };

    const float4 s0 = load_end(steps - 3);
    const float4 s1 = load_end(steps - 2);
    const float4 s2 = load_end(steps - 1);

    dev_store_f4(state_layer + 0u * kGdnConvChannels + ch, s0);
    dev_store_f4(state_layer + 1u * kGdnConvChannels + ch, s1);
    dev_store_f4(state_layer + 2u * kGdnConvChannels + ch, s2);
}

// ============================================================================
// Tree Verify & Winning-Path Deferred Commit Kernels (DFlash 2 Mini-Tree)
// ============================================================================

// Read-only 2D-parallel float4 conv1d (k=4) + SiLU + exact 4-wave L2-norm prep over a
// topologically sorted tree (parent[0] = -1, -1 <= parent[i] < i).
// Walks d_parent for taps (t-1, t-2, t-3), falling back to conv_state above root.
// Grid: (64 heads, (tokens_per_seq + 3) / 4, n_seqs), Block: (32 lanes, 4 tokens/CTA).
template <bool UseSessIds>
__global__ __launch_bounds__(128)
void gdn_conv1d_silu_l2norm_prep_tree_kernel(const float* __restrict__ qkv_mixed,
                                             int qkv_row_stride,
                                             const float* __restrict__ ba_raw,
                                             const float* __restrict__ ssm_conv1d,
                                             const float* __restrict__ ssm_a,
                                             const float* __restrict__ ssm_dt_bias,
                                             const float* __restrict__ conv_state,
                                             size_t conv_session_stride_floats,
                                             const uint32_t* __restrict__ d_sess_ids,
                                             const int32_t* __restrict__ d_parent,
                                             int tree_stride,
                                             float* __restrict__ q_out,
                                             float* __restrict__ k_out,
                                             float* __restrict__ v_out,
                                             float* __restrict__ beta_out,
                                             float* __restrict__ gate_out,
                                             float* __restrict__ qkv_stash_out,
                                             int tokens_per_seq,
                                             float eps) {
    const int head_blk = static_cast<int>(blockIdx.x); // 0..63
    const int t        = static_cast<int>(blockIdx.y) * 4 + static_cast<int>(threadIdx.y);
    const int seq      = static_cast<int>(blockIdx.z);
    if (t >= tokens_per_seq) return;

    const int lane   = static_cast<int>(threadIdx.x); // 0..31
    const int ch     = head_blk * kGdnHeadDim + lane * 4;
    const size_t sid = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);

    const float4* cw4 = reinterpret_cast<const float4*>(ssm_conv1d) + ch;
    const float4 w0 = cw4[0];
    const float4 w1 = cw4[1];
    const float4 w2 = cw4[2];
    const float4 w3 = cw4[3];

    const float* state_seq    = conv_state + sid * conv_session_stride_floats;
    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens_per_seq);
    const size_t stride       = static_cast<size_t>(qkv_row_stride);
    const int32_t* parent_seq = d_parent + static_cast<size_t>(seq) * static_cast<size_t>(tree_stride);

    auto step_back = [&](int cur) -> int {
        return (cur >= 0) ? parent_seq[cur] : (cur - 1);
    };
    const int n2 = step_back(t);  // tap t-1 (node idx >= 0, or -1 -> slot 2)
    const int n1 = step_back(n2); // tap t-2 (node idx >= 0, or -1..-2 -> slot 2..1)
    const int n0 = step_back(n1); // tap t-3 (node idx >= 0, or -1..-3 -> slot 2..0)

    auto load_tap = [&](int src) -> float4 {
        if (src < 0) {
            return dev_load_f4(state_seq + static_cast<size_t>(3 + src) * kGdnConvChannels + ch);
        }
        return dev_load_f4(qkv_mixed + (seq_tok_base + static_cast<size_t>(src)) * stride + ch);
    };

    const float4 x0 = load_tap(n0);
    const float4 x1 = load_tap(n1);
    const float4 x2 = load_tap(n2);
    const float4 x3 = load_tap(t);

    const size_t row = seq_tok_base + static_cast<size_t>(t);
    dev_store_f4(qkv_stash_out + row * kGdnConvChannels + ch, x3);

    float4 val;
    val.x = dev_silu(w0.x * x0.x + w0.y * x1.x + w0.z * x2.x + w0.w * x3.x);
    val.y = dev_silu(w1.x * x0.y + w1.y * x1.y + w1.z * x2.y + w1.w * x3.y);
    val.z = dev_silu(w2.x * x0.z + w2.y * x1.z + w2.z * x2.z + w2.w * x3.z);
    val.w = dev_silu(w3.x * x0.w + w3.y * x1.w + w3.z * x2.w + w3.w * x3.w);

    if (head_blk < 32) {
        // Exact B=1 gdn_step_fused_1launch_decode_kernel 4-wave L2-norm reduction tree (0 ULP diff).
        float s0 = val.x * val.x;
        float s1 = val.y * val.y;
        float s2 = val.z * val.z;
        float s3 = val.w * val.w;
        s0 += __shfl_xor(s0, 4, 32); s1 += __shfl_xor(s1, 4, 32); s2 += __shfl_xor(s2, 4, 32); s3 += __shfl_xor(s3, 4, 32);
        s0 += __shfl_xor(s0, 2, 32); s1 += __shfl_xor(s1, 2, 32); s2 += __shfl_xor(s2, 2, 32); s3 += __shfl_xor(s3, 2, 32);
        s0 += __shfl_xor(s0, 1, 32); s1 += __shfl_xor(s1, 1, 32); s2 += __shfl_xor(s2, 1, 32); s3 += __shfl_xor(s3, 1, 32);
        float sq = (s0 + s2) + (s1 + s3);
        sq += __shfl_xor(sq, 8, 32);
        sq += __shfl_xor(sq, 16, 32);
        sq = __shfl(sq, 0, 32);
        const float inv = rsqrtf(sq + eps);
        val.x *= inv;
        val.y *= inv;
        val.z *= inv;
        val.w *= inv;
        if (head_blk < kGdnNumKHeads) {
            dev_store_f4(q_out + (row * kGdnNumKHeads + head_blk) * kGdnHeadDim + lane * 4, val);
        } else {
            const int kh = head_blk - kGdnNumKHeads;
            dev_store_f4(k_out + (row * kGdnNumKHeads + kh) * kGdnHeadDim + lane * 4, val);
        }
        if (head_blk == 0) {
            const float* ba_row = ba_raw + row * (2u * kGdnNumVHeads);
            beta_out[row * kGdnNumVHeads + lane] = dev_sigmoid(ba_row[lane]);
            gate_out[row * kGdnNumVHeads + lane] =
                dev_softplus(ba_row[kGdnNumVHeads + lane] + ssm_dt_bias[lane]) * ssm_a[lane];
        }
    } else {
        const int vh = head_blk - 32;
        dev_store_f4(v_out + (row * kGdnNumVHeads + vh) * kGdnHeadDim + lane * 4, val);
    }
}

// Read-only register-resident tree GDN recurrence using single-layer shared FP32 branch scratch
// [n_seqs, max_branch_slots, 32, 128, 128]. Straight chains perform zero branch scratch R/W.
// Grid: (32 V-heads, n_seqs, 8 col_tiles), Block: (32 lanes, 4 warps).
template <bool StateBf16, bool UseSessIds>
__global__ __launch_bounds__(128, 2)
void gdn_recurrence_128_tree_kernel(const float* __restrict__ q,
                                    const float* __restrict__ k,
                                    const float* __restrict__ v,
                                    const float* __restrict__ beta,
                                    const float* __restrict__ gate,
                                    const typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state,
                                    size_t ssm_session_stride_elems,
                                    const uint32_t* __restrict__ d_sess_ids,
                                    const int32_t* __restrict__ d_parent,
                                    const int32_t* __restrict__ d_save_slot,
                                    const int32_t* __restrict__ d_load_slot,
                                    int tree_stride,
                                    float* __restrict__ d_branch_scratch,
                                    int max_branch_slots,
                                    float* __restrict__ o_out,
                                    int tokens_per_seq) {
    constexpr int kColsPerWarp          = 4;
    constexpr int kLanesPerCol          = 8;
    constexpr int kWarpsPerCta          = 4;
    constexpr int kColsPerCta           = kColsPerWarp * kWarpsPerCta; // 16
    constexpr float kAttnScale          = 0.08838834764831845f;        // 1.0f / sqrtf(128.0f)
    constexpr size_t kStatePerSlotElems = static_cast<size_t>(kGdnNumVHeads) * kGdnHeadDim * kGdnHeadDim;

    const int h_v  = static_cast<int>(blockIdx.x); // 0..31
    const int seq  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.z); // 0..7
    const int h_qk = h_v & 15;                     // exact modulo head-sharing h_v % 16

    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int warp        = static_cast<int>(threadIdx.y); // 0..3
    const int tid         = warp * 32 + lane;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int j           = tile * kColsPerCta + warp * kColsPerWarp + col_in_warp;

    __shared__ alignas(16) float s_k[kGdnHeadDim];
    __shared__ alignas(16) float s_q[kGdnHeadDim];
    __shared__ int32_t s_parent[kTreeVerifyMaxNodes];
    __shared__ int32_t s_save[kTreeVerifyMaxNodes];
    __shared__ int32_t s_load[kTreeVerifyMaxNodes];
    __shared__ int32_t s_last[kTreeVerifyMaxNodes];
    __shared__ int32_t s_node_slot[kTreeVerifyMaxNodes];

    const size_t tree_base = static_cast<size_t>(seq) * static_cast<size_t>(tree_stride);
    const bool have_slots  = (d_save_slot != nullptr) && (d_load_slot != nullptr);
    if (tid < tokens_per_seq) {
        s_parent[tid] = d_parent[tree_base + static_cast<size_t>(tid)];
        if (have_slots) {
            s_save[tid] = d_save_slot[tree_base + static_cast<size_t>(tid)];
            s_load[tid] = (tid == 0) ? -1 : d_load_slot[tree_base + static_cast<size_t>(tid)];
            if (tid == 0) s_parent[0] = 0; // root state is preloaded above; suppresses loop peeling
        }
    }

    const size_t sid = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);
    const size_t head_row_off =
        static_cast<size_t>(h_v) * (kGdnHeadDim * kGdnHeadDim) + static_cast<size_t>(j) * kGdnHeadDim;
    const auto* s_row = ssm_state + sid * ssm_session_stride_elems + head_row_off;

    float4 s0 = dev_load_state4<StateBf16>(s_row, lane_in_col + 0);
    float4 s1 = dev_load_state4<StateBf16>(s_row, lane_in_col + 8);
    float4 s2 = dev_load_state4<StateBf16>(s_row, lane_in_col + 16);
    float4 s3 = dev_load_state4<StateBf16>(s_row, lane_in_col + 24);

    __syncthreads();
    if (!have_slots) {
        if (tid == 0) {
            for (int i = 0; i < tokens_per_seq; ++i) {
                s_last[i]      = -1;
                s_node_slot[i] = -1;
            }
            for (int i = 0; i < tokens_per_seq; ++i) {
                const int p = s_parent[i];
                if (p >= 0 && p < i) {
                    s_last[p] = i;
                }
            }
            uint32_t free_mask = ~0u;
            for (int i = 0; i < tokens_per_seq; ++i) {
                int lslot = -1;
                const int p = s_parent[i];
                if (p >= 0 && p < i) {
                    const int ps = s_node_slot[p];
                    if (p != i - 1) {
                        lslot = ps;
                    }
                    if (i == s_last[p] && ps >= 0) {
                        free_mask |= (1u << static_cast<uint32_t>(ps));
                    }
                }
                s_load[i] = lslot;
                int sslot = -1;
                if (s_last[i] > i + 1 && free_mask != 0u) {
                    sslot = __ffs(static_cast<int>(free_mask)) - 1;
                    free_mask &= ~(1u << static_cast<uint32_t>(sslot));
                    s_node_slot[i] = sslot;
                }
                s_save[i] = sslot;
            }
            s_parent[0] = 0;
            s_load[0]   = -1;
        }
        __syncthreads();
    }

    const float4* sk4 = reinterpret_cast<const float4*>(s_k);
    const float4* sq4 = reinterpret_cast<const float4*>(s_q);
    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens_per_seq);
    const size_t seq_slot_base = static_cast<size_t>(seq) * static_cast<size_t>(max_branch_slots);

    #pragma clang loop unroll(disable)
    for (int t = 0; t < tokens_per_seq; ++t) {
        const int lslot = s_load[t];
        if (lslot >= 0 && lslot < max_branch_slots) {
            const float* b_row = d_branch_scratch +
                                 (seq_slot_base + static_cast<size_t>(lslot)) * kStatePerSlotElems +
                                 head_row_off;
            const float4* b4 = reinterpret_cast<const float4*>(b_row);
            s0 = b4[lane_in_col + 0];
            s1 = b4[lane_in_col + 8];
            s2 = b4[lane_in_col + 16];
            s3 = b4[lane_in_col + 24];
        } else if (s_parent[t] < 0) {
            s0 = dev_load_state4<StateBf16>(s_row, lane_in_col + 0);
            s1 = dev_load_state4<StateBf16>(s_row, lane_in_col + 8);
            s2 = dev_load_state4<StateBf16>(s_row, lane_in_col + 16);
            s3 = dev_load_state4<StateBf16>(s_row, lane_in_col + 24);
        }

        const size_t row    = seq_tok_base + static_cast<size_t>(t);
        const size_t qk_off = (row * kGdnNumKHeads + static_cast<size_t>(h_qk)) * kGdnHeadDim;
        const size_t v_off  = (row * kGdnNumVHeads + static_cast<size_t>(h_v)) * kGdnHeadDim;
        const size_t bg_off = row * kGdnNumVHeads + static_cast<size_t>(h_v);

        s_k[tid] = k[qk_off + tid];
        s_q[tid] = q[qk_off + tid];
        __syncthreads();

        const float beta_val = beta[bg_off];
        const float g_val    = expf(gate[bg_off]);

        const float4 k0 = sk4[lane_in_col + 0];
        const float4 k1 = sk4[lane_in_col + 8];
        const float4 k2 = sk4[lane_in_col + 16];
        const float4 k3 = sk4[lane_in_col + 24];

        const float kv_part   = dot4(s0, k0) + dot4(s1, k1) + dot4(s2, k2) + dot4(s3, k3);
        const float kv_col    = subwarp_reduce_sum<kLanesPerCol>(kv_part);
        const float delta_col = (v[v_off + j] - g_val * kv_col) * beta_val;

        float attn_part = 0.0f;
        {
            const float4 q0 = sq4[lane_in_col + 0];
            s0.x = g_val * s0.x + k0.x * delta_col;
            s0.y = g_val * s0.y + k0.y * delta_col;
            s0.z = g_val * s0.z + k0.z * delta_col;
            s0.w = g_val * s0.w + k0.w * delta_col;
            attn_part += dot4(s0, q0);

            const float4 q1 = sq4[lane_in_col + 8];
            s1.x = g_val * s1.x + k1.x * delta_col;
            s1.y = g_val * s1.y + k1.y * delta_col;
            s1.z = g_val * s1.z + k1.z * delta_col;
            s1.w = g_val * s1.w + k1.w * delta_col;
            attn_part += dot4(s1, q1);

            const float4 q2 = sq4[lane_in_col + 16];
            s2.x = g_val * s2.x + k2.x * delta_col;
            s2.y = g_val * s2.y + k2.y * delta_col;
            s2.z = g_val * s2.z + k2.z * delta_col;
            s2.w = g_val * s2.w + k2.w * delta_col;
            attn_part += dot4(s2, q2);

            const float4 q3 = sq4[lane_in_col + 24];
            s3.x = g_val * s3.x + k3.x * delta_col;
            s3.y = g_val * s3.y + k3.y * delta_col;
            s3.z = g_val * s3.z + k3.z * delta_col;
            s3.w = g_val * s3.w + k3.w * delta_col;
            attn_part += dot4(s3, q3);
        }

        const float attn_col = subwarp_reduce_sum<kLanesPerCol>(attn_part) * kAttnScale;
        if (lane_in_col == 0) {
            o_out[v_off + j] = attn_col;
        }

        const int sslot = s_save[t];
        if (sslot >= 0 && sslot < max_branch_slots) {
            float* b_row = d_branch_scratch +
                           (seq_slot_base + static_cast<size_t>(sslot)) * kStatePerSlotElems +
                           head_row_off;
            float4* b4 = reinterpret_cast<float4*>(b_row);
            b4[lane_in_col + 0]  = s0;
            b4[lane_in_col + 8]  = s1;
            b4[lane_in_col + 16] = s2;
            b4[lane_in_col + 24] = s3;
        }

        if (t + 1 < tokens_per_seq) {
            __syncthreads();
        }
    }
}

// Multi-session deferred SSM commit across (num_layers x n_seqs) along winning accepted path.
// Grid: (32 V-heads, num_layers * n_seqs, 8 col_tiles), Block: (32, 4).
template <bool StateBf16, bool UseSessIds>
__global__ __launch_bounds__(128, 2)
void gdn_commit_ssm_all_layers_tree_kernel(
    typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state_base,
    size_t ssm_layer_stride_elems,
    size_t ssm_session_stride_elems,
    const uint32_t* __restrict__ d_sess_ids,
    const float* __restrict__ all_layers_stash,
    size_t stash_layer_stride_floats,
    int stash_stride_tokens,
    const int32_t* __restrict__ d_accept_nodes,
    int accept_stride,
    const int32_t* __restrict__ d_n_accept,
    int n_seqs,
    int verify_tokens_per_seq) {
    constexpr int kColsPerWarp = 4;
    constexpr int kLanesPerCol = 8;
    constexpr int kColsPerCta  = 16;

    const int ly_seq = static_cast<int>(blockIdx.y);
    const int layer  = ly_seq / n_seqs;
    const int seq    = ly_seq - layer * n_seqs;

    int steps = d_n_accept[seq];
    if (steps <= 0) return;
    if (steps > verify_tokens_per_seq) steps = verify_tokens_per_seq;
    if (steps > accept_stride)         steps = accept_stride;

    const size_t sid = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);
    const int h_v    = static_cast<int>(blockIdx.x); // 0..31
    const int tile   = static_cast<int>(blockIdx.z); // 0..7
    const int h_qk   = h_v & 15;

    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int warp        = static_cast<int>(threadIdx.y); // 0..3
    const int tid         = warp * 32 + lane;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int j           = tile * kColsPerCta + warp * kColsPerWarp + col_in_warp;

    auto* s_row = ssm_state_base +
                  sid * ssm_session_stride_elems +
                  static_cast<size_t>(layer) * ssm_layer_stride_elems +
                  static_cast<size_t>(h_v) * (kGdnHeadDim * kGdnHeadDim) +
                  static_cast<size_t>(j) * kGdnHeadDim;

    float4 s0 = dev_load_state4<StateBf16>(s_row, lane_in_col + 0);
    float4 s1 = dev_load_state4<StateBf16>(s_row, lane_in_col + 8);
    float4 s2 = dev_load_state4<StateBf16>(s_row, lane_in_col + 16);
    float4 s3 = dev_load_state4<StateBf16>(s_row, lane_in_col + 24);

    const size_t st          = static_cast<size_t>(stash_stride_tokens);
    const float* layer_stash = all_layers_stash + static_cast<size_t>(layer) * stash_layer_stride_floats;
    const float* k_base      = layer_stash + st * kGdnConvChannels;
    const float* v_base      = k_base + st * (kGdnNumKHeads * kGdnHeadDim);
    const float* beta_base   = v_base + st * (kGdnNumVHeads * kGdnHeadDim);
    const float* gate_base   = beta_base + st * kGdnNumVHeads;

    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(verify_tokens_per_seq);
    const int32_t* accept_seq = d_accept_nodes + static_cast<size_t>(seq) * static_cast<size_t>(accept_stride);

    __shared__ alignas(16) float s_k[kGdnHeadDim];
    const float4* sk4 = reinterpret_cast<const float4*>(s_k);

    for (int t = 0; t < steps; ++t) {
        const int node      = accept_seq[t];
        const size_t row    = seq_tok_base + static_cast<size_t>(node);
        const size_t qk_off = (row * kGdnNumKHeads + static_cast<size_t>(h_qk)) * kGdnHeadDim;
        const size_t v_off  = (row * kGdnNumVHeads + static_cast<size_t>(h_v)) * kGdnHeadDim;
        const size_t bg_off = row * kGdnNumVHeads + static_cast<size_t>(h_v);

        s_k[tid] = k_base[qk_off + tid];
        __syncthreads();

        const float beta_val = beta_base[bg_off];
        const float g_val    = expf(gate_base[bg_off]);

        const float4 k0 = sk4[lane_in_col + 0];
        const float4 k1 = sk4[lane_in_col + 8];
        const float4 k2 = sk4[lane_in_col + 16];
        const float4 k3 = sk4[lane_in_col + 24];

        const float kv_part   = dot4(s0, k0) + dot4(s1, k1) + dot4(s2, k2) + dot4(s3, k3);
        const float kv_col    = subwarp_reduce_sum<kLanesPerCol>(kv_part);
        const float delta_col = (v_base[v_off + j] - g_val * kv_col) * beta_val;

        s0.x = g_val * s0.x + k0.x * delta_col;
        s0.y = g_val * s0.y + k0.y * delta_col;
        s0.z = g_val * s0.z + k0.z * delta_col;
        s0.w = g_val * s0.w + k0.w * delta_col;

        s1.x = g_val * s1.x + k1.x * delta_col;
        s1.y = g_val * s1.y + k1.y * delta_col;
        s1.z = g_val * s1.z + k1.z * delta_col;
        s1.w = g_val * s1.w + k1.w * delta_col;

        s2.x = g_val * s2.x + k2.x * delta_col;
        s2.y = g_val * s2.y + k2.y * delta_col;
        s2.z = g_val * s2.z + k2.z * delta_col;
        s2.w = g_val * s2.w + k2.w * delta_col;

        s3.x = g_val * s3.x + k3.x * delta_col;
        s3.y = g_val * s3.y + k3.y * delta_col;
        s3.z = g_val * s3.z + k3.z * delta_col;
        s3.w = g_val * s3.w + k3.w * delta_col;

        if (t + 1 < steps) {
            __syncthreads();
        }
    }

    dev_store_state4<StateBf16>(s_row, lane_in_col + 0,  s0);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 8,  s1);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 16, s2);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 24, s3);
}

// Multi-session deferred conv_state commit across (num_layers x n_seqs) along winning accepted path.
// Grid: (16, num_layers * n_seqs), Block: 128.
template <bool UseSessIds>
__global__ __launch_bounds__(128)
void gdn_commit_conv_all_layers_tree_kernel(float* __restrict__ conv_state_base,
                                            size_t conv_layer_stride_floats,
                                            size_t conv_session_stride_floats,
                                            const uint32_t* __restrict__ d_sess_ids,
                                            const float* __restrict__ all_layers_stash,
                                            size_t stash_layer_stride_floats,
                                            const int32_t* __restrict__ d_accept_nodes,
                                            int accept_stride,
                                            const int32_t* __restrict__ d_n_accept,
                                            int n_seqs,
                                            int verify_tokens_per_seq) {
    const int ch4 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (ch4 >= (kGdnConvChannels >> 2)) return;
    const int ch = ch4 * 4;

    const int ly_seq = static_cast<int>(blockIdx.y);
    const int layer  = ly_seq / n_seqs;
    const int seq    = ly_seq - layer * n_seqs;

    int steps = d_n_accept[seq];
    if (steps <= 0) return;
    if (steps > verify_tokens_per_seq) steps = verify_tokens_per_seq;
    if (steps > accept_stride)         steps = accept_stride;

    const size_t sid          = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);
    float* state_layer        = conv_state_base +
                                sid * conv_session_stride_floats +
                                static_cast<size_t>(layer) * conv_layer_stride_floats;
    const float* qkv_stash    = all_layers_stash +
                                static_cast<size_t>(layer) * stash_layer_stride_floats +
                                static_cast<size_t>(seq) * static_cast<size_t>(verify_tokens_per_seq) * kGdnConvChannels;
    const int32_t* accept_seq = d_accept_nodes + static_cast<size_t>(seq) * static_cast<size_t>(accept_stride);

    auto load_end = [&](int idx) -> float4 {
        if (idx < 0) {
            return dev_load_f4(state_layer + static_cast<size_t>(3 + idx) * kGdnConvChannels + ch);
        }
        const int node = accept_seq[idx];
        return dev_load_f4(qkv_stash + static_cast<size_t>(node) * kGdnConvChannels + ch);
    };

    const float4 s0 = load_end(steps - 3);
    const float4 s1 = load_end(steps - 2);
    const float4 s2 = load_end(steps - 1);

    dev_store_f4(state_layer + 0u * kGdnConvChannels + ch, s0);
    dev_store_f4(state_layer + 1u * kGdnConvChannels + ch, s1);
    dev_store_f4(state_layer + 2u * kGdnConvChannels + ch, s2);
}

// ============================================================================
// Kernel 2b-1L: Phase 4C Single-Launch Fused GDN Decode (T == 1)
// Fuses conv1d(k=4)+SiLU+L2-norm(q/k)+beta/gate directly into the recurrence prologue,
// eliminating 30 kernel launches/token + all global q/k/v/beta/gate R+W!
// Overlap: issues S[32,128,128] loads before conv1d prologue.
// WAR-race-free conv_state update:
//   - Last V-tile (head_done == 7) runs gated RMSNorm + optional out_q8 + shifts V conv_state
//   - Last QK-tile (qk_done == 15 across h_qk and h_qk+16) shifts Q and K conv_state
// All counters (head_sq, head_done, qk_done) self-reset to 0 for hipGraph replay!
// Grid: (32 V-heads, n_seqs, 8 col_tiles) = 256 CTAs x 128T (1,024 waves, 1 KiB LDS, 0 spills).
// ============================================================================
template <bool StateBf16 = false, bool UseSessIds = false, bool EmitF16 = false>
__global__ __launch_bounds__(128, 2)
void gdn_step_fused_1launch_decode_kernel(const float* __restrict__ qkvz,
                                          int qkv_row_stride,
                                          const float* __restrict__ ba_raw,
                                          const float* __restrict__ ssm_conv1d,
                                          const float* __restrict__ ssm_a,
                                          const float* __restrict__ ssm_dt_bias,
                                          const float* __restrict__ ssm_norm,
                                          float* __restrict__ conv_state,
                                          typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state,
                                          float* __restrict__ o_scratch,
                                          float* __restrict__ head_sq,
                                          uint32_t* __restrict__ head_done,
                                          uint32_t* __restrict__ qk_done,
                                          float* __restrict__ out,
                                          g4::quant::BlockQ8_1* __restrict__ out_q8,
                                          float eps,
                                          size_t conv_session_stride_floats = 3u * kGdnConvChannels,
                                          size_t ssm_session_stride_elems =
                                              static_cast<size_t>(kGdnNumVHeads) * kGdnHeadDim * kGdnHeadDim,
                                          const uint32_t* __restrict__ d_sess_ids = nullptr,
                                          __half* __restrict__ out_f16 = nullptr) {
    constexpr int kColsPerWarp = 4;
    constexpr int kLanesPerCol = 8;
    constexpr int kColsPerCta  = 16;
    constexpr float kAttnScale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    const int h_v  = static_cast<int>(blockIdx.x); // 0..31
    const int seq  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.z); // 0..7
    const int h_qk = h_v & 15;                     // exact modulo sharing h_v % 16

    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int warp        = static_cast<int>(threadIdx.y); // 0..3
    const int tid         = warp * 32 + lane;              // 0..127
    const int col_in_warp = lane >> 3;                     // 0..3
    const int lane_in_col = lane & 7;                      // 0..7
    const int j           = tile * kColsPerCta + warp * kColsPerWarp + col_in_warp;

    // Issue S state loads early so HBM/MALL latency overlaps with conv1d prologue!
    const size_t sid = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);
    const size_t state_head_off =
        sid * ssm_session_stride_elems +
        static_cast<size_t>(h_v) * (kGdnHeadDim * kGdnHeadDim);
    auto* s_row = ssm_state + state_head_off + static_cast<size_t>(j) * kGdnHeadDim;
    float4 s0 = dev_load_state4<StateBf16>(s_row, lane_in_col + 0);
    float4 s1 = dev_load_state4<StateBf16>(s_row, lane_in_col + 8);
    float4 s2 = dev_load_state4<StateBf16>(s_row, lane_in_col + 16);
    float4 s3 = dev_load_state4<StateBf16>(s_row, lane_in_col + 24);

    // Prologue: compute conv1d+SiLU+L2norm for q[h_qk, 0..127] and k[h_qk, 0..127] into 1 KiB LDS.
    const float* cs   = conv_state + sid * conv_session_stride_floats;
    const float* xqkv = qkvz + static_cast<size_t>(seq) * static_cast<size_t>(qkv_row_stride);
    const int q_ch = h_qk * kGdnHeadDim + tid;
    const int k_ch = (kGdnNumKHeads + h_qk) * kGdnHeadDim + tid;

    auto conv_silu_ch = [&](int ch) -> float {
        const float4 w = reinterpret_cast<const float4*>(ssm_conv1d)[ch];
        const float c0 = cs[0u * kGdnConvChannels + ch];
        const float c1 = cs[1u * kGdnConvChannels + ch];
        const float c2 = cs[2u * kGdnConvChannels + ch];
        const float xc = xqkv[ch];
        return dev_silu(w.x * c0 + w.y * c1 + w.z * c2 + w.w * xc);
    };

    const float q_raw = conv_silu_ch(q_ch);
    const float k_raw = conv_silu_ch(k_ch);
    const float q_sq_w = subwarp_reduce_sum<32>(q_raw * q_raw);
    const float k_sq_w = subwarp_reduce_sum<32>(k_raw * k_raw);

    __shared__ alignas(16) float s_q[kGdnHeadDim];
    __shared__ alignas(16) float s_k[kGdnHeadDim];
    __shared__ float s_wsq[8]; // [0..3]=q wave sums (reused for o^2 epilogue), [4..7]=k wave sums
    if (lane == 0) {
        s_wsq[warp]     = q_sq_w;
        s_wsq[4 + warp] = k_sq_w;
    }
    __syncthreads();

    const float q_inv = rsqrtf((s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3]) + eps);
    const float k_inv = rsqrtf((s_wsq[4] + s_wsq[5]) + (s_wsq[6] + s_wsq[7]) + eps);
    s_q[tid] = q_raw * q_inv;
    s_k[tid] = k_raw * k_inv;

    // Compute conv1d+SiLU for this tile's 16 V elements (only lane_in_col == 0 computes, broadcast to col).
    const int v_ch = (2 * kGdnNumKHeads + h_v) * kGdnHeadDim + j;
    float v_val = 0.0f;
    if (lane_in_col == 0) {
        v_val = conv_silu_ch(v_ch);
    }
    v_val = __shfl(v_val, col_in_warp * 8, 32);

    const float* ba_row = ba_raw + static_cast<size_t>(seq) * (2u * kGdnNumVHeads);
    const float beta_val = dev_sigmoid(ba_row[h_v]);
    const float g_val    = expf(dev_softplus(ba_row[kGdnNumVHeads + h_v] + ssm_dt_bias[h_v]) * ssm_a[h_v]);

    __syncthreads();

    const float4* k4 = reinterpret_cast<const float4*>(s_k);
    const float4* q4 = reinterpret_cast<const float4*>(s_q);

    const float4 k0 = k4[lane_in_col + 0];
    const float4 k1 = k4[lane_in_col + 8];
    const float4 k2 = k4[lane_in_col + 16];
    const float4 k3 = k4[lane_in_col + 24];

    const float kv_part   = dot4(s0, k0) + dot4(s1, k1) + dot4(s2, k2) + dot4(s3, k3);
    const float kv_col    = subwarp_reduce_sum<kLanesPerCol>(kv_part);
    const float delta_col = (v_val - g_val * kv_col) * beta_val;

    float attn_part = 0.0f;
    {
        const float4 q0 = q4[lane_in_col + 0];
        s0.x = g_val * s0.x + k0.x * delta_col;
        s0.y = g_val * s0.y + k0.y * delta_col;
        s0.z = g_val * s0.z + k0.z * delta_col;
        s0.w = g_val * s0.w + k0.w * delta_col;
        attn_part += dot4(s0, q0);

        const float4 q1 = q4[lane_in_col + 8];
        s1.x = g_val * s1.x + k1.x * delta_col;
        s1.y = g_val * s1.y + k1.y * delta_col;
        s1.z = g_val * s1.z + k1.z * delta_col;
        s1.w = g_val * s1.w + k1.w * delta_col;
        attn_part += dot4(s1, q1);

        const float4 q2 = q4[lane_in_col + 16];
        s2.x = g_val * s2.x + k2.x * delta_col;
        s2.y = g_val * s2.y + k2.y * delta_col;
        s2.z = g_val * s2.z + k2.z * delta_col;
        s2.w = g_val * s2.w + k2.w * delta_col;
        attn_part += dot4(s2, q2);

        const float4 q3 = q4[lane_in_col + 24];
        s3.x = g_val * s3.x + k3.x * delta_col;
        s3.y = g_val * s3.y + k3.y * delta_col;
        s3.z = g_val * s3.z + k3.z * delta_col;
        s3.w = g_val * s3.w + k3.w * delta_col;
        attn_part += dot4(s3, q3);
    }

    dev_store_state4<StateBf16>(s_row, lane_in_col + 0,  s0);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 8,  s1);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 16, s2);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 24, s3);

    const size_t bg_off = static_cast<size_t>(seq) * kGdnNumVHeads + static_cast<size_t>(h_v);
    const size_t v_off  = bg_off * kGdnHeadDim;
    const float attn_col = subwarp_reduce_sum<kLanesPerCol>(attn_part) * kAttnScale;
    float col_sq = 0.0f;
    if (lane_in_col == 0) {
        o_scratch[v_off + j] = attn_col;
        col_sq = __fmul_rn(attn_col, attn_col);
    }

    col_sq = __fadd_rn(col_sq, __shfl_xor(col_sq, 8, 32));
    col_sq = __fadd_rn(col_sq, __shfl_xor(col_sq, 16, 32));
    if (lane == 0) s_wsq[warp] = col_sq;
    __threadfence();
    __syncthreads();

    __shared__ int   s_flags;
    __shared__ float s_total_sq;
    if (tid == 0) {
        const float cta_sq = (s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3]);
        head_sq[bg_off * 8u + static_cast<size_t>(tile)] = cta_sq;
        __threadfence();
        const uint32_t prev_v = atomicAdd(&head_done[bg_off], 1u);
        const size_t qk_idx   = static_cast<size_t>(seq) * kGdnNumKHeads + static_cast<size_t>(h_qk);
        const uint32_t prev_qk = atomicAdd(&qk_done[qk_idx], 1u);
        int fl = 0;
        if (prev_v == 7u) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const float* hsq = head_sq + bg_off * 8u;
            s_total_sq        = ((hsq[0] + hsq[1]) + (hsq[2] + hsq[3]))
                              + ((hsq[4] + hsq[5]) + (hsq[6] + hsq[7]));
            head_done[bg_off] = 0u;
            fl |= 1;
        }
        if (prev_qk == 15u) {
            qk_done[qk_idx] = 0u;
            fl |= 2;
        }
        s_flags = fl;
    }
    __syncthreads();

    float* cs_mut = conv_state + sid * conv_session_stride_floats;
    if ((s_flags & 1) != 0) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const float inv_rms = rsqrtf(s_total_sq * (1.0f / 128.0f) + eps);
        const float o_val   = o_scratch[v_off + tid];
        const float z_val   = xqkv[kGdnConvChannels + h_v * kGdnHeadDim + tid];
        const float out_val = __fmul_rn((o_val * inv_rms) * ssm_norm[tid], dev_sigmoid(z_val));
        if (out != nullptr) {
            out[v_off + tid] = out_val;
        }
        if constexpr (EmitF16) {
            out_f16[v_off + tid] = __float2half_rn(out_val);
        } else {
            (void)out_f16;
        }
        if (out_q8 != nullptr) {
            quant_wave32_to_q8_1(out_val, lane, out_q8 + bg_off * 4u + static_cast<size_t>(warp));
        }

        // Shift conv_state for V head h_v (safe: all 8 tiles of h_v finished reading conv_state).
        const int vch = (2 * kGdnNumKHeads + h_v) * kGdnHeadDim + tid;
        cs_mut[0u * kGdnConvChannels + vch] = cs_mut[1u * kGdnConvChannels + vch];
        cs_mut[1u * kGdnConvChannels + vch] = cs_mut[2u * kGdnConvChannels + vch];
        cs_mut[2u * kGdnConvChannels + vch] = xqkv[vch];
    }
    if ((s_flags & 2) != 0) {
        // Shift conv_state for Q and K head h_qk (safe: all 16 tiles across h_qk and h_qk+16 finished reading).
        cs_mut[0u * kGdnConvChannels + q_ch] = cs_mut[1u * kGdnConvChannels + q_ch];
        cs_mut[1u * kGdnConvChannels + q_ch] = cs_mut[2u * kGdnConvChannels + q_ch];
        cs_mut[2u * kGdnConvChannels + q_ch] = xqkv[q_ch];

        cs_mut[0u * kGdnConvChannels + k_ch] = cs_mut[1u * kGdnConvChannels + k_ch];
        cs_mut[1u * kGdnConvChannels + k_ch] = cs_mut[2u * kGdnConvChannels + k_ch];
        cs_mut[2u * kGdnConvChannels + k_ch] = xqkv[k_ch];
    }
}

// ============================================================================
// Kernel 2b: Fused Decode Recurrence + Sigmoid(z) Gated RMSNorm + Optional BlockQ8_1 (T == 1)
// Eliminates gdn_gated_rmsnorm launch AND optional quant_q8_1_vec launch for ssm_out!
// Grid: (32 V-heads, n_seqs, 8 col_tiles) = 256 CTAs x 128T (1,024 waves).
// ============================================================================
template <bool StateBf16 = false, bool UseSessIds = false, bool EmitF16 = false>
__global__ __launch_bounds__(128, 2)
void gdn_recurrence_fused_norm_decode_kernel(const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             const float* __restrict__ beta,
                                             const float* __restrict__ gate,
                                             const float* __restrict__ ssm_norm,
                                             const float* __restrict__ z,
                                             int z_row_stride,
                                             typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state,
                                             float* __restrict__ o_scratch,
                                             float* __restrict__ head_sq,
                                             uint32_t* __restrict__ head_done,
                                             float* __restrict__ out,
                                             g4::quant::BlockQ8_1* __restrict__ out_q8,
                                             float eps,
                                             size_t ssm_session_stride_elems =
                                                 static_cast<size_t>(kGdnNumVHeads) * kGdnHeadDim * kGdnHeadDim,
                                             const uint32_t* __restrict__ d_sess_ids = nullptr,
                                             __half* __restrict__ out_f16 = nullptr) {
    constexpr int kColsPerWarp = 4;
    constexpr int kLanesPerCol = 8;
    constexpr int kColsPerCta  = 16;
    constexpr float kAttnScale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    const int h_v  = static_cast<int>(blockIdx.x); // 0..31
    const int seq  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.z); // 0..7
    const int h_qk = h_v & 15;

    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int warp        = static_cast<int>(threadIdx.y); // 0..3
    const int tid         = warp * 32 + lane;              // 0..127
    const int col_in_warp = lane >> 3;                     // 0..3
    const int lane_in_col = lane & 7;                      // 0..7
    const int j           = tile * kColsPerCta + warp * kColsPerWarp + col_in_warp;

    const size_t sid = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);
    const size_t state_head_off =
        sid * ssm_session_stride_elems +
        static_cast<size_t>(h_v) * (kGdnHeadDim * kGdnHeadDim);
    auto* s_row = ssm_state + state_head_off + static_cast<size_t>(j) * kGdnHeadDim;

    float4 s0 = dev_load_state4<StateBf16>(s_row, lane_in_col + 0);
    float4 s1 = dev_load_state4<StateBf16>(s_row, lane_in_col + 8);
    float4 s2 = dev_load_state4<StateBf16>(s_row, lane_in_col + 16);
    float4 s3 = dev_load_state4<StateBf16>(s_row, lane_in_col + 24);

    const size_t qk_off = (static_cast<size_t>(seq) * kGdnNumKHeads + static_cast<size_t>(h_qk)) * kGdnHeadDim;
    const size_t v_off  = (static_cast<size_t>(seq) * kGdnNumVHeads + static_cast<size_t>(h_v)) * kGdnHeadDim;
    const size_t bg_off = static_cast<size_t>(seq) * kGdnNumVHeads + static_cast<size_t>(h_v);

    const float4* k4 = reinterpret_cast<const float4*>(k + qk_off);
    const float4* q4 = reinterpret_cast<const float4*>(q + qk_off);

    const float4 k0 = k4[lane_in_col + 0];
    const float4 k1 = k4[lane_in_col + 8];
    const float4 k2 = k4[lane_in_col + 16];
    const float4 k3 = k4[lane_in_col + 24];

    const float beta_val = beta[bg_off];
    const float g_val    = expf(gate[bg_off]);

    const float kv_part = dot4(s0, k0) + dot4(s1, k1) + dot4(s2, k2) + dot4(s3, k3);
    const float kv_col  = subwarp_reduce_sum<kLanesPerCol>(kv_part);
    const float delta_col = (v[v_off + j] - g_val * kv_col) * beta_val;

    float attn_part = 0.0f;
    {
        const float4 q0 = q4[lane_in_col + 0];
        s0.x = g_val * s0.x + k0.x * delta_col;
        s0.y = g_val * s0.y + k0.y * delta_col;
        s0.z = g_val * s0.z + k0.z * delta_col;
        s0.w = g_val * s0.w + k0.w * delta_col;
        attn_part += dot4(s0, q0);

        const float4 q1 = q4[lane_in_col + 8];
        s1.x = g_val * s1.x + k1.x * delta_col;
        s1.y = g_val * s1.y + k1.y * delta_col;
        s1.z = g_val * s1.z + k1.z * delta_col;
        s1.w = g_val * s1.w + k1.w * delta_col;
        attn_part += dot4(s1, q1);

        const float4 q2 = q4[lane_in_col + 16];
        s2.x = g_val * s2.x + k2.x * delta_col;
        s2.y = g_val * s2.y + k2.y * delta_col;
        s2.z = g_val * s2.z + k2.z * delta_col;
        s2.w = g_val * s2.w + k2.w * delta_col;
        attn_part += dot4(s2, q2);

        const float4 q3 = q4[lane_in_col + 24];
        s3.x = g_val * s3.x + k3.x * delta_col;
        s3.y = g_val * s3.y + k3.y * delta_col;
        s3.z = g_val * s3.z + k3.z * delta_col;
        s3.w = g_val * s3.w + k3.w * delta_col;
        attn_part += dot4(s3, q3);
    }

    // Store updated state immediately (overlap with epilogue).
    dev_store_state4<StateBf16>(s_row, lane_in_col + 0,  s0);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 8,  s1);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 16, s2);
    dev_store_state4<StateBf16>(s_row, lane_in_col + 24, s3);

    const float attn_col = subwarp_reduce_sum<kLanesPerCol>(attn_part) * kAttnScale;
    float col_sq = 0.0f;
    if (lane_in_col == 0) {
        o_scratch[v_off + j] = attn_col;
        col_sq = __fmul_rn(attn_col, attn_col);
    }

    // Sum squared o across the 16 columns of this CTA (4 floats in LDS).
    col_sq = __fadd_rn(col_sq, __shfl_xor(col_sq, 8, 32));
    col_sq = __fadd_rn(col_sq, __shfl_xor(col_sq, 16, 32));
    __shared__ float s_tile_sq[4];
    if (lane == 0) s_tile_sq[warp] = col_sq;
    __threadfence();
    __syncthreads();

    __shared__ int   s_is_last;
    __shared__ float s_total_sq;
    if (tid == 0) {
        const float cta_sq = (s_tile_sq[0] + s_tile_sq[1]) + (s_tile_sq[2] + s_tile_sq[3]);
        head_sq[bg_off * 8u + static_cast<size_t>(tile)] = cta_sq;
        __threadfence();
        const uint32_t prev = atomicAdd(&head_done[bg_off], 1u);
        if (prev == 7u) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const float* hsq = head_sq + bg_off * 8u;
            s_total_sq        = ((hsq[0] + hsq[1]) + (hsq[2] + hsq[3]))
                              + ((hsq[4] + hsq[5]) + (hsq[6] + hsq[7]));
            head_done[bg_off] = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last != 0) {
        // Last tile finishes the entire 128-dim head's gated RMSNorm + optional BlockQ8_1 emit!
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const float inv_rms  = rsqrtf(s_total_sq * (1.0f / 128.0f) + eps);
        const float o_val    = o_scratch[v_off + tid];
        const float z_val    = z[static_cast<size_t>(seq) * static_cast<size_t>(z_row_stride) +
                                 static_cast<size_t>(h_v) * kGdnHeadDim + static_cast<size_t>(tid)];
        const float out_val  = (o_val * inv_rms) * ssm_norm[tid] * dev_sigmoid(z_val);
        if (out != nullptr) {
            out[v_off + tid] = out_val;
        }
        if constexpr (EmitF16) {
            out_f16[v_off + tid] = __float2half_rn(out_val);
        } else {
            (void)out_f16;
        }

        if (out_q8 != nullptr) {
            quant_wave32_to_q8_1(out_val, lane, out_q8 + bg_off * 4u + static_cast<size_t>(warp));
        }
    }
}

// ============================================================================
// Kernel 2c: Chunked Parallel WY WMMA Gated DeltaNet Prefill (C = 32, V = 32)
// Works natively on BOTH gfx1100 (RDNA3 Half16 w32) and gfx1201 (RDNA4 Half8 w32_gfx12)!
// Uses 2-term FP16 (hi + lo) 3-WMMA products (~22-bit precision, max diff < 1e-5 vs FP32 seq),
// XOR-swizzled 56.25 KiB LDS (0 bank conflicts, 0 padding bytes), and 0 VGPR spills.
// Grid: (32 V-heads * 4 V-slices = 128, n_seqs), Block: (32 lanes, 8 warps) = 256 threads.
// ============================================================================

#if G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12

using Float8 = float __attribute__((ext_vector_type(8)));

#if G4_DEVICE_WMMA_GFX11
using WmmaFrag = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ int wmma_acc_row(int i, int half_w) { return 2 * i + half_w; }
__device__ __forceinline__ Float8 wmma_mma(WmmaFrag a, WmmaFrag b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#elif G4_DEVICE_WMMA_GFX12
using WmmaFrag = _Float16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int wmma_acc_row(int i, int half_w) { return half_w * 8 + i; }
__device__ __forceinline__ Float8 wmma_mma(WmmaFrag a, WmmaFrag b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#endif

// XOR-swizzled 2-term FP16 (hi + lo) LDS matrix with 0 padding bytes and 0 bank conflicts.
// C must be 32 (4 uint4s/row, mask=3) or 128 (16 uint4s/row, mask=7).
template <int R, int C>
struct alignas(16) SwizFp16Split {
    static constexpr int kMask = (C >= 64) ? 7 : 3;
    _Float16 hi[R][C];
    _Float16 lo[R][C];

    __device__ __forceinline__ static int swiz_col(int r, int c) {
        return (((c >> 3) ^ (r & kMask)) << 3) | (c & 7);
    }

    __device__ __forceinline__ void store(int r, int c, float val) {
        const _Float16 h = static_cast<_Float16>(val);
        const int sc = swiz_col(r, c);
        hi[r][sc] = h;
        lo[r][sc] = static_cast<_Float16>(val - static_cast<float>(h));
    }

    __device__ __forceinline__ void store_f4(int r, int c_base, float4 v) {
        const int sc = swiz_col(r, c_base);
        const _Float16 h0 = static_cast<_Float16>(v.x);
        const _Float16 h1 = static_cast<_Float16>(v.y);
        const _Float16 h2 = static_cast<_Float16>(v.z);
        const _Float16 h3 = static_cast<_Float16>(v.w);
        hi[r][sc + 0] = h0; hi[r][sc + 1] = h1; hi[r][sc + 2] = h2; hi[r][sc + 3] = h3;
        lo[r][sc + 0] = static_cast<_Float16>(v.x - static_cast<float>(h0));
        lo[r][sc + 1] = static_cast<_Float16>(v.y - static_cast<float>(h1));
        lo[r][sc + 2] = static_cast<_Float16>(v.z - static_cast<float>(h2));
        lo[r][sc + 3] = static_cast<_Float16>(v.w - static_cast<float>(h3));
    }

    __device__ __forceinline__ WmmaFrag load_frag(int r_base, int k_base, bool is_lo, int l16, int half_w) const {
        const int r = r_base + l16;
        const _Float16* row_ptr = is_lo ? lo[r] : hi[r];
#if G4_DEVICE_WMMA_GFX11
        (void)half_w;
        const int u0 = k_base >> 3;
        const uint4 v0 = *reinterpret_cast<const uint4*>(&row_ptr[(u0 ^ (r & kMask)) << 3]);
        const uint4 v1 = *reinterpret_cast<const uint4*>(&row_ptr[((u0 + 1) ^ (r & kMask)) << 3]);
        WmmaFrag f;
        __builtin_memcpy(&f, &v0, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
        return f;
#else
        const int u = (k_base >> 3) + half_w;
        const uint4 v = *reinterpret_cast<const uint4*>(&row_ptr[(u ^ (r & kMask)) << 3]);
        WmmaFrag f;
        __builtin_memcpy(&f, &v, 16);
        return f;
#endif
    }
};

template <int K, int AR, int AC, int BR, int BC>
__device__ __forceinline__ Float8 wmma_dot_3term(Float8 acc,
                                                 const SwizFp16Split<AR, AC>& A,
                                                 const SwizFp16Split<BR, BC>& B,
                                                 int m_base,
                                                 int n_base,
                                                 int l16,
                                                 int half_w) {
#pragma unroll 1
    for (int kk = 0; kk < K; kk += 16) {
        const WmmaFrag ah = A.load_frag(m_base, kk, false, l16, half_w);
        const WmmaFrag al = A.load_frag(m_base, kk, true,  l16, half_w);
        const WmmaFrag bh = B.load_frag(n_base, kk, false, l16, half_w);
        const WmmaFrag bl = B.load_frag(n_base, kk, true,  l16, half_w);
        acc = wmma_mma(al, bh, acc);
        acc = wmma_mma(ah, bl, acc);
        acc = wmma_mma(ah, bh, acc);
    }
    return acc;
}

// 57,600 B LDS layout for C = 32, V = 64 (2 V-slices per head -> 2x less redundant Q/K/Gram/Inv!).
struct alignas(16) GdnChunkSmemV64 {
    SwizFp16Split<32, 128> k;            // 16,384 B
    union {
        SwizFp16Split<32, 128> q;        // 16,384 B
        struct {
            SwizFp16Split<64, 32> u_T;     // 8,192 B
            SwizFp16Split<64, 32> u_dec_T; // 8,192 B
        } u_buf;
    } q_or_u;                            // 16,384 B
    union {
        SwizFp16Split<32, 128> state_half; // 16,384 B (staged in two 32x128 halves)
        SwizFp16Split<128, 32> k_T;        // 16,384 B
        struct {
            SwizFp16Split<32, 32> inv;     // 4,096 B
            SwizFp16Split<64, 32> delta_T; // 8,192 B
        } inv_delta;
    } big;                               // 16,384 B
    SwizFp16Split<32, 32> p;             //  4,096 B
    float lower[32][32];                 //  4,096 B
    float prefix[32];                    //    128 B
    float beta[32];                      //    128 B
};
static_assert(sizeof(GdnChunkSmemV64) == 57600, "GdnChunkSmemV64 size check");

// ============================================================================
// Phase 5B Ultra-Prefill: 1-WMMA FP16 Chunked WY Gated DeltaNet + Fused Gated-RMSNorm
// Single-term XOR-swizzled FP16 LDS matrix (0 padding, 0 bank conflicts on RDNA3/RDNA4).
// C must be 32 (mask=3), 64 (mask=7), or 128 (mask=7).
// ============================================================================
template <int R, int C>
struct alignas(16) SwizFp16 {
    static constexpr int kMask = (C >= 64) ? 7 : 3;
    _Float16 data[R][C];

    __device__ __forceinline__ static int swiz_col(int r, int c) {
        return (((c >> 3) ^ (r & kMask)) << 3) | (c & 7);
    }

    __device__ __forceinline__ void store(int r, int c, float val) {
        data[r][swiz_col(r, c)] = static_cast<_Float16>(val);
    }

    __device__ __forceinline__ void store_f4(int r, int c_base, float4 v) {
        const int sc = swiz_col(r, c_base);
        const uint2 packed = dev_pack_f4_to_u2(v);
        __builtin_memcpy(&data[r][sc], &packed, sizeof(packed));
    }

    __device__ __forceinline__ WmmaFrag load_frag(int r_base, int k_base, int l16, int half_w) const {
        const int r = r_base + l16;
        const _Float16* row_ptr = data[r];
#if G4_DEVICE_WMMA_GFX11
        (void)half_w;
        const int u0 = k_base >> 3;
        const uint4 v0 = *reinterpret_cast<const uint4*>(&row_ptr[(u0 ^ (r & kMask)) << 3]);
        const uint4 v1 = *reinterpret_cast<const uint4*>(&row_ptr[((u0 + 1) ^ (r & kMask)) << 3]);
        WmmaFrag f;
        __builtin_memcpy(&f, &v0, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
        return f;
#else
        const int u = (k_base >> 3) + half_w;
        const uint4 v = *reinterpret_cast<const uint4*>(&row_ptr[(u ^ (r & kMask)) << 3]);
        WmmaFrag f;
        __builtin_memcpy(&f, &v, 16);
        return f;
#endif
    }
};

template <int K, int AR, int AC, int BR, int BC>
__device__ __forceinline__ Float8 wmma_dot_1term(Float8 acc,
                                                 const SwizFp16<AR, AC>& A,
                                                 const SwizFp16<BR, BC>& B,
                                                 int m_base,
                                                 int n_base,
                                                 int l16,
                                                 int half_w) {
#pragma unroll 2
    for (int kk = 0; kk < K; kk += 16) {
        const WmmaFrag a = A.load_frag(m_base, kk, l16, half_w);
        const WmmaFrag b = B.load_frag(n_base, kk, l16, half_w);
        acc = wmma_mma(a, b, acc);
    }
    return acc;
}

// 56,320 B LDS layout for C = 32, V = 128 (1 CTA per V-head, 16 warps = 512T).
// Owns ALL 128 V-columns in one CTA -> fuses sigmoid(z) Gated RMSNorm + optional FP16 emit
// with ZERO global o_scratch traffic and ZERO cross-CTA atomics!
struct alignas(16) GdnChunkSmemFastC32 {
    SwizFp16<32, 128> k;               //  8,192 B
    union {
        SwizFp16<32, 128> q;           //  8,192 B (live Steps 1..2b)
        SwizFp16<128, 32> u_T;         //  8,192 B (live Steps 4..5a)
    } q_or_uT;                         //  8,192 B
    union {
        SwizFp16<128, 128> state;      // 32,768 B (live Steps 1..2a)
        struct {
            SwizFp16<32, 32> inv;      //  2,048 B (offset 0..2,048)
            SwizFp16<128, 32> delta_T; //  8,192 B (offset 2,048..10,240)
            uint8_t pad[14336];        // 14,336 B (offset 10,240..24,576)
            SwizFp16<128, 32> u_dec_T; //  8,192 B (offset 24,576..32,768)
        } step34;
        struct {
            SwizFp16<128, 32> k_T;     //  8,192 B (offset 0..8,192)
            float o_buf[32][128];      // 16,384 B (offset 8,192..24,576)
            SwizFp16<128, 32> u_dec_T; //  8,192 B (offset 24,576..32,768)
        } step56;
    } big;                             // 32,768 B
    SwizFp16<32, 32> p;                //  2,048 B
    float lower[32][32];               //  4,096 B
    float ssm_norm[128];               //    512 B
    float prefix[32];                  //    128 B
    float exp_prefix[32];              //    128 B
    float exp_dec[32];                 //    128 B
    float beta[32];                    //    128 B
};
static_assert(sizeof(GdnChunkSmemFastC32) == 56320, "GdnChunkSmemFastC32 size check");

#endif // G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12

// Grid: (32 V-heads * 2 V-slices = 64, n_seqs), Block: (32 lanes, 8 warps) = 256 threads.
template <bool StateBf16 = false>
__global__ __launch_bounds__(256, 1)
void gdn_recurrence_chunked_wmma_kernel(const float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        const float* __restrict__ beta,
                                        const float* __restrict__ gate,
                                        typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state,
                                        float* __restrict__ o_out,
                                        int tokens) {
#if G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12
    constexpr int C = 32;
    constexpr int V = 64;
    constexpr int D = 128;
    constexpr float kAttnScale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    __shared__ GdnChunkSmemV64 smem;

    const int lane   = static_cast<int>(threadIdx.x); // 0..31
    const int warp   = static_cast<int>(threadIdx.y); // 0..7
    const int l16    = lane & 15;
    const int half_w = lane >> 4;

    const int blk    = static_cast<int>(blockIdx.x);
    const int slice  = blk & 1;        // 0 or 1 (2 V-slices of 64 cols)
    const int h_v    = blk >> 1;       // 0..31
    const int seq    = static_cast<int>(blockIdx.y);
    const int h_qk   = h_v & 15;       // exact modulo sharing h_v % 16
    const int v0     = slice * V;

    const size_t state_head_off =
        (static_cast<size_t>(seq) * kGdnNumVHeads + static_cast<size_t>(h_v)) * (D * D);
    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens);

    // Load initial state M[v0..v0+63][0..127] into 4 Float8 register tiles per warp (32 VGPRs).
    Float8 state_reg[4];
    const int d_col = warp * 16 + l16;
#pragma unroll
    for (int vt = 0; vt < 4; ++vt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v_row = v0 + vt * 16 + wmma_acc_row(i, half_w);
            state_reg[vt][i] = dev_load_state1<StateBf16>(ssm_state, state_head_off + static_cast<size_t>(v_row) * D + d_col);
        }
    }

    for (int t0 = 0; t0 < tokens; t0 += C) {
        const int valid = (tokens - t0 < C) ? (tokens - t0) : C;

        // 1a. Cooperatively stage Q*scale and K [32, 128] into LDS (4 rows/warp, float4/lane).
#pragma unroll
        for (int r_iter = 0; r_iter < 4; ++r_iter) {
            const int t_loc = warp * 4 + r_iter;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t_loc < valid) {
                const size_t row = seq_tok_base + static_cast<size_t>(t0 + t_loc);
                const size_t qk_off = (row * kGdnNumKHeads + static_cast<size_t>(h_qk)) * D + lane * 4;
                qv = dev_load_f4(q + qk_off);
                kv = dev_load_f4(k + qk_off);
                qv.x *= kAttnScale; qv.y *= kAttnScale; qv.z *= kAttnScale; qv.w *= kAttnScale;
            }
            smem.q_or_u.q.store_f4(t_loc, lane * 4, qv);
            smem.k.store_f4(t_loc, lane * 4, kv);
        }

        // 1b. Dump first state half (v=0..31) -> smem.big.state_half [32, 128].
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v_loc = vt * 16 + wmma_acc_row(i, half_w);
                smem.big.state_half.store(v_loc, d_col, state_reg[vt][i]);
            }
        }

        // 1c. Warp 0 computes inclusive FP32 log-decay prefix scan & loads beta.
        if (warp == 0) {
            float g_val = 0.0f;
            float b_val = 0.0f;
            if (lane < valid) {
                const size_t bg_off = (seq_tok_base + static_cast<size_t>(t0 + lane)) * kGdnNumVHeads +
                                      static_cast<size_t>(h_v);
                g_val = gate[bg_off];
                b_val = beta[bg_off];
            }
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up(g_val, off, 32);
                if (lane >= off) g_val += prev;
            }
            smem.prefix[lane] = g_val;
            smem.beta[lane]   = b_val;
        }
        __syncthreads();

        // 2a. First V-half (v=0..31): Q @ S (warps 0..3 -> base_or_delta[0]) & K @ S (warps 4..7 -> delta[0]).
        Float8 base_or_delta[2];
        if (warp < 4) {
            const int t_tile = (warp >> 1) * 16;
            const int v_tile = (warp & 1) * 16;
            Float8 qs = wmma_dot_3term<D>(Float8{}, smem.q_or_u.q, smem.big.state_half,
                                          t_tile, v_tile, l16, half_w);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = t_tile + wmma_acc_row(i, half_w);
                base_or_delta[0][i] = __expf(smem.prefix[t_loc]) * qs[i];
            }
        } else {
            const int ti     = warp - 4;
            const int t_tile = (ti >> 1) * 16;
            const int v_tile = (ti & 1) * 16;
            Float8 ks = wmma_dot_3term<D>(Float8{}, smem.k, smem.big.state_half,
                                          t_tile, v_tile, l16, half_w);
            const int v_col = v0 + v_tile + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = t_tile + wmma_acc_row(i, half_w);
                if (t_loc < valid) {
                    const size_t row = seq_tok_base + static_cast<size_t>(t0 + t_loc);
                    const float vv = v[(row * kGdnNumVHeads + static_cast<size_t>(h_v)) * D + v_col];
                    base_or_delta[0][i] = smem.beta[t_loc] * (vv - __expf(smem.prefix[t_loc]) * ks[i]);
                } else {
                    base_or_delta[0][i] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 2b. Dump second state half (v=32..63) -> smem.big.state_half [32, 128].
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v_loc = vt * 16 + wmma_acc_row(i, half_w);
                smem.big.state_half.store(v_loc, d_col, state_reg[2 + vt][i]);
            }
        }
        __syncthreads();

        // Second V-half (v=32..63): Q @ S (warps 0..3) & K @ S (warps 4..7).
        if (warp < 4) {
            const int t_tile = (warp >> 1) * 16;
            const int v_tile = (warp & 1) * 16;
            Float8 qs = wmma_dot_3term<D>(Float8{}, smem.q_or_u.q, smem.big.state_half,
                                          t_tile, v_tile, l16, half_w);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = t_tile + wmma_acc_row(i, half_w);
                base_or_delta[1][i] = __expf(smem.prefix[t_loc]) * qs[i];
            }
        } else {
            const int ti     = warp - 4;
            const int t_tile = (ti >> 1) * 16;
            const int v_tile = (ti & 1) * 16;
            Float8 ks = wmma_dot_3term<D>(Float8{}, smem.k, smem.big.state_half,
                                          t_tile, v_tile, l16, half_w);
            const int v_col = v0 + 32 + v_tile + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = t_tile + wmma_acc_row(i, half_w);
                if (t_loc < valid) {
                    const size_t row = seq_tok_base + static_cast<size_t>(t0 + t_loc);
                    const float vv = v[(row * kGdnNumVHeads + static_cast<size_t>(h_v)) * D + v_col];
                    base_or_delta[1][i] = smem.beta[t_loc] * (vv - __expf(smem.prefix[t_loc]) * ks[i]);
                } else {
                    base_or_delta[1][i] = 0.0f;
                }
            }
        }

        // 2c. K @ K^T (warps 0..3 -> smem.lower) and Q @ K^T (warps 4..7 -> smem.p).
        if (warp < 4) {
            const int r_tile = (warp >> 1) * 16;
            const int c_tile = (warp & 1) * 16;
            Float8 kk = wmma_dot_3term<D>(Float8{}, smem.k, smem.k,
                                          r_tile, c_tile, l16, half_w);
            const int c_loc = c_tile + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = r_tile + wmma_acc_row(i, half_w);
                float val = 0.0f;
                if (r_loc < valid && c_loc < r_loc) {
                    val = smem.beta[r_loc] * __expf(smem.prefix[r_loc] - smem.prefix[c_loc]) * kk[i];
                }
                smem.lower[r_loc][c_loc] = val;
            }
        } else {
            const int ti     = warp - 4;
            const int r_tile = (ti >> 1) * 16;
            const int c_tile = (ti & 1) * 16;
            Float8 qk = wmma_dot_3term<D>(Float8{}, smem.q_or_u.q, smem.k,
                                          r_tile, c_tile, l16, half_w);
            const int c_loc = c_tile + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = r_tile + wmma_acc_row(i, half_w);
                float val = 0.0f;
                if (r_loc < valid && c_loc <= r_loc) {
                    val = __expf(smem.prefix[r_loc] - smem.prefix[c_loc]) * qk[i];
                }
                smem.p.store(r_loc, c_loc, val);
            }
        }
        __syncthreads(); // smem.big.state_half and smem.q_or_u.q are now 100% dead!

        // 3a. Warps 4..7 store delta_reg[0..1] transposed into smem.big.inv_delta.delta_T [64, 32].
        if (warp >= 4) {
            const int ti     = warp - 4;
            const int t_tile = (ti >> 1) * 16;
            const int v_tile = (ti & 1) * 16;
            const int v_loc0 = v_tile + l16;
            const int v_loc1 = 32 + v_loc0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = t_tile + wmma_acc_row(i, half_w);
                smem.big.inv_delta.delta_T.store(v_loc0, t_loc, base_or_delta[0][i]);
                smem.big.inv_delta.delta_T.store(v_loc1, t_loc, base_or_delta[1][i]);
            }
        }

        // 3b. All 8 warps compute L = (I + A)^-1 via exact wave32 forward substitution (4 rows/warp).
        for (int row = warp; row < C; row += 8) {
            float x = (lane == row) ? 1.0f : ((lane < row) ? -smem.lower[row][lane] : 0.0f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl(x, pivot, 32);
                if (lane < pivot) {
                    x -= xp * smem.lower[pivot][lane];
                }
            }
            smem.big.inv_delta.inv.store(row, lane, x);
        }
        __syncthreads();

        // 4. U = L @ delta (ALL 8 warps busy: 2 t_tiles x 4 v_tiles = 8 tiles -> 1 tile/warp!).
        const float g_end = smem.prefix[valid - 1];
        {
            const int t_tile = (warp >> 2) * 16;
            const int v_tile = (warp & 3) * 16;
            Float8 u_tile = wmma_dot_3term<C>(Float8{}, smem.big.inv_delta.inv,
                                              smem.big.inv_delta.delta_T,
                                              t_tile, v_tile, l16, half_w);
            const int v_loc = v_tile + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = t_tile + wmma_acc_row(i, half_w);
                const float uv = (t_loc < valid) ? u_tile[i] : 0.0f;
                smem.q_or_u.u_buf.u_T.store(v_loc, t_loc, uv);
                const float uv_dec = (t_loc < valid) ? (uv * __expf(g_end - smem.prefix[t_loc])) : 0.0f;
                smem.q_or_u.u_buf.u_dec_T.store(v_loc, t_loc, uv_dec);
            }
        }
        __syncthreads(); // smem.big.inv_delta is now 100% dead!

        // 5a. O = base_out + P @ U (warps 0..3 handle both V-halves) -> write global o_out!
        if (warp < 4) {
            const int t_tile = (warp >> 1) * 16;
            const int v_tile = (warp & 1) * 16;
            Float8 pu0 = wmma_dot_3term<C>(base_or_delta[0], smem.p, smem.q_or_u.u_buf.u_T,
                                           t_tile, v_tile, l16, half_w);
            Float8 pu1 = wmma_dot_3term<C>(base_or_delta[1], smem.p, smem.q_or_u.u_buf.u_T,
                                           t_tile, 32 + v_tile, l16, half_w);
            const int v_col0 = v0 + v_tile + l16;
            const int v_col1 = v_col0 + 32;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = t_tile + wmma_acc_row(i, half_w);
                if (t_loc < valid) {
                    const size_t row = seq_tok_base + static_cast<size_t>(t0 + t_loc);
                    const size_t base_o = (row * kGdnNumVHeads + static_cast<size_t>(h_v)) * D;
                    o_out[base_o + v_col0] = pu0[i];
                    o_out[base_o + v_col1] = pu1[i];
                }
            }
        } else {
            // 5b. Warps 4..7 transpose smem.k [32, 128] -> smem.big.k_T [128, 32] (0 float casts!).
            const int w_loc = warp - 4; // 0..3
            for (int d_idx = w_loc; d_idx < D; d_idx += 4) {
                const int src_c = SwizFp16Split<32, 128>::swiz_col(lane, d_idx);
                const int dst_c = SwizFp16Split<128, 32>::swiz_col(d_idx, lane);
                smem.big.k_T.hi[d_idx][dst_c] = smem.k.hi[lane][src_c];
                smem.big.k_T.lo[d_idx][dst_c] = smem.k.lo[lane][src_c];
            }
        }
        __syncthreads();

        // 6. State update: state_reg[0..3] = exp(g_end) * state_reg + U_dec_T @ K_T^T (ALL 8 warps!).
        const float chunk_decay = __expf(g_end);
#pragma unroll
        for (int vt = 0; vt < 4; ++vt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                state_reg[vt][i] *= chunk_decay;
            }
            state_reg[vt] = wmma_dot_3term<C>(state_reg[vt], smem.q_or_u.u_buf.u_dec_T,
                                              smem.big.k_T, vt * 16, warp * 16, l16, half_w);
        }
        __syncthreads();
    }

    // Store final state_reg[0..3] back to global ssm_state [seq, h_v, v0..v0+63, 0..127].
#pragma unroll
    for (int vt = 0; vt < 4; ++vt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v_row = v0 + vt * 16 + wmma_acc_row(i, half_w);
            dev_store_state1<StateBf16>(ssm_state, state_head_off + static_cast<size_t>(v_row) * D + d_col, state_reg[vt][i]);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)beta; (void)gate; (void)ssm_state; (void)o_out; (void)tokens;
    __builtin_trap();
#endif
}

// ============================================================================
// Kernel 2d: Phase 5B Ultra-Prefill 1-WMMA FP16 Chunked WY GDN + Fused Gated RMSNorm (C=32, V=128)
// Grid: (32 V-heads, n_seqs), Block: (32 lanes, 16 warps) = 512 threads.
// ============================================================================
template <bool StateBf16 = false>
__global__ __launch_bounds__(512, 1)
void gdn_recurrence_chunked_wmma_fast_c32_kernel(const float* __restrict__ q,
                                                 const float* __restrict__ k,
                                                 const float* __restrict__ v,
                                                 const float* __restrict__ beta,
                                                 const float* __restrict__ gate,
                                                 const float* __restrict__ ssm_norm,
                                                 const float* __restrict__ z,
                                                 int z_row_stride,
                                                 typename GdnStateStorage<StateBf16>::Elem* __restrict__ ssm_state,
                                                 float* __restrict__ out,
                                                 __half* __restrict__ out_f16_opt,
                                                 int tokens,
                                                 float eps) {
#if G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12
    constexpr int C = 32;
    constexpr int D = 128;
    constexpr float kAttnScale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    __shared__ GdnChunkSmemFastC32 smem;

    const int lane   = static_cast<int>(threadIdx.x); // 0..31
    const int warp   = static_cast<int>(threadIdx.y); // 0..15
    const int tid    = warp * 32 + lane;              // 0..511
    const int l16    = lane & 15;
    const int half_w = lane >> 4;

    const int h_v  = static_cast<int>(blockIdx.x); // 0..31
    const int seq  = static_cast<int>(blockIdx.y);
    const int h_qk = h_v & 15;                     // exact modulo sharing h_v % 16

    if (tid < D) {
        smem.ssm_norm[tid] = ssm_norm[tid];
    }

    const size_t state_head_off =
        (static_cast<size_t>(seq) * kGdnNumVHeads + static_cast<size_t>(h_v)) * (D * D);
    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens);

    // 16 warps partition S[128, 128] into 2 V-halves x 8 D-tiles -> 4 Float8 tiles/warp (32 VGPRs).
    const int d_warp     = warp & 7;      // 0..7
    const int v_base_reg = (warp >> 3) * 64; // 0 or 64
    const int d_col      = d_warp * 16 + l16;

    Float8 state_reg[4];
    {
        const auto* s_col = ssm_state + state_head_off + d_col;
#pragma unroll
        for (int vt = 0; vt < 4; ++vt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v_row = v_base_reg + vt * 16 + wmma_acc_row(i, half_w);
                state_reg[vt][i] = dev_load_state1<StateBf16>(s_col, static_cast<size_t>(v_row) * D);
            }
        }
    }

    // Tile coordinates for 16-warp [32, 128] operations (2 T-tiles x 8 V-tiles = 1 tile/warp).
    const int w_t_tile = (warp >> 3) * 16; // 0 or 16
    const int w_v_tile = (warp & 7) * 16;  // 0, 16, ..., 112
    const int w_v_col  = w_v_tile + l16;

    for (int t0 = 0; t0 < tokens; t0 += C) {
        const int valid = (tokens - t0 < C) ? (tokens - t0) : C;

        // 1a. Cooperatively stage unscaled Q and K [32, 128] into LDS (2 rows/warp, float4/lane).
#pragma unroll
        for (int r_iter = 0; r_iter < 2; ++r_iter) {
            const int t_loc = warp * 2 + r_iter;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t_loc < valid) {
                const size_t row = seq_tok_base + static_cast<size_t>(t0 + t_loc);
                const size_t qk_off = (row * kGdnNumKHeads + static_cast<size_t>(h_qk)) * D + lane * 4;
                qv = dev_load_f4(q + qk_off);
                kv = dev_load_f4(k + qk_off);
            }
            smem.q_or_uT.q.store_f4(t_loc, lane * 4, qv);
            smem.k.store_f4(t_loc, lane * 4, kv);
        }

        // 1b. Dump ALL 128x128 state -> smem.big.state in one pass (no half-staging barrier!).
#pragma unroll
        for (int vt = 0; vt < 4; ++vt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v_loc = v_base_reg + vt * 16 + wmma_acc_row(i, half_w);
                smem.big.state.store(v_loc, d_col, state_reg[vt][i]);
            }
        }

        // 1c. Warp 0 computes inclusive FP32 log-decay prefix scan, precomputes exp tables, & loads beta.
        if (warp == 0) {
            float g_val = 0.0f;
            float b_val = 0.0f;
            if (lane < valid) {
                const size_t bg_off = (seq_tok_base + static_cast<size_t>(t0 + lane)) * kGdnNumVHeads +
                                      static_cast<size_t>(h_v);
                g_val = gate[bg_off];
                b_val = beta[bg_off];
            }
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up(g_val, off, 32);
                if (lane >= off) g_val += prev;
            }
            const float g_end_w0 = __shfl(g_val, valid - 1, 32);
            smem.prefix[lane]     = g_val;
            smem.exp_prefix[lane] = __expf(g_val);
            smem.exp_dec[lane]    = (lane < valid) ? __expf(g_end_w0 - g_val) : 0.0f;
            smem.beta[lane]       = b_val;
        }
        __syncthreads();

        // 2a. ALL 16 warps compute Q @ S (-> base_reg) AND K @ S (-> delta_reg) in ONE fused K-loop
        //     (loads smem.big.state ONCE per K-step -> 2x less state LDS traffic & 2x WMMA ILP!).
        Float8 base_reg;
        Float8 delta_reg;
        {
            Float8 qs{};
            Float8 ks{};
#pragma unroll 2
            for (int kk = 0; kk < D; kk += 16) {
                const WmmaFrag sf = smem.big.state.load_frag(w_v_tile, kk, l16, half_w);
                const WmmaFrag qf = smem.q_or_uT.q.load_frag(w_t_tile, kk, l16, half_w);
                const WmmaFrag kf = smem.k.load_frag(w_t_tile, kk, l16, half_w);
                qs = wmma_mma(qf, sf, qs);
                ks = wmma_mma(kf, sf, ks);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = w_t_tile + wmma_acc_row(i, half_w);
                const float exp_p = smem.exp_prefix[t_loc];
                base_reg[i] = exp_p * qs[i];
                if (t_loc < valid) {
                    const size_t row = seq_tok_base + static_cast<size_t>(t0 + t_loc);
                    const float vv = v[(row * kGdnNumVHeads + static_cast<size_t>(h_v)) * D + w_v_col];
                    delta_reg[i] = smem.beta[t_loc] * (vv - exp_p * ks[i]);
                } else {
                    delta_reg[i] = 0.0f;
                }
            }
        }

        // 2b. Lower-triangular K @ K^T (warps 0..2 -> smem.lower) & Q @ K^T (warps 4..6 -> smem.p, warp 7 zeroes (0,1)).
        // No barrier needed before 2b: smem.lower & smem.p are disjoint from smem.big.state & smem.q_or_uT.q!
        if (warp < 3) {
            const int r_tile = (warp == 0) ? 0 : 16;
            const int c_tile = (warp == 2) ? 16 : 0;
            const Float8 kk = wmma_dot_1term<D>(Float8{}, smem.k, smem.k, r_tile, c_tile, l16, half_w);
            const int c_loc = c_tile + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = r_tile + wmma_acc_row(i, half_w);
                float val = 0.0f;
                if (r_loc < valid && c_loc < r_loc) {
                    val = smem.beta[r_loc] * __expf(smem.prefix[r_loc] - smem.prefix[c_loc]) * kk[i];
                }
                smem.lower[r_loc][c_loc] = val;
            }
        } else if (warp >= 4 && warp < 7) {
            const int ti = warp - 4;
            const int r_tile = (ti == 0) ? 0 : 16;
            const int c_tile = (ti == 2) ? 16 : 0;
            const Float8 qk = wmma_dot_1term<D>(Float8{}, smem.q_or_uT.q, smem.k, r_tile, c_tile, l16, half_w);
            const int c_loc = c_tile + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = r_tile + wmma_acc_row(i, half_w);
                float val = 0.0f;
                if (r_loc < valid && c_loc <= r_loc) {
                    val = __expf(smem.prefix[r_loc] - smem.prefix[c_loc]) * qk[i];
                }
                smem.p.store(r_loc, c_loc, val);
            }
        } else if (warp == 7) {
            // Zero strictly upper-right tile (0, 1) of smem.p so P @ U WMMA sees exact zeros.
            const int c_loc = 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.p.store(wmma_acc_row(i, half_w), c_loc, 0.0f);
            }
        }
        __syncthreads(); // smem.big.state and smem.q_or_uT.q are now 100% dead!

        // 3a. ALL 16 warps store delta_reg -> smem.big.step34.delta_T [128, 32].
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t_loc = w_t_tile + wmma_acc_row(i, half_w);
            smem.big.step34.delta_T.store(w_v_col, t_loc, delta_reg[i]);
        }

        // 3b. ALL 16 warps compute L = (I + A)^-1 via exact FP32 wave32 forward substitution
        // with balanced paired rows (warp, 31 - warp) -> 30 pivot iterations per warp!
        const int inv_rows[2] = {warp, 31 - warp};
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int row = inv_rows[ri];
            float x = (lane == row) ? 1.0f : ((lane < row) ? -smem.lower[row][lane] : 0.0f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl(x, pivot, 32);
                if (lane < pivot) {
                    x -= xp * smem.lower[pivot][lane];
                }
            }
            smem.big.step34.inv.store(row, lane, x);
        }
        __syncthreads();

        // 4. ALL 16 warps compute U = L @ delta (1 tile/warp, 2 WMMAs) -> u_T & u_dec_T!
        const float chunk_decay = smem.exp_prefix[valid - 1];
        {
            const Float8 u_tile = wmma_dot_1term<C>(Float8{}, smem.big.step34.inv, smem.big.step34.delta_T,
                                                    w_t_tile, w_v_tile, l16, half_w);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = w_t_tile + wmma_acc_row(i, half_w);
                const float uv = (t_loc < valid) ? u_tile[i] : 0.0f;
                smem.q_or_uT.u_T.store(w_v_col, t_loc, uv);
                smem.big.step34.u_dec_T.store(w_v_col, t_loc, uv * smem.exp_dec[t_loc]);
            }
        }
        __syncthreads(); // smem.big.step34.inv and delta_T are now 100% dead!

        // 5a. ALL 16 warps compute O = kAttnScale * (base_reg + P @ U) -> smem.big.step56.o_buf [32, 128]
        //     AND transpose smem.k [32, 128] -> smem.big.step56.k_T [128, 32] in parallel!
        {
            const Float8 pu = wmma_dot_1term<C>(base_reg, smem.p, smem.q_or_uT.u_T,
                                                w_t_tile, w_v_tile, l16, half_w);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t_loc = w_t_tile + wmma_acc_row(i, half_w);
                smem.big.step56.o_buf[t_loc][w_v_col] = pu[i] * kAttnScale;
            }
            for (int d_idx = warp; d_idx < D; d_idx += 16) {
                const int src_c = SwizFp16<C, D>::swiz_col(lane, d_idx);
                const int dst_c = SwizFp16<D, C>::swiz_col(d_idx, lane);
                smem.big.step56.k_T.data[d_idx][dst_c] = smem.k.data[lane][src_c];
            }
        }
        __syncthreads();

        // 5b. Fused sigmoid(z) Gated RMSNorm epilogue + optional FP16 emit (2 tokens/warp, 100% coalesced!).
        // Runs with zero barrier before Step 6 because o_buf is disjoint from u_dec_T & k_T!
        const float4 sn = dev_load_f4(&smem.ssm_norm[lane * 4]);
#pragma unroll
        for (int r_iter = 0; r_iter < 2; ++r_iter) {
            const int t_loc = warp * 2 + r_iter;
            if (t_loc < valid) {
                const float4 ov = dev_load_f4(&smem.big.step56.o_buf[t_loc][lane * 4]);
                const float total_sq = subwarp_reduce_sum<32>(dot4(ov, ov));
                const float inv_rms  = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
                const size_t row = seq_tok_base + static_cast<size_t>(t0 + t_loc);
                const float4 zv = dev_load_f4(
                    z + row * static_cast<size_t>(z_row_stride) +
                    static_cast<size_t>(h_v) * D + static_cast<size_t>(lane * 4));
                float4 res;
                res.x = (ov.x * inv_rms) * sn.x * dev_sigmoid(zv.x);
                res.y = (ov.y * inv_rms) * sn.y * dev_sigmoid(zv.y);
                res.z = (ov.z * inv_rms) * sn.z * dev_sigmoid(zv.z);
                res.w = (ov.w * inv_rms) * sn.w * dev_sigmoid(zv.w);
                const size_t out_off = (row * kGdnNumVHeads + static_cast<size_t>(h_v)) * D +
                                       static_cast<size_t>(lane * 4);
                if (out != nullptr) {
                    dev_store_f4(out + out_off, res);
                }
                if (out_f16_opt != nullptr) {
                    dev_store_u2(out_f16_opt + out_off, dev_pack_f4_to_u2(res));
                }
            }
        }

        // 6. State update: state_reg[0..3] = exp(g_end) * state_reg + U_dec_T @ K_T^T (ALL 16 warps!).
        //    Outer kk loop loads k_T ONCE per K-step across all 4 V-tiles (4x fewer k_T LDS loads!).
#pragma unroll
        for (int vt = 0; vt < 4; ++vt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                state_reg[vt][i] *= chunk_decay;
            }
        }
#pragma unroll
        for (int kk = 0; kk < C; kk += 16) {
            const WmmaFrag kf = smem.big.step56.k_T.load_frag(d_warp * 16, kk, l16, half_w);
#pragma unroll
            for (int vt = 0; vt < 4; ++vt) {
                const WmmaFrag uf = smem.big.step56.u_dec_T.load_frag(v_base_reg + vt * 16, kk, l16, half_w);
                state_reg[vt] = wmma_mma(uf, kf, state_reg[vt]);
            }
        }
        if (t0 + C < tokens) {
            __syncthreads();
        }
    }

    // Store final state_reg[0..3] back to global ssm_state [seq, h_v, 0..127, 0..127].
    {
        auto* s_col = ssm_state + state_head_off + d_col;
#pragma unroll
        for (int vt = 0; vt < 4; ++vt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v_row = v_base_reg + vt * 16 + wmma_acc_row(i, half_w);
                dev_store_state1<StateBf16>(s_col, static_cast<size_t>(v_row) * D, state_reg[vt][i]);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)beta; (void)gate; (void)ssm_norm; (void)z;
    (void)z_row_stride; (void)ssm_state; (void)out; (void)out_f16_opt; (void)tokens; (void)eps;
    __builtin_trap();
#endif
}

// ============================================================================
// Kernel 3: Fast Zero-LDS Float4 Gated RMSNorm with sigmoid(z) (qwen4exp.cpp:701-711)
// Grid: (32 V-heads, n_seqs * tokens), Block: 32 (1 wave32 per head, 4 elems/lane as float4).
// ============================================================================
__device__ __forceinline__ float exact_sum4_sq_no_fma(float4 ov) {
#pragma clang fp contract(off)
    const float sx = ov.x * ov.x;
    const float sy = ov.y * ov.y;
    const float sz = ov.z * ov.z;
    const float sw = ov.w * ov.w;
    return (sx + sy) + (sz + sw);
}

__global__ __launch_bounds__(32)
void gdn_gated_rmsnorm_128_kernel(const float* __restrict__ o,
                                  const float* __restrict__ ssm_norm,
                                  const float* __restrict__ z,
                                  int z_row_stride,
                                  float* __restrict__ out,
                                  __half* __restrict__ out_f16_opt,
                                  g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
                                  float eps) {
    const int h    = static_cast<int>(blockIdx.x); // 0..31
    const int row  = static_cast<int>(blockIdx.y); // 0..(n_seqs * tokens - 1)
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int j4   = lane * 4;

    const size_t o_off = (static_cast<size_t>(row) * kGdnNumVHeads + static_cast<size_t>(h)) *
                         kGdnHeadDim + static_cast<size_t>(j4);
    const float4 ov = dev_load_f4(o + o_off);

    // Exact B=1 gdn_step_fused_1launch_decode_kernel bottom-up reduction tree:
    //   4 standalone v_mul_f32 squares + v_add_f32 (no FMA contraction!) -> shfl 1,2,4,8,16.
    float total_sq = exact_sum4_sq_no_fma(ov);
    total_sq += __shfl_xor(total_sq, 1, 32);
    total_sq += __shfl_xor(total_sq, 2, 32);
    total_sq += __shfl_xor(total_sq, 4, 32);
    total_sq += __shfl_xor(total_sq, 8, 32);
    total_sq += __shfl_xor(total_sq, 16, 32);
    total_sq = __shfl(total_sq, 0, 32);
    const float inv_rms = rsqrtf(total_sq * (1.0f / 128.0f) + eps);

    const float4 sn = dev_load_f4(ssm_norm + j4);
    const float4 zv = dev_load_f4(z + static_cast<size_t>(row) * static_cast<size_t>(z_row_stride) +
                                  static_cast<size_t>(h) * kGdnHeadDim + static_cast<size_t>(j4));

    float4 res;
    res.x = __fmul_rn((ov.x * inv_rms) * sn.x, dev_sigmoid(zv.x));
    res.y = __fmul_rn((ov.y * inv_rms) * sn.y, dev_sigmoid(zv.y));
    res.z = __fmul_rn((ov.z * inv_rms) * sn.z, dev_sigmoid(zv.z));
    res.w = __fmul_rn((ov.w * inv_rms) * sn.w, dev_sigmoid(zv.w));
    if (out != nullptr) {
        dev_store_f4(out + o_off, res);
    }
    if (out_f16_opt != nullptr) {
        dev_store_u2(out_f16_opt + o_off, dev_pack_f4_to_u2(res));
    }
    if (out_q8_opt != nullptr) {
        // 32 lanes = 4 blocks of 32 floats (8 lanes per block, 4 floats/lane)
        const int blk_in_head = lane >> 3; // 0..3
        const int sub8        = lane & 7;  // 0..7
        float amax = fmaxf(fmaxf(fabsf(res.x), fabsf(res.y)), fmaxf(fabsf(res.z), fabsf(res.w)));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = __float2int_rn(res.x * id);
        const int q1 = __float2int_rn(res.y * id);
        const int q2 = __float2int_rn(res.z * id);
        const int q3 = __float2int_rn(res.w * id);
        const uint32_t packed =
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
        const size_t blk_idx = static_cast<size_t>(row) * (kGdnInnerSize >> 5) +
                               static_cast<size_t>(h) * 4u + static_cast<size_t>(blk_in_head);
        g4::quant::BlockQ8_1& out_b = out_q8_opt[blk_idx];
        __builtin_memcpy(out_b.qs + sub8 * 4, &packed, sizeof(uint32_t));
        int sum_q = q0 + q1 + q2 + q3;
        sum_q += __shfl_xor(sum_q, 4, 32);
        sum_q += __shfl_xor(sum_q, 2, 32);
        sum_q += __shfl_xor(sum_q, 1, 32);
        if (sub8 == 0) {
            const __half dh = __float2half(d);
            const __half sh = __float2half(d * static_cast<float>(sum_q));
            __builtin_memcpy(&out_b.d, &dh, sizeof(uint16_t));
            __builtin_memcpy(&out_b.s, &sh, sizeof(uint16_t));
        }
    }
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
    if (tokens == 1) {
        hipLaunchKernelGGL((gdn_conv1d_silu_l2norm_prep_decode_kernel<false>),
                           dim3(64u, static_cast<unsigned>(n_seqs)),
                           dim3(32u), 0, stream,
                           qkv_mixed, qkv_row_stride, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                           conv_state, q_out, k_out, v_out, beta_out, gate_out,
                           nullptr, nullptr, eps);
        hip_check(hipGetLastError(), "gdn_conv1d_silu_l2norm_prep_decode");
    } else {
        const unsigned t_blocks = static_cast<unsigned>((tokens + 3) / 4);
        hipLaunchKernelGGL((gdn_conv1d_silu_l2norm_prep_prefill_kernel<false>),
                           dim3(64u, t_blocks, static_cast<unsigned>(n_seqs)),
                           dim3(32u, 4u), 0, stream,
                           qkv_mixed, qkv_row_stride, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                           conv_state, q_out, k_out, v_out, beta_out, gate_out, tokens, eps);
        hip_check(hipGetLastError(), "gdn_conv1d_silu_l2norm_prep_prefill");
        hipLaunchKernelGGL(gdn_conv_state_update_prefill_kernel,
                           dim3(16u, static_cast<unsigned>(n_seqs)),
                           dim3(128u), 0, stream,
                           qkv_mixed, qkv_row_stride, conv_state, tokens);
        hip_check(hipGetLastError(), "gdn_conv_state_update_prefill");
    }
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
                    hipStream_t stream,
                    uint16_t* ssm_state_bf16) {
    if (n_seqs <= 0 || tokens <= 0) return;
    if (tokens >= 32 && g4::gpu_arch::is_supported_wmma_arch()) {
        if (ssm_state_bf16 != nullptr) {
            hipLaunchKernelGGL((gdn_recurrence_chunked_wmma_kernel<true>),
                               dim3(static_cast<unsigned>(kGdnNumVHeads * 2),
                                    static_cast<unsigned>(n_seqs)),
                               dim3(32u, 8u), 0, stream,
                               q, k, v, beta, gate, ssm_state_bf16, o_out, tokens);
        } else {
            hipLaunchKernelGGL((gdn_recurrence_chunked_wmma_kernel<false>),
                               dim3(static_cast<unsigned>(kGdnNumVHeads * 2),
                                    static_cast<unsigned>(n_seqs)),
                               dim3(32u, 8u), 0, stream,
                               q, k, v, beta, gate, ssm_state_inplace, o_out, tokens);
        }
        hip_check(hipGetLastError(), "gdn_recurrence_chunked_wmma");
        return;
    }
    if (ssm_state_bf16 != nullptr) {
        hipLaunchKernelGGL((gdn_recurrence_128_kernel<true>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads),
                                static_cast<unsigned>(n_seqs),
                                8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           q, k, v, beta, gate, ssm_state_bf16, o_out, tokens);
    } else {
        hipLaunchKernelGGL((gdn_recurrence_128_kernel<false>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads),
                                static_cast<unsigned>(n_seqs),
                                8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           q, k, v, beta, gate, ssm_state_inplace, o_out, tokens);
    }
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
                       hipStream_t stream,
                       __half* out_f16_opt,
                       g4::quant::BlockQ8_1* out_q8_opt) {
    if (n_seqs <= 0 || tokens <= 0) return;
    if (z_row_stride < kGdnInnerSize) {
        throw std::invalid_argument("gdn_gated_rmsnorm: z_row_stride < 4096");
    }
    const unsigned total_rows = static_cast<unsigned>(n_seqs) * static_cast<unsigned>(tokens);
    hipLaunchKernelGGL(gdn_gated_rmsnorm_128_kernel,
                       dim3(static_cast<unsigned>(kGdnNumVHeads), total_rows),
                       dim3(32u), 0, stream,
                       o, ssm_norm, z, z_row_stride, out, out_f16_opt, out_q8_opt, eps);
    hip_check(hipGetLastError(), "gdn_gated_rmsnorm");
}

void gdn_verify_step_readonly(const float* qkvz,
                              const float* ba_raw,
                              const float* ssm_conv1d,
                              const float* ssm_a,
                              const float* ssm_dt_bias,
                              const float* ssm_norm,
                              const float* conv_state_readonly,
                              const float* ssm_state_readonly,
                              const uint16_t* ssm_state_bf16_readonly,
                              float* layer_stash_out,
                              float* q_scratch,
                              float* o_scratch,
                              float* out,
                              g4::quant::BlockQ8_1* out_q8_opt,
                              int tokens,
                              float eps,
                              hipStream_t stream,
                              __half* out_f16_opt) {
    if (tokens <= 0) return;
    if (tokens > kGdnVerifyMaxBatch) {
        throw std::invalid_argument("gdn_verify_step_readonly: tokens > kGdnVerifyMaxBatch");
    }
    float* qkv_stash  = layer_stash_out;
    float* k_stash    = qkv_stash + kGdnVerifyStashQkvFloats;
    float* v_stash    = k_stash + kGdnVerifyStashKFloats;
    float* beta_stash = v_stash + kGdnVerifyStashVFloats;
    float* gate_stash = beta_stash + kGdnVerifyStashBetaFloats;

    // 1. Read-only conv1d + SiLU + L2-norm + stash qkv_mixed/k/v/beta/gate (conv_state untouched!)
    hipLaunchKernelGGL((gdn_conv1d_silu_l2norm_prep_prefill_kernel<false>),
                       dim3(64u, static_cast<unsigned>((tokens + 3) / 4), 1u),
                       dim3(32u, 4u, 1u), 0, stream,
                       qkvz, kGdnQkvzDim, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                       conv_state_readonly, q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                       tokens, eps, qkv_stash);
    hip_check(hipGetLastError(), "gdn_verify_prep_readonly");

    // 2. Read-only recurrence (WriteBackState=false -> ssm_state untouched!)
    if (ssm_state_bf16_readonly != nullptr) {
        hipLaunchKernelGGL((gdn_recurrence_128_kernel<true, false>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), 1u, 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                           const_cast<uint16_t*>(ssm_state_bf16_readonly), o_scratch, tokens);
    } else {
        hipLaunchKernelGGL((gdn_recurrence_128_kernel<false, false>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), 1u, 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                           const_cast<float*>(ssm_state_readonly), o_scratch, tokens);
    }
    hip_check(hipGetLastError(), "gdn_verify_recurrence_readonly");

    // 3. Fused Gated RMSNorm (+ optional FP16 / BlockQ8_1 emission!)
    gdn_gated_rmsnorm(o_scratch, ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                      out, 1, tokens, eps, stream, out_f16_opt, out_q8_opt);
}

void gdn_commit_all_layers_device(float* ssm_state_base,
                                  uint16_t* ssm_state_bf16_base,
                                  size_t ssm_layer_stride_elems,
                                  float* conv_state_base,
                                  size_t conv_layer_stride_floats,
                                  const float* d_all_layers_stash,
                                  const int32_t* d_n_accept,
                                  int num_layers,
                                  int verify_tokens,
                                  hipStream_t stream) {
    if (num_layers <= 0 || verify_tokens <= 0) return;
    if (ssm_state_bf16_base != nullptr) {
        hipLaunchKernelGGL((gdn_commit_ssm_all_layers_kernel<true>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(num_layers), 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           ssm_state_bf16_base, ssm_layer_stride_elems,
                           d_all_layers_stash, d_n_accept, verify_tokens);
    } else {
        hipLaunchKernelGGL((gdn_commit_ssm_all_layers_kernel<false>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(num_layers), 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           ssm_state_base, ssm_layer_stride_elems,
                           d_all_layers_stash, d_n_accept, verify_tokens);
    }
    hip_check(hipGetLastError(), "gdn_commit_ssm_all_layers");

    hipLaunchKernelGGL(gdn_commit_conv_all_layers_kernel,
                       dim3(16u, static_cast<unsigned>(num_layers)),
                       dim3(128u), 0, stream,
                       conv_state_base, conv_layer_stride_floats,
                       d_all_layers_stash, d_n_accept, verify_tokens);
    hip_check(hipGetLastError(), "gdn_commit_conv_all_layers");
}

void gdn_recurrence_chunked_wmma_fast_f16(const float* q,
                                         const float* k,
                                         const float* v,
                                         const float* beta,
                                         const float* gate,
                                         const float* ssm_norm,
                                         const float* z,
                                         int z_row_stride,
                                         float* ssm_state_inplace,
                                         float* out,
                                         __half* out_f16_opt,
                                         int n_seqs,
                                         int tokens,
                                         float eps,
                                         hipStream_t stream,
                                         uint16_t* ssm_state_bf16) {
    if (n_seqs <= 0 || tokens <= 0) return;
    if (z_row_stride < kGdnInnerSize) {
        throw std::invalid_argument("gdn_recurrence_chunked_wmma_fast_f16: z_row_stride < 4096");
    }
    if (!g4::gpu_arch::is_supported_wmma_arch()) {
        throw std::runtime_error("gdn_recurrence_chunked_wmma_fast_f16: requires gfx1100 or gfx1201 WMMA arch");
    }
    if (ssm_state_bf16 != nullptr) {
        hipLaunchKernelGGL((gdn_recurrence_chunked_wmma_fast_c32_kernel<true>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(n_seqs)),
                           dim3(32u, 16u), 0, stream,
                           q, k, v, beta, gate, ssm_norm, z, z_row_stride,
                           ssm_state_bf16, out, out_f16_opt, tokens, eps);
    } else {
        hipLaunchKernelGGL((gdn_recurrence_chunked_wmma_fast_c32_kernel<false>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(n_seqs)),
                           dim3(32u, 16u), 0, stream,
                           q, k, v, beta, gate, ssm_norm, z, z_row_stride,
                           ssm_state_inplace, out, out_f16_opt, tokens, eps);
    }
    hip_check(hipGetLastError(), "gdn_recurrence_chunked_wmma_fast_c32");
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
                      hipStream_t stream,
                      uint16_t* ssm_state_bf16,
                      __half* out_f16_opt) {
    if (n_seqs <= 0 || tokens <= 0) return;
    uint16_t* state_bf16 = (ssm_state_bf16 != nullptr) ? ssm_state_bf16 : scratch.ssm_state_bf16;
    __half* eff_out_f16 = (out_f16_opt != nullptr) ? out_f16_opt : scratch.out_f16_opt;

    // Phase 4C 1-launch fused decode fast path (T == 1 with head_sq + head_done + qk_done scratch):
    //   Single kernel launch performs conv1d+SiLU+L2norm+beta/gate + single-pass S[32,128,128]
    //   recurrence + sigmoid(z) gated RMSNorm + optional FP16/BlockQ8_1 + WAR-free conv_state shift!
    if (tokens == 1 && scratch.head_sq != nullptr && scratch.head_done != nullptr &&
        scratch.qk_done != nullptr) {
        auto launch_1l = [&]<bool BF16, bool EF16>(auto* state_ptr) {
            hipLaunchKernelGGL((gdn_step_fused_1launch_decode_kernel<BF16, false, EF16>),
                               dim3(static_cast<unsigned>(kGdnNumVHeads),
                                    static_cast<unsigned>(n_seqs),
                                    8u),
                               dim3(32u, 4u, 1u), 0, stream,
                               qkvz, kGdnQkvzDim, ba_raw,
                               ssm_conv1d, ssm_a, ssm_dt_bias, ssm_norm,
                               conv_state_inplace, state_ptr,
                               scratch.o, scratch.head_sq, scratch.head_done, scratch.qk_done,
                               out, scratch.out_q8, eps,
                               size_t(3u) * kGdnConvChannels,
                               static_cast<size_t>(kGdnNumVHeads) * kGdnHeadDim * kGdnHeadDim,
                               static_cast<const uint32_t*>(nullptr),
                               eff_out_f16);
        };
        if (state_bf16 != nullptr) {
            if (eff_out_f16 != nullptr) launch_1l.template operator()<true, true>(state_bf16);
            else                        launch_1l.template operator()<true, false>(state_bf16);
        } else {
            if (eff_out_f16 != nullptr) launch_1l.template operator()<false, true>(ssm_state_inplace);
            else                        launch_1l.template operator()<false, false>(ssm_state_inplace);
        }
        hip_check(hipGetLastError(), "gdn_step_fused_1launch_decode");
        return;
    }

    // 2-kernel fused decode fast path (T == 1 with head_sq/head_done sync scratch):
    //   Kernel A: zero-LDS float4 conv1d + SiLU + Q/K L2 norm + beta/gate + sync zeroing
    //   Kernel B: single-pass S[32,128,128] recurrence + fused sigmoid(z) gated RMSNorm + optional FP16/BlockQ8_1
    if (tokens == 1 && scratch.head_sq != nullptr && scratch.head_done != nullptr) {
        hipLaunchKernelGGL((gdn_conv1d_silu_l2norm_prep_decode_kernel<false>),
                           dim3(64u, static_cast<unsigned>(n_seqs)),
                           dim3(32u), 0, stream,
                           qkvz, kGdnQkvzDim, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                           conv_state_inplace, scratch.q, scratch.k, scratch.v,
                           scratch.beta, scratch.gate,
                           scratch.head_sq, scratch.head_done, eps);
        hip_check(hipGetLastError(), "gdn_conv1d_silu_l2norm_prep_decode_fused");

        auto launch_2k = [&]<bool BF16, bool EF16>(auto* state_ptr) {
            hipLaunchKernelGGL((gdn_recurrence_fused_norm_decode_kernel<BF16, false, EF16>),
                               dim3(static_cast<unsigned>(kGdnNumVHeads),
                                    static_cast<unsigned>(n_seqs),
                                    8u),
                               dim3(32u, 4u, 1u), 0, stream,
                               scratch.q, scratch.k, scratch.v,
                               scratch.beta, scratch.gate,
                               ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                               state_ptr, scratch.o,
                               scratch.head_sq, scratch.head_done,
                               out, scratch.out_q8, eps,
                               static_cast<size_t>(kGdnNumVHeads) * kGdnHeadDim * kGdnHeadDim,
                               static_cast<const uint32_t*>(nullptr),
                               eff_out_f16);
        };
        if (state_bf16 != nullptr) {
            if (eff_out_f16 != nullptr) launch_2k.template operator()<true, true>(state_bf16);
            else                        launch_2k.template operator()<true, false>(state_bf16);
        } else {
            if (eff_out_f16 != nullptr) launch_2k.template operator()<false, true>(ssm_state_inplace);
            else                        launch_2k.template operator()<false, false>(ssm_state_inplace);
        }
        hip_check(hipGetLastError(), "gdn_recurrence_fused_norm_decode");
        return;
    }

    // 1. Fused beta/gate + causal conv1d + SiLU + Q/K L2 norm + Q/K/V split (2D-parallel for T > 1).
    gdn_conv1d_silu_l2norm_prep(qkvz, kGdnQkvzDim, ba_raw,
                                ssm_conv1d, ssm_a, ssm_dt_bias,
                                conv_state_inplace,
                                scratch.q, scratch.k, scratch.v,
                                scratch.beta, scratch.gate,
                                n_seqs, tokens, eps, stream);

    // Phase 5B Ultra-Prefill fast path: 1-WMMA FP16 WY + fused sigmoid(z) Gated RMSNorm + optional FP16 emit.
    if (tokens >= 32 && scratch.fast_f16_wmma && g4::gpu_arch::is_supported_wmma_arch()) {
        gdn_recurrence_chunked_wmma_fast_f16(scratch.q, scratch.k, scratch.v,
                                             scratch.beta, scratch.gate,
                                             ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                                             ssm_state_inplace, out, eff_out_f16,
                                             n_seqs, tokens, eps, stream, state_bf16);
        if (scratch.out_q8 != nullptr && out != nullptr) {
            g4::quant::quant_q8_1_vec(out, scratch.out_q8, n_seqs * tokens, kGdnInnerSize, stream);
        }
        return;
    }

    // 2. Single-pass S[32,128,128] recurrence (chunked WY WMMA for T >= 32, register-resident for T < 32).
    gdn_recurrence(scratch.q, scratch.k, scratch.v,
                   scratch.beta, scratch.gate,
                   ssm_state_inplace, scratch.o,
                   n_seqs, tokens, stream, state_bf16);

    // 3. Zero-LDS float4 Gated RMSNorm with sigmoid(z), reading z directly at qkvz + 8192 (stride 12288).
    gdn_gated_rmsnorm(scratch.o, ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                      out, n_seqs, tokens, eps, stream, eff_out_f16);

    if (scratch.out_q8 != nullptr && out != nullptr) {
        g4::quant::quant_q8_1_vec(out, scratch.out_q8, n_seqs * tokens, kGdnInnerSize, stream);
    }
}

void gdn_step_forward_batch_sessions(const float* qkvz,
                                     const float* ba_raw,
                                     const float* ssm_conv1d,
                                     const float* ssm_a,
                                     const float* ssm_dt_bias,
                                     const float* ssm_norm,
                                     float* conv_state_layer_base,
                                     size_t conv_session_stride_floats,
                                     float* ssm_state_layer_base,
                                     uint16_t* ssm_state_bf16_layer_base,
                                     size_t ssm_session_stride_elems,
                                     const uint32_t* d_sess_ids,
                                     float* out,
                                     const GdnStepScratch& scratch,
                                     int n_seqs,
                                     float eps,
                                     hipStream_t stream,
                                     __half* out_f16_opt) {
    if (n_seqs <= 0) return;
    __half* eff_out_f16 = (out_f16_opt != nullptr) ? out_f16_opt : scratch.out_f16_opt;
    if (!d_sess_ids || !qkvz || !ba_raw || !conv_state_layer_base || (!out && !eff_out_f16) ||
        (!ssm_state_layer_base && !ssm_state_bf16_layer_base)) {
        throw std::invalid_argument("gdn_step_forward_batch_sessions: null pointer");
    }

    // 1. Preferred 1-launch fused multi-session decode path (100% bit-exact with B=1 1-launch!).
    if (scratch.head_sq != nullptr && scratch.head_done != nullptr && scratch.qk_done != nullptr) {
        auto launch_1l = [&]<bool BF16, bool EF16>(auto* state_ptr) {
            hipLaunchKernelGGL((gdn_step_fused_1launch_decode_kernel<BF16, true, EF16>),
                               dim3(static_cast<unsigned>(kGdnNumVHeads),
                                    static_cast<unsigned>(n_seqs),
                                    8u),
                               dim3(32u, 4u, 1u), 0, stream,
                               qkvz, kGdnQkvzDim, ba_raw,
                               ssm_conv1d, ssm_a, ssm_dt_bias, ssm_norm,
                               conv_state_layer_base, state_ptr,
                               scratch.o, scratch.head_sq, scratch.head_done, scratch.qk_done,
                               out, scratch.out_q8, eps,
                               conv_session_stride_floats, ssm_session_stride_elems, d_sess_ids,
                               eff_out_f16);
        };
        if (ssm_state_bf16_layer_base != nullptr) {
            if (eff_out_f16 != nullptr) launch_1l.template operator()<true, true>(ssm_state_bf16_layer_base);
            else                        launch_1l.template operator()<true, false>(ssm_state_bf16_layer_base);
        } else {
            if (eff_out_f16 != nullptr) launch_1l.template operator()<false, true>(ssm_state_layer_base);
            else                        launch_1l.template operator()<false, false>(ssm_state_layer_base);
        }
        hip_check(hipGetLastError(), "gdn_step_forward_batch_sessions_1launch");
        return;
    }

    // 2. Fallback 2-launch / 3-launch multi-session decode path when qk_done is omitted.
    hipLaunchKernelGGL((gdn_conv1d_silu_l2norm_prep_decode_kernel<true>),
                       dim3(64u, static_cast<unsigned>(n_seqs)),
                       dim3(32u), 0, stream,
                       qkvz, kGdnQkvzDim, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                       conv_state_layer_base, scratch.q, scratch.k, scratch.v,
                       scratch.beta, scratch.gate,
                       scratch.head_sq, scratch.head_done, eps,
                       conv_session_stride_floats, d_sess_ids);
    hip_check(hipGetLastError(), "gdn_step_forward_batch_sessions_prep");

    if (scratch.head_sq != nullptr && scratch.head_done != nullptr) {
        auto launch_2k = [&]<bool BF16, bool EF16>(auto* state_ptr) {
            hipLaunchKernelGGL((gdn_recurrence_fused_norm_decode_kernel<BF16, true, EF16>),
                               dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(n_seqs), 8u),
                               dim3(32u, 4u, 1u), 0, stream,
                               scratch.q, scratch.k, scratch.v, scratch.beta, scratch.gate,
                               ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                               state_ptr, scratch.o,
                               scratch.head_sq, scratch.head_done, out, scratch.out_q8, eps,
                               ssm_session_stride_elems, d_sess_ids, eff_out_f16);
        };
        if (ssm_state_bf16_layer_base != nullptr) {
            if (eff_out_f16 != nullptr) launch_2k.template operator()<true, true>(ssm_state_bf16_layer_base);
            else                        launch_2k.template operator()<true, false>(ssm_state_bf16_layer_base);
        } else {
            if (eff_out_f16 != nullptr) launch_2k.template operator()<false, true>(ssm_state_layer_base);
            else                        launch_2k.template operator()<false, false>(ssm_state_layer_base);
        }
        hip_check(hipGetLastError(), "gdn_step_forward_batch_sessions_fused_rec");
        return;
    }

    if (ssm_state_bf16_layer_base != nullptr) {
        hipLaunchKernelGGL((gdn_recurrence_128_kernel<true, true, true>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(n_seqs), 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           scratch.q, scratch.k, scratch.v, scratch.beta, scratch.gate,
                           ssm_state_bf16_layer_base, scratch.o, 1,
                           ssm_session_stride_elems, d_sess_ids);
    } else {
        hipLaunchKernelGGL((gdn_recurrence_128_kernel<false, true, true>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(n_seqs), 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           scratch.q, scratch.k, scratch.v, scratch.beta, scratch.gate,
                           ssm_state_layer_base, scratch.o, 1,
                           ssm_session_stride_elems, d_sess_ids);
    }
    hip_check(hipGetLastError(), "gdn_step_forward_batch_sessions_rec");
    gdn_gated_rmsnorm(scratch.o, ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                      out, n_seqs, 1, eps, stream, eff_out_f16, scratch.out_q8);
}

void gdn_verify_step_readonly_batch_sessions(const float* qkvz,
                                             const float* ba_raw,
                                             const float* ssm_conv1d,
                                             const float* ssm_a,
                                             const float* ssm_dt_bias,
                                             const float* ssm_norm,
                                             const float* conv_state_layer_base,
                                             size_t conv_session_stride_floats,
                                             const float* ssm_state_layer_base,
                                             const uint16_t* ssm_state_bf16_layer_base,
                                             size_t ssm_session_stride_elems,
                                             const uint32_t* d_sess_ids,
                                             float* layer_stash_out,
                                             int stash_stride_tokens,
                                             float* q_scratch,
                                             float* o_scratch,
                                             float* out,
                                             g4::quant::BlockQ8_1* out_q8_opt,
                                             int n_seqs,
                                             int tokens_per_seq,
                                             float eps,
                                             hipStream_t stream,
                                             __half* out_f16_opt) {
    if (n_seqs <= 0 || tokens_per_seq <= 0) return;
    if (stash_stride_tokens < n_seqs * tokens_per_seq) {
        throw std::invalid_argument("gdn_verify_step_readonly_batch_sessions: stash_stride_tokens < n_seqs * tokens_per_seq");
    }
    if (!d_sess_ids || !layer_stash_out || !q_scratch || !o_scratch || (!out && !out_f16_opt) ||
        !conv_state_layer_base || (!ssm_state_layer_base && !ssm_state_bf16_layer_base)) {
        throw std::invalid_argument("gdn_verify_step_readonly_batch_sessions: null pointer");
    }

    const size_t st   = static_cast<size_t>(stash_stride_tokens);
    float* qkv_stash  = layer_stash_out;
    float* k_stash    = qkv_stash  + st * kGdnConvChannels;
    float* v_stash    = k_stash    + st * (kGdnNumKHeads * kGdnHeadDim);
    float* beta_stash = v_stash    + st * (kGdnNumVHeads * kGdnHeadDim);
    float* gate_stash = beta_stash + st * kGdnNumVHeads;

    // 1. Read-only 2D-parallel conv1d + SiLU + L2-norm + stash across all n_seqs sessions.
    hipLaunchKernelGGL((gdn_conv1d_silu_l2norm_prep_prefill_kernel<true>),
                       dim3(64u, static_cast<unsigned>((tokens_per_seq + 3) / 4), static_cast<unsigned>(n_seqs)),
                       dim3(32u, 4u, 1u), 0, stream,
                       qkvz, kGdnQkvzDim, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                       conv_state_layer_base, q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                       tokens_per_seq, eps, qkv_stash, conv_session_stride_floats, d_sess_ids);
    hip_check(hipGetLastError(), "gdn_verify_prep_readonly_batch_sessions");

    // 2. Read-only recurrence across all n_seqs sessions (WriteBackState=false!).
    if (ssm_state_bf16_layer_base != nullptr) {
        hipLaunchKernelGGL((gdn_recurrence_128_kernel<true, false, true>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(n_seqs), 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                           const_cast<uint16_t*>(ssm_state_bf16_layer_base), o_scratch,
                           tokens_per_seq, ssm_session_stride_elems, d_sess_ids);
    } else {
        hipLaunchKernelGGL((gdn_recurrence_128_kernel<false, false, true>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(n_seqs), 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                           const_cast<float*>(ssm_state_layer_base), o_scratch,
                           tokens_per_seq, ssm_session_stride_elems, d_sess_ids);
    }
    hip_check(hipGetLastError(), "gdn_verify_recurrence_readonly_batch_sessions");

    // 3. Fused Gated RMSNorm (+ optional FP16 / BlockQ8_1 emission) across all n_seqs * tokens_per_seq rows.
    gdn_gated_rmsnorm(o_scratch, ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                      out, n_seqs, tokens_per_seq, eps, stream, out_f16_opt, out_q8_opt);
}

void gdn_commit_all_layers_device_batch_sessions(float* ssm_state_base,
                                                 uint16_t* ssm_state_bf16_base,
                                                 size_t ssm_layer_stride_elems,
                                                 size_t ssm_session_stride_elems,
                                                 float* conv_state_base,
                                                 size_t conv_layer_stride_floats,
                                                 size_t conv_session_stride_floats,
                                                 const uint32_t* d_sess_ids,
                                                 const float* d_all_layers_stash,
                                                 size_t stash_layer_stride_floats,
                                                 int stash_stride_tokens,
                                                 const int32_t* d_n_accept,
                                                 int num_layers,
                                                 int n_seqs,
                                                 int verify_tokens_per_seq,
                                                 hipStream_t stream) {
    if (num_layers <= 0 || n_seqs <= 0 || verify_tokens_per_seq <= 0) return;
    if (stash_stride_tokens < n_seqs * verify_tokens_per_seq) {
        throw std::invalid_argument("gdn_commit_all_layers_device_batch_sessions: stash_stride_tokens too small");
    }
    const unsigned ly_seqs = static_cast<unsigned>(num_layers) * static_cast<unsigned>(n_seqs);
    if (ssm_state_bf16_base != nullptr) {
        hipLaunchKernelGGL((gdn_commit_ssm_all_layers_batch_sessions_kernel<true>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), ly_seqs, 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           ssm_state_bf16_base, ssm_layer_stride_elems, ssm_session_stride_elems,
                           d_sess_ids, d_all_layers_stash, stash_layer_stride_floats,
                           stash_stride_tokens, d_n_accept, n_seqs, verify_tokens_per_seq);
    } else {
        hipLaunchKernelGGL((gdn_commit_ssm_all_layers_batch_sessions_kernel<false>),
                           dim3(static_cast<unsigned>(kGdnNumVHeads), ly_seqs, 8u),
                           dim3(32u, 4u, 1u), 0, stream,
                           ssm_state_base, ssm_layer_stride_elems, ssm_session_stride_elems,
                           d_sess_ids, d_all_layers_stash, stash_layer_stride_floats,
                           stash_stride_tokens, d_n_accept, n_seqs, verify_tokens_per_seq);
    }
    hip_check(hipGetLastError(), "gdn_commit_ssm_all_layers_batch_sessions");

    hipLaunchKernelGGL(gdn_commit_conv_all_layers_batch_sessions_kernel,
                       dim3(16u, ly_seqs), dim3(128u), 0, stream,
                       conv_state_base, conv_layer_stride_floats, conv_session_stride_floats,
                       d_sess_ids, d_all_layers_stash, stash_layer_stride_floats,
                       d_n_accept, n_seqs, verify_tokens_per_seq);
    hip_check(hipGetLastError(), "gdn_commit_conv_all_layers_batch_sessions");
}

int compute_gdn_tree_slots(const int32_t* parent,
                           int num_nodes,
                           int32_t* out_save_slot,
                           int32_t* out_load_slot) {
    if (num_nodes <= 0) return 0;
    if (num_nodes > kTreeVerifyMaxNodes) {
        throw std::invalid_argument("compute_gdn_tree_slots: num_nodes > kTreeVerifyMaxNodes");
    }
    if (!parent || !out_save_slot || !out_load_slot) {
        throw std::invalid_argument("compute_gdn_tree_slots: null pointer");
    }

    int32_t last_child[kTreeVerifyMaxNodes];
    int32_t node_slot[kTreeVerifyMaxNodes];
    for (int i = 0; i < num_nodes; ++i) {
        last_child[i] = -1;
        node_slot[i]  = -1;
    }
    for (int i = 0; i < num_nodes; ++i) {
        const int32_t p = parent[i];
        if (p < -1 || p >= i) {
            throw std::invalid_argument(
                "compute_gdn_tree_slots: parent must be topologically sorted (-1 <= parent[i] < i)");
        }
        if (p >= 0) {
            last_child[p] = i;
        }
    }

    uint32_t free_mask = ~0u;
    int peak_slots     = 0;
    for (int i = 0; i < num_nodes; ++i) {
        int32_t lslot = -1;
        const int32_t p = parent[i];
        if (p >= 0) {
            const int32_t ps = node_slot[p];
            if (p != i - 1) {
                lslot = ps;
            }
            if (i == last_child[p] && ps >= 0) {
                free_mask |= (1u << static_cast<uint32_t>(ps));
            }
        }
        out_load_slot[i] = lslot;

        int32_t sslot = -1;
        if (last_child[i] > i + 1) {
            const int bit = __builtin_ctz(free_mask);
            free_mask &= ~(1u << static_cast<uint32_t>(bit));
            sslot        = static_cast<int32_t>(bit);
            node_slot[i] = sslot;
            if (bit + 1 > peak_slots) {
                peak_slots = bit + 1;
            }
        }
        out_save_slot[i] = sslot;
    }
    return peak_slots;
}

void gdn_verify_step_readonly_tree(const float* qkvz,
                                   const float* ba_raw,
                                   const float* ssm_conv1d,
                                   const float* ssm_a,
                                   const float* ssm_dt_bias,
                                   const float* ssm_norm,
                                   const float* conv_state_layer_base,
                                   size_t conv_session_stride_floats,
                                   const float* ssm_state_layer_base,
                                   const uint16_t* ssm_state_bf16_layer_base,
                                   size_t ssm_session_stride_elems,
                                   const uint32_t* d_sess_ids,
                                   const int32_t* d_parent,
                                   const int32_t* d_save_slot,
                                   const int32_t* d_load_slot,
                                   int tree_stride,
                                   float* d_branch_scratch,
                                   int max_branch_slots,
                                   float* layer_stash_out,
                                   int stash_stride_tokens,
                                   float* q_scratch,
                                   float* o_scratch,
                                   float* out,
                                   g4::quant::BlockQ8_1* out_q8_opt,
                                   int n_seqs,
                                   int tokens_per_seq,
                                   float eps,
                                   hipStream_t stream,
                                   __half* out_f16_opt) {
    if (n_seqs <= 0 || tokens_per_seq <= 0) return;
    if (tokens_per_seq > kTreeVerifyMaxNodes) {
        throw std::invalid_argument("gdn_verify_step_readonly_tree: tokens_per_seq > kTreeVerifyMaxNodes");
    }
    if (tree_stride < tokens_per_seq) {
        throw std::invalid_argument("gdn_verify_step_readonly_tree: tree_stride < tokens_per_seq");
    }
    if (max_branch_slots < 0) {
        throw std::invalid_argument("gdn_verify_step_readonly_tree: max_branch_slots < 0");
    }
    if (max_branch_slots > 0 && !d_branch_scratch) {
        throw std::invalid_argument("gdn_verify_step_readonly_tree: null d_branch_scratch with max_branch_slots > 0");
    }
    if (stash_stride_tokens < n_seqs * tokens_per_seq) {
        throw std::invalid_argument("gdn_verify_step_readonly_tree: stash_stride_tokens < n_seqs * tokens_per_seq");
    }
    if (!qkvz || !ba_raw || !ssm_conv1d || !ssm_a || !ssm_dt_bias || !ssm_norm ||
        !conv_state_layer_base || (!ssm_state_layer_base && !ssm_state_bf16_layer_base) ||
        !d_parent || !layer_stash_out || !q_scratch || !o_scratch || (!out && !out_f16_opt)) {
        throw std::invalid_argument("gdn_verify_step_readonly_tree: null pointer");
    }

    const size_t st   = static_cast<size_t>(stash_stride_tokens);
    float* qkv_stash  = layer_stash_out;
    float* k_stash    = qkv_stash  + st * kGdnConvChannels;
    float* v_stash    = k_stash    + st * (kGdnNumKHeads * kGdnHeadDim);
    float* beta_stash = v_stash    + st * (kGdnNumVHeads * kGdnHeadDim);
    float* gate_stash = beta_stash + st * kGdnNumVHeads;

    const bool use_sess = (d_sess_ids != nullptr);
    const dim3 prep_grid(64u, static_cast<unsigned>((tokens_per_seq + 3) / 4), static_cast<unsigned>(n_seqs));
    const dim3 prep_block(32u, 4u, 1u);

    // 1. Read-only tree conv1d (k=4) + SiLU + L2-norm + stash qkv_mixed/k/v/beta/gate.
    if (use_sess) {
        hipLaunchKernelGGL((gdn_conv1d_silu_l2norm_prep_tree_kernel<true>),
                           prep_grid, prep_block, 0, stream,
                           qkvz, kGdnQkvzDim, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                           conv_state_layer_base, conv_session_stride_floats, d_sess_ids,
                           d_parent, tree_stride,
                           q_scratch, k_stash, v_stash, beta_stash, gate_stash, qkv_stash,
                           tokens_per_seq, eps);
    } else {
        hipLaunchKernelGGL((gdn_conv1d_silu_l2norm_prep_tree_kernel<false>),
                           prep_grid, prep_block, 0, stream,
                           qkvz, kGdnQkvzDim, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                           conv_state_layer_base, conv_session_stride_floats, nullptr,
                           d_parent, tree_stride,
                           q_scratch, k_stash, v_stash, beta_stash, gate_stash, qkv_stash,
                           tokens_per_seq, eps);
    }
    hip_check(hipGetLastError(), "gdn_verify_prep_readonly_tree");

    // 2. Read-only tree recurrence using shared FP32 branch scratch (ssm_state untouched!).
    const dim3 rec_grid(static_cast<unsigned>(kGdnNumVHeads), static_cast<unsigned>(n_seqs), 8u);
    const dim3 rec_block(32u, 4u, 1u);
    if (ssm_state_bf16_layer_base != nullptr) {
        if (use_sess) {
            hipLaunchKernelGGL((gdn_recurrence_128_tree_kernel<true, true>),
                               rec_grid, rec_block, 0, stream,
                               q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                               ssm_state_bf16_layer_base, ssm_session_stride_elems, d_sess_ids,
                               d_parent, d_save_slot, d_load_slot, tree_stride,
                               d_branch_scratch, max_branch_slots, o_scratch, tokens_per_seq);
        } else {
            hipLaunchKernelGGL((gdn_recurrence_128_tree_kernel<true, false>),
                               rec_grid, rec_block, 0, stream,
                               q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                               ssm_state_bf16_layer_base, ssm_session_stride_elems, nullptr,
                               d_parent, d_save_slot, d_load_slot, tree_stride,
                               d_branch_scratch, max_branch_slots, o_scratch, tokens_per_seq);
        }
    } else {
        if (use_sess) {
            hipLaunchKernelGGL((gdn_recurrence_128_tree_kernel<false, true>),
                               rec_grid, rec_block, 0, stream,
                               q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                               ssm_state_layer_base, ssm_session_stride_elems, d_sess_ids,
                               d_parent, d_save_slot, d_load_slot, tree_stride,
                               d_branch_scratch, max_branch_slots, o_scratch, tokens_per_seq);
        } else {
            hipLaunchKernelGGL((gdn_recurrence_128_tree_kernel<false, false>),
                               rec_grid, rec_block, 0, stream,
                               q_scratch, k_stash, v_stash, beta_stash, gate_stash,
                               ssm_state_layer_base, ssm_session_stride_elems, nullptr,
                               d_parent, d_save_slot, d_load_slot, tree_stride,
                               d_branch_scratch, max_branch_slots, o_scratch, tokens_per_seq);
        }
    }
    hip_check(hipGetLastError(), "gdn_verify_recurrence_readonly_tree");

    // 3. Fused Gated RMSNorm (+ optional FP16 / BlockQ8_1 emission) across all n_seqs * tokens_per_seq rows.
    gdn_gated_rmsnorm(o_scratch, ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                      out, n_seqs, tokens_per_seq, eps, stream, out_f16_opt, out_q8_opt);
}

void gdn_commit_all_layers_device_tree(float* ssm_state_base,
                                       uint16_t* ssm_state_bf16_base,
                                       size_t ssm_layer_stride_elems,
                                       size_t ssm_session_stride_elems,
                                       float* conv_state_base,
                                       size_t conv_layer_stride_floats,
                                       size_t conv_session_stride_floats,
                                       const uint32_t* d_sess_ids,
                                       const float* d_all_layers_stash,
                                       size_t stash_layer_stride_floats,
                                       int stash_stride_tokens,
                                       const int32_t* d_accept_nodes,
                                       int accept_stride,
                                       const int32_t* d_n_accept,
                                       int num_layers,
                                       int n_seqs,
                                       int verify_tokens_per_seq,
                                       hipStream_t stream) {
    if (num_layers <= 0 || n_seqs <= 0 || verify_tokens_per_seq <= 0) return;
    if (accept_stride < 1) {
        throw std::invalid_argument("gdn_commit_all_layers_device_tree: accept_stride < 1");
    }
    if (stash_stride_tokens < n_seqs * verify_tokens_per_seq) {
        throw std::invalid_argument("gdn_commit_all_layers_device_tree: stash_stride_tokens too small");
    }
    if ((!ssm_state_base && !ssm_state_bf16_base) || !conv_state_base ||
        !d_all_layers_stash || !d_accept_nodes || !d_n_accept) {
        throw std::invalid_argument("gdn_commit_all_layers_device_tree: null pointer");
    }

    const bool use_sess    = (d_sess_ids != nullptr);
    const unsigned ly_seqs = static_cast<unsigned>(num_layers) * static_cast<unsigned>(n_seqs);
    const dim3 ssm_grid(static_cast<unsigned>(kGdnNumVHeads), ly_seqs, 8u);
    const dim3 ssm_block(32u, 4u, 1u);

    if (ssm_state_bf16_base != nullptr) {
        if (use_sess) {
            hipLaunchKernelGGL((gdn_commit_ssm_all_layers_tree_kernel<true, true>),
                               ssm_grid, ssm_block, 0, stream,
                               ssm_state_bf16_base, ssm_layer_stride_elems, ssm_session_stride_elems,
                               d_sess_ids, d_all_layers_stash, stash_layer_stride_floats,
                               stash_stride_tokens, d_accept_nodes, accept_stride, d_n_accept,
                               n_seqs, verify_tokens_per_seq);
        } else {
            hipLaunchKernelGGL((gdn_commit_ssm_all_layers_tree_kernel<true, false>),
                               ssm_grid, ssm_block, 0, stream,
                               ssm_state_bf16_base, ssm_layer_stride_elems, ssm_session_stride_elems,
                               nullptr, d_all_layers_stash, stash_layer_stride_floats,
                               stash_stride_tokens, d_accept_nodes, accept_stride, d_n_accept,
                               n_seqs, verify_tokens_per_seq);
        }
    } else {
        if (use_sess) {
            hipLaunchKernelGGL((gdn_commit_ssm_all_layers_tree_kernel<false, true>),
                               ssm_grid, ssm_block, 0, stream,
                               ssm_state_base, ssm_layer_stride_elems, ssm_session_stride_elems,
                               d_sess_ids, d_all_layers_stash, stash_layer_stride_floats,
                               stash_stride_tokens, d_accept_nodes, accept_stride, d_n_accept,
                               n_seqs, verify_tokens_per_seq);
        } else {
            hipLaunchKernelGGL((gdn_commit_ssm_all_layers_tree_kernel<false, false>),
                               ssm_grid, ssm_block, 0, stream,
                               ssm_state_base, ssm_layer_stride_elems, ssm_session_stride_elems,
                               nullptr, d_all_layers_stash, stash_layer_stride_floats,
                               stash_stride_tokens, d_accept_nodes, accept_stride, d_n_accept,
                               n_seqs, verify_tokens_per_seq);
        }
    }
    hip_check(hipGetLastError(), "gdn_commit_ssm_all_layers_tree");

    if (use_sess) {
        hipLaunchKernelGGL((gdn_commit_conv_all_layers_tree_kernel<true>),
                           dim3(16u, ly_seqs), dim3(128u), 0, stream,
                           conv_state_base, conv_layer_stride_floats, conv_session_stride_floats,
                           d_sess_ids, d_all_layers_stash, stash_layer_stride_floats,
                           d_accept_nodes, accept_stride, d_n_accept,
                           n_seqs, verify_tokens_per_seq);
    } else {
        hipLaunchKernelGGL((gdn_commit_conv_all_layers_tree_kernel<false>),
                           dim3(16u, ly_seqs), dim3(128u), 0, stream,
                           conv_state_base, conv_layer_stride_floats, conv_session_stride_floats,
                           nullptr, d_all_layers_stash, stash_layer_stride_floats,
                           d_accept_nodes, accept_stride, d_n_accept,
                           n_seqs, verify_tokens_per_seq);
    }
    hip_check(hipGetLastError(), "gdn_commit_conv_all_layers_tree");
}

} // namespace g4::qwen4
