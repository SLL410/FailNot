#include "qwen4_35b_attn.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace g4::qwen4 {
namespace {

inline void hip_check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("qwen4_35b_attn HIP: ") + hipGetErrorString(e));
    }
}

inline void require(bool ok, const char* msg) {
    if (!ok) {
        throw std::invalid_argument(std::string("qwen4_35b_attn: ") + msg);
    }
}

inline float host_imrope_theta_scale() noexcept {
    // Matches vendor/llama.cpp/ggml/src/ggml-cuda/rope.cu:489 verbatim:
    //   const float theta_scale = powf(freq_base, -2.0f / n_dims);
    return std::pow(kQsaRopeFreqBase, -2.0f / float(kQsaRopeDims));
}

// ============================================================================
// Device Wave32 Primitives & Paged Slot Addressing
// ============================================================================

__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

// Half-wave (16-lane) reduction using XOR offsets 8, 4, 2, 1.
// Bit 4 is never flipped, so lanes 0..15 and lanes 16..31 reduce independently.
__device__ __forceinline__ float halfwave_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ uint32_t map_kv_slot(
    const int32_t* __restrict__ pt,
    uint32_t pos) {
    return pt ? ((uint32_t(pt[pos >> kKvPageShift]) << kKvPageShift) | (pos & kKvPageMask)) : pos;
}

__device__ __forceinline__ uint32_t map_idx_block_slot(
    const int32_t* __restrict__ pt,
    uint32_t blk) {
    return pt ? ((uint32_t(pt[blk >> kQsaBlocksPerPageShift]) << kQsaBlocksPerPageShift) |
                 (blk & kQsaBlocksPerPageMask))
              : blk;
}

__device__ __forceinline__ uint32_t map_kv_block_base_slot(
    const int32_t* __restrict__ pt,
    uint32_t blk) {
    return pt ? ((uint32_t(pt[blk >> kQsaBlocksPerPageShift]) << kKvPageShift) |
                 ((blk & kQsaBlocksPerPageMask) << 2))
              : (blk << 2);
}

// Partial IMRoPE on first 64 dims (pairs (lane, lane + 32) for lane in 0..31).
// Verified against vendor/llama.cpp/ggml/src/ggml-cuda/rope.cu:261-301 and
// ggml-cpu/ops.cpp:6384-6385 for LLAMA_ROPE_TYPE_IMROPE with text-only T==H==W==pos:
//   theta = float(pos) * powf(theta_scale, float(lane))
//   (x0', x1') = (x0 * cos - x1 * sin, x0 * sin + x1 * cos)
// Channels 64..head_dim-1 are left untouched.
__device__ __forceinline__ void apply_imrope64_pair(
    float& v0,
    float& v1,
    uint32_t pos,
    int lane,
    float theta_scale) {
    const float theta = float(pos) * powf(theta_scale, float(lane));
    float s, c;
    sincosf(theta, &s, &c);
    const float r0 = v0 * c - v1 * s;
    const float r1 = v0 * s + v1 * c;
    v0 = r0;
    v1 = r1;
}

// ============================================================================
// KV Row Store (lane l holds elements l + 32*b for b = 0..7) &
// Vectorized Contiguous Load (lane l holds elements 8*l .. 8*l+7)
// ============================================================================

template <KvFormat Fmt>
__device__ __forceinline__ void store_head_row_wave32_d256(
    const float v[8],
    unsigned char* __restrict__ dst,
    int lane) {
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int d = (b << 5) + lane;
        const float val = v[b];
        if constexpr (Fmt == KvFormat::f32) {
            reinterpret_cast<float*>(dst)[d] = val;
        } else if constexpr (Fmt == KvFormat::f16) {
            reinterpret_cast<__half*>(dst)[d] = __float2half_rn(val);
        } else if constexpr (Fmt == KvFormat::q8_0) {
            const float amax = wave_max(fabsf(val));
            const __half hs = __float2half_rn(amax > 0.f ? amax * (1.f / 127.f) : 0.f);
            const float rs = __half2float(hs);
            const float inv = rs > 0.f ? (1.f / rs) : 0.f;
            int q = __float2int_rn(val * inv);
            q = max(-127, min(127, q));
            reinterpret_cast<int8_t*>(dst)[d] = static_cast<int8_t>(q);
            if (lane == 0) {
                reinterpret_cast<__half*>(dst + kQsaHeadDim)[b] = hs;
            }
        } else { // KvFormat::q4_0
            const float amax = wave_max(fabsf(val));
            const __half hs = __float2half_rn(amax > 0.f ? amax * (1.f / 7.f) : 0.f);
            const float rs = __half2float(hs);
            const float inv = rs > 0.f ? (1.f / rs) : 0.f;
            int q = __float2int_rn(val * inv);
            q = max(-7, min(7, q)) + 8;
            const int q_hi = __shfl_down(q, 1, 32);
            if ((lane & 1) == 0) {
                dst[(b << 4) + (lane >> 1)] = static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
            }
            if (lane == 0) {
                reinterpret_cast<__half*>(dst + (kQsaHeadDim >> 1))[b] = hs;
            }
        }
    }
}

template <KvFormat Fmt>
__device__ __forceinline__ void load_head_8_contig_d256(
    const unsigned char* __restrict__ row,
    int lane,
    float out[8]) {
    if constexpr (Fmt == KvFormat::f32) {
        const float4 a = reinterpret_cast<const float4*>(row)[lane * 2 + 0];
        const float4 b = reinterpret_cast<const float4*>(row)[lane * 2 + 1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else if constexpr (Fmt == KvFormat::f16) {
        const uint4 u = reinterpret_cast<const uint4*>(row)[lane];
        const __half2* h = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        const float2 f2 = __half22float2(h[2]);
        const float2 f3 = __half22float2(h[3]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float s = __half2float(reinterpret_cast<const __half*>(row + kQsaHeadDim)[lane >> 2]);
        const uint2 u = reinterpret_cast<const uint2*>(row)[lane];
        const int8_t* q = reinterpret_cast<const int8_t*>(&u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = float(q[i]) * s;
        }
    } else { // KvFormat::q4_0
        const float s = __half2float(reinterpret_cast<const __half*>(row + (kQsaHeadDim >> 1))[lane >> 2]);
        const uint32_t u = reinterpret_cast<const uint32_t*>(row)[lane];
        out[0] = float(int((u >>  0) & 0xFu) - 8) * s;
        out[1] = float(int((u >>  4) & 0xFu) - 8) * s;
        out[2] = float(int((u >>  8) & 0xFu) - 8) * s;
        out[3] = float(int((u >> 12) & 0xFu) - 8) * s;
        out[4] = float(int((u >> 16) & 0xFu) - 8) * s;
        out[5] = float(int((u >> 20) & 0xFu) - 8) * s;
        out[6] = float(int((u >> 24) & 0xFu) - 8) * s;
        out[7] = float(int((u >> 28) & 0xFu) - 8) * s;
    }
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// 1. Q/gate Split + QK RMSNorm + IMRoPE(64) + KV Store + Indexer Prep & Pool
// ============================================================================

template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void qkv_prep_head_wave(
    int kind,
    uint32_t tok,
    uint32_t pos,
    const float* __restrict__ q_gate_raw,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_q_norm_w,
    float* __restrict__ idx_q_out,
    float theta_scale) {
    const int lane = threadIdx.x;

    if (kind < kQsaNumHeads) {
        // Query head qh in 0..15: Qcur_full has [Q(256) | gate(256)] interleaved per head.
        const int qh = kind;
        const float* __restrict__ q_src =
            q_gate_raw + (size_t(tok) * kQsaNumHeads + size_t(qh)) * (2 * kQsaHeadDim);
        float qv[8];
        float ss = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float x = q_src[(b << 5) + lane];
            qv[b] = x;
            ss = fmaf(x, x, ss);
        }
        const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaHeadDim)) + kQsaRmsEps);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            qv[b] = qv[b] * inv_rms * q_norm_w[(b << 5) + lane];
        }
        apply_imrope64_pair(qv[0], qv[1], pos, lane, theta_scale);

        float* __restrict__ q_dst =
            q_out + (size_t(tok) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            q_dst[(b << 5) + lane] = qv[b];
        }

        if (gate_out) {
            const float* __restrict__ g_src = q_src + kQsaHeadDim;
            float* __restrict__ g_dst =
                gate_out + (size_t(tok) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                g_dst[(b << 5) + lane] = g_src[(b << 5) + lane];
            }
        }
        return;
    }

    if (kind < kQsaNumHeads + kQsaNumKvHeads) {
        // KV head kh in 0..1: RMSNorm + IMRoPE(64) on K, raw V -> paged/linear KV cache.
        const int kh = kind - kQsaNumHeads;
        const size_t src_off = (size_t(tok) * kQsaNumKvHeads + size_t(kh)) * kQsaHeadDim;
        const float* __restrict__ k_src = k_in + src_off;
        const float* __restrict__ v_src = v_in + src_off;

        float kv[8];
        float ss = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float x = k_src[(b << 5) + lane];
            kv[b] = x;
            ss = fmaf(x, x, ss);
        }
        const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaHeadDim)) + kQsaRmsEps);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            kv[b] = kv[b] * inv_rms * k_norm_w[(b << 5) + lane];
        }
        apply_imrope64_pair(kv[0], kv[1], pos, lane, theta_scale);

        const uint32_t slot = map_kv_slot(kv_pt, pos);
        constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
        constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
        unsigned char* __restrict__ k_dst =
            cache_k + (size_t(slot) * kQsaNumKvHeads + size_t(kh)) * k_row_bytes;
        unsigned char* __restrict__ v_dst =
            cache_v + (size_t(slot) * kQsaNumKvHeads + size_t(kh)) * v_row_bytes;

        store_head_row_wave32_d256<KFmt>(kv, k_dst, lane);

        float vv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            vv[b] = v_src[(b << 5) + lane];
        }
        store_head_row_wave32_d256<VFmt>(vv, v_dst, lane);
        return;
    }

    if (kind < kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads) {
        // Indexer Q head ih in 0..3: RMSNorm(128) + IMRoPE(64).
        if (!idx_q_raw || !idx_q_out) return;
        const int ih = kind - (kQsaNumHeads + kQsaNumKvHeads);
        const size_t off = (size_t(tok) * kQsaIdxNumHeads + size_t(ih)) * kQsaIdxHeadDim;
        const float* __restrict__ src = idx_q_raw + off;
        float qv[4];
        float ss = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float x = src[(b << 5) + lane];
            qv[b] = x;
            ss = fmaf(x, x, ss);
        }
        const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaIdxHeadDim)) + kQsaRmsEps);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            qv[b] = qv[b] * inv_rms * idx_q_norm_w[(b << 5) + lane];
        }
        apply_imrope64_pair(qv[0], qv[1], pos, lane, theta_scale);

        float* __restrict__ dst = idx_q_out + off;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            dst[(b << 5) + lane] = qv[b];
        }
    }
}

__device__ __forceinline__ void pool_and_store_idx_block_wave(
    float mean_v[4],
    const float* __restrict__ idx_k_norm_w,
    uint32_t blk,
    uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt,
    float theta_scale) {
    const int lane = threadIdx.x;
    float ss = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        ss = fmaf(mean_v[b], mean_v[b], ss);
    }
    const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaIdxHeadDim)) + kQsaRmsEps);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        mean_v[b] = mean_v[b] * inv_rms * idx_k_norm_w[(b << 5) + lane];
    }
    // Rotate pooled key to the block's FIRST member position (pos = 4 * blk).
    apply_imrope64_pair(mean_v[0], mean_v[1], blk << 2, lane, theta_scale);

    const uint32_t blk_slot = map_idx_block_slot(idx_pt, blk);
    __half* __restrict__ dst =
        reinterpret_cast<__half*>(k_pooled) + size_t(blk_slot) * kQsaIdxHeadDim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        dst[(b << 5) + lane] = __float2half_rn(mean_v[b]);
    }
}

template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(32)
void qsa_qkv_prep_decode_kernel(
    const float* __restrict__ q_gate_raw,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_q_norm_w,
    const float* __restrict__ idx_k_norm_w,
    float* __restrict__ idx_q_out,
    uint16_t* __restrict__ k_pooled,
    float* __restrict__ tail_k_raw,
    uint16_t* __restrict__ k_raw_optional,
    const int32_t* __restrict__ idx_pt,
    const uint32_t* __restrict__ device_pos,
    float theta_scale) {
    const uint32_t pos = device_pos[0];
    const int kind = blockIdx.x;
    const int lane = threadIdx.x;

    if (kind < kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads) {
        qkv_prep_head_wave<KFmt, VFmt>(
            kind, 0u, pos,
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_out, gate_out, cache_k, cache_v, kv_pt,
            idx_q_raw, idx_q_norm_w, idx_q_out, theta_scale);
        return;
    }

    // kind == 22: Indexer k_raw rolling tail + 4-token block pooling on block completion.
    if (!idx_k_raw || !k_pooled || !tail_k_raw) return;

    float k3[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        k3[b] = idx_k_raw[(b << 5) + lane];
    }

    if (k_raw_optional) {
        const uint32_t slot = map_kv_slot(idx_pt, pos);
        __half* __restrict__ raw_dst =
            reinterpret_cast<__half*>(k_raw_optional) + size_t(slot) * kQsaIdxHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            raw_dst[(b << 5) + lane] = __float2half_rn(k3[b]);
        }
    }

    const uint32_t rem = pos & 3u;
    if (rem < 3u) {
        float* __restrict__ t_dst = tail_k_raw + size_t(rem) * kQsaIdxHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            t_dst[(b << 5) + lane] = k3[b];
        }
        return;
    }

    // 4th member of block `pos >> 2` arrived: compute mean(k0, k1, k2, k3) -> RMSNorm -> IMRoPE(4*blk).
    float mean_v[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int d = (b << 5) + lane;
        const float k0 = tail_k_raw[0 * kQsaIdxHeadDim + d];
        const float k1 = tail_k_raw[1 * kQsaIdxHeadDim + d];
        const float k2 = tail_k_raw[2 * kQsaIdxHeadDim + d];
        mean_v[b] = 0.25f * (((k0 + k1) + k2) + k3[b]);
    }
    pool_and_store_idx_block_wave(mean_v, idx_k_norm_w, pos >> 2, k_pooled, idx_pt, theta_scale);
}

template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(32)
void qsa_qkv_prep_prefill_kernel(
    const float* __restrict__ q_gate_raw,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_q_norm_w,
    float* __restrict__ idx_q_out,
    uint32_t start_pos,
    float theta_scale) {
    const int kind = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t pos = start_pos + tok;
    qkv_prep_head_wave<KFmt, VFmt>(
        kind, tok, pos,
        q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, cache_k, cache_v, kv_pt,
        idx_q_raw, idx_q_norm_w, idx_q_out, theta_scale);
}

__global__ __launch_bounds__(32)
void qsa_idx_raw_copy_prefill_kernel(
    const float* __restrict__ idx_k_raw,
    uint16_t* __restrict__ k_raw_optional,
    const int32_t* __restrict__ idx_pt,
    uint32_t start_pos) {
    const uint32_t tok = blockIdx.x;
    const int lane = threadIdx.x;
    const uint32_t slot = map_kv_slot(idx_pt, start_pos + tok);
    const float* __restrict__ src = idx_k_raw + size_t(tok) * kQsaIdxHeadDim;
    __half* __restrict__ dst =
        reinterpret_cast<__half*>(k_raw_optional) + size_t(slot) * kQsaIdxHeadDim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        dst[(b << 5) + lane] = __float2half_rn(src[(b << 5) + lane]);
    }
}

__global__ __launch_bounds__(32)
void qsa_idx_k_pool_prefill_kernel(
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_k_norm_w,
    uint16_t* __restrict__ k_pooled,
    float* __restrict__ tail_k_raw,
    const int32_t* __restrict__ idx_pt,
    uint32_t start_pos,
    uint32_t tokens,
    float theta_scale) {
    const int lane = threadIdx.x;
    const uint32_t end_pos = start_pos + tokens;
    const uint32_t b_begin = start_pos >> 2;
    const uint32_t b_end   = end_pos >> 2;
    const uint32_t n_new   = (b_end > b_begin) ? (b_end - b_begin) : 0u;
    const uint32_t bid     = blockIdx.x;

    if (n_new == 0u) {
        // Zero blocks completed in this chunk: append all `tokens` (<= 3) to tail_k_raw.
        if (bid != 0u) return;
        for (uint32_t t = 0; t < tokens; ++t) {
            const uint32_t rem = (start_pos + t) & 3u;
            const float* __restrict__ src = idx_k_raw + size_t(t) * kQsaIdxHeadDim;
            float* __restrict__ dst = tail_k_raw + size_t(rem) * kQsaIdxHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                dst[(b << 5) + lane] = src[(b << 5) + lane];
            }
        }
        return;
    }

    const uint32_t blk = b_begin + bid;
    if (blk >= b_end) return;

    float k0[4], k1[4], k2[4], k3[4];
    const uint32_t p0 = blk << 2;

    if (bid == 0u) {
        // Block 0 owns all reads of old tail_k_raw (into registers) AND writes of new tail_k_raw.
        // Because n_new >= 1, every new tail position >= 4*b_end >= 4*(b_begin+1) > start_pos,
        // so all new tail values come strictly from idx_k_raw (zero race!).
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            k0[b] = (p0 + 0u < start_pos)
                ? tail_k_raw[0 * kQsaIdxHeadDim + d]
                : idx_k_raw[size_t(p0 + 0u - start_pos) * kQsaIdxHeadDim + d];
            k1[b] = (p0 + 1u < start_pos)
                ? tail_k_raw[1 * kQsaIdxHeadDim + d]
                : idx_k_raw[size_t(p0 + 1u - start_pos) * kQsaIdxHeadDim + d];
            k2[b] = (p0 + 2u < start_pos)
                ? tail_k_raw[2 * kQsaIdxHeadDim + d]
                : idx_k_raw[size_t(p0 + 2u - start_pos) * kQsaIdxHeadDim + d];
            k3[b] = idx_k_raw[size_t(p0 + 3u - start_pos) * kQsaIdxHeadDim + d];
        }

        const uint32_t new_tail = end_pos & 3u;
        const uint32_t tail_base = b_end << 2;
        for (uint32_t r = 0; r < new_tail; ++r) {
            const float* __restrict__ src =
                idx_k_raw + size_t(tail_base + r - start_pos) * kQsaIdxHeadDim;
            float* __restrict__ dst = tail_k_raw + size_t(r) * kQsaIdxHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                dst[(b << 5) + lane] = src[(b << 5) + lane];
            }
        }
    } else {
        const size_t base_t = size_t(p0 - start_pos);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            k0[b] = idx_k_raw[(base_t + 0u) * kQsaIdxHeadDim + d];
            k1[b] = idx_k_raw[(base_t + 1u) * kQsaIdxHeadDim + d];
            k2[b] = idx_k_raw[(base_t + 2u) * kQsaIdxHeadDim + d];
            k3[b] = idx_k_raw[(base_t + 3u) * kQsaIdxHeadDim + d];
        }
    }

    float mean_v[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        mean_v[b] = 0.25f * (((k0[b] + k1[b]) + k2[b]) + k3[b]);
    }
    pool_and_store_idx_block_wave(mean_v, idx_k_norm_w, blk, k_pooled, idx_pt, theta_scale);
}

__global__ __launch_bounds__(32)
void qsa_indexer_rebuild_tail_kernel(
    const uint16_t* __restrict__ k_raw_optional,
    float* __restrict__ tail_k_raw,
    const int32_t* __restrict__ idx_pt,
    uint32_t new_seq_len) {
    const int lane = threadIdx.x;
    const uint32_t rem = new_seq_len & 3u;
    const uint32_t base_pos = new_seq_len & ~3u;
    for (uint32_t r = 0; r < rem; ++r) {
        const uint32_t slot = map_kv_slot(idx_pt, base_pos + r);
        const __half* __restrict__ src =
            reinterpret_cast<const __half*>(k_raw_optional) + size_t(slot) * kQsaIdxHeadDim;
        float* __restrict__ dst = tail_k_raw + size_t(r) * kQsaIdxHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            dst[(b << 5) + lane] = __half2float(src[(b << 5) + lane]);
        }
    }
}

// ============================================================================
// 2. Lightning Indexer Scoring (Coalesced uint4 FP16 k_pooled Streaming)
// ============================================================================

__device__ __forceinline__ void load_idx_k8(
    const uint16_t* __restrict__ k_pooled,
    uint32_t blk_slot,
    int h_lane,
    float kv[8]) {
    const uint4 u = reinterpret_cast<const uint4*>(
        reinterpret_cast<const __half*>(k_pooled) + size_t(blk_slot) * kQsaIdxHeadDim)[h_lane];
    const __half2* h = reinterpret_cast<const __half2*>(&u);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    const float2 f2 = __half22float2(h[2]);
    const float2 f3 = __half22float2(h[3]);
    kv[0] = f0.x; kv[1] = f0.y; kv[2] = f1.x; kv[3] = f1.y;
    kv[4] = f2.x; kv[5] = f2.y; kv[6] = f3.x; kv[7] = f3.y;
}

// T=1 decode indexer scorer: 128 threads = 8 half-waves of 16 lanes.
// Each half-wave holds idx_q[0..3] in 32 VGPRs and streams k_pooled via coalesced uint4 loads.
__global__ __launch_bounds__(128)
void qsa_indexer_score_decode_kernel(
    const float* __restrict__ idx_q,
    const uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt,
    const uint32_t* __restrict__ device_pos,
    float* __restrict__ scores_out,
    int force_score) {
    const uint32_t pos = device_pos[0];
    const uint32_t n_blocks = (pos + 1u) >> 2;
    if (!force_score && n_blocks <= uint32_t(kQsaTopKBlocks)) {
        return;
    }

    const int tid    = threadIdx.x;
    const int hw     = tid >> 4; // 0..7
    const int h_lane = tid & 15; // 0..15 -> elements [8*h_lane .. 8*h_lane+7]

    float q0[8], q1[8], q2[8], q3[8];
    auto load_q8 = [&](int h, float dst[8]) {
        const float* p = idx_q + size_t(h) * kQsaIdxHeadDim + h_lane * 8;
        const float4 a = *reinterpret_cast<const float4*>(p);
        const float4 b = *reinterpret_cast<const float4*>(p + 4);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    };
    load_q8(0, q0);
    load_q8(1, q1);
    load_q8(2, q2);
    load_q8(3, q3);

    const uint32_t stride = gridDim.x * 8u;
    for (uint32_t b = blockIdx.x * 8u + uint32_t(hw); b < n_blocks; b += stride) {
        const uint32_t blk_slot = map_idx_block_slot(idx_pt, b);
        float kv[8];
        load_idx_k8(k_pooled, blk_slot, h_lane, kv);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float k = kv[i];
            d0 = fmaf(q0[i], k, d0);
            d1 = fmaf(q1[i], k, d1);
            d2 = fmaf(q2[i], k, d2);
            d3 = fmaf(q3[i], k, d3);
        }
        d0 = halfwave_sum(d0);
        d1 = halfwave_sum(d1);
        d2 = halfwave_sum(d2);
        d3 = halfwave_sum(d3);

        if (h_lane == 0) {
            float sc = 0.0f;
            sc = fmaf(fmaxf(d0, 0.0f), kQsaInvSqrtIdxDim, sc);
            sc = fmaf(fmaxf(d1, 0.0f), kQsaInvSqrtIdxDim, sc);
            sc = fmaf(fmaxf(d2, 0.0f), kQsaInvSqrtIdxDim, sc);
            sc = fmaf(fmaxf(d3, 0.0f), kQsaInvSqrtIdxDim, sc);
            scores_out[b] = sc;
        }
    }
}

// Prefill indexer scorer: 4 query tokens staged in 8 KiB LDS per CTA -> 4x k_pooled HBM reuse.
__global__ __launch_bounds__(128)
void qsa_indexer_score_prefill_kernel(
    const float* __restrict__ idx_q,
    const uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt,
    uint32_t start_pos,
    uint32_t tokens,
    float* __restrict__ scores_out,
    uint32_t scores_stride,
    int score_all_tokens) {
    constexpr int kQTile = 4;
    const uint32_t tok0 = blockIdx.y * uint32_t(kQTile);
    if (tok0 >= tokens) return;
    const uint32_t q_count = min(uint32_t(kQTile), tokens - tok0);

    // Maximum visible blocks among tokens in this 4-token tile.
    const uint32_t max_vis = (start_pos + tok0 + q_count) >> 2;
    if (!score_all_tokens && max_vis <= uint32_t(kQsaTopKBlocks)) {
        return;
    }

    __shared__ float s_q[kQTile][kQsaIdxNumHeads][kQsaIdxHeadDim];
    const int tid = threadIdx.x;
    for (uint32_t qt = 0; qt < q_count; ++qt) {
        const float* __restrict__ q_src =
            idx_q + size_t(tok0 + qt) * (kQsaIdxNumHeads * kQsaIdxHeadDim);
        #pragma unroll
        for (int h = 0; h < kQsaIdxNumHeads; ++h) {
            s_q[qt][h][tid] = q_src[h * kQsaIdxHeadDim + tid];
        }
    }
    __syncthreads();

    const int hw     = tid >> 4; // 0..7
    const int h_lane = tid & 15; // 0..15 -> [8*h_lane .. 8*h_lane+7]
    const int d0_idx = h_lane * 8;
    const uint32_t stride = gridDim.x * 8u;

    for (uint32_t b = blockIdx.x * 8u + uint32_t(hw); b < max_vis; b += stride) {
        const uint32_t blk_slot = map_idx_block_slot(idx_pt, b);
        float kv[8];
        load_idx_k8(k_pooled, blk_slot, h_lane, kv);

        for (uint32_t qt = 0; qt < q_count; ++qt) {
            const uint32_t n_vis_t = (start_pos + tok0 + qt + 1u) >> 2;
            if ((!score_all_tokens && n_vis_t <= uint32_t(kQsaTopKBlocks)) || b >= n_vis_t) {
                continue;
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float k = kv[i];
                d0 = fmaf(s_q[qt][0][d0_idx + i], k, d0);
                d1 = fmaf(s_q[qt][1][d0_idx + i], k, d1);
                d2 = fmaf(s_q[qt][2][d0_idx + i], k, d2);
                d3 = fmaf(s_q[qt][3][d0_idx + i], k, d3);
            }
            d0 = halfwave_sum(d0);
            d1 = halfwave_sum(d1);
            d2 = halfwave_sum(d2);
            d3 = halfwave_sum(d3);

            if (h_lane == 0) {
                float sc = 0.0f;
                sc = fmaf(fmaxf(d0, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d1, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d2, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d3, 0.0f), kQsaInvSqrtIdxDim, sc);
                scores_out[size_t(tok0 + qt) * size_t(scores_stride) + b] = sc;
            }
        }
    }
}

// ============================================================================
// 3. Exact 3-Pass 11-Bit Radix Top-512 Selection (Deterministic Tie-Break)
// ============================================================================

__device__ __forceinline__ uint32_t float_to_ordered_key(float v) {
    // Map NaN to -INFINITY and normalize -0.0f -> +0.0f so ordering is total and exact.
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = uint32_t(-int32_t(bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

// Single-CTA exact Top-512 selector (256 threads = 8 waves, ~8.3 KiB LDS).
// Breaks exact score ties deterministically in favor of smaller block index.
__device__ __forceinline__ void top512_select_row_cta(
    const float* __restrict__ row_scores,
    uint32_t n_vis,
    int32_t* __restrict__ out_blocks,
    uint32_t* __restrict__ out_count,
    bool write_bypass_indices) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    if (n_vis <= uint32_t(kQsaTopKBlocks)) {
        if (write_bypass_indices) {
            for (uint32_t i = uint32_t(tid); i < n_vis; i += 256u) {
                out_blocks[i] = int32_t(i);
            }
        }
        if (tid == 0) {
            *out_count = n_vis;
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_best_bin;
    __shared__ uint32_t s_gt_add;
    __shared__ uint32_t s_gt_cursor;
    __shared__ uint32_t s_eq_cursor;
    __shared__ uint32_t s_wave_gt[8];
    __shared__ uint32_t s_wave_eq[8];

    constexpr uint32_t kZeroOrderedKey = 0x80000000u;
    constexpr uint32_t kZeroPass0Bin   = kZeroOrderedKey >> 21; // 1024

    uint32_t prefix      = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t remaining   = uint32_t(kQsaTopKBlocks);
    uint32_t gt_count    = 0u;

    const int shifts[3]      = {21, 10, 0};
    const uint32_t nbins[3]  = {2048u, 2048u, 1024u};
    const uint32_t masks[3]  = {0x7FFu, 0x7FFu, 0x3FFu};

    for (int pass = 0; pass < 3; ++pass) {
        const int shift       = shifts[pass];
        const uint32_t nb     = nbins[pass];
        const uint32_t bmask  = masks[pass];
        const uint32_t b_per_t = nb >> 8; // 8 for 2048, 4 for 1024

        for (uint32_t i = uint32_t(tid); i < nb; i += 256u) {
            s_hist[i] = 0u;
        }
        __syncthreads();

        for (uint32_t b = uint32_t(tid); b < n_vis; b += 256u) {
            const uint32_t key = float_to_ordered_key(row_scores[b]);
            if (pass == 0) {
                const uint32_t bin = (key >> 21) & 0x7FFu;
                // Coalesce ReLU zeros into 1 atomicAdd per wave to avoid LDS contention.
                const uint64_t zero_mask = __ballot(bin == kZeroPass0Bin);
                if (bin == kZeroPass0Bin) {
                    if (lane == __builtin_ctzll(zero_mask)) {
                        atomicAdd(&s_hist[kZeroPass0Bin], uint32_t(__builtin_popcountll(zero_mask)));
                    }
                } else {
                    atomicAdd(&s_hist[bin], 1u);
                }
            } else if ((key & prefix_mask) == prefix) {
                const uint32_t bin = (key >> shift) & bmask;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();

        // Parallel descending suffix scan over [nb-1 .. 0]:
        // Thread tid owns descending bins [hi_bin .. hi_bin - b_per_t + 1].
        const uint32_t hi_bin = nb - 1u - uint32_t(tid) * b_per_t;
        uint32_t local_sum = 0u;
        for (uint32_t j = 0; j < b_per_t; ++j) {
            local_sum += s_hist[hi_bin - j];
        }

        // Inclusive wave32 scan -> exclusive wave offset.
        uint32_t w_inc = local_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(w_inc, off, 32);
            if (lane >= off) w_inc += v;
        }
        const uint32_t w_excl = w_inc - local_sum;
        if (lane == 31) {
            s_wave_totals[wave] = w_inc;
        }
        __syncthreads();

        uint32_t wave_off = 0u;
        for (int w = 0; w < wave; ++w) {
            wave_off += s_wave_totals[w];
        }
        const uint32_t excl_sum = wave_off + w_excl;

        if (excl_sum < remaining && (excl_sum + local_sum) >= remaining) {
            uint32_t running = excl_sum;
            for (uint32_t j = 0; j < b_per_t; ++j) {
                const uint32_t bin = hi_bin - j;
                const uint32_t cnt = s_hist[bin];
                if (running + cnt >= remaining) {
                    s_best_bin = bin;
                    s_gt_add   = running;
                    break;
                }
                running += cnt;
            }
        }
        __syncthreads();

        gt_count    += s_gt_add;
        remaining   -= s_gt_add;
        prefix      |= (s_best_bin << shift);
        prefix_mask |= (bmask << shift);
    }

    const uint32_t thresh  = prefix;
    const uint32_t need_eq = uint32_t(kQsaTopKBlocks) - gt_count;

    if (tid == 0) {
        s_gt_cursor = 0u;
        s_eq_cursor = 0u;
        *out_count  = uint32_t(kQsaTopKBlocks);
    }
    __syncthreads();

    // Deterministic gather pass in ascending block-index order:
    //   - All strictly greater blocks (key > thresh) -> slots [0 .. gt_count - 1]
    //   - First `need_eq` equal blocks (key == thresh) -> slots [gt_count .. 511]
    const uint64_t lane_lt_mask = (1ULL << lane) - 1ULL;
    for (uint32_t base = 0u; base < n_vis; base += 256u) {
        const uint32_t b = base + uint32_t(tid);
        bool is_gt = false;
        bool is_eq = false;
        if (b < n_vis) {
            const uint32_t key = float_to_ordered_key(row_scores[b]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        const uint64_t b_gt = __ballot(is_gt);
        const uint64_t b_eq = __ballot(is_eq);
        const uint32_t lane_gt = uint32_t(__builtin_popcountll(b_gt & lane_lt_mask));
        const uint32_t lane_eq = uint32_t(__builtin_popcountll(b_eq & lane_lt_mask));
        if (lane == 0) {
            s_wave_gt[wave] = uint32_t(__builtin_popcountll(b_gt));
            s_wave_eq[wave] = uint32_t(__builtin_popcountll(b_eq));
        }
        __syncthreads();

        uint32_t w_off_gt = 0u;
        uint32_t w_off_eq = 0u;
        for (int w = 0; w < wave; ++w) {
            w_off_gt += s_wave_gt[w];
            w_off_eq += s_wave_eq[w];
        }

        const uint32_t pos_gt = s_gt_cursor + w_off_gt + lane_gt;
        const uint32_t pos_eq = s_eq_cursor + w_off_eq + lane_eq;
        if (is_gt) {
            out_blocks[pos_gt] = int32_t(b);
        }
        if (is_eq && pos_eq < need_eq) {
            out_blocks[gt_count + pos_eq] = int32_t(b);
        }

        __syncthreads();
        if (tid == 0) {
            uint32_t tot_gt = 0u;
            uint32_t tot_eq = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tot_gt += s_wave_gt[w];
                tot_eq += s_wave_eq[w];
            }
            s_gt_cursor += tot_gt;
            s_eq_cursor += tot_eq;
        }
        __syncthreads();
        if (s_gt_cursor >= gt_count && s_eq_cursor >= need_eq) {
            break;
        }
    }
}

__global__ __launch_bounds__(256)
void qsa_top512_select_decode_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ device_pos,
    int32_t* __restrict__ selected_blocks_out,
    uint32_t* __restrict__ selected_count_out) {
    const uint32_t n_vis = (device_pos[0] + 1u) >> 2;
    top512_select_row_cta(scores, n_vis, selected_blocks_out, selected_count_out, false);
}

// Fast 64-CTA parallel 3-pass 11-bit Radix Top-512 selector for long-context T=1 decode.
// Preserves 100% exact deterministic smaller-index tie-breaking and HIP-Graph capture safety.
constexpr uint32_t kRadixMultiCtas = 64u;

struct RadixMultiState {
    uint32_t g_hist[2048];
    uint32_t g_cta_gt[kRadixMultiCtas];
    uint32_t g_cta_eq[kRadixMultiCtas];
    uint32_t done_cnt[4];
    uint32_t prefix;
    uint32_t prefix_mask;
    uint32_t remaining;
    uint32_t gt_count;
};
static_assert(sizeof(RadixMultiState) <= qsa_radix_scratch_bytes(),
              "RadixMultiState exceeds qsa_radix_scratch_bytes()");

__global__ __launch_bounds__(256)
void qsa_radix_multi_init_kernel(
    RadixMultiState* __restrict__ st,
    const uint32_t* __restrict__ device_pos,
    uint32_t* __restrict__ out_count) {
    const uint32_t n_vis = (device_pos[0] + 1u) >> 2;
    const uint32_t tid = threadIdx.x;
    if (n_vis <= uint32_t(kQsaTopKBlocks)) {
        if (tid == 0u) *out_count = n_vis;
        return;
    }
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        st->g_hist[i] = 0u;
    }
    if (tid < 4u) {
        st->done_cnt[tid] = 0u;
    }
    if (tid == 0u) {
        st->prefix      = 0u;
        st->prefix_mask = 0u;
        st->remaining   = uint32_t(kQsaTopKBlocks);
        st->gt_count    = 0u;
        *out_count      = uint32_t(kQsaTopKBlocks);
    }
}

// Fused 64-CTA histogram + lock-free agent-scope last-CTA suffix scan (zero deadlock risk).
template <int Pass>
__global__ __launch_bounds__(256)
void qsa_radix_multi_pass_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ device_pos,
    RadixMultiState* __restrict__ st) {
    const uint32_t n_vis = (device_pos[0] + 1u) >> 2;
    if (n_vis <= uint32_t(kQsaTopKBlocks)) return;

    constexpr int kShift       = (Pass == 0) ? 21 : ((Pass == 1) ? 10 : 0);
    constexpr uint32_t kNBins  = (Pass == 2) ? 1024u : 2048u;
    constexpr uint32_t kMask   = kNBins - 1u;
    constexpr uint32_t kBPerT  = kNBins >> 8;
    constexpr uint32_t kZeroPass0Bin = 0x80000000u >> 21;

    __shared__ uint32_t s_hist[kNBins];
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_best_bin;
    __shared__ uint32_t s_gt_add;
    __shared__ bool     s_is_last;

    const uint32_t tid  = threadIdx.x;
    const int lane      = int(tid & 31u);
    const int wave      = int(tid >> 5);

    const uint32_t chunk = (n_vis + kRadixMultiCtas - 1u) / kRadixMultiCtas;
    const uint32_t begin = blockIdx.x * chunk;
    const uint32_t end   = min(n_vis, begin + chunk);

    if (begin < end) {
        for (uint32_t i = tid; i < kNBins; i += 256u) {
            s_hist[i] = 0u;
        }
        __syncthreads();

        const uint32_t prefix      = (Pass == 0) ? 0u : st->prefix;
        const uint32_t prefix_mask = (Pass == 0) ? 0u : st->prefix_mask;

        for (uint32_t b = begin + tid; b < end; b += 256u) {
            const uint32_t key = float_to_ordered_key(scores[b]);
            if constexpr (Pass == 0) {
                const uint32_t bin = (key >> 21) & 0x7FFu;
                const uint64_t zero_mask = __ballot(bin == kZeroPass0Bin);
                if (bin == kZeroPass0Bin) {
                    if (lane == __builtin_ctzll(zero_mask)) {
                        atomicAdd(&s_hist[kZeroPass0Bin], uint32_t(__builtin_popcountll(zero_mask)));
                    }
                } else {
                    atomicAdd(&s_hist[bin], 1u);
                }
            } else {
                if ((key & prefix_mask) == prefix) {
                    const uint32_t bin = (key >> kShift) & kMask;
                    atomicAdd(&s_hist[bin], 1u);
                }
            }
        }
        __syncthreads();

        for (uint32_t i = tid; i < kNBins; i += 256u) {
            const uint32_t c = s_hist[i];
            if (c != 0u) {
                atomicAdd(&st->g_hist[i], c);
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(
            &st->done_cnt[Pass], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_is_last = (prev == kRadixMultiCtas - 1u);
    }
    __syncthreads();
    if (!s_is_last) return;

    (void)__hip_atomic_load(&st->done_cnt[Pass], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

    const uint32_t remaining = st->remaining;
    const uint32_t hi_bin = kNBins - 1u - tid * kBPerT;
    uint32_t local_bins[kBPerT];
    uint32_t local_sum = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < kBPerT; ++j) {
        const uint32_t c = st->g_hist[hi_bin - j];
        local_bins[j] = c;
        local_sum += c;
    }

    // Clear global histogram for the next pass once loaded into registers.
    #pragma unroll
    for (uint32_t j = 0u; j < kBPerT; ++j) {
        st->g_hist[hi_bin - j] = 0u;
    }

    uint32_t w_inc = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t v = __shfl_up(w_inc, off, 32);
        if (lane >= off) w_inc += v;
    }
    const uint32_t w_excl = w_inc - local_sum;
    if (lane == 31) {
        s_wave_totals[wave] = w_inc;
    }
    __syncthreads();

    uint32_t wave_off = 0u;
    for (int w = 0; w < wave; ++w) {
        wave_off += s_wave_totals[w];
    }
    const uint32_t excl_sum = wave_off + w_excl;

    if (excl_sum < remaining && (excl_sum + local_sum) >= remaining) {
        uint32_t running = excl_sum;
        #pragma unroll
        for (uint32_t j = 0u; j < kBPerT; ++j) {
            const uint32_t cnt = local_bins[j];
            if (running + cnt >= remaining) {
                s_best_bin = hi_bin - j;
                s_gt_add   = running;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        st->gt_count    += s_gt_add;
        st->remaining   -= s_gt_add;
        st->prefix      |= (s_best_bin << kShift);
        st->prefix_mask |= (kMask << kShift);
    }
}

__global__ __launch_bounds__(256)
void qsa_radix_multi_count_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ device_pos,
    RadixMultiState* __restrict__ st) {
    const uint32_t n_vis = (device_pos[0] + 1u) >> 2;
    if (n_vis <= uint32_t(kQsaTopKBlocks)) return;

    const uint32_t cid   = blockIdx.x;
    const uint32_t chunk = (n_vis + kRadixMultiCtas - 1u) / kRadixMultiCtas;
    const uint32_t begin = cid * chunk;
    const uint32_t end   = min(n_vis, begin + chunk);
    const uint32_t tid   = threadIdx.x;
    const int lane       = int(tid & 31u);
    const int wave       = int(tid >> 5);

    if (begin >= end) {
        if (tid == 0u) {
            st->g_cta_gt[cid] = 0u;
            st->g_cta_eq[cid] = 0u;
        }
        return;
    }

    const uint32_t thresh = st->prefix;
    uint32_t c_gt = 0u;
    uint32_t c_eq = 0u;
    for (uint32_t b = begin + tid; b < end; b += 256u) {
        const uint32_t key = float_to_ordered_key(scores[b]);
        c_gt += uint32_t(key > thresh);
        c_eq += uint32_t(key == thresh);
    }

    // Wave32 reduction -> 8 waves in LDS.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        c_gt += __shfl_xor(c_gt, off, 32);
        c_eq += __shfl_xor(c_eq, off, 32);
    }
    __shared__ uint32_t s_wgt[8];
    __shared__ uint32_t s_weq[8];
    if (lane == 0) {
        s_wgt[wave] = c_gt;
        s_weq[wave] = c_eq;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t tgt = 0u, teq = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tgt += s_wgt[w];
            teq += s_weq[w];
        }
        st->g_cta_gt[cid] = tgt;
        st->g_cta_eq[cid] = teq;
    }
}

__global__ __launch_bounds__(256)
void qsa_radix_multi_gather_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ device_pos,
    const RadixMultiState* __restrict__ st,
    int32_t* __restrict__ out_blocks) {
    const uint32_t n_vis = (device_pos[0] + 1u) >> 2;
    if (n_vis <= uint32_t(kQsaTopKBlocks)) return;

    const uint32_t cid       = blockIdx.x;
    const uint32_t my_gt_cnt = st->g_cta_gt[cid];
    const uint32_t my_eq_cnt = st->g_cta_eq[cid];
    if (my_gt_cnt == 0u && my_eq_cnt == 0u) return;

    const uint32_t thresh   = st->prefix;
    const uint32_t gt_count = st->gt_count;
    const uint32_t need_eq  = uint32_t(kQsaTopKBlocks) - gt_count;

    __shared__ uint32_t s_gt_cursor;
    __shared__ uint32_t s_eq_cursor;
    __shared__ uint32_t s_wave_gt[8];
    __shared__ uint32_t s_wave_eq[8];

    const uint32_t tid = threadIdx.x;
    const int lane     = int(tid & 31u);
    const int wave     = int(tid >> 5);

    if (tid == 0u) {
        uint32_t off_gt = 0u, off_eq = 0u;
        for (uint32_t c = 0u; c < cid; ++c) {
            off_gt += st->g_cta_gt[c];
            off_eq += st->g_cta_eq[c];
        }
        s_gt_cursor = off_gt;
        s_eq_cursor = off_eq;
    }
    __syncthreads();

    if (my_gt_cnt == 0u && s_eq_cursor >= need_eq) return;

    const uint32_t chunk = (n_vis + kRadixMultiCtas - 1u) / kRadixMultiCtas;
    const uint32_t begin = cid * chunk;
    const uint32_t end   = min(n_vis, begin + chunk);
    const uint64_t lane_lt_mask = (1ULL << lane) - 1ULL;

    for (uint32_t base = begin; base < end; base += 256u) {
        const uint32_t b = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (b < end) {
            const uint32_t key = float_to_ordered_key(scores[b]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        const uint64_t b_gt = __ballot(is_gt);
        const uint64_t b_eq = __ballot(is_eq);
        const uint32_t lane_gt = uint32_t(__builtin_popcountll(b_gt & lane_lt_mask));
        const uint32_t lane_eq = uint32_t(__builtin_popcountll(b_eq & lane_lt_mask));
        if (lane == 0) {
            s_wave_gt[wave] = uint32_t(__builtin_popcountll(b_gt));
            s_wave_eq[wave] = uint32_t(__builtin_popcountll(b_eq));
        }
        __syncthreads();

        uint32_t w_off_gt = 0u, w_off_eq = 0u;
        for (int w = 0; w < wave; ++w) {
            w_off_gt += s_wave_gt[w];
            w_off_eq += s_wave_eq[w];
        }
        const uint32_t pos_gt = s_gt_cursor + w_off_gt + lane_gt;
        const uint32_t pos_eq = s_eq_cursor + w_off_eq + lane_eq;
        if (is_gt) {
            out_blocks[pos_gt] = int32_t(b);
        }
        if (is_eq && pos_eq < need_eq) {
            out_blocks[gt_count + pos_eq] = int32_t(b);
        }

        __syncthreads();
        if (tid == 0u) {
            uint32_t tgt = 0u, teq = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tgt += s_wave_gt[w];
                teq += s_wave_eq[w];
            }
            s_gt_cursor += tgt;
            s_eq_cursor += teq;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void qsa_top512_select_prefill_kernel(
    const float* __restrict__ scores,
    uint32_t scores_stride,
    uint32_t start_pos,
    int32_t* __restrict__ selected_blocks_out,
    uint32_t* __restrict__ selected_counts_out) {
    const uint32_t tok = blockIdx.x;
    const uint32_t n_vis = (start_pos + tok + 1u) >> 2;
    top512_select_row_cta(
        scores + size_t(tok) * size_t(scores_stride),
        n_vis,
        selected_blocks_out + size_t(tok) * size_t(kQsaTopKBlocks),
        selected_counts_out + tok,
        true);
}

// ============================================================================
// 4. Wave32 Gated GQA Decode & Prefill Attention (Dense Bypass + Sparse QSA)
// ============================================================================

template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_one_kv_slot(
    uint32_t slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q0[8],
    const float q1[8],
    float& m0,
    float& l0,
    float acc0[8],
    float& m1,
    float& l1,
    float acc1[8]) {
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));

    float kv[8];
    load_head_8_contig_d256<KFmt>(base_k + size_t(slot) * k_tok_bytes, lane, kv);

    float dot0 = 0.0f;
    float dot1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dot0 = fmaf(q0[i], kv[i], dot0);
        dot1 = fmaf(q1[i], kv[i], dot1);
    }
    dot0 = wave_sum(dot0);
    dot1 = wave_sum(dot1);

    const float m0_new = fmaxf(m0, dot0);
    const float a0 = isinf(m0) ? 0.0f : expf(m0 - m0_new);
    const float p0 = expf(dot0 - m0_new);
    m0 = m0_new;
    l0 = fmaf(l0, a0, p0);

    const float m1_new = fmaxf(m1, dot1);
    const float a1 = isinf(m1) ? 0.0f : expf(m1 - m1_new);
    const float p1 = expf(dot1 - m1_new);
    m1 = m1_new;
    l1 = fmaf(l1, a1, p1);

    float vv[8];
    load_head_8_contig_d256<VFmt>(base_v + size_t(slot) * v_tok_bytes, lane, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = fmaf(acc0[i], a0, p0 * vv[i]);
        acc1[i] = fmaf(acc1[i], a1, p1 * vv[i]);
    }
}

__device__ __forceinline__ void load_scaled_q_pair(
    const float* __restrict__ q_base,
    int qh0,
    int lane,
    float q0[8],
    float q1[8]) {
    const float* p0 = q_base + size_t(qh0) * kQsaHeadDim + lane * 8;
    const float* p1 = p0 + kQsaHeadDim;
    const float4 a0 = *reinterpret_cast<const float4*>(p0);
    const float4 b0 = *reinterpret_cast<const float4*>(p0 + 4);
    const float4 a1 = *reinterpret_cast<const float4*>(p1);
    const float4 b1 = *reinterpret_cast<const float4*>(p1 + 4);
    q0[0] = a0.x * kQsaAttnScale; q0[1] = a0.y * kQsaAttnScale;
    q0[2] = a0.z * kQsaAttnScale; q0[3] = a0.w * kQsaAttnScale;
    q0[4] = b0.x * kQsaAttnScale; q0[5] = b0.y * kQsaAttnScale;
    q0[6] = b0.z * kQsaAttnScale; q0[7] = b0.w * kQsaAttnScale;
    q1[0] = a1.x * kQsaAttnScale; q1[1] = a1.y * kQsaAttnScale;
    q1[2] = a1.z * kQsaAttnScale; q1[3] = a1.w * kQsaAttnScale;
    q1[4] = b1.x * kQsaAttnScale; q1[5] = b1.y * kQsaAttnScale;
    q1[6] = b1.z * kQsaAttnScale; q1[7] = b1.w * kQsaAttnScale;
}

__device__ __forceinline__ void write_gated_out_pair(
    float* __restrict__ out_base,
    const float* __restrict__ gate_base,
    int qh0,
    int lane,
    float l0,
    const float acc0[8],
    float l1,
    const float acc1[8]) {
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float o0[8], o1[8];
    if (gate_base) {
        const float* g0 = gate_base + size_t(qh0) * kQsaHeadDim + lane * 8;
        const float* g1 = g0 + kQsaHeadDim;
        const float4 ga0 = *reinterpret_cast<const float4*>(g0);
        const float4 gb0 = *reinterpret_cast<const float4*>(g0 + 4);
        const float4 ga1 = *reinterpret_cast<const float4*>(g1);
        const float4 gb1 = *reinterpret_cast<const float4*>(g1 + 4);
        o0[0] = acc0[0] * inv0 * sigmoid_f32(ga0.x);
        o0[1] = acc0[1] * inv0 * sigmoid_f32(ga0.y);
        o0[2] = acc0[2] * inv0 * sigmoid_f32(ga0.z);
        o0[3] = acc0[3] * inv0 * sigmoid_f32(ga0.w);
        o0[4] = acc0[4] * inv0 * sigmoid_f32(gb0.x);
        o0[5] = acc0[5] * inv0 * sigmoid_f32(gb0.y);
        o0[6] = acc0[6] * inv0 * sigmoid_f32(gb0.z);
        o0[7] = acc0[7] * inv0 * sigmoid_f32(gb0.w);
        o1[0] = acc1[0] * inv1 * sigmoid_f32(ga1.x);
        o1[1] = acc1[1] * inv1 * sigmoid_f32(ga1.y);
        o1[2] = acc1[2] * inv1 * sigmoid_f32(ga1.z);
        o1[3] = acc1[3] * inv1 * sigmoid_f32(ga1.w);
        o1[4] = acc1[4] * inv1 * sigmoid_f32(gb1.x);
        o1[5] = acc1[5] * inv1 * sigmoid_f32(gb1.y);
        o1[6] = acc1[6] * inv1 * sigmoid_f32(gb1.z);
        o1[7] = acc1[7] * inv1 * sigmoid_f32(gb1.w);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o0[i] = acc0[i] * inv0;
            o1[i] = acc1[i] * inv1;
        }
    }
    float* dst0 = out_base + size_t(qh0) * kQsaHeadDim + lane * 8;
    float* dst1 = dst0 + kQsaHeadDim;
    *reinterpret_cast<float4*>(dst0)     = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(dst0 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
    *reinterpret_cast<float4*>(dst1)     = make_float4(o1[0], o1[1], o1[2], o1[3]);
    *reinterpret_cast<float4*>(dst1 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
}

// Single-split (splits == 1) fused decode attention: writes gated output directly, zero scratch.
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(128)
void qsa_decode_attn_single_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_count,
    float* __restrict__ out) {
    const int kh   = blockIdx.x; // 0..1
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; // 0..3
    const int qh0  = kh * kQsaGqaRatio + wave * 2;

    const uint32_t pos = device_pos[0];
    const uint32_t seq_len = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail = seq_len & 3u;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));

    float q0[8], q1[8];
    load_scaled_q_pair(q, qh0, lane, q0, q1);
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    if (!use_sparse) {
        for (uint32_t p = 0u; p < seq_len; ++p) {
            const uint32_t slot = map_kv_slot(kv_pt, p);
            attend_one_kv_slot<KFmt, VFmt>(slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    } else {
        const uint32_t n_sel = selected_count
            ? min(selected_count[0], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        for (uint32_t bi = 0u; bi < n_sel; ++bi) {
            const uint32_t blk = uint32_t(selected_blocks[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                attend_one_kv_slot<KFmt, VFmt>(
                    base_slot + r, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
            }
        }
        const uint32_t tail_base = n_vis_blocks << 2;
        for (uint32_t r = 0u; r < n_tail; ++r) {
            const uint32_t slot = map_kv_slot(kv_pt, tail_base + r);
            attend_one_kv_slot<KFmt, VFmt>(slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    }

    write_gated_out_pair(out, gate, qh0, lane, l0, acc0, l1, acc1);
}

// Multi-split (splits > 1) wave32 GQA decode partial kernel (zero barriers, zero LDS).
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(128)
void qsa_decode_attn_split_kernel(
    const float* __restrict__ q,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_count,
    float* __restrict__ partials,
    int splits) {
    const int split = blockIdx.x; // 0..splits-1
    const int kh    = blockIdx.y; // 0..1
    const int lane  = threadIdx.x & 31;
    const int wave  = threadIdx.x >> 5; // 0..3
    const int qh0   = kh * kQsaGqaRatio + wave * 2;
    constexpr size_t part_stride = size_t(kQsaHeadDim + 2);

    const uint32_t pos = device_pos[0];
    const uint32_t seq_len = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail = seq_len & 3u;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));

    float q0[8], q1[8];
    load_scaled_q_pair(q, qh0, lane, q0, q1);
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    if (!use_sparse) {
        const uint32_t chunk = (seq_len + uint32_t(splits) - 1u) / uint32_t(splits);
        const uint32_t s_begin = uint32_t(split) * chunk;
        const uint32_t s_end   = min(seq_len, s_begin + chunk);
        for (uint32_t p = s_begin; p < s_end; ++p) {
            const uint32_t slot = map_kv_slot(kv_pt, p);
            attend_one_kv_slot<KFmt, VFmt>(slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    } else {
        const uint32_t n_sel = selected_count
            ? min(selected_count[0], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        const uint32_t b_chunk = (n_sel + uint32_t(splits) - 1u) / uint32_t(splits);
        const uint32_t b_begin = uint32_t(split) * b_chunk;
        const uint32_t b_end   = min(n_sel, b_begin + b_chunk);

        for (uint32_t bi = b_begin; bi < b_end; ++bi) {
            const uint32_t blk = uint32_t(selected_blocks[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                attend_one_kv_slot<KFmt, VFmt>(
                    base_slot + r, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
            }
        }
        // Assign the 0..3 incomplete tail tokens to split 0.
        if (split == 0 && n_tail > 0u) {
            const uint32_t tail_base = n_vis_blocks << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                const uint32_t slot = map_kv_slot(kv_pt, tail_base + r);
                attend_one_kv_slot<KFmt, VFmt>(
                    slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
            }
        }
    }

    float* __restrict__ dst0 = partials + (size_t(qh0) * size_t(splits) + size_t(split)) * part_stride;
    float* __restrict__ dst1 = partials + (size_t(qh0 + 1) * size_t(splits) + size_t(split)) * part_stride;
    if (lane == 0) {
        dst0[0] = m0; dst0[1] = l0;
        dst1[0] = m1; dst1[1] = l1;
    }
    const int d0 = lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst0[2 + d0 + i] = acc0[i];
        dst1[2 + d0 + i] = acc1[i];
    }
}

__global__ __launch_bounds__(256)
void qsa_decode_attn_reduce_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int splits) {
    const int qh  = blockIdx.x; // 0..15
    const int tid = threadIdx.x; // 0..255
    constexpr size_t part_stride = size_t(kQsaHeadDim + 2);
    const float* __restrict__ base = partials + size_t(qh) * size_t(splits) * part_stride;

    float m_max = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float ms = base[size_t(s) * part_stride];
        if (ms > m_max) m_max = ms;
    }

    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* ps = base + size_t(s) * part_stride;
        const float ms = ps[0];
        const float ls = ps[1];
        if (ls > 0.0f && isfinite(ms)) {
            const float w = expf(ms - m_max);
            l_sum += ls * w;
            acc = fmaf(ps[2 + tid], w, acc);
        }
    }

    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    if (gate) {
        val *= sigmoid_f32(gate[size_t(qh) * kQsaHeadDim + tid]);
    }
    out[size_t(qh) * kQsaHeadDim + tid] = val;
}

// Prefill Gated GQA kernel: 1 CTA per (token, kv_head), 4 waves = 8 Q heads share 1 KV head fetch.
// Handles BOTH dense bypass (n_vis_blocks <= 512 or selected_blocks == nullptr) AND
// exact QSA sparse attention (selected_blocks[tok, 0..511] + tail tokens) with fused * sigmoid(gate).
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(128)
void qsa_prefill_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    uint32_t start_pos,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    float* __restrict__ out) {
    const uint32_t tok = blockIdx.x;
    const int kh       = blockIdx.y; // 0..1
    const int lane     = threadIdx.x & 31;
    const int wave     = threadIdx.x >> 5; // 0..3
    const int qh0      = kh * kQsaGqaRatio + wave * 2;

    const uint32_t pos          = start_pos + tok;
    const uint32_t seq_len      = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail       = seq_len & 3u;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));

    const float* __restrict__ q_tok = q + size_t(tok) * (kQsaNumHeads * kQsaHeadDim);
    const float* __restrict__ g_tok = gate ? (gate + size_t(tok) * (kQsaNumHeads * kQsaHeadDim)) : nullptr;
    float* __restrict__ out_tok     = out + size_t(tok) * (kQsaNumHeads * kQsaHeadDim);

    float q0[8], q1[8];
    load_scaled_q_pair(q_tok, qh0, lane, q0, q1);
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    if (!use_sparse) {
        for (uint32_t p = 0u; p < seq_len; ++p) {
            const uint32_t slot = map_kv_slot(kv_pt, p);
            attend_one_kv_slot<KFmt, VFmt>(slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    } else {
        const int32_t* __restrict__ sel_tok = selected_blocks + size_t(tok) * size_t(kQsaTopKBlocks);
        const uint32_t n_sel = selected_counts
            ? min(selected_counts[tok], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        for (uint32_t bi = 0u; bi < n_sel; ++bi) {
            const uint32_t blk = uint32_t(sel_tok[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                attend_one_kv_slot<KFmt, VFmt>(
                    base_slot + r, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
            }
        }
        const uint32_t tail_base = n_vis_blocks << 2;
        for (uint32_t r = 0u; r < n_tail; ++r) {
            const uint32_t slot = map_kv_slot(kv_pt, tail_base + r);
            attend_one_kv_slot<KFmt, VFmt>(slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    }

    write_gated_out_pair(out_tok, g_tok, qh0, lane, l0, acc0, l1, acc1);
}

// ============================================================================
// KvFormat Dispatch Helper
// ============================================================================

template <typename Fn>
void dispatch_kv_formats(KvFormat k_fmt, KvFormat v_fmt, Fn&& fn) {
    auto dispatch_v = [&]<KvFormat KF>() {
        switch (v_fmt) {
            case KvFormat::f16:  fn.template operator()<KF, KvFormat::f16>();  break;
            case KvFormat::q8_0: fn.template operator()<KF, KvFormat::q8_0>(); break;
            case KvFormat::q4_0: fn.template operator()<KF, KvFormat::q4_0>(); break;
            case KvFormat::f32:  fn.template operator()<KF, KvFormat::f32>();  break;
        }
    };
    switch (k_fmt) {
        case KvFormat::f16:  dispatch_v.template operator()<KvFormat::f16>();  break;
        case KvFormat::q8_0: dispatch_v.template operator()<KvFormat::q8_0>(); break;
        case KvFormat::q4_0: dispatch_v.template operator()<KvFormat::q4_0>(); break;
        case KvFormat::f32:  dispatch_v.template operator()<KvFormat::f32>();  break;
    }
}

inline const int32_t* session_page_table(const int32_t* page_table, uint32_t stride, uint32_t session_id) {
    return page_table ? (page_table + size_t(session_id) * size_t(stride)) : nullptr;
}

} // namespace

// ============================================================================
// Public Host Launchers
// ============================================================================

void qsa_qkv_prep_and_store_prefill(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_q_out,
    const QsaIndexerCacheView* idx_cache,
    uint32_t start_pos,
    int tokens,
    hipStream_t stream) {
    require(tokens > 0, "qsa_qkv_prep_and_store_prefill: tokens must be > 0");
    require(q_gate_raw && k_in && v_in && q_norm_w && k_norm_w && q_out,
            "qsa_qkv_prep_and_store_prefill: null required pointer");
    require(kv_cache.cache_k && kv_cache.cache_v,
            "qsa_qkv_prep_and_store_prefill: null KV cache pointer");
    if (!kv_cache.page_table && kv_cache.capacity_tokens > 0) {
        require(start_pos + uint32_t(tokens) <= kv_cache.capacity_tokens,
                "qsa_qkv_prep_and_store_prefill: linear KV capacity exceeded");
    }
    if (idx_q_raw) {
        require(idx_q_norm_w && idx_q_out, "qsa_qkv_prep_and_store_prefill: null idx_q norm/out");
    }
    if (idx_k_raw) {
        require(idx_cache && idx_cache->k_pooled && idx_cache->tail_k_raw && idx_k_norm_w,
                "qsa_qkv_prep_and_store_prefill: null idx_k cache/norm");
    }

    const float theta_scale = host_imrope_theta_scale();
    const int32_t* kv_pt = session_page_table(
        kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);
    const uint32_t n_head_blocks = idx_q_raw
        ? uint32_t(kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads)
        : uint32_t(kQsaNumHeads + kQsaNumKvHeads);

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        hipLaunchKernelGGL(
            (qsa_qkv_prep_prefill_kernel<KF, VF>),
            dim3(n_head_blocks, uint32_t(tokens)),
            dim3(32),
            0,
            stream,
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_out, gate_out,
            static_cast<unsigned char*>(kv_cache.cache_k),
            static_cast<unsigned char*>(kv_cache.cache_v),
            kv_pt,
            idx_q_raw, idx_q_norm_w, idx_q_out,
            start_pos, theta_scale);
    });
    hip_check(hipGetLastError());

    if (idx_k_raw) {
        const int32_t* idx_pt = session_page_table(
            idx_cache->page_table, idx_cache->page_table_stride, idx_cache->session_id);
        if (idx_cache->k_raw_optional) {
            hipLaunchKernelGGL(
                qsa_idx_raw_copy_prefill_kernel,
                dim3(uint32_t(tokens)),
                dim3(32),
                0,
                stream,
                idx_k_raw, idx_cache->k_raw_optional, idx_pt, start_pos);
            hip_check(hipGetLastError());
        }
        const uint32_t end_pos = start_pos + uint32_t(tokens);
        const uint32_t b_begin = start_pos >> 2;
        const uint32_t b_end   = end_pos >> 2;
        const uint32_t n_grid  = (b_end > b_begin) ? (b_end - b_begin) : 1u;
        hipLaunchKernelGGL(
            qsa_idx_k_pool_prefill_kernel,
            dim3(n_grid),
            dim3(32),
            0,
            stream,
            idx_k_raw, idx_k_norm_w,
            idx_cache->k_pooled, idx_cache->tail_k_raw,
            idx_pt, start_pos, uint32_t(tokens), theta_scale);
        hip_check(hipGetLastError());
    }
}

void qsa_qkv_prep_and_store_decode(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_q_out,
    const QsaIndexerCacheView* idx_cache,
    const uint32_t* device_pos,
    hipStream_t stream) {
    require(q_gate_raw && k_in && v_in && q_norm_w && k_norm_w && q_out && device_pos,
            "qsa_qkv_prep_and_store_decode: null required pointer");
    require(kv_cache.cache_k && kv_cache.cache_v,
            "qsa_qkv_prep_and_store_decode: null KV cache pointer");
    if (idx_q_raw) {
        require(idx_q_norm_w && idx_q_out, "qsa_qkv_prep_and_store_decode: null idx_q norm/out");
    }
    if (idx_k_raw) {
        require(idx_cache && idx_cache->k_pooled && idx_cache->tail_k_raw && idx_k_norm_w,
                "qsa_qkv_prep_and_store_decode: null idx_k cache/norm");
    }

    const float theta_scale = host_imrope_theta_scale();
    const int32_t* kv_pt = session_page_table(
        kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);
    const int32_t* idx_pt = idx_cache
        ? session_page_table(idx_cache->page_table, idx_cache->page_table_stride, idx_cache->session_id)
        : nullptr;
    const uint32_t grid_blocks = idx_k_raw
        ? uint32_t(kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads + 1)
        : (idx_q_raw ? uint32_t(kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads)
                     : uint32_t(kQsaNumHeads + kQsaNumKvHeads));

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        hipLaunchKernelGGL(
            (qsa_qkv_prep_decode_kernel<KF, VF>),
            dim3(grid_blocks),
            dim3(32),
            0,
            stream,
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_out, gate_out,
            static_cast<unsigned char*>(kv_cache.cache_k),
            static_cast<unsigned char*>(kv_cache.cache_v),
            kv_pt,
            idx_q_raw, idx_k_raw, idx_q_norm_w, idx_k_norm_w, idx_q_out,
            idx_cache ? idx_cache->k_pooled : nullptr,
            idx_cache ? idx_cache->tail_k_raw : nullptr,
            idx_cache ? idx_cache->k_raw_optional : nullptr,
            idx_pt,
            device_pos,
            theta_scale);
    });
    hip_check(hipGetLastError());
}

void qsa_indexer_rebuild_tail(
    const QsaIndexerCacheView& idx_cache,
    uint32_t new_seq_len,
    hipStream_t stream) {
    if ((new_seq_len & 3u) == 0u) return;
    require(idx_cache.k_raw_optional && idx_cache.tail_k_raw,
            "qsa_indexer_rebuild_tail: requires k_raw_optional and tail_k_raw");
    const int32_t* idx_pt = session_page_table(
        idx_cache.page_table, idx_cache.page_table_stride, idx_cache.session_id);
    hipLaunchKernelGGL(
        qsa_indexer_rebuild_tail_kernel,
        dim3(1),
        dim3(32),
        0,
        stream,
        idx_cache.k_raw_optional, idx_cache.tail_k_raw, idx_pt, new_seq_len);
    hip_check(hipGetLastError());
}

void qsa_indexer_score_prefill(
    const float* idx_q,
    const QsaIndexerCacheView& idx_cache,
    uint32_t start_pos,
    int tokens,
    float* scores_out,
    uint32_t scores_stride,
    bool score_all_tokens,
    hipStream_t stream) {
    require(tokens > 0, "qsa_indexer_score_prefill: tokens must be > 0");
    require(idx_q && idx_cache.k_pooled && scores_out,
            "qsa_indexer_score_prefill: null pointer");
    const uint32_t max_vis = (start_pos + uint32_t(tokens)) >> 2;
    require(scores_stride >= max_vis, "qsa_indexer_score_prefill: scores_stride < max_vis");
    if (max_vis == 0u || (!score_all_tokens && max_vis <= uint32_t(kQsaTopKBlocks))) {
        return;
    }

    const int32_t* idx_pt = session_page_table(
        idx_cache.page_table, idx_cache.page_table_stride, idx_cache.session_id);
    const uint32_t grid_x = std::min(256u, std::max(1u, (max_vis + 7u) >> 3));
    const uint32_t grid_y = (uint32_t(tokens) + 3u) >> 2;

    hipLaunchKernelGGL(
        qsa_indexer_score_prefill_kernel,
        dim3(grid_x, grid_y),
        dim3(128),
        0,
        stream,
        idx_q, idx_cache.k_pooled, idx_pt,
        start_pos, uint32_t(tokens),
        scores_out, scores_stride,
        score_all_tokens ? 1 : 0);
    hip_check(hipGetLastError());
}

void qsa_indexer_score_decode(
    const float* idx_q,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* device_pos,
    float* scores_out,
    bool force_score,
    hipStream_t stream) {
    require(idx_q && idx_cache.k_pooled && device_pos && scores_out,
            "qsa_indexer_score_decode: null pointer");
    const int32_t* idx_pt = session_page_table(
        idx_cache.page_table, idx_cache.page_table_stride, idx_cache.session_id);
    // Fixed 192 CTAs (2 CTAs/CU on RX 7900 XTX) keeps launch shape HIP-Graph invariant.
    hipLaunchKernelGGL(
        qsa_indexer_score_decode_kernel,
        dim3(192),
        dim3(128),
        0,
        stream,
        idx_q, idx_cache.k_pooled, idx_pt, device_pos, scores_out, force_score ? 1 : 0);
    hip_check(hipGetLastError());
}

void qsa_top512_select_prefill(
    const float* scores,
    uint32_t scores_stride,
    uint32_t start_pos,
    int tokens,
    int32_t* selected_blocks_out,
    uint32_t* selected_counts_out,
    hipStream_t stream) {
    require(tokens > 0, "qsa_top512_select_prefill: tokens must be > 0");
    require(scores && selected_blocks_out && selected_counts_out,
            "qsa_top512_select_prefill: null pointer");
    hipLaunchKernelGGL(
        qsa_top512_select_prefill_kernel,
        dim3(uint32_t(tokens)),
        dim3(256),
        0,
        stream,
        scores, scores_stride, start_pos, selected_blocks_out, selected_counts_out);
    hip_check(hipGetLastError());
}

void qsa_top512_select_decode(
    const float* scores,
    const uint32_t* device_pos,
    int32_t* selected_blocks_out,
    uint32_t* selected_count_out,
    hipStream_t stream,
    void* radix_scratch,
    size_t radix_scratch_bytes) {
    require(scores && device_pos && selected_blocks_out && selected_count_out,
            "qsa_top512_select_decode: null pointer");
    if (radix_scratch && radix_scratch_bytes >= qsa_radix_scratch_bytes()) {
        auto* st = static_cast<RadixMultiState*>(radix_scratch);
        hipLaunchKernelGGL(qsa_radix_multi_init_kernel, dim3(1), dim3(256), 0, stream,
                           st, device_pos, selected_count_out);
        hipLaunchKernelGGL((qsa_radix_multi_pass_kernel<0>), dim3(kRadixMultiCtas), dim3(256), 0, stream,
                           scores, device_pos, st);
        hipLaunchKernelGGL((qsa_radix_multi_pass_kernel<1>), dim3(kRadixMultiCtas), dim3(256), 0, stream,
                           scores, device_pos, st);
        hipLaunchKernelGGL((qsa_radix_multi_pass_kernel<2>), dim3(kRadixMultiCtas), dim3(256), 0, stream,
                           scores, device_pos, st);
        hipLaunchKernelGGL(qsa_radix_multi_count_kernel, dim3(kRadixMultiCtas), dim3(256), 0, stream,
                           scores, device_pos, st);
        hipLaunchKernelGGL(qsa_radix_multi_gather_kernel, dim3(kRadixMultiCtas), dim3(256), 0, stream,
                           scores, device_pos, st, selected_blocks_out);
        hip_check(hipGetLastError());
        return;
    }
    hipLaunchKernelGGL(
        qsa_top512_select_decode_kernel,
        dim3(1),
        dim3(256),
        0,
        stream,
        scores, device_pos, selected_blocks_out, selected_count_out);
    hip_check(hipGetLastError());
}

void qsa_decode_attn(
    const float* q,
    const float* gate,
    const QsaKvCacheView& kv_cache,
    const uint32_t* device_pos,
    const int32_t* selected_blocks,
    const uint32_t* selected_count,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    int max_splits,
    hipStream_t stream) {
    require(q && kv_cache.cache_k && kv_cache.cache_v && device_pos && out,
            "qsa_decode_attn: null required pointer");
    int splits = std::clamp(max_splits, 1, kQsaMaxDecodeSplits);
    if (!workspace || workspace_bytes < qsa_decode_attn_workspace_bytes(2)) {
        splits = 1;
    } else {
        while (splits > 1 && workspace_bytes < qsa_decode_attn_workspace_bytes(splits)) {
            --splits;
        }
    }

    const int32_t* kv_pt = session_page_table(
        kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);

    if (splits == 1) {
        dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
            hipLaunchKernelGGL(
                (qsa_decode_attn_single_kernel<KF, VF>),
                dim3(uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q, gate,
                static_cast<const unsigned char*>(kv_cache.cache_k),
                static_cast<const unsigned char*>(kv_cache.cache_v),
                kv_pt, device_pos, selected_blocks, selected_count, out);
        });
        hip_check(hipGetLastError());
        return;
    }

    float* partials = static_cast<float*>(workspace);
    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        hipLaunchKernelGGL(
            (qsa_decode_attn_split_kernel<KF, VF>),
            dim3(uint32_t(splits), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            q,
            static_cast<const unsigned char*>(kv_cache.cache_k),
            static_cast<const unsigned char*>(kv_cache.cache_v),
            kv_pt, device_pos, selected_blocks, selected_count, partials, splits);
    });
    hip_check(hipGetLastError());

    hipLaunchKernelGGL(
        qsa_decode_attn_reduce_kernel,
        dim3(uint32_t(kQsaNumHeads)),
        dim3(256),
        0,
        stream,
        partials, gate, out, splits);
    hip_check(hipGetLastError());
}

void qsa_decode_select_and_attn(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* device_pos,
    uint32_t max_blocks,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    int max_splits,
    hipStream_t stream) {
    require(q && idx_q && out && device_pos, "qsa_decode_select_and_attn: null pointer");
    const size_t scores_bytes   = qsa_align_up(size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(kQsaTopKBlocks) * sizeof(int32_t));
    const size_t count_bytes    = qsa_align_up(sizeof(uint32_t));
    const size_t radix_bytes    = qsa_radix_scratch_bytes();
    const size_t header_bytes   = scores_bytes + selected_bytes + count_bytes + radix_bytes;
    require(workspace && workspace_bytes >= header_bytes,
            "qsa_decode_select_and_attn: workspace too small");

    unsigned char* ws = static_cast<unsigned char*>(workspace);
    float*    scores_buf   = reinterpret_cast<float*>(ws);
    int32_t*  selected_buf = reinterpret_cast<int32_t*>(ws + scores_bytes);
    uint32_t* count_buf    = reinterpret_cast<uint32_t*>(ws + scores_bytes + selected_bytes);
    void*     radix_buf    = ws + scores_bytes + selected_bytes + count_bytes;
    void*     attn_ws      = (workspace_bytes > header_bytes) ? (ws + header_bytes) : nullptr;
    size_t    attn_ws_bytes = (workspace_bytes > header_bytes) ? (workspace_bytes - header_bytes) : 0;

    qsa_indexer_score_decode(idx_q, idx_cache, device_pos, scores_buf, false, stream);
    qsa_top512_select_decode(scores_buf, device_pos, selected_buf, count_buf, stream, radix_buf, radix_bytes);
    qsa_decode_attn(
        q, gate, kv_cache, device_pos, selected_buf, count_buf,
        out, attn_ws, attn_ws_bytes, max_splits, stream);
}

void qsa_prefill_attn_with_selection(
    const float* q,
    const float* gate,
    const QsaKvCacheView& kv_cache,
    uint32_t start_pos,
    int tokens,
    const int32_t* selected_blocks,
    const uint32_t* selected_counts,
    float* out,
    hipStream_t stream) {
    require(tokens > 0, "qsa_prefill_attn_with_selection: tokens must be > 0");
    require(q && kv_cache.cache_k && kv_cache.cache_v && out,
            "qsa_prefill_attn_with_selection: null pointer");
    const int32_t* kv_pt = session_page_table(
        kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        hipLaunchKernelGGL(
            (qsa_prefill_attn_kernel<KF, VF>),
            dim3(uint32_t(tokens), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            q, gate,
            static_cast<const unsigned char*>(kv_cache.cache_k),
            static_cast<const unsigned char*>(kv_cache.cache_v),
            kv_pt, start_pos, selected_blocks, selected_counts, out);
    });
    hip_check(hipGetLastError());
}

void qsa_prefill_attn(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    uint32_t start_pos,
    int tokens,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream) {
    require(tokens > 0, "qsa_prefill_attn: tokens must be > 0");
    require(q && out, "qsa_prefill_attn: null q/out pointer");

    const uint32_t max_vis = (start_pos + uint32_t(tokens)) >> 2;
    if (max_vis <= uint32_t(kQsaTopKBlocks)) {
        // Dense bypass: all visible blocks + tail fit within the 512-block budget.
        qsa_prefill_attn_with_selection(
            q, gate, kv_cache, start_pos, tokens, nullptr, nullptr, out, stream);
        return;
    }

    require(idx_q && idx_cache.k_pooled, "qsa_prefill_attn: null indexer inputs above 2048 tokens");
    const size_t need = qsa_prefill_workspace_bytes(tokens, max_vis);
    require(workspace && workspace_bytes >= need, "qsa_prefill_attn: workspace too small");

    const size_t scores_bytes   = qsa_align_up(size_t(tokens) * size_t(max_vis) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(tokens) * size_t(kQsaTopKBlocks) * sizeof(int32_t));
    unsigned char* ws = static_cast<unsigned char*>(workspace);
    float*    scores_buf   = reinterpret_cast<float*>(ws);
    int32_t*  selected_buf = reinterpret_cast<int32_t*>(ws + scores_bytes);
    uint32_t* counts_buf   = reinterpret_cast<uint32_t*>(ws + scores_bytes + selected_bytes);

    qsa_indexer_score_prefill(idx_q, idx_cache, start_pos, tokens, scores_buf, max_vis, false, stream);
    qsa_top512_select_prefill(scores_buf, max_vis, start_pos, tokens, selected_buf, counts_buf, stream);
    qsa_prefill_attn_with_selection(
        q, gate, kv_cache, start_pos, tokens, selected_buf, counts_buf, out, stream);
}

} // namespace g4::qwen4
