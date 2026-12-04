#include "qwen4_35b_attn.hpp"

#include "g4/gpu_arch.hpp"
#include "arch/gfx11/qsa_wmma_gfx11.hpp"
#include "arch/gfx12/qsa_wmma_gfx12.hpp"

#include <hip/hip_cooperative_groups.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>

namespace g4::qwen4 {
namespace {

namespace cg = cooperative_groups;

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

inline float host_imrope_log2_theta_scale() noexcept {
    // Matches vendor/llama.cpp/ggml/src/ggml-cuda/rope.cu:489:
    //   theta_scale = powf(freq_base, -2.0f / n_dims)
    //   powf(theta_scale, lane) == exp2f(lane * log2f(theta_scale))
    return (-2.0f / float(kQsaRopeDims)) * std::log2(kQsaRopeFreqBase);
}

// Per-device cached cooperative launch capability check (safe across heterogeneous multi-GPU).
struct CoopDeviceInfo {
    std::atomic<uint8_t> ready{0};
    int coop_supported = 0;
    int sm_count = 0;
};

inline CoopDeviceInfo& coop_device_slot(int dev) noexcept {
    static CoopDeviceInfo slots[g4::gpu_arch::kMaxCachedDevices]{};
    return slots[dev];
}

inline bool query_coop_launch_ok(const void* kernel_fn, int grid_ctas, int block_threads) noexcept {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= g4::gpu_arch::kMaxCachedDevices) {
        return false;
    }
    auto& slot = coop_device_slot(dev);
    if (slot.ready.load(std::memory_order_acquire) != 2u) {
        int coop = 0;
        int sms = 0;
        if (hipDeviceGetAttribute(&coop, hipDeviceAttributeCooperativeLaunch, dev) == hipSuccess &&
            hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess) {
            slot.coop_supported = coop;
            slot.sm_count = sms;
            slot.ready.store(2u, std::memory_order_release);
        } else {
            return false;
        }
    }
    if (!slot.coop_supported || slot.sm_count <= 0) return false;
    int max_blocks_per_sm = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_fn, block_threads, 0) != hipSuccess) {
        return false;
    }
    return (max_blocks_per_sm * slot.sm_count) >= grid_ctas;
}

// ============================================================================
// Device Wave32 Primitives, BlockQ8_1 Quantization & Paged Slot Addressing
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
//   theta = float(pos) * exp2f(float(lane) * log2_theta_scale)
//   (x0', x1') = (x0 * cos - x1 * sin, x0 * sin + x1 * cos)
// Channels 64..head_dim-1 are left untouched.
__device__ __forceinline__ void apply_imrope64_pair(
    float& v0,
    float& v1,
    uint32_t pos,
    int lane,
    float log2_theta_scale) {
    const float theta = float(pos) * exp2f(float(lane) * log2_theta_scale);
    float s, c;
    sincosf(theta, &s, &c);
    const float r0 = v0 * c - v1 * s;
    const float r1 = v0 * s + v1 * c;
    v0 = r0;
    v1 = r1;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Emit one 32-element BlockQ8_1 from a full wave32 where lane l holds element l.
// Matches src/quant/gemv_decode.hip:k_quant_q8_1_vec verbatim.
__device__ __forceinline__ void emit_block_q8_1_wave32(
    float val,
    int lane,
    g4::quant::BlockQ8_1* __restrict__ dst_blk) {
    const float amax = wave_max(fabsf(val));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qv = __float2int_rn(val * id);
    dst_blk->qs[lane] = static_cast<int8_t>(qv);

    int sum_q = qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor(sum_q, off, 32);
    }
    if (lane == 0) {
        const __half dh = __float2half(d);
        const __half sh = __float2half(d * static_cast<float>(sum_q));
        __builtin_memcpy(&dst_blk->d, &dh, sizeof(uint16_t));
        __builtin_memcpy(&dst_blk->s, &sh, sizeof(uint16_t));
    }
}

// Emit 8 BlockQ8_1 blocks (256 elements) from a wave32 where lane l holds 8 contiguous
// elements [8*l .. 8*l+7]: 4 consecutive lanes (lane & 3) form one 32-element block.
__device__ __forceinline__ void emit_head256_q8_1_contig8(
    const float v[8],
    int lane,
    g4::quant::BlockQ8_1* __restrict__ head_q8_dst) {
    const int blk = lane >> 2;  // 0..7
    const int sub = lane & 3;   // 0..3 -> elements [sub*8 .. sub*8+7]

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = __float2int_rn(v[0] * id);
    const int q1 = __float2int_rn(v[1] * id);
    const int q2 = __float2int_rn(v[2] * id);
    const int q3 = __float2int_rn(v[3] * id);
    const int q4 = __float2int_rn(v[4] * id);
    const int q5 = __float2int_rn(v[5] * id);
    const int q6 = __float2int_rn(v[6] * id);
    const int q7 = __float2int_rn(v[7] * id);

    const uint32_t p0 =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    const uint32_t p1 =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q4)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q5))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q6))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q7))) << 24);

    g4::quant::BlockQ8_1& out_b = head_q8_dst[blk];
    __builtin_memcpy(out_b.qs + sub * 8 + 0, &p0, sizeof(uint32_t));
    __builtin_memcpy(out_b.qs + sub * 8 + 4, &p1, sizeof(uint32_t));

    int sum_q = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    if (sub == 0) {
        const __half dh = __float2half(d);
        const __half sh = __float2half(d * static_cast<float>(sum_q));
        __builtin_memcpy(&out_b.d, &dh, sizeof(uint16_t));
        __builtin_memcpy(&out_b.s, &sh, sizeof(uint16_t));
    }
}

// ============================================================================
// 0. Fused BF16 Indexer q_proj + k_proj Decode Kernel
// ============================================================================
// 4 output rows per CTA, 8 waves (256 threads) split across K (register-shared x):
//   - For 512 + 128 = 640 rows: 160 CTAs x 8 waves = 1,280 waves (saturates 96 CUs).
//   - Zero global atomics, zero workspace, 128 B LDS, deterministic FP32 reduction.
template <int RowsPerCta, int Waves>
__global__ __launch_bounds__(Waves * 32)
void qsa_idx_qk_proj_bf16_decode_kernel(
    const uint16_t* __restrict__ wq,
    const uint16_t* __restrict__ wk,
    const float* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yk,
    int cols,
    int q_rows,
    int k_rows) {
    constexpr int kThreads = Waves * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int b = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * RowsPerCta;
    const int total = q_rows + k_rows;
    const int n8 = cols >> 3;

    const float4* __restrict__ x_row = reinterpret_cast<const float4*>(x + size_t(b) * size_t(cols));

    const uint4* w_ptr[RowsPerCta];
    #pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) {
        const int gr = row0 + r;
        if (gr < total) {
            const bool is_q = (gr < q_rows);
            const int lr = is_q ? gr : (gr - q_rows);
            w_ptr[r] = reinterpret_cast<const uint4*>((is_q ? wq : wk) + size_t(lr) * size_t(cols));
        } else {
            w_ptr[r] = nullptr;
        }
    }

    float acc[RowsPerCta];
    #pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) {
        acc[r] = 0.0f;
    }

    for (int i = tid; i < n8; i += kThreads) {
        const float4 x0 = x_row[i * 2 + 0];
        const float4 x1 = x_row[i * 2 + 1];
        uint4 wv[RowsPerCta];
        #pragma unroll
        for (int r = 0; r < RowsPerCta; ++r) {
            wv[r] = w_ptr[r] ? w_ptr[r][i] : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int r = 0; r < RowsPerCta; ++r) {
            acc[r] = fmaf(__uint_as_float(wv[r].x << 16),         x0.x, acc[r]);
            acc[r] = fmaf(__uint_as_float(wv[r].x & 0xFFFF0000u), x0.y, acc[r]);
            acc[r] = fmaf(__uint_as_float(wv[r].y << 16),         x0.z, acc[r]);
            acc[r] = fmaf(__uint_as_float(wv[r].y & 0xFFFF0000u), x0.w, acc[r]);
            acc[r] = fmaf(__uint_as_float(wv[r].z << 16),         x1.x, acc[r]);
            acc[r] = fmaf(__uint_as_float(wv[r].z & 0xFFFF0000u), x1.y, acc[r]);
            acc[r] = fmaf(__uint_as_float(wv[r].w << 16),         x1.z, acc[r]);
            acc[r] = fmaf(__uint_as_float(wv[r].w & 0xFFFF0000u), x1.w, acc[r]);
        }
    }

    __shared__ float s_red[Waves][RowsPerCta];
    #pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) {
        acc[r] = wave_sum(acc[r]);
        if (lane == 0) {
            s_red[wave][r] = acc[r];
        }
    }
    __syncthreads();

    if (tid < RowsPerCta) {
        const int gr = row0 + tid;
        if (gr < total) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < Waves; ++w) {
                tot += s_red[w][tid];
            }
            if (gr < q_rows) {
                yq[size_t(b) * size_t(q_rows) + size_t(gr)] = tot;
            } else {
                yk[size_t(b) * size_t(k_rows) + size_t(gr - q_rows)] = tot;
            }
        }
    }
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

__device__ __forceinline__ void unpack_f16_u4_to_f8(uint4 u, float out[8]) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    const float2 f2 = __half22float2(h[2]);
    const float2 f3 = __half22float2(h[3]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ float dot_f16_u4_with_q8(uint4 u, const float q[8]) {
    float f[8];
    unpack_f16_u4_to_f8(u, f);
    float d = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) d = fmaf(q[i], f[i], d);
    return d;
}

__device__ __forceinline__ void fma_f16_u4_into_acc(uint4 u, float p, float acc[8]) {
    float f[8];
    unpack_f16_u4_to_f8(u, f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, f[i], acc[i]);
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
    float log2_theta_scale) {
    const int lane = threadIdx.x;

    if (kind < kQsaNumHeads) {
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
        apply_imrope64_pair(qv[0], qv[1], pos, lane, log2_theta_scale);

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
        apply_imrope64_pair(kv[0], kv[1], pos, lane, log2_theta_scale);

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
        apply_imrope64_pair(qv[0], qv[1], pos, lane, log2_theta_scale);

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
    float log2_theta_scale) {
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
    apply_imrope64_pair(mean_v[0], mean_v[1], blk << 2, lane, log2_theta_scale);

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
    float log2_theta_scale) {
    const uint32_t pos = device_pos[0];
    const int kind = blockIdx.x;
    const int lane = threadIdx.x;

    if (kind < kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads) {
        qkv_prep_head_wave<KFmt, VFmt>(
            kind, 0u, pos,
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_out, gate_out, cache_k, cache_v, kv_pt,
            idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale);
        return;
    }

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

    float mean_v[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int d = (b << 5) + lane;
        const float k0 = tail_k_raw[0 * kQsaIdxHeadDim + d];
        const float k1 = tail_k_raw[1 * kQsaIdxHeadDim + d];
        const float k2 = tail_k_raw[2 * kQsaIdxHeadDim + d];
        mean_v[b] = 0.25f * (((k0 + k1) + k2) + k3[b]);
    }
    pool_and_store_idx_block_wave(mean_v, idx_k_norm_w, pos >> 2, k_pooled, idx_pt, log2_theta_scale);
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
    float log2_theta_scale) {
    const int kind = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t pos = start_pos + tok;
    qkv_prep_head_wave<KFmt, VFmt>(
        kind, tok, pos,
        q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, cache_k, cache_v, kv_pt,
        idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale);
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
    float log2_theta_scale) {
    const int lane = threadIdx.x;
    const uint32_t end_pos = start_pos + tokens;
    const uint32_t b_begin = start_pos >> 2;
    const uint32_t b_end   = end_pos >> 2;
    const uint32_t n_new   = (b_end > b_begin) ? (b_end - b_begin) : 0u;
    const uint32_t bid     = blockIdx.x;

    if (n_new == 0u) {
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
    pool_and_store_idx_block_wave(mean_v, idx_k_norm_w, blk, k_pooled, idx_pt, log2_theta_scale);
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
    const int hw     = tid >> 4;
    const int h_lane = tid & 15;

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

// Prefill indexer scorer: 8 query tokens staged in 16 KiB LDS -> 8x k_pooled HBM reuse
// with vectorized float4 LDS reads (256 threads = 16 half-waves/CTA).
__global__ __launch_bounds__(256)
void qsa_indexer_score_prefill_kernel(
    const float* __restrict__ idx_q,
    const uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt,
    uint32_t start_pos,
    uint32_t tokens,
    float* __restrict__ scores_out,
    uint32_t scores_stride,
    int score_all_tokens) {
    constexpr int kQTile = 8;
    const uint32_t tok0 = blockIdx.y * uint32_t(kQTile);
    if (tok0 >= tokens) return;
    const uint32_t q_count = min(uint32_t(kQTile), tokens - tok0);

    const uint32_t max_vis = (start_pos + tok0 + q_count) >> 2;
    if (!score_all_tokens && max_vis <= uint32_t(kQsaTopKBlocks)) {
        return;
    }

    __shared__ float s_q[kQTile][kQsaIdxNumHeads][kQsaIdxHeadDim];
    const int tid = threadIdx.x;
    const uint32_t total_f4 = q_count * uint32_t(kQsaIdxNumHeads * (kQsaIdxHeadDim >> 2));
    const float4* __restrict__ q_src4 =
        reinterpret_cast<const float4*>(idx_q + size_t(tok0) * (kQsaIdxNumHeads * kQsaIdxHeadDim));
    float4* s_q4 = reinterpret_cast<float4*>(s_q);
    for (uint32_t i = uint32_t(tid); i < total_f4; i += 256u) {
        s_q4[i] = q_src4[i];
    }
    __syncthreads();

    const int hw     = tid >> 4; // 0..15
    const int h_lane = tid & 15; // 0..15 -> [8*h_lane .. 8*h_lane+7]
    const int f4_idx = h_lane * 2;
    const uint32_t stride = gridDim.x * 16u;

    for (uint32_t b = blockIdx.x * 16u + uint32_t(hw); b < max_vis; b += stride) {
        const uint32_t blk_slot = map_idx_block_slot(idx_pt, b);
        float kv[8];
        load_idx_k8(k_pooled, blk_slot, h_lane, kv);

        for (uint32_t qt = 0; qt < q_count; ++qt) {
            const uint32_t n_vis_t = (start_pos + tok0 + qt + 1u) >> 2;
            if ((!score_all_tokens && n_vis_t <= uint32_t(kQsaTopKBlocks)) || b >= n_vis_t) {
                continue;
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            auto dot_head = [&](int h) {
                const float4* p = reinterpret_cast<const float4*>(s_q[qt][h]) + f4_idx;
                const float4 a = p[0];
                const float4 c = p[1];
                float acc = 0.0f;
                acc = fmaf(a.x, kv[0], acc); acc = fmaf(a.y, kv[1], acc);
                acc = fmaf(a.z, kv[2], acc); acc = fmaf(a.w, kv[3], acc);
                acc = fmaf(c.x, kv[4], acc); acc = fmaf(c.y, kv[5], acc);
                acc = fmaf(c.z, kv[6], acc); acc = fmaf(c.w, kv[7], acc);
                return halfwave_sum(acc);
            };
            d0 = dot_head(0);
            d1 = dot_head(1);
            d2 = dot_head(2);
            d3 = dot_head(3);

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
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = uint32_t(-int32_t(bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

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
        const int shift        = shifts[pass];
        const uint32_t nb      = nbins[pass];
        const uint32_t bmask   = masks[pass];
        const uint32_t b_per_t = nb >> 8;

        for (uint32_t i = uint32_t(tid); i < nb; i += 256u) {
            s_hist[i] = 0u;
        }
        __syncthreads();

        for (uint32_t b = uint32_t(tid); b < n_vis; b += 256u) {
            const uint32_t key = float_to_ordered_key(row_scores[b]);
            if (pass == 0) {
                const uint32_t bin = (key >> 21) & 0x7FFu;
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

        const uint32_t hi_bin = nb - 1u - uint32_t(tid) * b_per_t;
        uint32_t local_sum = 0u;
        for (uint32_t j = 0; j < b_per_t; ++j) {
            local_sum += s_hist[hi_bin - j];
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

// Device helper: CTA-0 descending suffix scan on st->g_hist[0..kNBins-1], updates
// st->{gt_count, remaining, prefix, prefix_mask} and zeroes st->g_hist for next pass.
template <int Pass>
__device__ __forceinline__ void radix_cta0_suffix_scan(
    RadixMultiState* __restrict__ st,
    uint32_t tid,
    int lane,
    int wave,
    uint32_t s_wave_totals[8],
    uint32_t& s_best_bin,
    uint32_t& s_gt_add) {
    constexpr int kShift      = (Pass == 0) ? 21 : ((Pass == 1) ? 10 : 0);
    constexpr uint32_t kNBins = (Pass == 2) ? 1024u : 2048u;
    constexpr uint32_t kMask  = kNBins - 1u;
    constexpr uint32_t kBPerT = kNBins >> 8;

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

// Device helper: 64-CTA cooperative radix histogram pass (Pass 0, 1, or 2) + CTA-0 suffix scan.
template <int Pass>
__device__ __forceinline__ void radix_coop_pass(
    cg::grid_group& grid,
    const float* __restrict__ scores,
    uint32_t n_vis,
    uint32_t cid,
    uint32_t tid,
    int lane,
    int wave,
    RadixMultiState* __restrict__ st,
    uint32_t s_hist[2048],
    uint32_t s_wave_totals[8],
    uint32_t& s_best_bin,
    uint32_t& s_gt_add) {
    constexpr int kShift          = (Pass == 0) ? 21 : ((Pass == 1) ? 10 : 0);
    constexpr uint32_t kNBins     = (Pass == 2) ? 1024u : 2048u;
    constexpr uint32_t kMask      = kNBins - 1u;
    constexpr uint32_t kZeroP0Bin = 0x80000000u >> 21;

    const uint32_t chunk = (n_vis + kRadixMultiCtas - 1u) / kRadixMultiCtas;
    const uint32_t begin = cid * chunk;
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
                const uint64_t zero_mask = __ballot(bin == kZeroP0Bin);
                if (bin == kZeroP0Bin) {
                    if (lane == __builtin_ctzll(zero_mask)) {
                        atomicAdd(&s_hist[kZeroP0Bin], uint32_t(__builtin_popcountll(zero_mask)));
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

    grid.sync();
    if (cid == 0u) {
        radix_cta0_suffix_scan<Pass>(st, tid, lane, wave, s_wave_totals, s_best_bin, s_gt_add);
    }
    grid.sync();
}

// Device helper: 64-CTA cooperative Count + deterministic Gather into out_blocks[0..511].
__device__ __forceinline__ void radix_coop_count_and_gather(
    cg::grid_group& grid,
    const float* __restrict__ scores,
    uint32_t n_vis,
    uint32_t cid,
    uint32_t tid,
    int lane,
    int wave,
    RadixMultiState* __restrict__ st,
    int32_t* __restrict__ out_blocks,
    uint32_t s_wave_gt[8],
    uint32_t s_wave_eq[8],
    uint32_t& s_gt_cursor,
    uint32_t& s_eq_cursor) {
    const uint32_t chunk = (n_vis + kRadixMultiCtas - 1u) / kRadixMultiCtas;
    const uint32_t begin = cid * chunk;
    const uint32_t end   = min(n_vis, begin + chunk);
    const uint32_t thresh = st->prefix;

    // 1. Count gt/eq per CTA
    if (begin >= end) {
        if (tid == 0u) {
            st->g_cta_gt[cid] = 0u;
            st->g_cta_eq[cid] = 0u;
        }
    } else {
        uint32_t c_gt = 0u;
        uint32_t c_eq = 0u;
        for (uint32_t b = begin + tid; b < end; b += 256u) {
            const uint32_t key = float_to_ordered_key(scores[b]);
            c_gt += uint32_t(key > thresh);
            c_eq += uint32_t(key == thresh);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            c_gt += __shfl_xor(c_gt, off, 32);
            c_eq += __shfl_xor(c_eq, off, 32);
        }
        if (lane == 0) {
            s_wave_gt[wave] = c_gt;
            s_wave_eq[wave] = c_eq;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t tgt = 0u, teq = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tgt += s_wave_gt[w];
                teq += s_wave_eq[w];
            }
            st->g_cta_gt[cid] = tgt;
            st->g_cta_eq[cid] = teq;
        }
    }

    grid.sync();

    // 2. Deterministic ascending-index Gather
    const uint32_t my_gt_cnt = st->g_cta_gt[cid];
    const uint32_t my_eq_cnt = st->g_cta_eq[cid];
    if (my_gt_cnt != 0u || my_eq_cnt != 0u) {
        const uint32_t gt_count = st->gt_count;
        const uint32_t need_eq  = uint32_t(kQsaTopKBlocks) - gt_count;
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

        if (my_gt_cnt != 0u || s_eq_cursor < need_eq) {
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
    }
}

// Single-launch 64-CTA cooperative Top-512 radix selector (replaces 6 separate launches!).
__global__ __launch_bounds__(256)
void qsa_radix_multi_coop_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ device_pos,
    RadixMultiState* __restrict__ st,
    int32_t* __restrict__ out_blocks,
    uint32_t* __restrict__ out_count) {
    const uint32_t n_vis = (device_pos[0] + 1u) >> 2;
    const uint32_t cid   = blockIdx.x;
    const uint32_t tid   = threadIdx.x;

    if (n_vis <= uint32_t(kQsaTopKBlocks)) {
        if (cid == 0u && tid == 0u) {
            *out_count = n_vis;
        }
        return;
    }

    cg::grid_group grid = cg::this_grid();
    const int lane = int(tid & 31u);
    const int wave = int(tid >> 5);

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_wave_gt[8];
    __shared__ uint32_t s_wave_eq[8];
    __shared__ uint32_t s_best_bin;
    __shared__ uint32_t s_gt_add;
    __shared__ uint32_t s_gt_cursor;
    __shared__ uint32_t s_eq_cursor;

    // Parallel clear of st->g_hist (2048 words / 64 CTAs = 32 words/CTA).
    if (tid < 32u) {
        st->g_hist[cid * 32u + tid] = 0u;
    }
    if (cid == 0u && tid == 0u) {
        st->prefix      = 0u;
        st->prefix_mask = 0u;
        st->remaining   = uint32_t(kQsaTopKBlocks);
        st->gt_count    = 0u;
        *out_count      = uint32_t(kQsaTopKBlocks);
    }
    grid.sync();

    radix_coop_pass<0>(grid, scores, n_vis, cid, tid, lane, wave, st,
                       s_hist, s_wave_totals, s_best_bin, s_gt_add);
    radix_coop_pass<1>(grid, scores, n_vis, cid, tid, lane, wave, st,
                       s_hist, s_wave_totals, s_best_bin, s_gt_add);
    radix_coop_pass<2>(grid, scores, n_vis, cid, tid, lane, wave, st,
                       s_hist, s_wave_totals, s_best_bin, s_gt_add);
    radix_coop_count_and_gather(grid, scores, n_vis, cid, tid, lane, wave, st,
                                out_blocks, s_wave_gt, s_wave_eq, s_gt_cursor, s_eq_cursor);
}

// Non-cooperative fallback kernels for GPUs without cooperative launch support.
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

template <int Pass>
__global__ __launch_bounds__(256)
void qsa_radix_multi_pass_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ device_pos,
    RadixMultiState* __restrict__ st) {
    const uint32_t n_vis = (device_pos[0] + 1u) >> 2;
    if (n_vis <= uint32_t(kQsaTopKBlocks)) return;

    constexpr int kShift          = (Pass == 0) ? 21 : ((Pass == 1) ? 10 : 0);
    constexpr uint32_t kNBins     = (Pass == 2) ? 1024u : 2048u;
    constexpr uint32_t kMask      = kNBins - 1u;
    constexpr uint32_t kZeroP0Bin = 0x80000000u >> 21;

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
                const uint64_t zero_mask = __ballot(bin == kZeroP0Bin);
                if (bin == kZeroP0Bin) {
                    if (lane == __builtin_ctzll(zero_mask)) {
                        atomicAdd(&s_hist[kZeroP0Bin], uint32_t(__builtin_popcountll(zero_mask)));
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
    radix_cta0_suffix_scan<Pass>(st, tid, lane, wave, s_wave_totals, s_best_bin, s_gt_add);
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
// 4. Wave32 4-Key-Prefetch Gated GQA Decode Attention + Single-Launch Coop
// ============================================================================

__device__ __forceinline__ void load_scaled_q_one(
    const float* __restrict__ q_base,
    int qh,
    int lane,
    float q[8]) {
    const float* p = q_base + size_t(qh) * kQsaHeadDim + lane * 8;
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    q[0] = a.x * kQsaAttnScale; q[1] = a.y * kQsaAttnScale;
    q[2] = a.z * kQsaAttnScale; q[3] = a.w * kQsaAttnScale;
    q[4] = b.x * kQsaAttnScale; q[5] = b.y * kQsaAttnScale;
    q[6] = b.z * kQsaAttnScale; q[7] = b.w * kQsaAttnScale;
}

template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_1_kv_slot_single_q(
    uint32_t slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q[8],
    float& m,
    float& l,
    float acc[8]) {
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));

    float kv[8];
    load_head_8_contig_d256<KFmt>(base_k + size_t(slot) * k_tok_bytes, lane, kv);
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dot = fmaf(q[i], kv[i], dot);
    }
    dot = wave_sum(dot);

    const float m_new = fmaxf(m, dot);
    const float a = (l > 0.0f) ? expf(m - m_new) : 0.0f;
    const float p = expf(dot - m_new);
    m = m_new;
    l = fmaf(l, a, p);

    float vv[8];
    load_head_8_contig_d256<VFmt>(base_v + size_t(slot) * v_tok_bytes, lane, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = fmaf(acc[i], a, p * vv[i]);
    }
}

// High-MLP 4-contiguous-slot attention step (matches 4-token QSA blocks & 4-aligned dense spans).
// Issues 4 back-to-back K loads -> 1 online-softmax rescale -> 4 back-to-back V loads.
template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_4_kv_slots_single_q(
    uint32_t base_slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q[8],
    float& m,
    float& l,
    float acc[8]) {
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));

    const unsigned char* __restrict__ pk0 = base_k + size_t(base_slot) * k_tok_bytes;
    float d0, d1, d2, d3;

    if constexpr (KFmt == KvFormat::f16) {
        // Issue all 4 uint4 (128-bit) K loads back-to-back (only 16 VGPRs total!).
        const uint4 ku0 = reinterpret_cast<const uint4*>(pk0 + 0 * k_tok_bytes)[lane];
        const uint4 ku1 = reinterpret_cast<const uint4*>(pk0 + 1 * k_tok_bytes)[lane];
        const uint4 ku2 = reinterpret_cast<const uint4*>(pk0 + 2 * k_tok_bytes)[lane];
        const uint4 ku3 = reinterpret_cast<const uint4*>(pk0 + 3 * k_tok_bytes)[lane];
        d0 = wave_sum(dot_f16_u4_with_q8(ku0, q));
        d1 = wave_sum(dot_f16_u4_with_q8(ku1, q));
        d2 = wave_sum(dot_f16_u4_with_q8(ku2, q));
        d3 = wave_sum(dot_f16_u4_with_q8(ku3, q));
    } else {
        auto dot_row = [&](const unsigned char* r) {
            float kv[8];
            load_head_8_contig_d256<KFmt>(r, lane, kv);
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(q[i], kv[i], d);
            return wave_sum(d);
        };
        d0 = dot_row(pk0 + 0 * k_tok_bytes);
        d1 = dot_row(pk0 + 1 * k_tok_bytes);
        d2 = dot_row(pk0 + 2 * k_tok_bytes);
        d3 = dot_row(pk0 + 3 * k_tok_bytes);
    }

    const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
    const float m_new = fmaxf(m, m_blk);
    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
    const float p0 = expf(d0 - m_new);
    const float p1 = expf(d1 - m_new);
    const float p2 = expf(d2 - m_new);
    const float p3 = expf(d3 - m_new);
    m = m_new;
    l = fmaf(l, alpha, (p0 + p1) + (p2 + p3));

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] *= alpha;
    }

    const unsigned char* __restrict__ pv0 = base_v + size_t(base_slot) * v_tok_bytes;
    if constexpr (VFmt == KvFormat::f16) {
        // Issue all 4 uint4 (128-bit) V loads back-to-back (reusing the 16 K VGPRs).
        const uint4 vu0 = reinterpret_cast<const uint4*>(pv0 + 0 * v_tok_bytes)[lane];
        const uint4 vu1 = reinterpret_cast<const uint4*>(pv0 + 1 * v_tok_bytes)[lane];
        const uint4 vu2 = reinterpret_cast<const uint4*>(pv0 + 2 * v_tok_bytes)[lane];
        const uint4 vu3 = reinterpret_cast<const uint4*>(pv0 + 3 * v_tok_bytes)[lane];
        fma_f16_u4_into_acc(vu0, p0, acc);
        fma_f16_u4_into_acc(vu1, p1, acc);
        fma_f16_u4_into_acc(vu2, p2, acc);
        fma_f16_u4_into_acc(vu3, p3, acc);
    } else {
        const float ps[4] = {p0, p1, p2, p3};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float vv[8];
            load_head_8_contig_d256<VFmt>(pv0 + size_t(r) * v_tok_bytes, lane, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(ps[r], vv[i], acc[i]);
            }
        }
    }
}

template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_dense_range_single_q(
    uint32_t begin_pos,
    uint32_t end_pos,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    const int32_t* __restrict__ kv_pt,
    int lane,
    const float q[8],
    float& m,
    float& l,
    float acc[8]) {
    uint32_t p = begin_pos;
    // Align to 4-token boundary (4 consecutive tokens never cross a 64-token KV page!).
    while (p < end_pos && (p & 3u) != 0u) {
        attend_1_kv_slot_single_q<KFmt, VFmt>(map_kv_slot(kv_pt, p), base_k, base_v, lane, q, m, l, acc);
        ++p;
    }
    for (; p + 4u <= end_pos; p += 4u) {
        const uint32_t base_slot = map_kv_block_base_slot(kv_pt, p >> 2);
        attend_4_kv_slots_single_q<KFmt, VFmt>(base_slot, base_k, base_v, lane, q, m, l, acc);
    }
    while (p < end_pos) {
        attend_1_kv_slot_single_q<KFmt, VFmt>(map_kv_slot(kv_pt, p), base_k, base_v, lane, q, m, l, acc);
        ++p;
    }
}

__device__ __forceinline__ void write_gated_out_one_with_q8(
    float* __restrict__ out_base,
    const float* __restrict__ gate_base,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    int qh,
    int lane,
    float l,
    const float acc[8]) {
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float o[8];
    if (gate_base) {
        const float* g = gate_base + size_t(qh) * kQsaHeadDim + lane * 8;
        const float4 ga = *reinterpret_cast<const float4*>(g);
        const float4 gb = *reinterpret_cast<const float4*>(g + 4);
        o[0] = acc[0] * inv * sigmoid_f32(ga.x);
        o[1] = acc[1] * inv * sigmoid_f32(ga.y);
        o[2] = acc[2] * inv * sigmoid_f32(ga.z);
        o[3] = acc[3] * inv * sigmoid_f32(ga.w);
        o[4] = acc[4] * inv * sigmoid_f32(gb.x);
        o[5] = acc[5] * inv * sigmoid_f32(gb.y);
        o[6] = acc[6] * inv * sigmoid_f32(gb.z);
        o[7] = acc[7] * inv * sigmoid_f32(gb.w);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[i] = acc[i] * inv;
        }
    }
    float* dst = out_base + size_t(qh) * kQsaHeadDim + lane * 8;
    *reinterpret_cast<float4*>(dst)     = make_float4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(o[4], o[5], o[6], o[7]);

    if (out_q8_opt) {
        emit_head256_q8_1_contig8(o, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32));
    }
}

// Upgraded splits == 1 (zero-workspace) single-launch kernel:
// 16 CTAs (1 per Q head) x 8 waves (256 threads) = 8-way in-CTA split-K merged in LDS!
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(256)
void qsa_decode_attn_single_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_count,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt) {
    const int qh   = blockIdx.x; // 0..15
    const int kh   = qh / kQsaGqaRatio;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5; // 0..7 (8 in-CTA KV splits!)

    const uint32_t pos          = device_pos[0];
    const uint32_t seq_len      = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail       = seq_len & 3u;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));

    float qv[8];
    load_scaled_q_one(q, qh, lane, qv);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.0f;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    if (!use_sparse) {
        const uint32_t chunk = (((seq_len + 7u) >> 3) + 3u) & ~3u;
        const uint32_t s_begin = min(seq_len, uint32_t(wave) * chunk);
        const uint32_t s_end   = min(seq_len, s_begin + chunk);
        if (s_begin < s_end) {
            attend_dense_range_single_q<KFmt, VFmt>(
                s_begin, s_end, base_k, base_v, kv_pt, lane, qv, m, l, acc);
        }
    } else {
        const uint32_t n_sel = selected_count
            ? min(selected_count[0], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        const uint32_t b_chunk = (n_sel + 7u) >> 3;
        const uint32_t b_begin = min(n_sel, uint32_t(wave) * b_chunk);
        const uint32_t b_end   = min(n_sel, b_begin + b_chunk);
        for (uint32_t bi = b_begin; bi < b_end; ++bi) {
            const uint32_t blk = uint32_t(selected_blocks[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            attend_4_kv_slots_single_q<KFmt, VFmt>(base_slot, base_k, base_v, lane, qv, m, l, acc);
        }
        if (wave == 0 && n_tail > 0u) {
            const uint32_t tail_base = n_vis_blocks << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                attend_1_kv_slot_single_q<KFmt, VFmt>(
                    map_kv_slot(kv_pt, tail_base + r), base_k, base_v, lane, qv, m, l, acc);
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][kQsaHeadDim];
    if (lane == 0) {
        s_m[wave] = m;
        s_l[wave] = l;
    }
    const int d0 = lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[wave][d0 + i] = acc[i];
    }
    __syncthreads();

    // 256 threads reduce 8 waves -> 1 element/thread -> exact BlockQ8_1 wave32 emit!
    float m_max = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        m_max = fmaxf(m_max, s_m[w]);
    }
    float l_sum = 0.0f;
    float o_acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float lw = s_l[w];
        const float mw = s_m[w];
        if (lw > 0.0f && isfinite(mw)) {
            const float wt = expf(mw - m_max);
            l_sum += lw * wt;
            o_acc = fmaf(s_acc[w][tid], wt, o_acc);
        }
    }
    float val = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    if (gate) {
        val *= sigmoid_f32(gate[size_t(qh) * kQsaHeadDim + tid]);
    }
    out[size_t(qh) * kQsaHeadDim + tid] = val;
    if (out_q8_opt) {
        emit_block_q8_1_wave32(val, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32) + size_t(wave));
    }
}

// Device helper: Split-K attention stage inside cooperative kernels (256 threads/CTA).
// Supports q_groups == 2 (splits <= 16: 4 Q heads/CTA x 2 sub-splits merged in 4 KiB LDS)
// and q_groups == 1 (splits > 16: 8 Q heads/CTA = 1 Q head/wave, zero LDS).
template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void decode_attn_split_stage_256(
    uint32_t cid,
    int tid,
    int lane,
    int wave,
    const float* __restrict__ q,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    uint32_t seq_len,
    bool use_sparse,
    const int32_t* __restrict__ selected_blocks,
    uint32_t n_sel,
    float* __restrict__ partials,
    int splits,
    int q_groups,
    uint32_t splits_eff,
    float* __restrict__ s_merge_buf) { // needs 4 * 258 floats when q_groups == 2
    constexpr size_t part_stride = size_t(kQsaHeadDim + 2);
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail       = seq_len & 3u;

    const uint32_t active_ctas = splits_eff * uint32_t(kQsaNumKvHeads) * uint32_t(q_groups);
    if (cid >= active_ctas) return;

    uint32_t split = 0u;
    int kh = 0;
    int qh = 0;
    int sub = 0;
    int w_qh = 0;
    if (q_groups == 2) {
        split = cid >> 2;
        kh    = int((cid >> 1) & 1u);
        const int q_half = int(cid & 1u);
        w_qh  = wave & 3;
        sub   = wave >> 2; // 0 or 1
        qh    = kh * kQsaGqaRatio + q_half * 4 + w_qh;
    } else {
        split = cid >> 1;
        kh    = int(cid & 1u);
        w_qh  = wave;
        sub   = 0;
        qh    = kh * kQsaGqaRatio + wave;
    }

    float qv[8];
    load_scaled_q_one(q, qh, lane, qv);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.0f;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    if (!use_sparse) {
        const uint32_t chunk   = (seq_len + splits_eff - 1u) / splits_eff;
        const uint32_t s_begin = min(seq_len, split * chunk);
        const uint32_t s_end   = min(seq_len, s_begin + chunk);
        uint32_t sub_b = s_begin;
        uint32_t sub_e = s_end;
        if (q_groups == 2) {
            const uint32_t half_len = (((s_end - s_begin) >> 1) + 3u) & ~3u;
            const uint32_t mid = min(s_end, s_begin + half_len);
            sub_b = (sub == 0) ? s_begin : mid;
            sub_e = (sub == 0) ? mid : s_end;
        }
        if (sub_b < sub_e) {
            attend_dense_range_single_q<KFmt, VFmt>(
                sub_b, sub_e, base_k, base_v, kv_pt, lane, qv, m, l, acc);
        }
    } else {
        const uint32_t b_chunk = (n_sel + splits_eff - 1u) / splits_eff;
        const uint32_t b_begin = min(n_sel, split * b_chunk);
        const uint32_t b_end   = min(n_sel, b_begin + b_chunk);
        uint32_t sub_b0 = b_begin;
        uint32_t sub_b1 = b_end;
        if (q_groups == 2) {
            const uint32_t b_mid = b_begin + ((b_end - b_begin + 1u) >> 1);
            sub_b0 = (sub == 0) ? b_begin : b_mid;
            sub_b1 = (sub == 0) ? b_mid : b_end;
        }
        for (uint32_t bi = sub_b0; bi < sub_b1; ++bi) {
            const uint32_t blk = uint32_t(selected_blocks[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            attend_4_kv_slots_single_q<KFmt, VFmt>(base_slot, base_k, base_v, lane, qv, m, l, acc);
        }
        if (split == 0u && sub == 0 && n_tail > 0u) {
            const uint32_t tail_base = n_vis_blocks << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                attend_1_kv_slot_single_q<KFmt, VFmt>(
                    map_kv_slot(kv_pt, tail_base + r), base_k, base_v, lane, qv, m, l, acc);
            }
        }
    }

    if (q_groups == 2) {
        // Merge sub==1 into sub==0 via 4 KiB LDS before writing 1 partial per (qh, split).
        float* mrow = s_merge_buf + size_t(w_qh) * part_stride;
        if (sub == 1) {
            if (lane == 0) {
                mrow[0] = m;
                mrow[1] = l;
            }
            const int d0 = lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                mrow[2 + d0 + i] = acc[i];
            }
        }
        __syncthreads();
        if (sub == 0) {
            const float m1 = mrow[0];
            const float l1 = mrow[1];
            const int d0 = lane * 8;
            if (l1 > 0.0f && isfinite(m1)) {
                if (l > 0.0f && isfinite(m)) {
                    const float m_new = fmaxf(m, m1);
                    const float w0 = expf(m - m_new);
                    const float w1 = expf(m1 - m_new);
                    m = m_new;
                    l = l * w0 + l1 * w1;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = fmaf(acc[i], w0, w1 * mrow[2 + d0 + i]);
                    }
                } else {
                    m = m1;
                    l = l1;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = mrow[2 + d0 + i];
                    }
                }
            }
            float* __restrict__ dst = partials + (size_t(qh) * size_t(splits) + size_t(split)) * part_stride;
            if (lane == 0) {
                dst[0] = m;
                dst[1] = l;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[2 + d0 + i] = acc[i];
            }
        }
        (void)tid;
    } else {
        float* __restrict__ dst = partials + (size_t(qh) * size_t(splits) + size_t(split)) * part_stride;
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l;
        }
        const int d0 = lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[2 + d0 + i] = acc[i];
        }
    }
}

__device__ __forceinline__ void decode_attn_reduce_stage_256(
    uint32_t cid,
    int tid,
    int lane,
    int wave,
    const float* __restrict__ partials,
    const float* __restrict__ gate,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    int splits_stride,
    uint32_t splits_eff) {
    if (cid >= uint32_t(kQsaNumHeads)) return;
    const int qh = int(cid);
    constexpr size_t part_stride = size_t(kQsaHeadDim + 2);
    const float* __restrict__ base = partials + size_t(qh) * size_t(splits_stride) * part_stride;

    float m_max = -INFINITY;
    for (uint32_t s = 0u; s < splits_eff; ++s) {
        const float ms = base[size_t(s) * part_stride];
        if (ms > m_max) m_max = ms;
    }

    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (uint32_t s = 0u; s < splits_eff; ++s) {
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

    if (out_q8_opt) {
        emit_block_q8_1_wave32(val, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32) + size_t(wave));
    }
}

// 2-Q-head-per-wave 4-key-prefetch helpers (2x K/V load & unpack reuse, 0 LDS, 0 barriers, exact FP32).
template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_1_kv_slot_pair_q(
    uint32_t slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q0[8], const float q1[8],
    float& m0, float& l0, float acc0[8],
    float& m1, float& l1, float acc1[8]) {
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));

    float kv[8];
    load_head_8_contig_d256<KFmt>(base_k + size_t(slot) * k_tok_bytes, lane, kv);
    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0 = fmaf(q0[i], kv[i], d0);
        d1 = fmaf(q1[i], kv[i], d1);
    }
    d0 = wave_sum(d0);
    d1 = wave_sum(d1);

    const float mn0 = fmaxf(m0, d0);
    const float a0  = (l0 > 0.0f) ? expf(m0 - mn0) : 0.0f;
    const float p0  = expf(d0 - mn0);
    m0 = mn0; l0 = fmaf(l0, a0, p0);

    const float mn1 = fmaxf(m1, d1);
    const float a1  = (l1 > 0.0f) ? expf(m1 - mn1) : 0.0f;
    const float p1  = expf(d1 - mn1);
    m1 = mn1; l1 = fmaf(l1, a1, p1);

    float vv[8];
    load_head_8_contig_d256<VFmt>(base_v + size_t(slot) * v_tok_bytes, lane, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = fmaf(acc0[i], a0, p0 * vv[i]);
        acc1[i] = fmaf(acc1[i], a1, p1 * vv[i]);
    }
}

template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_4_kv_slots_pair_q(
    uint32_t base_slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q0[8], const float q1[8],
    float& m0, float& l0, float acc0[8],
    float& m1, float& l1, float acc1[8]) {
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));

    const unsigned char* __restrict__ pk0 = base_k + size_t(base_slot) * k_tok_bytes;
    float d0[4], d1[4];

    if constexpr (KFmt == KvFormat::f16) {
        const uint4 ku[4] = {
            reinterpret_cast<const uint4*>(pk0 + 0 * k_tok_bytes)[lane],
            reinterpret_cast<const uint4*>(pk0 + 1 * k_tok_bytes)[lane],
            reinterpret_cast<const uint4*>(pk0 + 2 * k_tok_bytes)[lane],
            reinterpret_cast<const uint4*>(pk0 + 3 * k_tok_bytes)[lane]
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float kv[8];
            unpack_f16_u4_to_f8(ku[r], kv);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0 = fmaf(q0[i], kv[i], s0);
                s1 = fmaf(q1[i], kv[i], s1);
            }
            d0[r] = wave_sum(s0);
            d1[r] = wave_sum(s1);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float kv[8];
            load_head_8_contig_d256<KFmt>(pk0 + size_t(r) * k_tok_bytes, lane, kv);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0 = fmaf(q0[i], kv[i], s0);
                s1 = fmaf(q1[i], kv[i], s1);
            }
            d0[r] = wave_sum(s0);
            d1[r] = wave_sum(s1);
        }
    }

    const float mn0 = fmaxf(m0, fmaxf(fmaxf(d0[0], d0[1]), fmaxf(d0[2], d0[3])));
    const float al0 = (l0 > 0.0f) ? expf(m0 - mn0) : 0.0f;
    const float p0[4] = {expf(d0[0] - mn0), expf(d0[1] - mn0), expf(d0[2] - mn0), expf(d0[3] - mn0)};
    m0 = mn0;
    l0 = fmaf(l0, al0, (p0[0] + p0[1]) + (p0[2] + p0[3]));

    const float mn1 = fmaxf(m1, fmaxf(fmaxf(d1[0], d1[1]), fmaxf(d1[2], d1[3])));
    const float al1 = (l1 > 0.0f) ? expf(m1 - mn1) : 0.0f;
    const float p1[4] = {expf(d1[0] - mn1), expf(d1[1] - mn1), expf(d1[2] - mn1), expf(d1[3] - mn1)};
    m1 = mn1;
    l1 = fmaf(l1, al1, (p1[0] + p1[1]) + (p1[2] + p1[3]));

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] *= al0;
        acc1[i] *= al1;
    }

    const unsigned char* __restrict__ pv0 = base_v + size_t(base_slot) * v_tok_bytes;
    if constexpr (VFmt == KvFormat::f16) {
        const uint4 vu[4] = {
            reinterpret_cast<const uint4*>(pv0 + 0 * v_tok_bytes)[lane],
            reinterpret_cast<const uint4*>(pv0 + 1 * v_tok_bytes)[lane],
            reinterpret_cast<const uint4*>(pv0 + 2 * v_tok_bytes)[lane],
            reinterpret_cast<const uint4*>(pv0 + 3 * v_tok_bytes)[lane]
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float vv[8];
            unpack_f16_u4_to_f8(vu[r], vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = fmaf(p0[r], vv[i], acc0[i]);
                acc1[i] = fmaf(p1[r], vv[i], acc1[i]);
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float vv[8];
            load_head_8_contig_d256<VFmt>(pv0 + size_t(r) * v_tok_bytes, lane, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = fmaf(p0[r], vv[i], acc0[i]);
                acc1[i] = fmaf(p1[r], vv[i], acc1[i]);
            }
        }
    }
}

// Single-launch end-to-end cooperative QSA decode kernel:
//   - Short-ctx (seq_len <= 512): ZERO indexer/radix AND ZERO grid.sync() (16-CTA in-CTA split-K)!
//   - Mid-ctx   (512 < seq_len <= 2051): ZERO indexer/radix -> Split-K dense attn + gate + Q8_1!
//   - Long-ctx  (n_vis > 512): Fused indexer score + Pass-0 hist -> L2-resident Pass 1/2/Count/Gather
//                              -> Split-K sparse attn + reduce + gate + optional BlockQ8_1!
// Fixed 64 CTAs x 256 threads (8.2 KiB shared memory) -> 100% HIP-Graph capture-safe across pos 0..200k.
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(256)
void qsa_decode_select_and_attn_coop_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const float* __restrict__ idx_q,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt,
    const uint32_t* __restrict__ device_pos,
    float* __restrict__ scores_buf,
    int32_t* __restrict__ selected_buf,
    uint32_t* __restrict__ count_buf,
    RadixMultiState* __restrict__ st,
    float* __restrict__ partials,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    int splits,
    int q_groups) {
    const uint32_t cid  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int lane      = int(tid & 31u);
    const int wave      = int(tid >> 5);

    const uint32_t pos     = device_pos[0];
    const uint32_t seq_len = pos + 1u;
    const uint32_t n_vis   = seq_len >> 2;
    const bool use_sparse  = (n_vis > uint32_t(kQsaTopKBlocks));

    __shared__ union {
        uint32_t s_hist[2048];
        float    s_merge[4 * (kQsaHeadDim + 2)];
        struct {
            float m[8];
            float l[8];
            float acc[8][kQsaHeadDim];
        } s_in_cta;
    } u_lds;
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_wave_gt[8];
    __shared__ uint32_t s_wave_eq[8];
    __shared__ uint32_t s_best_bin;
    __shared__ uint32_t s_gt_add;
    __shared__ uint32_t s_gt_cursor;
    __shared__ uint32_t s_eq_cursor;

    // Ultra-fast short-context bypass (seq_len <= 512): ZERO grid.sync(), ZERO global partials!
    if (seq_len <= 512u) {
        if (cid == 0u && tid == 0u) *count_buf = n_vis;
        if (cid >= uint32_t(kQsaNumHeads)) return;
        const int qh = int(cid);
        const int kh = qh / kQsaGqaRatio;
        float qv[8];
        load_scaled_q_one(q, qh, lane, qv);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float m = -INFINITY, l = 0.0f;

        constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
        constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
        const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
        const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

        const uint32_t chunk   = (((seq_len + 7u) >> 3) + 3u) & ~3u;
        const uint32_t s_begin = min(seq_len, uint32_t(wave) * chunk);
        const uint32_t s_end   = min(seq_len, s_begin + chunk);
        if (s_begin < s_end) {
            attend_dense_range_single_q<KFmt, VFmt>(
                s_begin, s_end, base_k, base_v, kv_pt, lane, qv, m, l, acc);
        }
        if (lane == 0) {
            u_lds.s_in_cta.m[wave] = m;
            u_lds.s_in_cta.l[wave] = l;
        }
        const int d0 = lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) u_lds.s_in_cta.acc[wave][d0 + i] = acc[i];
        __syncthreads();

        float m_max = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, u_lds.s_in_cta.m[w]);
        float l_sum = 0.0f, o_acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float lw = u_lds.s_in_cta.l[w], mw = u_lds.s_in_cta.m[w];
            if (lw > 0.0f && isfinite(mw)) {
                const float wt = expf(mw - m_max);
                l_sum += lw * wt;
                o_acc = fmaf(u_lds.s_in_cta.acc[w][tid], wt, o_acc);
            }
        }
        float val = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
        if (gate) val *= sigmoid_f32(gate[size_t(qh) * kQsaHeadDim + tid]);
        out[size_t(qh) * kQsaHeadDim + tid] = val;
        if (out_q8_opt) {
            emit_block_q8_1_wave32(val, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32) + size_t(wave));
        }
        return;
    }

    cg::grid_group grid = cg::this_grid();

    if (!use_sparse) {
        if (cid == 0u && tid == 0u) {
            *count_buf = n_vis;
        }
    } else {
        // Phase 1: Parallel clear of g_hist + Fused Indexer Score + Pass-0 Radix Histogram!
        constexpr uint32_t kZeroP0Bin = 0x80000000u >> 21;
        if (tid < 32u) {
            st->g_hist[cid * 32u + tid] = 0u;
        }
        if (cid == 0u && tid == 0u) {
            st->prefix      = 0u;
            st->prefix_mask = 0u;
            st->remaining   = uint32_t(kQsaTopKBlocks);
            st->gt_count    = 0u;
            *count_buf      = uint32_t(kQsaTopKBlocks);
        }
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            u_lds.s_hist[i] = 0u;
        }
        grid.sync();

        {
            const int hw     = int(tid >> 4); // 0..15
            const int h_lane = int(tid & 15u);
            float iq0[8], iq1[8], iq2[8], iq3[8];
            auto load_iq8 = [&](int h, float dst[8]) {
                const float* p = idx_q + size_t(h) * kQsaIdxHeadDim + h_lane * 8;
                const float4 a = *reinterpret_cast<const float4*>(p);
                const float4 b = *reinterpret_cast<const float4*>(p + 4);
                dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
                dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
            };
            load_iq8(0, iq0);
            load_iq8(1, iq1);
            load_iq8(2, iq2);
            load_iq8(3, iq3);

            // 64 CTAs x 16 half-waves = 1024 half-waves streaming k_pooled at peak HBM BW.
            for (uint32_t b = cid * 16u + uint32_t(hw); b < n_vis; b += 1024u) {
                const uint32_t blk_slot = map_idx_block_slot(idx_pt, b);
                float kv[8];
                load_idx_k8(k_pooled, blk_slot, h_lane, kv);

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float k = kv[i];
                    d0 = fmaf(iq0[i], k, d0);
                    d1 = fmaf(iq1[i], k, d1);
                    d2 = fmaf(iq2[i], k, d2);
                    d3 = fmaf(iq3[i], k, d3);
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
                    scores_buf[b] = sc;
                    const uint32_t key = float_to_ordered_key(sc);
                    const uint32_t bin = (key >> 21) & 0x7FFu;
                    atomicAdd(&u_lds.s_hist[bin], 1u);
                    (void)kZeroP0Bin;
                }
            }
        }
        __syncthreads();

        for (uint32_t i = tid; i < 2048u; i += 256u) {
            const uint32_t c = u_lds.s_hist[i];
            if (c != 0u) {
                atomicAdd(&st->g_hist[i], c);
            }
        }
        grid.sync();

        if (cid == 0u) {
            radix_cta0_suffix_scan<0>(st, tid, lane, wave, s_wave_totals, s_best_bin, s_gt_add);
        }
        grid.sync();

        // Phase 2: Pass 1, Pass 2, Count, Gather (scores_buf stays hot in L2!).
        radix_coop_pass<1>(grid, scores_buf, n_vis, cid, tid, lane, wave, st,
                           u_lds.s_hist, s_wave_totals, s_best_bin, s_gt_add);
        radix_coop_pass<2>(grid, scores_buf, n_vis, cid, tid, lane, wave, st,
                           u_lds.s_hist, s_wave_totals, s_best_bin, s_gt_add);
        radix_coop_count_and_gather(grid, scores_buf, n_vis, cid, tid, lane, wave, st,
                                    selected_buf, s_wave_gt, s_wave_eq, s_gt_cursor, s_eq_cursor);
        grid.sync();
    }

    // Phase 3: Split-K Attention (dense bypass or sparse top-512) + Reduce + Gate + optional BlockQ8_1!
    const uint32_t n_sel = use_sparse ? uint32_t(kQsaTopKBlocks) : 0u;
    const uint32_t splits_eff = use_sparse
        ? min(uint32_t(splits), max(1u, (n_sel + 3u) >> 2))
        : min(uint32_t(splits), max(1u, (seq_len + 15u) >> 4));

    decode_attn_split_stage_256<KFmt, VFmt>(
        cid, int(tid), lane, wave, q, cache_k, cache_v, kv_pt,
        seq_len, use_sparse, selected_buf, n_sel,
        partials, splits, q_groups, splits_eff, u_lds.s_merge);

    grid.sync();

    decode_attn_reduce_stage_256(
        cid, int(tid), lane, wave, partials, gate, out, out_q8_opt, splits, splits_eff);
}

// Fast non-cooperative 4-wave 2Q/wave 4-key-prefetch split kernel for standalone qsa_decode_attn.
// Grid = (splits, 2 kv_heads), 128 threads = 4 waves = 2 Q heads/wave (2x K/V unpack reuse,
// zero cooperative-launch overhead -> ~10 us at pos=63, ~14.5 us at pos=511, ~23 us at pos=2047!).
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(128)
void qsa_decode_attn_split_2q_kernel(
    const float* __restrict__ q,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_count,
    float* __restrict__ partials,
    int splits) {
    const uint32_t split = blockIdx.x;
    const int kh         = blockIdx.y; // 0..1
    const int lane       = threadIdx.x & 31;
    const int wave       = threadIdx.x >> 5; // 0..3
    const int qh0        = kh * kQsaGqaRatio + wave * 2;
    constexpr size_t part_stride = size_t(kQsaHeadDim + 2);

    const uint32_t pos          = device_pos[0];
    const uint32_t seq_len      = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail       = seq_len & 3u;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));
    const uint32_t n_sel = use_sparse
        ? (selected_count ? min(selected_count[0], uint32_t(kQsaTopKBlocks)) : uint32_t(kQsaTopKBlocks))
        : 0u;
    const uint32_t splits_eff = use_sparse
        ? min(uint32_t(splits), max(1u, (n_sel + 3u) >> 2))
        : min(uint32_t(splits), max(1u, (seq_len + 15u) >> 4));
    if (split >= splits_eff) return;

    float q0[8], q1[8];
    load_scaled_q_one(q, qh0, lane, q0);
    load_scaled_q_one(q, qh0 + 1, lane, q1);
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    if (!use_sparse) {
        const uint32_t chunk   = (seq_len + splits_eff - 1u) / splits_eff;
        const uint32_t s_begin = min(seq_len, split * chunk);
        const uint32_t s_end   = min(seq_len, s_begin + chunk);
        uint32_t p = s_begin;
        while (p < s_end && (p & 3u) != 0u) {
            attend_1_kv_slot_pair_q<KFmt, VFmt>(
                map_kv_slot(kv_pt, p), base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
            ++p;
        }
        for (; p + 4u <= s_end; p += 4u) {
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, p >> 2);
            attend_4_kv_slots_pair_q<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
        while (p < s_end) {
            attend_1_kv_slot_pair_q<KFmt, VFmt>(
                map_kv_slot(kv_pt, p), base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
            ++p;
        }
    } else {
        const uint32_t b_chunk = (n_sel + splits_eff - 1u) / splits_eff;
        const uint32_t b_begin = min(n_sel, split * b_chunk);
        const uint32_t b_end   = min(n_sel, b_begin + b_chunk);
        for (uint32_t bi = b_begin; bi < b_end; ++bi) {
            const uint32_t blk = uint32_t(selected_blocks[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            attend_4_kv_slots_pair_q<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
        if (split == 0u && n_tail > 0u) {
            const uint32_t tail_base = n_vis_blocks << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                attend_1_kv_slot_pair_q<KFmt, VFmt>(
                    map_kv_slot(kv_pt, tail_base + r), base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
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
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_count,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    int splits) {
    const uint32_t pos          = device_pos[0];
    const uint32_t seq_len      = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));
    const uint32_t n_sel = use_sparse
        ? (selected_count ? min(selected_count[0], uint32_t(kQsaTopKBlocks)) : uint32_t(kQsaTopKBlocks))
        : 0u;
    const uint32_t splits_eff = use_sparse
        ? min(uint32_t(splits), max(1u, (n_sel + 3u) >> 2))
        : min(uint32_t(splits), max(1u, (seq_len + 15u) >> 4));

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    decode_attn_reduce_stage_256(
        blockIdx.x, tid, lane, wave, partials, gate, out, out_q8_opt, splits, splits_eff);
}

// ============================================================================
// 5. Prefill Attention:
//    - Dense f16 (gfx11 + gfx12): FlashAttention-2 M=32, BN=64, 8-Wave Dual-Half WMMA
//      with zero-workspace per-(tok, head) interleaved [qhi|qlo] staging in `out`!
//    - Sparse QSA & q8_0/q4_0/f32: 4-Wave 2Q/Wave 4-Key-Prefetch Wave32 GQA
//      (0 LDS, 0 barriers, 12 waves/SIMD, 2x K/V unpack reuse across Q pairs).
// ============================================================================

#if G4_DEVICE_WMMA_GFX11
using ActiveWmma = arch_gfx11::WmmaTraits;
using WmmaFloat8 = arch_gfx11::Float8;
#elif G4_DEVICE_WMMA_GFX12
using ActiveWmma = arch_gfx12::WmmaTraits;
using WmmaFloat8 = arch_gfx12::Float8;
#endif

// Stages dual-half FP16 [qhi(256) | qlo(256)] per (tok, qh) directly into the exact
// 1,024-byte slice of `out` owned exclusively by that (tok, qh) (zero extra workspace,
// zero cross-CTA races: each CTA reads only its own slices and writes `out` at epilogue).
__global__ __launch_bounds__(256)
void qsa_prepare_q_dual_half_in_out_kernel(
    const float* __restrict__ q,
    float* __restrict__ out_as_staging,
    uint32_t tok_offset,
    uint32_t tok_count) {
    constexpr float kQResScale = 2048.0f;
    const uint32_t head_idx = blockIdx.x; // 0 .. tok_count * 16 - 1
    const uint32_t total_heads = tok_count * uint32_t(kQsaNumHeads);
    if (head_idx >= total_heads) return;
    const uint32_t ghead = tok_offset * uint32_t(kQsaNumHeads) + head_idx;
    const int d = threadIdx.x; // 0..255

    const float x = q[size_t(ghead) * kQsaHeadDim + d] * kQsaAttnScale;
    const _Float16 hi = _Float16(x);
    const _Float16 lo = _Float16((x - float(hi)) * kQResScale);

    _Float16* __restrict__ dst =
        reinterpret_cast<_Float16*>(out_as_staging + size_t(ghead) * kQsaHeadDim);
    dst[d]               = hi;
    dst[kQsaHeadDim + d] = lo;
}

// FlashAttention-2 M=32 (4 query tokens x 8 GQA heads), BN=64 (1 physical 64-token KV page),
// 8-Wave (256 threads) Dual-Half WMMA Dense Causal Prefill Kernel (18.5 KiB LDS, 8 waves/SIMD).
// Reverse-causal CTA scheduling eliminates triangular tail imbalance on T=512..2048.
template <bool PreSplitInOut>
__global__ __launch_bounds__(256)
void qsa_prefill_attn_wmma_dense_f16_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const _Float16* __restrict__ cache_k,
    const _Float16* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    uint32_t start_pos,
    uint32_t tok_offset,
    uint32_t tok_count,
    float* __restrict__ out) {
#if G4_DEVICE_WMMA_ANY
    using Wmma = ActiveWmma;
    using Frag = typename Wmma::Frag;

    constexpr int kRows = 32;  // 4 query tokens x 8 GQA heads
    constexpr int kBN   = 64;  // 1 physical 64-token KV page
    constexpr int kPS   = 72;  // 64 + 8 halves = 144 B (16B aligned, bank-conflict-free)
    constexpr float kScale    = 2048.0f;
    constexpr float kInvScale = 1.0f / 2048.0f;

    __shared__ _Float16 s_phi[kRows * kPS];  // 4,608 B
    __shared__ _Float16 s_plo[kRows * kPS];  // 4,608 B
    __shared__ union {
        float    scores[kRows * kPS];        // 9,216 B
        _Float16 vpanel[64 * kPS];           // 9,216 B
    } u_sv;
    __shared__ float s_max[kRows];
    __shared__ float s_den[kRows];
    __shared__ float s_alpha[kRows];

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int wave  = tid >> 5;   // 0..7
    const int q_grp = wave >> 2;  // 0 (rows 0..15) or 1 (rows 16..31)
    const int w4    = wave & 3;   // 0..3 (16 keys in QK, 16 cols/part in PV)
    const int col16 = Wmma::c_col(lane);
    const int k_off = Wmma::k_offset(lane);
    const int kh    = int(blockIdx.y); // 0..1

    // Reverse-causal scheduling: launch longest causal rows first!
    const uint32_t bx    = gridDim.x - 1u - blockIdx.x;
    const uint32_t ltok0 = bx * 4u;
    if (ltok0 >= tok_count) return;
    const uint32_t n_total = start_pos + tok_offset + min(ltok0 + 4u, tok_count);

    if (tid < kRows) {
        s_max[tid] = -INFINITY;
        s_den[tid] = 0.0f;
    }
    __syncthreads();

    const int my_qrow      = q_grp * 16 + col16;
    const uint32_t my_ltok = ltok0 + uint32_t(my_qrow >> 3);
    const int my_qh        = kh * kQsaGqaRatio + (my_qrow & 7);
    const bool q_ok        = (my_ltok < tok_count);
    const size_t my_head_off = q_ok
        ? ((size_t(tok_offset + my_ltok) * kQsaNumHeads + size_t(my_qh)) * kQsaHeadDim)
        : 0u;
    const float* __restrict__ q_row_f32 = q_ok ? (q + my_head_off) : nullptr;
    const _Float16* __restrict__ qh_row = q_ok
        ? reinterpret_cast<const _Float16*>(out + my_head_off)
        : nullptr;
    const _Float16* __restrict__ ql_row = q_ok ? (qh_row + kQsaHeadDim) : nullptr;

    WmmaFloat8 output[4]{};
    const int v_kloc = tid >> 3; // 0..31 (2 steps cover all 64 keys!)
    const int v_c8   = tid & 7;  // 0..7  (8 * 8 = 64 cols = 128 B coalesced!)
    const int vp_row = w4 * 16 + col16;
    const int p_row  = q_grp * 16 + col16;

    for (uint32_t k0 = 0u; k0 < n_total; k0 += uint32_t(kBN)) {
        const uint32_t page_base = kv_pt ? (uint32_t(kv_pt[k0 >> kKvPageShift]) << kKvPageShift) : k0;

        // ---- Stage 1: QK^T (2 Q-groups x 4 key-quarters = 32 x 64) ----
        {
            WmmaFloat8 hi{}, lo{};
            const int key_idx = w4 * 16 + col16;
            const uint32_t gk = k0 + uint32_t(key_idx);
            const bool res    = (gk < n_total);
            const _Float16* __restrict__ k_row =
                cache_k + (size_t(page_base + uint32_t(key_idx)) * kQsaNumKvHeads + size_t(kh)) * kQsaHeadDim;

            #pragma nounroll
            for (int kk = 0; kk < kQsaHeadDim; kk += 16) {
                Frag ah{}, al{};
                if constexpr (PreSplitInOut) {
                    if (q_ok) {
                        ah = Wmma::load_frag(qh_row + kk + k_off);
                        al = Wmma::load_frag(ql_row + kk + k_off);
                    }
                } else {
                    if (q_ok) {
                        const float4* qp = reinterpret_cast<const float4*>(q_row_f32 + kk + k_off);
                        #pragma unroll
                        for (int c = 0; c < Wmma::kFragElems / 4; ++c) {
                            const float4 v = qp[c];
                            const float f[4] = {
                                v.x * kQsaAttnScale, v.y * kQsaAttnScale,
                                v.z * kQsaAttnScale, v.w * kQsaAttnScale
                            };
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const _Float16 h = _Float16(f[j]);
                                ah[c * 4 + j] = h;
                                al[c * 4 + j] = _Float16((f[j] - float(h)) * kScale);
                            }
                        }
                    }
                }
                const Frag b = res ? Wmma::load_frag(k_row + kk + k_off) : Wmma::zero_frag();
                hi = Wmma::mma(ah, b, hi);
                lo = Wmma::mma(al, b, lo);
            }

            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = q_grp * 16 + Wmma::c_row(lane, g);
                const uint32_t lt   = ltok0 + uint32_t(row >> 3);
                const uint32_t rend = (lt < tok_count) ? (start_pos + tok_offset + lt + 1u) : 0u;
                u_sv.scores[row * kPS + key_idx] = (gk < rend) ? (hi[g] + lo[g] * kInvScale) : -INFINITY;
            }
        }
        __syncthreads();

        // ---- Stage 2: 8-Wave Online Softmax (32 rows / 8 waves = 4 rows/wave) ----
        for (int row = wave; row < kRows; row += 8) {
            const float x  = u_sv.scores[row * kPS + lane];
            const float y  = u_sv.scores[row * kPS + lane + 32];
            const float om = s_max[row];
            const float nm = fmaxf(om, wave_max(fmaxf(x, y)));
            const float sc = (om == -INFINITY) ? 0.0f : expf(om - nm);
            const float px = (x == -INFINITY) ? 0.0f : expf(x - nm);
            const float py = (y == -INFINITY) ? 0.0f : expf(y - nm);
            const _Float16 hx = _Float16(px);
            const _Float16 hy = _Float16(py);
            s_phi[row * kPS + lane]      = hx;
            s_phi[row * kPS + lane + 32] = hy;
            s_plo[row * kPS + lane]      = _Float16((px - float(hx)) * kScale);
            s_plo[row * kPS + lane + 32] = _Float16((py - float(hy)) * kScale);
            const float sm = wave_sum(px + py);
            if (lane == 0) {
                s_max[row]   = nm;
                s_den[row]   = s_den[row] * sc + sm;
                s_alpha[row] = sc;
            }
        }
        __syncthreads();

        // ---- Stage 3: P * V (shared vpanel across all 32 Q rows, cached vb per kk!) ----
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int col_base = part * 64;
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int key = step * 32 + v_kloc;
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (k0 + uint32_t(key) < n_total) {
                    const _Float16* __restrict__ v_row =
                        cache_v + (size_t(page_base + uint32_t(key)) * kQsaNumKvHeads + size_t(kh)) * kQsaHeadDim;
                    raw = *reinterpret_cast<const uint4*>(v_row + col_base + v_c8 * 8);
                }
                const _Float16* vh = reinterpret_cast<const _Float16*>(&raw);
                const int c0 = v_c8 * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u_sv.vpanel[(c0 + i) * kPS + key] = vh[i];
                }
            }
            __syncthreads();

            WmmaFloat8 hi{}, lo{};
            #pragma nounroll
            for (int kk = 0; kk < kBN; kk += 16) {
                const Frag vb = Wmma::load_frag(u_sv.vpanel + vp_row * kPS + kk + k_off);
                hi = Wmma::mma(Wmma::load_frag(s_phi + p_row * kPS + kk + k_off), vb, hi);
                lo = Wmma::mma(Wmma::load_frag(s_plo + p_row * kPS + kk + k_off), vb, lo);
            }

            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = q_grp * 16 + Wmma::c_row(lane, g);
                output[part][g] = output[part][g] * s_alpha[row] + (hi[g] + lo[g] * kInvScale);
            }
            __syncthreads();
        }
    }

    // ---- Epilogue: Normalize + Fused * sigmoid(gate) + Store into `out` ----
    // Note: Wait until all threads finish reading staged Q in `out` (guaranteed by final
    // __syncthreads() at the end of Stage 3 / after s_max init!).
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        const int col = part * 64 + w4 * 16 + col16;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int row = q_grp * 16 + Wmma::c_row(lane, g);
            const uint32_t lt = ltok0 + uint32_t(row >> 3);
            if (lt >= tok_count) continue;
            const uint32_t gt = tok_offset + lt;
            const int qh = kh * kQsaGqaRatio + (row & 7);
            const size_t idx = (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim + size_t(col);
            float res = (s_den[row] > 0.0f) ? (output[part][g] / s_den[row]) : 0.0f;
            if (gate) {
                res *= sigmoid_f32(gate[idx]);
            }
            out[idx] = res;
        }
    }
#else
    (void)q; (void)gate; (void)cache_k; (void)cache_v; (void)kv_pt;
    (void)start_pos; (void)tok_offset; (void)tok_count; (void)out;
#endif
}

// Upgraded 4-Wave 2Q/Wave 4-Key-Prefetch Prefill Gated GQA kernel:
// Used for Sparse QSA (f16/q8_0/q4_0/f32) and non-f16 Dense prefill (98 VGPRs, 12 waves/SIMD, 0 LDS!).
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(128)
void qsa_prefill_attn_wave32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    uint32_t start_pos,
    uint32_t tok_offset,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    float* __restrict__ out) {
    const uint32_t tok = tok_offset + blockIdx.x;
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
    load_scaled_q_one(q_tok, qh0, lane, q0);
    load_scaled_q_one(q_tok, qh0 + 1, lane, q1);
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    if (!use_sparse) {
        uint32_t p = 0u;
        for (; p + 4u <= seq_len; p += 4u) {
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, p >> 2);
            attend_4_kv_slots_pair_q<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
        while (p < seq_len) {
            attend_1_kv_slot_pair_q<KFmt, VFmt>(
                map_kv_slot(kv_pt, p), base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
            ++p;
        }
    } else {
        const int32_t* __restrict__ sel_tok = selected_blocks + size_t(tok) * size_t(kQsaTopKBlocks);
        const uint32_t n_sel = selected_counts
            ? min(selected_counts[tok], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        for (uint32_t bi = 0u; bi < n_sel; ++bi) {
            const uint32_t blk = uint32_t(sel_tok[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            attend_4_kv_slots_pair_q<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
        const uint32_t tail_base = n_vis_blocks << 2;
        for (uint32_t r = 0u; r < n_tail; ++r) {
            attend_1_kv_slot_pair_q<KFmt, VFmt>(
                map_kv_slot(kv_pt, tail_base + r), base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    }

    write_gated_out_one_with_q8(out_tok, g_tok, nullptr, qh0, lane, l0, acc0);
    write_gated_out_one_with_q8(out_tok, g_tok, nullptr, qh0 + 1, lane, l1, acc1);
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

void qsa_idx_qk_proj_bf16_decode(
    const void* w_idx_q_bf16,
    const void* w_idx_k_bf16,
    const float* x,
    float* idx_q_out,
    float* idx_k_out,
    int batch,
    hipStream_t stream,
    int cols,
    int q_rows,
    int k_rows) {
    require(w_idx_q_bf16 && w_idx_k_bf16 && x && idx_q_out && idx_k_out,
            "qsa_idx_qk_proj_bf16_decode: null pointer");
    require(batch > 0 && cols > 0 && (cols & 7) == 0 && q_rows > 0 && k_rows > 0,
            "qsa_idx_qk_proj_bf16_decode: invalid dimensions (cols must be divisible by 8)");

    constexpr int kRowsPerCta = 4;
    constexpr int kWaves = 8;
    const int total_rows = q_rows + k_rows;
    const uint32_t grid_x = uint32_t((total_rows + kRowsPerCta - 1) / kRowsPerCta);
    hipLaunchKernelGGL(
        (qsa_idx_qk_proj_bf16_decode_kernel<kRowsPerCta, kWaves>),
        dim3(grid_x, uint32_t(batch)),
        dim3(kWaves * 32),
        0,
        stream,
        static_cast<const uint16_t*>(w_idx_q_bf16),
        static_cast<const uint16_t*>(w_idx_k_bf16),
        x, idx_q_out, idx_k_out, cols, q_rows, k_rows);
    hip_check(hipGetLastError());
}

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

    const float log2_theta_scale = host_imrope_log2_theta_scale();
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
            start_pos, log2_theta_scale);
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
            idx_pt, start_pos, uint32_t(tokens), log2_theta_scale);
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

    const float log2_theta_scale = host_imrope_log2_theta_scale();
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
            log2_theta_scale);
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
    const uint32_t grid_x = std::min(128u, std::max(1u, (max_vis + 15u) >> 4));
    const uint32_t grid_y = (uint32_t(tokens) + 7u) >> 3;

    hipLaunchKernelGGL(
        qsa_indexer_score_prefill_kernel,
        dim3(grid_x, grid_y),
        dim3(256),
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
        const void* coop_fn = reinterpret_cast<const void*>(qsa_radix_multi_coop_kernel);
        if (query_coop_launch_ok(coop_fn, int(kRadixMultiCtas), 256)) {
            void* args[] = {&scores, &device_pos, &st, &selected_blocks_out, &selected_count_out};
            hip_check(hipLaunchCooperativeKernel(
                coop_fn, dim3(kRadixMultiCtas), dim3(256), args, 0, stream));
            return;
        }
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
    hipStream_t stream,
    g4::quant::BlockQ8_1* out_q8_opt) {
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
                dim3(uint32_t(kQsaNumHeads)),
                dim3(256),
                0,
                stream,
                q, gate,
                static_cast<const unsigned char*>(kv_cache.cache_k),
                static_cast<const unsigned char*>(kv_cache.cache_v),
                kv_pt, device_pos, selected_blocks, selected_count, out, out_q8_opt);
        });
        hip_check(hipGetLastError());
        return;
    }

    float* partials = static_cast<float*>(workspace);
    const unsigned char* ck = static_cast<const unsigned char*>(kv_cache.cache_k);
    const unsigned char* cv = static_cast<const unsigned char*>(kv_cache.cache_v);

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        hipLaunchKernelGGL(
            (qsa_decode_attn_split_2q_kernel<KF, VF>),
            dim3(uint32_t(splits), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            q, ck, cv, kv_pt, device_pos, selected_blocks, selected_count,
            partials, splits);
        hip_check(hipGetLastError());

        hipLaunchKernelGGL(
            qsa_decode_attn_reduce_kernel,
            dim3(uint32_t(kQsaNumHeads)),
            dim3(256),
            0,
            stream,
            partials, gate, device_pos, selected_blocks, selected_count,
            out, out_q8_opt, splits);
        hip_check(hipGetLastError());
    });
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
    hipStream_t stream,
    g4::quant::BlockQ8_1* out_q8_opt) {
    require(q && idx_q && out && device_pos, "qsa_decode_select_and_attn: null pointer");
    require(kv_cache.cache_k && kv_cache.cache_v && idx_cache.k_pooled,
            "qsa_decode_select_and_attn: null cache pointer");

    // Host fast path when max_blocks <= 512 guarantees dense bypass with zero indexer/radix work.
    if (max_blocks <= uint32_t(kQsaTopKBlocks)) {
        const size_t scores_bytes   = qsa_align_up(size_t(max_blocks) * sizeof(float));
        const size_t selected_bytes = qsa_align_up(size_t(kQsaTopKBlocks) * sizeof(int32_t));
        const size_t count_bytes    = qsa_align_up(sizeof(uint32_t));
        const size_t radix_bytes    = qsa_radix_scratch_bytes();
        const size_t header_bytes   = scores_bytes + selected_bytes + count_bytes + radix_bytes;
        void* attn_ws = (workspace && workspace_bytes > header_bytes)
            ? (static_cast<unsigned char*>(workspace) + header_bytes)
            : workspace;
        size_t attn_ws_bytes = (workspace && workspace_bytes > header_bytes)
            ? (workspace_bytes - header_bytes)
            : workspace_bytes;
        qsa_decode_attn(
            q, gate, kv_cache, device_pos, nullptr, nullptr,
            out, attn_ws, attn_ws_bytes, max_splits, stream, out_q8_opt);
        return;
    }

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

    int splits = std::clamp(max_splits, 1, kQsaMaxDecodeSplits);
    if (!attn_ws || attn_ws_bytes < qsa_decode_attn_workspace_bytes(2)) {
        splits = 1;
    } else {
        while (splits > 1 && attn_ws_bytes < qsa_decode_attn_workspace_bytes(splits)) {
            --splits;
        }
    }

    if (splits > 1) {
        const int32_t* kv_pt = session_page_table(
            kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);
        const int32_t* idx_pt = session_page_table(
            idx_cache.page_table, idx_cache.page_table_stride, idx_cache.session_id);
        const unsigned char* ck = static_cast<const unsigned char*>(kv_cache.cache_k);
        const unsigned char* cv = static_cast<const unsigned char*>(kv_cache.cache_v);
        const uint16_t* kp = idx_cache.k_pooled;
        auto* st = static_cast<RadixMultiState*>(radix_buf);
        float* partials = static_cast<float*>(attn_ws);
        int q_groups = (splits <= 16) ? 2 : 1;

        bool launched_coop = false;
        dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
            const void* coop_fn =
                reinterpret_cast<const void*>(qsa_decode_select_and_attn_coop_kernel<KF, VF>);
            if (query_coop_launch_ok(coop_fn, int(kRadixMultiCtas), 256)) {
                void* args[] = {
                    &q, &gate, &idx_q, &ck, &cv, &kv_pt, &kp, &idx_pt, &device_pos,
                    &scores_buf, &selected_buf, &count_buf, &st, &partials, &out,
                    &out_q8_opt, &splits, &q_groups
                };
                hip_check(hipLaunchCooperativeKernel(
                    coop_fn, dim3(kRadixMultiCtas), dim3(256), args, 0, stream));
                launched_coop = true;
            }
        });
        if (launched_coop) return;
    }

    qsa_indexer_score_decode(idx_q, idx_cache, device_pos, scores_buf, false, stream);
    qsa_top512_select_decode(scores_buf, device_pos, selected_buf, count_buf, stream, radix_buf, radix_bytes);
    qsa_decode_attn(
        q, gate, kv_cache, device_pos, selected_buf, count_buf,
        out, attn_ws, attn_ws_bytes, max_splits, stream, out_q8_opt);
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

    // Fast FlashAttention-2 M=32 8-Wave Dual-Half WMMA path for dense f16 KV on gfx11 & gfx12,
    // paired with 4-Wave 2Q/Wave 4-Key-Prefetch Wave32 for sparse QSA tokens (> 2048).
    if (kv_cache.k_fmt == KvFormat::f16 && kv_cache.v_fmt == KvFormat::f16 &&
        g4::gpu_arch::is_supported_wmma_arch(g4::gpu_arch::query_gpu_arch().gcn_arch_name)) {
        const auto* ck_f16 = static_cast<const _Float16*>(kv_cache.cache_k);
        const auto* cv_f16 = static_cast<const _Float16*>(kv_cache.cache_v);
        const uint32_t u_tokens = uint32_t(tokens);

        // Leading dense token count: (start_pos + t + 1) / 4 <= 512 <=> start_pos + t < 2051.
        uint32_t dense_end = u_tokens;
        if (selected_blocks != nullptr) {
            constexpr uint32_t kFirstSparsePos = (uint32_t(kQsaTopKBlocks) + 1u) * 4u - 1u; // 2051
            if (start_pos >= kFirstSparsePos) {
                dense_end = 0u;
            } else {
                dense_end = std::min(u_tokens, kFirstSparsePos - start_pos);
            }
        }

        if (dense_end > 0u) {
            const uint32_t grid_x = (dense_end + 3u) >> 2; // 4 tokens (M=32) per CTA
            const bool can_stage_in_out = (q != out) && (gate != out) && (dense_end >= 16u);
            if (can_stage_in_out) {
                hipLaunchKernelGGL(
                    qsa_prepare_q_dual_half_in_out_kernel,
                    dim3(dense_end * uint32_t(kQsaNumHeads)),
                    dim3(kQsaHeadDim),
                    0,
                    stream,
                    q, out, 0u, dense_end);
                hip_check(hipGetLastError());
                hipLaunchKernelGGL(
                    (qsa_prefill_attn_wmma_dense_f16_kernel<true>),
                    dim3(grid_x, uint32_t(kQsaNumKvHeads)),
                    dim3(256),
                    0,
                    stream,
                    q, gate, ck_f16, cv_f16, kv_pt,
                    start_pos, 0u, dense_end, out);
            } else {
                hipLaunchKernelGGL(
                    (qsa_prefill_attn_wmma_dense_f16_kernel<false>),
                    dim3(grid_x, uint32_t(kQsaNumKvHeads)),
                    dim3(256),
                    0,
                    stream,
                    q, gate, ck_f16, cv_f16, kv_pt,
                    start_pos, 0u, dense_end, out);
            }
            hip_check(hipGetLastError());
        }
        if (dense_end < u_tokens) {
            const uint32_t sparse_cnt = u_tokens - dense_end;
            hipLaunchKernelGGL(
                (qsa_prefill_attn_wave32_kernel<KvFormat::f16, KvFormat::f16>),
                dim3(sparse_cnt, uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q, gate,
                static_cast<const unsigned char*>(kv_cache.cache_k),
                static_cast<const unsigned char*>(kv_cache.cache_v),
                kv_pt, start_pos, dense_end, selected_blocks, selected_counts, out);
            hip_check(hipGetLastError());
        }
        return;
    }

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        hipLaunchKernelGGL(
            (qsa_prefill_attn_wave32_kernel<KF, VF>),
            dim3(uint32_t(tokens), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            q, gate,
            static_cast<const unsigned char*>(kv_cache.cache_k),
            static_cast<const unsigned char*>(kv_cache.cache_v),
            kv_pt, start_pos, 0u, selected_blocks, selected_counts, out);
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
