#include "qwen4_35b_attn.hpp"
#include "qwen4_35b_kv_transform.hpp"

#include "g4/gpu_arch.hpp"
#include "g4/quant/fdot2_common.hpp"
#include "g4/quant/soa_repack.hpp"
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

inline bool stream_is_capturing(hipStream_t stream) noexcept {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess) {
        return false;
    }
    return status != hipStreamCaptureStatusNone;
}

constexpr size_t kBmsTensorFloats = qsa_bms_stage_bytes() / (2 * sizeof(float));

inline bool bms_has_stage(const QsaKvCacheView& kv) noexcept {
    return kv.bms_stage && kv.bms_mu_k && kv.bms_mu_v && kv.bms_sealed;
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
// Device Wave32 Primitives, Q8_0 Dot Ops, BlockQ8_1 Quantization & Paged Addressing
// ============================================================================

#if G4_DEVICE_WMMA_GFX11
using ActiveWmma = arch_gfx11::WmmaTraits;
using WmmaFloat8 = arch_gfx11::Float8;
#elif G4_DEVICE_WMMA_GFX12
using ActiveWmma = arch_gfx12::WmmaTraits;
using WmmaFloat8 = arch_gfx12::Float8;
#endif

__device__ __forceinline__ int32_t dev_dp4a_s8(int32_t a, int32_t b, int32_t acc) {
#if G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const auto* pa = reinterpret_cast<const int8_t*>(&a);
    const auto* pb = reinterpret_cast<const int8_t*>(&b);
    return acc + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ uint16_t dev_load_u16(const void* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 dev_load_u4(const void* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

using nt_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

template <bool NonTemporal>
__device__ __forceinline__ uint4 dev_load_aligned_u4(const uint4* p) {
    if constexpr (NonTemporal) {
        const nt_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const nt_u32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint16_t dev_load_aligned_u16(const uint16_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

__device__ __forceinline__ float dev_fp16_bits_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
}

template <bool NonTemporal>
__device__ __forceinline__ float dot_q8_0_soa_2lanes_reg(
    const uint4* __restrict__ qs_row_u4,
    const uint16_t* __restrict__ d_row,
    int bi, int sub2,
    int32_t u0, int32_t u1,
    int32_t u2, int32_t u3,
    float dx) {
    const uint4 w4 = dev_load_aligned_u4<NonTemporal>(qs_row_u4 + static_cast<size_t>(bi) * 2u + static_cast<size_t>(sub2));
    const float dw = dev_fp16_bits_to_f32(dev_load_aligned_u16<NonTemporal>(d_row + bi));
    int32_t sumi = dev_dp4a_s8(static_cast<int32_t>(w4.x), u0, 0);
    sumi = dev_dp4a_s8(static_cast<int32_t>(w4.y), u1, sumi);
    sumi = dev_dp4a_s8(static_cast<int32_t>(w4.z), u2, sumi);
    sumi = dev_dp4a_s8(static_cast<int32_t>(w4.w), u3, sumi);
    return (dw * dx) * static_cast<float>(sumi);
}

__device__ __forceinline__ void load_half_blk32_q8_1(
    const g4::quant::BlockQ8_1* __restrict__ xb,
    int sub2,
    int32_t& u0, int32_t& u1,
    int32_t& u2, int32_t& u3,
    float& d_out) {
    d_out = dev_fp16_bits_to_f32(xb->d);
    const uint4 q = dev_load_u4(xb->qs + sub2 * 16);
    u0 = static_cast<int32_t>(q.x);
    u1 = static_cast<int32_t>(q.y);
    u2 = static_cast<int32_t>(q.z);
    u3 = static_cast<int32_t>(q.w);
}

__device__ __forceinline__ void quantize_half_blk32_reg(
    const float* __restrict__ x_blk,
    int sub2,
    int32_t& u0, int32_t& u1,
    int32_t& u2, int32_t& u3,
    float& d_out) {
    float4 v0, v1, v2, v3;
    const float* p = x_blk + sub2 * 16;
    __builtin_memcpy(&v0, p +  0, sizeof(float4));
    __builtin_memcpy(&v1, p +  4, sizeof(float4));
    __builtin_memcpy(&v2, p +  8, sizeof(float4));
    __builtin_memcpy(&v3, p + 12, sizeof(float4));

    float amax0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    float amax1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    float amax2 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w)));
    float amax3 = fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)));
    float amax = fmaxf(fmaxf(amax0, amax1), fmaxf(amax2, amax3));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    d_out = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    auto pack4 = [id](float4 v) -> int32_t {
        const int q0 = __float2int_rn(v.x * id);
        const int q1 = __float2int_rn(v.y * id);
        const int q2 = __float2int_rn(v.z * id);
        const int q3 = __float2int_rn(v.w * id);
        return static_cast<int32_t>(
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24));
    };
    u0 = pack4(v0);
    u1 = pack4(v1);
    u2 = pack4(v2);
    u3 = pack4(v3);
}

__device__ __forceinline__ float dot_q8_0_2lanes_reg(
    const uint8_t* __restrict__ bp,
    int sub2,
    int32_t u0, int32_t u1,
    int32_t u2, int32_t u3,
    float dx) {
    const float dw = dev_fp16_bits_to_f32(dev_load_u16(bp));
    const uint4 w4 = dev_load_u4(bp + 2 + sub2 * 16);
    int32_t sumi = dev_dp4a_s8(static_cast<int32_t>(w4.x), u0, 0);
    sumi = dev_dp4a_s8(static_cast<int32_t>(w4.y), u1, sumi);
    sumi = dev_dp4a_s8(static_cast<int32_t>(w4.z), u2, sumi);
    sumi = dev_dp4a_s8(static_cast<int32_t>(w4.w), u3, sumi);
    return (dw * dx) * static_cast<float>(sumi);
}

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

// 3D Interleaved M-RoPE (IMRoPE) on first 64 dims with sections = [11, 11, 10, 0].
// Verified against vendor/llama.cpp/ggml/src/ggml-cuda/rope.cu:267-277:
//   h: 11 pairs (lanes 1,4,7,10,13,16,19,22,25,28,31)
//   w: 10 pairs (lanes 2,5,8,11,14,17,20,23,26,29)
//   t: 11 pairs (lanes 0,3,6,9,12,15,18,21,24,27,30)
// When pos_t == pos_h == pos_w, evaluates p == pos_t and delegates identically
// to apply_imrope64_pair (guaranteed 0.0 bit-exact with 1D text-only path).
__device__ __forceinline__ void apply_imrope64_pair_3d(
    float& v0,
    float& v1,
    uint32_t pos_t,
    uint32_t pos_h,
    uint32_t pos_w,
    int lane,
    float log2_theta_scale) {
    const uint32_t p = (lane % 3 == 1)              ? pos_h
                     : (lane % 3 == 2 && lane < 30) ? pos_w
                                                    : pos_t;
    apply_imrope64_pair(v0, v1, p, lane, log2_theta_scale);
}

// Resolve the 3D (pos_t, pos_h, pos_w) of the first member token (kv_pos & ~3u)
// of a completing 4-token QSA pool during decode. Shared identically by both
// current-step indexer scoring (s_k_cur) and persistent k_pooled cache writes.
__device__ __forceinline__ void resolve_decode_pool_pos0_thw(
    uint32_t kv_pos,
    const uint32_t* __restrict__ d_rope_pos_ptr,
    const uint32_t* __restrict__ d_pool_pos0_thw_ptr,
    uint32_t& out_pt,
    uint32_t& out_ph,
    uint32_t& out_pw) {
    if (d_pool_pos0_thw_ptr) {
        out_pt = d_pool_pos0_thw_ptr[0];
        out_ph = d_pool_pos0_thw_ptr[1];
        out_pw = d_pool_pos0_thw_ptr[2];
    } else if (d_rope_pos_ptr) {
        const uint32_t rp = d_rope_pos_ptr[0];
        const uint32_t p0 = (rp >= 3u) ? (rp - 3u) : 0u;
        out_pt = p0;
        out_ph = p0;
        out_pw = p0;
    } else {
        const uint32_t p0 = kv_pos & ~3u;
        out_pt = p0;
        out_ph = p0;
        out_pw = p0;
    }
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

// Emit 256 FP16 elements (one Q head) from a wave32 where lane l holds 8 contiguous
// elements [8*l .. 8*l+7], using exact IEEE RNE (__float2half_rn) with 128-bit coalesced stores.
__device__ __forceinline__ void emit_head256_f16_contig8(
    const float v[8],
    int lane,
    __half* __restrict__ head_f16_dst) {
    __half2 h[4];
    h[0] = __halves2half2(__float2half_rn(v[0]), __float2half_rn(v[1]));
    h[1] = __halves2half2(__float2half_rn(v[2]), __float2half_rn(v[3]));
    h[2] = __halves2half2(__float2half_rn(v[4]), __float2half_rn(v[5]));
    h[3] = __halves2half2(__float2half_rn(v[6]), __float2half_rn(v[7]));
    uint4 u;
    __builtin_memcpy(&u, h, sizeof(uint4));
    reinterpret_cast<uint4*>(head_f16_dst)[lane] = u;
}

// Cast 16 contiguous FP32 activations into 2x uint4 (8x __half2) via IEEE RNE __float2half_rn.
__device__ __forceinline__ void cast_f32x16_to_f16_u4x2(
    const float* __restrict__ p,
    uint4& x0,
    uint4& x1) {
    const float4 a = *reinterpret_cast<const float4*>(p +  0);
    const float4 b = *reinterpret_cast<const float4*>(p +  4);
    const float4 c = *reinterpret_cast<const float4*>(p +  8);
    const float4 d = *reinterpret_cast<const float4*>(p + 12);
    const __half2 h0 = __halves2half2(__float2half_rn(a.x), __float2half_rn(a.y));
    const __half2 h1 = __halves2half2(__float2half_rn(a.z), __float2half_rn(a.w));
    const __half2 h2 = __halves2half2(__float2half_rn(b.x), __float2half_rn(b.y));
    const __half2 h3 = __halves2half2(__float2half_rn(b.z), __float2half_rn(b.w));
    const __half2 h4 = __halves2half2(__float2half_rn(c.x), __float2half_rn(c.y));
    const __half2 h5 = __halves2half2(__float2half_rn(c.z), __float2half_rn(c.w));
    const __half2 h6 = __halves2half2(__float2half_rn(d.x), __float2half_rn(d.y));
    const __half2 h7 = __halves2half2(__float2half_rn(d.z), __float2half_rn(d.w));
    __builtin_memcpy(&x0.x, &h0, 4);
    __builtin_memcpy(&x0.y, &h1, 4);
    __builtin_memcpy(&x0.z, &h2, 4);
    __builtin_memcpy(&x0.w, &h3, 4);
    __builtin_memcpy(&x1.x, &h4, 4);
    __builtin_memcpy(&x1.y, &h5, 4);
    __builtin_memcpy(&x1.z, &h6, 4);
    __builtin_memcpy(&x1.w, &h7, 4);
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
// 0B. Heterogeneous-CTA Fused Q8_0 QKV + BF16 Indexer Q/K Decode Kernel
// ============================================================================
// 128 threads (4 waves of 32), 64 B LDS:
//   - blockIdx.x <  n_idx_ctas: Cooperative 4-wave BF16 idx_q + idx_k (4 rows/CTA, 4x x_f32 reuse,
//                               only 2 iterations for K=2048, scheduled FIRST to avoid tail imbalance!)
// Single-weight-read B<=8 Heterogeneous-CTA Q8_0 QKV + BF16 Indexer Q/K projection.
// Reads every Q8_0 Q/K/V row and every BF16 idx_q/idx_k row EXACTLY ONCE across all B<=8 tokens!
// Grid: (n_idx_ctas + n_qkv_ctas), Block: 128 (4 waves = 4 rows/CTA for both QKV and Indexer).
template <bool SoaQkv = false, bool NonTemporal = false, int StaticB = 8>
__global__ __launch_bounds__(128)
void qsa_qkv_and_idx_b8_q8_0_bf16_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_k,
    const uint8_t* __restrict__ w_v,
    const uint16_t* __restrict__ w_idx_q,
    const uint16_t* __restrict__ w_idx_k,
    const float* __restrict__ x_f32,
    const g4::quant::BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    float* __restrict__ idx_q_out,
    float* __restrict__ idx_k_out,
    int rows_q, int rows_k, int rows_v,
    int cta_q, int cta_qk, int n_idx_ctas,
    int idx_q_rows, int idx_k_rows,
    int cols,
    int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (bx >= n_idx_ctas) {
        const int qkv_bx = bx - n_idx_ctas;
        const uint8_t* w_cur;
        float* y_cur;
        int rows_cur;
        int local_bx;
        if (qkv_bx < cta_q) {
            w_cur = w_q; y_cur = y_q; rows_cur = rows_q; local_bx = qkv_bx;
        } else if (qkv_bx < cta_qk) {
            w_cur = w_k; y_cur = y_k; rows_cur = rows_k; local_bx = qkv_bx - cta_q;
        } else {
            w_cur = w_v; y_cur = y_v; rows_cur = rows_v; local_bx = qkv_bx - cta_qk;
        }

        const int row = local_bx * 4 + wave;
        if (row >= rows_cur) return;

        const int num_blk32 = cols >> 5;
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* rp = w_cur + static_cast<size_t>(row) * row_stride;
        const int sub2 = lane & 1;
        const int blk_off_lane = lane >> 1;

        float acc[kB];
        #pragma unroll
        for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

        for (int bi = blk_off_lane; bi < num_blk32; bi += 16) {
            uint4 wv;
            float wd;
            if constexpr (SoaQkv) {
                wv = dev_load_aligned_u4<NonTemporal>(reinterpret_cast<const uint4*>(rp) + bi * 2 + sub2);
                wd = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rp + cols)[bi]));
            } else {
                const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(g4::quant::BlockQ8_0);
                wd = __half2float(__ushort_as_half(dev_load_u16(bp)));
                wv = dev_load_u4(bp + 2 + sub2 * 16);
            }
            const int32_t w0 = static_cast<int32_t>(wv.x);
            const int32_t w1 = static_cast<int32_t>(wv.y);
            const int32_t w2 = static_cast<int32_t>(wv.z);
            const int32_t w3 = static_cast<int32_t>(wv.w);

            #pragma unroll
            for (int b = 0; b < kB; ++b) {
                if (StaticB > 0 || b < runtime_batch) {
                    int32_t u0, u1, u2, u3;
                    float dx;
                    load_half_blk32_q8_1(x_q8 + static_cast<size_t>(b) * num_blk32 + bi,
                                         sub2, u0, u1, u2, u3, dx);
                    int32_t idot = 0;
                    idot = dev_dp4a_s8(w0, u0, idot);
                    idot = dev_dp4a_s8(w1, u1, idot);
                    idot = dev_dp4a_s8(w2, u2, idot);
                    idot = dev_dp4a_s8(w3, u3, idot);
                    acc[b] += (wd * dx) * static_cast<float>(idot);
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < runtime_batch) {
                const float s = wave_sum(acc[b]);
                if (lane == 0) {
                    y_cur[static_cast<size_t>(b) * rows_cur + row] = s;
                }
            }
        }
        return;
    }

    // Cooperative 4-wave BF16 Indexer Q + K branch (4 rows/CTA, bit-exact with B=1 qsa_qkv_and_idx_decode!).
    const int row0      = bx * 4;
    const int total_idx = idx_q_rows + idx_k_rows;
    const int n8        = cols >> 3;
    __shared__ float s_red[4][kB];

    for (int r = 0; r < 4; ++r) {
        const int gr = row0 + r;
        if (gr >= total_idx) break;

        const bool is_q = (gr < idx_q_rows);
        const int lr = is_q ? gr : (gr - idx_q_rows);
        const uint4* w_row = reinterpret_cast<const uint4*>(
            (is_q ? w_idx_q : w_idx_k) + static_cast<size_t>(lr) * static_cast<size_t>(cols));
        float* out_base = is_q ? idx_q_out : idx_k_out;
        const int out_stride = is_q ? idx_q_rows : idx_k_rows;

        float acc[kB];
        #pragma unroll
        for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

        for (int i = tid; i < n8; i += 128) {
            const uint4 wv = dev_load_aligned_u4<NonTemporal>(w_row + i);
            const float w0 = __uint_as_float(wv.x << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(wv.y << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(wv.z << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(wv.w << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);

            #pragma unroll
            for (int b = 0; b < kB; ++b) {
                if (StaticB > 0 || b < runtime_batch) {
                    const float4* xr = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * cols);
                    const float4 x0 = xr[i * 2 + 0];
                    const float4 x1 = xr[i * 2 + 1];
                    float s = acc[b];
                    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
                    s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                    s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
                    s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                    acc[b] = s;
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < runtime_batch) {
                const float ws = wave_sum(acc[b]);
                if (lane == 0) s_red[wave][b] = ws;
            }
        }
        __syncthreads();

        if (tid < kB && (StaticB > 0 || tid < runtime_batch)) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) tot += s_red[w][tid];
            out_base[static_cast<size_t>(tid) * out_stride + lr] = tot;
        }
        if (r + 1 < 4) __syncthreads();
    }
}

//   - blockIdx.x >= n_idx_ctas: Zero-LDS Q8_0 QKV (8 rows/CTA = 4 waves x 2 rows/wave, ~17.4 KB/CTA)
template <int QkvRowsPerWave, int IdxRowsPerCta, bool FromPreQuant, bool SoaQkv = false, bool NonTemporal = false>
__global__ __launch_bounds__(128)
void qsa_qkv_and_idx_decode_q8_0_bf16_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_k,
    const uint8_t* __restrict__ w_v,
    const uint16_t* __restrict__ w_idx_q,
    const uint16_t* __restrict__ w_idx_k,
    const float* __restrict__ x_f32,
    const g4::quant::BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    float* __restrict__ idx_q_out,
    float* __restrict__ idx_k_out,
    int rows_q, int rows_k, int rows_v,
    int cta_q, int cta_qk, int n_idx_ctas,
    int idx_q_rows, int idx_k_rows,
    int cols) {
    const int bx   = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (bx >= n_idx_ctas) {
        constexpr int kRowsPerCta = 4 * QkvRowsPerWave;
        const int qkv_bx = bx - n_idx_ctas;
        const uint8_t* w_cur;
        float* y_cur;
        int rows_cur;
        int local_bx;
        if (qkv_bx < cta_q) {
            w_cur = w_q; y_cur = y_q; rows_cur = rows_q; local_bx = qkv_bx;
        } else if (qkv_bx < cta_qk) {
            w_cur = w_k; y_cur = y_k; rows_cur = rows_k; local_bx = qkv_bx - cta_q;
        } else {
            w_cur = w_v; y_cur = y_v; rows_cur = rows_v; local_bx = qkv_bx - cta_qk;
        }

        const int base_row = local_bx * kRowsPerCta + wave * QkvRowsPerWave;
        const int num_blk32 = cols >> 5;
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(g4::quant::BlockQ8_0);
        const int sub2 = lane & 1;
        const int blk_off_lane = lane >> 1;

        const float* x_f32_b = FromPreQuant ? nullptr : (x_f32 + static_cast<size_t>(b) * cols);
        const g4::quant::BlockQ8_1* x_q8_b = FromPreQuant ? (x_q8 + static_cast<size_t>(b) * num_blk32) : nullptr;

        float acc[QkvRowsPerWave];
        #pragma unroll
        for (int r = 0; r < QkvRowsPerWave; ++r) acc[r] = 0.0f;

        for (int bi = blk_off_lane; bi < num_blk32; bi += 16) {
            int32_t u0, u1, u2, u3;
            float dx;
            if constexpr (FromPreQuant) {
                load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
            } else {
                quantize_half_blk32_reg(x_f32_b + static_cast<size_t>(bi) * 32, sub2, u0, u1, u2, u3, dx);
            }
            const size_t blk_off = static_cast<size_t>(bi) * sizeof(g4::quant::BlockQ8_0);
            #pragma unroll
            for (int r = 0; r < QkvRowsPerWave; ++r) {
                const int row = base_row + r;
                if (row < rows_cur) {
                    if constexpr (SoaQkv) {
                        const uint8_t* rp = w_cur + static_cast<size_t>(row) * row_stride;
                        acc[r] += dot_q8_0_soa_2lanes_reg<NonTemporal>(
                            reinterpret_cast<const uint4*>(rp),
                            reinterpret_cast<const uint16_t*>(rp + cols),
                            bi, sub2, u0, u1, u2, u3, dx);
                    } else {
                        acc[r] += dot_q8_0_2lanes_reg(w_cur + static_cast<size_t>(row) * row_stride + blk_off,
                                                      sub2, u0, u1, u2, u3, dx);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < QkvRowsPerWave; ++r) {
            acc[r] = wave_sum(acc[r]);
            const int row = base_row + r;
            if (lane == 0 && row < rows_cur) {
                y_cur[static_cast<size_t>(b) * rows_cur + row] = acc[r];
            }
        }
        return;
    }

    // Cooperative 4-wave BF16 Indexer Q + K branch (4 rows/CTA, 4x x_f32 register reuse!).
    const int row0      = bx * IdxRowsPerCta;
    const int total_idx = idx_q_rows + idx_k_rows;
    const int n8        = cols >> 3;
    const float4* __restrict__ x_row =
        reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * static_cast<size_t>(cols));

    const uint4* w_ptr[IdxRowsPerCta];
    #pragma unroll
    for (int r = 0; r < IdxRowsPerCta; ++r) {
        const int gr = row0 + r;
        if (gr < total_idx) {
            const bool is_q = (gr < idx_q_rows);
            const int lr = is_q ? gr : (gr - idx_q_rows);
            w_ptr[r] = reinterpret_cast<const uint4*>(
                (is_q ? w_idx_q : w_idx_k) + static_cast<size_t>(lr) * static_cast<size_t>(cols));
        } else {
            w_ptr[r] = nullptr;
        }
    }

    float acc[IdxRowsPerCta];
    #pragma unroll
    for (int r = 0; r < IdxRowsPerCta; ++r) acc[r] = 0.0f;

    for (int i = tid; i < n8; i += 128) {
        const float4 x0 = x_row[i * 2 + 0];
        const float4 x1 = x_row[i * 2 + 1];
        uint4 wv[IdxRowsPerCta];
        #pragma unroll
        for (int r = 0; r < IdxRowsPerCta; ++r) {
            wv[r] = w_ptr[r] ? dev_load_aligned_u4<NonTemporal>(w_ptr[r] + i) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int r = 0; r < IdxRowsPerCta; ++r) {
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

    __shared__ float s_red[4][IdxRowsPerCta];
    #pragma unroll
    for (int r = 0; r < IdxRowsPerCta; ++r) {
        acc[r] = wave_sum(acc[r]);
        if (lane == 0) s_red[wave][r] = acc[r];
    }
    __syncthreads();

    if (tid < IdxRowsPerCta) {
        const int gr = row0 + tid;
        if (gr < total_idx) {
            const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
            if (gr < idx_q_rows) {
                idx_q_out[static_cast<size_t>(b) * static_cast<size_t>(idx_q_rows) + static_cast<size_t>(gr)] = tot;
            } else {
                idx_k_out[static_cast<size_t>(b) * static_cast<size_t>(idx_k_rows) + static_cast<size_t>(gr - idx_q_rows)] = tot;
            }
        }
    }
}

// ============================================================================
// 0C. Heterogeneous-CTA Fused Q8_0 (v_dot2_f32_f16) QKV + BF16 Indexer Q/K Decode
// ============================================================================
// Single-pass TileB<=16 (gy = ceil(batch/16), non-temporal gated on gy == 1) with:
//   - Q/K/V CTAs: 0-bank-conflict LDS x_f16 tile + magic-bias int8->f16x2 unpack hoisted
//     ONCE per weight K-block outside the b loop, bit-exact 0.0e+00 vs B=1!
//   - BF16 Indexer CTAs: exact x_f32 directly, binary-tree 4-wave reduction matching B=1!
template <bool SoaQkv, bool NonTemporal, int StaticB, bool FromF16>
__global__ __launch_bounds__(128)
void qsa_qkv_and_idx_tileb_f16_bf16_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_k,
    const uint8_t* __restrict__ w_v,
    const uint16_t* __restrict__ w_idx_q,
    const uint16_t* __restrict__ w_idx_k,
    const float* __restrict__ x_f32,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    float* __restrict__ idx_q_out,
    float* __restrict__ idx_k_out,
    int rows_q, int rows_k, int rows_v,
    int cta_q, int cta_qk, int n_idx_ctas,
    int idx_q_rows, int idx_k_rows,
    int cols,
    int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 16;
    constexpr bool kUseLdsX = (kB >= 8) || !FromF16;
    const int bx   = static_cast<int>(blockIdx.x);
    const int t0   = static_cast<int>(blockIdx.y) * 16;
    const int cur_b = (StaticB > 0) ? StaticB : min(16, runtime_batch - t0);
    if (cur_b <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ union {
        uint4 s_x[kUseLdsX ? kB : 1][2][kUseLdsX ? 32 : 1]; // 0-bank-conflict tile for B>=8 / cast
        float s_red[4][kB];                                  // 4-wave reduction buffer for BF16 idx
    } u_lds;

    if (bx >= n_idx_ctas) {
        const int qkv_bx = bx - n_idx_ctas;
        const uint8_t* w_cur;
        float* y_cur;
        int rows_cur;
        int local_bx;
        if (qkv_bx < cta_q) {
            w_cur = w_q; y_cur = y_q; rows_cur = rows_q; local_bx = qkv_bx;
        } else if (qkv_bx < cta_qk) {
            w_cur = w_k; y_cur = y_k; rows_cur = rows_k; local_bx = qkv_bx - cta_q;
        } else {
            w_cur = w_v; y_cur = y_v; rows_cur = rows_v; local_bx = qkv_bx - cta_qk;
        }

        const int row = local_bx * 4 + wave;
        if constexpr (!kUseLdsX) {
            if (row >= rows_cur) return;
        }

        const int num_blk32 = cols >> 5;
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* rp = (row < rows_cur) ? (w_cur + static_cast<size_t>(row) * row_stride) : nullptr;
        const int sub2 = lane & 1;
        const int blk_off_lane = lane >> 1;

        float acc[kB];
        #pragma unroll
        for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

        if constexpr (kUseLdsX) {
            for (int bi_base = 0; bi_base < num_blk32; bi_base += 16) {
                const int bi = bi_base + blk_off_lane;
                if (bi < num_blk32) {
                    for (int b = wave; b < cur_b; b += 4) {
                        const size_t tok_off = static_cast<size_t>(t0 + b) * static_cast<size_t>(cols) +
                                               static_cast<size_t>(bi) * 32u + static_cast<size_t>(sub2) * 16u;
                        uint4 x0, x1;
                        if constexpr (FromF16) {
                            x0 = g4::quant::fdot2::half_load_u4(x_f16 + tok_off + 0);
                            x1 = g4::quant::fdot2::half_load_u4(x_f16 + tok_off + 8);
                        } else {
                            cast_f32x16_to_f16_u4x2(x_f32 + tok_off, x0, x1);
                        }
                        u_lds.s_x[b][0][lane] = x0;
                        u_lds.s_x[b][1][lane] = x1;
                    }
                }
                __syncthreads();

                if (rp != nullptr && bi < num_blk32) {
                    uint4 wv;
                    float wd;
                    if constexpr (SoaQkv) {
                        wv = g4::quant::fdot2::ld_a16_u4<NonTemporal>(
                            reinterpret_cast<const uint4*>(rp) + static_cast<size_t>(bi) * 2u + static_cast<size_t>(sub2));
                        wd = g4::quant::fdot2::fp16_bits_to_f32(
                            g4::quant::fdot2::ld_a2_u16<NonTemporal>(
                                reinterpret_cast<const uint16_t*>(rp + cols) + bi));
                    } else {
                        const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(g4::quant::BlockQ8_0);
                        wd = g4::quant::fdot2::fp16_bits_to_f32(g4::quant::fdot2::ld_a2_u16<false>(bp));
                        wv = g4::quant::fdot2::ld_u4<false>(bp + 2 + sub2 * 16);
                    }
                    g4::quant::fdot2::f16x2 wf[8];
                    g4::quant::fdot2::unpack_i8x16_f16x2(wv, wf);

                    #pragma unroll
                    for (int b = 0; b < kB; ++b) {
                        if (StaticB > 0 || b < cur_b) {
                            const uint4 x0 = u_lds.s_x[b][0][lane];
                            const uint4 x1 = u_lds.s_x[b][1][lane];
                            const float dot16 = g4::quant::fdot2::dot16_f16x2(wf, x0, x1, 0.0f);
                            acc[b] = fmaf(wd, dot16, acc[b]);
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            for (int bi = blk_off_lane; bi < num_blk32; bi += 16) {
                uint4 wv;
                float wd;
                if constexpr (SoaQkv) {
                    wv = g4::quant::fdot2::ld_a16_u4<NonTemporal>(
                        reinterpret_cast<const uint4*>(rp) + static_cast<size_t>(bi) * 2u + static_cast<size_t>(sub2));
                    wd = g4::quant::fdot2::fp16_bits_to_f32(
                        g4::quant::fdot2::ld_a2_u16<NonTemporal>(
                            reinterpret_cast<const uint16_t*>(rp + cols) + bi));
                } else {
                    const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(g4::quant::BlockQ8_0);
                    wd = g4::quant::fdot2::fp16_bits_to_f32(g4::quant::fdot2::ld_a2_u16<false>(bp));
                    wv = g4::quant::fdot2::ld_u4<false>(bp + 2 + sub2 * 16);
                }
                g4::quant::fdot2::f16x2 wf[8];
                g4::quant::fdot2::unpack_i8x16_f16x2(wv, wf);

                const size_t x_blk_off = static_cast<size_t>(bi) * 32u + static_cast<size_t>(sub2) * 16u;
                #pragma unroll
                for (int b = 0; b < kB; ++b) {
                    if (StaticB > 0 || b < cur_b) {
                        const size_t tok_off = static_cast<size_t>(t0 + b) * static_cast<size_t>(cols) + x_blk_off;
                        const uint4 x0 = g4::quant::fdot2::half_load_u4(x_f16 + tok_off + 0);
                        const uint4 x1 = g4::quant::fdot2::half_load_u4(x_f16 + tok_off + 8);
                        const float dot16 = g4::quant::fdot2::dot16_f16x2(wf, x0, x1, 0.0f);
                        acc[b] = fmaf(wd, dot16, acc[b]);
                    }
                }
            }
        }

        if (rp != nullptr) {
            #pragma unroll
            for (int b = 0; b < kB; ++b) {
                if (StaticB > 0 || b < cur_b) {
                    const float s = wave_sum(acc[b]);
                    if (lane == 0) {
                        y_cur[static_cast<size_t>(t0 + b) * static_cast<size_t>(rows_cur) + static_cast<size_t>(row)] = s;
                    }
                }
            }
        }
        return;
    }

    // Cooperative 4-wave BF16 Indexer Q + K branch (4 rows/CTA, exact x_f32, bit-exact with B=1).
    const int row0      = bx * 4;
    const int total_idx = idx_q_rows + idx_k_rows;
    const int n8        = cols >> 3;

    for (int r = 0; r < 4; ++r) {
        const int gr = row0 + r;
        if (gr >= total_idx) break;

        const bool is_q = (gr < idx_q_rows);
        const int lr = is_q ? gr : (gr - idx_q_rows);
        const uint4* w_row = reinterpret_cast<const uint4*>(
            (is_q ? w_idx_q : w_idx_k) + static_cast<size_t>(lr) * static_cast<size_t>(cols));
        float* out_base = is_q ? idx_q_out : idx_k_out;
        const int out_stride = is_q ? idx_q_rows : idx_k_rows;

        float acc[kB];
        #pragma unroll
        for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

        for (int i = tid; i < n8; i += 128) {
            const uint4 wv = g4::quant::fdot2::ld_a16_u4<NonTemporal>(w_row + i);
            const float w0 = __uint_as_float(wv.x << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(wv.y << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(wv.z << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(wv.w << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);

            #pragma unroll
            for (int b = 0; b < kB; ++b) {
                if (StaticB > 0 || b < cur_b) {
                    const float4* xr = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(t0 + b) * static_cast<size_t>(cols));
                    const float4 x0 = xr[i * 2 + 0];
                    const float4 x1 = xr[i * 2 + 1];
                    float s = acc[b];
                    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
                    s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                    s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
                    s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                    acc[b] = s;
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < cur_b) {
                const float ws = wave_sum(acc[b]);
                if (lane == 0) u_lds.s_red[wave][b] = ws;
            }
        }
        __syncthreads();

        if (tid < kB && (StaticB > 0 || tid < cur_b)) {
            const float tot = (u_lds.s_red[0][tid] + u_lds.s_red[1][tid]) +
                              (u_lds.s_red[2][tid] + u_lds.s_red[3][tid]);
            out_base[static_cast<size_t>(t0 + tid) * static_cast<size_t>(out_stride) + static_cast<size_t>(lr)] = tot;
        }
        if (r + 1 < 4) __syncthreads();
    }
}

// B == 1 zero-LDS Q8_0 (v_dot2_f32_f16) QKV (8 rows/CTA = 4 waves x 2 rows/wave) +
// Cooperative 4-wave BF16 Indexer Q/K (4 rows/CTA), identical K-reduction order to tileb!
template <int QkvRowsPerWave, int IdxRowsPerCta, bool FromF16, bool SoaQkv, bool NonTemporal>
__global__ __launch_bounds__(128)
void qsa_qkv_and_idx_decode_f16_bf16_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_k,
    const uint8_t* __restrict__ w_v,
    const uint16_t* __restrict__ w_idx_q,
    const uint16_t* __restrict__ w_idx_k,
    const float* __restrict__ x_f32,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    float* __restrict__ idx_q_out,
    float* __restrict__ idx_k_out,
    int rows_q, int rows_k, int rows_v,
    int cta_q, int cta_qk, int n_idx_ctas,
    int idx_q_rows, int idx_k_rows,
    int cols) {
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (bx >= n_idx_ctas) {
        constexpr int kRowsPerCta = 4 * QkvRowsPerWave;
        const int qkv_bx = bx - n_idx_ctas;
        const uint8_t* w_cur;
        float* y_cur;
        int rows_cur;
        int local_bx;
        if (qkv_bx < cta_q) {
            w_cur = w_q; y_cur = y_q; rows_cur = rows_q; local_bx = qkv_bx;
        } else if (qkv_bx < cta_qk) {
            w_cur = w_k; y_cur = y_k; rows_cur = rows_k; local_bx = qkv_bx - cta_q;
        } else {
            w_cur = w_v; y_cur = y_v; rows_cur = rows_v; local_bx = qkv_bx - cta_qk;
        }

        const int base_row = local_bx * kRowsPerCta + wave * QkvRowsPerWave;
        const int num_blk32 = cols >> 5;
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(g4::quant::BlockQ8_0);
        const int sub2 = lane & 1;
        const int blk_off_lane = lane >> 1;

        float acc[QkvRowsPerWave];
        #pragma unroll
        for (int r = 0; r < QkvRowsPerWave; ++r) acc[r] = 0.0f;

        for (int bi = blk_off_lane; bi < num_blk32; bi += 16) {
            const size_t x_off = static_cast<size_t>(bi) * 32u + static_cast<size_t>(sub2) * 16u;
            uint4 x0, x1;
            if constexpr (FromF16) {
                x0 = g4::quant::fdot2::half_load_u4(x_f16 + x_off + 0);
                x1 = g4::quant::fdot2::half_load_u4(x_f16 + x_off + 8);
            } else {
                cast_f32x16_to_f16_u4x2(x_f32 + x_off, x0, x1);
            }

            #pragma unroll
            for (int r = 0; r < QkvRowsPerWave; ++r) {
                const int row = base_row + r;
                if (row < rows_cur) {
                    const uint8_t* rp = w_cur + static_cast<size_t>(row) * row_stride;
                    uint4 wv;
                    float wd;
                    if constexpr (SoaQkv) {
                        wv = g4::quant::fdot2::ld_a16_u4<NonTemporal>(
                            reinterpret_cast<const uint4*>(rp) + static_cast<size_t>(bi) * 2u + static_cast<size_t>(sub2));
                        wd = g4::quant::fdot2::fp16_bits_to_f32(
                            g4::quant::fdot2::ld_a2_u16<NonTemporal>(
                                reinterpret_cast<const uint16_t*>(rp + cols) + bi));
                    } else {
                        const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(g4::quant::BlockQ8_0);
                        wd = g4::quant::fdot2::fp16_bits_to_f32(g4::quant::fdot2::ld_a2_u16<false>(bp));
                        wv = g4::quant::fdot2::ld_u4<false>(bp + 2 + sub2 * 16);
                    }
                    g4::quant::fdot2::f16x2 wf[8];
                    g4::quant::fdot2::unpack_i8x16_f16x2(wv, wf);
                    const float dot16 = g4::quant::fdot2::dot16_f16x2(wf, x0, x1, 0.0f);
                    acc[r] = fmaf(wd, dot16, acc[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < QkvRowsPerWave; ++r) {
            acc[r] = wave_sum(acc[r]);
            const int row = base_row + r;
            if (lane == 0 && row < rows_cur) {
                y_cur[row] = acc[r];
            }
        }
        return;
    }

    // Cooperative 4-wave BF16 Indexer Q + K branch (4 rows/CTA, exact x_f32).
    const int row0      = bx * IdxRowsPerCta;
    const int total_idx = idx_q_rows + idx_k_rows;
    const int n8        = cols >> 3;
    const float4* __restrict__ x_row = reinterpret_cast<const float4*>(x_f32);

    const uint4* w_ptr[IdxRowsPerCta];
    #pragma unroll
    for (int r = 0; r < IdxRowsPerCta; ++r) {
        const int gr = row0 + r;
        if (gr < total_idx) {
            const bool is_q = (gr < idx_q_rows);
            const int lr = is_q ? gr : (gr - idx_q_rows);
            w_ptr[r] = reinterpret_cast<const uint4*>(
                (is_q ? w_idx_q : w_idx_k) + static_cast<size_t>(lr) * static_cast<size_t>(cols));
        } else {
            w_ptr[r] = nullptr;
        }
    }

    float acc[IdxRowsPerCta];
    #pragma unroll
    for (int r = 0; r < IdxRowsPerCta; ++r) acc[r] = 0.0f;

    for (int i = tid; i < n8; i += 128) {
        const float4 x0 = x_row[i * 2 + 0];
        const float4 x1 = x_row[i * 2 + 1];
        uint4 wv[IdxRowsPerCta];
        #pragma unroll
        for (int r = 0; r < IdxRowsPerCta; ++r) {
            wv[r] = w_ptr[r] ? g4::quant::fdot2::ld_a16_u4<NonTemporal>(w_ptr[r] + i) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int r = 0; r < IdxRowsPerCta; ++r) {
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

    __shared__ float s_red[4][IdxRowsPerCta];
    #pragma unroll
    for (int r = 0; r < IdxRowsPerCta; ++r) {
        acc[r] = wave_sum(acc[r]);
        if (lane == 0) s_red[wave][r] = acc[r];
    }
    __syncthreads();

    if (tid < IdxRowsPerCta) {
        const int gr = row0 + tid;
        if (gr < total_idx) {
            const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
            if (gr < idx_q_rows) {
                idx_q_out[gr] = tot;
            } else {
                idx_k_out[gr - idx_q_rows] = tot;
            }
        }
    }
}

// ============================================================================
// KV Row Store (lane l holds elements l + 32*b for b = 0..7) &
// Vectorized Contiguous Load (lane l holds elements 8*l .. 8*l+7)
// ============================================================================

template <KvFormat Fmt>
__device__ __forceinline__ float quant_roundtrip_wave32_d256(float val, int /*lane*/) {
    if constexpr (Fmt == KvFormat::f32) {
        return val;
    } else if constexpr (Fmt == KvFormat::f16) {
        return __half2float(__float2half_rn(val));
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float amax = wave_max(fabsf(val));
        const __half hs = __float2half_rn(amax > 0.f ? amax * (1.f / 127.f) : 0.f);
        const float rs = __half2float(hs);
        const float inv = rs > 0.f ? (1.f / rs) : 0.f;
        int q = __float2int_rn(val * inv);
        q = max(-127, min(127, q));
        return float(q) * rs;
    } else { // KvFormat::q4_0
        const float amax = wave_max(fabsf(val));
        const __half hs = __float2half_rn(amax > 0.f ? amax * (1.f / 7.f) : 0.f);
        const float rs = __half2float(hs);
        const float inv = rs > 0.f ? (1.f / rs) : 0.f;
        int q = __float2int_rn(val * inv);
        q = max(-7, min(7, q));
        return float(q) * rs;
    }
}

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

template <KvFormat KFmt, KvFormat VFmt, bool Use3DRope = false>
__device__ __forceinline__ void qkv_prep_head_wave(
    int kind,
    uint32_t tok,
    uint32_t kv_pos,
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
    float log2_theta_scale,
    uint32_t rope_t,
    uint32_t rope_h = 0u,
    uint32_t rope_w = 0u) {
    const int lane = int(threadIdx.x & 31u);
    if constexpr (!Use3DRope) {
        (void)rope_h;
        (void)rope_w;
    }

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
        if constexpr (Use3DRope) {
            apply_imrope64_pair_3d(qv[0], qv[1], rope_t, rope_h, rope_w, lane, log2_theta_scale);
        } else {
            apply_imrope64_pair(qv[0], qv[1], rope_t, lane, log2_theta_scale);
        }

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
        if constexpr (Use3DRope) {
            apply_imrope64_pair_3d(kv[0], kv[1], rope_t, rope_h, rope_w, lane, log2_theta_scale);
        } else {
            apply_imrope64_pair(kv[0], kv[1], rope_t, lane, log2_theta_scale);
        }

        const uint32_t slot = map_kv_slot(kv_pt, kv_pos);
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
        if constexpr (Use3DRope) {
            apply_imrope64_pair_3d(qv[0], qv[1], rope_t, rope_h, rope_w, lane, log2_theta_scale);
        } else {
            apply_imrope64_pair(qv[0], qv[1], rope_t, lane, log2_theta_scale);
        }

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
    uint32_t pos_t,
    uint32_t pos_h,
    uint32_t pos_w,
    uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt,
    float log2_theta_scale) {
    const int lane = int(threadIdx.x & 31u);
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
    apply_imrope64_pair_3d(mean_v[0], mean_v[1], pos_t, pos_h, pos_w, lane, log2_theta_scale);

    const uint32_t blk_slot = map_idx_block_slot(idx_pt, blk);
    __half* __restrict__ dst =
        reinterpret_cast<__half*>(k_pooled) + size_t(blk_slot) * kQsaIdxHeadDim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        dst[(b << 5) + lane] = __float2half_rn(mean_v[b]);
    }
}

__device__ __forceinline__ void pool_and_store_idx_block_wave(
    float mean_v[4],
    const float* __restrict__ idx_k_norm_w,
    uint32_t blk,
    uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt,
    float log2_theta_scale) {
    const int lane = int(threadIdx.x & 31u);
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

template <bool HasCustomRope = false>
__device__ __forceinline__ void qsa_idx_k_update_decode_wave(
    uint32_t kv_pos,
    int lane,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_k_norm_w,
    uint16_t* __restrict__ k_pooled,
    float* __restrict__ tail_k_raw,
    uint16_t* __restrict__ k_raw_optional,
    const int32_t* __restrict__ idx_pt,
    float log2_theta_scale,
    const uint32_t* __restrict__ d_rope_pos_ptr = nullptr,
    const uint32_t* __restrict__ d_pool_pos0_thw_ptr = nullptr) {
    if (!idx_k_raw || !k_pooled || !tail_k_raw) return;

    float k3[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        k3[b] = idx_k_raw[(b << 5) + lane];
    }

    if (k_raw_optional) {
        const uint32_t slot = map_kv_slot(idx_pt, kv_pos);
        __half* __restrict__ raw_dst =
            reinterpret_cast<__half*>(k_raw_optional) + size_t(slot) * kQsaIdxHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            raw_dst[(b << 5) + lane] = __float2half_rn(k3[b]);
        }
    }

    const uint32_t rem = kv_pos & 3u;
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
    if constexpr (HasCustomRope) {
        uint32_t pt, ph, pw;
        resolve_decode_pool_pos0_thw(kv_pos, d_rope_pos_ptr, d_pool_pos0_thw_ptr, pt, ph, pw);
        pool_and_store_idx_block_wave(
            mean_v, idx_k_norm_w, kv_pos >> 2, pt, ph, pw, k_pooled, idx_pt, log2_theta_scale);
    } else {
        (void)d_rope_pos_ptr;
        (void)d_pool_pos0_thw_ptr;
        pool_and_store_idx_block_wave(
            mean_v, idx_k_norm_w, kv_pos >> 2, k_pooled, idx_pt, log2_theta_scale);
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
    float log2_theta_scale,
    const uint32_t* __restrict__ d_rope_positions_opt,
    const uint32_t* __restrict__ d_pool_pos0_thw_opt) {
    const uint32_t kv_pos   = device_pos[0];
    const uint32_t rope_pos = d_rope_positions_opt ? d_rope_positions_opt[0] : kv_pos;
    const int kind = blockIdx.x;
    const int lane = threadIdx.x;

    if (kind < kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads) {
        qkv_prep_head_wave<KFmt, VFmt>(
            kind, 0u, kv_pos,
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_out, gate_out, cache_k, cache_v, kv_pt,
            idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale, rope_pos);
        return;
    }

    qsa_idx_k_update_decode_wave<true>(
        kv_pos, lane, idx_k_raw, idx_k_norm_w,
        k_pooled, tail_k_raw, k_raw_optional, idx_pt, log2_theta_scale,
        d_rope_positions_opt, d_pool_pos0_thw_opt);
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
    float log2_theta_scale,
    const uint32_t* __restrict__ d_pos_thw_opt) {
    const int kind = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t kv_pos = start_pos + tok;
    uint32_t rope_t = kv_pos, rope_h = kv_pos, rope_w = kv_pos;
    if (d_pos_thw_opt) {
        const size_t base = size_t(tok) * 3u;
        rope_t = d_pos_thw_opt[base + 0u];
        rope_h = d_pos_thw_opt[base + 1u];
        rope_w = d_pos_thw_opt[base + 2u];
    }
    qkv_prep_head_wave<KFmt, VFmt, true>(
        kind, tok, kv_pos,
        q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, cache_k, cache_v, kv_pt,
        idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale,
        rope_t, rope_h, rope_w);
}

// Clear BMS sealed flags for all physical pages mapped in a session's page table row.
__global__ __launch_bounds__(256)
void qsa_bms_clear_session_sealed_kernel(
    uint8_t* __restrict__ bms_sealed,
    const int32_t* __restrict__ page_table_row,
    uint32_t num_logical_pages) {
    const uint32_t lp = blockIdx.x * 256u + threadIdx.x;
    if (lp >= num_logical_pages) return;
    const int32_t phys = page_table_row[lp];
    if (phys >= 0) {
        const size_t base = size_t(phys) * size_t(kQsaNumKvHeads);
        bms_sealed[base + 0u] = 0u;
        bms_sealed[base + 1u] = 0u;
    }
}

// Store ordinary per-row KV for the current page's queries. BMS also retains
// the transformed FP32 inputs so sealing never reads quantized rows.
template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard, bool HasBms, bool Use3DRope = false>
__device__ __forceinline__ void qkv_prep_head_wave_transform(
    int kind,
    uint32_t tok,
    uint32_t kv_pos,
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
    float* __restrict__ bms_stage,
    uint8_t* __restrict__ bms_sealed,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_q_norm_w,
    float* __restrict__ idx_q_out,
    float log2_theta_scale,
    uint32_t rope_t,
    uint32_t rope_h = 0u,
    uint32_t rope_w = 0u) {
    const int lane = int(threadIdx.x & 31u);
    if constexpr (!Use3DRope) {
        (void)rope_h;
        (void)rope_w;
    }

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
        if constexpr (Use3DRope) {
            apply_imrope64_pair_3d(qv[0], qv[1], rope_t, rope_h, rope_w, lane, log2_theta_scale);
        } else {
            apply_imrope64_pair(qv[0], qv[1], rope_t, lane, log2_theta_scale);
        }
        if constexpr (ApplyHadamard) {
            fwht_256_wave32_strided(qv, lane);
        }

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
        if constexpr (Use3DRope) {
            apply_imrope64_pair_3d(kv[0], kv[1], rope_t, rope_h, rope_w, lane, log2_theta_scale);
        } else {
            apply_imrope64_pair(kv[0], kv[1], rope_t, lane, log2_theta_scale);
        }
        if constexpr (ApplyHadamard) {
            fwht_256_wave32_strided(kv, lane);
        }

        const uint32_t logical_page = kv_pos >> kKvPageShift;
        const uint32_t in_page      = kv_pos & kKvPageMask;
        const uint32_t phys_page    = kv_pt ? uint32_t(kv_pt[logical_page]) : logical_page;
        const uint32_t slot         = (phys_page << kKvPageShift) | in_page;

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
        if constexpr (ApplyHadamard) {
            fwht_256_wave32_strided(vv, lane);
        }
        store_head_row_wave32_d256<VFmt>(vv, v_dst, lane);

        if constexpr (HasBms) {
            const size_t stage_row = (size_t(in_page) * kQsaNumKvHeads + size_t(kh)) * kQsaHeadDim;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                bms_stage[stage_row + (b << 5) + lane] = kv[b];
                bms_stage[kBmsTensorFloats + stage_row + (b << 5) + lane] = vv[b];
            }
            if (in_page == 0u && lane == 0) {
                const size_t meta_idx = size_t(phys_page) * kQsaNumKvHeads + size_t(kh);
                bms_sealed[meta_idx] = 0u;
            }
        }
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
        if constexpr (Use3DRope) {
            apply_imrope64_pair_3d(qv[0], qv[1], rope_t, rope_h, rope_w, lane, log2_theta_scale);
        } else {
            apply_imrope64_pair(qv[0], qv[1], rope_t, lane, log2_theta_scale);
        }

        float* __restrict__ dst = idx_q_out + off;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            dst[(b << 5) + lane] = qv[b];
        }
    }
}

template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard, bool HasBms>
__global__ __launch_bounds__(32)
void qsa_qkv_prep_prefill_transform_kernel(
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
    float* __restrict__ bms_stage,
    uint8_t* __restrict__ bms_sealed,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_q_norm_w,
    float* __restrict__ idx_q_out,
    uint32_t start_pos,
    float log2_theta_scale,
    const uint32_t* __restrict__ d_pos_thw_opt) {
    const int kind = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t kv_pos = start_pos + tok;
    uint32_t rope_t = kv_pos, rope_h = kv_pos, rope_w = kv_pos;
    if (d_pos_thw_opt) {
        const size_t base = size_t(tok) * 3u;
        rope_t = d_pos_thw_opt[base + 0u];
        rope_h = d_pos_thw_opt[base + 1u];
        rope_w = d_pos_thw_opt[base + 2u];
    }
    qkv_prep_head_wave_transform<KFmt, VFmt, ApplyHadamard, HasBms, true>(
        kind, tok, kv_pos,
        q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, cache_k, cache_v, kv_pt,
        bms_stage, bms_sealed,
        idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale,
        rope_t, rope_h, rope_w);
}

// Both prefill and decode call this before overwriting the stage at a page
// boundary. Every query in the previous page has already consumed ordinary KV.
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(256)
void qsa_bms_seal_previous_page_kernel(
    const float* __restrict__ bms_stage,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    uint16_t* __restrict__ bms_mu_k,
    uint16_t* __restrict__ bms_mu_v,
    uint8_t* __restrict__ bms_sealed,
    uint32_t start_pos,
    const uint32_t* __restrict__ device_pos) {
    const uint32_t pos = device_pos ? device_pos[0] : start_pos;
    if (pos == 0u || (pos & kKvPageMask) != 0u) return;

    const uint32_t lp = (pos >> kKvPageShift) - 1u;
    const uint32_t phys_page = kv_pt ? uint32_t(kv_pt[lp]) : lp;
    const size_t kh = blockIdx.y;
    const size_t meta_idx = size_t(phys_page) * kQsaNumKvHeads + kh;
    const bool value = blockIdx.x != 0u;

    constexpr size_t stage_token_stride = kQsaNumKvHeads * kQsaHeadDim;
    const float* stage = bms_stage + kh * kQsaHeadDim + (value ? kBmsTensorFloats : 0u);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    // Keep the original FP32 reduction tree and FP16 rounding of page means.
    __shared__ float sums[8][kQsaHeadDim];
    for (int b = 0; b < 8; ++b) {
        const int d = (b << 5) + lane;
        float sum = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const size_t row = size_t(wave * 8 + r);
            sum += stage[row * stage_token_stride + d];
        }
        sums[wave][d] = sum;
    }
    __syncthreads();

    const float total = ((sums[0][tid] + sums[1][tid]) + (sums[2][tid] + sums[3][tid])) +
                        ((sums[4][tid] + sums[5][tid]) + (sums[6][tid] + sums[7][tid]));
    const __half mean = __float2half_rn(total * (1.0f / float(kKvPageTokens)));
    uint16_t* mu = value ? bms_mu_v : bms_mu_k;
    reinterpret_cast<__half*>(mu + meta_idx * kQsaHeadDim)[tid] = mean;
    sums[0][tid] = __half2float(mean);
    __syncthreads();

    float mean_f32[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        mean_f32[b] = sums[0][(b << 5) + lane];
    }

    for (int r = 0; r < 8; ++r) {
        const size_t row = size_t(wave * 8 + r);
        float residual[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            residual[b] = stage[row * stage_token_stride + (b << 5) + lane] - mean_f32[b];
        }
        const size_t cache_row = ((size_t(phys_page) << kKvPageShift) + row) * kQsaNumKvHeads + kh;
        if (value) {
            constexpr size_t row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
            store_head_row_wave32_d256<VFmt>(residual, cache_v + cache_row * row_bytes, lane);
        } else {
            constexpr size_t row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
            store_head_row_wave32_d256<KFmt>(residual, cache_k + cache_row * row_bytes, lane);
        }
    }

    // Readers execute after this kernel completes for both K and V.
    if (!value && tid == 0) bms_sealed[meta_idx] = 1u;
}

template <KvFormat KFmt, KvFormat VFmt>
void launch_bms_seal_previous_page(
    const QsaKvCacheView& kv,
    const int32_t* kv_pt,
    uint32_t start_pos,
    const uint32_t* device_pos,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        (qsa_bms_seal_previous_page_kernel<KFmt, VFmt>),
        dim3(2u, uint32_t(kQsaNumKvHeads)), dim3(256), 0, stream,
        kv.bms_stage, static_cast<unsigned char*>(kv.cache_k), static_cast<unsigned char*>(kv.cache_v),
        kv_pt, kv.bms_mu_k, kv.bms_mu_v, kv.bms_sealed, start_pos, device_pos);
    hip_check(hipGetLastError());
}

template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard, bool HasBms>
__global__ __launch_bounds__(32)
void qsa_qkv_prep_decode_transform_kernel(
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
    float* __restrict__ bms_stage,
    uint8_t* __restrict__ bms_sealed,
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
    float log2_theta_scale,
    const uint32_t* __restrict__ d_rope_positions_opt,
    const uint32_t* __restrict__ d_pool_pos0_thw_opt) {
    const uint32_t kv_pos   = device_pos[0];
    const uint32_t rope_pos = d_rope_positions_opt ? d_rope_positions_opt[0] : kv_pos;
    const int kind = blockIdx.x;
    const int lane = threadIdx.x;

    if (kind < kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads) {
        qkv_prep_head_wave_transform<KFmt, VFmt, ApplyHadamard, HasBms>(
            kind, 0u, kv_pos,
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_out, gate_out, cache_k, cache_v, kv_pt,
            bms_stage, bms_sealed,
            idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale, rope_pos);
        return;
    }

    qsa_idx_k_update_decode_wave<true>(
        kv_pos, lane, idx_k_raw, idx_k_norm_w,
        k_pooled, tail_k_raw, k_raw_optional, idx_pt, log2_theta_scale,
        d_rope_positions_opt, d_pool_pos0_thw_opt);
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
    float log2_theta_scale,
    const uint32_t* __restrict__ d_pos_thw_opt,
    const uint32_t* __restrict__ d_pool_pos_thw_opt) {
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
    if (d_pool_pos_thw_opt || d_pos_thw_opt) {
        uint32_t pt = p0, ph = p0, pw = p0;
        if (d_pool_pos_thw_opt) {
            const size_t base = size_t(bid) * 3u;
            pt = d_pool_pos_thw_opt[base + 0u];
            ph = d_pool_pos_thw_opt[base + 1u];
            pw = d_pool_pos_thw_opt[base + 2u];
        } else if (p0 >= start_pos) {
            const size_t base = size_t(p0 - start_pos) * 3u;
            pt = d_pos_thw_opt[base + 0u];
            ph = d_pos_thw_opt[base + 1u];
            pw = d_pos_thw_opt[base + 2u];
        }
        pool_and_store_idx_block_wave(mean_v, idx_k_norm_w, blk, pt, ph, pw, k_pooled, idx_pt, log2_theta_scale);
    } else {
        pool_and_store_idx_block_wave(mean_v, idx_k_norm_w, blk, k_pooled, idx_pt, log2_theta_scale);
    }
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

// Dual-Half WMMA Prefill Lightning Indexer Scorer (gfx11 + gfx12):
// Stages 8 query tokens (32 rows x 128 dims) as dual-half FP16 [qhi, qlo] in 17.0 KiB LDS
// (3 CTAs/CU = 24 waves/CU) and multiplies against 64 FP16 k_pooled blocks/iter via Tensor Cores
// with zero-LDS ReLU 4-head reduction and coalesced 64-byte score writes.
__global__ __launch_bounds__(256)
void qsa_indexer_score_prefill_wmma_kernel(
    const float* __restrict__ idx_q,
    const uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt,
    uint32_t start_pos,
    uint32_t tokens,
    float* __restrict__ scores_out,
    uint32_t scores_stride,
    int score_all_tokens) {
#if G4_DEVICE_WMMA_ANY
    using Wmma = ActiveWmma;
    using Frag = typename Wmma::Frag;

    constexpr int kQTile = 8;    // 8 tokens x 4 heads = 32 rows
    constexpr int kKS    = 136;  // 128 + 8 halves = 272 B (16B aligned, bank-conflict-free)
    constexpr float kScale    = 2048.0f;
    constexpr float kInvScale = 1.0f / 2048.0f;

    const uint32_t tok0 = blockIdx.y * uint32_t(kQTile);
    if (tok0 >= tokens) return;
    const uint32_t q_count = min(uint32_t(kQTile), tokens - tok0);
    const uint32_t max_vis = (start_pos + tok0 + q_count) >> 2;
    if (!score_all_tokens && max_vis <= uint32_t(kQsaTopKBlocks)) {
        return;
    }

    __shared__ alignas(16) _Float16 s_qhi[32 * kKS]; // 8,704 B
    __shared__ alignas(16) _Float16 s_qlo[32 * kKS]; // 8,704 B

    const int tid = int(threadIdx.x);
    {
        const int r  = tid >> 3;       // 0..31 (token = r >> 2, head = r & 3)
        const int d0 = (tid & 7) * 16; // 0, 16, ..., 112
        const uint32_t qt_load = uint32_t(r >> 2);
        _Float16* __restrict__ dst_hi = s_qhi + r * kKS + d0;
        _Float16* __restrict__ dst_lo = s_qlo + r * kKS + d0;
        if (qt_load < q_count) {
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(
                idx_q + (size_t(tok0) * kQsaIdxNumHeads + size_t(r)) * kQsaIdxHeadDim + size_t(d0));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 v = src4[c];
                const float f[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const _Float16 h = _Float16(f[j]);
                    dst_hi[c * 4 + j] = h;
                    dst_lo[c * 4 + j] = _Float16((f[j] - float(h)) * kScale);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                dst_hi[j] = _Float16(0);
                dst_lo[j] = _Float16(0);
            }
        }
    }
    __syncthreads();

    const int lane  = tid & 31;
    const int wave  = tid >> 5;   // 0..7
    const int q_grp = wave >> 2;  // 0..1
    const int w4    = wave & 3;   // 0..3
    const int col16 = Wmma::c_col(lane);
    const int k_off = Wmma::k_offset(lane);
    const int q_row = q_grp * 16 + col16;
    const _Float16* __restrict__ k_base = reinterpret_cast<const _Float16*>(k_pooled);

    for (uint32_t b0 = blockIdx.x * 64u; b0 < max_vis; b0 += gridDim.x * 64u) {
        const uint32_t b  = b0 + uint32_t(w4 * 16 + col16);
        const bool b_ok   = (b < max_vis);
        const _Float16* __restrict__ k_row = b_ok
            ? (k_base + size_t(map_idx_block_slot(idx_pt, b)) * kQsaIdxHeadDim)
            : nullptr;

        WmmaFloat8 hi{}, lo{};
        #pragma unroll
        for (int kk = 0; kk < kQsaIdxHeadDim; kk += 16) {
            const Frag ah = Wmma::load_frag(s_qhi + q_row * kKS + kk + k_off);
            const Frag al = Wmma::load_frag(s_qlo + q_row * kKS + kk + k_off);
            const Frag kb = b_ok ? Wmma::load_frag(k_row + kk + k_off) : Wmma::zero_frag();
            hi = Wmma::mma(ah, kb, hi);
            lo = Wmma::mma(al, kb, lo);
        }

#if G4_DEVICE_WMMA_GFX11
        #pragma unroll
        for (int qt_loc = 0; qt_loc < 4; ++qt_loc) {
            const uint32_t qt = uint32_t(q_grp * 4 + qt_loc);
            const float d_a = hi[2 * qt_loc + 0] + lo[2 * qt_loc + 0] * kInvScale;
            const float d_b = hi[2 * qt_loc + 1] + lo[2 * qt_loc + 1] * kInvScale;
            const float part = fmaf(fmaxf(d_a, 0.0f), kQsaInvSqrtIdxDim,
                                    fmaxf(d_b, 0.0f) * kQsaInvSqrtIdxDim);
            const float tot = part + __shfl_xor(part, 16, 32);
            if (lane < 16 && qt < q_count && b_ok) {
                const uint32_t n_vis_t = (start_pos + tok0 + qt + 1u) >> 2;
                if ((score_all_tokens || n_vis_t > uint32_t(kQsaTopKBlocks)) && b < n_vis_t) {
                    scores_out[size_t(tok0 + qt) * size_t(scores_stride) + b] = tot;
                }
            }
        }
#elif G4_DEVICE_WMMA_GFX12
        const int half_w = lane >> 4;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t qt = uint32_t(q_grp * 4 + half_w * 2 + sub);
            if (qt < q_count && b_ok) {
                const uint32_t n_vis_t = (start_pos + tok0 + qt + 1u) >> 2;
                if ((score_all_tokens || n_vis_t > uint32_t(kQsaTopKBlocks)) && b < n_vis_t) {
                    const int g0 = sub * 4;
                    float sc = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float dh = hi[g0 + h] + lo[g0 + h] * kInvScale;
                        sc = fmaf(fmaxf(dh, 0.0f), kQsaInvSqrtIdxDim, sc);
                    }
                    scores_out[size_t(tok0 + qt) * size_t(scores_stride) + b] = sc;
                }
            }
        }
#endif
    }
#else
    (void)idx_q; (void)k_pooled; (void)idx_pt; (void)start_pos;
    (void)tokens; (void)scores_out; (void)scores_stride; (void)score_all_tokens;
#endif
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
    } else if constexpr (KFmt == KvFormat::q8_0) {
        // 4x-MLP back-to-back Q8_0 loads (12 VGPRs total, 1 scale mul per token!).
        const int sb = lane >> 2;
        const uint2 ku0 = reinterpret_cast<const uint2*>(pk0 + 0 * k_tok_bytes)[lane];
        const uint2 ku1 = reinterpret_cast<const uint2*>(pk0 + 1 * k_tok_bytes)[lane];
        const uint2 ku2 = reinterpret_cast<const uint2*>(pk0 + 2 * k_tok_bytes)[lane];
        const uint2 ku3 = reinterpret_cast<const uint2*>(pk0 + 3 * k_tok_bytes)[lane];
        const float ks0 = __half2float(reinterpret_cast<const __half*>(pk0 + 0 * k_tok_bytes + kQsaHeadDim)[sb]);
        const float ks1 = __half2float(reinterpret_cast<const __half*>(pk0 + 1 * k_tok_bytes + kQsaHeadDim)[sb]);
        const float ks2 = __half2float(reinterpret_cast<const __half*>(pk0 + 2 * k_tok_bytes + kQsaHeadDim)[sb]);
        const float ks3 = __half2float(reinterpret_cast<const __half*>(pk0 + 3 * k_tok_bytes + kQsaHeadDim)[sb]);
        auto dot_q8 = [&](uint2 u, float s) {
            const int8_t* kq = reinterpret_cast<const int8_t*>(&u);
            float acc_d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_d = fmaf(q[i], float(kq[i]), acc_d);
            return wave_sum(acc_d * s);
        };
        d0 = dot_q8(ku0, ks0);
        d1 = dot_q8(ku1, ks1);
        d2 = dot_q8(ku2, ks2);
        d3 = dot_q8(ku3, ks3);
    } else if constexpr (KFmt == KvFormat::q4_0) {
        // 4x-MLP back-to-back Q4_0 loads (8 VGPRs total, 1 scale mul per token!).
        const int sb = lane >> 2;
        const uint32_t ku0 = reinterpret_cast<const uint32_t*>(pk0 + 0 * k_tok_bytes)[lane];
        const uint32_t ku1 = reinterpret_cast<const uint32_t*>(pk0 + 1 * k_tok_bytes)[lane];
        const uint32_t ku2 = reinterpret_cast<const uint32_t*>(pk0 + 2 * k_tok_bytes)[lane];
        const uint32_t ku3 = reinterpret_cast<const uint32_t*>(pk0 + 3 * k_tok_bytes)[lane];
        const float ks0 = __half2float(reinterpret_cast<const __half*>(pk0 + 0 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]);
        const float ks1 = __half2float(reinterpret_cast<const __half*>(pk0 + 1 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]);
        const float ks2 = __half2float(reinterpret_cast<const __half*>(pk0 + 2 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]);
        const float ks3 = __half2float(reinterpret_cast<const __half*>(pk0 + 3 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]);
        auto dot_q4 = [&](uint32_t u, float s) {
            float acc_d = 0.0f;
            acc_d = fmaf(q[0], float(int((u >>  0) & 0xFu) - 8), acc_d);
            acc_d = fmaf(q[1], float(int((u >>  4) & 0xFu) - 8), acc_d);
            acc_d = fmaf(q[2], float(int((u >>  8) & 0xFu) - 8), acc_d);
            acc_d = fmaf(q[3], float(int((u >> 12) & 0xFu) - 8), acc_d);
            acc_d = fmaf(q[4], float(int((u >> 16) & 0xFu) - 8), acc_d);
            acc_d = fmaf(q[5], float(int((u >> 20) & 0xFu) - 8), acc_d);
            acc_d = fmaf(q[6], float(int((u >> 24) & 0xFu) - 8), acc_d);
            acc_d = fmaf(q[7], float(int((u >> 28) & 0xFu) - 8), acc_d);
            return wave_sum(acc_d * s);
        };
        d0 = dot_q4(ku0, ks0);
        d1 = dot_q4(ku1, ks1);
        d2 = dot_q4(ku2, ks2);
        d3 = dot_q4(ku3, ks3);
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
    } else if constexpr (VFmt == KvFormat::q8_0) {
        const int sb = lane >> 2;
        const uint2 vu0 = reinterpret_cast<const uint2*>(pv0 + 0 * v_tok_bytes)[lane];
        const uint2 vu1 = reinterpret_cast<const uint2*>(pv0 + 1 * v_tok_bytes)[lane];
        const uint2 vu2 = reinterpret_cast<const uint2*>(pv0 + 2 * v_tok_bytes)[lane];
        const uint2 vu3 = reinterpret_cast<const uint2*>(pv0 + 3 * v_tok_bytes)[lane];
        const float vs0 = p0 * __half2float(reinterpret_cast<const __half*>(pv0 + 0 * v_tok_bytes + kQsaHeadDim)[sb]);
        const float vs1 = p1 * __half2float(reinterpret_cast<const __half*>(pv0 + 1 * v_tok_bytes + kQsaHeadDim)[sb]);
        const float vs2 = p2 * __half2float(reinterpret_cast<const __half*>(pv0 + 2 * v_tok_bytes + kQsaHeadDim)[sb]);
        const float vs3 = p3 * __half2float(reinterpret_cast<const __half*>(pv0 + 3 * v_tok_bytes + kQsaHeadDim)[sb]);
        auto fma_q8 = [&](uint2 u, float ps) {
            const int8_t* vq = reinterpret_cast<const int8_t*>(&u);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(ps, float(vq[i]), acc[i]);
        };
        fma_q8(vu0, vs0);
        fma_q8(vu1, vs1);
        fma_q8(vu2, vs2);
        fma_q8(vu3, vs3);
    } else if constexpr (VFmt == KvFormat::q4_0) {
        const int sb = lane >> 2;
        const uint32_t vu0 = reinterpret_cast<const uint32_t*>(pv0 + 0 * v_tok_bytes)[lane];
        const uint32_t vu1 = reinterpret_cast<const uint32_t*>(pv0 + 1 * v_tok_bytes)[lane];
        const uint32_t vu2 = reinterpret_cast<const uint32_t*>(pv0 + 2 * v_tok_bytes)[lane];
        const uint32_t vu3 = reinterpret_cast<const uint32_t*>(pv0 + 3 * v_tok_bytes)[lane];
        const float vs0 = p0 * __half2float(reinterpret_cast<const __half*>(pv0 + 0 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]);
        const float vs1 = p1 * __half2float(reinterpret_cast<const __half*>(pv0 + 1 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]);
        const float vs2 = p2 * __half2float(reinterpret_cast<const __half*>(pv0 + 2 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]);
        const float vs3 = p3 * __half2float(reinterpret_cast<const __half*>(pv0 + 3 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]);
        auto fma_q4 = [&](uint32_t u, float ps) {
            acc[0] = fmaf(ps, float(int((u >>  0) & 0xFu) - 8), acc[0]);
            acc[1] = fmaf(ps, float(int((u >>  4) & 0xFu) - 8), acc[1]);
            acc[2] = fmaf(ps, float(int((u >>  8) & 0xFu) - 8), acc[2]);
            acc[3] = fmaf(ps, float(int((u >> 12) & 0xFu) - 8), acc[3]);
            acc[4] = fmaf(ps, float(int((u >> 16) & 0xFu) - 8), acc[4]);
            acc[5] = fmaf(ps, float(int((u >> 20) & 0xFu) - 8), acc[5]);
            acc[6] = fmaf(ps, float(int((u >> 24) & 0xFu) - 8), acc[6]);
            acc[7] = fmaf(ps, float(int((u >> 28) & 0xFu) - 8), acc[7]);
        };
        fma_q4(vu0, vs0);
        fma_q4(vu1, vs1);
        fma_q4(vu2, vs2);
        fma_q4(vu3, vs3);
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
    const float acc[8],
    __half* __restrict__ out_f16_opt = nullptr) {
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
    if (out_f16_opt) {
        emit_head256_f16_contig8(o, lane, out_f16_opt + size_t(qh) * kQsaHeadDim);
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
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    __half* __restrict__ out_f16_opt) {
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
    if (out_f16_opt) {
        out_f16_opt[size_t(qh) * kQsaHeadDim + tid] = __float2half_rn(val);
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

template <bool GateInterleaved = false>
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
    uint32_t splits_eff,
    __half* __restrict__ out_f16_opt = nullptr) {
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
        if constexpr (GateInterleaved) {
            val *= sigmoid_f32(gate[size_t(qh) * (2 * kQsaHeadDim) + kQsaHeadDim + tid]);
        } else {
            val *= sigmoid_f32(gate[size_t(qh) * kQsaHeadDim + tid]);
        }
    }
    out[size_t(qh) * kQsaHeadDim + tid] = val;

    if (out_q8_opt) {
        emit_block_q8_1_wave32(val, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32) + size_t(wave));
    }
    if (out_f16_opt) {
        out_f16_opt[size_t(qh) * kQsaHeadDim + tid] = __float2half_rn(val);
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
    } else if constexpr (KFmt == KvFormat::q8_0) {
        const int sb = lane >> 2;
        const uint2 ku[4] = {
            reinterpret_cast<const uint2*>(pk0 + 0 * k_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pk0 + 1 * k_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pk0 + 2 * k_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pk0 + 3 * k_tok_bytes)[lane]
        };
        const float ks[4] = {
            __half2float(reinterpret_cast<const __half*>(pk0 + 0 * k_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 1 * k_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 2 * k_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 3 * k_tok_bytes + kQsaHeadDim)[sb])
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int8_t* kq = reinterpret_cast<const int8_t*>(&ku[r]);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(kq[i]);
                s0 = fmaf(q0[i], v, s0);
                s1 = fmaf(q1[i], v, s1);
            }
            d0[r] = wave_sum(s0 * ks[r]);
            d1[r] = wave_sum(s1 * ks[r]);
        }
    } else if constexpr (KFmt == KvFormat::q4_0) {
        const int sb = lane >> 2;
        const uint32_t ku[4] = {
            reinterpret_cast<const uint32_t*>(pk0 + 0 * k_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pk0 + 1 * k_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pk0 + 2 * k_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pk0 + 3 * k_tok_bytes)[lane]
        };
        const float ks[4] = {
            __half2float(reinterpret_cast<const __half*>(pk0 + 0 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 1 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 2 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 3 * k_tok_bytes + (kQsaHeadDim >> 1))[sb])
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t u = ku[r];
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(int((u >> (i * 4)) & 0xFu) - 8);
                s0 = fmaf(q0[i], v, s0);
                s1 = fmaf(q1[i], v, s1);
            }
            d0[r] = wave_sum(s0 * ks[r]);
            d1[r] = wave_sum(s1 * ks[r]);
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
    } else if constexpr (VFmt == KvFormat::q8_0) {
        const int sb = lane >> 2;
        const uint2 vu[4] = {
            reinterpret_cast<const uint2*>(pv0 + 0 * v_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pv0 + 1 * v_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pv0 + 2 * v_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pv0 + 3 * v_tok_bytes)[lane]
        };
        const float vs[4] = {
            __half2float(reinterpret_cast<const __half*>(pv0 + 0 * v_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 1 * v_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 2 * v_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 3 * v_tok_bytes + kQsaHeadDim)[sb])
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int8_t* vq = reinterpret_cast<const int8_t*>(&vu[r]);
            const float w0 = p0[r] * vs[r];
            const float w1 = p1[r] * vs[r];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(vq[i]);
                acc0[i] = fmaf(w0, v, acc0[i]);
                acc1[i] = fmaf(w1, v, acc1[i]);
            }
        }
    } else if constexpr (VFmt == KvFormat::q4_0) {
        const int sb = lane >> 2;
        const uint32_t vu[4] = {
            reinterpret_cast<const uint32_t*>(pv0 + 0 * v_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pv0 + 1 * v_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pv0 + 2 * v_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pv0 + 3 * v_tok_bytes)[lane]
        };
        const float vs[4] = {
            __half2float(reinterpret_cast<const __half*>(pv0 + 0 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 1 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 2 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 3 * v_tok_bytes + (kQsaHeadDim >> 1))[sb])
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t u = vu[r];
            const float w0 = p0[r] * vs[r];
            const float w1 = p1[r] * vs[r];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(int((u >> (i * 4)) & 0xFu) - 8);
                acc0[i] = fmaf(w0, v, acc0[i]);
                acc1[i] = fmaf(w1, v, acc1[i]);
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

// BMS-aware 2-Q-head-per-wave 1-slot and 4-slot helpers (adds bias0/bias1 and tracks page weight sums w0/w1).
template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_1_kv_slot_pair_q_bms(
    uint32_t slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q0[8], const float q1[8],
    float bias0, float bias1,
    float& m0, float& l0, float& w_page0, float acc0[8],
    float& m1, float& l1, float& w_page1, float acc1[8]) {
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
    d0 = bias0 + wave_sum(d0);
    d1 = bias1 + wave_sum(d1);

    const float mn0 = fmaxf(m0, d0);
    const float a0  = (l0 > 0.0f) ? expf(m0 - mn0) : 0.0f;
    const float p0  = expf(d0 - mn0);
    m0 = mn0; l0 = fmaf(l0, a0, p0); w_page0 = fmaf(w_page0, a0, p0);

    const float mn1 = fmaxf(m1, d1);
    const float a1  = (l1 > 0.0f) ? expf(m1 - mn1) : 0.0f;
    const float p1  = expf(d1 - mn1);
    m1 = mn1; l1 = fmaf(l1, a1, p1); w_page1 = fmaf(w_page1, a1, p1);

    float vv[8];
    load_head_8_contig_d256<VFmt>(base_v + size_t(slot) * v_tok_bytes, lane, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = fmaf(acc0[i], a0, p0 * vv[i]);
        acc1[i] = fmaf(acc1[i], a1, p1 * vv[i]);
    }
}

template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_4_kv_slots_pair_q_bms(
    uint32_t base_slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q0[8], const float q1[8],
    float bias0, float bias1,
    float& m0, float& l0, float& w_page0, float acc0[8],
    float& m1, float& l1, float& w_page1, float acc1[8]) {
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
            d0[r] = bias0 + wave_sum(s0);
            d1[r] = bias1 + wave_sum(s1);
        }
    } else if constexpr (KFmt == KvFormat::q8_0) {
        const int sb = lane >> 2;
        const uint2 ku[4] = {
            reinterpret_cast<const uint2*>(pk0 + 0 * k_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pk0 + 1 * k_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pk0 + 2 * k_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pk0 + 3 * k_tok_bytes)[lane]
        };
        const float ks[4] = {
            __half2float(reinterpret_cast<const __half*>(pk0 + 0 * k_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 1 * k_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 2 * k_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 3 * k_tok_bytes + kQsaHeadDim)[sb])
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int8_t* kq = reinterpret_cast<const int8_t*>(&ku[r]);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(kq[i]);
                s0 = fmaf(q0[i], v, s0);
                s1 = fmaf(q1[i], v, s1);
            }
            d0[r] = bias0 + wave_sum(s0 * ks[r]);
            d1[r] = bias1 + wave_sum(s1 * ks[r]);
        }
    } else if constexpr (KFmt == KvFormat::q4_0) {
        const int sb = lane >> 2;
        const uint32_t ku[4] = {
            reinterpret_cast<const uint32_t*>(pk0 + 0 * k_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pk0 + 1 * k_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pk0 + 2 * k_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pk0 + 3 * k_tok_bytes)[lane]
        };
        const float ks[4] = {
            __half2float(reinterpret_cast<const __half*>(pk0 + 0 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 1 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 2 * k_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pk0 + 3 * k_tok_bytes + (kQsaHeadDim >> 1))[sb])
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t u = ku[r];
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(int((u >> (i * 4)) & 0xFu) - 8);
                s0 = fmaf(q0[i], v, s0);
                s1 = fmaf(q1[i], v, s1);
            }
            d0[r] = bias0 + wave_sum(s0 * ks[r]);
            d1[r] = bias1 + wave_sum(s1 * ks[r]);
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
            d0[r] = bias0 + wave_sum(s0);
            d1[r] = bias1 + wave_sum(s1);
        }
    }

    const float mn0 = fmaxf(m0, fmaxf(fmaxf(d0[0], d0[1]), fmaxf(d0[2], d0[3])));
    const float al0 = (l0 > 0.0f) ? expf(m0 - mn0) : 0.0f;
    const float p0[4] = {expf(d0[0] - mn0), expf(d0[1] - mn0), expf(d0[2] - mn0), expf(d0[3] - mn0)};
    const float p0_sum = (p0[0] + p0[1]) + (p0[2] + p0[3]);
    m0 = mn0;
    l0 = fmaf(l0, al0, p0_sum);
    w_page0 = fmaf(w_page0, al0, p0_sum);

    const float mn1 = fmaxf(m1, fmaxf(fmaxf(d1[0], d1[1]), fmaxf(d1[2], d1[3])));
    const float al1 = (l1 > 0.0f) ? expf(m1 - mn1) : 0.0f;
    const float p1[4] = {expf(d1[0] - mn1), expf(d1[1] - mn1), expf(d1[2] - mn1), expf(d1[3] - mn1)};
    const float p1_sum = (p1[0] + p1[1]) + (p1[2] + p1[3]);
    m1 = mn1;
    l1 = fmaf(l1, al1, p1_sum);
    w_page1 = fmaf(w_page1, al1, p1_sum);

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
    } else if constexpr (VFmt == KvFormat::q8_0) {
        const int sb = lane >> 2;
        const uint2 vu[4] = {
            reinterpret_cast<const uint2*>(pv0 + 0 * v_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pv0 + 1 * v_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pv0 + 2 * v_tok_bytes)[lane],
            reinterpret_cast<const uint2*>(pv0 + 3 * v_tok_bytes)[lane]
        };
        const float vs[4] = {
            __half2float(reinterpret_cast<const __half*>(pv0 + 0 * v_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 1 * v_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 2 * v_tok_bytes + kQsaHeadDim)[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 3 * v_tok_bytes + kQsaHeadDim)[sb])
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int8_t* vq = reinterpret_cast<const int8_t*>(&vu[r]);
            const float w0 = p0[r] * vs[r];
            const float w1 = p1[r] * vs[r];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(vq[i]);
                acc0[i] = fmaf(w0, v, acc0[i]);
                acc1[i] = fmaf(w1, v, acc1[i]);
            }
        }
    } else if constexpr (VFmt == KvFormat::q4_0) {
        const int sb = lane >> 2;
        const uint32_t vu[4] = {
            reinterpret_cast<const uint32_t*>(pv0 + 0 * v_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pv0 + 1 * v_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pv0 + 2 * v_tok_bytes)[lane],
            reinterpret_cast<const uint32_t*>(pv0 + 3 * v_tok_bytes)[lane]
        };
        const float vs[4] = {
            __half2float(reinterpret_cast<const __half*>(pv0 + 0 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 1 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 2 * v_tok_bytes + (kQsaHeadDim >> 1))[sb]),
            __half2float(reinterpret_cast<const __half*>(pv0 + 3 * v_tok_bytes + (kQsaHeadDim >> 1))[sb])
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t u = vu[r];
            const float w0 = p0[r] * vs[r];
            const float w1 = p1[r] * vs[r];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(int((u >> (i * 4)) & 0xFu) - 8);
                acc0[i] = fmaf(w0, v, acc0[i]);
                acc1[i] = fmaf(w1, v, acc1[i]);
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
// Fixed 64 CTAs x 256 threads (8.2 KiB shared memory) launched via hipLaunchCooperativeKernel for
// guaranteed co-residency/forward progress under ROCm 10.2 across dynamic pos 0..199,999.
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
    __half* __restrict__ out_f16_opt,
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
        if (out_f16_opt) {
            out_f16_opt[size_t(qh) * kQsaHeadDim + tid] = __float2half_rn(val);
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

    decode_attn_reduce_stage_256<false>(
        cid, int(tid), lane, wave, partials, gate, out, out_q8_opt, splits, splits_eff, out_f16_opt);
}

// ============================================================================
// Phase 5A Zero-Spin Standard-Launch Fused QSA Decode Kernels
//   - Zero hipLaunchCooperativeKernel overhead
//   - Zero spin-wait (one-way last-CTA atomic arrival counter -> 100% forward progress even on 1 CU)
//   - Zero device-global static state (all counters/scratch in caller-owned workspace, self-resetting)
// ============================================================================

// Launch 2A (only when max_blocks > 512): Early-returns in ~1.8 us when n_vis <= 512.
constexpr uint32_t kIdxScoreZeroSpinCtas = 192u;

// Launch 2A (for max_blocks > 512): Zero-spin standard-launch indexer score + Top-512 radix.
// Early-returns in ~1.8 us when n_vis <= 512 (dense regime).
// When n_vis > 512: 192 CTAs saturate RX 7900 XTX / RDNA4 HBM bandwidth for k_pooled streaming
// while storing current K/V + updating idx_k pool + Pass-0 hist; winning 192nd CTA runs
// L2-resident 4x-unrolled float4 Pass 1/2 + double-buffered float4 Gather in LDS!
template <KvFormat KFmt, KvFormat VFmt, bool StoreKvAndIdxK = true, bool HasCustomRope = false>
__global__ __launch_bounds__(256)
void qsa_idx_score_and_top512_zerospin_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_q_norm_w,
    const float* __restrict__ idx_k_norm_w,
    uint16_t* __restrict__ k_pooled,
    float* __restrict__ tail_k_raw,
    uint16_t* __restrict__ k_raw_optional,
    const int32_t* __restrict__ idx_pt,
    const uint32_t* __restrict__ device_pos,
    float* __restrict__ scores_buf,
    int32_t* __restrict__ selected_buf,
    uint32_t* __restrict__ count_buf,
    RadixMultiState* __restrict__ st,
    float log2_theta_scale,
    const uint32_t* __restrict__ d_rope_positions_opt = nullptr,
    const uint32_t* __restrict__ d_pool_pos0_thw_opt = nullptr) {
    const uint32_t pos     = device_pos[0];
    const uint32_t seq_len = pos + 1u;
    const uint32_t n_vis   = seq_len >> 2;
    if (n_vis <= uint32_t(kQsaTopKBlocks)) {
        return;
    }

    // Dynamic active-CTA cap derived strictly from device_pos (100% HIP-Graph safe):
    //   5K  (n_vis=1280) ->  40 CTAs (1 wave on 96 CUs, 32 blocks/CTA, 4.8x fewer atomics/LDS clears!)
    //   10K (n_vis=2560) ->  80 CTAs (1 wave on 96 CUs, 32 blocks/CTA, 2.4x fewer atomics/LDS clears!)
    //   200K(n_vis=50k)  -> 192 CTAs (full HBM saturation).
    // Always >= 17 >= 3 since n_vis > 512, so cid 0..2 always execute KV/idx_k store.
    const uint32_t active_ctas = min(kIdxScoreZeroSpinCtas, (n_vis + 31u) >> 5);
    const uint32_t cid  = blockIdx.x;
    if (cid >= active_ctas) {
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const int lane      = int(tid & 31u);
    const int wave      = int(tid >> 5);
    const bool completes_blk = StoreKvAndIdxK && ((pos & 3u) == 3u);
    const uint32_t rope_pos  = (HasCustomRope && d_rope_positions_opt) ? d_rope_positions_opt[0] : pos;
    if constexpr (!HasCustomRope) {
        (void)d_rope_positions_opt;
        (void)d_pool_pos0_thw_opt;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ float    s_idx_q[kQsaIdxNumHeads][kQsaIdxHeadDim];
    __shared__ float    s_k_cur[kQsaIdxHeadDim];
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_wave_gt[2][8];
    __shared__ uint32_t s_wave_eq[2][8];
    __shared__ uint32_t s_best_bin;
    __shared__ uint32_t s_gt_add;
    __shared__ uint32_t s_p1_or;
    __shared__ uint32_t s_p1_and;
    __shared__ bool     s_is_last;

    // 1. Parallel clear of Pass-0 s_hist[0..1023] (scores >= 0 always map to ordered_key>>21 in 1024..2047!)
    //    + in-LDS idx_q prep (waves 0..3) + current completed k_pooled block prep (wave 4) + KV/idx_k store (wave 5).
    for (uint32_t i = tid; i < 1024u; i += 256u) {
        s_hist[i] = 0u;
    }
    if (wave < kQsaIdxNumHeads) {
        const float* __restrict__ src = idx_q_raw + size_t(wave) * kQsaIdxHeadDim;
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
        apply_imrope64_pair(qv[0], qv[1], rope_pos, lane, log2_theta_scale);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            s_idx_q[wave][(b << 5) + lane] = qv[b];
        }
    } else if (StoreKvAndIdxK && wave == 4 && completes_blk) {
        float mv[4];
        float ss = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            const float k0 = tail_k_raw[0 * kQsaIdxHeadDim + d];
            const float k1 = tail_k_raw[1 * kQsaIdxHeadDim + d];
            const float k2 = tail_k_raw[2 * kQsaIdxHeadDim + d];
            const float k3 = idx_k_raw[d];
            mv[b] = 0.25f * (((k0 + k1) + k2) + k3);
            ss = fmaf(mv[b], mv[b], ss);
        }
        const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaIdxHeadDim)) + kQsaRmsEps);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            mv[b] = mv[b] * inv_rms * idx_k_norm_w[(b << 5) + lane];
        }
        if constexpr (HasCustomRope) {
            uint32_t pt, ph, pw;
            resolve_decode_pool_pos0_thw(pos, d_rope_positions_opt, d_pool_pos0_thw_opt, pt, ph, pw);
            apply_imrope64_pair_3d(mv[0], mv[1], pt, ph, pw, lane, log2_theta_scale);
        } else {
            apply_imrope64_pair(mv[0], mv[1], pos & ~3u, lane, log2_theta_scale);
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            s_k_cur[(b << 5) + lane] = __half2float(__float2half_rn(mv[b]));
        }
    } else if (StoreKvAndIdxK && wave == 5) {
        if (cid < uint32_t(kQsaNumKvHeads)) {
            qkv_prep_head_wave<KFmt, VFmt>(
                kQsaNumHeads + int(cid), 0u, pos,
                nullptr, k_in, v_in, nullptr, k_norm_w,
                nullptr, nullptr, cache_k, cache_v, kv_pt,
                nullptr, nullptr, nullptr, log2_theta_scale, rope_pos);
        } else if (cid == uint32_t(kQsaNumKvHeads)) {
            qsa_idx_k_update_decode_wave<HasCustomRope>(
                pos, lane, idx_k_raw, idx_k_norm_w,
                k_pooled, tail_k_raw, k_raw_optional, idx_pt, log2_theta_scale,
                d_rope_positions_opt, d_pool_pos0_thw_opt);
        }
    }
    __syncthreads();

    // 2. Stream k_pooled across active_ctas x 16 half-waves + Pass-0 histogram
    //    (coalescing zero-score bin in registers to eliminate LDS atomic contention!).
    {
        const int hw     = int(tid >> 4);
        const int h_lane = int(tid & 15u);
        float iq0[8], iq1[8], iq2[8], iq3[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = h_lane * 8 + i;
            iq0[i] = s_idx_q[0][d];
            iq1[i] = s_idx_q[1][d];
            iq2[i] = s_idx_q[2][d];
            iq3[i] = s_idx_q[3][d];
        }

        uint32_t zero_p0_cnt = 0u;
        for (uint32_t b = cid * 16u + uint32_t(hw); b < n_vis; b += active_ctas * 16u) {
            float kv[8];
            if (completes_blk && b == n_vis - 1u) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) kv[i] = s_k_cur[h_lane * 8 + i];
            } else {
                const uint32_t blk_slot = map_idx_block_slot(idx_pt, b);
                load_idx_k8(k_pooled, blk_slot, h_lane, kv);
            }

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
                const uint32_t raw_bin = (key >> 21) & 0x7FFu;
                const uint32_t bin = (raw_bin >= 1024u) ? (raw_bin - 1024u) : 0u;
                if (bin == 0u) {
                    ++zero_p0_cnt;
                } else {
                    atomicAdd(&s_hist[bin], 1u);
                }
            }
        }
        if (zero_p0_cnt != 0u) {
            atomicAdd(&s_hist[0], zero_p0_cnt);
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < 1024u; i += 256u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) {
            atomicAdd(&st->g_hist[i], c);
        }
    }

    // 3. One-way last-CTA atomic arrival (ZERO spin-wait -> 100% forward progress even on 1 CU!).
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(
            &st->done_cnt[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_is_last = (prev == active_ctas - 1u);
    }
    __syncthreads();
    if (!s_is_last) return;

    // Winning 192nd CTA: agent-acquire load to invalidate L0/L1, reset counter, scan Pass 0
    // directly into registers (and zero st->g_hist!), then run L2-resident 4x-unrolled float4 Pass 1/2 + Gather!
    (void)__hip_atomic_load(&st->done_cnt[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0u) {
        __hip_atomic_store(&st->done_cnt[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        *count_buf = uint32_t(kQsaTopKBlocks);
    }

    uint32_t prefix      = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t remaining   = uint32_t(kQsaTopKBlocks);
    uint32_t gt_count    = 0u;

    // Pass 0 suffix scan directly over st->g_hist[0..1023] (scores >= 0 -> key>>21 in 1024..2047!).
    {
        const uint32_t hi_bin = 1023u - tid * 4u;
        uint32_t local_bins[4];
        uint32_t local_sum = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = st->g_hist[hi_bin - j];
            local_bins[j] = c;
            local_sum += c;
            st->g_hist[hi_bin - j] = 0u;
        }
        uint32_t w_inc = local_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(w_inc, off, 32);
            if (lane >= off) w_inc += v;
        }
        const uint32_t w_excl = w_inc - local_sum;
        if (lane == 31) s_wave_totals[wave] = w_inc;
        __syncthreads();

        uint32_t wave_off = 0u;
        for (int w = 0; w < wave; ++w) wave_off += s_wave_totals[w];
        const uint32_t excl_sum = wave_off + w_excl;

        if (excl_sum < remaining && (excl_sum + local_sum) >= remaining) {
            uint32_t running = excl_sum;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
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

        gt_count    += s_gt_add;
        remaining   -= s_gt_add;
        prefix      |= ((s_best_bin + 1024u) << 21);
        prefix_mask |= (0x7FFu << 21);
    }

    const uint32_t n_vec = n_vis >> 2;
    const float4* __restrict__ sc4 = reinterpret_cast<const float4*>(scores_buf);

    // Passes 1 (shift=10, 2048 bins) and 2 (shift=0, 1024 bins) over L2-resident scores_buf
    // with 4x-unrolled float4 streaming + exact uniform-key early exit!
    for (int pass = 1; pass <= 2; ++pass) {
        const int shift        = (pass == 1) ? 10 : 0;
        const uint32_t nb      = (pass == 1) ? 2048u : 1024u;
        const uint32_t bmask   = nb - 1u;
        const uint32_t b_per_t = nb >> 8;

        for (uint32_t i = tid; i < nb; i += 256u) {
            s_hist[i] = 0u;
        }
        if (tid == 0u) {
            s_p1_or  = 0u;
            s_p1_and = 0xFFFFFFFFu;
        }
        __syncthreads();

        uint32_t bin0_cnt = 0u;
        uint32_t loc_or   = 0u;
        uint32_t loc_and  = 0xFFFFFFFFu;
        auto add_key = [&](uint32_t k) {
            if ((k & prefix_mask) == prefix) {
                loc_or  |= k;
                loc_and &= k;
                const uint32_t bin = (k >> shift) & bmask;
                if (bin == 0u) ++bin0_cnt;
                else atomicAdd(&s_hist[bin], 1u);
            }
        };

        uint32_t vi = tid;
        for (; vi + 768u < n_vec; vi += 1024u) {
            const float4 v0 = sc4[vi];
            const float4 v1 = sc4[vi + 256u];
            const float4 v2 = sc4[vi + 512u];
            const float4 v3 = sc4[vi + 768u];
            add_key(float_to_ordered_key(v0.x)); add_key(float_to_ordered_key(v0.y));
            add_key(float_to_ordered_key(v0.z)); add_key(float_to_ordered_key(v0.w));
            add_key(float_to_ordered_key(v1.x)); add_key(float_to_ordered_key(v1.y));
            add_key(float_to_ordered_key(v1.z)); add_key(float_to_ordered_key(v1.w));
            add_key(float_to_ordered_key(v2.x)); add_key(float_to_ordered_key(v2.y));
            add_key(float_to_ordered_key(v2.z)); add_key(float_to_ordered_key(v2.w));
            add_key(float_to_ordered_key(v3.x)); add_key(float_to_ordered_key(v3.y));
            add_key(float_to_ordered_key(v3.z)); add_key(float_to_ordered_key(v3.w));
        }
        for (; vi < n_vec; vi += 256u) {
            const float4 v = sc4[vi];
            add_key(float_to_ordered_key(v.x));
            add_key(float_to_ordered_key(v.y));
            add_key(float_to_ordered_key(v.z));
            add_key(float_to_ordered_key(v.w));
        }
        const uint32_t rem_b = (n_vec << 2) + tid;
        if (rem_b < n_vis) {
            add_key(float_to_ordered_key(scores_buf[rem_b]));
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            bin0_cnt += __shfl_xor(bin0_cnt, off, 32);
            loc_or   |= __shfl_xor(loc_or,   off, 32);
            loc_and  &= __shfl_xor(loc_and,  off, 32);
        }
        if (lane == 0) {
            if (bin0_cnt != 0u) atomicAdd(&s_hist[0], bin0_cnt);
            if (loc_or != 0u || loc_and != 0xFFFFFFFFu) {
                atomicOr(&s_p1_or, loc_or);
                atomicAnd(&s_p1_and, loc_and);
            }
        }
        __syncthreads();

        // Exact uniform-key shortcut: if every matching candidate has the identical 32-bit key,
        // thresh is already exact (zero approximation!) -> skip remaining scan + Pass 2!
        if (s_p1_or == s_p1_and) {
            prefix = s_p1_or;
            break;
        }

        const uint32_t hi_bin = nb - 1u - tid * b_per_t;
        uint32_t local_sum = 0u;
        for (uint32_t j = 0u; j < b_per_t; ++j) {
            local_sum += s_hist[hi_bin - j];
        }
        uint32_t w_inc = local_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(w_inc, off, 32);
            if (lane >= off) w_inc += v;
        }
        const uint32_t w_excl = w_inc - local_sum;
        if (lane == 31) s_wave_totals[wave] = w_inc;
        __syncthreads();

        uint32_t wave_off = 0u;
        for (int w = 0; w < wave; ++w) wave_off += s_wave_totals[w];
        const uint32_t excl_sum = wave_off + w_excl;

        if (excl_sum < remaining && (excl_sum + local_sum) >= remaining) {
            uint32_t running = excl_sum;
            for (uint32_t j = 0u; j < b_per_t; ++j) {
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

    // Vectorized float4 deterministic ascending-index Gather (1,024 blocks/iter, 1 barrier/iter!).
    const uint32_t thresh  = prefix;
    const uint32_t need_eq = uint32_t(kQsaTopKBlocks) - gt_count;
    uint32_t gt_cursor = 0u;
    uint32_t eq_cursor = 0u;
    uint32_t buf_sel   = 0u;

    for (uint32_t base = 0u; base < n_vis; base += 1024u) {
        const uint32_t b0 = base + tid * 4u;
        uint32_t gt_m = 0u;
        uint32_t eq_m = 0u;
        if (b0 + 4u <= n_vis) {
            const float4 v = sc4[b0 >> 2];
            const uint32_t k0 = float_to_ordered_key(v.x);
            const uint32_t k1 = float_to_ordered_key(v.y);
            const uint32_t k2 = float_to_ordered_key(v.z);
            const uint32_t k3 = float_to_ordered_key(v.w);
            gt_m = uint32_t(k0 > thresh) | (uint32_t(k1 > thresh) << 1) |
                   (uint32_t(k2 > thresh) << 2) | (uint32_t(k3 > thresh) << 3);
            eq_m = uint32_t(k0 == thresh) | (uint32_t(k1 == thresh) << 1) |
                   (uint32_t(k2 == thresh) << 2) | (uint32_t(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (b0 + r < n_vis) {
                    const uint32_t kr = float_to_ordered_key(scores_buf[b0 + r]);
                    gt_m |= (uint32_t(kr > thresh) << r);
                    eq_m |= (uint32_t(kr == thresh) << r);
                }
            }
        }

        const uint32_t c_gt = uint32_t(__popc(gt_m));
        const uint32_t c_eq = uint32_t(__popc(eq_m));
        uint32_t w_gt = c_gt;
        uint32_t w_eq = c_eq;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t vg = __shfl_up(w_gt, off, 32);
            const uint32_t ve = __shfl_up(w_eq, off, 32);
            if (lane >= off) {
                w_gt += vg;
                w_eq += ve;
            }
        }
        const uint32_t lane_gt = w_gt - c_gt;
        const uint32_t lane_eq = w_eq - c_eq;
        if (lane == 31) {
            s_wave_gt[buf_sel][wave] = w_gt;
            s_wave_eq[buf_sel][wave] = w_eq;
        }
        __syncthreads();

        uint32_t w_off_gt = 0u, w_off_eq = 0u;
        uint32_t tot_gt = 0u, tot_eq = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wg = s_wave_gt[buf_sel][w];
            const uint32_t we = s_wave_eq[buf_sel][w];
            if (w < wave) {
                w_off_gt += wg;
                w_off_eq += we;
            }
            tot_gt += wg;
            tot_eq += we;
        }

        if (gt_m != 0u) {
            uint32_t p = gt_cursor + w_off_gt + lane_gt;
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (gt_m & (1u << r)) {
                    selected_buf[p++] = int32_t(b0 + r);
                }
            }
        }
        if (eq_m != 0u && eq_cursor < need_eq) {
            uint32_t p = eq_cursor + w_off_eq + lane_eq;
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (eq_m & (1u << r)) {
                    if (p < need_eq) {
                        selected_buf[gt_count + p] = int32_t(b0 + r);
                    }
                    ++p;
                }
            }
        }

        gt_cursor += tot_gt;
        eq_cursor += tot_eq;
        buf_sel ^= 1u;
        if (gt_cursor >= gt_count && eq_cursor >= need_eq) {
            break;
        }
    }
}

// Launch 2B (or sole launch when max_blocks <= 512): Zero-spin standard-launch prep + Gated GQA + Q8_1!
//   - seq_len <= 256: 0 atomics, 0 global partials, 0 Q/gate traffic (16-CTA in-CTA split-K).
//   - seq_len >  256: GQA-8 Grouped KV-Shared CTAs (2 KV heads x gqa_splits CTAs, 8 waves = ALL 8 Q heads
//                     sharing 1 cooperative 0-bank-conflict 4-token KV LDS tile -> 8x less KV DRAM reads,
//                     8x less Q8_0/Q4_0 dequant, 8x fewer selected_buf/kv_pt gathers, and 1-way last-CTA
//                     atomic split_done[kh] merge!).
template <KvFormat KFmt, KvFormat VFmt, bool HasCustomRope = false>
__global__ __launch_bounds__(256)
void qsa_prep_and_attn_zerospin_kernel(
    const float* __restrict__ q_gate_raw,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_k_norm_w,
    uint16_t* __restrict__ k_pooled,
    float* __restrict__ tail_k_raw,
    uint16_t* __restrict__ k_raw_optional,
    const int32_t* __restrict__ idx_pt,
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_buf,
    uint32_t* __restrict__ count_buf,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_done,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    __half* __restrict__ out_f16_opt,
    uint32_t gqa_splits,
    float log2_theta_scale,
    const uint32_t* __restrict__ d_rope_positions_opt = nullptr,
    const uint32_t* __restrict__ d_pool_pos0_thw_opt = nullptr) {
    const uint32_t cid  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int lane      = int(tid & 31u);
    const int wave      = int(tid >> 5);

    const uint32_t pos     = device_pos[0];
    const uint32_t rope_pos = (HasCustomRope && d_rope_positions_opt) ? d_rope_positions_opt[0] : pos;
    if constexpr (!HasCustomRope) {
        (void)d_rope_positions_opt;
        (void)d_pool_pos0_thw_opt;
    }
    const uint32_t seq_len = pos + 1u;
    const uint32_t n_vis   = seq_len >> 2;
    const uint32_t n_tail  = seq_len & 3u;
    const bool use_sparse  = (selected_buf != nullptr) && (n_vis > uint32_t(kQsaTopKBlocks));

    __shared__ union {
        struct {
            float q[kQsaHeadDim];
            float k[kQsaHeadDim];
            float v[kQsaHeadDim];
        } s_prep;
        struct {
            float m[8];
            float l[8];
            float acc[8][kQsaHeadDim];
        } s_in_cta;
        float s_q8[8][kQsaHeadDim]; // 8 KiB: Path 2 Q prep / cur K,V
        struct {
            float k[4][8][32];      // 4 KiB: 0-bank-conflict 4-token K tile
            float v[4][8][32];      // 4 KiB: 0-bank-conflict 4-token V tile
        } s_kv;
    } u_lds;
    __shared__ bool s_is_last;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * k_row_bytes;
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * v_row_bytes;

    // ------------------------------------------------------------------------
    // Path 1: Ultra-Fast Short-Context (seq_len <= 256):
    //   ZERO atomics, ZERO global partials, ZERO Q/gate global traffic!
    // ------------------------------------------------------------------------
    if (seq_len <= 256u) {
        if (cid < uint32_t(kQsaNumHeads)) {
            const int qh = int(cid);
            const int kh = qh / kQsaGqaRatio;
            const float* __restrict__ q_src = q_gate_raw + size_t(qh) * (2 * kQsaHeadDim);
            const float* __restrict__ k_src = k_in + size_t(kh) * kQsaHeadDim;
            const float* __restrict__ v_src = v_in + size_t(kh) * kQsaHeadDim;

            if (wave == 0) {
                float qv_p[8];
                float ss = 0.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const float x = q_src[(b << 5) + lane];
                    qv_p[b] = x;
                    ss = fmaf(x, x, ss);
                }
                const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaHeadDim)) + kQsaRmsEps);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    qv_p[b] = qv_p[b] * inv_rms * q_norm_w[(b << 5) + lane];
                }
                apply_imrope64_pair(qv_p[0], qv_p[1], rope_pos, lane, log2_theta_scale);
                #pragma unroll
                for (int b = 0; b < 8; ++b) u_lds.s_prep.q[(b << 5) + lane] = qv_p[b];
            } else if (wave == 1) {
                float kv_p[8];
                float ss = 0.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const float x = k_src[(b << 5) + lane];
                    kv_p[b] = x;
                    ss = fmaf(x, x, ss);
                }
                const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaHeadDim)) + kQsaRmsEps);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    kv_p[b] = kv_p[b] * inv_rms * k_norm_w[(b << 5) + lane];
                }
                apply_imrope64_pair(kv_p[0], kv_p[1], rope_pos, lane, log2_theta_scale);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    u_lds.s_prep.k[(b << 5) + lane] = quant_roundtrip_wave32_d256<KFmt>(kv_p[b], lane);
                }
            } else if (wave == 2) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    u_lds.s_prep.v[(b << 5) + lane] = quant_roundtrip_wave32_d256<VFmt>(v_src[(b << 5) + lane], lane);
                }
            }
            __syncthreads();

            float qv[8];
            const int d0 = lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = u_lds.s_prep.q[d0 + i] * kQsaAttnScale;

            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float m = -INFINITY, l = 0.0f;
            if (wave == 0) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], u_lds.s_prep.k[d0 + i], dot);
                m = wave_sum(dot);
                l = 1.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = u_lds.s_prep.v[d0 + i];
            }
            __syncthreads();

            const uint32_t prev_len = pos;
            if (prev_len > 0u) {
                const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
                const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;
                const uint32_t chunk   = (((prev_len + 7u) >> 3) + 3u) & ~3u;
                const uint32_t s_begin = min(prev_len, uint32_t(wave) * chunk);
                const uint32_t s_end   = min(prev_len, s_begin + chunk);
                if (s_begin < s_end) {
                    attend_dense_range_single_q<KFmt, VFmt>(
                        s_begin, s_end, base_k, base_v, kv_pt, lane, qv, m, l, acc);
                }
            }

            if (lane == 0) {
                u_lds.s_in_cta.m[wave] = m;
                u_lds.s_in_cta.l[wave] = l;
            }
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
            val *= sigmoid_f32(q_src[kQsaHeadDim + tid]);
            out[size_t(qh) * kQsaHeadDim + tid] = val;
            if (out_q8_opt) {
                emit_block_q8_1_wave32(val, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32) + size_t(wave));
            }
            if (out_f16_opt) {
                out_f16_opt[size_t(qh) * kQsaHeadDim + tid] = __float2half_rn(val);
            }
            return;
        }

        if (cid < uint32_t(kQsaNumHeads + kQsaNumKvHeads)) {
            if (wave == 0) {
                qkv_prep_head_wave<KFmt, VFmt>(
                    int(cid), 0u, pos,
                    q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                    nullptr, nullptr, cache_k, cache_v, kv_pt,
                    nullptr, nullptr, nullptr, log2_theta_scale, rope_pos);
            }
            return;
        }
        if (cid == uint32_t(kQsaNumHeads + kQsaNumKvHeads)) {
            if (tid == 0u && count_buf) *count_buf = n_vis;
            if (wave == 0) {
                qsa_idx_k_update_decode_wave<HasCustomRope>(
                    pos, lane, idx_k_raw, idx_k_norm_w,
                    k_pooled, tail_k_raw, k_raw_optional, idx_pt, log2_theta_scale,
                    d_rope_positions_opt, d_pool_pos0_thw_opt);
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Path 2: Mid-Context (257..2050 dense) & Long-Context (sparse top-512):
    //   GQA-8 Grouped KV-Shared CTAs: kh = cid & 1, split = cid >> 1 (0..active_splits-1).
    //   All 8 waves = ALL 8 Q heads of kh, cooperatively loading each 4-token KV block ONCE
    //   into 0-bank-conflict LDS -> 8x fewer KV DRAM reads & 1-way last-CTA merge per KV head!
    // ------------------------------------------------------------------------
    const uint32_t active_splits = use_sparse
        ? gqa_splits
        : min(gqa_splits, max(1u, (pos + 15u) >> 4));
    const int kh = int(cid & 1u);
    const uint32_t split = cid >> 1;
    if (split >= active_splits) {
        return;
    }

    const int qh = kh * kQsaGqaRatio + wave;
    const float* __restrict__ q_src = q_gate_raw + size_t(qh) * (2 * kQsaHeadDim);

    // 2.1: Each wave preps its own Q head (RMSNorm + IMRoPE64) and transposes via u_lds.s_q8.
    {
        float qv_p[8];
        float ss = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float x = q_src[(b << 5) + lane];
            qv_p[b] = x;
            ss = fmaf(x, x, ss);
        }
        const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaHeadDim)) + kQsaRmsEps);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            qv_p[b] = qv_p[b] * inv_rms * q_norm_w[(b << 5) + lane];
        }
        apply_imrope64_pair(qv_p[0], qv_p[1], rope_pos, lane, log2_theta_scale);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            u_lds.s_q8[wave][(b << 5) + lane] = qv_p[b];
        }
    }
    __syncthreads();

    float qv[8];
    const int d0 = lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = u_lds.s_q8[wave][d0 + i] * kQsaAttnScale;
    }
    __syncthreads();

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.0f;

    // 2.2: Dense mode (split == 0): store current token K/V & idx_k, and attend to current token pos.
    if (!use_sparse && split == 0u) {
        const float* __restrict__ k_src = k_in + size_t(kh) * kQsaHeadDim;
        const float* __restrict__ v_src = v_in + size_t(kh) * kQsaHeadDim;
        if (wave == 0) {
            float kv_p[8];
            float ss = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const float x = k_src[(b << 5) + lane];
                kv_p[b] = x;
                ss = fmaf(x, x, ss);
            }
            const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaHeadDim)) + kQsaRmsEps);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                kv_p[b] = kv_p[b] * inv_rms * k_norm_w[(b << 5) + lane];
            }
            apply_imrope64_pair(kv_p[0], kv_p[1], rope_pos, lane, log2_theta_scale);
            const uint32_t slot = map_kv_slot(kv_pt, pos);
            unsigned char* __restrict__ k_dst =
                cache_k + (size_t(slot) * kQsaNumKvHeads + size_t(kh)) * k_row_bytes;
            store_head_row_wave32_d256<KFmt>(kv_p, k_dst, lane);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                u_lds.s_q8[0][(b << 5) + lane] = quant_roundtrip_wave32_d256<KFmt>(kv_p[b], lane);
            }
        } else if (wave == 1) {
            float vv_p[8];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                vv_p[b] = v_src[(b << 5) + lane];
            }
            const uint32_t slot = map_kv_slot(kv_pt, pos);
            unsigned char* __restrict__ v_dst =
                cache_v + (size_t(slot) * kQsaNumKvHeads + size_t(kh)) * v_row_bytes;
            store_head_row_wave32_d256<VFmt>(vv_p, v_dst, lane);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                u_lds.s_q8[1][(b << 5) + lane] = quant_roundtrip_wave32_d256<VFmt>(vv_p[b], lane);
            }
        } else if (wave == 2 && kh == 0) {
            if (lane == 0 && count_buf) *count_buf = n_vis;
            qsa_idx_k_update_decode_wave<HasCustomRope>(
                pos, lane, idx_k_raw, idx_k_norm_w,
                k_pooled, tail_k_raw, k_raw_optional, idx_pt, log2_theta_scale,
                d_rope_positions_opt, d_pool_pos0_thw_opt);
        }
        __syncthreads();

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qv[i], u_lds.s_q8[0][d0 + i], dot);
        }
        m = wave_sum(dot);
        l = 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = u_lds.s_q8[1][d0 + i];
        }
        __syncthreads();
    }

    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    // Helper lambdas for cooperative 8-wave KV load into 0-bank-conflict LDS + 8-wave GQA attend.
    auto attend_4_shared = [&](uint32_t base_slot) {
        if (wave < 4) {
            float kv[8];
            load_head_8_contig_d256<KFmt>(
                base_k + size_t(base_slot + uint32_t(wave)) * k_tok_bytes, lane, kv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) u_lds.s_kv.k[wave][i][lane] = kv[i];
        } else {
            float vv[8];
            load_head_8_contig_d256<VFmt>(
                base_v + size_t(base_slot + uint32_t(wave - 4)) * v_tok_bytes, lane, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) u_lds.s_kv.v[wave - 4][i][lane] = vv[i];
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float qi = qv[i];
            s0 = fmaf(qi, u_lds.s_kv.k[0][i][lane], s0);
            s1 = fmaf(qi, u_lds.s_kv.k[1][i][lane], s1);
            s2 = fmaf(qi, u_lds.s_kv.k[2][i][lane], s2);
            s3 = fmaf(qi, u_lds.s_kv.k[3][i][lane], s3);
        }
        s0 = wave_sum(s0);
        s1 = wave_sum(s1);
        s2 = wave_sum(s2);
        s3 = wave_sum(s3);

        const float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float m_new = fmaxf(m, m_blk);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p0 = expf(s0 - m_new);
        const float p1 = expf(s1 - m_new);
        const float p2 = expf(s2 - m_new);
        const float p3 = expf(s3 - m_new);
        m = m_new;
        l = fmaf(l, alpha, (p0 + p1) + (p2 + p3));

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = acc[i] * alpha;
            a = fmaf(p0, u_lds.s_kv.v[0][i][lane], a);
            a = fmaf(p1, u_lds.s_kv.v[1][i][lane], a);
            a = fmaf(p2, u_lds.s_kv.v[2][i][lane], a);
            a = fmaf(p3, u_lds.s_kv.v[3][i][lane], a);
            acc[i] = a;
        }
        __syncthreads();
    };

    auto attend_1_shared = [&](uint32_t slot) {
        if (wave == 0) {
            float kv[8];
            load_head_8_contig_d256<KFmt>(base_k + size_t(slot) * k_tok_bytes, lane, kv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) u_lds.s_kv.k[0][i][lane] = kv[i];
        } else if (wave == 1) {
            float vv[8];
            load_head_8_contig_d256<VFmt>(base_v + size_t(slot) * v_tok_bytes, lane, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) u_lds.s_kv.v[0][i][lane] = vv[i];
        }
        __syncthreads();

        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(qv[i], u_lds.s_kv.k[0][i][lane], s);
        s = wave_sum(s);

        const float m_new = fmaxf(m, s);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(s - m_new);
        m = m_new;
        l = fmaf(l, alpha, p);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, p * u_lds.s_kv.v[0][i][lane]);
        }
        __syncthreads();
    };

    // 2.3: Stream assigned KV splits (dense or sparse top-512) with 8-way Q-head reuse!
    if (!use_sparse) {
        const uint32_t prev_len = pos;
        const uint32_t chunk    = (((prev_len + active_splits - 1u) / active_splits) + 3u) & ~3u;
        const uint32_t s_begin  = min(prev_len, split * chunk);
        const uint32_t s_end    = min(prev_len, s_begin + chunk);
        uint32_t p = s_begin;
        for (; p + 4u <= s_end; p += 4u) {
            attend_4_shared(map_kv_block_base_slot(kv_pt, p >> 2));
        }
        for (; p < s_end; ++p) {
            attend_1_shared(map_kv_slot(kv_pt, p));
        }
    } else {
        const uint32_t b_chunk = (uint32_t(kQsaTopKBlocks) + active_splits - 1u) / active_splits;
        const uint32_t b_begin = min(uint32_t(kQsaTopKBlocks), split * b_chunk);
        const uint32_t b_end   = min(uint32_t(kQsaTopKBlocks), b_begin + b_chunk);
        for (uint32_t bi = b_begin; bi < b_end; ++bi) {
            const uint32_t blk = uint32_t(selected_buf[bi]);
            attend_4_shared(map_kv_block_base_slot(kv_pt, blk));
        }
        if (split == 0u && n_tail > 0u) {
            const uint32_t tail_base = n_vis << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                attend_1_shared(map_kv_slot(kv_pt, tail_base + r));
            }
        }
    }

    // 2.4: Write 8 partials (1 per wave) + one-way last-CTA arrival per KV head (split_done[kh]).
    constexpr size_t part_stride = size_t(kQsaHeadDim + 2);
    float* __restrict__ p_dst = partials + (size_t(qh) * size_t(active_splits) + size_t(split)) * part_stride;
    if (lane == 0) {
        p_dst[0] = m;
        p_dst[1] = l;
    }
    *reinterpret_cast<float4*>(p_dst + 2 + d0)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(p_dst + 2 + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);

    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(
            &split_done[kh], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_is_last = (prev == active_splits - 1u);
    }
    __syncthreads();
    if (!s_is_last) return;

    (void)__hip_atomic_load(&split_done[kh], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0u) {
        __hip_atomic_store(&split_done[kh], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    // 2.5: Winning CTA reduces all 8 Q heads of kh in parallel (1 wave per Q head) -> gate -> out + Q8_1!
    const float* __restrict__ base = partials + size_t(qh) * size_t(active_splits) * part_stride;
    float m_max = -INFINITY;
    for (uint32_t k = 0u; k < active_splits; ++k) {
        const float mk = base[size_t(k) * part_stride];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float o_sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t k = 0u; k < active_splits; ++k) {
        const float* pk = base + size_t(k) * part_stride;
        const float mk = pk[0];
        const float lk = pk[1];
        if (lk > 0.0f && isfinite(mk)) {
            const float wt = expf(mk - m_max);
            l_sum += lk * wt;
            const float4 pa = *reinterpret_cast<const float4*>(pk + 2 + d0);
            const float4 pb = *reinterpret_cast<const float4*>(pk + 2 + d0 + 4);
            o_sum[0] = fmaf(pa.x, wt, o_sum[0]);
            o_sum[1] = fmaf(pa.y, wt, o_sum[1]);
            o_sum[2] = fmaf(pa.z, wt, o_sum[2]);
            o_sum[3] = fmaf(pa.w, wt, o_sum[3]);
            o_sum[4] = fmaf(pb.x, wt, o_sum[4]);
            o_sum[5] = fmaf(pb.y, wt, o_sum[5]);
            o_sum[6] = fmaf(pb.z, wt, o_sum[6]);
            o_sum[7] = fmaf(pb.w, wt, o_sum[7]);
        }
    }

    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float4 ga = *reinterpret_cast<const float4*>(q_src + kQsaHeadDim + d0);
    const float4 gb = *reinterpret_cast<const float4*>(q_src + kQsaHeadDim + d0 + 4);
    float o[8];
    o[0] = o_sum[0] * inv * sigmoid_f32(ga.x);
    o[1] = o_sum[1] * inv * sigmoid_f32(ga.y);
    o[2] = o_sum[2] * inv * sigmoid_f32(ga.z);
    o[3] = o_sum[3] * inv * sigmoid_f32(ga.w);
    o[4] = o_sum[4] * inv * sigmoid_f32(gb.x);
    o[5] = o_sum[5] * inv * sigmoid_f32(gb.y);
    o[6] = o_sum[6] * inv * sigmoid_f32(gb.z);
    o[7] = o_sum[7] * inv * sigmoid_f32(gb.w);

    float* __restrict__ o_dst = out + size_t(qh) * kQsaHeadDim + d0;
    *reinterpret_cast<float4*>(o_dst)     = make_float4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<float4*>(o_dst + 4) = make_float4(o[4], o[5], o[6], o[7]);

    if (out_q8_opt) {
        emit_head256_q8_1_contig8(o, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32));
    }
    if (out_f16_opt) {
        emit_head256_f16_contig8(o, lane, out_f16_opt + size_t(qh) * kQsaHeadDim);
    }
}

// Opt-in Transform + BMS Zero-Spin GQA-8 Grouped Decode Attention Kernel (HIP-Graph safe!).
// Consumes pre-prepared rotated `q` and extracted `gate` (already stored & optionally BMS-sealed
// by qsa_qkv_prep_and_store_decode), shares 1 cooperative 4-token KV LDS tile + cached page-level
// BMS mu_k/mu_v across ALL 8 Q heads of kh, reduces via 1-way split_done[kh], applies ONE inverse
// FWHT-256 per Q head right before * sigmoid(gate) + emit_head256_q8_1_contig8!
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(256)
void qsa_decode_attn_zerospin_transform_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint16_t* __restrict__ bms_mu_k,
    const uint16_t* __restrict__ bms_mu_v,
    const uint8_t* __restrict__ bms_sealed,
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_buf,
    uint32_t* __restrict__ count_buf,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_done,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    __half* __restrict__ out_f16_opt,
    uint32_t gqa_splits,
    int apply_hadamard) {
    const uint32_t cid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int lane     = int(tid & 31u);
    const int wave     = int(tid >> 5);

    const uint32_t pos     = device_pos[0];
    const uint32_t seq_len = pos + 1u;
    const uint32_t n_vis   = seq_len >> 2;
    const uint32_t n_tail  = seq_len & 3u;
    const bool use_sparse  = (selected_buf != nullptr) && (n_vis > uint32_t(kQsaTopKBlocks));

    const uint32_t active_splits = use_sparse
        ? gqa_splits
        : min(gqa_splits, max(1u, (seq_len + 15u) >> 4));
    const int kh = int(cid & 1u);
    const uint32_t split = cid >> 1;
    if (split >= active_splits) {
        return;
    }

    if (!use_sparse && cid == 0u && tid == 0u && count_buf) {
        *count_buf = n_vis;
    }

    const int qh = kh * kQsaGqaRatio + wave;
    float qv[8];
    load_scaled_q_one(q, qh, lane, qv);

    __shared__ struct {
        float k[4][8][32]; // 4 KiB: 0-bank-conflict 4-token K tile
        float v[4][8][32]; // 4 KiB: 0-bank-conflict 4-token V tile
    } s_kv;
    __shared__ float s_mu[8][32]; // 1 KiB: shared mu_k / mu_v across all 8 Q heads
    __shared__ bool s_is_last;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * k_row_bytes;
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * v_row_bytes;
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.0f;

    // Cached page-level BMS state (exact under both dense & sparse QSA block selection!).
    const bool has_bms = (bms_sealed != nullptr && bms_mu_k != nullptr && bms_mu_v != nullptr);
    uint32_t cur_sealed_page = 0xFFFFFFFFu;
    float cur_bias   = 0.0f;
    float cur_w_page = 0.0f;

    auto flush_sealed_page = [&]() {
        if (cur_sealed_page != 0xFFFFFFFFu) {
            if (wave == 0) {
                const size_t meta_idx = size_t(cur_sealed_page) * kQsaNumKvHeads + size_t(kh);
                float mv[8];
                kv_xform_load_mu_contig_d256(bms_mu_v + meta_idx * kQsaHeadDim, lane, mv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_mu[i][lane] = mv[i];
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(cur_w_page, s_mu[i][lane], acc[i]);
            }
            __syncthreads();
            cur_sealed_page = 0xFFFFFFFFu;
            cur_bias   = 0.0f;
            cur_w_page = 0.0f;
        }
    };

    auto enter_page = [&](uint32_t phys_page) {
        if (!has_bms) return;
        if (phys_page == cur_sealed_page) return;
        flush_sealed_page();
        const size_t meta_idx = size_t(phys_page) * kQsaNumKvHeads + size_t(kh);
        if (bms_sealed[meta_idx] != 0u) {
            if (wave == 0) {
                float mk[8];
                kv_xform_load_mu_contig_d256(bms_mu_k + meta_idx * kQsaHeadDim, lane, mk);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_mu[i][lane] = mk[i];
            }
            __syncthreads();
            float bd = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) bd = fmaf(qv[i], s_mu[i][lane], bd);
            cur_bias = wave_sum(bd);
            cur_sealed_page = phys_page;
            cur_w_page = 0.0f;
            __syncthreads();
        }
    };

    auto attend_4_shared = [&](uint32_t base_slot) {
        enter_page(base_slot >> kKvPageShift);
        if (wave < 4) {
            float kv[8];
            load_head_8_contig_d256<KFmt>(
                base_k + size_t(base_slot + uint32_t(wave)) * k_tok_bytes, lane, kv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_kv.k[wave][i][lane] = kv[i];
        } else {
            float vv[8];
            load_head_8_contig_d256<VFmt>(
                base_v + size_t(base_slot + uint32_t(wave - 4)) * v_tok_bytes, lane, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_kv.v[wave - 4][i][lane] = vv[i];
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float qi = qv[i];
            s0 = fmaf(qi, s_kv.k[0][i][lane], s0);
            s1 = fmaf(qi, s_kv.k[1][i][lane], s1);
            s2 = fmaf(qi, s_kv.k[2][i][lane], s2);
            s3 = fmaf(qi, s_kv.k[3][i][lane], s3);
        }
        s0 = cur_bias + wave_sum(s0);
        s1 = cur_bias + wave_sum(s1);
        s2 = cur_bias + wave_sum(s2);
        s3 = cur_bias + wave_sum(s3);

        const float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float m_new = fmaxf(m, m_blk);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p0 = expf(s0 - m_new);
        const float p1 = expf(s1 - m_new);
        const float p2 = expf(s2 - m_new);
        const float p3 = expf(s3 - m_new);
        const float p_sum = (p0 + p1) + (p2 + p3);
        m = m_new;
        l = fmaf(l, alpha, p_sum);
        if (cur_sealed_page != 0xFFFFFFFFu) {
            cur_w_page = fmaf(cur_w_page, alpha, p_sum);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = acc[i] * alpha;
            a = fmaf(p0, s_kv.v[0][i][lane], a);
            a = fmaf(p1, s_kv.v[1][i][lane], a);
            a = fmaf(p2, s_kv.v[2][i][lane], a);
            a = fmaf(p3, s_kv.v[3][i][lane], a);
            acc[i] = a;
        }
        __syncthreads();
    };

    auto attend_1_shared = [&](uint32_t slot) {
        enter_page(slot >> kKvPageShift);
        if (wave == 0) {
            float kv[8];
            load_head_8_contig_d256<KFmt>(base_k + size_t(slot) * k_tok_bytes, lane, kv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_kv.k[0][i][lane] = kv[i];
        } else if (wave == 1) {
            float vv[8];
            load_head_8_contig_d256<VFmt>(base_v + size_t(slot) * v_tok_bytes, lane, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_kv.v[0][i][lane] = vv[i];
        }
        __syncthreads();

        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(qv[i], s_kv.k[0][i][lane], s);
        s = cur_bias + wave_sum(s);

        const float m_new = fmaxf(m, s);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(s - m_new);
        m = m_new;
        l = fmaf(l, alpha, p);
        if (cur_sealed_page != 0xFFFFFFFFu) {
            cur_w_page = fmaf(cur_w_page, alpha, p);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, p * s_kv.v[0][i][lane]);
        }
        __syncthreads();
    };

    if (!use_sparse) {
        const uint32_t chunk   = (((seq_len + active_splits - 1u) / active_splits) + 3u) & ~3u;
        const uint32_t s_begin = min(seq_len, split * chunk);
        const uint32_t s_end   = min(seq_len, s_begin + chunk);
        uint32_t p = s_begin;
        for (; p + 4u <= s_end; p += 4u) {
            attend_4_shared(map_kv_block_base_slot(kv_pt, p >> 2));
        }
        for (; p < s_end; ++p) {
            attend_1_shared(map_kv_slot(kv_pt, p));
        }
    } else {
        const uint32_t b_chunk = (uint32_t(kQsaTopKBlocks) + active_splits - 1u) / active_splits;
        const uint32_t b_begin = min(uint32_t(kQsaTopKBlocks), split * b_chunk);
        const uint32_t b_end   = min(uint32_t(kQsaTopKBlocks), b_begin + b_chunk);
        for (uint32_t bi = b_begin; bi < b_end; ++bi) {
            const uint32_t blk = uint32_t(selected_buf[bi]);
            attend_4_shared(map_kv_block_base_slot(kv_pt, blk));
        }
        if (split == 0u && n_tail > 0u) {
            const uint32_t tail_base = n_vis << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                attend_1_shared(map_kv_slot(kv_pt, tail_base + r));
            }
        }
    }
    flush_sealed_page();

    constexpr size_t part_stride = size_t(kQsaHeadDim + 2);
    const int d0 = lane * 8;
    float* __restrict__ p_dst = partials + (size_t(qh) * size_t(active_splits) + size_t(split)) * part_stride;
    if (lane == 0) {
        p_dst[0] = m;
        p_dst[1] = l;
    }
    *reinterpret_cast<float4*>(p_dst + 2 + d0)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(p_dst + 2 + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);

    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(
            &split_done[kh], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_is_last = (prev == active_splits - 1u);
    }
    __syncthreads();
    if (!s_is_last) return;

    (void)__hip_atomic_load(&split_done[kh], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0u) {
        __hip_atomic_store(&split_done[kh], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    const float* __restrict__ base = partials + size_t(qh) * size_t(active_splits) * part_stride;
    float m_max = -INFINITY;
    for (uint32_t k = 0u; k < active_splits; ++k) {
        const float mk = base[size_t(k) * part_stride];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t k = 0u; k < active_splits; ++k) {
        const float* pk = base + size_t(k) * part_stride;
        const float mk = pk[0];
        const float lk = pk[1];
        if (lk > 0.0f && isfinite(mk)) {
            const float wt = expf(mk - m_max);
            l_sum += lk * wt;
            const float4 pa = *reinterpret_cast<const float4*>(pk + 2 + d0);
            const float4 pb = *reinterpret_cast<const float4*>(pk + 2 + d0 + 4);
            o[0] = fmaf(pa.x, wt, o[0]); o[1] = fmaf(pa.y, wt, o[1]);
            o[2] = fmaf(pa.z, wt, o[2]); o[3] = fmaf(pa.w, wt, o[3]);
            o[4] = fmaf(pb.x, wt, o[4]); o[5] = fmaf(pb.y, wt, o[5]);
            o[6] = fmaf(pb.z, wt, o[6]); o[7] = fmaf(pb.w, wt, o[7]);
        }
    }

    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] *= inv;

    if (apply_hadamard) {
        fwht_256_wave32_contiguous(o, lane);
    }
    if (gate) {
        const float* g = gate + size_t(qh) * kQsaHeadDim + d0;
        const float4 ga = *reinterpret_cast<const float4*>(g);
        const float4 gb = *reinterpret_cast<const float4*>(g + 4);
        o[0] *= sigmoid_f32(ga.x); o[1] *= sigmoid_f32(ga.y);
        o[2] *= sigmoid_f32(ga.z); o[3] *= sigmoid_f32(ga.w);
        o[4] *= sigmoid_f32(gb.x); o[5] *= sigmoid_f32(gb.y);
        o[6] *= sigmoid_f32(gb.z); o[7] *= sigmoid_f32(gb.w);
    }

    float* __restrict__ o_dst = out + size_t(qh) * kQsaHeadDim + d0;
    *reinterpret_cast<float4*>(o_dst)     = make_float4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<float4*>(o_dst + 4) = make_float4(o[4], o[5], o[6], o[7]);

    if (out_q8_opt) {
        emit_head256_q8_1_contig8(o, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32));
    }
    if (out_f16_opt) {
        emit_head256_f16_contig8(o, lane, out_f16_opt + size_t(qh) * kQsaHeadDim);
    }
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
    __half* __restrict__ out_f16_opt,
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
        blockIdx.x, tid, lane, wave, partials, gate, out, out_q8_opt, splits, splits_eff, out_f16_opt);
}

// Opt-in Transform + BMS standalone decode attention kernels (used by qsa_decode_attn when kv_transform != none).
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(128)
void qsa_decode_attn_split_2q_transform_kernel(
    const float* __restrict__ q,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint16_t* __restrict__ bms_mu_k,
    const uint16_t* __restrict__ bms_mu_v,
    const uint8_t* __restrict__ bms_sealed,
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

    const bool has_bms = (bms_sealed != nullptr && bms_mu_k != nullptr && bms_mu_v != nullptr);
    uint32_t cur_page = 0xFFFFFFFFu;
    float bias0 = 0.0f, bias1 = 0.0f;
    float wp0 = 0.0f, wp1 = 0.0f;

    auto flush_page = [&]() {
        if (cur_page != 0xFFFFFFFFu) {
            const size_t meta_idx = size_t(cur_page) * kQsaNumKvHeads + size_t(kh);
            float mv[8];
            kv_xform_load_mu_contig_d256(bms_mu_v + meta_idx * kQsaHeadDim, lane, mv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = fmaf(wp0, mv[i], acc0[i]);
                acc1[i] = fmaf(wp1, mv[i], acc1[i]);
            }
            cur_page = 0xFFFFFFFFu;
            bias0 = 0.0f; bias1 = 0.0f;
            wp0 = 0.0f; wp1 = 0.0f;
        }
    };

    auto enter_page = [&](uint32_t phys_page) {
        if (!has_bms || phys_page == cur_page) return;
        flush_page();
        const size_t meta_idx = size_t(phys_page) * kQsaNumKvHeads + size_t(kh);
        if (bms_sealed[meta_idx] != 0u) {
            float mk[8];
            kv_xform_load_mu_contig_d256(bms_mu_k + meta_idx * kQsaHeadDim, lane, mk);
            float b0 = 0.0f, b1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                b0 = fmaf(q0[i], mk[i], b0);
                b1 = fmaf(q1[i], mk[i], b1);
            }
            bias0 = wave_sum(b0);
            bias1 = wave_sum(b1);
            cur_page = phys_page;
            wp0 = 0.0f; wp1 = 0.0f;
        }
    };

    if (!use_sparse) {
        const uint32_t chunk   = (seq_len + splits_eff - 1u) / splits_eff;
        const uint32_t s_begin = min(seq_len, split * chunk);
        const uint32_t s_end   = min(seq_len, s_begin + chunk);
        uint32_t p = s_begin;
        while (p < s_end && (p & 3u) != 0u) {
            const uint32_t slot = map_kv_slot(kv_pt, p);
            enter_page(slot >> kKvPageShift);
            attend_1_kv_slot_pair_q_bms<KFmt, VFmt>(
                slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
            ++p;
        }
        for (; p + 4u <= s_end; p += 4u) {
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, p >> 2);
            enter_page(base_slot >> kKvPageShift);
            attend_4_kv_slots_pair_q_bms<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
        }
        while (p < s_end) {
            const uint32_t slot = map_kv_slot(kv_pt, p);
            enter_page(slot >> kKvPageShift);
            attend_1_kv_slot_pair_q_bms<KFmt, VFmt>(
                slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
            ++p;
        }
    } else {
        const uint32_t b_chunk = (n_sel + splits_eff - 1u) / splits_eff;
        const uint32_t b_begin = min(n_sel, split * b_chunk);
        const uint32_t b_end   = min(n_sel, b_begin + b_chunk);
        for (uint32_t bi = b_begin; bi < b_end; ++bi) {
            const uint32_t blk = uint32_t(selected_blocks[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            enter_page(base_slot >> kKvPageShift);
            attend_4_kv_slots_pair_q_bms<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
        }
        if (split == 0u && n_tail > 0u) {
            const uint32_t tail_base = n_vis_blocks << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                const uint32_t slot = map_kv_slot(kv_pt, tail_base + r);
                enter_page(slot >> kKvPageShift);
                attend_1_kv_slot_pair_q_bms<KFmt, VFmt>(
                    slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                    m0, l0, wp0, acc0, m1, l1, wp1, acc1);
            }
        }
    }
    flush_page();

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

// 1 wave32 per Q head -> reduces partials, applies optional in-register inverse FWHT-256,
// multiplies by sigmoid(gate), writes out + optional bit-exact BlockQ8_1.
__global__ __launch_bounds__(32)
void qsa_decode_attn_reduce_transform_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ gate,
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_count,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    __half* __restrict__ out_f16_opt,
    int splits,
    int apply_hadamard) {
    const int qh = int(blockIdx.x);
    if (qh >= kQsaNumHeads) return;
    const int lane = int(threadIdx.x & 31u);
    const int d0 = lane * 8;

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

    constexpr size_t part_stride = size_t(kQsaHeadDim + 2);
    const float* __restrict__ base = partials + size_t(qh) * size_t(splits) * part_stride;

    float m_max = -INFINITY;
    for (uint32_t s = 0u; s < splits_eff; ++s) {
        const float ms = base[size_t(s) * part_stride];
        if (ms > m_max) m_max = ms;
    }

    float l_sum = 0.0f;
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t s = 0u; s < splits_eff; ++s) {
        const float* ps = base + size_t(s) * part_stride;
        const float ms = ps[0];
        const float ls = ps[1];
        if (ls > 0.0f && isfinite(ms)) {
            const float wt = expf(ms - m_max);
            l_sum += ls * wt;
            const float4 pa = *reinterpret_cast<const float4*>(ps + 2 + d0);
            const float4 pb = *reinterpret_cast<const float4*>(ps + 2 + d0 + 4);
            o[0] = fmaf(pa.x, wt, o[0]); o[1] = fmaf(pa.y, wt, o[1]);
            o[2] = fmaf(pa.z, wt, o[2]); o[3] = fmaf(pa.w, wt, o[3]);
            o[4] = fmaf(pb.x, wt, o[4]); o[5] = fmaf(pb.y, wt, o[5]);
            o[6] = fmaf(pb.z, wt, o[6]); o[7] = fmaf(pb.w, wt, o[7]);
        }
    }

    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] *= inv;
    if (apply_hadamard) {
        fwht_256_wave32_contiguous(o, lane);
    }
    if (gate) {
        const float* g = gate + size_t(qh) * kQsaHeadDim + d0;
        const float4 ga = *reinterpret_cast<const float4*>(g);
        const float4 gb = *reinterpret_cast<const float4*>(g + 4);
        o[0] *= sigmoid_f32(ga.x); o[1] *= sigmoid_f32(ga.y);
        o[2] *= sigmoid_f32(ga.z); o[3] *= sigmoid_f32(ga.w);
        o[4] *= sigmoid_f32(gb.x); o[5] *= sigmoid_f32(gb.y);
        o[6] *= sigmoid_f32(gb.z); o[7] *= sigmoid_f32(gb.w);
    }

    float* __restrict__ dst = out + size_t(qh) * kQsaHeadDim + d0;
    *reinterpret_cast<float4*>(dst)     = make_float4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(o[4], o[5], o[6], o[7]);
    if (out_q8_opt) {
        emit_head256_q8_1_contig8(o, lane, out_q8_opt + size_t(qh) * (kQsaHeadDim / 32));
    }
    if (out_f16_opt) {
        emit_head256_f16_contig8(o, lane, out_f16_opt + size_t(qh) * kQsaHeadDim);
    }
}

// Single-launch zero-workspace fallback for qsa_decode_attn(splits == 1) when kv_transform != none.
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(128)
void qsa_decode_attn_single_transform_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint16_t* __restrict__ bms_mu_k,
    const uint16_t* __restrict__ bms_mu_v,
    const uint8_t* __restrict__ bms_sealed,
    const uint32_t* __restrict__ device_pos,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_count,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8_opt,
    __half* __restrict__ out_f16_opt,
    int apply_hadamard) {
    const int kh   = int(blockIdx.x); // 0..1
    const int lane = int(threadIdx.x & 31u);
    const int wave = int(threadIdx.x >> 5); // 0..3
    const int qh0  = kh * kQsaGqaRatio + wave * 2;

    const uint32_t pos          = device_pos[0];
    const uint32_t seq_len      = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail       = seq_len & 3u;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));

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

    const bool has_bms = (bms_sealed != nullptr && bms_mu_k != nullptr && bms_mu_v != nullptr);
    uint32_t cur_page = 0xFFFFFFFFu;
    float bias0 = 0.0f, bias1 = 0.0f;
    float wp0 = 0.0f, wp1 = 0.0f;

    auto flush_page = [&]() {
        if (cur_page != 0xFFFFFFFFu) {
            const size_t meta_idx = size_t(cur_page) * kQsaNumKvHeads + size_t(kh);
            float mv[8];
            kv_xform_load_mu_contig_d256(bms_mu_v + meta_idx * kQsaHeadDim, lane, mv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = fmaf(wp0, mv[i], acc0[i]);
                acc1[i] = fmaf(wp1, mv[i], acc1[i]);
            }
            cur_page = 0xFFFFFFFFu;
            bias0 = 0.0f; bias1 = 0.0f;
            wp0 = 0.0f; wp1 = 0.0f;
        }
    };
    auto enter_page = [&](uint32_t phys_page) {
        if (!has_bms || phys_page == cur_page) return;
        flush_page();
        const size_t meta_idx = size_t(phys_page) * kQsaNumKvHeads + size_t(kh);
        if (bms_sealed[meta_idx] != 0u) {
            float mk[8];
            kv_xform_load_mu_contig_d256(bms_mu_k + meta_idx * kQsaHeadDim, lane, mk);
            float b0 = 0.0f, b1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                b0 = fmaf(q0[i], mk[i], b0);
                b1 = fmaf(q1[i], mk[i], b1);
            }
            bias0 = wave_sum(b0);
            bias1 = wave_sum(b1);
            cur_page = phys_page;
            wp0 = 0.0f; wp1 = 0.0f;
        }
    };

    if (!use_sparse) {
        uint32_t p = 0u;
        for (; p + 4u <= seq_len; p += 4u) {
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, p >> 2);
            enter_page(base_slot >> kKvPageShift);
            attend_4_kv_slots_pair_q_bms<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
        }
        while (p < seq_len) {
            const uint32_t slot = map_kv_slot(kv_pt, p);
            enter_page(slot >> kKvPageShift);
            attend_1_kv_slot_pair_q_bms<KFmt, VFmt>(
                slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
            ++p;
        }
    } else {
        const uint32_t n_sel = selected_count
            ? min(selected_count[0], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        for (uint32_t bi = 0u; bi < n_sel; ++bi) {
            const uint32_t blk = uint32_t(selected_blocks[bi]);
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, blk);
            enter_page(base_slot >> kKvPageShift);
            attend_4_kv_slots_pair_q_bms<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
        }
        const uint32_t tail_base = n_vis_blocks << 2;
        for (uint32_t r = 0u; r < n_tail; ++r) {
            const uint32_t slot = map_kv_slot(kv_pt, tail_base + r);
            enter_page(slot >> kKvPageShift);
            attend_1_kv_slot_pair_q_bms<KFmt, VFmt>(
                slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
        }
    }
    flush_page();

    auto finalize_head = [&](int qh, float l_val, float acc_v[8]) {
        const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_v[i] *= inv;
        if (apply_hadamard) {
            fwht_256_wave32_contiguous(acc_v, lane);
        }
        write_gated_out_one_with_q8(out, gate, out_q8_opt, qh, lane, 1.0f, acc_v, out_f16_opt);
    };
    finalize_head(qh0, l0, acc0);
    finalize_head(qh0 + 1, l1, acc1);
}

// ============================================================================
// 5. Prefill Attention:
//    - Dense f16/quant (gfx11 + gfx12): FlashAttention-2 M=32, BN=64, 8-Wave Dual-Half WMMA
//      with zero-workspace per-(tok, head) interleaved [qhi|qlo] staging in `out`!
//    - Sparse QSA (pos >= 2051, gfx11 + gfx12): GQA-8 KV-Shared Dual-Half WMMA
//      supporting {f16, q8_0, q4_0} x {f16, q8_0, q4_0} + optional Hadamard / BMS!
//    - Fallback (f32 KV or non-WMMA arch): 4-Wave 2Q/Wave 4-Key-Prefetch Wave32 GQA.
// ============================================================================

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

#if G4_DEVICE_WMMA_ANY
// Loads exact-integer FP16 WMMA fragment for Q8_0 (int8 in [-127,127]) or Q4_0 (int4 in [-8,7]).
// Every integer in [-127,127] is represented with ZERO rounding error in FP16; block scale is
// applied in FP32 outside the WMMA accumulation for exact FP32 parity (< 1e-6 vs CPU ref!).
template <KvFormat Fmt>
__device__ __forceinline__ typename ActiveWmma::Frag load_kv_wmma_int_frag(
    const unsigned char* __restrict__ row,
    int kk,
    int k_off) {
    using Wmma = ActiveWmma;
    using Frag = typename Wmma::Frag;
    if constexpr (Fmt == KvFormat::f16) {
        return Wmma::load_frag(reinterpret_cast<const _Float16*>(row) + kk + k_off);
    } else if constexpr (Fmt == KvFormat::q8_0) {
        Frag f{};
        if constexpr (Wmma::kFragElems == 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(row + kk + k_off);
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            #pragma unroll
            for (int i = 0; i < 16; ++i) f[i] = _Float16(float(q[i]));
        } else {
            const uint2 raw = *reinterpret_cast<const uint2*>(row + kk + k_off);
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = _Float16(float(q[i]));
        }
        return f;
    } else { // KvFormat::q4_0
        Frag f{};
        if constexpr (Wmma::kFragElems == 16) {
            const uint2 raw = *reinterpret_cast<const uint2*>(row + ((kk + k_off) >> 1));
            const uint32_t u0 = raw.x;
            const uint32_t u1 = raw.y;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                f[i]     = _Float16(float(int((u0 >> (i * 4)) & 0xFu) - 8));
                f[i + 8] = _Float16(float(int((u1 >> (i * 4)) & 0xFu) - 8));
            }
        } else {
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(row + ((kk + k_off) >> 1));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                f[i] = _Float16(float(int((u0 >> (i * 4)) & 0xFu) - 8));
            }
        }
        return f;
    }
}


template <KvFormat Fmt, bool ApplyScale>
__device__ __forceinline__ void load_kv_8_as_f16(
    const unsigned char* __restrict__ row,
    int col_off,
    _Float16 out[8]) {
    if constexpr (Fmt == KvFormat::f16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const _Float16*>(row) + col_off);
        __builtin_memcpy(out, &raw, sizeof(raw));
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const uint2 raw = *reinterpret_cast<const uint2*>(row + col_off);
        const int8_t* qv = reinterpret_cast<const int8_t*>(&raw);
        if constexpr (ApplyScale) {
            const float sc = __half2float(
                reinterpret_cast<const __half*>(row + kQsaHeadDim)[col_off >> 5]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = _Float16(float(qv[i]) * sc);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = _Float16(float(qv[i]));
        }
    } else { // KvFormat::q4_0
        const uint32_t u = *reinterpret_cast<const uint32_t*>(row + (col_off >> 1));
        if constexpr (ApplyScale) {
            const float sc = __half2float(
                reinterpret_cast<const __half*>(row + (kQsaHeadDim >> 1))[col_off >> 5]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = _Float16(float(int((u >> (i * 4)) & 0xFu) - 8) * sc);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = _Float16(float(int((u >> (i * 4)) & 0xFu) - 8));
        }
    }
}

__device__ __forceinline__ void make_scaled_p_frag_dual(
    const float* __restrict__ p_src,
    const float* __restrict__ vs_src,
    int lane,
    typename ActiveWmma::Frag& ph,
    typename ActiveWmma::Frag& pl) {
    constexpr float kScale = 2048.0f;
    if constexpr (ActiveWmma::kFragElems == 16) {
        const int half_w = lane >> 4;
        const int i0 = half_w * 8;
        _Float16 h8[8], l8[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float pv = p_src[i0 + i] * vs_src[i0 + i];
            const _Float16 h = _Float16(pv);
            h8[i] = h;
            l8[i] = _Float16((pv - float(h)) * kScale);
        }
        uint32_t hu[4], lu[4], phu[4], plu[4];
        __builtin_memcpy(hu, h8, 16);
        __builtin_memcpy(lu, l8, 16);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            phu[w] = __shfl_xor(hu[w], 16, 32);
            plu[w] = __shfl_xor(lu[w], 16, 32);
        }
        uint32_t ph_all[8], pl_all[8];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            ph_all[w]     = (half_w == 0) ? hu[w]  : phu[w];
            ph_all[w + 4] = (half_w == 0) ? phu[w] : hu[w];
            pl_all[w]     = (half_w == 0) ? lu[w]  : plu[w];
            pl_all[w + 4] = (half_w == 0) ? plu[w] : lu[w];
        }
        __builtin_memcpy(&ph, ph_all, 32);
        __builtin_memcpy(&pl, pl_all, 32);
    } else {
        (void)lane;
        #pragma unroll
        for (int i = 0; i < ActiveWmma::kFragElems; ++i) {
            const float pv = p_src[i] * vs_src[i];
            const _Float16 h = _Float16(pv);
            ph[i] = h;
            pl[i] = _Float16((pv - float(h)) * kScale);
        }
    }
}

__device__ __forceinline__ float dot_q_mu_contig_wave32(
    const float* __restrict__ qp,
    float2 m0, float2 m1, float2 m2, float2 m3) {
    const float4 qa = *reinterpret_cast<const float4*>(qp);
    const float4 qb = *reinterpret_cast<const float4*>(qp + 4);
    float bd = 0.0f;
    bd = fmaf(qa.x * kQsaAttnScale, m0.x, bd);
    bd = fmaf(qa.y * kQsaAttnScale, m0.y, bd);
    bd = fmaf(qa.z * kQsaAttnScale, m1.x, bd);
    bd = fmaf(qa.w * kQsaAttnScale, m1.y, bd);
    bd = fmaf(qb.x * kQsaAttnScale, m2.x, bd);
    bd = fmaf(qb.y * kQsaAttnScale, m2.y, bd);
    bd = fmaf(qb.z * kQsaAttnScale, m3.x, bd);
    bd = fmaf(qb.w * kQsaAttnScale, m3.y, bd);
    return wave_sum(bd);
}
#endif

// FlashAttention-2 M=32, BN=64, 8-Wave Dual-Half WMMA Dense Causal Prefill Kernel for
// Quantized KV ({f16, q8_0, q4_0} x {f16, q8_0, q4_0}) + Optional BMS + Optional Inverse FWHT-256!
// Scale-factored exact-integer WMMA preserves full FP32 accuracy (< 1e-6 vs exact KV CPU ref)
// while reusing the exact 18.5 KiB LDS footprint via union for 2-half inverse FWHT epilogue.
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(256)
void qsa_prefill_attn_wmma_dense_quant_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint16_t* __restrict__ bms_mu_k,
    const uint16_t* __restrict__ bms_mu_v,
    const uint8_t* __restrict__ bms_sealed,
    uint32_t start_pos,
    uint32_t tok_offset,
    uint32_t tok_count,
    float* __restrict__ out,
    int pre_split_in_out,
    int apply_hadamard) {
#if G4_DEVICE_WMMA_ANY
    using Wmma = ActiveWmma;
    using Frag = typename Wmma::Frag;

    constexpr int kRows = 32;  // 4 query tokens x 8 GQA heads
    constexpr int kBN   = 64;  // 1 physical 64-token KV page
    constexpr int kPS   = 72;  // 64 + 8 halves = 144 B (16B aligned, bank-conflict-free)
    constexpr float kScale    = 2048.0f;
    constexpr float kInvScale = 1.0f / 2048.0f;

    __shared__ alignas(16) union {
        struct {
            alignas(16) union {
                struct {
                    alignas(16) _Float16 phi[kRows * kPS]; // 4,608 B
                    alignas(16) _Float16 plo[kRows * kPS]; // 4,608 B
                } f16p;
                float p_f32[kRows * kBN];      // 8,192 B (for exact scale-factored Q8_0/Q4_0 V!)
            } p;
            alignas(16) union {
                float    scores[kRows * kPS];  // 9,216 B
                alignas(16) _Float16 vpanel[64 * kPS];     // 9,216 B (also 64x64 kpanel in Stage 1!)
            } sv;
        } attn;
        float out_half[16][kQsaHeadDim]; // 16,384 B <= 18,432 B
    } u_lds;
    __shared__ float s_max[kRows];
    __shared__ float s_den[kRows];
    __shared__ float s_alpha[kRows];
    __shared__ float s_bias[kRows];
    __shared__ float s_wpage[kRows];
    __shared__ float s_vs[2][kBN]; // 512 B: per-key K scales (Stage 1) and V scales (Stage 3)

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int wave  = tid >> 5;   // 0..7
    const int q_grp = wave >> 2;  // 0 (rows 0..15) or 1 (rows 16..31)
    const int w4    = wave & 3;   // 0..3
    const int col16 = Wmma::c_col(lane);
    const int k_off = Wmma::k_offset(lane);
    const int kh    = int(blockIdx.y); // 0..1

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

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * k_row_bytes;
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * v_row_bytes;
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;
    const bool has_bms = (bms_sealed != nullptr && bms_mu_k != nullptr && bms_mu_v != nullptr);

    WmmaFloat8 output[4]{};
    const int v_kloc = tid >> 3; // 0..31
    const int v_c8   = tid & 7;  // 0..7
    const int vp_row = w4 * 16 + col16;
    const int p_row  = q_grp * 16 + col16;

    auto load_q_dual_frag = [&](int kk, Frag& ah, Frag& al) {
        if (!q_ok) {
            ah = Wmma::zero_frag();
            al = Wmma::zero_frag();
            return;
        }
        if (pre_split_in_out) {
            ah = Wmma::load_frag(qh_row + kk + k_off);
            al = Wmma::load_frag(ql_row + kk + k_off);
        } else {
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
    };

    for (uint32_t k0 = 0u; k0 < n_total; k0 += uint32_t(kBN)) {
        const uint32_t phys_page = kv_pt ? uint32_t(kv_pt[k0 >> kKvPageShift]) : (k0 >> kKvPageShift);
        const uint32_t page_base = phys_page << kKvPageShift;
        const size_t meta_idx    = size_t(phys_page) * kQsaNumKvHeads + size_t(kh);
        const bool is_sealed     = has_bms && (bms_sealed[meta_idx] != 0u);

        // Optional exact FP32 BMS Key page bias (32 rows / 8 waves = 4 rows/wave).
        if (is_sealed) {
            const uint4 u = reinterpret_cast<const uint4*>(bms_mu_k + meta_idx * kQsaHeadDim)[lane];
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const float2 m0 = __half22float2(h2[0]);
            const float2 m1 = __half22float2(h2[1]);
            const float2 m2 = __half22float2(h2[2]);
            const float2 m3 = __half22float2(h2[3]);
            for (int r = wave; r < kRows; r += 8) {
                const uint32_t r_lt = ltok0 + uint32_t(r >> 3);
                float bd = 0.0f;
                if (r_lt < tok_count) {
                    const int r_qh = kh * kQsaGqaRatio + (r & 7);
                    const float* qp = q + ((size_t(tok_offset + r_lt) * kQsaNumHeads + size_t(r_qh)) * kQsaHeadDim) + lane * 8;
                    bd = dot_q_mu_contig_wave32(qp, m0, m1, m2, m3);
                }
                if (lane == 0) s_bias[r] = bd;
            }
            __syncthreads();
        }

        // ---- Stage 1: QK^T (coalesced 4-part kpanel for Q8_0/Q4_0 -> 4x less K dequant!) ----
        {
            WmmaFloat8 hi{}, lo{};
            const int key_idx = w4 * 16 + col16;
            const uint32_t gk = k0 + uint32_t(key_idx);
            const bool res    = (gk < n_total);

            if constexpr (KFmt == KvFormat::f16) {
                const unsigned char* __restrict__ k_row = base_k + size_t(page_base + uint32_t(key_idx)) * k_tok_bytes;
                #pragma nounroll
                for (int kk = 0; kk < kQsaHeadDim; kk += 16) {
                    Frag ah{}, al{};
                    load_q_dual_frag(kk, ah, al);
                    const Frag b = res ? load_kv_wmma_int_frag<KFmt>(k_row, kk, k_off) : Wmma::zero_frag();
                    hi = Wmma::mma(ah, b, hi);
                    lo = Wmma::mma(al, b, lo);
                }
            } else {
                constexpr size_t k_scale_off = (KFmt == KvFormat::q8_0) ? size_t(kQsaHeadDim) : size_t(kQsaHeadDim >> 1);
                const int c0 = v_c8 * 8;
                #pragma nounroll
                for (int part = 0; part < 4; ++part) {
                    const int d_base = part * 64;
                    if (tid < kBN) {
                        if (k0 + uint32_t(tid) < n_total) {
                            const unsigned char* __restrict__ kr = base_k + size_t(page_base + uint32_t(tid)) * k_tok_bytes;
                            const __half* sp = reinterpret_cast<const __half*>(kr + k_scale_off);
                            s_vs[0][tid] = __half2float(sp[part * 2 + 0]);
                            s_vs[1][tid] = __half2float(sp[part * 2 + 1]);
                        } else {
                            s_vs[0][tid] = 0.0f;
                            s_vs[1][tid] = 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const int key = step * 32 + v_kloc;
                        _Float16 kh8[8] = {
                            _Float16(0), _Float16(0), _Float16(0), _Float16(0),
                            _Float16(0), _Float16(0), _Float16(0), _Float16(0)
                        };
                        if (k0 + uint32_t(key) < n_total) {
                            load_kv_8_as_f16<KFmt, false>(
                                base_k + size_t(page_base + uint32_t(key)) * k_tok_bytes, d_base + c0, kh8);
                        }
                        *reinterpret_cast<uint4*>(u_lds.attn.sv.vpanel + key * kPS + c0) =
                            *reinterpret_cast<const uint4*>(kh8);
                    }
                    __syncthreads();

                    #pragma unroll
                    for (int sub_blk = 0; sub_blk < 2; ++sub_blk) {
                        WmmaFloat8 bhi{}, blo{};
                        const float ks = s_vs[sub_blk][key_idx];
                        #pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int kk = d_base + sub_blk * 32 + sub * 16;
                            const int k_lds_off = sub_blk * 32 + sub * 16;
                            Frag ah{}, al{};
                            load_q_dual_frag(kk, ah, al);
                            const Frag b = Wmma::load_frag(u_lds.attn.sv.vpanel + key_idx * kPS + k_lds_off + k_off);
                            bhi = Wmma::mma(ah, b, bhi);
                            blo = Wmma::mma(al, b, blo);
                        }
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            hi[g] = fmaf(bhi[g], ks, hi[g]);
                            lo[g] = fmaf(blo[g], ks, lo[g]);
                        }
                    }
                    __syncthreads();
                }
            }

            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = q_grp * 16 + Wmma::c_row(lane, g);
                const uint32_t lt   = ltok0 + uint32_t(row >> 3);
                const uint32_t rend = (lt < tok_count) ? (start_pos + tok_offset + lt + 1u) : 0u;
                const float raw_sc = (hi[g] + lo[g] * kInvScale) + (is_sealed ? s_bias[row] : 0.0f);
                u_lds.attn.sv.scores[row * kPS + key_idx] = (gk < rend) ? raw_sc : -INFINITY;
            }
        }
        __syncthreads();

        // ---- Stage 2: 8-Wave Online Softmax (records exact W_p = sm for BMS!) ----
        for (int row = wave; row < kRows; row += 8) {
            const float x  = u_lds.attn.sv.scores[row * kPS + lane];
            const float y  = u_lds.attn.sv.scores[row * kPS + lane + 32];
            const float om = s_max[row];
            const float nm = fmaxf(om, wave_max(fmaxf(x, y)));
            const float sc = (om == -INFINITY) ? 0.0f : expf(om - nm);
            const float px = (x == -INFINITY) ? 0.0f : expf(x - nm);
            const float py = (y == -INFINITY) ? 0.0f : expf(y - nm);
            if constexpr (VFmt == KvFormat::f16) {
                const _Float16 hx = _Float16(px);
                const _Float16 hy = _Float16(py);
                u_lds.attn.p.f16p.phi[row * kPS + lane]      = hx;
                u_lds.attn.p.f16p.phi[row * kPS + lane + 32] = hy;
                u_lds.attn.p.f16p.plo[row * kPS + lane]      = _Float16((px - float(hx)) * kScale);
                u_lds.attn.p.f16p.plo[row * kPS + lane + 32] = _Float16((py - float(hy)) * kScale);
            } else {
                u_lds.attn.p.p_f32[row * kBN + lane]      = px;
                u_lds.attn.p.p_f32[row * kBN + lane + 32] = py;
            }
            const float sm = wave_sum(px + py);
            if (lane == 0) {
                s_max[row]   = nm;
                s_den[row]   = s_den[row] * sc + sm;
                s_alpha[row] = sc;
                s_wpage[row] = sm;
            }
        }
        __syncthreads();

        // ---- Stage 3: P * V (exact scale-factored integer WMMA for Q8_0/Q4_0 + W_p * mu_v!) ----
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int col_base = part * 64;
            const int c0 = v_c8 * 8;
            if constexpr (VFmt != KvFormat::f16) {
                if (tid < kBN) {
                    constexpr size_t v_scale_off = (VFmt == KvFormat::q8_0) ? size_t(kQsaHeadDim) : size_t(kQsaHeadDim >> 1);
                    if (k0 + uint32_t(tid) < n_total) {
                        const unsigned char* __restrict__ v_row =
                            base_v + size_t(page_base + uint32_t(tid)) * v_tok_bytes;
                        const __half* sp = reinterpret_cast<const __half*>(v_row + v_scale_off);
                        s_vs[0][tid] = __half2float(sp[part * 2 + 0]);
                        s_vs[1][tid] = __half2float(sp[part * 2 + 1]);
                    } else {
                        s_vs[0][tid] = 0.0f;
                        s_vs[1][tid] = 0.0f;
                    }
                }
            }
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int key = step * 32 + v_kloc;
                _Float16 vh[8] = {
                    _Float16(0), _Float16(0), _Float16(0), _Float16(0),
                    _Float16(0), _Float16(0), _Float16(0), _Float16(0)
                };
                if (k0 + uint32_t(key) < n_total) {
                    load_kv_8_as_f16<VFmt, false>(
                        base_v + size_t(page_base + uint32_t(key)) * v_tok_bytes, col_base + c0, vh);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u_lds.attn.sv.vpanel[(c0 + i) * kPS + key] = vh[i];
                }
            }
            __syncthreads();

            WmmaFloat8 hi{}, lo{};
            const int v_blk_local = w4 >> 1; // 0 for cols 0..31, 1 for cols 32..63
            #pragma nounroll
            for (int kk = 0; kk < kBN; kk += 16) {
                const Frag vb = Wmma::load_frag(u_lds.attn.sv.vpanel + vp_row * kPS + kk + k_off);
                if constexpr (VFmt == KvFormat::f16) {
                    hi = Wmma::mma(Wmma::load_frag(u_lds.attn.p.f16p.phi + p_row * kPS + kk + k_off), vb, hi);
                    lo = Wmma::mma(Wmma::load_frag(u_lds.attn.p.f16p.plo + p_row * kPS + kk + k_off), vb, lo);
                } else {
                    Frag ph{}, pl{};
                    make_scaled_p_frag_dual(
                        u_lds.attn.p.p_f32 + p_row * kBN + kk + k_off,
                        s_vs[v_blk_local] + kk + k_off,
                        lane, ph, pl);
                    hi = Wmma::mma(ph, vb, hi);
                    lo = Wmma::mma(pl, vb, lo);
                }
            }

            const float mu_v_c = is_sealed
                ? __half2float(reinterpret_cast<const __half*>(bms_mu_v + meta_idx * kQsaHeadDim)[col_base + vp_row])
                : 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = q_grp * 16 + Wmma::c_row(lane, g);
                float o_val = output[part][g] * s_alpha[row] + (hi[g] + lo[g] * kInvScale);
                if (is_sealed) {
                    o_val = fmaf(s_wpage[row], mu_v_c, o_val);
                }
                output[part][g] = o_val;
            }
            __syncthreads();
        }
    }

    // ---- Epilogue: Normalize + Optional 2-Half Inverse FWHT-256 + * sigmoid(gate) + Store ----
    if (!apply_hadamard) {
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
    } else {
        // 2-half pass reusing u_lds.out_half[16][256] (16 KiB <= 18.5 KiB -> 0 extra LDS!).
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            if (q_grp == half_idx) {
                #pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const int col = part * 64 + w4 * 16 + col16;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int local_r = Wmma::c_row(lane, g);
                        const int row = half_idx * 16 + local_r;
                        const float den = s_den[row];
                        u_lds.out_half[local_r][col] = (den > 0.0f) ? (output[part][g] / den) : 0.0f;
                    }
                }
            }
            __syncthreads();

            for (int local_r = wave; local_r < 16; local_r += 8) {
                const int row = half_idx * 16 + local_r;
                const uint32_t lt = ltok0 + uint32_t(row >> 3);
                if (lt >= tok_count) continue;
                const uint32_t gt = tok_offset + lt;
                const int qh = kh * kQsaGqaRatio + (row & 7);
                const int d0 = lane * 8;
                float o[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o[i] = u_lds.out_half[local_r][d0 + i];
                fwht_256_wave32_contiguous(o, lane);

                const size_t row_off = (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim + size_t(d0);
                if (gate) {
                    const float4 ga = *reinterpret_cast<const float4*>(gate + row_off);
                    const float4 gb = *reinterpret_cast<const float4*>(gate + row_off + 4);
                    o[0] *= sigmoid_f32(ga.x); o[1] *= sigmoid_f32(ga.y);
                    o[2] *= sigmoid_f32(ga.z); o[3] *= sigmoid_f32(ga.w);
                    o[4] *= sigmoid_f32(gb.x); o[5] *= sigmoid_f32(gb.y);
                    o[6] *= sigmoid_f32(gb.z); o[7] *= sigmoid_f32(gb.w);
                }
                *reinterpret_cast<float4*>(out + row_off)     = make_float4(o[0], o[1], o[2], o[3]);
                *reinterpret_cast<float4*>(out + row_off + 4) = make_float4(o[4], o[5], o[6], o[7]);
            }
            __syncthreads();
        }
    }
#else
    (void)q; (void)gate; (void)cache_k; (void)cache_v; (void)kv_pt;
    (void)bms_mu_k; (void)bms_mu_v; (void)bms_sealed;
    (void)start_pos; (void)tok_offset; (void)tok_count; (void)out;
    (void)pre_split_in_out; (void)apply_hadamard;
#endif
}

template <bool HasBms, int Rows>
struct SparseBmsLds {
    uint8_t dummy;
};

template <int Rows>
struct SparseBmsLds<true, Rows> {
    uint32_t blk_page[16];
    uint8_t  blk_sealed[16];
    float    blk_bias[Rows][16];
    float    blk_w[Rows][16];
};

#if G4_DEVICE_WMMA_ANY
// Exclusive integer scan across a wave32 CTA. The caller supplies per-wave
// scratch and synchronizes before reusing it.
__device__ __forceinline__ uint32_t sparse_wmma_block_prefix(uint32_t count, int tid,
                                                             uint32_t* wave_counts) {
    const int lane = tid & 31;
    const int wave = tid >> 5;
    uint32_t inclusive = count;
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t previous = __shfl_up(inclusive, offset, 32);
        if (lane >= offset) inclusive += previous;
    }
    if (lane == 31) wave_counts[wave] = inclusive;
    __syncthreads();
    uint32_t prefix = inclusive - count;
    for (int w = 0; w < wave; ++w) prefix += wave_counts[w];
    return prefix;
}
#endif

// 2-Token Packed Union (M=16 = 2 tokens x 8 GQA heads), BN=64, 4-Wave (128 threads),
// Direct-K (0 extra barriers in QK^T), Dual-Half Q + DirectScaleV, Pre-Split Q in `out`,
// 0 spills, 0 scratch. Used for quantized K (q8_0/q4_0) and BMS transforms.
template <KvFormat KFmt, KvFormat VFmt, bool HasBms>
__global__ __launch_bounds__(128)
void qsa_prefill_attn_wmma_sparse_2tok_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint16_t* __restrict__ bms_mu_k,
    const uint16_t* __restrict__ bms_mu_v,
    const uint8_t* __restrict__ bms_sealed,
    uint32_t start_pos,
    uint32_t tok_offset,
    uint32_t sparse_cnt,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    float* __restrict__ out,
    int apply_hadamard) {
#if G4_DEVICE_WMMA_ANY
    using Wmma = ActiveWmma;
    using Frag = typename Wmma::Frag;

    constexpr int kRows = 16;
    constexpr int kBN   = 64;
    constexpr int kPS   = 72;
    constexpr float kInvScale = 1.0f / 2048.0f;

    __shared__ alignas(16) union {
        struct {
            alignas(16) _Float16 phi[kRows * kPS];
            alignas(16) union {
                float    scores[kRows * kPS];
                alignas(16) _Float16 vpanel[64 * kPS];
                uint32_t ht[2048];
            } sv;
        } attn;
        float out_fwht[8][kQsaHeadDim];
    } u_lds;
    __shared__ uint32_t s_u_blk[1024];
    __shared__ uint32_t s_u_count;
    __shared__ uint32_t s_wave_counts[4];
    __shared__ uint32_t s_tail_slot[4];
    __shared__ uint8_t  s_tail_mask[4];
    __shared__ uint32_t s_n_tail_u;
    __shared__ uint32_t s_key_slot[kBN];
    __shared__ uint8_t  s_key_mask[kBN];
    __shared__ float    s_max[kRows];
    __shared__ float    s_den[kRows];
    __shared__ float    s_alpha[kRows];
    __shared__ SparseBmsLds<HasBms, kRows> s_bms;

    if constexpr (!HasBms) {
        (void)q; (void)bms_mu_k; (void)bms_mu_v; (void)bms_sealed;
    }

    const int tid   = int(threadIdx.x);
    const int lane  = tid & 31;
    const int wave  = tid >> 5;
    const int col16 = Wmma::c_col(lane);
    const int k_off = Wmma::k_offset(lane);
    const int kh    = int(blockIdx.y);

    const uint32_t ltok0 = blockIdx.x * 2u;
    if (ltok0 >= sparse_cnt) return;
    const bool has_tok1 = (ltok0 + 1u < sparse_cnt);
    const uint32_t tok0 = tok_offset + ltok0;
    const uint32_t tok1 = tok0 + 1u;

    const int32_t* __restrict__ sel0 = selected_blocks + size_t(tok0) * size_t(kQsaTopKBlocks);
    const uint32_t n_sel0 = selected_counts
        ? min(selected_counts[tok0], uint32_t(kQsaTopKBlocks))
        : uint32_t(kQsaTopKBlocks);
    const int32_t* __restrict__ sel1 = has_tok1
        ? (selected_blocks + size_t(tok1) * size_t(kQsaTopKBlocks))
        : nullptr;
    const uint32_t n_sel1 = has_tok1
        ? (selected_counts ? min(selected_counts[tok1], uint32_t(kQsaTopKBlocks)) : uint32_t(kQsaTopKBlocks))
        : 0u;

    if (has_tok1) {
        for (int i = tid; i < 2048; i += 128) u_lds.attn.sv.ht[i] = 0xFFFFFFFFu;
    }
    if (tid < kRows) {
        s_max[tid] = -INFINITY;
        s_den[tid] = 0.0f;
    }
    if (tid == 0) {
        s_u_count = n_sel0;
        const uint32_t pos0       = start_pos + tok0;
        const uint32_t seq0       = pos0 + 1u;
        const uint32_t n_tail0    = seq0 & 3u;
        const uint32_t tail_base0 = seq0 & ~3u;
        uint32_t n_tu = 0u;
        if (n_tail0 == 0u) {
            if (has_tok1) {
                s_tail_slot[0] = map_kv_slot(kv_pt, pos0 + 1u);
                s_tail_mask[0] = 2u;
                n_tu = 1u;
            }
        } else if (n_tail0 < 3u) {
            const uint8_t both = has_tok1 ? uint8_t(3u) : uint8_t(1u);
            for (uint32_t r = 0u; r < n_tail0; ++r) {
                s_tail_slot[r] = map_kv_slot(kv_pt, tail_base0 + r);
                s_tail_mask[r] = both;
            }
            n_tu = n_tail0;
            if (has_tok1) {
                s_tail_slot[n_tu] = map_kv_slot(kv_pt, tail_base0 + n_tail0);
                s_tail_mask[n_tu] = 2u;
                ++n_tu;
            }
        } else {
            for (uint32_t r = 0u; r < 3u; ++r) {
                s_tail_slot[r] = map_kv_slot(kv_pt, tail_base0 + r);
                s_tail_mask[r] = 1u;
            }
            n_tu = 3u;
        }
        s_n_tail_u = n_tu;
    }
    __syncthreads();

    for (uint32_t i = uint32_t(tid); i < n_sel0; i += 128u) {
        const uint32_t blk = uint32_t(sel0[i]);
        s_u_blk[i] = (blk << 2) | 1u;
        if (has_tok1) {
            uint32_t h = (blk * 2654435761u) & 2047u;
            const uint32_t entry = (blk << 10) | i;
            while (atomicCAS(&u_lds.attn.sv.ht[h], 0xFFFFFFFFu, entry) != 0xFFFFFFFFu) {
                h = (h + 1u) & 2047u;
            }
        }
    }
    __syncthreads();

    if (has_tok1) {
        // Append misses in the second query's selection order.
        constexpr int kBlocksPerThread = kQsaTopKBlocks / 128;
        constexpr uint32_t kNoBlock = 0xFFFFFFFFu;
        uint32_t missing[kBlocksPerThread];
        uint32_t count = 0u;
        #pragma unroll
        for (int r = 0; r < kBlocksPerThread; ++r) {
            const uint32_t i = uint32_t(tid * kBlocksPerThread + r);
            uint32_t miss = kNoBlock;
            if (i < n_sel1) {
                const uint32_t blk = uint32_t(sel1[i]);
                uint32_t h = (blk * 2654435761u) & 2047u;
                while (true) {
                    const uint32_t cur = u_lds.attn.sv.ht[h];
                    if (cur == kNoBlock) {
                        miss = blk;
                        break;
                    }
                    if ((cur >> 10) == blk) {
                        atomicOr(&s_u_blk[cur & 1023u], 2u);
                        break;
                    }
                    h = (h + 1u) & 2047u;
                }
            }
            missing[r] = miss;
            count += miss != kNoBlock;
        }
        uint32_t dst = n_sel0 + sparse_wmma_block_prefix(count, tid, s_wave_counts);
        #pragma unroll
        for (int r = 0; r < kBlocksPerThread; ++r) {
            if (missing[r] != kNoBlock) s_u_blk[dst++] = (missing[r] << 2) | 2u;
        }
        if (tid == 127) s_u_count = dst;
        __syncthreads();
    }

    const uint32_t u_count    = s_u_count;
    const uint32_t n_sel_keys = u_count * 4u;
    const uint32_t total_keys = n_sel_keys + s_n_tail_u;

    const uint32_t my_ltok = ltok0 + uint32_t(col16 >> 3);
    const int my_qh        = kh * kQsaGqaRatio + (col16 & 7);
    const bool q_ok        = (my_ltok < sparse_cnt);
    const size_t my_head_off = q_ok
        ? ((size_t(tok_offset + my_ltok) * kQsaNumHeads + size_t(my_qh)) * kQsaHeadDim)
        : 0u;
    const _Float16* __restrict__ qh_row = q_ok
        ? reinterpret_cast<const _Float16*>(out + my_head_off)
        : nullptr;
    const _Float16* __restrict__ ql_row = q_ok ? (qh_row + kQsaHeadDim) : nullptr;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * k_row_bytes;
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * v_row_bytes;
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    WmmaFloat8 output[4]{};
    const int v_kloc = tid >> 3;
    const int v_c8   = tid & 7;
    const int vp_row = wave * 16 + col16;

    for (uint32_t k0 = 0u; k0 < total_keys; k0 += uint32_t(kBN)) {
        const int tile_keys    = int(min(uint32_t(kBN), total_keys - k0));
        const int tile_k_iters = (tile_keys + 15) & ~15;
        const int n_blks       = (tile_keys + 3) >> 2;

        if (tid < kBN) {
            uint32_t slot = 0u;
            uint8_t  mask = 0u;
            if (tid < tile_keys) {
                const uint32_t g_key = k0 + uint32_t(tid);
                if (g_key < n_sel_keys) {
                    const uint32_t entry = s_u_blk[g_key >> 2];
                    const uint32_t blk   = entry >> 2;
                    slot = map_kv_block_base_slot(kv_pt, blk) + (g_key & 3u);
                    mask = uint8_t(entry & 3u);
                } else {
                    const uint32_t ti = g_key - n_sel_keys;
                    slot = s_tail_slot[ti];
                    mask = s_tail_mask[ti];
                }
                if constexpr (HasBms) {
                    if ((tid & 3) == 0) {
                        const int bl = tid >> 2;
                        const uint32_t ppage = slot >> kKvPageShift;
                        s_bms.blk_page[bl] = ppage;
                        s_bms.blk_sealed[bl] = (bms_sealed[size_t(ppage) * kQsaNumKvHeads + size_t(kh)] != 0u)
                            ? uint8_t(1u) : uint8_t(0u);
                    }
                }
            }
            s_key_slot[tid] = slot;
            s_key_mask[tid] = mask;
        }
        __syncthreads();

        if constexpr (HasBms) {
            const int active_rows = has_tok1 ? 16 : 8;
            for (int bl = wave; bl < n_blks; bl += 4) {
                if (!s_bms.blk_sealed[bl]) {
                    if (lane < kRows) s_bms.blk_bias[lane][bl] = 0.0f;
                } else {
                    const size_t meta_idx = size_t(s_bms.blk_page[bl]) * kQsaNumKvHeads + size_t(kh);
                    const uint4 u = reinterpret_cast<const uint4*>(bms_mu_k + meta_idx * kQsaHeadDim)[lane];
                    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
                    const float2 m0 = __half22float2(h2[0]);
                    const float2 m1 = __half22float2(h2[1]);
                    const float2 m2 = __half22float2(h2[2]);
                    const float2 m3 = __half22float2(h2[3]);
                    for (int r = 0; r < active_rows; ++r) {
                        const uint32_t r_tok = tok0 + uint32_t(r >> 3);
                        const int r_qh = kh * kQsaGqaRatio + (r & 7);
                        const float* qp = q + ((size_t(r_tok) * kQsaNumHeads + size_t(r_qh)) * kQsaHeadDim) + lane * 8;
                        const float bd = dot_q_mu_contig_wave32(qp, m0, m1, m2, m3);
                        if (lane == 0) s_bms.blk_bias[r][bl] = bd;
                    }
                }
            }
            __syncthreads();
        }

        // ---- Stage 1: Direct-K QK^T (zero barriers during kk loop!) ----
        {
            const int key_idx = wave * 16 + col16;
            const bool res    = (key_idx < tile_keys);
            if (wave * 16 < tile_keys) {
                WmmaFloat8 hi{}, lo{};
                const unsigned char* __restrict__ k_row = base_k + size_t(s_key_slot[key_idx]) * k_tok_bytes;

                if constexpr (KFmt == KvFormat::f16) {
                    #pragma nounroll
                    for (int kk = 0; kk < kQsaHeadDim; kk += 16) {
                        const Frag ah = q_ok ? Wmma::load_frag(qh_row + kk + k_off) : Wmma::zero_frag();
                        const Frag al = q_ok ? Wmma::load_frag(ql_row + kk + k_off) : Wmma::zero_frag();
                        const Frag b  = res  ? load_kv_wmma_int_frag<KFmt>(k_row, kk, k_off) : Wmma::zero_frag();
                        hi = Wmma::mma(ah, b, hi);
                        lo = Wmma::mma(al, b, lo);
                    }
                } else {
                    constexpr size_t k_scale_off = (KFmt == KvFormat::q8_0) ? size_t(kQsaHeadDim) : size_t(kQsaHeadDim >> 1);
                    #pragma nounroll
                    for (int blk = 0; blk < 8; ++blk) {
                        WmmaFloat8 bhi{}, blo{};
                        const float ks = res
                            ? __half2float(reinterpret_cast<const __half*>(k_row + k_scale_off)[blk])
                            : 0.0f;
                        #pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int kk = blk * 32 + sub * 16;
                            const Frag ah = q_ok ? Wmma::load_frag(qh_row + kk + k_off) : Wmma::zero_frag();
                            const Frag al = q_ok ? Wmma::load_frag(ql_row + kk + k_off) : Wmma::zero_frag();
                            const Frag b  = res  ? load_kv_wmma_int_frag<KFmt>(k_row, kk, k_off) : Wmma::zero_frag();
                            bhi = Wmma::mma(ah, b, bhi);
                            blo = Wmma::mma(al, b, blo);
                        }
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            hi[g] = fmaf(bhi[g], ks, hi[g]);
                            lo[g] = fmaf(blo[g], ks, lo[g]);
                        }
                    }
                }

                const uint8_t kmask = res ? s_key_mask[key_idx] : uint8_t(0u);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int row = Wmma::c_row(lane, g);
                    const uint8_t bit = (row < 8) ? uint8_t(1u) : uint8_t(2u);
                    float raw_sc = hi[g] + lo[g] * kInvScale;
                    if constexpr (HasBms) raw_sc += s_bms.blk_bias[row][key_idx >> 2];
                    u_lds.attn.sv.scores[row * kPS + key_idx] = ((kmask & bit) != 0u) ? raw_sc : -INFINITY;
                }
            } else {
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int row = Wmma::c_row(lane, g);
                    u_lds.attn.sv.scores[row * kPS + key_idx] = -INFINITY;
                }
            }
        }
        __syncthreads();

        // ---- Stage 2: 4-Wave Online Softmax ----
        for (int row = wave; row < kRows; row += 4) {
            const float x  = u_lds.attn.sv.scores[row * kPS + lane];
            const float y  = u_lds.attn.sv.scores[row * kPS + lane + 32];
            const float om = s_max[row];
            const float nm = fmaxf(om, wave_max(fmaxf(x, y)));
            const float sc = (om == -INFINITY) ? 0.0f : expf(om - nm);
            const float px = (x == -INFINITY) ? 0.0f : expf(x - nm);
            const float py = (y == -INFINITY) ? 0.0f : expf(y - nm);
            u_lds.attn.phi[row * kPS + lane]      = _Float16(px);
            u_lds.attn.phi[row * kPS + lane + 32] = _Float16(py);
            if constexpr (HasBms) {
                float wx = px + __shfl_xor(px, 1, 32);
                wx += __shfl_xor(wx, 2, 32);
                float wy = py + __shfl_xor(py, 1, 32);
                wy += __shfl_xor(wy, 2, 32);
                if ((lane & 3) == 0) {
                    s_bms.blk_w[row][lane >> 2]       = wx;
                    s_bms.blk_w[row][(lane >> 2) + 8] = wy;
                }
            }
            const float sm = wave_sum(px + py);
            if (lane == 0) {
                s_max[row]   = nm;
                s_den[row]   = s_den[row] * sc + sm;
                s_alpha[row] = sc;
            }
        }
        __syncthreads();

        // ---- Stage 3: P * V ----
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int col_base = part * 64;
            const int c0 = v_c8 * 8;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int key = step * 16 + v_kloc;
                _Float16 vh[8] = {
                    _Float16(0), _Float16(0), _Float16(0), _Float16(0),
                    _Float16(0), _Float16(0), _Float16(0), _Float16(0)
                };
                if (key < tile_keys) {
                    load_kv_8_as_f16<VFmt, true>(
                        base_v + size_t(s_key_slot[key]) * v_tok_bytes, col_base + c0, vh);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u_lds.attn.sv.vpanel[(c0 + i) * kPS + key] = vh[i];
                }
            }
            __syncthreads();

            WmmaFloat8 hi{};
            #pragma nounroll
            for (int kk = 0; kk < tile_k_iters; kk += 16) {
                const Frag vb = Wmma::load_frag(u_lds.attn.sv.vpanel + vp_row * kPS + kk + k_off);
                hi = Wmma::mma(Wmma::load_frag(u_lds.attn.phi + col16 * kPS + kk + k_off), vb, hi);
            }

            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = Wmma::c_row(lane, g);
                output[part][g] = output[part][g] * s_alpha[row] + hi[g];
            }
            if constexpr (HasBms) {
                for (int bl = 0; bl < n_blks; ++bl) {
                    if (s_bms.blk_sealed[bl]) {
                        const size_t meta_idx = size_t(s_bms.blk_page[bl]) * kQsaNumKvHeads + size_t(kh);
                        const float mv = __half2float(
                            reinterpret_cast<const __half*>(bms_mu_v + meta_idx * kQsaHeadDim)[col_base + vp_row]);
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            const int row = Wmma::c_row(lane, g);
                            output[part][g] = fmaf(s_bms.blk_w[row][bl], mv, output[part][g]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!apply_hadamard) {
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int col = part * 64 + vp_row;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = Wmma::c_row(lane, g);
                const uint32_t lt = ltok0 + uint32_t(row >> 3);
                if (lt >= sparse_cnt) continue;
                const uint32_t gt = tok_offset + lt;
                const int qh = kh * kQsaGqaRatio + (row & 7);
                const size_t idx = (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim + size_t(col);
                float res = (s_den[row] > 0.0f) ? (output[part][g] / s_den[row]) : 0.0f;
                if (gate) res *= sigmoid_f32(gate[idx]);
                out[idx] = res;
            }
        }
    } else {
        for (int tok_sub = 0; tok_sub < 2; ++tok_sub) {
            if (tok_sub == 1 && !has_tok1) break;
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                const int col = part * 64 + vp_row;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int row = Wmma::c_row(lane, g);
                    if ((row >> 3) == tok_sub) {
                        const float den = s_den[row];
                        u_lds.out_fwht[row & 7][col] = (den > 0.0f) ? (output[part][g] / den) : 0.0f;
                    }
                }
            }
            __syncthreads();
            const uint32_t gt = tok_offset + ltok0 + uint32_t(tok_sub);
            for (int r_loc = wave; r_loc < 8; r_loc += 4) {
                const int qh = kh * kQsaGqaRatio + r_loc;
                const int d0 = lane * 8;
                float o[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o[i] = u_lds.out_fwht[r_loc][d0 + i];
                fwht_256_wave32_contiguous(o, lane);
                const size_t row_off = (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim + size_t(d0);
                if (gate) {
                    const float4 ga = *reinterpret_cast<const float4*>(gate + row_off);
                    const float4 gb = *reinterpret_cast<const float4*>(gate + row_off + 4);
                    o[0] *= sigmoid_f32(ga.x); o[1] *= sigmoid_f32(ga.y);
                    o[2] *= sigmoid_f32(ga.z); o[3] *= sigmoid_f32(ga.w);
                    o[4] *= sigmoid_f32(gb.x); o[5] *= sigmoid_f32(gb.y);
                    o[6] *= sigmoid_f32(gb.z); o[7] *= sigmoid_f32(gb.w);
                }
                *reinterpret_cast<float4*>(out + row_off)     = make_float4(o[0], o[1], o[2], o[3]);
                *reinterpret_cast<float4*>(out + row_off + 4) = make_float4(o[4], o[5], o[6], o[7]);
            }
            __syncthreads();
        }
    }
#else
    (void)q; (void)gate; (void)cache_k; (void)cache_v; (void)kv_pt;
    (void)bms_mu_k; (void)bms_mu_v; (void)bms_sealed;
    (void)start_pos; (void)tok_offset; (void)sparse_cnt;
    (void)selected_blocks; (void)selected_counts;
    (void)out; (void)apply_hadamard;
#endif
}

// 4-Token Paired-Exclusive Union for FP16 Keys (M=32 = 4 tokens x 8 GQA heads), 8-Wave (256 threads):
//   - Phase 1 (SHARED blocks + tails, BN=64): both Q-groups share 100% of V staging.
//   - Phase 2 (ONLY0 || ONLY1 exclusive blocks, BN=32): Q-group 0 processes ONLY0 while
//     Q-group 1 simultaneously processes ONLY1 using dual vpanel2[2][64*40] inside the
//     exact same 16 KiB LDS union (0 extra LDS, eliminating 4-token union waste!).
// Dual-Half Q + DirectScaleV, Pre-Split Q in `out`, 0 spills, 0 scratch.
template <KvFormat VFmt>
__global__ __launch_bounds__(256)
void qsa_prefill_attn_wmma_sparse_4tok_f16k_kernel(
    const float* __restrict__ gate,
    const _Float16* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    uint32_t start_pos,
    uint32_t tok_offset,
    uint32_t sparse_cnt,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    float* __restrict__ out,
    int apply_hadamard) {
#if G4_DEVICE_WMMA_ANY
    using Wmma = ActiveWmma;
    using Frag = typename Wmma::Frag;

    constexpr int kRows = 32;
    constexpr int kBN   = 64;
    constexpr int kPS   = 72;
    constexpr int kBN2  = 32;
    constexpr int kPS2  = 40; // 32 + 8 halves = 80 B (16B aligned, bank-conflict-free)
    constexpr float kInvScale = 1.0f / 2048.0f;

    __shared__ alignas(16) union {
        struct {
            alignas(16) _Float16 phi[kRows * kPS];
            alignas(16) union {
                float    scores[kRows * kPS];
                alignas(16) _Float16 vpanel[64 * kPS];
                alignas(16) _Float16 vpanel2[2][64 * kPS2];
            } sv;
        } attn;
        uint32_t ht[4096];
        float out_half[16][kQsaHeadDim];
    } u_lds;
    __shared__ uint32_t s_u_blk[2048];
    __shared__ uint32_t s_u_count;
    __shared__ uint32_t s_cnt_sh;
    __shared__ uint32_t s_cnt_o0;
    __shared__ uint32_t s_wave_counts[8];
    __shared__ uint32_t s_tail_slot[8];
    __shared__ uint8_t  s_tail_mask[8];
    __shared__ uint32_t s_n_tail_u;
    __shared__ uint32_t s_key_slot[kBN];
    __shared__ uint8_t  s_key_mask[kBN];
    __shared__ float    s_max[kRows];
    __shared__ float    s_den[kRows];
    __shared__ float    s_alpha[kRows];

    const int tid   = int(threadIdx.x);
    const int lane  = tid & 31;
    const int wave  = tid >> 5;
    const int q_grp = wave >> 2;
    const int w4    = wave & 3;
    const int col16 = Wmma::c_col(lane);
    const int k_off = Wmma::k_offset(lane);
    const int kh    = int(blockIdx.y);

    const uint32_t ltok0 = blockIdx.x * 4u;
    if (ltok0 >= sparse_cnt) return;
    const uint32_t n_toks = min(4u, sparse_cnt - ltok0);
    const uint32_t tok0   = tok_offset + ltok0;

    const int32_t* __restrict__ sel0 = selected_blocks + size_t(tok0) * size_t(kQsaTopKBlocks);
    const uint32_t n_sel0 = selected_counts
        ? min(selected_counts[tok0], uint32_t(kQsaTopKBlocks))
        : uint32_t(kQsaTopKBlocks);

    if (n_toks > 1u) {
        for (int i = tid; i < 4096; i += 256) u_lds.ht[i] = 0xFFFFFFFFu;
    }
    if (tid < kRows) {
        s_max[tid] = -INFINITY;
        s_den[tid] = 0.0f;
    }
    if (tid == 0) {
        s_u_count = n_sel0;
        s_cnt_sh  = 0u;
        s_cnt_o0  = 0u;
        const uint32_t pos0 = start_pos + tok0;
        const uint32_t tb0  = (pos0 + 1u) & ~3u;
        for (int i = 0; i < 8; ++i) {
            s_tail_slot[i] = 0u;
            s_tail_mask[i] = 0u;
        }
        uint32_t len0 = 0u, len1 = 0u;
        for (uint32_t t = 0u; t < n_toks; ++t) {
            const uint32_t seq_t = pos0 + t + 1u;
            const uint32_t nt    = seq_t & 3u;
            if (nt == 0u) continue;
            const uint32_t tb = seq_t & ~3u;
            const uint32_t base_idx = (tb == tb0) ? 0u : 4u;
            if (tb == tb0) { if (nt > len0) len0 = nt; }
            else           { if (nt > len1) len1 = nt; }
            for (uint32_t r = 0u; r < nt; ++r) {
                s_tail_slot[base_idx + r] = map_kv_slot(kv_pt, tb + r);
                s_tail_mask[base_idx + r] |= uint8_t(1u << t);
            }
        }
        uint32_t n_tu = 0u;
        if (len0 > 0u && len1 > 0u) {
            const uint32_t pad_slot = s_tail_slot[0];
            for (uint32_t r = len0; r < 4u; ++r) {
                s_tail_slot[r] = pad_slot;
                s_tail_mask[r] = 0u;
            }
            n_tu = 4u + len1;
        } else if (len0 > 0u) {
            n_tu = len0;
        } else if (len1 > 0u) {
            for (uint32_t r = 0u; r < len1; ++r) {
                s_tail_slot[r] = s_tail_slot[4u + r];
                s_tail_mask[r] = s_tail_mask[4u + r];
            }
            n_tu = len1;
        }
        s_n_tail_u = n_tu;
    }
    __syncthreads();

    for (uint32_t i = uint32_t(tid); i < n_sel0; i += 256u) {
        const uint32_t blk = uint32_t(sel0[i]);
        s_u_blk[i] = (blk << 4) | 1u;
        if (n_toks > 1u) {
            uint32_t h = (blk * 2654435761u) & 4095u;
            const uint32_t entry = (blk << 11) | i;
            while (atomicCAS(&u_lds.ht[h], 0xFFFFFFFFu, entry) != 0xFFFFFFFFu) {
                h = (h + 1u) & 4095u;
            }
        }
    }
    __syncthreads();

    for (uint32_t t = 1u; t < n_toks; ++t) {
        const uint32_t tok_t = tok0 + t;
        const int32_t* __restrict__ sel_t = selected_blocks + size_t(tok_t) * size_t(kQsaTopKBlocks);
        const uint32_t n_sel_t = selected_counts
            ? min(selected_counts[tok_t], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        const uint32_t bit_t = 1u << t;

        uint32_t miss0 = 0xFFFFFFFFu;
        uint32_t miss1 = 0xFFFFFFFFu;
        auto probe_one = [&](uint32_t i, uint32_t& miss_out) {
            if (i < n_sel_t) {
                const uint32_t blk = uint32_t(sel_t[i]);
                uint32_t h = (blk * 2654435761u) & 4095u;
                bool found = false;
                while (true) {
                    const uint32_t cur = u_lds.ht[h];
                    if (cur == 0xFFFFFFFFu) break;
                    if ((cur >> 11) == blk) {
                        atomicOr(&s_u_blk[cur & 2047u], bit_t);
                        found = true;
                        break;
                    }
                    h = (h + 1u) & 4095u;
                }
                if (!found) miss_out = blk;
            }
        };
        probe_one(uint32_t(tid), miss0);
        probe_one(uint32_t(tid) + 256u, miss1);
        __syncthreads();

        // The hash only resolves membership. Prefix ranks define the
        // order in which new blocks reach the online softmax.
        const uint32_t union_begin = s_u_count;
        const uint32_t count = uint32_t(miss0 != 0xFFFFFFFFu) + uint32_t(miss1 != 0xFFFFFFFFu);
        uint32_t dst = union_begin + sparse_wmma_block_prefix(count, tid, s_wave_counts);
        auto insert_one = [&](uint32_t blk) {
            if (blk == 0xFFFFFFFFu) return;
            const uint32_t idx = dst++;
            s_u_blk[idx] = (blk << 4) | bit_t;
            if (t + 1u < n_toks) {
                uint32_t h = (blk * 2654435761u) & 4095u;
                const uint32_t entry = (blk << 11) | idx;
                while (atomicCAS(&u_lds.ht[h], 0xFFFFFFFFu, entry) != 0xFFFFFFFFu) {
                    h = (h + 1u) & 4095u;
                }
            }
        };
        insert_one(miss0);
        insert_one(miss1);
        if (tid == 255) s_u_count = dst;
        __syncthreads();
    }

    // Stable partition into blocks shared across WMMA halves, then
    // blocks exclusive to the first half and to the second half.
    if (n_toks > 2u) {
        constexpr uint32_t kBlocksPerThread = 8u;
        constexpr uint32_t kCountShift = 12u; // Each count is at most 2048.
        constexpr uint32_t kCountMask = (1u << kCountShift) - 1u;
        const uint32_t u_count = s_u_count;
        const uint32_t begin = min(uint32_t(tid) * kBlocksPerThread, u_count);
        const uint32_t end = min(begin + kBlocksPerThread, u_count);
        uint32_t counts = 0u;
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t entry = s_u_blk[i];
            u_lds.ht[i] = entry;
            if (entry & 0x3u) {
                counts += (entry & 0xCu) ? 1u : (1u << kCountShift);
            }
        }
        const uint32_t prefix = sparse_wmma_block_prefix(counts, tid, s_wave_counts);
        const uint32_t shared_before = prefix & kCountMask;
        const uint32_t first_before = prefix >> kCountShift;
        if (tid == 255) {
            const uint32_t totals = prefix + counts;
            s_cnt_sh = totals & kCountMask;
            s_cnt_o0 = totals >> kCountShift;
        }
        __syncthreads();

        uint32_t shared_pos = shared_before;
        uint32_t first_pos = s_cnt_sh + first_before;
        uint32_t second_pos = s_cnt_sh + s_cnt_o0 + begin - shared_before - first_before;
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t entry = u_lds.ht[i];
            if (!(entry & 0x3u)) s_u_blk[second_pos++] = entry;
            else if (entry & 0xCu) s_u_blk[shared_pos++] = entry;
            else s_u_blk[first_pos++] = entry;
        }
    } else if (tid == 0) {
        s_cnt_sh = s_u_count;
        s_cnt_o0 = 0u;
    }
    __syncthreads();

    const int my_qrow      = q_grp * 16 + col16;
    const uint32_t my_ltok = ltok0 + uint32_t(my_qrow >> 3);
    const int my_qh        = kh * kQsaGqaRatio + (my_qrow & 7);
    const bool q_ok        = (my_ltok < sparse_cnt);
    const size_t my_head_off = q_ok
        ? ((size_t(tok_offset + my_ltok) * kQsaNumHeads + size_t(my_qh)) * kQsaHeadDim)
        : 0u;
    const _Float16* __restrict__ qh_row = q_ok
        ? reinterpret_cast<const _Float16*>(out + my_head_off)
        : nullptr;
    const _Float16* __restrict__ ql_row = q_ok ? (qh_row + kQsaHeadDim) : nullptr;

    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * v_row_bytes;
    const _Float16* __restrict__ base_k = cache_k + size_t(kh) * size_t(kQsaHeadDim);
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;

    WmmaFloat8 output[4]{};
    const int v_kloc = tid >> 3;
    const int v_c8   = tid & 7;
    const int vp_row = w4 * 16 + col16;
    const int p_row  = q_grp * 16 + col16;

    // ======== PHASE 1: SHARED blocks + tail tokens (BN = 64, full 4-token KV sharing) ========
    {
        const uint32_t n_sh_keys     = s_cnt_sh * 4u;
        const uint32_t total_sh_keys = n_sh_keys + s_n_tail_u;
        for (uint32_t k0 = 0u; k0 < total_sh_keys; k0 += uint32_t(kBN)) {
            const int tile_keys    = int(min(uint32_t(kBN), total_sh_keys - k0));
            const int tile_k_iters = (tile_keys + 15) & ~15;

            if (tid < kBN) {
                uint32_t slot = 0u;
                uint8_t  mask = 0u;
                if (tid < tile_keys) {
                    const uint32_t g_key = k0 + uint32_t(tid);
                    if (g_key < n_sh_keys) {
                        const uint32_t entry = s_u_blk[g_key >> 2];
                        slot = map_kv_block_base_slot(kv_pt, entry >> 4) + (g_key & 3u);
                        mask = uint8_t(entry & 0xFu);
                    } else {
                        const uint32_t ti = g_key - n_sh_keys;
                        slot = s_tail_slot[ti];
                        mask = s_tail_mask[ti];
                    }
                }
                s_key_slot[tid] = slot;
                s_key_mask[tid] = mask;
            }
            __syncthreads();

            // ---- Stage 1: Direct-K QK^T ----
            {
                const int key_idx = w4 * 16 + col16;
                const bool res    = (key_idx < tile_keys);
                if (w4 * 16 < tile_keys) {
                    WmmaFloat8 hi{}, lo{};
                    const _Float16* __restrict__ k_row =
                        base_k + size_t(s_key_slot[key_idx]) * (size_t(kQsaNumKvHeads) * size_t(kQsaHeadDim));
                    #pragma nounroll
                    for (int kk = 0; kk < kQsaHeadDim; kk += 16) {
                        const Frag ah = q_ok ? Wmma::load_frag(qh_row + kk + k_off) : Wmma::zero_frag();
                        const Frag al = q_ok ? Wmma::load_frag(ql_row + kk + k_off) : Wmma::zero_frag();
                        const Frag b  = res  ? Wmma::load_frag(k_row + kk + k_off)  : Wmma::zero_frag();
                        hi = Wmma::mma(ah, b, hi);
                        lo = Wmma::mma(al, b, lo);
                    }
                    const uint8_t kmask = res ? s_key_mask[key_idx] : uint8_t(0u);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int row = q_grp * 16 + Wmma::c_row(lane, g);
                        const uint8_t bit = uint8_t(1u << (row >> 3));
                        const float raw_sc = hi[g] + lo[g] * kInvScale;
                        u_lds.attn.sv.scores[row * kPS + key_idx] = ((kmask & bit) != 0u) ? raw_sc : -INFINITY;
                    }
                } else {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int row = q_grp * 16 + Wmma::c_row(lane, g);
                        u_lds.attn.sv.scores[row * kPS + key_idx] = -INFINITY;
                    }
                }
            }
            __syncthreads();

            // ---- Stage 2: 8-Wave Online Softmax ----
            for (int row = wave; row < kRows; row += 8) {
                const float x  = u_lds.attn.sv.scores[row * kPS + lane];
                const float y  = u_lds.attn.sv.scores[row * kPS + lane + 32];
                const float om = s_max[row];
                const float nm = fmaxf(om, wave_max(fmaxf(x, y)));
                const float sc = (om == -INFINITY) ? 0.0f : expf(om - nm);
                const float px = (x == -INFINITY) ? 0.0f : expf(x - nm);
                const float py = (y == -INFINITY) ? 0.0f : expf(y - nm);
                u_lds.attn.phi[row * kPS + lane]      = _Float16(px);
                u_lds.attn.phi[row * kPS + lane + 32] = _Float16(py);
                const float sm = wave_sum(px + py);
                if (lane == 0) {
                    s_max[row]   = nm;
                    s_den[row]   = s_den[row] * sc + sm;
                    s_alpha[row] = sc;
                }
            }
            __syncthreads();

            // ---- Stage 3: P * V ----
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                const int col_base = part * 64;
                const int c0 = v_c8 * 8;
                #pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int key = step * 32 + v_kloc;
                    _Float16 vh[8] = {
                        _Float16(0), _Float16(0), _Float16(0), _Float16(0),
                        _Float16(0), _Float16(0), _Float16(0), _Float16(0)
                    };
                    if (key < tile_keys) {
                        load_kv_8_as_f16<VFmt, true>(
                            base_v + size_t(s_key_slot[key]) * v_tok_bytes, col_base + c0, vh);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        u_lds.attn.sv.vpanel[(c0 + i) * kPS + key] = vh[i];
                    }
                }
                __syncthreads();

                WmmaFloat8 hi{};
                #pragma nounroll
                for (int kk = 0; kk < tile_k_iters; kk += 16) {
                    const Frag vb = Wmma::load_frag(u_lds.attn.sv.vpanel + vp_row * kPS + kk + k_off);
                    hi = Wmma::mma(Wmma::load_frag(u_lds.attn.phi + p_row * kPS + kk + k_off), vb, hi);
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int row = q_grp * 16 + Wmma::c_row(lane, g);
                    output[part][g] = output[part][g] * s_alpha[row] + hi[g];
                }
                __syncthreads();
            }
        }
    }

    // ======== PHASE 2: ONLY0 (q_grp=0) || ONLY1 (q_grp=1) in parallel (BN = 32) ========
    {
        const uint32_t n_shared = s_cnt_sh;
        const uint32_t n_only0  = s_cnt_o0;
        const uint32_t n_only1  = s_u_count - n_shared - n_only0;
        const uint32_t o0_keys  = n_only0 * 4u;
        const uint32_t o1_keys  = n_only1 * 4u;
        const uint32_t max_excl_keys = max(o0_keys, o1_keys);
        const int v_kloc_g = (tid & 127) >> 3;

        for (uint32_t k0 = 0u; k0 < max_excl_keys; k0 += uint32_t(kBN2)) {
            const int tk0 = (o0_keys > k0) ? int(min(uint32_t(kBN2), o0_keys - k0)) : 0;
            const int tk1 = (o1_keys > k0) ? int(min(uint32_t(kBN2), o1_keys - k0)) : 0;
            const int my_tk = (q_grp == 0) ? tk0 : tk1;
            const int my_tk_iters = (my_tk + 15) & ~15;

            if (tid < kBN) {
                const int g = tid >> 5;
                const int lk = tid & 31;
                const int g_tk = (g == 0) ? tk0 : tk1;
                const uint32_t blk_base = (g == 0) ? n_shared : (n_shared + n_only0);
                uint32_t slot = 0u;
                uint8_t  mask = 0u;
                if (lk < g_tk) {
                    const uint32_t g_key = k0 + uint32_t(lk);
                    const uint32_t entry = s_u_blk[blk_base + (g_key >> 2)];
                    slot = map_kv_block_base_slot(kv_pt, entry >> 4) + (g_key & 3u);
                    mask = uint8_t(entry & 0xFu);
                }
                s_key_slot[tid] = slot;
                s_key_mask[tid] = mask;
            }
            __syncthreads();

            // ---- Stage 1 (Phase 2): 2-way D-split QK^T across w4=0..3 ----
            {
                const int half_k = w4 >> 1;
                const int half_d = w4 & 1;
                const int k_loc  = half_k * 16 + col16;
                const bool res   = (k_loc < my_tk);
                if (half_k * 16 < my_tk) {
                    WmmaFloat8 hi{}, lo{};
                    const _Float16* __restrict__ k_row =
                        base_k + size_t(s_key_slot[q_grp * 32 + k_loc]) * (size_t(kQsaNumKvHeads) * size_t(kQsaHeadDim));
                    const int d0 = half_d * 128;
                    #pragma nounroll
                    for (int kk = d0; kk < d0 + 128; kk += 16) {
                        const Frag ah = q_ok ? Wmma::load_frag(qh_row + kk + k_off) : Wmma::zero_frag();
                        const Frag al = q_ok ? Wmma::load_frag(ql_row + kk + k_off) : Wmma::zero_frag();
                        const Frag b  = res  ? Wmma::load_frag(k_row + kk + k_off)  : Wmma::zero_frag();
                        hi = Wmma::mma(ah, b, hi);
                        lo = Wmma::mma(al, b, lo);
                    }
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int row = q_grp * 16 + Wmma::c_row(lane, g);
                        u_lds.attn.sv.scores[row * kPS + half_d * 32 + k_loc] = hi[g] + lo[g] * kInvScale;
                    }
                }
            }
            __syncthreads();

            // ---- Stage 2 (Phase 2): 8-Wave Online Softmax (1 key/lane) ----
            for (int row = wave; row < kRows; row += 8) {
                const int r_grp = row >> 4;
                const int r_tk  = (r_grp == 0) ? tk0 : tk1;
                if (r_tk == 0) {
                    if (lane == 0) s_alpha[row] = 1.0f;
                    continue;
                }
                const uint8_t kmask = (lane < r_tk) ? s_key_mask[r_grp * 32 + lane] : uint8_t(0u);
                const uint8_t bit   = uint8_t(1u << (row >> 3));
                const float x = ((kmask & bit) != 0u)
                    ? (u_lds.attn.sv.scores[row * kPS + lane] + u_lds.attn.sv.scores[row * kPS + 32 + lane])
                    : -INFINITY;
                const float om = s_max[row];
                const float nm = fmaxf(om, wave_max(x));
                const float sc = (om == -INFINITY) ? 0.0f : expf(om - nm);
                const float px = (x == -INFINITY) ? 0.0f : expf(x - nm);
                u_lds.attn.phi[row * kPS + lane] = _Float16(px);
                const float sm = wave_sum(px);
                if (lane == 0) {
                    s_max[row]   = nm;
                    s_den[row]   = s_den[row] * sc + sm;
                    s_alpha[row] = sc;
                }
            }
            __syncthreads();

            // ---- Stage 3 (Phase 2): Dual Parallel P * V (vpanel2[q_grp][64 * 40]) ----
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                const int col_base = part * 64;
                const int c0 = v_c8 * 8;
                if (my_tk > 0) {
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const int key = step * 16 + v_kloc_g;
                        _Float16 vh[8] = {
                            _Float16(0), _Float16(0), _Float16(0), _Float16(0),
                            _Float16(0), _Float16(0), _Float16(0), _Float16(0)
                        };
                        if (key < my_tk) {
                            load_kv_8_as_f16<VFmt, true>(
                                base_v + size_t(s_key_slot[q_grp * 32 + key]) * v_tok_bytes, col_base + c0, vh);
                        }
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            u_lds.attn.sv.vpanel2[q_grp][(c0 + i) * kPS2 + key] = vh[i];
                        }
                    }
                }
                __syncthreads();

                if (my_tk > 0) {
                    WmmaFloat8 hi{};
                    #pragma nounroll
                    for (int kk = 0; kk < my_tk_iters; kk += 16) {
                        const Frag vb = Wmma::load_frag(u_lds.attn.sv.vpanel2[q_grp] + vp_row * kPS2 + kk + k_off);
                        hi = Wmma::mma(Wmma::load_frag(u_lds.attn.phi + p_row * kPS + kk + k_off), vb, hi);
                    }
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int row = q_grp * 16 + Wmma::c_row(lane, g);
                        output[part][g] = output[part][g] * s_alpha[row] + hi[g];
                    }
                }
                __syncthreads();
            }
        }
    }

    if (!apply_hadamard) {
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int col = part * 64 + vp_row;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = q_grp * 16 + Wmma::c_row(lane, g);
                const uint32_t lt = ltok0 + uint32_t(row >> 3);
                if (lt >= sparse_cnt) continue;
                const uint32_t gt = tok_offset + lt;
                const int qh = kh * kQsaGqaRatio + (row & 7);
                const size_t idx = (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim + size_t(col);
                float res = (s_den[row] > 0.0f) ? (output[part][g] / s_den[row]) : 0.0f;
                if (gate) res *= sigmoid_f32(gate[idx]);
                out[idx] = res;
            }
        }
    } else {
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            if (q_grp == half_idx) {
                #pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const int col = part * 64 + vp_row;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int local_r = Wmma::c_row(lane, g);
                        const int row = half_idx * 16 + local_r;
                        const float den = s_den[row];
                        u_lds.out_half[local_r][col] = (den > 0.0f) ? (output[part][g] / den) : 0.0f;
                    }
                }
            }
            __syncthreads();
            for (int local_r = wave; local_r < 16; local_r += 8) {
                const int row = half_idx * 16 + local_r;
                const uint32_t lt = ltok0 + uint32_t(row >> 3);
                if (lt >= sparse_cnt) continue;
                const uint32_t gt = tok_offset + lt;
                const int qh = kh * kQsaGqaRatio + (row & 7);
                const int d0 = lane * 8;
                float o[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o[i] = u_lds.out_half[local_r][d0 + i];
                fwht_256_wave32_contiguous(o, lane);
                const size_t row_off = (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim + size_t(d0);
                if (gate) {
                    const float4 ga = *reinterpret_cast<const float4*>(gate + row_off);
                    const float4 gb = *reinterpret_cast<const float4*>(gate + row_off + 4);
                    o[0] *= sigmoid_f32(ga.x); o[1] *= sigmoid_f32(ga.y);
                    o[2] *= sigmoid_f32(ga.z); o[3] *= sigmoid_f32(ga.w);
                    o[4] *= sigmoid_f32(gb.x); o[5] *= sigmoid_f32(gb.y);
                    o[6] *= sigmoid_f32(gb.z); o[7] *= sigmoid_f32(gb.w);
                }
                *reinterpret_cast<float4*>(out + row_off)     = make_float4(o[0], o[1], o[2], o[3]);
                *reinterpret_cast<float4*>(out + row_off + 4) = make_float4(o[4], o[5], o[6], o[7]);
            }
            __syncthreads();
        }
    }
#else
    (void)gate; (void)cache_k; (void)cache_v; (void)kv_pt;
    (void)start_pos; (void)tok_offset; (void)sparse_cnt;
    (void)selected_blocks; (void)selected_counts;
    (void)out; (void)apply_hadamard;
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

// Opt-in Transform + BMS 4-Wave 2Q/Wave 4-Key-Prefetch Prefill Gated GQA kernel (for sparse QSA & f32).
template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(128)
void qsa_prefill_attn_wave32_transform_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt,
    const uint16_t* __restrict__ bms_mu_k,
    const uint16_t* __restrict__ bms_mu_v,
    const uint8_t* __restrict__ bms_sealed,
    uint32_t start_pos,
    uint32_t tok_offset,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    float* __restrict__ out,
    int apply_hadamard) {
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

    const bool has_bms = (bms_sealed != nullptr && bms_mu_k != nullptr && bms_mu_v != nullptr);
    uint32_t cur_page = 0xFFFFFFFFu;
    float bias0 = 0.0f, bias1 = 0.0f;
    float wp0 = 0.0f, wp1 = 0.0f;

    auto flush_page = [&]() {
        if (cur_page != 0xFFFFFFFFu) {
            const size_t meta_idx = size_t(cur_page) * kQsaNumKvHeads + size_t(kh);
            float mv[8];
            kv_xform_load_mu_contig_d256(bms_mu_v + meta_idx * kQsaHeadDim, lane, mv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = fmaf(wp0, mv[i], acc0[i]);
                acc1[i] = fmaf(wp1, mv[i], acc1[i]);
            }
            cur_page = 0xFFFFFFFFu;
            bias0 = 0.0f; bias1 = 0.0f;
            wp0 = 0.0f; wp1 = 0.0f;
        }
    };
    auto enter_page = [&](uint32_t phys_page) {
        if (!has_bms || phys_page == cur_page) return;
        flush_page();
        const size_t meta_idx = size_t(phys_page) * kQsaNumKvHeads + size_t(kh);
        if (bms_sealed[meta_idx] != 0u) {
            float mk[8];
            kv_xform_load_mu_contig_d256(bms_mu_k + meta_idx * kQsaHeadDim, lane, mk);
            float b0 = 0.0f, b1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                b0 = fmaf(q0[i], mk[i], b0);
                b1 = fmaf(q1[i], mk[i], b1);
            }
            bias0 = wave_sum(b0);
            bias1 = wave_sum(b1);
            cur_page = phys_page;
            wp0 = 0.0f; wp1 = 0.0f;
        }
    };

    if (!use_sparse) {
        uint32_t p = 0u;
        for (; p + 4u <= seq_len; p += 4u) {
            const uint32_t base_slot = map_kv_block_base_slot(kv_pt, p >> 2);
            enter_page(base_slot >> kKvPageShift);
            attend_4_kv_slots_pair_q_bms<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
        }
        while (p < seq_len) {
            const uint32_t slot = map_kv_slot(kv_pt, p);
            enter_page(slot >> kKvPageShift);
            attend_1_kv_slot_pair_q_bms<KFmt, VFmt>(
                slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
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
            enter_page(base_slot >> kKvPageShift);
            attend_4_kv_slots_pair_q_bms<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
        }
        const uint32_t tail_base = n_vis_blocks << 2;
        for (uint32_t r = 0u; r < n_tail; ++r) {
            const uint32_t slot = map_kv_slot(kv_pt, tail_base + r);
            enter_page(slot >> kKvPageShift);
            attend_1_kv_slot_pair_q_bms<KFmt, VFmt>(
                slot, base_k, base_v, lane, q0, q1, bias0, bias1,
                m0, l0, wp0, acc0, m1, l1, wp1, acc1);
        }
    }
    flush_page();

    auto finalize_head = [&](int qh, float l_val, float acc_v[8]) {
        const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_v[i] *= inv;
        if (apply_hadamard) {
            fwht_256_wave32_contiguous(acc_v, lane);
        }
        write_gated_out_one_with_q8(out_tok, g_tok, nullptr, qh, lane, 1.0f, acc_v);
    };
    finalize_head(qh0, l0, acc0);
    finalize_head(qh0 + 1, l1, acc1);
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

// ============================================================================
// Speculative Verify (B<=8) Device-Pos Prep, Tail Snapshot/Rollback, Batched Indexer & Attn
// ============================================================================

__global__ __launch_bounds__(32)
void qsa_snapshot_tails_all_layers_kernel(
    const float* __restrict__ tail_k_raw_base,
    size_t tail_layer_stride_floats,
    float* __restrict__ d_tail_prev_out) {
    const int fa   = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const float* src = tail_k_raw_base + static_cast<size_t>(fa) * tail_layer_stride_floats;
    float* dst = d_tail_prev_out + static_cast<size_t>(fa) * (kQsaTailMaxTokens * kQsaIdxHeadDim);
    #pragma unroll
    for (int r = 0; r < kQsaTailMaxTokens; ++r) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            dst[r * kQsaIdxHeadDim + d] = src[r * kQsaIdxHeadDim + d];
        }
    }
}

__global__ __launch_bounds__(32)
void qsa_rollback_tails_all_layers_kernel(
    float* __restrict__ tail_k_raw_base,
    size_t tail_layer_stride_floats,
    const float* __restrict__ d_tail_prev,
    const float* __restrict__ d_idx_k_raw_verify,
    const uint32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_n_accept,
    int verify_tokens) {
    const int fa   = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const uint32_t pos0 = d_pos0[0];
    const int32_t na = d_n_accept[0];
    if (na < 0) return;
    const uint32_t new_pos  = pos0 + static_cast<uint32_t>(na);
    const uint32_t rem      = new_pos & 3u;
    const uint32_t base_pos = new_pos & ~3u;

    float* dst_tail = tail_k_raw_base + static_cast<size_t>(fa) * tail_layer_stride_floats;
    const float* prev_tail = d_tail_prev + static_cast<size_t>(fa) * (kQsaTailMaxTokens * kQsaIdxHeadDim);
    const float* ver_k = d_idx_k_raw_verify + static_cast<size_t>(fa) * (static_cast<size_t>(verify_tokens) * kQsaIdxHeadDim);

    for (uint32_t r = 0u; r < rem; ++r) {
        const uint32_t p = base_pos + r;
        const float* src = (p < pos0)
            ? (prev_tail + static_cast<size_t>(p & 3u) * kQsaIdxHeadDim)
            : (ver_k + static_cast<size_t>(p - pos0) * kQsaIdxHeadDim);
        float* dst = dst_tail + static_cast<size_t>(r) * kQsaIdxHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            dst[d] = src[d];
        }
    }
}

__global__ __launch_bounds__(32)
void qsa_snapshot_tails_all_layers_batch_sessions_kernel(
    const float* __restrict__ tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const uint32_t* __restrict__ d_sess_ids,
    float* __restrict__ d_tail_prev_out,
    int num_layers) {
    const int fa   = static_cast<int>(blockIdx.x);
    const int s    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const uint32_t sid = d_sess_ids[s];
    const float* src = tail_k_raw_base +
        static_cast<size_t>(sid) * tail_session_stride_floats +
        static_cast<size_t>(fa) * tail_layer_stride_floats;
    float* dst = d_tail_prev_out +
        (static_cast<size_t>(s) * static_cast<size_t>(num_layers) + static_cast<size_t>(fa)) *
        (kQsaTailMaxTokens * kQsaIdxHeadDim);
    #pragma unroll
    for (int r = 0; r < kQsaTailMaxTokens; ++r) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            dst[r * kQsaIdxHeadDim + d] = src[r * kQsaIdxHeadDim + d];
        }
    }
}

__global__ __launch_bounds__(32)
void qsa_rollback_tails_all_layers_batch_sessions_kernel(
    float* __restrict__ tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const float* __restrict__ d_tail_prev,
    const float* __restrict__ d_idx_k_raw_verify,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_n_accept,
    int num_layers,
    int n_seqs,
    int verify_tokens_per_seq) {
    const int fa   = static_cast<int>(blockIdx.x);
    const int s    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const uint32_t sid  = d_sess_ids[s];
    const uint32_t pos0 = d_pos0[s];
    const int32_t  na   = d_n_accept[s];
    if (na < 0) return;
    const uint32_t new_pos  = pos0 + static_cast<uint32_t>(na);
    const uint32_t rem      = new_pos & 3u;
    const uint32_t base_pos = new_pos & ~3u;

    float* dst_tail = tail_k_raw_base +
        static_cast<size_t>(sid) * tail_session_stride_floats +
        static_cast<size_t>(fa) * tail_layer_stride_floats;
    const float* prev_tail = d_tail_prev +
        (static_cast<size_t>(s) * static_cast<size_t>(num_layers) + static_cast<size_t>(fa)) *
        (kQsaTailMaxTokens * kQsaIdxHeadDim);
    const float* ver_k = d_idx_k_raw_verify +
        (static_cast<size_t>(fa) * static_cast<size_t>(n_seqs) + static_cast<size_t>(s)) *
        (static_cast<size_t>(verify_tokens_per_seq) * kQsaIdxHeadDim);

    for (uint32_t r = 0u; r < rem; ++r) {
        const uint32_t p = base_pos + r;
        const float* src = (p < pos0)
            ? (prev_tail + static_cast<size_t>(p & 3u) * kQsaIdxHeadDim)
            : (ver_k + static_cast<size_t>(p - pos0) * kQsaIdxHeadDim);
        float* dst = dst_tail + static_cast<size_t>(r) * kQsaIdxHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            dst[d] = src[d];
        }
    }
}

template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard>
__global__ __launch_bounds__(32)
void qsa_qkv_prep_verify_device_kernel(
    const float* __restrict__ q_gate_raw,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt_base,
    uint32_t kv_pt_stride,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_q_norm_w,
    float* __restrict__ idx_q_out,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ device_pos0,
    uint32_t tokens_per_seq,
    float log2_theta_scale) {
    const int kind      = int(blockIdx.x);
    const uint32_t tloc = blockIdx.y;
    const uint32_t s    = blockIdx.z;
    const uint32_t sid  = d_sess_ids ? d_sess_ids[s] : 0u;
    const uint32_t gt   = s * tokens_per_seq + tloc;
    const uint32_t pos  = device_pos0[s] + tloc;
    const int32_t* kv_pt = (d_sess_ids && kv_pt_base)
        ? (kv_pt_base + size_t(sid) * size_t(kv_pt_stride))
        : kv_pt_base;
    if constexpr (!ApplyHadamard) {
        qkv_prep_head_wave<KFmt, VFmt>(
            kind, gt, pos,
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_out, gate_out, cache_k, cache_v, kv_pt,
            idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale, pos);
    } else {
        qkv_prep_head_wave_transform<KFmt, VFmt, true, false>(
            kind, gt, pos,
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_out, gate_out, cache_k, cache_v, kv_pt,
            nullptr, nullptr,
            idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale, pos);
    }
}

template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard>
__global__ __launch_bounds__(32)
void qsa_qkv_prep_decode_batch_sessions_kernel(
    const float* __restrict__ q_gate_raw,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt_base,
    uint32_t kv_pt_stride,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_q_norm_w,
    const float* __restrict__ idx_k_norm_w,
    float* __restrict__ idx_q_out,
    uint16_t* __restrict__ k_pooled,
    float* __restrict__ tail_k_raw_base,
    size_t tail_session_stride_floats,
    uint16_t* __restrict__ k_raw_optional,
    const int32_t* __restrict__ idx_pt_base,
    uint32_t idx_pt_stride,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ d_positions,
    float log2_theta_scale,
    const uint32_t* __restrict__ d_rope_positions_opt,
    const uint32_t* __restrict__ d_pool_pos0_thw_opt) {
    const int kind        = int(blockIdx.x);
    const uint32_t s      = blockIdx.y;
    const int lane        = int(threadIdx.x);
    const uint32_t sid    = d_sess_ids[s];
    const uint32_t kv_pos = d_positions[s];
    const uint32_t rope_pos = d_rope_positions_opt ? d_rope_positions_opt[s] : kv_pos;
    const int32_t* kv_pt = kv_pt_base ? (kv_pt_base + size_t(sid) * size_t(kv_pt_stride)) : nullptr;

    if (kind < kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads) {
        if constexpr (!ApplyHadamard) {
            qkv_prep_head_wave<KFmt, VFmt>(
                kind, s, kv_pos,
                q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                q_out, gate_out, cache_k, cache_v, kv_pt,
                idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale, rope_pos);
        } else {
            qkv_prep_head_wave_transform<KFmt, VFmt, true, false>(
                kind, s, kv_pos,
                q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                q_out, gate_out, cache_k, cache_v, kv_pt,
                nullptr, nullptr,
                idx_q_raw, idx_q_norm_w, idx_q_out, log2_theta_scale, rope_pos);
        }
        return;
    }

    const int32_t* idx_pt = idx_pt_base ? (idx_pt_base + size_t(sid) * size_t(idx_pt_stride)) : nullptr;
    const uint32_t* row_rope = d_rope_positions_opt ? (d_rope_positions_opt + s) : nullptr;
    const uint32_t* row_pool = d_pool_pos0_thw_opt ? (d_pool_pos0_thw_opt + size_t(s) * 3u) : nullptr;
    qsa_idx_k_update_decode_wave<true>(
        kv_pos, lane,
        idx_k_raw + size_t(s) * kQsaIdxHeadDim,
        idx_k_norm_w,
        k_pooled,
        tail_k_raw_base + size_t(sid) * tail_session_stride_floats,
        k_raw_optional,
        idx_pt,
        log2_theta_scale,
        row_rope,
        row_pool);
}

__global__ __launch_bounds__(32)
void qsa_idx_k_pool_verify_device_kernel(
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_k_norm_w,
    uint16_t* __restrict__ k_pooled,
    float* __restrict__ tail_k_raw_base,
    size_t tail_session_stride_floats,
    float* __restrict__ idx_k_raw_stash_out,
    const int32_t* __restrict__ idx_pt_base,
    uint32_t idx_pt_stride,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ device_pos0,
    uint32_t tokens_per_seq,
    float log2_theta_scale) {
    const int lane     = int(threadIdx.x);
    const uint32_t bid = blockIdx.x;
    const uint32_t s   = blockIdx.y;
    const uint32_t sid = d_sess_ids ? d_sess_ids[s] : 0u;
    const float* __restrict__ idx_k_s = idx_k_raw + size_t(s) * size_t(tokens_per_seq) * kQsaIdxHeadDim;
    float* __restrict__ tail_k_raw = d_sess_ids
        ? (tail_k_raw_base + size_t(sid) * tail_session_stride_floats)
        : tail_k_raw_base;
    float* __restrict__ stash_s = idx_k_raw_stash_out
        ? (idx_k_raw_stash_out + size_t(s) * size_t(tokens_per_seq) * kQsaIdxHeadDim)
        : nullptr;
    const int32_t* idx_pt = (d_sess_ids && idx_pt_base)
        ? (idx_pt_base + size_t(sid) * size_t(idx_pt_stride))
        : idx_pt_base;

    const uint32_t start_pos = device_pos0[s];
    const uint32_t end_pos   = start_pos + tokens_per_seq;
    const uint32_t b_begin   = start_pos >> 2;
    const uint32_t b_end     = end_pos >> 2;
    const uint32_t n_new     = (b_end > b_begin) ? (b_end - b_begin) : 0u;

    if (bid == 0u && stash_s != nullptr) {
        for (uint32_t t = 0u; t < tokens_per_seq; ++t) {
            const float* src = idx_k_s + size_t(t) * kQsaIdxHeadDim;
            float* dst = stash_s + size_t(t) * kQsaIdxHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                dst[(b << 5) + lane] = src[(b << 5) + lane];
            }
        }
    }

    if (n_new == 0u) {
        if (bid != 0u) return;
        for (uint32_t t = 0u; t < tokens_per_seq; ++t) {
            const uint32_t rem = (start_pos + t) & 3u;
            const float* src = idx_k_s + size_t(t) * kQsaIdxHeadDim;
            float* dst = tail_k_raw + size_t(rem) * kQsaIdxHeadDim;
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
                : idx_k_s[size_t(p0 + 0u - start_pos) * kQsaIdxHeadDim + d];
            k1[b] = (p0 + 1u < start_pos)
                ? tail_k_raw[1 * kQsaIdxHeadDim + d]
                : idx_k_s[size_t(p0 + 1u - start_pos) * kQsaIdxHeadDim + d];
            k2[b] = (p0 + 2u < start_pos)
                ? tail_k_raw[2 * kQsaIdxHeadDim + d]
                : idx_k_s[size_t(p0 + 2u - start_pos) * kQsaIdxHeadDim + d];
            k3[b] = idx_k_s[size_t(p0 + 3u - start_pos) * kQsaIdxHeadDim + d];
        }
        const uint32_t new_tail = end_pos & 3u;
        const uint32_t tail_base = b_end << 2;
        for (uint32_t r = 0u; r < new_tail; ++r) {
            const float* src = idx_k_s + size_t(tail_base + r - start_pos) * kQsaIdxHeadDim;
            float* dst = tail_k_raw + size_t(r) * kQsaIdxHeadDim;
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
            k0[b] = idx_k_s[(base_t + 0u) * kQsaIdxHeadDim + d];
            k1[b] = idx_k_s[(base_t + 1u) * kQsaIdxHeadDim + d];
            k2[b] = idx_k_s[(base_t + 2u) * kQsaIdxHeadDim + d];
            k3[b] = idx_k_s[(base_t + 3u) * kQsaIdxHeadDim + d];
        }
    }

    float mean_v[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        mean_v[b] = 0.25f * (((k0[b] + k1[b]) + k2[b]) + k3[b]);
    }
    pool_and_store_idx_block_wave(mean_v, idx_k_norm_w, blk, k_pooled, idx_pt, log2_theta_scale);
}

__global__ __launch_bounds__(256)
void qsa_indexer_score_verify_device_kernel(
    const float* __restrict__ idx_q,
    const uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt_base,
    uint32_t idx_pt_stride,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ device_pos0,
    uint32_t tokens_per_seq,
    float* __restrict__ scores_out,
    uint32_t scores_stride) {
    constexpr int kQTile = 16;
    const uint32_t s         = blockIdx.y;
    const uint32_t sid       = d_sess_ids ? d_sess_ids[s] : 0u;
    const uint32_t start_pos = device_pos0[s];
    const uint32_t max_vis   = (start_pos + tokens_per_seq) >> 2;
    if (max_vis <= uint32_t(kQsaTopKBlocks)) {
        return;
    }

    const int32_t* idx_pt = (d_sess_ids && idx_pt_base)
        ? (idx_pt_base + size_t(sid) * size_t(idx_pt_stride))
        : idx_pt_base;
    const float* __restrict__ idx_q_s =
        idx_q + size_t(s) * size_t(tokens_per_seq) * (kQsaIdxNumHeads * kQsaIdxHeadDim);
    float* __restrict__ scores_s =
        scores_out + size_t(s) * size_t(tokens_per_seq) * size_t(scores_stride);

    __shared__ float s_q[kQTile][kQsaIdxNumHeads][kQsaIdxHeadDim];
    const int tid = int(threadIdx.x);
    const uint32_t total_f4 = tokens_per_seq * uint32_t(kQsaIdxNumHeads * (kQsaIdxHeadDim >> 2));
    const float4* __restrict__ q_src4 = reinterpret_cast<const float4*>(idx_q_s);
    float4* s_q4 = reinterpret_cast<float4*>(s_q);
    for (uint32_t i = uint32_t(tid); i < total_f4; i += 256u) {
        s_q4[i] = q_src4[i];
    }
    __syncthreads();

    const int hw     = tid >> 4;
    const int h_lane = tid & 15;
    const int f4_idx = h_lane * 2;
    const uint32_t stride = gridDim.x * 16u;

    for (uint32_t b = blockIdx.x * 16u + uint32_t(hw); b < max_vis; b += stride) {
        const uint32_t blk_slot = map_idx_block_slot(idx_pt, b);
        float kv[8];
        load_idx_k8(k_pooled, blk_slot, h_lane, kv);

        for (uint32_t qt = 0u; qt < tokens_per_seq; ++qt) {
            const uint32_t n_vis_t = (start_pos + qt + 1u) >> 2;
            if (n_vis_t <= uint32_t(kQsaTopKBlocks) || b >= n_vis_t) {
                continue;
            }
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
            const float d0 = dot_head(0);
            const float d1 = dot_head(1);
            const float d2 = dot_head(2);
            const float d3 = dot_head(3);

            if (h_lane == 0) {
                float sc = 0.0f;
                sc = fmaf(fmaxf(d0, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d1, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d2, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d3, 0.0f), kQsaInvSqrtIdxDim, sc);
                scores_s[size_t(qt) * size_t(scores_stride) + b] = sc;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void qsa_top512_select_verify_device_kernel(
    const float* __restrict__ scores,
    uint32_t scores_stride,
    const uint32_t* __restrict__ device_pos0,
    uint32_t tokens_per_seq,
    int32_t* __restrict__ selected_blocks_out,
    uint32_t* __restrict__ selected_counts_out) {
    const uint32_t tloc  = blockIdx.x;
    const uint32_t s     = blockIdx.y;
    const uint32_t gt    = s * tokens_per_seq + tloc;
    const uint32_t n_vis = (device_pos0[s] + tloc + 1u) >> 2;
    if (n_vis <= uint32_t(kQsaTopKBlocks)) {
        if (threadIdx.x == 0) selected_counts_out[gt] = n_vis;
        return;
    }
    top512_select_row_cta(
        scores + size_t(gt) * size_t(scores_stride),
        n_vis,
        selected_blocks_out + size_t(gt) * size_t(kQsaTopKBlocks),
        selected_counts_out + gt,
        true);
}

// Exact load_head_8_contig_d256 arithmetic matching qsa_decode_attn_zerospin_transform_kernel
// bit-for-bit so K8V4 hadamard verify (K<=16) and *_batch_sessions (B<=4) match B=1 with 0.00e+00 diff.
template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_4_kv_slots_pair_q_exact(
    uint32_t base_slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q0[8], const float q1[8],
    float& m0, float& l0, float acc0[8],
    float& m1, float& l1, float acc1[8]) {
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));

    float d0[4], d1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float kv[8];
        load_head_8_contig_d256<KFmt>(base_k + size_t(base_slot + uint32_t(r)) * k_tok_bytes, lane, kv);
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s0 = fmaf(q0[i], kv[i], s0);
            s1 = fmaf(q1[i], kv[i], s1);
        }
        d0[r] = wave_sum(s0);
        d1[r] = wave_sum(s1);
    }

    const float m0_new = fmaxf(m0, fmaxf(fmaxf(d0[0], d0[1]), fmaxf(d0[2], d0[3])));
    const float a0     = (l0 > 0.0f) ? expf(m0 - m0_new) : 0.0f;
    const float p0[4]  = {
        expf(d0[0] - m0_new), expf(d0[1] - m0_new), expf(d0[2] - m0_new), expf(d0[3] - m0_new)
    };
    m0 = m0_new;
    l0 = fmaf(l0, a0, (p0[0] + p0[1]) + (p0[2] + p0[3]));

    const float m1_new = fmaxf(m1, fmaxf(fmaxf(d1[0], d1[1]), fmaxf(d1[2], d1[3])));
    const float a1     = (l1 > 0.0f) ? expf(m1 - m1_new) : 0.0f;
    const float p1[4]  = {
        expf(d1[0] - m1_new), expf(d1[1] - m1_new), expf(d1[2] - m1_new), expf(d1[3] - m1_new)
    };
    m1 = m1_new;
    l1 = fmaf(l1, a1, (p1[0] + p1[1]) + (p1[2] + p1[3]));

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] *= a0;
        acc1[i] *= a1;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float vv[8];
        load_head_8_contig_d256<VFmt>(base_v + size_t(base_slot + uint32_t(r)) * v_tok_bytes, lane, vv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = fmaf(p0[r], vv[i], acc0[i]);
            acc1[i] = fmaf(p1[r], vv[i], acc1[i]);
        }
    }
}

template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void attend_1_kv_slot_pair_q_exact(
    uint32_t slot,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    int lane,
    const float q0[8], const float q1[8],
    float& m0, float& l0, float acc0[8],
    float& m1, float& l1, float acc1[8]) {
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));

    float kv[8], vv[8];
    load_head_8_contig_d256<KFmt>(base_k + size_t(slot) * k_tok_bytes, lane, kv);
    load_head_8_contig_d256<VFmt>(base_v + size_t(slot) * v_tok_bytes, lane, vv);

    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s0 = fmaf(q0[i], kv[i], s0);
        s1 = fmaf(q1[i], kv[i], s1);
    }
    s0 = wave_sum(s0);
    s1 = wave_sum(s1);

    const float m0_new = fmaxf(m0, s0);
    const float a0     = (l0 > 0.0f) ? expf(m0 - m0_new) : 0.0f;
    const float p0     = expf(s0 - m0_new);
    m0 = m0_new;
    l0 = fmaf(l0, a0, p0);

    const float m1_new = fmaxf(m1, s1);
    const float a1     = (l1 > 0.0f) ? expf(m1 - m1_new) : 0.0f;
    const float p1     = expf(s1 - m1_new);
    m1 = m1_new;
    l1 = fmaf(l1, a1, p1);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = fmaf(acc0[i], a0, p0 * vv[i]);
        acc1[i] = fmaf(acc1[i], a1, p1 * vv[i]);
    }
}

template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard>
__global__ __launch_bounds__(128)
void qsa_verify_attn_split_kv_device_kernel(
    const float* __restrict__ q,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt_base,
    uint32_t kv_pt_stride,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ device_pos0,
    uint32_t tokens_per_seq,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml) {
    const uint32_t split = blockIdx.x; // 0 .. kQsaVerifySplits - 1 (32)
    const uint32_t gt    = blockIdx.y; // 0 .. n_seqs * tokens_per_seq - 1
    const int kh         = int(blockIdx.z); // 0 .. 1
    const int lane       = int(threadIdx.x & 31u);
    const int wave       = int(threadIdx.x >> 5); // 0 .. 3
    const int qh0        = kh * kQsaGqaRatio + wave * 2;

    const uint32_t s     = d_sess_ids ? (gt / tokens_per_seq) : 0u;
    const uint32_t tloc  = d_sess_ids ? (gt - s * tokens_per_seq) : gt;
    const uint32_t sid   = d_sess_ids ? d_sess_ids[s] : 0u;
    const int32_t* kv_pt = (d_sess_ids && kv_pt_base)
        ? (kv_pt_base + size_t(sid) * size_t(kv_pt_stride))
        : kv_pt_base;

    const uint32_t pos          = device_pos0[s] + tloc;
    const uint32_t seq_len      = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail       = seq_len & 3u;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));

    // Match B=1 split counts & reduction order bit-for-bit:
    //   - KvTransform::none (!ApplyHadamard): matches qsa_prep_and_attn_zerospin_kernel across all 3 regimes.
    //   - KvTransform::hadamard (ApplyHadamard): matches qsa_decode_attn_zerospin_transform_kernel (gqa_splits=32).
    const uint32_t active_splits = ApplyHadamard
        ? (use_sparse
            ? uint32_t(kQsaVerifySplits)
            : min(uint32_t(kQsaVerifySplits), max(1u, (seq_len + 15u) >> 4)))
        : ((seq_len <= 256u)
            ? 8u
            : (use_sparse
                ? uint32_t(kQsaVerifySplits)
                : min(uint32_t(kQsaVerifySplits), max(1u, (pos + 15u) >> 4))));

    const size_t ml_idx0 = ((size_t(gt) * kQsaNumHeads + size_t(qh0)) * kQsaVerifySplits + size_t(split)) * 2u;
    const size_t ml_idx1 = ((size_t(gt) * kQsaNumHeads + size_t(qh0 + 1)) * kQsaVerifySplits + size_t(split)) * 2u;
    if (split >= active_splits) {
        if (lane == 0) {
            partial_ml[ml_idx0 + 0u] = -INFINITY;
            partial_ml[ml_idx0 + 1u] = 0.0f;
            partial_ml[ml_idx1 + 0u] = -INFINITY;
            partial_ml[ml_idx1 + 1u] = 0.0f;
        }
        return;
    }

    const float* __restrict__ q_tok = q + size_t(gt) * (kQsaNumHeads * kQsaHeadDim);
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

    auto do_attend_4 = [&](uint32_t base_slot) {
        if constexpr (ApplyHadamard) {
            attend_4_kv_slots_pair_q_exact<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        } else {
            attend_4_kv_slots_pair_q<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    };
    auto do_attend_1 = [&](uint32_t slot) {
        if constexpr (ApplyHadamard) {
            attend_1_kv_slot_pair_q_exact<KFmt, VFmt>(
                slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        } else {
            attend_1_kv_slot_pair_q<KFmt, VFmt>(
                slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    };

    if (!use_sparse) {
        if constexpr (!ApplyHadamard) {
            if (split == 0u) {
                do_attend_1(map_kv_slot(kv_pt, pos));
            }
            const uint32_t prev_len = pos;
            if (prev_len > 0u) {
                const uint32_t chunk = (seq_len <= 256u)
                    ? ((((prev_len + 7u) >> 3) + 3u) & ~3u)
                    : ((((prev_len + active_splits - 1u) / active_splits) + 3u) & ~3u);
                const uint32_t s_begin = min(prev_len, split * chunk);
                const uint32_t s_end   = min(prev_len, s_begin + chunk);
                uint32_t p = s_begin;
                for (; p + 4u <= s_end; p += 4u) {
                    do_attend_4(map_kv_block_base_slot(kv_pt, p >> 2));
                }
                for (; p < s_end; ++p) {
                    do_attend_1(map_kv_slot(kv_pt, p));
                }
            }
        } else {
            const uint32_t chunk   = (((seq_len + active_splits - 1u) / active_splits) + 3u) & ~3u;
            const uint32_t s_begin = min(seq_len, split * chunk);
            const uint32_t s_end   = min(seq_len, s_begin + chunk);
            uint32_t p = s_begin;
            for (; p + 4u <= s_end; p += 4u) {
                do_attend_4(map_kv_block_base_slot(kv_pt, p >> 2));
            }
            for (; p < s_end; ++p) {
                do_attend_1(map_kv_slot(kv_pt, p));
            }
        }
    } else {
        const uint32_t n_sel = selected_counts
            ? min(selected_counts[gt], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        const uint32_t b_chunk = (n_sel + active_splits - 1u) / active_splits;
        const uint32_t b_begin = min(n_sel, split * b_chunk);
        const uint32_t b_end   = min(n_sel, b_begin + b_chunk);
        const int32_t* __restrict__ sel_tok = selected_blocks + size_t(gt) * size_t(kQsaTopKBlocks);
        for (uint32_t bi = b_begin; bi < b_end; ++bi) {
            const uint32_t blk = uint32_t(sel_tok[bi]);
            do_attend_4(map_kv_block_base_slot(kv_pt, blk));
        }
        if (split == 0u && n_tail > 0u) {
            const uint32_t tail_base = n_vis_blocks << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                do_attend_1(map_kv_slot(kv_pt, tail_base + r));
            }
        }
    }

    float* __restrict__ po0 = partial_o +
        ((size_t(gt) * kQsaNumHeads + size_t(qh0)) * kQsaVerifySplits + size_t(split)) * kQsaHeadDim;
    float* __restrict__ po1 = partial_o +
        ((size_t(gt) * kQsaNumHeads + size_t(qh0 + 1)) * kQsaVerifySplits + size_t(split)) * kQsaHeadDim;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        po0[(b << 5) + lane] = acc0[b];
        po1[(b << 5) + lane] = acc1[b];
    }
    if (lane == 0) {
        partial_ml[ml_idx0 + 0u] = m0;
        partial_ml[ml_idx0 + 1u] = l0;
        partial_ml[ml_idx1 + 0u] = m1;
        partial_ml[ml_idx1 + 1u] = l1;
    }
}

template <bool ApplyHadamard>
__global__ __launch_bounds__(128)
void qsa_verify_attn_split_reduce_device_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    const float* __restrict__ gate,
    const uint32_t* __restrict__ device_pos0,
    const int32_t* __restrict__ d_tree_depth,
    uint32_t tokens_per_seq,
    int multi_session,
    float* __restrict__ out,
    g4::quant::BlockQ8_1* __restrict__ out_q8,
    __half* __restrict__ out_f16) {
    const uint32_t gt  = blockIdx.x;
    const int kh       = int(blockIdx.y); // 0 .. 1
    const int lane     = int(threadIdx.x & 31u);
    const int wave     = int(threadIdx.x >> 5); // 0 .. 3
    const int qh0      = kh * kQsaGqaRatio + wave * 2;
    const uint32_t s    = multi_session ? (gt / tokens_per_seq) : 0u;
    const uint32_t tloc = multi_session ? (gt - s * tokens_per_seq) : gt;
    const uint32_t rel_pos = d_tree_depth ? uint32_t(d_tree_depth[gt]) : tloc;
    const bool use_div  = (!ApplyHadamard) && ((device_pos0[s] + rel_pos + 1u) <= 256u);

    const float* __restrict__ g_tok = gate ? (gate + size_t(gt) * (kQsaNumHeads * kQsaHeadDim)) : nullptr;
    float* __restrict__ out_tok     = out + size_t(gt) * (kQsaNumHeads * kQsaHeadDim);
    g4::quant::BlockQ8_1* __restrict__ q8_tok = out_q8
        ? (out_q8 + size_t(gt) * ((kQsaNumHeads * kQsaHeadDim) >> 5))
        : nullptr;
    __half* __restrict__ f16_tok = out_f16
        ? (out_f16 + size_t(gt) * (kQsaNumHeads * kQsaHeadDim))
        : nullptr;

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int qh = qh0 + sub;
        const size_t head_split_base = (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaVerifySplits;
        const float* __restrict__ ml_head = partial_ml + head_split_base * 2u;
        const float* __restrict__ po_head = partial_o + head_split_base * kQsaHeadDim;

        float m_max = -INFINITY;
        for (int sp = 0; sp < kQsaVerifySplits; ++sp) {
            const float ms = ml_head[sp * 2 + 0];
            if (ms > m_max) m_max = ms;
        }
        float l_sum = 0.0f;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int sp = 0; sp < kQsaVerifySplits; ++sp) {
            const float ms = ml_head[sp * 2 + 0];
            const float ls = ml_head[sp * 2 + 1];
            if (ls > 0.0f && isfinite(ms)) {
                const float wt = expf(ms - m_max);
                l_sum += ls * wt;
                const float* __restrict__ po = po_head + size_t(sp) * kQsaHeadDim;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    acc[b] = fmaf(po[(b << 5) + lane], wt, acc[b]);
                }
            }
        }
        if constexpr (ApplyHadamard) {
            const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] *= inv;
            fwht_256_wave32_contiguous(acc, lane);
            if (g_tok) {
                const float* g = g_tok + size_t(qh) * kQsaHeadDim + lane * 8;
                const float4 ga = *reinterpret_cast<const float4*>(g);
                const float4 gb = *reinterpret_cast<const float4*>(g + 4);
                acc[0] *= sigmoid_f32(ga.x); acc[1] *= sigmoid_f32(ga.y);
                acc[2] *= sigmoid_f32(ga.z); acc[3] *= sigmoid_f32(ga.w);
                acc[4] *= sigmoid_f32(gb.x); acc[5] *= sigmoid_f32(gb.y);
                acc[6] *= sigmoid_f32(gb.z); acc[7] *= sigmoid_f32(gb.w);
            }
            float* dst = out_tok + size_t(qh) * kQsaHeadDim + lane * 8;
            *reinterpret_cast<float4*>(dst)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
            if (q8_tok) {
                emit_head256_q8_1_contig8(acc, lane, q8_tok + size_t(qh) * (kQsaHeadDim / 32));
            }
            if (f16_tok) {
                emit_head256_f16_contig8(acc, lane, f16_tok + size_t(qh) * kQsaHeadDim);
            }
        } else if (use_div) {
            float o[8];
            if (g_tok) {
                const float* g = g_tok + size_t(qh) * kQsaHeadDim + lane * 8;
                const float4 ga = *reinterpret_cast<const float4*>(g);
                const float4 gb = *reinterpret_cast<const float4*>(g + 4);
                o[0] = ((l_sum > 0.0f) ? (acc[0] / l_sum) : 0.0f) * sigmoid_f32(ga.x);
                o[1] = ((l_sum > 0.0f) ? (acc[1] / l_sum) : 0.0f) * sigmoid_f32(ga.y);
                o[2] = ((l_sum > 0.0f) ? (acc[2] / l_sum) : 0.0f) * sigmoid_f32(ga.z);
                o[3] = ((l_sum > 0.0f) ? (acc[3] / l_sum) : 0.0f) * sigmoid_f32(ga.w);
                o[4] = ((l_sum > 0.0f) ? (acc[4] / l_sum) : 0.0f) * sigmoid_f32(gb.x);
                o[5] = ((l_sum > 0.0f) ? (acc[5] / l_sum) : 0.0f) * sigmoid_f32(gb.y);
                o[6] = ((l_sum > 0.0f) ? (acc[6] / l_sum) : 0.0f) * sigmoid_f32(gb.z);
                o[7] = ((l_sum > 0.0f) ? (acc[7] / l_sum) : 0.0f) * sigmoid_f32(gb.w);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o[i] = (l_sum > 0.0f) ? (acc[i] / l_sum) : 0.0f;
            }
            float* dst = out_tok + size_t(qh) * kQsaHeadDim + lane * 8;
            *reinterpret_cast<float4*>(dst)     = make_float4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(o[4], o[5], o[6], o[7]);
            if (q8_tok) {
                emit_head256_q8_1_contig8(o, lane, q8_tok + size_t(qh) * (kQsaHeadDim / 32));
            }
            if (f16_tok) {
                emit_head256_f16_contig8(o, lane, f16_tok + size_t(qh) * kQsaHeadDim);
            }
        } else {
            write_gated_out_one_with_q8(out_tok, g_tok, q8_tok, qh, lane, l_sum, acc, f16_tok);
        }
    }
}

// ============================================================================
// Tree Speculative Verify (n_seqs in 1..4, N in 1..16, none|hadamard)
// Read-Only Ephemeral Prep, Path-Aware Indexer/Attn & Deferred Commit Kernels
// ============================================================================

// Packs root-to-node ancestor indices (0..15) indexed by depth (0..15) into 64 bits
// (4 bits per depth level) so lookup requires zero LDS and zero local-array scratch spills.
__device__ __forceinline__ uint64_t extract_tree_path_nibbles(
    uint32_t anc_mask,
    const int32_t* __restrict__ d_depth_s,
    uint32_t tokens_per_seq) {
    uint64_t nibbles = 0ull;
    const uint32_t valid_bits = (1u << tokens_per_seq) - 1u; // tokens_per_seq in 1..16
    uint32_t m = anc_mask & valid_bits & 0xFFFFu;
    while (m != 0u) {
        const uint32_t j = uint32_t(__builtin_ctz(m));
        m &= (m - 1u);
        const int32_t dj_i = d_depth_s[j];
        if (dj_i >= 0 && dj_i < kQsaTreeMaxNodes) {
            const uint32_t sh = uint32_t(dj_i) << 2;
            nibbles = (nibbles & ~(0xFull << sh)) | (uint64_t(j) << sh);
        }
    }
    return nibbles;
}

__device__ __forceinline__ uint32_t tree_path_node_at(uint64_t nibbles, uint32_t depth) {
    return uint32_t((nibbles >> (depth << 2)) & 0xFull);
}

template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard>
__global__ __launch_bounds__(32)
void qsa_qkv_prep_verify_tree_device_kernel(
    const float* __restrict__ q_gate_raw,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    unsigned char* __restrict__ d_tree_k,
    unsigned char* __restrict__ d_tree_v,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_q_norm_w,
    float* __restrict__ idx_q_out,
    float* __restrict__ d_tree_idx_k_raw,
    const uint32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_tree_depth,
    uint32_t tokens_per_seq,
    float log2_theta_scale) {
    const int kind      = int(blockIdx.x);
    const uint32_t tloc = blockIdx.y;
    const uint32_t s    = blockIdx.z;
    const uint32_t gt   = s * tokens_per_seq + tloc;
    const uint32_t pos  = d_pos0[s] + uint32_t(d_tree_depth[gt]);
    const int lane      = int(threadIdx.x & 31u);

    if (kind < kQsaNumHeads) {
        const int qh = kind;
        const float* __restrict__ q_src =
            q_gate_raw + (size_t(gt) * kQsaNumHeads + size_t(qh)) * (2 * kQsaHeadDim);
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
        if constexpr (ApplyHadamard) {
            fwht_256_wave32_strided(qv, lane);
        }

        float* __restrict__ q_dst =
            q_out + (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            q_dst[(b << 5) + lane] = qv[b];
        }

        if (gate_out) {
            const float* __restrict__ g_src = q_src + kQsaHeadDim;
            float* __restrict__ g_dst =
                gate_out + (size_t(gt) * kQsaNumHeads + size_t(qh)) * kQsaHeadDim;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                g_dst[(b << 5) + lane] = g_src[(b << 5) + lane];
            }
        }
        return;
    }

    if (kind < kQsaNumHeads + kQsaNumKvHeads) {
        const int kh = kind - kQsaNumHeads;
        const size_t src_off = (size_t(gt) * kQsaNumKvHeads + size_t(kh)) * kQsaHeadDim;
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
        if constexpr (ApplyHadamard) {
            fwht_256_wave32_strided(kv, lane);
        }

        constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
        constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
        unsigned char* __restrict__ k_dst =
            d_tree_k + (size_t(gt) * kQsaNumKvHeads + size_t(kh)) * k_row_bytes;
        unsigned char* __restrict__ v_dst =
            d_tree_v + (size_t(gt) * kQsaNumKvHeads + size_t(kh)) * v_row_bytes;

        store_head_row_wave32_d256<KFmt>(kv, k_dst, lane);

        float vv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            vv[b] = v_src[(b << 5) + lane];
        }
        if constexpr (ApplyHadamard) {
            fwht_256_wave32_strided(vv, lane);
        }
        store_head_row_wave32_d256<VFmt>(vv, v_dst, lane);
        return;
    }

    if (kind < kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads) {
        const int ih = kind - (kQsaNumHeads + kQsaNumKvHeads);
        const size_t off = (size_t(gt) * kQsaIdxNumHeads + size_t(ih)) * kQsaIdxHeadDim;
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
        return;
    }

    // kind == kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads: stash raw idx_k into ephemeral buffer.
    const float* __restrict__ ik_src = idx_k_raw + size_t(gt) * kQsaIdxHeadDim;
    float* __restrict__ ik_dst = d_tree_idx_k_raw + size_t(gt) * kQsaIdxHeadDim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int d = (b << 5) + lane;
        ik_dst[d] = ik_src[d];
    }
}

// Streams committed k_pooled[0 .. (pos0 >> 2) - 1] ONCE per session across all N tree nodes.
// Newly completed 4-token blocks along each node's ancestor path are scored inside
// qsa_top512_select_verify_tree_device_kernel (zero extra launches, branch-private FP16 pooling).
__global__ __launch_bounds__(256)
void qsa_indexer_score_verify_tree_device_kernel(
    const float* __restrict__ idx_q,
    const uint16_t* __restrict__ k_pooled,
    const int32_t* __restrict__ idx_pt_base,
    uint32_t idx_pt_stride,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_tree_depth,
    uint32_t tokens_per_seq,
    float* __restrict__ scores_out,
    uint32_t scores_stride) {
    constexpr int kQTile = kQsaTreeMaxNodes;
    const uint32_t s         = blockIdx.y;
    const uint32_t sid       = d_sess_ids ? d_sess_ids[s] : 0u;
    const uint32_t start_pos = d_pos0[s];
    const int32_t* __restrict__ depth_s = d_tree_depth + size_t(s) * size_t(tokens_per_seq);

    __shared__ uint32_t s_nvis[kQTile];
    const int tid = int(threadIdx.x);
    if (tid < int(tokens_per_seq)) {
        s_nvis[tid] = (start_pos + uint32_t(depth_s[tid]) + 1u) >> 2;
    }
    __syncthreads();

    uint32_t max_vis = 0u;
    for (uint32_t qt = 0u; qt < tokens_per_seq; ++qt) {
        if (s_nvis[qt] > max_vis) max_vis = s_nvis[qt];
    }
    if (max_vis <= uint32_t(kQsaTopKBlocks)) {
        return;
    }

    const uint32_t b_committed = start_pos >> 2;
    const uint32_t b_limit     = (b_committed < scores_stride) ? b_committed : scores_stride;
    if (b_limit == 0u) {
        return;
    }

    const int32_t* idx_pt = (d_sess_ids && idx_pt_base)
        ? (idx_pt_base + size_t(sid) * size_t(idx_pt_stride))
        : idx_pt_base;
    const float* __restrict__ idx_q_s =
        idx_q + size_t(s) * size_t(tokens_per_seq) * (kQsaIdxNumHeads * kQsaIdxHeadDim);
    float* __restrict__ scores_s =
        scores_out + size_t(s) * size_t(tokens_per_seq) * size_t(scores_stride);

    __shared__ float s_q[kQTile][kQsaIdxNumHeads][kQsaIdxHeadDim];
    const uint32_t total_f4 = tokens_per_seq * uint32_t(kQsaIdxNumHeads * (kQsaIdxHeadDim >> 2));
    const float4* __restrict__ q_src4 = reinterpret_cast<const float4*>(idx_q_s);
    float4* s_q4 = reinterpret_cast<float4*>(s_q);
    for (uint32_t i = uint32_t(tid); i < total_f4; i += 256u) {
        s_q4[i] = q_src4[i];
    }
    __syncthreads();

    const int hw     = tid >> 4;
    const int h_lane = tid & 15;
    const int f4_idx = h_lane * 2;
    const uint32_t stride = gridDim.x * 16u;

    for (uint32_t b = blockIdx.x * 16u + uint32_t(hw); b < b_limit; b += stride) {
        const uint32_t blk_slot = map_idx_block_slot(idx_pt, b);
        float kv[8];
        load_idx_k8(k_pooled, blk_slot, h_lane, kv);

        for (uint32_t qt = 0u; qt < tokens_per_seq; ++qt) {
            if (s_nvis[qt] <= uint32_t(kQsaTopKBlocks)) {
                continue;
            }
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
            const float d0 = dot_head(0);
            const float d1 = dot_head(1);
            const float d2 = dot_head(2);
            const float d3 = dot_head(3);

            if (h_lane == 0) {
                float sc = 0.0f;
                sc = fmaf(fmaxf(d0, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d1, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d2, 0.0f), kQsaInvSqrtIdxDim, sc);
                sc = fmaf(fmaxf(d3, 0.0f), kQsaInvSqrtIdxDim, sc);
                scores_s[size_t(qt) * size_t(scores_stride) + b] = sc;
            }
        }
    }
}

// Per-node ephemeral 4-token block pooling+scoring (for blocks in [pos0>>2 .. n_vis-1] formed along
// node i's exact ancestor path, rounded to FP16 matching B=1 bit-for-bit) followed by exact top-512.
__global__ __launch_bounds__(256)
void qsa_top512_select_verify_tree_device_kernel(
    float* __restrict__ scores,
    uint32_t scores_stride,
    const float* __restrict__ idx_q,
    const float* __restrict__ tail_k_raw_base,
    size_t tail_session_stride_floats,
    const float* __restrict__ d_tree_idx_k_raw,
    const float* __restrict__ idx_k_norm_w,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_tree_depth,
    const uint32_t* __restrict__ d_tree_anc_mask,
    uint32_t tokens_per_seq,
    float log2_theta_scale,
    int32_t* __restrict__ selected_blocks_out,
    uint32_t* __restrict__ selected_counts_out) {
    const uint32_t tloc = blockIdx.x;
    const uint32_t s    = blockIdx.y;
    const uint32_t gt   = s * tokens_per_seq + tloc;
    const int tid       = int(threadIdx.x);

    const uint32_t pos0        = d_pos0[s];
    const uint32_t b_committed = pos0 >> 2;
    const uint32_t d_i         = uint32_t(d_tree_depth[gt]);
    const uint32_t n_vis_raw   = (pos0 + d_i + 1u) >> 2;
    const uint32_t n_vis       = (n_vis_raw < scores_stride) ? n_vis_raw : scores_stride;

    if (n_vis <= uint32_t(kQsaTopKBlocks)) {
        if (tid == 0) selected_counts_out[gt] = n_vis;
        return;
    }

    float* __restrict__ scores_row = scores + size_t(gt) * size_t(scores_stride);
    __shared__ alignas(16) uint16_t s_ephem_k[kQsaIdxHeadDim];

    if (n_vis > b_committed) {
        const uint32_t sid = d_sess_ids ? d_sess_ids[s] : 0u;
        const float* __restrict__ tail_s = d_sess_ids
            ? (tail_k_raw_base + size_t(sid) * tail_session_stride_floats)
            : tail_k_raw_base;
        const float* __restrict__ tree_ik_s =
            d_tree_idx_k_raw + size_t(s) * size_t(tokens_per_seq) * kQsaIdxHeadDim;
        const float* __restrict__ idx_q_row =
            idx_q + size_t(gt) * (kQsaIdxNumHeads * kQsaIdxHeadDim);
        const uint64_t path_nibbles = extract_tree_path_nibbles(
            d_tree_anc_mask[gt], d_tree_depth + size_t(s) * size_t(tokens_per_seq), tokens_per_seq);

        auto raw_k_ptr = [&](uint32_t p) -> const float* {
            if (p < pos0) {
                return tail_s + size_t(p & 3u) * kQsaIdxHeadDim;
            }
            const uint32_t node_j = tree_path_node_at(path_nibbles, p - pos0);
            return tree_ik_s + size_t(node_j) * kQsaIdxHeadDim;
        };

        for (uint32_t blk = b_committed; blk < n_vis; ++blk) {
            if (tid < 32) {
                const int lane = tid;
                const uint32_t p0 = blk << 2;
                const float* __restrict__ r0 = raw_k_ptr(p0 + 0u);
                const float* __restrict__ r1 = raw_k_ptr(p0 + 1u);
                const float* __restrict__ r2 = raw_k_ptr(p0 + 2u);
                const float* __restrict__ r3 = raw_k_ptr(p0 + 3u);

                float mean_v[4];
                float ss = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int d = (b << 5) + lane;
                    const float mv = 0.25f * (((r0[d] + r1[d]) + r2[d]) + r3[d]);
                    mean_v[b] = mv;
                    ss = fmaf(mv, mv, ss);
                }
                const float inv_rms = rsqrtf(wave_sum(ss) * (1.0f / float(kQsaIdxHeadDim)) + kQsaRmsEps);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    mean_v[b] = mean_v[b] * inv_rms * idx_k_norm_w[(b << 5) + lane];
                }
                apply_imrope64_pair(mean_v[0], mean_v[1], p0, lane, log2_theta_scale);

                __half* __restrict__ h_dst = reinterpret_cast<__half*>(s_ephem_k);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    h_dst[(b << 5) + lane] = __float2half_rn(mean_v[b]);
                }
            }
            __syncthreads();

            if (tid < 32) {
                const int h_lane = tid & 15;
                const int f4_idx = h_lane * 2;
                float kv[8];
                load_idx_k8(s_ephem_k, 0u, h_lane, kv);

                auto dot_head = [&](int h) {
                    const float4* p = reinterpret_cast<const float4*>(
                        idx_q_row + size_t(h) * kQsaIdxHeadDim) + f4_idx;
                    const float4 a = p[0];
                    const float4 c = p[1];
                    float acc = 0.0f;
                    acc = fmaf(a.x, kv[0], acc); acc = fmaf(a.y, kv[1], acc);
                    acc = fmaf(a.z, kv[2], acc); acc = fmaf(a.w, kv[3], acc);
                    acc = fmaf(c.x, kv[4], acc); acc = fmaf(c.y, kv[5], acc);
                    acc = fmaf(c.z, kv[6], acc); acc = fmaf(c.w, kv[7], acc);
                    return halfwave_sum(acc);
                };
                const float d0 = dot_head(0);
                const float d1 = dot_head(1);
                const float d2 = dot_head(2);
                const float d3 = dot_head(3);

                if (tid == 0) {
                    float sc = 0.0f;
                    sc = fmaf(fmaxf(d0, 0.0f), kQsaInvSqrtIdxDim, sc);
                    sc = fmaf(fmaxf(d1, 0.0f), kQsaInvSqrtIdxDim, sc);
                    sc = fmaf(fmaxf(d2, 0.0f), kQsaInvSqrtIdxDim, sc);
                    sc = fmaf(fmaxf(d3, 0.0f), kQsaInvSqrtIdxDim, sc);
                    scores_row[blk] = sc;
                }
            }
            __syncthreads();
        }
        // Ensure WGP-wide global visibility of scores_row[b_committed..n_vis-1] on gfx1100/gfx1201.
        __threadfence_block();
        __syncthreads();
    }

    top512_select_row_cta(
        scores_row,
        n_vis,
        selected_blocks_out + size_t(gt) * size_t(kQsaTopKBlocks),
        selected_counts_out + gt,
        true);
}

// Cold-path 4-token attention for straddling or ephemeral tree blocks (executes <= 4 times/split).
// Preserves exact B=1 4-token online-softmax grouping and per-format FMA/scale arithmetic while
// loading 1 row at a time to avoid adding peak VGPR pressure or scratch spills.
template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard>
__device__ __forceinline__ void attend_4_logical_tree_pair_q(
    uint32_t p0_pos,
    uint32_t pos0,
    uint64_t path_nibbles,
    const int32_t* __restrict__ kv_pt,
    const unsigned char* __restrict__ base_k,
    const unsigned char* __restrict__ base_v,
    const unsigned char* __restrict__ tree_base_k,
    const unsigned char* __restrict__ tree_base_v,
    int lane,
    const float q0[8], const float q1[8],
    float& m0, float& l0, float acc0[8],
    float& m1, float& l1, float acc1[8]) {
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));

    auto k_ptr = [&](uint32_t p) -> const unsigned char* {
        if (p < pos0) {
            return base_k + size_t(map_kv_slot(kv_pt, p)) * k_tok_bytes;
        }
        return tree_base_k + size_t(tree_path_node_at(path_nibbles, p - pos0)) * k_tok_bytes;
    };
    auto v_ptr = [&](uint32_t p) -> const unsigned char* {
        if (p < pos0) {
            return base_v + size_t(map_kv_slot(kv_pt, p)) * v_tok_bytes;
        }
        return tree_base_v + size_t(tree_path_node_at(path_nibbles, p - pos0)) * v_tok_bytes;
    };

    float d0[4], d1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const unsigned char* __restrict__ pk = k_ptr(p0_pos + uint32_t(r));
        if constexpr (!ApplyHadamard && KFmt == KvFormat::f16) {
            const uint4 ku = reinterpret_cast<const uint4*>(pk)[lane];
            float kv[8];
            unpack_f16_u4_to_f8(ku, kv);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0 = fmaf(q0[i], kv[i], s0);
                s1 = fmaf(q1[i], kv[i], s1);
            }
            d0[r] = wave_sum(s0);
            d1[r] = wave_sum(s1);
        } else if constexpr (!ApplyHadamard && KFmt == KvFormat::q8_0) {
            const int sb = lane >> 2;
            const uint2 ku = reinterpret_cast<const uint2*>(pk)[lane];
            const float ks = __half2float(reinterpret_cast<const __half*>(pk + kQsaHeadDim)[sb]);
            const int8_t* kq = reinterpret_cast<const int8_t*>(&ku);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(kq[i]);
                s0 = fmaf(q0[i], v, s0);
                s1 = fmaf(q1[i], v, s1);
            }
            d0[r] = wave_sum(s0 * ks);
            d1[r] = wave_sum(s1 * ks);
        } else if constexpr (!ApplyHadamard && KFmt == KvFormat::q4_0) {
            const int sb = lane >> 2;
            const uint32_t u = reinterpret_cast<const uint32_t*>(pk)[lane];
            const float ks = __half2float(reinterpret_cast<const __half*>(pk + (kQsaHeadDim >> 1))[sb]);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(int((u >> (i * 4)) & 0xFu) - 8);
                s0 = fmaf(q0[i], v, s0);
                s1 = fmaf(q1[i], v, s1);
            }
            d0[r] = wave_sum(s0 * ks);
            d1[r] = wave_sum(s1 * ks);
        } else {
            float kv[8];
            load_head_8_contig_d256<KFmt>(pk, lane, kv);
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
    const float p0[4] = {
        expf(d0[0] - mn0), expf(d0[1] - mn0), expf(d0[2] - mn0), expf(d0[3] - mn0)
    };
    m0 = mn0;
    l0 = fmaf(l0, al0, (p0[0] + p0[1]) + (p0[2] + p0[3]));

    const float mn1 = fmaxf(m1, fmaxf(fmaxf(d1[0], d1[1]), fmaxf(d1[2], d1[3])));
    const float al1 = (l1 > 0.0f) ? expf(m1 - mn1) : 0.0f;
    const float p1[4] = {
        expf(d1[0] - mn1), expf(d1[1] - mn1), expf(d1[2] - mn1), expf(d1[3] - mn1)
    };
    m1 = mn1;
    l1 = fmaf(l1, al1, (p1[0] + p1[1]) + (p1[2] + p1[3]));

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] *= al0;
        acc1[i] *= al1;
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const unsigned char* __restrict__ pv = v_ptr(p0_pos + uint32_t(r));
        if constexpr (!ApplyHadamard && VFmt == KvFormat::f16) {
            const uint4 vu = reinterpret_cast<const uint4*>(pv)[lane];
            float vv[8];
            unpack_f16_u4_to_f8(vu, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = fmaf(p0[r], vv[i], acc0[i]);
                acc1[i] = fmaf(p1[r], vv[i], acc1[i]);
            }
        } else if constexpr (!ApplyHadamard && VFmt == KvFormat::q8_0) {
            const int sb = lane >> 2;
            const uint2 vu = reinterpret_cast<const uint2*>(pv)[lane];
            const float vs = __half2float(reinterpret_cast<const __half*>(pv + kQsaHeadDim)[sb]);
            const int8_t* vq = reinterpret_cast<const int8_t*>(&vu);
            const float w0 = p0[r] * vs;
            const float w1 = p1[r] * vs;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(vq[i]);
                acc0[i] = fmaf(w0, v, acc0[i]);
                acc1[i] = fmaf(w1, v, acc1[i]);
            }
        } else if constexpr (!ApplyHadamard && VFmt == KvFormat::q4_0) {
            const int sb = lane >> 2;
            const uint32_t u = reinterpret_cast<const uint32_t*>(pv)[lane];
            const float vs = __half2float(reinterpret_cast<const __half*>(pv + (kQsaHeadDim >> 1))[sb]);
            const float w0 = p0[r] * vs;
            const float w1 = p1[r] * vs;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = float(int((u >> (i * 4)) & 0xFu) - 8);
                acc0[i] = fmaf(w0, v, acc0[i]);
                acc1[i] = fmaf(w1, v, acc1[i]);
            }
        } else {
            float vv[8];
            load_head_8_contig_d256<VFmt>(pv, lane, vv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = fmaf(p0[r], vv[i], acc0[i]);
                acc1[i] = fmaf(p1[r], vv[i], acc1[i]);
            }
        }
    }
}

template <KvFormat KFmt, KvFormat VFmt, bool ApplyHadamard>
__global__ __launch_bounds__(128)
void qsa_verify_attn_split_kv_tree_device_kernel(
    const float* __restrict__ q,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ kv_pt_base,
    uint32_t kv_pt_stride,
    const unsigned char* __restrict__ d_tree_k,
    const unsigned char* __restrict__ d_tree_v,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_tree_depth,
    const uint32_t* __restrict__ d_tree_anc_mask,
    uint32_t tokens_per_seq,
    const int32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml) {
    const uint32_t split = blockIdx.x; // 0 .. kQsaVerifySplits - 1 (32)
    const uint32_t gt    = blockIdx.y; // 0 .. n_seqs * tokens_per_seq - 1
    const int kh         = int(blockIdx.z); // 0 .. 1
    const int lane       = int(threadIdx.x & 31u);
    const int wave       = int(threadIdx.x >> 5); // 0 .. 3
    const int qh0        = kh * kQsaGqaRatio + wave * 2;

    const uint32_t s     = d_sess_ids ? (gt / tokens_per_seq) : 0u;
    const uint32_t sid   = d_sess_ids ? d_sess_ids[s] : 0u;
    const int32_t* kv_pt = (d_sess_ids && kv_pt_base)
        ? (kv_pt_base + size_t(sid) * size_t(kv_pt_stride))
        : kv_pt_base;

    const uint32_t pos0         = d_pos0[s];
    const uint32_t b_committed  = pos0 >> 2;
    const uint32_t d_i          = uint32_t(d_tree_depth[gt]);
    const uint32_t pos          = pos0 + d_i;
    const uint32_t seq_len      = pos + 1u;
    const uint32_t n_vis_blocks = seq_len >> 2;
    const uint32_t n_tail       = seq_len & 3u;
    const bool use_sparse = (selected_blocks != nullptr) && (n_vis_blocks > uint32_t(kQsaTopKBlocks));

    const uint32_t active_splits = ApplyHadamard
        ? (use_sparse
            ? uint32_t(kQsaVerifySplits)
            : min(uint32_t(kQsaVerifySplits), max(1u, (seq_len + 15u) >> 4)))
        : ((seq_len <= 256u)
            ? 8u
            : (use_sparse
                ? uint32_t(kQsaVerifySplits)
                : min(uint32_t(kQsaVerifySplits), max(1u, (pos + 15u) >> 4))));

    const size_t ml_idx0 = ((size_t(gt) * kQsaNumHeads + size_t(qh0)) * kQsaVerifySplits + size_t(split)) * 2u;
    const size_t ml_idx1 = ((size_t(gt) * kQsaNumHeads + size_t(qh0 + 1)) * kQsaVerifySplits + size_t(split)) * 2u;
    if (split >= active_splits) {
        if (lane == 0) {
            partial_ml[ml_idx0 + 0u] = -INFINITY;
            partial_ml[ml_idx0 + 1u] = 0.0f;
            partial_ml[ml_idx1 + 0u] = -INFINITY;
            partial_ml[ml_idx1 + 1u] = 0.0f;
        }
        return;
    }

    const uint64_t path_nibbles = extract_tree_path_nibbles(
        d_tree_anc_mask[gt], d_tree_depth + size_t(s) * size_t(tokens_per_seq), tokens_per_seq);

    const float* __restrict__ q_tok = q + size_t(gt) * (kQsaNumHeads * kQsaHeadDim);
    float q0[8], q1[8];
    load_scaled_q_one(q_tok, qh0, lane, q0);
    load_scaled_q_one(q_tok, qh0 + 1, lane, q1);
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kQsaHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kQsaHeadDim));
    constexpr size_t k_tok_bytes = size_t(kQsaNumKvHeads) * k_row_bytes;
    constexpr size_t v_tok_bytes = size_t(kQsaNumKvHeads) * v_row_bytes;
    const unsigned char* __restrict__ base_k = cache_k + size_t(kh) * k_row_bytes;
    const unsigned char* __restrict__ base_v = cache_v + size_t(kh) * v_row_bytes;
    const unsigned char* __restrict__ tree_base_k =
        d_tree_k + (size_t(s) * size_t(tokens_per_seq) * kQsaNumKvHeads + size_t(kh)) * k_row_bytes;
    const unsigned char* __restrict__ tree_base_v =
        d_tree_v + (size_t(s) * size_t(tokens_per_seq) * kQsaNumKvHeads + size_t(kh)) * v_row_bytes;

    auto do_attend_4_committed = [&](uint32_t base_slot) {
        if constexpr (ApplyHadamard) {
            attend_4_kv_slots_pair_q_exact<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        } else {
            attend_4_kv_slots_pair_q<KFmt, VFmt>(
                base_slot, base_k, base_v, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    };
    auto do_attend_4_logical = [&](uint32_t p0_pos) {
        attend_4_logical_tree_pair_q<KFmt, VFmt, ApplyHadamard>(
            p0_pos, pos0, path_nibbles, kv_pt,
            base_k, base_v, tree_base_k, tree_base_v,
            lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
    };
    auto do_attend_1_logical = [&](uint32_t p) {
        const unsigned char* pk;
        const unsigned char* pv;
        if (p < pos0) {
            const uint32_t slot = map_kv_slot(kv_pt, p);
            pk = base_k + size_t(slot) * k_tok_bytes;
            pv = base_v + size_t(slot) * v_tok_bytes;
        } else {
            const uint32_t node_j = tree_path_node_at(path_nibbles, p - pos0);
            pk = tree_base_k + size_t(node_j) * k_tok_bytes;
            pv = tree_base_v + size_t(node_j) * v_tok_bytes;
        }
        if constexpr (ApplyHadamard) {
            attend_1_kv_slot_pair_q_exact<KFmt, VFmt>(
                0u, pk, pv, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        } else {
            attend_1_kv_slot_pair_q<KFmt, VFmt>(
                0u, pk, pv, lane, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    };

    if (!use_sparse) {
        if constexpr (!ApplyHadamard) {
            if (split == 0u) {
                do_attend_1_logical(pos);
            }
            const uint32_t prev_len = pos;
            if (prev_len > 0u) {
                const uint32_t chunk = (seq_len <= 256u)
                    ? ((((prev_len + 7u) >> 3) + 3u) & ~3u)
                    : ((((prev_len + active_splits - 1u) / active_splits) + 3u) & ~3u);
                const uint32_t s_begin = min(prev_len, split * chunk);
                const uint32_t s_end   = min(prev_len, s_begin + chunk);
                uint32_t p = s_begin;
                for (; p + 4u <= s_end; p += 4u) {
                    if (p + 4u <= pos0) {
                        do_attend_4_committed(map_kv_block_base_slot(kv_pt, p >> 2));
                    } else {
                        do_attend_4_logical(p);
                    }
                }
                for (; p < s_end; ++p) {
                    do_attend_1_logical(p);
                }
            }
        } else {
            const uint32_t chunk   = (((seq_len + active_splits - 1u) / active_splits) + 3u) & ~3u;
            const uint32_t s_begin = min(seq_len, split * chunk);
            const uint32_t s_end   = min(seq_len, s_begin + chunk);
            uint32_t p = s_begin;
            for (; p + 4u <= s_end; p += 4u) {
                if (p + 4u <= pos0) {
                    do_attend_4_committed(map_kv_block_base_slot(kv_pt, p >> 2));
                } else {
                    do_attend_4_logical(p);
                }
            }
            for (; p < s_end; ++p) {
                do_attend_1_logical(p);
            }
        }
    } else {
        const uint32_t n_sel = selected_counts
            ? min(selected_counts[gt], uint32_t(kQsaTopKBlocks))
            : uint32_t(kQsaTopKBlocks);
        const uint32_t b_chunk = (n_sel + active_splits - 1u) / active_splits;
        const uint32_t b_begin = min(n_sel, split * b_chunk);
        const uint32_t b_end   = min(n_sel, b_begin + b_chunk);
        const int32_t* __restrict__ sel_tok = selected_blocks + size_t(gt) * size_t(kQsaTopKBlocks);
        for (uint32_t bi = b_begin; bi < b_end; ++bi) {
            const uint32_t blk = uint32_t(sel_tok[bi]);
            if (blk < b_committed) {
                do_attend_4_committed(map_kv_block_base_slot(kv_pt, blk));
            } else {
                do_attend_4_logical(blk << 2);
            }
        }
        if (split == 0u && n_tail > 0u) {
            const uint32_t tail_base = n_vis_blocks << 2;
            for (uint32_t r = 0u; r < n_tail; ++r) {
                do_attend_1_logical(tail_base + r);
            }
        }
    }

    float* __restrict__ po0 = partial_o +
        ((size_t(gt) * kQsaNumHeads + size_t(qh0)) * kQsaVerifySplits + size_t(split)) * kQsaHeadDim;
    float* __restrict__ po1 = partial_o +
        ((size_t(gt) * kQsaNumHeads + size_t(qh0 + 1)) * kQsaVerifySplits + size_t(split)) * kQsaHeadDim;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        po0[(b << 5) + lane] = acc0[b];
        po1[(b << 5) + lane] = acc1[b];
    }
    if (lane == 0) {
        partial_ml[ml_idx0 + 0u] = m0;
        partial_ml[ml_idx0 + 1u] = l0;
        partial_ml[ml_idx1 + 0u] = m1;
        partial_ml[ml_idx1 + 1u] = l1;
    }
}

__global__ __launch_bounds__(128)
void qsa_commit_all_layers_device_tree_kernel(
    QsaTreeCommitLayers layers,
    uint32_t k_tok_u4,
    uint32_t v_tok_u4,
    const int32_t* __restrict__ page_table,
    uint32_t page_table_stride,
    float* __restrict__ tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const unsigned char* __restrict__ d_tree_k_all,
    size_t tree_k_layer_stride_bytes,
    const unsigned char* __restrict__ d_tree_v_all,
    size_t tree_v_layer_stride_bytes,
    const float* __restrict__ d_tree_idx_k_raw_all,
    size_t tree_idx_k_layer_stride_floats,
    const uint32_t* __restrict__ d_sess_ids,
    const uint32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_accept_nodes,
    uint32_t accept_stride,
    const int32_t* __restrict__ d_n_accept,
    uint32_t tokens_per_seq,
    float log2_theta_scale) {
    const int fa      = int(blockIdx.x);
    const uint32_t s  = blockIdx.y;
    const int tid     = int(threadIdx.x);
    const int32_t na  = d_n_accept[s];
    if (na <= 0) return;

    const uint32_t max_na = (tokens_per_seq < accept_stride) ? tokens_per_seq : accept_stride;
    const uint32_t na_u   = (uint32_t(na) <= max_na) ? uint32_t(na) : max_na;
    const uint32_t sid    = d_sess_ids ? d_sess_ids[s] : 0u;
    const uint32_t pos0   = d_pos0[s];
    const int32_t* pt_row = (page_table && d_sess_ids)
        ? (page_table + size_t(sid) * size_t(page_table_stride))
        : page_table;
    const int32_t* __restrict__ acc_s = d_accept_nodes + size_t(s) * size_t(accept_stride);

    // 1. Copy winning path raw quantized K & V rows into committed paged/linear KV slots.
    const uint4* __restrict__ src_k = reinterpret_cast<const uint4*>(
        d_tree_k_all + size_t(fa) * tree_k_layer_stride_bytes);
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(
        d_tree_v_all + size_t(fa) * tree_v_layer_stride_bytes);
    uint4* __restrict__ dst_k = reinterpret_cast<uint4*>(layers.cache_k[fa]);
    uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(layers.cache_v[fa]);

    for (uint32_t k = 0u; k < na_u; ++k) {
        const uint32_t node_k = uint32_t(acc_s[k]);
        if (node_k >= tokens_per_seq) continue;
        const size_t src_slot = size_t(s) * size_t(tokens_per_seq) + size_t(node_k);
        const size_t dst_slot = size_t(map_kv_slot(pt_row, pos0 + k));
        for (uint32_t u = uint32_t(tid); u < k_tok_u4; u += 128u) {
            dst_k[dst_slot * size_t(k_tok_u4) + u] = src_k[src_slot * size_t(k_tok_u4) + u];
        }
        for (uint32_t u = uint32_t(tid); u < v_tok_u4; u += 128u) {
            dst_v[dst_slot * size_t(v_tok_u4) + u] = src_v[src_slot * size_t(v_tok_u4) + u];
        }
    }

    // 2. Wave 0 pools newly completed 4-token k_pooled blocks, then rebuilds tail_k_raw
    //    strictly after reading previous tail_k_raw (zero hazard, zero prior snapshot needed).
    if (tid >= 32) return;
    const int lane = tid;

    uint16_t* __restrict__ kp_dst = layers.k_pooled[fa];
    const float* __restrict__ ik_nw = layers.idx_k_norm_w[fa];
    float* __restrict__ tail_dst = tail_k_raw_base +
        (d_sess_ids ? size_t(sid) * tail_session_stride_floats : size_t(0)) +
        size_t(fa) * tail_layer_stride_floats;
    const float* __restrict__ tree_ik_s = d_tree_idx_k_raw_all +
        size_t(fa) * tree_idx_k_layer_stride_floats +
        size_t(s) * size_t(tokens_per_seq) * kQsaIdxHeadDim;

    const uint32_t new_pos = pos0 + na_u;
    const uint32_t b_begin = pos0 >> 2;
    const uint32_t b_end   = new_pos >> 2;

    if (b_end == b_begin) {
        for (uint32_t k = 0u; k < na_u; ++k) {
            const uint32_t node_k = uint32_t(acc_s[k]);
            if (node_k >= tokens_per_seq) continue;
            const uint32_t rem = (pos0 + k) & 3u;
            const float* __restrict__ src = tree_ik_s + size_t(node_k) * kQsaIdxHeadDim;
            float* __restrict__ dst = tail_dst + size_t(rem) * kQsaIdxHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int d = (b << 5) + lane;
                dst[d] = src[d];
            }
        }
        return;
    }

    auto commit_raw_k_ptr = [&](uint32_t p) -> const float* {
        if (p < pos0) {
            return tail_dst + size_t(p & 3u) * kQsaIdxHeadDim;
        }
        const uint32_t node_k = uint32_t(acc_s[p - pos0]);
        return tree_ik_s + size_t(node_k) * kQsaIdxHeadDim;
    };

    for (uint32_t blk = b_begin; blk < b_end; ++blk) {
        const uint32_t p0 = blk << 2;
        const float* __restrict__ r0 = commit_raw_k_ptr(p0 + 0u);
        const float* __restrict__ r1 = commit_raw_k_ptr(p0 + 1u);
        const float* __restrict__ r2 = commit_raw_k_ptr(p0 + 2u);
        const float* __restrict__ r3 = commit_raw_k_ptr(p0 + 3u);
        float mean_v[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            mean_v[b] = 0.25f * (((r0[d] + r1[d]) + r2[d]) + r3[d]);
        }
        pool_and_store_idx_block_wave(mean_v, ik_nw, blk, kp_dst, pt_row, log2_theta_scale);
    }

    // Because b_end > (pos0 >> 2), tail_base = (b_end << 2) is strictly > pos0.
    const uint32_t new_rem   = new_pos & 3u;
    const uint32_t tail_base = b_end << 2;
    for (uint32_t r = 0u; r < new_rem; ++r) {
        const uint32_t node_k = uint32_t(acc_s[tail_base + r - pos0]);
        if (node_k >= tokens_per_seq) continue;
        const float* __restrict__ src = tree_ik_s + size_t(node_k) * kQsaIdxHeadDim;
        float* __restrict__ dst = tail_dst + size_t(r) * kQsaIdxHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = (b << 5) + lane;
            dst[d] = src[d];
        }
    }
}

inline const int32_t* session_page_table(const int32_t* page_table, uint32_t stride, uint32_t session_id) {
    return page_table ? (page_table + size_t(session_id) * size_t(stride)) : nullptr;
}

} // namespace

// ============================================================================
// Public Host Launchers
// ============================================================================

void qsa_bms_clear_session_sealed(
    uint8_t* bms_sealed,
    const int32_t* page_table_row,
    uint32_t num_logical_pages,
    hipStream_t stream) {
    if (!bms_sealed || !page_table_row || num_logical_pages == 0u) return;
    const uint32_t grid_x = (num_logical_pages + 255u) >> 8;
    hipLaunchKernelGGL(
        qsa_bms_clear_session_sealed_kernel,
        dim3(grid_x),
        dim3(256),
        0,
        stream,
        bms_sealed, page_table_row, num_logical_pages);
    hip_check(hipGetLastError());
}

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

void qsa_qkv_and_idx_decode_q8_0_bf16(
    const g4::quant::TensorRef& w_q,
    const g4::quant::TensorRef& w_k,
    const g4::quant::TensorRef& w_v,
    const g4::quant::TensorRef& w_idx_q,
    const g4::quant::TensorRef& w_idx_k,
    const float* x_f32,
    const g4::quant::BlockQ8_1* x_q8,
    float* y_q,
    float* y_k,
    float* y_v,
    float* idx_q_out,
    float* idx_k_out,
    int batch,
    hipStream_t stream) {
    require(w_q.ptr && w_k.ptr && w_v.ptr && w_idx_q.ptr && w_idx_k.ptr,
            "qsa_qkv_and_idx_decode_q8_0_bf16: null weight pointer");
    require(x_f32 && y_q && y_k && y_v && idx_q_out && idx_k_out,
            "qsa_qkv_and_idx_decode_q8_0_bf16: null activation/output pointer");
    require(batch > 0, "qsa_qkv_and_idx_decode_q8_0_bf16: batch must be > 0");
    require(w_q.dtype == g4::quant::GgmlType::Q8_0 &&
            w_k.dtype == g4::quant::GgmlType::Q8_0 &&
            w_v.dtype == g4::quant::GgmlType::Q8_0,
            "qsa_qkv_and_idx_decode_q8_0_bf16: QKV weights must be Q8_0");
    require(w_idx_q.dtype == g4::quant::GgmlType::BF16 &&
            w_idx_k.dtype == g4::quant::GgmlType::BF16,
            "qsa_qkv_and_idx_decode_q8_0_bf16: indexer weights must be BF16");
    require(w_q.cols == w_k.cols && w_q.cols == w_v.cols &&
            w_q.cols == w_idx_q.cols && w_q.cols == w_idx_k.cols &&
            w_q.cols > 0 && (w_q.cols & 31) == 0,
            "qsa_qkv_and_idx_decode_q8_0_bf16: cols must match and be divisible by 32");
    require(w_q.rows > 0 && w_k.rows > 0 && w_v.rows > 0 &&
            w_idx_q.rows > 0 && w_idx_k.rows > 0,
            "qsa_qkv_and_idx_decode_q8_0_bf16: rows must be > 0");

    constexpr int kQkvRowsPerWave = 2;
    constexpr int kIdxRowsPerCta  = 4;
    constexpr int kQkvRowsPerCta  = 4 * kQkvRowsPerWave; // 8

    const int cta_q      = (w_q.rows + kQkvRowsPerCta - 1) / kQkvRowsPerCta;
    const int cta_k      = (w_k.rows + kQkvRowsPerCta - 1) / kQkvRowsPerCta;
    const int cta_v      = (w_v.rows + kQkvRowsPerCta - 1) / kQkvRowsPerCta;
    const int cta_qk     = cta_q + cta_k;
    const int n_qkv_ctas = cta_qk + cta_v;
    const int n_idx_ctas = (w_idx_q.rows + w_idx_k.rows + kIdxRowsPerCta - 1) / kIdxRowsPerCta;
    const dim3 grid(static_cast<uint32_t>(n_idx_ctas + n_qkv_ctas), static_cast<uint32_t>(batch));

    const bool soa_qkv = w_q.is_soa && w_k.is_soa && w_v.is_soa && g4::quant::soa_q8_0_is_row_local(w_q.cols);
    const bool any_soa = w_q.is_soa || w_k.is_soa || w_v.is_soa;
    require(!any_soa || soa_qkv,
            "qsa_qkv_and_idx_decode_q8_0_bf16: mixed or non-row-local QKV SoA layout");

    if (batch >= 2 && batch <= 8 && x_q8 != nullptr) {
        const int b8_cta_q   = (w_q.rows + 3) / 4;
        const int b8_cta_k   = (w_k.rows + 3) / 4;
        const int b8_cta_v   = (w_v.rows + 3) / 4;
        const int b8_cta_qk  = b8_cta_q + b8_cta_k;
        const int b8_n_qkv   = b8_cta_qk + b8_cta_v;
        const int b8_n_idx   = (w_idx_q.rows + w_idx_k.rows + 3) / 4;
        const dim3 b8_grid(static_cast<uint32_t>(b8_n_idx + b8_n_qkv));
        auto launch_b8 = [&]<bool Soa>() {
            if (batch == 8) {
                hipLaunchKernelGGL(
                    (qsa_qkv_and_idx_b8_q8_0_bf16_kernel<Soa, false, 8>),
                    b8_grid, dim3(128), 0, stream,
                    static_cast<const uint8_t*>(w_q.ptr),
                    static_cast<const uint8_t*>(w_k.ptr),
                    static_cast<const uint8_t*>(w_v.ptr),
                    static_cast<const uint16_t*>(w_idx_q.ptr),
                    static_cast<const uint16_t*>(w_idx_k.ptr),
                    x_f32, x_q8, y_q, y_k, y_v, idx_q_out, idx_k_out,
                    w_q.rows, w_k.rows, w_v.rows,
                    b8_cta_q, b8_cta_qk, b8_n_idx,
                    w_idx_q.rows, w_idx_k.rows, w_q.cols, 8);
            } else {
                hipLaunchKernelGGL(
                    (qsa_qkv_and_idx_b8_q8_0_bf16_kernel<Soa, false, 0>),
                    b8_grid, dim3(128), 0, stream,
                    static_cast<const uint8_t*>(w_q.ptr),
                    static_cast<const uint8_t*>(w_k.ptr),
                    static_cast<const uint8_t*>(w_v.ptr),
                    static_cast<const uint16_t*>(w_idx_q.ptr),
                    static_cast<const uint16_t*>(w_idx_k.ptr),
                    x_f32, x_q8, y_q, y_k, y_v, idx_q_out, idx_k_out,
                    w_q.rows, w_k.rows, w_v.rows,
                    b8_cta_q, b8_cta_qk, b8_n_idx,
                    w_idx_q.rows, w_idx_k.rows, w_q.cols, batch);
            }
        };
        if (soa_qkv) launch_b8.template operator()<true>();
        else         launch_b8.template operator()<false>();
        hip_check(hipGetLastError());
        return;
    }

    auto launch_qsa_qkv = [&]<bool PreQ, bool Soa, bool NT>() {
        hipLaunchKernelGGL(
            (qsa_qkv_and_idx_decode_q8_0_bf16_kernel<kQkvRowsPerWave, kIdxRowsPerCta, PreQ, Soa, NT>),
            grid, dim3(128), 0, stream,
            static_cast<const uint8_t*>(w_q.ptr),
            static_cast<const uint8_t*>(w_k.ptr),
            static_cast<const uint8_t*>(w_v.ptr),
            static_cast<const uint16_t*>(w_idx_q.ptr),
            static_cast<const uint16_t*>(w_idx_k.ptr),
            x_f32, PreQ ? x_q8 : nullptr,
            y_q, y_k, y_v, idx_q_out, idx_k_out,
            w_q.rows, w_k.rows, w_v.rows,
            cta_q, cta_qk, n_idx_ctas,
            w_idx_q.rows, w_idx_k.rows,
            w_q.cols);
    };

    if (x_q8 != nullptr) {
        if (soa_qkv) launch_qsa_qkv.template operator()<true, true, true>();
        else         launch_qsa_qkv.template operator()<true, false, false>();
    } else {
        if (soa_qkv) launch_qsa_qkv.template operator()<false, true, true>();
        else         launch_qsa_qkv.template operator()<false, false, false>();
    }
    hip_check(hipGetLastError());
}

void qsa_qkv_and_idx_decode_f16_bf16(
    const g4::quant::TensorRef& w_q,
    const g4::quant::TensorRef& w_k,
    const g4::quant::TensorRef& w_v,
    const g4::quant::TensorRef& w_idx_q,
    const g4::quant::TensorRef& w_idx_k,
    const float* x_f32,
    const __half* x_f16,
    float* y_q,
    float* y_k,
    float* y_v,
    float* idx_q_out,
    float* idx_k_out,
    int batch,
    hipStream_t stream) {
    require(w_q.ptr && w_k.ptr && w_v.ptr && w_idx_q.ptr && w_idx_k.ptr,
            "qsa_qkv_and_idx_decode_f16_bf16: null weight pointer");
    require(x_f32 && y_q && y_k && y_v && idx_q_out && idx_k_out,
            "qsa_qkv_and_idx_decode_f16_bf16: null activation/output pointer");
    require(batch > 0, "qsa_qkv_and_idx_decode_f16_bf16: batch must be > 0");
    require(w_q.dtype == g4::quant::GgmlType::Q8_0 &&
            w_k.dtype == g4::quant::GgmlType::Q8_0 &&
            w_v.dtype == g4::quant::GgmlType::Q8_0,
            "qsa_qkv_and_idx_decode_f16_bf16: QKV weights must be Q8_0");
    require(w_idx_q.dtype == g4::quant::GgmlType::BF16 &&
            w_idx_k.dtype == g4::quant::GgmlType::BF16,
            "qsa_qkv_and_idx_decode_f16_bf16: indexer weights must be BF16");
    require(w_q.cols == w_k.cols && w_q.cols == w_v.cols &&
            w_q.cols == w_idx_q.cols && w_q.cols == w_idx_k.cols &&
            w_q.cols > 0 && (w_q.cols & 31) == 0,
            "qsa_qkv_and_idx_decode_f16_bf16: cols must match and be divisible by 32");
    require(w_q.rows > 0 && w_k.rows > 0 && w_v.rows > 0 &&
            w_idx_q.rows > 0 && w_idx_k.rows > 0,
            "qsa_qkv_and_idx_decode_f16_bf16: rows must be > 0");

    const bool soa_qkv = w_q.is_soa && w_k.is_soa && w_v.is_soa && g4::quant::soa_q8_0_is_row_local(w_q.cols);
    const bool any_soa = w_q.is_soa || w_k.is_soa || w_v.is_soa;
    require(!any_soa || soa_qkv,
            "qsa_qkv_and_idx_decode_f16_bf16: mixed or non-row-local QKV SoA layout");

    if (batch == 1) {
        constexpr int kQkvRowsPerWave = 2;
        constexpr int kIdxRowsPerCta  = 4;
        constexpr int kQkvRowsPerCta  = 4 * kQkvRowsPerWave; // 8

        const int cta_q      = (w_q.rows + kQkvRowsPerCta - 1) / kQkvRowsPerCta;
        const int cta_k      = (w_k.rows + kQkvRowsPerCta - 1) / kQkvRowsPerCta;
        const int cta_v      = (w_v.rows + kQkvRowsPerCta - 1) / kQkvRowsPerCta;
        const int cta_qk     = cta_q + cta_k;
        const int n_qkv_ctas = cta_qk + cta_v;
        const int n_idx_ctas = (w_idx_q.rows + w_idx_k.rows + kIdxRowsPerCta - 1) / kIdxRowsPerCta;
        const dim3 grid(static_cast<uint32_t>(n_idx_ctas + n_qkv_ctas), 1u);

        auto launch_b1 = [&]<bool FromF16, bool Soa, bool NT>() {
            hipLaunchKernelGGL(
                (qsa_qkv_and_idx_decode_f16_bf16_kernel<kQkvRowsPerWave, kIdxRowsPerCta, FromF16, Soa, NT>),
                grid, dim3(128), 0, stream,
                static_cast<const uint8_t*>(w_q.ptr),
                static_cast<const uint8_t*>(w_k.ptr),
                static_cast<const uint8_t*>(w_v.ptr),
                static_cast<const uint16_t*>(w_idx_q.ptr),
                static_cast<const uint16_t*>(w_idx_k.ptr),
                x_f32, FromF16 ? x_f16 : nullptr,
                y_q, y_k, y_v, idx_q_out, idx_k_out,
                w_q.rows, w_k.rows, w_v.rows,
                cta_q, cta_qk, n_idx_ctas,
                w_idx_q.rows, w_idx_k.rows, w_q.cols);
        };
        if (x_f16 != nullptr) {
            if (soa_qkv) launch_b1.template operator()<true, true, true>();
            else         launch_b1.template operator()<true, false, false>();
        } else {
            if (soa_qkv) launch_b1.template operator()<false, true, true>();
            else         launch_b1.template operator()<false, false, false>();
        }
        hip_check(hipGetLastError());
        return;
    }

    // Batched TileB = 16 single-pass (gy = ceil(batch / 16)); gate non-temporal loads on gy == 1!
    const int cta_q   = (w_q.rows + 3) / 4;
    const int cta_k   = (w_k.rows + 3) / 4;
    const int cta_v   = (w_v.rows + 3) / 4;
    const int cta_qk  = cta_q + cta_k;
    const int n_qkv   = cta_qk + cta_v;
    const int n_idx   = (w_idx_q.rows + w_idx_k.rows + 3) / 4;
    const int gy      = (batch + 15) / 16;
    const dim3 grid(static_cast<uint32_t>(n_idx + n_qkv), static_cast<uint32_t>(gy));

    auto launch_tileb = [&]<bool Soa, bool NT, int StaticB, bool FromF16>() {
        hipLaunchKernelGGL(
            (qsa_qkv_and_idx_tileb_f16_bf16_kernel<Soa, NT, StaticB, FromF16>),
            grid, dim3(128), 0, stream,
            static_cast<const uint8_t*>(w_q.ptr),
            static_cast<const uint8_t*>(w_k.ptr),
            static_cast<const uint8_t*>(w_v.ptr),
            static_cast<const uint16_t*>(w_idx_q.ptr),
            static_cast<const uint16_t*>(w_idx_k.ptr),
            x_f32, FromF16 ? x_f16 : nullptr,
            y_q, y_k, y_v, idx_q_out, idx_k_out,
            w_q.rows, w_k.rows, w_v.rows,
            cta_q, cta_qk, n_idx,
            w_idx_q.rows, w_idx_k.rows, w_q.cols, batch);
    };

    if (x_f16 != nullptr) {
        if (gy == 1) {
            auto dispatch_b = [&]<bool Soa, bool NT>() {
                switch (batch) {
                    case  2: launch_tileb.template operator()<Soa, NT,  2, true>(); break;
                    case  4: launch_tileb.template operator()<Soa, NT,  4, true>(); break;
                    case  8: launch_tileb.template operator()<Soa, NT,  8, true>(); break;
                    case 12: launch_tileb.template operator()<Soa, NT, 12, true>(); break;
                    case 16: launch_tileb.template operator()<Soa, NT, 16, true>(); break;
                    default: launch_tileb.template operator()<Soa, NT,  0, true>(); break;
                }
            };
            if (soa_qkv) dispatch_b.template operator()<true, true>();
            else         dispatch_b.template operator()<false, false>();
        } else {
            // gy > 1 (batch > 16): force cached weight loads so blockIdx.y >= 1 hits MALL/L2.
            if (soa_qkv) launch_tileb.template operator()<true,  false, 0, true>();
            else         launch_tileb.template operator()<false, false, 0, true>();
        }
    } else {
        if (soa_qkv) launch_tileb.template operator()<true,  false, 0, false>();
        else         launch_tileb.template operator()<false, false, 0, false>();
    }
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
    hipStream_t stream,
    const uint32_t* d_pos_thw_opt,
    const uint32_t* d_pool_pos_thw_opt) {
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
        if (d_pos_thw_opt && !d_pool_pos_thw_opt) {
            const uint32_t b_begin = start_pos >> 2;
            const uint32_t b_end   = (start_pos + uint32_t(tokens)) >> 2;
            require(!(b_end > b_begin && (start_pos & 3u) != 0u),
                    "qsa_qkv_prep_and_store_prefill: d_pool_pos_thw_opt is required when "
                    "d_pos_thw_opt is set and a cross-chunk 4-token pool completes (start_pos % 4 != 0)");
        }
    }

    const float log2_theta_scale = host_imrope_log2_theta_scale();
    const int32_t* kv_pt = session_page_table(
        kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);
    const uint32_t n_head_blocks = idx_q_raw
        ? uint32_t(kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads)
        : uint32_t(kQsaNumHeads + kQsaNumKvHeads);

    const bool has_bms = kv_transform_has_bms(kv_cache.kv_transform);
    if (has_bms) {
        require(bms_has_stage(kv_cache),
                "qsa_qkv_prep_and_store_prefill: BMS requires FP32 staging and page metadata");
        require(uint32_t(tokens) <= kKvPageTokens - (start_pos & kKvPageMask),
                "qsa_qkv_prep_and_store_prefill: use qsa_bms_prefill for multi-page BMS");
    }
    if (kv_cache.kv_transform == KvTransform::none) {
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
                start_pos, log2_theta_scale, d_pos_thw_opt);
        });
        hip_check(hipGetLastError());
    } else {
        const bool has_hadamard = kv_transform_has_hadamard(kv_cache.kv_transform);
        dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
            if (has_bms && start_pos != 0u && (start_pos & kKvPageMask) == 0u) {
                launch_bms_seal_previous_page<KF, VF>(kv_cache, kv_pt, start_pos, nullptr, stream);
            }
            auto launch_prep = [&]<bool H, bool B>() {
                hipLaunchKernelGGL(
                    (qsa_qkv_prep_prefill_transform_kernel<KF, VF, H, B>),
                    dim3(n_head_blocks, uint32_t(tokens)),
                    dim3(32),
                    0,
                    stream,
                    q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                    q_out, gate_out,
                    static_cast<unsigned char*>(kv_cache.cache_k),
                    static_cast<unsigned char*>(kv_cache.cache_v),
                    kv_pt,
                    kv_cache.bms_stage, kv_cache.bms_sealed,
                    idx_q_raw, idx_q_norm_w, idx_q_out,
                    start_pos, log2_theta_scale, d_pos_thw_opt);
                hip_check(hipGetLastError());
            };
            if (has_hadamard && has_bms)      launch_prep.template operator()<true, true>();
            else if (has_hadamard)            launch_prep.template operator()<true, false>();
            else                              launch_prep.template operator()<false, true>();
        });
    }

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
            idx_pt, start_pos, uint32_t(tokens), log2_theta_scale,
            d_pos_thw_opt, d_pool_pos_thw_opt);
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
    hipStream_t stream,
    const uint32_t* d_rope_positions_opt,
    const uint32_t* d_pool_pos0_thw_opt) {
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

    if (kv_cache.kv_transform == KvTransform::none) {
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
                log2_theta_scale,
                d_rope_positions_opt,
                d_pool_pos0_thw_opt);
        });
        hip_check(hipGetLastError());
    } else {
        const bool has_hadamard = kv_transform_has_hadamard(kv_cache.kv_transform);
        const bool has_bms      = kv_transform_has_bms(kv_cache.kv_transform);
        if (has_bms) {
            require(bms_has_stage(kv_cache),
                    "qsa_qkv_prep_and_store_decode: BMS requires FP32 staging and page metadata");
        }
        dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
            if (has_bms) {
                launch_bms_seal_previous_page<KF, VF>(kv_cache, kv_pt, 0u, device_pos, stream);
            }
            auto launch_dec = [&]<bool H, bool B>() {
                hipLaunchKernelGGL(
                    (qsa_qkv_prep_decode_transform_kernel<KF, VF, H, B>),
                    dim3(grid_blocks),
                    dim3(32),
                    0,
                    stream,
                    q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                    q_out, gate_out,
                    static_cast<unsigned char*>(kv_cache.cache_k),
                    static_cast<unsigned char*>(kv_cache.cache_v),
                    kv_pt,
                    kv_cache.bms_stage, kv_cache.bms_sealed,
                    idx_q_raw, idx_k_raw, idx_q_norm_w, idx_k_norm_w, idx_q_out,
                    idx_cache ? idx_cache->k_pooled : nullptr,
                    idx_cache ? idx_cache->tail_k_raw : nullptr,
                    idx_cache ? idx_cache->k_raw_optional : nullptr,
                    idx_pt,
                    device_pos,
                    log2_theta_scale,
                    d_rope_positions_opt,
                    d_pool_pos0_thw_opt);
            };
            if (has_hadamard && has_bms)      launch_dec.template operator()<true, true>();
            else if (has_hadamard)            launch_dec.template operator()<true, false>();
            else                              launch_dec.template operator()<false, true>();
        });
        hip_check(hipGetLastError());
    }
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
    const bool is_wmma_arch =
        g4::gpu_arch::is_supported_wmma_arch(g4::gpu_arch::query_gpu_arch().gcn_arch_name);
    if (is_wmma_arch) {
        const uint32_t grid_x = std::min(128u, std::max(1u, (max_vis + 63u) >> 6));
        const uint32_t grid_y = (uint32_t(tokens) + 7u) >> 3;
        hipLaunchKernelGGL(
            qsa_indexer_score_prefill_wmma_kernel,
            dim3(grid_x, grid_y),
            dim3(256),
            0,
            stream,
            idx_q, idx_cache.k_pooled, idx_pt,
            start_pos, uint32_t(tokens),
            scores_out, scores_stride,
            score_all_tokens ? 1 : 0);
        hip_check(hipGetLastError());
        return;
    }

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
        if (!stream_is_capturing(stream) && query_coop_launch_ok(coop_fn, int(kRadixMultiCtas), 256)) {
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
    g4::quant::BlockQ8_1* out_q8_opt,
    __half* out_f16_opt) {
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
    const unsigned char* ck = static_cast<const unsigned char*>(kv_cache.cache_k);
    const unsigned char* cv = static_cast<const unsigned char*>(kv_cache.cache_v);

    if (kv_cache.kv_transform != KvTransform::none) {
        const bool has_hadamard = kv_transform_has_hadamard(kv_cache.kv_transform);
        const bool has_bms      = kv_transform_has_bms(kv_cache.kv_transform);
        if (has_bms) {
            require(kv_cache.bms_mu_k && kv_cache.bms_mu_v && kv_cache.bms_sealed,
                    "qsa_decode_attn: BMS transform requires bms_mu_k/mu_v/sealed");
        }
        const uint16_t* mu_k = has_bms ? kv_cache.bms_mu_k : nullptr;
        const uint16_t* mu_v = has_bms ? kv_cache.bms_mu_v : nullptr;
        const uint8_t*  seal = has_bms ? kv_cache.bms_sealed : nullptr;
        const int h_flag     = has_hadamard ? 1 : 0;

        if (splits == 1) {
            dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
                hipLaunchKernelGGL(
                    (qsa_decode_attn_single_transform_kernel<KF, VF>),
                    dim3(uint32_t(kQsaNumKvHeads)),
                    dim3(128),
                    0,
                    stream,
                    q, gate, ck, cv, kv_pt, mu_k, mu_v, seal,
                    device_pos, selected_blocks, selected_count, out, out_q8_opt, out_f16_opt, h_flag);
            });
            hip_check(hipGetLastError());
            return;
        }

        float* partials = static_cast<float*>(workspace);
        dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
            hipLaunchKernelGGL(
                (qsa_decode_attn_split_2q_transform_kernel<KF, VF>),
                dim3(uint32_t(splits), uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q, ck, cv, kv_pt, mu_k, mu_v, seal,
                device_pos, selected_blocks, selected_count, partials, splits);
            hip_check(hipGetLastError());

            hipLaunchKernelGGL(
                qsa_decode_attn_reduce_transform_kernel,
                dim3(uint32_t(kQsaNumHeads)),
                dim3(32),
                0,
                stream,
                partials, gate, device_pos, selected_blocks, selected_count,
                out, out_q8_opt, out_f16_opt, splits, h_flag);
            hip_check(hipGetLastError());
        });
        return;
    }

    if (splits == 1) {
        dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
            hipLaunchKernelGGL(
                (qsa_decode_attn_single_kernel<KF, VF>),
                dim3(uint32_t(kQsaNumHeads)),
                dim3(256),
                0,
                stream,
                q, gate, ck, cv,
                kv_pt, device_pos, selected_blocks, selected_count, out, out_q8_opt, out_f16_opt);
        });
        hip_check(hipGetLastError());
        return;
    }

    float* partials = static_cast<float*>(workspace);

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
            out, out_q8_opt, out_f16_opt, splits);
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
    g4::quant::BlockQ8_1* out_q8_opt,
    __half* out_f16_opt) {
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
            out, attn_ws, attn_ws_bytes, max_splits, stream, out_q8_opt, out_f16_opt);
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

    if (splits > 1 && kv_cache.kv_transform == KvTransform::none && !stream_is_capturing(stream)) {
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
                    &out_q8_opt, &out_f16_opt, &splits, &q_groups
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
        out, attn_ws, attn_ws_bytes, max_splits, stream, out_q8_opt, out_f16_opt);
}

void qsa_decode_workspace_init(
    void* workspace,
    size_t workspace_bytes,
    uint32_t max_blocks,
    int max_splits,
    hipStream_t stream) {
    const size_t scores_bytes   = qsa_align_up(size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(kQsaTopKBlocks) * sizeof(int32_t));
    const size_t count_bytes    = qsa_align_up(sizeof(uint32_t));
    const size_t radix_bytes    = qsa_radix_scratch_bytes();
    const size_t header_bytes   = scores_bytes + selected_bytes + count_bytes + radix_bytes;
    const size_t prep_bytes     = qsa_prep_scratch_bytes();
    require(workspace && workspace_bytes >= header_bytes + prep_bytes,
            "qsa_decode_workspace_init: workspace too small (use qsa_decode_workspace_bytes)");

    unsigned char* ws = static_cast<unsigned char*>(workspace);
    // Zero RadixMultiState (g_hist[2048] + done_cnt[4]).
    hip_check(hipMemsetAsync(ws + scores_bytes + selected_bytes + count_bytes, 0, radix_bytes, stream));

    // Zero split_done[16] at the start of prep_scratch.
    const size_t avail_attn_bytes = workspace_bytes - header_bytes - prep_bytes;
    int splits = std::clamp(max_splits, 1, kQsaMaxDecodeSplits);
    if (avail_attn_bytes < qsa_decode_attn_workspace_bytes(2)) {
        splits = 1;
    } else {
        while (splits > 1 && avail_attn_bytes < qsa_decode_attn_workspace_bytes(splits)) {
            --splits;
        }
    }
    const size_t used_attn_bytes = qsa_decode_attn_workspace_bytes(splits);
    const size_t split_done_bytes = qsa_align_up(size_t(kQsaNumHeads) * sizeof(uint32_t));
    hip_check(hipMemsetAsync(ws + header_bytes + used_attn_bytes, 0, split_done_bytes, stream));
}

void qsa_prep_select_and_attn_decode(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* device_pos,
    uint32_t max_blocks,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    int max_splits,
    hipStream_t stream,
    g4::quant::BlockQ8_1* out_q8_opt,
    __half* out_f16_opt,
    const uint32_t* d_rope_positions_opt,
    const uint32_t* d_pool_pos0_thw_opt) {
    require(q_gate_raw && k_in && v_in && q_norm_w && k_norm_w && device_pos && out,
            "qsa_prep_select_and_attn_decode: null required pointer");
    require(kv_cache.cache_k && kv_cache.cache_v,
            "qsa_prep_select_and_attn_decode: null KV cache pointer");
    require(idx_q_raw && idx_k_raw && idx_q_norm_w && idx_k_norm_w &&
            idx_cache.k_pooled && idx_cache.tail_k_raw,
            "qsa_prep_select_and_attn_decode: null indexer pointer");

    const size_t scores_bytes     = qsa_align_up(size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes   = qsa_align_up(size_t(kQsaTopKBlocks) * sizeof(int32_t));
    const size_t count_bytes      = qsa_align_up(sizeof(uint32_t));
    const size_t radix_bytes      = qsa_radix_scratch_bytes();
    const size_t header_bytes     = scores_bytes + selected_bytes + count_bytes + radix_bytes;
    const size_t prep_bytes       = qsa_prep_scratch_bytes();
    const size_t split_done_bytes = qsa_align_up(size_t(kQsaNumHeads) * sizeof(uint32_t));
    require(workspace && workspace_bytes >= header_bytes + prep_bytes,
            "qsa_prep_select_and_attn_decode: workspace too small (use qsa_decode_workspace_bytes)");

    unsigned char* ws = static_cast<unsigned char*>(workspace);
    float*    scores_buf   = reinterpret_cast<float*>(ws);
    int32_t*  selected_buf = reinterpret_cast<int32_t*>(ws + scores_bytes);
    uint32_t* count_buf    = reinterpret_cast<uint32_t*>(ws + scores_bytes + selected_bytes);
    void*     radix_buf    = ws + scores_bytes + selected_bytes + count_bytes;
    const size_t avail_attn_bytes = workspace_bytes - header_bytes - prep_bytes;

    int splits = std::clamp(max_splits, 1, kQsaMaxDecodeSplits);
    if (avail_attn_bytes < qsa_decode_attn_workspace_bytes(2)) {
        splits = 1;
    } else {
        while (splits > 1 && avail_attn_bytes < qsa_decode_attn_workspace_bytes(splits)) {
            --splits;
        }
    }

    const size_t used_attn_bytes = qsa_decode_attn_workspace_bytes(splits);
    float*    partials      = (splits >= 4) ? reinterpret_cast<float*>(ws + header_bytes) : nullptr;
    uint32_t* split_done    = reinterpret_cast<uint32_t*>(ws + header_bytes + used_attn_bytes);
    float*    q_scratch     = reinterpret_cast<float*>(ws + header_bytes + used_attn_bytes + split_done_bytes);
    float*    idx_q_scratch = q_scratch + size_t(kQsaNumHeads) * kQsaHeadDim;
    float*    gate_fallback = idx_q_scratch + size_t(kQsaIdxNumHeads) * kQsaIdxHeadDim;

    const float log2_theta_scale = host_imrope_log2_theta_scale();
    const int32_t* kv_pt = session_page_table(
        kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);
    const int32_t* idx_pt = session_page_table(
        idx_cache.page_table, idx_cache.page_table_stride, idx_cache.session_id);
    const bool has_custom_rope = (d_rope_positions_opt != nullptr) || (d_pool_pos0_thw_opt != nullptr);

    // Zero-spin standard-launch fast path (requires partials for >= 4 splits/head):
    //   - Default (kv_transform == none):
    //       * max_blocks <= 512: 1 single standard launch (qsa_prep_and_attn_zerospin_kernel)!
    //       * max_blocks >  512: 2 standard launches (qsa_idx_score_and_top512_zerospin_kernel +
    //                            GQA-8 grouped qsa_prep_and_attn_zerospin_kernel)!
    //   - Opt-in (kv_transform != none):
    //       * 100% HIP-Graph safe: prep+store(+seal if full) -> optional zero-spin indexer/top-512 ->
    //         GQA-8 grouped KV-shared qsa_decode_attn_zerospin_transform_kernel!
    if (partials != nullptr) {
        auto* ck = static_cast<unsigned char*>(kv_cache.cache_k);
        auto* cv = static_cast<unsigned char*>(kv_cache.cache_v);
        auto* st = static_cast<RadixMultiState*>(radix_buf);
        const bool need_sparse_stage = (max_blocks > uint32_t(kQsaTopKBlocks));
        const uint32_t gqa_splits = (splits >= 32) ? 32u : ((splits >= 16) ? 16u : ((splits >= 8) ? 8u : 4u));
        const uint32_t attn_grid_ctas = std::max<uint32_t>(
            uint32_t(kQsaNumHeads + kQsaNumKvHeads + 1),
            gqa_splits * uint32_t(kQsaNumKvHeads));

        if (kv_cache.kv_transform == KvTransform::none) {
            dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
                auto launch_pair = [&]<bool CustomRope>() {
                    if (need_sparse_stage) {
                        hipLaunchKernelGGL(
                            (qsa_idx_score_and_top512_zerospin_kernel<KF, VF, true, CustomRope>),
                            dim3(kIdxScoreZeroSpinCtas),
                            dim3(256),
                            0,
                            stream,
                            k_in, v_in, k_norm_w, ck, cv, kv_pt,
                            idx_q_raw, idx_k_raw, idx_q_norm_w, idx_k_norm_w,
                            idx_cache.k_pooled, idx_cache.tail_k_raw, idx_cache.k_raw_optional, idx_pt,
                            device_pos, scores_buf, selected_buf, count_buf, st, log2_theta_scale,
                            d_rope_positions_opt, d_pool_pos0_thw_opt);
                        hip_check(hipGetLastError());
                    }
                    hipLaunchKernelGGL(
                        (qsa_prep_and_attn_zerospin_kernel<KF, VF, CustomRope>),
                        dim3(attn_grid_ctas),
                        dim3(256),
                        0,
                        stream,
                        q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                        ck, cv, kv_pt,
                        idx_k_raw, idx_k_norm_w,
                        idx_cache.k_pooled, idx_cache.tail_k_raw, idx_cache.k_raw_optional, idx_pt,
                        device_pos, need_sparse_stage ? selected_buf : nullptr, count_buf,
                        partials, split_done, out, out_q8_opt, out_f16_opt, gqa_splits, log2_theta_scale,
                        d_rope_positions_opt, d_pool_pos0_thw_opt);
                    hip_check(hipGetLastError());
                };
                if (has_custom_rope) launch_pair.template operator()<true>();
                else                 launch_pair.template operator()<false>();
            });
            return;
        }

        const bool has_hadamard = kv_transform_has_hadamard(kv_cache.kv_transform);
        const bool has_bms      = kv_transform_has_bms(kv_cache.kv_transform);
        // 1. Seal the previous BMS page if needed, then prepare QKV and update the indexer.
        qsa_qkv_prep_and_store_decode(
            q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
            q_scratch, gate_fallback, kv_cache,
            idx_q_raw, idx_k_raw, idx_q_norm_w, idx_k_norm_w,
            idx_q_scratch, &idx_cache, device_pos, stream,
            d_rope_positions_opt, d_pool_pos0_thw_opt);

        // 2. Optional zero-spin HIP-Graph-safe indexer score + Top-512 radix select (StoreKvAndIdxK=false).
        dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
            if (need_sparse_stage) {
                auto launch_idx = [&]<bool CustomRope>() {
                    hipLaunchKernelGGL(
                        (qsa_idx_score_and_top512_zerospin_kernel<KF, VF, false, CustomRope>),
                        dim3(kIdxScoreZeroSpinCtas),
                        dim3(256),
                        0,
                        stream,
                        k_in, v_in, k_norm_w, ck, cv, kv_pt,
                        idx_q_raw, idx_k_raw, idx_q_norm_w, idx_k_norm_w,
                        idx_cache.k_pooled, idx_cache.tail_k_raw, idx_cache.k_raw_optional, idx_pt,
                        device_pos, scores_buf, selected_buf, count_buf, st, log2_theta_scale,
                        d_rope_positions_opt, d_pool_pos0_thw_opt);
                    hip_check(hipGetLastError());
                };
                if (has_custom_rope) launch_idx.template operator()<true>();
                else                 launch_idx.template operator()<false>();
            }

            // 3. GQA-8 Grouped KV-Shared zero-spin transform + BMS decode attention + inverse FWHT + Q8_1!
            hipLaunchKernelGGL(
                (qsa_decode_attn_zerospin_transform_kernel<KF, VF>),
                dim3(gqa_splits * uint32_t(kQsaNumKvHeads)),
                dim3(256),
                0,
                stream,
                q_scratch, gate_fallback, ck, cv, kv_pt,
                has_bms ? kv_cache.bms_mu_k : nullptr,
                has_bms ? kv_cache.bms_mu_v : nullptr,
                has_bms ? kv_cache.bms_sealed : nullptr,
                device_pos, need_sparse_stage ? selected_buf : nullptr, count_buf,
                partials, split_done, out, out_q8_opt, out_f16_opt, gqa_splits, has_hadamard ? 1 : 0);
            hip_check(hipGetLastError());
        });
        return;
    }

    // Fallback when caller supplied tiny workspace (splits < 4).
    qsa_qkv_prep_and_store_decode(
        q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
        q_scratch, gate_fallback, kv_cache,
        idx_q_raw, idx_k_raw, idx_q_norm_w, idx_k_norm_w,
        idx_q_scratch, &idx_cache, device_pos, stream,
        d_rope_positions_opt, d_pool_pos0_thw_opt);
    qsa_decode_select_and_attn(
        q_scratch, gate_fallback, idx_q_scratch, kv_cache, idx_cache,
        device_pos, max_blocks, out, workspace, header_bytes + avail_attn_bytes,
        max_splits, stream, out_q8_opt, out_f16_opt);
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
    const unsigned char* ck = static_cast<const unsigned char*>(kv_cache.cache_k);
    const unsigned char* cv = static_cast<const unsigned char*>(kv_cache.cache_v);
    const uint32_t u_tokens = uint32_t(tokens);

    const bool has_transform = (kv_cache.kv_transform != KvTransform::none);
    const bool has_hadamard  = kv_transform_has_hadamard(kv_cache.kv_transform);
    const bool has_bms       = kv_transform_has_bms(kv_cache.kv_transform);
    if (has_bms) {
        require(u_tokens <= kKvPageTokens - (start_pos & kKvPageMask),
                "qsa_prefill_attn_with_selection: BMS queries must stay within one page");
        require(kv_cache.bms_mu_k && kv_cache.bms_mu_v && kv_cache.bms_sealed,
                "qsa_prefill_attn_with_selection: BMS transform requires bms_mu_k/mu_v/sealed");
    }
    const uint16_t* mu_k = has_bms ? kv_cache.bms_mu_k : nullptr;
    const uint16_t* mu_v = has_bms ? kv_cache.bms_mu_v : nullptr;
    const uint8_t*  seal = has_bms ? kv_cache.bms_sealed : nullptr;

    const bool is_wmma_arch =
        g4::gpu_arch::is_supported_wmma_arch(g4::gpu_arch::query_gpu_arch().gcn_arch_name);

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

    auto launch_sparse_wmma = [&]<KvFormat KF, KvFormat VF>(uint32_t sparse_cnt) {
        const bool can_stage_in_out = (q != out) && (gate != out);
        if (!can_stage_in_out) {
            if (!has_transform) {
                hipLaunchKernelGGL(
                    (qsa_prefill_attn_wave32_kernel<KF, VF>),
                    dim3(sparse_cnt, uint32_t(kQsaNumKvHeads)),
                    dim3(128),
                    0,
                    stream,
                    q, gate, ck, cv,
                    kv_pt, start_pos, dense_end, selected_blocks, selected_counts, out);
            } else {
                hipLaunchKernelGGL(
                    (qsa_prefill_attn_wave32_transform_kernel<KF, VF>),
                    dim3(sparse_cnt, uint32_t(kQsaNumKvHeads)),
                    dim3(128),
                    0,
                    stream,
                    q, gate, ck, cv, kv_pt, mu_k, mu_v, seal,
                    start_pos, dense_end, selected_blocks, selected_counts, out,
                    has_hadamard ? 1 : 0);
            }
            hip_check(hipGetLastError());
            return;
        }
        hipLaunchKernelGGL(
            qsa_prepare_q_dual_half_in_out_kernel,
            dim3(sparse_cnt * uint32_t(kQsaNumHeads)),
            dim3(kQsaHeadDim),
            0,
            stream,
            q, out, dense_end, sparse_cnt);
        hip_check(hipGetLastError());

        if constexpr (KF == KvFormat::f16) {
            if (!has_bms) {
                const uint32_t grid_x = (sparse_cnt + 3u) >> 2;
                hipLaunchKernelGGL(
                    (qsa_prefill_attn_wmma_sparse_4tok_f16k_kernel<VF>),
                    dim3(grid_x, uint32_t(kQsaNumKvHeads)),
                    dim3(256),
                    0,
                    stream,
                    gate, static_cast<const _Float16*>(kv_cache.cache_k), cv, kv_pt,
                    start_pos, dense_end, sparse_cnt, selected_blocks, selected_counts, out,
                    has_hadamard ? 1 : 0);
                hip_check(hipGetLastError());
                return;
            }
        }
        const uint32_t grid_x = (sparse_cnt + 1u) >> 1;
        if (has_bms) {
            hipLaunchKernelGGL(
                (qsa_prefill_attn_wmma_sparse_2tok_kernel<KF, VF, true>),
                dim3(grid_x, uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q, gate, ck, cv, kv_pt, mu_k, mu_v, seal,
                start_pos, dense_end, sparse_cnt, selected_blocks, selected_counts, out,
                has_hadamard ? 1 : 0);
        } else {
            hipLaunchKernelGGL(
                (qsa_prefill_attn_wmma_sparse_2tok_kernel<KF, VF, false>),
                dim3(grid_x, uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q, gate, ck, cv, kv_pt, mu_k, mu_v, seal,
                start_pos, dense_end, sparse_cnt, selected_blocks, selected_counts, out,
                has_hadamard ? 1 : 0);
        }
        hip_check(hipGetLastError());
    };

    // 1. Default FP16 + none: exact unchanged hot FlashAttention-2 Dual-Half WMMA path!
    if (!has_transform && kv_cache.k_fmt == KvFormat::f16 && kv_cache.v_fmt == KvFormat::f16 && is_wmma_arch) {
        const auto* ck_f16 = static_cast<const _Float16*>(kv_cache.cache_k);
        const auto* cv_f16 = static_cast<const _Float16*>(kv_cache.cache_v);

        if (dense_end > 0u) {
            const uint32_t grid_x = (dense_end + 3u) >> 2;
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
            launch_sparse_wmma.template operator()<KvFormat::f16, KvFormat::f16>(u_tokens - dense_end);
        }
        return;
    }

    // 2. Fast Quantized / Transform FA2 WMMA Dense & Sparse Prefill for {f16, q8_0, q4_0} x {f16, q8_0, q4_0}.
    const bool wmma_quant_ok = is_wmma_arch &&
        (kv_cache.k_fmt != KvFormat::f32) && (kv_cache.v_fmt != KvFormat::f32);
    if (wmma_quant_ok) {
        auto launch_wmma_quant = [&]<KvFormat KF, KvFormat VF>() {
            if (dense_end > 0u) {
                const uint32_t grid_x = (dense_end + 3u) >> 2;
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
                }
                hipLaunchKernelGGL(
                    (qsa_prefill_attn_wmma_dense_quant_kernel<KF, VF>),
                    dim3(grid_x, uint32_t(kQsaNumKvHeads)),
                    dim3(256),
                    0,
                    stream,
                    q, gate, ck, cv, kv_pt, mu_k, mu_v, seal,
                    start_pos, 0u, dense_end, out,
                    can_stage_in_out ? 1 : 0,
                    has_hadamard ? 1 : 0);
                hip_check(hipGetLastError());
            }
            if (dense_end < u_tokens) {
                launch_sparse_wmma.template operator()<KF, VF>(u_tokens - dense_end);
            }
        };

        auto dispatch_v_wmma = [&]<KvFormat KF>() {
            switch (kv_cache.v_fmt) {
                case KvFormat::f16:  launch_wmma_quant.template operator()<KF, KvFormat::f16>();  break;
                case KvFormat::q8_0: launch_wmma_quant.template operator()<KF, KvFormat::q8_0>(); break;
                case KvFormat::q4_0: launch_wmma_quant.template operator()<KF, KvFormat::q4_0>(); break;
                case KvFormat::f32:  break;
            }
        };
        switch (kv_cache.k_fmt) {
            case KvFormat::f16:  dispatch_v_wmma.template operator()<KvFormat::f16>();  break;
            case KvFormat::q8_0: dispatch_v_wmma.template operator()<KvFormat::q8_0>(); break;
            case KvFormat::q4_0: dispatch_v_wmma.template operator()<KvFormat::q4_0>(); break;
            case KvFormat::f32:  break;
        }
        return;
    }

    // 3. Fallback Wave32 path (f32 KV or non-WMMA arch).
    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        if (!has_transform) {
            hipLaunchKernelGGL(
                (qsa_prefill_attn_wave32_kernel<KF, VF>),
                dim3(u_tokens, uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q, gate, ck, cv,
                kv_pt, start_pos, 0u, selected_blocks, selected_counts, out);
        } else {
            hipLaunchKernelGGL(
                (qsa_prefill_attn_wave32_transform_kernel<KF, VF>),
                dim3(u_tokens, uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q, gate, ck, cv, kv_pt, mu_k, mu_v, seal,
                start_pos, 0u, selected_blocks, selected_counts, out,
                has_hadamard ? 1 : 0);
        }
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

void qsa_bms_prefill(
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
    const QsaIndexerCacheView& idx_cache,
    uint32_t start_pos,
    int tokens,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    const uint32_t* d_pos_thw_opt,
    const uint32_t* d_pool_pos_thw_opt) {
    require(tokens > 0 && out, "qsa_bms_prefill: invalid tokens/output");
    require(kv_transform_has_bms(kv_cache.kv_transform) && bms_has_stage(kv_cache),
            "qsa_bms_prefill: BMS requires FP32 staging and page metadata");

    const uint32_t end_pos = start_pos + uint32_t(tokens);
    require(end_pos > start_pos, "qsa_bms_prefill: position overflow");
    if (!kv_cache.page_table && kv_cache.capacity_tokens > 0) {
        require(end_pos <= kv_cache.capacity_tokens, "qsa_bms_prefill: linear KV capacity exceeded");
    }
    const uint32_t end_blocks = qsa_completed_blocks(end_pos);
    if (end_blocks > uint32_t(kQsaTopKBlocks)) {
        require(idx_q_raw && idx_k_raw && idx_cache.k_pooled,
                "qsa_bms_prefill: null indexer inputs above 2048 tokens");
        require(workspace && workspace_bytes >= qsa_prefill_workspace_bytes(1, end_blocks),
                "qsa_bms_prefill: workspace too small");
    }

    constexpr size_t q_stride = kQsaNumHeads * kQsaHeadDim;
    constexpr size_t kv_stride = kQsaNumKvHeads * kQsaHeadDim;
    constexpr size_t idx_q_stride = kQsaIdxNumHeads * kQsaIdxHeadDim;
    auto row_at = [](auto* base, size_t row_offset) {
        return base ? base + row_offset : nullptr;
    };
    const uint32_t b_begin_all = start_pos >> 2;

    for (uint32_t pos = start_pos; pos < end_pos;) {
        const uint32_t rows_in_page = kKvPageTokens - (pos & kKvPageMask);
        int rows = int(std::min(end_pos - pos, rows_in_page));
        while (rows > 1) {
            const uint32_t blocks = qsa_completed_blocks(pos + uint32_t(rows));
            if (blocks <= uint32_t(kQsaTopKBlocks) ||
                qsa_prefill_workspace_bytes(rows, blocks) <= workspace_bytes) break;
            rows /= 2;
        }

        const size_t offset = pos - start_pos;
        const uint32_t* pos_thw_sub = d_pos_thw_opt ? (d_pos_thw_opt + offset * 3u) : nullptr;
        const uint32_t* pool_thw_sub = nullptr;
        const uint32_t b_begin_sub = pos >> 2;
        const uint32_t b_end_sub   = (pos + uint32_t(rows)) >> 2;
        if (d_pool_pos_thw_opt) {
            pool_thw_sub = d_pool_pos_thw_opt + size_t(b_begin_sub - b_begin_all) * 3u;
        } else if (d_pos_thw_opt && b_end_sub > b_begin_sub && (pos & 3u) != 0u) {
            const uint32_t p0 = pos & ~3u;
            if (p0 >= start_pos && (b_end_sub - b_begin_sub) == 1u) {
                pool_thw_sub = d_pos_thw_opt + size_t(p0 - start_pos) * 3u;
            }
        }
        float* q = row_at(q_out, offset * q_stride);
        float* gate = row_at(gate_out, offset * q_stride);
        float* idx_q = row_at(idx_q_out, offset * idx_q_stride);
        qsa_qkv_prep_and_store_prefill(
            row_at(q_gate_raw, offset * 2 * q_stride),
            row_at(k_in, offset * kv_stride), row_at(v_in, offset * kv_stride),
            q_norm_w, k_norm_w, q, gate, kv_cache,
            row_at(idx_q_raw, offset * idx_q_stride), row_at(idx_k_raw, offset * kQsaIdxHeadDim),
            idx_q_norm_w, idx_k_norm_w, idx_q, &idx_cache, pos, rows, stream,
            pos_thw_sub, pool_thw_sub);
        qsa_prefill_attn(q, gate, idx_q, kv_cache, idx_cache, pos, rows,
                         out + offset * q_stride, workspace, workspace_bytes, stream);
        pos += uint32_t(rows);
    }
}

void qsa_snapshot_tails_all_layers(
    const float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    float* d_tail_prev_out,
    int num_layers,
    hipStream_t stream) {
    if (num_layers <= 0) return;
    require(tail_k_raw_base && d_tail_prev_out, "qsa_snapshot_tails_all_layers: null pointer");
    hipLaunchKernelGGL(qsa_snapshot_tails_all_layers_kernel,
                       dim3(static_cast<uint32_t>(num_layers)), dim3(32), 0, stream,
                       tail_k_raw_base, tail_layer_stride_floats, d_tail_prev_out);
    hip_check(hipGetLastError());
}

void qsa_rollback_tails_all_layers_device(
    float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    const float* d_tail_prev,
    const float* d_idx_k_raw_verify,
    const uint32_t* d_pos0,
    const int32_t* d_n_accept,
    int num_layers,
    int verify_tokens,
    hipStream_t stream) {
    if (num_layers <= 0 || verify_tokens <= 0) return;
    require(tail_k_raw_base && d_tail_prev && d_idx_k_raw_verify && d_pos0 && d_n_accept,
            "qsa_rollback_tails_all_layers_device: null pointer");
    hipLaunchKernelGGL(qsa_rollback_tails_all_layers_kernel,
                       dim3(static_cast<uint32_t>(num_layers)), dim3(32), 0, stream,
                       tail_k_raw_base, tail_layer_stride_floats,
                       d_tail_prev, d_idx_k_raw_verify, d_pos0, d_n_accept, verify_tokens);
    hip_check(hipGetLastError());
}

void qsa_qkv_prep_and_store_verify_device(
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
    const QsaIndexerCacheView& idx_cache,
    float* idx_k_raw_stash_out,
    const uint32_t* device_pos0,
    int tokens,
    hipStream_t stream) {
    require(tokens >= 1 && tokens <= 16, "qsa_qkv_prep_and_store_verify_device: tokens must be in 1..16");
    require(q_gate_raw && k_in && v_in && q_norm_w && k_norm_w && q_out && device_pos0,
            "qsa_qkv_prep_and_store_verify_device: null required pointer");
    require(kv_cache.cache_k && kv_cache.cache_v &&
            (kv_cache.kv_transform == KvTransform::none || kv_cache.kv_transform == KvTransform::hadamard),
            "qsa_qkv_prep_and_store_verify_device: requires kv_transform in {none, hadamard}");
    require(idx_q_raw && idx_k_raw && idx_q_norm_w && idx_k_norm_w && idx_q_out &&
            idx_cache.k_pooled && idx_cache.tail_k_raw,
            "qsa_qkv_prep_and_store_verify_device: null indexer pointer");

    const float log2_theta_scale = host_imrope_log2_theta_scale();
    const int32_t* kv_pt = session_page_table(
        kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);
    const int32_t* idx_pt = session_page_table(
        idx_cache.page_table, idx_cache.page_table_stride, idx_cache.session_id);
    const bool apply_hadamard = (kv_cache.kv_transform == KvTransform::hadamard);

    const uint32_t grid_x = uint32_t(kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads);
    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        auto launch_prep = [&]<bool H>() {
            hipLaunchKernelGGL(
                (qsa_qkv_prep_verify_device_kernel<KF, VF, H>),
                dim3(grid_x, uint32_t(tokens), 1u),
                dim3(32),
                0,
                stream,
                q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                q_out, gate_out,
                static_cast<unsigned char*>(kv_cache.cache_k),
                static_cast<unsigned char*>(kv_cache.cache_v),
                kv_pt, 0u,
                idx_q_raw, idx_q_norm_w, idx_q_out,
                nullptr, device_pos0, uint32_t(tokens), log2_theta_scale);
        };
        if (apply_hadamard) launch_prep.template operator()<true>();
        else                launch_prep.template operator()<false>();
        hip_check(hipGetLastError());
    });

    const uint32_t n_pool_grid = uint32_t((tokens + 3) / 4 + 1);
    hipLaunchKernelGGL(
        qsa_idx_k_pool_verify_device_kernel,
        dim3(n_pool_grid, 1u),
        dim3(32),
        0,
        stream,
        idx_k_raw, idx_k_norm_w,
        idx_cache.k_pooled, idx_cache.tail_k_raw, size_t(0), idx_k_raw_stash_out,
        idx_pt, 0u, nullptr, device_pos0, uint32_t(tokens), log2_theta_scale);
    hip_check(hipGetLastError());
}

void qsa_verify_select_and_attn_device(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* device_pos0,
    uint32_t max_blocks,
    int tokens,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    g4::quant::BlockQ8_1* out_q8_opt,
    __half* out_f16_opt) {
    require(tokens >= 1 && tokens <= 16, "qsa_verify_select_and_attn_device: tokens must be in 1..16");
    require(q && idx_q && out && device_pos0 && kv_cache.cache_k && kv_cache.cache_v && idx_cache.k_pooled,
            "qsa_verify_select_and_attn_device: null pointer");
    require(kv_cache.kv_transform == KvTransform::none || kv_cache.kv_transform == KvTransform::hadamard,
            "qsa_verify_select_and_attn_device: requires kv_transform in {none, hadamard}");

    const size_t need = qsa_verify_workspace_bytes(tokens, max_blocks);
    require(workspace && workspace_bytes >= need, "qsa_verify_select_and_attn_device: workspace too small");

    auto* base = static_cast<unsigned char*>(workspace);
    const size_t scores_bytes   = qsa_align_up(size_t(tokens) * size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(tokens) * size_t(kQsaTopKBlocks) * sizeof(int32_t));
    const size_t counts_bytes   = qsa_align_up(size_t(tokens) * sizeof(uint32_t));
    const size_t part_o_bytes   = qsa_align_up(
        size_t(tokens) * size_t(kQsaNumHeads) * size_t(kQsaVerifySplits) * size_t(kQsaHeadDim) * sizeof(float));
    auto* scores_buf = reinterpret_cast<float*>(base);
    auto* sel_buf    = reinterpret_cast<int32_t*>(base + scores_bytes);
    auto* cnt_buf    = reinterpret_cast<uint32_t*>(base + scores_bytes + selected_bytes);
    auto* part_o     = reinterpret_cast<float*>(base + scores_bytes + selected_bytes + counts_bytes);
    auto* part_ml    = reinterpret_cast<float*>(base + scores_bytes + selected_bytes + counts_bytes + part_o_bytes);

    const int32_t* idx_pt = session_page_table(
        idx_cache.page_table, idx_cache.page_table_stride, idx_cache.session_id);
    const int32_t* kv_pt = session_page_table(
        kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);
    const bool apply_hadamard = (kv_cache.kv_transform == KvTransform::hadamard);

    if (max_blocks > uint32_t(kQsaTopKBlocks)) {
        const uint32_t score_grid_x = std::min(128u, std::max(1u, (max_blocks + 15u) >> 4));
        hipLaunchKernelGGL(
            qsa_indexer_score_verify_device_kernel,
            dim3(score_grid_x, 1u),
            dim3(256),
            0,
            stream,
            idx_q, idx_cache.k_pooled, idx_pt, 0u, nullptr, device_pos0,
            uint32_t(tokens), scores_buf, max_blocks);
        hip_check(hipGetLastError());

        hipLaunchKernelGGL(
            qsa_top512_select_verify_device_kernel,
            dim3(uint32_t(tokens), 1u),
            dim3(256),
            0,
            stream,
            scores_buf, max_blocks, device_pos0, uint32_t(tokens), sel_buf, cnt_buf);
        hip_check(hipGetLastError());
    }

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        auto launch_kv = [&]<bool H>() {
            hipLaunchKernelGGL(
                (qsa_verify_attn_split_kv_device_kernel<KF, VF, H>),
                dim3(uint32_t(kQsaVerifySplits), uint32_t(tokens), uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q,
                static_cast<const unsigned char*>(kv_cache.cache_k),
                static_cast<const unsigned char*>(kv_cache.cache_v),
                kv_pt, 0u, nullptr, device_pos0, uint32_t(tokens),
                (max_blocks > uint32_t(kQsaTopKBlocks)) ? sel_buf : nullptr,
                (max_blocks > uint32_t(kQsaTopKBlocks)) ? cnt_buf : nullptr,
                part_o, part_ml);
        };
        if (apply_hadamard) launch_kv.template operator()<true>();
        else                launch_kv.template operator()<false>();
        hip_check(hipGetLastError());
    });
    if (apply_hadamard) {
        hipLaunchKernelGGL(
            (qsa_verify_attn_split_reduce_device_kernel<true>),
            dim3(uint32_t(tokens), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            part_o, part_ml, gate, device_pos0, nullptr, uint32_t(tokens), 0, out, out_q8_opt, out_f16_opt);
    } else {
        hipLaunchKernelGGL(
            (qsa_verify_attn_split_reduce_device_kernel<false>),
            dim3(uint32_t(tokens), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            part_o, part_ml, gate, device_pos0, nullptr, uint32_t(tokens), 0, out, out_q8_opt, out_f16_opt);
    }
    hip_check(hipGetLastError());
}

void qsa_snapshot_tails_all_layers_batch_sessions(
    const float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const uint32_t* d_sess_ids,
    float* d_tail_prev_out,
    int num_layers,
    int n_seqs,
    hipStream_t stream) {
    if (num_layers <= 0 || n_seqs <= 0) return;
    require(n_seqs >= 1 && n_seqs <= 4, "qsa_snapshot_tails_all_layers_batch_sessions: n_seqs must be in 1..4");
    require(tail_k_raw_base && d_sess_ids && d_tail_prev_out,
            "qsa_snapshot_tails_all_layers_batch_sessions: null pointer");
    hipLaunchKernelGGL(
        qsa_snapshot_tails_all_layers_batch_sessions_kernel,
        dim3(static_cast<uint32_t>(num_layers), static_cast<uint32_t>(n_seqs)),
        dim3(32),
        0,
        stream,
        tail_k_raw_base, tail_layer_stride_floats, tail_session_stride_floats,
        d_sess_ids, d_tail_prev_out, num_layers);
    hip_check(hipGetLastError());
}

void qsa_rollback_tails_all_layers_device_batch_sessions(
    float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const float* d_tail_prev,
    const float* d_idx_k_raw_verify,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    const int32_t* d_n_accept,
    int num_layers,
    int n_seqs,
    int verify_tokens_per_seq,
    hipStream_t stream) {
    if (num_layers <= 0 || n_seqs <= 0 || verify_tokens_per_seq <= 0) return;
    require(n_seqs >= 1 && n_seqs <= 4,
            "qsa_rollback_tails_all_layers_device_batch_sessions: n_seqs must be in 1..4");
    require(tail_k_raw_base && d_tail_prev && d_idx_k_raw_verify && d_sess_ids && d_pos0 && d_n_accept,
            "qsa_rollback_tails_all_layers_device_batch_sessions: null pointer");
    hipLaunchKernelGGL(
        qsa_rollback_tails_all_layers_batch_sessions_kernel,
        dim3(static_cast<uint32_t>(num_layers), static_cast<uint32_t>(n_seqs)),
        dim3(32),
        0,
        stream,
        tail_k_raw_base, tail_layer_stride_floats, tail_session_stride_floats,
        d_tail_prev, d_idx_k_raw_verify, d_sess_ids, d_pos0, d_n_accept,
        num_layers, n_seqs, verify_tokens_per_seq);
    hip_check(hipGetLastError());
}

void qsa_qkv_prep_and_store_verify_device_batch_sessions(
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
    const QsaIndexerCacheView& idx_cache,
    size_t tail_session_stride_floats,
    float* idx_k_raw_stash_out,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    int n_seqs,
    int tokens_per_seq,
    hipStream_t stream) {
    require(n_seqs >= 1 && n_seqs <= 4,
            "qsa_qkv_prep_and_store_verify_device_batch_sessions: n_seqs must be in 1..4");
    require(tokens_per_seq >= 1 && tokens_per_seq <= 16,
            "qsa_qkv_prep_and_store_verify_device_batch_sessions: tokens_per_seq must be in 1..16");
    require(q_gate_raw && k_in && v_in && q_norm_w && k_norm_w && q_out && d_sess_ids && d_pos0,
            "qsa_qkv_prep_and_store_verify_device_batch_sessions: null required pointer");
    require(kv_cache.cache_k && kv_cache.cache_v && kv_cache.page_table != nullptr &&
            (kv_cache.kv_transform == KvTransform::none || kv_cache.kv_transform == KvTransform::hadamard),
            "qsa_qkv_prep_and_store_verify_device_batch_sessions: requires paged KV and kv_transform in {none, hadamard}");
    require(idx_q_raw && idx_k_raw && idx_q_norm_w && idx_k_norm_w && idx_q_out &&
            idx_cache.k_pooled && idx_cache.tail_k_raw && idx_cache.page_table != nullptr,
            "qsa_qkv_prep_and_store_verify_device_batch_sessions: null indexer or page_table pointer");

    const float log2_theta_scale = host_imrope_log2_theta_scale();
    const bool apply_hadamard = (kv_cache.kv_transform == KvTransform::hadamard);
    const uint32_t grid_x = uint32_t(kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads);

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        auto launch_prep = [&]<bool H>() {
            hipLaunchKernelGGL(
                (qsa_qkv_prep_verify_device_kernel<KF, VF, H>),
                dim3(grid_x, uint32_t(tokens_per_seq), uint32_t(n_seqs)),
                dim3(32),
                0,
                stream,
                q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                q_out, gate_out,
                static_cast<unsigned char*>(kv_cache.cache_k),
                static_cast<unsigned char*>(kv_cache.cache_v),
                kv_cache.page_table, kv_cache.page_table_stride,
                idx_q_raw, idx_q_norm_w, idx_q_out,
                d_sess_ids, d_pos0, uint32_t(tokens_per_seq), log2_theta_scale);
        };
        if (apply_hadamard) launch_prep.template operator()<true>();
        else                launch_prep.template operator()<false>();
        hip_check(hipGetLastError());
    });

    const uint32_t n_pool_grid = uint32_t((tokens_per_seq + 3) / 4 + 1);
    hipLaunchKernelGGL(
        qsa_idx_k_pool_verify_device_kernel,
        dim3(n_pool_grid, uint32_t(n_seqs)),
        dim3(32),
        0,
        stream,
        idx_k_raw, idx_k_norm_w,
        idx_cache.k_pooled, idx_cache.tail_k_raw, tail_session_stride_floats, idx_k_raw_stash_out,
        idx_cache.page_table, idx_cache.page_table_stride,
        d_sess_ids, d_pos0, uint32_t(tokens_per_seq), log2_theta_scale);
    hip_check(hipGetLastError());
}

void qsa_verify_select_and_attn_device_batch_sessions(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    uint32_t max_blocks,
    int n_seqs,
    int tokens_per_seq,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    g4::quant::BlockQ8_1* out_q8_opt,
    __half* out_f16_opt) {
    require(n_seqs >= 1 && n_seqs <= 4,
            "qsa_verify_select_and_attn_device_batch_sessions: n_seqs must be in 1..4");
    require(tokens_per_seq >= 1 && tokens_per_seq <= 16,
            "qsa_verify_select_and_attn_device_batch_sessions: tokens_per_seq must be in 1..16");
    require(q && idx_q && out && d_sess_ids && d_pos0 &&
            kv_cache.cache_k && kv_cache.cache_v && kv_cache.page_table != nullptr &&
            idx_cache.k_pooled && idx_cache.page_table != nullptr,
            "qsa_verify_select_and_attn_device_batch_sessions: null pointer or missing page_table");
    require(kv_cache.kv_transform == KvTransform::none || kv_cache.kv_transform == KvTransform::hadamard,
            "qsa_verify_select_and_attn_device_batch_sessions: requires kv_transform in {none, hadamard}");

    const int total_tokens = n_seqs * tokens_per_seq;
    const size_t need = qsa_verify_workspace_bytes(total_tokens, max_blocks);
    require(workspace && workspace_bytes >= need,
            "qsa_verify_select_and_attn_device_batch_sessions: workspace too small");

    auto* base = static_cast<unsigned char*>(workspace);
    const size_t scores_bytes   = qsa_align_up(size_t(total_tokens) * size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(total_tokens) * size_t(kQsaTopKBlocks) * sizeof(int32_t));
    const size_t counts_bytes   = qsa_align_up(size_t(total_tokens) * sizeof(uint32_t));
    const size_t part_o_bytes   = qsa_align_up(
        size_t(total_tokens) * size_t(kQsaNumHeads) * size_t(kQsaVerifySplits) * size_t(kQsaHeadDim) * sizeof(float));
    auto* scores_buf = reinterpret_cast<float*>(base);
    auto* sel_buf    = reinterpret_cast<int32_t*>(base + scores_bytes);
    auto* cnt_buf    = reinterpret_cast<uint32_t*>(base + scores_bytes + selected_bytes);
    auto* part_o     = reinterpret_cast<float*>(base + scores_bytes + selected_bytes + counts_bytes);
    auto* part_ml    = reinterpret_cast<float*>(base + scores_bytes + selected_bytes + counts_bytes + part_o_bytes);

    const bool apply_hadamard = (kv_cache.kv_transform == KvTransform::hadamard);

    if (max_blocks > uint32_t(kQsaTopKBlocks)) {
        const uint32_t score_grid_x = std::min(128u / uint32_t(n_seqs), std::max(1u, (max_blocks + 15u) >> 4));
        hipLaunchKernelGGL(
            qsa_indexer_score_verify_device_kernel,
            dim3(score_grid_x, uint32_t(n_seqs)),
            dim3(256),
            0,
            stream,
            idx_q, idx_cache.k_pooled, idx_cache.page_table, idx_cache.page_table_stride,
            d_sess_ids, d_pos0, uint32_t(tokens_per_seq), scores_buf, max_blocks);
        hip_check(hipGetLastError());

        hipLaunchKernelGGL(
            qsa_top512_select_verify_device_kernel,
            dim3(uint32_t(tokens_per_seq), uint32_t(n_seqs)),
            dim3(256),
            0,
            stream,
            scores_buf, max_blocks, d_pos0, uint32_t(tokens_per_seq), sel_buf, cnt_buf);
        hip_check(hipGetLastError());
    }

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        auto launch_kv = [&]<bool H>() {
            hipLaunchKernelGGL(
                (qsa_verify_attn_split_kv_device_kernel<KF, VF, H>),
                dim3(uint32_t(kQsaVerifySplits), uint32_t(total_tokens), uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q,
                static_cast<const unsigned char*>(kv_cache.cache_k),
                static_cast<const unsigned char*>(kv_cache.cache_v),
                kv_cache.page_table, kv_cache.page_table_stride,
                d_sess_ids, d_pos0, uint32_t(tokens_per_seq),
                (max_blocks > uint32_t(kQsaTopKBlocks)) ? sel_buf : nullptr,
                (max_blocks > uint32_t(kQsaTopKBlocks)) ? cnt_buf : nullptr,
                part_o, part_ml);
        };
        if (apply_hadamard) launch_kv.template operator()<true>();
        else                launch_kv.template operator()<false>();
        hip_check(hipGetLastError());
    });
    if (apply_hadamard) {
        hipLaunchKernelGGL(
            (qsa_verify_attn_split_reduce_device_kernel<true>),
            dim3(uint32_t(total_tokens), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            part_o, part_ml, gate, d_pos0, nullptr, uint32_t(tokens_per_seq), 1, out, out_q8_opt, out_f16_opt);
    } else {
        hipLaunchKernelGGL(
            (qsa_verify_attn_split_reduce_device_kernel<false>),
            dim3(uint32_t(total_tokens), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            part_o, part_ml, gate, d_pos0, nullptr, uint32_t(tokens_per_seq), 1, out, out_q8_opt, out_f16_opt);
    }
    hip_check(hipGetLastError());
}

void qsa_prep_select_and_attn_decode_batch_sessions(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    const QsaIndexerCacheView& idx_cache,
    size_t tail_session_stride_floats,
    const uint32_t* d_sess_ids,
    const uint32_t* d_positions,
    uint32_t max_blocks,
    int n_seqs,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    g4::quant::BlockQ8_1* out_q8_opt,
    __half* out_f16_opt,
    const uint32_t* d_rope_positions_opt,
    const uint32_t* d_pool_pos0_thw_opt) {
    require(n_seqs >= 1 && n_seqs <= 4,
            "qsa_prep_select_and_attn_decode_batch_sessions: n_seqs must be in 1..4");
    require(q_gate_raw && k_in && v_in && q_norm_w && k_norm_w &&
            idx_q_raw && idx_k_raw && idx_q_norm_w && idx_k_norm_w &&
            d_sess_ids && d_positions && out,
            "qsa_prep_select_and_attn_decode_batch_sessions: null required pointer");
    require(kv_cache.cache_k && kv_cache.cache_v && kv_cache.page_table != nullptr &&
            (kv_cache.kv_transform == KvTransform::none || kv_cache.kv_transform == KvTransform::hadamard),
            "qsa_prep_select_and_attn_decode_batch_sessions: requires paged KV and kv_transform in {none, hadamard}");
    require(idx_cache.k_pooled && idx_cache.tail_k_raw && idx_cache.page_table != nullptr,
            "qsa_prep_select_and_attn_decode_batch_sessions: null indexer or page_table pointer");

    const size_t need = qsa_batch_decode_workspace_bytes(n_seqs, max_blocks);
    require(workspace && workspace_bytes >= need,
            "qsa_prep_select_and_attn_decode_batch_sessions: workspace too small (use qsa_batch_decode_workspace_bytes)");

    auto* base = static_cast<unsigned char*>(workspace);
    const size_t q_bytes     = qsa_align_up(size_t(n_seqs) * size_t(kQsaNumHeads) * size_t(kQsaHeadDim) * sizeof(float));
    const size_t gate_bytes  = qsa_align_up(size_t(n_seqs) * size_t(kQsaNumHeads) * size_t(kQsaHeadDim) * sizeof(float));
    const size_t idx_q_bytes = qsa_align_up(size_t(n_seqs) * size_t(kQsaIdxNumHeads) * size_t(kQsaIdxHeadDim) * sizeof(float));
    const size_t scratch_bytes = q_bytes + gate_bytes + idx_q_bytes;
    auto* q_scratch     = reinterpret_cast<float*>(base);
    auto* gate_scratch  = reinterpret_cast<float*>(base + q_bytes);
    auto* idx_q_scratch = reinterpret_cast<float*>(base + q_bytes + gate_bytes);
    void* verify_ws     = base + scratch_bytes;
    const size_t verify_ws_bytes = workspace_bytes - scratch_bytes;

    const float log2_theta_scale = host_imrope_log2_theta_scale();
    const bool apply_hadamard = (kv_cache.kv_transform == KvTransform::hadamard);
    const uint32_t grid_x = uint32_t(kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads + 1);

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        auto launch_prep = [&]<bool H>() {
            hipLaunchKernelGGL(
                (qsa_qkv_prep_decode_batch_sessions_kernel<KF, VF, H>),
                dim3(grid_x, uint32_t(n_seqs)),
                dim3(32),
                0,
                stream,
                q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                q_scratch, gate_scratch,
                static_cast<unsigned char*>(kv_cache.cache_k),
                static_cast<unsigned char*>(kv_cache.cache_v),
                kv_cache.page_table, kv_cache.page_table_stride,
                idx_q_raw, idx_k_raw, idx_q_norm_w, idx_k_norm_w, idx_q_scratch,
                idx_cache.k_pooled, idx_cache.tail_k_raw, tail_session_stride_floats,
                idx_cache.k_raw_optional,
                idx_cache.page_table, idx_cache.page_table_stride,
                d_sess_ids, d_positions, log2_theta_scale,
                d_rope_positions_opt, d_pool_pos0_thw_opt);
        };
        if (apply_hadamard) launch_prep.template operator()<true>();
        else                launch_prep.template operator()<false>();
        hip_check(hipGetLastError());
    });

    qsa_verify_select_and_attn_device_batch_sessions(
        q_scratch, gate_scratch, idx_q_scratch,
        kv_cache, idx_cache,
        d_sess_ids, d_positions,
        max_blocks, n_seqs, 1,
        out, verify_ws, verify_ws_bytes,
        stream, out_q8_opt, out_f16_opt);
}

void qsa_qkv_prep_verify_tree_device(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    void* d_tree_k,
    void* d_tree_v,
    KvFormat k_fmt,
    KvFormat v_fmt,
    KvTransform kv_transform,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    float* idx_q_out,
    float* d_tree_idx_k_raw,
    const uint32_t* d_pos0,
    const int32_t* d_tree_depth,
    int n_seqs,
    int tokens_per_seq,
    hipStream_t stream) {
    require(n_seqs >= 1 && n_seqs <= 4,
            "qsa_qkv_prep_verify_tree_device: n_seqs must be in 1..4");
    require(tokens_per_seq >= 1 && tokens_per_seq <= kQsaTreeMaxNodes,
            "qsa_qkv_prep_verify_tree_device: tokens_per_seq must be in 1..16");
    require(q_gate_raw && k_in && v_in && q_norm_w && k_norm_w && q_out &&
            d_tree_k && d_tree_v && idx_q_raw && idx_k_raw && idx_q_norm_w &&
            idx_q_out && d_tree_idx_k_raw && d_pos0 && d_tree_depth,
            "qsa_qkv_prep_verify_tree_device: null required pointer");
    require(kv_transform == KvTransform::none || kv_transform == KvTransform::hadamard,
            "qsa_qkv_prep_verify_tree_device: requires kv_transform in {none, hadamard}");

    const float log2_theta_scale = host_imrope_log2_theta_scale();
    const bool apply_hadamard = (kv_transform == KvTransform::hadamard);
    const uint32_t grid_x = uint32_t(kQsaNumHeads + kQsaNumKvHeads + kQsaIdxNumHeads + 1);

    dispatch_kv_formats(k_fmt, v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        auto launch_prep = [&]<bool H>() {
            hipLaunchKernelGGL(
                (qsa_qkv_prep_verify_tree_device_kernel<KF, VF, H>),
                dim3(grid_x, uint32_t(tokens_per_seq), uint32_t(n_seqs)),
                dim3(32),
                0,
                stream,
                q_gate_raw, k_in, v_in, q_norm_w, k_norm_w,
                q_out, gate_out,
                static_cast<unsigned char*>(d_tree_k),
                static_cast<unsigned char*>(d_tree_v),
                idx_q_raw, idx_k_raw, idx_q_norm_w, idx_q_out, d_tree_idx_k_raw,
                d_pos0, d_tree_depth, uint32_t(tokens_per_seq), log2_theta_scale);
        };
        if (apply_hadamard) launch_prep.template operator()<true>();
        else                launch_prep.template operator()<false>();
        hip_check(hipGetLastError());
    });
}

void qsa_verify_select_and_attn_tree_device(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    size_t tail_session_stride_floats,
    const void* d_tree_k,
    const void* d_tree_v,
    const float* d_tree_idx_k_raw,
    const float* idx_k_norm_w,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    const int32_t* d_tree_depth,
    const uint32_t* d_tree_anc_mask,
    uint32_t max_blocks,
    int n_seqs,
    int tokens_per_seq,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    g4::quant::BlockQ8_1* out_q8_opt,
    __half* out_f16_opt) {
    require(n_seqs >= 1 && n_seqs <= 4,
            "qsa_verify_select_and_attn_tree_device: n_seqs must be in 1..4");
    require(tokens_per_seq >= 1 && tokens_per_seq <= kQsaTreeMaxNodes,
            "qsa_verify_select_and_attn_tree_device: tokens_per_seq must be in 1..16");
    require(q && idx_q && out && d_pos0 && d_tree_depth && d_tree_anc_mask &&
            d_tree_k && d_tree_v && d_tree_idx_k_raw && idx_k_norm_w &&
            kv_cache.cache_k && kv_cache.cache_v &&
            idx_cache.k_pooled && idx_cache.tail_k_raw,
            "qsa_verify_select_and_attn_tree_device: null required pointer");
    require(kv_cache.kv_transform == KvTransform::none || kv_cache.kv_transform == KvTransform::hadamard,
            "qsa_verify_select_and_attn_tree_device: requires kv_transform in {none, hadamard}");
    if (n_seqs > 1 || d_sess_ids != nullptr) {
        require(d_sess_ids != nullptr && kv_cache.page_table != nullptr && idx_cache.page_table != nullptr,
                "qsa_verify_select_and_attn_tree_device: multi-session / d_sess_ids requires paged KV & idx");
    }

    const int total_tokens = n_seqs * tokens_per_seq;
    const size_t need = qsa_tree_verify_workspace_bytes(n_seqs, tokens_per_seq, max_blocks);
    require(workspace && workspace_bytes >= need,
            "qsa_verify_select_and_attn_tree_device: workspace too small");

    auto* base = static_cast<unsigned char*>(workspace);
    const size_t scores_bytes   = qsa_align_up(size_t(total_tokens) * size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(total_tokens) * size_t(kQsaTopKBlocks) * sizeof(int32_t));
    const size_t counts_bytes   = qsa_align_up(size_t(total_tokens) * sizeof(uint32_t));
    const size_t part_o_bytes   = qsa_align_up(
        size_t(total_tokens) * size_t(kQsaNumHeads) * size_t(kQsaVerifySplits) * size_t(kQsaHeadDim) * sizeof(float));
    auto* scores_buf = reinterpret_cast<float*>(base);
    auto* sel_buf    = reinterpret_cast<int32_t*>(base + scores_bytes);
    auto* cnt_buf    = reinterpret_cast<uint32_t*>(base + scores_bytes + selected_bytes);
    auto* part_o     = reinterpret_cast<float*>(base + scores_bytes + selected_bytes + counts_bytes);
    auto* part_ml    = reinterpret_cast<float*>(base + scores_bytes + selected_bytes + counts_bytes + part_o_bytes);

    const int32_t* kv_pt = d_sess_ids
        ? kv_cache.page_table
        : session_page_table(kv_cache.page_table, kv_cache.page_table_stride, kv_cache.session_id);
    const uint32_t kv_pt_stride = d_sess_ids ? kv_cache.page_table_stride : 0u;
    const int32_t* idx_pt = d_sess_ids
        ? idx_cache.page_table
        : session_page_table(idx_cache.page_table, idx_cache.page_table_stride, idx_cache.session_id);
    const uint32_t idx_pt_stride = d_sess_ids ? idx_cache.page_table_stride : 0u;
    const bool apply_hadamard = (kv_cache.kv_transform == KvTransform::hadamard);
    const float log2_theta_scale = host_imrope_log2_theta_scale();

    if (max_blocks > uint32_t(kQsaTopKBlocks)) {
        const uint32_t score_grid_x = std::min(128u / uint32_t(n_seqs), std::max(1u, (max_blocks + 15u) >> 4));
        hipLaunchKernelGGL(
            qsa_indexer_score_verify_tree_device_kernel,
            dim3(score_grid_x, uint32_t(n_seqs)),
            dim3(256),
            0,
            stream,
            idx_q, idx_cache.k_pooled, idx_pt, idx_pt_stride,
            d_sess_ids, d_pos0, d_tree_depth,
            uint32_t(tokens_per_seq), scores_buf, max_blocks);
        hip_check(hipGetLastError());

        hipLaunchKernelGGL(
            qsa_top512_select_verify_tree_device_kernel,
            dim3(uint32_t(tokens_per_seq), uint32_t(n_seqs)),
            dim3(256),
            0,
            stream,
            scores_buf, max_blocks,
            idx_q, idx_cache.tail_k_raw, tail_session_stride_floats,
            d_tree_idx_k_raw, idx_k_norm_w,
            d_sess_ids, d_pos0, d_tree_depth, d_tree_anc_mask,
            uint32_t(tokens_per_seq), log2_theta_scale,
            sel_buf, cnt_buf);
        hip_check(hipGetLastError());
    }

    dispatch_kv_formats(kv_cache.k_fmt, kv_cache.v_fmt, [&]<KvFormat KF, KvFormat VF>() {
        auto launch_kv = [&]<bool H>() {
            hipLaunchKernelGGL(
                (qsa_verify_attn_split_kv_tree_device_kernel<KF, VF, H>),
                dim3(uint32_t(kQsaVerifySplits), uint32_t(total_tokens), uint32_t(kQsaNumKvHeads)),
                dim3(128),
                0,
                stream,
                q,
                static_cast<const unsigned char*>(kv_cache.cache_k),
                static_cast<const unsigned char*>(kv_cache.cache_v),
                kv_pt, kv_pt_stride,
                static_cast<const unsigned char*>(d_tree_k),
                static_cast<const unsigned char*>(d_tree_v),
                d_sess_ids, d_pos0, d_tree_depth, d_tree_anc_mask,
                uint32_t(tokens_per_seq),
                (max_blocks > uint32_t(kQsaTopKBlocks)) ? sel_buf : nullptr,
                (max_blocks > uint32_t(kQsaTopKBlocks)) ? cnt_buf : nullptr,
                part_o, part_ml);
        };
        if (apply_hadamard) launch_kv.template operator()<true>();
        else                launch_kv.template operator()<false>();
        hip_check(hipGetLastError());
    });

    const int multi_session = (n_seqs > 1) ? 1 : 0;
    if (apply_hadamard) {
        hipLaunchKernelGGL(
            (qsa_verify_attn_split_reduce_device_kernel<true>),
            dim3(uint32_t(total_tokens), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            part_o, part_ml, gate, d_pos0, d_tree_depth,
            uint32_t(tokens_per_seq), multi_session, out, out_q8_opt, out_f16_opt);
    } else {
        hipLaunchKernelGGL(
            (qsa_verify_attn_split_reduce_device_kernel<false>),
            dim3(uint32_t(total_tokens), uint32_t(kQsaNumKvHeads)),
            dim3(128),
            0,
            stream,
            part_o, part_ml, gate, d_pos0, d_tree_depth,
            uint32_t(tokens_per_seq), multi_session, out, out_q8_opt, out_f16_opt);
    }
    hip_check(hipGetLastError());
}

void qsa_commit_all_layers_device_tree(
    const QsaTreeCommitLayers& layers,
    KvFormat k_fmt,
    KvFormat v_fmt,
    const int32_t* page_table,
    uint32_t page_table_stride,
    float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const void* d_tree_k_all,
    size_t tree_k_layer_stride_bytes,
    const void* d_tree_v_all,
    size_t tree_v_layer_stride_bytes,
    const float* d_tree_idx_k_raw_all,
    size_t tree_idx_k_layer_stride_floats,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    const int32_t* d_accept_nodes,
    int accept_stride,
    const int32_t* d_n_accept,
    int num_layers,
    int n_seqs,
    int tokens_per_seq,
    hipStream_t stream) {
    if (num_layers <= 0 || n_seqs <= 0 || tokens_per_seq <= 0) return;
    require(num_layers >= 1 && num_layers <= kQsaNumLayers,
            "qsa_commit_all_layers_device_tree: num_layers must be in 1..10");
    require(n_seqs >= 1 && n_seqs <= 4,
            "qsa_commit_all_layers_device_tree: n_seqs must be in 1..4");
    require(tokens_per_seq >= 1 && tokens_per_seq <= kQsaTreeMaxNodes,
            "qsa_commit_all_layers_device_tree: tokens_per_seq must be in 1..16");
    require(accept_stride >= 1,
            "qsa_commit_all_layers_device_tree: accept_stride must be >= 1");
    require(tail_k_raw_base && d_tree_k_all && d_tree_v_all && d_tree_idx_k_raw_all &&
            d_pos0 && d_accept_nodes && d_n_accept,
            "qsa_commit_all_layers_device_tree: null required pointer");
    if (n_seqs > 1) {
        require(d_sess_ids != nullptr && page_table != nullptr,
                "qsa_commit_all_layers_device_tree: multi-session requires d_sess_ids and page_table");
    }
    for (int fa = 0; fa < num_layers; ++fa) {
        require(layers.cache_k[fa] && layers.cache_v[fa] &&
                layers.k_pooled[fa] && layers.idx_k_norm_w[fa],
                "qsa_commit_all_layers_device_tree: null layer table pointer");
    }

    const size_t k_tok_bytes = kv_token_bytes(k_fmt, uint32_t(kQsaNumKvHeads), uint32_t(kQsaHeadDim));
    const size_t v_tok_bytes = kv_token_bytes(v_fmt, uint32_t(kQsaNumKvHeads), uint32_t(kQsaHeadDim));
    require((k_tok_bytes & 15u) == 0u && (v_tok_bytes & 15u) == 0u,
            "qsa_commit_all_layers_device_tree: token byte size must be 16-byte aligned");

    const float log2_theta_scale = host_imrope_log2_theta_scale();
    hipLaunchKernelGGL(
        qsa_commit_all_layers_device_tree_kernel,
        dim3(uint32_t(num_layers), uint32_t(n_seqs)),
        dim3(128),
        0,
        stream,
        layers,
        uint32_t(k_tok_bytes >> 4),
        uint32_t(v_tok_bytes >> 4),
        page_table, page_table_stride,
        tail_k_raw_base, tail_layer_stride_floats, tail_session_stride_floats,
        static_cast<const unsigned char*>(d_tree_k_all), tree_k_layer_stride_bytes,
        static_cast<const unsigned char*>(d_tree_v_all), tree_v_layer_stride_bytes,
        d_tree_idx_k_raw_all, tree_idx_k_layer_stride_floats,
        d_sess_ids, d_pos0, d_accept_nodes, uint32_t(accept_stride), d_n_accept,
        uint32_t(tokens_per_seq), log2_theta_scale);
    hip_check(hipGetLastError());
}

} // namespace g4::qwen4
