#pragma once

// Standalone Opt-In 256-Dim FWHT Hadamard Rotation + 64-Token Paged BMS
// (Block Mean Subtraction) KV Transform Library for Qwen4-35B-A3B.
//
// Design invariants:
//   - Strictly opt-in: default KvTransformMode::flags is KvTransformFlags::None.
//   - Matches Qwen4-35B-A3B full-attention geometry: head_dim = 256,
//     kKvPageTokens = 64, partial IMRoPE 64/256, num_kv_heads = 2, num_heads = 16.
//   - Matches src/models/qwen4_35b/qwen4_35b_attn.hip and include/g4/kv_format.hpp
//     KV row byte layout verbatim:
//       f32  : 1024 B (256 FP32)
//       f16  :  512 B (256 FP16)
//       q8_0 :  272 B (256 int8_t followed by 8 FP16 scales, 34 B/32)
//       q4_0 :  144 B (128 packed uint8_t nibbles followed by 8 FP16 scales, 18 B/32)
//   - Zero LDS and zero register spills in fwht_256_wave32_* on gfx1100 and gfx1201.

#include "g4/kv_format.hpp"
#include <hip/hip_runtime.h>
#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace g4::qwen4 {

// ============================================================================
// Constants & Opt-In Configuration
// ============================================================================

constexpr int      kKvTransformHeadDim      = 256;
constexpr int      kKvTransformNumHeads     = 16;
constexpr int      kKvTransformNumKvHeads   = 2;
constexpr int      kKvTransformGqaRatio     = kKvTransformNumHeads / kKvTransformNumKvHeads; // 8
constexpr int      kKvTransformRopeDims     = 64;
constexpr uint32_t kKvTransformPageTokens   = kKvPageTokens; // 64
constexpr uint32_t kKvTransformPageShift    = kKvPageShift;  // 6
constexpr uint32_t kKvTransformPageMask     = kKvPageMask;   // 63
constexpr float    kKvTransformAttnScale    = 1.0f / 16.0f;  // 1 / sqrt(256)
constexpr float    kKvTransformFwhtScale    = 0.0625f;       // 1 / sqrt(256) = 1 / 16

static_assert(kKvTransformHeadDim == 256 && kKvTransformPageTokens == 64,
              "Qwen4 KV transform library targets head_dim=256 and 64-token pages");

enum class KvTransformFlags : uint32_t {
    None        = 0u,
    Hadamard    = 1u << 0,
    Bms         = 1u << 1,
    HadamardBms = Hadamard | Bms,
};

constexpr KvTransformFlags operator|(KvTransformFlags a, KvTransformFlags b) noexcept {
    return static_cast<KvTransformFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

constexpr KvTransformFlags operator&(KvTransformFlags a, KvTransformFlags b) noexcept {
    return static_cast<KvTransformFlags>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

constexpr bool kv_transform_has_hadamard(KvTransformFlags flags) noexcept {
    return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(KvTransformFlags::Hadamard)) != 0u;
}

constexpr bool kv_transform_has_bms(KvTransformFlags flags) noexcept {
    return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(KvTransformFlags::Bms)) != 0u;
}

inline const char* kv_transform_flags_name(KvTransformFlags flags) noexcept {
    switch (flags) {
        case KvTransformFlags::None:        return "none";
        case KvTransformFlags::Hadamard:    return "hadamard";
        case KvTransformFlags::Bms:         return "bms";
        case KvTransformFlags::HadamardBms: return "hadamard_bms";
    }
    return "none";
}

inline bool parse_kv_transform_flags(std::string_view s, KvTransformFlags& out) noexcept {
    if (s == "none" || s == "off") {
        out = KvTransformFlags::None;
        return true;
    }
    if (s == "hadamard" || s == "fwht") {
        out = KvTransformFlags::Hadamard;
        return true;
    }
    if (s == "bms") {
        out = KvTransformFlags::Bms;
        return true;
    }
    if (s == "hadamard_bms" || s == "hadamard+bms" || s == "fwht_bms" || s == "all") {
        out = KvTransformFlags::HadamardBms;
        return true;
    }
    return false;
}

// Opt-in KV transform & quantization mode. Default is strictly identity FP16.
struct KvTransformMode {
    KvTransformFlags flags = KvTransformFlags::None;
    KvFormat         k_fmt = KvFormat::f16;
    KvFormat         v_fmt = KvFormat::f16;

    constexpr bool has_hadamard() const noexcept { return kv_transform_has_hadamard(flags); }
    constexpr bool has_bms()      const noexcept { return kv_transform_has_bms(flags); }
    constexpr bool is_identity()  const noexcept { return flags == KvTransformFlags::None; }

    static constexpr KvTransformMode f16(KvTransformFlags f = KvTransformFlags::None) noexcept {
        return KvTransformMode{f, KvFormat::f16, KvFormat::f16};
    }
    static constexpr KvTransformMode q8_0(KvTransformFlags f = KvTransformFlags::None) noexcept {
        return KvTransformMode{f, KvFormat::q8_0, KvFormat::q8_0};
    }
    static constexpr KvTransformMode k8v4(KvTransformFlags f = KvTransformFlags::None) noexcept {
        return KvTransformMode{f, KvFormat::q8_0, KvFormat::q4_0};
    }
    static constexpr KvTransformMode q4_0(KvTransformFlags f = KvTransformFlags::None) noexcept {
        return KvTransformMode{f, KvFormat::q4_0, KvFormat::q4_0};
    }
};

// ============================================================================
// Page Metadata & KV Cache Views
// ============================================================================

// Per-(physical_page, kv_head) BMS metadata for one full-attention layer.
// mu_k and mu_v are stored in the SAME space as the quantized KV cache
// (i.e., already H_256-rotated when KvTransformFlags::Hadamard is enabled).
// Indexing:
//   meta_idx = size_t(phys_page) * num_kv_heads + size_t(kv_head)
//   mu_k_ptr = mu_k + meta_idx * 256   (512 B, 512-byte aligned)
//   mu_v_ptr = mu_v + meta_idx * 256   (512 B, 512-byte aligned)
//   is_sealed = (sealed != nullptr) && (sealed[meta_idx] != 0)
struct KvBmsMetaView {
    uint16_t* mu_k               = nullptr; // FP16 [max_physical_pages, num_kv_heads, 256]
    uint16_t* mu_v               = nullptr; // FP16 [max_physical_pages, num_kv_heads, 256]
    uint8_t*  sealed             = nullptr; // U8   [max_physical_pages, num_kv_heads]
    uint32_t  num_kv_heads       = uint32_t(kKvTransformNumKvHeads);
    uint32_t  max_physical_pages = 0;
};

constexpr size_t kv_bms_page_meta_mu_bytes(
    uint32_t max_physical_pages,
    uint32_t num_kv_heads = uint32_t(kKvTransformNumKvHeads)) noexcept {
    return size_t(max_physical_pages) * size_t(num_kv_heads) *
           size_t(kKvTransformHeadDim) * sizeof(uint16_t);
}

constexpr size_t kv_bms_page_meta_sealed_bytes(
    uint32_t max_physical_pages,
    uint32_t num_kv_heads = uint32_t(kKvTransformNumKvHeads)) noexcept {
    return size_t(max_physical_pages) * size_t(num_kv_heads) * sizeof(uint8_t);
}

constexpr size_t kv_bms_page_meta_total_bytes(
    uint32_t max_physical_pages,
    uint32_t num_kv_heads = uint32_t(kKvTransformNumKvHeads)) noexcept {
    return 2u * kv_bms_page_meta_mu_bytes(max_physical_pages, num_kv_heads) +
           kv_bms_page_meta_sealed_bytes(max_physical_pages, num_kv_heads);
}

// Standalone KV cache view matching QsaKvCacheView layout verbatim:
//   phys_page(lp) = page_table ? page_table[session_id * page_table_stride + lp] : lp
//   slot(pos)     = (phys_page(pos >> 6) << 6) | (pos & 63)
//   row_ptr       = base + (slot * num_kv_heads + kv_head) * kv_head_row_bytes(fmt, 256)
struct KvTransformCacheView {
    void*          cache_k           = nullptr;
    void*          cache_v           = nullptr;
    KvFormat       k_fmt             = KvFormat::f16;
    KvFormat       v_fmt             = KvFormat::f16;
    const int32_t* page_table        = nullptr; // nullptr => linear contiguous slots
    uint32_t       page_table_stride = 0;       // logical pages per session in page_table
    uint32_t       session_id        = 0;
    uint32_t       capacity_tokens   = 0;       // linear token capacity when page_table == nullptr
    uint32_t       num_kv_heads      = uint32_t(kKvTransformNumKvHeads);
};

// ============================================================================
// Portable Host Reference Helpers (FP16, Exact H_256 FWHT, Q8_0 / Q4_0 Codec)
// ============================================================================

inline float kv_host_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t kv_host_f32_to_fp16(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7C00u | static_cast<uint16_t>((mant >> 13) | 1u));
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased < -24) return sign;
    if (unbiased < -14) {
        const uint32_t sig = mant | 0x00800000u;
        const int shift = -unbiased - 1;
        uint32_t hmant = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hmant & 1u))) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }
    uint32_t hexp = static_cast<uint32_t>(unbiased + 15);
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0u;
            ++hexp;
            if (hexp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
}

// Exact in-place 256-dim orthogonal involutory Walsh-Hadamard transform:
//   H_256 = (1/16) * W_256,  H_256^T = H_256,  H_256^2 = I_256.
inline void fwht_256_cpu(float v[kKvTransformHeadDim]) noexcept {
    for (int len = 1; len < kKvTransformHeadDim; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < kKvTransformHeadDim; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < kKvTransformHeadDim; ++i) {
        v[i] *= kKvTransformFwhtScale;
    }
}

// Host KV row quantization matching qwen4_35b_attn.hip:store_head_row_wave32_d256 verbatim.
inline void kv_host_quantize_row_d256(
    KvFormat fmt,
    const float src[kKvTransformHeadDim],
    unsigned char* dst) noexcept {
    if (fmt == KvFormat::f32) {
        std::memcpy(dst, src, size_t(kKvTransformHeadDim) * sizeof(float));
        return;
    }
    if (fmt == KvFormat::f16) {
        auto* out = reinterpret_cast<uint16_t*>(dst);
        for (int i = 0; i < kKvTransformHeadDim; ++i) {
            out[i] = kv_host_f32_to_fp16(src[i]);
        }
        return;
    }
    if (fmt == KvFormat::q8_0) {
        auto* qs = reinterpret_cast<int8_t*>(dst);
        auto* scales = reinterpret_cast<uint16_t*>(dst + kKvTransformHeadDim);
        for (int b = 0; b < 8; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, std::fabs(src[b * 32 + j]));
            }
            const uint16_t hs = kv_host_f32_to_fp16(amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f);
            const float rs = kv_host_fp16_to_f32(hs);
            const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
            scales[b] = hs;
            for (int j = 0; j < 32; ++j) {
                int q = static_cast<int>(std::nearbyint(src[b * 32 + j] * inv));
                q = std::max(-127, std::min(127, q));
                qs[b * 32 + j] = static_cast<int8_t>(q);
            }
        }
        return;
    }
    // KvFormat::q4_0: 128 packed bytes (even dim = low nibble, odd dim = high nibble, +8 bias) + 8 FP16 scales
    auto* scales = reinterpret_cast<uint16_t*>(dst + (kKvTransformHeadDim >> 1));
    for (int b = 0; b < 8; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(src[b * 32 + j]));
        }
        const uint16_t hs = kv_host_f32_to_fp16(amax > 0.0f ? amax * (1.0f / 7.0f) : 0.0f);
        const float rs = kv_host_fp16_to_f32(hs);
        const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
        scales[b] = hs;
        for (int j = 0; j < 32; j += 2) {
            int q0 = static_cast<int>(std::nearbyint(src[b * 32 + j + 0] * inv));
            int q1 = static_cast<int>(std::nearbyint(src[b * 32 + j + 1] * inv));
            q0 = std::max(-7, std::min(7, q0)) + 8;
            q1 = std::max(-7, std::min(7, q1)) + 8;
            dst[(b << 4) + (j >> 1)] = static_cast<unsigned char>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

// Host KV row dequantization matching qwen4_35b_attn.hip:load_head_8_contig_d256 verbatim.
inline void kv_host_dequantize_row_d256(
    KvFormat fmt,
    const unsigned char* src,
    float dst[kKvTransformHeadDim]) noexcept {
    if (fmt == KvFormat::f32) {
        std::memcpy(dst, src, size_t(kKvTransformHeadDim) * sizeof(float));
        return;
    }
    if (fmt == KvFormat::f16) {
        const auto* in = reinterpret_cast<const uint16_t*>(src);
        for (int i = 0; i < kKvTransformHeadDim; ++i) {
            dst[i] = kv_host_fp16_to_f32(in[i]);
        }
        return;
    }
    if (fmt == KvFormat::q8_0) {
        const auto* qs = reinterpret_cast<const int8_t*>(src);
        const auto* scales = reinterpret_cast<const uint16_t*>(src + kKvTransformHeadDim);
        for (int b = 0; b < 8; ++b) {
            const float s = kv_host_fp16_to_f32(scales[b]);
            for (int j = 0; j < 32; ++j) {
                dst[b * 32 + j] = float(qs[b * 32 + j]) * s;
            }
        }
        return;
    }
    // KvFormat::q4_0
    const auto* scales = reinterpret_cast<const uint16_t*>(src + (kKvTransformHeadDim >> 1));
    for (int b = 0; b < 8; ++b) {
        const float s = kv_host_fp16_to_f32(scales[b]);
        for (int j = 0; j < 32; j += 2) {
            const uint8_t byte = src[(b << 4) + (j >> 1)];
            dst[b * 32 + j + 0] = float(int(byte & 0xFu) - 8) * s;
            dst[b * 32 + j + 1] = float(int((byte >> 4) & 0xFu) - 8) * s;
        }
    }
}

// ============================================================================
// Device Wave32 Primitives: In-Register FWHT-256, KV Codec & BMS Attention
// ============================================================================
#if defined(__HIPCC__)

__device__ __forceinline__ float kv_xform_wave_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float kv_xform_wave_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ void fwht_8_local(float v[8]) {
    // Stage 0 (bit 0, stride 1)
    {
        const float a0 = v[0], b0 = v[1]; v[0] = a0 + b0; v[1] = a0 - b0;
        const float a1 = v[2], b1 = v[3]; v[2] = a1 + b1; v[3] = a1 - b1;
        const float a2 = v[4], b2 = v[5]; v[4] = a2 + b2; v[5] = a2 - b2;
        const float a3 = v[6], b3 = v[7]; v[6] = a3 + b3; v[7] = a3 - b3;
    }
    // Stage 1 (bit 1, stride 2)
    {
        const float a0 = v[0], b0 = v[2]; v[0] = a0 + b0; v[2] = a0 - b0;
        const float a1 = v[1], b1 = v[3]; v[1] = a1 + b1; v[3] = a1 - b1;
        const float a2 = v[4], b2 = v[6]; v[4] = a2 + b2; v[6] = a2 - b2;
        const float a3 = v[5], b3 = v[7]; v[5] = a3 + b3; v[7] = a3 - b3;
    }
    // Stage 2 (bit 2, stride 4)
    {
        const float a0 = v[0], b0 = v[4]; v[0] = a0 + b0; v[4] = a0 - b0;
        const float a1 = v[1], b1 = v[5]; v[1] = a1 + b1; v[5] = a1 - b1;
        const float a2 = v[2], b2 = v[6]; v[2] = a2 + b2; v[6] = a2 - b2;
        const float a3 = v[3], b3 = v[7]; v[3] = a3 + b3; v[7] = a3 - b3;
    }
}

__device__ __forceinline__ void fwht_32_cross_lane(float v[8], int lane) {
    // 5 cross-lane butterfly stages across XOR masks 1, 2, 4, 8, 16.
    // Branchless FMA butterfly:
    //   (lane & mask) == 0 -> partner + (+1) * self = self + partner
    //   (lane & mask) != 0 -> partner + (-1) * self = partner - self
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = (lane & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float partner = __shfl_xor(v[i], mask, 32);
            v[i] = fmaf(sign, v[i], partner);
        }
    }
}

// In-register 256-dim orthogonal involutory FWHT (H_256 = (1/16) * W_256)
// for wave32 CONTIGUOUS layout: lane l holds dims [8*l + 0 .. 8*l + 7].
// Matches qwen4_35b_attn.hip attention loops (load_scaled_q_one / load_head_8_contig_d256).
// Zero LDS, zero register spills.
__device__ __forceinline__ void fwht_256_wave32_contiguous(float v[8], int lane) {
    fwht_8_local(v);
    fwht_32_cross_lane(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= kKvTransformFwhtScale;
    }
}

__device__ __forceinline__ void fwht_256_wave32_contiguous(float v[8]) {
    fwht_256_wave32_contiguous(v, static_cast<int>(threadIdx.x & 31u));
}

// In-register 256-dim orthogonal involutory FWHT (H_256 = (1/16) * W_256)
// for wave32 STRIDED layout: lane l holds dims [l + 32*0 .. l + 32*7].
// Matches qwen4_35b_attn.hip QKV prep (qkv_prep_head_wave / store_head_row_wave32_d256).
// Zero LDS, zero register spills.
__device__ __forceinline__ void fwht_256_wave32_strided(float v[8], int lane) {
    fwht_32_cross_lane(v, lane);
    fwht_8_local(v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= kKvTransformFwhtScale;
    }
}

__device__ __forceinline__ void fwht_256_wave32_strided(float v[8]) {
    fwht_256_wave32_strided(v, static_cast<int>(threadIdx.x & 31u));
}

// Unpack 8 FP16 values from a 128-bit uint4 load.
__device__ __forceinline__ void kv_xform_unpack_f16_u4(uint4 u, float out[8]) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    const float2 f2 = __half22float2(h[2]);
    const float2 f3 = __half22float2(h[3]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

// Pack 8 FP32 values into 8 FP16 values inside a 128-bit uint4.
__device__ __forceinline__ uint4 kv_xform_pack_f16_u4(const float v[8]) {
    __half2 h[4];
    h[0] = __halves2half2(__float2half_rn(v[0]), __float2half_rn(v[1]));
    h[1] = __halves2half2(__float2half_rn(v[2]), __float2half_rn(v[3]));
    h[2] = __halves2half2(__float2half_rn(v[4]), __float2half_rn(v[5]));
    h[3] = __halves2half2(__float2half_rn(v[6]), __float2half_rn(v[7]));
    uint4 u;
    __builtin_memcpy(&u, h, sizeof(uint4));
    return u;
}

// Vectorized contiguous load of one 256-dim KV head row: lane l loads dims [8*l .. 8*l+7].
// Exact layout parity with qwen4_35b_attn.hip:load_head_8_contig_d256.
template <KvFormat Fmt>
__device__ __forceinline__ void kv_xform_load_head_8_contig_d256(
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
        kv_xform_unpack_f16_u4(u, out);
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float s = __half2float(
            reinterpret_cast<const __half*>(row + kKvTransformHeadDim)[lane >> 2]);
        const uint2 u = reinterpret_cast<const uint2*>(row)[lane];
        const int8_t* q = reinterpret_cast<const int8_t*>(&u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = float(q[i]) * s;
        }
    } else { // KvFormat::q4_0
        const float s = __half2float(
            reinterpret_cast<const __half*>(row + (kKvTransformHeadDim >> 1))[lane >> 2]);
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

// Vectorized contiguous store of one 256-dim KV head row: lane l stores dims [8*l .. 8*l+7].
// 4 consecutive lanes (lane & 3) form one 32-element Q8_0 / Q4_0 block.
// Bit-for-bit compatible with qwen4_35b_attn.hip:store_head_row_wave32_d256.
template <KvFormat Fmt>
__device__ __forceinline__ void kv_xform_store_head_8_contig_d256(
    const float v[8],
    unsigned char* __restrict__ dst,
    int lane) {
    if constexpr (Fmt == KvFormat::f32) {
        reinterpret_cast<float4*>(dst)[lane * 2 + 0] = make_float4(v[0], v[1], v[2], v[3]);
        reinterpret_cast<float4*>(dst)[lane * 2 + 1] = make_float4(v[4], v[5], v[6], v[7]);
    } else if constexpr (Fmt == KvFormat::f16) {
        reinterpret_cast<uint4*>(dst)[lane] = kv_xform_pack_f16_u4(v);
    } else if constexpr (Fmt == KvFormat::q8_0) {
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

        const __half hs = __float2half_rn(amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f);
        const float rs = __half2float(hs);
        const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;

        auto q8_clamp = [inv](float x) -> uint32_t {
            const int q = max(-127, min(127, __float2int_rn(x * inv)));
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
        };
        const uint32_t p0 =
            (q8_clamp(v[0])      ) |
            (q8_clamp(v[1]) <<  8) |
            (q8_clamp(v[2]) << 16) |
            (q8_clamp(v[3]) << 24);
        const uint32_t p1 =
            (q8_clamp(v[4])      ) |
            (q8_clamp(v[5]) <<  8) |
            (q8_clamp(v[6]) << 16) |
            (q8_clamp(v[7]) << 24);
        reinterpret_cast<uint2*>(dst)[lane] = make_uint2(p0, p1);
        if ((lane & 3) == 0) {
            reinterpret_cast<__half*>(dst + kKvTransformHeadDim)[lane >> 2] = hs;
        }
    } else { // KvFormat::q4_0
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

        const __half hs = __float2half_rn(amax > 0.0f ? amax * (1.0f / 7.0f) : 0.0f);
        const float rs = __half2float(hs);
        const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;

        auto q4_nibble = [inv](float x) -> uint32_t {
            const int q = max(-7, min(7, __float2int_rn(x * inv))) + 8;
            return static_cast<uint32_t>(q & 0xFu);
        };
        const uint32_t packed =
            (q4_nibble(v[0])      ) |
            (q4_nibble(v[1]) <<  4) |
            (q4_nibble(v[2]) <<  8) |
            (q4_nibble(v[3]) << 12) |
            (q4_nibble(v[4]) << 16) |
            (q4_nibble(v[5]) << 20) |
            (q4_nibble(v[6]) << 24) |
            (q4_nibble(v[7]) << 28);
        reinterpret_cast<uint32_t*>(dst)[lane] = packed;
        if ((lane & 3) == 0) {
            reinterpret_cast<__half*>(dst + (kKvTransformHeadDim >> 1))[lane >> 2] = hs;
        }
    }
}

// Load 8 contiguous FP16 page-mean elements for lane l (dims [8*l .. 8*l+7]).
__device__ __forceinline__ void kv_xform_load_mu_contig_d256(
    const uint16_t* __restrict__ mu_page_head,
    int lane,
    float mu[8]) {
    const uint4 u = reinterpret_cast<const uint4*>(mu_page_head)[lane];
    kv_xform_unpack_f16_u4(u, mu);
}

// Exact page-level algebraic BMS Key bias helper:
//   bias_p = dot(q_rot, mu_k[page, kv_head])
// Compute ONCE per sealed page; add to each token's residual dot product.
__device__ __forceinline__ float kv_bms_page_k_bias_wave32(
    const float q_rot[8],
    const uint16_t* __restrict__ mu_k_page_head,
    int lane) {
    float mu[8];
    kv_xform_load_mu_contig_d256(mu_k_page_head, lane, mu);
    float d = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d = fmaf(q_rot[i], mu[i], d);
    }
    return kv_xform_wave_sum(d);
}

// Exact page-level algebraic BMS Value restoration helper:
//   acc += W_p * mu_v[page, kv_head]
// Call ONCE at the end of each sealed page (or block), where W_p is the
// online-softmax-rescaled weight sum of tokens attended within that page.
__device__ __forceinline__ void kv_bms_page_v_restore_wave32(
    float page_weight_sum,
    const uint16_t* __restrict__ mu_v_page_head,
    int lane,
    float acc[8]) {
    float mu[8];
    kv_xform_load_mu_contig_d256(mu_v_page_head, lane, mu);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = fmaf(page_weight_sum, mu[i], acc[i]);
    }
}

// Exact page-level online-softmax attention over `n_tokens` (1..64) in physical page
// `phys_page` for one wave32 holding pre-scaled rotated query `q_rot_scaled[8]`.
// When `is_sealed` is true:
//   - Computes `bias_p = dot(q_rot_scaled, mu_k)` ONCE per page.
//   - Tracks page-local rescaled weight sum `W_p` across all tokens in the page.
//   - Applies ONE `acc += W_p * mu_v` at page end.
// When `is_sealed` is false:
//   - Attends directly to unsealed tokens with zero metadata reads.
template <KvFormat KFmt, KvFormat VFmt>
__device__ __forceinline__ void kv_bms_attend_page_wave32(
    uint32_t phys_page,
    uint32_t n_tokens,
    int kv_head,
    uint32_t num_kv_heads,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const uint16_t* __restrict__ mu_k_page_head,
    const uint16_t* __restrict__ mu_v_page_head,
    bool is_sealed,
    int lane,
    const float q_rot_scaled[8],
    float& m,
    float& l,
    float acc[8]) {
    constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kKvTransformHeadDim));
    constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kKvTransformHeadDim));
    const size_t k_tok_bytes = size_t(num_kv_heads) * k_row_bytes;
    const size_t v_tok_bytes = size_t(num_kv_heads) * v_row_bytes;

    const uint32_t base_slot = phys_page << kKvTransformPageShift;
    const unsigned char* __restrict__ pk_base =
        cache_k + size_t(base_slot) * k_tok_bytes + size_t(kv_head) * k_row_bytes;
    const unsigned char* __restrict__ pv_base =
        cache_v + size_t(base_slot) * v_tok_bytes + size_t(kv_head) * v_row_bytes;

    const float bias_p = is_sealed
        ? kv_bms_page_k_bias_wave32(q_rot_scaled, mu_k_page_head, lane)
        : 0.0f;

    float w_page = 0.0f;
    for (uint32_t j = 0u; j < n_tokens; ++j) {
        float kv[8];
        kv_xform_load_head_8_contig_d256<KFmt>(pk_base + size_t(j) * k_tok_bytes, lane, kv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q_rot_scaled[i], kv[i], dot);
        }
        const float score = bias_p + kv_xform_wave_sum(dot);

        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(score - m_new);
        m = m_new;
        l = fmaf(l, alpha, p);
        w_page = fmaf(w_page, alpha, p);

        float vv[8];
        kv_xform_load_head_8_contig_d256<VFmt>(pv_base + size_t(j) * v_tok_bytes, lane, vv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, p * vv[i]);
        }
    }

    if (is_sealed) {
        kv_bms_page_v_restore_wave32(w_page, mu_v_page_head, lane, acc);
    }
}

#endif // defined(__HIPCC__)

// ============================================================================
// Host Launchers (Implemented in qwen4_35b_kv_transform.hip)
// ============================================================================

// Seal `num_pages` complete 64-token pages starting at logical page `start_logical_page`
// directly from prefill FP32 K/V buffers [num_pages * 64, num_kv_heads, 256].
// - Applies FWHT-256 when mode.has_hadamard() is true.
// - Computes FP32 page means, stores FP16 mu_k/mu_v, subtracts FP16-rounded means,
//   quantizes residuals into cache_k/cache_v (k_fmt / v_fmt), and sets sealed = 1
//   when mode.has_bms() is true (otherwise stores directly with sealed = 0).
void kv_page_seal_bms_from_f32(
    const float* k_src,
    const float* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_logical_page,
    uint32_t num_pages,
    hipStream_t stream = nullptr);

// Seal `num_pages` complete 64-token pages starting at logical page `start_logical_page`
// directly from prefill FP16 K/V buffers [num_pages * 64, num_kv_heads, 256].
void kv_page_seal_bms_from_f16(
    const uint16_t* k_src,
    const uint16_t* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_logical_page,
    uint32_t num_pages,
    hipStream_t stream = nullptr);

// Seal `num_pages` complete 64-token pages starting at logical page `start_logical_page`
// IN-PLACE from existing unsealed KV page buffers (F16/F32/Q8_0/Q4_0).
// - `apply_hadamard_on_read`: set false when unsealed append already applied FWHT-256;
//   set true when converting raw unrotated KV pages.
void kv_page_seal_bms_inplace(
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_logical_page,
    uint32_t num_pages,
    bool apply_hadamard_on_read = false,
    hipStream_t stream = nullptr);

// HIP-Graph capture-safe T=1 decode page-seal trigger.
// Reads pos = device_pos[0]. Returns immediately unless mode.has_bms() && (pos & 63) == 63,
// in which case it seals logical page (pos >> 6) in-place (assuming unsealed tokens were
// already Hadamard-rotated if mode.has_hadamard()).
void kv_page_seal_bms_decode_if_full(
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    const uint32_t* device_pos,
    hipStream_t stream = nullptr);

// Append `tokens` from FP32 K/V [tokens, num_kv_heads, 256] at consecutive positions
// [start_pos .. start_pos + tokens - 1] as unsealed page entries.
// Optionally applies FWHT-256 when mode.has_hadamard() is true, marks touched page(s)
// sealed = 0 (no write amplification on decode).
void kv_append_unsealed_transform_prefill(
    const float* k_src,
    const float* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_pos,
    uint32_t tokens,
    hipStream_t stream = nullptr);

// HIP-Graph capture-safe single-token decode unsealed append at pos = device_pos[0].
void kv_append_unsealed_transform_decode(
    const float* k_src,
    const float* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    const uint32_t* device_pos,
    hipStream_t stream = nullptr);

// Standalone reference attention verification kernel supporting arbitrary seq_len
// spanning sealed 64-token pages + trailing unsealed (< 64-token) page.
// - q_in  : [num_heads, 256] FP32 (raw unrotated query; rotated internally if Hadamard is ON)
// - out   : [num_heads, 256] FP32 (restored to original space via inverse FWHT if Hadamard is ON)
void kv_attn_reference_transform(
    const float* q_in,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t seq_len,
    float* out,
    int num_heads = kKvTransformNumHeads,
    float attn_scale = kKvTransformAttnScale,
    hipStream_t stream = nullptr);

// Standalone GPU unit-test launcher for fwht_256_wave32_contiguous / fwht_256_wave32_strided.
// Transforms `num_vectors` contiguous 256-float rows in-place (out_vec may alias in_vec).
void kv_transform_fwht_256_run_gpu(
    const float* in_vec,
    float* out_vec,
    uint32_t num_vectors,
    bool use_strided_layout,
    hipStream_t stream = nullptr);

} // namespace g4::qwen4
