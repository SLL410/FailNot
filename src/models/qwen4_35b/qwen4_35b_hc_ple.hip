// Hyper-Connections (hc=4, d_model=2048, low_rank=256) and Layer-1 PLE
// (Engram N-gram Hash Embedding + Dilated Conv1D, dilation=3) for Qwen4-35B-A3B.
//
// Engineered for RX 7900 XTX (gfx1100, wave32) and RDNA4 (gfx1201, wave32)
// with zero VGPR/SGPR spills and zero compiler warnings.
//
// Reference: vendor/llama.cpp/src/models/qwen4exp.cpp (commit 054a1babf3f5, MIT License).

#include "qwen4_35b_kernels.hpp"
#include "g4/gpu_arch.hpp"
#include "g4/quant/fdot2_common.hpp"
#include "g4/quant/lut_tables.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace g4::qwen4 {
namespace {

void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(e));
    }
}

// ============================================================================
// Portable Host FP16 Conversions (for IQ4_NL CPU Dequantization)
// ============================================================================

inline float host_fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal binary16 -> normal binary32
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
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t host_f32_to_fp16_bits(float f) noexcept {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint16_t nan_mant = static_cast<uint16_t>((mant >> 13) | 1u);
        return static_cast<uint16_t>(sign | 0x7C00u | nan_mant);
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> inf
    }
    if (unbiased < -24) {
        return sign; // underflow -> 0
    }
    if (unbiased < -14) {
        // Subnormal binary16 (round to nearest even)
        const uint32_t sig = mant | 0x00800000u;
        const int shift = -unbiased - 1; // in [14..23]
        uint32_t hmant = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hmant & 1u))) {
            ++hmant;
        }
        return static_cast<uint16_t>(sign | hmant);
    }
    uint32_t hexp = static_cast<uint32_t>(unbiased + 15);
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0;
            ++hexp;
            if (hexp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
}

inline float host_bf16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float host_e8m0_to_f32_half(uint8_t e) noexcept {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void host_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) noexcept {
    if (j < 4) {
        *d = static_cast<uint8_t>(q[j] & 63u);
        *m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

// ============================================================================
// Device Math & Wave32 Primitives (gfx1100 + gfx1201)
// ============================================================================

__device__ __forceinline__ int32_t dev_dp4a_s8(int32_t a, int32_t b, int32_t acc) {
#if G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const auto* pa = reinterpret_cast<const int8_t*>(&a);
    const auto* pb = reinterpret_cast<const int8_t*>(&b);
    return acc + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ uint4 dev_load_u4(const void* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float4 dev_load_f4(const void* p) {
    float4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void dev_store_f4(void* p, float4 v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

__device__ __forceinline__ uint2 dev_load_u2(const void* p) {
    uint2 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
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

__device__ __forceinline__ float4 dev_unpack_u2_to_f4(uint2 u) {
    __half2 h01, h23;
    __builtin_memcpy(&h01, &u.x, sizeof(uint32_t));
    __builtin_memcpy(&h23, &u.y, sizeof(uint32_t));
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

__device__ __forceinline__ uint16_t dev_load_u16(const void* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

using nt_u32x4    = uint32_t __attribute__((ext_vector_type(4)));
using nt_u32x4_u1 = nt_u32x4 __attribute__((aligned(1)));
using nt_u16_u1   = uint16_t __attribute__((aligned(1)));

template <bool NonTemporal>
__device__ __forceinline__ uint4 dev_load_u4_nt(const void* p) {
    if constexpr (NonTemporal) {
        const nt_u32x4 v = __builtin_nontemporal_load(static_cast<const nt_u32x4_u1*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return dev_load_u4(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint16_t dev_load_u16_nt(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const nt_u16_u1*>(p));
    } else {
        return dev_load_u16(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint4 dev_load_aligned_u4_nt(const uint4* p) {
    if constexpr (NonTemporal) {
        const nt_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const nt_u32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint16_t dev_load_aligned_u16_nt(const uint16_t* p) {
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

template <bool NonTemporal, bool SoaWeights>
__device__ __forceinline__ void dev_load_q8_0_half_row(const uint8_t* row_ptr,
                                                       int cols,
                                                       int blk,
                                                       int sub2,
                                                       float& wd_out,
                                                       uint4& w4_out) {
    if constexpr (SoaWeights) {
        w4_out = dev_load_aligned_u4_nt<NonTemporal>(
            reinterpret_cast<const uint4*>(row_ptr) + static_cast<size_t>(blk) * 2u + static_cast<size_t>(sub2));
        wd_out = dev_fp16_bits_to_f32(dev_load_aligned_u16_nt<NonTemporal>(
            reinterpret_cast<const uint16_t*>(row_ptr + cols) + blk));
    } else {
        const uint8_t* wb = row_ptr + static_cast<size_t>(blk) * sizeof(g4::quant::BlockQ8_0);
        wd_out = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(wb));
        w4_out = dev_load_u4_nt<NonTemporal>(wb + 2 + sub2 * 16);
    }
}

using nt_u8_u1 = uint8_t __attribute__((aligned(1)));

template <bool NonTemporal>
__device__ __forceinline__ uint8_t dev_load_u8_nt(const uint8_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const nt_u8_u1*>(p));
    } else {
        return *p;
    }
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

__device__ __forceinline__ float dev_dot4_bf16_u2_f4(uint2 w_bf16x4, float4 x) {
    const float w0 = dev_bf16_to_f32(static_cast<uint16_t>(w_bf16x4.x & 0xFFFFu));
    const float w1 = dev_bf16_to_f32(static_cast<uint16_t>(w_bf16x4.x >> 16));
    const float w2 = dev_bf16_to_f32(static_cast<uint16_t>(w_bf16x4.y & 0xFFFFu));
    const float w3 = dev_bf16_to_f32(static_cast<uint16_t>(w_bf16x4.y >> 16));
    return __builtin_fmaf(w0, x.x, __builtin_fmaf(w1, x.y, __builtin_fmaf(w2, x.z, w3 * x.w)));
}

template <bool NonTemporal>
__device__ __forceinline__ void dev_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d_out, uint8_t& m_out) {
    if (j < 4) {
        d_out = static_cast<uint8_t>(dev_load_u8_nt<NonTemporal>(q + j) & 63u);
        m_out = static_cast<uint8_t>(dev_load_u8_nt<NonTemporal>(q + j + 4) & 63u);
    } else {
        const uint8_t q4 = dev_load_u8_nt<NonTemporal>(q + j + 4);
        const uint8_t q0 = dev_load_u8_nt<NonTemporal>(q + j - 4);
        const uint8_t q1 = dev_load_u8_nt<NonTemporal>(q + j);
        d_out = static_cast<uint8_t>((q4 & 0x0Fu) | ((q0 >> 6) << 4));
        m_out = static_cast<uint8_t>((q4 >> 4)    | ((q1 >> 6) << 4));
    }
}

__device__ __forceinline__ uint32_t dev_unpack_q6k_4x_s8(uint32_t ql_w, uint32_t qh_w, int ql_hi, int qh_shift) {
    const uint32_t lo = ql_hi ? ((ql_w >> 4) & 0x0F0F0F0Fu) : (ql_w & 0x0F0F0F0Fu);
    const uint32_t hi = ((qh_w >> qh_shift) & 0x03030303u) << 4;
    const uint32_t u = lo | hi; // each byte in 0..63
    const uint32_t neg = (~u) & 0x20202020u;
    return (u & 0x1F1F1F1Fu) | (neg * 7u); // exact signed int8 in [-32..31]
}

__device__ __forceinline__ uint32_t dev_unpack_q5k_4x_u8(uint32_t qs_w, uint32_t qh_w, int is_hi, int bit_shift) {
    const uint32_t lo = is_hi ? ((qs_w >> 4) & 0x0F0F0F0Fu) : (qs_w & 0x0F0F0F0Fu);
    const uint32_t hi = ((qh_w >> bit_shift) & 0x01010101u) << 4;
    return lo | hi; // [0..31], fits in positive int8_t for sudot4!
}

__device__ __forceinline__ uint32_t dev_unpack_q4k_4x_u8(uint32_t qs_w, int is_hi) {
    return is_hi ? ((qs_w >> 4) & 0x0F0F0F0Fu) : (qs_w & 0x0F0F0F0Fu); // [0..15]
}

enum HcQKind : int {
    kHcQ8_0_Packed  = 0,
    kHcQ8_0_SoaRL   = 1,
    kHcQ6_K_Packed  = 2,
    kHcQ6_K_SoaRL   = 3,
    kHcQ6_K_SoaPlan = 4,
    kHcQ5_K_Packed  = 5,
    kHcQ4_K_Packed  = 6,
    kHcBf16         = 7,
    kHcUnsupported  = -1,
};

inline int classify_hc_down_kind(const g4::quant::TensorRef& w) noexcept {
    using g4::quant::GgmlType;
    if (w.dtype == GgmlType::Q8_0) {
        if ((w.cols % 32) != 0) return kHcUnsupported;
        if (w.is_soa) return g4::quant::soa_q8_0_is_row_local(w.cols) ? kHcQ8_0_SoaRL : kHcUnsupported;
        return kHcQ8_0_Packed;
    }
    if ((w.cols % 256) != 0) return kHcUnsupported;
    if (w.dtype == GgmlType::Q6_K) {
        if (!w.is_soa) return kHcQ6_K_Packed;
        return g4::quant::soa_q6_K_is_row_local(w.cols) ? kHcQ6_K_SoaRL : kHcQ6_K_SoaPlan;
    }
    if (w.dtype == GgmlType::Q5_K && !w.is_soa) return kHcQ5_K_Packed;
    if (w.dtype == GgmlType::Q4_K && !w.is_soa) return kHcQ4_K_Packed;
    return kHcUnsupported;
}

inline int classify_hc_up_kind(const g4::quant::TensorRef& w) noexcept {
    if (w.dtype == g4::quant::GgmlType::BF16 && !w.is_soa && w.cols == 256) {
        return kHcBf16;
    }
    return classify_hc_down_kind(w);
}

inline bool hc_kind_has_min(int kind) noexcept {
    return (kind == kHcQ5_K_Packed) || (kind == kHcQ4_K_Packed);
}

// Unified 16-element half-block loader for {Q8_0, Q6_K, Q5_K, Q4_K} (packed + row-local/planar SoA).
// Produces 16 signed int8 weights in w4_out + scale wd_out + optional min-term wm_out (zero for Q8_0/Q6_K).
// Unpacks weights ONCE outside any multi-token loop (identical 5-6 VGPR footprint across all 4 dtypes!).
template <bool NonTemporal>
__device__ __forceinline__ void dev_load_hc_q16(int kind,
                                                const uint8_t* __restrict__ base,
                                                int total_rows,
                                                int cols,
                                                int row,
                                                int blk,
                                                int sub2,
                                                uint4& w4_out,
                                                float& wd_out,
                                                float& wm_out) {
    wm_out = 0.0f;
    if (kind == kHcQ8_0_SoaRL) {
        const size_t row_bytes = static_cast<size_t>(cols >> 5) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* rp = base + static_cast<size_t>(row) * row_bytes;
        w4_out = dev_load_aligned_u4_nt<NonTemporal>(
            reinterpret_cast<const uint4*>(rp) + static_cast<size_t>(blk) * 2u + static_cast<size_t>(sub2));
        wd_out = dev_fp16_bits_to_f32(dev_load_aligned_u16_nt<NonTemporal>(
            reinterpret_cast<const uint16_t*>(rp + cols) + blk));
        return;
    }
    if (kind == kHcQ8_0_Packed) {
        const size_t row_bytes = static_cast<size_t>(cols >> 5) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* wb = base + static_cast<size_t>(row) * row_bytes +
                            static_cast<size_t>(blk) * sizeof(g4::quant::BlockQ8_0);
        wd_out = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(wb));
        w4_out = dev_load_u4_nt<NonTemporal>(wb + 2 + sub2 * 16);
        return;
    }

    const int num_sb    = cols >> 8;
    const int sb        = blk >> 3;
    const int blk_in_sb = blk & 7;

    if (kind == kHcQ6_K_Packed || kind == kHcQ6_K_SoaRL || kind == kHcQ6_K_SoaPlan) {
        const int sub16    = (blk_in_sb << 1) | sub2;
        const int n_half   = blk_in_sb >> 2;
        const int q_quad   = blk_in_sb & 3;
        const int ql_off   = n_half * 64 + (q_quad & 1) * 32 + sub2 * 16;
        const int qh_off   = n_half * 32 + sub2 * 16;
        const int ql_hi    = q_quad >> 1;
        const int qh_shift = q_quad * 2;

        uint4 ql4, qh4;
        int8_t sc;
        uint16_t d_bits;
        if (kind == kHcQ6_K_SoaRL) {
            const uint8_t* rp = base + static_cast<size_t>(row) * static_cast<size_t>(num_sb) * 210u;
            ql4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(sb) * 128u + ql_off));
            qh4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 64u + qh_off));
            sc = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(
                rp + static_cast<size_t>(num_sb) * 192u + static_cast<size_t>(sb) * 16u + sub16));
            d_bits = dev_load_aligned_u16_nt<NonTemporal>(
                reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u) + sb);
        } else if (kind == kHcQ6_K_SoaPlan) {
            const size_t total_sb = static_cast<size_t>(total_rows) * static_cast<size_t>(num_sb);
            const size_t gsb      = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
            ql4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(base + gsb * 128u + ql_off));
            qh4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(base + total_sb * 128u + gsb * 64u + qh_off));
            sc = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(
                base + total_sb * 192u + gsb * 16u + sub16));
            d_bits = dev_load_aligned_u16_nt<NonTemporal>(
                reinterpret_cast<const uint16_t*>(base + total_sb * 208u) + gsb);
        } else {
            const uint8_t* bp = base + (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb)) * 210u;
            ql4    = dev_load_u4_nt<NonTemporal>(bp + ql_off);
            qh4    = dev_load_u4_nt<NonTemporal>(bp + 128u + qh_off);
            sc     = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(bp + 192u + sub16));
            d_bits = dev_load_u16_nt<NonTemporal>(bp + 208u);
        }
        w4_out = make_uint4(
            dev_unpack_q6k_4x_s8(ql4.x, qh4.x, ql_hi, qh_shift),
            dev_unpack_q6k_4x_s8(ql4.y, qh4.y, ql_hi, qh_shift),
            dev_unpack_q6k_4x_s8(ql4.z, qh4.z, ql_hi, qh_shift),
            dev_unpack_q6k_4x_s8(ql4.w, qh4.w, ql_hi, qh_shift));
        wd_out = dev_fp16_bits_to_f32(d_bits) * static_cast<float>(sc);
        return;
    }

    const int g     = blk_in_sb >> 1;
    const int is_hi = blk_in_sb & 1;
    if (kind == kHcQ5_K_Packed) {
        const uint8_t* bp = base + (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb)) * 176u;
        const float d    = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 0u));
        const float dmin = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 2u));
        uint8_t sc = 0u, m = 0u;
        dev_get_scale_min_k4<NonTemporal>(blk_in_sb, bp + 4u, sc, m);
        const uint4 qh4 = dev_load_u4_nt<NonTemporal>(bp + 16u + sub2 * 16u);
        const uint4 qs4 = dev_load_u4_nt<NonTemporal>(bp + 48u + g * 32u + sub2 * 16u);
        w4_out = make_uint4(
            dev_unpack_q5k_4x_u8(qs4.x, qh4.x, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.y, qh4.y, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.z, qh4.z, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.w, qh4.w, is_hi, blk_in_sb));
        wd_out = d * static_cast<float>(sc);
        wm_out = (sub2 == 0) ? (dmin * static_cast<float>(m)) : 0.0f;
        return;
    }

    // kHcQ4_K_Packed
    {
        const uint8_t* bp = base + (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb)) * 144u;
        const float d    = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 0u));
        const float dmin = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 2u));
        uint8_t sc = 0u, m = 0u;
        dev_get_scale_min_k4<NonTemporal>(blk_in_sb, bp + 4u, sc, m);
        const uint4 qs4 = dev_load_u4_nt<NonTemporal>(bp + 16u + g * 32u + sub2 * 16u);
        w4_out = make_uint4(
            dev_unpack_q4k_4x_u8(qs4.x, is_hi),
            dev_unpack_q4k_4x_u8(qs4.y, is_hi),
            dev_unpack_q4k_4x_u8(qs4.z, is_hi),
            dev_unpack_q4k_4x_u8(qs4.w, is_hi));
        wd_out = d * static_cast<float>(sc);
        wm_out = (sub2 == 0) ? (dmin * static_cast<float>(m)) : 0.0f;
    }
}

__device__ __forceinline__ float dev_dot_q16_u4(uint4 wv, uint4 xv, float wd, float wm, float xd, float xs, bool has_min) {
    int32_t id = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
    id = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), id);
    id = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), id);
    id = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), id);
    float term = __fmul_rn(wd * xd, static_cast<float>(id));
    if (has_min) {
        term -= wm * xs;
    }
    return term;
}

// D5 f16_fdot2 unified 16-element half-block loader + magic-bias unpacker for
// {Q8_0 (packed/SoA), Q6_K (packed/SoA), Q5_K, Q4_K}.
// Unpacks weights directly into 8x f16x2 ONCE outside any multi-token loop.
// Unlike q8_1 (where BlockQ8_1::s spans 32 elems), BOTH sub2==0 and sub2==1 get full
// wm_out = dmin * m because sum16_f16 sums this lane's own 16 elements!
template <bool NonTemporal>
__device__ __forceinline__ void dev_load_hc_f16x2(int kind,
                                                  const uint8_t* __restrict__ base,
                                                  int total_rows,
                                                  int cols,
                                                  int row,
                                                  int blk,
                                                  int sub2,
                                                  g4::quant::fdot2::f16x2 (&wf)[8],
                                                  float& wd_out,
                                                  float& wm_out) {
    using namespace g4::quant::fdot2;
    wm_out = 0.0f;
    if (kind == kHcQ8_0_SoaRL) {
        const size_t row_bytes = static_cast<size_t>(cols >> 5) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* rp = base + static_cast<size_t>(row) * row_bytes;
        const uint4 w4 = dev_load_aligned_u4_nt<NonTemporal>(
            reinterpret_cast<const uint4*>(rp) + static_cast<size_t>(blk) * 2u + static_cast<size_t>(sub2));
        wd_out = dev_fp16_bits_to_f32(dev_load_aligned_u16_nt<NonTemporal>(
            reinterpret_cast<const uint16_t*>(rp + cols) + blk));
        unpack_i8x16_f16x2(w4, wf);
        return;
    }
    if (kind == kHcQ8_0_Packed) {
        const size_t row_bytes = static_cast<size_t>(cols >> 5) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* wb = base + static_cast<size_t>(row) * row_bytes +
                            static_cast<size_t>(blk) * sizeof(g4::quant::BlockQ8_0);
        wd_out = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(wb));
        const uint4 w4 = dev_load_u4_nt<NonTemporal>(wb + 2 + sub2 * 16);
        unpack_i8x16_f16x2(w4, wf);
        return;
    }

    const int num_sb    = cols >> 8;
    const int sb        = blk >> 3;
    const int blk_in_sb = blk & 7;

    if (kind == kHcQ6_K_Packed || kind == kHcQ6_K_SoaRL || kind == kHcQ6_K_SoaPlan) {
        const int sub16    = (blk_in_sb << 1) | sub2;
        const int n_half   = blk_in_sb >> 2;
        const int q_quad   = blk_in_sb & 3;
        const int ql_off   = n_half * 64 + (q_quad & 1) * 32 + sub2 * 16;
        const int qh_off   = n_half * 32 + sub2 * 16;
        const int ql_hi    = q_quad >> 1;
        const int qh_shift = q_quad * 2;

        uint4 ql4, qh4;
        int8_t sc;
        uint16_t d_bits;
        if (kind == kHcQ6_K_SoaRL) {
            const uint8_t* rp = base + static_cast<size_t>(row) * static_cast<size_t>(num_sb) * 210u;
            ql4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(sb) * 128u + ql_off));
            qh4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 64u + qh_off));
            sc = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(
                rp + static_cast<size_t>(num_sb) * 192u + static_cast<size_t>(sb) * 16u + sub16));
            d_bits = dev_load_aligned_u16_nt<NonTemporal>(
                reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u) + sb);
        } else if (kind == kHcQ6_K_SoaPlan) {
            const size_t total_sb = static_cast<size_t>(total_rows) * static_cast<size_t>(num_sb);
            const size_t gsb      = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
            ql4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(base + gsb * 128u + ql_off));
            qh4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(base + total_sb * 128u + gsb * 64u + qh_off));
            sc = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(
                base + total_sb * 192u + gsb * 16u + sub16));
            d_bits = dev_load_aligned_u16_nt<NonTemporal>(
                reinterpret_cast<const uint16_t*>(base + total_sb * 208u) + gsb);
        } else {
            const uint8_t* bp = base + (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb)) * 210u;
            ql4    = dev_load_u4_nt<NonTemporal>(bp + ql_off);
            qh4    = dev_load_u4_nt<NonTemporal>(bp + 128u + qh_off);
            sc     = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(bp + 192u + sub16));
            d_bits = dev_load_u16_nt<NonTemporal>(bp + 208u);
        }
        const uint32_t ql_arr[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
        const uint32_t qh_arr[4] = {qh4.x, qh4.y, qh4.z, qh4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = ql_hi ? ((ql_arr[i] >> 4) & 0x0F0F0F0Fu) : (ql_arr[i] & 0x0F0F0F0Fu);
            const uint32_t hi = ((qh_arr[i] >> qh_shift) & 0x03030303u) << 4;
            unpack_u8x4_f16x2(lo | hi, static_cast<_Float16>(-1056.0f), wf[2 * i], wf[2 * i + 1]);
        }
        wd_out = dev_fp16_bits_to_f32(d_bits) * static_cast<float>(sc);
        return;
    }

    const int g     = blk_in_sb >> 1;
    const int is_hi = blk_in_sb & 1;
    if (kind == kHcQ5_K_Packed) {
        const uint8_t* bp = base + (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb)) * 176u;
        const float d    = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 0u));
        const float dmin = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 2u));
        uint8_t sc = 0u, m = 0u;
        dev_get_scale_min_k4<NonTemporal>(blk_in_sb, bp + 4u, sc, m);
        const uint4 qh4 = dev_load_u4_nt<NonTemporal>(bp + 16u + sub2 * 16u);
        const uint4 qs4 = dev_load_u4_nt<NonTemporal>(bp + 48u + g * 32u + sub2 * 16u);
        const uint4 w4 = make_uint4(
            dev_unpack_q5k_4x_u8(qs4.x, qh4.x, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.y, qh4.y, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.z, qh4.z, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.w, qh4.w, is_hi, blk_in_sb));
        unpack_u8x16_f16x2(w4, static_cast<_Float16>(-1024.0f), wf);
        wd_out = d * static_cast<float>(sc);
        wm_out = dmin * static_cast<float>(m);
        return;
    }

    // kHcQ4_K_Packed
    {
        const uint8_t* bp = base + (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb)) * 144u;
        const float d    = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 0u));
        const float dmin = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 2u));
        uint8_t sc = 0u, m = 0u;
        dev_get_scale_min_k4<NonTemporal>(blk_in_sb, bp + 4u, sc, m);
        const uint4 qs4 = dev_load_u4_nt<NonTemporal>(bp + 16u + g * 32u + sub2 * 16u);
        const uint4 w4 = make_uint4(
            dev_unpack_q4k_4x_u8(qs4.x, is_hi),
            dev_unpack_q4k_4x_u8(qs4.y, is_hi),
            dev_unpack_q4k_4x_u8(qs4.z, is_hi),
            dev_unpack_q4k_4x_u8(qs4.w, is_hi));
        unpack_u8x16_f16x2(w4, static_cast<_Float16>(-1024.0f), wf);
        wd_out = d * static_cast<float>(sc);
        wm_out = dmin * static_cast<float>(m);
    }
}

__device__ __forceinline__ float dev_dot_hc_f16x2(const g4::quant::fdot2::f16x2 (&wf)[8],
                                                  uint4 x0,
                                                  uint4 x1,
                                                  float wd,
                                                  float wm,
                                                  bool has_min) {
    const float acc = g4::quant::fdot2::dot16_f16x2(wf, x0, x1, 0.0f);
    float term = __fmul_rn(wd, acc);
    if (has_min) {
        term = __builtin_fmaf(-wm, g4::quant::fdot2::sum16_f16(x0, x1), term);
    }
    return term;
}

// Zero-conflict RDNA3 VOPD dual-issue 2-row x 2-token f16_fdot2 helper.
// Preserves exact ascending k=0..7 fdot2 order per (row, token) -> 0.0e+00 vs B=1!
__device__ __forceinline__ void dev_dot16_2x2_f16x2(const g4::quant::fdot2::f16x2 (&wf0)[8],
                                                    const g4::quant::fdot2::f16x2 (&wf1)[8],
                                                    uint4 x0a, uint4 x1a,
                                                    uint4 x0b, uint4 x1b,
                                                    float& o00, float& o01,
                                                    float& o10, float& o11) {
    using namespace g4::quant::fdot2;
    float t00 = 0.0f, t01 = 0.0f, t10 = 0.0f, t11 = 0.0f;
    t00 = dev_fdot2(wf0[0], u32_to_f16x2(x0a.x), t00); t11 = dev_fdot2(wf1[0], u32_to_f16x2(x0b.x), t11);
    t10 = dev_fdot2(wf1[0], u32_to_f16x2(x0a.x), t10); t01 = dev_fdot2(wf0[0], u32_to_f16x2(x0b.x), t01);
    t00 = dev_fdot2(wf0[1], u32_to_f16x2(x0a.y), t00); t11 = dev_fdot2(wf1[1], u32_to_f16x2(x0b.y), t11);
    t10 = dev_fdot2(wf1[1], u32_to_f16x2(x0a.y), t10); t01 = dev_fdot2(wf0[1], u32_to_f16x2(x0b.y), t01);
    t00 = dev_fdot2(wf0[2], u32_to_f16x2(x0a.z), t00); t11 = dev_fdot2(wf1[2], u32_to_f16x2(x0b.z), t11);
    t10 = dev_fdot2(wf1[2], u32_to_f16x2(x0a.z), t10); t01 = dev_fdot2(wf0[2], u32_to_f16x2(x0b.z), t01);
    t00 = dev_fdot2(wf0[3], u32_to_f16x2(x0a.w), t00); t11 = dev_fdot2(wf1[3], u32_to_f16x2(x0b.w), t11);
    t10 = dev_fdot2(wf1[3], u32_to_f16x2(x0a.w), t10); t01 = dev_fdot2(wf0[3], u32_to_f16x2(x0b.w), t01);
    t00 = dev_fdot2(wf0[4], u32_to_f16x2(x1a.x), t00); t11 = dev_fdot2(wf1[4], u32_to_f16x2(x1b.x), t11);
    t10 = dev_fdot2(wf1[4], u32_to_f16x2(x1a.x), t10); t01 = dev_fdot2(wf0[4], u32_to_f16x2(x1b.x), t01);
    t00 = dev_fdot2(wf0[5], u32_to_f16x2(x1a.y), t00); t11 = dev_fdot2(wf1[5], u32_to_f16x2(x1b.y), t11);
    t10 = dev_fdot2(wf1[5], u32_to_f16x2(x1a.y), t10); t01 = dev_fdot2(wf0[5], u32_to_f16x2(x1b.y), t01);
    t00 = dev_fdot2(wf0[6], u32_to_f16x2(x1a.z), t00); t11 = dev_fdot2(wf1[6], u32_to_f16x2(x1b.z), t11);
    t10 = dev_fdot2(wf1[6], u32_to_f16x2(x1a.z), t10); t01 = dev_fdot2(wf0[6], u32_to_f16x2(x1b.z), t01);
    t00 = dev_fdot2(wf0[7], u32_to_f16x2(x1a.w), t00); t11 = dev_fdot2(wf1[7], u32_to_f16x2(x1b.w), t11);
    t10 = dev_fdot2(wf1[7], u32_to_f16x2(x1a.w), t10); t01 = dev_fdot2(wf0[7], u32_to_f16x2(x1b.w), t01);
    o00 = t00; o01 = t01; o10 = t10; o11 = t11;
}

struct RawQ6K256 {
    uint4 ql4;
    uint4 qh4;
    float wd;
};

template <bool NonTemporal>
__device__ __forceinline__ RawQ6K256 dev_load_q6k_256_packed_raw(const uint8_t* __restrict__ base,
                                                                 int row,
                                                                 int ub,
                                                                 int sub2) {
    const int sub16  = (ub << 1) | sub2;
    const int n_half = ub >> 2;
    const int q_quad = ub & 3;
    const int ql_off = n_half * 64 + (q_quad & 1) * 32 + sub2 * 16;
    const int qh_off = n_half * 32 + sub2 * 16;
    const uint8_t* bp = base + static_cast<size_t>(row) * 210u;
    RawQ6K256 r;
    r.ql4 = dev_load_u4_nt<NonTemporal>(bp + ql_off);
    r.qh4 = dev_load_u4_nt<NonTemporal>(bp + 128u + qh_off);
    const int8_t sc = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(bp + 192u + sub16));
    const uint16_t d_bits = dev_load_u16_nt<NonTemporal>(bp + 208u);
    r.wd = dev_fp16_bits_to_f32(d_bits) * static_cast<float>(sc);
    return r;
}

__device__ __forceinline__ void dev_unpack_q6k_256_raw(const RawQ6K256& r,
                                                       int ub,
                                                       g4::quant::fdot2::f16x2 (&wf)[8]) {
    using namespace g4::quant::fdot2;
    const int q_quad   = ub & 3;
    const int ql_hi    = q_quad >> 1;
    const int qh_shift = q_quad * 2;
    const uint32_t ql_arr[4] = {r.ql4.x, r.ql4.y, r.ql4.z, r.ql4.w};
    const uint32_t qh_arr[4] = {r.qh4.x, r.qh4.y, r.qh4.z, r.qh4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = ql_hi ? ((ql_arr[i] >> 4) & 0x0F0F0F0Fu) : (ql_arr[i] & 0x0F0F0F0Fu);
        const uint32_t hi = ((qh_arr[i] >> qh_shift) & 0x03030303u) << 4;
        unpack_u8x4_f16x2(lo | hi, static_cast<_Float16>(-1056.0f), wf[2 * i], wf[2 * i + 1]);
    }
}

// Loads BlockQ8_0 FP16 scale d for a 2-lane-per-block pair (branchless NT avoids s_and_saveexec + vmcnt stalls).
template <bool NonTemporal>
__device__ __forceinline__ float dev_load_q8_0_d_pair(const void* p, int sub2, int lane) {
    (void)sub2; (void)lane;
    return dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(p));
}

__device__ __forceinline__ uint16_t dev_f32_to_fp16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_sigmoid_fast(float x) {
    return __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

template <int Width>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
#pragma clang fp contract(off)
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

// Fast 8-lane subwarp quantizer for a 32-element block (4 floats/lane as float4).
__device__ __forceinline__ void quant_sub8_f4_to_q8_1(
    float4 v, int sub8, g4::quant::BlockQ8_1* dst) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int32_t q0 = __float2int_rn(v.x * id);
    const int32_t q1 = __float2int_rn(v.y * id);
    const int32_t q2 = __float2int_rn(v.z * id);
    const int32_t q3 = __float2int_rn(v.w * id);

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    __builtin_memcpy(dst->qs + sub8 * 4, &packed, sizeof(uint32_t));

    int32_t sum_q = q0 + q1 + q2 + q3;
    sum_q += __shfl_xor(sum_q, 4, 32);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    if (sub8 == 0) {
        dst->d = dev_f32_to_fp16_bits(d);
        dst->s = dev_f32_to_fp16_bits(d * static_cast<float>(sum_q));
    }
}

__device__ __forceinline__ void quant_sub8_f4_to_lds_q8_1(
    float4 v, int sub8, g4::quant::LdsQ8_1* dst) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int32_t q0 = __float2int_rn(v.x * id);
    const int32_t q1 = __float2int_rn(v.y * id);
    const int32_t q2 = __float2int_rn(v.z * id);
    const int32_t q3 = __float2int_rn(v.w * id);

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    reinterpret_cast<uint32_t*>(dst->qs)[sub8] = packed;

    int32_t sum_q = q0 + q1 + q2 + q3;
    sum_q += __shfl_xor(sum_q, 4, 32);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    if (sub8 == 0) {
        dst->d = d;
        dst->s = d * static_cast<float>(sum_q);
    }
}

// ============================================================================
// 1. Hyper-Connections Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void hc_init_from_embed_kernel(const float* __restrict__ embed,
                               float* __restrict__ res_hc,
                               int tokens,
                               int hc,
                               int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total_vec = tokens * d_model;
    if (tid >= total_vec) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;
    const float val = embed[tid];
    float* base = res_hc + static_cast<size_t>(t) * hc * d_model + d;
    for (int c = 0; c < hc; ++c) {
        base[static_cast<size_t>(c) * d_model] = val;
    }
}

// Fast vectorized grouped RMSNorm for d_model == 2048 (two float4s/thread, 100% coalesced 128-bit R/W),
// optionally emitting pre-quantized BlockQ8_1 via 8-lane subwarp quantizer in the same launch.
// Grid: (hc, tokens), Block: 256 (8 waves of 32).
__global__ __launch_bounds__(256)
void hc_grouped_rmsnorm_2048_kernel(const float* __restrict__ res_hc,
                                    const float* __restrict__ w_norm,
                                    float* __restrict__ xn_out,
                                    g4::quant::BlockQ8_1* __restrict__ xn_q8_out,
                                    int hc,
                                    float eps) {
    const int c   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk_in_wave = lane >> 3; // 0..3
    const int sub8 = lane & 7;         // 0..7

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * 2048u;
    const float* x_ptr = res_hc + stream_off;
    const float* w_ptr = w_norm + static_cast<size_t>(c) * 2048u;
    float* y_ptr = xn_out + stream_off;

    const int b0 = wave * 8 + blk_in_wave;
    const int b1 = wave * 8 + 4 + blk_in_wave;
    const int o0 = b0 * 32 + sub8 * 4;
    const int o1 = b1 * 32 + sub8 * 4;

    const float4 x0 = dev_load_f4(x_ptr + o0);
    const float4 x1 = dev_load_f4(x_ptr + o1);

    const float sq0 = subwarp_reduce_sum<32>(x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w);
    const float sq1 = subwarp_reduce_sum<32>(x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    const float sq  = sq0 + sq1;

    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = __shfl(subwarp_reduce_sum<8>(total_sq), 0, 32);
    const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);

    const float4 w0 = dev_load_f4(w_ptr + o0);
    const float4 w1 = dev_load_f4(w_ptr + o1);
    const float4 v0 = make_float4(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y,
                                  x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w);
    const float4 v1 = make_float4(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y,
                                  x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w);

    dev_store_f4(y_ptr + o0, v0);
    dev_store_f4(y_ptr + o1, v1);

    if (xn_q8_out != nullptr) {
        g4::quant::BlockQ8_1* q_ptr = xn_q8_out + (static_cast<size_t>(t) * hc + c) * 64u;
        quant_sub8_f4_to_q8_1(v0, sub8, q_ptr + b0);
        quant_sub8_f4_to_q8_1(v1, sub8, q_ptr + b1);
    }
}

// Fused HC combine + next block's grouped RMSNorm (+ optional Q8_1) for d_model == 2048.
// Optional HasSecond sums block_out + block_out2 (e.g., parallel MoE-8 + SharedExp join) with 0 extra launch.
// Optional DeferredRms stores FP32 y_q8_d in BlockQ8_1::{d,s} and inv_rms in inv_rms_out[t*4+c], matching
// B=1 hc_combine_yq8_epilogue_wave + hc_mix_from_res_rmssq_64x512_q8_0_kernel bit-for-bit!
// Grid: (hc, tokens), Block: 256 (8 waves of 32).
template <bool HasSecond, bool DeferredRms = false>
__global__ __launch_bounds__(256)
void hc_combine_and_norm_2048_kernel(float* __restrict__ res_hc,
                                     const float* __restrict__ block_out,
                                     const float* __restrict__ block_out2,
                                     const float* __restrict__ inject,
                                     const float* __restrict__ next_w_norm,
                                     float* __restrict__ next_xn_out,
                                     g4::quant::BlockQ8_1* __restrict__ next_xn_q8_out,
                                     float* __restrict__ inv_rms_out,
                                     int hc,
                                     float eps) {
    const int c   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk_in_wave = lane >> 3;
    const int sub8 = lane & 7;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * 2048u;
    float* r_ptr = res_hc + stream_off;
    const float* bo_ptr = block_out + static_cast<size_t>(t) * 2048u;
    const float* bo2_ptr = HasSecond ? (block_out2 + static_cast<size_t>(t) * 2048u) : nullptr;
    const float* w_ptr  = next_w_norm + static_cast<size_t>(c) * 2048u;
    float* y_ptr = next_xn_out + stream_off;

    const float w_inj = 2.0f * dev_sigmoid(inject[static_cast<size_t>(t) * hc + c]);

    const int b0 = wave * 8 + blk_in_wave;
    const int b1 = wave * 8 + 4 + blk_in_wave;
    const int o0 = b0 * 32 + sub8 * 4;
    const int o1 = b1 * 32 + sub8 * 4;

    float4 x0 = dev_load_f4(r_ptr + o0);
    float4 x1 = dev_load_f4(r_ptr + o1);
    float4 bo0 = dev_load_f4(bo_ptr + o0);
    float4 bo1 = dev_load_f4(bo_ptr + o1);
    if constexpr (HasSecond) {
        const float4 b20 = dev_load_f4(bo2_ptr + o0);
        const float4 b21 = dev_load_f4(bo2_ptr + o1);
        bo0.x += b20.x; bo0.y += b20.y; bo0.z += b20.z; bo0.w += b20.w;
        bo1.x += b21.x; bo1.y += b21.y; bo1.z += b21.z; bo1.w += b21.w;
    }

    x0.x = __builtin_fmaf(bo0.x, w_inj, x0.x);
    x0.y = __builtin_fmaf(bo0.y, w_inj, x0.y);
    x0.z = __builtin_fmaf(bo0.z, w_inj, x0.z);
    x0.w = __builtin_fmaf(bo0.w, w_inj, x0.w);
    x1.x = __builtin_fmaf(bo1.x, w_inj, x1.x);
    x1.y = __builtin_fmaf(bo1.y, w_inj, x1.y);
    x1.z = __builtin_fmaf(bo1.z, w_inj, x1.z);
    x1.w = __builtin_fmaf(bo1.w, w_inj, x1.w);

    dev_store_f4(r_ptr + o0, x0);
    dev_store_f4(r_ptr + o1, x1);

    float inv_rms = 0.0f;
    if constexpr (DeferredRms) {
        // Exact bit-for-bit match to B=1 hc_combine_yq8_epilogue_wave partial_sq[64] -> s_sq[0..1] tree!
        __shared__ float s_psq[64];
        __shared__ float s_sq2[2];
        const float psq0 = subwarp_reduce_sum<8>((x0.x * x0.x + x0.z * x0.z) + (x0.y * x0.y + x0.w * x0.w));
        const float psq1 = subwarp_reduce_sum<8>((x1.x * x1.x + x1.z * x1.z) + (x1.y * x1.y + x1.w * x1.w));
        if (sub8 == 0) {
            s_psq[b0] = psq0;
            s_psq[b1] = psq1;
        }
        __syncthreads();
        if (wave < 2) {
            const float wsq = subwarp_reduce_sum<32>(s_psq[tid]);
            if (lane == 0) s_sq2[wave] = wsq;
        }
        __syncthreads();
        inv_rms = rsqrtf((s_sq2[0] + s_sq2[1]) * (1.0f / 2048.0f) + eps);
        if (tid == 0 && inv_rms_out != nullptr) {
            inv_rms_out[static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)] = inv_rms;
        }
    } else {
        const float sq0 = subwarp_reduce_sum<32>(x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w);
        const float sq1 = subwarp_reduce_sum<32>(x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
        const float sq  = sq0 + sq1;

        __shared__ float s_wave_sq[8];
        if (lane == 0) s_wave_sq[wave] = sq;
        __syncthreads();

        float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
        total_sq = __shfl(subwarp_reduce_sum<8>(total_sq), 0, 32);
        inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);
    }

    const float4 w0 = dev_load_f4(w_ptr + o0);
    const float4 w1 = dev_load_f4(w_ptr + o1);
    const float4 v0 = make_float4((x0.x * inv_rms) * w0.x, (x0.y * inv_rms) * w0.y,
                                  (x0.z * inv_rms) * w0.z, (x0.w * inv_rms) * w0.w);
    const float4 v1 = make_float4((x1.x * inv_rms) * w1.x, (x1.y * inv_rms) * w1.y,
                                  (x1.z * inv_rms) * w1.z, (x1.w * inv_rms) * w1.w);

    dev_store_f4(y_ptr + o0, v0);
    dev_store_f4(y_ptr + o1, v1);

    if (next_xn_q8_out != nullptr) {
        g4::quant::BlockQ8_1* q_ptr = next_xn_q8_out + (static_cast<size_t>(t) * hc + c) * 64u;
        if constexpr (DeferredRms) {
            auto quant_deferred_f4 = [&](float4 xv, float4 wv, g4::quant::BlockQ8_1* dst) {
                const float y0 = xv.x * wv.x;
                const float y1 = xv.y * wv.y;
                const float y2 = xv.z * wv.z;
                const float y3 = xv.w * wv.w;
                float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y2)), fmaxf(fabsf(y1), fabsf(y3)));
                amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                const float dy = amax * (1.0f / 127.0f);
                const float inv_dy = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q0 = max(-127, min(127, __float2int_rn(y0 * inv_dy)));
                const int q1 = max(-127, min(127, __float2int_rn(y1 * inv_dy)));
                const int q2 = max(-127, min(127, __float2int_rn(y2 * inv_dy)));
                const int q3 = max(-127, min(127, __float2int_rn(y3 * inv_dy)));
                const uint32_t packed =
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
                __builtin_memcpy(dst->qs + sub8 * 4, &packed, sizeof(uint32_t));
                if (sub8 == 0) {
                    // Store exact FP32 dy in the 4-byte {d, s} header of BlockQ8_1!
                    __builtin_memcpy(&dst->d, &dy, sizeof(float));
                }
            };
            quant_deferred_f4(x0, w0, q_ptr + b0);
            quant_deferred_f4(x1, w1, q_ptr + b1);
        } else {
            quant_sub8_f4_to_q8_1(v0, sub8, q_ptr + b0);
            quant_sub8_f4_to_q8_1(v1, sub8, q_ptr + b1);
        }
    }
}

// Phase 4C 1-Launch Fused B=1 Decode HC (64 CTAs x 512T = 1,024 waves, 37 VGPRs, 0 spills):
//   Phase 0 (CTAs 0..3): [optional Combine (+ optional block_out2)] + Grouped RMSNorm -> xn + xn_q8
//   Phase 1 (64 CTAs):   4x-MLP Q8_0 hc_down (4 rows/CTA = 256 lo_silu + optional 4 inject rows on CTAs 0..3)
//   Phase 2 (64 CTAs):   4x-MLP Q8_0 hc_up (1 BlockQ8_1 = 32 d-cols/CTA) + sigmoid mix + LDS bit-exact mixed_q8
// Eliminates 2 full kernel launch boundaries per HC block (162 launches/token across 81 HC blocks).
// Barrier protocol (grid_bar[0..2], zero-initialized once, self-resetting for hipGraph replay):
//   grid_bar[0]: Phase-0 producer arrival count (0..4); stays at 4 until all 64 CTAs reach Phase-1 end.
//   grid_bar[1]: Phase-1 arrival count (0..64).
//   grid_bar[2]: kernel generation counter, incremented ONLY when all 64 CTAs reach Phase-1 end,
//                so every CTA reads the exact same kgen at entry regardless of launch stagger.
// MUST only be launched when all 64 CTAs are guaranteed co-resident on an otherwise idle GPU.
template <bool HasCombine, bool HasBlockOut2, bool HasInject, bool NonTemporal = false, bool SoaWeights = false>
__global__ __launch_bounds__(512)
void hc_combine_norm_mix_64x512_q8_0_kernel(float* __restrict__ res_hc,
                                            const float* __restrict__ block_out,
                                            const float* __restrict__ block_out2,
                                            const float* __restrict__ inject_in,
                                            const float* __restrict__ w_norm,
                                            const uint8_t* __restrict__ w_down_q8_0,
                                            const uint8_t* __restrict__ w_up_q8_0,
                                            float* __restrict__ xn,
                                            g4::quant::BlockQ8_1* __restrict__ xn_q8,
                                            float* __restrict__ lo_silu,
                                            float* __restrict__ inject_out,
                                            float* __restrict__ mixed_out,
                                            g4::quant::BlockQ8_1* __restrict__ mixed_q8_out,
                                            uint32_t* __restrict__ grid_bar,
                                            float eps) {
    const int bid  = static_cast<int>(blockIdx.x); // 0..63
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE);
    }

    // Phase 0: CTAs 16..19 (single-loaded WGPs on 48-WGP gfx1100!) perform optional dual-residual combine +
    // grouped RMSNorm + xn_q8 (1 float4/thread!).
    const int c_p0 = bid - 16;
    if (c_p0 >= 0 && c_p0 < 4) {
        const int c = c_p0;
        const int blk_in_wave = lane >> 3; // 0..3
        const int sub8 = lane & 7;         // 0..7
        const int b = wave * 4 + blk_in_wave; // 0..63
        const int o = b * 32 + sub8 * 4;

        float* r_ptr = res_hc + static_cast<size_t>(c) * 2048u;
        const float* w_ptr = w_norm + static_cast<size_t>(c) * 2048u;
        float* y_ptr = xn + static_cast<size_t>(c) * 2048u;

        float4 x = dev_load_f4(r_ptr + o);
        if constexpr (HasCombine) {
            const float w_inj = 2.0f * dev_sigmoid(inject_in[c]);
            float4 bo = dev_load_f4(block_out + o);
            if constexpr (HasBlockOut2) {
                const float4 b2 = dev_load_f4(block_out2 + o);
                bo.x += b2.x; bo.y += b2.y; bo.z += b2.z; bo.w += b2.w;
            }
            x.x = __builtin_fmaf(bo.x, w_inj, x.x);
            x.y = __builtin_fmaf(bo.y, w_inj, x.y);
            x.z = __builtin_fmaf(bo.z, w_inj, x.z);
            x.w = __builtin_fmaf(bo.w, w_inj, x.w);
            dev_store_f4(r_ptr + o, x);
        }

        float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        sq = subwarp_reduce_sum<32>(sq);
        __shared__ float s_wsq[16];
        if (lane == 0) s_wsq[wave] = sq;
        __syncthreads();

        // Match B>1 hc_combine_and_norm_2048_kernel 8-wave reduction tree: pair (2*lane, 2*lane+1) then reduce 8.
        float tot = (lane < 8) ? (s_wsq[lane * 2] + s_wsq[lane * 2 + 1]) : 0.0f;
        tot = __shfl(subwarp_reduce_sum<8>(tot), 0, 32);
        const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);

        const float4 wv = dev_load_f4(w_ptr + o);
        const float4 vv = make_float4(x.x * inv_rms * wv.x, x.y * inv_rms * wv.y,
                                      x.z * inv_rms * wv.z, x.w * inv_rms * wv.w);
        dev_store_f4(y_ptr + o, vv);
        quant_sub8_f4_to_q8_1(vv, sub8, xn_q8 + static_cast<size_t>(c) * 64u + b);
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        if (c_p0 >= 0 && c_p0 < 4) {
            __threadfence();
            atomicAdd(&grid_bar[0], 1u);
        }
        while (__atomic_load_n(&grid_bar[0], __ATOMIC_ACQUIRE) < 4u) {
            __builtin_amdgcn_s_sleep(0);
        }
    }
    __syncthreads();
    // Invalidate L0 on every wave/CU in the WGP so xn_q8/xn reads see Phase-0 L2 writes.
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 1: Q8_0 hc_down (4 rows/CTA x 4x MLP = 256 lo_silu rows; CTAs 0..3 also compute 4 inject rows).
    const int sub2 = lane & 1;
    const int blk  = wave * 16 + (lane >> 1); // 0..255 (all 256 Q8_0 blocks across 16 waves!)
    const float xd = dev_fp16_bits_to_f32(xn_q8[blk].d);
    const uint4 x4 = dev_load_u4(xn_q8[blk].qs + sub2 * 16);

    constexpr size_t kDownRowBytes = 256u * sizeof(g4::quant::BlockQ8_0);
    const int r0 = bid * 4;
    const uint8_t* wr0 = w_down_q8_0 + static_cast<size_t>(r0) * kDownRowBytes;
    const uint8_t* wr1 = wr0 + kDownRowBytes;
    const uint8_t* wr2 = wr1 + kDownRowBytes;
    const uint8_t* wr3 = wr2 + kDownRowBytes;

    float wd0, wd1, wd2, wd3;
    uint4 w0, w1, w2, w3;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr0, 8192, blk, sub2, wd0, w0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr1, 8192, blk, sub2, wd1, w1);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr2, 8192, blk, sub2, wd2, w2);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr3, 8192, blk, sub2, wd3, w3);

    auto dot_down = [&](uint4 wv, float wd) -> float {
        int32_t id = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(x4.x), 0);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(x4.y), id);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(x4.z), id);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(x4.w), id);
        return subwarp_reduce_sum<32>(__fmul_rn(wd * xd, static_cast<float>(id)));
    };

    const float a0 = dot_down(w0, wd0);
    const float a1 = dot_down(w1, wd1);
    const float a2 = dot_down(w2, wd2);
    const float a3 = dot_down(w3, wd3);

    __shared__ float s_down[4][16];
    if (lane == 0) {
        s_down[0][wave] = a0;
        s_down[1][wave] = a1;
        s_down[2][wave] = a2;
        s_down[3][wave] = a3;
    }
    __syncthreads();
    if (wave < 4) {
        float s = (lane < 16) ? s_down[wave][lane] : 0.0f;
        s = subwarp_reduce_sum<16>(s);
        if (lane == 0) {
            lo_silu[r0 + wave] = dev_silu(0.25f * s);
            __threadfence();
        }
    }
    if constexpr (HasInject) {
        if (c_p0 >= 0 && c_p0 < 4) {
            const uint8_t* wri = w_down_q8_0 + static_cast<size_t>(256 + c_p0) * kDownRowBytes;
            float wdi;
            uint4 wi;
            dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wri, 8192, blk, sub2, wdi, wi);
            const float ai  = dot_down(wi, wdi);
            __syncthreads();
            if (lane == 0) s_down[0][wave] = ai;
            __syncthreads();
            if (wave == 0) {
                float s = (lane < 16) ? s_down[0][lane] : 0.0f;
                s = subwarp_reduce_sum<16>(s);
                if (lane == 0) {
                    inject_out[c_p0] = 0.25f * s;
                    __threadfence();
                }
            }
        }
    }
    // Hoist Phase-2 w_up_q8_0 streams 0 & 1 loads before grid_bar[1] to overlap HBM fetch with L2 barrier (bit-exact).
    const int row_in_wave = lane >> 4;
    const int ub          = (lane >> 1) & 7;
    const int d = bid * 32 + wave * 2 + row_in_wave;
    constexpr size_t kUpRowBytes = 8u * sizeof(g4::quant::BlockQ8_0); // 272 B
    constexpr size_t kUpStrBytes = 2048u * kUpRowBytes;
    const uint8_t* uwr = w_up_q8_0 + static_cast<size_t>(d) * kUpRowBytes;

    float uwd0, uwd1, uwd2, uwd3;
    uint4 uw0, uw1, uw2, uw3;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(uwr + 0u * kUpStrBytes, 256, ub, sub2, uwd0, uw0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(uwr + 1u * kUpStrBytes, 256, ub, sub2, uwd1, uw1);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[1], 1u) + 1u;
        if (arr == 64u) {
            __atomic_store_n(&grid_bar[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[2], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    // Invalidate L0 on every wave/CU in the WGP so lo_silu reads see Phase-1 L2 writes.
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 2: Q8_0 hc_up (1 BlockQ8_1 = 32 d-cols/CTA, 4x MLP across c=0..3) + LDS bit-exact mixed_q8.
    __shared__ g4::quant::LdsQ8_1 s_lo[8];
    if (tid < 64) {
        const int b    = tid >> 3;
        const int sub8 = tid & 7;
        const float4 lv = dev_load_f4(lo_silu + b * 32 + sub8 * 4);
        quant_sub8_f4_to_lds_q8_1(lv, sub8, &s_lo[b]);
    }
    __syncthreads();

    const float uxd       = s_lo[ub].d;
    const uint4 ux4       = dev_load_u4(s_lo[ub].qs + sub2 * 16);

    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(uwr + 2u * kUpStrBytes, 256, ub, sub2, uwd2, uw2);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(uwr + 3u * kUpStrBytes, 256, ub, sub2, uwd3, uw3);

    auto dot_up = [&](uint4 wv, float wd) -> float {
        int32_t id = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(ux4.x), 0);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(ux4.y), id);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(ux4.z), id);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(ux4.w), id);
        return subwarp_reduce_sum<16>(__fmul_rn(wd * uxd, static_cast<float>(id)));
    };

    const float g0 = dot_up(uw0, uwd0);
    const float g1 = dot_up(uw1, uwd1);
    const float g2 = dot_up(uw2, uwd2);
    const float g3 = dot_up(uw3, uwd3);

    __shared__ float s_mixed[32];
    if ((lane & 15) == 0) {
        const float acc = __builtin_fmaf(xn[0u * 2048u + d], dev_sigmoid(g0),
                          __builtin_fmaf(xn[1u * 2048u + d], dev_sigmoid(g1),
                          __builtin_fmaf(xn[2u * 2048u + d], dev_sigmoid(g2),
                                         xn[3u * 2048u + d] * dev_sigmoid(g3))));
        const float out_val = 0.25f * acc;
        mixed_out[d] = out_val;
        if (mixed_q8_out != nullptr) {
            s_mixed[wave * 2 + row_in_wave] = out_val;
        }
    }
    if (mixed_q8_out != nullptr) {
        __syncthreads();
        if (tid < 8) {
            const float4 mv = dev_load_f4(s_mixed + tid * 4);
            quant_sub8_f4_to_q8_1(mv, tid, mixed_q8_out + bid);
        }
    }
}

// Phase 5D Phase-0-Free, Single-Barrier B=1 Decode HC (64 CTAs x 512T = 1,024 waves, ~36 VGPRs, ~752 B LDS, 0 spills):
//   NO Phase 0, NO L2 Barrier #1, NO Phase-1 res_hc/w_norm reads, NO extra __syncthreads()!
//   1. Waves 0..1 (tid < 64) reduce partial_rms_sq_in[64, 4] (1 KiB) into s_sq[2][4] WITHOUT waiting;
//      all 16 waves IMMEDIATELY start Phase 1 Q8_0 hc_down reading pre-quantized y_q8_qs/y_q8_d (9 KiB L2-hot),
//      100% latency-hiding the rms_sq reduction behind w_down HBM loads!
//   2. Because each wave maps strictly to one HC stream (c = wave >> 2), inv_rms[c] factors out cleanly
//      right after the existing s_down __syncthreads()!
//   3. Single L2 barrier synchronizes lo_silu[0..255], then Phase 2 runs 4x-MLP Q8_0 hc_up + on-the-fly
//      xn = (res_hc * inv_rms) * w_norm sigmoid mix + LDS bit-exact mixed_q8!
template <bool HasInject, bool NonTemporal = false, bool SoaWeights = false>
__global__ __launch_bounds__(512)
void hc_mix_from_res_rmssq_64x512_q8_0_kernel(const float* __restrict__ res_hc,
                                              const float* __restrict__ partial_rms_sq_in,
                                              const int8_t* __restrict__ y_q8_qs_in,
                                              const float* __restrict__ y_q8_d_in,
                                              const float* __restrict__ w_norm,
                                              const uint8_t* __restrict__ w_down_q8_0,
                                              const uint8_t* __restrict__ w_up_q8_0,
                                              float* __restrict__ lo_silu,
                                              float* __restrict__ inject_out,
                                              float* __restrict__ mixed_out,
                                              g4::quant::BlockQ8_1* __restrict__ mixed_q8_out,
                                              uint32_t* __restrict__ grid_bar,
                                              float eps) {
    const int bid  = static_cast<int>(blockIdx.x); // 0..63
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE);
    }

    // Step 1 (latency-hidden): only waves 0..1 reduce partial_rms_sq_in[64, 4] (1 KiB total, 0 atomics, 0 extra sync!).
    __shared__ float s_sq[2][4];
    __shared__ float s_inv_rms[4];
    if (wave < 2) {
        const float4 psq = dev_load_f4(partial_rms_sq_in + static_cast<size_t>(tid) * 4u);
        const float wsq0 = subwarp_reduce_sum<32>(psq.x);
        const float wsq1 = subwarp_reduce_sum<32>(psq.y);
        const float wsq2 = subwarp_reduce_sum<32>(psq.z);
        const float wsq3 = subwarp_reduce_sum<32>(psq.w);
        if (lane == 0) {
            s_sq[wave][0] = wsq0;
            s_sq[wave][1] = wsq1;
            s_sq[wave][2] = wsq2;
            s_sq[wave][3] = wsq3;
        }
    }

    // Phase 1 IMMEDIATELY: Q8_0 hc_down (4 rows/CTA x 4x MLP = 256 lo_silu rows; CTAs 16..19 also compute 4 inject rows).
    const int sub2 = lane & 1;
    const int blk  = wave * 16 + (lane >> 1); // 0..255 (wave >> 2 == HC stream c in 0..3!)
    const float xd = y_q8_d_in[blk];
    const uint4 x4 = dev_load_u4(reinterpret_cast<const uint8_t*>(y_q8_qs_in) +
                                 static_cast<size_t>(blk) * 32u + static_cast<size_t>(sub2) * 16u);

    constexpr size_t kDownRowBytes = 256u * sizeof(g4::quant::BlockQ8_0);
    const int r0 = bid * 4;
    const uint8_t* wr0 = w_down_q8_0 + static_cast<size_t>(r0) * kDownRowBytes;
    const uint8_t* wr1 = wr0 + kDownRowBytes;
    const uint8_t* wr2 = wr1 + kDownRowBytes;
    const uint8_t* wr3 = wr2 + kDownRowBytes;

    float wd0, wd1, wd2, wd3;
    uint4 w0, w1, w2, w3;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr0, 8192, blk, sub2, wd0, w0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr1, 8192, blk, sub2, wd1, w1);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr2, 8192, blk, sub2, wd2, w2);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr3, 8192, blk, sub2, wd3, w3);

    auto dot_down = [&](uint4 wv, float wd) -> float {
        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(x4.w), idot);
        return subwarp_reduce_sum<32>(__fmul_rn(wd * xd, static_cast<float>(idot)));
    };

    const float a0 = dot_down(w0, wd0);
    const float a1 = dot_down(w1, wd1);
    const float a2 = dot_down(w2, wd2);
    const float a3 = dot_down(w3, wd3);

    __shared__ float s_down[4][16];
    if (lane == 0) {
        s_down[0][wave] = a0;
        s_down[1][wave] = a1;
        s_down[2][wave] = a2;
        s_down[3][wave] = a3;
    }
    __syncthreads();
    if (wave < 4) {
        const int c_l = (lane < 16) ? (lane >> 2) : 0;
        const float ir = rsqrtf((s_sq[0][c_l] + s_sq[1][c_l]) * (1.0f / 2048.0f) + eps);
        if (wave == 0 && (lane & 3) == 0 && lane < 16) {
            s_inv_rms[c_l] = ir;
        }
        float s = (lane < 16) ? (s_down[wave][lane] * ir) : 0.0f;
        s = subwarp_reduce_sum<16>(s);
        if (lane == 0) {
            lo_silu[r0 + wave] = dev_silu(0.25f * s);
            // Flush each writer wave's store queue (vscnt=0) to L2 BEFORE __syncthreads() + L2 barrier!
            __threadfence();
        }
    }
    const int c_p0 = bid - 16;
    if constexpr (HasInject) {
        if (c_p0 >= 0 && c_p0 < 4) {
            const uint8_t* wri = w_down_q8_0 + static_cast<size_t>(256 + c_p0) * kDownRowBytes;
            float wdi;
            uint4 wi;
            dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wri, 8192, blk, sub2, wdi, wi);
            const float ai  = dot_down(wi, wdi);
            __syncthreads();
            if (lane == 0) s_down[0][wave] = ai;
            __syncthreads();
            if (wave == 0) {
                const int c_l = (lane < 16) ? (lane >> 2) : 0;
                float s = (lane < 16) ? (s_down[0][lane] * s_inv_rms[c_l]) : 0.0f;
                s = subwarp_reduce_sum<16>(s);
                if (lane == 0) {
                    inject_out[c_p0] = 0.25f * s;
                    __threadfence();
                }
            }
        }
    }
    // Single L2 barrier: all 64 CTAs synchronize lo_silu[0..255] before Phase 2 hc_up.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[1], 1u) + 1u;
        if (arr == 64u) {
            __atomic_store_n(&grid_bar[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[2], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 2: Q8_0 hc_up (1 BlockQ8_1 = 32 d-cols/CTA, 4x MLP across c=0..3) + on-the-fly xn + mixed_q8.
    __shared__ g4::quant::LdsQ8_1 s_lo[8];
    if (tid < 64) {
        const int b    = tid >> 3;
        const int sub8 = tid & 7;
        const float4 lv = dev_load_f4(lo_silu + b * 32 + sub8 * 4);
        quant_sub8_f4_to_lds_q8_1(lv, sub8, &s_lo[b]);
    }
    __syncthreads();

    const int row_in_wave = lane >> 4;
    const int ub          = (lane >> 1) & 7;
    const float uxd       = s_lo[ub].d;
    const uint4 ux4       = dev_load_u4(s_lo[ub].qs + sub2 * 16);

    const int d = bid * 32 + wave * 2 + row_in_wave;
    constexpr size_t kUpRowBytes = 8u * sizeof(g4::quant::BlockQ8_0); // 272 B
    constexpr size_t kUpStrBytes = 2048u * kUpRowBytes;
    const uint8_t* uwr = w_up_q8_0 + static_cast<size_t>(d) * kUpRowBytes;

    float uwd0, uwd1, uwd2, uwd3;
    uint4 uw0, uw1, uw2, uw3;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(uwr + 0u * kUpStrBytes, 256, ub, sub2, uwd0, uw0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(uwr + 1u * kUpStrBytes, 256, ub, sub2, uwd1, uw1);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(uwr + 2u * kUpStrBytes, 256, ub, sub2, uwd2, uw2);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(uwr + 3u * kUpStrBytes, 256, ub, sub2, uwd3, uw3);

    auto dot_up = [&](uint4 wv, float wd) -> float {
        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(ux4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(ux4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(ux4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(ux4.w), idot);
        return subwarp_reduce_sum<16>(__fmul_rn(wd * uxd, static_cast<float>(idot)));
    };

    const float g0 = dot_up(uw0, uwd0);
    const float g1 = dot_up(uw1, uwd1);
    const float g2 = dot_up(uw2, uwd2);
    const float g3 = dot_up(uw3, uwd3);

    __shared__ float s_mixed[32];
    if ((lane & 15) == 0) {
        const float xn0 = (res_hc[0u * 2048u + d] * s_inv_rms[0]) * w_norm[0u * 2048u + d];
        const float xn1 = (res_hc[1u * 2048u + d] * s_inv_rms[1]) * w_norm[1u * 2048u + d];
        const float xn2 = (res_hc[2u * 2048u + d] * s_inv_rms[2]) * w_norm[2u * 2048u + d];
        const float xn3 = (res_hc[3u * 2048u + d] * s_inv_rms[3]) * w_norm[3u * 2048u + d];
        const float acc = __builtin_fmaf(xn0, dev_sigmoid(g0),
                          __builtin_fmaf(xn1, dev_sigmoid(g1),
                          __builtin_fmaf(xn2, dev_sigmoid(g2),
                                         xn3 * dev_sigmoid(g3))));
        const float out_val = 0.25f * acc;
        mixed_out[d] = out_val;
        if (mixed_q8_out != nullptr) {
            s_mixed[wave * 2 + row_in_wave] = out_val;
        }
    }
    if (mixed_q8_out != nullptr) {
        __syncthreads();
        if (tid < 8) {
            const float4 mv = dev_load_f4(s_mixed + tid * 4);
            quant_sub8_f4_to_q8_1(mv, tid, mixed_q8_out + bid);
        }
    }
}

template <typename KernelFn>
bool can_launch_hc_64x512_resident(KernelFn fn) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    int cus = 0;
    if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return false;
    int max_blks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, reinterpret_cast<const void*>(fn), 512, 0) != hipSuccess) {
        return false;
    }
    return (cus * max_blks) >= 64;
}

// Phase 6 Generalized 1-Launch Fused Decode HC for StaticB in {1, 2, 4} and ALL
// higher-precision dtypes (w_down in {Q8_0, Q6_K, Q5_K, Q4_K}, w_up in {Q8_0, Q6_K, Q5_K, Q4_K, BF16},
// packed or SoA). Preserves the EXACT 16-wave Phase-1 and 16-lane Phase-2 reduction trees of B=1!
// Grid: (64), Block: (512).
template <int StaticB, bool UpIsBf16, bool NonTemporal>
__global__ __launch_bounds__(512)
void hc_combine_norm_mix_64x512_gen_kernel(float* __restrict__ res_hc,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ block_out2,
                                           const float* __restrict__ inject_in,
                                           const float* __restrict__ w_norm,
                                           const uint8_t* __restrict__ w_down,
                                           const uint8_t* __restrict__ w_up,
                                           float* __restrict__ xn,
                                           g4::quant::BlockQ8_1* __restrict__ xn_q8,
                                           float* __restrict__ lo_silu,
                                           float* __restrict__ inject_out,
                                           float* __restrict__ mixed_out,
                                           g4::quant::BlockQ8_1* __restrict__ mixed_q8_out,
                                           uint32_t* __restrict__ grid_bar,
                                           float eps,
                                           int down_kind,
                                           int up_kind,
                                           int down_rows,
                                           bool has_combine,
                                           bool has_bo2,
                                           bool has_inject) {
    const int bid  = static_cast<int>(blockIdx.x); // 0..63
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE);
    }

    // Phase 0: 4 * StaticB CTAs (bid in 16 .. 16 + 4*StaticB - 1) perform optional combine +
    // grouped RMSNorm + xn_q8 in parallel (up to 16 CTAs for B=4!).
    constexpr int kP0Ctas = 4 * StaticB;
    const int c_p0 = bid - 16;
    if (c_p0 >= 0 && c_p0 < kP0Ctas) {
        const int t = c_p0 >> 2;
        const int c = c_p0 & 3;
        const int blk_in_wave = lane >> 3;    // 0..3
        const int sub8 = lane & 7;            // 0..7
        const int b = wave * 4 + blk_in_wave; // 0..63
        const int o = b * 32 + sub8 * 4;

        const size_t stream_idx = static_cast<size_t>(t) * 4u + static_cast<size_t>(c);
        float* r_ptr       = res_hc + stream_idx * 2048u;
        const float* w_ptr = w_norm + static_cast<size_t>(c) * 2048u;
        float* y_ptr       = xn + stream_idx * 2048u;

        float4 x = dev_load_f4(r_ptr + o);
        if (has_combine) {
            const float w_inj = 2.0f * dev_sigmoid(inject_in[stream_idx]);
            const size_t bo_off = static_cast<size_t>(t) * 2048u + static_cast<size_t>(o);
            float4 bo = dev_load_f4(block_out + bo_off);
            if (has_bo2) {
                const float4 b2 = dev_load_f4(block_out2 + bo_off);
                bo.x += b2.x; bo.y += b2.y; bo.z += b2.z; bo.w += b2.w;
            }
            x.x = __builtin_fmaf(bo.x, w_inj, x.x);
            x.y = __builtin_fmaf(bo.y, w_inj, x.y);
            x.z = __builtin_fmaf(bo.z, w_inj, x.z);
            x.w = __builtin_fmaf(bo.w, w_inj, x.w);
            dev_store_f4(r_ptr + o, x);
        }

        float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        sq = subwarp_reduce_sum<32>(sq);
        __shared__ float s_wsq[16];
        if (lane == 0) s_wsq[wave] = sq;
        __syncthreads();

        float tot = (lane < 8) ? (s_wsq[lane * 2] + s_wsq[lane * 2 + 1]) : 0.0f;
        tot = __shfl(subwarp_reduce_sum<8>(tot), 0, 32);
        const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);

        const float4 wv = dev_load_f4(w_ptr + o);
        const float4 vv = make_float4(x.x * inv_rms * wv.x, x.y * inv_rms * wv.y,
                                      x.z * inv_rms * wv.z, x.w * inv_rms * wv.w);
        dev_store_f4(y_ptr + o, vv);
        quant_sub8_f4_to_q8_1(vv, sub8, xn_q8 + stream_idx * 64u + b);
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        if (c_p0 >= 0 && c_p0 < kP0Ctas) {
            __threadfence();
            atomicAdd(&grid_bar[0], 1u);
        }
        while (__atomic_load_n(&grid_bar[0], __ATOMIC_ACQUIRE) < static_cast<uint32_t>(kP0Ctas)) {
            __builtin_amdgcn_s_sleep(0);
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 1: Generalized hc_down (4 rows/CTA, 2 rows/pair to keep VGPRs low and 0 spills across B=1..4!).
    const int sub2 = lane & 1;
    const int blk  = wave * 16 + (lane >> 1); // 0..255
    const bool down_has_min = (down_kind == kHcQ5_K_Packed) || (down_kind == kHcQ4_K_Packed);
    const int r0 = bid * 4;

    __shared__ float s_down[StaticB][4][16];
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        uint4 wA, wB;
        float wdA, wmA, wdB, wmB;
        dev_load_hc_q16<NonTemporal>(down_kind, w_down, down_rows, 8192, r0 + pair * 2 + 0, blk, sub2, wA, wdA, wmA);
        dev_load_hc_q16<NonTemporal>(down_kind, w_down, down_rows, 8192, r0 + pair * 2 + 1, blk, sub2, wB, wdB, wmB);

        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const g4::quant::BlockQ8_1* xb = xn_q8 + static_cast<size_t>(t) * 256u + blk;
            const float xd = dev_fp16_bits_to_f32(xb->d);
            const float xs = down_has_min ? dev_fp16_bits_to_f32(xb->s) : 0.0f;
            const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);
            const float pA = subwarp_reduce_sum<32>(dev_dot_q16_u4(wA, x4, wdA, wmA, xd, xs, down_has_min));
            const float pB = subwarp_reduce_sum<32>(dev_dot_q16_u4(wB, x4, wdB, wmB, xd, xs, down_has_min));
            if (lane == 0) {
                s_down[t][pair * 2 + 0][wave] = pA;
                s_down[t][pair * 2 + 1][wave] = pB;
            }
        }
    }
    __syncthreads();
    if (wave < 4 * StaticB) {
        const int t  = wave >> 2;
        const int ri = wave & 3;
        float s = (lane < 16) ? s_down[t][ri][lane] : 0.0f;
        s = subwarp_reduce_sum<16>(s);
        if (lane == 0) {
            lo_silu[static_cast<size_t>(t) * 256u + static_cast<size_t>(r0 + ri)] = dev_silu(0.25f * s);
            __threadfence();
        }
    }
    if (has_inject && c_p0 >= 0 && c_p0 < 4) {
        uint4 wi;
        float wdi, wmi;
        dev_load_hc_q16<NonTemporal>(down_kind, w_down, down_rows, 8192, 256 + c_p0, blk, sub2, wi, wdi, wmi);
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const g4::quant::BlockQ8_1* xb = xn_q8 + static_cast<size_t>(t) * 256u + blk;
            const float xd = dev_fp16_bits_to_f32(xb->d);
            const float xs = down_has_min ? dev_fp16_bits_to_f32(xb->s) : 0.0f;
            const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);
            const float pi = subwarp_reduce_sum<32>(dev_dot_q16_u4(wi, x4, wdi, wmi, xd, xs, down_has_min));
            if (lane == 0) s_down[t][0][wave] = pi;
        }
        __syncthreads();
        if (wave < StaticB) {
            float s = (lane < 16) ? s_down[wave][0][lane] : 0.0f;
            s = subwarp_reduce_sum<16>(s);
            if (lane == 0) {
                inject_out[static_cast<size_t>(wave) * 4u + static_cast<size_t>(c_p0)] = 0.25f * s;
                __threadfence();
            }
        }
    }

    // L2 Barrier #2: synchronize lo_silu[0..StaticB-1, 0..255] across all 64 CTAs.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[1], 1u) + 1u;
        if (arr == 64u) {
            __atomic_store_n(&grid_bar[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[2], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 2: Generalized hc_up (32 d-cols/CTA, 16 lanes/row, bit-exact c=3->2->1->0 FMA order!).
    const int d_base = bid * 32;
    __shared__ float s_xn[StaticB][4][32];
    __shared__ float s_mixed[StaticB][32];

    {
        constexpr int kTotalXn = StaticB * 4 * 32;
        for (int idx = tid; idx < kTotalXn; idx += 512) {
            const int t_loc = idx >> 7;
            const int c     = (idx >> 5) & 3;
            const int dl    = idx & 31;
            s_xn[t_loc][c][dl] = xn[(static_cast<size_t>(t_loc) * 4u + static_cast<size_t>(c)) * 2048u +
                                    static_cast<size_t>(d_base + dl)];
        }
    }

    const int row_in_wave = lane >> 4;
    const int dl          = wave * 2 + row_in_wave;
    const int d           = d_base + dl;

    float mix_acc[StaticB];
    #pragma unroll
    for (int t = 0; t < StaticB; ++t) mix_acc[t] = 0.0f;

    if constexpr (UpIsBf16) {
        __shared__ float s_lo_f32[StaticB][256];
        {
            constexpr int kTotalLo4 = StaticB * 64;
            for (int idx = tid; idx < kTotalLo4; idx += 512) {
                const int t_loc = idx >> 6;
                const int v4    = idx & 63;
                const float4 lv = dev_load_f4(lo_silu + static_cast<size_t>(t_loc) * 256u + static_cast<size_t>(v4 * 4));
                dev_store_f4(&s_lo_f32[t_loc][v4 * 4], lv);
            }
        }
        __syncthreads();

        const int sub16 = lane & 15;
        #pragma unroll
        for (int c = 3; c >= 0; --c) {
            const uint4* wp = reinterpret_cast<const uint4*>(
                w_up + (static_cast<size_t>(c) * 2048u + static_cast<size_t>(d)) * 512u) + sub16 * 2;
            const uint4 bf0 = dev_load_aligned_u4_nt<NonTemporal>(wp + 0);
            const uint4 bf1 = dev_load_aligned_u4_nt<NonTemporal>(wp + 1);
            #pragma unroll
            for (int t = 0; t < StaticB; ++t) {
                const float* lp = &s_lo_f32[t][sub16 * 16];
                float acc = dev_dot4_bf16_u2_f4(make_uint2(bf0.x, bf0.y), dev_load_f4(lp + 0));
                acc += dev_dot4_bf16_u2_f4(make_uint2(bf0.z, bf0.w), dev_load_f4(lp + 4));
                acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.x, bf1.y), dev_load_f4(lp + 8));
                acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.z, bf1.w), dev_load_f4(lp + 12));
                const float gc = subwarp_reduce_sum<16>(acc);
                if ((lane & 15) == 0) {
                    const float sig = dev_sigmoid(gc);
                    mix_acc[t] = (c == 3) ? (s_xn[t][3][dl] * sig)
                                          : __builtin_fmaf(s_xn[t][c][dl], sig, mix_acc[t]);
                }
            }
        }
    } else {
        __shared__ g4::quant::LdsQ8_1 s_lo[StaticB][8];
        {
            const int t_loc = tid >> 6;
            const int b     = (tid >> 3) & 7;
            const int sub8  = tid & 7;
            if (t_loc < StaticB) {
                const float4 lv = dev_load_f4(lo_silu + static_cast<size_t>(t_loc) * 256u + b * 32 + sub8 * 4);
                quant_sub8_f4_to_lds_q8_1(lv, sub8, &s_lo[t_loc][b]);
            }
        }
        __syncthreads();

        const int ub = (lane >> 1) & 7;
        const bool up_has_min = (up_kind == kHcQ5_K_Packed) || (up_kind == kHcQ4_K_Packed);

        // Process 2 streams per pair (c=3,2 then c=1,0) -> 2x MLP with low VGPRs and bit-exact FMA order!
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int cA = (p == 0) ? 3 : 1;
            const int cB = (p == 0) ? 2 : 0;
            uint4 wA, wB;
            float wdA, wmA, wdB, wmB;
            dev_load_hc_q16<NonTemporal>(up_kind, w_up, 8192, 256, cA * 2048 + d, ub, sub2, wA, wdA, wmA);
            dev_load_hc_q16<NonTemporal>(up_kind, w_up, 8192, 256, cB * 2048 + d, ub, sub2, wB, wdB, wmB);

            #pragma unroll
            for (int t = 0; t < StaticB; ++t) {
                const float uxd = s_lo[t][ub].d;
                const float uxs = up_has_min ? s_lo[t][ub].s : 0.0f;
                const uint4 ux4 = dev_load_u4(s_lo[t][ub].qs + sub2 * 16);
                const float gA = subwarp_reduce_sum<16>(dev_dot_q16_u4(wA, ux4, wdA, wmA, uxd, uxs, up_has_min));
                const float gB = subwarp_reduce_sum<16>(dev_dot_q16_u4(wB, ux4, wdB, wmB, uxd, uxs, up_has_min));
                if ((lane & 15) == 0) {
                    const float sA = dev_sigmoid(gA);
                    const float sB = dev_sigmoid(gB);
                    if (p == 0) {
                        mix_acc[t] = __builtin_fmaf(s_xn[t][2][dl], sB, s_xn[t][3][dl] * sA);
                    } else {
                        mix_acc[t] = __builtin_fmaf(s_xn[t][0][dl], sB, __builtin_fmaf(s_xn[t][1][dl], sA, mix_acc[t]));
                    }
                }
            }
        }
    }

    if ((lane & 15) == 0) {
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const float out_val = 0.25f * mix_acc[t];
            mixed_out[static_cast<size_t>(t) * 2048u + static_cast<size_t>(d)] = out_val;
            if (mixed_q8_out != nullptr) {
                s_mixed[t][dl] = out_val;
            }
        }
    }
    if (mixed_q8_out != nullptr) {
        __syncthreads();
        const int qt = tid >> 3;
        const int ql = tid & 7;
        if (qt < StaticB) {
            const float4 mv = dev_load_f4(s_mixed[qt] + ql * 4);
            quant_sub8_f4_to_q8_1(mv, ql, mixed_q8_out + static_cast<size_t>(qt) * 64u + static_cast<size_t>(bid));
        }
    }
}

// Phase 6 Generalized Single-Barrier Phase-0-Free B=1 Decode HC:
// Supports w_down in {Q8_0, Q6_K} (zero dmin -> compatible with deferred y_q8_qs/y_q8_d!)
// and w_up in {Q8_0, Q6_K, Q5_K, Q4_K, BF16} (packed or SoA).
template <bool UpIsBf16, bool NonTemporal>
__global__ __launch_bounds__(512)
void hc_mix_from_res_rmssq_64x512_gen_kernel(const float* __restrict__ res_hc,
                                             const float* __restrict__ partial_rms_sq_in,
                                             const int8_t* __restrict__ y_q8_qs_in,
                                             const float* __restrict__ y_q8_d_in,
                                             const float* __restrict__ w_norm,
                                             const uint8_t* __restrict__ w_down,
                                             const uint8_t* __restrict__ w_up,
                                             float* __restrict__ lo_silu,
                                             float* __restrict__ inject_out,
                                             float* __restrict__ mixed_out,
                                             g4::quant::BlockQ8_1* __restrict__ mixed_q8_out,
                                             uint32_t* __restrict__ grid_bar,
                                             float eps,
                                             int down_kind,
                                             int up_kind,
                                             int down_rows,
                                             bool has_inject) {
    const int bid  = static_cast<int>(blockIdx.x); // 0..63
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE);
    }

    __shared__ float s_sq[2][4];
    __shared__ float s_inv_rms[4];
    if (wave < 2) {
        const float4 psq = dev_load_f4(partial_rms_sq_in + static_cast<size_t>(tid) * 4u);
        const float wsq0 = subwarp_reduce_sum<32>(psq.x);
        const float wsq1 = subwarp_reduce_sum<32>(psq.y);
        const float wsq2 = subwarp_reduce_sum<32>(psq.z);
        const float wsq3 = subwarp_reduce_sum<32>(psq.w);
        if (lane == 0) {
            s_sq[wave][0] = wsq0;
            s_sq[wave][1] = wsq1;
            s_sq[wave][2] = wsq2;
            s_sq[wave][3] = wsq3;
        }
    }

    const int sub2 = lane & 1;
    const int blk  = wave * 16 + (lane >> 1);
    const float xd = y_q8_d_in[blk];
    const uint4 x4 = dev_load_u4(reinterpret_cast<const uint8_t*>(y_q8_qs_in) +
                                 static_cast<size_t>(blk) * 32u + static_cast<size_t>(sub2) * 16u);
    const int r0 = bid * 4;

    __shared__ float s_down[4][16];
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        uint4 wA, wB;
        float wdA, wmA, wdB, wmB;
        dev_load_hc_q16<NonTemporal>(down_kind, w_down, down_rows, 8192, r0 + pair * 2 + 0, blk, sub2, wA, wdA, wmA);
        dev_load_hc_q16<NonTemporal>(down_kind, w_down, down_rows, 8192, r0 + pair * 2 + 1, blk, sub2, wB, wdB, wmB);
        const float pA = subwarp_reduce_sum<32>(dev_dot_q16_u4(wA, x4, wdA, 0.0f, xd, 0.0f, false));
        const float pB = subwarp_reduce_sum<32>(dev_dot_q16_u4(wB, x4, wdB, 0.0f, xd, 0.0f, false));
        if (lane == 0) {
            s_down[pair * 2 + 0][wave] = pA;
            s_down[pair * 2 + 1][wave] = pB;
        }
    }
    __syncthreads();
    if (wave < 4) {
        const int c_l = (lane < 16) ? (lane >> 2) : 0;
        const float ir = rsqrtf((s_sq[0][c_l] + s_sq[1][c_l]) * (1.0f / 2048.0f) + eps);
        if (wave == 0 && (lane & 3) == 0 && lane < 16) {
            s_inv_rms[c_l] = ir;
        }
        float s = (lane < 16) ? (s_down[wave][lane] * ir) : 0.0f;
        s = subwarp_reduce_sum<16>(s);
        if (lane == 0) {
            lo_silu[r0 + wave] = dev_silu(0.25f * s);
            __threadfence();
        }
    }
    const int c_p0 = bid - 16;
    if (has_inject && c_p0 >= 0 && c_p0 < 4) {
        uint4 wi;
        float wdi, wmi;
        dev_load_hc_q16<NonTemporal>(down_kind, w_down, down_rows, 8192, 256 + c_p0, blk, sub2, wi, wdi, wmi);
        const float ai = subwarp_reduce_sum<32>(dev_dot_q16_u4(wi, x4, wdi, 0.0f, xd, 0.0f, false));
        __syncthreads();
        if (lane == 0) s_down[0][wave] = ai;
        __syncthreads();
        if (wave == 0) {
            const int c_l = (lane < 16) ? (lane >> 2) : 0;
            float s = (lane < 16) ? (s_down[0][lane] * s_inv_rms[c_l]) : 0.0f;
            s = subwarp_reduce_sum<16>(s);
            if (lane == 0) {
                inject_out[c_p0] = 0.25f * s;
                __threadfence();
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[1], 1u) + 1u;
        if (arr == 64u) {
            __atomic_store_n(&grid_bar[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[2], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    const int row_in_wave = lane >> 4;
    const int dl          = wave * 2 + row_in_wave;
    const int d           = bid * 32 + dl;
    float mix_acc = 0.0f;

    if constexpr (UpIsBf16) {
        __shared__ float s_lo_f32[256];
        if (tid < 64) {
            dev_store_f4(&s_lo_f32[tid * 4], dev_load_f4(lo_silu + tid * 4));
        }
        __syncthreads();
        const int sub16 = lane & 15;
        const float* lp = &s_lo_f32[sub16 * 16];
        const float4 l0 = dev_load_f4(lp + 0), l1 = dev_load_f4(lp + 4);
        const float4 l2 = dev_load_f4(lp + 8), l3 = dev_load_f4(lp + 12);
        #pragma unroll
        for (int c = 3; c >= 0; --c) {
            const uint4* wp = reinterpret_cast<const uint4*>(
                w_up + (static_cast<size_t>(c) * 2048u + static_cast<size_t>(d)) * 512u) + sub16 * 2;
            const uint4 bf0 = dev_load_aligned_u4_nt<NonTemporal>(wp + 0);
            const uint4 bf1 = dev_load_aligned_u4_nt<NonTemporal>(wp + 1);
            float acc = dev_dot4_bf16_u2_f4(make_uint2(bf0.x, bf0.y), l0);
            acc += dev_dot4_bf16_u2_f4(make_uint2(bf0.z, bf0.w), l1);
            acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.x, bf1.y), l2);
            acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.z, bf1.w), l3);
            const float gc = subwarp_reduce_sum<16>(acc);
            if ((lane & 15) == 0) {
                const float xnc = (res_hc[static_cast<size_t>(c) * 2048u + d] * s_inv_rms[c]) *
                                  w_norm[static_cast<size_t>(c) * 2048u + d];
                mix_acc = (c == 3) ? (xnc * dev_sigmoid(gc))
                                   : __builtin_fmaf(xnc, dev_sigmoid(gc), mix_acc);
            }
        }
    } else {
        __shared__ g4::quant::LdsQ8_1 s_lo[8];
        if (tid < 64) {
            const int b    = tid >> 3;
            const int sub8 = tid & 7;
            quant_sub8_f4_to_lds_q8_1(dev_load_f4(lo_silu + b * 32 + sub8 * 4), sub8, &s_lo[b]);
        }
        __syncthreads();

        const int ub = (lane >> 1) & 7;
        const bool up_has_min = (up_kind == kHcQ5_K_Packed) || (up_kind == kHcQ4_K_Packed);
        const float uxd = s_lo[ub].d;
        const float uxs = up_has_min ? s_lo[ub].s : 0.0f;
        const uint4 ux4 = dev_load_u4(s_lo[ub].qs + sub2 * 16);

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int cA = (p == 0) ? 3 : 1;
            const int cB = (p == 0) ? 2 : 0;
            uint4 wA, wB;
            float wdA, wmA, wdB, wmB;
            dev_load_hc_q16<NonTemporal>(up_kind, w_up, 8192, 256, cA * 2048 + d, ub, sub2, wA, wdA, wmA);
            dev_load_hc_q16<NonTemporal>(up_kind, w_up, 8192, 256, cB * 2048 + d, ub, sub2, wB, wdB, wmB);
            const float gA = subwarp_reduce_sum<16>(dev_dot_q16_u4(wA, ux4, wdA, wmA, uxd, uxs, up_has_min));
            const float gB = subwarp_reduce_sum<16>(dev_dot_q16_u4(wB, ux4, wdB, wmB, uxd, uxs, up_has_min));
            if ((lane & 15) == 0) {
                const float xnA = (res_hc[static_cast<size_t>(cA) * 2048u + d] * s_inv_rms[cA]) *
                                  w_norm[static_cast<size_t>(cA) * 2048u + d];
                const float xnB = (res_hc[static_cast<size_t>(cB) * 2048u + d] * s_inv_rms[cB]) *
                                  w_norm[static_cast<size_t>(cB) * 2048u + d];
                if (p == 0) {
                    mix_acc = __builtin_fmaf(xnB, dev_sigmoid(gB), xnA * dev_sigmoid(gA));
                } else {
                    mix_acc = __builtin_fmaf(xnB, dev_sigmoid(gB), __builtin_fmaf(xnA, dev_sigmoid(gA), mix_acc));
                }
            }
        }
    }

    __shared__ float s_mixed[32];
    if ((lane & 15) == 0) {
        const float out_val = 0.25f * mix_acc;
        mixed_out[d] = out_val;
        if (mixed_q8_out != nullptr) {
            s_mixed[dl] = out_val;
        }
    }
    if (mixed_q8_out != nullptr) {
        __syncthreads();
        if (tid < 8) {
            quant_sub8_f4_to_q8_1(dev_load_f4(s_mixed + tid * 4), tid, mixed_q8_out + bid);
        }
    }
}

// Generic grouped RMSNorm for arbitrary d_model.
__global__ __launch_bounds__(256)
void hc_grouped_rmsnorm_generic_kernel(const float* __restrict__ res_hc,
                                       const float* __restrict__ w_norm,
                                       float* __restrict__ xn_out,
                                       int hc,
                                       int d_model,
                                       float eps) {
    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * static_cast<size_t>(d_model);
    const float* x_ptr = res_hc + stream_off;
    const float* w_ptr = w_norm + static_cast<size_t>(c) * static_cast<size_t>(d_model);
    float* y_ptr = xn_out + stream_off;

    float sq = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        const float v = x_ptr[d];
        sq += v * v;
    }
    sq = subwarp_reduce_sum<32>(sq);
    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = subwarp_reduce_sum<8>(total_sq);
    total_sq = __shfl(total_sq, 0, 32);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(d_model) + eps);

    for (int d = tid; d < d_model; d += 256) {
        y_ptr[d] = x_ptr[d] * inv_rms * w_ptr[d];
    }
}

// Single-weight-read B<=8 coalesced Q8_0 hc_down_inject + (1/hc) scale + SiLU(lo) + inject split.
// Reads each row of w_q8_0 ONCE across all B tokens (8x DRAM savings at B=8 verify!).
// Grid: (rows), Block: 256 (8 waves/row).
template <bool NonTemporal = false, bool SoaWeights = false, int StaticB = 8, bool DeferredRms = false>
__global__ __launch_bounds__(512)
void hc_down_inject_silu_q8_0_b8_kernel(const uint8_t* __restrict__ w_q8_0,
                                        const g4::quant::BlockQ8_1* __restrict__ xn_q8,
                                        const float* __restrict__ deferred_inv_rms,
                                        float* __restrict__ lo_silu_out,
                                        float* __restrict__ inject_out,
                                        int rows,
                                        int num_blocks,
                                        int low_rank,
                                        int hc,
                                        int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..15 (16 waves = 256 blocks in 1 pass, bit-exact with B=1 1launch!)
    const int lane = tid & 31;
    const int blk_off = wave * 16 + (lane >> 1);
    const int sub2    = lane & 1;

    const size_t row_bytes = static_cast<size_t>(num_blocks) * sizeof(g4::quant::BlockQ8_0);
    const uint8_t* w_row = w_q8_0 + static_cast<size_t>(row) * row_bytes;

    __shared__ float s_wave[kB][16];
    if (num_blocks == 256) {
        // 1-pass fast path (16 waves x 16 blocks = 256 blocks = K=8192):
        // zero acc[kB] register pressure AND exact bit-for-bit ISA match to B=1 hc_combine_norm_mix_64x512_q8_0_kernel!
        float wd;
        uint4 w4;
        dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row, 8192, blk_off, sub2, wd, w4);

        #pragma unroll
        for (int t = 0; t < kB; ++t) {
            if (StaticB > 0 || t < runtime_batch) {
                const g4::quant::BlockQ8_1* xb = xn_q8 + static_cast<size_t>(t) * 256u + blk_off;
                float xd;
                if constexpr (DeferredRms) {
                    __builtin_memcpy(&xd, &xb->d, sizeof(float));
                } else {
                    xd = dev_fp16_bits_to_f32(xb->d);
                }
                const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);

                int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
                idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
                idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
                idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
                const float wsum = subwarp_reduce_sum<32>((wd * xd) * static_cast<float>(idot));
                if (lane == 0) s_wave[t][wave] = wsum;
            }
        }
    } else {
        float acc[kB];
        #pragma unroll
        for (int t = 0; t < kB; ++t) acc[t] = 0.0f;

        for (int b = blk_off; b < num_blocks; b += 256) {
            float wd;
            uint4 w4;
            dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row, num_blocks * 32, b, sub2, wd, w4);

            #pragma unroll
            for (int t = 0; t < kB; ++t) {
                if (StaticB > 0 || t < runtime_batch) {
                    const g4::quant::BlockQ8_1* xb = xn_q8 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks) + b;
                    float xd;
                    if constexpr (DeferredRms) {
                        __builtin_memcpy(&xd, &xb->d, sizeof(float));
                    } else {
                        xd = dev_fp16_bits_to_f32(xb->d);
                    }
                    const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);

                    int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
                    idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
                    idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
                    idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
                    acc[t] += (wd * xd) * static_cast<float>(idot);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < kB; ++t) {
            if (StaticB > 0 || t < runtime_batch) {
                const float wsum = subwarp_reduce_sum<32>(acc[t]);
                if (lane == 0) s_wave[t][wave] = wsum;
            }
        }
    }
    __syncthreads();

    if (wave < kB && (StaticB > 0 || wave < runtime_batch)) {
        float sum = 0.0f;
        if (lane < 16) {
            sum = s_wave[wave][lane];
            if constexpr (DeferredRms) {
                sum *= deferred_inv_rms[static_cast<size_t>(wave) * 4u + static_cast<size_t>(lane >> 2)];
            }
        }
        sum = subwarp_reduce_sum<16>(sum);
        if (lane == 0) {
            const float scaled = (hc == 4) ? (0.25f * sum) : (sum / static_cast<float>(hc));
            if (row < low_rank) {
                lo_silu_out[static_cast<size_t>(wave) * low_rank + row] = dev_silu(scaled);
            } else if (inject_out != nullptr) {
                const int c = row - low_rank;
                if (c < hc) {
                    inject_out[static_cast<size_t>(wave) * hc + c] = scaled;
                }
            }
        }
    }
}

// Single-weight-read B<=8 coalesced Q8_0 hc_up + sigmoid + stream mean (+ optional BlockQ8_1 epilogue!).
// For B=8, launches Grid=(d_model/32, 2) = 128 CTAs (saturates all 96 CUs, 4 tokens/CTA, L2/MALL shared w_up!)
// and coalesced-stages xn[4, 4, 32] in LDS (2 KiB) to eliminate scattered 2-lane global loads!
template <bool NonTemporal = false, bool SoaWeights = false, int StaticB = 8>
__global__ __launch_bounds__(512)
void hc_up_sigmoid_mix_q8_0_32d_b8_kernel(const uint8_t* __restrict__ w_up_q8_0,
                                          const float* __restrict__ lo_silu,
                                          const float* __restrict__ xn,
                                          float* __restrict__ mixed_out,
                                          g4::quant::BlockQ8_1* __restrict__ mixed_q8_out,
                                          int d_model,
                                          int runtime_batch) {
    constexpr int kTileB = (StaticB == 8) ? 4 : ((StaticB > 0) ? StaticB : 8);
    const int t_base = (StaticB == 8) ? (static_cast<int>(blockIdx.y) * 4) : 0;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int d_base = static_cast<int>(blockIdx.x) * 32;

    // 1. Cooperatively quantize lo_silu[t_base .. t_base + kTileB - 1, 0..255] -> s_lo[kTileB][8].
    __shared__ g4::quant::LdsQ8_1 s_lo[kTileB][8];
    __shared__ float s_xn[kTileB][4][32];
    {
        const int t_loc = tid >> 6;        // 0..7
        const int b     = (tid >> 3) & 7;  // 0..7
        const int sub8  = tid & 7;         // 0..7
        if (t_loc < kTileB) {
            const int t = t_base + t_loc;
            if (StaticB > 0 || t < runtime_batch) {
                const float* lo_t = lo_silu + static_cast<size_t>(t) * 256u;
                const float4 lv = dev_load_f4(lo_t + b * 32 + sub8 * 4);
                quant_sub8_f4_to_lds_q8_1(lv, sub8, &s_lo[t_loc][b]);
            }
        }
    }
    // Coalesced load of xn[t_base..t_base+kTileB-1, 0..3, d_base..d_base+31] (512 floats = 1 float/thread for kTileB=4!)
    {
        const int total_xn = kTileB * 4 * 32;
        for (int idx = tid; idx < total_xn; idx += 512) {
            const int t_loc = idx >> 7;
            const int c     = (idx >> 5) & 3;
            const int dl    = idx & 31;
            const int t     = t_base + t_loc;
            if (StaticB > 0 || t < runtime_batch) {
                s_xn[t_loc][c][dl] = xn[(static_cast<size_t>(t) * 4u + static_cast<size_t>(c)) * static_cast<size_t>(d_model) +
                                        static_cast<size_t>(d_base + dl)];
            }
        }
    }
    __syncthreads();

    const int row_in_wave = lane >> 4;       // 0 or 1
    const int blk         = (lane >> 1) & 7; // 0..7
    const int sub2        = lane & 1;        // 0 or 1
    const int dl          = wave * 2 + row_in_wave;
    const int d           = d_base + dl;

    constexpr size_t kRowBytes = 8u * sizeof(g4::quant::BlockQ8_0); // 272 bytes
    const size_t stream_stride_bytes = static_cast<size_t>(d_model) * kRowBytes;
    const uint8_t* w_row = w_up_q8_0 + static_cast<size_t>(d) * kRowBytes;

    // 2. Load all 4 streams' weights ONCE for this CTA's tokens!
    float wd0, wd1, wd2, wd3;
    uint4 w0, w1, w2, w3;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 0u * stream_stride_bytes, 256, blk, sub2, wd0, w0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 1u * stream_stride_bytes, 256, blk, sub2, wd1, w1);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 2u * stream_stride_bytes, 256, blk, sub2, wd2, w2);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 3u * stream_stride_bytes, 256, blk, sub2, wd3, w3);

    __shared__ float s_mixed[kTileB][32];

    #pragma unroll
    for (int t_loc = 0; t_loc < kTileB; ++t_loc) {
        const int t = t_base + t_loc;
        if (StaticB > 0 || t < runtime_batch) {
            const float xd = s_lo[t_loc][blk].d;
            const uint4 x4 = dev_load_u4(s_lo[t_loc][blk].qs + sub2 * 16);

            auto dot_up = [&](uint4 wv, float wd) -> float {
                int32_t idot = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(x4.x), 0);
                idot = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(x4.y), idot);
                idot = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(x4.z), idot);
                idot = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(x4.w), idot);
                return subwarp_reduce_sum<16>((wd * xd) * static_cast<float>(idot));
            };

            const float g0 = dot_up(w0, wd0);
            const float g1 = dot_up(w1, wd1);
            const float g2 = dot_up(w2, wd2);
            const float g3 = dot_up(w3, wd3);

            if ((lane & 15) == 0) {
                const float mixed_acc =
                    __builtin_fmaf(s_xn[t_loc][0][dl], dev_sigmoid(g0),
                    __builtin_fmaf(s_xn[t_loc][1][dl], dev_sigmoid(g1),
                    __builtin_fmaf(s_xn[t_loc][2][dl], dev_sigmoid(g2),
                                   s_xn[t_loc][3][dl] * dev_sigmoid(g3))));
                const float out_val = 0.25f * mixed_acc;
                mixed_out[static_cast<size_t>(t) * static_cast<size_t>(d_model) + d] = out_val;
                if (mixed_q8_out != nullptr) {
                    s_mixed[t_loc][dl] = out_val;
                }
            }
        }
    }

    if (mixed_q8_out != nullptr) {
        __syncthreads();
        const int qt = tid >> 3;
        const int ql = tid & 7;
        if (qt < kTileB) {
            const int t = t_base + qt;
            if (StaticB > 0 || t < runtime_batch) {
                const float4 mv = dev_load_f4(s_mixed[qt] + ql * 4);
                quant_sub8_f4_to_q8_1(
                    mv, ql,
                    mixed_q8_out + static_cast<size_t>(t) * static_cast<size_t>(d_model >> 5) + blockIdx.x);
            }
        }
    }
}

// Phase 6 Generalized Tiled B=1..32 16-Wave hc_down_inject + (1/hc) scale + SiLU + inject split.
// Supports {Q8_0, Q6_K, Q5_K, Q4_K} (packed + SoA) with IDENTICAL 16-wave reduction tree across B=1..32!
// Grid: (rows, ceil(tokens / kTileB)), Block: 512 (16 waves).
template <int StaticTileB, bool NonTemporal, bool DeferredRms>
__global__ __launch_bounds__(512)
void hc_down_inject_silu_gen_b_kernel(const uint8_t* __restrict__ w_down,
                                      const g4::quant::BlockQ8_1* __restrict__ xn_q8,
                                      const float* __restrict__ deferred_inv_rms,
                                      float* __restrict__ lo_silu_out,
                                      float* __restrict__ inject_out,
                                      int rows,
                                      int num_blocks,
                                      int low_rank,
                                      int hc,
                                      int tokens,
                                      int down_kind) {
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 8;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kTileB;
    if (t_base >= tokens) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5; // 0..15
    const int lane    = tid & 31;
    const int blk_off = wave * 16 + (lane >> 1);
    const int sub2    = lane & 1;
    const int cols    = num_blocks * 32;
    const bool has_min = (!DeferredRms) && ((down_kind == kHcQ5_K_Packed) || (down_kind == kHcQ4_K_Packed));

    __shared__ float s_wave[kTileB][16];

    if (num_blocks == 256) {
        uint4 w4;
        float wd, wm;
        dev_load_hc_q16<NonTemporal>(down_kind, w_down, rows, 8192, row, blk_off, sub2, w4, wd, wm);

        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                const g4::quant::BlockQ8_1* xb = xn_q8 + static_cast<size_t>(t) * 256u + blk_off;
                float xd;
                if constexpr (DeferredRms) {
                    __builtin_memcpy(&xd, &xb->d, sizeof(float));
                } else {
                    xd = dev_fp16_bits_to_f32(xb->d);
                }
                const float xs = has_min ? dev_fp16_bits_to_f32(xb->s) : 0.0f;
                const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);
                const float wsum = subwarp_reduce_sum<32>(dev_dot_q16_u4(w4, x4, wd, wm, xd, xs, has_min));
                if (lane == 0) s_wave[tl][wave] = wsum;
            }
        }
    } else {
        float acc[kTileB];
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) acc[tl] = 0.0f;

        for (int b = blk_off; b < num_blocks; b += 256) {
            uint4 w4;
            float wd, wm;
            dev_load_hc_q16<NonTemporal>(down_kind, w_down, rows, cols, row, b, sub2, w4, wd, wm);

            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const g4::quant::BlockQ8_1* xb = xn_q8 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks) + b;
                    float xd;
                    if constexpr (DeferredRms) {
                        __builtin_memcpy(&xd, &xb->d, sizeof(float));
                    } else {
                        xd = dev_fp16_bits_to_f32(xb->d);
                    }
                    const float xs = has_min ? dev_fp16_bits_to_f32(xb->s) : 0.0f;
                    const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);
                    acc[tl] += dev_dot_q16_u4(w4, x4, wd, wm, xd, xs, has_min);
                }
            }
        }
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                const float wsum = subwarp_reduce_sum<32>(acc[tl]);
                if (lane == 0) s_wave[tl][wave] = wsum;
            }
        }
    }
    __syncthreads();

    if (wave < kTileB) {
        const int t = t_base + wave;
        if (StaticTileB > 0 || t < tokens) {
            float sum = 0.0f;
            if (lane < 16) {
                sum = s_wave[wave][lane];
                if constexpr (DeferredRms) {
                    sum *= deferred_inv_rms[static_cast<size_t>(t) * 4u + static_cast<size_t>(lane >> 2)];
                }
            }
            sum = subwarp_reduce_sum<16>(sum);
            if (lane == 0) {
                const float scaled = (hc == 4) ? (0.25f * sum) : (sum / static_cast<float>(hc));
                if (row < low_rank) {
                    lo_silu_out[static_cast<size_t>(t) * static_cast<size_t>(low_rank) + row] = dev_silu(scaled);
                } else if (inject_out != nullptr) {
                    const int c = row - low_rank;
                    if (c < hc) {
                        inject_out[static_cast<size_t>(t) * static_cast<size_t>(hc) + c] = scaled;
                    }
                }
            }
        }
    }
}

// Phase 6 Generalized Tiled B=1..32 16-Lane/Row hc_up + sigmoid + stream mean (+ optional BlockQ8_1).
// Supports {Q8_0, Q6_K, Q5_K, Q4_K, BF16} (packed + SoA) with IDENTICAL 16-lane reduction across B=1..32!
// Grid: (d_model / 32, ceil(tokens / kTileB)), Block: 512.
template <bool UpIsBf16, bool NonTemporal, int StaticTileB>
__global__ __launch_bounds__(512)
void hc_up_sigmoid_mix_32d_gen_b_kernel(const uint8_t* __restrict__ w_up,
                                        const float* __restrict__ lo_silu,
                                        const float* __restrict__ xn,
                                        float* __restrict__ mixed_out,
                                        g4::quant::BlockQ8_1* __restrict__ mixed_q8_out,
                                        int d_model,
                                        int tokens,
                                        int up_kind) {
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 4;
    const int t_base = static_cast<int>(blockIdx.y) * kTileB;
    if (t_base >= tokens) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5; // 0..15
    const int lane   = tid & 31;
    const int d_base = static_cast<int>(blockIdx.x) * 32;

    __shared__ float s_xn[kTileB][4][32];
    __shared__ float s_mixed[kTileB][32];

    {
        constexpr int kTotalXn = kTileB * 4 * 32;
        for (int idx = tid; idx < kTotalXn; idx += 512) {
            const int tl = idx >> 7;
            const int c  = (idx >> 5) & 3;
            const int dl = idx & 31;
            const int t  = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                s_xn[tl][c][dl] = xn[(static_cast<size_t>(t) * 4u + static_cast<size_t>(c)) * static_cast<size_t>(d_model) +
                                     static_cast<size_t>(d_base + dl)];
            }
        }
    }

    const int row_in_wave = lane >> 4;
    const int dl          = wave * 2 + row_in_wave;
    const int d           = d_base + dl;
    const int total_rows  = 4 * d_model;

    float mix_acc[kTileB];
    #pragma unroll
    for (int tl = 0; tl < kTileB; ++tl) mix_acc[tl] = 0.0f;

    if constexpr (UpIsBf16) {
        __shared__ float s_lo_f32[kTileB][256];
        {
            constexpr int kTotalLo4 = kTileB * 64;
            for (int idx = tid; idx < kTotalLo4; idx += 512) {
                const int tl = idx >> 6;
                const int v4 = idx & 63;
                const int t  = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    dev_store_f4(&s_lo_f32[tl][v4 * 4],
                                 dev_load_f4(lo_silu + static_cast<size_t>(t) * 256u + static_cast<size_t>(v4 * 4)));
                }
            }
        }
        __syncthreads();

        const int sub16 = lane & 15;
        #pragma unroll
        for (int c = 3; c >= 0; --c) {
            const uint4* wp = reinterpret_cast<const uint4*>(
                w_up + (static_cast<size_t>(c) * static_cast<size_t>(d_model) + static_cast<size_t>(d)) * 512u) + sub16 * 2;
            const uint4 bf0 = dev_load_aligned_u4_nt<NonTemporal>(wp + 0);
            const uint4 bf1 = dev_load_aligned_u4_nt<NonTemporal>(wp + 1);
            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float* lp = &s_lo_f32[tl][sub16 * 16];
                    float acc = dev_dot4_bf16_u2_f4(make_uint2(bf0.x, bf0.y), dev_load_f4(lp + 0));
                    acc += dev_dot4_bf16_u2_f4(make_uint2(bf0.z, bf0.w), dev_load_f4(lp + 4));
                    acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.x, bf1.y), dev_load_f4(lp + 8));
                    acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.z, bf1.w), dev_load_f4(lp + 12));
                    const float gc = subwarp_reduce_sum<16>(acc);
                    if ((lane & 15) == 0) {
                        const float sig = dev_sigmoid(gc);
                        mix_acc[tl] = (c == 3) ? (s_xn[tl][3][dl] * sig)
                                               : __builtin_fmaf(s_xn[tl][c][dl], sig, mix_acc[tl]);
                    }
                }
            }
        }
    } else {
        __shared__ g4::quant::LdsQ8_1 s_lo[kTileB][8];
        {
            const int tl   = tid >> 6;
            const int b    = (tid >> 3) & 7;
            const int sub8 = tid & 7;
            if (tl < kTileB) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    quant_sub8_f4_to_lds_q8_1(
                        dev_load_f4(lo_silu + static_cast<size_t>(t) * 256u + b * 32 + sub8 * 4),
                        sub8, &s_lo[tl][b]);
                }
            }
        }
        __syncthreads();

        const int ub   = (lane >> 1) & 7;
        const int sub2 = lane & 1;
        const bool up_has_min = (up_kind == kHcQ5_K_Packed) || (up_kind == kHcQ4_K_Packed);

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int cA = (p == 0) ? 3 : 1;
            const int cB = (p == 0) ? 2 : 0;
            uint4 wA, wB;
            float wdA, wmA, wdB, wmB;
            dev_load_hc_q16<NonTemporal>(up_kind, w_up, total_rows, 256, cA * d_model + d, ub, sub2, wA, wdA, wmA);
            dev_load_hc_q16<NonTemporal>(up_kind, w_up, total_rows, 256, cB * d_model + d, ub, sub2, wB, wdB, wmB);

            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float uxd = s_lo[tl][ub].d;
                    const float uxs = up_has_min ? s_lo[tl][ub].s : 0.0f;
                    const uint4 ux4 = dev_load_u4(s_lo[tl][ub].qs + sub2 * 16);
                    const float gA = subwarp_reduce_sum<16>(dev_dot_q16_u4(wA, ux4, wdA, wmA, uxd, uxs, up_has_min));
                    const float gB = subwarp_reduce_sum<16>(dev_dot_q16_u4(wB, ux4, wdB, wmB, uxd, uxs, up_has_min));
                    if ((lane & 15) == 0) {
                        const float sA = dev_sigmoid(gA);
                        const float sB = dev_sigmoid(gB);
                        if (p == 0) {
                            mix_acc[tl] = __builtin_fmaf(s_xn[tl][2][dl], sB, s_xn[tl][3][dl] * sA);
                        } else {
                            mix_acc[tl] = __builtin_fmaf(s_xn[tl][0][dl], sB, __builtin_fmaf(s_xn[tl][1][dl], sA, mix_acc[tl]));
                        }
                    }
                }
            }
        }
    }

    if ((lane & 15) == 0) {
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                const float out_val = 0.25f * mix_acc[tl];
                mixed_out[static_cast<size_t>(t) * static_cast<size_t>(d_model) + static_cast<size_t>(d)] = out_val;
                if (mixed_q8_out != nullptr) {
                    s_mixed[tl][dl] = out_val;
                }
            }
        }
    }

    if (mixed_q8_out != nullptr) {
        __syncthreads();
        const int qt = tid >> 3;
        const int ql = tid & 7;
        if (qt < kTileB) {
            const int t = t_base + qt;
            if (StaticTileB > 0 || t < tokens) {
                const float4 mv = dev_load_f4(s_mixed[qt] + ql * 4);
                quant_sub8_f4_to_q8_1(
                    mv, ql,
                    mixed_q8_out + static_cast<size_t>(t) * static_cast<size_t>(d_model >> 5) + blockIdx.x);
            }
        }
    }
}

// ============================================================================
// D5 FP16-Activation v_dot2_f32_f16 (f16_fdot2) Decode Hyper-Connections Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void hc_cast_f32_to_f16_kernel(const float* __restrict__ src,
                               __half* __restrict__ dst,
                               int total) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid < total) {
        dst[tid] = __float2half_rn(src[tid]);
    }
}

// D5 Phase-0 multi-launch combine + exact FP32 grouped RMSNorm emitting BOTH FP32 xn and FP16 xn_f16
// (exact 8-wave reduction tree & (x * inv_rms) * w order matching 1-launch 64x512 Phase 0 bit-for-bit!).
// Grid: (hc, tokens), Block: 256 (8 waves of 32).
template <bool HasCombine, bool HasSecond>
__global__ __launch_bounds__(256)
void hc_combine_and_norm_f16_decode_2048_kernel(float* __restrict__ res_hc,
                                                const float* __restrict__ block_out,
                                                const float* __restrict__ block_out2,
                                                const float* __restrict__ inject,
                                                const float* __restrict__ w_norm,
                                                float* __restrict__ xn_out,
                                                __half* __restrict__ xn_f16_out,
                                                int hc,
                                                float eps) {
    const int c           = static_cast<int>(blockIdx.x);
    const int t           = static_cast<int>(blockIdx.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int wave        = tid >> 5;
    const int lane        = tid & 31;
    const int blk_in_wave = lane >> 3;
    const int sub8        = lane & 7;

    const size_t stream_idx = static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c);
    const size_t stream_off = stream_idx * 2048u;
    float* r_ptr        = res_hc + stream_off;
    const float* w_ptr  = w_norm + static_cast<size_t>(c) * 2048u;
    float* y_ptr        = xn_out + stream_off;
    __half* y16_ptr     = xn_f16_out + stream_off;

    const int b0 = wave * 8 + blk_in_wave;
    const int b1 = wave * 8 + 4 + blk_in_wave;
    const int o0 = b0 * 32 + sub8 * 4;
    const int o1 = b1 * 32 + sub8 * 4;

    float4 x0 = dev_load_f4(r_ptr + o0);
    float4 x1 = dev_load_f4(r_ptr + o1);
    if constexpr (HasCombine) {
        const float w_inj = 2.0f * dev_sigmoid(inject[stream_idx]);
        const float* bo_ptr = block_out + static_cast<size_t>(t) * 2048u;
        float4 bo0 = dev_load_f4(bo_ptr + o0);
        float4 bo1 = dev_load_f4(bo_ptr + o1);
        if constexpr (HasSecond) {
            const float* bo2_ptr = block_out2 + static_cast<size_t>(t) * 2048u;
            const float4 b20 = dev_load_f4(bo2_ptr + o0);
            const float4 b21 = dev_load_f4(bo2_ptr + o1);
            bo0.x += b20.x; bo0.y += b20.y; bo0.z += b20.z; bo0.w += b20.w;
            bo1.x += b21.x; bo1.y += b21.y; bo1.z += b21.z; bo1.w += b21.w;
        }
        x0.x = __builtin_fmaf(bo0.x, w_inj, x0.x);
        x0.y = __builtin_fmaf(bo0.y, w_inj, x0.y);
        x0.z = __builtin_fmaf(bo0.z, w_inj, x0.z);
        x0.w = __builtin_fmaf(bo0.w, w_inj, x0.w);
        x1.x = __builtin_fmaf(bo1.x, w_inj, x1.x);
        x1.y = __builtin_fmaf(bo1.y, w_inj, x1.y);
        x1.z = __builtin_fmaf(bo1.z, w_inj, x1.z);
        x1.w = __builtin_fmaf(bo1.w, w_inj, x1.w);
        dev_store_f4(r_ptr + o0, x0);
        dev_store_f4(r_ptr + o1, x1);
    }

    const float sq0 = subwarp_reduce_sum<32>(x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w);
    const float sq1 = subwarp_reduce_sum<32>(x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    const float sq  = sq0 + sq1;

    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = __shfl(subwarp_reduce_sum<8>(total_sq), 0, 32);
    const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);

    const float4 w0 = dev_load_f4(w_ptr + o0);
    const float4 w1 = dev_load_f4(w_ptr + o1);
    const float4 v0 = make_float4((x0.x * inv_rms) * w0.x, (x0.y * inv_rms) * w0.y,
                                  (x0.z * inv_rms) * w0.z, (x0.w * inv_rms) * w0.w);
    const float4 v1 = make_float4((x1.x * inv_rms) * w1.x, (x1.y * inv_rms) * w1.y,
                                  (x1.z * inv_rms) * w1.z, (x1.w * inv_rms) * w1.w);

    dev_store_f4(y_ptr + o0, v0);
    dev_store_f4(y_ptr + o1, v1);
    dev_store_u2(y16_ptr + o0, dev_pack_f4_to_u2(v0));
    dev_store_u2(y16_ptr + o1, dev_pack_f4_to_u2(v1));
}

// D5 1-Launch Super-Fused Decode HC for StaticB in {1, 2, 4} using v_dot2_f32_f16 (f16_fdot2):
//   Phase 0: [Optional exact FP32 Combine] + exact FP32 Grouped RMSNorm -> FP32 xn + FP16 xn_f16 (no BlockQ8_1!)
//   Phase 1: fdot2 hc_down (4 rows/CTA, unified 16-wave reduction) -> FP32 lo_silu + optional inject_out
//   Phase 2: fdot2 hc_up (32 d-cols/CTA, conflict-free LDS s_lo_f16) + exact FP32 xn sigmoid mix
//            -> FP32 mixed_out + optional __half* mixed_f16_out!
// Grid: (64), Block: (512).
template <int StaticB, bool UpIsBf16, bool NonTemporal>
__global__ __launch_bounds__(512)
void hc_combine_norm_mix_64x512_f16_kernel(float* __restrict__ res_hc,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ block_out2,
                                           const float* __restrict__ inject_in,
                                           const float* __restrict__ w_norm,
                                           const uint8_t* __restrict__ w_down,
                                           const uint8_t* __restrict__ w_up,
                                           float* __restrict__ xn,
                                           __half* __restrict__ xn_f16,
                                           float* __restrict__ lo_silu,
                                           float* __restrict__ inject_out,
                                           float* __restrict__ mixed_out,
                                           __half* __restrict__ mixed_f16_out,
                                           uint32_t* __restrict__ grid_bar,
                                           float eps,
                                           int down_kind,
                                           int up_kind,
                                           int down_rows,
                                           bool has_combine,
                                           bool has_bo2,
                                           bool has_inject) {
    using g4::quant::fdot2::f16x2;
    const int bid  = static_cast<int>(blockIdx.x); // 0..63
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE);
    }

    // Phase 0: 4 * StaticB CTAs perform optional combine + grouped RMSNorm -> xn (FP32) + xn_f16 (FP16).
    constexpr int kP0Ctas = 4 * StaticB;
    const int c_p0 = bid - 16;
    if (c_p0 >= 0 && c_p0 < kP0Ctas) {
        const int t = c_p0 >> 2;
        const int c = c_p0 & 3;
        const int blk_in_wave = lane >> 3;    // 0..3
        const int sub8 = lane & 7;            // 0..7
        const int b = wave * 4 + blk_in_wave; // 0..63
        const int o = b * 32 + sub8 * 4;

        const size_t stream_idx = static_cast<size_t>(t) * 4u + static_cast<size_t>(c);
        float* r_ptr       = res_hc + stream_idx * 2048u;
        const float* w_ptr = w_norm + static_cast<size_t>(c) * 2048u;
        float* y_ptr       = xn + stream_idx * 2048u;
        __half* y16_ptr    = xn_f16 + stream_idx * 2048u;

        float4 x = dev_load_f4(r_ptr + o);
        if (has_combine) {
            const float w_inj = 2.0f * dev_sigmoid(inject_in[stream_idx]);
            const size_t bo_off = static_cast<size_t>(t) * 2048u + static_cast<size_t>(o);
            float4 bo = dev_load_f4(block_out + bo_off);
            if (has_bo2) {
                const float4 b2 = dev_load_f4(block_out2 + bo_off);
                bo.x += b2.x; bo.y += b2.y; bo.z += b2.z; bo.w += b2.w;
            }
            x.x = __builtin_fmaf(bo.x, w_inj, x.x);
            x.y = __builtin_fmaf(bo.y, w_inj, x.y);
            x.z = __builtin_fmaf(bo.z, w_inj, x.z);
            x.w = __builtin_fmaf(bo.w, w_inj, x.w);
            dev_store_f4(r_ptr + o, x);
        }

        float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        sq = subwarp_reduce_sum<32>(sq);
        __shared__ float s_wsq[16];
        if (lane == 0) s_wsq[wave] = sq;
        __syncthreads();

        // Exact 8-wave reduction tree matching hc_combine_and_norm_f16_decode_2048_kernel bit-for-bit!
        float tot = (lane < 8) ? (s_wsq[lane * 2] + s_wsq[lane * 2 + 1]) : 0.0f;
        tot = __shfl(subwarp_reduce_sum<8>(tot), 0, 32);
        const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);

        const float4 wv = dev_load_f4(w_ptr + o);
        const float4 vv = make_float4((x.x * inv_rms) * wv.x, (x.y * inv_rms) * wv.y,
                                      (x.z * inv_rms) * wv.z, (x.w * inv_rms) * wv.w);
        dev_store_f4(y_ptr + o, vv);
        dev_store_u2(y16_ptr + o, dev_pack_f4_to_u2(vv));
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        if (c_p0 >= 0 && c_p0 < kP0Ctas) {
            __threadfence();
            atomicAdd(&grid_bar[0], 1u);
        }
        while (__atomic_load_n(&grid_bar[0], __ATOMIC_ACQUIRE) < static_cast<uint32_t>(kP0Ctas)) {
            __builtin_amdgcn_s_sleep(0);
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 1: fdot2 hc_down (4 rows/CTA, 1 row/iter hoisted unpack -> low VGPRs, 0 spills across B=1..4!).
    const int sub2 = lane & 1;
    const int blk  = wave * 16 + (lane >> 1); // 0..255
    const size_t x_elem_off = static_cast<size_t>(blk) * 32u + static_cast<size_t>(sub2) * 16u;
    const bool down_has_min = (down_kind == kHcQ5_K_Packed) || (down_kind == kHcQ4_K_Packed);
    const int r0 = bid * 4;

    __shared__ float s_down[StaticB][4][16];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        f16x2 wf[8];
        float wd, wm;
        dev_load_hc_f16x2<NonTemporal>(down_kind, w_down, down_rows, 8192, r0 + ri, blk, sub2, wf, wd, wm);

        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const __half* xp = xn_f16 + static_cast<size_t>(t) * 8192u + x_elem_off;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
            const float p = subwarp_reduce_sum<32>(dev_dot_hc_f16x2(wf, x0, x1, wd, wm, down_has_min));
            if (lane == 0) {
                s_down[t][ri][wave] = p;
            }
        }
    }
    __syncthreads();
    if (wave < 4 * StaticB) {
        const int t  = wave >> 2;
        const int ri = wave & 3;
        float s = (lane < 16) ? s_down[t][ri][lane] : 0.0f;
        s = subwarp_reduce_sum<16>(s);
        if (lane == 0) {
            lo_silu[static_cast<size_t>(t) * 256u + static_cast<size_t>(r0 + ri)] = dev_silu(0.25f * s);
            __threadfence();
        }
    }
    if (has_inject && c_p0 >= 0 && c_p0 < 4) {
        f16x2 wfi[8];
        float wdi, wmi;
        dev_load_hc_f16x2<NonTemporal>(down_kind, w_down, down_rows, 8192, 256 + c_p0, blk, sub2, wfi, wdi, wmi);
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const __half* xp = xn_f16 + static_cast<size_t>(t) * 8192u + x_elem_off;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
            const float pi = subwarp_reduce_sum<32>(dev_dot_hc_f16x2(wfi, x0, x1, wdi, wmi, down_has_min));
            if (lane == 0) s_down[t][0][wave] = pi;
        }
        __syncthreads();
        if (wave < StaticB) {
            float s = (lane < 16) ? s_down[wave][0][lane] : 0.0f;
            s = subwarp_reduce_sum<16>(s);
            if (lane == 0) {
                inject_out[static_cast<size_t>(wave) * 4u + static_cast<size_t>(c_p0)] = 0.25f * s;
                __threadfence();
            }
        }
    }

    // L2 Barrier #2: synchronize lo_silu[0..StaticB-1, 0..255] across all 64 CTAs.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[1], 1u) + 1u;
        if (arr == 64u) {
            __atomic_store_n(&grid_bar[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[2], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 2: fdot2 hc_up (32 d-cols/CTA, 16 lanes/row, exact c=3->2->1->0 FMA order!).
    const int d_base = bid * 32;
    __shared__ float s_xn[StaticB][4][32];

    {
        constexpr int kTotalXn = StaticB * 4 * 32;
        for (int idx = tid; idx < kTotalXn; idx += 512) {
            const int t_loc = idx >> 7;
            const int c     = (idx >> 5) & 3;
            const int dl    = idx & 31;
            s_xn[t_loc][c][dl] = xn[(static_cast<size_t>(t_loc) * 4u + static_cast<size_t>(c)) * 2048u +
                                    static_cast<size_t>(d_base + dl)];
        }
    }

    const int row_in_wave = lane >> 4;
    const int dl          = wave * 2 + row_in_wave;
    const int d           = d_base + dl;
    const int sub16       = lane & 15;

    float mix_acc[StaticB];
    #pragma unroll
    for (int t = 0; t < StaticB; ++t) mix_acc[t] = 0.0f;

    if constexpr (UpIsBf16) {
        __shared__ float s_lo_f32[StaticB][256];
        {
            constexpr int kTotalLo4 = StaticB * 64;
            for (int idx = tid; idx < kTotalLo4; idx += 512) {
                const int t_loc = idx >> 6;
                const int v4    = idx & 63;
                dev_store_f4(&s_lo_f32[t_loc][v4 * 4],
                             dev_load_f4(lo_silu + static_cast<size_t>(t_loc) * 256u + static_cast<size_t>(v4 * 4)));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int c = 3; c >= 0; --c) {
            const uint4* wp = reinterpret_cast<const uint4*>(
                w_up + (static_cast<size_t>(c) * 2048u + static_cast<size_t>(d)) * 512u) + sub16 * 2;
            const uint4 bf0 = dev_load_aligned_u4_nt<NonTemporal>(wp + 0);
            const uint4 bf1 = dev_load_aligned_u4_nt<NonTemporal>(wp + 1);
            #pragma unroll
            for (int t = 0; t < StaticB; ++t) {
                const float* lp = &s_lo_f32[t][sub16 * 16];
                float acc = dev_dot4_bf16_u2_f4(make_uint2(bf0.x, bf0.y), dev_load_f4(lp + 0));
                acc += dev_dot4_bf16_u2_f4(make_uint2(bf0.z, bf0.w), dev_load_f4(lp + 4));
                acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.x, bf1.y), dev_load_f4(lp + 8));
                acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.z, bf1.w), dev_load_f4(lp + 12));
                const float gc = subwarp_reduce_sum<16>(acc);
                if (sub16 == 0) {
                    const float sig = dev_sigmoid(gc);
                    mix_acc[t] = (c == 3) ? (s_xn[t][3][dl] * sig)
                                          : __builtin_fmaf(s_xn[t][c][dl], sig, mix_acc[t]);
                }
            }
        }
    } else {
        // Conflict-free LDS staging of lo_silu[0..StaticB-1, 0..255] -> FP16 [StaticB][2][16] uint4s!
        __shared__ uint4 s_lo_f16[StaticB][2][16];
        {
            constexpr int kTotalU4 = StaticB * 32;
            for (int idx = tid; idx < kTotalU4; idx += 512) {
                const int t_loc = idx >> 5;
                const int u     = idx & 31;
                const float* lp = lo_silu + static_cast<size_t>(t_loc) * 256u + static_cast<size_t>(u * 8);
                const uint2 h0  = dev_pack_f4_to_u2(dev_load_f4(lp + 0));
                const uint2 h1  = dev_pack_f4_to_u2(dev_load_f4(lp + 4));
                s_lo_f16[t_loc][u & 1][u >> 1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            }
        }
        __syncthreads();

        const int ub = sub16 >> 1;
        const bool up_has_min = (up_kind == kHcQ5_K_Packed) || (up_kind == kHcQ4_K_Packed);

        #pragma unroll
        for (int c = 3; c >= 0; --c) {
            f16x2 wf[8];
            float wd, wm;
            dev_load_hc_f16x2<NonTemporal>(up_kind, w_up, 8192, 256, c * 2048 + d, ub, sub2, wf, wd, wm);

            #pragma unroll
            for (int t = 0; t < StaticB; ++t) {
                const uint4 x0 = s_lo_f16[t][0][sub16];
                const uint4 x1 = s_lo_f16[t][1][sub16];
                const float gc = subwarp_reduce_sum<16>(dev_dot_hc_f16x2(wf, x0, x1, wd, wm, up_has_min));
                if (sub16 == 0) {
                    const float sig = dev_sigmoid(gc);
                    mix_acc[t] = (c == 3) ? (s_xn[t][3][dl] * sig)
                                          : __builtin_fmaf(s_xn[t][c][dl], sig, mix_acc[t]);
                }
            }
        }
    }

    if (sub16 == 0) {
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const float out_val = 0.25f * mix_acc[t];
            const size_t out_idx = static_cast<size_t>(t) * 2048u + static_cast<size_t>(d);
            mixed_out[out_idx] = out_val;
            if (mixed_f16_out != nullptr) {
                mixed_f16_out[out_idx] = __float2half_rn(out_val);
            }
        }
    }
}

// D5 Phase-0-Free, Single-Barrier B=1 Decode HC consuming HcF16Epilogue outputs
// (partial_rms_sq_in[64, 4] + pre-inv_rms y_f16_in[4, 2048] + in-place res_hc[4, 2048]).
// Supports ALL active HC dtypes {Q8_0 (packed/SoA), Q6_K (packed/SoA), Q5_K, Q4_K} for w_down
// (because inv_rms[c] factors out cleanly of both wd*dot16 and -wm*sum16!) and {Q8_0, Q6_K, Q5_K, Q4_K, BF16} for w_up!
// Grid: (64), Block: (512).
template <bool UpIsBf16, bool NonTemporal>
__global__ __launch_bounds__(512)
void hc_mix_from_res_rmssq_64x512_f16_kernel(const float* __restrict__ res_hc,
                                             const float* __restrict__ partial_rms_sq_in,
                                             const __half* __restrict__ y_f16_in,
                                             const float* __restrict__ w_norm,
                                             const uint8_t* __restrict__ w_down,
                                             const uint8_t* __restrict__ w_up,
                                             float* __restrict__ lo_silu,
                                             float* __restrict__ inject_out,
                                             float* __restrict__ mixed_out,
                                             __half* __restrict__ mixed_f16_out,
                                             uint32_t* __restrict__ grid_bar,
                                             float eps,
                                             int down_kind,
                                             int up_kind,
                                             int down_rows,
                                             bool has_inject) {
    using g4::quant::fdot2::f16x2;
    const int bid  = static_cast<int>(blockIdx.x); // 0..63
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE);
    }

    // Step 1 (latency-hidden): waves 0..1 reduce partial_rms_sq_in[64, 4] -> s_sq[2][4].
    __shared__ float s_sq[2][4];
    __shared__ float s_inv_rms[4];
    if (wave < 2) {
        const float4 psq = dev_load_f4(partial_rms_sq_in + static_cast<size_t>(tid) * 4u);
        const float wsq0 = subwarp_reduce_sum<32>(psq.x);
        const float wsq1 = subwarp_reduce_sum<32>(psq.y);
        const float wsq2 = subwarp_reduce_sum<32>(psq.z);
        const float wsq3 = subwarp_reduce_sum<32>(psq.w);
        if (lane == 0) {
            s_sq[wave][0] = wsq0;
            s_sq[wave][1] = wsq1;
            s_sq[wave][2] = wsq2;
            s_sq[wave][3] = wsq3;
        }
    }

    // Phase 1 IMMEDIATELY: fdot2 hc_down reading pre-inv_rms y_f16_in[4, 2048].
    const int sub2 = lane & 1;
    const int blk  = wave * 16 + (lane >> 1); // 0..255 (wave >> 2 == HC stream c in 0..3!)
    const __half* yp = y_f16_in + static_cast<size_t>(blk) * 32u + static_cast<size_t>(sub2) * 16u;
    const uint4 y0 = *reinterpret_cast<const uint4*>(yp);
    const uint4 y1 = *reinterpret_cast<const uint4*>(yp + 8);
    const bool down_has_min = (down_kind == kHcQ5_K_Packed) || (down_kind == kHcQ4_K_Packed);
    const int r0 = bid * 4;

    __shared__ float s_down[4][16];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        f16x2 wf[8];
        float wd, wm;
        dev_load_hc_f16x2<NonTemporal>(down_kind, w_down, down_rows, 8192, r0 + ri, blk, sub2, wf, wd, wm);
        const float p = subwarp_reduce_sum<32>(dev_dot_hc_f16x2(wf, y0, y1, wd, wm, down_has_min));
        if (lane == 0) {
            s_down[ri][wave] = p;
        }
    }
    __syncthreads();
    if (wave < 4) {
        const int c_l = (lane < 16) ? (lane >> 2) : 0;
        const float ir = rsqrtf((s_sq[0][c_l] + s_sq[1][c_l]) * (1.0f / 2048.0f) + eps);
        if (wave == 0 && (lane & 3) == 0 && lane < 16) {
            s_inv_rms[c_l] = ir;
        }
        float s = (lane < 16) ? (s_down[wave][lane] * ir) : 0.0f;
        s = subwarp_reduce_sum<16>(s);
        if (lane == 0) {
            lo_silu[r0 + wave] = dev_silu(0.25f * s);
            __threadfence();
        }
    }
    const int c_p0 = bid - 16;
    if (has_inject && c_p0 >= 0 && c_p0 < 4) {
        f16x2 wfi[8];
        float wdi, wmi;
        dev_load_hc_f16x2<NonTemporal>(down_kind, w_down, down_rows, 8192, 256 + c_p0, blk, sub2, wfi, wdi, wmi);
        const float ai = subwarp_reduce_sum<32>(dev_dot_hc_f16x2(wfi, y0, y1, wdi, wmi, down_has_min));
        __syncthreads();
        if (lane == 0) s_down[0][wave] = ai;
        __syncthreads();
        if (wave == 0) {
            const int c_l = (lane < 16) ? (lane >> 2) : 0;
            float s = (lane < 16) ? (s_down[0][lane] * s_inv_rms[c_l]) : 0.0f;
            s = subwarp_reduce_sum<16>(s);
            if (lane == 0) {
                inject_out[c_p0] = 0.25f * s;
                __threadfence();
            }
        }
    }

    // Single L2 barrier synchronizing lo_silu[0..255] across all 64 CTAs.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[1], 1u) + 1u;
        if (arr == 64u) {
            __atomic_store_n(&grid_bar[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[2], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 2: fdot2 hc_up + on-the-fly exact FP32 xn = (res_hc * inv_rms) * w_norm sigmoid mix.
    const int row_in_wave = lane >> 4;
    const int dl          = wave * 2 + row_in_wave;
    const int d           = bid * 32 + dl;
    const int sub16       = lane & 15;
    float mix_acc = 0.0f;

    if constexpr (UpIsBf16) {
        __shared__ float s_lo_f32[256];
        if (tid < 64) {
            dev_store_f4(&s_lo_f32[tid * 4], dev_load_f4(lo_silu + tid * 4));
        }
        __syncthreads();
        const float* lp = &s_lo_f32[sub16 * 16];
        const float4 l0 = dev_load_f4(lp + 0), l1 = dev_load_f4(lp + 4);
        const float4 l2 = dev_load_f4(lp + 8), l3 = dev_load_f4(lp + 12);
        #pragma unroll
        for (int c = 3; c >= 0; --c) {
            const uint4* wp = reinterpret_cast<const uint4*>(
                w_up + (static_cast<size_t>(c) * 2048u + static_cast<size_t>(d)) * 512u) + sub16 * 2;
            const uint4 bf0 = dev_load_aligned_u4_nt<NonTemporal>(wp + 0);
            const uint4 bf1 = dev_load_aligned_u4_nt<NonTemporal>(wp + 1);
            float acc = dev_dot4_bf16_u2_f4(make_uint2(bf0.x, bf0.y), l0);
            acc += dev_dot4_bf16_u2_f4(make_uint2(bf0.z, bf0.w), l1);
            acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.x, bf1.y), l2);
            acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.z, bf1.w), l3);
            const float gc = subwarp_reduce_sum<16>(acc);
            if (sub16 == 0) {
                const float xnc = (res_hc[static_cast<size_t>(c) * 2048u + d] * s_inv_rms[c]) *
                                  w_norm[static_cast<size_t>(c) * 2048u + d];
                mix_acc = (c == 3) ? (xnc * dev_sigmoid(gc))
                                   : __builtin_fmaf(xnc, dev_sigmoid(gc), mix_acc);
            }
        }
    } else {
        __shared__ uint4 s_lo_f16[2][16];
        if (tid < 32) {
            const float* lp = lo_silu + static_cast<size_t>(tid * 8);
            const uint2 h0  = dev_pack_f4_to_u2(dev_load_f4(lp + 0));
            const uint2 h1  = dev_pack_f4_to_u2(dev_load_f4(lp + 4));
            s_lo_f16[tid & 1][tid >> 1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
        }
        __syncthreads();

        const int ub = sub16 >> 1;
        const bool up_has_min = (up_kind == kHcQ5_K_Packed) || (up_kind == kHcQ4_K_Packed);
        const uint4 x0 = s_lo_f16[0][sub16];
        const uint4 x1 = s_lo_f16[1][sub16];

        #pragma unroll
        for (int c = 3; c >= 0; --c) {
            f16x2 wf[8];
            float wd, wm;
            dev_load_hc_f16x2<NonTemporal>(up_kind, w_up, 8192, 256, c * 2048 + d, ub, sub2, wf, wd, wm);
            const float gc = subwarp_reduce_sum<16>(dev_dot_hc_f16x2(wf, x0, x1, wd, wm, up_has_min));
            if (sub16 == 0) {
                const float xnc = (res_hc[static_cast<size_t>(c) * 2048u + d] * s_inv_rms[c]) *
                                  w_norm[static_cast<size_t>(c) * 2048u + d];
                mix_acc = (c == 3) ? (xnc * dev_sigmoid(gc))
                                   : __builtin_fmaf(xnc, dev_sigmoid(gc), mix_acc);
            }
        }
    }

    if (sub16 == 0) {
        const float out_val = 0.25f * mix_acc;
        mixed_out[d] = out_val;
        if (mixed_f16_out != nullptr) {
            mixed_f16_out[d] = __float2half_rn(out_val);
        }
    }
}

// Opt1 Specialized 1-Launch Super-Fused Decode HC (f16_fdot2) for hot real-checkpoint dtype pairs:
//   - (Q8_0_SoaRL,  Q6_K_Packed): 80/81 layers of UD-IQ4_XS
//   - (Q8_0_SoaRL,  Q8_0_SoaRL):  81/81 layers of UD-IQ3_XXS + output_hc of UD-IQ4_XS
//   - (Q8_0_Packed, Q8_0_Packed): packed Q8_0
// Features:
//   - Zero runtime kind/has_min branching
//   - Phase 1: 4x MLP upfront raw loads + RDNA3 VOPD 2x2 dual-issue dot16 for B in {2, 4}
//   - L2 Barrier #2: hoists Phase-2 w_up streams c=3,2 raw loads before grid_bar[1]
//   - Phase 2: issues c=1,0 raw loads before computing c=3,2; exact c=3->2->1->0 FMA order -> 0.0e+00 B=1==B!
// Grid: (64), Block: (512).
template <int StaticB, int DownKind, int UpKind, bool NonTemporal>
__global__ __launch_bounds__(512)
void hc_combine_norm_mix_64x512_f16_fast_kernel(float* __restrict__ res_hc,
                                                const float* __restrict__ block_out,
                                                const float* __restrict__ block_out2,
                                                const float* __restrict__ inject_in,
                                                const float* __restrict__ w_norm,
                                                const uint8_t* __restrict__ w_down,
                                                const uint8_t* __restrict__ w_up,
                                                float* __restrict__ xn,
                                                __half* __restrict__ xn_f16,
                                                float* __restrict__ lo_silu,
                                                float* __restrict__ inject_out,
                                                float* __restrict__ mixed_out,
                                                __half* __restrict__ mixed_f16_out,
                                                uint32_t* __restrict__ grid_bar,
                                                float eps,
                                                bool has_combine,
                                                bool has_bo2,
                                                bool has_inject) {
    using g4::quant::fdot2::f16x2;
    using g4::quant::fdot2::unpack_i8x16_f16x2;
    using g4::quant::fdot2::dot16_f16x2;
    constexpr bool kDownSoa = (DownKind == kHcQ8_0_SoaRL);
    constexpr bool kUpQ6K   = (UpKind == kHcQ6_K_Packed);
    constexpr bool kUpSoa   = (UpKind == kHcQ8_0_SoaRL);

    const int bid  = static_cast<int>(blockIdx.x); // 0..63
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE);
    }

    // Phase 0: 4 * StaticB CTAs perform optional combine + grouped RMSNorm -> xn (FP32) + xn_f16 (FP16).
    constexpr int kP0Ctas = 4 * StaticB;
    const int c_p0 = bid - 16;
    if (c_p0 >= 0 && c_p0 < kP0Ctas) {
        const int t = c_p0 >> 2;
        const int c = c_p0 & 3;
        const int blk_in_wave = lane >> 3;    // 0..3
        const int sub8 = lane & 7;            // 0..7
        const int b = wave * 4 + blk_in_wave; // 0..63
        const int o = b * 32 + sub8 * 4;

        const size_t stream_idx = static_cast<size_t>(t) * 4u + static_cast<size_t>(c);
        float* r_ptr       = res_hc + stream_idx * 2048u;
        const float* w_ptr = w_norm + static_cast<size_t>(c) * 2048u;
        float* y_ptr       = xn + stream_idx * 2048u;
        __half* y16_ptr    = xn_f16 + stream_idx * 2048u;

        float4 x = dev_load_f4(r_ptr + o);
        if (has_combine) {
            const float w_inj = 2.0f * dev_sigmoid(inject_in[stream_idx]);
            const size_t bo_off = static_cast<size_t>(t) * 2048u + static_cast<size_t>(o);
            float4 bo = dev_load_f4(block_out + bo_off);
            if (has_bo2) {
                const float4 b2 = dev_load_f4(block_out2 + bo_off);
                bo.x += b2.x; bo.y += b2.y; bo.z += b2.z; bo.w += b2.w;
            }
            x.x = __builtin_fmaf(bo.x, w_inj, x.x);
            x.y = __builtin_fmaf(bo.y, w_inj, x.y);
            x.z = __builtin_fmaf(bo.z, w_inj, x.z);
            x.w = __builtin_fmaf(bo.w, w_inj, x.w);
            dev_store_f4(r_ptr + o, x);
        }

        float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        sq = subwarp_reduce_sum<32>(sq);
        __shared__ float s_wsq[16];
        if (lane == 0) s_wsq[wave] = sq;
        __syncthreads();

        float tot = (lane < 8) ? (s_wsq[lane * 2] + s_wsq[lane * 2 + 1]) : 0.0f;
        tot = __shfl(subwarp_reduce_sum<8>(tot), 0, 32);
        const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);

        const float4 wv = dev_load_f4(w_ptr + o);
        const float4 vv = make_float4((x.x * inv_rms) * wv.x, (x.y * inv_rms) * wv.y,
                                      (x.z * inv_rms) * wv.z, (x.w * inv_rms) * wv.w);
        dev_store_f4(y_ptr + o, vv);
        dev_store_u2(y16_ptr + o, dev_pack_f4_to_u2(vv));
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        if (c_p0 >= 0 && c_p0 < kP0Ctas) {
            __threadfence();
            atomicAdd(&grid_bar[0], 1u);
        }
        while (__atomic_load_n(&grid_bar[0], __ATOMIC_ACQUIRE) < static_cast<uint32_t>(kP0Ctas)) {
            __builtin_amdgcn_s_sleep(0);
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 1: 4x-MLP specialized Q8_0 hc_down (4 rows/CTA upfront raw loads).
    const int sub2 = lane & 1;
    const int blk  = wave * 16 + (lane >> 1); // 0..255
    const size_t x_elem_off = static_cast<size_t>(blk) * 32u + static_cast<size_t>(sub2) * 16u;
    constexpr size_t kDownRowBytes = 256u * sizeof(g4::quant::BlockQ8_0);
    const int r0 = bid * 4;
    const uint8_t* wr0 = w_down + static_cast<size_t>(r0) * kDownRowBytes;

    float wd0, wd1, wd2, wd3;
    uint4 w0, w1, w2, w3;
    dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wr0 + 0u * kDownRowBytes, 8192, blk, sub2, wd0, w0);
    dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wr0 + 1u * kDownRowBytes, 8192, blk, sub2, wd1, w1);
    dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wr0 + 2u * kDownRowBytes, 8192, blk, sub2, wd2, w2);
    dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wr0 + 3u * kDownRowBytes, 8192, blk, sub2, wd3, w3);

    __shared__ float s_down[StaticB][4][16];
    if constexpr (StaticB == 1) {
        const __half* xp = xn_f16 + x_elem_off;
        const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
        auto dot_row = [&](uint4 wv, float wd) -> float {
            f16x2 wf[8];
            unpack_i8x16_f16x2(wv, wf);
            return subwarp_reduce_sum<32>(__fmul_rn(wd, dot16_f16x2(wf, x0, x1, 0.0f)));
        };
        const float a0 = dot_row(w0, wd0);
        const float a1 = dot_row(w1, wd1);
        const float a2 = dot_row(w2, wd2);
        const float a3 = dot_row(w3, wd3);
        if (lane == 0) {
            s_down[0][0][wave] = a0;
            s_down[0][1][wave] = a1;
            s_down[0][2][wave] = a2;
            s_down[0][3][wave] = a3;
        }
    } else {
        auto dot_pair = [&](uint4 wa, float wda, uint4 wb, float wdb, int r_base) {
            f16x2 wfa[8], wfb[8];
            unpack_i8x16_f16x2(wa, wfa);
            unpack_i8x16_f16x2(wb, wfb);
            #pragma unroll
            for (int t = 0; t < StaticB; t += 2) {
                const __half* xpa = xn_f16 + static_cast<size_t>(t) * 8192u + x_elem_off;
                const __half* xpb = xpa + 8192u;
                const uint4 x0a = *reinterpret_cast<const uint4*>(xpa);
                const uint4 x1a = *reinterpret_cast<const uint4*>(xpa + 8);
                const uint4 x0b = *reinterpret_cast<const uint4*>(xpb);
                const uint4 x1b = *reinterpret_cast<const uint4*>(xpb + 8);
                float o00, o01, o10, o11;
                dev_dot16_2x2_f16x2(wfa, wfb, x0a, x1a, x0b, x1b, o00, o01, o10, o11);
                const float p00 = subwarp_reduce_sum<32>(__fmul_rn(wda, o00));
                const float p01 = subwarp_reduce_sum<32>(__fmul_rn(wda, o01));
                const float p10 = subwarp_reduce_sum<32>(__fmul_rn(wdb, o10));
                const float p11 = subwarp_reduce_sum<32>(__fmul_rn(wdb, o11));
                if (lane == 0) {
                    s_down[t + 0][r_base + 0][wave] = p00;
                    s_down[t + 1][r_base + 0][wave] = p01;
                    s_down[t + 0][r_base + 1][wave] = p10;
                    s_down[t + 1][r_base + 1][wave] = p11;
                }
            }
        };
        dot_pair(w0, wd0, w1, wd1, 0);
        dot_pair(w2, wd2, w3, wd3, 2);
    }
    __syncthreads();
    if (wave < 4 * StaticB) {
        const int t  = wave >> 2;
        const int ri = wave & 3;
        float s = (lane < 16) ? s_down[t][ri][lane] : 0.0f;
        s = subwarp_reduce_sum<16>(s);
        if (lane == 0) {
            lo_silu[static_cast<size_t>(t) * 256u + static_cast<size_t>(r0 + ri)] = dev_silu(0.25f * s);
            __threadfence();
        }
    }
    if (has_inject && c_p0 >= 0 && c_p0 < 4) {
        const uint8_t* wri = w_down + static_cast<size_t>(256 + c_p0) * kDownRowBytes;
        float wdi;
        uint4 wi;
        dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wri, 8192, blk, sub2, wdi, wi);
        f16x2 wfi[8];
        unpack_i8x16_f16x2(wi, wfi);
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const __half* xp = xn_f16 + static_cast<size_t>(t) * 8192u + x_elem_off;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
            const float pi = subwarp_reduce_sum<32>(__fmul_rn(wdi, dot16_f16x2(wfi, x0, x1, 0.0f)));
            if (lane == 0) s_down[t][0][wave] = pi;
        }
        __syncthreads();
        if (wave < StaticB) {
            float s = (lane < 16) ? s_down[wave][0][lane] : 0.0f;
            s = subwarp_reduce_sum<16>(s);
            if (lane == 0) {
                inject_out[static_cast<size_t>(wave) * 4u + static_cast<size_t>(c_p0)] = 0.25f * s;
                __threadfence();
            }
        }
    }

    // Hoist Phase-2 w_up streams c=3 and c=2 BEFORE L2 Barrier #2 to overlap HBM fetch with barrier!
    const int d_base      = bid * 32;
    const int row_in_wave = lane >> 4;
    const int dl          = wave * 2 + row_in_wave;
    const int d           = d_base + dl;
    const int sub16       = lane & 15;
    const int ub          = sub16 >> 1;

    uint4 uw3{}, uw2{}, uw1{}, uw0{};
    float uwd3 = 0.0f, uwd2 = 0.0f, uwd1 = 0.0f, uwd0 = 0.0f;
    RawQ6K256 uq3{}, uq2{};
    constexpr size_t kUpRowBytesQ8 = 8u * sizeof(g4::quant::BlockQ8_0);
    constexpr size_t kUpStrBytesQ8 = 2048u * kUpRowBytesQ8;
    const uint8_t* uwr_q8 = w_up + static_cast<size_t>(d) * kUpRowBytesQ8;

    if constexpr (kUpQ6K) {
        uq3 = dev_load_q6k_256_packed_raw<NonTemporal>(w_up, 3 * 2048 + d, ub, sub2);
        uq2 = dev_load_q6k_256_packed_raw<NonTemporal>(w_up, 2 * 2048 + d, ub, sub2);
    } else {
        dev_load_q8_0_half_row<NonTemporal, kUpSoa>(uwr_q8 + 3u * kUpStrBytesQ8, 256, ub, sub2, uwd3, uw3);
        dev_load_q8_0_half_row<NonTemporal, kUpSoa>(uwr_q8 + 2u * kUpStrBytesQ8, 256, ub, sub2, uwd2, uw2);
    }

    // L2 Barrier #2: synchronize lo_silu[0..StaticB-1, 0..255] across all 64 CTAs.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[1], 1u) + 1u;
        if (arr == 64u) {
            __atomic_store_n(&grid_bar[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[2], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 2: Stage lo_silu -> s_lo_f16 (and s_xn when StaticB > 1).
    __shared__ uint4 s_lo_f16[StaticB][2][16];
    {
        constexpr int kTotalU4 = StaticB * 32;
        for (int idx = tid; idx < kTotalU4; idx += 512) {
            const int t_loc = idx >> 5;
            const int u     = idx & 31;
            const float* lp = lo_silu + static_cast<size_t>(t_loc) * 256u + static_cast<size_t>(u * 8);
            const uint2 h0  = dev_pack_f4_to_u2(dev_load_f4(lp + 0));
            const uint2 h1  = dev_pack_f4_to_u2(dev_load_f4(lp + 4));
            s_lo_f16[t_loc][u & 1][u >> 1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
        }
    }
    __shared__ float s_xn[StaticB > 1 ? StaticB : 1][4][32];
    if constexpr (StaticB > 1) {
        constexpr int kTotalXn = StaticB * 4 * 32;
        for (int idx = tid; idx < kTotalXn; idx += 512) {
            const int t_loc = idx >> 7;
            const int c     = (idx >> 5) & 3;
            const int dloc  = idx & 31;
            s_xn[t_loc][c][dloc] = xn[(static_cast<size_t>(t_loc) * 4u + static_cast<size_t>(c)) * 2048u +
                                      static_cast<size_t>(d_base + dloc)];
        }
    }
    __syncthreads();

    // Issue c=1 and c=0 raw loads UPFRONT so they overlap with c=3, c=2 compute!
    RawQ6K256 uq1{}, uq0{};
    if constexpr (kUpQ6K) {
        uq1 = dev_load_q6k_256_packed_raw<NonTemporal>(w_up, 1 * 2048 + d, ub, sub2);
        uq0 = dev_load_q6k_256_packed_raw<NonTemporal>(w_up, 0 * 2048 + d, ub, sub2);
    } else {
        dev_load_q8_0_half_row<NonTemporal, kUpSoa>(uwr_q8 + 1u * kUpStrBytesQ8, 256, ub, sub2, uwd1, uw1);
        dev_load_q8_0_half_row<NonTemporal, kUpSoa>(uwr_q8 + 0u * kUpStrBytesQ8, 256, ub, sub2, uwd0, uw0);
    }

    if constexpr (StaticB == 1) {
        const uint4 x0 = s_lo_f16[0][0][sub16];
        const uint4 x1 = s_lo_f16[0][1][sub16];
        float g3, g2, g1, g0;
        if constexpr (kUpQ6K) {
            f16x2 wf[8];
            dev_unpack_q6k_256_raw(uq3, ub, wf); g3 = subwarp_reduce_sum<16>(__fmul_rn(uq3.wd, dot16_f16x2(wf, x0, x1, 0.0f)));
            dev_unpack_q6k_256_raw(uq2, ub, wf); g2 = subwarp_reduce_sum<16>(__fmul_rn(uq2.wd, dot16_f16x2(wf, x0, x1, 0.0f)));
            dev_unpack_q6k_256_raw(uq1, ub, wf); g1 = subwarp_reduce_sum<16>(__fmul_rn(uq1.wd, dot16_f16x2(wf, x0, x1, 0.0f)));
            dev_unpack_q6k_256_raw(uq0, ub, wf); g0 = subwarp_reduce_sum<16>(__fmul_rn(uq0.wd, dot16_f16x2(wf, x0, x1, 0.0f)));
        } else {
            f16x2 wf[8];
            unpack_i8x16_f16x2(uw3, wf); g3 = subwarp_reduce_sum<16>(__fmul_rn(uwd3, dot16_f16x2(wf, x0, x1, 0.0f)));
            unpack_i8x16_f16x2(uw2, wf); g2 = subwarp_reduce_sum<16>(__fmul_rn(uwd2, dot16_f16x2(wf, x0, x1, 0.0f)));
            unpack_i8x16_f16x2(uw1, wf); g1 = subwarp_reduce_sum<16>(__fmul_rn(uwd1, dot16_f16x2(wf, x0, x1, 0.0f)));
            unpack_i8x16_f16x2(uw0, wf); g0 = subwarp_reduce_sum<16>(__fmul_rn(uwd0, dot16_f16x2(wf, x0, x1, 0.0f)));
        }
        if (sub16 == 0) {
            const float acc = __builtin_fmaf(xn[0u * 2048u + d], dev_sigmoid(g0),
                              __builtin_fmaf(xn[1u * 2048u + d], dev_sigmoid(g1),
                              __builtin_fmaf(xn[2u * 2048u + d], dev_sigmoid(g2),
                                             xn[3u * 2048u + d] * dev_sigmoid(g3))));
            const float out_val = 0.25f * acc;
            mixed_out[d] = out_val;
            if (mixed_f16_out != nullptr) {
                mixed_f16_out[d] = __float2half_rn(out_val);
            }
        }
    } else {
        float mix_acc[StaticB];
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) mix_acc[t] = 0.0f;

        auto run_up_pair = [&](const f16x2 (&wfA)[8], float wdA,
                               const f16x2 (&wfB)[8], float wdB,
                               bool is_hi_pair) {
            #pragma unroll
            for (int t = 0; t < StaticB; t += 2) {
                const uint4 x0a = s_lo_f16[t + 0][0][sub16];
                const uint4 x1a = s_lo_f16[t + 0][1][sub16];
                const uint4 x0b = s_lo_f16[t + 1][0][sub16];
                const uint4 x1b = s_lo_f16[t + 1][1][sub16];
                float o00, o01, o10, o11;
                dev_dot16_2x2_f16x2(wfA, wfB, x0a, x1a, x0b, x1b, o00, o01, o10, o11);
                const float gA0 = subwarp_reduce_sum<16>(__fmul_rn(wdA, o00));
                const float gA1 = subwarp_reduce_sum<16>(__fmul_rn(wdA, o01));
                const float gB0 = subwarp_reduce_sum<16>(__fmul_rn(wdB, o10));
                const float gB1 = subwarp_reduce_sum<16>(__fmul_rn(wdB, o11));
                if (sub16 == 0) {
                    const float sA0 = dev_sigmoid(gA0), sB0 = dev_sigmoid(gB0);
                    const float sA1 = dev_sigmoid(gA1), sB1 = dev_sigmoid(gB1);
                    if (is_hi_pair) {
                        mix_acc[t + 0] = __builtin_fmaf(s_xn[t + 0][2][dl], sB0, s_xn[t + 0][3][dl] * sA0);
                        mix_acc[t + 1] = __builtin_fmaf(s_xn[t + 1][2][dl], sB1, s_xn[t + 1][3][dl] * sA1);
                    } else {
                        mix_acc[t + 0] = __builtin_fmaf(s_xn[t + 0][0][dl], sB0, __builtin_fmaf(s_xn[t + 0][1][dl], sA0, mix_acc[t + 0]));
                        mix_acc[t + 1] = __builtin_fmaf(s_xn[t + 1][0][dl], sB1, __builtin_fmaf(s_xn[t + 1][1][dl], sA1, mix_acc[t + 1]));
                    }
                }
            }
        };

        f16x2 wfA[8], wfB[8];
        if constexpr (kUpQ6K) {
            dev_unpack_q6k_256_raw(uq3, ub, wfA);
            dev_unpack_q6k_256_raw(uq2, ub, wfB);
            run_up_pair(wfA, uq3.wd, wfB, uq2.wd, true);
            dev_unpack_q6k_256_raw(uq1, ub, wfA);
            dev_unpack_q6k_256_raw(uq0, ub, wfB);
            run_up_pair(wfA, uq1.wd, wfB, uq0.wd, false);
        } else {
            unpack_i8x16_f16x2(uw3, wfA);
            unpack_i8x16_f16x2(uw2, wfB);
            run_up_pair(wfA, uwd3, wfB, uwd2, true);
            unpack_i8x16_f16x2(uw1, wfA);
            unpack_i8x16_f16x2(uw0, wfB);
            run_up_pair(wfA, uwd1, wfB, uwd0, false);
        }

        if (sub16 == 0) {
            #pragma unroll
            for (int t = 0; t < StaticB; ++t) {
                const float out_val = 0.25f * mix_acc[t];
                const size_t out_idx = static_cast<size_t>(t) * 2048u + static_cast<size_t>(d);
                mixed_out[out_idx] = out_val;
                if (mixed_f16_out != nullptr) {
                    mixed_f16_out[out_idx] = __float2half_rn(out_val);
                }
            }
        }
    }
}

// Opt1 Specialized Phase-0-Free, Single-Barrier B=1 Decode HC (f16_fdot2) for hot real-checkpoint pairs:
//   - 4x-MLP upfront raw loads in Phase 1 + hoisted w_up streams c=3,2 before grid_bar[1]
//   - Phase 2 issues c=1,0 raw loads upfront before computing c=3,2; exact c=3->2->1->0 FMA order!
template <int DownKind, int UpKind, bool NonTemporal>
__global__ __launch_bounds__(512)
void hc_mix_from_res_rmssq_64x512_f16_fast_kernel(const float* __restrict__ res_hc,
                                                  const float* __restrict__ partial_rms_sq_in,
                                                  const __half* __restrict__ y_f16_in,
                                                  const float* __restrict__ w_norm,
                                                  const uint8_t* __restrict__ w_down,
                                                  const uint8_t* __restrict__ w_up,
                                                  float* __restrict__ lo_silu,
                                                  float* __restrict__ inject_out,
                                                  float* __restrict__ mixed_out,
                                                  __half* __restrict__ mixed_f16_out,
                                                  uint32_t* __restrict__ grid_bar,
                                                  float eps,
                                                  bool has_inject) {
    using g4::quant::fdot2::f16x2;
    using g4::quant::fdot2::unpack_i8x16_f16x2;
    using g4::quant::fdot2::dot16_f16x2;
    constexpr bool kDownSoa = (DownKind == kHcQ8_0_SoaRL);
    constexpr bool kUpQ6K   = (UpKind == kHcQ6_K_Packed);
    constexpr bool kUpSoa   = (UpKind == kHcQ8_0_SoaRL);

    const int bid  = static_cast<int>(blockIdx.x); // 0..63
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE);
    }

    __shared__ float s_sq[2][4];
    __shared__ float s_inv_rms[4];
    if (wave < 2) {
        const float4 psq = dev_load_f4(partial_rms_sq_in + static_cast<size_t>(tid) * 4u);
        const float wsq0 = subwarp_reduce_sum<32>(psq.x);
        const float wsq1 = subwarp_reduce_sum<32>(psq.y);
        const float wsq2 = subwarp_reduce_sum<32>(psq.z);
        const float wsq3 = subwarp_reduce_sum<32>(psq.w);
        if (lane == 0) {
            s_sq[wave][0] = wsq0;
            s_sq[wave][1] = wsq1;
            s_sq[wave][2] = wsq2;
            s_sq[wave][3] = wsq3;
        }
    }

    // Phase 1 IMMEDIATELY: 4x-MLP specialized Q8_0 hc_down reading pre-inv_rms y_f16_in[4, 2048].
    const int sub2 = lane & 1;
    const int blk  = wave * 16 + (lane >> 1);
    const __half* yp = y_f16_in + static_cast<size_t>(blk) * 32u + static_cast<size_t>(sub2) * 16u;
    const uint4 y0 = *reinterpret_cast<const uint4*>(yp);
    const uint4 y1 = *reinterpret_cast<const uint4*>(yp + 8);

    constexpr size_t kDownRowBytes = 256u * sizeof(g4::quant::BlockQ8_0);
    const int r0 = bid * 4;
    const uint8_t* wr0 = w_down + static_cast<size_t>(r0) * kDownRowBytes;

    float wd0, wd1, wd2, wd3;
    uint4 w0, w1, w2, w3;
    dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wr0 + 0u * kDownRowBytes, 8192, blk, sub2, wd0, w0);
    dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wr0 + 1u * kDownRowBytes, 8192, blk, sub2, wd1, w1);
    dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wr0 + 2u * kDownRowBytes, 8192, blk, sub2, wd2, w2);
    dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wr0 + 3u * kDownRowBytes, 8192, blk, sub2, wd3, w3);

    auto dot_row = [&](uint4 wv, float wd) -> float {
        f16x2 wf[8];
        unpack_i8x16_f16x2(wv, wf);
        return subwarp_reduce_sum<32>(__fmul_rn(wd, dot16_f16x2(wf, y0, y1, 0.0f)));
    };
    const float a0 = dot_row(w0, wd0);
    const float a1 = dot_row(w1, wd1);
    const float a2 = dot_row(w2, wd2);
    const float a3 = dot_row(w3, wd3);

    __shared__ float s_down[4][16];
    if (lane == 0) {
        s_down[0][wave] = a0;
        s_down[1][wave] = a1;
        s_down[2][wave] = a2;
        s_down[3][wave] = a3;
    }
    __syncthreads();
    if (wave < 4) {
        const int c_l = (lane < 16) ? (lane >> 2) : 0;
        const float ir = rsqrtf((s_sq[0][c_l] + s_sq[1][c_l]) * (1.0f / 2048.0f) + eps);
        if (wave == 0 && (lane & 3) == 0 && lane < 16) {
            s_inv_rms[c_l] = ir;
        }
        float s = (lane < 16) ? (s_down[wave][lane] * ir) : 0.0f;
        s = subwarp_reduce_sum<16>(s);
        if (lane == 0) {
            lo_silu[r0 + wave] = dev_silu(0.25f * s);
            __threadfence();
        }
    }
    const int c_p0 = bid - 16;
    if (has_inject && c_p0 >= 0 && c_p0 < 4) {
        const uint8_t* wri = w_down + static_cast<size_t>(256 + c_p0) * kDownRowBytes;
        float wdi;
        uint4 wi;
        dev_load_q8_0_half_row<NonTemporal, kDownSoa>(wri, 8192, blk, sub2, wdi, wi);
        const float ai = dot_row(wi, wdi);
        __syncthreads();
        if (lane == 0) s_down[0][wave] = ai;
        __syncthreads();
        if (wave == 0) {
            const int c_l = (lane < 16) ? (lane >> 2) : 0;
            float s = (lane < 16) ? (s_down[0][lane] * s_inv_rms[c_l]) : 0.0f;
            s = subwarp_reduce_sum<16>(s);
            if (lane == 0) {
                inject_out[c_p0] = 0.25f * s;
                __threadfence();
            }
        }
    }

    // Hoist Phase-2 w_up streams c=3 and c=2 BEFORE single L2 barrier!
    const int row_in_wave = lane >> 4;
    const int dl          = wave * 2 + row_in_wave;
    const int d           = bid * 32 + dl;
    const int sub16       = lane & 15;
    const int ub          = sub16 >> 1;

    uint4 uw3{}, uw2{}, uw1{}, uw0{};
    float uwd3 = 0.0f, uwd2 = 0.0f, uwd1 = 0.0f, uwd0 = 0.0f;
    RawQ6K256 uq3{}, uq2{};
    constexpr size_t kUpRowBytesQ8 = 8u * sizeof(g4::quant::BlockQ8_0);
    constexpr size_t kUpStrBytesQ8 = 2048u * kUpRowBytesQ8;
    const uint8_t* uwr_q8 = w_up + static_cast<size_t>(d) * kUpRowBytesQ8;

    if constexpr (kUpQ6K) {
        uq3 = dev_load_q6k_256_packed_raw<NonTemporal>(w_up, 3 * 2048 + d, ub, sub2);
        uq2 = dev_load_q6k_256_packed_raw<NonTemporal>(w_up, 2 * 2048 + d, ub, sub2);
    } else {
        dev_load_q8_0_half_row<NonTemporal, kUpSoa>(uwr_q8 + 3u * kUpStrBytesQ8, 256, ub, sub2, uwd3, uw3);
        dev_load_q8_0_half_row<NonTemporal, kUpSoa>(uwr_q8 + 2u * kUpStrBytesQ8, 256, ub, sub2, uwd2, uw2);
    }

    // Single L2 barrier synchronizing lo_silu[0..255] across all 64 CTAs.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[1], 1u) + 1u;
        if (arr == 64u) {
            __atomic_store_n(&grid_bar[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[2], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[2], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    __shared__ uint4 s_lo_f16[2][16];
    if (tid < 32) {
        const float* lp = lo_silu + static_cast<size_t>(tid * 8);
        const uint2 h0  = dev_pack_f4_to_u2(dev_load_f4(lp + 0));
        const uint2 h1  = dev_pack_f4_to_u2(dev_load_f4(lp + 4));
        s_lo_f16[tid & 1][tid >> 1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }
    __syncthreads();

    RawQ6K256 uq1{}, uq0{};
    if constexpr (kUpQ6K) {
        uq1 = dev_load_q6k_256_packed_raw<NonTemporal>(w_up, 1 * 2048 + d, ub, sub2);
        uq0 = dev_load_q6k_256_packed_raw<NonTemporal>(w_up, 0 * 2048 + d, ub, sub2);
    } else {
        dev_load_q8_0_half_row<NonTemporal, kUpSoa>(uwr_q8 + 1u * kUpStrBytesQ8, 256, ub, sub2, uwd1, uw1);
        dev_load_q8_0_half_row<NonTemporal, kUpSoa>(uwr_q8 + 0u * kUpStrBytesQ8, 256, ub, sub2, uwd0, uw0);
    }

    const uint4 x0 = s_lo_f16[0][sub16];
    const uint4 x1 = s_lo_f16[1][sub16];
    float g3, g2, g1, g0;
    if constexpr (kUpQ6K) {
        f16x2 wf[8];
        dev_unpack_q6k_256_raw(uq3, ub, wf); g3 = subwarp_reduce_sum<16>(__fmul_rn(uq3.wd, dot16_f16x2(wf, x0, x1, 0.0f)));
        dev_unpack_q6k_256_raw(uq2, ub, wf); g2 = subwarp_reduce_sum<16>(__fmul_rn(uq2.wd, dot16_f16x2(wf, x0, x1, 0.0f)));
        dev_unpack_q6k_256_raw(uq1, ub, wf); g1 = subwarp_reduce_sum<16>(__fmul_rn(uq1.wd, dot16_f16x2(wf, x0, x1, 0.0f)));
        dev_unpack_q6k_256_raw(uq0, ub, wf); g0 = subwarp_reduce_sum<16>(__fmul_rn(uq0.wd, dot16_f16x2(wf, x0, x1, 0.0f)));
    } else {
        f16x2 wf[8];
        unpack_i8x16_f16x2(uw3, wf); g3 = subwarp_reduce_sum<16>(__fmul_rn(uwd3, dot16_f16x2(wf, x0, x1, 0.0f)));
        unpack_i8x16_f16x2(uw2, wf); g2 = subwarp_reduce_sum<16>(__fmul_rn(uwd2, dot16_f16x2(wf, x0, x1, 0.0f)));
        unpack_i8x16_f16x2(uw1, wf); g1 = subwarp_reduce_sum<16>(__fmul_rn(uwd1, dot16_f16x2(wf, x0, x1, 0.0f)));
        unpack_i8x16_f16x2(uw0, wf); g0 = subwarp_reduce_sum<16>(__fmul_rn(uwd0, dot16_f16x2(wf, x0, x1, 0.0f)));
    }

    if (sub16 == 0) {
        const float xn0 = (res_hc[0u * 2048u + d] * s_inv_rms[0]) * w_norm[0u * 2048u + d];
        const float xn1 = (res_hc[1u * 2048u + d] * s_inv_rms[1]) * w_norm[1u * 2048u + d];
        const float xn2 = (res_hc[2u * 2048u + d] * s_inv_rms[2]) * w_norm[2u * 2048u + d];
        const float xn3 = (res_hc[3u * 2048u + d] * s_inv_rms[3]) * w_norm[3u * 2048u + d];
        const float acc = __builtin_fmaf(xn0, dev_sigmoid(g0),
                          __builtin_fmaf(xn1, dev_sigmoid(g1),
                          __builtin_fmaf(xn2, dev_sigmoid(g2),
                                         xn3 * dev_sigmoid(g3))));
        const float out_val = 0.25f * acc;
        mixed_out[d] = out_val;
        if (mixed_f16_out != nullptr) {
            mixed_f16_out[d] = __float2half_rn(out_val);
        }
    }
}

// D5 Single-Pass TileB=16 Tiled f16_fdot2 hc_down_inject + (1/hc) scale + SiLU + inject split.
// Preserves IDENTICAL 16-wave (512T) reduction tree as 1-launch B=1..4 -> 0.0e+00 bit-exact parity!
// Grid: (rows, ceil(tokens / kTileB)), Block: 512 (16 waves).
template <int StaticTileB, bool NonTemporal>
__global__ __launch_bounds__(512)
void hc_down_inject_silu_f16_b_kernel(const uint8_t* __restrict__ w_down,
                                      const __half* __restrict__ xn_f16,
                                      float* __restrict__ lo_silu_out,
                                      float* __restrict__ inject_out,
                                      int rows,
                                      int num_blocks,
                                      int low_rank,
                                      int hc,
                                      int tokens,
                                      int down_kind) {
    using g4::quant::fdot2::f16x2;
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 16;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kTileB;
    if (t_base >= tokens) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5; // 0..15
    const int lane    = tid & 31;
    const int blk_off = wave * 16 + (lane >> 1);
    const int sub2    = lane & 1;
    const int cols    = num_blocks * 32;
    const bool has_min = (down_kind == kHcQ5_K_Packed) || (down_kind == kHcQ4_K_Packed);

    __shared__ float s_wave[kTileB][16];

    if (num_blocks == 256) {
        // Hoist weight load + q->f16x2 unpack ONCE outside the token tile loop!
        f16x2 wf[8];
        float wd, wm;
        dev_load_hc_f16x2<NonTemporal>(down_kind, w_down, rows, 8192, row, blk_off, sub2, wf, wd, wm);
        const size_t x_elem_off = static_cast<size_t>(blk_off) * 32u + static_cast<size_t>(sub2) * 16u;

        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                const __half* xp = xn_f16 + static_cast<size_t>(t) * 8192u + x_elem_off;
                const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
                const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
                const float wsum = subwarp_reduce_sum<32>(dev_dot_hc_f16x2(wf, x0, x1, wd, wm, has_min));
                if (lane == 0) s_wave[tl][wave] = wsum;
            }
        }
    } else {
        float acc[kTileB];
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) acc[tl] = 0.0f;

        for (int b = blk_off; b < num_blocks; b += 256) {
            f16x2 wf[8];
            float wd, wm;
            dev_load_hc_f16x2<NonTemporal>(down_kind, w_down, rows, cols, row, b, sub2, wf, wd, wm);
            const size_t x_elem_off = static_cast<size_t>(b) * 32u + static_cast<size_t>(sub2) * 16u;

            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const __half* xp = xn_f16 + static_cast<size_t>(t) * static_cast<size_t>(cols) + x_elem_off;
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
                    acc[tl] += dev_dot_hc_f16x2(wf, x0, x1, wd, wm, has_min);
                }
            }
        }
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                const float wsum = subwarp_reduce_sum<32>(acc[tl]);
                if (lane == 0) s_wave[tl][wave] = wsum;
            }
        }
    }
    __syncthreads();

    if (wave < kTileB) {
        const int t = t_base + wave;
        if (StaticTileB > 0 || t < tokens) {
            float sum = (lane < 16) ? s_wave[wave][lane] : 0.0f;
            sum = subwarp_reduce_sum<16>(sum);
            if (lane == 0) {
                const float scaled = (hc == 4) ? (0.25f * sum) : (sum / static_cast<float>(hc));
                if (row < low_rank) {
                    lo_silu_out[static_cast<size_t>(t) * static_cast<size_t>(low_rank) + row] = dev_silu(scaled);
                } else if (inject_out != nullptr) {
                    const int c = row - low_rank;
                    if (c < hc) {
                        inject_out[static_cast<size_t>(t) * static_cast<size_t>(hc) + c] = scaled;
                    }
                }
            }
        }
    }
}

// D5 Single-Pass TileB=16 Tiled f16_fdot2 hc_up + exact FP32 xn sigmoid mix + optional __half mixed_f16_out.
// Preserves IDENTICAL 16-lane reduction and c=3->2->1->0 FMA order as 1-launch B=1..4 -> 0.0e+00 parity!
// Grid: (d_model / 32, ceil(tokens / kTileB)), Block: 512 (16 waves).
template <bool UpIsBf16, bool NonTemporal, int StaticTileB>
__global__ __launch_bounds__(512)
void hc_up_sigmoid_mix_32d_f16_b_kernel(const uint8_t* __restrict__ w_up,
                                        const float* __restrict__ lo_silu,
                                        const float* __restrict__ xn,
                                        float* __restrict__ mixed_out,
                                        __half* __restrict__ mixed_f16_out,
                                        int d_model,
                                        int tokens,
                                        int up_kind) {
    using g4::quant::fdot2::f16x2;
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 16;
    const int t_base = static_cast<int>(blockIdx.y) * kTileB;
    if (t_base >= tokens) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5; // 0..15
    const int lane   = tid & 31;
    const int d_base = static_cast<int>(blockIdx.x) * 32;

    __shared__ float s_xn[kTileB][4][32];
    {
        constexpr int kTotalXn = kTileB * 4 * 32;
        for (int idx = tid; idx < kTotalXn; idx += 512) {
            const int tl = idx >> 7;
            const int c  = (idx >> 5) & 3;
            const int dl = idx & 31;
            const int t  = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                s_xn[tl][c][dl] = xn[(static_cast<size_t>(t) * 4u + static_cast<size_t>(c)) * static_cast<size_t>(d_model) +
                                     static_cast<size_t>(d_base + dl)];
            }
        }
    }

    const int row_in_wave = lane >> 4;
    const int dl          = wave * 2 + row_in_wave;
    const int d           = d_base + dl;
    const int sub16       = lane & 15;
    const int total_rows  = 4 * d_model;

    __shared__ float s_mix[kTileB][32];

    if constexpr (UpIsBf16) {
        __shared__ float s_lo_f32[kTileB][256];
        {
            constexpr int kTotalLo4 = kTileB * 64;
            for (int idx = tid; idx < kTotalLo4; idx += 512) {
                const int tl = idx >> 6;
                const int v4 = idx & 63;
                const int t  = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    dev_store_f4(&s_lo_f32[tl][v4 * 4],
                                 dev_load_f4(lo_silu + static_cast<size_t>(t) * 256u + static_cast<size_t>(v4 * 4)));
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int c = 3; c >= 0; --c) {
            const uint4* wp = reinterpret_cast<const uint4*>(
                w_up + (static_cast<size_t>(c) * static_cast<size_t>(d_model) + static_cast<size_t>(d)) * 512u) + sub16 * 2;
            const uint4 bf0 = dev_load_aligned_u4_nt<NonTemporal>(wp + 0);
            const uint4 bf1 = dev_load_aligned_u4_nt<NonTemporal>(wp + 1);
            #pragma unroll 1
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float* lp = &s_lo_f32[tl][sub16 * 16];
                    float acc = dev_dot4_bf16_u2_f4(make_uint2(bf0.x, bf0.y), dev_load_f4(lp + 0));
                    acc += dev_dot4_bf16_u2_f4(make_uint2(bf0.z, bf0.w), dev_load_f4(lp + 4));
                    acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.x, bf1.y), dev_load_f4(lp + 8));
                    acc += dev_dot4_bf16_u2_f4(make_uint2(bf1.z, bf1.w), dev_load_f4(lp + 12));
                    const float gc = subwarp_reduce_sum<16>(acc);
                    if (sub16 == 0) {
                        const float sig = dev_sigmoid(gc);
                        s_mix[tl][dl] = (c == 3) ? (s_xn[tl][3][dl] * sig)
                                                 : __builtin_fmaf(s_xn[tl][c][dl], sig, s_mix[tl][dl]);
                    }
                }
            }
        }
    } else {
        // Conflict-free LDS staging of lo_silu[t_base..t_base+kTileB-1, 0..255] -> FP16 [kTileB][2][16] uint4s!
        __shared__ uint4 s_lo_f16[kTileB][2][16];
        {
            constexpr int kTotalU4 = kTileB * 32;
            for (int idx = tid; idx < kTotalU4; idx += 512) {
                const int tl = idx >> 5;
                const int u  = idx & 31;
                const int t  = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float* lp = lo_silu + static_cast<size_t>(t) * 256u + static_cast<size_t>(u * 8);
                    const uint2 h0  = dev_pack_f4_to_u2(dev_load_f4(lp + 0));
                    const uint2 h1  = dev_pack_f4_to_u2(dev_load_f4(lp + 4));
                    s_lo_f16[tl][u & 1][u >> 1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
                }
            }
        }
        __syncthreads();

        const int ub   = sub16 >> 1;
        const int sub2 = sub16 & 1;
        const bool up_has_min = (up_kind == kHcQ5_K_Packed) || (up_kind == kHcQ4_K_Packed);

        #pragma unroll 1
        for (int c = 3; c >= 0; --c) {
            f16x2 wf[8];
            float wd, wm;
            dev_load_hc_f16x2<NonTemporal>(up_kind, w_up, total_rows, 256, c * d_model + d, ub, sub2, wf, wd, wm);

            #pragma unroll 4
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const uint4 x0 = s_lo_f16[tl][0][sub16];
                    const uint4 x1 = s_lo_f16[tl][1][sub16];
                    const float gc = subwarp_reduce_sum<16>(dev_dot_hc_f16x2(wf, x0, x1, wd, wm, up_has_min));
                    if (sub16 == 0) {
                        const float sig = dev_sigmoid(gc);
                        s_mix[tl][dl] = (c == 3) ? (s_xn[tl][3][dl] * sig)
                                                 : __builtin_fmaf(s_xn[tl][c][dl], sig, s_mix[tl][dl]);
                    }
                }
            }
        }
    }

    if (sub16 == 0) {
        #pragma unroll 1
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                const float out_val = 0.25f * s_mix[tl][dl];
                const size_t out_idx = static_cast<size_t>(t) * static_cast<size_t>(d_model) + static_cast<size_t>(d);
                mixed_out[out_idx] = out_val;
                if (mixed_f16_out != nullptr) {
                    mixed_f16_out[out_idx] = __float2half_rn(out_val);
                }
            }
        }
    }
}

// High-BW coalesced 1-pass Q8_0 hc_down_inject + (1/hc) scale + SiLU(lo) + inject split.
// 1 CTA per row (260 CTAs x 8 waves = 2,080 waves saturating all 96 CUs), 2 lanes/block uint4 loads!
// Grid: (rows, tokens), Block: 256 (8 waves/row -> only 2 loop iterations for K=8192!). Zero extra scratch!
template <bool NonTemporal = false, bool SoaWeights = false>
__global__ __launch_bounds__(256)
void hc_down_inject_silu_q8_0_1pass_kernel(const uint8_t* __restrict__ w_q8_0,
                                           const g4::quant::BlockQ8_1* __restrict__ xn_q8,
                                           float* __restrict__ lo_silu_out,
                                           float* __restrict__ inject_out,
                                           int rows,
                                           int num_blocks,
                                           int low_rank,
                                           int hc) {
    const int row  = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= rows) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int blk_off = wave * 16 + (lane >> 1); // 0..127 (128 blocks/iteration across 8 waves!)
    const int sub2    = lane & 1;

    const size_t row_bytes = static_cast<size_t>(num_blocks) * sizeof(g4::quant::BlockQ8_0);
    const uint8_t* w_row = w_q8_0 + static_cast<size_t>(row) * row_bytes;
    const g4::quant::BlockQ8_1* x_row = xn_q8 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks);

    float acc = 0.0f;
    for (int b = blk_off; b < num_blocks; b += 128) {
        float wd;
        uint4 w4;
        dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row, num_blocks * 32, b, sub2, wd, w4);

        const g4::quant::BlockQ8_1* xb = x_row + b;
        const float xd = dev_fp16_bits_to_f32(xb->d);
        const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);

        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
        acc = __builtin_fmaf(wd * xd, static_cast<float>(idot), acc);
    }

    acc = subwarp_reduce_sum<32>(acc);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();

    if (wave == 0) {
        float sum = (lane < 8) ? s_wave[lane] : 0.0f;
        sum = subwarp_reduce_sum<8>(sum);
        if (lane == 0) {
            const float scaled = sum / static_cast<float>(hc);
            if (row < low_rank) {
                lo_silu_out[static_cast<size_t>(t) * low_rank + row] = dev_silu(scaled);
            } else if (inject_out != nullptr) {
                const int c = row - low_rank;
                if (c < hc) {
                    inject_out[static_cast<size_t>(t) * hc + c] = scaled;
                }
            }
        }
    }
}

// High-BW coalesced Q8_0 hc_up + sigmoid + stream mean (+ optional BlockQ8_1 epilogue emit!).
// For hc == 4, low_rank == 256 (8 Q8_0 blocks/row = 272 B), d_model divisible by 32 (2048).
// Each CTA owns 32 contiguous d-columns (= 1 BlockQ8_1 block).
// Each wave32 processes 2 consecutive d-columns across all 4 streams using 128-bit uint4 loads,
// with each lane's constant half-block of quantized lo_silu cached in 5 VGPRs (0 LDS in inner loop!).
// Grid: (d_model / 32, tokens), Block: 512 (16 waves = 32 d-cols/CTA -> 1,024 waves total!).
template <bool NonTemporal = false, bool SoaWeights = false>
__global__ __launch_bounds__(512)
void hc_up_sigmoid_mix_q8_0_32d_kernel(const uint8_t* __restrict__ w_up_q8_0,
                                       const float* __restrict__ lo_silu,
                                       const float* __restrict__ xn,
                                       float* __restrict__ mixed_out,
                                       g4::quant::BlockQ8_1* __restrict__ mixed_q8_out,
                                       int d_model) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.y);
    const int d_base = static_cast<int>(blockIdx.x) * 32;

    // 1. First 64 threads quantize lo_silu[t, 0..255] into 8 LdsQ8_1 blocks (320 B LDS).
    __shared__ g4::quant::LdsQ8_1 s_lo[8];
    if (tid < 64) {
        const int b    = tid >> 3; // 0..7
        const int sub8 = tid & 7;  // 0..7
        const float* lo_t = lo_silu + static_cast<size_t>(t) * 256u;
        const float4 lv = dev_load_f4(lo_t + b * 32 + sub8 * 4);
        quant_sub8_f4_to_lds_q8_1(lv, sub8, &s_lo[b]);
    }
    __syncthreads();

    // 2. Cache lane's constant (blk, sub2) half-block of lo_silu into 5 VGPRs once!
    const int row_in_wave = lane >> 4;       // 0 or 1
    const int blk         = (lane >> 1) & 7; // 0..7
    const int sub2        = lane & 1;        // 0 or 1
    const float xd        = s_lo[blk].d;
    const uint4 x4        = dev_load_u4(s_lo[blk].qs + sub2 * 16);

    const int d = d_base + wave * 2 + row_in_wave;
    constexpr size_t kRowBytes = 8u * sizeof(g4::quant::BlockQ8_0); // 272 bytes
    const size_t stream_stride_bytes = static_cast<size_t>(d_model) * kRowBytes;
    const uint8_t* w_row = w_up_q8_0 + static_cast<size_t>(d) * kRowBytes;
    const float* xn_base = xn + static_cast<size_t>(t) * 4u * static_cast<size_t>(d_model) + d;

    // Preload all 4 streams' weights upfront (4x MLP) before subwarp reductions!
    float wd0, wd1, wd2, wd3;
    uint4 w0, w1, w2, w3;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 0u * stream_stride_bytes, 256, blk, sub2, wd0, w0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 1u * stream_stride_bytes, 256, blk, sub2, wd1, w1);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 2u * stream_stride_bytes, 256, blk, sub2, wd2, w2);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 3u * stream_stride_bytes, 256, blk, sub2, wd3, w3);

    auto dot_up = [&](uint4 wv, float wd) -> float {
        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(x4.w), idot);
        return subwarp_reduce_sum<16>((wd * xd) * static_cast<float>(idot));
    };

    const float g0 = dot_up(w0, wd0);
    const float g1 = dot_up(w1, wd1);
    const float g2 = dot_up(w2, wd2);
    const float g3 = dot_up(w3, wd3);

    __shared__ float s_mixed[32];
    if ((lane & 15) == 0) {
        const float mixed_acc =
            __builtin_fmaf(xn_base[0u * static_cast<size_t>(d_model)], dev_sigmoid(g0),
            __builtin_fmaf(xn_base[1u * static_cast<size_t>(d_model)], dev_sigmoid(g1),
            __builtin_fmaf(xn_base[2u * static_cast<size_t>(d_model)], dev_sigmoid(g2),
                           xn_base[3u * static_cast<size_t>(d_model)] * dev_sigmoid(g3))));
        const float out_val = 0.25f * mixed_acc;
        mixed_out[static_cast<size_t>(t) * static_cast<size_t>(d_model) + d] = out_val;
        if (mixed_q8_out != nullptr) {
            s_mixed[wave * 2 + row_in_wave] = out_val;
        }
    }
    if (mixed_q8_out != nullptr) {
        __syncthreads();
        if (tid < 8) {
            const float4 mv = dev_load_f4(s_mixed + tid * 4);
            quant_sub8_f4_to_q8_1(
                mv, tid,
                mixed_q8_out + static_cast<size_t>(t) * static_cast<size_t>(d_model >> 5) + blockIdx.x);
        }
    }
}

// High-CU-count variant when mixed_q8_out == nullptr (or d_model not multiple of 32):
// Grid: ((d_model + 7) / 8, tokens) = 256 CTAs x 128T = 1,024 waves across ALL 96 CUs!
template <bool NonTemporal = false, bool SoaWeights = false>
__global__ __launch_bounds__(128)
void hc_up_sigmoid_mix_q8_0_8d_kernel(const uint8_t* __restrict__ w_up_q8_0,
                                      const float* __restrict__ lo_silu,
                                      const float* __restrict__ xn,
                                      float* __restrict__ mixed_out,
                                      int d_model) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.y);

    __shared__ g4::quant::LdsQ8_1 s_lo[8];
    if (tid < 64) {
        const int b    = tid >> 3;
        const int sub8 = tid & 7;
        const float* lo_t = lo_silu + static_cast<size_t>(t) * 256u;
        const float4 lv = dev_load_f4(lo_t + b * 32 + sub8 * 4);
        quant_sub8_f4_to_lds_q8_1(lv, sub8, &s_lo[b]);
    }
    __syncthreads();

    const int row_in_wave = lane >> 4;
    const int d = static_cast<int>(blockIdx.x) * 8 + wave * 2 + row_in_wave;
    if (d >= d_model) return;

    const int blk  = (lane >> 1) & 7;
    const int sub2 = lane & 1;
    const float xd = s_lo[blk].d;
    const uint4 x4 = dev_load_u4(s_lo[blk].qs + sub2 * 16);

    constexpr size_t kRowBytes = 8u * sizeof(g4::quant::BlockQ8_0);
    const size_t stream_stride_bytes = static_cast<size_t>(d_model) * kRowBytes;
    const uint8_t* w_row = w_up_q8_0 + static_cast<size_t>(d) * kRowBytes;
    const float* xn_base = xn + static_cast<size_t>(t) * 4u * static_cast<size_t>(d_model) + d;

    float wd0, wd1, wd2, wd3;
    uint4 w0, w1, w2, w3;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 0u * stream_stride_bytes, 256, blk, sub2, wd0, w0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 1u * stream_stride_bytes, 256, blk, sub2, wd1, w1);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 2u * stream_stride_bytes, 256, blk, sub2, wd2, w2);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row + 3u * stream_stride_bytes, 256, blk, sub2, wd3, w3);

    auto dot_up = [&](uint4 wv, float wd) -> float {
        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(x4.w), idot);
        return subwarp_reduce_sum<16>((wd * xd) * static_cast<float>(idot));
    };

    const float g0 = dot_up(w0, wd0);
    const float g1 = dot_up(w1, wd1);
    const float g2 = dot_up(w2, wd2);
    const float g3 = dot_up(w3, wd3);

    if ((lane & 15) == 0) {
        const float mixed_acc =
            __builtin_fmaf(xn_base[0u * static_cast<size_t>(d_model)], dev_sigmoid(g0),
            __builtin_fmaf(xn_base[1u * static_cast<size_t>(d_model)], dev_sigmoid(g1),
            __builtin_fmaf(xn_base[2u * static_cast<size_t>(d_model)], dev_sigmoid(g2),
                           xn_base[3u * static_cast<size_t>(d_model)] * dev_sigmoid(g3))));
        mixed_out[static_cast<size_t>(t) * static_cast<size_t>(d_model) + d] = 0.25f * mixed_acc;
    }
}

__global__ __launch_bounds__(256)
void hc_scale_split_silu_kernel(const float* __restrict__ lo_inject,
                                float* __restrict__ lo_silu_out,
                                float* __restrict__ inject_out,
                                int tokens,
                                int low_rank,
                                int hc,
                                int src_stride) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * src_stride;
    if (tid >= total) return;
    const int t = tid / src_stride;
    const int r = tid - t * src_stride;
    const float scaled = lo_inject[tid] / static_cast<float>(hc);
    if (r < low_rank) {
        lo_silu_out[static_cast<size_t>(t) * low_rank + r] = dev_silu(scaled);
    } else if (inject_out != nullptr) {
        const int c = r - low_rank;
        if (c < hc) {
            inject_out[static_cast<size_t>(t) * hc + c] = scaled;
        }
    }
}

__global__ __launch_bounds__(256)
void hc_sigmoid_mix_kernel(const float* __restrict__ xn,
                           const float* __restrict__ gate,
                           float* __restrict__ mixed_out,
                           int tokens,
                           int hc,
                           int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;
    const size_t base = static_cast<size_t>(t) * hc * d_model + d;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = base + static_cast<size_t>(c) * d_model;
        sum += xn[idx] * dev_sigmoid(gate[idx]);
    }
    mixed_out[tid] = sum / static_cast<float>(hc);
}

template <bool HasSecond>
__global__ __launch_bounds__(256)
void hc_combine_inplace_vec4_kernel(float* __restrict__ res_hc,
                                    const float* __restrict__ block_out,
                                    const float* __restrict__ block_out2,
                                    const float* __restrict__ inject,
                                    int tokens,
                                    int hc,
                                    int d_vec4) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_vec4;
    if (tid >= total) return;
    const int t = tid / d_vec4;
    const int v = tid - t * d_vec4;

    float4 b = reinterpret_cast<const float4*>(block_out)[tid];
    if constexpr (HasSecond) {
        const float4 b2 = reinterpret_cast<const float4*>(block_out2)[tid];
        b.x += b2.x; b.y += b2.y; b.z += b2.z; b.w += b2.w;
    }
    const float* inj_t = inject + static_cast<size_t>(t) * hc;
    float4* res_base = reinterpret_cast<float4*>(res_hc) +
                       static_cast<size_t>(t) * hc * d_vec4 + v;

    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * dev_sigmoid(inj_t[c]);
        float4 r = res_base[static_cast<size_t>(c) * d_vec4];
        r.x = __builtin_fmaf(b.x, w, r.x);
        r.y = __builtin_fmaf(b.y, w, r.y);
        r.z = __builtin_fmaf(b.z, w, r.z);
        r.w = __builtin_fmaf(b.w, w, r.w);
        res_base[static_cast<size_t>(c) * d_vec4] = r;
    }
}

template <bool HasSecond>
__global__ __launch_bounds__(256)
void hc_combine_inplace_scalar_kernel(float* __restrict__ res_hc,
                                      const float* __restrict__ block_out,
                                      const float* __restrict__ block_out2,
                                      const float* __restrict__ inject,
                                      int tokens,
                                      int hc,
                                      int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;
    float b = block_out[tid];
    if constexpr (HasSecond) {
        b += block_out2[tid];
    }
    const float* inj_t = inject + static_cast<size_t>(t) * hc;
    float* res_base = res_hc + static_cast<size_t>(t) * hc * d_model + d;
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * dev_sigmoid(inj_t[c]);
        res_base[static_cast<size_t>(c) * d_model] = __builtin_fmaf(b, w, res_base[static_cast<size_t>(c) * d_model]);
    }
}

// ============================================================================
// Phase 5B Ultra-Prefill FP16-X Hyper-Connections Kernels
// ============================================================================

// Exact FP32 grouped RMSNorm over d_model == 2048 -> coalesced FP16 xn_f16 [T, hc*2048].
// Grid: (hc, tokens), Block: 256 (8 waves of 32; 2 coalesced float4 loads + 2 uint2 FP16 stores/thread).
__global__ __launch_bounds__(256)
void hc_grouped_rmsnorm_f16_2048_kernel(const float* __restrict__ res_hc,
                                        const float* __restrict__ w_norm,
                                        __half* __restrict__ xn_f16_out,
                                        int hc,
                                        float eps) {
    const int c    = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)) * 2048u;
    const float* x_ptr = res_hc + stream_off;
    const float* w_ptr = w_norm + static_cast<size_t>(c) * 2048u;
    __half* y_ptr      = xn_f16_out + stream_off;

    const int o0 = tid * 4;
    const int o1 = (tid + 256) * 4;

    const float4 x0 = dev_load_f4(x_ptr + o0);
    const float4 x1 = dev_load_f4(x_ptr + o1);

    const float sq0 = subwarp_reduce_sum<32>(x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w);
    const float sq1 = subwarp_reduce_sum<32>(x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    const float sq  = sq0 + sq1;

    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = __shfl(subwarp_reduce_sum<8>(total_sq), 0, 32);
    const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);

    const float4 w0 = dev_load_f4(w_ptr + o0);
    const float4 w1 = dev_load_f4(w_ptr + o1);
    const float4 v0 = make_float4(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y,
                                  x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w);
    const float4 v1 = make_float4(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y,
                                  x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w);

    dev_store_u2(y_ptr + o0, dev_pack_f4_to_u2(v0));
    dev_store_u2(y_ptr + o1, dev_pack_f4_to_u2(v1));
}

__global__ __launch_bounds__(256)
void hc_grouped_rmsnorm_f16_generic_kernel(const float* __restrict__ res_hc,
                                           const float* __restrict__ w_norm,
                                           __half* __restrict__ xn_f16_out,
                                           int hc,
                                           int d_model,
                                           float eps) {
    const int c    = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)) *
                              static_cast<size_t>(d_model);
    const float* x_ptr = res_hc + stream_off;
    const float* w_ptr = w_norm + static_cast<size_t>(c) * static_cast<size_t>(d_model);
    __half* y_ptr      = xn_f16_out + stream_off;

    float sq = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        const float v = x_ptr[d];
        sq += v * v;
    }
    sq = subwarp_reduce_sum<32>(sq);
    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = __shfl(subwarp_reduce_sum<8>(total_sq), 0, 32);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(d_model) + eps);

    for (int d = tid; d < d_model; d += 256) {
        y_ptr[d] = __float2half(x_ptr[d] * inv_rms * w_ptr[d]);
    }
}

// Fused HC residual combine (+ optional block_out2) + exact FP32 grouped RMSNorm -> FP16 xn_f16.
// Grid: (hc, tokens), Block: 256 (4 consecutive stream CTAs share block_out[t] in L2 with zero serial barrier!).
template <bool HasSecond>
__global__ __launch_bounds__(256)
void hc_combine_and_norm_f16_2048_kernel(float* __restrict__ res_hc,
                                         const float* __restrict__ block_out,
                                         const float* __restrict__ block_out2,
                                         const float* __restrict__ inject,
                                         const float* __restrict__ next_w_norm,
                                         __half* __restrict__ next_xn_f16_out,
                                         int hc,
                                         float eps) {
    const int c    = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)) * 2048u;
    float* r_ptr        = res_hc + stream_off;
    const float* bo_ptr = block_out + static_cast<size_t>(t) * 2048u;
    const float* bo2_ptr = HasSecond ? (block_out2 + static_cast<size_t>(t) * 2048u) : nullptr;
    const float* w_ptr  = next_w_norm + static_cast<size_t>(c) * 2048u;
    __half* y_ptr       = next_xn_f16_out + stream_off;

    const float w_inj = 2.0f * dev_sigmoid_fast(inject[static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)]);

    const int o0 = tid * 4;
    const int o1 = (tid + 256) * 4;

    float4 x0  = dev_load_f4(r_ptr + o0);
    float4 x1  = dev_load_f4(r_ptr + o1);
    float4 bo0 = dev_load_f4(bo_ptr + o0);
    float4 bo1 = dev_load_f4(bo_ptr + o1);
    if constexpr (HasSecond) {
        const float4 b20 = dev_load_f4(bo2_ptr + o0);
        const float4 b21 = dev_load_f4(bo2_ptr + o1);
        bo0.x += b20.x; bo0.y += b20.y; bo0.z += b20.z; bo0.w += b20.w;
        bo1.x += b21.x; bo1.y += b21.y; bo1.z += b21.z; bo1.w += b21.w;
    }

    x0.x = __builtin_fmaf(bo0.x, w_inj, x0.x);
    x0.y = __builtin_fmaf(bo0.y, w_inj, x0.y);
    x0.z = __builtin_fmaf(bo0.z, w_inj, x0.z);
    x0.w = __builtin_fmaf(bo0.w, w_inj, x0.w);
    x1.x = __builtin_fmaf(bo1.x, w_inj, x1.x);
    x1.y = __builtin_fmaf(bo1.y, w_inj, x1.y);
    x1.z = __builtin_fmaf(bo1.z, w_inj, x1.z);
    x1.w = __builtin_fmaf(bo1.w, w_inj, x1.w);

    dev_store_f4(r_ptr + o0, x0);
    dev_store_f4(r_ptr + o1, x1);

    const float sq0 = subwarp_reduce_sum<32>(x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w);
    const float sq1 = subwarp_reduce_sum<32>(x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    const float sq  = sq0 + sq1;

    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = __shfl(subwarp_reduce_sum<8>(total_sq), 0, 32);
    const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);

    const float4 w0 = dev_load_f4(w_ptr + o0);
    const float4 w1 = dev_load_f4(w_ptr + o1);
    const float4 v0 = make_float4(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y,
                                  x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w);
    const float4 v1 = make_float4(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y,
                                  x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w);

    dev_store_u2(y_ptr + o0, dev_pack_f4_to_u2(v0));
    dev_store_u2(y_ptr + o1, dev_pack_f4_to_u2(v1));
}

// Vectorized 0.25x scale + SiLU(lo) -> FP16 lo_f16 [T, 256] + optional inject [T, 4].
// Grid: (tokens), Block: 64 (2 waves of 32 = 256 elements as 64 float4s).
template <bool HasInject>
__global__ __launch_bounds__(64)
void hc_silu_scale_to_f16_256_kernel(const float* __restrict__ lo_inject,
                                     __half* __restrict__ lo_f16_out,
                                     float* __restrict__ inject_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    constexpr size_t kSrcStride = HasInject ? 260u : 256u;

    const float* src = lo_inject + static_cast<size_t>(t) * kSrcStride;
    __half* dst      = lo_f16_out + static_cast<size_t>(t) * 256u;

    const float4 v = dev_load_f4(src + tid * 4);
    const float4 s = make_float4(dev_silu(0.25f * v.x), dev_silu(0.25f * v.y),
                                 dev_silu(0.25f * v.z), dev_silu(0.25f * v.w));
    dev_store_u2(dst + tid * 4, dev_pack_f4_to_u2(s));

    if constexpr (HasInject) {
        if (tid == 0) {
            const float4 inj = dev_load_f4(src + 256u);
            dev_store_f4(inject_out + static_cast<size_t>(t) * 4u,
                         make_float4(0.25f * inj.x, 0.25f * inj.y, 0.25f * inj.z, 0.25f * inj.w));
        }
    }
}

__global__ __launch_bounds__(256)
void hc_silu_scale_to_f16_generic_kernel(const float* __restrict__ lo_inject,
                                         __half* __restrict__ lo_f16_out,
                                         float* __restrict__ inject_out,
                                         int tokens,
                                         int low_rank,
                                         int hc,
                                         int src_stride) {
    const int tid   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * src_stride;
    if (tid >= total) return;
    const int t = tid / src_stride;
    const int r = tid - t * src_stride;
    const float scaled = lo_inject[tid] / static_cast<float>(hc);
    if (r < low_rank) {
        lo_f16_out[static_cast<size_t>(t) * static_cast<size_t>(low_rank) + r] = __float2half(dev_silu(scaled));
    } else if (inject_out != nullptr) {
        const int c = r - low_rank;
        if (c < hc) {
            inject_out[static_cast<size_t>(t) * static_cast<size_t>(hc) + c] = scaled;
        }
    }
}

// Vectorized FP16-X sigmoid gate + stream mean -> FP32 mixed_out + optional FP16 mixed_f16_opt.
// Supports both FP32 gate and FP16 gate inputs via GateT template.
// Grid: ((d_vec4 + 255) / 256, tokens), Block: 256 (zero integer division, 100% coalesced).
template <typename GateT, int HcConst>
__global__ __launch_bounds__(256)
void hc_sigmoid_mix_f16_vec4_kernel(const __half* __restrict__ xn_f16,
                                    const GateT* __restrict__ gate,
                                    float* __restrict__ mixed_f32_out,
                                    __half* __restrict__ mixed_f16_opt,
                                    int hc_dyn,
                                    int d_model) {
    const int v4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int d  = v4 * 4;
    if (d >= d_model) return;
    const int t  = static_cast<int>(blockIdx.y);
    const int hc = (HcConst > 0) ? HcConst : hc_dyn;

    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(hc) * static_cast<size_t>(d_model) +
                        static_cast<size_t>(d);
    const size_t stride = static_cast<size_t>(d_model);

    auto load_gate4 = [&](size_t idx) -> float4 {
        if constexpr (std::is_same_v<GateT, __half>) {
            return dev_unpack_u2_to_f4(dev_load_u2(gate + idx));
        } else {
            return dev_load_f4(gate + idx);
        }
    };

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (HcConst == 4) {
        const uint2 xh0 = dev_load_u2(xn_f16 + base + 0u * stride);
        const uint2 xh1 = dev_load_u2(xn_f16 + base + 1u * stride);
        const uint2 xh2 = dev_load_u2(xn_f16 + base + 2u * stride);
        const uint2 xh3 = dev_load_u2(xn_f16 + base + 3u * stride);
        const float4 g0 = load_gate4(base + 0u * stride);
        const float4 g1 = load_gate4(base + 1u * stride);
        const float4 g2 = load_gate4(base + 2u * stride);
        const float4 g3 = load_gate4(base + 3u * stride);

        const float4 x0 = dev_unpack_u2_to_f4(xh0);
        const float4 x1 = dev_unpack_u2_to_f4(xh1);
        const float4 x2 = dev_unpack_u2_to_f4(xh2);
        const float4 x3 = dev_unpack_u2_to_f4(xh3);

        sum.x = 0.25f * __builtin_fmaf(x0.x, dev_sigmoid_fast(g0.x),
                        __builtin_fmaf(x1.x, dev_sigmoid_fast(g1.x),
                        __builtin_fmaf(x2.x, dev_sigmoid_fast(g2.x), x3.x * dev_sigmoid_fast(g3.x))));
        sum.y = 0.25f * __builtin_fmaf(x0.y, dev_sigmoid_fast(g0.y),
                        __builtin_fmaf(x1.y, dev_sigmoid_fast(g1.y),
                        __builtin_fmaf(x2.y, dev_sigmoid_fast(g2.y), x3.y * dev_sigmoid_fast(g3.y))));
        sum.z = 0.25f * __builtin_fmaf(x0.z, dev_sigmoid_fast(g0.z),
                        __builtin_fmaf(x1.z, dev_sigmoid_fast(g1.z),
                        __builtin_fmaf(x2.z, dev_sigmoid_fast(g2.z), x3.z * dev_sigmoid_fast(g3.z))));
        sum.w = 0.25f * __builtin_fmaf(x0.w, dev_sigmoid_fast(g0.w),
                        __builtin_fmaf(x1.w, dev_sigmoid_fast(g1.w),
                        __builtin_fmaf(x2.w, dev_sigmoid_fast(g2.w), x3.w * dev_sigmoid_fast(g3.w))));
    } else {
        for (int c = 0; c < hc; ++c) {
            const size_t idx = base + static_cast<size_t>(c) * stride;
            const float4 xv = dev_unpack_u2_to_f4(dev_load_u2(xn_f16 + idx));
            const float4 gv = load_gate4(idx);
            sum.x = __builtin_fmaf(xv.x, dev_sigmoid_fast(gv.x), sum.x);
            sum.y = __builtin_fmaf(xv.y, dev_sigmoid_fast(gv.y), sum.y);
            sum.z = __builtin_fmaf(xv.z, dev_sigmoid_fast(gv.z), sum.z);
            sum.w = __builtin_fmaf(xv.w, dev_sigmoid_fast(gv.w), sum.w);
        }
        const float inv_hc = 1.0f / static_cast<float>(hc);
        sum.x *= inv_hc;
        sum.y *= inv_hc;
        sum.z *= inv_hc;
        sum.w *= inv_hc;
    }

    const size_t out_idx = static_cast<size_t>(t) * stride + static_cast<size_t>(d);
    if (mixed_f32_out != nullptr) {
        dev_store_f4(mixed_f32_out + out_idx, sum);
    }
    if (mixed_f16_opt != nullptr) {
        dev_store_u2(mixed_f16_opt + out_idx, dev_pack_f4_to_u2(sum));
    }
}

template <typename GateT>
__global__ __launch_bounds__(256)
void hc_sigmoid_mix_f16_scalar_kernel(const __half* __restrict__ xn_f16,
                                      const GateT* __restrict__ gate,
                                      float* __restrict__ mixed_f32_out,
                                      __half* __restrict__ mixed_f16_opt,
                                      int tokens,
                                      int hc,
                                      int d_model) {
    const int tid   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;
    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(hc) * static_cast<size_t>(d_model) +
                        static_cast<size_t>(d);
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = base + static_cast<size_t>(c) * static_cast<size_t>(d_model);
        const float xv = __half2float(xn_f16[idx]);
        float gv;
        if constexpr (std::is_same_v<GateT, __half>) {
            gv = __half2float(gate[idx]);
        } else {
            gv = gate[idx];
        }
        sum = __builtin_fmaf(xv, dev_sigmoid(gv), sum);
    }
    const float out_val = sum / static_cast<float>(hc);
    if (mixed_f32_out != nullptr) {
        mixed_f32_out[tid] = out_val;
    }
    if (mixed_f16_opt != nullptr) {
        mixed_f16_opt[tid] = __float2half(out_val);
    }
}

// ============================================================================
// 2. Layer-1 PLE GPU Kernels
// ============================================================================

// Phase 5A: 1-CTA (256T) coherent host-mapped spin-wait + coalesced FP32 load.
// Polls mailbox->ready_seq (wrap-safe) or mailbox->abort_flag with system-scope acquire,
// then loads 2048 FP32 (8192 B, 2 float4s per thread) with system-scope loads into d_ple_emb_out.
__global__ __launch_bounds__(256)
void ple_wait_and_load_f32_kernel(PleCoherentMailbox* __restrict__ mailbox,
                                  float* __restrict__ d_ple_emb_out) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ uint32_t s_aborted;

    if (tid == 0) {
        const uint32_t expected =
            __hip_atomic_load(&mailbox->expected_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint32_t rec =
            __hip_atomic_load(&mailbox->record_stall, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t t0 = rec ? static_cast<uint64_t>(wall_clock64()) : 0ull;

        uint32_t aborted = 0u;
        while (true) {
            const uint32_t r =
                __hip_atomic_load(&mailbox->ready_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (static_cast<int32_t>(r - expected) >= 0) {
                break;
            }
            const uint32_t ab =
                __hip_atomic_load(&mailbox->abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (ab != 0u) {
                aborted = 1u;
                break;
            }
            __builtin_amdgcn_s_sleep(2);
        }

        if (rec) {
            const uint64_t t1 = static_cast<uint64_t>(wall_clock64());
            __hip_atomic_store(&mailbox->stall_cycles, t1 - t0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (aborted != 0u) {
            __hip_atomic_store(&mailbox->aborted_observed, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        s_aborted = aborted;
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    const bool aborted = (s_aborted != 0u);
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!aborted) {
        // Coalesced 128-bit loads: 256 threads x 32 B = 8192 B (2048 FP32) in 2 transactions/thread.
        // mailbox is allocated with hipHostMallocMapped | hipHostMallocCoherent (uncached system memory).
        o0 = dev_load_f4(mailbox->emb_f32 + tid * 8);
        o1 = dev_load_f4(mailbox->emb_f32 + tid * 8 + 4);
    }
    dev_store_f4(d_ple_emb_out + tid * 8, o0);
    dev_store_f4(d_ple_emb_out + tid * 8 + 4, o1);
}

// Fused PLE gate + conv RMSNorm for d_model == 2048 (8 floats/thread in scalar regs).
// Grid: (hc, tokens), Block: 256 (8 waves of 32).
__global__ __launch_bounds__(256)
void ple_gate_and_conv_norm_2048_kernel(const float* __restrict__ key_proj,
                                        const float* __restrict__ val_proj,
                                        const float* __restrict__ res_hc,
                                        const float* __restrict__ w_norm_key,
                                        const float* __restrict__ w_norm_query,
                                        const float* __restrict__ w_norm_conv,
                                        float* __restrict__ gated_out,
                                        float* __restrict__ normed_out,
                                        int hc,
                                        float eps) {
    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * 2048u;
    const size_t w_off = static_cast<size_t>(c) * 2048u;
    const float* k_ptr = key_proj + stream_off;
    const float* q_ptr = res_hc + stream_off;
    const float* v_ptr = val_proj + static_cast<size_t>(t) * 2048u;

    const int i0 = tid;
    const int i1 = tid + 256;
    const int i2 = tid + 512;
    const int i3 = tid + 768;
    const int i4 = tid + 1024;
    const int i5 = tid + 1280;
    const int i6 = tid + 1536;
    const int i7 = tid + 1792;

    const float k0 = k_ptr[i0], k1 = k_ptr[i1], k2 = k_ptr[i2], k3 = k_ptr[i3];
    const float k4 = k_ptr[i4], k5 = k_ptr[i5], k6 = k_ptr[i6], k7 = k_ptr[i7];
    const float q0 = q_ptr[i0], q1 = q_ptr[i1], q2 = q_ptr[i2], q3 = q_ptr[i3];
    const float q4 = q_ptr[i4], q5 = q_ptr[i5], q6 = q_ptr[i6], q7 = q_ptr[i7];

    float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3 +
                 k4 * k4 + k5 * k5 + k6 * k6 + k7 * k7;
    float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 +
                 q4 * q4 + q5 * q5 + q6 * q6 + q7 * q7;

    k_sq = subwarp_reduce_sum<32>(k_sq);
    q_sq = subwarp_reduce_sum<32>(q_sq);

    __shared__ float s_k[8];
    __shared__ float s_q[8];
    __shared__ float s_dot[8];
    __shared__ float s_g[8];
    if (lane == 0) {
        s_k[wave] = k_sq;
        s_q[wave] = q_sq;
    }
    __syncthreads();

    float tk = (lane < 8) ? s_k[lane] : 0.0f;
    float tq = (lane < 8) ? s_q[lane] : 0.0f;
    tk = __shfl(subwarp_reduce_sum<8>(tk), 0, 32);
    tq = __shfl(subwarp_reduce_sum<8>(tq), 0, 32);

    const float inv_k = rsqrtf(tk * (1.0f / 2048.0f) + eps);
    const float inv_q = rsqrtf(tq * (1.0f / 2048.0f) + eps);

    const float* wk = w_norm_key + w_off;
    const float* wq = w_norm_query + w_off;
    const float scale_kq = inv_k * inv_q;

    float dot = (k0 * wk[i0] * q0 * wq[i0] + k1 * wk[i1] * q1 * wq[i1] +
                 k2 * wk[i2] * q2 * wq[i2] + k3 * wk[i3] * q3 * wq[i3] +
                 k4 * wk[i4] * q4 * wq[i4] + k5 * wk[i5] * q5 * wq[i5] +
                 k6 * wk[i6] * q6 * wq[i6] + k7 * wk[i7] * q7 * wq[i7]) * scale_kq;

    dot = subwarp_reduce_sum<32>(dot);
    if (lane == 0) s_dot[wave] = dot;
    __syncthreads();

    float s_raw = (lane < 8) ? s_dot[lane] : 0.0f;
    s_raw = __shfl(subwarp_reduce_sum<8>(s_raw), 0, 32);
    const float s = s_raw * rsqrtf(2048.0f);
    // Exact match to ggml_sgn(s) * sqrt(clamp(|s|, 1e-6, inf)) (qwen4exp.cpp:1441-1442).
    const float sgn_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float gate = dev_sigmoid(sgn_s * sqrtf(fmaxf(fabsf(s), 1e-6f)));

    const float g0 = v_ptr[i0] * gate;
    const float g1 = v_ptr[i1] * gate;
    const float g2 = v_ptr[i2] * gate;
    const float g3 = v_ptr[i3] * gate;
    const float g4 = v_ptr[i4] * gate;
    const float g5 = v_ptr[i5] * gate;
    const float g6 = v_ptr[i6] * gate;
    const float g7 = v_ptr[i7] * gate;

    float* g_ptr = gated_out + stream_off;
    g_ptr[i0] = g0; g_ptr[i1] = g1; g_ptr[i2] = g2; g_ptr[i3] = g3;
    g_ptr[i4] = g4; g_ptr[i5] = g5; g_ptr[i6] = g6; g_ptr[i7] = g7;

    float g_sq = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3 +
                 g4 * g4 + g5 * g5 + g6 * g6 + g7 * g7;
    g_sq = subwarp_reduce_sum<32>(g_sq);
    if (lane == 0) s_g[wave] = g_sq;
    __syncthreads();

    float tg = (lane < 8) ? s_g[lane] : 0.0f;
    tg = __shfl(subwarp_reduce_sum<8>(tg), 0, 32);
    const float inv_g = rsqrtf(tg * (1.0f / 2048.0f) + eps);

    const float* wc = w_norm_conv + w_off;
    float* n_ptr = normed_out + stream_off;
    n_ptr[i0] = g0 * inv_g * wc[i0];
    n_ptr[i1] = g1 * inv_g * wc[i1];
    n_ptr[i2] = g2 * inv_g * wc[i2];
    n_ptr[i3] = g3 * inv_g * wc[i3];
    n_ptr[i4] = g4 * inv_g * wc[i4];
    n_ptr[i5] = g5 * inv_g * wc[i5];
    n_ptr[i6] = g6 * inv_g * wc[i6];
    n_ptr[i7] = g7 * inv_g * wc[i7];
}

__global__ __launch_bounds__(256)
void ple_gate_and_conv_norm_generic_kernel(const float* __restrict__ key_proj,
                                           const float* __restrict__ val_proj,
                                           const float* __restrict__ res_hc,
                                           const float* __restrict__ w_norm_key,
                                           const float* __restrict__ w_norm_query,
                                           const float* __restrict__ w_norm_conv,
                                           float* __restrict__ gated_out,
                                           float* __restrict__ normed_out,
                                           int hc,
                                           int d_model,
                                           float eps) {
    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * static_cast<size_t>(d_model);
    const size_t w_off = static_cast<size_t>(c) * static_cast<size_t>(d_model);
    const float* k_ptr = key_proj + stream_off;
    const float* q_ptr = res_hc + stream_off;
    const float* v_ptr = val_proj + static_cast<size_t>(t) * static_cast<size_t>(d_model);

    float k_sq = 0.0f;
    float q_sq = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        const float kv = k_ptr[d];
        const float qv = q_ptr[d];
        k_sq += kv * kv;
        q_sq += qv * qv;
    }
    k_sq = subwarp_reduce_sum<32>(k_sq);
    q_sq = subwarp_reduce_sum<32>(q_sq);
    __shared__ float s_k[8];
    __shared__ float s_q[8];
    __shared__ float s_dot[8];
    __shared__ float s_g[8];
    if (lane == 0) {
        s_k[wave] = k_sq;
        s_q[wave] = q_sq;
    }
    __syncthreads();

    const float tk = __shfl(subwarp_reduce_sum<8>((lane < 8) ? s_k[lane] : 0.0f), 0, 32);
    const float tq = __shfl(subwarp_reduce_sum<8>((lane < 8) ? s_q[lane] : 0.0f), 0, 32);
    const float inv_k = rsqrtf(tk / static_cast<float>(d_model) + eps);
    const float inv_q = rsqrtf(tq / static_cast<float>(d_model) + eps);

    const float* wk = w_norm_key + w_off;
    const float* wq = w_norm_query + w_off;
    float dot = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        dot += (k_ptr[d] * inv_k * wk[d]) * (q_ptr[d] * inv_q * wq[d]);
    }
    dot = subwarp_reduce_sum<32>(dot);
    if (lane == 0) s_dot[wave] = dot;
    __syncthreads();

    const float s_raw = __shfl(subwarp_reduce_sum<8>((lane < 8) ? s_dot[lane] : 0.0f), 0, 32);
    const float s = s_raw * rsqrtf(static_cast<float>(d_model));
    const float sgn_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float gate = dev_sigmoid(sgn_s * sqrtf(fmaxf(fabsf(s), 1e-6f)));

    float* g_ptr = gated_out + stream_off;
    float g_sq = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        const float gv = v_ptr[d] * gate;
        g_ptr[d] = gv;
        g_sq += gv * gv;
    }
    g_sq = subwarp_reduce_sum<32>(g_sq);
    if (lane == 0) s_g[wave] = g_sq;
    __syncthreads();

    const float tg = __shfl(subwarp_reduce_sum<8>((lane < 8) ? s_g[lane] : 0.0f), 0, 32);
    const float inv_g = rsqrtf(tg / static_cast<float>(d_model) + eps);
    const float* wc = w_norm_conv + w_off;
    float* n_ptr = normed_out + stream_off;
    for (int d = tid; d < d_model; d += 256) {
        n_ptr[d] = g_ptr[d] * inv_g * wc[d];
    }
}

// Depthwise causal dilated 1D conv (kernel=4, dilation=3, history=9) + SiLU + res_hc add.
// Uses 9 static scalar registers (h0..h8) with compile-time shift for guaranteed 0 VGPR spills.
// Grid: ((channels + 255) / 256), Block: 256.
template <bool WriteBackState = true>
__global__ __launch_bounds__(256)
void ple_dilated_conv1d_silu_add_kernel(const float* __restrict__ normed,
                                        const float* __restrict__ gated,
                                        const uint16_t* __restrict__ ple_conv1d_f16,
                                        float* __restrict__ conv_state,
                                        float* __restrict__ res_hc_inplace,
                                        int tokens,
                                        int channels) {
    const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= channels) return;

    const size_t cs = static_cast<size_t>(channels);
    const uint16_t* w_ptr = ple_conv1d_f16 + static_cast<size_t>(ch) * 4u;
    const float w0 = dev_fp16_bits_to_f32(w_ptr[0]); // tap t-9
    const float w1 = dev_fp16_bits_to_f32(w_ptr[1]); // tap t-6
    const float w2 = dev_fp16_bits_to_f32(w_ptr[2]); // tap t-3
    const float w3 = dev_fp16_bits_to_f32(w_ptr[3]); // tap t

    // Load 9-token chronological history [slot 0 = t-9 .. slot 8 = t-1].
    float h0 = conv_state[0u * cs + ch];
    float h1 = conv_state[1u * cs + ch];
    float h2 = conv_state[2u * cs + ch];
    float h3 = conv_state[3u * cs + ch];
    float h4 = conv_state[4u * cs + ch];
    float h5 = conv_state[5u * cs + ch];
    float h6 = conv_state[6u * cs + ch];
    float h7 = conv_state[7u * cs + ch];
    float h8 = conv_state[8u * cs + ch];

    for (int t = 0; t < tokens; ++t) {
        const size_t idx = static_cast<size_t>(t) * cs + ch;
        const float x_cur = normed[idx];
        const float conv = w0 * h0 + w1 * h3 + w2 * h6 + w3 * x_cur;
        res_hc_inplace[idx] += gated[idx] + dev_silu(conv);

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = x_cur;
    }

    if constexpr (WriteBackState) {
        conv_state[0u * cs + ch] = h0;
        conv_state[1u * cs + ch] = h1;
        conv_state[2u * cs + ch] = h2;
        conv_state[3u * cs + ch] = h3;
        conv_state[4u * cs + ch] = h4;
        conv_state[5u * cs + ch] = h5;
        conv_state[6u * cs + ch] = h6;
        conv_state[7u * cs + ch] = h7;
        conv_state[8u * cs + ch] = h8;
    }
}

// Deferred commit of PLE 9-token conv_state by n = d_n_accept[0] steps (1..8).
// Grid: ((channels + 255) / 256), Block: 256.
__global__ __launch_bounds__(256)
void ple_conv_state_commit_device_kernel(const float* __restrict__ normed,
                                         float* __restrict__ conv_state,
                                         const int32_t* __restrict__ d_n_accept,
                                         int channels) {
    const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= channels) return;
    const int n = d_n_accept[0];
    if (n <= 0) return;

    const size_t cs = static_cast<size_t>(channels);
    float h0 = conv_state[0u * cs + ch];
    float h1 = conv_state[1u * cs + ch];
    float h2 = conv_state[2u * cs + ch];
    float h3 = conv_state[3u * cs + ch];
    float h4 = conv_state[4u * cs + ch];
    float h5 = conv_state[5u * cs + ch];
    float h6 = conv_state[6u * cs + ch];
    float h7 = conv_state[7u * cs + ch];
    float h8 = conv_state[8u * cs + ch];

    for (int t = 0; t < n; ++t) {
        const float x_cur = normed[static_cast<size_t>(t) * cs + ch];
        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = x_cur;
    }

    conv_state[0u * cs + ch] = h0;
    conv_state[1u * cs + ch] = h1;
    conv_state[2u * cs + ch] = h2;
    conv_state[3u * cs + ch] = h3;
    conv_state[4u * cs + ch] = h4;
    conv_state[5u * cs + ch] = h5;
    conv_state[6u * cs + ch] = h6;
    conv_state[7u * cs + ch] = h7;
    conv_state[8u * cs + ch] = h8;
}

// Multi-session batched PLE dilated conv1d + SiLU + res_hc add (T=1 decode or T>1 read-only verify).
// Grid: ((channels + 255) / 256, n_seqs), Block: 256.
template <bool WriteBackState>
__global__ __launch_bounds__(256)
void ple_dilated_conv1d_silu_add_batch_sessions_kernel(const float* __restrict__ normed,
                                                       const float* __restrict__ gated,
                                                       const uint16_t* __restrict__ ple_conv1d_f16,
                                                       float* __restrict__ conv_state_base,
                                                       size_t conv_session_stride_floats,
                                                       const uint32_t* __restrict__ d_sess_ids,
                                                       float* __restrict__ res_hc_inplace,
                                                       int tokens_per_seq,
                                                       int channels) {
    const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= channels) return;
    const int seq = static_cast<int>(blockIdx.y);
    const uint32_t sid = d_sess_ids[seq];

    const size_t cs = static_cast<size_t>(channels);
    const uint16_t* w_ptr = ple_conv1d_f16 + static_cast<size_t>(ch) * 4u;
    const float w0 = dev_fp16_bits_to_f32(w_ptr[0]);
    const float w1 = dev_fp16_bits_to_f32(w_ptr[1]);
    const float w2 = dev_fp16_bits_to_f32(w_ptr[2]);
    const float w3 = dev_fp16_bits_to_f32(w_ptr[3]);

    float* conv_state = conv_state_base + static_cast<size_t>(sid) * conv_session_stride_floats;
    float h0 = conv_state[0u * cs + ch];
    float h1 = conv_state[1u * cs + ch];
    float h2 = conv_state[2u * cs + ch];
    float h3 = conv_state[3u * cs + ch];
    float h4 = conv_state[4u * cs + ch];
    float h5 = conv_state[5u * cs + ch];
    float h6 = conv_state[6u * cs + ch];
    float h7 = conv_state[7u * cs + ch];
    float h8 = conv_state[8u * cs + ch];

    const size_t seq_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens_per_seq);
    for (int t = 0; t < tokens_per_seq; ++t) {
        const size_t idx = (seq_base + static_cast<size_t>(t)) * cs + static_cast<size_t>(ch);
        const float x_cur = normed[idx];
        const float conv = w0 * h0 + w1 * h3 + w2 * h6 + w3 * x_cur;
        res_hc_inplace[idx] += gated[idx] + dev_silu(conv);

        h0 = h1; h1 = h2; h2 = h3;
        h3 = h4; h4 = h5; h5 = h6;
        h6 = h7; h7 = h8; h8 = x_cur;
    }

    if constexpr (WriteBackState) {
        conv_state[0u * cs + ch] = h0;
        conv_state[1u * cs + ch] = h1;
        conv_state[2u * cs + ch] = h2;
        conv_state[3u * cs + ch] = h3;
        conv_state[4u * cs + ch] = h4;
        conv_state[5u * cs + ch] = h5;
        conv_state[6u * cs + ch] = h6;
        conv_state[7u * cs + ch] = h7;
        conv_state[8u * cs + ch] = h8;
    }
}

// Multi-session deferred commit of PLE 9-token conv_state by per-session n = d_n_accept[seq] (in 1..16).
// Grid: ((channels + 255) / 256, n_seqs), Block: 256.
__global__ __launch_bounds__(256)
void ple_conv_state_commit_device_batch_sessions_kernel(const float* __restrict__ normed,
                                                        float* __restrict__ conv_state_base,
                                                        size_t conv_session_stride_floats,
                                                        const uint32_t* __restrict__ d_sess_ids,
                                                        const int32_t* __restrict__ d_n_accept,
                                                        int tokens_per_seq,
                                                        int channels) {
    const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= channels) return;
    const int seq = static_cast<int>(blockIdx.y);
    int n = d_n_accept[seq];
    if (n <= 0) return;
    if (n > tokens_per_seq) n = tokens_per_seq;

    const uint32_t sid = d_sess_ids[seq];
    const size_t cs = static_cast<size_t>(channels);
    float* conv_state = conv_state_base + static_cast<size_t>(sid) * conv_session_stride_floats;

    float h0 = conv_state[0u * cs + ch];
    float h1 = conv_state[1u * cs + ch];
    float h2 = conv_state[2u * cs + ch];
    float h3 = conv_state[3u * cs + ch];
    float h4 = conv_state[4u * cs + ch];
    float h5 = conv_state[5u * cs + ch];
    float h6 = conv_state[6u * cs + ch];
    float h7 = conv_state[7u * cs + ch];
    float h8 = conv_state[8u * cs + ch];

    const size_t seq_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens_per_seq);
    for (int t = 0; t < n; ++t) {
        const float x_cur = normed[(seq_base + static_cast<size_t>(t)) * cs + static_cast<size_t>(ch)];
        h0 = h1; h1 = h2; h2 = h3;
        h3 = h4; h4 = h5; h5 = h6;
        h6 = h7; h7 = h8; h8 = x_cur;
    }

    conv_state[0u * cs + ch] = h0;
    conv_state[1u * cs + ch] = h1;
    conv_state[2u * cs + ch] = h2;
    conv_state[3u * cs + ch] = h3;
    conv_state[4u * cs + ch] = h4;
    conv_state[5u * cs + ch] = h5;
    conv_state[6u * cs + ch] = h6;
    conv_state[7u * cs + ch] = h7;
    conv_state[8u * cs + ch] = h8;
}

// Multi-session read-only tree verify PLE dilated conv1d (kernel=4, dilation=3, history=9) + SiLU + res_hc add.
// Precomputes wave-uniform dilated tap indices (-9, -6, -3) in LDS by walking d_parent, keeping
// 100% coalesced channel loads and zero dynamic register indexing (0 VGPR spills).
// Grid: ((channels + 255) / 256, n_seqs), Block: 256.
template <bool UseSessIds>
__global__ __launch_bounds__(256)
void ple_dilated_conv1d_silu_add_verify_tree_kernel(const float* __restrict__ normed,
                                                    const float* __restrict__ gated,
                                                    const uint16_t* __restrict__ ple_conv1d_f16,
                                                    const float* __restrict__ conv_state_base,
                                                    size_t conv_session_stride_floats,
                                                    const uint32_t* __restrict__ d_sess_ids,
                                                    const int32_t* __restrict__ d_parent,
                                                    int tree_stride,
                                                    float* __restrict__ res_hc_inplace,
                                                    int tokens_per_seq,
                                                    int channels) {
    const int tid = static_cast<int>(threadIdx.x);
    const int seq = static_cast<int>(blockIdx.y);

    __shared__ int32_t s_parent[kTreeVerifyMaxNodes];
    __shared__ int32_t s_tap0[kTreeVerifyMaxNodes]; // t - 9
    __shared__ int32_t s_tap1[kTreeVerifyMaxNodes]; // t - 6
    __shared__ int32_t s_tap2[kTreeVerifyMaxNodes]; // t - 3

    if (tid < tokens_per_seq) {
        s_parent[tid] = d_parent[static_cast<size_t>(seq) * static_cast<size_t>(tree_stride) +
                                 static_cast<size_t>(tid)];
    }
    __syncthreads();

    if (tid < tokens_per_seq) {
        auto step_back = [&](int cur) -> int {
            return (cur >= 0) ? s_parent[cur] : (cur - 1);
        };
        const int m1 = step_back(tid);
        const int m2 = step_back(m1);
        const int m3 = step_back(m2);
        const int m4 = step_back(m3);
        const int m5 = step_back(m4);
        const int m6 = step_back(m5);
        const int m7 = step_back(m6);
        const int m8 = step_back(m7);
        const int m9 = step_back(m8);
        s_tap2[tid] = m3;
        s_tap1[tid] = m6;
        s_tap0[tid] = m9;
    }
    __syncthreads();

    const int ch = static_cast<int>(blockIdx.x) * 256 + tid;
    if (ch >= channels) return;

    const size_t sid = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);
    const size_t cs  = static_cast<size_t>(channels);
    const size_t ch_sz = static_cast<size_t>(ch);

    const uint16_t* w_ptr = ple_conv1d_f16 + ch_sz * 4u;
    const float w0 = dev_fp16_bits_to_f32(w_ptr[0]); // tap t-9
    const float w1 = dev_fp16_bits_to_f32(w_ptr[1]); // tap t-6
    const float w2 = dev_fp16_bits_to_f32(w_ptr[2]); // tap t-3
    const float w3 = dev_fp16_bits_to_f32(w_ptr[3]); // tap t

    const float* conv_state = conv_state_base + sid * conv_session_stride_floats;
    const size_t seq_base   = static_cast<size_t>(seq) * static_cast<size_t>(tokens_per_seq);

    auto load_tap = [&](int src) -> float {
        if (src < 0) {
            return conv_state[static_cast<size_t>(kPleConvHistory + src) * cs + ch_sz];
        }
        return normed[(seq_base + static_cast<size_t>(src)) * cs + ch_sz];
    };

    for (int t = 0; t < tokens_per_seq; ++t) {
        const float x0 = load_tap(s_tap0[t]);
        const float x1 = load_tap(s_tap1[t]);
        const float x2 = load_tap(s_tap2[t]);
        const size_t idx = (seq_base + static_cast<size_t>(t)) * cs + ch_sz;
        const float x_cur = normed[idx];
        const float conv  = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x_cur;
        res_hc_inplace[idx] += gated[idx] + dev_silu(conv);
    }
}

// Multi-session HIP-Graph-safe deferred commit of PLE 9-token conv_state along each session's
// winning accepted path d_accept_nodes[seq * accept_stride + 0 .. d_n_accept[seq] - 1].
// Performs exactly 9 coalesced loads into scalar registers before 9 coalesced stores (zero WAR).
// Grid: ((channels + 255) / 256, n_seqs), Block: 256.
template <bool UseSessIds>
__global__ __launch_bounds__(256)
void ple_conv_state_commit_device_tree_kernel(const float* __restrict__ normed,
                                              float* __restrict__ conv_state_base,
                                              size_t conv_session_stride_floats,
                                              const uint32_t* __restrict__ d_sess_ids,
                                              const int32_t* __restrict__ d_accept_nodes,
                                              int accept_stride,
                                              const int32_t* __restrict__ d_n_accept,
                                              int tokens_per_seq,
                                              int channels) {
    const int seq = static_cast<int>(blockIdx.y);
    int n = d_n_accept[seq];
    if (n <= 0) return;
    if (n > tokens_per_seq) n = tokens_per_seq;
    if (n > accept_stride)  n = accept_stride;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_src[kPleConvHistory];
    if (tid < kPleConvHistory) {
        const int rel = n - kPleConvHistory + tid;
        s_src[tid] = (rel < 0)
                         ? rel
                         : d_accept_nodes[static_cast<size_t>(seq) * static_cast<size_t>(accept_stride) +
                                          static_cast<size_t>(rel)];
    }
    __syncthreads();

    const int ch = static_cast<int>(blockIdx.x) * 256 + tid;
    if (ch >= channels) return;

    const size_t sid      = UseSessIds ? static_cast<size_t>(d_sess_ids[seq]) : static_cast<size_t>(seq);
    const size_t cs       = static_cast<size_t>(channels);
    const size_t ch_sz    = static_cast<size_t>(ch);
    float* conv_state     = conv_state_base + sid * conv_session_stride_floats;
    const size_t seq_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens_per_seq);

    auto load_slot = [&](int slot) -> float {
        const int src = s_src[slot];
        if (src < 0) {
            return conv_state[static_cast<size_t>(kPleConvHistory + src) * cs + ch_sz];
        }
        return normed[(seq_base + static_cast<size_t>(src)) * cs + ch_sz];
    };

    const float r0 = load_slot(0);
    const float r1 = load_slot(1);
    const float r2 = load_slot(2);
    const float r3 = load_slot(3);
    const float r4 = load_slot(4);
    const float r5 = load_slot(5);
    const float r6 = load_slot(6);
    const float r7 = load_slot(7);
    const float r8 = load_slot(8);

    conv_state[0u * cs + ch_sz] = r0;
    conv_state[1u * cs + ch_sz] = r1;
    conv_state[2u * cs + ch_sz] = r2;
    conv_state[3u * cs + ch_sz] = r3;
    conv_state[4u * cs + ch_sz] = r4;
    conv_state[5u * cs + ch_sz] = r5;
    conv_state[6u * cs + ch_sz] = r6;
    conv_state[7u * cs + ch_sz] = r7;
    conv_state[8u * cs + ch_sz] = r8;
}

inline bool hc_can_fuse_down(int tokens,
                             g4::quant::QuantBlas* blas,
                             g4::quant::GemvActMode mode,
                             const g4::quant::TensorRef& w_down,
                             const g4::quant::BlockQ8_1* xn_q8,
                             int hc_dim) noexcept {
    return ((tokens == 1) || (tokens <= 32 && blas == nullptr)) &&
           (mode == g4::quant::GemvActMode::q8_1_dp4a) &&
           (classify_hc_down_kind(w_down) != kHcUnsupported) &&
           (xn_q8 != nullptr) &&
           ((hc_dim % 32) == 0);
}

} // namespace

// ============================================================================
// Public Hyper-Connections Launchers
// ============================================================================

void hc_init_from_embed(const float* embed,
                        float* res_hc,
                        int tokens,
                        int hc,
                        int d_model,
                        hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    const int total = tokens * d_model;
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(hc_init_from_embed_kernel, dim3(blocks), dim3(256), 0, stream,
                       embed, res_hc, tokens, hc, d_model);
    hip_check(hipGetLastError(), "hc_init_from_embed");
}

void hc_grouped_rmsnorm(const float* res_hc,
                        const float* w_norm,
                        float* xn_out,
                        g4::quant::BlockQ8_1* xn_q8_out,
                        int tokens,
                        int hc,
                        int d_model,
                        float eps,
                        hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (d_model == 2048) {
        hipLaunchKernelGGL(hc_grouped_rmsnorm_2048_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           res_hc, w_norm, xn_out, xn_q8_out, hc, eps);
        hip_check(hipGetLastError(), "hc_grouped_rmsnorm_2048");
    } else {
        hipLaunchKernelGGL(hc_grouped_rmsnorm_generic_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           res_hc, w_norm, xn_out, hc, d_model, eps);
        hip_check(hipGetLastError(), "hc_grouped_rmsnorm_generic");
        if (xn_q8_out != nullptr) {
            g4::quant::quant_q8_1_vec(xn_out, xn_q8_out, tokens, hc * d_model, stream);
        }
    }
}

void hc_scale_split_silu(const float* lo_inject,
                         float* lo_silu_out,
                         float* inject_out,
                         int tokens,
                         int low_rank,
                         int hc,
                         hipStream_t stream) {
    if (tokens <= 0 || low_rank <= 0 || hc <= 0) return;
    const int src_stride = (inject_out != nullptr) ? (low_rank + hc) : low_rank;
    const int total = tokens * src_stride;
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(hc_scale_split_silu_kernel, dim3(blocks), dim3(256), 0, stream,
                       lo_inject, lo_silu_out, inject_out, tokens, low_rank, hc, src_stride);
    hip_check(hipGetLastError(), "hc_scale_split_silu");
}

void hc_sigmoid_mix(const float* xn,
                    const float* gate,
                    float* mixed_out,
                    int tokens,
                    int hc,
                    int d_model,
                    hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    const int total = tokens * d_model;
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(hc_sigmoid_mix_kernel, dim3(blocks), dim3(256), 0, stream,
                       xn, gate, mixed_out, tokens, hc, d_model);
    hip_check(hipGetLastError(), "hc_sigmoid_mix");
}

void hc_mix_from_norm_forward(const g4::quant::TensorRef& w_down_or_down_inject,
                              const g4::quant::TensorRef& w_up,
                              float* mixed_out,
                              float* inject_out,
                              const HcMixScratch& scratch,
                              int tokens,
                              int hc,
                              int d_model,
                              int low_rank,
                              hipStream_t stream,
                              g4::quant::QuantBlas* blas,
                              g4::quant::GemvActMode mode,
                              g4::quant::BlockQ8_1* mixed_q8_out,
                              bool non_temporal,
                              const float* deferred_inv_rms_opt) {
    if (tokens <= 0) return;
    const int hc_dim = hc * d_model;
    const int expected_down_rows = (inject_out != nullptr) ? (low_rank + hc) : low_rank;
    if (w_down_or_down_inject.rows != expected_down_rows || w_down_or_down_inject.cols != hc_dim) {
        throw std::invalid_argument("hc_mix_from_norm_forward: w_down shape mismatch");
    }
    if (w_up.rows != hc_dim || w_up.cols != low_rank) {
        throw std::invalid_argument("hc_mix_from_norm_forward: w_up shape mismatch");
    }

    const bool use_fused_b = (tokens == 1) || (tokens <= 32 && blas == nullptr);
    const int down_kind = classify_hc_down_kind(w_down_or_down_inject);
    const int up_kind   = classify_hc_up_kind(w_up);

    const bool can_fuse_down =
        hc_can_fuse_down(tokens, blas, mode, w_down_or_down_inject, scratch.xn_q8, hc_dim);

    const bool can_fuse_up =
        use_fused_b &&
        (mode == g4::quant::GemvActMode::q8_1_dp4a) &&
        (up_kind != kHcUnsupported) &&
        (hc == 4) &&
        (low_rank == 256) &&
        ((d_model % 32 == 0) || (w_up.dtype == g4::quant::GgmlType::Q8_0));

    // Down (+ inject) projection + 1/hc scale + SiLU(lo) + inject split.
    // Always uses 16-wave 512T reduction tree across B=1..32 for bit-exact parity with 1-launch HC!
    if (can_fuse_down) {
        const int num_blocks = hc_dim / 32;
        const bool use_def = (deferred_inv_rms_opt != nullptr && hc == 4 && num_blocks == 256 &&
                              !hc_kind_has_min(down_kind));
        const int tile_b = (tokens == 1) ? 1 : ((tokens == 2) ? 2 : ((tokens == 4) ? 4 : 8));
        const unsigned grid_y = static_cast<unsigned>((tokens + tile_b - 1) / tile_b);
        const bool eff_nt = non_temporal && (grid_y == 1u);

        auto launch_down_gen = [&]<int TB, bool NT, bool DEF>() {
            hipLaunchKernelGGL((hc_down_inject_silu_gen_b_kernel<TB, NT, DEF>),
                               dim3(static_cast<unsigned>(w_down_or_down_inject.rows), grid_y),
                               dim3(512u), 0, stream,
                               w_down_or_down_inject.expert_ptr(0),
                               scratch.xn_q8,
                               deferred_inv_rms_opt,
                               scratch.lo_silu,
                               inject_out,
                               w_down_or_down_inject.rows,
                               num_blocks,
                               low_rank,
                               hc,
                               tokens,
                               down_kind);
        };
        auto dispatch_down_nt_def = [&]<int TB>() {
            if (use_def) {
                if (eff_nt) launch_down_gen.template operator()<TB, true, true>();
                else        launch_down_gen.template operator()<TB, false, true>();
            } else {
                if (eff_nt) launch_down_gen.template operator()<TB, true, false>();
                else        launch_down_gen.template operator()<TB, false, false>();
            }
        };
        if (tokens == 1)               dispatch_down_nt_def.template operator()<1>();
        else if (tokens == 2)          dispatch_down_nt_def.template operator()<2>();
        else if (tokens == 4)          dispatch_down_nt_def.template operator()<4>();
        else if ((tokens % 8) == 0)    dispatch_down_nt_def.template operator()<8>();
        else                           dispatch_down_nt_def.template operator()<0>();
        hip_check(hipGetLastError(), "hc_down_inject_silu_gen_b");
    } else {
        if (blas != nullptr && tokens > 4) {
            blas->enqueue(w_down_or_down_inject, scratch.xn, scratch.lo_inject, tokens, stream);
        } else {
            g4::quant::quant_gemv_decode(w_down_or_down_inject, scratch.xn, scratch.lo_inject,
                                         tokens, stream, /*add_residual=*/false, mode);
        }
        hc_scale_split_silu(scratch.lo_inject, scratch.lo_silu, inject_out,
                            tokens, low_rank, hc, stream);
    }

    // Up projection + sigmoid + stream mean (+ optional BlockQ8_1 epilogue emit).
    if (can_fuse_up) {
        if ((d_model % 32) == 0) {
            const bool up_bf16 = (up_kind == kHcBf16);
            const int tile_b = (tokens == 1) ? 1 : ((tokens == 2) ? 2 : 4);
            const unsigned grid_y = static_cast<unsigned>((tokens + tile_b - 1) / tile_b);
            const bool eff_nt = non_temporal && (grid_y == 1u);

            auto launch_up_gen = [&]<bool BF16, bool NT, int TB>() {
                hipLaunchKernelGGL((hc_up_sigmoid_mix_32d_gen_b_kernel<BF16, NT, TB>),
                                   dim3(static_cast<unsigned>(d_model / 32), grid_y),
                                   dim3(512u), 0, stream,
                                   w_up.expert_ptr(0),
                                   scratch.lo_silu,
                                   scratch.xn,
                                   mixed_out,
                                   mixed_q8_out,
                                   d_model,
                                   tokens,
                                   up_kind);
            };
            auto dispatch_up_tb = [&]<bool BF16, bool NT>() {
                if (tokens == 1)               launch_up_gen.template operator()<BF16, NT, 1>();
                else if (tokens == 2)          launch_up_gen.template operator()<BF16, NT, 2>();
                else if ((tokens % 4) == 0)    launch_up_gen.template operator()<BF16, NT, 4>();
                else                           launch_up_gen.template operator()<BF16, NT, 0>();
            };
            if (up_bf16) {
                if (eff_nt) dispatch_up_tb.template operator()<true, true>();
                else        dispatch_up_tb.template operator()<true, false>();
            } else {
                if (eff_nt) dispatch_up_tb.template operator()<false, true>();
                else        dispatch_up_tb.template operator()<false, false>();
            }
            hip_check(hipGetLastError(), "hc_up_sigmoid_mix_32d_gen_b");
        } else {
            const bool up_soa = w_up.is_soa && g4::quant::soa_q8_0_is_row_local(low_rank);
            const int blocks_x = (d_model + 7) / 8;
            auto launch_up8 = [&]<bool NT, bool SOA>() {
                hipLaunchKernelGGL((hc_up_sigmoid_mix_q8_0_8d_kernel<NT, SOA>),
                                   dim3(static_cast<unsigned>(blocks_x), static_cast<unsigned>(tokens)),
                                   dim3(128), 0, stream,
                                   w_up.expert_ptr(0),
                                   scratch.lo_silu,
                                   scratch.xn,
                                   mixed_out,
                                   d_model);
            };
            if (non_temporal) {
                if (up_soa) launch_up8.template operator()<true, true>();
                else        launch_up8.template operator()<true, false>();
            } else {
                if (up_soa) launch_up8.template operator()<false, true>();
                else        launch_up8.template operator()<false, false>();
            }
            hip_check(hipGetLastError(), "hc_up_sigmoid_mix_q8_0_8d");
            if (mixed_q8_out != nullptr) {
                g4::quant::quant_q8_1_vec(mixed_out, mixed_q8_out, tokens, d_model, stream);
            }
        }
    } else {
        if (blas != nullptr && tokens > 4) {
            blas->enqueue(w_up, scratch.lo_silu, scratch.gate, tokens, stream);
        } else {
            g4::quant::quant_gemv_decode(w_up, scratch.lo_silu, scratch.gate,
                                         tokens, stream, /*add_residual=*/false, mode);
        }
        hc_sigmoid_mix(scratch.xn, scratch.gate, mixed_out, tokens, hc, d_model, stream);
        if (mixed_q8_out != nullptr) {
            g4::quant::quant_q8_1_vec(mixed_out, mixed_q8_out, tokens, d_model, stream);
        }
    }
}

void hc_mix_forward(const float* res_hc,
                    const float* w_norm,
                    const g4::quant::TensorRef& w_down_or_down_inject,
                    const g4::quant::TensorRef& w_up,
                    float* mixed_out,
                    float* inject_out,
                    const HcMixScratch& scratch,
                    int tokens,
                    int hc,
                    int d_model,
                    int low_rank,
                    float eps,
                    hipStream_t stream,
                    g4::quant::QuantBlas* blas,
                    g4::quant::GemvActMode mode,
                    g4::quant::BlockQ8_1* mixed_q8_out,
                    bool non_temporal) {
    if (tokens <= 0) return;
    const int hc_dim = hc * d_model;
    const bool can_fuse_down =
        hc_can_fuse_down(tokens, blas, mode, w_down_or_down_inject, scratch.xn_q8, hc_dim);

    hc_grouped_rmsnorm(res_hc, w_norm, scratch.xn,
                       can_fuse_down ? scratch.xn_q8 : nullptr,
                       tokens, hc, d_model, eps, stream);

    hc_mix_from_norm_forward(w_down_or_down_inject, w_up, mixed_out, inject_out,
                             scratch, tokens, hc, d_model, low_rank,
                             stream, blas, mode, mixed_q8_out, non_temporal);
}

void hc_combine_inplace(float* res_hc,
                        const float* block_out,
                        const float* inject,
                        int tokens,
                        int hc,
                        int d_model,
                        hipStream_t stream,
                        const float* block_out2_opt) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    const bool aligned_vec4 =
        ((d_model & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(res_hc) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(block_out) & 15u) == 0u) &&
        (block_out2_opt == nullptr || (reinterpret_cast<uintptr_t>(block_out2_opt) & 15u) == 0u);
    if (aligned_vec4) {
        const int d_vec4 = d_model >> 2;
        const int total = tokens * d_vec4;
        const int blocks = (total + 255) / 256;
        if (block_out2_opt != nullptr) {
            hipLaunchKernelGGL((hc_combine_inplace_vec4_kernel<true>), dim3(blocks), dim3(256), 0, stream,
                               res_hc, block_out, block_out2_opt, inject, tokens, hc, d_vec4);
        } else {
            hipLaunchKernelGGL((hc_combine_inplace_vec4_kernel<false>), dim3(blocks), dim3(256), 0, stream,
                               res_hc, block_out, nullptr, inject, tokens, hc, d_vec4);
        }
        hip_check(hipGetLastError(), "hc_combine_inplace_vec4");
    } else {
        const int total = tokens * d_model;
        const int blocks = (total + 255) / 256;
        if (block_out2_opt != nullptr) {
            hipLaunchKernelGGL((hc_combine_inplace_scalar_kernel<true>), dim3(blocks), dim3(256), 0, stream,
                               res_hc, block_out, block_out2_opt, inject, tokens, hc, d_model);
        } else {
            hipLaunchKernelGGL((hc_combine_inplace_scalar_kernel<false>), dim3(blocks), dim3(256), 0, stream,
                               res_hc, block_out, nullptr, inject, tokens, hc, d_model);
        }
        hip_check(hipGetLastError(), "hc_combine_inplace_scalar");
    }
}

void hc_combine_and_norm_q8_1(float* res_hc_inplace,
                              const float* block_out,
                              const float* inject,
                              const float* next_w_norm,
                              float* next_xn_out,
                              g4::quant::BlockQ8_1* next_xn_q8_out,
                              int tokens,
                              int hc,
                              int d_model,
                              float eps,
                              hipStream_t stream,
                              const float* block_out2_opt,
                              float* deferred_inv_rms_out_opt) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (d_model == 2048) {
        const bool use_def = (deferred_inv_rms_out_opt != nullptr && next_xn_q8_out != nullptr && hc == 4);
        if (use_def) {
            if (block_out2_opt != nullptr) {
                hipLaunchKernelGGL((hc_combine_and_norm_2048_kernel<true, true>),
                                   dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                                   dim3(256), 0, stream,
                                   res_hc_inplace, block_out, block_out2_opt, inject, next_w_norm,
                                   next_xn_out, next_xn_q8_out, deferred_inv_rms_out_opt, hc, eps);
            } else {
                hipLaunchKernelGGL((hc_combine_and_norm_2048_kernel<false, true>),
                                   dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                                   dim3(256), 0, stream,
                                   res_hc_inplace, block_out, nullptr, inject, next_w_norm,
                                   next_xn_out, next_xn_q8_out, deferred_inv_rms_out_opt, hc, eps);
            }
        } else {
            if (block_out2_opt != nullptr) {
                hipLaunchKernelGGL((hc_combine_and_norm_2048_kernel<true, false>),
                                   dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                                   dim3(256), 0, stream,
                                   res_hc_inplace, block_out, block_out2_opt, inject, next_w_norm,
                                   next_xn_out, next_xn_q8_out, nullptr, hc, eps);
            } else {
                hipLaunchKernelGGL((hc_combine_and_norm_2048_kernel<false, false>),
                                   dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                                   dim3(256), 0, stream,
                                   res_hc_inplace, block_out, nullptr, inject, next_w_norm,
                                   next_xn_out, next_xn_q8_out, nullptr, hc, eps);
            }
        }
        hip_check(hipGetLastError(), "hc_combine_and_norm_2048");
    } else {
        hc_combine_inplace(res_hc_inplace, block_out, inject, tokens, hc, d_model, stream, block_out2_opt);
        hc_grouped_rmsnorm(res_hc_inplace, next_w_norm, next_xn_out, next_xn_q8_out,
                           tokens, hc, d_model, eps, stream);
    }
}

void hc_combine_norm_mix_decode_q8_0(float* res_hc_inplace,
                                     const float* block_out_opt,
                                     const float* block_out2_opt,
                                     const float* inject_in_opt,
                                     const float* w_norm,
                                     const g4::quant::TensorRef& w_down_or_down_inject,
                                     const g4::quant::TensorRef& w_up,
                                     float* mixed_out,
                                     float* inject_out,
                                     const HcMixScratch& scratch,
                                     uint32_t* grid_bar,
                                     int tokens,
                                     int hc,
                                     int d_model,
                                     int low_rank,
                                     float eps,
                                     hipStream_t stream,
                                     g4::quant::QuantBlas* blas,
                                     g4::quant::GemvActMode mode,
                                     g4::quant::BlockQ8_1* mixed_q8_out,
                                     bool non_temporal) {
    if (tokens <= 0) return;
    const bool has_combine = (block_out_opt != nullptr);
    const bool has_bo2     = has_combine && (block_out2_opt != nullptr);
    const bool has_inject  = (inject_out != nullptr);
    const int expected_down_rows = has_inject ? (low_rank + hc) : low_rank;
    const int hc_dim = hc * d_model;
    if (w_down_or_down_inject.rows != expected_down_rows || w_down_or_down_inject.cols != hc_dim) {
        throw std::invalid_argument("hc_combine_norm_mix_decode_q8_0: w_down shape mismatch");
    }
    if (w_up.rows != hc_dim || w_up.cols != low_rank) {
        throw std::invalid_argument("hc_combine_norm_mix_decode_q8_0: w_up shape mismatch");
    }

    const int down_kind = classify_hc_down_kind(w_down_or_down_inject);
    const int up_kind   = classify_hc_up_kind(w_up);

    const bool can_1launch_base =
        (hc == 4) &&
        (d_model == 2048) &&
        (low_rank == 256) &&
        (mode == g4::quant::GemvActMode::q8_1_dp4a) &&
        (down_kind != kHcUnsupported) &&
        (up_kind != kHcUnsupported) &&
        (scratch.xn != nullptr) &&
        (scratch.xn_q8 != nullptr) &&
        (scratch.lo_silu != nullptr) &&
        (grid_bar != nullptr) &&
        (!has_combine || inject_in_opt != nullptr);

    const bool both_q8_same_layout =
        (w_down_or_down_inject.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_up.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_down_or_down_inject.is_soa == w_up.is_soa);
    const bool both_soa = both_q8_same_layout && w_down_or_down_inject.is_soa &&
                          g4::quant::soa_q8_0_is_row_local(hc_dim) &&
                          g4::quant::soa_q8_0_is_row_local(low_rank);

    // 1. Preserve hyper-tuned B=1 Q8_0 x Q8_0 1-launch kernel (0% regression!).
    if (can_1launch_base && tokens == 1 && both_q8_same_layout) {
        static const bool resident_ok_nt0 = can_launch_hc_64x512_resident(
            hc_combine_norm_mix_64x512_q8_0_kernel<true, true, true, false, false>);
        static const bool resident_ok_nt1 = can_launch_hc_64x512_resident(
            hc_combine_norm_mix_64x512_q8_0_kernel<true, true, true, true, false>);
        static const bool resident_ok_soa_nt0 = can_launch_hc_64x512_resident(
            hc_combine_norm_mix_64x512_q8_0_kernel<true, true, true, false, true>);
        static const bool resident_ok_soa_nt1 = can_launch_hc_64x512_resident(
            hc_combine_norm_mix_64x512_q8_0_kernel<true, true, true, true, true>);
        const bool ok = both_soa ? (non_temporal ? resident_ok_soa_nt1 : resident_ok_soa_nt0)
                                 : (non_temporal ? resident_ok_nt1 : resident_ok_nt0);
        if (ok) {
            auto launch_1l = [&](auto tag_comb, auto tag_bo2, auto tag_inj, auto tag_nt, auto tag_soa) {
                constexpr bool kC = decltype(tag_comb)::value;
                constexpr bool k2 = decltype(tag_bo2)::value;
                constexpr bool kI = decltype(tag_inj)::value;
                constexpr bool kN = decltype(tag_nt)::value;
                constexpr bool kS = decltype(tag_soa)::value;
                hipLaunchKernelGGL((hc_combine_norm_mix_64x512_q8_0_kernel<kC, k2, kI, kN, kS>),
                                   dim3(64u), dim3(512u), 0, stream,
                                   res_hc_inplace, block_out_opt, block_out2_opt, inject_in_opt, w_norm,
                                   w_down_or_down_inject.expert_ptr(0), w_up.expert_ptr(0),
                                   scratch.xn, scratch.xn_q8, scratch.lo_silu, inject_out,
                                   mixed_out, mixed_q8_out, grid_bar, eps);
                hip_check(hipGetLastError(), "hc_combine_norm_mix_64x512_q8_0");
            };
            auto dispatch_nt_soa = [&](auto tag_nt, auto tag_soa) {
                if (has_combine) {
                    if (has_bo2) {
                        if (has_inject) launch_1l(std::true_type{}, std::true_type{}, std::true_type{}, tag_nt, tag_soa);
                        else            launch_1l(std::true_type{}, std::true_type{}, std::false_type{}, tag_nt, tag_soa);
                    } else {
                        if (has_inject) launch_1l(std::true_type{}, std::false_type{}, std::true_type{}, tag_nt, tag_soa);
                        else            launch_1l(std::true_type{}, std::false_type{}, std::false_type{}, tag_nt, tag_soa);
                    }
                } else {
                    if (has_inject) launch_1l(std::false_type{}, std::false_type{}, std::true_type{}, tag_nt, tag_soa);
                    else            launch_1l(std::false_type{}, std::false_type{}, std::false_type{}, tag_nt, tag_soa);
                }
            };
            if (non_temporal) {
                if (both_soa) dispatch_nt_soa(std::true_type{}, std::true_type{});
                else          dispatch_nt_soa(std::true_type{}, std::false_type{});
            } else {
                if (both_soa) dispatch_nt_soa(std::false_type{}, std::true_type{});
                else          dispatch_nt_soa(std::false_type{}, std::false_type{});
            }
            return;
        }
    }

    // 2. Generalized 1-launch 64x512 for B in {1, 2, 4} across ALL {Q8_0, Q6_K, Q5_K, Q4_K} x {Q8_0, Q6_K, Q5_K, Q4_K, BF16}!
    if (can_1launch_base && (tokens == 1 || tokens == 2 || tokens == 4)) {
        const bool up_bf16 = (up_kind == kHcBf16);
        auto try_launch_gen = [&]<int SB, bool BF16, bool NT>() -> bool {
            static const bool ok = can_launch_hc_64x512_resident(
                hc_combine_norm_mix_64x512_gen_kernel<SB, BF16, NT>);
            if (!ok) return false;
            hipLaunchKernelGGL((hc_combine_norm_mix_64x512_gen_kernel<SB, BF16, NT>),
                               dim3(64u), dim3(512u), 0, stream,
                               res_hc_inplace, block_out_opt, block_out2_opt, inject_in_opt, w_norm,
                               w_down_or_down_inject.expert_ptr(0), w_up.expert_ptr(0),
                               scratch.xn, scratch.xn_q8, scratch.lo_silu, inject_out,
                               mixed_out, mixed_q8_out, grid_bar, eps,
                               down_kind, up_kind, w_down_or_down_inject.rows,
                               has_combine, has_bo2, has_inject);
            hip_check(hipGetLastError(), "hc_combine_norm_mix_64x512_gen");
            return true;
        };
        auto dispatch_gen = [&]<int SB>() -> bool {
            if (up_bf16) {
                return non_temporal ? try_launch_gen.template operator()<SB, true, true>()
                                    : try_launch_gen.template operator()<SB, true, false>();
            }
            return non_temporal ? try_launch_gen.template operator()<SB, false, true>()
                                : try_launch_gen.template operator()<SB, false, false>();
        };
        bool launched = false;
        if (tokens == 1)      launched = dispatch_gen.template operator()<1>();
        else if (tokens == 2) launched = dispatch_gen.template operator()<2>();
        else if (tokens == 4) launched = dispatch_gen.template operator()<4>();
        if (launched) return;
    }

    // Transparent fallback for B>4 (weight-shared fused up to B=32!), fp32_ref, or non-resident devices.
    const bool use_xn_q8 = hc_can_fuse_down(tokens, blas, mode, w_down_or_down_inject, scratch.xn_q8, hc_dim);
    if (has_combine) {
        hc_combine_and_norm_q8_1(res_hc_inplace, block_out_opt, inject_in_opt, w_norm,
                                 scratch.xn, use_xn_q8 ? scratch.xn_q8 : nullptr,
                                 tokens, hc, d_model, eps, stream, block_out2_opt);
    } else {
        hc_grouped_rmsnorm(res_hc_inplace, w_norm, scratch.xn,
                           use_xn_q8 ? scratch.xn_q8 : nullptr,
                           tokens, hc, d_model, eps, stream);
    }
    hc_mix_from_norm_forward(w_down_or_down_inject, w_up, mixed_out, inject_out,
                             scratch, tokens, hc, d_model, low_rank,
                             stream, blas, mode, mixed_q8_out, non_temporal);
}

void hc_mix_from_res_rmssq_decode_q8_0(const float* res_hc,
                                       const float* partial_rms_sq_in,
                                       const int8_t* y_q8_qs_in,
                                       const float* y_q8_d_in,
                                       const float* w_norm,
                                       const g4::quant::TensorRef& w_down_or_down_inject,
                                       const g4::quant::TensorRef& w_up,
                                       float* mixed_out,
                                       float* inject_out,
                                       const HcMixScratch& scratch,
                                       uint32_t* grid_bar,
                                       int tokens,
                                       int hc,
                                       int d_model,
                                       int low_rank,
                                       float eps,
                                       hipStream_t stream,
                                       g4::quant::QuantBlas* blas,
                                       g4::quant::GemvActMode mode,
                                       g4::quant::BlockQ8_1* mixed_q8_out,
                                       bool non_temporal) {
    if (tokens <= 0) return;
    const bool has_inject = (inject_out != nullptr);
    const int expected_down_rows = has_inject ? (low_rank + hc) : low_rank;
    const int hc_dim = hc * d_model;
    if (w_down_or_down_inject.rows != expected_down_rows || w_down_or_down_inject.cols != hc_dim) {
        throw std::invalid_argument("hc_mix_from_res_rmssq_decode_q8_0: w_down shape mismatch");
    }
    if (w_up.rows != hc_dim || w_up.cols != low_rank) {
        throw std::invalid_argument("hc_mix_from_res_rmssq_decode_q8_0: w_up shape mismatch");
    }

    const int down_kind = classify_hc_down_kind(w_down_or_down_inject);
    const int up_kind   = classify_hc_up_kind(w_up);

    const bool can_1launch_base =
        (tokens == 1) &&
        (hc == 4) &&
        (d_model == 2048) &&
        (low_rank == 256) &&
        (mode == g4::quant::GemvActMode::q8_1_dp4a) &&
        (down_kind != kHcUnsupported) &&
        (!hc_kind_has_min(down_kind)) &&
        (up_kind != kHcUnsupported) &&
        (partial_rms_sq_in != nullptr) &&
        (y_q8_qs_in != nullptr) &&
        (y_q8_d_in != nullptr) &&
        (scratch.lo_silu != nullptr) &&
        (grid_bar != nullptr);

    const bool both_q8_same_layout =
        (w_down_or_down_inject.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_up.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_down_or_down_inject.is_soa == w_up.is_soa);
    const bool both_soa = both_q8_same_layout && w_down_or_down_inject.is_soa &&
                          g4::quant::soa_q8_0_is_row_local(hc_dim) &&
                          g4::quant::soa_q8_0_is_row_local(low_rank);

    if (can_1launch_base && both_q8_same_layout) {
        static const bool resident_ok_nt0 = can_launch_hc_64x512_resident(
            hc_mix_from_res_rmssq_64x512_q8_0_kernel<true, false, false>);
        static const bool resident_ok_nt1 = can_launch_hc_64x512_resident(
            hc_mix_from_res_rmssq_64x512_q8_0_kernel<true, true, false>);
        static const bool resident_ok_soa_nt0 = can_launch_hc_64x512_resident(
            hc_mix_from_res_rmssq_64x512_q8_0_kernel<true, false, true>);
        static const bool resident_ok_soa_nt1 = can_launch_hc_64x512_resident(
            hc_mix_from_res_rmssq_64x512_q8_0_kernel<true, true, true>);
        const bool ok = both_soa ? (non_temporal ? resident_ok_soa_nt1 : resident_ok_soa_nt0)
                                 : (non_temporal ? resident_ok_nt1 : resident_ok_nt0);
        if (ok) {
            auto launch_1bar = [&](auto tag_inj, auto tag_nt, auto tag_soa) {
                constexpr bool kI = decltype(tag_inj)::value;
                constexpr bool kN = decltype(tag_nt)::value;
                constexpr bool kS = decltype(tag_soa)::value;
                hipLaunchKernelGGL((hc_mix_from_res_rmssq_64x512_q8_0_kernel<kI, kN, kS>),
                                   dim3(64u), dim3(512u), 0, stream,
                                   res_hc, partial_rms_sq_in, y_q8_qs_in, y_q8_d_in, w_norm,
                                   w_down_or_down_inject.expert_ptr(0), w_up.expert_ptr(0),
                                   scratch.lo_silu, inject_out,
                                   mixed_out, mixed_q8_out, grid_bar, eps);
                hip_check(hipGetLastError(), "hc_mix_from_res_rmssq_64x512_q8_0");
            };
            auto dispatch = [&](auto tag_nt, auto tag_soa) {
                if (has_inject) launch_1bar(std::true_type{}, tag_nt, tag_soa);
                else            launch_1bar(std::false_type{}, tag_nt, tag_soa);
            };
            if (non_temporal) {
                if (both_soa) dispatch(std::true_type{}, std::true_type{});
                else          dispatch(std::true_type{}, std::false_type{});
            } else {
                if (both_soa) dispatch(std::false_type{}, std::true_type{});
                else          dispatch(std::false_type{}, std::false_type{});
            }
            return;
        }
    }

    if (can_1launch_base) {
        const bool up_bf16 = (up_kind == kHcBf16);
        auto try_launch_rmssq = [&]<bool BF16, bool NT>() -> bool {
            static const bool ok = can_launch_hc_64x512_resident(
                hc_mix_from_res_rmssq_64x512_gen_kernel<BF16, NT>);
            if (!ok) return false;
            hipLaunchKernelGGL((hc_mix_from_res_rmssq_64x512_gen_kernel<BF16, NT>),
                               dim3(64u), dim3(512u), 0, stream,
                               res_hc, partial_rms_sq_in, y_q8_qs_in, y_q8_d_in, w_norm,
                               w_down_or_down_inject.expert_ptr(0), w_up.expert_ptr(0),
                               scratch.lo_silu, inject_out,
                               mixed_out, mixed_q8_out, grid_bar, eps,
                               down_kind, up_kind, w_down_or_down_inject.rows, has_inject);
            hip_check(hipGetLastError(), "hc_mix_from_res_rmssq_64x512_gen");
            return true;
        };
        const bool launched = up_bf16
            ? (non_temporal ? try_launch_rmssq.template operator()<true, true>()
                            : try_launch_rmssq.template operator()<true, false>())
            : (non_temporal ? try_launch_rmssq.template operator()<false, true>()
                            : try_launch_rmssq.template operator()<false, false>());
        if (launched) return;
    }

    // Transparent fallback for B>1, Q4_K/Q5_K w_down, fp32_ref, or non-resident devices.
    hc_mix_forward(res_hc, w_norm, w_down_or_down_inject, w_up, mixed_out, inject_out,
                   scratch, tokens, hc, d_model, low_rank, eps, stream, blas, mode, mixed_q8_out, non_temporal);
}

bool hc_is_f16_supported(const g4::quant::TensorRef& w_down_or_down_inject,
                         const g4::quant::TensorRef& w_up,
                         int hc,
                         int d_model,
                         int low_rank) noexcept {
    if (hc != 4 || d_model != 2048 || low_rank != 256) return false;
    return (classify_hc_down_kind(w_down_or_down_inject) != kHcUnsupported) &&
           (classify_hc_up_kind(w_up) != kHcUnsupported);
}

void hc_combine_norm_mix_decode_f16(float* res_hc_inplace,
                                    const float* block_out_opt,
                                    const float* block_out2_opt,
                                    const float* inject_in_opt,
                                    const float* w_norm,
                                    const g4::quant::TensorRef& w_down_or_down_inject,
                                    const g4::quant::TensorRef& w_up,
                                    float* mixed_out,
                                    float* inject_out,
                                    const HcMixScratch& scratch,
                                    uint32_t* grid_bar,
                                    int tokens,
                                    int hc,
                                    int d_model,
                                    int low_rank,
                                    float eps,
                                    hipStream_t stream,
                                    __half* mixed_f16_out,
                                    bool non_temporal,
                                    __half* xn_f16_scratch_opt) {
    if (tokens <= 0) return;
    const bool has_combine = (block_out_opt != nullptr);
    const bool has_bo2     = has_combine && (block_out2_opt != nullptr);
    const bool has_inject  = (inject_out != nullptr);
    const int expected_down_rows = has_inject ? (low_rank + hc) : low_rank;
    const int hc_dim = hc * d_model;
    if (w_down_or_down_inject.rows != expected_down_rows || w_down_or_down_inject.cols != hc_dim) {
        throw std::invalid_argument("hc_combine_norm_mix_decode_f16: w_down shape mismatch");
    }
    if (w_up.rows != hc_dim || w_up.cols != low_rank) {
        throw std::invalid_argument("hc_combine_norm_mix_decode_f16: w_up shape mismatch");
    }

    __half* xn_f16 = xn_f16_scratch_opt != nullptr
        ? xn_f16_scratch_opt
        : (scratch.xn_f16 != nullptr ? scratch.xn_f16 : reinterpret_cast<__half*>(scratch.gate));

    const int down_kind = classify_hc_down_kind(w_down_or_down_inject);
    const int up_kind   = classify_hc_up_kind(w_up);

    const bool can_f16 =
        (hc == 4) &&
        (d_model == 2048) &&
        (low_rank == 256) &&
        (down_kind != kHcUnsupported) &&
        (up_kind != kHcUnsupported) &&
        (scratch.xn != nullptr) &&
        (xn_f16 != nullptr) &&
        (scratch.lo_silu != nullptr) &&
        (!has_combine || inject_in_opt != nullptr);

    // 1. 1-Launch Super-Fused 64x512 kernel for B in {1, 2, 4} (identical 16-wave tree as TileB=16!).
    if (can_f16 && grid_bar != nullptr && (tokens == 1 || tokens == 2 || tokens == 4)) {
        // 1a. Specialized 4x-MLP + barrier-hoisted + VOPD-2x2 fast paths for real-checkpoint dtype pairs.
        auto try_launch_fast = [&]<int SB, int DK, int UK, bool NT>() -> bool {
            static const bool ok = can_launch_hc_64x512_resident(
                hc_combine_norm_mix_64x512_f16_fast_kernel<SB, DK, UK, NT>);
            if (!ok) return false;
            hipLaunchKernelGGL((hc_combine_norm_mix_64x512_f16_fast_kernel<SB, DK, UK, NT>),
                               dim3(64u), dim3(512u), 0, stream,
                               res_hc_inplace, block_out_opt, block_out2_opt, inject_in_opt, w_norm,
                               w_down_or_down_inject.expert_ptr(0), w_up.expert_ptr(0),
                               scratch.xn, xn_f16, scratch.lo_silu, inject_out,
                               mixed_out, mixed_f16_out, grid_bar, eps,
                               has_combine, has_bo2, has_inject);
            hip_check(hipGetLastError(), "hc_combine_norm_mix_64x512_f16_fast");
            return true;
        };
        auto dispatch_fast = [&]<int DK, int UK>() -> bool {
            if (tokens == 1)      return non_temporal ? try_launch_fast.template operator()<1, DK, UK, true>() : try_launch_fast.template operator()<1, DK, UK, false>();
            else if (tokens == 2) return non_temporal ? try_launch_fast.template operator()<2, DK, UK, true>() : try_launch_fast.template operator()<2, DK, UK, false>();
            else                  return non_temporal ? try_launch_fast.template operator()<4, DK, UK, true>() : try_launch_fast.template operator()<4, DK, UK, false>();
        };
        if (down_kind == kHcQ8_0_SoaRL && up_kind == kHcQ6_K_Packed) {
            if (dispatch_fast.template operator()<kHcQ8_0_SoaRL, kHcQ6_K_Packed>()) return;
        } else if (down_kind == kHcQ8_0_SoaRL && up_kind == kHcQ8_0_SoaRL) {
            if (dispatch_fast.template operator()<kHcQ8_0_SoaRL, kHcQ8_0_SoaRL>()) return;
        } else if (down_kind == kHcQ8_0_Packed && up_kind == kHcQ8_0_Packed) {
            if (dispatch_fast.template operator()<kHcQ8_0_Packed, kHcQ8_0_Packed>()) return;
        }

        const bool up_bf16 = (up_kind == kHcBf16);
        auto try_launch_1l = [&]<int SB, bool BF16, bool NT>() -> bool {
            static const bool ok = can_launch_hc_64x512_resident(
                hc_combine_norm_mix_64x512_f16_kernel<SB, BF16, NT>);
            if (!ok) return false;
            hipLaunchKernelGGL((hc_combine_norm_mix_64x512_f16_kernel<SB, BF16, NT>),
                               dim3(64u), dim3(512u), 0, stream,
                               res_hc_inplace, block_out_opt, block_out2_opt, inject_in_opt, w_norm,
                               w_down_or_down_inject.expert_ptr(0), w_up.expert_ptr(0),
                               scratch.xn, xn_f16, scratch.lo_silu, inject_out,
                               mixed_out, mixed_f16_out, grid_bar, eps,
                               down_kind, up_kind, w_down_or_down_inject.rows,
                               has_combine, has_bo2, has_inject);
            hip_check(hipGetLastError(), "hc_combine_norm_mix_64x512_f16");
            return true;
        };
        auto dispatch_1l = [&]<int SB>() -> bool {
            if (up_bf16) {
                return non_temporal ? try_launch_1l.template operator()<SB, true, true>()
                                    : try_launch_1l.template operator()<SB, true, false>();
            }
            return non_temporal ? try_launch_1l.template operator()<SB, false, true>()
                                : try_launch_1l.template operator()<SB, false, false>();
        };
        bool launched = false;
        if (tokens == 1)      launched = dispatch_1l.template operator()<1>();
        else if (tokens == 2) launched = dispatch_1l.template operator()<2>();
        else if (tokens == 4) launched = dispatch_1l.template operator()<4>();
        if (launched) return;
    }

    // 2. Multi-launch Single-Pass TileB=16 f16_fdot2 path for B=3, B=5..32 (or non-resident devices):
    //    gy = ceil(tokens / tile_b), non_temporal gated on gy == 1, 0.0e+00 bit-exact with B=1!
    if (can_f16) {
        if (has_combine) {
            if (has_bo2) {
                hipLaunchKernelGGL((hc_combine_and_norm_f16_decode_2048_kernel<true, true>),
                                   dim3(4u, static_cast<unsigned>(tokens)), dim3(256u), 0, stream,
                                   res_hc_inplace, block_out_opt, block_out2_opt, inject_in_opt, w_norm,
                                   scratch.xn, xn_f16, hc, eps);
            } else {
                hipLaunchKernelGGL((hc_combine_and_norm_f16_decode_2048_kernel<true, false>),
                                   dim3(4u, static_cast<unsigned>(tokens)), dim3(256u), 0, stream,
                                   res_hc_inplace, block_out_opt, nullptr, inject_in_opt, w_norm,
                                   scratch.xn, xn_f16, hc, eps);
            }
        } else {
            hipLaunchKernelGGL((hc_combine_and_norm_f16_decode_2048_kernel<false, false>),
                               dim3(4u, static_cast<unsigned>(tokens)), dim3(256u), 0, stream,
                               res_hc_inplace, nullptr, nullptr, nullptr, w_norm,
                               scratch.xn, xn_f16, hc, eps);
        }
        hip_check(hipGetLastError(), "hc_combine_and_norm_f16_decode_2048");

        const int num_blocks = hc_dim / 32;
        const int tile_b = (tokens == 1) ? 1 : ((tokens == 2) ? 2 : ((tokens == 4) ? 4 : ((tokens == 8) ? 8 : 16)));
        const unsigned grid_y = static_cast<unsigned>((tokens + tile_b - 1) / tile_b);
        const bool eff_nt = non_temporal && (grid_y == 1u);

        auto launch_down = [&]<int TB, bool NT>() {
            hipLaunchKernelGGL((hc_down_inject_silu_f16_b_kernel<TB, NT>),
                               dim3(static_cast<unsigned>(w_down_or_down_inject.rows), grid_y),
                               dim3(512u), 0, stream,
                               w_down_or_down_inject.expert_ptr(0), xn_f16,
                               scratch.lo_silu, inject_out,
                               w_down_or_down_inject.rows, num_blocks, low_rank, hc, tokens, down_kind);
        };
        auto dispatch_down = [&]<bool NT>() {
            if (tokens == 1)               launch_down.template operator()<1, NT>();
            else if (tokens == 2)          launch_down.template operator()<2, NT>();
            else if (tokens == 4)          launch_down.template operator()<4, NT>();
            else if (tokens == 8)          launch_down.template operator()<8, NT>();
            else if ((tokens % 16) == 0)   launch_down.template operator()<16, NT>();
            else                           launch_down.template operator()<0, NT>();
        };
        if (eff_nt) dispatch_down.template operator()<true>();
        else        dispatch_down.template operator()<false>();
        hip_check(hipGetLastError(), "hc_down_inject_silu_f16_b");

        const bool up_bf16 = (up_kind == kHcBf16);
        auto launch_up = [&]<bool BF16, bool NT, int TB>() {
            hipLaunchKernelGGL((hc_up_sigmoid_mix_32d_f16_b_kernel<BF16, NT, TB>),
                               dim3(static_cast<unsigned>(d_model / 32), grid_y),
                               dim3(512u), 0, stream,
                               w_up.expert_ptr(0), scratch.lo_silu, scratch.xn,
                               mixed_out, mixed_f16_out, d_model, tokens, up_kind);
        };
        auto dispatch_up = [&]<bool BF16, bool NT>() {
            if (tokens == 1)               launch_up.template operator()<BF16, NT, 1>();
            else if (tokens == 2)          launch_up.template operator()<BF16, NT, 2>();
            else if (tokens == 4)          launch_up.template operator()<BF16, NT, 4>();
            else if (tokens == 8)          launch_up.template operator()<BF16, NT, 8>();
            else if ((tokens % 16) == 0)   launch_up.template operator()<BF16, NT, 16>();
            else                           launch_up.template operator()<BF16, NT, 0>();
        };
        if (up_bf16) {
            if (eff_nt) dispatch_up.template operator()<true, true>();
            else        dispatch_up.template operator()<true, false>();
        } else {
            if (eff_nt) dispatch_up.template operator()<false, true>();
            else        dispatch_up.template operator()<false, false>();
        }
        hip_check(hipGetLastError(), "hc_up_sigmoid_mix_32d_f16_b");
        return;
    }

    // Safe fallback for unsupported shapes/dtypes: exact FP32-ref HC + optional FP16 cast.
    hc_combine_norm_mix_decode_q8_0(
        res_hc_inplace, block_out_opt, block_out2_opt, inject_in_opt, w_norm,
        w_down_or_down_inject, w_up, mixed_out, inject_out, scratch, grid_bar,
        tokens, hc, d_model, low_rank, eps, stream, nullptr,
        g4::quant::GemvActMode::fp32_ref, nullptr, non_temporal);
    if (mixed_f16_out != nullptr) {
        const int total = tokens * d_model;
        hipLaunchKernelGGL(hc_cast_f32_to_f16_kernel,
                           dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256u), 0, stream,
                           mixed_out, mixed_f16_out, total);
        hip_check(hipGetLastError(), "hc_cast_f32_to_f16");
    }
}

void hc_mix_from_res_rmssq_decode_f16(const float* res_hc,
                                      const float* partial_rms_sq_in,
                                      const __half* y_f16_in,
                                      const float* w_norm,
                                      const g4::quant::TensorRef& w_down_or_down_inject,
                                      const g4::quant::TensorRef& w_up,
                                      float* mixed_out,
                                      float* inject_out,
                                      const HcMixScratch& scratch,
                                      uint32_t* grid_bar,
                                      int tokens,
                                      int hc,
                                      int d_model,
                                      int low_rank,
                                      float eps,
                                      hipStream_t stream,
                                      __half* mixed_f16_out,
                                      bool non_temporal,
                                      __half* xn_f16_scratch_opt) {
    if (tokens <= 0) return;
    const bool has_inject = (inject_out != nullptr);
    const int expected_down_rows = has_inject ? (low_rank + hc) : low_rank;
    const int hc_dim = hc * d_model;
    if (w_down_or_down_inject.rows != expected_down_rows || w_down_or_down_inject.cols != hc_dim) {
        throw std::invalid_argument("hc_mix_from_res_rmssq_decode_f16: w_down shape mismatch");
    }
    if (w_up.rows != hc_dim || w_up.cols != low_rank) {
        throw std::invalid_argument("hc_mix_from_res_rmssq_decode_f16: w_up shape mismatch");
    }

    const int down_kind = classify_hc_down_kind(w_down_or_down_inject);
    const int up_kind   = classify_hc_up_kind(w_up);

    const bool can_1bar =
        (tokens == 1) &&
        (hc == 4) &&
        (d_model == 2048) &&
        (low_rank == 256) &&
        (down_kind != kHcUnsupported) &&
        (up_kind != kHcUnsupported) &&
        (partial_rms_sq_in != nullptr) &&
        (y_f16_in != nullptr) &&
        (scratch.lo_silu != nullptr) &&
        (grid_bar != nullptr);

    if (can_1bar) {
        auto try_launch_rmssq_fast = [&]<int DK, int UK, bool NT>() -> bool {
            static const bool ok = can_launch_hc_64x512_resident(
                hc_mix_from_res_rmssq_64x512_f16_fast_kernel<DK, UK, NT>);
            if (!ok) return false;
            hipLaunchKernelGGL((hc_mix_from_res_rmssq_64x512_f16_fast_kernel<DK, UK, NT>),
                               dim3(64u), dim3(512u), 0, stream,
                               res_hc, partial_rms_sq_in, y_f16_in, w_norm,
                               w_down_or_down_inject.expert_ptr(0), w_up.expert_ptr(0),
                               scratch.lo_silu, inject_out,
                               mixed_out, mixed_f16_out, grid_bar, eps, has_inject);
            hip_check(hipGetLastError(), "hc_mix_from_res_rmssq_64x512_f16_fast");
            return true;
        };
        if (down_kind == kHcQ8_0_SoaRL && up_kind == kHcQ6_K_Packed) {
            if (non_temporal ? try_launch_rmssq_fast.template operator()<kHcQ8_0_SoaRL, kHcQ6_K_Packed, true>()
                             : try_launch_rmssq_fast.template operator()<kHcQ8_0_SoaRL, kHcQ6_K_Packed, false>()) return;
        } else if (down_kind == kHcQ8_0_SoaRL && up_kind == kHcQ8_0_SoaRL) {
            if (non_temporal ? try_launch_rmssq_fast.template operator()<kHcQ8_0_SoaRL, kHcQ8_0_SoaRL, true>()
                             : try_launch_rmssq_fast.template operator()<kHcQ8_0_SoaRL, kHcQ8_0_SoaRL, false>()) return;
        } else if (down_kind == kHcQ8_0_Packed && up_kind == kHcQ8_0_Packed) {
            if (non_temporal ? try_launch_rmssq_fast.template operator()<kHcQ8_0_Packed, kHcQ8_0_Packed, true>()
                             : try_launch_rmssq_fast.template operator()<kHcQ8_0_Packed, kHcQ8_0_Packed, false>()) return;
        }

        const bool up_bf16 = (up_kind == kHcBf16);
        auto try_launch_rmssq = [&]<bool BF16, bool NT>() -> bool {
            static const bool ok = can_launch_hc_64x512_resident(
                hc_mix_from_res_rmssq_64x512_f16_kernel<BF16, NT>);
            if (!ok) return false;
            hipLaunchKernelGGL((hc_mix_from_res_rmssq_64x512_f16_kernel<BF16, NT>),
                               dim3(64u), dim3(512u), 0, stream,
                               res_hc, partial_rms_sq_in, y_f16_in, w_norm,
                               w_down_or_down_inject.expert_ptr(0), w_up.expert_ptr(0),
                               scratch.lo_silu, inject_out,
                               mixed_out, mixed_f16_out, grid_bar, eps,
                               down_kind, up_kind, w_down_or_down_inject.rows, has_inject);
            hip_check(hipGetLastError(), "hc_mix_from_res_rmssq_64x512_f16");
            return true;
        };
        const bool launched = up_bf16
            ? (non_temporal ? try_launch_rmssq.template operator()<true, true>()
                            : try_launch_rmssq.template operator()<true, false>())
            : (non_temporal ? try_launch_rmssq.template operator()<false, true>()
                            : try_launch_rmssq.template operator()<false, false>());
        if (launched) return;
    }

    // Clean fallback to hc_combine_norm_mix_decode_f16 (with block_out_opt = nullptr so res_hc is untouched).
    hc_combine_norm_mix_decode_f16(
        const_cast<float*>(res_hc), nullptr, nullptr, nullptr, w_norm,
        w_down_or_down_inject, w_up, mixed_out, inject_out, scratch, grid_bar,
        tokens, hc, d_model, low_rank, eps, stream, mixed_f16_out, non_temporal, xn_f16_scratch_opt);
}

void hc_grouped_rmsnorm_f16_prefill(const float* res_hc,
                                    const float* w_norm,
                                    __half* xn_f16_out,
                                    int tokens,
                                    int hc,
                                    int d_model,
                                    float eps,
                                    hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (d_model == 2048) {
        hipLaunchKernelGGL(hc_grouped_rmsnorm_f16_2048_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           res_hc, w_norm, xn_f16_out, hc, eps);
        hip_check(hipGetLastError(), "hc_grouped_rmsnorm_f16_2048");
    } else {
        hipLaunchKernelGGL(hc_grouped_rmsnorm_f16_generic_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           res_hc, w_norm, xn_f16_out, hc, d_model, eps);
        hip_check(hipGetLastError(), "hc_grouped_rmsnorm_f16_generic");
    }
}

void hc_combine_and_norm_f16_prefill(float* res_hc_inplace,
                                     const float* block_out,
                                     const float* inject,
                                     const float* next_w_norm,
                                     __half* next_xn_f16_out,
                                     int tokens,
                                     int hc,
                                     int d_model,
                                     float eps,
                                     hipStream_t stream,
                                     const float* block_out2_opt) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (d_model == 2048) {
        if (block_out2_opt != nullptr) {
            hipLaunchKernelGGL((hc_combine_and_norm_f16_2048_kernel<true>),
                               dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                               dim3(256), 0, stream,
                               res_hc_inplace, block_out, block_out2_opt, inject, next_w_norm,
                               next_xn_f16_out, hc, eps);
        } else {
            hipLaunchKernelGGL((hc_combine_and_norm_f16_2048_kernel<false>),
                               dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                               dim3(256), 0, stream,
                               res_hc_inplace, block_out, nullptr, inject, next_w_norm,
                               next_xn_f16_out, hc, eps);
        }
        hip_check(hipGetLastError(), "hc_combine_and_norm_f16_2048");
    } else {
        hc_combine_inplace(res_hc_inplace, block_out, inject, tokens, hc, d_model, stream, block_out2_opt);
        hc_grouped_rmsnorm_f16_prefill(res_hc_inplace, next_w_norm, next_xn_f16_out,
                                       tokens, hc, d_model, eps, stream);
    }
}

void hc_silu_scale_to_f16_prefill(const float* lo_inject,
                                  __half* lo_f16_out,
                                  float* inject_out,
                                  int tokens,
                                  int low_rank,
                                  int hc,
                                  hipStream_t stream) {
    if (tokens <= 0 || low_rank <= 0 || hc <= 0) return;
    if (low_rank == 256 && hc == 4) {
        if (inject_out != nullptr) {
            hipLaunchKernelGGL((hc_silu_scale_to_f16_256_kernel<true>),
                               dim3(static_cast<unsigned>(tokens)), dim3(64), 0, stream,
                               lo_inject, lo_f16_out, inject_out);
        } else {
            hipLaunchKernelGGL((hc_silu_scale_to_f16_256_kernel<false>),
                               dim3(static_cast<unsigned>(tokens)), dim3(64), 0, stream,
                               lo_inject, lo_f16_out, nullptr);
        }
        hip_check(hipGetLastError(), "hc_silu_scale_to_f16_256");
    } else {
        const int src_stride = (inject_out != nullptr) ? (low_rank + hc) : low_rank;
        const int total = tokens * src_stride;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(hc_silu_scale_to_f16_generic_kernel, dim3(blocks), dim3(256), 0, stream,
                           lo_inject, lo_f16_out, inject_out, tokens, low_rank, hc, src_stride);
        hip_check(hipGetLastError(), "hc_silu_scale_to_f16_generic");
    }
}

namespace {

template <typename GateT>
void launch_hc_sigmoid_mix_f16_prefill(const __half* xn_f16,
                                       const GateT* gate,
                                       float* mixed_f32_out,
                                       __half* mixed_f16_opt,
                                       int tokens,
                                       int hc,
                                       int d_model,
                                       hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (mixed_f32_out == nullptr && mixed_f16_opt == nullptr) return;
    if ((d_model & 3) == 0) {
        const int d_vec4 = d_model >> 2;
        const unsigned bx = static_cast<unsigned>((d_vec4 + 255) / 256);
        const dim3 grid(bx, static_cast<unsigned>(tokens));
        if (hc == 4) {
            hipLaunchKernelGGL((hc_sigmoid_mix_f16_vec4_kernel<GateT, 4>), grid, dim3(256), 0, stream,
                               xn_f16, gate, mixed_f32_out, mixed_f16_opt, hc, d_model);
        } else {
            hipLaunchKernelGGL((hc_sigmoid_mix_f16_vec4_kernel<GateT, 0>), grid, dim3(256), 0, stream,
                               xn_f16, gate, mixed_f32_out, mixed_f16_opt, hc, d_model);
        }
        hip_check(hipGetLastError(), "hc_sigmoid_mix_f16_vec4");
    } else {
        const int total = tokens * d_model;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL((hc_sigmoid_mix_f16_scalar_kernel<GateT>), dim3(blocks), dim3(256), 0, stream,
                           xn_f16, gate, mixed_f32_out, mixed_f16_opt, tokens, hc, d_model);
        hip_check(hipGetLastError(), "hc_sigmoid_mix_f16_scalar");
    }
}

} // namespace

void hc_sigmoid_mix_f16_prefill(const __half* xn_f16,
                                const float* gate,
                                float* mixed_f32_out,
                                __half* mixed_f16_opt,
                                int tokens,
                                int hc,
                                int d_model,
                                hipStream_t stream) {
    launch_hc_sigmoid_mix_f16_prefill<float>(xn_f16, gate, mixed_f32_out, mixed_f16_opt,
                                             tokens, hc, d_model, stream);
}

void hc_sigmoid_mix_f16_prefill(const __half* xn_f16,
                                const __half* gate_f16,
                                float* mixed_f32_out,
                                __half* mixed_f16_opt,
                                int tokens,
                                int hc,
                                int d_model,
                                hipStream_t stream) {
    launch_hc_sigmoid_mix_f16_prefill<__half>(xn_f16, gate_f16, mixed_f32_out, mixed_f16_opt,
                                              tokens, hc, d_model, stream);
}

// ============================================================================
// Public Layer-1 PLE Host Helpers
// ============================================================================

void compute_ple_row_ids(const int32_t* tokens,
                         int num_tokens,
                         PleTokenHistory& history,
                         const PleHashConfig& cfg,
                         int32_t* out_row_ids) {
    if (num_tokens <= 0) return;
    if (cfg.ngram_size != 3 || cfg.heads_per_ngram != 8 || cfg.num_heads != 16) {
        throw std::invalid_argument("compute_ple_row_ids: unsupported PLE hash config");
    }

    const int32_t ple_eos = cfg.ple_eos_id;
    int32_t prev2 = history.prev2;
    int32_t prev1 = history.prev1;

    for (int i = 0; i < num_tokens; ++i) {
        const int32_t cur_tok = tokens[i];
        int64_t ctx[3];
        // Current token is NEVER cut even if cur_tok == ple_eos.
        ctx[0] = static_cast<int64_t>(cur_tok);

        // Predecessor 1 step back (p-1): cut on missing (<0) or ple_eos (248044).
        bool cut = (prev1 < 0) || (prev1 == ple_eos);
        ctx[1] = cut ? static_cast<int64_t>(ple_eos) : static_cast<int64_t>(prev1);

        // Predecessor 2 steps back (p-2): if already cut, stays ple_eos; else cut on <0 or ple_eos.
        cut = cut || (prev2 < 0) || (prev2 == ple_eos);
        ctx[2] = cut ? static_cast<int64_t>(ple_eos) : static_cast<int64_t>(prev2);

        const uint64_t m0 = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
        const uint64_t mixed2 = m0 ^ (static_cast<uint64_t>(ctx[1]) * cfg.multipliers[1]);
        const uint64_t mixed3 = mixed2 ^ (static_cast<uint64_t>(ctx[2]) * cfg.multipliers[2]);

        int32_t* dst = out_row_ids + static_cast<size_t>(i) * 16u;
        for (int g = 0; g < 8; ++g) {
            dst[g] = static_cast<int32_t>(
                (mixed2 % cfg.head_vocab_sizes[static_cast<size_t>(g)]) +
                cfg.head_offsets[static_cast<size_t>(g)]);
        }
        for (int g = 0; g < 8; ++g) {
            const size_t h = static_cast<size_t>(8 + g);
            dst[h] = static_cast<int32_t>(
                (mixed3 % cfg.head_vocab_sizes[h]) + cfg.head_offsets[h]);
        }

        prev2 = prev1;
        prev1 = cur_tok;
    }

    history.prev2 = prev2;
    history.prev1 = prev1;
}

void compute_ple_row_ids_tree(const int32_t* tokens,
                              const int32_t* parent,
                              int num_nodes,
                              const PleTokenHistory& saved_hist,
                              const PleHashConfig& cfg,
                              int32_t* out_row_ids) {
    if (num_nodes <= 0) return;
    if (!tokens || !parent || !out_row_ids) {
        throw std::invalid_argument("compute_ple_row_ids_tree: null pointer");
    }
    if (cfg.ngram_size != 3 || cfg.heads_per_ngram != 8 || cfg.num_heads != 16) {
        throw std::invalid_argument("compute_ple_row_ids_tree: unsupported PLE hash config");
    }

    const int32_t ple_eos = cfg.ple_eos_id;
    for (int i = 0; i < num_nodes; ++i) {
        const int32_t p1 = parent[i];
        if (p1 < -1 || p1 >= i) {
            throw std::invalid_argument(
                "compute_ple_row_ids_tree: parent must be topologically sorted (-1 <= parent[i] < i)");
        }
        int32_t prev1 = saved_hist.prev1;
        int32_t prev2 = saved_hist.prev2;
        if (p1 >= 0) {
            prev1 = tokens[p1];
            const int32_t p2 = parent[p1];
            prev2 = (p2 >= 0) ? tokens[p2] : saved_hist.prev1;
        }

        int64_t ctx[3];
        // Current token is NEVER cut even if tokens[i] == ple_eos.
        ctx[0] = static_cast<int64_t>(tokens[i]);

        // Predecessor 1 step back (p-1): cut on missing (<0) or ple_eos (248044).
        bool cut = (prev1 < 0) || (prev1 == ple_eos);
        ctx[1] = cut ? static_cast<int64_t>(ple_eos) : static_cast<int64_t>(prev1);

        // Predecessor 2 steps back (p-2): if already cut, stays ple_eos; else cut on <0 or ple_eos.
        cut = cut || (prev2 < 0) || (prev2 == ple_eos);
        ctx[2] = cut ? static_cast<int64_t>(ple_eos) : static_cast<int64_t>(prev2);

        const uint64_t m0     = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
        const uint64_t mixed2 = m0 ^ (static_cast<uint64_t>(ctx[1]) * cfg.multipliers[1]);
        const uint64_t mixed3 = mixed2 ^ (static_cast<uint64_t>(ctx[2]) * cfg.multipliers[2]);

        int32_t* dst = out_row_ids + static_cast<size_t>(i) * 16u;
        for (int g = 0; g < 8; ++g) {
            dst[g] = static_cast<int32_t>(
                (mixed2 % cfg.head_vocab_sizes[static_cast<size_t>(g)]) +
                cfg.head_offsets[static_cast<size_t>(g)]);
        }
        for (int g = 0; g < 8; ++g) {
            const size_t h = static_cast<size_t>(8 + g);
            dst[h] = static_cast<int32_t>(
                (mixed3 % cfg.head_vocab_sizes[h]) + cfg.head_offsets[h]);
        }
    }
}

void dequant_iq4_nl_row_f32(const uint8_t* src72, float* dst128) noexcept {
    const int8_t* lut = g4::quant::host_kvalues_iq4nl();
    for (int b = 0; b < 4; ++b) {
        const uint8_t* blk = src72 + b * 18;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float d = host_fp16_bits_to_f32(d_bits);
        const uint8_t* qs = blk + 2;
        float* y = dst128 + b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = qs[j];
            y[j]      = d * static_cast<float>(lut[q & 0x0Fu]);
            y[j + 16] = d * static_cast<float>(lut[q >> 4]);
        }
    }
}

void dequant_iq4_nl_row_f16(const uint8_t* src72, uint16_t* dst128) noexcept {
    float tmp[kPleHeadDim];
    dequant_iq4_nl_row_f32(src72, tmp);
    for (int i = 0; i < kPleHeadDim; ++i) {
        dst128[i] = host_f32_to_fp16_bits(tmp[i]);
    }
}

void dequant_ggml_row_f32(g4::quant::GgmlType dtype,
                          const uint8_t* src,
                          float* dst,
                          int cols) noexcept {
    using namespace g4::quant;
    switch (dtype) {
        case GgmlType::F32:
            std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
            return;
        case GgmlType::F16: {
            for (int i = 0; i < cols; ++i) {
                uint16_t bits;
                std::memcpy(&bits, src + static_cast<size_t>(i) * 2u, 2u);
                dst[i] = host_fp16_bits_to_f32(bits);
            }
            return;
        }
        case GgmlType::BF16: {
            for (int i = 0; i < cols; ++i) {
                uint16_t bits;
                std::memcpy(&bits, src + static_cast<size_t>(i) * 2u, 2u);
                dst[i] = host_bf16_bits_to_f32(bits);
            }
            return;
        }
        case GgmlType::Q4_0: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                BlockQ4_0 b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ4_0), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = static_cast<float>(static_cast<int>(b.qs[j] & 0x0Fu) - 8) * d;
                    dst[i * 32 + j + 16] = static_cast<float>(static_cast<int>(b.qs[j] >>   4) - 8) * d;
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                BlockQ4_1 b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ4_1), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                const float m = host_fp16_bits_to_f32(b.m);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = static_cast<float>(b.qs[j] & 0x0Fu) * d + m;
                    dst[i * 32 + j + 16] = static_cast<float>(b.qs[j] >>   4) * d + m;
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                BlockQ5_0 b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ5_0), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                uint32_t qh;
                std::memcpy(&qh, b.qh, 4u);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j +  0)) << 4) & 0x10u);
                    const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))     ) & 0x10u);
                    const int32_t x0 = static_cast<int32_t>((b.qs[j] & 0x0Fu) | xh0) - 16;
                    const int32_t x1 = static_cast<int32_t>((b.qs[j] >>   4) | xh1) - 16;
                    dst[i * 32 + j]      = static_cast<float>(x0) * d;
                    dst[i * 32 + j + 16] = static_cast<float>(x1) * d;
                }
            }
            return;
        }
        case GgmlType::Q5_1: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                BlockQ5_1 b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ5_1), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                const float m = host_fp16_bits_to_f32(b.m);
                uint32_t qh;
                std::memcpy(&qh, b.qh, 4u);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j +  0)) << 4) & 0x10u);
                    const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))     ) & 0x10u);
                    const int x0 = static_cast<int>((b.qs[j] & 0x0Fu) | xh0);
                    const int x1 = static_cast<int>((b.qs[j] >>   4) | xh1);
                    dst[i * 32 + j]      = static_cast<float>(x0) * d + m;
                    dst[i * 32 + j + 16] = static_cast<float>(x1) * d + m;
                }
            }
            return;
        }
        case GgmlType::Q8_0: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                BlockQ8_0 b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ8_0), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                for (int j = 0; j < 32; ++j) {
                    dst[i * 32 + j] = static_cast<float>(b.qs[j]) * d;
                }
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            const int nb = cols / 32;
            const int8_t* kv = host_kvalues_iq4nl();
            for (int i = 0; i < nb; ++i) {
                BlockIQ4_NL b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockIQ4_NL), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = d * static_cast<float>(kv[b.qs[j] & 0x0Fu]);
                    dst[i * 32 + j + 16] = d * static_cast<float>(kv[b.qs[j] >>   4]);
                }
            }
            return;
        }
        case GgmlType::MXFP4: {
            const int nb = cols / 32;
            const int8_t* kv = host_kvalues_mxfp4();
            for (int i = 0; i < nb; ++i) {
                BlockMXFP4 b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockMXFP4), sizeof(b));
                const float d = host_e8m0_to_f32_half(b.e);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = d * static_cast<float>(kv[b.qs[j] & 0x0Fu]);
                    dst[i * 32 + j + 16] = d * static_cast<float>(kv[b.qs[j] >>   4]);
                }
            }
            return;
        }
        case GgmlType::Q2_K: {
            const int nb = cols / 256;
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockQ2_K b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ2_K), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                const float mn = host_fp16_bits_to_f32(b.dmin);
                const uint8_t* q = b.qs;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = b.scales[is++];
                        float dl = d * static_cast<float>(sc & 0xFu);
                        float ml = mn * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3)) - ml;
                        }
                        sc = b.scales[is++];
                        dl = d * static_cast<float>(sc & 0xFu);
                        ml = mn * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3)) - ml;
                        }
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GgmlType::Q3_K: {
            const int nb = cols / 256;
            float* y = dst;
            const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
            uint32_t aux[4];
            const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
            for (int i = 0; i < nb; ++i) {
                BlockQ3_K b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ3_K), sizeof(b));
                const float d_all = host_fp16_bits_to_f32(b.d);
                const uint8_t* q = b.qs;
                const uint8_t* hm = b.hmask;
                uint8_t m = 1;
                std::memcpy(aux, b.scales, 12u);
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        }
                        dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                        }
                        shift += 2;
                        m <<= 1;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            const int nb = cols / 256;
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockQ4_K b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ4_K), sizeof(b));
                const uint8_t* q = b.qs;
                const float d = host_fp16_bits_to_f32(b.d);
                const float mn = host_fp16_bits_to_f32(b.dmin);
                int is = 0;
                uint8_t sc, m;
                for (int j = 0; j < 256; j += 64) {
                    host_get_scale_min_k4(is + 0, b.scales, &sc, &m);
                    const float d1 = d * static_cast<float>(sc), m1 = mn * static_cast<float>(m);
                    host_get_scale_min_k4(is + 1, b.scales, &sc, &m);
                    const float d2 = d * static_cast<float>(sc), m2 = mn * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0xFu) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4)  - m2;
                    q += 32; is += 2;
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const int nb = cols / 256;
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockQ5_K b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ5_K), sizeof(b));
                const uint8_t* ql = b.qs;
                const uint8_t* qh = b.qh;
                const float d = host_fp16_bits_to_f32(b.d);
                const float mn = host_fp16_bits_to_f32(b.dmin);
                int is = 0;
                uint8_t sc, m;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    host_get_scale_min_k4(is + 0, b.scales, &sc, &m);
                    const float d1 = d * static_cast<float>(sc), m1 = mn * static_cast<float>(m);
                    host_get_scale_min_k4(is + 1, b.scales, &sc, &m);
                    const float d2 = d * static_cast<float>(sc), m2 = mn * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) {
                        *y++ = d1 * static_cast<float>((ql[l] & 0xFu) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        *y++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const int nb = cols / 256;
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockQ6_K b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockQ6_K), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                const uint8_t* ql = b.ql;
                const uint8_t* qh = b.qh;
                const int8_t* sc = b.scales;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
        case GgmlType::IQ2_XXS: {
            const int nb = cols / 256;
            const uint64_t* grid_tbl = host_iq2xxs_grid();
            const uint8_t* ksigns = host_ksigns_iq2xs();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            uint32_t aux32[2];
            const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
            for (int i = 0; i < nb; ++i) {
                BlockIQ2_XXS b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockIQ2_XXS), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    std::memcpy(aux32, b.qs + 4 * ib32, 8u);
                    const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(grid_tbl + aux8[l]);
                        const uint8_t signs = ksigns[(aux32[1] >> (7 * l)) & 127u];
                        for (int j = 0; j < 8; ++j) {
                            y[j] = db * static_cast<float>(grid[j]) * ((signs & kmask[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            return;
        }
        case GgmlType::IQ2_XS: {
            const int nb = cols / 256;
            const uint64_t* grid_tbl = host_iq2xs_grid();
            const uint8_t* ksigns = host_ksigns_iq2xs();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockIQ2_XS b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockIQ2_XS), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db[2] = {
                        d * (0.5f + static_cast<float>(b.scales[ib32] & 0xFu)) * 0.25f,
                        d * (0.5f + static_cast<float>(b.scales[ib32] >>   4)) * 0.25f,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(grid_tbl + (b.qs[4 * ib32 + l] & 511u));
                        const uint8_t signs = ksigns[b.qs[4 * ib32 + l] >> 9];
                        for (int j = 0; j < 8; ++j) {
                            y[j] = db[l / 2] * static_cast<float>(grid[j]) * ((signs & kmask[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            return;
        }
        case GgmlType::IQ2_S: {
            const int nb = cols / 256;
            const uint64_t* grid_tbl = host_iq2s_grid();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockIQ2_S b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockIQ2_S), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                const uint8_t* qs = b.qs;
                const uint8_t* qh = b.qh;
                const uint8_t* signs = qs + 32;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db[2] = {
                        d * (0.5f + static_cast<float>(b.scales[ib32] & 0xFu)) * 0.25f,
                        d * (0.5f + static_cast<float>(b.scales[ib32] >>   4)) * 0.25f,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(
                            grid_tbl + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300u)));
                        for (int j = 0; j < 8; ++j) {
                            y[j] = db[l / 2] * static_cast<float>(grid[j]) * ((signs[l] & kmask[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 4; signs += 4;
                }
            }
            return;
        }
        case GgmlType::IQ3_XXS: {
            const int nb = cols / 256;
            const uint32_t* grid_tbl = host_iq3xxs_grid();
            const uint8_t* ksigns = host_ksigns_iq2xs();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockIQ3_XXS b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockIQ3_XXS), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                const uint8_t* qs = b.qs;
                const uint8_t* ss = qs + 64;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32;
                    std::memcpy(&aux32, ss + 4 * ib32, 4u);
                    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = ksigns[(aux32 >> (7 * l)) & 127u];
                        const uint8_t* g1 = reinterpret_cast<const uint8_t*>(grid_tbl + qs[2 * l + 0]);
                        const uint8_t* g2 = reinterpret_cast<const uint8_t*>(grid_tbl + qs[2 * l + 1]);
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * static_cast<float>(g1[j]) * ((signs & kmask[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db * static_cast<float>(g2[j]) * ((signs & kmask[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }
        case GgmlType::IQ3_S: {
            const int nb = cols / 256;
            const uint32_t* grid_tbl = host_iq3s_grid();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockIQ3_S b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockIQ3_S), sizeof(b));
                const float d = host_fp16_bits_to_f32(b.d);
                const uint8_t* qs = b.qs;
                const uint8_t* qh = b.qh;
                const uint8_t* signs = b.signs;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    const float db1 = d * static_cast<float>(1 + 2 * (b.scales[ib32 / 2] & 0xFu));
                    const float db2 = d * static_cast<float>(1 + 2 * (b.scales[ib32 / 2] >>   4));
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = reinterpret_cast<const uint8_t*>(
                            grid_tbl + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256u)));
                        const uint8_t* g2 = reinterpret_cast<const uint8_t*>(
                            grid_tbl + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256u)));
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db1 * static_cast<float>(g1[j]) * ((signs[l] & kmask[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db1 * static_cast<float>(g2[j]) * ((signs[l] & kmask[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8; signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = reinterpret_cast<const uint8_t*>(
                            grid_tbl + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256u)));
                        const uint8_t* g2 = reinterpret_cast<const uint8_t*>(
                            grid_tbl + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256u)));
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db2 * static_cast<float>(g1[j]) * ((signs[l] & kmask[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db2 * static_cast<float>(g2[j]) * ((signs[l] & kmask[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qh += 2; qs += 8; signs += 4;
                }
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            const int nb = cols / 256;
            const int8_t* kv = host_kvalues_iq4nl();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                BlockIQ4_XS b;
                std::memcpy(&b, src + static_cast<size_t>(i) * sizeof(BlockIQ4_XS), sizeof(b));
                const uint8_t* qs = b.qs;
                const float d = host_fp16_bits_to_f32(b.d);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xFu) |
                                   (((b.scales_h >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j +  0] = dl * static_cast<float>(kv[qs[j] & 0xFu]);
                        y[j + 16] = dl * static_cast<float>(kv[qs[j] >>   4]);
                    }
                    y += 32; qs += 16;
                }
            }
            return;
        }
    }
}

void dequant_ple_row_f32(g4::quant::GgmlType dtype,
                         const uint8_t* raw_unit,
                         int32_t row_id,
                         float* dst128) noexcept {
    if (dtype == g4::quant::GgmlType::IQ4_NL) {
        dequant_iq4_nl_row_f32(raw_unit, dst128);
        return;
    }
    const int blk_elems = g4::quant::ggml_block_elements(dtype);
    if (blk_elems <= kPleHeadDim) {
        dequant_ggml_row_f32(dtype, raw_unit, dst128, kPleHeadDim);
    } else {
        float tmp256[256];
        dequant_ggml_row_f32(dtype, raw_unit, tmp256, 256);
        const int half_off = (row_id & 1) ? kPleHeadDim : 0;
        std::memcpy(dst128, tmp256 + half_off, static_cast<size_t>(kPleHeadDim) * sizeof(float));
    }
}

void dequant_ple_row_f16(g4::quant::GgmlType dtype,
                         const uint8_t* raw_unit,
                         int32_t row_id,
                         uint16_t* dst128) noexcept {
    if (dtype == g4::quant::GgmlType::IQ4_NL) {
        dequant_iq4_nl_row_f16(raw_unit, dst128);
        return;
    }
    if (dtype == g4::quant::GgmlType::F16) {
        std::memcpy(dst128, raw_unit, static_cast<size_t>(kPleHeadDim) * sizeof(uint16_t));
        return;
    }
    float tmp[kPleHeadDim];
    dequant_ple_row_f32(dtype, raw_unit, row_id, tmp);
    for (int i = 0; i < kPleHeadDim; ++i) {
        dst128[i] = host_f32_to_fp16_bits(tmp[i]);
    }
}

PleRowCache::PleRowCache(size_t cache_mib) {
    if (cache_mib == 0) return;
    const size_t budget_bytes = cache_mib * (1024ull * 1024ull);
    const size_t set_bytes = kWays * sizeof(Slot) + sizeof(uint8_t);
    size_t max_sets = budget_bytes / set_bytes;
    if (max_sets < 1) max_sets = 1;
    // Round down to largest power-of-2 <= max_sets so total RAM stays strictly <= cache_mib.
    size_t pow2_sets = 1;
    while ((pow2_sets << 1) <= max_sets) {
        pow2_sets <<= 1;
    }
    num_sets_ = pow2_sets;
    set_mask_ = pow2_sets - 1;
    slots_.resize(num_sets_ * kWays);
    lru_.assign(num_sets_, 0u);
}

size_t PleRowCache::memory_bytes() const noexcept {
    return slots_.size() * sizeof(Slot) + lru_.size() * sizeof(uint8_t);
}

void PleRowCache::clear() noexcept {
    for (auto& s : slots_) s.row_id = -1;
    std::fill(lru_.begin(), lru_.end(), static_cast<uint8_t>(0u));
}

void PleRowCache::fetch_row(int32_t row_id, uint8_t* dst72, const PleRowReadFn& read_fn) {
    if (num_sets_ == 0) {
        ++misses_;
        read_fn(row_id, dst72);
        return;
    }
    // SplitMix-style 32-bit mix for uniform distribution across sets.
    uint32_t h = static_cast<uint32_t>(row_id);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;

    const size_t set_idx = static_cast<size_t>(h) & set_mask_;
    Slot* s0 = &slots_[set_idx * kWays];
    Slot* s1 = s0 + 1;

    if (s0->row_id == row_id) {
        ++hits_;
        lru_[set_idx] = 1u; // way 0 MRU -> evict way 1 next
        std::memcpy(dst72, s0->raw, kPleRowBytesIq4Nl);
        return;
    }
    if (s1->row_id == row_id) {
        ++hits_;
        lru_[set_idx] = 0u; // way 1 MRU -> evict way 0 next
        std::memcpy(dst72, s1->raw, kPleRowBytesIq4Nl);
        return;
    }

    ++misses_;
    read_fn(row_id, dst72);
    const size_t victim = (s0->row_id < 0) ? 0u : ((s1->row_id < 0) ? 1u : static_cast<size_t>(lru_[set_idx]));
    Slot* dst_slot = s0 + victim;
    dst_slot->row_id = row_id;
    std::memcpy(dst_slot->raw, dst72, kPleRowBytesIq4Nl);
    lru_[set_idx] = static_cast<uint8_t>(victim ^ 1u);
}

size_t gather_ple_embeddings_f32(const int32_t* row_ids,
                                 int num_tokens,
                                 PleRowCache* cache,
                                 const PleRowReadFn& read_fn,
                                 float* out_emb) {
    if (num_tokens <= 0) return 0;
    const size_t total_slots = static_cast<size_t>(num_tokens) * kPleNumHeads;

    if (num_tokens == 1) {
        // Fast B=1 decode path: 16 rows are in disjoint head offset ranges so always unique.
        uint8_t raw[kPleRowBytesIq4Nl];
        for (int h = 0; h < kPleNumHeads; ++h) {
            const int32_t rid = row_ids[h];
            if (cache) cache->fetch_row(rid, raw, read_fn);
            else       read_fn(rid, raw);
            dequant_iq4_nl_row_f32(raw, out_emb + static_cast<size_t>(h) * kPleHeadDim);
        }
        return kPleNumHeads;
    }

    // Prefill chunk-wide deduplication: sort (row_id, slot_index) ascending for NVMe locality.
    std::vector<std::pair<int32_t, uint32_t>> order(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        order[i] = {row_ids[i], static_cast<uint32_t>(i)};
    }
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    uint8_t raw[kPleRowBytesIq4Nl];
    float deq[kPleHeadDim];
    size_t unique_count = 0;
    size_t i = 0;
    while (i < total_slots) {
        const int32_t rid = order[i].first;
        if (cache) cache->fetch_row(rid, raw, read_fn);
        else       read_fn(rid, raw);
        dequant_iq4_nl_row_f32(raw, deq);
        ++unique_count;

        do {
            const size_t slot = order[i].second;
            std::memcpy(out_emb + slot * kPleHeadDim, deq, sizeof(deq));
            ++i;
        } while (i < total_slots && order[i].first == rid);
    }
    return unique_count;
}

size_t gather_ple_embeddings_f16(const int32_t* row_ids,
                                 int num_tokens,
                                 PleRowCache* cache,
                                 const PleRowReadFn& read_fn,
                                 uint16_t* out_emb) {
    if (num_tokens <= 0) return 0;
    const size_t total_slots = static_cast<size_t>(num_tokens) * kPleNumHeads;

    if (num_tokens == 1) {
        uint8_t raw[kPleRowBytesIq4Nl];
        for (int h = 0; h < kPleNumHeads; ++h) {
            const int32_t rid = row_ids[h];
            if (cache) cache->fetch_row(rid, raw, read_fn);
            else       read_fn(rid, raw);
            dequant_iq4_nl_row_f16(raw, out_emb + static_cast<size_t>(h) * kPleHeadDim);
        }
        return kPleNumHeads;
    }

    std::vector<std::pair<int32_t, uint32_t>> order(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        order[i] = {row_ids[i], static_cast<uint32_t>(i)};
    }
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    uint8_t raw[kPleRowBytesIq4Nl];
    uint16_t deq[kPleHeadDim];
    size_t unique_count = 0;
    size_t i = 0;
    while (i < total_slots) {
        const int32_t rid = order[i].first;
        if (cache) cache->fetch_row(rid, raw, read_fn);
        else       read_fn(rid, raw);
        dequant_iq4_nl_row_f16(raw, deq);
        ++unique_count;

        do {
            const size_t slot = order[i].second;
            std::memcpy(out_emb + slot * kPleHeadDim, deq, sizeof(deq));
            ++i;
        } while (i < total_slots && order[i].first == rid);
    }
    return unique_count;
}

// ============================================================================
// Public Layer-1 PLE GPU Launchers
// ============================================================================

void ple_wait_and_load_f32(PleCoherentMailbox* dev_mailbox,
                           float* d_ple_emb_out,
                           hipStream_t stream) {
    if (dev_mailbox == nullptr || d_ple_emb_out == nullptr) {
        throw std::invalid_argument("ple_wait_and_load_f32: null pointer");
    }
    hipLaunchKernelGGL(ple_wait_and_load_f32_kernel, dim3(1u), dim3(256u), 0, stream,
                       dev_mailbox, d_ple_emb_out);
    hip_check(hipGetLastError(), "ple_wait_and_load_f32");
}

void ple_gate_and_conv_norm(const float* key_proj,
                            const float* val_proj,
                            const float* res_hc,
                            const float* w_norm_key,
                            const float* w_norm_query,
                            const float* w_norm_conv,
                            float* gated_out,
                            float* normed_out,
                            int tokens,
                            int hc,
                            int d_model,
                            float eps,
                            hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (d_model == 2048) {
        hipLaunchKernelGGL(ple_gate_and_conv_norm_2048_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           key_proj, val_proj, res_hc,
                           w_norm_key, w_norm_query, w_norm_conv,
                           gated_out, normed_out, hc, eps);
        hip_check(hipGetLastError(), "ple_gate_and_conv_norm_2048");
    } else {
        hipLaunchKernelGGL(ple_gate_and_conv_norm_generic_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           key_proj, val_proj, res_hc,
                           w_norm_key, w_norm_query, w_norm_conv,
                           gated_out, normed_out, hc, d_model, eps);
        hip_check(hipGetLastError(), "ple_gate_and_conv_norm_generic");
    }
}

void ple_dilated_conv1d_silu_add(const float* normed,
                                 const float* gated,
                                 const uint16_t* ple_conv1d_f16,
                                 float* conv_state,
                                 float* res_hc_inplace,
                                 int tokens,
                                 int channels,
                                 hipStream_t stream,
                                 bool write_back_state) {
    if (tokens <= 0 || channels <= 0) return;
    const int blocks = (channels + 255) / 256;
    if (write_back_state) {
        hipLaunchKernelGGL((ple_dilated_conv1d_silu_add_kernel<true>), dim3(blocks), dim3(256), 0, stream,
                           normed, gated, ple_conv1d_f16, conv_state, res_hc_inplace, tokens, channels);
    } else {
        hipLaunchKernelGGL((ple_dilated_conv1d_silu_add_kernel<false>), dim3(blocks), dim3(256), 0, stream,
                           normed, gated, ple_conv1d_f16, conv_state, res_hc_inplace, tokens, channels);
    }
    hip_check(hipGetLastError(), "ple_dilated_conv1d_silu_add");
}

void ple_conv_state_commit_device(const float* normed,
                                  float* conv_state,
                                  const int32_t* d_n_accept,
                                  int channels,
                                  hipStream_t stream) {
    if (channels <= 0) return;
    const int blocks = (channels + 255) / 256;
    hipLaunchKernelGGL(ple_conv_state_commit_device_kernel, dim3(blocks), dim3(256), 0, stream,
                       normed, conv_state, d_n_accept, channels);
    hip_check(hipGetLastError(), "ple_conv_state_commit_device");
}

void ple_dilated_conv1d_silu_add_batch_sessions(const float* normed,
                                                const float* gated,
                                                const uint16_t* ple_conv1d_f16,
                                                float* conv_state_base,
                                                size_t conv_session_stride_floats,
                                                const uint32_t* d_sess_ids,
                                                float* res_hc_inplace,
                                                int n_seqs,
                                                int channels,
                                                hipStream_t stream,
                                                bool write_back_state) {
    if (n_seqs <= 0 || channels <= 0) return;
    const unsigned blocks = static_cast<unsigned>((channels + 255) / 256);
    if (write_back_state) {
        hipLaunchKernelGGL((ple_dilated_conv1d_silu_add_batch_sessions_kernel<true>),
                           dim3(blocks, static_cast<unsigned>(n_seqs)), dim3(256u), 0, stream,
                           normed, gated, ple_conv1d_f16, conv_state_base,
                           conv_session_stride_floats, d_sess_ids, res_hc_inplace, 1, channels);
    } else {
        hipLaunchKernelGGL((ple_dilated_conv1d_silu_add_batch_sessions_kernel<false>),
                           dim3(blocks, static_cast<unsigned>(n_seqs)), dim3(256u), 0, stream,
                           normed, gated, ple_conv1d_f16, conv_state_base,
                           conv_session_stride_floats, d_sess_ids, res_hc_inplace, 1, channels);
    }
    hip_check(hipGetLastError(), "ple_dilated_conv1d_silu_add_batch_sessions");
}

void ple_dilated_conv1d_silu_add_verify_batch_sessions(const float* normed,
                                                       const float* gated,
                                                       const uint16_t* ple_conv1d_f16,
                                                       const float* conv_state_base,
                                                       size_t conv_session_stride_floats,
                                                       const uint32_t* d_sess_ids,
                                                       float* res_hc_inplace,
                                                       int n_seqs,
                                                       int tokens_per_seq,
                                                       int channels,
                                                       hipStream_t stream) {
    if (n_seqs <= 0 || tokens_per_seq <= 0 || channels <= 0) return;
    const unsigned blocks = static_cast<unsigned>((channels + 255) / 256);
    hipLaunchKernelGGL((ple_dilated_conv1d_silu_add_batch_sessions_kernel<false>),
                       dim3(blocks, static_cast<unsigned>(n_seqs)), dim3(256u), 0, stream,
                       normed, gated, ple_conv1d_f16, const_cast<float*>(conv_state_base),
                       conv_session_stride_floats, d_sess_ids, res_hc_inplace, tokens_per_seq, channels);
    hip_check(hipGetLastError(), "ple_dilated_conv1d_silu_add_verify_batch_sessions");
}

void ple_conv_state_commit_device_batch_sessions(const float* normed,
                                                 float* conv_state_base,
                                                 size_t conv_session_stride_floats,
                                                 const uint32_t* d_sess_ids,
                                                 const int32_t* d_n_accept,
                                                 int n_seqs,
                                                 int tokens_per_seq,
                                                 int channels,
                                                 hipStream_t stream) {
    if (n_seqs <= 0 || tokens_per_seq <= 0 || channels <= 0) return;
    const unsigned blocks = static_cast<unsigned>((channels + 255) / 256);
    hipLaunchKernelGGL(ple_conv_state_commit_device_batch_sessions_kernel,
                       dim3(blocks, static_cast<unsigned>(n_seqs)), dim3(256u), 0, stream,
                       normed, conv_state_base, conv_session_stride_floats,
                       d_sess_ids, d_n_accept, tokens_per_seq, channels);
    hip_check(hipGetLastError(), "ple_conv_state_commit_device_batch_sessions");
}

void ple_dilated_conv1d_silu_add_verify_tree(const float* normed,
                                             const float* gated,
                                             const uint16_t* ple_conv1d_f16,
                                             const float* conv_state_base,
                                             size_t conv_session_stride_floats,
                                             const uint32_t* d_sess_ids,
                                             const int32_t* d_parent,
                                             int tree_stride,
                                             float* res_hc_inplace,
                                             int n_seqs,
                                             int tokens_per_seq,
                                             int channels,
                                             hipStream_t stream) {
    if (n_seqs <= 0 || tokens_per_seq <= 0 || channels <= 0) return;
    if (tokens_per_seq > kTreeVerifyMaxNodes) {
        throw std::invalid_argument("ple_dilated_conv1d_silu_add_verify_tree: tokens_per_seq > kTreeVerifyMaxNodes");
    }
    if (tree_stride < tokens_per_seq) {
        throw std::invalid_argument("ple_dilated_conv1d_silu_add_verify_tree: tree_stride < tokens_per_seq");
    }
    if (!normed || !gated || !ple_conv1d_f16 || !conv_state_base || !d_parent || !res_hc_inplace) {
        throw std::invalid_argument("ple_dilated_conv1d_silu_add_verify_tree: null pointer");
    }
    const unsigned blocks = static_cast<unsigned>((channels + 255) / 256);
    if (d_sess_ids != nullptr) {
        hipLaunchKernelGGL((ple_dilated_conv1d_silu_add_verify_tree_kernel<true>),
                           dim3(blocks, static_cast<unsigned>(n_seqs)), dim3(256u), 0, stream,
                           normed, gated, ple_conv1d_f16, conv_state_base,
                           conv_session_stride_floats, d_sess_ids, d_parent, tree_stride,
                           res_hc_inplace, tokens_per_seq, channels);
    } else {
        hipLaunchKernelGGL((ple_dilated_conv1d_silu_add_verify_tree_kernel<false>),
                           dim3(blocks, static_cast<unsigned>(n_seqs)), dim3(256u), 0, stream,
                           normed, gated, ple_conv1d_f16, conv_state_base,
                           conv_session_stride_floats, nullptr, d_parent, tree_stride,
                           res_hc_inplace, tokens_per_seq, channels);
    }
    hip_check(hipGetLastError(), "ple_dilated_conv1d_silu_add_verify_tree");
}

void ple_conv_state_commit_device_tree(const float* normed,
                                       float* conv_state_base,
                                       size_t conv_session_stride_floats,
                                       const uint32_t* d_sess_ids,
                                       const int32_t* d_accept_nodes,
                                       int accept_stride,
                                       const int32_t* d_n_accept,
                                       int n_seqs,
                                       int tokens_per_seq,
                                       int channels,
                                       hipStream_t stream) {
    if (n_seqs <= 0 || tokens_per_seq <= 0 || channels <= 0) return;
    if (accept_stride < 1) {
        throw std::invalid_argument("ple_conv_state_commit_device_tree: accept_stride < 1");
    }
    if (!normed || !conv_state_base || !d_accept_nodes || !d_n_accept) {
        throw std::invalid_argument("ple_conv_state_commit_device_tree: null pointer");
    }
    const unsigned blocks = static_cast<unsigned>((channels + 255) / 256);
    if (d_sess_ids != nullptr) {
        hipLaunchKernelGGL((ple_conv_state_commit_device_tree_kernel<true>),
                           dim3(blocks, static_cast<unsigned>(n_seqs)), dim3(256u), 0, stream,
                           normed, conv_state_base, conv_session_stride_floats,
                           d_sess_ids, d_accept_nodes, accept_stride, d_n_accept,
                           tokens_per_seq, channels);
    } else {
        hipLaunchKernelGGL((ple_conv_state_commit_device_tree_kernel<false>),
                           dim3(blocks, static_cast<unsigned>(n_seqs)), dim3(256u), 0, stream,
                           normed, conv_state_base, conv_session_stride_floats,
                           nullptr, d_accept_nodes, accept_stride, d_n_accept,
                           tokens_per_seq, channels);
    }
    hip_check(hipGetLastError(), "ple_conv_state_commit_device_tree");
}

void ple_forward(const float* emb,
                 const g4::quant::TensorRef& ple_key,
                 const g4::quant::TensorRef& ple_value,
                 const float* w_norm_key,
                 const float* w_norm_query,
                 const float* w_norm_conv,
                 const uint16_t* ple_conv1d_f16,
                 float* conv_state,
                 float* res_hc_inplace,
                 const PleForwardScratch& scratch,
                 int tokens,
                 int hc,
                 int d_model,
                 float eps,
                 hipStream_t stream,
                 g4::quant::QuantBlas* blas,
                 g4::quant::GemvActMode mode,
                 bool write_back_state) {
    if (tokens <= 0) return;
    const int hc_dim = hc * d_model;
    if (ple_key.rows != hc_dim || ple_key.cols != kPleEmbDim) {
        throw std::invalid_argument("ple_forward: ple_key shape mismatch");
    }
    if (ple_value.rows != d_model || ple_value.cols != kPleEmbDim) {
        throw std::invalid_argument("ple_forward: ple_value shape mismatch");
    }

    if (blas != nullptr && tokens > 4) {
        blas->enqueue(ple_key, emb, scratch.key_proj, tokens, stream);
        blas->enqueue(ple_value, emb, scratch.val_proj, tokens, stream);
    } else {
        g4::quant::quant_gemv_decode(ple_key, emb, scratch.key_proj,
                                     tokens, stream, /*add_residual=*/false, mode);
        g4::quant::quant_gemv_decode(ple_value, emb, scratch.val_proj,
                                     tokens, stream, /*add_residual=*/false, mode);
    }

    ple_gate_and_conv_norm(scratch.key_proj, scratch.val_proj, res_hc_inplace,
                           w_norm_key, w_norm_query, w_norm_conv,
                           scratch.gated, scratch.normed,
                           tokens, hc, d_model, eps, stream);

    ple_dilated_conv1d_silu_add(scratch.normed, scratch.gated, ple_conv1d_f16,
                                conv_state, res_hc_inplace,
                                tokens, hc_dim, stream, write_back_state);
}

} // namespace g4::qwen4
