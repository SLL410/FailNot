// MoE Router (256->top-8 softmax+renorm), Shared Expert, and Prefill Token-Expert
// Bucketing native HIP kernels for Qwen4-35B-A3B (qwen4exp).
//
// Semantics verified line-by-line against vendor/llama.cpp commit 054a1babf3f5 (MIT License):
//   - src/models/qwen4exp.cpp:1215-1263
//   - src/llama-graph.cpp:2284-2422 (softmax -> top-k -> renorm with clamp 2^-14)
//
// Engineered for RX 7900 XTX (gfx1100, wave32) and RDNA4 (gfx1201, wave32) with
// zero VGPR/SGPR spills and zero compiler warnings.

#include "qwen4_35b_kernels.hpp"
#include "g4/gpu_arch.hpp"
#include "g4/quant/fdot2_common.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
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

__device__ __forceinline__ float4 dev_load_f4(const void* p) {
    float4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

using nt_u32x4    = uint32_t __attribute__((ext_vector_type(4)));
using nt_f32x4    = float __attribute__((ext_vector_type(4)));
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
__device__ __forceinline__ float4 dev_load_aligned_f4_nt(const float4* p) {
    if constexpr (NonTemporal) {
        const nt_f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const nt_f32x4*>(p));
        return make_float4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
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
    const uint32_t u = lo | hi;
    const uint32_t neg = (~u) & 0x20202020u;
    return (u & 0x1F1F1F1Fu) | (neg * 7u);
}

__device__ __forceinline__ uint32_t dev_unpack_q5k_4x_u8(uint32_t qs_w, uint32_t qh_w, int is_hi, int bit_shift) {
    const uint32_t lo = is_hi ? ((qs_w >> 4) & 0x0F0F0F0Fu) : (qs_w & 0x0F0F0F0Fu);
    const uint32_t hi = ((qh_w >> bit_shift) & 0x01010101u) << 4;
    return lo | hi;
}

__device__ __forceinline__ uint32_t dev_unpack_q4k_4x_u8(uint32_t qs_w, int is_hi) {
    return is_hi ? ((qs_w >> 4) & 0x0F0F0F0Fu) : (qs_w & 0x0F0F0F0Fu);
}

enum ShexpQKind : int {
    kShexpQ8_0_Packed  = 0,
    kShexpQ8_0_SoaRL   = 1,
    kShexpQ6_K_Packed  = 2,
    kShexpQ6_K_SoaRL   = 3,
    kShexpQ6_K_SoaPlan = 4,
    kShexpQ5_K_Packed  = 5,
    kShexpQ4_K_Packed  = 6,
    kShexpUnsupported  = -1,
};

inline int classify_shexp_kind(const g4::quant::TensorRef& w) noexcept {
    using g4::quant::GgmlType;
    if (w.dtype == GgmlType::Q8_0) {
        if ((w.cols % 32) != 0) return kShexpUnsupported;
        if (w.is_soa) return g4::quant::soa_q8_0_is_row_local(w.cols) ? kShexpQ8_0_SoaRL : kShexpUnsupported;
        return kShexpQ8_0_Packed;
    }
    if ((w.cols % 256) != 0) return kShexpUnsupported;
    if (w.dtype == GgmlType::Q6_K) {
        if (!w.is_soa) return kShexpQ6_K_Packed;
        return g4::quant::soa_q6_K_is_row_local(w.cols) ? kShexpQ6_K_SoaRL : kShexpQ6_K_SoaPlan;
    }
    if (w.dtype == GgmlType::Q5_K && !w.is_soa) return kShexpQ5_K_Packed;
    if (w.dtype == GgmlType::Q4_K && !w.is_soa) return kShexpQ4_K_Packed;
    return kShexpUnsupported;
}

template <bool NonTemporal>
__device__ __forceinline__ void dev_load_shexp_q16(int kind,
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
    if (kind == kShexpQ8_0_SoaRL) {
        const size_t row_bytes = static_cast<size_t>(cols >> 5) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* rp = base + static_cast<size_t>(row) * row_bytes;
        w4_out = dev_load_aligned_u4_nt<NonTemporal>(
            reinterpret_cast<const uint4*>(rp) + static_cast<size_t>(blk) * 2u + static_cast<size_t>(sub2));
        wd_out = dev_fp16_bits_to_f32(dev_load_aligned_u16_nt<NonTemporal>(
            reinterpret_cast<const uint16_t*>(rp + cols) + blk));
        return;
    }
    if (kind == kShexpQ8_0_Packed) {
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

    if (kind == kShexpQ6_K_Packed || kind == kShexpQ6_K_SoaRL || kind == kShexpQ6_K_SoaPlan) {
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
        if (kind == kShexpQ6_K_SoaRL) {
            const uint8_t* rp = base + static_cast<size_t>(row) * static_cast<size_t>(num_sb) * 210u;
            ql4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(sb) * 128u + ql_off));
            qh4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 64u + qh_off));
            sc = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(
                rp + static_cast<size_t>(num_sb) * 192u + static_cast<size_t>(sb) * 16u + sub16));
            d_bits = dev_load_aligned_u16_nt<NonTemporal>(
                reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u) + sb);
        } else if (kind == kShexpQ6_K_SoaPlan) {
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
    if (kind == kShexpQ5_K_Packed) {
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

template <bool NonTemporal>
__device__ __forceinline__ void dev_load_shexp_f16x2(int kind,
                                                     const uint8_t* __restrict__ base,
                                                     int total_rows,
                                                     int cols,
                                                     int row,
                                                     int blk,
                                                     int sub2,
                                                     g4::quant::fdot2::f16x2 (&wf_out)[8],
                                                     float& wd_out,
                                                     float& wm_out) {
    namespace f2 = g4::quant::fdot2;
    wm_out = 0.0f;
    if (kind == kShexpQ8_0_SoaRL) {
        const size_t row_bytes = static_cast<size_t>(cols >> 5) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* rp = base + static_cast<size_t>(row) * row_bytes;
        const uint4 w4 = dev_load_aligned_u4_nt<NonTemporal>(
            reinterpret_cast<const uint4*>(rp) + static_cast<size_t>(blk) * 2u + static_cast<size_t>(sub2));
        f2::unpack_i8x16_f16x2(w4, wf_out);
        wd_out = dev_fp16_bits_to_f32(dev_load_aligned_u16_nt<NonTemporal>(
            reinterpret_cast<const uint16_t*>(rp + cols) + blk));
        return;
    }
    if (kind == kShexpQ8_0_Packed) {
        const size_t row_bytes = static_cast<size_t>(cols >> 5) * sizeof(g4::quant::BlockQ8_0);
        const uint8_t* wb = base + static_cast<size_t>(row) * row_bytes +
                            static_cast<size_t>(blk) * sizeof(g4::quant::BlockQ8_0);
        wd_out = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(wb));
        const uint4 w4 = dev_load_u4_nt<NonTemporal>(wb + 2 + sub2 * 16);
        f2::unpack_i8x16_f16x2(w4, wf_out);
        return;
    }

    const int num_sb    = cols >> 8;
    const int sb        = blk >> 3;
    const int blk_in_sb = blk & 7;

    if (kind == kShexpQ6_K_Packed || kind == kShexpQ6_K_SoaRL || kind == kShexpQ6_K_SoaPlan) {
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
        if (kind == kShexpQ6_K_SoaRL) {
            const uint8_t* rp = base + static_cast<size_t>(row) * static_cast<size_t>(num_sb) * 210u;
            ql4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(sb) * 128u + ql_off));
            qh4 = dev_load_aligned_u4_nt<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 64u + qh_off));
            sc = static_cast<int8_t>(dev_load_u8_nt<NonTemporal>(
                rp + static_cast<size_t>(num_sb) * 192u + static_cast<size_t>(sb) * 16u + sub16));
            d_bits = dev_load_aligned_u16_nt<NonTemporal>(
                reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u) + sb);
        } else if (kind == kShexpQ6_K_SoaPlan) {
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
        auto unpack6 = [&](uint32_t ql_w, uint32_t qh_w) -> uint32_t {
            const uint32_t lo = ql_hi ? ((ql_w >> 4) & 0x0F0F0F0Fu) : (ql_w & 0x0F0F0F0Fu);
            const uint32_t hi = ((qh_w >> qh_shift) & 0x03030303u) << 4;
            return lo | hi;
        };
        const uint4 u4 = make_uint4(
            unpack6(ql4.x, qh4.x),
            unpack6(ql4.y, qh4.y),
            unpack6(ql4.z, qh4.z),
            unpack6(ql4.w, qh4.w));
        f2::unpack_u8x16_f16x2(u4, static_cast<_Float16>(-1056.0f), wf_out);
        wd_out = dev_fp16_bits_to_f32(d_bits) * static_cast<float>(sc);
        return;
    }

    const int g     = blk_in_sb >> 1;
    const int is_hi = blk_in_sb & 1;
    if (kind == kShexpQ5_K_Packed) {
        const uint8_t* bp = base + (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb)) * 176u;
        const float d    = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 0u));
        const float dmin = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 2u));
        uint8_t sc = 0u, m = 0u;
        dev_get_scale_min_k4<NonTemporal>(blk_in_sb, bp + 4u, sc, m);
        const uint4 qh4 = dev_load_u4_nt<NonTemporal>(bp + 16u + sub2 * 16u);
        const uint4 qs4 = dev_load_u4_nt<NonTemporal>(bp + 48u + g * 32u + sub2 * 16u);
        const uint4 u4 = make_uint4(
            dev_unpack_q5k_4x_u8(qs4.x, qh4.x, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.y, qh4.y, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.z, qh4.z, is_hi, blk_in_sb),
            dev_unpack_q5k_4x_u8(qs4.w, qh4.w, is_hi, blk_in_sb));
        f2::unpack_u8x16_f16x2(u4, static_cast<_Float16>(-1024.0f), wf_out);
        wd_out = d * static_cast<float>(sc);
        wm_out = dmin * static_cast<float>(m);
        return;
    }

    {
        const uint8_t* bp = base + (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb)) * 144u;
        const float d    = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 0u));
        const float dmin = dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(bp + 2u));
        uint8_t sc = 0u, m = 0u;
        dev_get_scale_min_k4<NonTemporal>(blk_in_sb, bp + 4u, sc, m);
        const uint4 qs4 = dev_load_u4_nt<NonTemporal>(bp + 16u + g * 32u + sub2 * 16u);
        const uint4 u4 = make_uint4(
            dev_unpack_q4k_4x_u8(qs4.x, is_hi),
            dev_unpack_q4k_4x_u8(qs4.y, is_hi),
            dev_unpack_q4k_4x_u8(qs4.z, is_hi),
            dev_unpack_q4k_4x_u8(qs4.w, is_hi));
        f2::unpack_u8x16_f16x2(u4, static_cast<_Float16>(-1024.0f), wf_out);
        wd_out = d * static_cast<float>(sc);
        wm_out = dmin * static_cast<float>(m);
    }
}

__device__ __forceinline__ float dev_dot_shexp_f16x2(const g4::quant::fdot2::f16x2 (&wf)[8],
                                                     uint4 x0,
                                                     uint4 x1,
                                                     float wd,
                                                     float wm,
                                                     bool has_min) {
#pragma clang fp contract(off)
    float term = __fmul_rn(wd, g4::quant::fdot2::dot16_f16x2(wf, x0, x1));
    if (has_min) {
        term -= wm * g4::quant::fdot2::sum16_f16(x0, x1);
    }
    return term;
}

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

template <bool NonTemporal>
__device__ __forceinline__ float dev_load_q8_0_d_pair(const void* p, int sub2, int lane) {
    (void)sub2; (void)lane;
    return dev_fp16_bits_to_f32(dev_load_u16_nt<NonTemporal>(p));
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
__device__ __forceinline__ float subwarp_reduce_max(float v) {
    if constexpr (Width >= 32) v = fmaxf(v, __shfl_xor(v, 16, 32));
    if constexpr (Width >= 16) v = fmaxf(v, __shfl_xor(v, 8, 32));
    if constexpr (Width >= 8)  v = fmaxf(v, __shfl_xor(v, 4, 32));
    if constexpr (Width >= 4)  v = fmaxf(v, __shfl_xor(v, 2, 32));
    if constexpr (Width >= 2)  v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ void wave32_argmax(float& val, int32_t& id) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov   = __shfl_xor(val, off, 32);
        const int32_t oi = __shfl_xor(id, off, 32);
        if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id  = oi;
        }
    }
}

// Double-buffered, HIP-graph-safe logical route counter target resolver.
// Uniform across all lanes -> compiles to a single scalar load + branch when disabled or skipped.
__device__ __forceinline__ uint32_t* dev_route_counter_layer_ptr(
    uint32_t* __restrict__ hits_banks,
    const RouteCounterCtrl* __restrict__ ctrl,
    uint32_t bank_stride,
    uint32_t layer_offset) {
    if (hits_banks == nullptr) return nullptr;
    if (ctrl != nullptr) {
        if (ctrl->enabled == 0u || ((ctrl->step_ticket & ctrl->sample_mask) != 0u)) {
            return nullptr;
        }
        const uint32_t bank = ctrl->active_bank & 1u;
        return hits_banks + static_cast<size_t>(bank) * static_cast<size_t>(bank_stride) +
               static_cast<size_t>(layer_offset);
    }
    return hits_banks + static_cast<size_t>(layer_offset);
}

// ============================================================================
// Kernel 1a: Fast Zero-LDS Wave32 256-Expert Softmax + Top-8 + Renorm
// Grid: ((tokens + 3) / 4), Block: 128 (4 waves of 32; 1 wave per token).
// Each lane holds 8 experts in static scalar registers p0..p7 (0 VGPR spills).
// ============================================================================
__global__ __launch_bounds__(128)
void moe_router_softmax_topk_256_8_kernel(const float* __restrict__ logits,
                                          int32_t* __restrict__ top_ids,
                                          float* __restrict__ top_weights,
                                          int tokens,
                                          uint32_t* __restrict__ route_hits_banks,
                                          const RouteCounterCtrl* __restrict__ route_ctrl,
                                          uint32_t route_bank_stride,
                                          uint32_t route_layer_offset) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (t >= tokens) return;

    const float* row = logits + static_cast<size_t>(t) * 256u;

    const float v0 = row[lane + 0];
    const float v1 = row[lane + 32];
    const float v2 = row[lane + 64];
    const float v3 = row[lane + 96];
    const float v4 = row[lane + 128];
    const float v5 = row[lane + 160];
    const float v6 = row[lane + 192];
    const float v7 = row[lane + 224];

    float max_l = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                        fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    max_l = subwarp_reduce_max<32>(max_l);

    float p0 = __expf(v0 - max_l);
    float p1 = __expf(v1 - max_l);
    float p2 = __expf(v2 - max_l);
    float p3 = __expf(v3 - max_l);
    float p4 = __expf(v4 - max_l);
    float p5 = __expf(v5 - max_l);
    float p6 = __expf(v6 - max_l);
    float p7 = __expf(v7 - max_l);

    float sum_p = (p0 + p1 + p2 + p3) + (p4 + p5 + p6 + p7);
    sum_p = subwarp_reduce_sum<32>(sum_p);
    const float inv_sum = 1.0f / sum_p;

    p0 *= inv_sum; p1 *= inv_sum; p2 *= inv_sum; p3 *= inv_sum;
    p4 *= inv_sum; p5 *= inv_sum; p6 *= inv_sum; p7 *= inv_sum;

    int32_t my_id = 0;
    float   my_p  = 0.0f;

    const float neg_inf = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        // Local argmax across lane's 8 experts (ascending IDs -> strict > preserves lower ID).
        float   best_p  = p0;
        int32_t best_id = lane + 0;
        if (p1 > best_p) { best_p = p1; best_id = lane + 32; }
        if (p2 > best_p) { best_p = p2; best_id = lane + 64; }
        if (p3 > best_p) { best_p = p3; best_id = lane + 96; }
        if (p4 > best_p) { best_p = p4; best_id = lane + 128; }
        if (p5 > best_p) { best_p = p5; best_id = lane + 160; }
        if (p6 > best_p) { best_p = p6; best_id = lane + 192; }
        if (p7 > best_p) { best_p = p7; best_id = lane + 224; }

        wave32_argmax(best_p, best_id);

        if (lane == k) {
            my_id = best_id;
            my_p  = best_p;
        }
        if (lane + 0   == best_id) p0 = neg_inf;
        if (lane + 32  == best_id) p1 = neg_inf;
        if (lane + 64  == best_id) p2 = neg_inf;
        if (lane + 96  == best_id) p3 = neg_inf;
        if (lane + 128 == best_id) p4 = neg_inf;
        if (lane + 160 == best_id) p5 = neg_inf;
        if (lane + 192 == best_id) p6 = neg_inf;
        if (lane + 224 == best_id) p7 = neg_inf;
    }

    const float w_sum = subwarp_reduce_sum<8>(my_p);
    const float denom = fmaxf(w_sum, kMoeNormMinSum);

    if (lane < 8) {
        const size_t out_idx = static_cast<size_t>(t) * 8u + static_cast<size_t>(lane);
        top_ids[out_idx]     = my_id;
        top_weights[out_idx] = my_p / denom;
        uint32_t* layer_hits = dev_route_counter_layer_ptr(
            route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
        if (layer_hits != nullptr && static_cast<uint32_t>(my_id) < 256u) {
            atomicAdd(layer_hits + my_id, 1u);
        }
    }
}

// ============================================================================
// Kernel 1b: Generic Softmax + Top-K + Renorm (num_experts <= 1024, top_k <= 32)
// Grid: (tokens), Block: 256 (8 waves of 32).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_router_softmax_topk_generic_kernel(const float* __restrict__ logits,
                                            int32_t* __restrict__ top_ids,
                                            float* __restrict__ top_weights,
                                            int num_experts,
                                            int top_k,
                                            uint32_t* __restrict__ route_hits_banks,
                                            const RouteCounterCtrl* __restrict__ route_ctrl,
                                            uint32_t route_bank_stride,
                                            uint32_t route_layer_offset) {
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   s_probs[1024];
    __shared__ float   s_wave_val[8];
    __shared__ int32_t s_wave_id[8];
    __shared__ float   s_top_p[32];
    __shared__ int32_t s_top_id[32];

    const float* row = logits + static_cast<size_t>(t) * static_cast<size_t>(num_experts);

    float max_l = -INFINITY;
    for (int e = tid; e < num_experts; e += 256) {
        max_l = fmaxf(max_l, row[e]);
    }
    max_l = subwarp_reduce_max<32>(max_l);
    if (lane == 0) s_wave_val[wave] = max_l;
    __syncthreads();

    float global_max = (lane < 8) ? s_wave_val[lane] : -INFINITY;
    global_max = __shfl(subwarp_reduce_max<8>(global_max), 0, 32);

    float sum_p = 0.0f;
    for (int e = tid; e < num_experts; e += 256) {
        const float p = expf(row[e] - global_max);
        s_probs[e] = p;
        sum_p += p;
    }
    sum_p = subwarp_reduce_sum<32>(sum_p);
    if (lane == 0) s_wave_val[wave] = sum_p;
    __syncthreads();

    float global_sum = (lane < 8) ? s_wave_val[lane] : 0.0f;
    global_sum = __shfl(subwarp_reduce_sum<8>(global_sum), 0, 32);
    const float inv_sum = 1.0f / global_sum;

    for (int e = tid; e < num_experts; e += 256) {
        s_probs[e] *= inv_sum;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float   best_p  = -INFINITY;
        int32_t best_id = num_experts;
        for (int e = tid; e < num_experts; e += 256) {
            const float p = s_probs[e];
            if (p > best_p || (p == best_p && e < best_id)) {
                best_p  = p;
                best_id = e;
            }
        }
        wave32_argmax(best_p, best_id);
        if (lane == 0) {
            s_wave_val[wave] = best_p;
            s_wave_id[wave]  = best_id;
        }
        __syncthreads();

        if (tid == 0) {
            float   wp  = s_wave_val[0];
            int32_t wid = s_wave_id[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wave_val[w] > wp || (s_wave_val[w] == wp && s_wave_id[w] < wid)) {
                    wp  = s_wave_val[w];
                    wid = s_wave_id[w];
                }
            }
            s_top_p[k]   = wp;
            s_top_id[k]  = wid;
            s_probs[wid] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid < top_k) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            w_sum += s_top_p[k];
        }
        const float denom = fmaxf(w_sum, kMoeNormMinSum);
        const size_t out_idx = static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(tid);
        const int32_t id     = s_top_id[tid];
        top_ids[out_idx]     = id;
        top_weights[out_idx] = s_top_p[tid] / denom;
        uint32_t* layer_hits = dev_route_counter_layer_ptr(
            route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
        if (layer_hits != nullptr && static_cast<uint32_t>(id) < static_cast<uint32_t>(num_experts)) {
            atomicAdd(layer_hits + id, 1u);
        }
    }
}

// ============================================================================
// Kernel 1c: High-BW Fused F32 Router Projection + Softmax + Top-8 + Renorm
// Grid: (256 experts, tokens), Block: 128 (4 waves/expert -> 1,024 waves, 0 tail on 96 CUs!).
// Each lane loads 4 float4s (16 floats -> 128 * 16 = 2048 floats, 100% coalesced 128-bit loads).
// When done_counter != nullptr: last CTA runs zero-LDS wave32 softmax+top8+renorm in-kernel
// (1 launch total!) and self-resets done_counter[t] = 0 for hipGraph replay.
// ============================================================================
__device__ __forceinline__ void wave32_softmax_top8_renorm(const float* __restrict__ row,
                                                           int32_t* __restrict__ top_ids_row,
                                                           float* __restrict__ top_weights_row,
                                                           int lane,
                                                           uint32_t* __restrict__ route_hits_banks = nullptr,
                                                           const RouteCounterCtrl* __restrict__ route_ctrl = nullptr,
                                                           uint32_t route_bank_stride = 0u,
                                                           uint32_t route_layer_offset = 0u) {
    const float v0 = row[lane + 0];
    const float v1 = row[lane + 32];
    const float v2 = row[lane + 64];
    const float v3 = row[lane + 96];
    const float v4 = row[lane + 128];
    const float v5 = row[lane + 160];
    const float v6 = row[lane + 192];
    const float v7 = row[lane + 224];

    float max_l = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                        fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    max_l = subwarp_reduce_max<32>(max_l);

    float p0 = __expf(v0 - max_l);
    float p1 = __expf(v1 - max_l);
    float p2 = __expf(v2 - max_l);
    float p3 = __expf(v3 - max_l);
    float p4 = __expf(v4 - max_l);
    float p5 = __expf(v5 - max_l);
    float p6 = __expf(v6 - max_l);
    float p7 = __expf(v7 - max_l);

    float sum_p = (p0 + p1 + p2 + p3) + (p4 + p5 + p6 + p7);
    sum_p = subwarp_reduce_sum<32>(sum_p);
    const float inv_sum = 1.0f / sum_p;

    p0 *= inv_sum; p1 *= inv_sum; p2 *= inv_sum; p3 *= inv_sum;
    p4 *= inv_sum; p5 *= inv_sum; p6 *= inv_sum; p7 *= inv_sum;

    int32_t my_id = 0;
    float   my_p  = 0.0f;
    const float neg_inf = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float   best_p  = p0;
        int32_t best_id = lane + 0;
        if (p1 > best_p) { best_p = p1; best_id = lane + 32; }
        if (p2 > best_p) { best_p = p2; best_id = lane + 64; }
        if (p3 > best_p) { best_p = p3; best_id = lane + 96; }
        if (p4 > best_p) { best_p = p4; best_id = lane + 128; }
        if (p5 > best_p) { best_p = p5; best_id = lane + 160; }
        if (p6 > best_p) { best_p = p6; best_id = lane + 192; }
        if (p7 > best_p) { best_p = p7; best_id = lane + 224; }

        wave32_argmax(best_p, best_id);

        if (lane == k) {
            my_id = best_id;
            my_p  = best_p;
        }
        if (lane + 0   == best_id) p0 = neg_inf;
        if (lane + 32  == best_id) p1 = neg_inf;
        if (lane + 64  == best_id) p2 = neg_inf;
        if (lane + 96  == best_id) p3 = neg_inf;
        if (lane + 128 == best_id) p4 = neg_inf;
        if (lane + 160 == best_id) p5 = neg_inf;
        if (lane + 192 == best_id) p6 = neg_inf;
        if (lane + 224 == best_id) p7 = neg_inf;
    }

    const float w_sum = subwarp_reduce_sum<8>(my_p);
    const float denom = fmaxf(w_sum, kMoeNormMinSum);
    if (lane < 8) {
        top_ids_row[lane]     = my_id;
        top_weights_row[lane] = my_p / denom;
        uint32_t* layer_hits = dev_route_counter_layer_ptr(
            route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
        if (layer_hits != nullptr && static_cast<uint32_t>(my_id) < 256u) {
            atomicAdd(layer_hits + my_id, 1u);
        }
    }
}

// Grid: (256 experts, tokens), Block: 128 (4 waves/expert -> 1,024 waves saturating all 96 CUs!).
// 1 expert/CTA with 4x-unrolled float4 loads + wave0-only self-resetting last-CTA softmax+top-8+renorm
// (waves 1..3 exit immediately with zero second __syncthreads()!).
template <bool NonTemporal = false>
__global__ __launch_bounds__(128)
void moe_router_f32_fused_256_kernel(const float* __restrict__ w_router_f32,
                                     const float* __restrict__ x,
                                     float* __restrict__ logits_scratch,
                                     int32_t* __restrict__ top_ids,
                                     float* __restrict__ top_weights,
                                     uint32_t* __restrict__ done_counter,
                                     int d_vec4,
                                     uint32_t* __restrict__ route_hits_banks,
                                     const RouteCounterCtrl* __restrict__ route_ctrl,
                                     uint32_t route_bank_stride,
                                     uint32_t route_layer_offset) {
    const int e    = static_cast<int>(blockIdx.x); // 0..255
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;

    const float4* wr = reinterpret_cast<const float4*>(w_router_f32) +
                       static_cast<size_t>(e) * static_cast<size_t>(d_vec4);
    const float4* x4 = reinterpret_cast<const float4*>(x) +
                       static_cast<size_t>(t) * static_cast<size_t>(d_vec4);

    float acc = 0.0f;
    if (d_vec4 == 512) {
        // Fast 4x-unrolled path for d_model == 2048 (issues 4 float4s upfront for 4x MLP!).
        const float4 xv0 = x4[tid];       const float4 vv0 = dev_load_aligned_f4_nt<NonTemporal>(wr + tid);
        const float4 xv1 = x4[tid + 128]; const float4 vv1 = dev_load_aligned_f4_nt<NonTemporal>(wr + tid + 128);
        const float4 xv2 = x4[tid + 256]; const float4 vv2 = dev_load_aligned_f4_nt<NonTemporal>(wr + tid + 256);
        const float4 xv3 = x4[tid + 384]; const float4 vv3 = dev_load_aligned_f4_nt<NonTemporal>(wr + tid + 384);
        const float p0 = __builtin_fmaf(vv0.x, xv0.x, __builtin_fmaf(vv0.y, xv0.y, __builtin_fmaf(vv0.z, xv0.z, vv0.w * xv0.w)));
        const float p1 = __builtin_fmaf(vv1.x, xv1.x, __builtin_fmaf(vv1.y, xv1.y, __builtin_fmaf(vv1.z, xv1.z, vv1.w * xv1.w)));
        const float p2 = __builtin_fmaf(vv2.x, xv2.x, __builtin_fmaf(vv2.y, xv2.y, __builtin_fmaf(vv2.z, xv2.z, vv2.w * xv2.w)));
        const float p3 = __builtin_fmaf(vv3.x, xv3.x, __builtin_fmaf(vv3.y, xv3.y, __builtin_fmaf(vv3.z, xv3.z, vv3.w * xv3.w)));
        acc = (p0 + p1) + (p2 + p3);
    } else {
        for (int i = tid; i < d_vec4; i += 128) {
            const float4 xv = x4[i];
            const float4 vv = dev_load_aligned_f4_nt<NonTemporal>(wr + i);
            acc = __builtin_fmaf(vv.x, xv.x, __builtin_fmaf(vv.y, xv.y, __builtin_fmaf(vv.z, xv.z, __builtin_fmaf(vv.w, xv.w, acc))));
        }
    }

    acc = subwarp_reduce_sum<32>(acc);
    __shared__ float s_wave[4];
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();

    if (wave == 0) {
        int last = 0;
        if (lane == 0) {
            const float sum = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3]);
            logits_scratch[static_cast<size_t>(t) * 256u + static_cast<size_t>(e)] = sum;
            if (done_counter != nullptr) {
                __threadfence();
                const uint32_t prev = atomicAdd(&done_counter[t], 1u);
                if (prev == 255u) {
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    done_counter[t] = 0u;
                    last = 1;
                }
            }
        }
        if (__shfl(last, 0, 32) != 0) {
            wave32_softmax_top8_renorm(logits_scratch + static_cast<size_t>(t) * 256u,
                                       top_ids + static_cast<size_t>(t) * 8u,
                                       top_weights + static_cast<size_t>(t) * 8u,
                                       lane,
                                       route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
        }
    }
}

// Single-weight-read tiled B=1..32 F32 router GEMV + fused wave32 softmax+top8+renorm!
// Uses the EXACT 8-wave reduction tree of 1-launch moe_router_and_shexp across ALL B=1..32!
// Grid: (256 experts, ceil(tokens / kTileB)), Block: 256 (8 waves/expert).
template <bool NonTemporal = false, int StaticTileB = 8>
__global__ __launch_bounds__(256)
void moe_router_f32_b8_kernel(const float* __restrict__ w_router_f32,
                              const float* __restrict__ x,
                              float* __restrict__ logits_scratch,
                              int32_t* __restrict__ top_ids,
                              float* __restrict__ top_weights,
                              uint32_t* __restrict__ done_counter,
                              int d_vec4,
                              int runtime_batch,
                              uint32_t* __restrict__ route_hits_banks,
                              const RouteCounterCtrl* __restrict__ route_ctrl,
                              uint32_t route_bank_stride,
                              uint32_t route_layer_offset) {
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 8;
    const int e      = static_cast<int>(blockIdx.x); // 0..255
    const int tile_y = static_cast<int>(blockIdx.y);
    const int t_base = tile_y * kTileB;
    if (t_base >= runtime_batch) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..7 (8 waves, bit-exact with B=1 moe_router_and_shexp!)
    const int lane = tid & 31;

    const float4* wr = reinterpret_cast<const float4*>(w_router_f32) +
                       static_cast<size_t>(e) * static_cast<size_t>(d_vec4);

    __shared__ float s_wave[kTileB][8];

    if (d_vec4 == 512) {
        const float4 a0 = dev_load_aligned_f4_nt<NonTemporal>(wr + tid);
        const float4 a1 = dev_load_aligned_f4_nt<NonTemporal>(wr + tid + 256);
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < runtime_batch) {
                const float4* x4 = reinterpret_cast<const float4*>(x) + static_cast<size_t>(t) * 512u;
                const float4 x0 = x4[tid];
                const float4 x1 = x4[tid + 256];
                const float acc = a0.x * x0.x + a0.y * x0.y + a0.z * x0.z + a0.w * x0.w
                                + a1.x * x1.x + a1.y * x1.y + a1.z * x1.z + a1.w * x1.w;
                const float wsum = subwarp_reduce_sum<32>(acc);
                if (lane == 0) s_wave[tl][wave] = wsum;
            }
        }
    } else {
        float acc[kTileB];
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) acc[tl] = 0.0f;

        for (int i = tid; i < d_vec4; i += 256) {
            const float4 vv = dev_load_aligned_f4_nt<NonTemporal>(wr + i);
            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < runtime_batch) {
                    const float4* x4 = reinterpret_cast<const float4*>(x) +
                                       static_cast<size_t>(t) * static_cast<size_t>(d_vec4);
                    const float4 xv = x4[i];
                    acc[tl] += vv.x * xv.x + vv.y * xv.y + vv.z * xv.z + vv.w * xv.w;
                }
            }
        }
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < runtime_batch) {
                const float wsum = subwarp_reduce_sum<32>(acc[tl]);
                if (lane == 0) s_wave[tl][wave] = wsum;
            }
        }
    }
    __syncthreads();

    if (wave < kTileB) {
        const int t = t_base + wave;
        if (StaticTileB > 0 || t < runtime_batch) {
            float s = (lane < 8) ? s_wave[wave][lane] : 0.0f;
            s = subwarp_reduce_sum<8>(s);
            if (lane == 0) {
                logits_scratch[static_cast<size_t>(t) * 256u + static_cast<size_t>(e)] = s;
                __threadfence();
            }
        }
    }

    if (done_counter != nullptr) {
        __shared__ int s_is_last;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            const uint32_t prev = atomicAdd(&done_counter[tile_y], 1u);
            if (prev == 255u) {
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                done_counter[tile_y] = 0u;
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (s_is_last != 0 && wave < kTileB) {
            const int t = t_base + wave;
            if (StaticTileB > 0 || t < runtime_batch) {
                wave32_softmax_top8_renorm(logits_scratch + static_cast<size_t>(t) * 256u,
                                           top_ids + static_cast<size_t>(t) * 8u,
                                           top_weights + static_cast<size_t>(t) * 8u,
                                           lane,
                                           route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
            }
        }
    }
}

// Phase 6 Generalized Tiled B=1..32 Shared Expert gate+up+SiLU + gate_scalar.
// Supports {Q8_0, Q6_K, Q5_K, Q4_K} (packed + SoA) with 1 single __syncthreads() across the token tile!
// Grid: (d_ff / 2, ceil(tokens / kTileB)), Block: 128 (4 waves).
template <bool HasPreQuantX, bool NonTemporal, int StaticTileB>
__global__ __launch_bounds__(128)
void shexp_gate_up_silu_gen_b_kernel(const uint8_t* __restrict__ w_gate,
                                     const uint8_t* __restrict__ w_up,
                                     const float* __restrict__ w_gate_inp_shexp,
                                     const float* __restrict__ x_f32,
                                     const g4::quant::BlockQ8_1* __restrict__ x_q8,
                                     float* __restrict__ gate_scalar_out,
                                     float* __restrict__ hidden_out,
                                     int d_ff,
                                     int num_blocks,
                                     int tokens,
                                     int gate_kind,
                                     int up_kind) {
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 8;
    const int t_base = static_cast<int>(blockIdx.y) * kTileB;
    if (t_base >= tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int r0   = static_cast<int>(blockIdx.x) * 2;
    const int r1   = r0 + 1;
    const int cols = num_blocks * 32;

    // 1. CTA (0, blockIdx.y) computes gate_scalar[t_base .. t_base + kTileB - 1] with 1 barrier total!
    if (blockIdx.x == 0) {
        const int d_vec4 = num_blocks * 8;
        const float4* wg4 = reinterpret_cast<const float4*>(w_gate_inp_shexp);
        __shared__ float s_g8[kTileB][8];
        if (d_vec4 == 512) {
            const float4 g0_lo = wg4[tid];
            const float4 g1_lo = wg4[tid + 256];
            const float4 g0_hi = wg4[tid + 128];
            const float4 g1_hi = wg4[tid + 384];
            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float4* xt4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(t) * 2048u);
                    const float4 x0_lo = xt4[tid],       x1_lo = xt4[tid + 256];
                    const float4 x0_hi = xt4[tid + 128], x1_hi = xt4[tid + 384];
                    float s_lo = g0_lo.x * x0_lo.x + g0_lo.y * x0_lo.y + g0_lo.z * x0_lo.z + g0_lo.w * x0_lo.w
                               + g1_lo.x * x1_lo.x + g1_lo.y * x1_lo.y + g1_lo.z * x1_lo.z + g1_lo.w * x1_lo.w;
                    float s_hi = g0_hi.x * x0_hi.x + g0_hi.y * x0_hi.y + g0_hi.z * x0_hi.z + g0_hi.w * x0_hi.w
                               + g1_hi.x * x1_hi.x + g1_hi.y * x1_hi.y + g1_hi.z * x1_hi.z + g1_hi.w * x1_hi.w;
                    s_lo = subwarp_reduce_sum<32>(s_lo);
                    s_hi = subwarp_reduce_sum<32>(s_hi);
                    if (lane == 0) {
                        s_g8[tl][wave]     = s_lo;
                        s_g8[tl][wave + 4] = s_hi;
                    }
                }
            }
            __syncthreads();
            if (wave == 0) {
                #pragma unroll
                for (int tl = 0; tl < kTileB; ++tl) {
                    const int t = t_base + tl;
                    if (StaticTileB > 0 || t < tokens) {
                        float tot = (lane < 8) ? s_g8[tl][lane] : 0.0f;
                        tot = subwarp_reduce_sum<8>(tot);
                        if (lane == 0) gate_scalar_out[t] = dev_sigmoid(tot);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float4* xt4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(t) * static_cast<size_t>(cols));
                    float sc_acc = 0.0f;
                    for (int i = tid; i < d_vec4; i += 128) {
                        const float4 wv = wg4[i];
                        const float4 xv = xt4[i];
                        sc_acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                    }
                    const float ws = subwarp_reduce_sum<32>(sc_acc);
                    if (lane == 0) s_g8[tl][wave] = ws;
                }
            }
            __syncthreads();
            if (tid < kTileB) {
                const int t = t_base + tid;
                if (StaticTileB > 0 || t < tokens) {
                    const float tot = (s_g8[tid][0] + s_g8[tid][1]) + (s_g8[tid][2] + s_g8[tid][3]);
                    gate_scalar_out[t] = dev_sigmoid(tot);
                }
            }
        }
    }

    const int blk_off = wave * 16 + (lane >> 1);
    const int sub2    = lane & 1;
    const bool g_has_min = (gate_kind == kShexpQ5_K_Packed) || (gate_kind == kShexpQ4_K_Packed);
    const bool u_has_min = (up_kind   == kShexpQ5_K_Packed) || (up_kind   == kShexpQ4_K_Packed);

    __shared__ float s_wave[kTileB][4][4];

    if constexpr (HasPreQuantX) {
        // Load 1 row-pair (gate, up) at a time -> 12 VGPRs for weights, 0 spills, 1 barrier total!
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int row = (ri == 0) ? r0 : ((r1 < d_ff) ? r1 : r0);
            uint4 wg, wu;
            float gd, gm, ud, um;
            dev_load_shexp_q16<NonTemporal>(gate_kind, w_gate, d_ff, cols, row, blk_off, sub2, wg, gd, gm);
            dev_load_shexp_q16<NonTemporal>(up_kind,   w_up,   d_ff, cols, row, blk_off, sub2, wu, ud, um);

            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const g4::quant::BlockQ8_1* xb =
                        x_q8 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks) + blk_off;
                    const float xd = dev_fp16_bits_to_f32(xb->d);
                    const float xs = (g_has_min || u_has_min) ? dev_fp16_bits_to_f32(xb->s) : 0.0f;
                    const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);
                    const float pg = subwarp_reduce_sum<32>(dev_dot_q16_u4(wg, x4, gd, gm, xd, xs, g_has_min));
                    const float pu = subwarp_reduce_sum<32>(dev_dot_q16_u4(wu, x4, ud, um, xd, xs, u_has_min));
                    if (lane == 0) {
                        s_wave[tl][ri * 2 + 0][wave] = pg;
                        s_wave[tl][ri * 2 + 1][wave] = pu;
                    }
                }
            }
        }
        __syncthreads();
    } else {
        // On-the-fly quantization into 2.56 KiB LDS when x_q8 == nullptr (still 1x weight read!).
        __shared__ g4::quant::LdsQ8_1 s_x[64];
        uint4 wg0, wu0, wg1, wu1;
        float gd0, gm0, ud0, um0, gd1, gm1, ud1, um1;
        dev_load_shexp_q16<NonTemporal>(gate_kind, w_gate, d_ff, cols, r0, blk_off, sub2, wg0, gd0, gm0);
        dev_load_shexp_q16<NonTemporal>(up_kind,   w_up,   d_ff, cols, r0, blk_off, sub2, wu0, ud0, um0);
        const int r1c = (r1 < d_ff) ? r1 : r0;
        dev_load_shexp_q16<NonTemporal>(gate_kind, w_gate, d_ff, cols, r1c, blk_off, sub2, wg1, gd1, gm1);
        dev_load_shexp_q16<NonTemporal>(up_kind,   w_up,   d_ff, cols, r1c, blk_off, sub2, wu1, ud1, um1);

        const int grp  = tid >> 3; // 0..15
        const int sub8 = tid & 7;  // 0..7
        #pragma unroll
        for (int tl = 0; tl < kTileB; ++tl) {
            const int t = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                const float* x_t = x_f32 + static_cast<size_t>(t) * static_cast<size_t>(cols);
                for (int b = grp; b < num_blocks; b += 16) {
                    quant_sub8_f4_to_lds_q8_1(dev_load_f4(x_t + b * 32 + sub8 * 4), sub8, &s_x[b]);
                }
                __syncthreads();
                const float xd = s_x[blk_off].d;
                const float xs = (g_has_min || u_has_min) ? s_x[blk_off].s : 0.0f;
                const uint4 x4 = dev_load_u4(s_x[blk_off].qs + sub2 * 16);
                const float pg0 = subwarp_reduce_sum<32>(dev_dot_q16_u4(wg0, x4, gd0, gm0, xd, xs, g_has_min));
                const float pu0 = subwarp_reduce_sum<32>(dev_dot_q16_u4(wu0, x4, ud0, um0, xd, xs, u_has_min));
                const float pg1 = (r1 < d_ff) ? subwarp_reduce_sum<32>(dev_dot_q16_u4(wg1, x4, gd1, gm1, xd, xs, g_has_min)) : 0.0f;
                const float pu1 = (r1 < d_ff) ? subwarp_reduce_sum<32>(dev_dot_q16_u4(wu1, x4, ud1, um1, xd, xs, u_has_min)) : 0.0f;
                if (lane == 0) {
                    s_wave[tl][0][wave] = pg0;
                    s_wave[tl][1][wave] = pu0;
                    s_wave[tl][2][wave] = pg1;
                    s_wave[tl][3][wave] = pu1;
                }
                __syncthreads();
            }
        }
    }

    if (tid < kTileB * 2) {
        const int tl = tid >> 1;
        const int ri = tid & 1;
        const int t  = t_base + tl;
        const int r  = r0 + ri;
        if ((StaticTileB > 0 || t < tokens) && r < d_ff) {
            const float gv = (s_wave[tl][ri * 2 + 0][0] + s_wave[tl][ri * 2 + 0][1]) +
                             (s_wave[tl][ri * 2 + 0][2] + s_wave[tl][ri * 2 + 0][3]);
            const float uv = (s_wave[tl][ri * 2 + 1][0] + s_wave[tl][ri * 2 + 1][1]) +
                             (s_wave[tl][ri * 2 + 1][2] + s_wave[tl][ri * 2 + 1][3]);
            hidden_out[static_cast<size_t>(t) * static_cast<size_t>(d_ff) + static_cast<size_t>(r)] =
                dev_silu(gv) * uv;
        }
    }
}

// Phase 6 Generalized Tiled B=1..32 Shared Expert down * gate_scalar (+ optional residual add).
// Supports {Q8_0, Q6_K (packed + planar SoA), Q5_K, Q4_K}!
// Grid: ((d_model + 7) / 8, ceil(tokens / kTileB)), Block: 128 (4 waves x 2 rows/wave).
template <bool AddResidual, bool NonTemporal, int StaticTileB>
__global__ __launch_bounds__(128)
void shexp_down_add_gen_b_kernel(const uint8_t* __restrict__ w_down,
                                 const float* __restrict__ hidden,
                                 const float* __restrict__ gate_scalar,
                                 float* __restrict__ moe_out_inplace,
                                 int d_model,
                                 int num_blocks,
                                 int tokens,
                                 int down_kind) {
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 8;
    const int t_base = static_cast<int>(blockIdx.y) * kTileB;
    if (t_base >= tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int cols = num_blocks * 32;

    __shared__ g4::quant::LdsQ8_1 s_h[kTileB][16];
    {
        const int grp  = tid >> 3; // 0..15
        const int sub8 = tid & 7;  // 0..7
        if (grp < num_blocks) {
            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float* h_t = hidden + static_cast<size_t>(t) * static_cast<size_t>(cols);
                    quant_sub8_f4_to_lds_q8_1(dev_load_f4(h_t + grp * 32 + sub8 * 4), sub8, &s_h[tl][grp]);
                }
            }
        }
    }
    __syncthreads();

    const int r0 = static_cast<int>(blockIdx.x) * 8 + wave * 2;
    const int r1 = r0 + 1;
    if (r0 >= d_model) return;

    const int blk  = lane >> 1; // 0..15
    const int sub2 = lane & 1;  // 0 or 1
    const bool has_min = (down_kind == kShexpQ5_K_Packed) || (down_kind == kShexpQ4_K_Packed);

    uint4 w40, w41;
    float wd0, wm0, wd1, wm1;
    dev_load_shexp_q16<NonTemporal>(down_kind, w_down, d_model, cols, r0, blk, sub2, w40, wd0, wm0);
    dev_load_shexp_q16<NonTemporal>(down_kind, w_down, d_model, cols, (r1 < d_model) ? r1 : r0, blk, sub2, w41, wd1, wm1);

    #pragma unroll
    for (int tl = 0; tl < kTileB; ++tl) {
        const int t = t_base + tl;
        if (StaticTileB > 0 || t < tokens) {
            const float xd = s_h[tl][blk].d;
            const float xs = has_min ? s_h[tl][blk].s : 0.0f;
            const uint4 x4 = dev_load_u4(s_h[tl][blk].qs + sub2 * 16);
            const float p0 = subwarp_reduce_sum<32>(dev_dot_q16_u4(w40, x4, wd0, wm0, xd, xs, has_min));
            const float p1 = (r1 < d_model) ? subwarp_reduce_sum<32>(dev_dot_q16_u4(w41, x4, wd1, wm1, xd, xs, has_min)) : 0.0f;

            if (lane == 0) {
                const float g_sc = gate_scalar[t];
                float* out_t = moe_out_inplace + static_cast<size_t>(t) * static_cast<size_t>(d_model);
                if constexpr (AddResidual) {
                    out_t[r0] = __builtin_fmaf(g_sc, p0, out_t[r0]);
                    if (r1 < d_model) out_t[r1] = __builtin_fmaf(g_sc, p1, out_t[r1]);
                } else {
                    out_t[r0] = g_sc * p0;
                    if (r1 < d_model) out_t[r1] = g_sc * p1;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2b & 2c: High-BW 2-Launch Fused Q8_0 Shared Expert Decode
//   Kernel 2b: Fused gate_shexp [512, 2048] + up_shexp [512, 2048] + SiLU*up
//              + CTA 0 simultaneously computes gate_scalar = sigmoid(dot(w_gate_inp, x))!
//              Grid: (d_ff / 2, tokens) = 256 CTAs x 128T = 1,024 waves (4x x_q8 reuse!).
//   Kernel 2c: Fused down_shexp [2048, 512] * gate_scalar + residual add into moe_out!
//              Grid: (d_model / 8, tokens) = 256 CTAs x 128T = 1,024 waves (2x s_hid reuse!).
// ============================================================================
template <bool HasPreQuantX, bool NonTemporal = false, bool SoaWeights = false>
__global__ __launch_bounds__(128)
void shexp_gate_up_silu_q8_0_kernel(const uint8_t* __restrict__ w_gate_q8_0,
                                    const uint8_t* __restrict__ w_up_q8_0,
                                    const float* __restrict__ w_gate_inp_shexp,
                                    const float* __restrict__ x_f32,
                                    const g4::quant::BlockQ8_1* __restrict__ x_q8,
                                    float* __restrict__ gate_scalar_out,
                                    float* __restrict__ hidden_out,
                                    int d_ff,
                                    int num_blocks) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.y);
    const int r0   = static_cast<int>(blockIdx.x) * 2;
    const int r1   = r0 + 1;

    // 1. Optional on-the-fly cooperative quantization of x[t, 0..2047] when x_q8 == nullptr.
    //    For d_model = 2048, num_blocks = 64 -> 64 * 40 B = 2,560 B LDS.
    __shared__ g4::quant::LdsQ8_1 s_x[64];
    const float* x_t = x_f32 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks * 32);

    if constexpr (!HasPreQuantX) {
        const int grp  = tid >> 3; // 0..15
        const int sub8 = tid & 7;  // 0..7
        for (int b = grp; b < num_blocks; b += 16) {
            const float4 xv = dev_load_f4(x_t + b * 32 + sub8 * 4);
            quant_sub8_f4_to_lds_q8_1(xv, sub8, &s_x[b]);
        }
        __syncthreads();
    }

    // 2. CTA 0 piggybacks gate_scalar[t] = sigmoid(dot(w_gate_inp_shexp, x[t])) with 0 extra launches!
    __shared__ float s_wave[4][4]; // reused below for g0, u0, g1, u1 reductions
    if (blockIdx.x == 0) {
        const int d_vec4 = num_blocks * 8; // 512 for d_model=2048
        const float4* wg4 = reinterpret_cast<const float4*>(w_gate_inp_shexp);
        const float4* xt4 = reinterpret_cast<const float4*>(x_t);
        float s_acc = 0.0f;
        for (int i = tid; i < d_vec4; i += 128) {
            const float4 wv = wg4[i];
            const float4 xv = xt4[i];
            s_acc = __builtin_fmaf(wv.x, xv.x, s_acc);
            s_acc = __builtin_fmaf(wv.y, xv.y, s_acc);
            s_acc = __builtin_fmaf(wv.z, xv.z, s_acc);
            s_acc = __builtin_fmaf(wv.w, xv.w, s_acc);
        }
        s_acc = subwarp_reduce_sum<32>(s_acc);
        if (lane == 0) s_wave[0][wave] = s_acc;
        __syncthreads();
        if (tid == 0) {
            const float tot = (s_wave[0][0] + s_wave[0][1]) + (s_wave[0][2] + s_wave[0][3]);
            gate_scalar_out[t] = dev_sigmoid(tot);
        }
        __syncthreads();
    }

    // 3. Each lane owns block b = wave * 16 + (lane >> 1), sub2 = lane & 1 (for K=2048: 1 single iter!).
    const size_t row_bytes = static_cast<size_t>(num_blocks) * sizeof(g4::quant::BlockQ8_0);
    const uint8_t* wg_r0 = w_gate_q8_0 + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* wu_r0 = w_up_q8_0   + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* wg_r1 = (r1 < d_ff) ? (w_gate_q8_0 + static_cast<size_t>(r1) * row_bytes) : wg_r0;
    const uint8_t* wu_r1 = (r1 < d_ff) ? (w_up_q8_0   + static_cast<size_t>(r1) * row_bytes) : wu_r0;

    const g4::quant::BlockQ8_1* xq_row =
        HasPreQuantX ? (x_q8 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks)) : nullptr;

    const int blk_off = wave * 16 + (lane >> 1);
    const int sub2    = lane & 1;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int b = blk_off; b < num_blocks; b += 64) {
        float xd;
        uint4 x4;
        if constexpr (HasPreQuantX) {
            const g4::quant::BlockQ8_1* xb = xq_row + b;
            xd = dev_fp16_bits_to_f32(xb->d);
            x4 = dev_load_u4(xb->qs + sub2 * 16);
        } else {
            xd = s_x[b].d;
            x4 = dev_load_u4(s_x[b].qs + sub2 * 16);
        }

        auto dot_row = [&](const uint8_t* w_row) -> float {
            float wd;
            uint4 w4;
            dev_load_q8_0_half_row<NonTemporal, SoaWeights>(w_row, num_blocks * 32, b, sub2, wd, w4);
            int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
            idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
            idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
            idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
            return (wd * xd) * static_cast<float>(idot);
        };

        g0 += dot_row(wg_r0);
        u0 += dot_row(wu_r0);
        if (r1 < d_ff) {
            g1 += dot_row(wg_r1);
            u1 += dot_row(wu_r1);
        }
    }

    g0 = subwarp_reduce_sum<32>(g0);
    u0 = subwarp_reduce_sum<32>(u0);
    g1 = subwarp_reduce_sum<32>(g1);
    u1 = subwarp_reduce_sum<32>(u1);

    if (lane == 0) {
        s_wave[0][wave] = g0;
        s_wave[1][wave] = u0;
        s_wave[2][wave] = g1;
        s_wave[3][wave] = u1;
    }
    __syncthreads();

    if (tid == 0) {
        const float gv0 = (s_wave[0][0] + s_wave[0][1]) + (s_wave[0][2] + s_wave[0][3]);
        const float uv0 = (s_wave[1][0] + s_wave[1][1]) + (s_wave[1][2] + s_wave[1][3]);
        hidden_out[static_cast<size_t>(t) * static_cast<size_t>(d_ff) + r0] = dev_silu(gv0) * uv0;
    } else if (tid == 1 && r1 < d_ff) {
        const float gv1 = (s_wave[2][0] + s_wave[2][1]) + (s_wave[2][2] + s_wave[2][3]);
        const float uv1 = (s_wave[3][0] + s_wave[3][1]) + (s_wave[3][2] + s_wave[3][3]);
        hidden_out[static_cast<size_t>(t) * static_cast<size_t>(d_ff) + r1] = dev_silu(gv1) * uv1;
    }
}

// Kernel 2c: Fused Q8_0 down_shexp [2048, 512] * gate_scalar (+ optional residual add into out).
// Grid: ((d_model + 7) / 8, tokens), Block: 128 (4 waves; each wave owns 2 rows with 2x MLP!).
template <bool AddResidual, bool NonTemporal = false, bool SoaWeights = false>
__global__ __launch_bounds__(128)
void shexp_down_add_q8_0_kernel(const uint8_t* __restrict__ w_down_q8_0,
                                const float* __restrict__ hidden,
                                const float* __restrict__ gate_scalar,
                                float* __restrict__ moe_out_inplace,
                                int d_model,
                                int num_blocks) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.y);

    // 1. Cooperatively quantize hidden[t, 0..511] (16 blocks) into 640 B LDS (1 float4/thread!).
    __shared__ g4::quant::LdsQ8_1 s_h[16];
    const float* h_t = hidden + static_cast<size_t>(t) * static_cast<size_t>(num_blocks * 32);
    {
        const int grp  = tid >> 3; // 0..15
        const int sub8 = tid & 7;  // 0..7
        if (grp < num_blocks) {
            const float4 hv = dev_load_f4(h_t + grp * 32 + sub8 * 4);
            quant_sub8_f4_to_lds_q8_1(hv, sub8, &s_h[grp]);
        }
    }
    __syncthreads();

    const int r0 = static_cast<int>(blockIdx.x) * 8 + wave * 2;
    const int r1 = r0 + 1;
    if (r0 >= d_model) return;

    const int blk  = lane >> 1; // 0..15
    const int sub2 = lane & 1;  // 0 or 1
    const float xd = s_h[blk].d;
    const uint4 x4 = dev_load_u4(s_h[blk].qs + sub2 * 16);

    const size_t row_bytes = static_cast<size_t>(num_blocks) * sizeof(g4::quant::BlockQ8_0);

    // Preload both rows r0 and r1 upfront (2x MLP!).
    const uint8_t* wr0 = w_down_q8_0 + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* wr1 = (r1 < d_model) ? (wr0 + row_bytes) : wr0;
    float wd0, wd1;
    uint4 w40, w41;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr0, num_blocks * 32, blk, sub2, wd0, w40);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(wr1, num_blocks * 32, blk, sub2, wd1, w41);

    auto dot_w = [&](uint4 w4, float wd) -> float {
        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
        return (wd * xd) * static_cast<float>(idot);
    };

    const float p0 = subwarp_reduce_sum<32>(dot_w(w40, wd0));
    const float p1 = (r1 < d_model) ? subwarp_reduce_sum<32>(dot_w(w41, wd1)) : 0.0f;

    if (lane == 0) {
        const float g_sc = gate_scalar[t];
        float* out_t = moe_out_inplace + static_cast<size_t>(t) * static_cast<size_t>(d_model);
        if constexpr (AddResidual) {
            out_t[r0] = __builtin_fmaf(g_sc, p0, out_t[r0]);
            if (r1 < d_model) {
                out_t[r1] = __builtin_fmaf(g_sc, p1, out_t[r1]);
            }
        } else {
            out_t[r0] = g_sc * p0;
            if (r1 < d_model) {
                out_t[r1] = g_sc * p1;
            }
        }
    }
}

// Phase 4C 1-Launch Super-Fused B=1 Decode Router + Shared Expert (128 CTAs x 256T):
//   Phase 0: F32 Router GEMV (2 experts/CTA) + Q8_0 SharedExp gate+up+SiLU (4 rows/CTA)
//            + CTA 32 (underloaded 2-CTA WGP on 48-WGP gfx1100) SharedExp gate_scalar.
//   Barrier: self-resetting 2-word L2 grid barrier (grid_bar[0..1]).
//   Phase 1: Q8_0 SharedExp down * gate_scalar (16 rows/CTA -> shexp_out)
//            + CTA 33 wave 0 (underloaded 2-CTA WGP) Router softmax+top-8+renorm overlapped!
// Eliminates 2 full kernel launches per layer (80 launches/tok) and hides 100% of Router softmax tail.
template <bool NonTemporal = false, bool SoaWeights = false>
__global__ __launch_bounds__(256)
void moe_router_and_shexp_128x256_q8_0_kernel(const float* __restrict__ w_router_f32,
                                              const float* __restrict__ w_gate_inp_shexp,
                                              const uint8_t* __restrict__ w_gate_q8_0,
                                              const uint8_t* __restrict__ w_up_q8_0,
                                              const uint8_t* __restrict__ w_down_q8_0,
                                              const float* __restrict__ x_f32,
                                              const g4::quant::BlockQ8_1* __restrict__ x_q8,
                                              float* __restrict__ rtr_logits,
                                              int32_t* __restrict__ top_ids,
                                              float* __restrict__ top_weights,
                                              float* __restrict__ shexp_hidden,
                                              float* __restrict__ shexp_gate_scalar,
                                              float* __restrict__ shexp_out,
                                              uint32_t* __restrict__ grid_bar,
                                              uint32_t* __restrict__ route_hits_banks,
                                              const RouteCounterCtrl* __restrict__ route_ctrl,
                                              uint32_t route_bank_stride,
                                              uint32_t route_layer_offset) {
    const int bid  = static_cast<int>(blockIdx.x); // 0..127
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int sub2 = lane & 1;

    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[1], __ATOMIC_ACQUIRE);
    }

    // Phase 0A: F32 Router GEMV (2 experts/CTA, 2 float4s/thread = 2048 floats!)
    const float4* xf = reinterpret_cast<const float4*>(x_f32);
    const float4 x0  = xf[tid];
    const float4 x1  = xf[tid + 256];
    const float4* wp0 = reinterpret_cast<const float4*>(w_router_f32 + static_cast<size_t>(bid * 2) * 2048u);
    const float4* wp1 = wp0 + 512;
    const float4 a0 = dev_load_aligned_f4_nt<NonTemporal>(wp0 + tid), a1 = dev_load_aligned_f4_nt<NonTemporal>(wp0 + tid + 256);
    const float4 b0 = dev_load_aligned_f4_nt<NonTemporal>(wp1 + tid), b1 = dev_load_aligned_f4_nt<NonTemporal>(wp1 + tid + 256);

    float d0 = a0.x * x0.x + a0.y * x0.y + a0.z * x0.z + a0.w * x0.w
             + a1.x * x1.x + a1.y * x1.y + a1.z * x1.z + a1.w * x1.w;
    float d1 = b0.x * x0.x + b0.y * x0.y + b0.z * x0.z + b0.w * x0.w
             + b1.x * x1.x + b1.y * x1.y + b1.z * x1.z + b1.w * x1.w;
    d0 = subwarp_reduce_sum<32>(d0);
    d1 = subwarp_reduce_sum<32>(d1);

    __shared__ float s_w[4][8];
    if (lane == 0) {
        s_w[0][wave] = d0;
        s_w[1][wave] = d1;
    }
    __syncthreads();
    if (wave < 2) {
        float s = (lane < 8) ? s_w[wave][lane] : 0.0f;
        s = subwarp_reduce_sum<8>(s);
        if (lane == 0) {
            rtr_logits[bid * 2 + wave] = s;
            __threadfence();
        }
    }

    // Phase 0B: Q8_0 SharedExp gate + up + SiLU (4 rows/CTA = 2 groups of 4 waves x 2 rows/group!)
    const int grp   = tid >> 7;   // 0 or 1
    const int ltid  = tid & 127;  // 0..127
    const int lwave = ltid >> 5;  // 0..3
    const int blk   = lwave * 16 + (lane >> 1); // 0..63
    const float xd  = dev_fp16_bits_to_f32(x_q8[blk].d);
    const uint4 x4  = dev_load_u4(x_q8[blk].qs + sub2 * 16);

    constexpr size_t kRowBytes64 = 64u * sizeof(g4::quant::BlockQ8_0);
    const int sr0 = bid * 4 + grp * 2;
    const uint8_t* g0r = w_gate_q8_0 + static_cast<size_t>(sr0) * kRowBytes64;
    const uint8_t* u0r = w_up_q8_0   + static_cast<size_t>(sr0) * kRowBytes64;
    const uint8_t* g1r = g0r + kRowBytes64;
    const uint8_t* u1r = u0r + kRowBytes64;

    float gd0, ud0, gd1, ud1;
    uint4 gw0, uw0, gw1, uw1;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(g0r, 2048, blk, sub2, gd0, gw0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(u0r, 2048, blk, sub2, ud0, uw0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(g1r, 2048, blk, sub2, gd1, gw1);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(u1r, 2048, blk, sub2, ud1, uw1);

    auto dot_q8 = [&](uint4 wv, float wd) -> float {
        int32_t id = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(x4.x), 0);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(x4.y), id);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(x4.z), id);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(x4.w), id);
        return subwarp_reduce_sum<32>(__fmul_rn(wd * xd, static_cast<float>(id)));
    };

    const float pg0 = dot_q8(gw0, gd0);
    const float pu0 = dot_q8(uw0, ud0);
    const float pg1 = dot_q8(gw1, gd1);
    const float pu1 = dot_q8(uw1, ud1);

    __syncthreads();
    if (lane == 0) {
        s_w[0][wave] = pg0;
        s_w[1][wave] = pu0;
        s_w[2][wave] = pg1;
        s_w[3][wave] = pu1;
    }
    __syncthreads();
    if (ltid == 0) {
        const int base = grp * 4;
        const float gv = (s_w[0][base] + s_w[0][base + 1]) + (s_w[0][base + 2] + s_w[0][base + 3]);
        const float uv = (s_w[1][base] + s_w[1][base + 1]) + (s_w[1][base + 2] + s_w[1][base + 3]);
        shexp_hidden[sr0] = dev_silu(gv) * uv;
        __threadfence();
    } else if (ltid == 1) {
        const int base = grp * 4;
        const float gv = (s_w[2][base] + s_w[2][base + 1]) + (s_w[2][base + 2] + s_w[2][base + 3]);
        const float uv = (s_w[3][base] + s_w[3][base + 1]) + (s_w[3][base + 2] + s_w[3][base + 3]);
        shexp_hidden[sr0 + 1] = dev_silu(gv) * uv;
        __threadfence();
    }

    // CTA 32 (underloaded 2-CTA WGP on 48-WGP gfx1100) computes SharedExp scalar sigmoid gate.
    if (bid == 32) {
        const float4* wg = reinterpret_cast<const float4*>(w_gate_inp_shexp);
        const float4 g0 = dev_load_aligned_f4_nt<NonTemporal>(wg + tid), g1 = dev_load_aligned_f4_nt<NonTemporal>(wg + tid + 256);
        float sg = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                 + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
        sg = subwarp_reduce_sum<32>(sg);
        __syncthreads();
        if (lane == 0) s_w[0][wave] = sg;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_w[0][lane] : 0.0f;
            tot = subwarp_reduce_sum<8>(tot);
            if (lane == 0) {
                shexp_gate_scalar[0] = dev_sigmoid(tot);
                __threadfence();
            }
        }
    }

    // Hoist Phase-1 w_down_q8_0 row-0 weight load before the 128-CTA L2 grid barrier (bit-exact).
    const int dr0  = bid * 16 + wave * 2;
    const int dblk = lane >> 1; // 0..15
    constexpr size_t kRowBytes16 = 16u * sizeof(g4::quant::BlockQ8_0);
    const uint8_t* dr0p = w_down_q8_0 + static_cast<size_t>(dr0) * kRowBytes16;
    const uint8_t* dr1p = dr0p + kRowBytes16;
    float dwd0, dwd1;
    uint4 dw0, dw1;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(dr0p, 512, dblk, sub2, dwd0, dw0);

    // Resident 128-CTA L2 grid barrier (guarantees rtr_logits, shexp_hidden, shexp_gate_scalar visible).
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[0], 1u) + 1u;
        if (arr == 128u) {
            __atomic_store_n(&grid_bar[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[1], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[1], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 1: Q8_0 SharedExp down (16 rows/CTA = 8 waves x 2 rows/wave) -> shexp_out[2048].
    __shared__ g4::quant::LdsQ8_1 s_h[16];
    if (tid < 128) {
        const int hgrp = tid >> 3; // 0..15
        const int sub8 = tid & 7;  // 0..7
        quant_sub8_f4_to_lds_q8_1(dev_load_f4(shexp_hidden + hgrp * 32 + sub8 * 4), sub8, &s_h[hgrp]);
    }
    __syncthreads();

    const float dxd = s_h[dblk].d;
    const uint4 dx4 = dev_load_u4(s_h[dblk].qs + sub2 * 16);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(dr1p, 512, dblk, sub2, dwd1, dw1);

    auto dot_down = [&](uint4 wv, float wd) -> float {
        int32_t id = dev_dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(dx4.x), 0);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(dx4.y), id);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(dx4.z), id);
        id = dev_dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(dx4.w), id);
        return subwarp_reduce_sum<32>(__fmul_rn(wd * dxd, static_cast<float>(id)));
    };
    const float p0 = dot_down(dw0, dwd0);
    const float p1 = dot_down(dw1, dwd1);
    if (lane == 0) {
        const float gs = shexp_gate_scalar[0];
        shexp_out[dr0]     = gs * p0;
        shexp_out[dr0 + 1] = gs * p1;
    }

    // CTA 33 wave 0 (underloaded 2-CTA WGP) computes Router softmax+top-8+renorm concurrently with
    // the 3-CTA WGPs' shexp_down!
    if (bid == 33 && wave == 0) {
        wave32_softmax_top8_renorm(rtr_logits, top_ids, top_weights, lane,
                                   route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
    }
}

template <bool NonTemporal, bool SoaWeights = false>
bool can_launch_rtr_shexp_128x256_resident() {
    static int cached_dev = -1;
    static bool cached_ok = false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (dev == cached_dev) return cached_ok;
    int mps = 0;
    int max_blks = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks, moe_router_and_shexp_128x256_q8_0_kernel<NonTemporal, SoaWeights>, 256, 0) != hipSuccess) {
        cached_dev = dev;
        cached_ok = false;
        return false;
    }
    cached_dev = dev;
    cached_ok = (mps > 0 && max_blks > 0 && (mps * max_blks) >= 128);
    return cached_ok;
}

// Phase 6 Generalized 1-Launch Super-Fused B in {1, 2, 4} Decode Router + Shared Expert (128 CTAs x 256T):
// Supports w_gate / w_up / w_down in {Q8_0, Q6_K, Q5_K, Q4_K} (packed or SoA) with 0 spills and
// EXACT B=1 8-wave router / 4-wave gate+up / 1-wave down reduction order!
template <int StaticB, bool NonTemporal>
__global__ __launch_bounds__(256)
void moe_router_and_shexp_128x256_gen_kernel(const float* __restrict__ w_router_f32,
                                             const float* __restrict__ w_gate_inp_shexp,
                                             const uint8_t* __restrict__ w_gate,
                                             const uint8_t* __restrict__ w_up,
                                             const uint8_t* __restrict__ w_down,
                                             const float* __restrict__ x_f32,
                                             const g4::quant::BlockQ8_1* __restrict__ x_q8,
                                             float* __restrict__ rtr_logits,
                                             int32_t* __restrict__ top_ids,
                                             float* __restrict__ top_weights,
                                             float* __restrict__ shexp_hidden,
                                             float* __restrict__ shexp_gate_scalar,
                                             float* __restrict__ shexp_out,
                                             uint32_t* __restrict__ grid_bar,
                                             int gate_kind,
                                             int up_kind,
                                             int down_kind,
                                             uint32_t* __restrict__ route_hits_banks,
                                             const RouteCounterCtrl* __restrict__ route_ctrl,
                                             uint32_t route_bank_stride,
                                             uint32_t route_layer_offset) {
    const int bid  = static_cast<int>(blockIdx.x); // 0..127
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int sub2 = lane & 1;

    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[1], __ATOMIC_ACQUIRE);
    }

    // Phase 0A: F32 Router GEMV (2 experts/CTA, 8-wave reduction across all StaticB tokens).
    __shared__ float s_rtr[StaticB][2][8];
    {
        const float4* wp0 = reinterpret_cast<const float4*>(w_router_f32 + static_cast<size_t>(bid * 2) * 2048u);
        const float4* wp1 = wp0 + 512;
        const float4 a0 = dev_load_aligned_f4_nt<NonTemporal>(wp0 + tid);
        const float4 a1 = dev_load_aligned_f4_nt<NonTemporal>(wp0 + tid + 256);
        const float4 b0 = dev_load_aligned_f4_nt<NonTemporal>(wp1 + tid);
        const float4 b1 = dev_load_aligned_f4_nt<NonTemporal>(wp1 + tid + 256);

        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(t) * 512u;
            const float4 x0  = xf[tid];
            const float4 x1  = xf[tid + 256];
            float d0 = a0.x * x0.x + a0.y * x0.y + a0.z * x0.z + a0.w * x0.w
                     + a1.x * x1.x + a1.y * x1.y + a1.z * x1.z + a1.w * x1.w;
            float d1 = b0.x * x0.x + b0.y * x0.y + b0.z * x0.z + b0.w * x0.w
                     + b1.x * x1.x + b1.y * x1.y + b1.z * x1.z + b1.w * x1.w;
            d0 = subwarp_reduce_sum<32>(d0);
            d1 = subwarp_reduce_sum<32>(d1);
            if (lane == 0) {
                s_rtr[t][0][wave] = d0;
                s_rtr[t][1][wave] = d1;
            }
        }
    }
    __syncthreads();
    if (wave < StaticB * 2) {
        const int t  = wave >> 1;
        const int ei = wave & 1;
        float s = (lane < 8) ? s_rtr[t][ei][lane] : 0.0f;
        s = subwarp_reduce_sum<8>(s);
        if (lane == 0) {
            rtr_logits[static_cast<size_t>(t) * 256u + static_cast<size_t>(bid * 2 + ei)] = s;
            __threadfence();
        }
    }

    // Phase 0B: Generalized SharedExp gate + up + SiLU (4 rows/CTA = 2 groups of 4 waves x 2 rows/group).
    const int grp   = tid >> 7;   // 0 or 1
    const int ltid  = tid & 127;  // 0..127
    const int lwave = ltid >> 5;  // 0..3
    const int blk   = lwave * 16 + (lane >> 1); // 0..63
    const int sr0   = bid * 4 + grp * 2;
    const bool g_has_min = (gate_kind == kShexpQ5_K_Packed) || (gate_kind == kShexpQ4_K_Packed);
    const bool u_has_min = (up_kind   == kShexpQ5_K_Packed) || (up_kind   == kShexpQ4_K_Packed);

    __shared__ float s_gu[StaticB][2][2][8]; // [t][ri][0=g,1=u][wave]
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        uint4 wg, wu;
        float gd, gm, ud, um;
        dev_load_shexp_q16<NonTemporal>(gate_kind, w_gate, 512, 2048, sr0 + ri, blk, sub2, wg, gd, gm);
        dev_load_shexp_q16<NonTemporal>(up_kind,   w_up,   512, 2048, sr0 + ri, blk, sub2, wu, ud, um);

        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const g4::quant::BlockQ8_1* xb = x_q8 + static_cast<size_t>(t) * 64u + blk;
            const float xd = dev_fp16_bits_to_f32(xb->d);
            const float xs = (g_has_min || u_has_min) ? dev_fp16_bits_to_f32(xb->s) : 0.0f;
            const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);
            const float pg = subwarp_reduce_sum<32>(dev_dot_q16_u4(wg, x4, gd, gm, xd, xs, g_has_min));
            const float pu = subwarp_reduce_sum<32>(dev_dot_q16_u4(wu, x4, ud, um, xd, xs, u_has_min));
            if (lane == 0) {
                s_gu[t][ri][0][wave] = pg;
                s_gu[t][ri][1][wave] = pu;
            }
        }
    }
    __syncthreads();
    if (ltid < StaticB * 2) {
        const int t    = ltid >> 1;
        const int ri   = ltid & 1;
        const int base = grp * 4;
        const float gv = (s_gu[t][ri][0][base] + s_gu[t][ri][0][base + 1]) +
                         (s_gu[t][ri][0][base + 2] + s_gu[t][ri][0][base + 3]);
        const float uv = (s_gu[t][ri][1][base] + s_gu[t][ri][1][base + 1]) +
                         (s_gu[t][ri][1][base + 2] + s_gu[t][ri][1][base + 3]);
        shexp_hidden[static_cast<size_t>(t) * 512u + static_cast<size_t>(sr0 + ri)] = dev_silu(gv) * uv;
        __threadfence();
    }

    // Phase 0C: CTA 32 computes SharedExp scalar sigmoid gate[0..StaticB-1].
    if (bid == 32) {
        const float4* wg = reinterpret_cast<const float4*>(w_gate_inp_shexp);
        const float4 g0 = dev_load_aligned_f4_nt<NonTemporal>(wg + tid);
        const float4 g1 = dev_load_aligned_f4_nt<NonTemporal>(wg + tid + 256);
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(t) * 512u;
            const float4 x0  = xf[tid];
            const float4 x1  = xf[tid + 256];
            float sg = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                     + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
            sg = subwarp_reduce_sum<32>(sg);
            if (lane == 0) s_rtr[t][0][wave] = sg;
        }
        __syncthreads();
        if (wave < StaticB) {
            float tot = (lane < 8) ? s_rtr[wave][0][lane] : 0.0f;
            tot = subwarp_reduce_sum<8>(tot);
            if (lane == 0) {
                shexp_gate_scalar[wave] = dev_sigmoid(tot);
                __threadfence();
            }
        }
    }

    // Resident 128-CTA L2 grid barrier.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[0], 1u) + 1u;
        if (arr == 128u) {
            __atomic_store_n(&grid_bar[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[1], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[1], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 1: Generalized SharedExp down (16 rows/CTA = 8 waves x 2 rows/wave) -> shexp_out[StaticB, 2048].
    __shared__ g4::quant::LdsQ8_1 s_h[StaticB][16];
    {
        constexpr int kTotalSub8 = StaticB * 128;
        for (int idx = tid; idx < kTotalSub8; idx += 256) {
            const int t    = idx >> 7;
            const int hgrp = (idx >> 3) & 15;
            const int sub8 = idx & 7;
            quant_sub8_f4_to_lds_q8_1(
                dev_load_f4(shexp_hidden + static_cast<size_t>(t) * 512u + hgrp * 32 + sub8 * 4),
                sub8, &s_h[t][hgrp]);
        }
    }
    __syncthreads();

    const int dr0  = bid * 16 + wave * 2;
    const int dblk = lane >> 1; // 0..15
    const bool d_has_min = (down_kind == kShexpQ5_K_Packed) || (down_kind == kShexpQ4_K_Packed);

    uint4 dw0, dw1;
    float dwd0, dwm0, dwd1, dwm1;
    dev_load_shexp_q16<NonTemporal>(down_kind, w_down, 2048, 512, dr0 + 0, dblk, sub2, dw0, dwd0, dwm0);
    dev_load_shexp_q16<NonTemporal>(down_kind, w_down, 2048, 512, dr0 + 1, dblk, sub2, dw1, dwd1, dwm1);

    #pragma unroll
    for (int t = 0; t < StaticB; ++t) {
        const float dxd = s_h[t][dblk].d;
        const float dxs = d_has_min ? s_h[t][dblk].s : 0.0f;
        const uint4 dx4 = dev_load_u4(s_h[t][dblk].qs + sub2 * 16);
        const float p0 = subwarp_reduce_sum<32>(dev_dot_q16_u4(dw0, dx4, dwd0, dwm0, dxd, dxs, d_has_min));
        const float p1 = subwarp_reduce_sum<32>(dev_dot_q16_u4(dw1, dx4, dwd1, dwm1, dxd, dxs, d_has_min));
        if (lane == 0) {
            const float gs = shexp_gate_scalar[t];
            float* out_t = shexp_out + static_cast<size_t>(t) * 2048u;
            out_t[dr0 + 0] = gs * p0;
            out_t[dr0 + 1] = gs * p1;
        }
    }

    // CTA 33 waves 0..StaticB-1 compute Router softmax+top-8+renorm concurrently with shexp_down!
    if (bid == 33 && wave < StaticB) {
        wave32_softmax_top8_renorm(rtr_logits + static_cast<size_t>(wave) * 256u,
                                   top_ids + static_cast<size_t>(wave) * 8u,
                                   top_weights + static_cast<size_t>(wave) * 8u,
                                   lane,
                                   route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
    }
}

template <int StaticB, bool NonTemporal>
bool can_launch_rtr_shexp_128x256_gen_resident() {
    static int cached_dev = -1;
    static bool cached_ok = false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (dev == cached_dev) return cached_ok;
    int mps = 0;
    int max_blks = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks, moe_router_and_shexp_128x256_gen_kernel<StaticB, NonTemporal>, 256, 0) != hipSuccess) {
        cached_dev = dev;
        cached_ok = false;
        return false;
    }
    cached_dev = dev;
    cached_ok = (mps > 0 && max_blks > 0 && (mps * max_blks) >= 128);
    return cached_ok;
}

// ============================================================================
// D5 FP16-Activation v_dot2_f32_f16 (f16_fdot2) Shared Expert & Fused Router+SharedExp
//   - TileB=16 single-pass (non_temporal gated on gy == 1) for B = 1..32
//   - 1-launch super-fused 128x256 exact-FP32 Router + fdot2 SharedExp for B in {1, 2, 4}
//   - 0.0e+00 B=1 == B=2..32 parity across {Q8_0, Q6_K, Q5_K, Q4_K} (packed + SoA)
// ============================================================================
template <bool HasPreF16, bool NonTemporal, int StaticTileB>
__global__ __launch_bounds__(128)
void shexp_gate_up_silu_f16_b_kernel(const uint8_t* __restrict__ w_gate,
                                     const uint8_t* __restrict__ w_up,
                                     const float* __restrict__ w_gate_inp_shexp,
                                     const float* __restrict__ x_f32,
                                     const __half* __restrict__ x_f16,
                                     float* __restrict__ gate_scalar_out,
                                     __half* __restrict__ hidden_f16_out,
                                     int d_ff,
                                     int num_blocks,
                                     int tokens,
                                     int gate_kind,
                                     int up_kind) {
    namespace f2 = g4::quant::fdot2;
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 16;
    const int t_base = static_cast<int>(blockIdx.y) * kTileB;
    if (t_base >= tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int r0   = static_cast<int>(blockIdx.x) * 2;
    const int r1   = r0 + 1;
    const int cols = num_blocks * 32;

    // 1. CTA (0, blockIdx.y) computes exact FP32 gate_scalar[t_base .. t_base + kTileB - 1]
    //    using the exact 8-wave tree of 1-launch moe_router_and_shexp_128x256_f16_kernel.
    if (blockIdx.x == 0) {
        const int d_vec4 = num_blocks * 8;
        const float4* wg4 = reinterpret_cast<const float4*>(w_gate_inp_shexp);
        __shared__ float s_g8[kTileB][8];
        if (d_vec4 == 512) {
            const float4 g0_lo = wg4[tid];
            const float4 g1_lo = wg4[tid + 256];
            const float4 g0_hi = wg4[tid + 128];
            const float4 g1_hi = wg4[tid + 384];
            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float4* xt4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(t) * 2048u);
                    const float4 x0_lo = xt4[tid],       x1_lo = xt4[tid + 256];
                    const float4 x0_hi = xt4[tid + 128], x1_hi = xt4[tid + 384];
                    float s_lo = g0_lo.x * x0_lo.x + g0_lo.y * x0_lo.y + g0_lo.z * x0_lo.z + g0_lo.w * x0_lo.w
                               + g1_lo.x * x1_lo.x + g1_lo.y * x1_lo.y + g1_lo.z * x1_lo.z + g1_lo.w * x1_lo.w;
                    float s_hi = g0_hi.x * x0_hi.x + g0_hi.y * x0_hi.y + g0_hi.z * x0_hi.z + g0_hi.w * x0_hi.w
                               + g1_hi.x * x1_hi.x + g1_hi.y * x1_hi.y + g1_hi.z * x1_hi.z + g1_hi.w * x1_hi.w;
                    s_lo = subwarp_reduce_sum<32>(s_lo);
                    s_hi = subwarp_reduce_sum<32>(s_hi);
                    if (lane == 0) {
                        s_g8[tl][wave]     = s_lo;
                        s_g8[tl][wave + 4] = s_hi;
                    }
                }
            }
            __syncthreads();
            if (wave == 0) {
                #pragma unroll
                for (int tl = 0; tl < kTileB; ++tl) {
                    const int t = t_base + tl;
                    if (StaticTileB > 0 || t < tokens) {
                        float tot = (lane < 8) ? s_g8[tl][lane] : 0.0f;
                        tot = subwarp_reduce_sum<8>(tot);
                        if (lane == 0) gate_scalar_out[t] = dev_sigmoid(tot);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float4* xt4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(t) * static_cast<size_t>(cols));
                    float sc_acc = 0.0f;
                    for (int i = tid; i < d_vec4; i += 128) {
                        const float4 wv = wg4[i];
                        const float4 xv = xt4[i];
                        sc_acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                    }
                    const float ws = subwarp_reduce_sum<32>(sc_acc);
                    if (lane == 0) s_g8[tl][wave] = ws;
                }
            }
            __syncthreads();
            if (tid < kTileB) {
                const int t = t_base + tid;
                if (StaticTileB > 0 || t < tokens) {
                    const float tot = (s_g8[tid][0] + s_g8[tid][1]) + (s_g8[tid][2] + s_g8[tid][3]);
                    gate_scalar_out[t] = dev_sigmoid(tot);
                }
            }
        }
    }

    const int blk_off = wave * 16 + (lane >> 1);
    const int sub2    = lane & 1;
    const bool g_has_min = (gate_kind == kShexpQ5_K_Packed) || (gate_kind == kShexpQ4_K_Packed);
    const bool u_has_min = (up_kind   == kShexpQ5_K_Packed) || (up_kind   == kShexpQ4_K_Packed);

    __shared__ float s_wave[kTileB][4][4];

    if constexpr (HasPreF16) {
        // Hoist 1 (gate, up) row-pair unpacked to f16x2 outside the token loop -> 20 weight VGPRs, 0 spills!
        #pragma unroll 1
        for (int ri = 0; ri < 2; ++ri) {
            const int row = (ri == 0) ? r0 : ((r1 < d_ff) ? r1 : r0);
            f2::f16x2 wg[8], wu[8];
            float gd, gm, ud, um;
            dev_load_shexp_f16x2<NonTemporal>(gate_kind, w_gate, d_ff, cols, row, blk_off, sub2, wg, gd, gm);
            dev_load_shexp_f16x2<NonTemporal>(up_kind,   w_up,   d_ff, cols, row, blk_off, sub2, wu, ud, um);

            #pragma unroll 4
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const __half* xp = x_f16 + static_cast<size_t>(t) * static_cast<size_t>(cols) +
                                       static_cast<size_t>(tid) * 16u;
                    const uint4 x0 = dev_load_u4(xp);
                    const uint4 x1 = dev_load_u4(xp + 8);
                    const float pg = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(wg, x0, x1, gd, gm, g_has_min));
                    const float pu = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(wu, x0, x1, ud, um, u_has_min));
                    if (lane == 0) {
                        s_wave[tl][ri * 2 + 0][wave] = pg;
                        s_wave[tl][ri * 2 + 1][wave] = pu;
                    }
                }
            }
        }
        __syncthreads();
    } else {
        // On-the-fly FP32 -> FP16 cast into conflict-free 4 KiB LDS (still 1x weight read across kTileB!).
        __shared__ uint4 s_x[2][128];
        #pragma unroll 1
        for (int ri = 0; ri < 2; ++ri) {
            const int row = (ri == 0) ? r0 : ((r1 < d_ff) ? r1 : r0);
            f2::f16x2 wg[8], wu[8];
            float gd, gm, ud, um;
            dev_load_shexp_f16x2<NonTemporal>(gate_kind, w_gate, d_ff, cols, row, blk_off, sub2, wg, gd, gm);
            dev_load_shexp_f16x2<NonTemporal>(up_kind,   w_up,   d_ff, cols, row, blk_off, sub2, wu, ud, um);

            #pragma unroll 1
            for (int tl = 0; tl < kTileB; ++tl) {
                const int t = t_base + tl;
                if (StaticTileB > 0 || t < tokens) {
                    const float* x_t = x_f32 + static_cast<size_t>(t) * static_cast<size_t>(cols);
                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int u = tid + pass * 128;
                        const float4 f0 = dev_load_f4(x_t + u * 8 + 0);
                        const float4 f1 = dev_load_f4(x_t + u * 8 + 4);
                        s_x[u & 1][u >> 1] = make_uint4(
                            f2::f32x2_to_u32_rn(f0.x, f0.y),
                            f2::f32x2_to_u32_rn(f0.z, f0.w),
                            f2::f32x2_to_u32_rn(f1.x, f1.y),
                            f2::f32x2_to_u32_rn(f1.z, f1.w));
                    }
                    __syncthreads();
                    const uint4 x0 = s_x[0][tid];
                    const uint4 x1 = s_x[1][tid];
                    const float pg = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(wg, x0, x1, gd, gm, g_has_min));
                    const float pu = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(wu, x0, x1, ud, um, u_has_min));
                    if (lane == 0) {
                        s_wave[tl][ri * 2 + 0][wave] = pg;
                        s_wave[tl][ri * 2 + 1][wave] = pu;
                    }
                    __syncthreads();
                }
            }
        }
    }

    if (tid < kTileB * 2) {
        const int tl = tid >> 1;
        const int ri = tid & 1;
        const int t  = t_base + tl;
        const int r  = r0 + ri;
        if ((StaticTileB > 0 || t < tokens) && r < d_ff) {
            const float gv = (s_wave[tl][ri * 2 + 0][0] + s_wave[tl][ri * 2 + 0][1]) +
                             (s_wave[tl][ri * 2 + 0][2] + s_wave[tl][ri * 2 + 0][3]);
            const float uv = (s_wave[tl][ri * 2 + 1][0] + s_wave[tl][ri * 2 + 1][1]) +
                             (s_wave[tl][ri * 2 + 1][2] + s_wave[tl][ri * 2 + 1][3]);
            hidden_f16_out[static_cast<size_t>(t) * static_cast<size_t>(d_ff) + static_cast<size_t>(r)] =
                __float2half_rn(dev_silu(gv) * uv);
        }
    }
}

template <bool AddResidual, bool NonTemporal, int StaticTileB>
__global__ __launch_bounds__(128)
void shexp_down_add_f16_b_kernel(const uint8_t* __restrict__ w_down,
                                 const __half* __restrict__ hidden_f16,
                                 const float* __restrict__ gate_scalar,
                                 float* __restrict__ moe_out_inplace,
                                 int d_model,
                                 int num_blocks,
                                 int tokens,
                                 int down_kind) {
    namespace f2 = g4::quant::fdot2;
    constexpr int kTileB = (StaticTileB > 0) ? StaticTileB : 16;
    const int t_base = static_cast<int>(blockIdx.y) * kTileB;
    if (t_base >= tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int cols = num_blocks * 32; // 512

    // Stage hidden_f16[t_base .. t_base + kTileB - 1, 0..511] in conflict-free LDS (16 KiB at kTileB=16).
    __shared__ uint4 s_h[kTileB][2][32];
    {
        constexpr int kTotalU4 = kTileB * 64;
        for (int idx = tid; idx < kTotalU4; idx += 128) {
            const int tl = idx >> 6;
            const int u  = idx & 63;
            const int t  = t_base + tl;
            if (StaticTileB > 0 || t < tokens) {
                s_h[tl][u & 1][u >> 1] = dev_load_u4(
                    hidden_f16 + static_cast<size_t>(t) * static_cast<size_t>(cols) + static_cast<size_t>(u) * 8u);
            }
        }
    }
    __syncthreads();

    const int r0 = static_cast<int>(blockIdx.x) * 8 + wave * 2;
    const int r1 = r0 + 1;
    if (r0 >= d_model) return;

    const int blk  = lane >> 1; // 0..15
    const int sub2 = lane & 1;  // 0 or 1
    const bool has_min = (down_kind == kShexpQ5_K_Packed) || (down_kind == kShexpQ4_K_Packed);

    f2::f16x2 dw0[8], dw1[8];
    float wd0, wm0, wd1, wm1;
    dev_load_shexp_f16x2<NonTemporal>(down_kind, w_down, d_model, cols, r0, blk, sub2, dw0, wd0, wm0);
    dev_load_shexp_f16x2<NonTemporal>(down_kind, w_down, d_model, cols, (r1 < d_model) ? r1 : r0, blk, sub2, dw1, wd1, wm1);

    #pragma unroll
    for (int tl = 0; tl < kTileB; ++tl) {
        const int t = t_base + tl;
        if (StaticTileB > 0 || t < tokens) {
            const uint4 x0 = s_h[tl][0][lane];
            const uint4 x1 = s_h[tl][1][lane];
            const float p0 = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(dw0, x0, x1, wd0, wm0, has_min));
            const float p1 = (r1 < d_model) ? subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(dw1, x0, x1, wd1, wm1, has_min)) : 0.0f;

            if (lane == 0) {
                const float g_sc = gate_scalar[t];
                float* out_t = moe_out_inplace + static_cast<size_t>(t) * static_cast<size_t>(d_model);
                if constexpr (AddResidual) {
                    out_t[r0] = __builtin_fmaf(g_sc, p0, out_t[r0]);
                    if (r1 < d_model) out_t[r1] = __builtin_fmaf(g_sc, p1, out_t[r1]);
                } else {
                    out_t[r0] = g_sc * p0;
                    if (r1 < d_model) out_t[r1] = g_sc * p1;
                }
            }
        }
    }
}

template <int StaticB, bool NonTemporal>
__global__ __launch_bounds__(256)
void moe_router_and_shexp_128x256_f16_kernel(const float* __restrict__ w_router_f32,
                                             const float* __restrict__ w_gate_inp_shexp,
                                             const uint8_t* __restrict__ w_gate,
                                             const uint8_t* __restrict__ w_up,
                                             const uint8_t* __restrict__ w_down,
                                             const float* __restrict__ x_f32,
                                             const __half* __restrict__ x_f16,
                                             float* __restrict__ rtr_logits,
                                             int32_t* __restrict__ top_ids,
                                             float* __restrict__ top_weights,
                                             __half* __restrict__ shexp_hidden_f16,
                                             float* __restrict__ shexp_gate_scalar,
                                             float* __restrict__ shexp_out,
                                             uint32_t* __restrict__ grid_bar,
                                             int gate_kind,
                                             int up_kind,
                                             int down_kind,
                                             uint32_t* __restrict__ route_hits_banks,
                                             const RouteCounterCtrl* __restrict__ route_ctrl,
                                             uint32_t route_bank_stride,
                                             uint32_t route_layer_offset) {
    namespace f2 = g4::quant::fdot2;
    const int bid  = static_cast<int>(blockIdx.x); // 0..127
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int sub2 = lane & 1;

    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[1], __ATOMIC_ACQUIRE);
    }

    // Phase 0A: Exact FP32 Router GEMV (2 experts/CTA, 8-wave reduction across all StaticB tokens).
    __shared__ float s_rtr[StaticB][2][8];
    {
        const float4* wp0 = reinterpret_cast<const float4*>(w_router_f32 + static_cast<size_t>(bid * 2) * 2048u);
        const float4* wp1 = wp0 + 512;
        const float4 a0 = dev_load_aligned_f4_nt<NonTemporal>(wp0 + tid);
        const float4 a1 = dev_load_aligned_f4_nt<NonTemporal>(wp0 + tid + 256);
        const float4 b0 = dev_load_aligned_f4_nt<NonTemporal>(wp1 + tid);
        const float4 b1 = dev_load_aligned_f4_nt<NonTemporal>(wp1 + tid + 256);

        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(t) * 512u;
            const float4 x0  = xf[tid];
            const float4 x1  = xf[tid + 256];
            float d0 = a0.x * x0.x + a0.y * x0.y + a0.z * x0.z + a0.w * x0.w
                     + a1.x * x1.x + a1.y * x1.y + a1.z * x1.z + a1.w * x1.w;
            float d1 = b0.x * x0.x + b0.y * x0.y + b0.z * x0.z + b0.w * x0.w
                     + b1.x * x1.x + b1.y * x1.y + b1.z * x1.z + b1.w * x1.w;
            d0 = subwarp_reduce_sum<32>(d0);
            d1 = subwarp_reduce_sum<32>(d1);
            if (lane == 0) {
                s_rtr[t][0][wave] = d0;
                s_rtr[t][1][wave] = d1;
            }
        }
    }
    __syncthreads();
    if (wave < StaticB * 2) {
        const int t  = wave >> 1;
        const int ei = wave & 1;
        float s = (lane < 8) ? s_rtr[t][ei][lane] : 0.0f;
        s = subwarp_reduce_sum<8>(s);
        if (lane == 0) {
            rtr_logits[static_cast<size_t>(t) * 256u + static_cast<size_t>(bid * 2 + ei)] = s;
            __threadfence();
        }
    }

    // Phase 0B: f16_fdot2 SharedExp gate + up + SiLU -> __half (4 rows/CTA = 2 groups of 4 waves x 2 rows/group).
    const int grp   = tid >> 7;   // 0 or 1
    const int ltid  = tid & 127;  // 0..127
    const int lwave = ltid >> 5;  // 0..3
    const int blk   = lwave * 16 + (lane >> 1); // 0..63
    const int sr0   = bid * 4 + grp * 2;
    const bool g_has_min = (gate_kind == kShexpQ5_K_Packed) || (gate_kind == kShexpQ4_K_Packed);
    const bool u_has_min = (up_kind   == kShexpQ5_K_Packed) || (up_kind   == kShexpQ4_K_Packed);

    __shared__ float s_gu[StaticB][2][2][8]; // [t][ri][0=g,1=u][wave]
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        f2::f16x2 wg[8], wu[8];
        float gd, gm, ud, um;
        dev_load_shexp_f16x2<NonTemporal>(gate_kind, w_gate, 512, 2048, sr0 + ri, blk, sub2, wg, gd, gm);
        dev_load_shexp_f16x2<NonTemporal>(up_kind,   w_up,   512, 2048, sr0 + ri, blk, sub2, wu, ud, um);

        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const __half* xp = x_f16 + static_cast<size_t>(t) * 2048u + static_cast<size_t>(ltid) * 16u;
            const uint4 x0 = dev_load_u4(xp);
            const uint4 x1 = dev_load_u4(xp + 8);
            const float pg = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(wg, x0, x1, gd, gm, g_has_min));
            const float pu = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(wu, x0, x1, ud, um, u_has_min));
            if (lane == 0) {
                s_gu[t][ri][0][wave] = pg;
                s_gu[t][ri][1][wave] = pu;
            }
        }
    }
    __syncthreads();
    if (ltid < StaticB * 2) {
        const int t    = ltid >> 1;
        const int ri   = ltid & 1;
        const int base = grp * 4;
        const float gv = (s_gu[t][ri][0][base] + s_gu[t][ri][0][base + 1]) +
                         (s_gu[t][ri][0][base + 2] + s_gu[t][ri][0][base + 3]);
        const float uv = (s_gu[t][ri][1][base] + s_gu[t][ri][1][base + 1]) +
                         (s_gu[t][ri][1][base + 2] + s_gu[t][ri][1][base + 3]);
        shexp_hidden_f16[static_cast<size_t>(t) * 512u + static_cast<size_t>(sr0 + ri)] =
            __float2half_rn(dev_silu(gv) * uv);
        __threadfence();
    }

    // Phase 0C: CTA 32 computes exact FP32 SharedExp scalar sigmoid gate[0..StaticB-1].
    if (bid == 32) {
        const float4* wg = reinterpret_cast<const float4*>(w_gate_inp_shexp);
        const float4 g0 = dev_load_aligned_f4_nt<NonTemporal>(wg + tid);
        const float4 g1 = dev_load_aligned_f4_nt<NonTemporal>(wg + tid + 256);
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(t) * 512u;
            const float4 x0  = xf[tid];
            const float4 x1  = xf[tid + 256];
            float sg = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                     + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
            sg = subwarp_reduce_sum<32>(sg);
            if (lane == 0) s_rtr[t][0][wave] = sg;
        }
        __syncthreads();
        if (wave < StaticB) {
            float tot = (lane < 8) ? s_rtr[wave][0][lane] : 0.0f;
            tot = subwarp_reduce_sum<8>(tot);
            if (lane == 0) {
                shexp_gate_scalar[wave] = dev_sigmoid(tot);
                __threadfence();
            }
        }
    }

    // Resident 128-CTA L2 grid barrier.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[0], 1u) + 1u;
        if (arr == 128u) {
            __atomic_store_n(&grid_bar[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[1], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[1], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 1: f16_fdot2 SharedExp down (16 rows/CTA = 8 waves x 2 rows/wave) -> shexp_out[StaticB, 2048].
    __shared__ uint4 s_h[StaticB][2][32];
    {
        constexpr int kTotalU4 = StaticB * 64;
        for (int idx = tid; idx < kTotalU4; idx += 256) {
            const int t = idx >> 6;
            const int u = idx & 63;
            s_h[t][u & 1][u >> 1] = dev_load_u4(
                shexp_hidden_f16 + static_cast<size_t>(t) * 512u + static_cast<size_t>(u) * 8u);
        }
    }
    __syncthreads();

    const int dr0  = bid * 16 + wave * 2;
    const int dblk = lane >> 1; // 0..15
    const bool d_has_min = (down_kind == kShexpQ5_K_Packed) || (down_kind == kShexpQ4_K_Packed);

    f2::f16x2 dw0[8], dw1[8];
    float dwd0, dwm0, dwd1, dwm1;
    dev_load_shexp_f16x2<NonTemporal>(down_kind, w_down, 2048, 512, dr0 + 0, dblk, sub2, dw0, dwd0, dwm0);
    dev_load_shexp_f16x2<NonTemporal>(down_kind, w_down, 2048, 512, dr0 + 1, dblk, sub2, dw1, dwd1, dwm1);

    #pragma unroll
    for (int t = 0; t < StaticB; ++t) {
        const uint4 x0 = s_h[t][0][lane];
        const uint4 x1 = s_h[t][1][lane];
        const float p0 = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(dw0, x0, x1, dwd0, dwm0, d_has_min));
        const float p1 = subwarp_reduce_sum<32>(dev_dot_shexp_f16x2(dw1, x0, x1, dwd1, dwm1, d_has_min));
        if (lane == 0) {
            const float gs = shexp_gate_scalar[t];
            float* out_t = shexp_out + static_cast<size_t>(t) * 2048u;
            out_t[dr0 + 0] = gs * p0;
            out_t[dr0 + 1] = gs * p1;
        }
    }

    // CTA 33 waves 0..StaticB-1 compute exact FP32 Router softmax+top-8+renorm concurrently with shexp_down!
    if (bid == 33 && wave < StaticB) {
        wave32_softmax_top8_renorm(rtr_logits + static_cast<size_t>(wave) * 256u,
                                   top_ids + static_cast<size_t>(wave) * 8u,
                                   top_weights + static_cast<size_t>(wave) * 8u,
                                   lane,
                                   route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
    }
}

template <int StaticB, bool NonTemporal>
bool can_launch_rtr_shexp_128x256_f16_resident() {
    static int cached_dev = -1;
    static bool cached_ok = false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (dev == cached_dev) return cached_ok;
    int mps = 0;
    int max_blks = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks, moe_router_and_shexp_128x256_f16_kernel<StaticB, NonTemporal>, 256, 0) != hipSuccess) {
        cached_dev = dev;
        cached_ok = false;
        return false;
    }
    cached_dev = dev;
    cached_ok = (mps > 0 && max_blks > 0 && (mps * max_blks) >= 128);
    return cached_ok;
}

// Opt1 Specialized Q8_0 (SoA / Packed) 1-Launch Super-Fused Router + f16_fdot2 Shared Expert:
//   - Zero runtime kind/has_min branching
//   - Phase 0B: 4x-MLP upfront raw loads (gw0, uw0, gw1, uw1) + RDNA3 VOPD 2x2 dual-issue for B in {2, 4}
//   - Hoists Phase-1 w_down row-0 raw load BEFORE the 128-CTA L2 grid barrier!
//   - 0.0e+00 bit-exact with B=1 & generic f16 path!
template <int StaticB, bool NonTemporal, bool SoaWeights>
__global__ __launch_bounds__(256)
void moe_router_and_shexp_128x256_f16_q8_0_kernel(const float* __restrict__ w_router_f32,
                                                  const float* __restrict__ w_gate_inp_shexp,
                                                  const uint8_t* __restrict__ w_gate_q8_0,
                                                  const uint8_t* __restrict__ w_up_q8_0,
                                                  const uint8_t* __restrict__ w_down_q8_0,
                                                  const float* __restrict__ x_f32,
                                                  const __half* __restrict__ x_f16,
                                                  float* __restrict__ rtr_logits,
                                                  int32_t* __restrict__ top_ids,
                                                  float* __restrict__ top_weights,
                                                  __half* __restrict__ shexp_hidden_f16,
                                                  float* __restrict__ shexp_gate_scalar,
                                                  float* __restrict__ shexp_out,
                                                  uint32_t* __restrict__ grid_bar,
                                                  uint32_t* __restrict__ route_hits_banks,
                                                  const RouteCounterCtrl* __restrict__ route_ctrl,
                                                  uint32_t route_bank_stride,
                                                  uint32_t route_layer_offset) {
    namespace f2 = g4::quant::fdot2;
    const int bid  = static_cast<int>(blockIdx.x); // 0..127
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int sub2 = lane & 1;

    uint32_t kgen = 0u;
    if (tid == 0) {
        kgen = __atomic_load_n(&grid_bar[1], __ATOMIC_ACQUIRE);
    }

    // Phase 0A: Exact FP32 Router GEMV (2 experts/CTA, 8-wave reduction across StaticB tokens).
    __shared__ float s_rtr[StaticB][2][8];
    {
        const float4* wp0 = reinterpret_cast<const float4*>(w_router_f32 + static_cast<size_t>(bid * 2) * 2048u);
        const float4* wp1 = wp0 + 512;
        const float4 a0 = dev_load_aligned_f4_nt<NonTemporal>(wp0 + tid);
        const float4 a1 = dev_load_aligned_f4_nt<NonTemporal>(wp0 + tid + 256);
        const float4 b0 = dev_load_aligned_f4_nt<NonTemporal>(wp1 + tid);
        const float4 b1 = dev_load_aligned_f4_nt<NonTemporal>(wp1 + tid + 256);

        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(t) * 512u;
            const float4 x0  = xf[tid];
            const float4 x1  = xf[tid + 256];
            float d0 = a0.x * x0.x + a0.y * x0.y + a0.z * x0.z + a0.w * x0.w
                     + a1.x * x1.x + a1.y * x1.y + a1.z * x1.z + a1.w * x1.w;
            float d1 = b0.x * x0.x + b0.y * x0.y + b0.z * x0.z + b0.w * x0.w
                     + b1.x * x1.x + b1.y * x1.y + b1.z * x1.z + b1.w * x1.w;
            d0 = subwarp_reduce_sum<32>(d0);
            d1 = subwarp_reduce_sum<32>(d1);
            if (lane == 0) {
                s_rtr[t][0][wave] = d0;
                s_rtr[t][1][wave] = d1;
            }
        }
    }
    __syncthreads();
    if (wave < StaticB * 2) {
        const int t  = wave >> 1;
        const int ei = wave & 1;
        float s = (lane < 8) ? s_rtr[t][ei][lane] : 0.0f;
        s = subwarp_reduce_sum<8>(s);
        if (lane == 0) {
            rtr_logits[static_cast<size_t>(t) * 256u + static_cast<size_t>(bid * 2 + ei)] = s;
            __threadfence();
        }
    }

    // Phase 0B: 4x-MLP specialized Q8_0 SharedExp gate + up + SiLU -> __half.
    const int grp   = tid >> 7;   // 0 or 1
    const int ltid  = tid & 127;  // 0..127
    const int lwave = ltid >> 5;  // 0..3
    const int blk   = lwave * 16 + (lane >> 1); // 0..63
    const int sr0   = bid * 4 + grp * 2;
    constexpr size_t kRowBytes64 = 64u * sizeof(g4::quant::BlockQ8_0);
    const uint8_t* g0r = w_gate_q8_0 + static_cast<size_t>(sr0) * kRowBytes64;
    const uint8_t* u0r = w_up_q8_0   + static_cast<size_t>(sr0) * kRowBytes64;

    float gd0, ud0, gd1, ud1;
    uint4 gw0, uw0, gw1, uw1;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(g0r,               2048, blk, sub2, gd0, gw0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(u0r,               2048, blk, sub2, ud0, uw0);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(g0r + kRowBytes64, 2048, blk, sub2, gd1, gw1);
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(u0r + kRowBytes64, 2048, blk, sub2, ud1, uw1);

    __shared__ float s_gu[StaticB][2][2][8]; // [t][ri][0=g,1=u][wave]
    if constexpr (StaticB == 1) {
        const __half* xp = x_f16 + static_cast<size_t>(ltid) * 16u;
        const uint4 x0 = dev_load_u4(xp);
        const uint4 x1 = dev_load_u4(xp + 8);
        auto dot_gu = [&](uint4 wv, float wd) -> float {
            f2::f16x2 wf[8];
            f2::unpack_i8x16_f16x2(wv, wf);
            return subwarp_reduce_sum<32>(__fmul_rn(wd, f2::dot16_f16x2(wf, x0, x1)));
        };
        const float pg0 = dot_gu(gw0, gd0);
        const float pu0 = dot_gu(uw0, ud0);
        const float pg1 = dot_gu(gw1, gd1);
        const float pu1 = dot_gu(uw1, ud1);
        if (lane == 0) {
            s_gu[0][0][0][wave] = pg0;
            s_gu[0][0][1][wave] = pu0;
            s_gu[0][1][0][wave] = pg1;
            s_gu[0][1][1][wave] = pu1;
        }
    } else {
        auto run_gu_row = [&](uint4 gwv, float gwd, uint4 uwv, float uwd, int ri) {
            f2::f16x2 wfg[8], wfu[8];
            f2::unpack_i8x16_f16x2(gwv, wfg);
            f2::unpack_i8x16_f16x2(uwv, wfu);
            #pragma unroll
            for (int t = 0; t < StaticB; t += 2) {
                const __half* xpa = x_f16 + static_cast<size_t>(t) * 2048u + static_cast<size_t>(ltid) * 16u;
                const __half* xpb = xpa + 2048u;
                const uint4 x0a = dev_load_u4(xpa), x1a = dev_load_u4(xpa + 8);
                const uint4 x0b = dev_load_u4(xpb), x1b = dev_load_u4(xpb + 8);
                float o00, o01, o10, o11;
                dev_dot16_2x2_f16x2(wfg, wfu, x0a, x1a, x0b, x1b, o00, o01, o10, o11);
                const float pg0 = subwarp_reduce_sum<32>(__fmul_rn(gwd, o00));
                const float pg1 = subwarp_reduce_sum<32>(__fmul_rn(gwd, o01));
                const float pu0 = subwarp_reduce_sum<32>(__fmul_rn(uwd, o10));
                const float pu1 = subwarp_reduce_sum<32>(__fmul_rn(uwd, o11));
                if (lane == 0) {
                    s_gu[t + 0][ri][0][wave] = pg0;
                    s_gu[t + 1][ri][0][wave] = pg1;
                    s_gu[t + 0][ri][1][wave] = pu0;
                    s_gu[t + 1][ri][1][wave] = pu1;
                }
            }
        };
        run_gu_row(gw0, gd0, uw0, ud0, 0);
        run_gu_row(gw1, gd1, uw1, ud1, 1);
    }
    __syncthreads();
    if (ltid < StaticB * 2) {
        const int t    = ltid >> 1;
        const int ri   = ltid & 1;
        const int base = grp * 4;
        const float gv = (s_gu[t][ri][0][base] + s_gu[t][ri][0][base + 1]) +
                         (s_gu[t][ri][0][base + 2] + s_gu[t][ri][0][base + 3]);
        const float uv = (s_gu[t][ri][1][base] + s_gu[t][ri][1][base + 1]) +
                         (s_gu[t][ri][1][base + 2] + s_gu[t][ri][1][base + 3]);
        shexp_hidden_f16[static_cast<size_t>(t) * 512u + static_cast<size_t>(sr0 + ri)] =
            __float2half_rn(dev_silu(gv) * uv);
        __threadfence();
    }

    // Phase 0C: CTA 32 computes exact FP32 SharedExp scalar sigmoid gate[0..StaticB-1].
    if (bid == 32) {
        const float4* wg = reinterpret_cast<const float4*>(w_gate_inp_shexp);
        const float4 g0 = dev_load_aligned_f4_nt<NonTemporal>(wg + tid);
        const float4 g1 = dev_load_aligned_f4_nt<NonTemporal>(wg + tid + 256);
        #pragma unroll
        for (int t = 0; t < StaticB; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(t) * 512u;
            const float4 x0  = xf[tid];
            const float4 x1  = xf[tid + 256];
            float sg = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                     + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
            sg = subwarp_reduce_sum<32>(sg);
            if (lane == 0) s_rtr[t][0][wave] = sg;
        }
        __syncthreads();
        if (wave < StaticB) {
            float tot = (lane < 8) ? s_rtr[wave][0][lane] : 0.0f;
            tot = subwarp_reduce_sum<8>(tot);
            if (lane == 0) {
                shexp_gate_scalar[wave] = dev_sigmoid(tot);
                __threadfence();
            }
        }
    }

    // Hoist Phase-1 w_down_q8_0 row-0 raw weight load BEFORE the 128-CTA L2 grid barrier!
    const int dr0  = bid * 16 + wave * 2;
    const int dblk = lane >> 1; // 0..15
    constexpr size_t kRowBytes16 = 16u * sizeof(g4::quant::BlockQ8_0);
    const uint8_t* dr0p = w_down_q8_0 + static_cast<size_t>(dr0) * kRowBytes16;
    float dwd0, dwd1;
    uint4 dw0, dw1;
    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(dr0p, 512, dblk, sub2, dwd0, dw0);

    // Resident 128-CTA L2 grid barrier.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t arr = atomicAdd(&grid_bar[0], 1u) + 1u;
        if (arr == 128u) {
            __atomic_store_n(&grid_bar[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&grid_bar[1], kgen + 1u, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&grid_bar[1], __ATOMIC_ACQUIRE) == kgen) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // Phase 1: Specialized Q8_0 SharedExp down -> shexp_out[StaticB, 2048].
    __shared__ uint4 s_h[StaticB][2][32];
    {
        constexpr int kTotalU4 = StaticB * 64;
        for (int idx = tid; idx < kTotalU4; idx += 256) {
            const int t = idx >> 6;
            const int u = idx & 63;
            s_h[t][u & 1][u >> 1] = dev_load_u4(
                shexp_hidden_f16 + static_cast<size_t>(t) * 512u + static_cast<size_t>(u) * 8u);
        }
    }
    __syncthreads();

    dev_load_q8_0_half_row<NonTemporal, SoaWeights>(dr0p + kRowBytes16, 512, dblk, sub2, dwd1, dw1);

    if constexpr (StaticB == 1) {
        const uint4 x0 = s_h[0][0][lane];
        const uint4 x1 = s_h[0][1][lane];
        f2::f16x2 wf[8];
        f2::unpack_i8x16_f16x2(dw0, wf);
        const float p0 = subwarp_reduce_sum<32>(__fmul_rn(dwd0, f2::dot16_f16x2(wf, x0, x1)));
        f2::unpack_i8x16_f16x2(dw1, wf);
        const float p1 = subwarp_reduce_sum<32>(__fmul_rn(dwd1, f2::dot16_f16x2(wf, x0, x1)));
        if (lane == 0) {
            const float gs = shexp_gate_scalar[0];
            shexp_out[dr0 + 0] = gs * p0;
            shexp_out[dr0 + 1] = gs * p1;
        }
    } else {
        f2::f16x2 wf0[8], wf1[8];
        f2::unpack_i8x16_f16x2(dw0, wf0);
        f2::unpack_i8x16_f16x2(dw1, wf1);
        #pragma unroll
        for (int t = 0; t < StaticB; t += 2) {
            const uint4 x0a = s_h[t + 0][0][lane], x1a = s_h[t + 0][1][lane];
            const uint4 x0b = s_h[t + 1][0][lane], x1b = s_h[t + 1][1][lane];
            float o00, o01, o10, o11;
            dev_dot16_2x2_f16x2(wf0, wf1, x0a, x1a, x0b, x1b, o00, o01, o10, o11);
            const float p00 = subwarp_reduce_sum<32>(__fmul_rn(dwd0, o00));
            const float p01 = subwarp_reduce_sum<32>(__fmul_rn(dwd0, o01));
            const float p10 = subwarp_reduce_sum<32>(__fmul_rn(dwd1, o10));
            const float p11 = subwarp_reduce_sum<32>(__fmul_rn(dwd1, o11));
            if (lane == 0) {
                const float gs0 = shexp_gate_scalar[t + 0];
                const float gs1 = shexp_gate_scalar[t + 1];
                float* out0 = shexp_out + static_cast<size_t>(t + 0) * 2048u;
                float* out1 = shexp_out + static_cast<size_t>(t + 1) * 2048u;
                out0[dr0 + 0] = gs0 * p00;
                out0[dr0 + 1] = gs0 * p10;
                out1[dr0 + 0] = gs1 * p01;
                out1[dr0 + 1] = gs1 * p11;
            }
        }
    }

    if (bid == 33 && wave < StaticB) {
        wave32_softmax_top8_renorm(rtr_logits + static_cast<size_t>(wave) * 256u,
                                   top_ids + static_cast<size_t>(wave) * 8u,
                                   top_weights + static_cast<size_t>(wave) * 8u,
                                   lane,
                                   route_hits_banks, route_ctrl, route_bank_stride, route_layer_offset);
    }
}

template <int StaticB, bool NonTemporal, bool SoaWeights>
bool can_launch_rtr_shexp_128x256_f16_q8_0_resident() {
    static int cached_dev = -1;
    static bool cached_ok = false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (dev == cached_dev) return cached_ok;
    int mps = 0;
    int max_blks = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks, moe_router_and_shexp_128x256_f16_q8_0_kernel<StaticB, NonTemporal, SoaWeights>, 256, 0) != hipSuccess) {
        cached_dev = dev;
        cached_ok = false;
        return false;
    }
    cached_dev = dev;
    cached_ok = (mps > 0 && max_blks > 0 && (mps * max_blks) >= 128);
    return cached_ok;
}

// ============================================================================
// Kernel 2: Shared Expert Scalar Sigmoid Gate
// Grid: (tokens), Block: 256 (8 waves of 32).
// ============================================================================
__global__ __launch_bounds__(256)
void shared_expert_gate_scalar_kernel(const float* __restrict__ w_gate_inp_shexp,
                                      const float* __restrict__ x,
                                      float* __restrict__ shared_gate_out,
                                      int d_model) {
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* x_t = x + static_cast<size_t>(t) * static_cast<size_t>(d_model);
    float acc = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        acc += w_gate_inp_shexp[d] * x_t[d];
    }
    acc = subwarp_reduce_sum<32>(acc);

    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();

    if (wave == 0) {
        float total = (lane < 8) ? s_wave[lane] : 0.0f;
        total = subwarp_reduce_sum<8>(total);
        if (lane == 0) {
            shared_gate_out[t] = dev_sigmoid(total);
        }
    }
}

// ============================================================================
// Kernel 3: Shared Expert SwiGLU & Gated Residual Add
// ============================================================================
__global__ __launch_bounds__(256)
void shared_expert_swiglu_kernel(const float* __restrict__ gate_proj,
                                 const float* __restrict__ up_proj,
                                 float* __restrict__ hidden_out,
                                 int total) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    hidden_out[idx] = dev_silu(gate_proj[idx]) * up_proj[idx];
}

__global__ __launch_bounds__(256)
void shared_expert_gated_add_vec4_kernel(const float* __restrict__ moe_out,
                                         const float* __restrict__ shexp_down,
                                         const float* __restrict__ shared_gate,
                                         float* __restrict__ out,
                                         int tokens,
                                         int d_vec4) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_vec4;
    if (tid >= total) return;
    const int t = tid / d_vec4;
    const float g = shared_gate[t];
    const float4 m = reinterpret_cast<const float4*>(moe_out)[tid];
    const float4 s = reinterpret_cast<const float4*>(shexp_down)[tid];
    float4 r;
    r.x = m.x + g * s.x;
    r.y = m.y + g * s.y;
    r.z = m.z + g * s.z;
    r.w = m.w + g * s.w;
    reinterpret_cast<float4*>(out)[tid] = r;
}

__global__ __launch_bounds__(256)
void shared_expert_gated_add_scalar_kernel(const float* __restrict__ moe_out,
                                           const float* __restrict__ shexp_down,
                                           const float* __restrict__ shared_gate,
                                           float* __restrict__ out,
                                           int tokens,
                                           int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    out[tid] = moe_out[tid] + shared_gate[t] * shexp_down[tid];
}

// ============================================================================
// Kernel 4: Prefill Token-Expert Gather & Atomic-Free Weighted Reduction
// ============================================================================
__global__ __launch_bounds__(256)
void moe_gather_tokens_vec4_kernel(const float* __restrict__ x,
                                   const int32_t* __restrict__ sorted_token_ids,
                                   float* __restrict__ x_gathered,
                                   int total_assignments,
                                   int d_vec4) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = total_assignments * d_vec4;
    if (tid >= total) return;
    const int s = tid / d_vec4;
    const int v = tid - s * d_vec4;
    const int src_t = sorted_token_ids[s];
    reinterpret_cast<float4*>(x_gathered)[tid] =
        reinterpret_cast<const float4*>(x)[static_cast<size_t>(src_t) * d_vec4 + v];
}

__global__ __launch_bounds__(256)
void moe_gather_tokens_scalar_kernel(const float* __restrict__ x,
                                     const int32_t* __restrict__ sorted_token_ids,
                                     float* __restrict__ x_gathered,
                                     int total_assignments,
                                     int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = total_assignments * d_model;
    if (tid >= total) return;
    const int s = tid / d_model;
    const int d = tid - s * d_model;
    const int src_t = sorted_token_ids[s];
    x_gathered[tid] = x[static_cast<size_t>(src_t) * d_model + d];
}

__global__ __launch_bounds__(256)
void moe_gather_weighted_sum_vec4_kernel(const float* __restrict__ expert_outs,
                                         const int32_t* __restrict__ token_slot_to_sorted,
                                         const float* __restrict__ top_weights,
                                         float* __restrict__ out,
                                         int tokens,
                                         int top_k,
                                         int d_vec4) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_vec4;
    if (tid >= total) return;
    const int t = tid / d_vec4;
    const int v = tid - t * d_vec4;

    const float4* e4 = reinterpret_cast<const float4*>(expert_outs);
    const int32_t* slot_map = token_slot_to_sorted + static_cast<size_t>(t) * top_k;
    const float* w_t = top_weights + static_cast<size_t>(t) * top_k;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (top_k == 8) {
#pragma clang fp contract(off)
        // Balanced pair reduction matching B=1 k_moe_down_wsum_par8 (no FMA contraction!):
        //   ((w0*e0 + w1*e1) + (w2*e2 + w3*e3)) + ((w4*e4 + w5*e5) + (w6*e6 + w7*e7))
        float4 p[4];
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float w0 = w_t[pair * 2 + 0];
            const float w1 = w_t[pair * 2 + 1];
            const float4 ev0 = e4[static_cast<size_t>(slot_map[pair * 2 + 0]) * d_vec4 + v];
            const float4 ev1 = e4[static_cast<size_t>(slot_map[pair * 2 + 1]) * d_vec4 + v];
            p[pair] = make_float4(
                (w0 * ev0.x) + (w1 * ev1.x),
                (w0 * ev0.y) + (w1 * ev1.y),
                (w0 * ev0.z) + (w1 * ev1.z),
                (w0 * ev0.w) + (w1 * ev1.w));
        }
        acc.x = (p[0].x + p[1].x) + (p[2].x + p[3].x);
        acc.y = (p[0].y + p[1].y) + (p[2].y + p[3].y);
        acc.z = (p[0].z + p[1].z) + (p[2].z + p[3].z);
        acc.w = (p[0].w + p[1].w) + (p[2].w + p[3].w);
    } else {
        for (int k = 0; k < top_k; ++k) {
            const float w = w_t[k];
            const int32_t s = slot_map[k];
            const float4 ev = e4[static_cast<size_t>(s) * d_vec4 + v];
            acc.x += w * ev.x;
            acc.y += w * ev.y;
            acc.z += w * ev.z;
            acc.w += w * ev.w;
        }
    }
    reinterpret_cast<float4*>(out)[tid] = acc;
}

__global__ __launch_bounds__(256)
void moe_gather_weighted_sum_scalar_kernel(const float* __restrict__ expert_outs,
                                           const int32_t* __restrict__ token_slot_to_sorted,
                                           const float* __restrict__ top_weights,
                                           float* __restrict__ out,
                                           int tokens,
                                           int top_k,
                                           int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;

    const int32_t* slot_map = token_slot_to_sorted + static_cast<size_t>(t) * top_k;
    const float* w_t = top_weights + static_cast<size_t>(t) * top_k;

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        acc += w_t[k] * expert_outs[static_cast<size_t>(slot_map[k]) * d_model + d];
    }
    out[tid] = acc;
}

// ============================================================================
// Kernel 6: Zero-Sync Single-CTA GPU MoE Bucketing (num_experts == 256)
// Grid: 1 CTA, Block: 256 threads (8 wave32s; 1 thread per expert).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_build_buckets_gpu_256_kernel(const int32_t* __restrict__ top_ids,
                                      const float* __restrict__ top_weights,
                                      int32_t* __restrict__ expert_offsets,
                                      int32_t* __restrict__ sorted_token_ids,
                                      float* __restrict__ sorted_weights,
                                      int32_t* __restrict__ token_slot_to_sorted,
                                      int32_t* __restrict__ active_experts_out,
                                      int32_t* __restrict__ num_active_out,
                                      int total_assignments,
                                      int top_k,
                                      float* __restrict__ zero_out,
                                      int zero_out_floats) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_wave_sums[8];
    __shared__ int32_t s_wave_prefix[8];

    s_counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_assignments; i += 256) {
        const int32_t e = top_ids[i];
        if (static_cast<uint32_t>(e) < 256u) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int32_t v = s_counts[tid];
    int32_t x = v;
    {
        int32_t t = __shfl_up(x, 1, 32);  if (lane >= 1)  x += t;
        t = __shfl_up(x, 2, 32);          if (lane >= 2)  x += t;
        t = __shfl_up(x, 4, 32);          if (lane >= 4)  x += t;
        t = __shfl_up(x, 8, 32);          if (lane >= 8)  x += t;
        t = __shfl_up(x, 16, 32);         if (lane >= 16) x += t;
    }
    if (lane == 31) s_wave_sums[wave] = x;
    __syncthreads();

    if (wave == 0) {
        const int32_t orig = (lane < 8) ? s_wave_sums[lane] : 0;
        int32_t w = orig;
        int32_t wt = __shfl_up(w, 1, 32); if (lane >= 1) w += wt;
        wt = __shfl_up(w, 2, 32);         if (lane >= 2) w += wt;
        wt = __shfl_up(w, 4, 32);         if (lane >= 4) w += wt;
        if (lane < 8) s_wave_prefix[lane] = w - orig;
    }
    __syncthreads();

    const int32_t excl = (x - v) + s_wave_prefix[wave];
    s_cursor[tid] = excl;
    expert_offsets[tid] = excl;
    if (tid == 0) expert_offsets[256] = total_assignments;

    // Optional compact active-expert list for low-batch verify MoE (eliminates ~215 empty expert CTAs/layer!).
    if (active_experts_out != nullptr && num_active_out != nullptr) {
        const int32_t act = (v > 0) ? 1 : 0;
        int32_t ax = act;
        {
            int32_t t = __shfl_up(ax, 1, 32);  if (lane >= 1)  ax += t;
            t = __shfl_up(ax, 2, 32);          if (lane >= 2)  ax += t;
            t = __shfl_up(ax, 4, 32);          if (lane >= 4)  ax += t;
            t = __shfl_up(ax, 8, 32);          if (lane >= 8)  ax += t;
            t = __shfl_up(ax, 16, 32);         if (lane >= 16) ax += t;
        }
        __shared__ int32_t s_act_wsum[8];
        __shared__ int32_t s_act_wpre[8];
        if (lane == 31) s_act_wsum[wave] = ax;
        __syncthreads();
        if (wave == 0) {
            const int32_t orig = (lane < 8) ? s_act_wsum[lane] : 0;
            int32_t w = orig;
            int32_t wt = __shfl_up(w, 1, 32); if (lane >= 1) w += wt;
            wt = __shfl_up(w, 2, 32);         if (lane >= 2) w += wt;
            wt = __shfl_up(w, 4, 32);         if (lane >= 4) w += wt;
            if (lane < 8) s_act_wpre[lane] = w - orig;
            if (lane == 7) num_active_out[0] = w;
        }
        __syncthreads();
        if (act != 0) {
            const int32_t aidx = (ax - act) + s_act_wpre[wave];
            active_experts_out[aidx] = tid;
        }
    }
    __syncthreads();

    for (int i = tid; i < total_assignments; i += 256) {
        const int32_t e = top_ids[i];
        if (static_cast<uint32_t>(e) < 256u) {
            const int32_t dst = atomicAdd(&s_cursor[e], 1);
            sorted_token_ids[dst] = i / top_k;
            if (sorted_weights != nullptr && top_weights != nullptr) {
                sorted_weights[dst] = top_weights[i];
            }
            if (token_slot_to_sorted != nullptr) {
                token_slot_to_sorted[i] = dst;
            }
        }
    }
    // Optional fused output zeroing (zero extra launch before quant_moe_verify_down_gather_f32).
    if (zero_out != nullptr && zero_out_floats > 0) {
        if ((zero_out_floats & 3) == 0 && (reinterpret_cast<uintptr_t>(zero_out) & 15u) == 0u) {
            auto* __restrict__ z4 = reinterpret_cast<float4*>(zero_out);
            const int n4 = zero_out_floats >> 2;
            const float4 zv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = tid; i < n4; i += 256) {
                z4[i] = zv;
            }
        } else {
            for (int i = tid; i < zero_out_floats; i += 256) {
                zero_out[i] = 0.0f;
            }
        }
    }
}

} // namespace

// ============================================================================
// Public MoE & Shared Expert Launchers
// ============================================================================

void moe_router_softmax_topk(const float* logits,
                             int32_t* top_ids,
                             float* top_weights,
                             int tokens,
                             int num_experts,
                             int top_k,
                             hipStream_t stream,
                             uint32_t* route_hits_banks,
                             const RouteCounterCtrl* d_route_ctrl,
                             uint32_t route_bank_stride,
                             uint32_t route_layer_offset) {
    if (tokens <= 0) return;
    if (num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        throw std::invalid_argument("moe_router_softmax_topk: invalid num_experts or top_k");
    }
    if (num_experts == 256 && top_k == 8) {
        const int blocks = (tokens + 3) / 4;
        hipLaunchKernelGGL(moe_router_softmax_topk_256_8_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(128u), 0, stream,
                           logits, top_ids, top_weights, tokens,
                           route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
        hip_check(hipGetLastError(), "moe_router_softmax_topk_256_8");
    } else {
        if (num_experts > 1024 || top_k > 32) {
            throw std::invalid_argument("moe_router_softmax_topk: generic path supports <= 1024 experts, <= 32 top_k");
        }
        hipLaunchKernelGGL(moe_router_softmax_topk_generic_kernel,
                           dim3(static_cast<unsigned>(tokens)), dim3(256u), 0, stream,
                           logits, top_ids, top_weights, num_experts, top_k,
                           route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
        hip_check(hipGetLastError(), "moe_router_softmax_topk_generic");
    }
}

void moe_router_f32_fused_decode(const float* w_router_f32,
                                 const float* x,
                                 int32_t* top_ids,
                                 float* top_weights,
                                 float* logits_scratch,
                                 int tokens,
                                 int num_experts,
                                 int d_model,
                                 int top_k,
                                 hipStream_t stream,
                                 uint32_t* done_counter,
                                 bool non_temporal,
                                 uint32_t* route_hits_banks,
                                 const RouteCounterCtrl* d_route_ctrl,
                                 uint32_t route_bank_stride,
                                 uint32_t route_layer_offset) {
    if (tokens <= 0) return;
    if (num_experts == 256 && top_k == 8 && (d_model & 3) == 0 && logits_scratch != nullptr) {
        if (tokens >= 1 && tokens <= 32) {
            const int tile_b = (tokens == 1) ? 1 : ((tokens == 2) ? 2 : ((tokens == 4) ? 4 : 8));
            const unsigned grid_y = static_cast<unsigned>((tokens + tile_b - 1) / tile_b);
            const bool eff_nt = non_temporal && (grid_y == 1u);
            auto launch_b = [&]<bool NT, int TB>() {
                hipLaunchKernelGGL((moe_router_f32_b8_kernel<NT, TB>),
                                   dim3(256u, grid_y), dim3(256u), 0, stream,
                                   w_router_f32, x, logits_scratch, top_ids, top_weights,
                                   done_counter, d_model >> 2, tokens,
                                   done_counter != nullptr ? route_hits_banks : nullptr,
                                   d_route_ctrl, route_bank_stride, route_layer_offset);
            };
            auto dispatch_tb = [&]<bool NT>() {
                if (tokens == 1)            launch_b.template operator()<NT, 1>();
                else if (tokens == 2)       launch_b.template operator()<NT, 2>();
                else if (tokens == 4)       launch_b.template operator()<NT, 4>();
                else if ((tokens % 8) == 0) launch_b.template operator()<NT, 8>();
                else                        launch_b.template operator()<NT, 0>();
            };
            if (eff_nt) dispatch_tb.template operator()<true>();
            else        dispatch_tb.template operator()<false>();
            hip_check(hipGetLastError(), "moe_router_f32_b8");
            if (done_counter == nullptr) {
                moe_router_softmax_topk(logits_scratch, top_ids, top_weights, tokens,
                                        num_experts, top_k, stream,
                                        route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
            }
            return;
        }
        if (non_temporal) {
            hipLaunchKernelGGL((moe_router_f32_fused_256_kernel<true>),
                               dim3(256u, static_cast<unsigned>(tokens)),
                               dim3(128u), 0, stream,
                               w_router_f32, x, logits_scratch, top_ids, top_weights,
                               done_counter, d_model >> 2,
                               done_counter != nullptr ? route_hits_banks : nullptr,
                               d_route_ctrl, route_bank_stride, route_layer_offset);
        } else {
            hipLaunchKernelGGL((moe_router_f32_fused_256_kernel<false>),
                               dim3(256u, static_cast<unsigned>(tokens)),
                               dim3(128u), 0, stream,
                               w_router_f32, x, logits_scratch, top_ids, top_weights,
                               done_counter, d_model >> 2,
                               done_counter != nullptr ? route_hits_banks : nullptr,
                               d_route_ctrl, route_bank_stride, route_layer_offset);
        }
        hip_check(hipGetLastError(), "moe_router_f32_fused_256");
        if (done_counter == nullptr) {
            moe_router_softmax_topk(logits_scratch, top_ids, top_weights, tokens,
                                    num_experts, top_k, stream,
                                    route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
        }
        return;
    }
    g4::quant::TensorRef w_ref{w_router_f32, g4::quant::GgmlType::F32, num_experts, d_model, 1};
    g4::quant::quant_gemv_decode(w_ref, x, logits_scratch, tokens, stream,
                                 /*add_residual=*/false, g4::quant::GemvActMode::fp32_ref);
    moe_router_softmax_topk(logits_scratch, top_ids, top_weights, tokens,
                            num_experts, top_k, stream,
                            route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
}

void shared_expert_decode_fused_q8_0(const g4::quant::TensorRef& w_gate_shexp,
                                     const g4::quant::TensorRef& w_up_shexp,
                                     const g4::quant::TensorRef& w_down_shexp,
                                     const float* w_gate_inp_shexp,
                                     const float* x,
                                     const g4::quant::BlockQ8_1* x_q8,
                                     float* moe_out_inplace,
                                     float* scratch_gate_scalar,
                                     float* scratch_hidden,
                                     int tokens,
                                     hipStream_t stream,
                                     bool add_residual,
                                     bool non_temporal) {
    if (tokens <= 0) return;
    const int d_model = w_gate_shexp.cols;
    const int d_ff    = w_gate_shexp.rows;
    const int gate_kind = classify_shexp_kind(w_gate_shexp);
    const int up_kind   = classify_shexp_kind(w_up_shexp);
    const int down_kind = classify_shexp_kind(w_down_shexp);
    if (gate_kind == kShexpUnsupported || up_kind == kShexpUnsupported || down_kind == kShexpUnsupported ||
        d_model != 2048 || d_ff != 512) {
        throw std::invalid_argument("shared_expert_decode_fused_q8_0: requires Q8_0/Q6_K/Q5_K/Q4_K [512, 2048] / [2048, 512]");
    }

    const int blocks_k1 = (d_ff + 1) / 2;
    const int blocks_k2 = (d_model + 7) / 8;
    const int tile_b = (tokens == 1) ? 1 : ((tokens == 2) ? 2 : ((tokens == 4) ? 4 : 8));
    const unsigned grid_y = static_cast<unsigned>((tokens + tile_b - 1) / tile_b);
    const bool eff_nt = non_temporal && (grid_y == 1u);

    auto launch_gu = [&]<bool PreQ, bool NT, int TB>() {
        hipLaunchKernelGGL((shexp_gate_up_silu_gen_b_kernel<PreQ, NT, TB>),
                           dim3(static_cast<unsigned>(blocks_k1), grid_y),
                           dim3(128u), 0, stream,
                           w_gate_shexp.expert_ptr(0), w_up_shexp.expert_ptr(0),
                           w_gate_inp_shexp, x, PreQ ? x_q8 : nullptr,
                           scratch_gate_scalar, scratch_hidden, d_ff, d_model / 32,
                           tokens, gate_kind, up_kind);
    };
    auto dispatch_gu = [&]<bool PreQ, bool NT>() {
        if (tokens == 1)            launch_gu.template operator()<PreQ, NT, 1>();
        else if (tokens == 2)       launch_gu.template operator()<PreQ, NT, 2>();
        else if (tokens == 4)       launch_gu.template operator()<PreQ, NT, 4>();
        else if ((tokens % 8) == 0) launch_gu.template operator()<PreQ, NT, 8>();
        else                        launch_gu.template operator()<PreQ, NT, 0>();
    };
    if (x_q8 != nullptr) {
        if (eff_nt) dispatch_gu.template operator()<true, true>();
        else        dispatch_gu.template operator()<true, false>();
    } else {
        if (eff_nt) dispatch_gu.template operator()<false, true>();
        else        dispatch_gu.template operator()<false, false>();
    }
    hip_check(hipGetLastError(), "shexp_gate_up_silu_gen_b");

    auto launch_dn = [&]<bool AddR, bool NT, int TB>() {
        hipLaunchKernelGGL((shexp_down_add_gen_b_kernel<AddR, NT, TB>),
                           dim3(static_cast<unsigned>(blocks_k2), grid_y),
                           dim3(128u), 0, stream,
                           w_down_shexp.expert_ptr(0), scratch_hidden, scratch_gate_scalar,
                           moe_out_inplace, d_model, d_ff / 32, tokens, down_kind);
    };
    auto dispatch_dn = [&]<bool AddR, bool NT>() {
        if (tokens == 1)            launch_dn.template operator()<AddR, NT, 1>();
        else if (tokens == 2)       launch_dn.template operator()<AddR, NT, 2>();
        else if (tokens == 4)       launch_dn.template operator()<AddR, NT, 4>();
        else if ((tokens % 8) == 0) launch_dn.template operator()<AddR, NT, 8>();
        else                        launch_dn.template operator()<AddR, NT, 0>();
    };
    if (add_residual) {
        if (eff_nt) dispatch_dn.template operator()<true, true>();
        else        dispatch_dn.template operator()<true, false>();
    } else {
        if (eff_nt) dispatch_dn.template operator()<false, true>();
        else        dispatch_dn.template operator()<false, false>();
    }
    hip_check(hipGetLastError(), "shexp_down_add_gen_b");
}

void moe_router_and_shexp_decode_q8_0(const float* w_router_f32,
                                      const g4::quant::TensorRef& w_gate_shexp,
                                      const g4::quant::TensorRef& w_up_shexp,
                                      const g4::quant::TensorRef& w_down_shexp,
                                      const float* w_gate_inp_shexp,
                                      const float* x,
                                      const g4::quant::BlockQ8_1* x_q8,
                                      float* scratch_router_logits,
                                      int32_t* top_ids,
                                      float* top_weights,
                                      float* scratch_gate_scalar,
                                      float* scratch_hidden,
                                      float* shexp_out,
                                      uint32_t* grid_bar,
                                      uint32_t* fallback_router_done,
                                      hipStream_t stream,
                                      bool non_temporal,
                                      int tokens,
                                      uint32_t* route_hits_banks,
                                      const RouteCounterCtrl* d_route_ctrl,
                                      uint32_t route_bank_stride,
                                      uint32_t route_layer_offset) {
    if (tokens <= 0) return;
    if (!w_router_f32 || !w_gate_inp_shexp || !x || !scratch_router_logits ||
        !top_ids || !top_weights || !scratch_gate_scalar || !scratch_hidden || !shexp_out) {
        throw std::invalid_argument("moe_router_and_shexp_decode_q8_0: null pointer");
    }
    const int gate_kind = classify_shexp_kind(w_gate_shexp);
    const int up_kind   = classify_shexp_kind(w_up_shexp);
    const int down_kind = classify_shexp_kind(w_down_shexp);
    const bool shape_align_ok =
        (x_q8 != nullptr) && (grid_bar != nullptr) &&
        (gate_kind != kShexpUnsupported) && (up_kind != kShexpUnsupported) && (down_kind != kShexpUnsupported) &&
        w_gate_shexp.rows == 512 && w_gate_shexp.cols == 2048 &&
        w_up_shexp.rows == 512 && w_up_shexp.cols == 2048 &&
        w_down_shexp.rows == 2048 && w_down_shexp.cols == 512 &&
        (reinterpret_cast<uintptr_t>(w_router_f32) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_gate_inp_shexp) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;

    // 1. Preserve hyper-tuned B=1 Q8_0 x Q8_0 x Q8_0 1-launch kernel (0% regression!).
    const bool all_q8_same_layout =
        (w_gate_shexp.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_up_shexp.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_down_shexp.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_gate_shexp.is_soa == w_up_shexp.is_soa) &&
        (w_gate_shexp.is_soa == w_down_shexp.is_soa);
    const bool all_soa = all_q8_same_layout && w_gate_shexp.is_soa;

    if (shape_align_ok && tokens == 1 && all_q8_same_layout) {
        const bool resident_ok = all_soa
            ? (non_temporal ? can_launch_rtr_shexp_128x256_resident<true, true>()
                            : can_launch_rtr_shexp_128x256_resident<false, true>())
            : (non_temporal ? can_launch_rtr_shexp_128x256_resident<true, false>()
                            : can_launch_rtr_shexp_128x256_resident<false, false>());
        if (resident_ok) {
            auto launch_rtr = [&]<bool NT, bool SOA>() {
                hipLaunchKernelGGL((moe_router_and_shexp_128x256_q8_0_kernel<NT, SOA>),
                                   dim3(128u), dim3(256u), 0, stream,
                                   w_router_f32, w_gate_inp_shexp,
                                   w_gate_shexp.expert_ptr(0), w_up_shexp.expert_ptr(0), w_down_shexp.expert_ptr(0),
                                   x, x_q8, scratch_router_logits, top_ids, top_weights,
                                   scratch_hidden, scratch_gate_scalar, shexp_out, grid_bar,
                                   route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
            };
            if (non_temporal) {
                if (all_soa) launch_rtr.template operator()<true, true>();
                else         launch_rtr.template operator()<true, false>();
            } else {
                if (all_soa) launch_rtr.template operator()<false, true>();
                else         launch_rtr.template operator()<false, false>();
            }
            hip_check(hipGetLastError(), "moe_router_and_shexp_128x256_q8_0");
            return;
        }
    }

    // 2. Generalized 1-launch 128x256 for B in {1, 2, 4} across ALL {Q8_0, Q6_K, Q5_K, Q4_K} (packed + SoA)!
    if (shape_align_ok && (tokens == 1 || tokens == 2 || tokens == 4)) {
        auto try_launch_gen = [&]<int SB, bool NT>() -> bool {
            if (!can_launch_rtr_shexp_128x256_gen_resident<SB, NT>()) return false;
            hipLaunchKernelGGL((moe_router_and_shexp_128x256_gen_kernel<SB, NT>),
                               dim3(128u), dim3(256u), 0, stream,
                               w_router_f32, w_gate_inp_shexp,
                               w_gate_shexp.expert_ptr(0), w_up_shexp.expert_ptr(0), w_down_shexp.expert_ptr(0),
                               x, x_q8, scratch_router_logits, top_ids, top_weights,
                               scratch_hidden, scratch_gate_scalar, shexp_out, grid_bar,
                               gate_kind, up_kind, down_kind,
                               route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
            hip_check(hipGetLastError(), "moe_router_and_shexp_128x256_gen");
            return true;
        };
        bool launched = false;
        if (tokens == 1)      launched = non_temporal ? try_launch_gen.template operator()<1, true>() : try_launch_gen.template operator()<1, false>();
        else if (tokens == 2) launched = non_temporal ? try_launch_gen.template operator()<2, true>() : try_launch_gen.template operator()<2, false>();
        else if (tokens == 4) launched = non_temporal ? try_launch_gen.template operator()<4, true>() : try_launch_gen.template operator()<4, false>();
        if (launched) return;
    }

    // Safe weight-shared fallback for B > 4 (or non-resident devices / unsupported shapes).
    moe_router_f32_fused_decode(w_router_f32, x, top_ids, top_weights, scratch_router_logits,
                                tokens, kMoeNumExperts, kHidden, kMoeTopK, stream, fallback_router_done, non_temporal,
                                route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
    shared_expert_decode_fused_q8_0(w_gate_shexp, w_up_shexp, w_down_shexp,
                                    w_gate_inp_shexp, x, x_q8, shexp_out,
                                    scratch_gate_scalar, scratch_hidden, tokens, stream, /*add_residual=*/false, non_temporal);
}

void shared_expert_decode_fused_f16(const g4::quant::TensorRef& w_gate_shexp,
                                    const g4::quant::TensorRef& w_up_shexp,
                                    const g4::quant::TensorRef& w_down_shexp,
                                    const float* w_gate_inp_shexp,
                                    const float* x_f32,
                                    const __half* x_f16,
                                    float* moe_out_inplace,
                                    float* scratch_gate_scalar,
                                    __half* scratch_hidden_f16,
                                    int tokens,
                                    hipStream_t stream,
                                    bool add_residual,
                                    bool non_temporal) {
    if (tokens <= 0) return;
    if (!w_gate_inp_shexp || !x_f32 || !moe_out_inplace || !scratch_gate_scalar || !scratch_hidden_f16) {
        throw std::invalid_argument("shared_expert_decode_fused_f16: null pointer");
    }
    const int d_model   = w_gate_shexp.cols;
    const int d_ff      = w_gate_shexp.rows;
    const int gate_kind = classify_shexp_kind(w_gate_shexp);
    const int up_kind   = classify_shexp_kind(w_up_shexp);
    const int down_kind = classify_shexp_kind(w_down_shexp);
    if (gate_kind == kShexpUnsupported || up_kind == kShexpUnsupported || down_kind == kShexpUnsupported ||
        d_model != 2048 || d_ff != 512 ||
        w_up_shexp.rows != 512 || w_up_shexp.cols != 2048 ||
        w_down_shexp.rows != 2048 || w_down_shexp.cols != 512) {
        throw std::invalid_argument("shared_expert_decode_fused_f16: requires Q8_0/Q6_K/Q5_K/Q4_K [512, 2048] / [2048, 512]");
    }

    const int blocks_k1 = (d_ff + 1) / 2;
    const int blocks_k2 = (d_model + 7) / 8;
    const int tile_b = (tokens == 1) ? 1 : ((tokens == 2) ? 2 : ((tokens == 4) ? 4 : ((tokens == 8) ? 8 : 16)));
    const unsigned grid_y = static_cast<unsigned>((tokens + tile_b - 1) / tile_b);
    const bool eff_nt = non_temporal && (grid_y == 1u);

    auto launch_gu = [&]<bool PreF16, bool NT, int TB>() {
        hipLaunchKernelGGL((shexp_gate_up_silu_f16_b_kernel<PreF16, NT, TB>),
                           dim3(static_cast<unsigned>(blocks_k1), grid_y),
                           dim3(128u), 0, stream,
                           w_gate_shexp.expert_ptr(0), w_up_shexp.expert_ptr(0),
                           w_gate_inp_shexp, x_f32, PreF16 ? x_f16 : nullptr,
                           scratch_gate_scalar, scratch_hidden_f16, d_ff, d_model / 32,
                           tokens, gate_kind, up_kind);
    };
    auto dispatch_gu = [&]<bool PreF16, bool NT>() {
        if (tokens == 1)             launch_gu.template operator()<PreF16, NT, 1>();
        else if (tokens == 2)        launch_gu.template operator()<PreF16, NT, 2>();
        else if (tokens == 4)        launch_gu.template operator()<PreF16, NT, 4>();
        else if (tokens == 8)        launch_gu.template operator()<PreF16, NT, 8>();
        else if ((tokens % 16) == 0) launch_gu.template operator()<PreF16, NT, 16>();
        else                         launch_gu.template operator()<PreF16, NT, 0>();
    };
    if (x_f16 != nullptr) {
        if (eff_nt) dispatch_gu.template operator()<true, true>();
        else        dispatch_gu.template operator()<true, false>();
    } else {
        if (eff_nt) dispatch_gu.template operator()<false, true>();
        else        dispatch_gu.template operator()<false, false>();
    }
    hip_check(hipGetLastError(), "shexp_gate_up_silu_f16_b");

    auto launch_dn = [&]<bool AddR, bool NT, int TB>() {
        hipLaunchKernelGGL((shexp_down_add_f16_b_kernel<AddR, NT, TB>),
                           dim3(static_cast<unsigned>(blocks_k2), grid_y),
                           dim3(128u), 0, stream,
                           w_down_shexp.expert_ptr(0), scratch_hidden_f16, scratch_gate_scalar,
                           moe_out_inplace, d_model, d_ff / 32, tokens, down_kind);
    };
    auto dispatch_dn = [&]<bool AddR, bool NT>() {
        if (tokens == 1)             launch_dn.template operator()<AddR, NT, 1>();
        else if (tokens == 2)        launch_dn.template operator()<AddR, NT, 2>();
        else if (tokens == 4)        launch_dn.template operator()<AddR, NT, 4>();
        else if (tokens == 8)        launch_dn.template operator()<AddR, NT, 8>();
        else if ((tokens % 16) == 0) launch_dn.template operator()<AddR, NT, 16>();
        else                         launch_dn.template operator()<AddR, NT, 0>();
    };
    if (add_residual) {
        if (eff_nt) dispatch_dn.template operator()<true, true>();
        else        dispatch_dn.template operator()<true, false>();
    } else {
        if (eff_nt) dispatch_dn.template operator()<false, true>();
        else        dispatch_dn.template operator()<false, false>();
    }
    hip_check(hipGetLastError(), "shexp_down_add_f16_b");
}

void moe_router_and_shexp_decode_f16(const float* w_router_f32,
                                     const g4::quant::TensorRef& w_gate_shexp,
                                     const g4::quant::TensorRef& w_up_shexp,
                                     const g4::quant::TensorRef& w_down_shexp,
                                     const float* w_gate_inp_shexp,
                                     const float* x_f32,
                                     const __half* x_f16,
                                     float* scratch_router_logits,
                                     int32_t* top_ids,
                                     float* top_weights,
                                     float* scratch_gate_scalar,
                                     __half* scratch_hidden_f16,
                                     float* shexp_out,
                                     uint32_t* grid_bar,
                                     uint32_t* fallback_router_done,
                                     hipStream_t stream,
                                     bool non_temporal,
                                     int tokens,
                                     uint32_t* route_hits_banks,
                                     const RouteCounterCtrl* d_route_ctrl,
                                     uint32_t route_bank_stride,
                                     uint32_t route_layer_offset) {
    if (tokens <= 0) return;
    if (!w_router_f32 || !w_gate_inp_shexp || !x_f32 || !scratch_router_logits ||
        !top_ids || !top_weights || !scratch_gate_scalar || !scratch_hidden_f16 || !shexp_out) {
        throw std::invalid_argument("moe_router_and_shexp_decode_f16: null pointer");
    }
    const int gate_kind = classify_shexp_kind(w_gate_shexp);
    const int up_kind   = classify_shexp_kind(w_up_shexp);
    const int down_kind = classify_shexp_kind(w_down_shexp);
    const bool shape_align_ok =
        (x_f16 != nullptr) && (grid_bar != nullptr) &&
        (gate_kind != kShexpUnsupported) && (up_kind != kShexpUnsupported) && (down_kind != kShexpUnsupported) &&
        w_gate_shexp.rows == 512 && w_gate_shexp.cols == 2048 &&
        w_up_shexp.rows == 512 && w_up_shexp.cols == 2048 &&
        w_down_shexp.rows == 2048 && w_down_shexp.cols == 512 &&
        (reinterpret_cast<uintptr_t>(w_router_f32) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_gate_inp_shexp) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u;

    const bool all_q8_same_layout =
        (w_gate_shexp.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_up_shexp.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_down_shexp.dtype == g4::quant::GgmlType::Q8_0) &&
        (w_gate_shexp.is_soa == w_up_shexp.is_soa) &&
        (w_gate_shexp.is_soa == w_down_shexp.is_soa);
    const bool all_soa = all_q8_same_layout && w_gate_shexp.is_soa;

    if (shape_align_ok && all_q8_same_layout && (tokens == 1 || tokens == 2 || tokens == 4)) {
        auto try_launch_q8 = [&]<int SB, bool NT, bool SOA>() -> bool {
            if (!can_launch_rtr_shexp_128x256_f16_q8_0_resident<SB, NT, SOA>()) return false;
            hipLaunchKernelGGL((moe_router_and_shexp_128x256_f16_q8_0_kernel<SB, NT, SOA>),
                               dim3(128u), dim3(256u), 0, stream,
                               w_router_f32, w_gate_inp_shexp,
                               w_gate_shexp.expert_ptr(0), w_up_shexp.expert_ptr(0), w_down_shexp.expert_ptr(0),
                               x_f32, x_f16, scratch_router_logits, top_ids, top_weights,
                               scratch_hidden_f16, scratch_gate_scalar, shexp_out, grid_bar,
                               route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
            hip_check(hipGetLastError(), "moe_router_and_shexp_128x256_f16_q8_0");
            return true;
        };
        auto dispatch_q8 = [&]<int SB>() -> bool {
            if (non_temporal) {
                return all_soa ? try_launch_q8.template operator()<SB, true, true>()
                               : try_launch_q8.template operator()<SB, true, false>();
            }
            return all_soa ? try_launch_q8.template operator()<SB, false, true>()
                           : try_launch_q8.template operator()<SB, false, false>();
        };
        bool launched = false;
        if (tokens == 1)      launched = dispatch_q8.template operator()<1>();
        else if (tokens == 2) launched = dispatch_q8.template operator()<2>();
        else if (tokens == 4) launched = dispatch_q8.template operator()<4>();
        if (launched) return;
    }

    if (shape_align_ok && (tokens == 1 || tokens == 2 || tokens == 4)) {
        auto try_launch_f16 = [&]<int SB, bool NT>() -> bool {
            if (!can_launch_rtr_shexp_128x256_f16_resident<SB, NT>()) return false;
            hipLaunchKernelGGL((moe_router_and_shexp_128x256_f16_kernel<SB, NT>),
                               dim3(128u), dim3(256u), 0, stream,
                               w_router_f32, w_gate_inp_shexp,
                               w_gate_shexp.expert_ptr(0), w_up_shexp.expert_ptr(0), w_down_shexp.expert_ptr(0),
                               x_f32, x_f16, scratch_router_logits, top_ids, top_weights,
                               scratch_hidden_f16, scratch_gate_scalar, shexp_out, grid_bar,
                               gate_kind, up_kind, down_kind,
                               route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
            hip_check(hipGetLastError(), "moe_router_and_shexp_128x256_f16");
            return true;
        };
        bool launched = false;
        if (tokens == 1)      launched = non_temporal ? try_launch_f16.template operator()<1, true>() : try_launch_f16.template operator()<1, false>();
        else if (tokens == 2) launched = non_temporal ? try_launch_f16.template operator()<2, true>() : try_launch_f16.template operator()<2, false>();
        else if (tokens == 4) launched = non_temporal ? try_launch_f16.template operator()<4, true>() : try_launch_f16.template operator()<4, false>();
        if (launched) return;
    }

    // Weight-shared fallback for B=3, B>4, null x_f16/grid_bar, or non-resident devices.
    moe_router_f32_fused_decode(w_router_f32, x_f32, top_ids, top_weights, scratch_router_logits,
                                tokens, kMoeNumExperts, kHidden, kMoeTopK, stream, fallback_router_done, non_temporal,
                                route_hits_banks, d_route_ctrl, route_bank_stride, route_layer_offset);
    shared_expert_decode_fused_f16(w_gate_shexp, w_up_shexp, w_down_shexp,
                                   w_gate_inp_shexp, x_f32, x_f16, shexp_out,
                                   scratch_gate_scalar, scratch_hidden_f16, tokens, stream,
                                   /*add_residual=*/false, non_temporal);
}

void shared_expert_gate_scalar(const float* w_gate_inp_shexp,
                               const float* x,
                               float* shared_gate_out,
                               int tokens,
                               int d_model,
                               hipStream_t stream) {
    if (tokens <= 0 || d_model <= 0) return;
    hipLaunchKernelGGL(shared_expert_gate_scalar_kernel,
                       dim3(static_cast<unsigned>(tokens)), dim3(256u), 0, stream,
                       w_gate_inp_shexp, x, shared_gate_out, d_model);
    hip_check(hipGetLastError(), "shared_expert_gate_scalar");
}

void shared_expert_swiglu(const float* gate_proj,
                          const float* up_proj,
                          float* hidden_out,
                          int tokens,
                          int d_ff,
                          hipStream_t stream) {
    if (tokens <= 0 || d_ff <= 0) return;
    const int total = tokens * d_ff;
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(shared_expert_swiglu_kernel,
                       dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                       gate_proj, up_proj, hidden_out, total);
    hip_check(hipGetLastError(), "shared_expert_swiglu");
}

void shared_expert_gated_add(const float* moe_out,
                             const float* shexp_down,
                             const float* shared_gate,
                             float* out,
                             int tokens,
                             int d_model,
                             hipStream_t stream) {
    if (tokens <= 0 || d_model <= 0) return;
    if ((d_model & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(moe_out) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(shexp_down) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        const int d_vec4 = d_model >> 2;
        const int total = tokens * d_vec4;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(shared_expert_gated_add_vec4_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           moe_out, shexp_down, shared_gate, out, tokens, d_vec4);
        hip_check(hipGetLastError(), "shared_expert_gated_add_vec4");
    } else {
        const int total = tokens * d_model;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(shared_expert_gated_add_scalar_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           moe_out, shexp_down, shared_gate, out, tokens, d_model);
        hip_check(hipGetLastError(), "shared_expert_gated_add_scalar");
    }
}

void shared_expert_gate_swiglu_add(const g4::quant::TensorRef& w_gate_shexp,
                                   const g4::quant::TensorRef& w_up_shexp,
                                   const g4::quant::TensorRef& w_down_shexp,
                                   const float* w_gate_inp_shexp,
                                   const float* x,
                                   float* moe_out_inplace,
                                   const SharedExpertScratch& scratch,
                                   int tokens,
                                   hipStream_t stream,
                                   g4::quant::QuantBlas* blas,
                                   g4::quant::GemvActMode mode) {
    if (tokens <= 0) return;
    const int d_model = w_gate_shexp.cols;
    const int d_ff    = w_gate_shexp.rows;
    if (w_up_shexp.rows != d_ff || w_up_shexp.cols != d_model ||
        w_down_shexp.rows != d_model || w_down_shexp.cols != d_ff) {
        throw std::invalid_argument("shared_expert_gate_swiglu_add: weight shape mismatch");
    }

    // 1. Ultra-fast 2-launch fused decode path (tokens <= 32 when blas == nullptr, d_model=2048, d_ff=512,
    //    generalized across Q8_0 / Q6_K / Q5_K / Q4_K packed+SoA!).
    if (((tokens <= 4) || (tokens <= 32 && blas == nullptr)) &&
        mode == g4::quant::GemvActMode::q8_1_dp4a &&
        classify_shexp_kind(w_gate_shexp) != kShexpUnsupported &&
        classify_shexp_kind(w_up_shexp)   != kShexpUnsupported &&
        classify_shexp_kind(w_down_shexp) != kShexpUnsupported &&
        d_model == 2048 && d_ff == 512 &&
        scratch.gate_scalar != nullptr && scratch.hidden != nullptr) {
        shared_expert_decode_fused_q8_0(w_gate_shexp, w_up_shexp, w_down_shexp,
                                        w_gate_inp_shexp, x, nullptr,
                                        moe_out_inplace, scratch.gate_scalar, scratch.hidden,
                                        tokens, stream);
        return;
    }

    // 2. Scalar sigmoid gate: shared_gate[t] = sigmoid(w_gate_inp_shexp . x[t]).
    shared_expert_gate_scalar(w_gate_inp_shexp, x, scratch.gate_scalar, tokens, d_model, stream);

    // 3. Generic decode fast path (non-Q8_0 or fp32_ref, tokens <= 4, zero_ids != nullptr):
    //    Reuses g4_quant fused quant_moe_gate_up_silu + quant_moe_down_weighted_sum(add_residual=true)
    //    with top_k=1, expert_id=0, expert_weight=shared_gate -> zero intermediate [d_model] buffer!
    if (tokens <= 4 && scratch.zero_ids != nullptr) {
        g4::quant::quant_moe_gate_up_silu(w_gate_shexp, w_up_shexp, x,
                                          scratch.zero_ids, scratch.hidden,
                                          tokens, /*top_k=*/1, stream, mode);
        g4::quant::quant_moe_down_weighted_sum(w_down_shexp, scratch.hidden,
                                               scratch.zero_ids, scratch.gate_scalar,
                                               moe_out_inplace, tokens, /*top_k=*/1,
                                               stream, /*add_residual=*/true, mode);
        return;
    }

    // 3. Prefill / general path: QuantBlas (when tokens > 4) or quant_gemv_decode + SwiGLU + gated add.
    if (blas != nullptr && tokens > 4) {
        blas->enqueue(w_gate_shexp, x, scratch.gate_proj, tokens, stream);
        blas->enqueue(w_up_shexp, x, scratch.up_proj, tokens, stream);
    } else {
        g4::quant::quant_gemv_decode(w_gate_shexp, x, scratch.gate_proj,
                                     tokens, stream, /*add_residual=*/false, mode);
        g4::quant::quant_gemv_decode(w_up_shexp, x, scratch.up_proj,
                                     tokens, stream, /*add_residual=*/false, mode);
    }
    shared_expert_swiglu(scratch.gate_proj, scratch.up_proj, scratch.hidden, tokens, d_ff, stream);

    if (blas != nullptr && tokens > 4) {
        blas->enqueue(w_down_shexp, scratch.hidden, scratch.down_out, tokens, stream);
    } else {
        g4::quant::quant_gemv_decode(w_down_shexp, scratch.hidden, scratch.down_out,
                                     tokens, stream, /*add_residual=*/false, mode);
    }
    shared_expert_gated_add(moe_out_inplace, scratch.down_out, scratch.gate_scalar,
                            moe_out_inplace, tokens, d_model, stream);
}

MoeBuckets build_moe_buckets(const int32_t* top_ids,
                             const float* top_weights,
                             int tokens,
                             int num_experts,
                             int top_k) {
    MoeBuckets b;
    b.tokens = tokens;
    b.num_experts = num_experts;
    b.top_k = top_k;
    b.expert_offsets.assign(static_cast<size_t>(num_experts) + 1u, 0);
    if (tokens <= 0 || num_experts <= 0 || top_k <= 0) {
        return b;
    }

    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(top_k);
    std::vector<int32_t> counts(static_cast<size_t>(num_experts), 0);
    for (size_t i = 0; i < total; ++i) {
        const int32_t e = top_ids[i];
        if (e < 0 || e >= num_experts) {
            throw std::out_of_range("build_moe_buckets: expert_id out of range");
        }
        ++counts[static_cast<size_t>(e)];
    }

    b.active_experts.reserve(static_cast<size_t>(num_experts));
    int32_t running = 0;
    for (int e = 0; e < num_experts; ++e) {
        b.expert_offsets[static_cast<size_t>(e)] = running;
        const int32_t c = counts[static_cast<size_t>(e)];
        if (c > 0) {
            b.active_experts.push_back(e);
            running += c;
        }
    }
    b.expert_offsets[static_cast<size_t>(num_experts)] = running;

    b.sorted_token_ids.resize(total);
    b.sorted_weights.resize(total);
    b.token_slot_to_sorted.resize(total);

    std::vector<int32_t> write_pos(b.expert_offsets.begin(),
                                   b.expert_offsets.begin() + num_experts);
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const size_t flat = static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(k);
            const int32_t e = top_ids[flat];
            const int32_t dst = write_pos[static_cast<size_t>(e)]++;
            b.sorted_token_ids[static_cast<size_t>(dst)] = t;
            b.sorted_weights[static_cast<size_t>(dst)]   = top_weights[flat];
            b.token_slot_to_sorted[flat]                 = dst;
        }
    }
    return b;
}

void moe_build_buckets_gpu(const int32_t* top_ids,
                           const float* top_weights,
                           int32_t* expert_offsets,
                           int32_t* sorted_token_ids,
                           float* sorted_weights,
                           int32_t* token_slot_to_sorted,
                           int tokens,
                           int num_experts,
                           int top_k,
                           hipStream_t stream,
                           int32_t* active_experts_opt,
                           int32_t* num_active_opt,
                           float* zero_out_opt,
                           int zero_out_floats) {
    if (tokens <= 0) return;
    if (num_experts != 256 || top_k <= 0) {
        throw std::invalid_argument("moe_build_buckets_gpu: requires num_experts == 256 and top_k > 0");
    }
    if (!top_ids || !expert_offsets || !sorted_token_ids) {
        throw std::invalid_argument("moe_build_buckets_gpu: null pointer");
    }
    const int total_assignments = tokens * top_k;
    hipLaunchKernelGGL(moe_build_buckets_gpu_256_kernel,
                       dim3(1u), dim3(256u), 0, stream,
                       top_ids, top_weights, expert_offsets,
                       sorted_token_ids, sorted_weights, token_slot_to_sorted,
                       active_experts_opt, num_active_opt,
                       total_assignments, top_k,
                       zero_out_opt, zero_out_floats);
    hip_check(hipGetLastError(), "moe_build_buckets_gpu_256");
}

void moe_gather_tokens(const float* x,
                       const int32_t* sorted_token_ids,
                       float* x_gathered,
                       int total_assignments,
                       int d_model,
                       hipStream_t stream) {
    if (total_assignments <= 0 || d_model <= 0) return;
    if ((d_model & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(x_gathered) & 15u) == 0u) {
        const int d_vec4 = d_model >> 2;
        const int total = total_assignments * d_vec4;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(moe_gather_tokens_vec4_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           x, sorted_token_ids, x_gathered, total_assignments, d_vec4);
        hip_check(hipGetLastError(), "moe_gather_tokens_vec4");
    } else {
        const int total = total_assignments * d_model;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(moe_gather_tokens_scalar_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           x, sorted_token_ids, x_gathered, total_assignments, d_model);
        hip_check(hipGetLastError(), "moe_gather_tokens_scalar");
    }
}

void moe_gather_weighted_sum(const float* expert_outs,
                             const int32_t* token_slot_to_sorted,
                             const float* top_weights,
                             float* out,
                             int tokens,
                             int top_k,
                             int d_model,
                             hipStream_t stream) {
    if (tokens <= 0 || top_k <= 0 || d_model <= 0) return;
    if ((d_model & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(expert_outs) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        const int d_vec4 = d_model >> 2;
        const int total = tokens * d_vec4;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(moe_gather_weighted_sum_vec4_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           expert_outs, token_slot_to_sorted, top_weights, out,
                           tokens, top_k, d_vec4);
        hip_check(hipGetLastError(), "moe_gather_weighted_sum_vec4");
    } else {
        const int total = tokens * d_model;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(moe_gather_weighted_sum_scalar_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           expert_outs, token_slot_to_sorted, top_weights, out,
                           tokens, top_k, d_model);
        hip_check(hipGetLastError(), "moe_gather_weighted_sum_scalar");
    }
}

// ============================================================================
// Bit-Exact Weight-Shared FP32 Prefill Router Projection (TileRows = 4/8/16)
// ============================================================================
// Each wave32 owns one expert row e and accumulates TileRows independent tokens,
// reading each float4 weight chunk once and reusing it across all TileRows tokens.
// Every token retains the exact float4 load, 4-way FMA, and wave32 __shfl_xor
// reduction order of quant_gemv_decode(..., GemvActMode::fp32_ref).
namespace {

template <int TileRows>
__global__ __launch_bounds__(128)
void moe_router_f32_prefill_tiled_kernel(const float* __restrict__ weights,
                                         const float* __restrict__ input,
                                         float* __restrict__ logits,
                                         int tokens,
                                         int num_experts,
                                         int d_vec4) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int e    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (e >= num_experts) return;

    const int base = static_cast<int>(blockIdx.y) * TileRows;
    const float4* __restrict__ w = reinterpret_cast<const float4*>(weights) +
                                   static_cast<size_t>(e) * static_cast<size_t>(d_vec4);
    const float4* __restrict__ x = reinterpret_cast<const float4*>(input) +
                                   static_cast<size_t>(base) * static_cast<size_t>(d_vec4);

    float sums[TileRows];
#pragma unroll
    for (int r = 0; r < TileRows; ++r) {
        sums[r] = 0.0f;
    }

    if (base + TileRows <= tokens) {
        for (int i = lane; i < d_vec4; i += 32) {
            const float4 v = w[i];
#pragma unroll
            for (int r = 0; r < TileRows; ++r) {
                const float4 a = x[static_cast<size_t>(r) * static_cast<size_t>(d_vec4) + i];
                sums[r] = __builtin_fmaf(v.x, a.x, sums[r]);
                sums[r] = __builtin_fmaf(v.y, a.y, sums[r]);
                sums[r] = __builtin_fmaf(v.z, a.z, sums[r]);
                sums[r] = __builtin_fmaf(v.w, a.w, sums[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < TileRows; ++r) {
            float sum = sums[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_xor(sum, off, 32);
            }
            if (lane == 0) {
                logits[static_cast<size_t>(base + r) * static_cast<size_t>(num_experts) + e] = sum;
            }
        }
    } else {
        const int rem = tokens - base;
        for (int i = lane; i < d_vec4; i += 32) {
            const float4 v = w[i];
#pragma unroll
            for (int r = 0; r < TileRows; ++r) {
                if (r < rem) {
                    const float4 a = x[static_cast<size_t>(r) * static_cast<size_t>(d_vec4) + i];
                    sums[r] = __builtin_fmaf(v.x, a.x, sums[r]);
                    sums[r] = __builtin_fmaf(v.y, a.y, sums[r]);
                    sums[r] = __builtin_fmaf(v.z, a.z, sums[r]);
                    sums[r] = __builtin_fmaf(v.w, a.w, sums[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < TileRows; ++r) {
            if (r < rem) {
                float sum = sums[r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_xor(sum, off, 32);
                }
                if (lane == 0) {
                    logits[static_cast<size_t>(base + r) * static_cast<size_t>(num_experts) + e] = sum;
                }
            }
        }
    }
}

} // namespace

void moe_router_f32_prefill_tiled(const float* w_router_f32,
                                  const float* x,
                                  float* logits_out,
                                  int tokens,
                                  int num_experts,
                                  int d_model,
                                  hipStream_t stream) {
    if (tokens <= 0 || num_experts <= 0 || d_model <= 0) return;
    if ((d_model & 3) != 0) {
        throw std::invalid_argument("moe_router_f32_prefill_tiled: d_model must be a multiple of 4");
    }
    const int d_vec4 = d_model >> 2;
    const unsigned gx = static_cast<unsigned>((num_experts + 3) / 4);
    const unsigned gy = static_cast<unsigned>((tokens + 3) / 4);
    hipLaunchKernelGGL((moe_router_f32_prefill_tiled_kernel<4>),
                       dim3(gx, gy), dim3(128u), 0, stream,
                       w_router_f32, x, logits_out, tokens, num_experts, d_vec4);
    hip_check(hipGetLastError(), "moe_router_f32_prefill_tiled4");
}

// ============================================================================
// Elastic/Static Expert Offload & Coherent Mailbox Kernels (decode B <= 4)
// ============================================================================
namespace {

__global__ __launch_bounds__(32)
void moe_offload_increment_step_kernel(uint32_t* __restrict__ d_step_seq) {
    if (threadIdx.x != 0) return;
    uint32_t next = *d_step_seq + 1u;
    if (next == 0u) next = 1u;
    *d_step_seq = next;
}

__global__ __launch_bounds__(256)
void moe_offload_remap_and_count_kernel(const int32_t* top_ids,
                                        const int32_t* __restrict__ d_perm,
                                        const uint32_t* __restrict__ d_hot_count_opt,
                                        uint32_t* __restrict__ d_expert_hits_opt,
                                        int32_t* out_ids,
                                        int count,
                                        int num_experts,
                                        const RouteCounterCtrl* __restrict__ route_ctrl,
                                        uint32_t route_bank_stride,
                                        uint32_t route_layer_offset) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const int32_t logical = top_ids[i];
    if (static_cast<uint32_t>(logical) >= static_cast<uint32_t>(num_experts)) {
        out_ids[i] = -2;
        return;
    }
    uint32_t* hits_ptr = (route_ctrl != nullptr)
        ? dev_route_counter_layer_ptr(d_expert_hits_opt, route_ctrl, route_bank_stride, route_layer_offset)
        : d_expert_hits_opt;
    if (hits_ptr != nullptr) {
        atomicAdd(hits_ptr + logical, 1u);
    }
    const int32_t phys = (d_perm != nullptr) ? d_perm[logical] : logical;
    if (d_hot_count_opt != nullptr && static_cast<uint32_t>(phys) >= *d_hot_count_opt) {
        out_ids[i] = -1;
    } else {
        out_ids[i] = phys;
    }
}

__global__ __launch_bounds__(256)
void moe_offload_mailbox_dispatch_kernel(const int32_t* __restrict__ top_ids,
                                         const float* __restrict__ input_f32,
                                         const g4::quant::BlockQ8_1* __restrict__ input_q8_opt,
                                         const int32_t* __restrict__ d_perm,
                                         const uint32_t* __restrict__ d_hot_count,
                                         uint32_t* __restrict__ d_expert_hits,
                                         int32_t* __restrict__ out_perm_ids,
                                         uint32_t* __restrict__ d_has_cold,
                                         const uint32_t* __restrict__ d_step_seq,
                                         Qwen4OffloadMailboxLayer* __restrict__ mb,
                                         int batch,
                                         int hidden_dim,
                                         const uint32_t* __restrict__ d_timeout_flag,
                                         const RouteCounterCtrl* __restrict__ route_ctrl,
                                         uint32_t route_bank_stride,
                                         uint32_t route_layer_offset) {
    __shared__ uint32_t s_cold_count;
    const int tid = static_cast<int>(threadIdx.x);
    const int total_slots = batch * kMoeTopK;

    if (tid == 0) {
        const bool timed_out = (d_timeout_flag != nullptr) &&
            (__hip_atomic_load(d_timeout_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u);
        if (timed_out) {
            for (int i = 0; i < total_slots; ++i) out_perm_ids[i] = -2;
            s_cold_count = 0u;
            *d_has_cold = 0u;
        } else {
            const uint32_t hot = *d_hot_count;
            uint32_t* hits_ptr = (route_ctrl != nullptr)
                ? dev_route_counter_layer_ptr(d_expert_hits, route_ctrl, route_bank_stride, route_layer_offset)
                : d_expert_hits;
            uint32_t cold = 0u;
            for (int i = 0; i < total_slots; ++i) {
                const int32_t logical = top_ids[i];
                if (static_cast<uint32_t>(logical) >= static_cast<uint32_t>(kMoeNumExperts)) {
                    out_perm_ids[i] = -2;
                    continue;
                }
                if (hits_ptr != nullptr) {
                    hits_ptr[logical] += 1u;
                }
                const int32_t phys = (d_perm != nullptr) ? d_perm[logical] : logical;
                if (static_cast<uint32_t>(phys) < hot) {
                    out_perm_ids[i] = phys;
                } else {
                    out_perm_ids[i] = -1;
                    mb->cold_phys[cold] = phys;
                    mb->cold_slots[cold] = i;
                    ++cold;
                }
            }
            s_cold_count = cold;
            *d_has_cold = (cold > 0u) ? 1u : 0u;
        }
    }
    __syncthreads();

    const uint32_t cold = s_cold_count;
    if (cold == 0u) return;

    const int total_floats = batch * hidden_dim;
    if ((total_floats & 3) == 0 && (reinterpret_cast<uintptr_t>(input_f32) & 15u) == 0u) {
        const int total_f4 = total_floats >> 2;
        const auto* src4 = reinterpret_cast<const float4*>(input_f32);
        auto* dst4 = reinterpret_cast<float4*>(mb->input_f32);
        for (int i = tid; i < total_f4; i += 256) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = tid; i < total_floats; i += 256) {
            mb->input_f32[i] = input_f32[i];
        }
    }

    if (input_q8_opt != nullptr) {
        constexpr int kQ8Dwords = static_cast<int>(sizeof(g4::quant::BlockQ8_1) / sizeof(uint32_t));
        const int total_dwords = batch * (hidden_dim / 32) * kQ8Dwords;
        const auto* src32 = reinterpret_cast<const uint32_t*>(input_q8_opt);
        auto* dst32 = reinterpret_cast<uint32_t*>(mb->input_q8);
        for (int i = tid; i < total_dwords; i += 256) {
            dst32[i] = src32[i];
        }
    }

    __syncthreads();
    if (tid == 0) {
        mb->batch = static_cast<uint32_t>(batch);
        mb->cold_count = cold;
        mb->has_q8 = (input_q8_opt != nullptr) ? 1u : 0u;
        const uint32_t seq = *d_step_seq;
        __hip_atomic_store(&mb->req_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(256)
void moe_offload_mailbox_wait_copy_kernel(const uint32_t* __restrict__ d_has_cold,
                                         const uint32_t* __restrict__ d_step_seq,
                                         const Qwen4OffloadMailboxLayer* __restrict__ mb,
                                         float* __restrict__ cold_outputs,
                                         uint32_t* __restrict__ d_timeout_flag,
                                         int batch,
                                         int hidden_dim,
                                         uint64_t max_spins) {
    __shared__ uint32_t s_count;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        uint32_t count = 0u;
        const bool timed_out = (d_timeout_flag != nullptr) &&
            (__hip_atomic_load(d_timeout_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u);
        if (*d_has_cold != 0u && !timed_out) {
            const uint32_t seq = *d_step_seq;
            for (uint64_t s = 0; s < max_spins; ++s) {
                const uint32_t done = __hip_atomic_load(
                    &mb->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (done == seq) {
                    if (mb->completed_count == mb->cold_count && mb->cold_count <= uint32_t(batch * kMoeTopK)) {
                        count = mb->completed_count;
                    }
                    break;
                }
                const uint32_t ab = __hip_atomic_load(
                    &mb->abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (ab != 0u) {
                    break;
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(2);
#endif
            }
            if (count == 0u && d_timeout_flag != nullptr) {
                __hip_atomic_store(d_timeout_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        s_count = count;
    }
    __syncthreads();
    if (s_count == 0u) return;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    for (uint32_t k = 0; k < s_count; ++k) {
        const size_t slot = static_cast<size_t>(mb->cold_slots[k]);
        const float* src = mb->output_f32 + size_t(k) * hidden_dim;
        float* dst = cold_outputs + slot * hidden_dim;
        if ((hidden_dim & 3) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            const auto* src4 = reinterpret_cast<const float4*>(src);
            auto* dst4 = reinterpret_cast<float4*>(dst);
            for (int i = tid; i < hidden_dim / 4; i += 256) dst4[i] = src4[i];
        } else {
            for (int i = tid; i < hidden_dim; i += 256) dst[i] = src[i];
        }
    }
}

__global__ __launch_bounds__(256)
void moe_count_logical_routes_kernel(const int32_t* __restrict__ top_ids,
                                     uint32_t* __restrict__ hits_banks,
                                     const uint32_t* __restrict__ d_active_bank,
                                     const RouteCounterCtrl* __restrict__ d_ctrl,
                                     uint32_t bank_stride,
                                     uint32_t layer_offset,
                                     int n_assign,
                                     int num_experts,
                                     uint32_t sample_stride) {
    uint32_t* layer_hits = nullptr;
    if (d_ctrl != nullptr) {
        layer_hits = dev_route_counter_layer_ptr(hits_banks, d_ctrl, bank_stride, layer_offset);
        if (layer_hits == nullptr) return;
    } else {
        const uint32_t bank = (d_active_bank != nullptr) ? (*d_active_bank & 1u) : 0u;
        layer_hits = hits_banks + static_cast<size_t>(bank) * static_cast<size_t>(bank_stride) +
                     static_cast<size_t>(layer_offset);
    }
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_assign) return;
    if (d_ctrl == nullptr && sample_stride > 1u && (static_cast<uint32_t>(i) % sample_stride) != 0u) {
        return;
    }
    const int32_t logical = top_ids[i];
    if (static_cast<uint32_t>(logical) < static_cast<uint32_t>(num_experts)) {
        atomicAdd(layer_hits + logical, 1u);
    }
}

__global__ __launch_bounds__(32)
void moe_route_counter_advance_step_kernel(RouteCounterCtrl* __restrict__ d_ctrl) {
    if (threadIdx.x == 0) {
        d_ctrl->step_ticket += 1u;
    }
}

__global__ __launch_bounds__(256)
void moe_route_counter_zero_inactive_bank_kernel(uint32_t* __restrict__ hits_banks,
                                                 const RouteCounterCtrl* __restrict__ d_ctrl,
                                                 uint32_t bank_stride) {
    const uint32_t inactive_bank = 1u - (d_ctrl->active_bank & 1u);
    uint32_t* dst = hits_banks + static_cast<size_t>(inactive_bank) * static_cast<size_t>(bank_stride);
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if ((bank_stride & 3u) == 0u && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        const uint32_t n4 = bank_stride >> 2;
        if (tid < n4) {
            reinterpret_cast<uint4*>(dst)[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
    } else if (tid < bank_stride) {
        dst[tid] = 0u;
    }
}

} // namespace

void moe_offload_increment_step(uint32_t* d_step_seq, hipStream_t stream) {
    if (!d_step_seq) return;
    hipLaunchKernelGGL(moe_offload_increment_step_kernel,
                       dim3(1u), dim3(32u), 0, stream, d_step_seq);
    hip_check(hipGetLastError(), "moe_offload_increment_step");
}

void moe_offload_remap_and_count(const int32_t* top_ids,
                                 const int32_t* d_perm,
                                 const uint32_t* d_hot_count_opt,
                                 uint32_t* d_expert_hits_opt,
                                 int32_t* out_ids,
                                 int count,
                                 int num_experts,
                                 hipStream_t stream,
                                 const RouteCounterCtrl* d_route_ctrl,
                                 uint32_t route_bank_stride,
                                 uint32_t route_layer_offset) {
    if (count <= 0) return;
    if (!top_ids || !out_ids || num_experts <= 0) {
        throw std::invalid_argument("moe_offload_remap_and_count: invalid argument");
    }
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    hipLaunchKernelGGL(moe_offload_remap_and_count_kernel,
                       dim3(blocks), dim3(256u), 0, stream,
                       top_ids, d_perm, d_hot_count_opt, d_expert_hits_opt,
                       out_ids, count, num_experts,
                       d_route_ctrl, route_bank_stride, route_layer_offset);
    hip_check(hipGetLastError(), "moe_offload_remap_and_count");
}

void moe_offload_mailbox_dispatch(const int32_t* top_ids,
                                  const float* input_f32,
                                  const quant::BlockQ8_1* input_q8_opt,
                                  const int32_t* d_perm,
                                  const uint32_t* d_hot_count,
                                  uint32_t* d_expert_hits,
                                  int32_t* out_perm_ids,
                                  uint32_t* d_has_cold,
                                  const uint32_t* d_step_seq,
                                  Qwen4OffloadMailboxLayer* mb_dev,
                                  int batch,
                                  int hidden_dim,
                                  hipStream_t stream,
                                  const uint32_t* d_timeout_flag,
                                  const RouteCounterCtrl* d_route_ctrl,
                                  uint32_t route_bank_stride,
                                  uint32_t route_layer_offset) {
    if (batch <= 0) return;
    if (batch > 4 || hidden_dim <= 0 || hidden_dim > kHidden || (input_q8_opt && (hidden_dim % 32) != 0)) {
        throw std::invalid_argument("moe_offload_mailbox_dispatch: invalid batch or hidden_dim");
    }
    if (!top_ids || !input_f32 || !d_hot_count || !out_perm_ids ||
        !d_has_cold || !d_step_seq || !mb_dev) {
        throw std::invalid_argument("moe_offload_mailbox_dispatch: null pointer");
    }
    hipLaunchKernelGGL(moe_offload_mailbox_dispatch_kernel,
                       dim3(1u), dim3(256u), 0, stream,
                       top_ids, input_f32, input_q8_opt,
                       d_perm, d_hot_count, d_expert_hits, out_perm_ids,
                       d_has_cold, d_step_seq, mb_dev, batch, hidden_dim,
                       d_timeout_flag,
                       d_route_ctrl, route_bank_stride, route_layer_offset);
    hip_check(hipGetLastError(), "moe_offload_mailbox_dispatch");
}

void moe_count_logical_routes(const int32_t* top_ids,
                              uint32_t* hits_banks,
                              const uint32_t* d_active_bank,
                              uint32_t bank_stride,
                              uint32_t layer_offset,
                              int n_assign,
                              int num_experts,
                              hipStream_t stream,
                              uint32_t sample_stride,
                              const RouteCounterCtrl* d_ctrl) {
    if (n_assign <= 0 || hits_banks == nullptr) return;
    if (!top_ids || num_experts <= 0) {
        throw std::invalid_argument("moe_count_logical_routes: invalid argument");
    }
    const unsigned blocks = static_cast<unsigned>((n_assign + 255) / 256);
    hipLaunchKernelGGL(moe_count_logical_routes_kernel,
                       dim3(blocks), dim3(256u), 0, stream,
                       top_ids, hits_banks, d_active_bank, d_ctrl,
                       bank_stride, layer_offset, n_assign, num_experts,
                       sample_stride == 0u ? 1u : sample_stride);
    hip_check(hipGetLastError(), "moe_count_logical_routes");
}

void moe_route_counter_advance_step(RouteCounterCtrl* d_ctrl, hipStream_t stream) {
    if (!d_ctrl) return;
    hipLaunchKernelGGL(moe_route_counter_advance_step_kernel,
                       dim3(1u), dim3(32u), 0, stream, d_ctrl);
    hip_check(hipGetLastError(), "moe_route_counter_advance_step");
}

void moe_route_counter_zero_bank(uint32_t* hits_banks,
                                 uint32_t bank_idx,
                                 uint32_t bank_stride,
                                 hipStream_t stream) {
    if (!hits_banks || bank_stride == 0u) return;
    uint32_t* dst = hits_banks + static_cast<size_t>(bank_idx & 1u) * static_cast<size_t>(bank_stride);
    hip_check(hipMemsetAsync(dst, 0, static_cast<size_t>(bank_stride) * sizeof(uint32_t), stream),
              "moe_route_counter_zero_bank");
}

void moe_route_counter_zero_inactive_bank(uint32_t* hits_banks,
                                          const RouteCounterCtrl* d_ctrl,
                                          uint32_t bank_stride,
                                          hipStream_t stream) {
    if (!hits_banks || !d_ctrl || bank_stride == 0u) return;
    const uint32_t work = ((bank_stride & 3u) == 0u) ? (bank_stride >> 2) : bank_stride;
    const unsigned blocks = static_cast<unsigned>((work + 255u) / 256u);
    hipLaunchKernelGGL(moe_route_counter_zero_inactive_bank_kernel,
                       dim3(blocks), dim3(256u), 0, stream,
                       hits_banks, d_ctrl, bank_stride);
    hip_check(hipGetLastError(), "moe_route_counter_zero_inactive_bank");
}

void moe_offload_mailbox_wait_copy(const uint32_t* d_has_cold,
                                  const uint32_t* d_step_seq,
                                  const Qwen4OffloadMailboxLayer* mb_dev,
                                  float* cold_outputs,
                                  uint32_t* d_timeout_flag,
                                  int batch,
                                  int hidden_dim,
                                  hipStream_t stream,
                                  uint64_t max_spins) {
    if (batch <= 0) return;
    if (batch > 4 || hidden_dim <= 0 || hidden_dim > kHidden) {
        throw std::invalid_argument("moe_offload_mailbox_wait_copy: invalid batch or hidden_dim");
    }
    if (!d_has_cold || !d_step_seq || !mb_dev || !cold_outputs) {
        throw std::invalid_argument("moe_offload_mailbox_wait_copy: null pointer");
    }
    hipLaunchKernelGGL(moe_offload_mailbox_wait_copy_kernel,
                       dim3(1u), dim3(256u), 0, stream,
                       d_has_cold, d_step_seq, mb_dev, cold_outputs,
                       d_timeout_flag, batch, hidden_dim, max_spins);
    hip_check(hipGetLastError(), "moe_offload_mailbox_wait_copy");
}

} // namespace g4::qwen4
