// High-throughput FP16-activation v_dot2_f32_f16 (fdot2) MoE Decode & GPU-Bucketed
// Verify HIP kernels for Qwen4-35B-A3B D5 precision.
//
// Targets both RX 7900 XTX (gfx1100 v_dot2acc_f32_f16) and RDNA4 (gfx1201 v_dot2_f32_f16)
// with zero VGPR/SGPR/scratch spills and 0.0e+00 bit-exact B=1 decode == B=2..32 verify parity.

#include "g4/quant/gemv_f16_moe.hpp"

#include "g4/quant/fdot2_common.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/soa_repack.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace g4::quant {

namespace {

using namespace g4::quant::fdot2;

inline void hip_check(hipError_t err, const char* ctx) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(err));
    }
}

template <GgmlType Type>
struct MoeLutSpec {
    using Elem = uint32_t;
    static constexpr int Count = 0;
};
template <> struct MoeLutSpec<GgmlType::IQ3_XXS> { using Elem = uint32_t; static constexpr int Count = kIq3xxsGridSize; };
template <> struct MoeLutSpec<GgmlType::IQ3_S>   { using Elem = uint32_t; static constexpr int Count = kIq3sGridSize; };

inline const void* lut_ptr_for_moe_type(GgmlType t) {
    switch (t) {
        case GgmlType::IQ3_XXS: return get_device_luts().iq3xxs_grid;
        case GgmlType::IQ3_S:   return get_device_luts().iq3s_grid;
        default:                return nullptr;
    }
}

template <GgmlType Type>
constexpr bool kTypeSupportsSoa =
    (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S || Type == GgmlType::IQ4_XS ||
     Type == GgmlType::Q6_K    || Type == GgmlType::Q8_0);

template <GgmlType Type>
constexpr bool kTypeIsBlk32 = (Type == GgmlType::Q8_0 || Type == GgmlType::IQ4_NL);

inline bool is_row_local_soa(GgmlType t, int cols) noexcept {
    switch (t) {
        case GgmlType::IQ3_XXS: return soa_iq3_xxs_is_row_local(cols);
        case GgmlType::IQ3_S:   return soa_iq3_s_is_row_local(cols);
        case GgmlType::IQ4_XS:  return soa_iq4_xs_is_row_local(cols);
        case GgmlType::Q6_K:    return soa_q6_K_is_row_local(cols);
        case GgmlType::Q8_0:    return soa_q8_0_is_row_local(cols);
        default:                return false;
    }
}

template <int Width>
__device__ __forceinline__ float subwarp_reduce_sum_f32(float v) {
    if constexpr (Width >= 32) v += __shfl_xor(v, 16, 32);
    if constexpr (Width >= 16) v += __shfl_xor(v, 8, 32);
    if constexpr (Width >= 8)  v += __shfl_xor(v, 4, 32);
    if constexpr (Width >= 4)  v += __shfl_xor(v, 2, 32);
    if constexpr (Width >= 2)  v += __shfl_xor(v, 1, 32);
    return v;
}

// Exact FP32 SiLU matching qwen4_cpu_expert.hpp:562 (g / (1.0f + expf(-g))).
__device__ __forceinline__ float silu_exact_f32(float x) {
    return x / (1.0f + expf(-x));
}

// XOR-biased (s ^ 0x80) IQ4_NL perm constants: eliminates 8x v_xor_b32 per subblock
// while producing bit-exact identical f16x2 outputs via unpack_u8x4_f16x2(..., -1152.0f).
constexpr uint32_t kIq4nlPermBias0 = kIq4nlPerm0 ^ 0x80808080u;
constexpr uint32_t kIq4nlPermBias1 = kIq4nlPerm1 ^ 0x80808080u;
constexpr uint32_t kIq4nlPermBias2 = kIq4nlPerm2 ^ 0x80808080u;
constexpr uint32_t kIq4nlPermBias3 = kIq4nlPerm3 ^ 0x80808080u;

__device__ __forceinline__ uint2 iq4nl_perm_pair_bias(uint32_t q4) {
    const uint32_t qe = q4;
    const uint32_t qo = q4 >> 4;
    const uint32_t el = dev_perm(kIq4nlPermBias1, kIq4nlPermBias0, qe & 0x07070707u);
    const uint32_t ol = dev_perm(kIq4nlPermBias1, kIq4nlPermBias0, qo & 0x07070707u);
    const uint32_t eh = dev_perm(kIq4nlPermBias3, kIq4nlPermBias2, qe & 0x07070707u);
    const uint32_t oh = dev_perm(kIq4nlPermBias3, kIq4nlPermBias2, qo & 0x07070707u);
    const uint32_t me = 0x03020100u | ((qe & 0x08080808u) >> 1);
    const uint32_t mo = 0x03020100u | ((qo & 0x08080808u) >> 1);
    return make_uint2(dev_perm(eh, el, me), dev_perm(oh, ol, mo));
}

// Staggered dual-accumulator fdot2 helpers (0.0e+00 bit-exact ascending k order for
// both acc_a and acc_b, unlocking RDNA3 v_dual_dot2acc_f32_f16 dual-issue!).
__device__ __forceinline__ void dot8_dual_f16x2(f16x2 a0, f16x2 a1, f16x2 a2, f16x2 a3,
                                                f16x2 b0, f16x2 b1, f16x2 b2, f16x2 b3,
                                                uint4 xv, float& acc_a, float& acc_b) {
    const f16x2 x0 = u32_to_f16x2(xv.x);
    const f16x2 x1 = u32_to_f16x2(xv.y);
    const f16x2 x2 = u32_to_f16x2(xv.z);
    const f16x2 x3 = u32_to_f16x2(xv.w);
    acc_a = dev_fdot2(a0, x0, acc_a);
    acc_a = dev_fdot2(a1, x1, acc_a); acc_b = dev_fdot2(b0, x0, acc_b);
    acc_a = dev_fdot2(a2, x2, acc_a); acc_b = dev_fdot2(b1, x1, acc_b);
    acc_a = dev_fdot2(a3, x3, acc_a); acc_b = dev_fdot2(b2, x2, acc_b);
    acc_b = dev_fdot2(b3, x3, acc_b);
}

// ============================================================================
// Activation Accessors for Shared Tile-Hoisted fdot2 Helpers
// ============================================================================

struct IndexedXView {
    const __half* base;
    int cols;
    const int32_t* tids;

    __device__ __forceinline__ uint4 load_u4(int t, int col_off) const {
        return half_load_u4(base + static_cast<size_t>(tids[t]) * static_cast<size_t>(cols) + col_off);
    }
};

struct ContiguousXView {
    const __half* base;
    int cols;
    int s_base;

    __device__ __forceinline__ uint4 load_u4(int t, int col_off) const {
        return half_load_u4(base + static_cast<size_t>(s_base + t) * static_cast<size_t>(cols) + col_off);
    }
};

struct SingleRowXView {
    const __half* row;

    __device__ __forceinline__ uint4 load_u4(int, int col_off) const {
        return half_load_u4(row + col_off);
    }
};

// Preloaded 32-half (4 x uint4) register cache for d_ff == 512 single-token down fast paths.
struct RegX512 {
    uint4 x0, x1, x2, x3;
    float xsum0, xsum1;
};

template <GgmlType Type>
__device__ __forceinline__ RegX512 preload_x512_reg(const __half* __restrict__ x_row, int sub16) {
    RegX512 rx{};
    if constexpr (Type == GgmlType::IQ4_XS || Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S) {
        const int sb_off = sub16 >> 3;
        const int sub8   = sub16 & 7;
        const __half* p = x_row + sb_off * 256 + sub8 * 32;
        rx.x0 = half_load_u4(p + 0);
        rx.x1 = half_load_u4(p + 8);
        rx.x2 = half_load_u4(p + 16);
        rx.x3 = half_load_u4(p + 24);
    } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        const int sb_off = sub16 >> 3;
        const int sub8   = sub16 & 7;
        const int g      = sub8 >> 1;
        const int half   = sub8 & 1;
        const __half* p0 = x_row + sb_off * 256 + (2 * g + 0) * 32 + half * 16;
        const __half* p1 = x_row + sb_off * 256 + (2 * g + 1) * 32 + half * 16;
        rx.x0 = half_load_u4(p0 + 0);
        rx.x1 = half_load_u4(p0 + 8);
        rx.x2 = half_load_u4(p1 + 0);
        rx.x3 = half_load_u4(p1 + 8);
        rx.xsum0 = sum16_f16(rx.x0, rx.x1);
        rx.xsum1 = sum16_f16(rx.x2, rx.x3);
    } else if constexpr (Type == GgmlType::Q6_K) {
        const int sb_off    = sub16 >> 3;
        const int sub8      = sub16 & 7;
        const int n_half    = sub8 >> 2;
        const int is_hi32   = (sub8 >> 1) & 1;
        const int half16    = sub8 & 1;
        const int x_elem_lo = n_half * 128 + is_hi32 * 32 + half16 * 16;
        const __half* p0 = x_row + sb_off * 256 + x_elem_lo;
        const __half* p1 = p0 + 64;
        rx.x0 = half_load_u4(p0 + 0);
        rx.x1 = half_load_u4(p0 + 8);
        rx.x2 = half_load_u4(p1 + 0);
        rx.x3 = half_load_u4(p1 + 8);
    } else if constexpr (Type == GgmlType::Q8_0) {
        const int bi0  = sub16 >> 1;
        const int sub2 = sub16 & 1;
        const __half* p0 = x_row + bi0 * 32 + sub2 * 16;
        const __half* p1 = x_row + (bi0 + 8) * 32 + sub2 * 16;
        rx.x0 = half_load_u4(p0 + 0);
        rx.x1 = half_load_u4(p0 + 8);
        rx.x2 = half_load_u4(p1 + 0);
        rx.x3 = half_load_u4(p1 + 8);
    } else if constexpr (Type == GgmlType::IQ4_NL) {
        const int bi0  = sub16 >> 1;
        const int sub2 = sub16 & 1;
        const __half* p0 = x_row + bi0 * 32 + sub2 * 8;
        const __half* p1 = x_row + (bi0 + 8) * 32 + sub2 * 8;
        rx.x0 = half_load_u4(p0 + 0);
        rx.x1 = half_load_u4(p0 + 16);
        rx.x2 = half_load_u4(p1 + 0);
        rx.x3 = half_load_u4(p1 + 16);
    }
    return rx;
}

// ============================================================================
// Core Shared Block/Superblock fdot2 Dot Helpers (ALL 8 Dtypes, Packed + SoA)
// Identical arithmetic order for TileT=1 and TileT=2/4/8 -> 0.0e+00 bit-exact!
// ============================================================================

template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal,
          int TileT, bool CheckBound, typename XView>
__device__ __forceinline__ void dot_sb256_f16_tile(const uint8_t* __restrict__ w_exp,
                                                   int row, int rows_total,
                                                   int num_sb, int sb, int sub8,
                                                   const void* __restrict__ lut_lds,
                                                   const XView& xview,
                                                   int t_cur,
                                                   float (&acc)[TileT]) {
    const int x_sb_base = sb * 256;

    if constexpr (Type == GgmlType::IQ4_XS) {
        uint4 qv;
        uint2 hdr;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ4_XS);
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * row_stride;
                qv  = ld_a16_u4<NonTemporal>(rp + static_cast<size_t>(sb) * 128u + static_cast<size_t>(sub8) * 16u);
                hdr = ld_a8_u2<NonTemporal>(rp + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 8u);
            } else {
                const size_t total_sb = static_cast<size_t>(rows_total) * static_cast<size_t>(num_sb);
                const size_t sb_abs   = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
                qv  = ld_a4_u4<NonTemporal>(w_exp + sb_abs * 128u + static_cast<size_t>(sub8) * 16u);
                hdr = ld_a4_u2<NonTemporal>(w_exp + total_sb * 128u + sb_abs * 8u);
            }
        } else {
            const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ4_XS);
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * row_stride + static_cast<size_t>(sb) * sizeof(BlockIQ4_XS);
            hdr = ld_a4_u2<NonTemporal>(bp);
            qv  = ld_a4_u4<NonTemporal>(bp + 8 + 16 * sub8);
        }

        const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t scales_h = hdr.x >> 16;
        const uint32_t scales_l = hdr.y;
        const int ls = static_cast<int>(((scales_l >> (4 * sub8)) & 0x0Fu) |
                                        (((scales_h >> (2 * sub8)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);

        const uint2 v0 = iq4nl_perm_pair_bias(qv.x);
        const uint2 v1 = iq4nl_perm_pair_bias(qv.y);
        const uint2 v2 = iq4nl_perm_pair_bias(qv.z);
        const uint2 v3 = iq4nl_perm_pair_bias(qv.w);

        const int col0 = x_sb_base + sub8 * 32;
        f16x2 wf[8];
        unpack_u8x4_f16x2(v0.x, static_cast<_Float16>(-1152.0f), wf[0], wf[1]);
        unpack_u8x4_f16x2(v1.x, static_cast<_Float16>(-1152.0f), wf[2], wf[3]);
        unpack_u8x4_f16x2(v2.x, static_cast<_Float16>(-1152.0f), wf[4], wf[5]);
        unpack_u8x4_f16x2(v3.x, static_cast<_Float16>(-1152.0f), wf[6], wf[7]);
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 x0 = xview.load_u4(t, col0 + 0);
                const uint4 x1 = xview.load_u4(t, col0 + 8);
                acc[t] = __builtin_fmaf(dl, dot16_f16x2(wf, x0, x1), acc[t]);
            }
        }

        unpack_u8x4_f16x2(v0.y, static_cast<_Float16>(-1152.0f), wf[0], wf[1]);
        unpack_u8x4_f16x2(v1.y, static_cast<_Float16>(-1152.0f), wf[2], wf[3]);
        unpack_u8x4_f16x2(v2.y, static_cast<_Float16>(-1152.0f), wf[4], wf[5]);
        unpack_u8x4_f16x2(v3.y, static_cast<_Float16>(-1152.0f), wf[6], wf[7]);
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 x2 = xview.load_u4(t, col0 + 16);
                const uint4 x3 = xview.load_u4(t, col0 + 24);
                acc[t] = __builtin_fmaf(dl, dot16_f16x2(wf, x2, x3), acc[t]);
            }
        }
    } else if constexpr (Type == GgmlType::IQ3_XXS) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        uint2 q0123;
        uint32_t aux32;
        float d;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_XXS);
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * row_stride;
                q0123 = ld_a4_u2<NonTemporal>(rp + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
                aux32 = ld_a4_u32<NonTemporal>(rp + static_cast<size_t>(num_sb) * 64u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
                d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + static_cast<size_t>(num_sb) * 96u + static_cast<size_t>(sb) * 2u));
            } else {
                const size_t total_sb = static_cast<size_t>(rows_total) * static_cast<size_t>(num_sb);
                const size_t sb_abs   = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
                q0123 = ld_a4_u2<NonTemporal>(w_exp + sb_abs * 64u + static_cast<size_t>(sub8) * 8u);
                aux32 = ld_a4_u32<NonTemporal>(w_exp + total_sb * 64u + sb_abs * 32u + static_cast<size_t>(sub8) * 4u);
                d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_sb * 96u + sb_abs * 2u));
            }
        } else {
            const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_XXS);
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * row_stride + static_cast<size_t>(sb) * sizeof(BlockIQ3_XXS);
            d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
            q0123 = ld_u2<NonTemporal>(bp + 2 + 8 * sub8);
            aux32 = ld_u32<NonTemporal>(bp + 66 + 4 * sub8);
        }

        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const int col0 = x_sb_base + sub8 * 32;
        float dot[TileT];
#pragma unroll
        for (int t = 0; t < TileT; ++t) dot[t] = 0.0f;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t g1 = grid_lds[qw & 0xFFu];
            const uint32_t g2 = grid_lds[(qw >> 8) & 0xFFu];
            const uint32_t s8 = unpack_signs_7bit(aux32 >> (7 * l));
            const uint32_t v1 = apply_signs_4b(g1, s8);
            const uint32_t v2 = apply_signs_4b(g2, s8 >> 4);
            f16x2 w01, w23, w45, w67;
            unpack_i8x4_f16x2(v1, w01, w23);
            unpack_i8x4_f16x2(v2, w45, w67);
#pragma unroll
            for (int t = 0; t < TileT; ++t) {
                if (!CheckBound || t < t_cur) {
                    const uint4 xv = xview.load_u4(t, col0 + l * 8);
                    dot[t] = dot8_f16x2(w01, w23, w45, w67, xv, dot[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                acc[t] = __builtin_fmaf(db, dot[t], acc[t]);
            }
        }
    } else if constexpr (Type == GgmlType::IQ3_S) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        uint2 q0123;
        uint32_t s4, qh;
        float dl;
        if constexpr (IsSoA) {
            uint8_t sc;
            float d;
            if constexpr (RowLocal) {
                const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_S);
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * row_stride;
                q0123 = ld_a4_u2<NonTemporal>(rp + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
                s4    = ld_a4_u32<NonTemporal>(rp + static_cast<size_t>(num_sb) * 64u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
                qh    = ld_u8<NonTemporal>(rp + static_cast<size_t>(num_sb) * 96u + static_cast<size_t>(sb) * 8u + static_cast<size_t>(sub8));
                sc    = ld_u8<NonTemporal>(rp + static_cast<size_t>(num_sb) * 104u + static_cast<size_t>(sb) * 4u + static_cast<size_t>(sub8 >> 1));
                d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + static_cast<size_t>(num_sb) * 108u + static_cast<size_t>(sb) * 2u));
            } else {
                const size_t total_sb = static_cast<size_t>(rows_total) * static_cast<size_t>(num_sb);
                const size_t sb_abs   = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
                q0123 = ld_u2<NonTemporal>(w_exp + sb_abs * 64u + static_cast<size_t>(sub8) * 8u);
                s4    = ld_u32<NonTemporal>(w_exp + total_sb * 64u + sb_abs * 32u + static_cast<size_t>(sub8) * 4u);
                qh    = ld_u8<NonTemporal>(w_exp + total_sb * 96u + sb_abs * 8u + static_cast<size_t>(sub8));
                sc    = ld_u8<NonTemporal>(w_exp + total_sb * 104u + sb_abs * 4u + static_cast<size_t>(sub8 >> 1));
                d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_sb * 108u + sb_abs * 2u));
            }
            const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
            dl = d * static_cast<float>(1u + 2u * ls);
        } else {
            const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_S);
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * row_stride + static_cast<size_t>(sb) * sizeof(BlockIQ3_S);
            const float d  = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
            q0123 = ld_u2<NonTemporal>(bp + 2 + 8 * sub8);
            qh    = ld_u8<NonTemporal>(bp + 66 + sub8);
            s4    = ld_u32<NonTemporal>(bp + 74 + 4 * sub8);
            const uint8_t sc = ld_u8<NonTemporal>(bp + 106 + (sub8 >> 1));
            const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
            dl = d * static_cast<float>(1u + 2u * ls);
        }

        const int col0 = x_sb_base + sub8 * 32;
        float dot[TileT];
#pragma unroll
        for (int t = 0; t < TileT; ++t) dot[t] = 0.0f;

        if constexpr (TileT == 1) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
                const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
                const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
                const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
                const uint32_t v1 = apply_signs_4b(grid_lds[idx1], s8);
                const uint32_t v2 = apply_signs_4b(grid_lds[idx2], s8 >> 4);
                f16x2 w01, w23, w45, w67;
                unpack_i8x4_f16x2(v1, w01, w23);
                unpack_i8x4_f16x2(v2, w45, w67);
                const uint4 xv = xview.load_u4(0, col0 + l * 8);
                dot[0] = dot8_f16x2(w01, w23, w45, w67, xv, dot[0]);
            }
        } else {
#pragma nounroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
                const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
                const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
                const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
                const uint32_t v1 = apply_signs_4b(grid_lds[idx1], s8);
                const uint32_t v2 = apply_signs_4b(grid_lds[idx2], s8 >> 4);
                f16x2 w01, w23, w45, w67;
                unpack_i8x4_f16x2(v1, w01, w23);
                unpack_i8x4_f16x2(v2, w45, w67);
#pragma unroll
                for (int t = 0; t < TileT; ++t) {
                    if (!CheckBound || t < t_cur) {
                        const uint4 xv = xview.load_u4(t, col0 + l * 8);
                        dot[t] = dot8_f16x2(w01, w23, w45, w67, xv, dot[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                acc[t] = __builtin_fmaf(dl, dot[t], acc[t]);
            }
        }
    } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        constexpr size_t kBlkBytes = ggml_block_bytes(Type);
        const size_t row_stride = static_cast<size_t>(num_sb) * kBlkBytes;
        const uint8_t* bp = w_exp + static_cast<size_t>(row) * row_stride + static_cast<size_t>(sb) * kBlkBytes;
        const int g    = sub8 >> 1;
        const int half = sub8 & 1;

        const uint4 hdr = ld_a16_u4<NonTemporal>(bp);
        float d, dmin;
        uint32_t sc0, m0, sc1, m1;
        unpack_q4k_scales(hdr, g, d, dmin, sc0, m0, sc1, m1);

        const float d_sc0 = d * static_cast<float>(sc0);
        const float dm_m0 = -(dmin * static_cast<float>(m0));
        const float d_sc1 = d * static_cast<float>(sc1);
        const float dm_m1 = -(dmin * static_cast<float>(m1));

        uint4 qlv, qhv;
        if constexpr (Type == GgmlType::Q4_K) {
            qlv = ld_a16_u4<NonTemporal>(bp + 16 + 32 * g + 16 * half);
            qhv = make_uint4(0u, 0u, 0u, 0u);
        } else {
            qhv = ld_a16_u4<NonTemporal>(bp + 16 + 16 * half);
            qlv = ld_a16_u4<NonTemporal>(bp + 48 + 32 * g + 16 * half);
        }

        f16x2 wf[8];
        if constexpr (Type == GgmlType::Q4_K) {
            unpack_q4_lo_f16x2(qlv, wf);
        } else {
            unpack_q5_lo_f16x2(qlv, qhv, 2 * g, wf);
        }
        const int col0 = x_sb_base + (2 * g) * 32 + half * 16;
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 x0 = xview.load_u4(t, col0 + 0);
                const uint4 x1 = xview.load_u4(t, col0 + 8);
                const float dot  = dot16_f16x2(wf, x0, x1);
                const float xsum = sum16_f16(x0, x1);
                acc[t] = __builtin_fmaf(d_sc0, dot, __builtin_fmaf(dm_m0, xsum, acc[t]));
                if constexpr (TileT >= 4 || (Type == GgmlType::Q5_K && TileT >= 2)) {
                    asm volatile("" : "+v"(acc[t]));
                }
            }
        }

        if constexpr (Type == GgmlType::Q4_K) {
            unpack_q4_hi_f16x2(qlv, wf);
        } else {
            unpack_q5_hi_f16x2(qlv, qhv, 2 * g + 1, wf);
        }
        const int col1 = x_sb_base + (2 * g + 1) * 32 + half * 16;
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 x0 = xview.load_u4(t, col1 + 0);
                const uint4 x1 = xview.load_u4(t, col1 + 8);
                const float dot  = dot16_f16x2(wf, x0, x1);
                const float xsum = sum16_f16(x0, x1);
                acc[t] = __builtin_fmaf(d_sc1, dot, __builtin_fmaf(dm_m1, xsum, acc[t]));
                if constexpr (TileT >= 4 || (Type == GgmlType::Q5_K && TileT >= 2)) {
                    asm volatile("" : "+v"(acc[t]));
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q6_K) {
        const int n_half    = sub8 >> 2;
        const int is_hi32   = (sub8 >> 1) & 1;
        const int half16    = sub8 & 1;
        const int qh_idx    = (n_half << 1) | half16;
        const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
        const int x_elem_lo = n_half * 128 + is_hi32 * 32 + half16 * 16;

        uint4 ql_v, qh_v;
        float d, d_lo, d_hi;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * row_stride;
                ql_v = ld_a16_u4<NonTemporal>(rp + static_cast<size_t>(sb) * 128u + static_cast<size_t>(sub8) * 16u);
                qh_v = ld_a16_u4<NonTemporal>(rp + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 64u + static_cast<size_t>(qh_idx) * 16u);
                const uint8_t* sc_p = rp + static_cast<size_t>(num_sb) * 192u + static_cast<size_t>(sb) * 16u;
                d    = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + static_cast<size_t>(num_sb) * 208u + static_cast<size_t>(sb) * 2u));
                d_lo = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(sc_p + sc_lo_idx)));
                d_hi = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(sc_p + sc_lo_idx + 4)));
            } else {
                const size_t total_sb = static_cast<size_t>(rows_total) * static_cast<size_t>(num_sb);
                const size_t sb_abs   = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
                ql_v = ld_u4<NonTemporal>(w_exp + sb_abs * 128u + static_cast<size_t>(sub8) * 16u);
                qh_v = ld_u4<NonTemporal>(w_exp + total_sb * 128u + sb_abs * 64u + static_cast<size_t>(qh_idx) * 16u);
                const uint8_t* sc_p = w_exp + total_sb * 192u + sb_abs * 16u;
                d    = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_sb * 208u + sb_abs * 2u));
                d_lo = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(sc_p + sc_lo_idx)));
                d_hi = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(sc_p + sc_lo_idx + 4)));
            }
        } else {
            const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * row_stride + static_cast<size_t>(sb) * sizeof(BlockQ6_K);
            ql_v = ld_u4<NonTemporal>(bp + 16 * sub8);
            qh_v = ld_u4<NonTemporal>(bp + 128 + 16 * qh_idx);
            d    = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp + 208));
            d_lo = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(bp + 192 + sc_lo_idx)));
            d_hi = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(bp + 192 + sc_lo_idx + 4)));
        }

        const int col_lo = x_sb_base + x_elem_lo;
        f16x2 wf[8];
        unpack_q6_lo_f16x2(ql_v, qh_v, is_hi32, wf);
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 x0 = xview.load_u4(t, col_lo + 0);
                const uint4 x1 = xview.load_u4(t, col_lo + 8);
                acc[t] = __builtin_fmaf(d_lo, dot16_f16x2(wf, x0, x1), acc[t]);
            }
        }

        unpack_q6_hi_f16x2(ql_v, qh_v, is_hi32, wf);
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 x0 = xview.load_u4(t, col_lo + 64);
                const uint4 x1 = xview.load_u4(t, col_lo + 72);
                acc[t] = __builtin_fmaf(d_hi, dot16_f16x2(wf, x0, x1), acc[t]);
            }
        }
    }
}

template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal,
          int TileT, bool CheckBound, typename XView>
__device__ __forceinline__ void dot_blk32_f16_tile(const uint8_t* __restrict__ w_exp,
                                                   int row, int rows_total,
                                                   int num_blk32, int bi, int sub2,
                                                   const XView& xview,
                                                   int t_cur,
                                                   float (&acc)[TileT]) {
    if constexpr (Type == GgmlType::Q8_0) {
        uint4 wv;
        float dw;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * row_stride;
                wv = ld_a16_u4<NonTemporal>(rp + static_cast<size_t>(bi) * 32u + static_cast<size_t>(sub2) * 16u);
                dw = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + static_cast<size_t>(num_blk32) * 32u + static_cast<size_t>(bi) * 2u));
            } else {
                const size_t total_blk32 = static_cast<size_t>(rows_total) * static_cast<size_t>(num_blk32);
                const size_t blk_abs     = static_cast<size_t>(row) * static_cast<size_t>(num_blk32) + static_cast<size_t>(bi);
                wv = ld_u4<NonTemporal>(w_exp + blk_abs * 32u + static_cast<size_t>(sub2) * 16u);
                dw = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_blk32 * 32u + blk_abs * 2u));
            }
        } else {
            const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * row_stride + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            dw = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
            wv = ld_u4<NonTemporal>(bp + 2 + sub2 * 16);
        }

        f16x2 wf[8];
        unpack_i8x16_f16x2(wv, wf);
        const int col0 = bi * 32 + sub2 * 16;
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 x0 = xview.load_u4(t, col0 + 0);
                const uint4 x1 = xview.load_u4(t, col0 + 8);
                acc[t] = __builtin_fmaf(dw, dot16_f16x2(wf, x0, x1), acc[t]);
            }
        }
    } else if constexpr (Type == GgmlType::IQ4_NL) {
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockIQ4_NL);
        const uint8_t* bp = w_exp + static_cast<size_t>(row) * row_stride + static_cast<size_t>(bi) * sizeof(BlockIQ4_NL);
        const float d   = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
        const uint2 q2  = ld_u2<NonTemporal>(bp + 2 + sub2 * 8);
        const uint2 v0  = iq4nl_perm_pair_bias(q2.x);
        const uint2 v1  = iq4nl_perm_pair_bias(q2.y);

        const int col0 = bi * 32 + sub2 * 8;
        f16x2 w01, w23, w45, w67;
        unpack_u8x4_f16x2(v0.x, static_cast<_Float16>(-1152.0f), w01, w23);
        unpack_u8x4_f16x2(v1.x, static_cast<_Float16>(-1152.0f), w45, w67);
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 xv = xview.load_u4(t, col0);
                acc[t] = __builtin_fmaf(d, dot8_f16x2(w01, w23, w45, w67, xv), acc[t]);
            }
        }

        unpack_u8x4_f16x2(v0.y, static_cast<_Float16>(-1152.0f), w01, w23);
        unpack_u8x4_f16x2(v1.y, static_cast<_Float16>(-1152.0f), w45, w67);
#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (!CheckBound || t < t_cur) {
                const uint4 xv = xview.load_u4(t, col0 + 16);
                acc[t] = __builtin_fmaf(d, dot8_f16x2(w01, w23, w45, w67, xv), acc[t]);
            }
        }
    }
}

// Register-cached single-token d_ff == 512 dot helper (0.0e+00 bit-exact with dot_*_f16_tile!).
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal>
__device__ __forceinline__ float dot_d512_f16_reg(const uint8_t* __restrict__ w_exp,
                                                  int row, int rows_total,
                                                  int sub16,
                                                  const void* __restrict__ lut_lds,
                                                  const RegX512& rx) {
    if constexpr (Type == GgmlType::IQ4_XS) {
        const int sb   = sub16 >> 3;
        const int sub8 = sub16 & 7;
        uint4 qv;
        uint2 hdr;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ4_XS));
                qv  = ld_a16_u4<NonTemporal>(rp + static_cast<size_t>(sb) * 128u + static_cast<size_t>(sub8) * 16u);
                hdr = ld_a8_u2<NonTemporal>(rp + 256u + static_cast<size_t>(sb) * 8u);
            } else {
                const size_t total_sb = static_cast<size_t>(rows_total) * 2u;
                const size_t sb_abs   = static_cast<size_t>(row) * 2u + static_cast<size_t>(sb);
                qv  = ld_a4_u4<NonTemporal>(w_exp + sb_abs * 128u + static_cast<size_t>(sub8) * 16u);
                hdr = ld_a4_u2<NonTemporal>(w_exp + total_sb * 128u + sb_abs * 8u);
            }
        } else {
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ4_XS)) + static_cast<size_t>(sb) * sizeof(BlockIQ4_XS);
            hdr = ld_a4_u2<NonTemporal>(bp);
            qv  = ld_a4_u4<NonTemporal>(bp + 8 + 16 * sub8);
        }
        const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t scales_h = hdr.x >> 16;
        const uint32_t scales_l = hdr.y;
        const int ls = static_cast<int>(((scales_l >> (4 * sub8)) & 0x0Fu) |
                                        (((scales_h >> (2 * sub8)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);
        const uint2 v0 = iq4nl_perm_pair_bias(qv.x);
        const uint2 v1 = iq4nl_perm_pair_bias(qv.y);
        const uint2 v2 = iq4nl_perm_pair_bias(qv.z);
        const uint2 v3 = iq4nl_perm_pair_bias(qv.w);
        f16x2 wf[8];
        unpack_u8x4_f16x2(v0.x, static_cast<_Float16>(-1152.0f), wf[0], wf[1]);
        unpack_u8x4_f16x2(v1.x, static_cast<_Float16>(-1152.0f), wf[2], wf[3]);
        unpack_u8x4_f16x2(v2.x, static_cast<_Float16>(-1152.0f), wf[4], wf[5]);
        unpack_u8x4_f16x2(v3.x, static_cast<_Float16>(-1152.0f), wf[6], wf[7]);
        float acc = __builtin_fmaf(dl, dot16_f16x2(wf, rx.x0, rx.x1), 0.0f);
        unpack_u8x4_f16x2(v0.y, static_cast<_Float16>(-1152.0f), wf[0], wf[1]);
        unpack_u8x4_f16x2(v1.y, static_cast<_Float16>(-1152.0f), wf[2], wf[3]);
        unpack_u8x4_f16x2(v2.y, static_cast<_Float16>(-1152.0f), wf[4], wf[5]);
        unpack_u8x4_f16x2(v3.y, static_cast<_Float16>(-1152.0f), wf[6], wf[7]);
        return __builtin_fmaf(dl, dot16_f16x2(wf, rx.x2, rx.x3), acc);
    } else if constexpr (Type == GgmlType::IQ3_XXS) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        const int sb   = sub16 >> 3;
        const int sub8 = sub16 & 7;
        uint2 q0123;
        uint32_t aux32;
        float d;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ3_XXS));
                q0123 = ld_a4_u2<NonTemporal>(rp + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
                aux32 = ld_a4_u32<NonTemporal>(rp + 128u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
                d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + 192u + static_cast<size_t>(sb) * 2u));
            } else {
                const size_t total_sb = static_cast<size_t>(rows_total) * 2u;
                const size_t sb_abs   = static_cast<size_t>(row) * 2u + static_cast<size_t>(sb);
                q0123 = ld_a4_u2<NonTemporal>(w_exp + sb_abs * 64u + static_cast<size_t>(sub8) * 8u);
                aux32 = ld_a4_u32<NonTemporal>(w_exp + total_sb * 64u + sb_abs * 32u + static_cast<size_t>(sub8) * 4u);
                d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_sb * 96u + sb_abs * 2u));
            }
        } else {
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ3_XXS)) + static_cast<size_t>(sb) * sizeof(BlockIQ3_XXS);
            d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
            q0123 = ld_u2<NonTemporal>(bp + 2 + 8 * sub8);
            aux32 = ld_u32<NonTemporal>(bp + 66 + 4 * sub8);
        }
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint4 xarr[4] = {rx.x0, rx.x1, rx.x2, rx.x3};
        float dot = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t g1 = grid_lds[qw & 0xFFu];
            const uint32_t g2 = grid_lds[(qw >> 8) & 0xFFu];
            const uint32_t s8 = unpack_signs_7bit(aux32 >> (7 * l));
            f16x2 w01, w23, w45, w67;
            unpack_i8x4_f16x2(apply_signs_4b(g1, s8), w01, w23);
            unpack_i8x4_f16x2(apply_signs_4b(g2, s8 >> 4), w45, w67);
            dot = dot8_f16x2(w01, w23, w45, w67, xarr[l], dot);
        }
        return __builtin_fmaf(db, dot, 0.0f);
    } else if constexpr (Type == GgmlType::IQ3_S) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        const int sb   = sub16 >> 3;
        const int sub8 = sub16 & 7;
        uint2 q0123;
        uint32_t s4, qh;
        float dl;
        if constexpr (IsSoA) {
            uint8_t sc;
            float d;
            if constexpr (RowLocal) {
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ3_S));
                q0123 = ld_a4_u2<NonTemporal>(rp + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
                s4    = ld_a4_u32<NonTemporal>(rp + 128u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
                qh    = ld_u8<NonTemporal>(rp + 192u + static_cast<size_t>(sb) * 8u + static_cast<size_t>(sub8));
                sc    = ld_u8<NonTemporal>(rp + 208u + static_cast<size_t>(sb) * 4u + static_cast<size_t>(sub8 >> 1));
                d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + 216u + static_cast<size_t>(sb) * 2u));
            } else {
                const size_t total_sb = static_cast<size_t>(rows_total) * 2u;
                const size_t sb_abs   = static_cast<size_t>(row) * 2u + static_cast<size_t>(sb);
                q0123 = ld_u2<NonTemporal>(w_exp + sb_abs * 64u + static_cast<size_t>(sub8) * 8u);
                s4    = ld_u32<NonTemporal>(w_exp + total_sb * 64u + sb_abs * 32u + static_cast<size_t>(sub8) * 4u);
                qh    = ld_u8<NonTemporal>(w_exp + total_sb * 96u + sb_abs * 8u + static_cast<size_t>(sub8));
                sc    = ld_u8<NonTemporal>(w_exp + total_sb * 104u + sb_abs * 4u + static_cast<size_t>(sub8 >> 1));
                d     = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_sb * 108u + sb_abs * 2u));
            }
            const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
            dl = d * static_cast<float>(1u + 2u * ls);
        } else {
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ3_S)) + static_cast<size_t>(sb) * sizeof(BlockIQ3_S);
            const float d  = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
            q0123 = ld_u2<NonTemporal>(bp + 2 + 8 * sub8);
            qh    = ld_u8<NonTemporal>(bp + 66 + sub8);
            s4    = ld_u32<NonTemporal>(bp + 74 + 4 * sub8);
            const uint8_t sc = ld_u8<NonTemporal>(bp + 106 + (sub8 >> 1));
            const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
            dl = d * static_cast<float>(1u + 2u * ls);
        }
        const uint4 xarr[4] = {rx.x0, rx.x1, rx.x2, rx.x3};
        float dot = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
            const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
            const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
            f16x2 w01, w23, w45, w67;
            unpack_i8x4_f16x2(apply_signs_4b(grid_lds[idx1], s8), w01, w23);
            unpack_i8x4_f16x2(apply_signs_4b(grid_lds[idx2], s8 >> 4), w45, w67);
            dot = dot8_f16x2(w01, w23, w45, w67, xarr[l], dot);
        }
        return __builtin_fmaf(dl, dot, 0.0f);
    } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        constexpr size_t kBlkBytes = ggml_block_bytes(Type);
        const int sb   = sub16 >> 3;
        const int sub8 = sub16 & 7;
        const int g    = sub8 >> 1;
        const int half = sub8 & 1;
        const uint8_t* bp = w_exp + static_cast<size_t>(row) * (2u * kBlkBytes) + static_cast<size_t>(sb) * kBlkBytes;
        const uint4 hdr = ld_a16_u4<NonTemporal>(bp);
        float d, dmin;
        uint32_t sc0, m0, sc1, m1;
        unpack_q4k_scales(hdr, g, d, dmin, sc0, m0, sc1, m1);

        const float d_sc0 = d * static_cast<float>(sc0);
        const float dm_m0 = -(dmin * static_cast<float>(m0));
        const float d_sc1 = d * static_cast<float>(sc1);
        const float dm_m1 = -(dmin * static_cast<float>(m1));

        uint4 qlv, qhv;
        if constexpr (Type == GgmlType::Q4_K) {
            qlv = ld_a16_u4<NonTemporal>(bp + 16 + 32 * g + 16 * half);
            qhv = make_uint4(0u, 0u, 0u, 0u);
        } else {
            qhv = ld_a16_u4<NonTemporal>(bp + 16 + 16 * half);
            qlv = ld_a16_u4<NonTemporal>(bp + 48 + 32 * g + 16 * half);
        }
        f16x2 wf[8];
        if constexpr (Type == GgmlType::Q4_K) unpack_q4_lo_f16x2(qlv, wf);
        else                                  unpack_q5_lo_f16x2(qlv, qhv, 2 * g, wf);
        float acc = __builtin_fmaf(d_sc0, dot16_f16x2(wf, rx.x0, rx.x1), __builtin_fmaf(dm_m0, rx.xsum0, 0.0f));
        if constexpr (Type == GgmlType::Q4_K) unpack_q4_hi_f16x2(qlv, wf);
        else                                  unpack_q5_hi_f16x2(qlv, qhv, 2 * g + 1, wf);
        return __builtin_fmaf(d_sc1, dot16_f16x2(wf, rx.x2, rx.x3), __builtin_fmaf(dm_m1, rx.xsum1, acc));
    } else if constexpr (Type == GgmlType::Q6_K) {
        const int sb        = sub16 >> 3;
        const int sub8      = sub16 & 7;
        const int n_half    = sub8 >> 2;
        const int is_hi32   = (sub8 >> 1) & 1;
        const int half16    = sub8 & 1;
        const int qh_idx    = (n_half << 1) | half16;
        const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
        uint4 ql_v, qh_v;
        float d, d_lo, d_hi;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                const uint8_t* rp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockQ6_K));
                ql_v = ld_a16_u4<NonTemporal>(rp + static_cast<size_t>(sb) * 128u + static_cast<size_t>(sub8) * 16u);
                qh_v = ld_a16_u4<NonTemporal>(rp + 256u + static_cast<size_t>(sb) * 64u + static_cast<size_t>(qh_idx) * 16u);
                const uint8_t* sc_p = rp + 384u + static_cast<size_t>(sb) * 16u;
                d    = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + 416u + static_cast<size_t>(sb) * 2u));
                d_lo = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(sc_p + sc_lo_idx)));
                d_hi = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(sc_p + sc_lo_idx + 4)));
            } else {
                const size_t total_sb = static_cast<size_t>(rows_total) * 2u;
                const size_t sb_abs   = static_cast<size_t>(row) * 2u + static_cast<size_t>(sb);
                ql_v = ld_u4<NonTemporal>(w_exp + sb_abs * 128u + static_cast<size_t>(sub8) * 16u);
                qh_v = ld_u4<NonTemporal>(w_exp + total_sb * 128u + sb_abs * 64u + static_cast<size_t>(qh_idx) * 16u);
                const uint8_t* sc_p = w_exp + total_sb * 192u + sb_abs * 16u;
                d    = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_sb * 208u + sb_abs * 2u));
                d_lo = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(sc_p + sc_lo_idx)));
                d_hi = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(sc_p + sc_lo_idx + 4)));
            }
        } else {
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockQ6_K)) + static_cast<size_t>(sb) * sizeof(BlockQ6_K);
            ql_v = ld_u4<NonTemporal>(bp + 16 * sub8);
            qh_v = ld_u4<NonTemporal>(bp + 128 + 16 * qh_idx);
            d    = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp + 208));
            d_lo = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(bp + 192 + sc_lo_idx)));
            d_hi = d * static_cast<float>(static_cast<int8_t>(ld_u8<NonTemporal>(bp + 192 + sc_lo_idx + 4)));
        }
        f16x2 wf[8];
        unpack_q6_lo_f16x2(ql_v, qh_v, is_hi32, wf);
        float acc = __builtin_fmaf(d_lo, dot16_f16x2(wf, rx.x0, rx.x1), 0.0f);
        unpack_q6_hi_f16x2(ql_v, qh_v, is_hi32, wf);
        return __builtin_fmaf(d_hi, dot16_f16x2(wf, rx.x2, rx.x3), acc);
    } else if constexpr (Type == GgmlType::Q8_0) {
        const int bi0  = sub16 >> 1;
        const int sub2 = sub16 & 1;
        float acc = 0.0f;
        auto step_blk = [&](int bi, uint4 xa, uint4 xb) {
            uint4 wv;
            float dw;
            if constexpr (IsSoA) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_exp + static_cast<size_t>(row) * (16u * sizeof(BlockQ8_0));
                    wv = ld_a16_u4<NonTemporal>(rp + static_cast<size_t>(bi) * 32u + static_cast<size_t>(sub2) * 16u);
                    dw = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + 512u + static_cast<size_t>(bi) * 2u));
                } else {
                    const size_t total_blk = static_cast<size_t>(rows_total) * 16u;
                    const size_t blk_abs   = static_cast<size_t>(row) * 16u + static_cast<size_t>(bi);
                    wv = ld_u4<NonTemporal>(w_exp + blk_abs * 32u + static_cast<size_t>(sub2) * 16u);
                    dw = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_blk * 32u + blk_abs * 2u));
                }
            } else {
                const uint8_t* bp = w_exp + static_cast<size_t>(row) * (16u * sizeof(BlockQ8_0)) + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
                dw = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
                wv = ld_u4<NonTemporal>(bp + 2 + sub2 * 16);
            }
            f16x2 wf[8];
            unpack_i8x16_f16x2(wv, wf);
            acc = __builtin_fmaf(dw, dot16_f16x2(wf, xa, xb), acc);
        };
        step_blk(bi0, rx.x0, rx.x1);
        step_blk(bi0 + 8, rx.x2, rx.x3);
        return acc;
    } else if constexpr (Type == GgmlType::IQ4_NL) {
        const int bi0  = sub16 >> 1;
        const int sub2 = sub16 & 1;
        float acc = 0.0f;
        auto step_blk = [&](int bi, uint4 xa, uint4 xb) {
            const uint8_t* bp = w_exp + static_cast<size_t>(row) * (16u * sizeof(BlockIQ4_NL)) + static_cast<size_t>(bi) * sizeof(BlockIQ4_NL);
            const float d  = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
            const uint2 q2 = ld_u2<NonTemporal>(bp + 2 + sub2 * 8);
            const uint2 v0 = iq4nl_perm_pair_bias(q2.x);
            const uint2 v1 = iq4nl_perm_pair_bias(q2.y);
            f16x2 w01, w23, w45, w67;
            unpack_u8x4_f16x2(v0.x, static_cast<_Float16>(-1152.0f), w01, w23);
            unpack_u8x4_f16x2(v1.x, static_cast<_Float16>(-1152.0f), w45, w67);
            acc = __builtin_fmaf(d, dot8_f16x2(w01, w23, w45, w67, xa), acc);
            unpack_u8x4_f16x2(v0.y, static_cast<_Float16>(-1152.0f), w01, w23);
            unpack_u8x4_f16x2(v1.y, static_cast<_Float16>(-1152.0f), w45, w67);
            acc = __builtin_fmaf(d, dot8_f16x2(w01, w23, w45, w67, xb), acc);
        };
        step_blk(bi0, rx.x0, rx.x1);
        step_blk(bi0 + 8, rx.x2, rx.x3);
        return acc;
    }
    return 0.0f;
}

// Paired 2-row d_ff == 512 dot helper: overlaps weight loads for (row0, row1) (2x MLP)
// and unlocks RDNA3 v_dual_dot2acc_f32_f16 dual-issue via staggered dot8_dual_f16x2
// while preserving 0.0e+00 bit-exact per-row K-reduction order!
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal>
__device__ __forceinline__ void dot_d512_f16_reg_pair(const uint8_t* __restrict__ w_exp,
                                                      int row0, int row1, int rows_total,
                                                      int sub16,
                                                      const void* __restrict__ lut_lds,
                                                      const RegX512& rx,
                                                      float& out0, float& out1) {
    if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        constexpr size_t kBlkBytes = ggml_block_bytes(Type);
        const int sb   = sub16 >> 3;
        const int sub8 = sub16 & 7;
        const int g    = sub8 >> 1;
        const int half = sub8 & 1;
        const uint8_t* bp0 = w_exp + static_cast<size_t>(row0) * (2u * kBlkBytes) + static_cast<size_t>(sb) * kBlkBytes;
        const uint8_t* bp1 = w_exp + static_cast<size_t>(row1) * (2u * kBlkBytes) + static_cast<size_t>(sb) * kBlkBytes;

        // Issue weight loads for BOTH rows together (2x MLP!)
        const uint4 hdr0 = ld_a16_u4<NonTemporal>(bp0);
        const uint4 hdr1 = ld_a16_u4<NonTemporal>(bp1);
        uint4 ql0, qh0, ql1, qh1;
        if constexpr (Type == GgmlType::Q4_K) {
            ql0 = ld_a16_u4<NonTemporal>(bp0 + 16 + 32 * g + 16 * half);
            ql1 = ld_a16_u4<NonTemporal>(bp1 + 16 + 32 * g + 16 * half);
            qh0 = make_uint4(0u, 0u, 0u, 0u);
            qh1 = make_uint4(0u, 0u, 0u, 0u);
        } else {
            qh0 = ld_a16_u4<NonTemporal>(bp0 + 16 + 16 * half);
            ql0 = ld_a16_u4<NonTemporal>(bp0 + 48 + 32 * g + 16 * half);
            qh1 = ld_a16_u4<NonTemporal>(bp1 + 16 + 16 * half);
            ql1 = ld_a16_u4<NonTemporal>(bp1 + 48 + 32 * g + 16 * half);
        }

        float d0, dm0, d1, dm1;
        uint32_t sc00, m00, sc01, m01, sc10, m10, sc11, m11;
        unpack_q4k_scales(hdr0, g, d0, dm0, sc00, m00, sc01, m01);
        unpack_q4k_scales(hdr1, g, d1, dm1, sc10, m10, sc11, m11);

        const int sh0 = 2 * g;
        const int sh1 = 2 * g + 1;
        auto q_lo = [&](uint32_t ql, uint32_t qh) -> uint32_t {
            if constexpr (Type == GgmlType::Q4_K) return ql & 0x0F0F0F0Fu;
            else return (ql & 0x0F0F0F0Fu) | (((qh >> sh0) << 4) & 0x10101010u);
        };
        auto q_hi = [&](uint32_t ql, uint32_t qh) -> uint32_t {
            if constexpr (Type == GgmlType::Q4_K) return (ql >> 4) & 0x0F0F0F0Fu;
            else return ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> sh1) << 4) & 0x10101010u);
        };

        // Low sub-block (x0, x1): unpack 8 elements at a time -> 8 VGPRs peak + dual-issue fdot2!
        float t0 = 0.0f, t1 = 0.0f;
        f16x2 a0, a1, a2, a3, b0, b1, b2, b3;
        unpack_u8x4_f16x2(q_lo(ql0.x, qh0.x), static_cast<_Float16>(-1024.0f), a0, a1);
        unpack_u8x4_f16x2(q_lo(ql0.y, qh0.y), static_cast<_Float16>(-1024.0f), a2, a3);
        unpack_u8x4_f16x2(q_lo(ql1.x, qh1.x), static_cast<_Float16>(-1024.0f), b0, b1);
        unpack_u8x4_f16x2(q_lo(ql1.y, qh1.y), static_cast<_Float16>(-1024.0f), b2, b3);
        dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, rx.x0, t0, t1);

        unpack_u8x4_f16x2(q_lo(ql0.z, qh0.z), static_cast<_Float16>(-1024.0f), a0, a1);
        unpack_u8x4_f16x2(q_lo(ql0.w, qh0.w), static_cast<_Float16>(-1024.0f), a2, a3);
        unpack_u8x4_f16x2(q_lo(ql1.z, qh1.z), static_cast<_Float16>(-1024.0f), b0, b1);
        unpack_u8x4_f16x2(q_lo(ql1.w, qh1.w), static_cast<_Float16>(-1024.0f), b2, b3);
        dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, rx.x1, t0, t1);

        float acc0 = __builtin_fmaf(d0 * static_cast<float>(sc00), t0,
                                    __builtin_fmaf(-(dm0 * static_cast<float>(m00)), rx.xsum0, 0.0f));
        float acc1 = __builtin_fmaf(d1 * static_cast<float>(sc10), t1,
                                    __builtin_fmaf(-(dm1 * static_cast<float>(m10)), rx.xsum0, 0.0f));

        // High sub-block (x2, x3)
        t0 = 0.0f; t1 = 0.0f;
        unpack_u8x4_f16x2(q_hi(ql0.x, qh0.x), static_cast<_Float16>(-1024.0f), a0, a1);
        unpack_u8x4_f16x2(q_hi(ql0.y, qh0.y), static_cast<_Float16>(-1024.0f), a2, a3);
        unpack_u8x4_f16x2(q_hi(ql1.x, qh1.x), static_cast<_Float16>(-1024.0f), b0, b1);
        unpack_u8x4_f16x2(q_hi(ql1.y, qh1.y), static_cast<_Float16>(-1024.0f), b2, b3);
        dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, rx.x2, t0, t1);

        unpack_u8x4_f16x2(q_hi(ql0.z, qh0.z), static_cast<_Float16>(-1024.0f), a0, a1);
        unpack_u8x4_f16x2(q_hi(ql0.w, qh0.w), static_cast<_Float16>(-1024.0f), a2, a3);
        unpack_u8x4_f16x2(q_hi(ql1.z, qh1.z), static_cast<_Float16>(-1024.0f), b0, b1);
        unpack_u8x4_f16x2(q_hi(ql1.w, qh1.w), static_cast<_Float16>(-1024.0f), b2, b3);
        dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, rx.x3, t0, t1);

        out0 = __builtin_fmaf(d0 * static_cast<float>(sc01), t0,
                              __builtin_fmaf(-(dm0 * static_cast<float>(m01)), rx.xsum1, acc0));
        out1 = __builtin_fmaf(d1 * static_cast<float>(sc11), t1,
                              __builtin_fmaf(-(dm1 * static_cast<float>(m11)), rx.xsum1, acc1));
    } else if constexpr (Type == GgmlType::IQ4_XS) {
        const int sb   = sub16 >> 3;
        const int sub8 = sub16 & 7;
        uint4 qv0, qv1;
        uint2 hdr0, hdr1;
        auto load_one = [&](int row, uint4& qv, uint2& hdr) {
            if constexpr (IsSoA) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ4_XS));
                    qv  = ld_a16_u4<NonTemporal>(rp + static_cast<size_t>(sb) * 128u + static_cast<size_t>(sub8) * 16u);
                    hdr = ld_a8_u2<NonTemporal>(rp + 256u + static_cast<size_t>(sb) * 8u);
                } else {
                    const size_t total_sb = static_cast<size_t>(rows_total) * 2u;
                    const size_t sb_abs   = static_cast<size_t>(row) * 2u + static_cast<size_t>(sb);
                    qv  = ld_a4_u4<NonTemporal>(w_exp + sb_abs * 128u + static_cast<size_t>(sub8) * 16u);
                    hdr = ld_a4_u2<NonTemporal>(w_exp + total_sb * 128u + sb_abs * 8u);
                }
            } else {
                const uint8_t* bp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ4_XS)) + static_cast<size_t>(sb) * sizeof(BlockIQ4_XS);
                hdr = ld_a4_u2<NonTemporal>(bp);
                qv  = ld_a4_u4<NonTemporal>(bp + 8 + 16 * sub8);
            }
        };
        load_one(row0, qv0, hdr0);
        load_one(row1, qv1, hdr1);

        auto calc_dl = [&](uint2 h) -> float {
            const float d = fp16_bits_to_f32(static_cast<uint16_t>(h.x & 0xFFFFu));
            const int ls = static_cast<int>(((h.y >> (4 * sub8)) & 0x0Fu) |
                                            ((((h.x >> 16) >> (2 * sub8)) & 3u) << 4));
            return d * static_cast<float>(ls - 32);
        };
        const float dl0 = calc_dl(hdr0);
        const float dl1 = calc_dl(hdr1);

        // Process 2 q-words at a time (8 low + 8 high) -> peak low VGPRs + dual-issue fdot2!
        const uint2 p0x = iq4nl_perm_pair_bias(qv0.x);
        const uint2 p0y = iq4nl_perm_pair_bias(qv0.y);
        const uint2 p1x = iq4nl_perm_pair_bias(qv1.x);
        const uint2 p1y = iq4nl_perm_pair_bias(qv1.y);
        f16x2 a0, a1, a2, a3, b0, b1, b2, b3;
        float lo0 = 0.0f, lo1 = 0.0f, hi0 = 0.0f, hi1 = 0.0f;

        unpack_u8x4_f16x2(p0x.x, static_cast<_Float16>(-1152.0f), a0, a1);
        unpack_u8x4_f16x2(p0y.x, static_cast<_Float16>(-1152.0f), a2, a3);
        unpack_u8x4_f16x2(p1x.x, static_cast<_Float16>(-1152.0f), b0, b1);
        unpack_u8x4_f16x2(p1y.x, static_cast<_Float16>(-1152.0f), b2, b3);
        dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, rx.x0, lo0, lo1);

        unpack_u8x4_f16x2(p0x.y, static_cast<_Float16>(-1152.0f), a0, a1);
        unpack_u8x4_f16x2(p0y.y, static_cast<_Float16>(-1152.0f), a2, a3);
        unpack_u8x4_f16x2(p1x.y, static_cast<_Float16>(-1152.0f), b0, b1);
        unpack_u8x4_f16x2(p1y.y, static_cast<_Float16>(-1152.0f), b2, b3);
        dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, rx.x2, hi0, hi1);

        const uint2 p0z = iq4nl_perm_pair_bias(qv0.z);
        const uint2 p0w = iq4nl_perm_pair_bias(qv0.w);
        const uint2 p1z = iq4nl_perm_pair_bias(qv1.z);
        const uint2 p1w = iq4nl_perm_pair_bias(qv1.w);

        unpack_u8x4_f16x2(p0z.x, static_cast<_Float16>(-1152.0f), a0, a1);
        unpack_u8x4_f16x2(p0w.x, static_cast<_Float16>(-1152.0f), a2, a3);
        unpack_u8x4_f16x2(p1z.x, static_cast<_Float16>(-1152.0f), b0, b1);
        unpack_u8x4_f16x2(p1w.x, static_cast<_Float16>(-1152.0f), b2, b3);
        dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, rx.x1, lo0, lo1);

        unpack_u8x4_f16x2(p0z.y, static_cast<_Float16>(-1152.0f), a0, a1);
        unpack_u8x4_f16x2(p0w.y, static_cast<_Float16>(-1152.0f), a2, a3);
        unpack_u8x4_f16x2(p1z.y, static_cast<_Float16>(-1152.0f), b0, b1);
        unpack_u8x4_f16x2(p1w.y, static_cast<_Float16>(-1152.0f), b2, b3);
        dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, rx.x3, hi0, hi1);

        out0 = __builtin_fmaf(dl0, hi0, __builtin_fmaf(dl0, lo0, 0.0f));
        out1 = __builtin_fmaf(dl1, hi1, __builtin_fmaf(dl1, lo1, 0.0f));
    } else if constexpr (Type == GgmlType::IQ3_S) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        const int sb   = sub16 >> 3;
        const int sub8 = sub16 & 7;
        uint2 q0, q1;
        uint32_t s0, s1, qh0, qh1;
        float dl0, dl1;
        auto load_one = [&](int row, uint2& q, uint32_t& s4, uint32_t& qh, float& dl) {
            if constexpr (IsSoA) {
                uint8_t sc;
                float d;
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ3_S));
                    q  = ld_a4_u2<NonTemporal>(rp + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
                    s4 = ld_a4_u32<NonTemporal>(rp + 128u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
                    qh = ld_u8<NonTemporal>(rp + 192u + static_cast<size_t>(sb) * 8u + static_cast<size_t>(sub8));
                    sc = ld_u8<NonTemporal>(rp + 208u + static_cast<size_t>(sb) * 4u + static_cast<size_t>(sub8 >> 1));
                    d  = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + 216u + static_cast<size_t>(sb) * 2u));
                } else {
                    const size_t total_sb = static_cast<size_t>(rows_total) * 2u;
                    const size_t sb_abs   = static_cast<size_t>(row) * 2u + static_cast<size_t>(sb);
                    q  = ld_u2<NonTemporal>(w_exp + sb_abs * 64u + static_cast<size_t>(sub8) * 8u);
                    s4 = ld_u32<NonTemporal>(w_exp + total_sb * 64u + sb_abs * 32u + static_cast<size_t>(sub8) * 4u);
                    qh = ld_u8<NonTemporal>(w_exp + total_sb * 96u + sb_abs * 8u + static_cast<size_t>(sub8));
                    sc = ld_u8<NonTemporal>(w_exp + total_sb * 104u + sb_abs * 4u + static_cast<size_t>(sub8 >> 1));
                    d  = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_sb * 108u + sb_abs * 2u));
                }
                const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
                dl = d * static_cast<float>(1u + 2u * ls);
            } else {
                const uint8_t* bp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ3_S)) + static_cast<size_t>(sb) * sizeof(BlockIQ3_S);
                const float d  = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
                q  = ld_u2<NonTemporal>(bp + 2 + 8 * sub8);
                qh = ld_u8<NonTemporal>(bp + 66 + sub8);
                s4 = ld_u32<NonTemporal>(bp + 74 + 4 * sub8);
                const uint8_t sc = ld_u8<NonTemporal>(bp + 106 + (sub8 >> 1));
                const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
                dl = d * static_cast<float>(1u + 2u * ls);
            }
        };
        load_one(row0, q0, s0, qh0, dl0);
        load_one(row1, q1, s1, qh1, dl1);

        const uint4 xarr[4] = {rx.x0, rx.x1, rx.x2, rx.x3};
        float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw0 = (l < 2) ? (q0.x >> (16 * l)) : (q0.y >> (16 * (l - 2)));
            const uint32_t qw1 = (l < 2) ? (q1.x >> (16 * l)) : (q1.y >> (16 * (l - 2)));
            const uint32_t s8_0 = (s0 >> (8 * l)) & 0xFFu;
            const uint32_t s8_1 = (s1 >> (8 * l)) & 0xFFu;
            const uint32_t g0a = grid_lds[(qw0 & 0xFFu)        | ((qh0 << (8 - 2 * l)) & 0x100u)];
            const uint32_t g0b = grid_lds[((qw0 >> 8) & 0xFFu) | ((qh0 << (7 - 2 * l)) & 0x100u)];
            const uint32_t g1a = grid_lds[(qw1 & 0xFFu)        | ((qh1 << (8 - 2 * l)) & 0x100u)];
            const uint32_t g1b = grid_lds[((qw1 >> 8) & 0xFFu) | ((qh1 << (7 - 2 * l)) & 0x100u)];
            f16x2 a0, a1, a2, a3, b0, b1, b2, b3;
            unpack_i8x4_f16x2(apply_signs_4b(g0a, s8_0),      a0, a1);
            unpack_i8x4_f16x2(apply_signs_4b(g0b, s8_0 >> 4), a2, a3);
            unpack_i8x4_f16x2(apply_signs_4b(g1a, s8_1),      b0, b1);
            unpack_i8x4_f16x2(apply_signs_4b(g1b, s8_1 >> 4), b2, b3);
            dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, xarr[l], dot0, dot1);
        }
        out0 = __builtin_fmaf(dl0, dot0, 0.0f);
        out1 = __builtin_fmaf(dl1, dot1, 0.0f);
    } else if constexpr (Type == GgmlType::IQ3_XXS) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        const int sb   = sub16 >> 3;
        const int sub8 = sub16 & 7;
        uint2 q0, q1;
        uint32_t aux0, aux1;
        float d0, d1;
        auto load_one = [&](int row, uint2& q, uint32_t& aux, float& d) {
            if constexpr (IsSoA) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ3_XXS));
                    q   = ld_a4_u2<NonTemporal>(rp + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
                    aux = ld_a4_u32<NonTemporal>(rp + 128u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
                    d   = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(rp + 192u + static_cast<size_t>(sb) * 2u));
                } else {
                    const size_t total_sb = static_cast<size_t>(rows_total) * 2u;
                    const size_t sb_abs   = static_cast<size_t>(row) * 2u + static_cast<size_t>(sb);
                    q   = ld_u2<NonTemporal>(w_exp + sb_abs * 64u + static_cast<size_t>(sub8) * 8u);
                    aux = ld_u32<NonTemporal>(w_exp + total_sb * 64u + sb_abs * 32u + static_cast<size_t>(sub8) * 4u);
                    d   = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(w_exp + total_sb * 96u + sb_abs * 2u));
                }
            } else {
                const uint8_t* bp = w_exp + static_cast<size_t>(row) * (2u * sizeof(BlockIQ3_XXS)) + static_cast<size_t>(sb) * sizeof(BlockIQ3_XXS);
                d   = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(bp));
                q   = ld_u2<NonTemporal>(bp + 2 + 8 * sub8);
                aux = ld_u32<NonTemporal>(bp + 66 + 4 * sub8);
            }
        };
        load_one(row0, q0, aux0, d0);
        load_one(row1, q1, aux1, d1);

        const float db0 = d0 * (0.5f + static_cast<float>(aux0 >> 28)) * 0.5f;
        const float db1 = d1 * (0.5f + static_cast<float>(aux1 >> 28)) * 0.5f;
        const uint4 xarr[4] = {rx.x0, rx.x1, rx.x2, rx.x3};
        float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw0 = (l < 2) ? (q0.x >> (16 * l)) : (q0.y >> (16 * (l - 2)));
            const uint32_t qw1 = (l < 2) ? (q1.x >> (16 * l)) : (q1.y >> (16 * (l - 2)));
            const uint32_t s8_0 = unpack_signs_7bit(aux0 >> (7 * l));
            const uint32_t s8_1 = unpack_signs_7bit(aux1 >> (7 * l));
            const uint32_t g0a = grid_lds[qw0 & 0xFFu];
            const uint32_t g0b = grid_lds[(qw0 >> 8) & 0xFFu];
            const uint32_t g1a = grid_lds[qw1 & 0xFFu];
            const uint32_t g1b = grid_lds[(qw1 >> 8) & 0xFFu];
            f16x2 a0, a1, a2, a3, b0, b1, b2, b3;
            unpack_i8x4_f16x2(apply_signs_4b(g0a, s8_0),      a0, a1);
            unpack_i8x4_f16x2(apply_signs_4b(g0b, s8_0 >> 4), a2, a3);
            unpack_i8x4_f16x2(apply_signs_4b(g1a, s8_1),      b0, b1);
            unpack_i8x4_f16x2(apply_signs_4b(g1b, s8_1 >> 4), b2, b3);
            dot8_dual_f16x2(a0, a1, a2, a3, b0, b1, b2, b3, xarr[l], dot0, dot1);
        }
        out0 = __builtin_fmaf(db0, dot0, 0.0f);
        out1 = __builtin_fmaf(db1, dot1, 0.0f);
    } else {
        out0 = dot_d512_f16_reg<Type, IsSoA, RowLocal, NonTemporal>(w_exp, row0, rows_total, sub16, lut_lds, rx);
        out1 = dot_d512_f16_reg<Type, IsSoA, RowLocal, NonTemporal>(w_exp, row1, rows_total, sub16, lut_lds, rx);
    }
}

// Unified full-row K-loop helper for 32-lane (gate+up) or 16-lane (down) subwarps.
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal,
          int SubwarpSize, int TileT, bool CheckBound, typename XView>
__device__ __forceinline__ void dot_row_f16_tile(const uint8_t* __restrict__ w_exp,
                                                 int row, int rows_total, int cols,
                                                 int sub_lane,
                                                 const void* __restrict__ lut_lds,
                                                 const XView& xview,
                                                 int t_cur,
                                                 float (&acc)[TileT]) {
    if constexpr (kTypeIsBlk32<Type>) {
        const int num_blk32 = cols >> 5;
        const int sub2      = sub_lane & 1;
        const int bi_off    = sub_lane >> 1;
        constexpr int kStep = SubwarpSize >> 1;
        for (int bi = bi_off; bi < num_blk32; bi += kStep) {
            dot_blk32_f16_tile<Type, IsSoA, RowLocal, NonTemporal, TileT, CheckBound>(
                w_exp, row, rows_total, num_blk32, bi, sub2, xview, t_cur, acc);
        }
    } else {
        const int num_sb    = cols >> 8;
        const int sub8      = sub_lane & 7;
        const int sb_off    = sub_lane >> 3;
        constexpr int kStep = SubwarpSize >> 3;
        for (int sb = sb_off; sb < num_sb; sb += kStep) {
            dot_sb256_f16_tile<Type, IsSoA, RowLocal, NonTemporal, TileT, CheckBound>(
                w_exp, row, rows_total, num_sb, sb, sub8, lut_lds, xview, t_cur, acc);
        }
    }
}

// ============================================================================
// 1. Decode MoE Gate + Up + SiLU (f16_fdot2)
// Grid: ((d_ff + 7) / 8, top_k, batch), Block: 256 (8 waves x 32 lanes, 1 row/wave).
// Keeps <=64 VGPR (full 16 waves/SIMD occupancy), halves CTA & LUT-LDS load overhead
// (1-pass cooperative uint4 LUT preload), and boosts L0 x_f16 reuse across 8 waves/CTA.
// ============================================================================
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal>
__global__ __launch_bounds__(256)
void k_moe_gate_up_silu_f16(const uint8_t* __restrict__ w_gate,
                            const uint8_t* __restrict__ w_up,
                            const __half* __restrict__ x_f16,
                            const int32_t* __restrict__ expert_ids,
                            const void* __restrict__ lut_global,
                            float* __restrict__ out_f32,
                            __half* __restrict__ out_f16_opt,
                            int experts, int d_ff, int d_model, int top_k) {
    constexpr int kLutCount = MoeLutSpec<Type>::Count;
    using LutElem = typename MoeLutSpec<Type>::Elem;

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int row    = static_cast<int>(blockIdx.x) * 8 + wave;
    const int k_slot = static_cast<int>(blockIdx.y);
    const int b      = static_cast<int>(blockIdx.z);
    const int slot   = b * top_k + k_slot;

    const int e = expert_ids[slot];
    if (e < 0 || e >= experts) {
        if (lane == 0 && row < d_ff) {
            const size_t out_idx = static_cast<size_t>(slot) * static_cast<size_t>(d_ff) + static_cast<size_t>(row);
            if (out_f32 != nullptr) out_f32[out_idx] = 0.0f;
            if (out_f16_opt != nullptr) out_f16_opt[out_idx] = __float2half_rn(0.0f);
        }
        return;
    }

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    if (row >= d_ff) return;

    const size_t exp_stride = ggml_expert_bytes(Type, d_ff, d_model);
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(e) * exp_stride;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(e) * exp_stride;
    const SingleRowXView xview{x_f16 + static_cast<size_t>(b) * static_cast<size_t>(d_model)};

    float acc_g[1] = {0.0f};
    float acc_u[1] = {0.0f};
    dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 1, false>(
        wg_exp, row, d_ff, d_model, lane, lut_lds, xview, 1, acc_g);
    dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 1, false>(
        wu_exp, row, d_ff, d_model, lane, lut_lds, xview, 1, acc_u);

    const float g = wave32_reduce_sum(acc_g[0]);
    const float u = wave32_reduce_sum(acc_u[0]);
    if (lane == 0) {
        const float val = silu_exact_f32(g) * u;
        const size_t out_idx = static_cast<size_t>(slot) * static_cast<size_t>(d_ff) + static_cast<size_t>(row);
        if (out_f32 != nullptr) out_f32[out_idx] = val;
        if (out_f16_opt != nullptr) out_f16_opt[out_idx] = __float2half_rn(val);
    }
}

// ============================================================================
// 2. Decode MoE Down Weighted Sum (f16_fdot2)
// ============================================================================

// Fast path: top_k == 8, 128T/CTA (8 expert slots x 16 lanes/expert), RowsPerCta = 4.
// Exact balanced pair-reduction order matching moe_gather_weighted_sum_vec4_kernel!
// Target 10 CTAs/WGP (10 waves/SIMD = <=96 VGPR -> 480 resident CTAs at B=1 + full 4-row DRAM MLP!).
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal, bool FastD512>
__global__ __launch_bounds__(128, (FastD512 && (Type == GgmlType::Q4_K || Type == GgmlType::IQ4_XS || Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S)) ? 10 : 1)
void k_moe_down_wsum_par8_f16(const uint8_t* __restrict__ w_down,
                              const __half* __restrict__ hidden_f16,
                              const int32_t* __restrict__ expert_ids,
                              const float* __restrict__ expert_weights,
                              const void* __restrict__ lut_global,
                              float* __restrict__ out,
                              int experts, int d_model, int d_ff,
                              int add_residual,
                              const float* __restrict__ cold_outputs) {
    constexpr int kRowsPerCta = 4;
    constexpr int kLutCount = MoeLutSpec<Type>::Count;
    using LutElem = typename MoeLutSpec<Type>::Elem;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ float s_part[kRowsPerCta][4];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid      = static_cast<int>(threadIdx.x);
    const int k_slot   = tid >> 4; // 0..7
    const int sub16    = tid & 15; // 0..15
    const int b        = static_cast<int>(blockIdx.y);
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int slot     = b * 8 + k_slot;

    const size_t exp_stride = ggml_expert_bytes(Type, d_model, d_ff);
    const int e = expert_ids[slot];
    const float wt_raw = expert_weights[slot];
    const float wt = (e >= 0 && e < experts) ? wt_raw : 0.0f;
    const float* cold = (e < 0 && cold_outputs != nullptr)
        ? (cold_outputs + static_cast<size_t>(slot) * static_cast<size_t>(d_model))
        : nullptr;

    float acc[kRowsPerCta];
#pragma unroll
    for (int r = 0; r < kRowsPerCta; ++r) acc[r] = 0.0f;

    if (e >= 0 && e < experts) {
        const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;
        const __half* x_row  = hidden_f16 + static_cast<size_t>(slot) * static_cast<size_t>(d_ff);
        if constexpr (FastD512) {
            const RegX512 rx = preload_x512_reg<Type>(x_row, sub16);
            if (base_row + 3 < d_model) {
                dot_d512_f16_reg_pair<Type, IsSoA, RowLocal, NonTemporal>(
                    w_exp, base_row + 0, base_row + 1, d_model, sub16, lut_lds, rx, acc[0], acc[1]);
                dot_d512_f16_reg_pair<Type, IsSoA, RowLocal, NonTemporal>(
                    w_exp, base_row + 2, base_row + 3, d_model, sub16, lut_lds, rx, acc[2], acc[3]);
            } else {
#pragma nounroll
                for (int r = 0; r < kRowsPerCta; ++r) {
                    const int row = base_row + r;
                    if (row < d_model) {
                        acc[r] = dot_d512_f16_reg<Type, IsSoA, RowLocal, NonTemporal>(
                            w_exp, row, d_model, sub16, lut_lds, rx);
                    }
                }
            }
        } else {
            const SingleRowXView xview{x_row};
#pragma unroll
            for (int r = 0; r < kRowsPerCta; ++r) {
                const int row = base_row + r;
                if (row < d_model) {
                    float a1[1] = {0.0f};
                    dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 16, 1, false>(
                        w_exp, row, d_model, d_ff, sub16, lut_lds, xview, 1, a1);
                    acc[r] = a1[0];
                }
            }
        }
    }

    const int wave = tid >> 5;
    const int lane = tid & 31;
    {
#pragma clang fp contract(off)
#pragma unroll
        for (int r = 0; r < kRowsPerCta; ++r) {
            float v = subwarp_reduce_sum_f32<16>(acc[r]) * wt;
            if (cold != nullptr && sub16 == 0 && base_row + r < d_model) {
                v = cold[base_row + r] * wt_raw;
            }
            // Pair-reduce experts (0+1), (2+3), (4+5), (6+7) inside each wave32 before LDS!
            v = v + __shfl_xor(v, 16, 32);
            if (lane == 0) s_part[r][wave] = v;
        }
    }
    __syncthreads();

    if (tid < kRowsPerCta) {
        const int row = base_row + tid;
        if (row < d_model) {
            float sum;
            {
#pragma clang fp contract(off)
                sum = (s_part[tid][0] + s_part[tid][1]) + (s_part[tid][2] + s_part[tid][3]);
            }
            float* dst = out + static_cast<size_t>(b) * static_cast<size_t>(d_model) + row;
            *dst = add_residual ? (*dst + sum) : sum;
        }
    }
}

// 1-launch fused 64-CTA x 512T MoE-8 down (d_model == 2048) + HcF16Epilogue (+ optional cold_outputs & out).
// 4 groups x 128T/group = 512T/CTA; each group computes 8 consecutive rows (4 x 2-row paired chunks -> <=85 VGPR).
// After 1 __syncthreads(), waves 0..3 run coalesced hc_combine_yf16_epilogue_wave!
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal, bool FastD512>
__global__ __launch_bounds__(512)
void k_moe_down_wsum_par8_f16_row32_hc_epi(const uint8_t* __restrict__ w_down,
                                           const __half* __restrict__ hidden_f16,
                                           const int32_t* __restrict__ expert_ids,
                                           const float* __restrict__ expert_weights,
                                           const void* __restrict__ lut_global,
                                           float* __restrict__ out_opt,
                                           const float* __restrict__ cold_outputs,
                                           int experts, int d_model, int d_ff,
                                           float* __restrict__ hc_res,
                                           const float* __restrict__ hc_inject,
                                           const float* __restrict__ hc_bo2,
                                           const float* __restrict__ hc_w_norm,
                                           float* __restrict__ hc_partial_sq,
                                           __half* __restrict__ hc_yf16) {
    constexpr int kLutCount = MoeLutSpec<Type>::Count;
    using LutElem = typename MoeLutSpec<Type>::Elem;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ float s_part[32][4];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;  // 0..15
    const int lane   = tid & 31;  // 0..31
    const int grp    = tid >> 7;  // 0..3 (each group owns 8 rows)
    const int gtid   = tid & 127; // 0..127
    const int k_slot = gtid >> 4; // 0..7
    const int sub16  = gtid & 15; // 0..15
    const int gwave  = gtid >> 5; // 0..3

    const int cta          = static_cast<int>(blockIdx.x); // 0..63
    const int b            = static_cast<int>(blockIdx.y);
    const int base_row_cta = cta * 32;
    const int base_row_grp = base_row_cta + grp * 8;
    const int slot         = b * 8 + k_slot;

    const size_t exp_stride = ggml_expert_bytes(Type, d_model, d_ff);
    const int e = expert_ids[slot];
    const float wt_raw = expert_weights[slot];
    const float wt = (e >= 0 && e < experts) ? wt_raw : 0.0f;
    const uint8_t* w_exp = (e >= 0 && e < experts) ? (w_down + static_cast<size_t>(e) * exp_stride) : nullptr;
    const float* cold = (e < 0 && cold_outputs != nullptr)
        ? (cold_outputs + static_cast<size_t>(slot) * static_cast<size_t>(d_model))
        : nullptr;
    const __half* x_row = hidden_f16 + static_cast<size_t>(slot) * static_cast<size_t>(d_ff);

    RegX512 rx{};
    if constexpr (FastD512) {
        if (w_exp != nullptr) {
            rx = preload_x512_reg<Type>(x_row, sub16);
        }
    }
    const SingleRowXView xview{x_row};

#pragma nounroll
    for (int p = 0; p < 4; ++p) {
        float acc0 = 0.0f, acc1 = 0.0f;
        const int r0 = base_row_grp + p * 2;
        if (w_exp != nullptr) {
            if constexpr (FastD512) {
                dot_d512_f16_reg_pair<Type, IsSoA, RowLocal, NonTemporal>(
                    w_exp, r0, r0 + 1, d_model, sub16, lut_lds, rx, acc0, acc1);
            } else {
                float a0[1] = {0.0f}, a1[1] = {0.0f};
                dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 16, 1, false>(
                    w_exp, r0 + 0, d_model, d_ff, sub16, lut_lds, xview, 1, a0);
                dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 16, 1, false>(
                    w_exp, r0 + 1, d_model, d_ff, sub16, lut_lds, xview, 1, a1);
                acc0 = a0[0];
                acc1 = a1[0];
            }
        }
        {
#pragma clang fp contract(off)
            float v0 = subwarp_reduce_sum_f32<16>(acc0) * wt;
            if (cold != nullptr && sub16 == 0) v0 = cold[r0] * wt_raw;
            v0 = v0 + __shfl_xor(v0, 16, 32);
            if (lane == 0) s_part[grp * 8 + p * 2 + 0][gwave] = v0;

            float v1 = subwarp_reduce_sum_f32<16>(acc1) * wt;
            if (cold != nullptr && sub16 == 0) v1 = cold[r0 + 1] * wt_raw;
            v1 = v1 + __shfl_xor(v1, 16, 32);
            if (lane == 0) s_part[grp * 8 + p * 2 + 1][gwave] = v1;
        }
    }

    __syncthreads();

    if (wave < 4) {
        float val;
        {
#pragma clang fp contract(off)
            val = (s_part[lane][0] + s_part[lane][1]) + (s_part[lane][2] + s_part[lane][3]);
        }
        const int row = base_row_cta + lane;
        if (wave == 0 && out_opt != nullptr) {
            out_opt[static_cast<size_t>(b) * static_cast<size_t>(d_model) + row] = val;
        }
        g4::quant::detail::hc_combine_yf16_epilogue_wave(val, row, d_model, b, cta, wave, lane,
                                              hc_res, hc_inject, hc_bo2, hc_w_norm,
                                              hc_partial_sq, hc_yf16);
    }
}

// General deterministic top_k (1..16 or arbitrary top_k > 0) MoE down kernel:
// 128T/CTA = 8 subwarps x 16 lanes (8 rows/CTA). Deterministic k = 0..top_k-1 order, zero atomics.
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal>
__global__ __launch_bounds__(128)
void k_moe_down_wsum_gen_f16(const uint8_t* __restrict__ w_down,
                             const __half* __restrict__ hidden_f16,
                             const int32_t* __restrict__ expert_ids,
                             const float* __restrict__ expert_weights,
                             const void* __restrict__ lut_global,
                             float* __restrict__ out,
                             int experts, int d_model, int d_ff, int top_k,
                             int add_residual,
                             const float* __restrict__ cold_outputs) {
    constexpr int kLutCount = MoeLutSpec<Type>::Count;
    using LutElem = typename MoeLutSpec<Type>::Elem;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid   = static_cast<int>(threadIdx.x);
    const int sub_i = tid >> 4; // 0..7
    const int sub16 = tid & 15; // 0..15
    const int row   = static_cast<int>(blockIdx.x) * 8 + sub_i;
    const int b     = static_cast<int>(blockIdx.y);
    if (row >= d_model) return;

    const size_t exp_stride = ggml_expert_bytes(Type, d_model, d_ff);
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        const int slot = b * top_k + k;
        const int e = expert_ids[slot];
        const float wt = expert_weights[slot];
        if (e < 0) {
            if (cold_outputs != nullptr && sub16 == 0) {
#pragma clang fp contract(off)
                total = total + (wt * cold_outputs[static_cast<size_t>(slot) * static_cast<size_t>(d_model) + row]);
            }
            continue;
        }
        if (e >= experts) continue;

        const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;
        const SingleRowXView xview{hidden_f16 + static_cast<size_t>(slot) * static_cast<size_t>(d_ff)};
        float a1[1] = {0.0f};
        dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 16, 1, false>(
            w_exp, row, d_model, d_ff, sub16, lut_lds, xview, 1, a1);
        const float dot = subwarp_reduce_sum_f32<16>(a1[0]);
        if (sub16 == 0) {
#pragma clang fp contract(off)
            total = total + (wt * dot);
        }
    }

    if (sub16 == 0) {
        float* dst = out + static_cast<size_t>(b) * static_cast<size_t>(d_model) + row;
        *dst = add_residual ? (*dst + total) : total;
    }
}

// Generic lock-free fallback kernel for HcF16Epilogue on non-specialized shapes/add_residual.
// Fixed 64-CTA grid-stride loop + uniform wave reduction prevents hc_partial_sq OOB,
// stale slots (rows < 2048), and divergent __shfl_xor (rows % 32 != 0).
__global__ __launch_bounds__(128)
void k_hc_f16_combine_fallback(const float* __restrict__ block_out,
                               float* __restrict__ hc_res,
                               const float* __restrict__ hc_inject,
                               const float* __restrict__ hc_bo2,
                               const float* __restrict__ hc_w_norm,
                               float* __restrict__ hc_partial_sq,
                               __half* __restrict__ hc_yf16,
                               int rows) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int c    = tid >> 5;
    const int lane = tid & 31;
    const int cta  = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int row_stride = static_cast<int>(gridDim.x) * 32;
    const size_t stride = static_cast<size_t>(rows);
    const float inj = hc_inject[static_cast<size_t>(b) * 4u + static_cast<size_t>(c)];
    const float w_inj = 2.0f / (1.0f + expf(-inj));
    float* res_c = hc_res + (static_cast<size_t>(b) * 4u + static_cast<size_t>(c)) * stride;

    float sq = 0.0f;
    for (int row = cta * 32 + lane; row < rows; row += row_stride) {
        const size_t idx_d = static_cast<size_t>(row);
        float val = block_out[static_cast<size_t>(b) * stride + idx_d];
        if (hc_bo2 != nullptr) {
            val += hc_bo2[static_cast<size_t>(b) * stride + idx_d];
        }
        const float r = __builtin_fmaf(val, w_inj, res_c[idx_d]);
        res_c[idx_d] = r;
        if (hc_partial_sq != nullptr) {
            sq = __builtin_fmaf(r, r, sq);
        }
        if (hc_yf16 != nullptr) {
            const float y = r * hc_w_norm[static_cast<size_t>(c) * stride + idx_d];
            hc_yf16[(static_cast<size_t>(b) * 4u + static_cast<size_t>(c)) * stride + idx_d] = __float2half_rn(y);
        }
    }
    if (hc_partial_sq != nullptr && cta < kHcPartialRmsSqSlots) {
        sq += __shfl_xor(sq, 16, 32);
        sq += __shfl_xor(sq, 8, 32);
        sq += __shfl_xor(sq, 4, 32);
        sq += __shfl_xor(sq, 2, 32);
        sq += __shfl_xor(sq, 1, 32);
        if (lane == 0) {
            hc_partial_sq[(static_cast<size_t>(b) * static_cast<size_t>(kHcPartialRmsSqSlots) +
                           static_cast<size_t>(cta)) * 4u + static_cast<size_t>(c)] = sq;
        }
    }
}

// ============================================================================
// 3. GPU-Bucketed Unique-Expert Verify Gate + Up + SiLU (f16_fdot2, B = 2..32)
// Grid: ((d_ff + 7) / 8, max_active), Block: 256 (8 waves x 32 lanes, 1 row/wave).
// Hoists weight load + q->f16x2 magic-bias unpack ONCE across all tokens in tile,
// halves CTA & LUT-LDS load overhead for IQ3_XXS / IQ3_S.
// 0.0e+00 bit-exact with k_moe_gate_up_silu_f16!
// ============================================================================
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal, int MaxTile>
__global__ __launch_bounds__(256)
void k_moe_verify_gate_up_silu_f16(const uint8_t* __restrict__ w_gate,
                                   const uint8_t* __restrict__ w_up,
                                   const __half* __restrict__ x_f16,
                                   const int32_t* __restrict__ expert_offsets,
                                   const int32_t* __restrict__ bucket_token_ids,
                                   const int32_t* __restrict__ active_experts,
                                   const int32_t* __restrict__ d_num_active,
                                   const void* __restrict__ lut_global,
                                   float* __restrict__ bucket_inter_f32,
                                   __half* __restrict__ bucket_inter_f16_opt,
                                   int experts, int d_ff, int d_model) {
    constexpr int kLutCount = MoeLutSpec<Type>::Count;
    using LutElem = typename MoeLutSpec<Type>::Elem;

    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= d_num_active[0]) return;
    const int e = active_experts[act_idx];
    if (e < 0 || e >= experts) return;
    const int s_begin = expert_offsets[e];
    const int s_end   = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= d_ff) return;

    const size_t exp_stride = ggml_expert_bytes(Type, d_ff, d_model);
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(e) * exp_stride;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(e) * exp_stride;

    auto emit_slot = [&](int s, float g_acc, float u_acc) {
        const float g = wave32_reduce_sum(g_acc);
        const float u = wave32_reduce_sum(u_acc);
        if (lane == 0) {
            const float val = silu_exact_f32(g) * u;
            const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(d_ff) + static_cast<size_t>(row);
            if (bucket_inter_f32 != nullptr) bucket_inter_f32[idx] = val;
            if (bucket_inter_f16_opt != nullptr) bucket_inter_f16_opt[idx] = __float2half_rn(val);
        }
    };

    for (int s_base = s_begin; s_base < s_end; s_base += MaxTile) {
        const int t_cur = min(MaxTile, s_end - s_base);
        if (t_cur == 1) {
            const int32_t tok0 = bucket_token_ids[s_base];
            const SingleRowXView xview{x_f16 + static_cast<size_t>(tok0) * static_cast<size_t>(d_model)};
            float acc_g[1] = {0.0f};
            float acc_u[1] = {0.0f};
            dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 1, false>(
                wg_exp, row, d_ff, d_model, lane, lut_lds, xview, 1, acc_g);
            dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 1, false>(
                wu_exp, row, d_ff, d_model, lane, lut_lds, xview, 1, acc_u);
            emit_slot(s_base, acc_g[0], acc_u[0]);
        } else if (t_cur == 2) {
            const int32_t tids[2] = {bucket_token_ids[s_base], bucket_token_ids[s_base + 1]};
            const IndexedXView xview{x_f16, d_model, tids};
            float acc_g[2] = {0.0f, 0.0f};
            float acc_u[2] = {0.0f, 0.0f};
            dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 2, false>(
                wg_exp, row, d_ff, d_model, lane, lut_lds, xview, 2, acc_g);
            dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 2, false>(
                wu_exp, row, d_ff, d_model, lane, lut_lds, xview, 2, acc_u);
#pragma unroll
            for (int t = 0; t < 2; ++t) emit_slot(s_base + t, acc_g[t], acc_u[t]);
        } else if (MaxTile == 4 || t_cur <= 4) {
            int32_t tids[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) tids[t] = (t < t_cur) ? bucket_token_ids[s_base + t] : 0;
            const IndexedXView xview{x_f16, d_model, tids};
            float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 4, true>(
                wg_exp, row, d_ff, d_model, lane, lut_lds, xview, t_cur, acc_g);
            dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 4, true>(
                wu_exp, row, d_ff, d_model, lane, lut_lds, xview, t_cur, acc_u);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t >= t_cur) break;
                emit_slot(s_base + t, acc_g[t], acc_u[t]);
            }
        } else {
            if constexpr (MaxTile > 4) {
                int32_t tids[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) tids[t] = (t < t_cur) ? bucket_token_ids[s_base + t] : 0;
                const IndexedXView xview{x_f16, d_model, tids};
                float acc_g[8], acc_u[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }
                dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 8, true>(
                    wg_exp, row, d_ff, d_model, lane, lut_lds, xview, t_cur, acc_g);
                dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 32, 8, true>(
                    wu_exp, row, d_ff, d_model, lane, lut_lds, xview, t_cur, acc_u);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t >= t_cur) break;
                    emit_slot(s_base + t, acc_g[t], acc_u[t]);
                }
            }
        }
    }
}

// ============================================================================
// 4. GPU-Bucketed Unique-Expert Verify Down (f16_fdot2, B = 2..32, low-VGPR!)
// Grid: ((d_model + 63) / 64, max_active), Block: 256 (16 subwarps x 16 lanes,
// 4 rows/subwarp = 64 rows/CTA -> 32 CTAs/expert).
// Exact 16-lane K-reduction matching k_moe_down_wsum_par8_f16 (0.0e+00 bit-exact!).
// Zero atomics -> pairs with deterministic moe_gather_weighted_sum.
// ============================================================================
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal, int MaxTile, bool FastD512>
__global__ __launch_bounds__(256)
void k_moe_verify_down_f16(const uint8_t* __restrict__ w_down,
                           const __half* __restrict__ bucket_inter_f16,
                           const int32_t* __restrict__ expert_offsets,
                           const int32_t* __restrict__ active_experts,
                           const int32_t* __restrict__ d_num_active,
                           const void* __restrict__ lut_global,
                           float* __restrict__ bucket_down_out,
                           int experts, int d_model, int d_ff) {
    constexpr int kRowsPerSub = 4;
    constexpr int kLutCount = MoeLutSpec<Type>::Count;
    using LutElem = typename MoeLutSpec<Type>::Elem;

    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= d_num_active[0]) return;
    const int e = active_experts[act_idx];
    if (e < 0 || e >= experts) return;
    const int s_begin = expert_offsets[e];
    const int s_end   = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid       = static_cast<int>(threadIdx.x);
    const int row_local = tid >> 4; // 0..15 (16 subwarps/CTA)
    const int sub16     = tid & 15; // 0..15 (16 lanes/row, matching B=1!)
    const int base_row  = static_cast<int>(blockIdx.x) * (16 * kRowsPerSub) + row_local;

    const size_t exp_stride = ggml_expert_bytes(Type, d_model, d_ff);
    const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;

    for (int s_base = s_begin; s_base < s_end; s_base += MaxTile) {
        const int t_cur = min(MaxTile, s_end - s_base);
        if (t_cur == 1) {
            const __half* x_row = bucket_inter_f16 + static_cast<size_t>(s_base) * static_cast<size_t>(d_ff);
            if constexpr (FastD512) {
                const RegX512 rx = preload_x512_reg<Type>(x_row, sub16);
#pragma nounroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r * 16;
                    if (row >= d_model) break;
                    const float a = dot_d512_f16_reg<Type, IsSoA, RowLocal, NonTemporal>(
                        w_exp, row, d_model, sub16, lut_lds, rx);
                    const float v = subwarp_reduce_sum_f32<16>(a);
                    if (sub16 == 0) {
                        bucket_down_out[static_cast<size_t>(s_base) * static_cast<size_t>(d_model) + row] = v;
                    }
                }
            } else {
                const SingleRowXView xview{x_row};
#pragma nounroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r * 16;
                    if (row >= d_model) break;
                    float acc[1] = {0.0f};
                    dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 16, 1, false>(
                        w_exp, row, d_model, d_ff, sub16, lut_lds, xview, 1, acc);
                    const float v = subwarp_reduce_sum_f32<16>(acc[0]);
                    if (sub16 == 0) {
                        bucket_down_out[static_cast<size_t>(s_base) * static_cast<size_t>(d_model) + row] = v;
                    }
                }
            }
        } else if (t_cur == 2) {
            const ContiguousXView xview{bucket_inter_f16, d_ff, s_base};
#pragma nounroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r * 16;
                if (row >= d_model) break;
                float acc[2] = {0.0f, 0.0f};
                dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 16, 2, false>(
                    w_exp, row, d_model, d_ff, sub16, lut_lds, xview, 2, acc);
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float v = subwarp_reduce_sum_f32<16>(acc[t]);
                    if (sub16 == 0) {
                        bucket_down_out[static_cast<size_t>(s_base + t) * static_cast<size_t>(d_model) + row] = v;
                    }
                }
            }
        } else if (MaxTile == 4 || t_cur <= 4) {
            const ContiguousXView xview{bucket_inter_f16, d_ff, s_base};
#pragma nounroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r * 16;
                if (row >= d_model) break;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 16, 4, true>(
                    w_exp, row, d_model, d_ff, sub16, lut_lds, xview, t_cur, acc);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t >= t_cur) break;
                    const float v = subwarp_reduce_sum_f32<16>(acc[t]);
                    if (sub16 == 0) {
                        bucket_down_out[static_cast<size_t>(s_base + t) * static_cast<size_t>(d_model) + row] = v;
                    }
                }
            }
        } else {
            if constexpr (MaxTile > 4) {
                const ContiguousXView xview{bucket_inter_f16, d_ff, s_base};
#pragma nounroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r * 16;
                    if (row >= d_model) break;
                    float acc[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
                    dot_row_f16_tile<Type, IsSoA, RowLocal, NonTemporal, 16, 8, true>(
                        w_exp, row, d_model, d_ff, sub16, lut_lds, xview, t_cur, acc);
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t >= t_cur) break;
                        const float v = subwarp_reduce_sum_f32<16>(acc[t]);
                        if (sub16 == 0) {
                            bucket_down_out[static_cast<size_t>(s_base + t) * static_cast<size_t>(d_model) + row] = v;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Template Dispatch Helpers
// ============================================================================

template <typename Fn>
void dispatch_moe_dtype_layout(GgmlType dtype, bool is_soa, int cols, bool non_temporal,
                               const char* ctx, Fn&& fn) {
    auto dispatch_nt = [&]<GgmlType T, bool Soa, bool RL>() {
        if (non_temporal) fn.template operator()<T, Soa, RL, true>();
        else              fn.template operator()<T, Soa, RL, false>();
    };
    auto dispatch_soa = [&]<GgmlType T>() {
        if constexpr (kTypeSupportsSoa<T>) {
            if (is_soa) {
                if (is_row_local_soa(T, cols)) dispatch_nt.template operator()<T, true, true>();
                else                           dispatch_nt.template operator()<T, true, false>();
            } else {
                dispatch_nt.template operator()<T, false, false>();
            }
        } else {
            if (is_soa) {
                throw std::invalid_argument(std::string(ctx) + ": SoA layout not supported for " + ggml_type_name(T));
            }
            dispatch_nt.template operator()<T, false, false>();
        }
    };

    switch (dtype) {
        case GgmlType::IQ3_XXS: dispatch_soa.template operator()<GgmlType::IQ3_XXS>(); break;
        case GgmlType::IQ3_S:   dispatch_soa.template operator()<GgmlType::IQ3_S>();   break;
        case GgmlType::IQ4_XS:  dispatch_soa.template operator()<GgmlType::IQ4_XS>();  break;
        case GgmlType::IQ4_NL:  dispatch_soa.template operator()<GgmlType::IQ4_NL>();  break;
        case GgmlType::Q4_K:    dispatch_soa.template operator()<GgmlType::Q4_K>();    break;
        case GgmlType::Q5_K:    dispatch_soa.template operator()<GgmlType::Q5_K>();    break;
        case GgmlType::Q6_K:    dispatch_soa.template operator()<GgmlType::Q6_K>();    break;
        case GgmlType::Q8_0:    dispatch_soa.template operator()<GgmlType::Q8_0>();    break;
        default:
            throw std::invalid_argument(std::string(ctx) + ": unsupported dtype " + ggml_type_name(dtype));
    }
}

void validate_moe_cols(GgmlType dtype, int cols, const char* ctx) {
    const int req = (dtype == GgmlType::Q8_0 || dtype == GgmlType::IQ4_NL) ? 32 : 256;
    if (cols <= 0 || (cols % req) != 0) {
        throw std::invalid_argument(std::string(ctx) + ": cols (" + std::to_string(cols) +
                                    ") must be a positive multiple of " + std::to_string(req) +
                                    " for " + ggml_type_name(dtype));
    }
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

void quant_moe_gate_up_silu_f16(const TensorRef& w_gate,
                                const TensorRef& w_up,
                                const __half* x_f16,
                                const int32_t* expert_ids,
                                float* out_f32,
                                int batch,
                                int top_k,
                                hipStream_t stream,
                                __half* out_f16_opt,
                                bool non_temporal) {
    validate_tensor_ref(w_gate, "quant_moe_gate_up_silu_f16(gate)");
    validate_tensor_ref(w_up, "quant_moe_gate_up_silu_f16(up)");
    if (!x_f16 || !expert_ids || (!out_f32 && !out_f16_opt)) {
        throw std::invalid_argument("quant_moe_gate_up_silu_f16: null pointer");
    }
    if (batch <= 0 || top_k <= 0) {
        throw std::invalid_argument("quant_moe_gate_up_silu_f16: invalid batch/top_k");
    }
    if (w_gate.dtype != w_up.dtype || w_gate.rows != w_up.rows ||
        w_gate.cols != w_up.cols || w_gate.experts != w_up.experts ||
        w_gate.is_soa != w_up.is_soa) {
        throw std::invalid_argument("quant_moe_gate_up_silu_f16: gate/up tensor mismatch");
    }
    validate_moe_cols(w_gate.dtype, w_gate.cols, "quant_moe_gate_up_silu_f16");

    const auto* wg = static_cast<const uint8_t*>(w_gate.ptr);
    const auto* wu = static_cast<const uint8_t*>(w_up.ptr);
    const int E       = w_gate.experts;
    const int d_ff    = w_gate.rows;
    const int d_model = w_gate.cols;
    const dim3 grid(static_cast<unsigned>((d_ff + 7) / 8),
                    static_cast<unsigned>(top_k),
                    static_cast<unsigned>(batch));

    dispatch_moe_dtype_layout(w_gate.dtype, w_gate.is_soa, d_model, non_temporal,
                              "quant_moe_gate_up_silu_f16",
                              [&]<GgmlType T, bool Soa, bool RL, bool NT>() {
        hipLaunchKernelGGL((k_moe_gate_up_silu_f16<T, Soa, RL, NT>),
                           grid, dim3(256u), 0, stream,
                           wg, wu, x_f16, expert_ids, lut_ptr_for_moe_type(T),
                           out_f32, out_f16_opt, E, d_ff, d_model, top_k);
    });
    hip_check(hipGetLastError(), "quant_moe_gate_up_silu_f16");
}

void quant_moe_down_weighted_sum_f16(const TensorRef& w_down,
                                     const __half* hidden_f16,
                                     const int32_t* expert_ids,
                                     const float* expert_weights,
                                     float* out,
                                     int batch,
                                     int top_k,
                                     hipStream_t stream,
                                     bool add_residual,
                                     bool non_temporal,
                                     const HcF16Epilogue* hc_epilogue,
                                     const float* cold_outputs) {
    validate_tensor_ref(w_down, "quant_moe_down_weighted_sum_f16");
    if (!hidden_f16 || !expert_ids || !expert_weights) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_f16: null pointer");
    }
    if (hc_epilogue == nullptr && !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_f16: null out pointer");
    }
    if (hc_epilogue != nullptr) {
        if (!hc_epilogue->res_hc || !hc_epilogue->inject) {
            throw std::invalid_argument("quant_moe_down_weighted_sum_f16: null hc_epilogue res_hc/inject");
        }
        if (hc_epilogue->y_f16_out != nullptr && !hc_epilogue->w_norm) {
            throw std::invalid_argument("quant_moe_down_weighted_sum_f16: hc_epilogue y_f16_out requires w_norm");
        }
        if (hc_epilogue->partial_rms_sq_out != nullptr && w_down.rows != 2048) {
            throw std::invalid_argument("quant_moe_down_weighted_sum_f16: hc_epilogue partial_rms_sq_out requires d_model == 2048");
        }
    }
    if (batch <= 0 || top_k <= 0) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_f16: invalid batch/top_k");
    }
    validate_moe_cols(w_down.dtype, w_down.cols, "quant_moe_down_weighted_sum_f16");

    const auto* wd    = static_cast<const uint8_t*>(w_down.ptr);
    const int E       = w_down.experts;
    const int d_model = w_down.rows;
    const int d_ff    = w_down.cols;
    const int add_res = add_residual ? 1 : 0;

    // 1-launch fused HC epilogue fast path (top_k == 8, d_model == 2048, !add_residual).
    if (hc_epilogue != nullptr && !add_residual && top_k == 8 && d_model == 2048) {
        const dim3 grid(64u, static_cast<unsigned>(batch));
        const bool fast512 = (d_ff == 512);
        dispatch_moe_dtype_layout(w_down.dtype, w_down.is_soa, d_ff, non_temporal,
                                  "quant_moe_down_weighted_sum_f16(hc_epilogue)",
                                  [&]<GgmlType T, bool Soa, bool RL, bool NT>() {
            if (fast512) {
                hipLaunchKernelGGL((k_moe_down_wsum_par8_f16_row32_hc_epi<T, Soa, RL, NT, true>),
                                   grid, dim3(512u), 0, stream,
                                   wd, hidden_f16, expert_ids, expert_weights, lut_ptr_for_moe_type(T),
                                   out, cold_outputs, E, d_model, d_ff,
                                   hc_epilogue->res_hc, hc_epilogue->inject,
                                   hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                                   hc_epilogue->partial_rms_sq_out, hc_epilogue->y_f16_out);
            } else {
                hipLaunchKernelGGL((k_moe_down_wsum_par8_f16_row32_hc_epi<T, Soa, RL, NT, false>),
                                   grid, dim3(512u), 0, stream,
                                   wd, hidden_f16, expert_ids, expert_weights, lut_ptr_for_moe_type(T),
                                   out, cold_outputs, E, d_model, d_ff,
                                   hc_epilogue->res_hc, hc_epilogue->inject,
                                   hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                                   hc_epilogue->partial_rms_sq_out, hc_epilogue->y_f16_out);
            }
        });
        hip_check(hipGetLastError(), "quant_moe_down_weighted_sum_f16(hc_epilogue)");
        return;
    }

    if (hc_epilogue != nullptr && !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_f16: fallback hc_epilogue requires non-null out");
    }

    if (top_k == 8) {
        const dim3 grid(static_cast<unsigned>((d_model + 3) / 4), static_cast<unsigned>(batch));
        const bool fast512 = (d_ff == 512);
        dispatch_moe_dtype_layout(w_down.dtype, w_down.is_soa, d_ff, non_temporal,
                                  "quant_moe_down_weighted_sum_f16",
                                  [&]<GgmlType T, bool Soa, bool RL, bool NT>() {
            if (fast512) {
                hipLaunchKernelGGL((k_moe_down_wsum_par8_f16<T, Soa, RL, NT, true>),
                                   grid, dim3(128u), 0, stream,
                                   wd, hidden_f16, expert_ids, expert_weights, lut_ptr_for_moe_type(T),
                                   out, E, d_model, d_ff, add_res, cold_outputs);
            } else {
                hipLaunchKernelGGL((k_moe_down_wsum_par8_f16<T, Soa, RL, NT, false>),
                                   grid, dim3(128u), 0, stream,
                                   wd, hidden_f16, expert_ids, expert_weights, lut_ptr_for_moe_type(T),
                                   out, E, d_model, d_ff, add_res, cold_outputs);
            }
        });
    } else {
        const dim3 grid(static_cast<unsigned>((d_model + 7) / 8), static_cast<unsigned>(batch));
        dispatch_moe_dtype_layout(w_down.dtype, w_down.is_soa, d_ff, non_temporal,
                                  "quant_moe_down_weighted_sum_f16",
                                  [&]<GgmlType T, bool Soa, bool RL, bool NT>() {
            hipLaunchKernelGGL((k_moe_down_wsum_gen_f16<T, Soa, RL, NT>),
                               grid, dim3(128u), 0, stream,
                               wd, hidden_f16, expert_ids, expert_weights, lut_ptr_for_moe_type(T),
                               out, E, d_model, d_ff, top_k, add_res, cold_outputs);
        });
    }
    hip_check(hipGetLastError(), "quant_moe_down_weighted_sum_f16");

    if (hc_epilogue != nullptr) {
        const unsigned slots = (hc_epilogue->partial_rms_sq_out != nullptr)
            ? static_cast<unsigned>(kHcPartialRmsSqSlots)
            : static_cast<unsigned>((d_model + 31) / 32);
        const dim3 fgrid(slots, static_cast<unsigned>(batch));
        hipLaunchKernelGGL(k_hc_f16_combine_fallback, fgrid, dim3(128u), 0, stream,
                           out, hc_epilogue->res_hc, hc_epilogue->inject,
                           hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                           hc_epilogue->partial_rms_sq_out, hc_epilogue->y_f16_out, d_model);
        hip_check(hipGetLastError(), "quant_moe_down_weighted_sum_f16(hc_epilogue_fallback)");
    }
}

void quant_moe_verify_gate_up_silu_f16(const TensorRef& w_gate,
                                       const TensorRef& w_up,
                                       const __half* x_f16,
                                       const int32_t* expert_offsets,
                                       const int32_t* bucket_token_ids,
                                       const int32_t* active_experts,
                                       const int32_t* d_num_active,
                                       float* bucket_inter_f32,
                                       int max_active,
                                       hipStream_t stream,
                                       __half* bucket_inter_f16_opt,
                                       bool non_temporal) {
    validate_tensor_ref(w_gate, "quant_moe_verify_gate_up_silu_f16(gate)");
    validate_tensor_ref(w_up, "quant_moe_verify_gate_up_silu_f16(up)");
    if (!x_f16 || !expert_offsets || !bucket_token_ids || !active_experts || !d_num_active ||
        (!bucket_inter_f32 && !bucket_inter_f16_opt)) {
        throw std::invalid_argument("quant_moe_verify_gate_up_silu_f16: null pointer");
    }
    if (w_gate.dtype != w_up.dtype || w_gate.rows != w_up.rows ||
        w_gate.cols != w_up.cols || w_gate.experts != w_up.experts ||
        w_gate.is_soa != w_up.is_soa) {
        throw std::invalid_argument("quant_moe_verify_gate_up_silu_f16: gate/up mismatch");
    }
    if (max_active <= 0) return;
    validate_moe_cols(w_gate.dtype, w_gate.cols, "quant_moe_verify_gate_up_silu_f16");

    const auto* wg    = static_cast<const uint8_t*>(w_gate.ptr);
    const auto* wu    = static_cast<const uint8_t*>(w_up.ptr);
    const int E       = w_gate.experts;
    const int d_ff    = w_gate.rows;
    const int d_model = w_gate.cols;
    const dim3 grid(static_cast<unsigned>((d_ff + 7) / 8), static_cast<unsigned>(max_active));

    dispatch_moe_dtype_layout(w_gate.dtype, w_gate.is_soa, d_model, non_temporal,
                              "quant_moe_verify_gate_up_silu_f16",
                              [&]<GgmlType T, bool Soa, bool RL, bool NT>() {
        if (max_active <= 128) {
            hipLaunchKernelGGL((k_moe_verify_gate_up_silu_f16<T, Soa, RL, NT, 4>),
                               grid, dim3(256u), 0, stream,
                               wg, wu, x_f16, expert_offsets, bucket_token_ids,
                               active_experts, d_num_active, lut_ptr_for_moe_type(T),
                               bucket_inter_f32, bucket_inter_f16_opt, E, d_ff, d_model);
        } else {
            hipLaunchKernelGGL((k_moe_verify_gate_up_silu_f16<T, Soa, RL, NT, 8>),
                               grid, dim3(256u), 0, stream,
                               wg, wu, x_f16, expert_offsets, bucket_token_ids,
                               active_experts, d_num_active, lut_ptr_for_moe_type(T),
                               bucket_inter_f32, bucket_inter_f16_opt, E, d_ff, d_model);
        }
    });
    hip_check(hipGetLastError(), "quant_moe_verify_gate_up_silu_f16");
}

void quant_moe_verify_down_f16(const TensorRef& w_down,
                               const __half* bucket_inter_f16,
                               const int32_t* expert_offsets,
                               const int32_t* active_experts,
                               const int32_t* d_num_active,
                               float* bucket_down_out,
                               int max_active,
                               hipStream_t stream,
                               bool non_temporal) {
    validate_tensor_ref(w_down, "quant_moe_verify_down_f16");
    if (!bucket_inter_f16 || !expert_offsets || !active_experts || !d_num_active || !bucket_down_out) {
        throw std::invalid_argument("quant_moe_verify_down_f16: null pointer");
    }
    if (max_active <= 0) return;
    validate_moe_cols(w_down.dtype, w_down.cols, "quant_moe_verify_down_f16");

    const auto* wd    = static_cast<const uint8_t*>(w_down.ptr);
    const int E       = w_down.experts;
    const int d_model = w_down.rows;
    const int d_ff    = w_down.cols;
    const dim3 grid(static_cast<unsigned>((d_model + 63) / 64), static_cast<unsigned>(max_active));
    const bool fast512 = (d_ff == 512);

    dispatch_moe_dtype_layout(w_down.dtype, w_down.is_soa, d_ff, non_temporal,
                              "quant_moe_verify_down_f16",
                              [&]<GgmlType T, bool Soa, bool RL, bool NT>() {
        if (fast512) {
            if (max_active <= 128) {
                hipLaunchKernelGGL((k_moe_verify_down_f16<T, Soa, RL, NT, 4, true>),
                                   grid, dim3(256u), 0, stream,
                                   wd, bucket_inter_f16, expert_offsets,
                                   active_experts, d_num_active, lut_ptr_for_moe_type(T),
                                   bucket_down_out, E, d_model, d_ff);
            } else {
                hipLaunchKernelGGL((k_moe_verify_down_f16<T, Soa, RL, NT, 8, true>),
                                   grid, dim3(256u), 0, stream,
                                   wd, bucket_inter_f16, expert_offsets,
                                   active_experts, d_num_active, lut_ptr_for_moe_type(T),
                                   bucket_down_out, E, d_model, d_ff);
            }
        } else {
            if (max_active <= 128) {
                hipLaunchKernelGGL((k_moe_verify_down_f16<T, Soa, RL, NT, 4, false>),
                                   grid, dim3(256u), 0, stream,
                                   wd, bucket_inter_f16, expert_offsets,
                                   active_experts, d_num_active, lut_ptr_for_moe_type(T),
                                   bucket_down_out, E, d_model, d_ff);
            } else {
                hipLaunchKernelGGL((k_moe_verify_down_f16<T, Soa, RL, NT, 8, false>),
                                   grid, dim3(256u), 0, stream,
                                   wd, bucket_inter_f16, expert_offsets,
                                   active_experts, d_num_active, lut_ptr_for_moe_type(T),
                                   bucket_down_out, E, d_model, d_ff);
            }
        }
    });
    hip_check(hipGetLastError(), "quant_moe_verify_down_f16");
}

} // namespace g4::quant
