#pragma once

// Lossless aligned Structure-of-Arrays (SoA) weight repacking for:
//   - Q8_0    (34 B/block       -> aligned qs + d)
//   - Q6_K    (210 B/super-blk  -> aligned ql + qh + scales + d)
//   - IQ3_XXS (98 B/super-blk   -> aligned qs + aux32 + d)
//   - IQ3_S   (110 B/super-blk  -> aligned qs + signs + qh + scales + d)
//   - IQ4_XS  (136 B/super-blk  -> 16B-aligned qs + 8B-aligned hdr)
//
// Zero extra quantization, 100% bit-exact weight preservation, 0 B extra VRAM
// (exact same byte size as GGML packed storage per expert).
//
// Layout policy (avoids power-of-two DRAM channel aliasing & TLB thrashing):
//   - Q8_0 when cols % 256 == 0 (all Qwen4 shapes: 256, 512, 2048, 4096, 8192):
//       Row-local SoA! Each row occupies its exact packed stride (cols/32)*34 bytes
//       (always a 16B-aligned odd multiple of 16B, e.g. 272/544/2176/4352/8704 B):
//         [0 .. cols-1]                : int8_t   qs[cols]      (16B-aligned uint4)
//         [cols .. row_stride-1]       : uint16_t d[cols/32]    (adjacent in same DRAM page)
//     Otherwise (cols % 256 != 0): matrix-planar SoA (qs[rows,cols] then d[rows,cols/32]).
//   - Q6_K when cols % 2048 == 0 (all Qwen4 shapes: 2048, 4096, ...):
//       Row-local SoA! Each row occupies its exact packed stride (cols/256)*210 bytes
//       (always a 16B-aligned odd multiple of 16B, e.g. 1680 B for K=2048):
//         [0 .. num_sb*128-1]          : uint8_t  ql[num_sb*128]     (16B-aligned uint4)
//         [num_sb*128 .. num_sb*192-1] : uint8_t  qh[num_sb*64]      (16B-aligned uint4)
//         [num_sb*192 .. num_sb*208-1] : int8_t   scales[num_sb*16]  (16B-aligned uint4)
//         [num_sb*208 .. row_stride-1] : uint16_t d[num_sb]          (16B-aligned)
//     Otherwise (cols % 2048 != 0): matrix-planar SoA.
//   - IQ3_XXS / IQ3_S / IQ4_XS when cols % 512 == 0 (Qwen4 MoE K=2048 and K=512):
//       Row-local SoA! Exact packed row stride (784/196 B for IQ3_XXS, 880/220 B for IQ3_S,
//       1088/272 B for IQ4_XS — 16B-aligned at K=2048 and >=4B-aligned at K=512, eliminating
//       every +2 misaligned load while remaining directly readable by WMMA prefill!).
//     Otherwise (cols % 512 != 0): matrix-planar SoA per expert.

#include "g4/quant/types.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace g4::quant {

constexpr bool soa_q8_0_is_row_local(int cols) noexcept {
    return (cols > 0) && ((cols % 256) == 0);
}
constexpr bool soa_q6_K_is_row_local(int cols) noexcept {
    return (cols > 0) && ((cols % 2048) == 0);
}
constexpr bool soa_iq3_xxs_is_row_local(int cols) noexcept {
    return (cols > 0) && ((cols % 512) == 0);
}
constexpr bool soa_iq3_s_is_row_local(int cols) noexcept {
    return (cols > 0) && ((cols % 512) == 0);
}
constexpr bool soa_iq4_xs_is_row_local(int cols) noexcept {
    return (cols > 0) && ((cols % 512) == 0);
}

// Per-row offsets (when soa_q8_0_is_row_local(cols) is true) or per-expert offsets (planar fallback).
constexpr size_t soa_q8_0_row_stride_bytes(int cols) noexcept {
    return ggml_row_bytes(GgmlType::Q8_0, cols);
}
constexpr size_t soa_q8_0_row_d_offset(int cols) noexcept {
    return static_cast<size_t>(cols);
}
constexpr size_t soa_q8_0_d_offset(int rows, int cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols);
}
constexpr size_t soa_q8_0_total_bytes(int rows, int cols) noexcept {
    return ggml_expert_bytes(GgmlType::Q8_0, rows, cols);
}

constexpr size_t soa_q6_K_row_stride_bytes(int cols) noexcept {
    return ggml_row_bytes(GgmlType::Q6_K, cols);
}
constexpr size_t soa_q6_K_row_ql_offset(int) noexcept { return 0; }
constexpr size_t soa_q6_K_row_qh_offset(int cols) noexcept {
    return static_cast<size_t>(cols / 256) * 128u;
}
constexpr size_t soa_q6_K_row_scales_offset(int cols) noexcept {
    return static_cast<size_t>(cols / 256) * 192u;
}
constexpr size_t soa_q6_K_row_d_offset(int cols) noexcept {
    return static_cast<size_t>(cols / 256) * 208u;
}
constexpr size_t soa_q6_K_ql_offset(int, int) noexcept { return 0; }
constexpr size_t soa_q6_K_qh_offset(int rows, int cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / 256) * 128u;
}
constexpr size_t soa_q6_K_scales_offset(int rows, int cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / 256) * 192u;
}
constexpr size_t soa_q6_K_d_offset(int rows, int cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / 256) * 208u;
}
constexpr size_t soa_q6_K_total_bytes(int rows, int cols) noexcept {
    return ggml_expert_bytes(GgmlType::Q6_K, rows, cols);
}

// GPU load-time lossless repacking: standard GGML packed BlockQ8_0 -> 16B-aligned SoA (0 B extra VRAM).
void repack_q8_0_to_soa(const TensorRef& src_packed,
                        void* dst_soa,
                        hipStream_t stream = nullptr);

// GPU load-time lossless repacking: standard GGML packed BlockQ6_K -> 16B-aligned SoA (0 B extra VRAM).
void repack_q6_K_to_soa(const TensorRef& src_packed,
                        void* dst_soa,
                        hipStream_t stream = nullptr);

// GPU load-time lossless repacking: standard GGML packed IQ3_XXS/IQ3_S/IQ4_XS -> aligned SoA (0 B extra VRAM).
// Supports multi-expert 3D MoE tensors [experts, rows, cols]; readable by both SoA decode & WMMA prefill.
void repack_iq3_xxs_to_soa(const TensorRef& src_packed,
                           void* dst_soa,
                           hipStream_t stream = nullptr);

void repack_iq3_s_to_soa(const TensorRef& src_packed,
                         void* dst_soa,
                         hipStream_t stream = nullptr);

void repack_iq4_xs_to_soa(const TensorRef& src_packed,
                          void* dst_soa,
                          hipStream_t stream = nullptr);

// Convenience dispatcher for any supported MoE SoA type (IQ3_XXS, IQ3_S, IQ4_XS, Q8_0, Q6_K).
void repack_to_soa(const TensorRef& src_packed,
                   void* dst_soa,
                   hipStream_t stream = nullptr);

} // namespace g4::quant
