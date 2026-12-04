#pragma once

// RDNA4 (gfx12 / gfx1200 / gfx1201) Wave32 16x16x16 FP16->FP32 WMMA traits for Qwen4-35B QSA prefill attention.
// Lane mapping verified against include/g4/arch/wmma_gfx12.hpp:
//   - A (16x16, M x K): lane l holds row m = l & 15, k = (l >> 4)*8 + i for i = 0..7 (8 FP16 elements)
//   - B (16x16, K x N): lane l holds col n = l & 15, k = (l >> 4)*8 + i for i = 0..7 (8 FP16 elements)
//   - C/D (16x16, M x N): lane l holds col n = l & 15, rows m = (l >> 4)*8 + g for g = 0..7.

#include "g4/gpu_arch.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4::qwen4::arch_gfx12 {

#if G4_DEVICE_WMMA_GFX12
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

struct WmmaTraits {
    using Frag = Half8;
    static constexpr int kFragElems = 8;

    __device__ __forceinline__ static int k_offset(int lane) { return (lane >> 4) * 8; }
    __device__ __forceinline__ static int c_row(int lane, int g) { return (lane >> 4) * 8 + g; }
    __device__ __forceinline__ static int c_col(int lane) { return lane & 15; }

    __device__ __forceinline__ static Frag zero_frag() { return Frag{}; }

    // Single 128-bit load (16-byte aligned).
    __device__ __forceinline__ static Frag load_frag(const _Float16* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        return __builtin_bit_cast(Frag, v);
    }

    __device__ __forceinline__ static Float8 mma(Frag a, Frag b, Float8 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
};
#endif

} // namespace g4::qwen4::arch_gfx12
