#pragma once

// RDNA3 (gfx11 / wave32) 16x16x16 FP16->FP32 WMMA traits for quantized MoE prefill GEMM.
// Lane mapping verified against include/g4/arch/wmma_gfx11.hpp:
//   - A (16x16, M x K): lane l holds row m = l & 15, k = 0..15 (16 FP16 elements)
//   - B (16x16, K x N): lane l holds col n = l & 15, k = 0..15 (16 FP16 elements)
//   - C/D (16x16, M x N): lane l holds col n = l & 15, rows m = 2*g + (l >> 4), g = 0..7.

#include "g4/gpu_arch.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4::quant::arch_gfx11 {

using Float8 = float __attribute__((ext_vector_type(8)));

#if G4_DEVICE_WMMA_GFX11
using Half16 = _Float16 __attribute__((ext_vector_type(16)));

struct WmmaTraits {
    using Frag = Half16;
    static constexpr int kFragElems = 16;

    __device__ __forceinline__ static int k_offset(int /*lane*/) { return 0; }
    __device__ __forceinline__ static int c_row(int lane, int g) { return 2 * g + (lane >> 4); }
    __device__ __forceinline__ static int c_col(int lane) { return lane & 15; }

    __device__ __forceinline__ static Frag zero_frag() { return Frag{}; }

    // Safe 16-byte-aligned 2x128-bit load (avoids 32-byte alignment UB on 16B-aligned LDS strides).
    __device__ __forceinline__ static Frag load_frag(const _Float16* p) {
        const auto* q = reinterpret_cast<const uint4*>(p);
        const uint4 lo = q[0];
        const uint4 hi = q[1];
        Frag f;
        __builtin_memcpy(&f, &lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &hi, 16);
        return f;
    }

    __device__ __forceinline__ static Float8 mma(Frag a, Frag b, Float8 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
};
#endif

} // namespace g4::quant::arch_gfx11
