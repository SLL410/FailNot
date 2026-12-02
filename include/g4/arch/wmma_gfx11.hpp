#pragma once

#include "g4/gpu_arch.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

// RDNA3 (gfx11) Wave32 16x16x16 WMMA primitives.
// Reference layout (D = A * B + C, wave32):
//   - A (16x16, M x K): replicated across half-waves; lane l holds row m = l % 16, k = 0..15 (16 elems).
//   - B (16x16, K x N): replicated across half-waves; lane l holds col n = l % 16, k = 0..15 (16 elems).
//   - C/D (16x16, M x N): lane l holds col n = l % 16, rows m = 2*g + (l / 16) for g = 0..7 (8 elems).
namespace g4::gpu::arch_gfx11 {

#if G4_DEVICE_WMMA_GFX11
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Bf16x16 = short __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

constexpr int kFragElems = 16;

__device__ __forceinline__ int k_offset(int /*lane*/) { return 0; }
__device__ __forceinline__ int c_row(int lane, int g) { return 2 * g + (lane >> 4); }
__device__ __forceinline__ int c_col(int lane) { return lane & 15; }

__device__ __forceinline__ Float8 wmma_f32_16x16x16_f16(Half16 a, Half16 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ Float8 wmma_f32_16x16x16_bf16(Bf16x16 a, Bf16x16 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
#endif

} // namespace g4::gpu::arch_gfx11
