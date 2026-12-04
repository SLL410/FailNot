#pragma once

// RDNA3 (gfx11 / wave32) low-level quantization arithmetic primitives.
// Uses native v_dot4_i32_iu8 (__builtin_amdgcn_sudot4), v_perm_b32, and
// full-rate v_mul_u32_u24 for zero-spill inner loops.

#include "g4/gpu_arch.hpp"
#include <cstdint>

namespace g4::quant::arch_gfx11 {

#if G4_DEVICE_WMMA_GFX11

__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
}

__device__ __forceinline__ uint32_t byte_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);
}

__device__ __forceinline__ uint32_t mul_u24(uint32_t a, uint32_t b) {
    return __umul24(a, b);
}

#else

__device__ __forceinline__ int32_t dp4a_s8(int32_t, int32_t, int32_t) {
    __builtin_trap();
    return 0;
}

__device__ __forceinline__ uint32_t byte_perm(uint32_t, uint32_t, uint32_t) {
    __builtin_trap();
    return 0;
}

__device__ __forceinline__ uint32_t mul_u24(uint32_t, uint32_t) {
    __builtin_trap();
    return 0;
}

#endif

} // namespace g4::quant::arch_gfx11
