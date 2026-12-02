#pragma once

#include "g4/arch/wmma_gfx12.hpp"
#include <cmath>
#include <cstdint>

// Dedicated RDNA4 (gfx1200 / gfx1201) WMMA Q4_0 vector-matrix kernel.
// Isolated from src/decode_wmma.hip so gfx1100 stays untouched.
namespace g4::gpu::arch_gfx12 {

__global__ __launch_bounds__(128) void wmma_vector_gfx12(
    const unsigned char* w, const float* x, float* y,
    int rows, int cols, const int32_t* ids, int experts,
    size_t stride, uint32_t* status) {
#if G4_DEVICE_WMMA_GFX12
    const int lane = threadIdx.x & 31, wave = threadIdx.x / 32, b = blockIdx.y;
    const int half = lane >> 4;
    const int k_base = half * 8;
    const int row = int(blockIdx.x) * 64 + wave * 16 + (lane & 15);
    const int expert = ids ? ids[b] : 0;
    if (expert < 0 || expert >= experts) {
        if ((lane & 15) == 0) {
            atomicOr(status, 1u);
            for (int g = 0; g < 8; ++g) {
                const int r = int(blockIdx.x) * 64 + wave * 16 + half * 8 + g;
                if (r < rows) y[size_t(b) * rows + r] = NAN;
            }
        }
        return;
    }
    const auto* input = x + size_t(b) * stride;
    Float8 accum{};
    for (int k0 = 0; k0 < cols; k0 += 32) {
        Half8 a0{}, a1{}, b0, b1, l0, l1;
        bool inexact = false;
        if (row < rows) {
            const auto* p = w + ((size_t(expert) * rows + row) * (cols / 32) + k0 / 32) * 18;
            const float d = __half2float(__ushort_as_half(uint16_t(p[0]) | (uint16_t(p[1]) << 8)));
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int packed = p[2 + k_base + k];
                const float v0 = d * float((packed & 15) - 8);
                const float v1 = d * float((packed >> 4) - 8);
                a0[k] = _Float16(v0);
                a1[k] = _Float16(v1);
                inexact |= float(a0[k]) != v0 || float(a1[k]) != v1;
            }
        }
        uint32_t bits = inexact ? 8u : 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v0 = input[k0 + k_base + k], v1 = input[k0 + 16 + k_base + k];
            bits |= (!__builtin_isfinite(v0) || !__builtin_isfinite(v1)) ? 2u : 0u;
            bits |= (__builtin_fabsf(v0) > 65504.f || __builtin_fabsf(v1) > 65504.f) ? 4u : 0u;
            b0[k] = _Float16(v0);
            b1[k] = _Float16(v1);
            l0[k] = _Float16((v0 - float(b0[k])) * 256.f);
            l1[k] = _Float16((v1 - float(b1[k])) * 256.f);
        }
        if (bits) atomicOr(status, bits);
        Float8 partial{}, correction{};
        partial = wmma_f32_16x16x16_f16(a0, b0, partial);
        partial = wmma_f32_16x16x16_f16(a1, b1, partial);
        correction = wmma_f32_16x16x16_f16(a0, l0, correction);
        correction = wmma_f32_16x16x16_f16(a1, l1, correction);
        accum += partial + correction * (1.f / 256.f);
    }
    // Column zero holds the vector result; lanes 0 and 16 write contiguous rows 0..7 and 8..15.
    if ((lane & 15) == 0) {
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int r = int(blockIdx.x) * 64 + wave * 16 + half * 8 + g;
            if (r < rows) {
                const float value = accum[g];
                if (!__builtin_isfinite(value)) atomicOr(status, 2u);
                y[size_t(b) * rows + r] = value;
            }
        }
    }
#else
    (void)w; (void)x; (void)y; (void)rows; (void)cols;
    (void)ids; (void)experts; (void)stride; (void)status;
    __builtin_trap();
#endif
}

} // namespace g4::gpu::arch_gfx12
