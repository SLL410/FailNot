#pragma once

#include "g4/arch/wmma_gfx12.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#if G4_DEVICE_WMMA_GFX12
extern "C" __device__ float __ocml_native_exp2_f32(float);
#endif

// Dedicated RDNA4 (gfx1200 / gfx1201) BF16 WMMA FlashAttention kernel for Gemma 4 ViT (head_dim=72).
// Isolated from RDNA3 (src/vision_kernels.hip) so gfx1100 stays untouched and future R9700 tuning
// (NW/BK tile sizes, waves_per_eu, LDS swizzling, FP8/BF16 fusion) has a clean standalone home.
//
// RDNA4 algorithmic advantages over RDNA3:
//   - Non-replicated K-split Bf16x8 fragments halve q_frag VGPR footprint (20 vs 40 VGPRs).
//   - s_acc[kb][0..7] already holds contiguous keys [half*8 .. half*8+7] per query l16,
//     matching Bf16x8 B-fragment layout directly -> 0 xor-16 shuffles and 0 perm interleaves for P!
//   - Single ds_load_b128 per K and V^T tile (half the LDS read traffic vs RDNA3).
namespace g4::vision_gpu::arch_gfx12 {

#if G4_DEVICE_WMMA_GFX12
using g4::gpu::arch_gfx12::Bf16x8;
using g4::gpu::arch_gfx12::Float8;

__device__ __forceinline__ uint16_t float_to_bf16_rn(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float bf16_to_float(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ bool bf16x2_has_high_exp(uint32_t w) {
    // BF16 |val| > 2^50 (0x5880 = sign 0, exp 177 = 127+50, mant 0).
    return ((w & 0x7fffu) > 0x5880u) || (((w >> 16) & 0x7fffu) > 0x5880u);
}

__device__ __forceinline__ void split_bf16x2_rn(float e0, float e1, uint32_t& m_hi, uint32_t& m_lo) {
    const uint32_t u0 = __float_as_uint(e0);
    const uint32_t r0 = u0 + 0x7fffu + ((u0 >> 16) & 1u);
    const uint32_t u1 = __float_as_uint(e1);
    const uint32_t r1 = u1 + 0x7fffu + ((u1 >> 16) & 1u);
    m_hi = __builtin_amdgcn_perm(r1, r0, 0x07060302u);

    const float rem0 = e0 - __uint_as_float(r0 & 0xffff0000u);
    const float rem1 = e1 - __uint_as_float(r1 & 0xffff0000u);
    const uint32_t ru0 = __float_as_uint(rem0);
    const uint32_t rr0 = ru0 + 0x7fffu + ((ru0 >> 16) & 1u);
    const uint32_t ru1 = __float_as_uint(rem1);
    const uint32_t rr1 = ru1 + 0x7fffu + ((ru1 >> 16) & 1u);
    m_lo = __builtin_amdgcn_perm(rr1, rr0, 0x07060302u);
}

__device__ __forceinline__ uint32_t xor16_u32(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v),
                                     0x76543210, static_cast<int>(0xfedcba98u),
                                     false, false));
}

__device__ __forceinline__ float xor16_f32(float v) {
    return __uint_as_float(xor16_u32(__float_as_uint(v)));
}

__device__ __forceinline__ float hw_exp2f(float x) {
    return __ocml_native_exp2_f32(x);
}
#endif

template <int NW, int BK, bool ApplyScale = false>
__global__ __launch_bounds__(NW * 32)
#if defined(__GFX12__)
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void vit_wmma_attention_bf16_d72_gfx12_kernel(const uint16_t* __restrict__ q,
                                              const uint16_t* __restrict__ k,
                                              const uint16_t* __restrict__ v,
                                              uint16_t* __restrict__ out_bf16,
                                              float* __restrict__ out_fp32,
                                              uint32_t num_patches,
                                              uint32_t num_heads,
                                              float scale = 1.0f,
                                              float q_pow2_scale = 1.0f,
                                              float post_scale_if_prescaled = 1.0f) {
#if G4_DEVICE_WMMA_GFX12
    if (warpSize != 32) {
        __builtin_trap();
        return;
    }
    static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
    constexpr int kThreadsBlock = NW * 32;
    constexpr int BQ = NW * 16;
    constexpr int BK_TILES = BK / 16;
    constexpr int D = 72;
    constexpr int D_PAD = 80;
    constexpr int D_TILES = 5;
    constexpr int K_STRIDE = 88;
    constexpr int V_MASK = (BK / 8) - 1;

    __shared__ alignas(16) uint16_t s_K[BK][K_STRIDE];
    __shared__ alignas(16) uint16_t s_V_T[D_PAD][BK];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;

    const uint32_t q_base = blockIdx.x * static_cast<uint32_t>(BQ) + static_cast<uint32_t>(wave * 16);
    const uint32_t q_idx = q_base + static_cast<uint32_t>(l16);
    const uint32_t head = blockIdx.y;
    const bool q_valid = (q_idx < num_patches);

    const size_t stride_s = size_t(num_heads) * D;
    const size_t head_off = size_t(head) * D;

    // Zero D=72..79 padding in s_K and s_V_T once per CTA.
    for (int i = tid; i < BK * 8; i += kThreadsBlock) {
        const int r = i >> 3;
        const int c = i & 7;
        s_K[r][D + c] = 0;
        s_V_T[D + c][r] = 0;
    }

    Bf16x8 q_frag[D_TILES];
    #pragma unroll
    for (int db = 0; db < D_TILES; ++db) {
        q_frag[db] = Bf16x8{};
    }
    bool q_high_exp = false;
    if (q_valid) {
        const uint16_t* __restrict__ q_row = q + size_t(q_idx) * stride_s + head_off;
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            uint4 v0;
            __builtin_memcpy(&v0, q_row + db * 16 + half * 8, 16);
            if constexpr (ApplyScale) {
                q_high_exp = q_high_exp ||
                             bf16x2_has_high_exp(v0.x) || bf16x2_has_high_exp(v0.y) ||
                             bf16x2_has_high_exp(v0.z) || bf16x2_has_high_exp(v0.w);
            }
            __builtin_memcpy(&q_frag[db], &v0, 16);
        }
        if (half == 0) {
            uint4 v0;
            __builtin_memcpy(&v0, q_row + 64, 16);
            if constexpr (ApplyScale) {
                q_high_exp = q_high_exp ||
                             bf16x2_has_high_exp(v0.x) || bf16x2_has_high_exp(v0.y) ||
                             bf16x2_has_high_exp(v0.z) || bf16x2_has_high_exp(v0.w);
            }
            __builtin_memcpy(&q_frag[4], &v0, 16);
        }
    }

    float eff_scale = 1.0f;
    if constexpr (ApplyScale) {
        const uint32_t risk_u = (q_high_exp && (q_pow2_scale < 1.0f)) ? 1u : 0u;
        const bool prescale_q = ((risk_u | xor16_u32(risk_u)) != 0u);
        if (prescale_q && q_valid) {
            #pragma unroll
            for (int db = 0; db < D_TILES; ++db) {
                uint16_t tmp[8];
                __builtin_memcpy(tmp, &q_frag[db], 16);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tmp[i] = float_to_bf16_rn(bf16_to_float(tmp[i]) * q_pow2_scale);
                }
                __builtin_memcpy(&q_frag[db], tmp, 16);
            }
        }
        eff_scale = prescale_q ? post_scale_if_prescaled : scale;
    } else {
        (void)q_high_exp;
        (void)eff_scale;
        (void)scale;
        (void)q_pow2_scale;
        (void)post_scale_if_prescaled;
    }

    Float8 o_acc[D_TILES];
    #pragma unroll
    for (int db = 0; db < D_TILES; ++db) {
        o_acc[db] = Float8{};
    }
    float m = -INFINITY;
    float l_sum = 0.0f;

    constexpr int kChunksPerRow = 9; // 72 BF16 = 9 * 16 bytes
    constexpr int kTotalChunks = BK * kChunksPerRow;
    constexpr float kLog2e = 1.4426950408889634f;

    for (uint32_t k0 = 0; k0 < num_patches; k0 += BK) {
        const uint32_t tile_len = min(static_cast<uint32_t>(BK), num_patches - k0);

        if (tile_len == static_cast<uint32_t>(BK)) {
            #pragma unroll
            for (int idx = tid; idx < kTotalChunks; idx += kThreadsBlock) {
                const uint32_t rk = static_cast<uint32_t>(idx / kChunksPerRow);
                const uint32_t ch = static_cast<uint32_t>(idx - rk * kChunksPerRow);
                const uint32_t d0 = ch * 8;
                const size_t row_off = size_t(k0 + rk) * stride_s + head_off + d0;
                uint4 kv, vv;
                __builtin_memcpy(&kv, k + row_off, 16);
                __builtin_memcpy(&vv, v + row_off, 16);
                *reinterpret_cast<uint4*>(&s_K[rk][d0]) = kv;
                const uint32_t rk_hi = rk >> 3;
                const uint32_t rk_lo = rk & 7u;
                const uint32_t base_xor = rk_hi ^ ch;
                s_V_T[d0 + 0][(((base_xor ^ 0u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.x);
                s_V_T[d0 + 1][(((base_xor ^ 1u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.x >> 16);
                s_V_T[d0 + 2][(((base_xor ^ 2u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.y);
                s_V_T[d0 + 3][(((base_xor ^ 3u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.y >> 16);
                s_V_T[d0 + 4][(((base_xor ^ 4u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.z);
                s_V_T[d0 + 5][(((base_xor ^ 5u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.z >> 16);
                s_V_T[d0 + 6][(((base_xor ^ 6u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.w);
                s_V_T[d0 + 7][(((base_xor ^ 7u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.w >> 16);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < kTotalChunks; idx += kThreadsBlock) {
                const uint32_t rk = static_cast<uint32_t>(idx / kChunksPerRow);
                const uint32_t ch = static_cast<uint32_t>(idx - rk * kChunksPerRow);
                const uint32_t d0 = ch * 8;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (rk < tile_len) {
                    const size_t row_off = size_t(k0 + rk) * stride_s + head_off + d0;
                    __builtin_memcpy(&kv, k + row_off, 16);
                    __builtin_memcpy(&vv, v + row_off, 16);
                }
                *reinterpret_cast<uint4*>(&s_K[rk][d0]) = kv;
                const uint32_t rk_hi = rk >> 3;
                const uint32_t rk_lo = rk & 7u;
                const uint32_t base_xor = rk_hi ^ ch;
                s_V_T[d0 + 0][(((base_xor ^ 0u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.x);
                s_V_T[d0 + 1][(((base_xor ^ 1u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.x >> 16);
                s_V_T[d0 + 2][(((base_xor ^ 2u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.y);
                s_V_T[d0 + 3][(((base_xor ^ 3u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.y >> 16);
                s_V_T[d0 + 4][(((base_xor ^ 4u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.z);
                s_V_T[d0 + 5][(((base_xor ^ 5u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.z >> 16);
                s_V_T[d0 + 6][(((base_xor ^ 6u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.w);
                s_V_T[d0 + 7][(((base_xor ^ 7u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.w >> 16);
            }
        }
        __syncthreads();

        // Step A: S^T = K * Q^T ([BK, 16_q]) via RDNA4 BF16 WMMA -> FP32.
        Float8 s_acc[BK_TILES];
        #pragma unroll
        for (int kb = 0; kb < BK_TILES; ++kb) {
            s_acc[kb] = Float8{};
            const uint16_t* __restrict__ sk_row = &s_K[kb * 16 + l16][0];
            #pragma unroll
            for (int db = 0; db < D_TILES; ++db) {
                Bf16x8 k_frag;
                const uint4 a0 = *reinterpret_cast<const uint4*>(sk_row + db * 16 + half * 8);
                __builtin_memcpy(&k_frag, &a0, 16);
                s_acc[kb] = g4::gpu::arch_gfx12::wmma_f32_16x16x16_bf16(k_frag, q_frag[db], s_acc[kb]);
            }
        }

        if constexpr (ApplyScale) {
            #pragma unroll
            for (int kb = 0; kb < BK_TILES; ++kb) {
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    s_acc[kb][g] *= eff_scale;
                }
            }
        }

        if (tile_len < static_cast<uint32_t>(BK)) {
            #pragma unroll
            for (int kb = 0; kb < BK_TILES; ++kb) {
                const uint32_t k_base = k0 + static_cast<uint32_t>(kb * 16 + half * 8);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (k_base + static_cast<uint32_t>(g) >= num_patches) {
                        s_acc[kb][g] = -INFINITY;
                    }
                }
            }
        }

        float m_tile = -INFINITY;
        #pragma unroll
        for (int kb = 0; kb < BK_TILES; ++kb) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                m_tile = fmaxf(m_tile, s_acc[kb][g]);
            }
        }
        m_tile = fmaxf(m_tile, xor16_f32(m_tile));

        const float new_m = fmaxf(m, m_tile);
        if (!__all(new_m == m)) {
            const float alpha = (m == new_m) ? 1.0f : hw_exp2f((m - new_m) * kLog2e);
            l_sum *= alpha;
            #pragma unroll
            for (int db = 0; db < D_TILES; ++db) {
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    o_acc[db][g] *= alpha;
                }
            }
            m = new_m;
        }

        const bool m_fin = isfinite(m);
        float l_part = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < BK_TILES; ++kb) {
            // s_acc[kb][0..7] already holds contiguous keys [half*8 .. half*8+7] for query l16.
            uint32_t p_hi_words[4], p_lo_words[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float s0 = s_acc[kb][2 * p + 0];
                const float s1 = s_acc[kb][2 * p + 1];
                const float e0 = m_fin ? hw_exp2f((s0 - m) * kLog2e) : 0.0f;
                const float e1 = m_fin ? hw_exp2f((s1 - m) * kLog2e) : 0.0f;
                l_part += e0 + e1;
                split_bf16x2_rn(e0, e1, p_hi_words[p], p_lo_words[p]);
            }
            Bf16x8 p_hi_frag, p_lo_frag;
            __builtin_memcpy(&p_hi_frag, p_hi_words, 16);
            __builtin_memcpy(&p_lo_frag, p_lo_words, 16);

            const int l16_swiz = (l16 & 7) ^ (l16 >> 3);
            #pragma unroll
            for (int db = 0; db < D_TILES; ++db) {
                const int d_row = db * 16 + l16;
                const int c = (((kb * 2 + half) ^ (db * 2) ^ l16_swiz) & V_MASK) << 3;
                Bf16x8 vt_frag;
                const uint4 a0 = *reinterpret_cast<const uint4*>(&s_V_T[d_row][c]);
                __builtin_memcpy(&vt_frag, &a0, 16);
                o_acc[db] = g4::gpu::arch_gfx12::wmma_f32_16x16x16_bf16(vt_frag, p_hi_frag, o_acc[db]);
                o_acc[db] = g4::gpu::arch_gfx12::wmma_f32_16x16x16_bf16(vt_frag, p_lo_frag, o_acc[db]);
            }
        }
        l_sum += l_part + xor16_f32(l_part);
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const size_t out_off = size_t(q_idx) * stride_s + head_off;
        #pragma unroll
        for (int db = 0; db < D_TILES; ++db) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int d = db * 16 + half * 8 + g;
                if (d < D) {
                    const float val = o_acc[db][g] * inv_l;
                    if (out_bf16) out_bf16[out_off + d] = float_to_bf16_rn(val);
                    if (out_fp32) out_fp32[out_off + d] = val;
                }
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)out_bf16; (void)out_fp32;
    (void)num_patches; (void)num_heads; (void)scale; (void)q_pow2_scale; (void)post_scale_if_prescaled;
    __builtin_trap();
#endif
}

} // namespace g4::vision_gpu::arch_gfx12
