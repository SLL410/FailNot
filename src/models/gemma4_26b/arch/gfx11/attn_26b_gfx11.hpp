#pragma once

#include "g4/gpu_arch.hpp"
#include "g4/kv_format.hpp"
#include "g4/models/gemma4_26b_verify_attn.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

// Dedicated RDNA3 (gfx11 / gfx1100 wave32, 16-elem Half16 w32) Gemma 4 26B-A4B WMMA Attention kernels:
//   1. Cooperative Single-KV-Read Local SWA Verify & MTP Cross-Attention:
//      D=256, NK=32, MAX_Q=16 (B=2..8, G=2 -> 1 WMMA M-tile!), 128T (4 waves), 20.7 KB LDS -> 6 CTAs/WGP, 0 spills!
//   2. Cooperative Single-KV-Read Global Dual-KV Verify & MTP Cross-Attention (linear + paged):
//      D=512, NK=16, 256T (8 waves), 0 spills:
//        - MaxQ=32 (B=2..4, G=8): 2x4 waves, Q in VGPRs, 20.9 KB LDS -> 6 CTAs/WGP!
//        - MaxQ=64 (B=5..8, G=8): 4x2 waves, 1-pass,    25.2 KB LDS -> 4-5 CTAs/WGP!
// Strictly isolated from gfx12; fail-closed (#else __builtin_trap()) on non-gfx11 device compiles.
// All QH, KVH, G=QH/KVH are runtime-parameterized for multi-GPU TP=2/TP=4 head sharding.
namespace g4::gpu::m26b::arch_gfx11 {

#if G4_DEVICE_WMMA_GFX11
#define G4_ATTN_26B_GFX11_ACTIVE 1
#else
#define G4_ATTN_26B_GFX11_ACTIVE 0
#endif

#if G4_ATTN_26B_GFX11_ACTIVE

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float    __attribute__((ext_vector_type(8)));

static constexpr float kLog2E = 1.4426950408889634074f;

__device__ __forceinline__ float fast_expf(float x) {
    return exp2f(x * kLog2E);
}

__device__ __forceinline__ Float8 wmma_f16_gfx11(Half16 a, Half16 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ Half16 load_f32_to_half16_gfx11(const float* src) {
    union { __half2 h[8]; Half16 f; } u;
    const float4 a = *reinterpret_cast<const float4*>(src + 0);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    const float4 c = *reinterpret_cast<const float4*>(src + 8);
    const float4 d = *reinterpret_cast<const float4*>(src + 12);
    u.h[0] = __floats2half2_rn(a.x, a.y);
    u.h[1] = __floats2half2_rn(a.z, a.w);
    u.h[2] = __floats2half2_rn(b.x, b.y);
    u.h[3] = __floats2half2_rn(b.z, b.w);
    u.h[4] = __floats2half2_rn(c.x, c.y);
    u.h[5] = __floats2half2_rn(c.z, c.w);
    u.h[6] = __floats2half2_rn(d.x, d.y);
    u.h[7] = __floats2half2_rn(d.z, d.w);
    return u.f;
}

__device__ __forceinline__ Half16 load_half16_u4(const _Float16* p) {
    Half16 f;
    const uint4 v0 = *reinterpret_cast<const uint4*>(p);
    const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
    __builtin_memcpy(&f, &v0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
    return f;
}

__device__ __forceinline__ Half16 load_k256_swiz(const _Float16 (&s_k)[32][256], int t, int kk) {
    const int u0 = (kk >> 3);
    const int sw = t & 7;
    const uint4 v0 = *reinterpret_cast<const uint4*>(&s_k[t][(u0 ^ sw) << 3]);
    const uint4 v1 = *reinterpret_cast<const uint4*>(&s_k[t][((u0 + 1) ^ sw) << 3]);
    Half16 f;
    __builtin_memcpy(&f, &v0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
    return f;
}

__device__ __forceinline__ Half16 load_k512_swiz(const _Float16 (&s_k)[16][512], int t, int kk) {
    const int u0 = (kk >> 3);
    const int sw = t & 7;
    const uint4 v0 = *reinterpret_cast<const uint4*>(&s_k[t][(u0 ^ sw) << 3]);
    const uint4 v1 = *reinterpret_cast<const uint4*>(&s_k[t][((u0 + 1) ^ sw) << 3]);
    Half16 f;
    __builtin_memcpy(&f, &v0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
    return f;
}

__device__ __forceinline__ Half16 load_vt32_swiz(const _Float16 (&s_vt)[256][32], int col, int q_base) {
    const int sw = ((col >> 1) & 7) ^ ((col >> 4) & 7);
    const auto* row = reinterpret_cast<const uint2*>(&s_vt[col][0]);
    const uint2 v0 = row[(q_base + 0) ^ sw];
    const uint2 v1 = row[(q_base + 1) ^ sw];
    const uint2 v2 = row[(q_base + 2) ^ sw];
    const uint2 v3 = row[(q_base + 3) ^ sw];
    Half16 f;
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 0,  &v0, 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 8,  &v1, 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v2, 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 24, &v3, 8);
    return f;
}

__device__ __forceinline__ Half16 load_vt16_swiz(const _Float16 (&s_vt)[512][16], int col) {
    const int sw = ((col >> 2) & 3) ^ ((col >> 4) & 3);
    const auto* row = reinterpret_cast<const uint2*>(&s_vt[col][0]);
    const uint2 v0 = row[0 ^ sw];
    const uint2 v1 = row[1 ^ sw];
    const uint2 v2 = row[2 ^ sw];
    const uint2 v3 = row[3 ^ sw];
    Half16 f;
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 0,  &v0, 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 8,  &v1, 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v2, 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 24, &v3, 8);
    return f;
}

// Fast RDNA3 DPP + ds_swizzle (Bitmode: bit15=0) reductions (0 slow ds_bpermute_b32).
__device__ __forceinline__ float dpp_xor1_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_xor2_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, true));
}
__device__ __forceinline__ float swiz_xor4_f32(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101f));
}
__device__ __forceinline__ float swiz_xor8_f32(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201f));
}
__device__ __forceinline__ float swiz_xor16_f32(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401f));
}

__device__ __forceinline__ float fast_half_wave_max_16(float v) {
    v = fmaxf(v, dpp_xor1_f32(v));
    v = fmaxf(v, dpp_xor2_f32(v));
    v = fmaxf(v, swiz_xor4_f32(v));
    v = fmaxf(v, swiz_xor8_f32(v));
    return v;
}

__device__ __forceinline__ float fast_half_wave_sum_16(float v) {
    v += dpp_xor1_f32(v);
    v += dpp_xor2_f32(v);
    v += swiz_xor4_f32(v);
    v += swiz_xor8_f32(v);
    return v;
}

__device__ __forceinline__ float fast_wave_max_32(float v) {
    v = fast_half_wave_max_16(v);
    v = fmaxf(v, swiz_xor16_f32(v));
    return v;
}

__device__ __forceinline__ float fast_wave_sum_32(float v) {
    v = fast_half_wave_sum_16(v);
    v += swiz_xor16_f32(v);
    return v;
}

#endif // G4_ATTN_26B_GFX11_ACTIVE

// ============================================================================
// 1. Cooperative Single-KV-Read Local SWA Verify & MTP Attention (D=256, NK=32, MAX_Q=16)
//    8 waves (256T): 4x2 split on (D_part, NK_half) for QK (q_reg[4]), 8-way D split (out_acc[2]) for PV!
//    Single-pass K & V burst loads, balanced NK=32 tile splits, 24.8 KB LDS, ~112 VGPRs -> 0 spills!
// ============================================================================
template<KvFormat Fmt, bool UseTreeMask>
__global__ __launch_bounds__(256)
void verify_attn_local_wmma_gfx11_kernel(const float* __restrict__ q,
                                         const unsigned char* __restrict__ ck,
                                         const unsigned char* __restrict__ cv,
                                         const uint32_t* __restrict__ d_pos,
                                         float* __restrict__ out_or_partials,
                                         int batch, int qh, int kvh, uint32_t capacity,
                                         uint32_t kv_begin, uint32_t window,
                                         bool ring, bool exclusive_kv_end,
                                         int splits,
                                         attn_common::Mask8 tree_mask,
                                         const uint16_t* __restrict__ d_tree_mask,
                                         const uint32_t* __restrict__ d_tree_kv_base) {
#if G4_ATTN_26B_GFX11_ACTIVE
    using namespace attn_common;
    constexpr int D = 256;
    constexpr int NK = 32;
    constexpr int MAX_Q = 16;

    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_w = lane >> 4;
    const int d_part = wave & 3;   // 0..3: D[d_part*64 .. d_part*64 + 63]
    const int n_half = wave >> 2;  // 0: K[0..15], 1: K[16..31]

    const int g = qh / kvh;
    const int total_q = batch * g;

    alignas(16) __shared__ union {
        _Float16 k[NK][D];      // 16,384 B
        _Float16 v_t[D][NK];    // 16,384 B
    } s_kv;
    alignas(16) __shared__ float s_scores[4][MAX_Q][NK]; // 8,192 B (s_scores[0][r][0]=alpha, s_scores[1][r]=_Float16 P)
    __shared__ float s_m[MAX_Q];
    __shared__ float s_l[MAX_Q];
    __shared__ uint32_t s_start[kMaxVerifyBatch26B];
    __shared__ uint32_t s_end[kMaxVerifyBatch26B];
    __shared__ uint16_t s_tmask[kMaxVerifyBatch26B];
    __shared__ uint8_t s_valid[kMaxVerifyBatch26B];
    __shared__ uint32_t s_union[3];

    if (tid < MAX_Q) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    if (tid == 0) {
        const uint32_t kv_base = d_tree_kv_base ? d_tree_kv_base[0] : d_pos[0];
        s_union[2] = kv_base;
        uint32_t u_s = 0xFFFFFFFFu, u_e = 0u;
        bool any_v = false;
        for (int b = 0; b < batch; ++b) {
            const uint32_t pos = exclusive_kv_end ? d_pos[0] : d_pos[b];
            s_tmask[b] = d_tree_mask ? d_tree_mask[b] : tree_mask.m[b];
            uint32_t sb = 0u, eb = 0u;
            bool vb = false;
            if constexpr (UseTreeMask) {
                vb = ring || (kv_base + uint32_t(batch) <= capacity);
                uint32_t ps = kv_begin;
                if (window > 0 && pos + 1u > window) {
                    const uint32_t ws = pos + 1u - window;
                    if (ws > ps) ps = ws;
                }
                sb = min(ps, kv_base);
                eb = kv_base;
            } else {
                vb = compute_kv_range(pos, kv_begin, window, capacity, ring, false,
                                      exclusive_kv_end, sb, eb);
            }
            s_valid[b] = vb ? 1u : 0u;
            s_start[b] = sb;
            s_end[b] = eb;
            if (vb) {
                any_v = true;
                if (sb < u_s) u_s = sb;
                if (eb > u_e) u_e = eb;
            }
        }
        if constexpr (UseTreeMask) {
            if (any_v) u_e = kv_base + uint32_t(batch);
        }
        s_union[0] = any_v ? u_s : 0u;
        s_union[1] = any_v ? u_e : 0u;
    }
    __syncthreads();

    const uint32_t union_start = s_union[0];
    const uint32_t union_end = s_union[1];
    const uint32_t kv_base_eff = s_union[2];
    const uint32_t total_keys = (union_end > union_start) ? (union_end - union_start) : 0u;
    // Balanced NK=32 tile-aligned split assignment eliminates per-CTA partial-tile slowdowns!
    const uint32_t total_tiles = (total_keys + uint32_t(NK - 1)) >> 5;
    const uint32_t u_splits = uint32_t(splits);
    const uint32_t base_tiles = total_tiles / u_splits;
    const uint32_t rem_tiles = total_tiles - base_tiles * u_splits;
    const uint32_t u_sp = uint32_t(sp);
    const uint32_t tile_start = u_sp * base_tiles + min(u_sp, rem_tiles);
    const uint32_t my_tiles = base_tiles + ((u_sp < rem_tiles) ? 1u : 0u);
    const uint32_t k0 = union_start + (tile_start << 5);
    const uint32_t k1 = (k0 < union_end) ? min(union_end, k0 + (my_tiles << 5)) : k0;

    if (k0 >= k1) {
        for (int q_idx = wave; q_idx < total_q; q_idx += 8) {
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            const float fill = vb ? 0.0f : NAN;
            if (splits == 1) {
                float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
                for (int d = lane; d < D; d += 32) dst[d] = fill;
            } else {
                float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                if (lane == 0) { part[0] = vb ? -INFINITY : NAN; part[1] = 0.0f; }
                for (int d = lane; d < D; d += 32) part[2 + d] = fill;
            }
        }
        return;
    }

    Half16 q_reg[4]{};
    if (l16 < total_q) {
        const int b = l16 / g;
        if (s_valid[b]) {
            const int gl = l16 - b * g;
            const float* qp = q + (size_t(b) * qh + kh * g + gl) * D + d_part * 64;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q_reg[kk] = load_f32_to_half16_gfx11(qp + kk * 16);
            }
        }
    }

    uint32_t common_start = 0u, common_end = 0xFFFFFFFFu;
    bool any_vc = false;
    for (int b = 0; b < batch; ++b) {
        if (s_valid[b]) {
            any_vc = true;
            if (s_start[b] > common_start) common_start = s_start[b];
            if (s_end[b] < common_end) common_end = s_end[b];
        }
    }
    if (!any_vc) { common_start = union_end; common_end = union_end; }

    const size_t kv_rb = kv_head_row_bytes(Fmt, D);
    const size_t kv_stride = size_t(kvh) * kv_rb;
    const int d_blk = lane;
    const int d0 = d_blk * 8;
    const int t_base = wave * 4;

    Float8 out_acc[2]{};

    for (uint32_t ptile = k0; ptile < k1; ptile += uint32_t(NK)) {
        const int tile_n = int(min(uint32_t(NK), k1 - ptile));
        const uint32_t slot0 = ring ? (ptile % capacity) : ptile;
        const bool fast_tile = (tile_n == NK) && (!ring || (slot0 + uint32_t(NK) <= capacity));

        // Step 1: Single-pass 8-wave burst load K[32][256] into swizzled LDS.
        if (fast_tile) {
            const unsigned char* kp = ck + (size_t(slot0 + uint32_t(t_base)) * kvh + kh) * kv_rb;
            RawVec8<Fmt> rk[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) rk[u] = load_kv_raw8<Fmt, D, true>(kp + size_t(u) * kv_stride, 0, d_blk);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = t_base + u;
                *reinterpret_cast<uint4*>(&s_kv.k[t][(d_blk ^ (t & 7)) << 3]) = pack_raw8_to_half8<Fmt>(rk[u]);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = t_base + u;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                if (t < tile_n) {
                    uint32_t rs = slot0 + uint32_t(t);
                    if (ring && rs >= capacity) rs -= capacity;
                    const unsigned char* kp = ck + (size_t(rs) * kvh + kh) * kv_rb;
                    kv = pack_raw8_to_half8<Fmt>(load_kv_raw8<Fmt, D, true>(kp, 0, d_blk));
                }
                *reinterpret_cast<uint4*>(&s_kv.k[t][(d_blk ^ (t & 7)) << 3]) = kv;
            }
        }
        __syncthreads();

        // Step 2: Parallel 4x2 (D_part x NK_half) QK WMMA (only 4 WMMAs/wave!).
        {
            const int k_base = d_part * 64;
            const int n_base = n_half * 16;
            Float8 qk{};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                qk = wmma_f16_gfx11(q_reg[kk], load_k256_swiz(s_kv.k, n_base + l16, k_base + kk * 16), qk);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = 2 * i + half_w;
                s_scores[d_part][row][n_base + l16] = qk[i];
            }
        }
        __syncthreads();

        // Step 3 (SIMULTANEOUS): Single-pass 8-wave burst load & transpose V + 8-wave DPP Softmax.
        {
            uint4 vr[4];
            if (fast_tile) {
                const unsigned char* vp = cv + (size_t(slot0 + uint32_t(t_base)) * kvh + kh) * kv_rb;
                RawVec8<Fmt> rv[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) rv[u] = load_kv_raw8<Fmt, D, true>(vp + size_t(u) * kv_stride, 0, d_blk);
                #pragma unroll
                for (int u = 0; u < 4; ++u) vr[u] = pack_raw8_to_half8<Fmt>(rv[u]);
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = t_base + u;
                    if (t < tile_n) {
                        uint32_t rs = slot0 + uint32_t(t);
                        if (ring && rs >= capacity) rs -= capacity;
                        const unsigned char* vp = cv + (size_t(rs) * kvh + kh) * kv_rb;
                        vr[u] = pack_raw8_to_half8<Fmt>(load_kv_raw8<Fmt, D, true>(vp, 0, d_blk));
                    } else {
                        vr[u] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            union { uint4 u; uint16_t h[8]; } a0{vr[0]}, a1{vr[1]}, a2{vr[2]}, a3{vr[3]};
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int col = d0 + c;
                const int sw = ((col >> 1) & 7) ^ ((col >> 4) & 7);
                uint2 pa;
                pa.x = uint32_t(a0.h[c]) | (uint32_t(a1.h[c]) << 16);
                pa.y = uint32_t(a2.h[c]) | (uint32_t(a3.h[c]) << 16);
                reinterpret_cast<uint2*>(&s_kv.v_t[col][0])[wave ^ sw] = pa;
            }
        }

        const bool fully_unmasked = (tile_n == NK) &&
                                    (ptile >= common_start) &&
                                    (ptile + uint32_t(NK) <= common_end) &&
                                    (!UseTreeMask || (ptile + uint32_t(NK) <= kv_base_eff));
        for (int row = wave; row < total_q; row += 8) {
            const int b = row / g;
            float sc = -INFINITY;
            if (lane < tile_n && s_valid[b]) {
                bool attend = true;
                if (!fully_unmasked) {
                    const uint32_t pk_t = ptile + uint32_t(lane);
                    if constexpr (UseTreeMask) {
                        if (pk_t >= kv_base_eff) {
                            const uint32_t j_node = pk_t - kv_base_eff;
                            attend = (j_node < uint32_t(batch)) && (((s_tmask[b] >> j_node) & 1u) != 0u);
                        } else {
                            attend = (pk_t >= s_start[b]);
                        }
                    } else {
                        attend = (pk_t >= s_start[b]) && (pk_t < s_end[b]);
                    }
                }
                if (attend) {
                    sc = (s_scores[0][row][lane] + s_scores[1][row][lane]) +
                         (s_scores[2][row][lane] + s_scores[3][row][lane]);
                }
            }
            __builtin_amdgcn_wave_barrier();
            const float m_tile_v = fast_wave_max_32(sc);
            const float m_old = s_m[row];
            const float l_old = s_l[row];
            auto* p_row = reinterpret_cast<_Float16*>(&s_scores[1][row][0]);
            if (m_tile_v > -INFINITY) {
                const float m_new = fmaxf(m_old, m_tile_v);
                const float alpha = (l_old > 0.0f) ? fast_expf(m_old - m_new) : 0.0f;
                const float prob = (sc > -INFINITY) ? fast_expf(sc - m_new) : 0.0f;
                p_row[lane] = static_cast<_Float16>(prob);
                const float l_tile = fast_wave_sum_32(prob);
                if (lane == 0) {
                    s_m[row] = m_new;
                    s_l[row] = l_old * alpha + l_tile;
                    s_scores[0][row][0] = alpha;
                }
            } else {
                p_row[lane] = static_cast<_Float16>(0.0f);
                if (lane == 0) s_scores[0][row][0] = 1.0f;
            }
        }
        for (int row = total_q + wave; row < MAX_Q; row += 8) {
            reinterpret_cast<_Float16*>(&s_scores[1][row][0])[lane] = static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        // Step 4: 8-way D-split PV WMMA (each wave owns 32 cols = only 2 Float8 accumulators!).
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = 2 * i + half_w;
                const float al = (row < total_q) ? s_scores[0][row][0] : 1.0f;
                out_acc[0][i] *= al;
                out_acc[1][i] *= al;
            }
            const auto* p_ptr = reinterpret_cast<const _Float16*>(&s_scores[1][l16][0]);
            const int d_base = wave * 32;
            {
                const Half16 p_frag = load_half16_u4(p_ptr);
                out_acc[0] = wmma_f16_gfx11(p_frag, load_vt32_swiz(s_kv.v_t, d_base + l16, 0), out_acc[0]);
                out_acc[1] = wmma_f16_gfx11(p_frag, load_vt32_swiz(s_kv.v_t, d_base + 16 + l16, 0), out_acc[1]);
            }
            {
                const Half16 p_frag = load_half16_u4(p_ptr + 16);
                out_acc[0] = wmma_f16_gfx11(p_frag, load_vt32_swiz(s_kv.v_t, d_base + l16, 4), out_acc[0]);
                out_acc[1] = wmma_f16_gfx11(p_frag, load_vt32_swiz(s_kv.v_t, d_base + 16 + l16, 4), out_acc[1]);
            }
        }
        __syncthreads();
    }

    // Epilogue: 8 waves write their 32-col D slices.
    {
        const int d_base = wave * 32;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_idx = 2 * i + half_w;
            if (q_idx >= total_q) continue;
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            if (splits == 1) {
                float* dst = out_or_partials + (size_t(b) * qh + q_head) * D + d_base + l16;
                if (!vb) {
                    dst[0] = NAN;
                    dst[16] = NAN;
                } else {
                    const float l_fin = s_l[q_idx];
                    const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
                    dst[0]  = out_acc[0][i] * inv_l;
                    dst[16] = out_acc[1][i] * inv_l;
                }
            } else {
                float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                if (wave == 0 && l16 == 0) {
                    if (!vb) { part[0] = NAN; part[1] = 0.0f; }
                    else {
                        const float l_fin = s_l[q_idx];
                        part[0] = (l_fin > 0.0f) ? s_m[q_idx] : -INFINITY;
                        part[1] = l_fin;
                    }
                }
                float* dst = part + 2 + d_base + l16;
                dst[0]  = vb ? out_acc[0][i] : NAN;
                dst[16] = vb ? out_acc[1][i] : NAN;
            }
        }
    }
#else
    (void)q; (void)ck; (void)cv; (void)d_pos; (void)out_or_partials;
    (void)batch; (void)qh; (void)kvh; (void)capacity; (void)kv_begin;
    (void)window; (void)ring; (void)exclusive_kv_end; (void)splits;
    (void)tree_mask; (void)d_tree_mask; (void)d_tree_kv_base;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

// ============================================================================
// 2. Cooperative Single-KV-Read Global Dual-KV Verify & MTP Attention (D=512, NK=16)
//    Reads 26B's separate cache_k and cache_v directly (zero un-RoPE / inv_w_k_norm!).
//      - MaxQ=32 (B=2..4, G=8): 256T (2x4), Q in VGPRs, 20.9 KB LDS -> 6 CTAs/WGP, 0 spills!
//      - MaxQ=64 (B=5..8, G=8): 256T (4x2), 1-pass,     25.2 KB LDS -> 4-5 CTAs/WGP, 0 spills!
// ============================================================================
template<KvFormat Fmt, bool UseTreeMask, int MaxQ>
__global__ __launch_bounds__(256)
void verify_attn_global_wmma_gfx11_kernel(const float* __restrict__ q,
                                          const unsigned char* __restrict__ ck,
                                          const unsigned char* __restrict__ cv,
                                          const uint32_t* __restrict__ d_pos,
                                          float* __restrict__ out_or_partials,
                                          int batch, int qh, int kvh, uint32_t capacity,
                                          uint32_t kv_begin, bool exclusive_kv_end,
                                          int splits,
                                          const int32_t* __restrict__ page_table,
                                          uint32_t page_table_stride, uint32_t session,
                                          attn_common::Mask8 tree_mask,
                                          const uint16_t* __restrict__ d_tree_mask,
                                          const uint32_t* __restrict__ d_tree_kv_base) {
#if G4_ATTN_26B_GFX11_ACTIVE
    using namespace attn_common;
    static_assert(MaxQ == 32 || MaxQ == 64, "MaxQ must be 32 or 64");
    constexpr int D = 512;
    constexpr int NK = 16;
    constexpr bool kIsQInReg = (MaxQ == 32);
    constexpr int kOutTiles = kIsQInReg ? 8 : 16;

    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_w = lane >> 4;
    const int g = qh / kvh;
    const int total_q = batch * g;
    const int m_tile = kIsQInReg ? (wave >> 2) : (wave >> 1);
    const int d_part = kIsQInReg ? (wave & 3)  : (wave & 1);
    const int m_base = m_tile * 16;
    const bool wave_has_q = (m_base < total_q);

    alignas(16) __shared__ union {
        _Float16 k[NK][D];      // 16,384 B (XOR-swizzled uint4)
        _Float16 v_t[D][NK];    // 16,384 B (XOR-swizzled uint2)
    } s_kv;
    alignas(16) __shared__ float s_scores0[MaxQ][NK];
    alignas(16) __shared__ float s_scores1[MaxQ][NK];
    __shared__ float s_m[MaxQ];
    __shared__ float s_l[MaxQ];
    __shared__ uint32_t s_start[kMaxVerifyBatch26B];
    __shared__ uint32_t s_end[kMaxVerifyBatch26B];
    __shared__ uint16_t s_tmask[kMaxVerifyBatch26B];
    __shared__ uint8_t s_valid[kMaxVerifyBatch26B];
    __shared__ uint32_t s_union[3];

    if (tid < MaxQ) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    if (tid == 0) {
        const uint32_t kv_base = d_tree_kv_base ? d_tree_kv_base[0] : d_pos[0];
        s_union[2] = kv_base;
        uint32_t u_s = 0xFFFFFFFFu, u_e = 0u;
        bool any_v = false;
        for (int b = 0; b < batch; ++b) {
            const uint32_t pos = exclusive_kv_end ? d_pos[0] : d_pos[b];
            s_tmask[b] = d_tree_mask ? d_tree_mask[b] : tree_mask.m[b];
            uint32_t sb = 0u, eb = 0u;
            bool vb = false;
            if constexpr (UseTreeMask) {
                vb = (page_table != nullptr) || (kv_base + uint32_t(batch) <= capacity);
                sb = min(kv_begin, kv_base);
                eb = kv_base;
            } else {
                vb = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                      page_table != nullptr, exclusive_kv_end, sb, eb);
            }
            s_valid[b] = vb ? 1u : 0u;
            s_start[b] = sb;
            s_end[b] = eb;
            if (vb) {
                any_v = true;
                if (sb < u_s) u_s = sb;
                if (eb > u_e) u_e = eb;
            }
        }
        if constexpr (UseTreeMask) {
            if (any_v) u_e = kv_base + uint32_t(batch);
        }
        s_union[0] = any_v ? u_s : 0u;
        s_union[1] = any_v ? u_e : 0u;
    }
    __syncthreads();

    const uint32_t union_start = s_union[0];
    const uint32_t union_end = s_union[1];
    const uint32_t kv_base_eff = s_union[2];
    const uint32_t total_keys = (union_end > union_start) ? (union_end - union_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = union_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < union_end) ? min(union_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        for (int q_idx = wave; q_idx < total_q; q_idx += 8) {
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            const float fill = vb ? 0.0f : NAN;
            if (splits == 1) {
                float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
                for (int d = lane; d < D; d += 32) dst[d] = fill;
            } else {
                float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                if (lane == 0) { part[0] = vb ? -INFINITY : NAN; part[1] = 0.0f; }
                for (int d = lane; d < D; d += 32) part[2 + d] = fill;
            }
        }
        return;
    }

    const int q_row_my = m_base + l16;
    const int q_b_my = q_row_my / g;
    const bool q_row_valid = (q_row_my < total_q) && (s_valid[q_b_my] != 0u);
    const float* q_row_ptr = q_row_valid
        ? (q + (size_t(q_b_my) * qh + kh * g + (q_row_my - q_b_my * g)) * D)
        : nullptr;

    Half16 q_reg[kIsQInReg ? 8 : 1]{};
    if constexpr (kIsQInReg) {
        if (q_row_ptr) {
            const float* qp = q_row_ptr + d_part * 128;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                q_reg[kk] = load_f32_to_half16_gfx11(qp + kk * 16);
            }
        }
    }

    uint32_t common_start = 0u, common_end = 0xFFFFFFFFu;
    bool any_vc = false;
    for (int b = 0; b < batch; ++b) {
        if (s_valid[b]) {
            any_vc = true;
            if (s_start[b] > common_start) common_start = s_start[b];
            if (s_end[b] < common_end) common_end = s_end[b];
        }
    }
    if (!any_vc) { common_start = union_end; common_end = union_end; }

    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(session) * page_table_stride)
        : nullptr;
    const size_t kv_rb = kv_head_row_bytes(Fmt, D);
    const size_t kv_stride = size_t(kvh) * kv_rb;

    const int t_grp = tid >> 6;          // 0..3 (4 tokens/group)
    const int half_ld = ((tid >> 5) & 1) * 256;
    const int lane_ld = tid & 31;
    const int d0_ld = half_ld + lane_ld * 8;
    const int u_ld = d0_ld >> 3;         // 0..63
    const int hw_id = wave * 2 + half_w; // 0..15

    Float8 out_acc[kOutTiles]{};

    uint32_t p = k0;
    while (p < k1) {
        uint32_t chunk_end = min(k1, (p & ~63u) + 64u);
        const uint32_t phys_start = pt
            ? ((uint32_t(pt[p >> kKvPageShift]) << kKvPageShift) | (p & kKvPageMask))
            : p;
        const unsigned char* ck_chunk = ck + (size_t(phys_start) * kvh + kh) * kv_rb;
        const unsigned char* cv_chunk = cv + (size_t(phys_start) * kvh + kh) * kv_rb;

        for (uint32_t ptile = p; ptile < chunk_end; ptile += uint32_t(NK)) {
            const int tile_n = int(min(uint32_t(NK), chunk_end - ptile));
            const int t_base = t_grp * 4;

            // Step 1: Burst load K[16][512] into swizzled LDS.
            if (tile_n == NK) {
                const unsigned char* kp = ck_chunk + size_t((ptile - p) + uint32_t(t_base)) * kv_stride;
                RawVec8<Fmt> rk[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) rk[u] = load_kv_raw8<Fmt, D, true>(kp + size_t(u) * kv_stride, half_ld, lane_ld);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = t_base + u;
                    *reinterpret_cast<uint4*>(&s_kv.k[t][(u_ld ^ (t & 7)) << 3]) = pack_raw8_to_half8<Fmt>(rk[u]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = t_base + u;
                    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                    if (t < tile_n) {
                        const unsigned char* kp = ck_chunk + size_t((ptile - p) + uint32_t(t)) * kv_stride;
                        kv = pack_raw8_to_half8<Fmt>(load_kv_raw8<Fmt, D, true>(kp, half_ld, lane_ld));
                    }
                    *reinterpret_cast<uint4*>(&s_kv.k[t][(u_ld ^ (t & 7)) << 3]) = kv;
                }
            }
            __syncthreads();

            // Step 2: 1-pass QK WMMA (0 spills!).
            if constexpr (kIsQInReg) {
                Float8 qk{};
                if (wave_has_q) {
                    const int k_base = d_part * 128;
                    #pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        qk = wmma_f16_gfx11(q_reg[kk], load_k512_swiz(s_kv.k, l16, k_base + kk * 16), qk);
                        if ((kk & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                    }
                    if (d_part < 2) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int row = m_base + 2 * i + half_w;
                            if (d_part == 0) s_scores0[row][l16] = qk[i];
                            else             s_scores1[row][l16] = qk[i];
                        }
                    }
                }
                __syncthreads();
                if (wave_has_q && d_part >= 2) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = m_base + 2 * i + half_w;
                        if (d_part == 2) s_scores0[row][l16] += qk[i];
                        else             s_scores1[row][l16] += qk[i];
                    }
                }
                __syncthreads();
            } else {
                Float8 qk{};
                if (wave_has_q) {
                    const int k_base = d_part * 256;
                    #pragma unroll 2
                    for (int kk = 0; kk < 16; ++kk) {
                        Half16 af{};
                        if (q_row_ptr) {
                            af = load_f32_to_half16_gfx11(q_row_ptr + k_base + kk * 16);
                        }
                        qk = wmma_f16_gfx11(af, load_k512_swiz(s_kv.k, l16, k_base + kk * 16), qk);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = m_base + 2 * i + half_w;
                        if (d_part == 0) s_scores0[row][l16] = qk[i];
                        else             s_scores1[row][l16] = qk[i];
                    }
                }
                __syncthreads();
            }

            // Step 3 (SIMULTANEOUS): Burst load & transpose V[16][512] -> s_kv.v_t + 16-lane DPP Softmax.
            {
                uint4 vr[4];
                if (tile_n == NK) {
                    const unsigned char* vp = cv_chunk + size_t((ptile - p) + uint32_t(t_base)) * kv_stride;
                    RawVec8<Fmt> rv[4];
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) rv[u] = load_kv_raw8<Fmt, D, true>(vp + size_t(u) * kv_stride, half_ld, lane_ld);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) vr[u] = pack_raw8_to_half8<Fmt>(rv[u]);
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int t = t_base + u;
                        if (t < tile_n) {
                            const unsigned char* vp = cv_chunk + size_t((ptile - p) + uint32_t(t)) * kv_stride;
                            vr[u] = pack_raw8_to_half8<Fmt>(load_kv_raw8<Fmt, D, true>(vp, half_ld, lane_ld));
                        } else {
                            vr[u] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                union { uint4 u; uint16_t h[8]; } a0{vr[0]}, a1{vr[1]}, a2{vr[2]}, a3{vr[3]};
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = d0_ld + c;
                    const int sw = ((col >> 2) & 3) ^ ((col >> 4) & 3);
                    uint2 pa;
                    pa.x = uint32_t(a0.h[c]) | (uint32_t(a1.h[c]) << 16);
                    pa.y = uint32_t(a2.h[c]) | (uint32_t(a3.h[c]) << 16);
                    reinterpret_cast<uint2*>(&s_kv.v_t[col][0])[t_grp ^ sw] = pa;
                }
            }

            const bool fully_unmasked = (tile_n == NK) &&
                                        (ptile >= common_start) &&
                                        (ptile + uint32_t(NK) <= common_end) &&
                                        (!UseTreeMask || (ptile + uint32_t(NK) <= kv_base_eff));
            for (int row = hw_id; row < total_q; row += 16) {
                const int b = row / g;
                float sc = -INFINITY;
                if (l16 < tile_n && s_valid[b]) {
                    bool attend = true;
                    if (!fully_unmasked) {
                        const uint32_t pk_t = ptile + uint32_t(l16);
                        if constexpr (UseTreeMask) {
                            if (pk_t >= kv_base_eff) {
                                const uint32_t j_node = pk_t - kv_base_eff;
                                attend = (j_node < uint32_t(batch)) && (((s_tmask[b] >> j_node) & 1u) != 0u);
                            } else {
                                attend = (pk_t >= s_start[b]);
                            }
                        } else {
                            attend = (pk_t >= s_start[b]) && (pk_t < s_end[b]);
                        }
                    }
                    if (attend) sc = s_scores0[row][l16] + s_scores1[row][l16];
                }
                __builtin_amdgcn_wave_barrier();
                const float m_tile_v = fast_half_wave_max_16(sc);
                const float m_old = s_m[row];
                const float l_old = s_l[row];
                auto* p_row = reinterpret_cast<_Float16*>(&s_scores1[row][0]);
                if (m_tile_v > -INFINITY) {
                    const float m_new = fmaxf(m_old, m_tile_v);
                    const float alpha = (l_old > 0.0f) ? fast_expf(m_old - m_new) : 0.0f;
                    const float prob = (sc > -INFINITY) ? fast_expf(sc - m_new) : 0.0f;
                    p_row[l16] = static_cast<_Float16>(prob);
                    const float l_tile = fast_half_wave_sum_16(prob);
                    if (l16 == 0) {
                        s_m[row] = m_new;
                        s_l[row] = l_old * alpha + l_tile;
                        s_scores0[row][0] = alpha;
                    }
                } else {
                    p_row[l16] = static_cast<_Float16>(0.0f);
                    if (l16 == 0) s_scores0[row][0] = 1.0f;
                }
            }
            for (int row = total_q + hw_id; row < ((total_q + 15) & ~15); row += 16) {
                reinterpret_cast<_Float16*>(&s_scores1[row][0])[l16] = static_cast<_Float16>(0.0f);
            }
            __syncthreads();

            // Step 4: PV WMMA (0 spills!).
            if (wave_has_q) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + 2 * i + half_w;
                    const float al = (row < total_q) ? s_scores0[row][0] : 1.0f;
                    #pragma unroll
                    for (int dt = 0; dt < kOutTiles; ++dt) out_acc[dt][i] *= al;
                }
                const auto* p_ptr = reinterpret_cast<const _Float16*>(&s_scores1[m_base + l16][0]);
                const Half16 p_frag = load_half16_u4(p_ptr);
                const int d_base = d_part * (kIsQInReg ? 128 : 256);
                #pragma unroll
                for (int dt = 0; dt < kOutTiles; ++dt) {
                    out_acc[dt] = wmma_f16_gfx11(p_frag, load_vt16_swiz(s_kv.v_t, d_base + dt * 16 + l16), out_acc[dt]);
                    if ((dt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }
        p = chunk_end;
    }

    // Epilogue
    if (wave_has_q) {
        const int d_base = d_part * (kIsQInReg ? 128 : 256);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_idx = m_base + 2 * i + half_w;
            if (q_idx >= total_q) continue;
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            if (splits == 1) {
                float* dst = out_or_partials + (size_t(b) * qh + q_head) * D + d_base + l16;
                if (!vb) {
                    #pragma unroll
                    for (int dt = 0; dt < kOutTiles; ++dt) dst[dt * 16] = NAN;
                } else {
                    const float l_fin = s_l[q_idx];
                    const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
                    #pragma unroll
                    for (int dt = 0; dt < kOutTiles; ++dt) dst[dt * 16] = out_acc[dt][i] * inv_l;
                }
            } else {
                float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                if (d_part == 0 && l16 == 0) {
                    if (!vb) { part[0] = NAN; part[1] = 0.0f; }
                    else {
                        const float l_fin = s_l[q_idx];
                        part[0] = (l_fin > 0.0f) ? s_m[q_idx] : -INFINITY;
                        part[1] = l_fin;
                    }
                }
                float* dst = part + 2 + d_base + l16;
                #pragma unroll
                for (int dt = 0; dt < kOutTiles; ++dt) dst[dt * 16] = vb ? out_acc[dt][i] : NAN;
            }
        }
    }
#else
    (void)q; (void)ck; (void)cv; (void)d_pos; (void)out_or_partials;
    (void)batch; (void)qh; (void)kvh; (void)capacity; (void)kv_begin;
    (void)exclusive_kv_end; (void)splits; (void)page_table;
    (void)page_table_stride; (void)session; (void)tree_mask;
    (void)d_tree_mask; (void)d_tree_kv_base;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

} // namespace g4::gpu::m26b::arch_gfx11
