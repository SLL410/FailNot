#pragma once

#include "g4/gpu_arch.hpp"
#include "g4/kv_format.hpp"
#include "g4/models/gemma4_31b_kernels.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

// Dedicated RDNA3 (gfx11 / gfx1100 wave32, 16-elem Half16 w32) Gemma 4 31B WMMA Attention kernels:
//   1. Fused FlashAttention-2 Prefill Local SWA (D=256, NK=32, BM=64, 256T, 32 KB LDS, Q in VGPRs, 0 spills)
//   2. Fused FlashAttention-2 Prefill Global k_eq_v (D=512, NK=32, BM=64, 256T, 4x2, 2x Q reuse, swizzled V_T, 0 spills)
//   3. Cooperative LDS+WMMA Local SWA Verify (D=256, NK=32, B=2..16, 128T, 21.0 KB LDS -> 6 CTAs/WGP = 288 CTAs, 0 spills!)
//   4. Global k_eq_v Verify wmma_nk16 (D=512, NK=16, 0 spills):
//      - MaxQ=32  (B=2..4):  256T (2x4), 25.6 KB LDS -> 3-4 CTAs/WGP, Q in VGPRs!
//      - MaxQ=64  (B=5..8):  256T (4x2), 29.8 KB LDS -> 3 CTAs/WGP (144 CTAs), 1-pass, swizzled V_T!
//      - MaxQ=128 (B=9..16): 512T (8x2), 38.6 KB LDS -> 1-pass, strictly 1x KV HBM read, swizzled V_T!
// Strictly isolated from gfx12; fail-closed (#else __builtin_trap()) on non-gfx11 device compiles.
// All QH, KVH, G=QH/KVH are runtime-parameterized for multi-GPU TP=2/TP=4 head sharding.
namespace g4::gpu::m31b::arch_gfx11 {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__GFX11__)) && \
    (!defined(__AMDGCN_WAVEFRONT_SIZE) || (__AMDGCN_WAVEFRONT_SIZE == 32))
#define G4_ATTN_31B_GFX11_ACTIVE 1
#else
#define G4_ATTN_31B_GFX11_ACTIVE 0
#endif

#if G4_ATTN_31B_GFX11_ACTIVE

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float    __attribute__((ext_vector_type(8)));

static constexpr float kLog2E = 1.4426950408889634074f;

__device__ __forceinline__ float fast_expf(float x) {
    return exp2f(x * kLog2E);
}

__device__ __forceinline__ Float8 wmma_f16_gfx11(Half16 a, Half16 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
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

template<int D>
__device__ __forceinline__ Half16 load_vt32_swiz(const _Float16 (&s_vt)[D][32], int col, int q_base) {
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

// Fast RDNA3 DPP + ds_swizzle (Bitmode: bit15=0) reductions (0 slow ds_bpermute_b32!).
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

#endif // G4_ATTN_31B_GFX11_ACTIVE

// ============================================================================
// 1. Fused FlashAttention-2 Prefill Local SWA (D=256, NK=32, BM=64, 8 waves)
//    32,768 B LDS exact, Q in VGPRs, DPP softmax, 0 spills! (847 ms / 50L @ 15K)
// ============================================================================
template<KvFormat Fmt>
__global__ __launch_bounds__(256)
void fa2_prefill_local_gfx11_kernel(const _Float16* __restrict__ q_h,
                                    const unsigned char* __restrict__ ck,
                                    const unsigned char* __restrict__ cv,
                                    const unsigned char* __restrict__ sk,
                                    const unsigned char* __restrict__ sv,
                                    uint32_t stage_begin, uint32_t stage_count,
                                    float* __restrict__ out,
                                    int N, int kvh, int group_size,
                                    uint32_t start_position, uint32_t kv_begin, uint32_t kv_end,
                                    uint32_t capacity, uint32_t window, bool ring, bool /*aligned16*/) {
#if G4_ATTN_31B_GFX11_ACTIVE
    using namespace attn_common;
    constexpr int D = 256;
    constexpr int NK = 32;
    constexpr int BM = 64;

    const int m_blk = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_w = lane >> 4;
    const int m_tile = wave >> 1;
    const int d_half = wave & 1;

    const int total_q = N * group_size;
    const int qh = kvh * group_size;
    const int r_first = m_blk * BM;
    if (r_first >= total_q) return;
    const int r_last = min(total_q - 1, r_first + BM - 1);
    const int n_first = r_first / group_size;
    const int n_last = r_last / group_size;

    const uint32_t q_pos_first = start_position + uint32_t(n_first);
    const uint32_t q_pos_last = start_position + uint32_t(n_last);
    uint32_t cta_kv_lo = kv_begin;
    if (window > 0 && q_pos_first + 1u > window) {
        cta_kv_lo = max(cta_kv_lo, q_pos_first + 1u - window);
    }
    const uint32_t cta_kv_hi = min(kv_end, q_pos_last + 1u);

    if (cta_kv_lo >= cta_kv_hi) {
        for (int r = r_first + wave; r <= r_last; r += 8) {
            const int n = r / group_size;
            const int gl = r - n * group_size;
            float* dst = out + (size_t(n) * qh + (kh * group_size + gl)) * D;
            for (int d = lane; d < D; d += 32) dst[d] = 0.0f;
        }
        return;
    }

    alignas(16) __shared__ union {
        _Float16 k[NK][D];
        _Float16 v_t[D][NK];
    } s_kv;
    alignas(16) __shared__ float s_scores0[BM][NK];
    alignas(16) __shared__ float s_scores1[BM][NK];

    const int m_base = r_first + m_tile * 16;
    const bool wave_has_q = (m_base < total_q);

    Half16 q_reg[8]{};
    if (wave_has_q) {
        const int q_row = m_base + l16;
        if (q_row < total_q) {
            const _Float16* q_ptr = q_h + (size_t(kh) * total_q + q_row) * D + d_half * 128;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) q_reg[kk] = load_half16_u4(q_ptr + kk * 16);
        }
    }

    const int active_rows = r_last - r_first + 1;
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int r_idx = 0; r_idx < 8; ++r_idx) {
        m_row[r_idx] = -INFINITY;
        l_row[r_idx] = 0.0f;
    }
    uint32_t max_allow_begin = kv_begin;
    if (window > 0 && q_pos_last + 1u > window) {
        max_allow_begin = max(max_allow_begin, q_pos_last + 1u - window);
    }
    const uint32_t min_allow_end = min(kv_end, q_pos_first + 1u);

    const size_t kv_rb = kv_head_row_bytes(Fmt, D);
    const size_t kv_stride = size_t(kvh) * kv_rb;
    const int t4_base = wave * 4;
    const int d_blk = lane;
    const int d0 = d_blk * 8;
    const bool has_stage = (sk != nullptr && sv != nullptr && stage_count > 0u);
    const uint32_t stage_end = stage_begin + stage_count;

    auto load_kv_tok = [&](const unsigned char* cache_base, const unsigned char* stage_base,
                           uint32_t pos, uint32_t ring_slot) -> uint4 {
        const bool use_stage = has_stage && (pos >= stage_begin) && (pos < stage_end);
        const uint32_t slot = use_stage ? (pos - stage_begin) : ring_slot;
        const unsigned char* row = (use_stage ? stage_base : cache_base) + size_t(slot) * kv_stride + size_t(kh) * kv_rb;
        return pack_raw8_to_half8<Fmt>(load_kv_raw8<Fmt, D, true>(row, 0, d_blk));
    };

    Float8 out_acc[8]{};

    for (uint32_t t0 = cta_kv_lo; t0 < cta_kv_hi; t0 += uint32_t(NK)) {
        const int tile_n = int(min(uint32_t(NK), cta_kv_hi - t0));
        const uint32_t slot0 = ring ? (t0 % capacity) : t0;
        const bool fast_tile = (tile_n == NK) && (!ring || (slot0 + uint32_t(NK) <= capacity)) &&
                               (!has_stage || (t0 + uint32_t(NK) <= stage_begin) || (t0 >= stage_end));

        if (fast_tile) {
            const unsigned char* k_base_ptr = ck + (size_t(slot0 + uint32_t(t4_base)) * kvh + kh) * kv_rb;
            RawVec8<Fmt> rk[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) rk[u] = load_kv_raw8<Fmt, D, true>(k_base_ptr + size_t(u) * kv_stride, 0, d_blk);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = t4_base + u;
                *reinterpret_cast<uint4*>(&s_kv.k[t][(d_blk ^ (t & 7)) << 3]) = pack_raw8_to_half8<Fmt>(rk[u]);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = t4_base + u;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                if (t < tile_n) {
                    uint32_t rs = slot0 + uint32_t(t);
                    if (ring && rs >= capacity) rs -= capacity;
                    kv = load_kv_tok(ck, sk, t0 + uint32_t(t), rs);
                }
                *reinterpret_cast<uint4*>(&s_kv.k[t][(d_blk ^ (t & 7)) << 3]) = kv;
            }
        }
        __syncthreads();

        if (wave_has_q) {
            const int k_base = d_half * 128;
            {
                Float8 qk{};
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    qk = wmma_f16_gfx11(q_reg[kk], load_k256_swiz(s_kv.k, l16, k_base + kk * 16), qk);
                    if ((kk & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_tile * 16 + 2 * i + half_w;
                    if (d_half == 0) s_scores0[row][l16] = qk[i];
                    else             s_scores1[row][l16] = qk[i];
                }
            }
            {
                Float8 qk{};
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    qk = wmma_f16_gfx11(q_reg[kk], load_k256_swiz(s_kv.k, 16 + l16, k_base + kk * 16), qk);
                    if ((kk & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_tile * 16 + 2 * i + half_w;
                    if (d_half == 0) s_scores0[row][16 + l16] = qk[i];
                    else             s_scores1[row][16 + l16] = qk[i];
                }
            }
        }
        uint4 v_reg[4];
        if (fast_tile) {
            const unsigned char* v_base_ptr = cv + (size_t(slot0 + uint32_t(t4_base)) * kvh + kh) * kv_rb;
            RawVec8<Fmt> rv[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) rv[u] = load_kv_raw8<Fmt, D, true>(v_base_ptr + size_t(u) * kv_stride, 0, d_blk);
            #pragma unroll
            for (int u = 0; u < 4; ++u) v_reg[u] = pack_raw8_to_half8<Fmt>(rv[u]);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = t4_base + u;
                if (t < tile_n) {
                    uint32_t rs = slot0 + uint32_t(t);
                    if (ring && rs >= capacity) rs -= capacity;
                    v_reg[u] = load_kv_tok(cv, sv, t0 + uint32_t(t), rs);
                } else {
                    v_reg[u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        {
            union { uint4 u; uint16_t h[8]; } p0{v_reg[0]}, p1{v_reg[1]}, p2{v_reg[2]}, p3{v_reg[3]};
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int col = d0 + c;
                const int q_swiz = wave ^ ((col >> 1) & 7) ^ ((col >> 4) & 7);
                uint2 pack4;
                pack4.x = uint32_t(p0.h[c]) | (uint32_t(p1.h[c]) << 16);
                pack4.y = uint32_t(p2.h[c]) | (uint32_t(p3.h[c]) << 16);
                reinterpret_cast<uint2*>(&s_kv.v_t[col][0])[q_swiz] = pack4;
            }
        }

        const bool fully_unmasked = (tile_n == NK) && (t0 >= max_allow_begin) && (t0 + uint32_t(NK) <= min_allow_end);
        const uint32_t k_pos = t0 + uint32_t(lane);
        #pragma unroll
        for (int r_idx = 0; r_idx < 8; ++r_idx) {
            const int row = r_idx * 8 + wave;
            float sc = -INFINITY;
            if (row < active_rows && lane < tile_n) {
                bool ok = fully_unmasked;
                if (!ok) {
                    const uint32_t q_pos = start_position + uint32_t((r_first + row) / group_size);
                    const uint32_t lo = (window > 0 && q_pos + 1u > window) ? max(kv_begin, q_pos + 1u - window) : kv_begin;
                    const uint32_t hi = min(kv_end, q_pos + 1u);
                    ok = (k_pos >= lo && k_pos < hi);
                }
                if (ok) sc = s_scores0[row][lane] + s_scores1[row][lane];
            }
            __builtin_amdgcn_wave_barrier();
            const float m_tile_v = fast_wave_max_32(sc);
            auto* p_row = reinterpret_cast<_Float16*>(&s_scores1[row][0]);
            if (m_tile_v > -INFINITY) {
                const float m_old = m_row[r_idx];
                const float m_new = fmaxf(m_old, m_tile_v);
                const float alpha = (l_row[r_idx] > 0.0f) ? fast_expf(m_old - m_new) : 0.0f;
                const float prob = (sc > -INFINITY) ? fast_expf(sc - m_new) : 0.0f;
                p_row[lane] = static_cast<_Float16>(prob);
                const float l_tile = fast_wave_sum_32(prob);
                m_row[r_idx] = m_new;
                l_row[r_idx] = l_row[r_idx] * alpha + l_tile;
                if (lane == 0) s_scores0[row][0] = alpha;
            } else {
                p_row[lane] = static_cast<_Float16>(0.0f);
                if (lane == 0) s_scores0[row][0] = 1.0f;
            }
        }
        __syncthreads();

        if (wave_has_q) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float al = s_scores0[m_tile * 16 + 2 * i + half_w][0];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) out_acc[dt][i] *= al;
            }
            const auto* p_ptr = reinterpret_cast<const _Float16*>(&s_scores1[m_tile * 16 + l16][0]);
            const int d_base = d_half * 128;
            {
                const Half16 p_frag = load_half16_u4(p_ptr);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_acc[dt] = wmma_f16_gfx11(p_frag, load_vt32_swiz(s_kv.v_t, d_base + dt * 16 + l16, 0), out_acc[dt]);
                    if ((dt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
            {
                const Half16 p_frag = load_half16_u4(p_ptr + 16);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_acc[dt] = wmma_f16_gfx11(p_frag, load_vt32_swiz(s_kv.v_t, d_base + dt * 16 + l16, 4), out_acc[dt]);
                    if ((dt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int r_idx = 0; r_idx < 8; ++r_idx) s_scores0[r_idx * 8 + wave][0] = l_row[r_idx];
    }
    __syncthreads();

    if (wave_has_q) {
        const int d_base = d_half * 128;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row_loc = m_tile * 16 + 2 * i + half_w;
            const int r = r_first + row_loc;
            if (r >= total_q) continue;
            const int n = r / group_size;
            const int gl = r - n * group_size;
            const float l_fin = s_scores0[row_loc][0];
            const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
            float* dst = out + (size_t(n) * qh + (kh * group_size + gl)) * D + d_base + l16;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) dst[dt * 16] = out_acc[dt][i] * inv_l;
        }
    }
#else
    (void)q_h; (void)ck; (void)cv; (void)sk; (void)sv;
    (void)stage_begin; (void)stage_count; (void)out;
    (void)N; (void)kvh; (void)group_size; (void)start_position;
    (void)kv_begin; (void)kv_end; (void)capacity; (void)window;
    (void)ring;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

// ============================================================================
// 2. Fused FlashAttention-2 Prefill Global k_eq_v (D=512, NK=32, BM=64, 8 waves = 256T)
//    4 M-tiles x 2 D-halves -> 2 CTAs/WGP = 96 CTAs (2x higher occupancy than 512T!),
//    2x Q reuse across t=0..15 & t=16..31, transposed XOR-swizzled s_V_T[512][32]
//    aliased onto s_S+s_krot (0 extra LDS!), DPP softmax, 0 spills!
// ============================================================================
template<KvFormat SFmt>
__global__ __launch_bounds__(256)
void fa2_prefill_global_keqv_gfx11_kernel(const _Float16* __restrict__ q_eff,
                                          const unsigned char* __restrict__ c_s,
                                          const float* __restrict__ w_k_norm,
                                          const float* __restrict__ rope_freqs,
                                          const int32_t* __restrict__ page_table,
                                          float* __restrict__ out,
                                          int N, int kvh, int group_size,
                                          uint32_t start_position, uint32_t kv_begin, uint32_t kv_end,
                                          bool /*aligned16*/) {
#if G4_ATTN_31B_GFX11_ACTIVE
    using namespace attn_common;
    constexpr int D = 512;
    constexpr int BM = 64;

    // Reverse M-block order: longest causal rows launch first so tail CUs don't stall!
    const int m_blk = (int(gridDim.x) - 1) - int(blockIdx.x);
    const int kh = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int l16 = lane & 15;   // 0..15
    const int half_w = lane >> 4;// 0 or 1
    const int m_tile = wave >> 1;// 0..3
    const int d_half = wave & 1; // 0 or 1

    const int total_q = N * group_size;
    const int qh = kvh * group_size;
    const int r_first = m_blk * BM;
    if (r_first >= total_q) return;
    const int r_last = min(total_q - 1, r_first + BM - 1);
    const int n_first = r_first / group_size;
    const int n_last = r_last / group_size;

    const uint32_t cta_kv_lo = kv_begin;
    const uint32_t cta_kv_hi = min(kv_end, start_position + uint32_t(n_last) + 1u);
    const int m_base = r_first + m_tile * 16;
    const bool wave_has_q = (m_base < total_q);

    if (cta_kv_lo >= cta_kv_hi) {
        for (int r = r_first + wave; r <= r_last; r += 8) {
            const int n = r / group_size;
            const int gl = r - n * group_size;
            float* dst = out + (size_t(n) * qh + (kh * group_size + gl)) * D;
            for (int d = lane; d < D; d += 32) dst[d] = 0.0f;
        }
        return;
    }

    // 30,784 B <= 32,768 B -> 3 CTAs/WGP = 144 CTAs, 0 spills!
    // s_kv.v_t[512][16] (16,384 B) aliases s_kv.qk (20,992 B) -> 0 extra LDS!
    alignas(16) __shared__ union {
        struct {
            _Float16 s[16][D + 8];      // 16,640 B
            _Float16 krot[16][128 + 8]; //  4,352 B
        } qk;                           // 20,992 B
        _Float16 v_t[D][16];            // 16,384 B (XOR-swizzled uint2 -> 0 bank conflicts!)
    } s_kv;
    alignas(16) __shared__ float s_scores0[BM][16]; // 4,096 B (s_scores0[row][0] holds s_alpha!)
    alignas(16) __shared__ float s_scores1[BM][16]; // 4,096 B (holds s_P in-place per row!)
    __shared__ float s_m[BM];
    __shared__ float s_l[BM];
    __shared__ double s_inv2pi[64];
    __shared__ float s_step4_cs[64];
    __shared__ float s_step4_sn[64];
    __shared__ uint8_t s_do_rot[64];

    if (tid < BM) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    if (tid < 64) {
        double inv2pi = kGlobalInv2PiOmega512[tid];
        bool rot = true;
        float sc = kPropStep4Cs[tid];
        float ss = kPropStep4Sn[tid];
        if (rope_freqs) {
            const float f = rope_freqs[tid];
            if (f >= 1e20f) {
                rot = false;
            } else if (f != 1.0f) {
                inv2pi /= double(f);
                const double w4 = inv2pi * kTwoPi * 4.0;
                sc = float(cos(w4));
                ss = float(sin(w4));
            }
        }
        s_inv2pi[tid] = inv2pi;
        s_step4_cs[tid] = sc;
        s_step4_sn[tid] = ss;
        s_do_rot[tid] = rot ? 1u : 0u;
    }
    __syncthreads();

    const int j_rot = tid & 63;
    const int t_rot0 = tid >> 6; // 0..3
    const double inv2pi_my = s_inv2pi[j_rot];
    const float step4_cs = s_step4_cs[j_rot];
    const float step4_sn = s_step4_sn[j_rot];
    const bool rot_my = (s_do_rot[j_rot] != 0u);
    const float wk_lo_my = w_k_norm ? w_k_norm[j_rot] : 1.0f;
    const float wk_hi_my = w_k_norm ? w_k_norm[256 + j_rot] : 1.0f;

    const int q_row_my = m_base + l16;
    const _Float16* q_eff_row = (q_row_my < total_q)
        ? (q_eff + (size_t(kh) * total_q + q_row_my) * D)
        : nullptr;

    const size_t s_row_bytes = kv_head_row_bytes(SFmt, D);
    const size_t kv_stride_bytes = size_t(kvh) * s_row_bytes;
    const int t_grp = tid >> 6;                 // 0..3 (4 consecutive tokens/thread!)
    const int half_ld = ((tid >> 5) & 1) * 256; // 0 or 256
    const int lane_ld = tid & 31;               // 0..31
    const int d0_ld = half_ld + lane_ld * 8;

    const uint32_t min_allow_end = min(kv_end, start_position + uint32_t(n_first) + 1u);
    const int active_rows = r_last - r_first + 1;

    Float8 out_acc[16]{};

    uint32_t p = cta_kv_lo;
    while (p < cta_kv_hi) {
        const uint32_t chunk_end = min(cta_kv_hi, (p & ~63u) + 64u);
        const uint32_t phys_start = page_table
            ? ((uint32_t(page_table[p >> kKvPageShift]) << kKvPageShift) | (p & kKvPageMask))
            : p;
        const unsigned char* s_chunk_ptr = c_s + (size_t(phys_start) * kvh + kh) * s_row_bytes;

        float cur_cs = 1.0f, cur_sn = 0.0f;
        if (rot_my) {
            rope_sincos_fast_exact(p + uint32_t(t_rot0), inv2pi_my, cur_sn, cur_cs);
        }

        for (uint32_t ptile = p; ptile < chunk_end; ptile += 16u) {
            const int tile_n = int(min(16u, chunk_end - ptile));

            uint4 v_reg[4];
            if (tile_n == 16) {
                const unsigned char* bp = s_chunk_ptr + size_t((ptile - p) + uint32_t(t_grp * 4)) * kv_stride_bytes;
                RawVec8<SFmt> raw[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) raw[u] = load_kv_raw8<SFmt, D, true>(bp + size_t(u) * kv_stride_bytes, half_ld, lane_ld);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    v_reg[u] = pack_raw8_to_half8<SFmt>(raw[u]);
                    *reinterpret_cast<uint4*>(&s_kv.qk.s[t_grp * 4 + u][d0_ld]) = v_reg[u];
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = t_grp * 4 + u;
                    if (t < tile_n) {
                        const unsigned char* bp = s_chunk_ptr + size_t((ptile - p) + uint32_t(t)) * kv_stride_bytes;
                        v_reg[u] = pack_raw8_to_half8<SFmt>(load_kv_raw8<SFmt, D, true>(bp, half_ld, lane_ld));
                    } else {
                        v_reg[u] = make_uint4(0u, 0u, 0u, 0u);
                    }
                    *reinterpret_cast<uint4*>(&s_kv.qk.s[t][d0_ld]) = v_reg[u];
                }
            }
            __syncthreads();

            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = u * 4 + t_rot0;
                if (t < tile_n) {
                    const float a = float(s_kv.qk.s[t][j_rot]) * wk_lo_my;
                    const float bv = float(s_kv.qk.s[t][256 + j_rot]) * wk_hi_my;
                    if (rot_my) {
                        const float cs = cur_cs;
                        const float sn = cur_sn;
                        s_kv.qk.krot[t][j_rot]      = static_cast<_Float16>(fmaf(a, cs, -bv * sn));
                        s_kv.qk.krot[t][64 + j_rot] = static_cast<_Float16>(fmaf(a, sn,  bv * cs));
                        cur_cs = fmaf(cs, step4_cs, -sn * step4_sn);
                        cur_sn = fmaf(sn, step4_cs,  cs * step4_sn);
                    } else {
                        s_kv.qk.krot[t][j_rot]      = static_cast<_Float16>(a);
                        s_kv.qk.krot[t][64 + j_rot] = static_cast<_Float16>(bv);
                    }
                } else {
                    s_kv.qk.krot[t][j_rot] = static_cast<_Float16>(0.0f);
                    s_kv.qk.krot[t][64 + j_rot] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            if (wave_has_q) {
                Float8 qk0{};
                const int k_base = d_half * 256;
                const int rot_off = d_half * 64;
                #pragma unroll 1
                for (int kk = 0; kk < 4; ++kk) {
                    Half16 a_frag{};
                    if (q_eff_row) a_frag = load_half16_u4(q_eff_row + k_base + kk * 16);
                    qk0 = wmma_f16_gfx11(a_frag, load_half16_u4(&s_kv.qk.krot[l16][rot_off + kk * 16]), qk0);
                }
                #pragma unroll 1
                for (int kk = 4; kk < 16; ++kk) {
                    Half16 a_frag{};
                    if (q_eff_row) a_frag = load_half16_u4(q_eff_row + k_base + kk * 16);
                    qk0 = wmma_f16_gfx11(a_frag, load_half16_u4(&s_kv.qk.s[l16][k_base + kk * 16]), qk0);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_tile * 16 + 2 * i + half_w;
                    if (d_half == 0) s_scores0[row][l16] = qk0[i];
                    else             s_scores1[row][l16] = qk0[i];
                }
            }
            __syncthreads();

            {
                union { uint4 u; uint16_t h[8]; } p0{v_reg[0]}, p1{v_reg[1]}, p2{v_reg[2]}, p3{v_reg[3]};
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = d0_ld + c;
                    const int q_swiz = t_grp ^ ((col >> 2) & 3) ^ ((col >> 4) & 3);
                    uint2 pack4;
                    pack4.x = uint32_t(p0.h[c]) | (uint32_t(p1.h[c]) << 16);
                    pack4.y = uint32_t(p2.h[c]) | (uint32_t(p3.h[c]) << 16);
                    reinterpret_cast<uint2*>(&s_kv.v_t[col][0])[q_swiz] = pack4;
                }
            }

            const bool fully_unmasked = (tile_n == 16) && (ptile + 16u <= min_allow_end);
            const uint32_t k_pos = ptile + uint32_t(l16);
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int row = iter * 16 + wave * 2 + half_w;
                float sc = -INFINITY;
                if (row < active_rows && l16 < tile_n) {
                    const uint32_t allow_end = fully_unmasked
                        ? min_allow_end
                        : min(kv_end, start_position + uint32_t((r_first + row) / group_size) + 1u);
                    if (fully_unmasked || k_pos < allow_end) {
                        sc = s_scores0[row][l16] + s_scores1[row][l16];
                    }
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
            __syncthreads();

            if (wave_has_q) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float al = s_scores0[m_tile * 16 + 2 * i + half_w][0];
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) out_acc[dt][i] *= al;
                }
                const Half16 p_frag = load_half16_u4(
                    reinterpret_cast<const _Float16*>(&s_scores1[m_tile * 16 + l16][0]));
                const int d_base = d_half * 256;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    out_acc[dt] = wmma_f16_gfx11(p_frag, load_vt16_swiz(s_kv.v_t, d_base + dt * 16 + l16), out_acc[dt]);
                    if ((dt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }
        p = chunk_end;
    }

    if (wave_has_q) {
        const int d_base = d_half * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row_loc = m_tile * 16 + 2 * i + half_w;
            const int r = r_first + row_loc;
            if (r >= total_q) continue;
            const int n = r / group_size;
            const int gl = r - n * group_size;
            const float l_fin = s_l[row_loc];
            const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
            float* dst = out + (size_t(n) * qh + (kh * group_size + gl)) * D + d_base + l16;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) dst[dt * 16] = out_acc[dt][i] * inv_l;
        }
    }
#else
    (void)q_eff; (void)c_s; (void)w_k_norm; (void)rope_freqs; (void)page_table; (void)out;
    (void)N; (void)kvh; (void)group_size; (void)start_position; (void)kv_begin; (void)kv_end;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

// ============================================================================
// 3. Cooperative LDS + WMMA Local SWA Verify Attention (D=256, NK=32, B=2..16)
//    21.0 KB LDS <= 21.8 KB -> 6 CTAs/WGP (288 CTAs)!
//    splits=16 (256 CTAs <= 288) = 1.000 single wave, EXACT 2 NK=32 tiles/CTA!
//    0 spills, DPP softmax, branchless fast-tile HBM burst!
// ============================================================================
template<KvFormat Fmt, bool UseTreeMask>
__global__ __launch_bounds__(128)
void decode_attn_local_wmma_gfx11_kernel(const float* __restrict__ q,
                                         const unsigned char* __restrict__ ck,
                                         const unsigned char* __restrict__ cv,
                                         const uint32_t* __restrict__ d_pos,
                                         float* __restrict__ out_or_partials,
                                         int batch, int qh, int kvh, uint32_t capacity,
                                         uint32_t kv_begin, uint32_t window,
                                         bool ring, bool exclusive_kv_end,
                                         int splits, bool /*aligned16*/,
                                         attn_common::Offsets16 k_offs,
                                         attn_common::Offsets16 v_offs,
                                         attn_common::Mask16 tree_mask,
                                         uint32_t tree_kv_base,
                                         const uint16_t* __restrict__ d_tree_mask,
                                         const uint32_t* __restrict__ d_tree_kv_base,
                                         _Float16* __restrict__ out_fp16 = nullptr) {
#if G4_ATTN_31B_GFX11_ACTIVE
    using namespace attn_common;
    constexpr int D = 256;
    constexpr int NK = 32;
    constexpr int MAX_Q = 32;

    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_w = lane >> 4;
    const int m_tile = wave >> 1;
    const int d_half = wave & 1;

    const int g = qh / kvh;
    const int total_q = batch * g;
    const int m_base = m_tile * 16;
    const bool wave_has_q = (m_base < total_q);

    // 25.0 KB LDS <= 32 KB -> 2 CTAs/CU (5 CTAs/WGP), 2-buffer s_scores -> 1 fewer barrier & 0 spills!
    alignas(16) __shared__ union {
        _Float16 k[NK][D];      // 16,384 B
        _Float16 v_t[D][NK];    // 16,384 B
    } s_kv;
    alignas(16) __shared__ float s_scores0[MAX_Q][NK]; // 4,096 B (s_scores0[row][0] holds s_alpha!)
    alignas(16) __shared__ float s_scores1[MAX_Q][NK]; // 4,096 B (holds s_P[MAX_Q][NK] in-place per row!)
    __shared__ float s_m[MAX_Q];
    __shared__ float s_l[MAX_Q];
    __shared__ uint32_t s_start[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_end[kGemma4_31B_MaxBatch];
    __shared__ uint16_t s_tmask[kGemma4_31B_MaxBatch];
    __shared__ uint8_t s_valid[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_union[3];

    if (tid < MAX_Q) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    if (tid == 0) {
        const uint32_t kv_base = d_tree_kv_base ? d_tree_kv_base[0] : tree_kv_base;
        s_union[2] = kv_base;
        uint32_t u_s = 0xFFFFFFFFu, u_e = 0u;
        bool any_v = false;
        for (int b = 0; b < batch; ++b) {
            const uint32_t pos = d_pos[b];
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
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = union_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < union_end) ? min(union_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        for (int q_idx = wave; q_idx < total_q; q_idx += 4) {
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            const float fill = vb ? 0.0f : NAN;
            if (splits == 1) {
                const size_t base_off = (size_t(b) * qh + q_head) * D;
                if (out_or_partials) {
                    float* dst = out_or_partials + base_off;
                    for (int d = lane; d < D; d += 32) dst[d] = fill;
                }
                if (out_fp16) {
                    _Float16* dst_h = out_fp16 + base_off;
                    const _Float16 fill_h = static_cast<_Float16>(fill);
                    for (int d = lane; d < D; d += 32) dst_h[d] = fill_h;
                }
            } else {
                float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                if (lane == 0) { part[0] = vb ? -INFINITY : NAN; part[1] = 0.0f; }
                for (int d = lane; d < D; d += 32) part[2 + d] = fill;
            }
        }
        return;
    }

    Half16 q_reg[8]{};
    if (wave_has_q) {
        const int q_row = m_base + l16;
        if (q_row < total_q) {
            const int b = q_row / g;
            if (s_valid[b]) {
                const int gl = q_row - b * g;
                const float* qp = q + (size_t(b) * qh + kh * g + gl) * D + d_half * 128;
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const float* src = qp + kk * 16;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) q_reg[kk][c] = static_cast<_Float16>(src[c]);
                }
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

    const unsigned char* ck_base = ck + k_offs.o[0];
    const unsigned char* cv_base = cv + v_offs.o[0];
    const size_t kv_rb = kv_head_row_bytes(Fmt, D);
    const size_t kv_stride = size_t(kvh) * kv_rb;
    const int d_blk = lane;
    const int d0 = d_blk * 8;

    Float8 out_acc[8]{};

    for (uint32_t ptile = k0; ptile < k1; ptile += uint32_t(NK)) {
        const int tile_n = int(min(uint32_t(NK), k1 - ptile));
        const uint32_t slot0 = ring ? (ptile % capacity) : ptile;
        const bool fast_tile = (tile_n == NK) && (!ring || (slot0 + uint32_t(NK) <= capacity));

        if (fast_tile) {
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int t_base = (grp * 4 + wave) * 4;
                const unsigned char* kp = ck_base + (size_t(slot0 + uint32_t(t_base)) * kvh + kh) * kv_rb;
                RawVec8<Fmt> rk[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) rk[u] = load_kv_raw8<Fmt, D, true>(kp + size_t(u) * kv_stride, 0, d_blk);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = t_base + u;
                    *reinterpret_cast<uint4*>(&s_kv.k[t][(d_blk ^ (t & 7)) << 3]) = pack_raw8_to_half8<Fmt>(rk[u]);
                }
            }
        } else {
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int t_base = (grp * 4 + wave) * 4;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = t_base + u;
                    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                    if (t < tile_n) {
                        uint32_t rs = slot0 + uint32_t(t);
                        if (ring && rs >= capacity) rs -= capacity;
                        const unsigned char* kp = ck_base + (size_t(rs) * kvh + kh) * kv_rb;
                        kv = pack_raw8_to_half8<Fmt>(load_kv_raw8<Fmt, D, true>(kp, 0, d_blk));
                    }
                    *reinterpret_cast<uint4*>(&s_kv.k[t][(d_blk ^ (t & 7)) << 3]) = kv;
                }
            }
        }
        __syncthreads();

        // Step 2: Sequential half-tile QK WMMA (0 spills!).
        if (wave_has_q) {
            const int k_base = d_half * 128;
            {
                Float8 qk{};
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    qk = wmma_f16_gfx11(q_reg[kk], load_k256_swiz(s_kv.k, l16, k_base + kk * 16), qk);
                    if ((kk & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + 2 * i + half_w;
                    if (d_half == 0) s_scores0[row][l16] = qk[i];
                    else             s_scores1[row][l16] = qk[i];
                }
            }
            {
                Float8 qk{};
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    qk = wmma_f16_gfx11(q_reg[kk], load_k256_swiz(s_kv.k, 16 + l16, k_base + kk * 16), qk);
                    if ((kk & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + 2 * i + half_w;
                    if (d_half == 0) s_scores0[row][16 + l16] = qk[i];
                    else             s_scores1[row][16 + l16] = qk[i];
                }
            }
        }
        __syncthreads();

        // Step 3 (SIMULTANEOUS): Burst load & transpose V -> s_kv.v_t + Fast DPP Softmax (1 fewer barrier!).
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int q_grp = grp * 4 + wave;
            const int t_base = q_grp * 4;
            uint4 vr[4];
            if (fast_tile) {
                const unsigned char* vp = cv_base + (size_t(slot0 + uint32_t(t_base)) * kvh + kh) * kv_rb;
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
                        const unsigned char* vp = cv_base + (size_t(rs) * kvh + kh) * kv_rb;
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
                reinterpret_cast<uint2*>(&s_kv.v_t[col][0])[q_grp ^ sw] = pa;
            }
        }

        const bool fully_unmasked = (tile_n == NK) &&
                                    (ptile >= common_start) &&
                                    (ptile + uint32_t(NK) <= common_end) &&
                                    (!UseTreeMask || (ptile + uint32_t(NK) <= kv_base_eff));
        for (int row = wave; row < total_q; row += 4) {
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
                if (attend) sc = s_scores0[row][lane] + s_scores1[row][lane];
            }
            __builtin_amdgcn_wave_barrier();
            const float m_tile_v = fast_wave_max_32(sc);
            const float m_old = s_m[row];
            const float l_old = s_l[row];
            auto* p_row = reinterpret_cast<_Float16*>(&s_scores1[row][0]);
            if (m_tile_v > -INFINITY) {
                const float m_new = fmaxf(m_old, m_tile_v);
                const float alpha = (l_old > 0.0f) ? fast_expf(m_old - m_new) : 0.0f;
                const float prob = (sc > -INFINITY) ? fast_expf(sc - m_new) : 0.0f;
                p_row[lane] = static_cast<_Float16>(prob);
                const float l_tile = fast_wave_sum_32(prob);
                if (lane == 0) {
                    s_m[row] = m_new;
                    s_l[row] = l_old * alpha + l_tile;
                    s_scores0[row][0] = alpha;
                }
            } else {
                p_row[lane] = static_cast<_Float16>(0.0f);
                if (lane == 0) s_scores0[row][0] = 1.0f;
            }
        }
        for (int row = total_q + wave; row < ((total_q + 15) & ~15); row += 4) {
            reinterpret_cast<_Float16*>(&s_scores1[row][0])[lane] = static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        // Step 4: PV WMMA (midpoint sched_barrier -> 0 spills!).
        if (wave_has_q) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m_base + 2 * i + half_w;
                const float al = (row < total_q) ? s_scores0[row][0] : 1.0f;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) out_acc[dt][i] *= al;
            }
            const auto* p_ptr = reinterpret_cast<const _Float16*>(&s_scores1[m_base + l16][0]);
            const int d_base = d_half * 128;
            {
                const Half16 p_frag = load_half16_u4(p_ptr);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_acc[dt] = wmma_f16_gfx11(p_frag, load_vt32_swiz(s_kv.v_t, d_base + dt * 16 + l16, 0), out_acc[dt]);
                    if ((dt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
            {
                const Half16 p_frag = load_half16_u4(p_ptr + 16);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_acc[dt] = wmma_f16_gfx11(p_frag, load_vt32_swiz(s_kv.v_t, d_base + dt * 16 + l16, 4), out_acc[dt]);
                    if ((dt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        __syncthreads();
    }

    if (wave_has_q) {
        const int d_base = d_half * 128;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_idx = m_base + 2 * i + half_w;
            if (q_idx >= total_q) continue;
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            if (splits == 1) {
                const size_t base_off = (size_t(b) * qh + q_head) * D + d_base + l16;
                float* dst = out_or_partials ? (out_or_partials + base_off) : nullptr;
                _Float16* dst_h = out_fp16 ? (out_fp16 + base_off) : nullptr;
                if (!vb) {
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        if (dst) dst[dt * 16] = NAN;
                        if (dst_h) dst_h[dt * 16] = static_cast<_Float16>(NAN);
                    }
                } else {
                    const float l_fin = s_l[q_idx];
                    const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const float v = out_acc[dt][i] * inv_l;
                        if (dst) dst[dt * 16] = v;
                        if (dst_h) dst_h[dt * 16] = static_cast<_Float16>(v);
                    }
                }
            } else {
                float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                if (d_half == 0 && l16 == 0) {
                    if (!vb) { part[0] = NAN; part[1] = 0.0f; }
                    else {
                        const float l_fin = s_l[q_idx];
                        part[0] = (l_fin > 0.0f) ? s_m[q_idx] : -INFINITY;
                        part[1] = l_fin;
                    }
                }
                float* dst = part + 2 + d_base + l16;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) dst[dt * 16] = vb ? out_acc[dt][i] : NAN;
            }
        }
    }
#else
    (void)q; (void)ck; (void)cv; (void)d_pos; (void)out_or_partials;
    (void)batch; (void)qh; (void)kvh; (void)capacity; (void)kv_begin;
    (void)window; (void)ring; (void)exclusive_kv_end; (void)splits;
    (void)k_offs; (void)v_offs; (void)tree_mask;
    (void)tree_kv_base; (void)d_tree_mask; (void)d_tree_kv_base; (void)out_fp16;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

// ============================================================================
// 4 & 5. Global k_eq_v Verify wmma_nk16 (1-PASS across ALL B=2..16! 0 spills!):
//   - MaxQ=32  (B=2..4):  256T (2x4, Q in VGPRs), 25.6 KB LDS -> 3 CTAs/WGP!
//   - MaxQ=64  (B=5..8):  256T (4x2, 1-pass),     29.8 KB LDS -> 3 CTAs/WGP (splits=24 -> 96 CTAs)!
//   - MaxQ=128 (B=9..16): 512T (8x2, 1-pass),     30.9 KB LDS <= 32 KB -> 2 CTAs/WGP (splits=24 -> 96 CTAs, strictly 1x KV read)!
// ============================================================================
template<KvFormat SFmt, bool UseTreeMask, int MaxQ>
__global__ __launch_bounds__((MaxQ == 128) ? 512 : 256)
__attribute__((amdgpu_waves_per_eu((MaxQ == 128) ? 8 : 4, 8)))
void decode_attn_global_keqv_wmma_nk16_gfx11_kernel(const _Float16* __restrict__ q_eff,
                                                    const unsigned char* __restrict__ c_s,
                                                    const float* __restrict__ w_k_norm,
                                                    const uint32_t* __restrict__ d_pos,
                                                    float* __restrict__ out_or_partials,
                                                    int batch, int qh, int kvh, uint32_t capacity,
                                                    uint32_t kv_begin, bool exclusive_kv_end,
                                                    int splits, bool /*aligned16*/,
                                                    attn_common::Offsets16 s_offs,
                                                    const int32_t* __restrict__ page_table,
                                                    uint32_t page_table_stride,
                                                    attn_common::Sessions16 sessions,
                                                    attn_common::Mask16 tree_mask,
                                                    uint32_t tree_kv_base,
                                                    const uint16_t* __restrict__ d_tree_mask,
                                                    const uint32_t* __restrict__ d_tree_kv_base,
                                                    _Float16* __restrict__ out_fp16 = nullptr) {
#if G4_ATTN_31B_GFX11_ACTIVE
    using namespace attn_common;
    static_assert(MaxQ == 32 || MaxQ == 64 || MaxQ == 128, "MaxQ must be 32, 64, or 128");
    constexpr int D = 512;
    constexpr int NK = 16;
    constexpr int kWaves = (MaxQ == 128) ? 16 : 8;
    constexpr bool kIsQInReg = (MaxQ == 32);
    constexpr bool kSingleScoreBuf = (MaxQ == 128);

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
        struct {
            _Float16 s[NK][D + 8];      // 16,640 B
            _Float16 krot[NK][128 + 8]; //  4,352 B
        } qk;                           // 20,992 B
        _Float16 v_t[D][NK];            // 16,384 B (XOR-swizzled uint2 -> 0 bank conflicts!)
    } s_kv;
    alignas(16) __shared__ float s_scores0[MaxQ][NK];
    alignas(16) __shared__ float s_scores1[kSingleScoreBuf ? 1 : MaxQ][NK];
    __shared__ float s_alpha[kSingleScoreBuf ? MaxQ : 1];
    __shared__ float s_m[MaxQ];
    __shared__ float s_l[MaxQ];
    __shared__ uint32_t s_pos[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_start[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_end[kGemma4_31B_MaxBatch];
    __shared__ uint16_t s_tmask[kGemma4_31B_MaxBatch];
    __shared__ uint8_t s_valid[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_union[3];

    if (tid < MaxQ) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    if (tid == 0) {
        const uint32_t kv_base = d_tree_kv_base ? d_tree_kv_base[0] : tree_kv_base;
        s_union[2] = kv_base;
        uint32_t u_s = 0xFFFFFFFFu, u_e = 0u;
        bool any_v = false;
        for (int b = 0; b < batch; ++b) {
            const uint32_t pos = d_pos[b];
            s_pos[b] = pos;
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
        for (int q_idx = wave; q_idx < total_q; q_idx += kWaves) {
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            const float fill = vb ? 0.0f : NAN;
            if (splits == 1) {
                const size_t base_off = (size_t(b) * qh + q_head) * D;
                if (out_or_partials) {
                    float* dst = out_or_partials + base_off;
                    for (int d = lane; d < D; d += 32) dst[d] = fill;
                }
                if (out_fp16) {
                    _Float16* dst_h = out_fp16 + base_off;
                    const _Float16 fill_h = static_cast<_Float16>(fill);
                    for (int d = lane; d < D; d += 32) dst_h[d] = fill_h;
                }
            } else {
                float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                if (lane == 0) { part[0] = vb ? -INFINITY : NAN; part[1] = 0.0f; }
                for (int d = lane; d < D; d += 32) part[2 + d] = fill;
            }
        }
        return;
    }

    Half16 q_reg[kIsQInReg ? 8 : 1]{};
    const int q_row_my = m_base + l16;
    const bool q_row_valid = (q_row_my < total_q) && (s_valid[q_row_my / g] != 0u);
    const _Float16* q_eff_row = q_row_valid
        ? (q_eff + (size_t(kh) * total_q + q_row_my) * D)
        : nullptr;
    if constexpr (kIsQInReg) {
        if (q_eff_row) {
            const _Float16* qp = q_eff_row + d_part * 128;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) q_reg[kk] = load_half16_u4(qp + kk * 16);
        }
    }

    const int j_rot = tid & 63;
    const int t_rot0 = tid >> 6; // 0..3 (256T) or 0..7 (512T)
    const double inv2pi_my = kSingleScoreBuf ? 0.0 : kGlobalInv2PiOmega512[j_rot];
    const float step_cs = kSingleScoreBuf ? 0.0f : kPropStep4Cs[j_rot];
    const float step_sn = kSingleScoreBuf ? 0.0f : kPropStep4Sn[j_rot];
    const float wk_lo_my = kSingleScoreBuf ? 0.0f : (w_k_norm ? w_k_norm[j_rot] : 1.0f);
    const float wk_hi_my = kSingleScoreBuf ? 0.0f : (w_k_norm ? w_k_norm[256 + j_rot] : 1.0f);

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

    const unsigned char* cs_base = page_table ? c_s : (c_s + s_offs.o[0]);
    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(sessions.s[0]) * page_table_stride)
        : nullptr;
    const size_t s_row_bytes = kv_head_row_bytes(SFmt, D);
    const size_t kv_stride_bytes = size_t(kvh) * s_row_bytes;

    const int t_grp = tid >> 6;
    const int half_ld = ((tid >> 5) & 1) * 256;
    const int lane_ld = tid & 31;
    const int d0_ld = half_ld + lane_ld * 8;

    constexpr int kOutTiles = kIsQInReg ? 8 : 16;
    Float8 out_acc[kOutTiles]{};

    uint32_t p = k0;
    while (p < k1) {
        uint32_t chunk_end = min(k1, (p & ~63u) + 64u);
        bool is_tree_chunk = false;
        if constexpr (UseTreeMask) {
            if (p < kv_base_eff && chunk_end > kv_base_eff) {
                chunk_end = kv_base_eff;
            } else if (p >= kv_base_eff) {
                is_tree_chunk = true;
            }
        }

        const uint32_t phys_start = pt
            ? ((uint32_t(pt[p >> kKvPageShift]) << kKvPageShift) | (p & kKvPageMask))
            : p;
        const unsigned char* s_chunk_ptr = cs_base + (size_t(phys_start) * kvh + kh) * s_row_bytes;

        float cur_cs = 1.0f, cur_sn = 0.0f;
        if (!is_tree_chunk) {
            rope_sincos_fast_exact(p + uint32_t(t_rot0),
                                   kSingleScoreBuf ? kGlobalInv2PiOmega512[j_rot] : inv2pi_my,
                                   cur_sn, cur_cs);
        }

        for (uint32_t ptile = p; ptile < chunk_end; ptile += uint32_t(NK)) {
            const int tile_n = int(min(uint32_t(NK), chunk_end - ptile));
            constexpr int kToksPerThr = kSingleScoreBuf ? 2 : 4;
            uint4 v_reg[kSingleScoreBuf ? 1 : 4];

            if (tile_n == NK) {
                const unsigned char* base_t = s_chunk_ptr + size_t((ptile - p) + uint32_t(t_grp * kToksPerThr)) * kv_stride_bytes;
                if constexpr (kSingleScoreBuf) {
                    #pragma unroll
                    for (int u = 0; u < kToksPerThr; ++u) {
                        const uint4 pv = pack_raw8_to_half8<SFmt>(
                            load_kv_raw8<SFmt, D, true>(base_t + size_t(u) * kv_stride_bytes, half_ld, lane_ld));
                        *reinterpret_cast<uint4*>(&s_kv.qk.s[t_grp * kToksPerThr + u][d0_ld]) = pv;
                    }
                } else {
                    RawVec8<SFmt> raw[kToksPerThr];
                    #pragma unroll
                    for (int u = 0; u < kToksPerThr; ++u) {
                        raw[u] = load_kv_raw8<SFmt, D, true>(base_t + size_t(u) * kv_stride_bytes, half_ld, lane_ld);
                    }
                    #pragma unroll
                    for (int u = 0; u < kToksPerThr; ++u) {
                        const uint4 pv = pack_raw8_to_half8<SFmt>(raw[u]);
                        v_reg[u] = pv;
                        *reinterpret_cast<uint4*>(&s_kv.qk.s[t_grp * kToksPerThr + u][d0_ld]) = pv;
                    }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < kToksPerThr; ++u) {
                    const int t = t_grp * kToksPerThr + u;
                    uint4 pv = make_uint4(0u, 0u, 0u, 0u);
                    if (t < tile_n) {
                        const unsigned char* row_ptr = s_chunk_ptr + size_t((ptile - p) + uint32_t(t)) * kv_stride_bytes;
                        pv = pack_raw8_to_half8<SFmt>(load_kv_raw8<SFmt, D, true>(row_ptr, half_ld, lane_ld));
                    }
                    if constexpr (!kSingleScoreBuf) v_reg[u] = pv;
                    *reinterpret_cast<uint4*>(&s_kv.qk.s[t][d0_ld]) = pv;
                }
            }
            __syncthreads();

            constexpr int kRotIters = kSingleScoreBuf ? 2 : 4;
            constexpr int kRotStride = kSingleScoreBuf ? 8 : 4;
            const float wk_lo_cur = kSingleScoreBuf ? (w_k_norm ? w_k_norm[j_rot] : 1.0f) : wk_lo_my;
            const float wk_hi_cur = kSingleScoreBuf ? (w_k_norm ? w_k_norm[256 + j_rot] : 1.0f) : wk_hi_my;
            const float st_cs = kSingleScoreBuf ? kPropStep8Cs[j_rot] : step_cs;
            const float st_sn = kSingleScoreBuf ? kPropStep8Sn[j_rot] : step_sn;
            #pragma unroll
            for (int u = 0; u < kRotIters; ++u) {
                const int t = u * kRotStride + t_rot0;
                if (t < tile_n) {
                    const float a = float(s_kv.qk.s[t][j_rot]) * wk_lo_cur;
                    const float bv = float(s_kv.qk.s[t][256 + j_rot]) * wk_hi_cur;
                    float cs, sn;
                    if (is_tree_chunk) {
                        const uint32_t j_node = (ptile + uint32_t(t)) - kv_base_eff;
                        const uint32_t rot_pos = (j_node < uint32_t(batch)) ? s_pos[j_node] : (ptile + uint32_t(t));
                        rope_sincos_fast_exact(rot_pos,
                                               kSingleScoreBuf ? kGlobalInv2PiOmega512[j_rot] : inv2pi_my,
                                               sn, cs);
                    } else {
                        cs = cur_cs;
                        sn = cur_sn;
                        cur_cs = fmaf(cs, st_cs, -sn * st_sn);
                        cur_sn = fmaf(sn, st_cs,  cs * st_sn);
                    }
                    s_kv.qk.krot[t][j_rot]      = static_cast<_Float16>(fmaf(a, cs, -bv * sn));
                    s_kv.qk.krot[t][64 + j_rot] = static_cast<_Float16>(fmaf(a, sn,  bv * cs));
                } else {
                    s_kv.qk.krot[t][j_rot] = static_cast<_Float16>(0.0f);
                    s_kv.qk.krot[t][64 + j_rot] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            // Step 3: 1-PASS QK WMMA!
            if constexpr (kIsQInReg) {
                Float8 qk{};
                if (wave_has_q) {
                    const int k_base = d_part * 128;
                    const bool has_rot = ((d_part & 1) == 0);
                    const int rot_off = (d_part >> 1) * 64;
                    if (has_rot) {
                        #pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            qk = wmma_f16_gfx11(q_reg[kk], load_half16_u4(&s_kv.qk.krot[l16][rot_off + kk * 16]), qk);
                            if ((kk & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                        }
                        #pragma unroll
                        for (int kk = 4; kk < 8; ++kk) {
                            qk = wmma_f16_gfx11(q_reg[kk], load_half16_u4(&s_kv.qk.s[l16][k_base + kk * 16]), qk);
                            if ((kk & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                        }
                    } else {
                        #pragma unroll
                        for (int kk = 0; kk < 8; ++kk) {
                            qk = wmma_f16_gfx11(q_reg[kk], load_half16_u4(&s_kv.qk.s[l16][k_base + kk * 16]), qk);
                            if ((kk & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                        }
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
            } else {
                Float8 qk{};
                if (wave_has_q) {
                    const int k_base = d_part * 256;
                    const int rot_off = d_part * 64;
                    if constexpr (kSingleScoreBuf) {
                        #pragma unroll 1
                        for (int kk = 0; kk < 4; ++kk) {
                            Half16 af{};
                            if (q_eff_row) af = load_half16_u4(q_eff_row + k_base + kk * 16);
                            qk = wmma_f16_gfx11(af, load_half16_u4(&s_kv.qk.krot[l16][rot_off + kk * 16]), qk);
                        }
                        #pragma unroll 1
                        for (int kk = 4; kk < 16; ++kk) {
                            Half16 af{};
                            if (q_eff_row) af = load_half16_u4(q_eff_row + k_base + kk * 16);
                            qk = wmma_f16_gfx11(af, load_half16_u4(&s_kv.qk.s[l16][k_base + kk * 16]), qk);
                        }
                    } else {
                        #pragma unroll 2
                        for (int kk = 0; kk < 4; ++kk) {
                            Half16 af{};
                            if (q_eff_row) af = load_half16_u4(q_eff_row + k_base + kk * 16);
                            qk = wmma_f16_gfx11(af, load_half16_u4(&s_kv.qk.krot[l16][rot_off + kk * 16]), qk);
                        }
                        #pragma unroll 2
                        for (int kk = 4; kk < 16; ++kk) {
                            Half16 af{};
                            if (q_eff_row) af = load_half16_u4(q_eff_row + k_base + kk * 16);
                            qk = wmma_f16_gfx11(af, load_half16_u4(&s_kv.qk.s[l16][k_base + kk * 16]), qk);
                        }
                    }
                }
                if constexpr (kSingleScoreBuf) {
                    if (wave_has_q && d_part == 0) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) s_scores0[m_base + 2 * i + half_w][l16] = qk[i];
                    }
                    __syncthreads();
                    if (wave_has_q && d_part == 1) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) s_scores0[m_base + 2 * i + half_w][l16] += qk[i];
                    }
                    __syncthreads();
                } else {
                    if (wave_has_q) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int row = m_base + 2 * i + half_w;
                            if (d_part == 0) s_scores0[row][l16] = qk[i];
                            else             s_scores1[row][l16] = qk[i];
                        }
                    }
                    __syncthreads();
                }
            }

            // Step 4 (SIMULTANEOUS): Transpose v_reg -> s_kv.v_t[512][16] + Fast DPP Softmax!
            if constexpr (!kSingleScoreBuf) {
                union { uint4 u; uint16_t h[8]; } p0{v_reg[0]}, p1{v_reg[1]}, p2{v_reg[2]}, p3{v_reg[3]};
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = d0_ld + c;
                    const int q_swiz = t_grp ^ ((col >> 2) & 3) ^ ((col >> 4) & 3);
                    uint2 pack4;
                    pack4.x = uint32_t(p0.h[c]) | (uint32_t(p1.h[c]) << 16);
                    pack4.y = uint32_t(p2.h[c]) | (uint32_t(p3.h[c]) << 16);
                    reinterpret_cast<uint2*>(&s_kv.v_t[col][0])[q_swiz] = pack4;
                }
                if constexpr (kIsQInReg) __syncthreads();
            } else {
                const uint4 vr0 = *reinterpret_cast<const uint4*>(&s_kv.qk.s[t_grp * 2 + 0][d0_ld]);
                const uint4 vr1 = *reinterpret_cast<const uint4*>(&s_kv.qk.s[t_grp * 2 + 1][d0_ld]);
                __syncthreads();
                const int q_idx = t_grp >> 1;
                const int q_sub = t_grp & 1;
                union { uint4 u; uint16_t h[8]; } p0{vr0}, p1{vr1};
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = d0_ld + c;
                    const int q_swiz = q_idx ^ ((col >> 2) & 3) ^ ((col >> 4) & 3);
                    const uint32_t pack2 = uint32_t(p0.h[c]) | (uint32_t(p1.h[c]) << 16);
                    reinterpret_cast<uint32_t*>(&s_kv.v_t[col][0])[q_swiz * 2 + q_sub] = pack2;
                }
            }

            const bool fully_unmasked = (tile_n == NK) &&
                                        (ptile >= common_start) &&
                                        (ptile + uint32_t(NK) <= common_end) &&
                                        (!UseTreeMask || !is_tree_chunk);
            for (int row = wave * 2 + half_w; row < total_q; row += kWaves * 2) {
                const int b = row / g;
                float sc = -INFINITY;
                if (l16 < tile_n && s_valid[b]) {
                    bool attend = true;
                    if (!fully_unmasked) {
                        const uint32_t pk_t = ptile + uint32_t(l16);
                        if constexpr (UseTreeMask) {
                            if (is_tree_chunk) {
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
                        if constexpr (kSingleScoreBuf) sc = s_scores0[row][l16];
                        else                           sc = s_scores0[row][l16] + s_scores1[row][l16];
                    }
                }
                __builtin_amdgcn_wave_barrier();
                const float m_tile_v = fast_half_wave_max_16(sc);
                const float m_old = s_m[row];
                const float l_old = s_l[row];
                auto* p_row = kSingleScoreBuf
                    ? reinterpret_cast<_Float16*>(&s_scores0[row][0])
                    : reinterpret_cast<_Float16*>(&s_scores1[row][0]);
                if (m_tile_v > -INFINITY) {
                    const float m_new = fmaxf(m_old, m_tile_v);
                    const float alpha = (l_old > 0.0f) ? fast_expf(m_old - m_new) : 0.0f;
                    const float prob = (sc > -INFINITY) ? fast_expf(sc - m_new) : 0.0f;
                    p_row[l16] = static_cast<_Float16>(prob);
                    const float l_tile = fast_half_wave_sum_16(prob);
                    if (l16 == 0) {
                        s_m[row] = m_new;
                        s_l[row] = l_old * alpha + l_tile;
                        if constexpr (kSingleScoreBuf) s_alpha[row] = alpha;
                        else                           s_scores0[row][0] = alpha;
                    }
                } else {
                    p_row[l16] = static_cast<_Float16>(0.0f);
                    if (l16 == 0) {
                        if constexpr (kSingleScoreBuf) s_alpha[row] = 1.0f;
                        else                           s_scores0[row][0] = 1.0f;
                    }
                }
            }
            for (int row = total_q + wave * 2 + half_w; row < ((total_q + 15) & ~15); row += kWaves * 2) {
                if constexpr (kSingleScoreBuf) reinterpret_cast<_Float16*>(&s_scores0[row][0])[l16] = static_cast<_Float16>(0.0f);
                else                           reinterpret_cast<_Float16*>(&s_scores1[row][0])[l16] = static_cast<_Float16>(0.0f);
            }
            __syncthreads();

            // Step 5: PV WMMA (overlapped load_vt16_swiz).
            if (wave_has_q) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + 2 * i + half_w;
                    float al = 1.0f;
                    if (row < total_q) {
                        if constexpr (kSingleScoreBuf) al = s_alpha[row];
                        else                           al = s_scores0[row][0];
                    }
                    #pragma unroll
                    for (int dt = 0; dt < kOutTiles; ++dt) out_acc[dt][i] *= al;
                }
                const Half16 p_frag = load_half16_u4(
                    kSingleScoreBuf
                        ? reinterpret_cast<const _Float16*>(&s_scores0[m_base + l16][0])
                        : reinterpret_cast<const _Float16*>(&s_scores1[m_base + l16][0]));
                const int d_base = d_part * (kOutTiles * 16);
                #pragma unroll
                for (int dt = 0; dt < kOutTiles; ++dt) {
                    out_acc[dt] = wmma_f16_gfx11(p_frag, load_vt16_swiz(s_kv.v_t, d_base + dt * 16 + l16), out_acc[dt]);
                    if (kSingleScoreBuf || (kIsQInReg ? ((dt & 1) == 1) : ((dt & 3) == 3))) __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }
        p = chunk_end;
    }

    if (wave_has_q) {
        const int d_base = d_part * (kOutTiles * 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_idx = m_base + 2 * i + half_w;
            if (q_idx >= total_q) continue;
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            if (splits == 1) {
                const size_t base_off = (size_t(b) * qh + q_head) * D + d_base + l16;
                float* dst = out_or_partials ? (out_or_partials + base_off) : nullptr;
                _Float16* dst_h = out_fp16 ? (out_fp16 + base_off) : nullptr;
                if (!vb) {
                    #pragma unroll
                    for (int dt = 0; dt < kOutTiles; ++dt) {
                        if (dst) dst[dt * 16] = NAN;
                        if (dst_h) dst_h[dt * 16] = static_cast<_Float16>(NAN);
                    }
                } else {
                    const float l_fin = s_l[q_idx];
                    const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
                    #pragma unroll
                    for (int dt = 0; dt < kOutTiles; ++dt) {
                        const float v = out_acc[dt][i] * inv_l;
                        if (dst) dst[dt * 16] = v;
                        if (dst_h) dst_h[dt * 16] = static_cast<_Float16>(v);
                    }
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
    (void)q_eff; (void)c_s; (void)w_k_norm; (void)d_pos; (void)out_or_partials;
    (void)batch; (void)qh; (void)kvh; (void)capacity; (void)kv_begin;
    (void)exclusive_kv_end; (void)splits; (void)s_offs;
    (void)page_table; (void)page_table_stride; (void)sessions;
    (void)tree_mask; (void)tree_kv_base; (void)d_tree_mask; (void)d_tree_kv_base; (void)out_fp16;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

} // namespace g4::gpu::m31b::arch_gfx11
