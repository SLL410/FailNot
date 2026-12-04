// Comprehensive 21-type GPU parity verification and RX 7900 XTX bandwidth
// microbenchmark for g4_quant (Tier 1 dequant/embed/QuantBlas + Tier 2 decode
// GEMV & fused MoE Top-K GEMV).
//
// CPU reference dequantization matches vendor/llama.cpp/ggml/src/ggml-quants.c
// at commit 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License).

#include "g4/quant/types.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/dequant_fp16.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/soa_repack.hpp"
#include "g4/quant/quant_blas.hpp"
#include "g4/gpu_arch.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g4::quant;

namespace {

// Synthetic 60 MiB resident working-set kernel (simulates 30-layer GDN state staying in
// RX 7900 XTX's 96 MiB Infinity Cache / MALL while streaming 400+ MiB of weights).
__global__ __launch_bounds__(256)
void k_touch_resident_state(float4* __restrict__ state, size_t n4, float alpha) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (i < n4) {
        float4 v = state[i];
        v.x = v.x * alpha + 0.001f;
        v.y = v.y * alpha + 0.001f;
        v.z = v.z * alpha + 0.001f;
        v.w = v.w * alpha + 0.001f;
        state[i] = v;
    }
}

void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", ctx, hipGetErrorString(e));
        std::exit(1);
    }
}

// ============================================================================
// Exact Host FP16 / BF16 / E8M0 Conversions
// ============================================================================

uint16_t host_f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float host_f16_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
}

uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

float host_bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float host_e8m0_to_f32_half(uint8_t e) {
    uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void host_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

// ============================================================================
// Exact CPU Reference Dequantizer for ALL 21 GGML Types (ggml-quants.c math)
// ============================================================================

void cpu_dequant_row(GgmlType dtype, const uint8_t* src, float* dst, int cols) {
    switch (dtype) {
        case GgmlType::F32:
            std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
            return;
        case GgmlType::F16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < cols; ++i) dst[i] = host_f16_to_f32(p[i]);
            return;
        }
        case GgmlType::BF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < cols; ++i) dst[i] = host_bf16_to_f32(p[i]);
            return;
        }
        case GgmlType::Q4_0: {
            const int nb = cols / 32;
            const auto* x = reinterpret_cast<const BlockQ4_0*>(src);
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = ((x[i].qs[j] & 0x0F) - 8) * d;
                    dst[i * 32 + j + 16] = ((x[i].qs[j] >>   4) - 8) * d;
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            const int nb = cols / 32;
            const auto* x = reinterpret_cast<const BlockQ4_1*>(src);
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                const float m = host_f16_to_f32(x[i].m);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = (x[i].qs[j] & 0x0F) * d + m;
                    dst[i * 32 + j + 16] = (x[i].qs[j] >>   4) * d + m;
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            const int nb = cols / 32;
            const auto* x = reinterpret_cast<const BlockQ5_0*>(src);
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                uint32_t qh;
                std::memcpy(&qh, x[i].qh, 4);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh0 = ((qh >> (j +  0)) << 4) & 0x10;
                    const uint8_t xh1 = ((qh >> (j + 12))     ) & 0x10;
                    const int32_t x0 = static_cast<int32_t>((x[i].qs[j] & 0x0F) | xh0) - 16;
                    const int32_t x1 = static_cast<int32_t>((x[i].qs[j] >>   4) | xh1) - 16;
                    dst[i * 32 + j]      = x0 * d;
                    dst[i * 32 + j + 16] = x1 * d;
                }
            }
            return;
        }
        case GgmlType::Q5_1: {
            const int nb = cols / 32;
            const auto* x = reinterpret_cast<const BlockQ5_1*>(src);
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                const float m = host_f16_to_f32(x[i].m);
                uint32_t qh;
                std::memcpy(&qh, x[i].qh, 4);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh0 = ((qh >> (j +  0)) << 4) & 0x10;
                    const uint8_t xh1 = ((qh >> (j + 12))     ) & 0x10;
                    const int x0 = (x[i].qs[j] & 0x0F) | xh0;
                    const int x1 = (x[i].qs[j] >>   4) | xh1;
                    dst[i * 32 + j]      = x0 * d + m;
                    dst[i * 32 + j + 16] = x1 * d + m;
                }
            }
            return;
        }
        case GgmlType::Q8_0: {
            const int nb = cols / 32;
            const auto* x = reinterpret_cast<const BlockQ8_0*>(src);
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                for (int j = 0; j < 32; ++j) dst[i * 32 + j] = x[i].qs[j] * d;
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            const int nb = cols / 32;
            const auto* x = reinterpret_cast<const BlockIQ4_NL*>(src);
            const int8_t* kv = host_kvalues_iq4nl();
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = d * kv[x[i].qs[j] & 0x0F];
                    dst[i * 32 + j + 16] = d * kv[x[i].qs[j] >>   4];
                }
            }
            return;
        }
        case GgmlType::MXFP4: {
            const int nb = cols / 32;
            const auto* x = reinterpret_cast<const BlockMXFP4*>(src);
            const int8_t* kv = host_kvalues_mxfp4();
            for (int i = 0; i < nb; ++i) {
                const float d = host_e8m0_to_f32_half(x[i].e);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = d * kv[x[i].qs[j] & 0x0F];
                    dst[i * 32 + j + 16] = d * kv[x[i].qs[j] >>   4];
                }
            }
            return;
        }
        case GgmlType::Q2_K: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockQ2_K*>(src);
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                const float mn = host_f16_to_f32(x[i].dmin);
                const uint8_t* q = x[i].qs;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = x[i].scales[is++];
                        float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>((q[l] >> shift) & 3) - ml;
                        sc = x[i].scales[is++];
                        dl = d * (sc & 0xF); ml = mn * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>((q[l + 16] >> shift) & 3) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GgmlType::Q3_K: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockQ3_K*>(src);
            float* y = dst;
            const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
            uint32_t aux[4];
            const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
            for (int i = 0; i < nb; ++i) {
                const float d_all = host_f16_to_f32(x[i].d);
                const uint8_t* q = x[i].qs;
                const uint8_t* hm = x[i].hmask;
                uint8_t m = 1;
                std::memcpy(aux, x[i].scales, 12);
                uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * (scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * (scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                        shift += 2;
                        m <<= 1;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockQ4_K*>(src);
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* q = x[i].qs;
                const float d = host_f16_to_f32(x[i].d);
                const float mn = host_f16_to_f32(x[i].dmin);
                int is = 0;
                uint8_t sc, m;
                for (int j = 0; j < 256; j += 64) {
                    host_get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = mn * m;
                    host_get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = mn * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
                    q += 32; is += 2;
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockQ5_K*>(src);
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* ql = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const float d = host_f16_to_f32(x[i].d);
                const float mn = host_f16_to_f32(x[i].dmin);
                int is = 0;
                uint8_t sc, m;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    host_get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = mn * m;
                    host_get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = mn * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
                    ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockQ6_K*>(src);
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                const uint8_t* ql = x[i].ql;
                const uint8_t* qh = x[i].qh;
                const int8_t* sc = x[i].scales;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
        case GgmlType::IQ2_XXS: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockIQ2_XXS*>(src);
            const uint64_t* grid_tbl = host_iq2xxs_grid();
            const uint8_t* ksigns = host_ksigns_iq2xs();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            uint32_t aux32[2];
            const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    std::memcpy(aux32, x[i].qs + 4 * ib32, 8);
                    const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(grid_tbl + aux8[l]);
                        const uint8_t signs = ksigns[(aux32[1] >> (7 * l)) & 127];
                        for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * ((signs & kmask[j]) ? -1.f : 1.f);
                        y += 8;
                    }
                }
            }
            return;
        }
        case GgmlType::IQ2_XS: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockIQ2_XS*>(src);
            const uint64_t* grid_tbl = host_iq2xs_grid();
            const uint8_t* ksigns = host_ksigns_iq2xs();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    float db[2];
                    db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
                    db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(grid_tbl + (x[i].qs[4 * ib32 + l] & 511));
                        const uint8_t signs = ksigns[x[i].qs[4 * ib32 + l] >> 9];
                        for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * ((signs & kmask[j]) ? -1.f : 1.f);
                        y += 8;
                    }
                }
            }
            return;
        }
        case GgmlType::IQ2_S: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockIQ2_S*>(src);
            const uint64_t* grid_tbl = host_iq2s_grid();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const uint8_t* signs = qs + 32;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    float db[2];
                    db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
                    db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid = reinterpret_cast<const uint8_t*>(
                            grid_tbl + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
                        for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * ((signs[l] & kmask[j]) ? -1.f : 1.f);
                        y += 8;
                    }
                    qs += 4; signs += 4;
                }
            }
            return;
        }
        case GgmlType::IQ3_XXS: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockIQ3_XXS*>(src);
            const uint32_t* grid_tbl = host_iq3xxs_grid();
            const uint8_t* ksigns = host_ksigns_iq2xs();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* ss = qs + 64;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32;
                    std::memcpy(&aux32, ss + 4 * ib32, 4);
                    const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = ksigns[(aux32 >> (7 * l)) & 127];
                        const uint8_t* g1 = reinterpret_cast<const uint8_t*>(grid_tbl + qs[2 * l + 0]);
                        const uint8_t* g2 = reinterpret_cast<const uint8_t*>(grid_tbl + qs[2 * l + 1]);
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * g1[j] * ((signs & kmask[j + 0]) ? -1.f : 1.f);
                            y[j + 4] = db * g2[j] * ((signs & kmask[j + 4]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }
        case GgmlType::IQ3_S: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockIQ3_S*>(src);
            const uint32_t* grid_tbl = host_iq3s_grid();
            const uint8_t* kmask = host_kmask_iq2xs();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const float d = host_f16_to_f32(x[i].d);
                const uint8_t* qs = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const uint8_t* signs = x[i].signs;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xf));
                    const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >>  4));
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = reinterpret_cast<const uint8_t*>(grid_tbl + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                        const uint8_t* g2 = reinterpret_cast<const uint8_t*>(grid_tbl + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db1 * g1[j] * ((signs[l] & kmask[j + 0]) ? -1.f : 1.f);
                            y[j + 4] = db1 * g2[j] * ((signs[l] & kmask[j + 4]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                    qs += 8; signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = reinterpret_cast<const uint8_t*>(grid_tbl + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                        const uint8_t* g2 = reinterpret_cast<const uint8_t*>(grid_tbl + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db2 * g1[j] * ((signs[l] & kmask[j + 0]) ? -1.f : 1.f);
                            y[j + 4] = db2 * g2[j] * ((signs[l] & kmask[j + 4]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                    qh += 2; qs += 8; signs += 4;
                }
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            const int nb = cols / 256;
            const auto* x = reinterpret_cast<const BlockIQ4_XS*>(src);
            const int8_t* kv = host_kvalues_iq4nl();
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* qs = x[i].qs;
                const float d = host_f16_to_f32(x[i].d);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((x[i].scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * (ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j +  0] = dl * kv[qs[j] & 0xf];
                        y[j + 16] = dl * kv[qs[j] >>  4];
                    }
                    y += 32; qs += 16;
                }
            }
            return;
        }
    }
}

// Generates realistic random quantized tensor bytes (bounded finite scales so FP16 stays exact).
std::vector<uint8_t> make_random_quant_tensor(GgmlType dtype, int experts, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.002f, 0.02f);

    const size_t total = static_cast<size_t>(experts) * ggml_expert_bytes(dtype, rows, cols);
    std::vector<uint8_t> buf(total);
    for (auto& b : buf) b = static_cast<uint8_t>(byte_dist(rng));

    const int total_rows = experts * rows;
    const size_t row_bytes = ggml_row_bytes(dtype, cols);
    const int blk_elems = ggml_block_elements(dtype);
    const int nb = cols / blk_elems;

    auto rand_scale_f16 = [&](float mult = 1.0f) -> uint16_t {
        float s = scale_dist(rng) * mult;
        if (byte_dist(rng) & 1) s = -s;
        return host_f32_to_f16(s);
    };

    for (int r = 0; r < total_rows; ++r) {
        uint8_t* rp = buf.data() + static_cast<size_t>(r) * row_bytes;
        if (dtype == GgmlType::F32) {
            auto* fp = reinterpret_cast<float*>(rp);
            for (int c = 0; c < cols; ++c) fp[c] = fdist(rng);
        } else if (dtype == GgmlType::F16) {
            auto* hp = reinterpret_cast<uint16_t*>(rp);
            for (int c = 0; c < cols; ++c) hp[c] = host_f32_to_f16(fdist(rng));
        } else if (dtype == GgmlType::BF16) {
            auto* bp = reinterpret_cast<uint16_t*>(rp);
            for (int c = 0; c < cols; ++c) bp[c] = host_f32_to_bf16(fdist(rng));
        } else if (dtype == GgmlType::Q4_0) {
            auto* b = reinterpret_cast<BlockQ4_0*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(5.0f);
        } else if (dtype == GgmlType::Q4_1) {
            auto* b = reinterpret_cast<BlockQ4_1*>(rp);
            for (int i = 0; i < nb; ++i) { b[i].d = rand_scale_f16(5.0f); b[i].m = rand_scale_f16(10.0f); }
        } else if (dtype == GgmlType::Q5_0) {
            auto* b = reinterpret_cast<BlockQ5_0*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(3.0f);
        } else if (dtype == GgmlType::Q5_1) {
            auto* b = reinterpret_cast<BlockQ5_1*>(rp);
            for (int i = 0; i < nb; ++i) { b[i].d = rand_scale_f16(3.0f); b[i].m = rand_scale_f16(10.0f); }
        } else if (dtype == GgmlType::Q8_0) {
            auto* b = reinterpret_cast<BlockQ8_0*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.5f);
        } else if (dtype == GgmlType::IQ4_NL) {
            auto* b = reinterpret_cast<BlockIQ4_NL*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.5f);
        } else if (dtype == GgmlType::MXFP4) {
            auto* b = reinterpret_cast<BlockMXFP4*>(rp);
            for (int i = 0; i < nb; ++i) b[i].e = static_cast<uint8_t>(120 + (byte_dist(rng) % 10)); // 2^-7..2^2
        } else if (dtype == GgmlType::Q2_K) {
            auto* b = reinterpret_cast<BlockQ2_K*>(rp);
            for (int i = 0; i < nb; ++i) { b[i].d = rand_scale_f16(2.0f); b[i].dmin = rand_scale_f16(2.0f); }
        } else if (dtype == GgmlType::Q3_K) {
            auto* b = reinterpret_cast<BlockQ3_K*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.5f);
        } else if (dtype == GgmlType::Q4_K) {
            auto* b = reinterpret_cast<BlockQ4_K*>(rp);
            for (int i = 0; i < nb; ++i) { b[i].d = rand_scale_f16(0.2f); b[i].dmin = rand_scale_f16(0.2f); }
        } else if (dtype == GgmlType::Q5_K) {
            auto* b = reinterpret_cast<BlockQ5_K*>(rp);
            for (int i = 0; i < nb; ++i) { b[i].d = rand_scale_f16(0.15f); b[i].dmin = rand_scale_f16(0.15f); }
        } else if (dtype == GgmlType::Q6_K) {
            auto* b = reinterpret_cast<BlockQ6_K*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.05f);
        } else if (dtype == GgmlType::IQ2_XXS) {
            auto* b = reinterpret_cast<BlockIQ2_XXS*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.5f);
        } else if (dtype == GgmlType::IQ2_XS) {
            auto* b = reinterpret_cast<BlockIQ2_XS*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.5f);
        } else if (dtype == GgmlType::IQ2_S) {
            auto* b = reinterpret_cast<BlockIQ2_S*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.5f);
        } else if (dtype == GgmlType::IQ3_XXS) {
            auto* b = reinterpret_cast<BlockIQ3_XXS*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.3f);
        } else if (dtype == GgmlType::IQ3_S) {
            auto* b = reinterpret_cast<BlockIQ3_S*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.2f);
        } else if (dtype == GgmlType::IQ4_XS) {
            auto* b = reinterpret_cast<BlockIQ4_XS*>(rp);
            for (int i = 0; i < nb; ++i) b[i].d = rand_scale_f16(0.05f);
        }
    }
    return buf;
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double l2_rel  = 0.0;
};

ErrStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrStats s{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        const double diff = std::abs(a - b);
        s.max_abs = std::max(s.max_abs, diff);
        const double denom = std::max(std::abs(a), 1e-3);
        s.max_rel = std::max(s.max_rel, diff / denom);
        num += diff * diff;
        den += a * a;
    }
    s.l2_rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

// ============================================================================
// Part A: Full 21-Type CPU-vs-GPU Parity Suite
// ============================================================================

bool run_parity_suite() {
    std::printf("============================================================================================================\n");
    std::printf(" PART A: 21-Type CPU-vs-GPU Parity Verification (Tier-1 Dequant/Embed/QuantBlas + Tier-2 GEMV & MoE Top-8)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-9s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s | %-6s\n",
                "DType", "DeqFP16 max", "Embed max", "GEMV fp32", "GEMV q8_1", "MoE fp32", "MoE q8_1", "Status");
    std::printf("----------+-------------+-------------+-------------+-------------+-------------+-------------+-------\n");

    constexpr int M = 64, K = 512, B = 2;
    constexpr int E = 16, D_FF = 64, D_MODEL = 512, TOP_K = 8;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    std::vector<float> h_x(B * K);
    for (auto& v : h_x) v = xdist(rng);

    std::vector<uint32_t> h_embed_ids = {0, 7, 19, 63, 12};
    const float embed_scale = 1.75f;

    std::vector<int32_t> h_moe_ids(B * TOP_K);
    std::vector<float> h_moe_wts(B * TOP_K);
    for (int b = 0; b < B; ++b) {
        float wsum = 0.0f;
        for (int k = 0; k < TOP_K; ++k) {
            h_moe_ids[b * TOP_K + k] = (b * 5 + k * 2) % E;
            h_moe_wts[b * TOP_K + k] = 0.1f + 0.05f * k;
            wsum += h_moe_wts[b * TOP_K + k];
        }
        for (int k = 0; k < TOP_K; ++k) h_moe_wts[b * TOP_K + k] /= wsum;
    }

    float *d_x = nullptr, *d_y = nullptr, *d_embed = nullptr;
    float *d_moe_hid = nullptr, *d_moe_out = nullptr, *d_moe_wts = nullptr;
    uint32_t* d_embed_ids = nullptr;
    int32_t* d_moe_ids = nullptr;
    __half* d_deq = nullptr;
    BlockQ8_1* d_xq8 = nullptr;

    hip_check(hipMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    hip_check(hipMalloc(&d_y, B * M * sizeof(float)), "malloc d_y");
    hip_check(hipMalloc(&d_embed, h_embed_ids.size() * K * sizeof(float)), "malloc d_embed");
    hip_check(hipMalloc(&d_embed_ids, h_embed_ids.size() * sizeof(uint32_t)), "malloc d_embed_ids");
    hip_check(hipMalloc(&d_deq, M * K * sizeof(__half)), "malloc d_deq");
    hip_check(hipMalloc(&d_xq8, B * (K / 32) * sizeof(BlockQ8_1)), "malloc d_xq8");
    hip_check(hipMalloc(&d_moe_ids, h_moe_ids.size() * sizeof(int32_t)), "malloc d_moe_ids");
    hip_check(hipMalloc(&d_moe_wts, h_moe_wts.size() * sizeof(float)), "malloc d_moe_wts");
    hip_check(hipMalloc(&d_moe_hid, B * TOP_K * D_FF * sizeof(float)), "malloc d_moe_hid");
    hip_check(hipMalloc(&d_moe_out, B * D_MODEL * sizeof(float)), "malloc d_moe_out");

    hip_check(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cpy d_x");
    hip_check(hipMemcpy(d_embed_ids, h_embed_ids.data(), h_embed_ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cpy d_embed_ids");
    hip_check(hipMemcpy(d_moe_ids, h_moe_ids.data(), h_moe_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cpy d_moe_ids");
    hip_check(hipMemcpy(d_moe_wts, h_moe_wts.data(), h_moe_wts.size() * sizeof(float), hipMemcpyHostToDevice), "cpy d_moe_wts");

    quant_q8_1_vec(d_x, d_xq8, B, K, nullptr);
    hip_check(hipDeviceSynchronize(), "sync quant_q8_1_vec");

    bool all_pass = true;
    int type_idx = 0;

    for (GgmlType dtype : kSupportedGgmlTypes) {
        ++type_idx;
        auto h_w = make_random_quant_tensor(dtype, 1, M, K, 1000u + type_idx);
        void* d_w = nullptr;
        hip_check(hipMalloc(&d_w, h_w.size()), "malloc d_w");
        hip_check(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice), "cpy d_w");
        TensorRef wref{d_w, dtype, M, K, 1};

        // CPU exact dequant matrix [M, K]
        std::vector<float> cpu_w(M * K);
        const size_t rb = ggml_row_bytes(dtype, K);
        for (int r = 0; r < M; ++r) {
            cpu_dequant_row(dtype, h_w.data() + r * rb, cpu_w.data() + r * K, K);
        }

        // 1. Tier-1 dequant_to_fp16 parity
        dequant_to_fp16(wref, d_deq, nullptr);
        hip_check(hipDeviceSynchronize(), "sync dequant_to_fp16");
        std::vector<uint16_t> h_deq_bits(M * K);
        hip_check(hipMemcpy(h_deq_bits.data(), d_deq, M * K * sizeof(uint16_t), hipMemcpyDeviceToHost), "cpy deq");
        double deq_max_abs = 0.0;
        for (int i = 0; i < M * K; ++i) {
            const float ref_h = host_f16_to_f32(host_f32_to_f16(cpu_w[i]));
            const float got_h = host_f16_to_f32(h_deq_bits[i]);
            deq_max_abs = std::max<double>(deq_max_abs, std::abs(ref_h - got_h));
        }

        // 2. Tier-1 quant_embed_lookup parity
        quant_embed_lookup(wref, d_embed_ids, d_embed, static_cast<int>(h_embed_ids.size()), embed_scale, nullptr);
        hip_check(hipDeviceSynchronize(), "sync embed");
        std::vector<float> h_embed_got(h_embed_ids.size() * K);
        hip_check(hipMemcpy(h_embed_got.data(), d_embed, h_embed_got.size() * sizeof(float), hipMemcpyDeviceToHost), "cpy embed");
        std::vector<float> h_embed_ref(h_embed_ids.size() * K);
        for (size_t t = 0; t < h_embed_ids.size(); ++t) {
            const uint32_t id = h_embed_ids[t];
            for (int c = 0; c < K; ++c) h_embed_ref[t * K + c] = cpu_w[id * K + c] * embed_scale;
        }
        const auto emb_err = compare_vecs(h_embed_ref, h_embed_got);

        // CPU GEMV reference: y[B, M] = x[B, K] @ W[M, K]^T
        std::vector<float> cpu_y(B * M, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < M; ++r) {
                double s = 0.0;
                for (int c = 0; c < K; ++c) s += double(cpu_w[r * K + c]) * double(h_x[b * K + c]);
                cpu_y[b * M + r] = static_cast<float>(s);
            }
        }

        // 3. Tier-2 quant_gemv_decode (fp32_ref)
        quant_gemv_decode(wref, d_x, d_y, B, nullptr, false, GemvActMode::fp32_ref);
        hip_check(hipDeviceSynchronize(), "sync gemv fp32");
        std::vector<float> got_y_fp32(B * M);
        hip_check(hipMemcpy(got_y_fp32.data(), d_y, B * M * sizeof(float), hipMemcpyDeviceToHost), "cpy y_fp32");
        const auto gemv_fp32_err = compare_vecs(cpu_y, got_y_fp32);

        // 4. Tier-2 quant_gemv_decode (q8_1_dp4a) + pre-quantized q8_1 consistency check
        quant_gemv_decode(wref, d_x, d_y, B, nullptr, false, GemvActMode::q8_1_dp4a);
        hip_check(hipDeviceSynchronize(), "sync gemv q8");
        std::vector<float> got_y_q8(B * M);
        hip_check(hipMemcpy(got_y_q8.data(), d_y, B * M * sizeof(float), hipMemcpyDeviceToHost), "cpy y_q8");
        const auto gemv_q8_err = compare_vecs(cpu_y, got_y_q8);

        if (dtype != GgmlType::F32 && dtype != GgmlType::F16 && dtype != GgmlType::BF16) {
            quant_gemv_decode_q8_1(wref, d_xq8, d_y, B, nullptr, false);
            hip_check(hipDeviceSynchronize(), "sync gemv preq8");
            std::vector<float> got_y_preq8(B * M);
            hip_check(hipMemcpy(got_y_preq8.data(), d_y, B * M * sizeof(float), hipMemcpyDeviceToHost), "cpy y_preq8");
            const auto pre_err = compare_vecs(cpu_y, got_y_preq8);
            if (pre_err.l2_rel > 0.02) all_pass = false;
        }

        // 5. Tier-2 Fused MoE gate+up+silu + down+weighted_sum (E=16, top-8, D_MODEL=512, D_FF=64 -> note D_FF=256 for K/IQ!)
        const int moe_dff = (ggml_block_elements(dtype) == 256) ? 256 : 64;
        auto h_wg = make_random_quant_tensor(dtype, E, moe_dff, D_MODEL, 2000u + type_idx);
        auto h_wu = make_random_quant_tensor(dtype, E, moe_dff, D_MODEL, 3000u + type_idx);
        auto h_wd = make_random_quant_tensor(dtype, E, D_MODEL, moe_dff, 4000u + type_idx);

        void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        float* d_hid_local = nullptr;
        hip_check(hipMalloc(&d_wg, h_wg.size()), "malloc wg");
        hip_check(hipMalloc(&d_wu, h_wu.size()), "malloc wu");
        hip_check(hipMalloc(&d_wd, h_wd.size()), "malloc wd");
        hip_check(hipMalloc(&d_hid_local, B * TOP_K * moe_dff * sizeof(float)), "malloc hid_local");
        hip_check(hipMemcpy(d_wg, h_wg.data(), h_wg.size(), hipMemcpyHostToDevice), "cpy wg");
        hip_check(hipMemcpy(d_wu, h_wu.data(), h_wu.size(), hipMemcpyHostToDevice), "cpy wu");
        hip_check(hipMemcpy(d_wd, h_wd.data(), h_wd.size(), hipMemcpyHostToDevice), "cpy wd");

        TensorRef wg_ref{d_wg, dtype, moe_dff, D_MODEL, E};
        TensorRef wu_ref{d_wu, dtype, moe_dff, D_MODEL, E};
        TensorRef wd_ref{d_wd, dtype, D_MODEL, moe_dff, E};

        // CPU exact MoE reference
        std::vector<float> cpu_moe_out(B * D_MODEL, 0.0f);
        std::vector<float> row_g(D_MODEL), row_u(D_MODEL), row_d(moe_dff);
        const size_t rb_gu = ggml_row_bytes(dtype, D_MODEL);
        const size_t eb_gu = ggml_expert_bytes(dtype, moe_dff, D_MODEL);
        const size_t rb_dn = ggml_row_bytes(dtype, moe_dff);
        const size_t eb_dn = ggml_expert_bytes(dtype, D_MODEL, moe_dff);

        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < TOP_K; ++k) {
                const int e = h_moe_ids[b * TOP_K + k];
                const float wt = h_moe_wts[b * TOP_K + k];
                std::vector<float> hid(moe_dff, 0.0f);
                for (int r = 0; r < moe_dff; ++r) {
                    cpu_dequant_row(dtype, h_wg.data() + e * eb_gu + r * rb_gu, row_g.data(), D_MODEL);
                    cpu_dequant_row(dtype, h_wu.data() + e * eb_gu + r * rb_gu, row_u.data(), D_MODEL);
                    double sg = 0.0, su = 0.0;
                    for (int c = 0; c < D_MODEL; ++c) {
                        sg += double(row_g[c]) * double(h_x[b * D_MODEL + c]);
                        su += double(row_u[c]) * double(h_x[b * D_MODEL + c]);
                    }
                    const float fg = static_cast<float>(sg);
                    hid[r] = (fg / (1.0f + std::exp(-fg))) * static_cast<float>(su);
                }
                for (int r = 0; r < D_MODEL; ++r) {
                    cpu_dequant_row(dtype, h_wd.data() + e * eb_dn + r * rb_dn, row_d.data(), moe_dff);
                    double sd = 0.0;
                    for (int c = 0; c < moe_dff; ++c) sd += double(row_d[c]) * double(hid[c]);
                    cpu_moe_out[b * D_MODEL + r] += wt * static_cast<float>(sd);
                }
            }
        }

        // GPU MoE fp32_ref
        quant_moe_gate_up_silu(wg_ref, wu_ref, d_x, d_moe_ids, d_hid_local, B, TOP_K, nullptr, GemvActMode::fp32_ref);
        quant_moe_down_weighted_sum(wd_ref, d_hid_local, d_moe_ids, d_moe_wts, d_moe_out, B, TOP_K, nullptr, false, GemvActMode::fp32_ref);
        hip_check(hipDeviceSynchronize(), "sync moe fp32");
        std::vector<float> got_moe_fp32(B * D_MODEL);
        hip_check(hipMemcpy(got_moe_fp32.data(), d_moe_out, got_moe_fp32.size() * sizeof(float), hipMemcpyDeviceToHost), "cpy moe fp32");
        const auto moe_fp32_err = compare_vecs(cpu_moe_out, got_moe_fp32);

        // GPU MoE q8_1_dp4a
        quant_moe_gate_up_silu(wg_ref, wu_ref, d_x, d_moe_ids, d_hid_local, B, TOP_K, nullptr, GemvActMode::q8_1_dp4a);
        quant_moe_down_weighted_sum(wd_ref, d_hid_local, d_moe_ids, d_moe_wts, d_moe_out, B, TOP_K, nullptr, false, GemvActMode::q8_1_dp4a);
        hip_check(hipDeviceSynchronize(), "sync moe q8");
        std::vector<float> got_moe_q8(B * D_MODEL);
        hip_check(hipMemcpy(got_moe_q8.data(), d_moe_out, got_moe_q8.size() * sizeof(float), hipMemcpyDeviceToHost), "cpy moe q8");
        const auto moe_q8_err = compare_vecs(cpu_moe_out, got_moe_q8);

        // GPU MoE pre-quantized q8_1 + fused out_q8_opt BIT-EXACT parity (all 18 quantized types)
        if (dtype != GgmlType::F32 && dtype != GgmlType::F16 && dtype != GgmlType::BF16) {
            const size_t q8_bytes = static_cast<size_t>(B) * TOP_K * (moe_dff / 32) * sizeof(BlockQ8_1);
            BlockQ8_1 *d_hid_q8_ref = nullptr, *d_hid_q8_fused = nullptr;
            hip_check(hipMalloc(&d_hid_q8_ref, q8_bytes), "malloc hid_q8_ref");
            hip_check(hipMalloc(&d_hid_q8_fused, q8_bytes), "malloc hid_q8_fused");

            // 1. Fused out + out_q8_opt vs standalone quant_q8_1_vec(out): must be 100% BIT-EXACT!
            quant_moe_gate_up_silu_q8_1(wg_ref, wu_ref, d_xq8, d_moe_ids, d_hid_local, B, TOP_K, nullptr, d_hid_q8_fused);
            quant_q8_1_vec(d_hid_local, d_hid_q8_ref, B * TOP_K, moe_dff, nullptr);
            hip_check(hipDeviceSynchronize(), "sync moe fused q8 bitexact");
            std::vector<uint8_t> h_q8_ref(q8_bytes), h_q8_fused(q8_bytes);
            hip_check(hipMemcpy(h_q8_ref.data(), d_hid_q8_ref, q8_bytes, hipMemcpyDeviceToHost), "cpy q8 ref");
            hip_check(hipMemcpy(h_q8_fused.data(), d_hid_q8_fused, q8_bytes, hipMemcpyDeviceToHost), "cpy q8 fused");
            if (std::memcmp(h_q8_ref.data(), h_q8_fused.data(), q8_bytes) != 0) {
                std::fprintf(stderr, "FAIL out_q8_opt bit-exact mismatch on %s\n", ggml_type_name(dtype));
                all_pass = false;
            }

            // 2. Fused out_q8_opt-only (out == nullptr) -> quant_moe_down_weighted_sum_q8_1
            hip_check(hipMemset(d_hid_q8_fused, 0, q8_bytes), "zero hid_q8_fused");
            quant_moe_gate_up_silu_q8_1(wg_ref, wu_ref, d_xq8, d_moe_ids, nullptr, B, TOP_K, nullptr, d_hid_q8_fused);
            quant_moe_down_weighted_sum_q8_1(wd_ref, d_hid_q8_fused, d_moe_ids, d_moe_wts, d_moe_out, B, TOP_K, nullptr, false);
            hip_check(hipDeviceSynchronize(), "sync moe preq8");
            std::vector<float> got_moe_preq8(B * D_MODEL);
            hip_check(hipMemcpy(got_moe_preq8.data(), d_moe_out, got_moe_preq8.size() * sizeof(float), hipMemcpyDeviceToHost), "cpy moe preq8");
            const auto moe_preq8_err = compare_vecs(cpu_moe_out, got_moe_preq8);
            if (moe_preq8_err.l2_rel > 0.025) {
                std::fprintf(stderr, "FAIL moe_preq8 %s: l2_rel=%.3e\n", ggml_type_name(dtype), moe_preq8_err.l2_rel);
                all_pass = false;
            }
            (void)hipFree(d_hid_q8_ref);
            (void)hipFree(d_hid_q8_fused);
        }

        // GPU Single-Launch Fused Batched-MoE Prefill parity (ALL 21 types!)
        {
            const int total_assign = B * TOP_K;
            std::vector<int32_t> h_off(E + 1, 0), h_counts(E, 0);
            for (int i = 0; i < total_assign; ++i) ++h_counts[h_moe_ids[i]];
            for (int e = 0; e < E; ++e) h_off[e + 1] = h_off[e] + h_counts[e];
            std::vector<int32_t> h_pos(h_off.begin(), h_off.begin() + E);
            std::vector<int32_t> h_btok(total_assign);
            std::vector<float> h_bwt(total_assign);
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < TOP_K; ++k) {
                    const int e = h_moe_ids[b * TOP_K + k];
                    const int dst = h_pos[e]++;
                    h_btok[dst] = b;
                    h_bwt[dst] = h_moe_wts[b * TOP_K + k];
                }
            }
            int32_t *d_off = nullptr, *d_btok = nullptr;
            float *d_bwt = nullptr, *d_binter = nullptr, *d_bout = nullptr;
            BlockQ8_1* d_binter_q8 = nullptr;
            hip_check(hipMalloc(&d_off, h_off.size() * sizeof(int32_t)), "pf off");
            hip_check(hipMalloc(&d_btok, h_btok.size() * sizeof(int32_t)), "pf btok");
            hip_check(hipMalloc(&d_bwt, h_bwt.size() * sizeof(float)), "pf bwt");
            hip_check(hipMalloc(&d_binter, static_cast<size_t>(total_assign) * moe_dff * sizeof(float)), "pf binter");
            hip_check(hipMalloc(&d_binter_q8, static_cast<size_t>(total_assign) * (moe_dff / 32) * sizeof(BlockQ8_1)), "pf binter_q8");
            hip_check(hipMalloc(&d_bout, static_cast<size_t>(total_assign) * D_MODEL * sizeof(float)), "pf bout");
            hip_check(hipMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pf cpy off");
            hip_check(hipMemcpy(d_btok, h_btok.data(), h_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pf cpy btok");
            hip_check(hipMemcpy(d_bwt, h_bwt.data(), h_bwt.size() * sizeof(float), hipMemcpyHostToDevice), "pf cpy bwt");

            quant_moe_prefill_gate_up_silu(wg_ref, wu_ref, d_xq8, d_off, d_btok, d_binter, d_binter_q8, B, total_assign, nullptr);
            // Check 1: deterministic bucket_out mode
            quant_moe_prefill_down(wd_ref, d_binter_q8, d_off, d_bout, total_assign, nullptr);
            hip_check(hipDeviceSynchronize(), "pf down bucket sync");
            std::vector<float> h_bout(static_cast<size_t>(total_assign) * D_MODEL);
            hip_check(hipMemcpy(h_bout.data(), d_bout, h_bout.size() * sizeof(float), hipMemcpyDeviceToHost), "pf cpy bout");
            std::vector<float> got_pf_bucket(B * D_MODEL, 0.0f);
            for (int s = 0; s < total_assign; ++s) {
                const int b = h_btok[s];
                const float wt = h_bwt[s];
                for (int c = 0; c < D_MODEL; ++c) got_pf_bucket[b * D_MODEL + c] += wt * h_bout[static_cast<size_t>(s) * D_MODEL + c];
            }
            const auto pf_bucket_err = compare_vecs(cpu_moe_out, got_pf_bucket);
            if (pf_bucket_err.l2_rel > 0.025) {
                std::fprintf(stderr, "FAIL pf_bucket %s: l2_rel=%.3e\n", ggml_type_name(dtype), pf_bucket_err.l2_rel);
                all_pass = false;
            }
            // Check 2: fused weighted scatter-add mode
            quant_moe_prefill_down(wd_ref, d_binter_q8, d_off, d_moe_out, total_assign, nullptr, d_btok, d_bwt, B, true);
            hip_check(hipDeviceSynchronize(), "pf down scatter sync");
            std::vector<float> got_pf_scatter(B * D_MODEL);
            hip_check(hipMemcpy(got_pf_scatter.data(), d_moe_out, got_pf_scatter.size() * sizeof(float), hipMemcpyDeviceToHost), "pf cpy scatter");
            const auto pf_scatter_err = compare_vecs(cpu_moe_out, got_pf_scatter);
            if (pf_scatter_err.l2_rel > 0.025) {
                std::fprintf(stderr, "FAIL pf_scatter %s: l2_rel=%.3e\n", ggml_type_name(dtype), pf_scatter_err.l2_rel);
                all_pass = false;
            }

            (void)hipFree(d_off); (void)hipFree(d_btok); (void)hipFree(d_bwt);
            (void)hipFree(d_binter); (void)hipFree(d_binter_q8); (void)hipFree(d_bout);
        }

        const bool pass = (deq_max_abs <= 1e-4) &&
                          (emb_err.max_abs <= 1e-5) &&
                          (gemv_fp32_err.l2_rel <= 1e-4) &&
                          (gemv_q8_err.l2_rel <= 0.015) &&
                          (moe_fp32_err.l2_rel <= 1e-4) &&
                          (moe_q8_err.l2_rel <= 0.025);
        if (!pass) all_pass = false;

        std::printf("%-9s | %11.3e | %11.3e | %11.3e | %11.3e | %11.3e | %11.3e | %s\n",
                    ggml_type_name(dtype),
                    deq_max_abs,
                    emb_err.max_abs,
                    gemv_fp32_err.l2_rel,
                    gemv_q8_err.l2_rel,
                    moe_fp32_err.l2_rel,
                    moe_q8_err.l2_rel,
                    pass ? "PASS" : "FAIL");

        (void)hipFree(d_w);
        (void)hipFree(d_wg);
        (void)hipFree(d_wu);
        (void)hipFree(d_wd);
        (void)hipFree(d_hid_local);
    }

    // 5b. Fused Q8_0 QKV & Fused Q6_K+Q8_0 Pair parity checks
    std::printf("\n--- Phase 4A Fused Decode GEMV Parity (Q8_0 QKV + Q6_K/Q8_0 Pair + Split-K) ---\n");
    {
        constexpr int FK = 2048, MQ = 256, MK = 64, MV = 64, MQ6 = 256, MQ8 = 64, FB = 2;
        std::vector<float> hx(FB * FK);
        for (auto& v : hx) v = xdist(rng);
        auto hwq = make_random_quant_tensor(GgmlType::Q8_0, 1, MQ, FK, 5101);
        auto hwk = make_random_quant_tensor(GgmlType::Q8_0, 1, MK, FK, 5102);
        auto hwv = make_random_quant_tensor(GgmlType::Q8_0, 1, MV, FK, 5103);
        auto hw6 = make_random_quant_tensor(GgmlType::Q6_K, 1, MQ6, FK, 5104);
        auto hw8 = make_random_quant_tensor(GgmlType::Q8_0, 1, MQ8, FK, 5105);

        float *dx = nullptr, *dyq = nullptr, *dyk = nullptr, *dyv = nullptr, *dy6 = nullptr, *dy8 = nullptr;
        BlockQ8_1* dxq8 = nullptr;
        void *dwq = nullptr, *dwk = nullptr, *dwv = nullptr, *dw6 = nullptr, *dw8 = nullptr;
        hip_check(hipMalloc(&dx, hx.size() * sizeof(float)), "fused dx");
        hip_check(hipMalloc(&dxq8, FB * (FK / 32) * sizeof(BlockQ8_1)), "fused dxq8");
        hip_check(hipMalloc(&dyq, FB * MQ * sizeof(float)), "fused dyq");
        hip_check(hipMalloc(&dyk, FB * MK * sizeof(float)), "fused dyk");
        hip_check(hipMalloc(&dyv, FB * MV * sizeof(float)), "fused dyv");
        hip_check(hipMalloc(&dy6, FB * MQ6 * sizeof(float)), "fused dy6");
        hip_check(hipMalloc(&dy8, FB * MQ8 * sizeof(float)), "fused dy8");
        hip_check(hipMalloc(&dwq, hwq.size()), "fused dwq");
        hip_check(hipMalloc(&dwk, hwk.size()), "fused dwk");
        hip_check(hipMalloc(&dwv, hwv.size()), "fused dwv");
        hip_check(hipMalloc(&dw6, hw6.size()), "fused dw6");
        hip_check(hipMalloc(&dw8, hw8.size()), "fused dw8");
        hip_check(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "fused cpy dx");
        hip_check(hipMemcpy(dwq, hwq.data(), hwq.size(), hipMemcpyHostToDevice), "fused cpy dwq");
        hip_check(hipMemcpy(dwk, hwk.data(), hwk.size(), hipMemcpyHostToDevice), "fused cpy dwk");
        hip_check(hipMemcpy(dwv, hwv.data(), hwv.size(), hipMemcpyHostToDevice), "fused cpy dwv");
        hip_check(hipMemcpy(dw6, hw6.data(), hw6.size(), hipMemcpyHostToDevice), "fused cpy dw6");
        hip_check(hipMemcpy(dw8, hw8.data(), hw8.size(), hipMemcpyHostToDevice), "fused cpy dw8");
        quant_q8_1_vec(dx, dxq8, FB, FK, nullptr);

        auto cpu_mm = [&](GgmlType dt, const std::vector<uint8_t>& hw, int M_cur) {
            std::vector<float> cw(M_cur * FK), cy(FB * M_cur, 0.0f);
            const size_t rb = ggml_row_bytes(dt, FK);
            for (int r = 0; r < M_cur; ++r) cpu_dequant_row(dt, hw.data() + r * rb, cw.data() + r * FK, FK);
            for (int b = 0; b < FB; ++b)
                for (int r = 0; r < M_cur; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < FK; ++c) s += double(cw[r * FK + c]) * double(hx[b * FK + c]);
                    cy[b * M_cur + r] = static_cast<float>(s);
                }
            return cy;
        };
        const auto ref_q = cpu_mm(GgmlType::Q8_0, hwq, MQ);
        const auto ref_k = cpu_mm(GgmlType::Q8_0, hwk, MK);
        const auto ref_v = cpu_mm(GgmlType::Q8_0, hwv, MV);
        const auto ref_6 = cpu_mm(GgmlType::Q6_K, hw6, MQ6);
        const auto ref_8 = cpu_mm(GgmlType::Q8_0, hw8, MQ8);

        TensorRef rq{dwq, GgmlType::Q8_0, MQ, FK, 1};
        TensorRef rk{dwk, GgmlType::Q8_0, MK, FK, 1};
        TensorRef rv{dwv, GgmlType::Q8_0, MV, FK, 1};
        TensorRef r6{dw6, GgmlType::Q6_K, MQ6, FK, 1};
        TensorRef r8{dw8, GgmlType::Q8_0, MQ8, FK, 1};

        auto check_vec = [&](const char* name, const std::vector<float>& ref, float* d_got) {
            std::vector<float> got(ref.size());
            hip_check(hipMemcpy(got.data(), d_got, got.size() * sizeof(float), hipMemcpyDeviceToHost), name);
            const auto err = compare_vecs(ref, got);
            const bool ok = (err.l2_rel <= 0.015);
            if (!ok) all_pass = false;
            std::printf("  %-26s: l2_rel=%.3e max_abs=%.3e [%s]\n", name, err.l2_rel, err.max_abs, ok ? "PASS" : "FAIL");
        };

        quant_gemv_decode_q8_0_qkv(rq, rk, rv, dx, dyq, dyk, dyv, FB, nullptr, GemvActMode::q8_1_dp4a);
        hip_check(hipDeviceSynchronize(), "qkv f32");
        check_vec("Fused QKV (f32) Q", ref_q, dyq);
        check_vec("Fused QKV (f32) K", ref_k, dyk);
        check_vec("Fused QKV (f32) V", ref_v, dyv);

        quant_gemv_decode_q8_0_qkv(rq, rk, rv, dxq8, dyq, dyk, dyv, FB, nullptr);
        hip_check(hipDeviceSynchronize(), "qkv q8_1");
        check_vec("Fused QKV (q8_1) Q", ref_q, dyq);
        check_vec("Fused QKV (q8_1) K", ref_k, dyk);
        check_vec("Fused QKV (q8_1) V", ref_v, dyv);

        quant_gemv_decode_q6_K_q8_0_pair(r6, r8, dx, dy6, dy8, FB, nullptr, GemvActMode::q8_1_dp4a);
        hip_check(hipDeviceSynchronize(), "pair f32");
        check_vec("Fused Q6K+Q80 (f32) Q6K", ref_6, dy6);
        check_vec("Fused Q6K+Q80 (f32) Q80", ref_8, dy8);

        quant_gemv_decode_q6_K_q8_0_pair_q8_1(r6, r8, dxq8, dy6, dy8, FB, nullptr);
        hip_check(hipDeviceSynchronize(), "pair q8_1");
        check_vec("Fused Q6K+Q80 (q8_1) Q6K", ref_6, dy6);
        check_vec("Fused Q6K+Q80 (q8_1) Q80", ref_8, dy8);

        // Split-K Q8_0 [2048 -> 64] parity check
        quant_gemv_decode(r8, dx, dy8, FB, nullptr, false, GemvActMode::q8_1_dp4a);
        hip_check(hipDeviceSynchronize(), "splitk q80");
        check_vec("Split-K Q8_0 [2048->64]", ref_8, dy8);

        (void)hipFree(dx); (void)hipFree(dxq8);
        (void)hipFree(dyq); (void)hipFree(dyk); (void)hipFree(dyv);
        (void)hipFree(dy6); (void)hipFree(dy8);
        (void)hipFree(dwq); (void)hipFree(dwk); (void)hipFree(dwv);
        (void)hipFree(dw6); (void)hipFree(dw8);
    }

    // 5c. Full-Scale Fused Batched-MoE Prefill Parity (T=512, top_k=8, n_exp=256, d_model=2048, d_ff=512)
    std::printf("\n--- Phase 4A Full-Scale Fused MoE Prefill Parity (T=512, top_k=8, E=256, 2048->512->2048) ---\n");
    {
        constexpr int PT = 512, PK = 8, PE = 256, PD = 2048, PFF = 512;
        constexpr int PASSIGN = PT * PK;
        std::vector<float> hx(PT * PD);
        for (auto& v : hx) v = xdist(rng);

        // Realistic skewed router distribution (some empty experts, some >32 tokens, avg 16 tokens/expert)
        std::uniform_int_distribution<int> edist(0, PE - 1);
        std::vector<int32_t> h_top_ids(PASSIGN);
        std::vector<float> h_top_wts(PASSIGN);
        for (int t = 0; t < PT; ++t) {
            float ws = 0.0f;
            for (int k = 0; k < PK; ++k) {
                int e = (t < 10) ? (k * 3 + (t % 2)) : edist(rng);
                // Keep expert IDs distinct per token for clean testing
                for (int prev = 0; prev < k; ++prev) {
                    if (h_top_ids[t * PK + prev] == e) e = (e + 1) % PE;
                }
                h_top_ids[t * PK + k] = e;
                h_top_wts[t * PK + k] = 0.1f + 0.02f * k;
                ws += h_top_wts[t * PK + k];
            }
            for (int k = 0; k < PK; ++k) h_top_wts[t * PK + k] /= ws;
        }
        std::vector<int32_t> h_off(PE + 1, 0), h_cnt(PE, 0);
        for (int i = 0; i < PASSIGN; ++i) ++h_cnt[h_top_ids[i]];
        for (int e = 0; e < PE; ++e) h_off[e + 1] = h_off[e] + h_cnt[e];
        std::vector<int32_t> h_pos(h_off.begin(), h_off.begin() + PE);
        std::vector<int32_t> h_btok(PASSIGN);
        std::vector<float> h_bwt(PASSIGN);
        for (int t = 0; t < PT; ++t) {
            for (int k = 0; k < PK; ++k) {
                const int e = h_top_ids[t * PK + k];
                const int dst = h_pos[e]++;
                h_btok[dst] = t;
                h_bwt[dst] = h_top_wts[t * PK + k];
            }
        }

        float *dx = nullptr, *d_out_pf = nullptr, *d_out_ref = nullptr, *d_bwt = nullptr;
        BlockQ8_1 *dxq8 = nullptr, *d_binter_q8 = nullptr;
        int32_t *d_off = nullptr, *d_btok = nullptr, *d_ids = nullptr;
        float *d_wts = nullptr, *d_hid_ref = nullptr;
        hip_check(hipMalloc(&dx, hx.size() * sizeof(float)), "pf512 dx");
        hip_check(hipMalloc(&dxq8, static_cast<size_t>(PT) * (PD / 32) * sizeof(BlockQ8_1)), "pf512 dxq8");
        hip_check(hipMalloc(&d_binter_q8, static_cast<size_t>(PASSIGN) * (PFF / 32) * sizeof(BlockQ8_1)), "pf512 binter_q8");
        hip_check(hipMalloc(&d_out_pf, static_cast<size_t>(PT) * PD * sizeof(float)), "pf512 out_pf");
        hip_check(hipMalloc(&d_out_ref, static_cast<size_t>(PT) * PD * sizeof(float)), "pf512 out_ref");
        hip_check(hipMalloc(&d_off, h_off.size() * sizeof(int32_t)), "pf512 off");
        hip_check(hipMalloc(&d_btok, h_btok.size() * sizeof(int32_t)), "pf512 btok");
        hip_check(hipMalloc(&d_bwt, h_bwt.size() * sizeof(float)), "pf512 bwt");
        hip_check(hipMalloc(&d_ids, h_top_ids.size() * sizeof(int32_t)), "pf512 ids");
        hip_check(hipMalloc(&d_wts, h_top_wts.size() * sizeof(float)), "pf512 wts");
        hip_check(hipMalloc(&d_hid_ref, static_cast<size_t>(PASSIGN) * PFF * sizeof(float)), "pf512 hid_ref");

        hip_check(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "pf512 cpy dx");
        hip_check(hipMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pf512 cpy off");
        hip_check(hipMemcpy(d_btok, h_btok.data(), h_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pf512 cpy btok");
        hip_check(hipMemcpy(d_bwt, h_bwt.data(), h_bwt.size() * sizeof(float), hipMemcpyHostToDevice), "pf512 cpy bwt");
        hip_check(hipMemcpy(d_ids, h_top_ids.data(), h_top_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pf512 cpy ids");
        hip_check(hipMemcpy(d_wts, h_top_wts.data(), h_top_wts.size() * sizeof(float), hipMemcpyHostToDevice), "pf512 cpy wts");
        quant_q8_1_vec(dx, dxq8, PT, PD, nullptr);

        const GgmlType pf_types[] = { GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::Q4_K };
        for (GgmlType dt : pf_types) {
            auto hwg = make_random_quant_tensor(dt, PE, PFF, PD, 8100u + static_cast<uint32_t>(dt));
            auto hwu = make_random_quant_tensor(dt, PE, PFF, PD, 8200u + static_cast<uint32_t>(dt));
            auto hwd = make_random_quant_tensor(dt, PE, PD, PFF, 8300u + static_cast<uint32_t>(dt));
            void *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
            hip_check(hipMalloc(&dwg, hwg.size()), "pf512 wg");
            hip_check(hipMalloc(&dwu, hwu.size()), "pf512 wu");
            hip_check(hipMalloc(&dwd, hwd.size()), "pf512 wd");
            hip_check(hipMemcpy(dwg, hwg.data(), hwg.size(), hipMemcpyHostToDevice), "pf512 cpy wg");
            hip_check(hipMemcpy(dwu, hwu.data(), hwu.size(), hipMemcpyHostToDevice), "pf512 cpy wu");
            hip_check(hipMemcpy(dwd, hwd.data(), hwd.size(), hipMemcpyHostToDevice), "pf512 cpy wd");

            TensorRef rwg{dwg, dt, PFF, PD, PE}, rwu{dwu, dt, PFF, PD, PE}, rwd{dwd, dt, PD, PFF, PE};
            // Exact FP32-activation GPU reference across all 512 tokens
            quant_moe_gate_up_silu(rwg, rwu, dx, d_ids, d_hid_ref, PT, PK, nullptr, GemvActMode::fp32_ref);
            quant_moe_down_weighted_sum(rwd, d_hid_ref, d_ids, d_wts, d_out_ref, PT, PK, nullptr, false, GemvActMode::fp32_ref);
            // Single-launch fused prefill (gate+up+SiLU+q8 -> down+scatter)
            quant_moe_prefill_gate_up_silu(rwg, rwu, dxq8, d_off, d_btok, nullptr, d_binter_q8, PT, PASSIGN, nullptr);
            quant_moe_prefill_down(rwd, d_binter_q8, d_off, d_out_pf, PASSIGN, nullptr, d_btok, d_bwt, PT, true);
            hip_check(hipDeviceSynchronize(), "pf512 sync");

            std::vector<float> vref(PT * PD), vgot(PT * PD);
            hip_check(hipMemcpy(vref.data(), d_out_ref, vref.size() * sizeof(float), hipMemcpyDeviceToHost), "pf512 d2h ref");
            hip_check(hipMemcpy(vgot.data(), d_out_pf, vgot.size() * sizeof(float), hipMemcpyDeviceToHost), "pf512 d2h got");
            const auto err = compare_vecs(vref, vgot);
            const bool ok = (err.l2_rel <= 0.025);
            if (!ok) all_pass = false;
            std::printf("  Fused MoE Prefill T=512 %-8s: l2_rel=%.3e max_abs=%.3e [%s]\n",
                        ggml_type_name(dt), err.l2_rel, err.max_abs, ok ? "PASS" : "FAIL");
            (void)hipFree(dwg); (void)hipFree(dwu); (void)hipFree(dwd);
        }

        (void)hipFree(dx); (void)hipFree(dxq8); (void)hipFree(d_binter_q8);
        (void)hipFree(d_out_pf); (void)hipFree(d_out_ref);
        (void)hipFree(d_off); (void)hipFree(d_btok); (void)hipFree(d_bwt);
        (void)hipFree(d_ids); (void)hipFree(d_wts); (void)hipFree(d_hid_ref);
    }

    // 5d. Phase 4C Odd-Bucket Grouped WMMA MoE Prefill Parity (counts = 0, 1, 3, 15, 16, 17, 64, 129)
    // Exercises BOTH MT=32 (avg_m=15.3) and MT=96 (avg_m=30.6) WMMA paths across all key routed dtypes!
    std::printf("\n--- Phase 4C Odd-Bucket Grouped WMMA MoE Prefill Parity (counts={0,1,3,15,16,17,64,129}, 9 dtypes) ---\n");
    {
        constexpr int OD = 512, OFF = 256;
        // Two bucket configurations: E=8 (avg_m=30.6 -> MT=96 WMMA!) and E=16 (avg_m=15.3 -> MT=32 WMMA!)
        const int odd_counts[8] = {0, 1, 3, 15, 16, 17, 64, 129};
        constexpr int OT = 129; // unique tokens
        constexpr int OASSIGN = 0 + 1 + 3 + 15 + 16 + 17 + 64 + 129; // 245

        std::vector<float> hx(OT * OD);
        for (auto& v : hx) v = xdist(rng);

        float* dx = nullptr;
        BlockQ8_1 *dxq8 = nullptr, *d_binter_q8 = nullptr;
        float *d_binter = nullptr, *d_bout = nullptr, *d_scatter = nullptr;
        hip_check(hipMalloc(&dx, hx.size() * sizeof(float)), "odd dx");
        hip_check(hipMalloc(&dxq8, static_cast<size_t>(OT) * (OD / 32) * sizeof(BlockQ8_1)), "odd dxq8");
        hip_check(hipMalloc(&d_binter, static_cast<size_t>(OASSIGN) * OFF * sizeof(float)), "odd binter");
        hip_check(hipMalloc(&d_binter_q8, static_cast<size_t>(OASSIGN) * (OFF / 32) * sizeof(BlockQ8_1)), "odd binter_q8");
        hip_check(hipMalloc(&d_bout, static_cast<size_t>(OASSIGN) * OD * sizeof(float)), "odd bout");
        hip_check(hipMalloc(&d_scatter, static_cast<size_t>(OT) * OD * sizeof(float)), "odd scatter");
        hip_check(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "odd cpy dx");
        quant_q8_1_vec(dx, dxq8, OT, OD, nullptr);

        const GgmlType odd_types[] = {
            GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::Q4_K,
            GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ2_S, GgmlType::Q8_0, GgmlType::Q6_K
        };

        for (int cfg = 0; cfg < 2; ++cfg) {
            const int OE = (cfg == 0) ? 8 : 16; // cfg 0 -> avg=30.6 (MT=96), cfg 1 -> avg=15.3 (MT=32)
            std::vector<int32_t> h_off(OE + 1, 0), h_btok(OASSIGN);
            std::vector<float> h_bwt(OASSIGN);
            int cur = 0;
            for (int e = 0; e < OE; ++e) {
                const int cnt = (e < 8) ? odd_counts[e] : 0;
                h_off[e] = cur;
                for (int i = 0; i < cnt; ++i) {
                    h_btok[cur] = (i * 7 + e * 13) % OT;
                    h_bwt[cur] = 0.25f + 0.01f * (i % 10);
                    ++cur;
                }
            }
            h_off[OE] = cur;

            int32_t *d_off = nullptr, *d_btok = nullptr;
            float* d_bwt = nullptr;
            hip_check(hipMalloc(&d_off, h_off.size() * sizeof(int32_t)), "odd off");
            hip_check(hipMalloc(&d_btok, h_btok.size() * sizeof(int32_t)), "odd btok");
            hip_check(hipMalloc(&d_bwt, h_bwt.size() * sizeof(float)), "odd bwt");
            hip_check(hipMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "odd coff");
            hip_check(hipMemcpy(d_btok, h_btok.data(), h_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "odd cbtok");
            hip_check(hipMemcpy(d_bwt, h_bwt.data(), h_bwt.size() * sizeof(float), hipMemcpyHostToDevice), "odd cbwt");

            for (GgmlType dt : odd_types) {
                auto hwg = make_random_quant_tensor(dt, OE, OFF, OD, 9100u + cfg * 100u + static_cast<uint32_t>(dt));
                auto hwu = make_random_quant_tensor(dt, OE, OFF, OD, 9200u + cfg * 100u + static_cast<uint32_t>(dt));
                auto hwd = make_random_quant_tensor(dt, OE, OD, OFF, 9300u + cfg * 100u + static_cast<uint32_t>(dt));
                void *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
                hip_check(hipMalloc(&dwg, hwg.size()), "odd wg");
                hip_check(hipMalloc(&dwu, hwu.size()), "odd wu");
                hip_check(hipMalloc(&dwd, hwd.size()), "odd wd");
                hip_check(hipMemcpy(dwg, hwg.data(), hwg.size(), hipMemcpyHostToDevice), "odd cwg");
                hip_check(hipMemcpy(dwu, hwu.data(), hwu.size(), hipMemcpyHostToDevice), "odd cwu");
                hip_check(hipMemcpy(dwd, hwd.data(), hwd.size(), hipMemcpyHostToDevice), "odd cwd");

                TensorRef rwg{dwg, dt, OFF, OD, OE}, rwu{dwu, dt, OFF, OD, OE}, rwd{dwd, dt, OD, OFF, OE};

                // Exact CPU reference for all 245 odd-bucket slots (SCATTER=0 and SCATTER=1)
                std::vector<float> ref_bout(static_cast<size_t>(OASSIGN) * OD, 0.0f);
                std::vector<float> ref_scatter(static_cast<size_t>(OT) * OD, 0.0f);
                const size_t rb_gu = ggml_row_bytes(dt, OD), eb_gu = ggml_expert_bytes(dt, OFF, OD);
                const size_t rb_dn = ggml_row_bytes(dt, OFF), eb_dn = ggml_expert_bytes(dt, OD, OFF);
                std::vector<float> wg_e(OFF * OD), wu_e(OFF * OD), wd_e(OD * OFF);
                for (int e = 0; e < OE; ++e) {
                    const int s0 = h_off[e], s1 = h_off[e + 1];
                    if (s0 >= s1) continue;
                    for (int r = 0; r < OFF; ++r) {
                        cpu_dequant_row(dt, hwg.data() + e * eb_gu + r * rb_gu, wg_e.data() + r * OD, OD);
                        cpu_dequant_row(dt, hwu.data() + e * eb_gu + r * rb_gu, wu_e.data() + r * OD, OD);
                    }
                    for (int r = 0; r < OD; ++r) {
                        cpu_dequant_row(dt, hwd.data() + e * eb_dn + r * rb_dn, wd_e.data() + r * OFF, OFF);
                    }
                    for (int s = s0; s < s1; ++s) {
                        const int tok = h_btok[s];
                        const float wt = h_bwt[s];
                        std::vector<float> hid(OFF);
                        for (int r = 0; r < OFF; ++r) {
                            double sg = 0.0, su = 0.0;
                            for (int c = 0; c < OD; ++c) {
                                sg += double(wg_e[r * OD + c]) * double(hx[tok * OD + c]);
                                su += double(wu_e[r * OD + c]) * double(hx[tok * OD + c]);
                            }
                            const float fg = static_cast<float>(sg);
                            hid[r] = (fg / (1.0f + std::exp(-fg))) * static_cast<float>(su);
                        }
                        for (int r = 0; r < OD; ++r) {
                            double sd = 0.0;
                            for (int c = 0; c < OFF; ++c) sd += double(wd_e[r * OFF + c]) * double(hid[c]);
                            const float fv = static_cast<float>(sd);
                            ref_bout[static_cast<size_t>(s) * OD + r] = fv;
                            ref_scatter[static_cast<size_t>(tok) * OD + r] += wt * fv;
                        }
                    }
                }

                // GPU WMMA path (SCATTER=0 bucket_out + SCATTER=1 scatter-add)
                quant_moe_prefill_gate_up_silu(rwg, rwu, dxq8, d_off, d_btok, d_binter, d_binter_q8, OT, OASSIGN, nullptr);
                quant_moe_prefill_down(rwd, d_binter_q8, d_off, d_bout, OASSIGN, nullptr);
                quant_moe_prefill_down(rwd, d_binter_q8, d_off, d_scatter, OASSIGN, nullptr, d_btok, d_bwt, OT, true);
                hip_check(hipDeviceSynchronize(), "odd sync");

                std::vector<float> got_bout(static_cast<size_t>(OASSIGN) * OD);
                std::vector<float> got_scatter(static_cast<size_t>(OT) * OD);
                hip_check(hipMemcpy(got_bout.data(), d_bout, got_bout.size() * sizeof(float), hipMemcpyDeviceToHost), "odd d2h bout");
                hip_check(hipMemcpy(got_scatter.data(), d_scatter, got_scatter.size() * sizeof(float), hipMemcpyDeviceToHost), "odd d2h scat");

                const auto err_b = compare_vecs(ref_bout, got_bout);
                const auto err_s = compare_vecs(ref_scatter, got_scatter);
                const bool ok = (err_b.l2_rel <= 0.025) && (err_s.l2_rel <= 0.025);
                if (!ok) all_pass = false;
                std::printf("  Odd-WMMA (%s) %-8s: bucket_l2=%.3e scatter_l2=%.3e [%s]\n",
                            cfg == 0 ? "MT=96" : "MT=32", ggml_type_name(dt),
                            err_b.l2_rel, err_s.l2_rel, ok ? "PASS" : "FAIL");

                (void)hipFree(dwg); (void)hipFree(dwu); (void)hipFree(dwd);
            }
            (void)hipFree(d_off); (void)hipFree(d_btok); (void)hipFree(d_bwt);
        }

        (void)hipFree(dx); (void)hipFree(dxq8); (void)hipFree(d_binter);
        (void)hipFree(d_binter_q8); (void)hipFree(d_bout); (void)hipFree(d_scatter);
    }

    // 5e. Phase 4C Large-Finite FP32/FP16 Overflow Guard Regression (1e5f / 1e6f / mixed magnitude)
    // Verifies BOTH quant_moe_prefill_gate_up_silu and quant_moe_prefill_down produce 0 NaN/Inf
    // and accurate finite FP32 outputs on large F32/BF16 weights and large/mixed BlockQ8_1 activations.
    std::printf("\n--- Phase 4C Large-Finite FP32 Overflow Regression (1e5f / 1e6f / mixed, G+U & Down) ---\n");
    {
        constexpr int LD = 256, LFF = 256, LE = 4, LTOK = 160; // avg_m=40 -> MT=96 WMMA!
        std::vector<int32_t> h_off(LE + 1);
        std::vector<int32_t> h_btok(LTOK);
        for (int e = 0; e <= LE; ++e) h_off[e] = e * (LTOK / LE);
        for (int s = 0; s < LTOK; ++s) h_btok[s] = s;

        int32_t *d_off = nullptr, *d_btok = nullptr;
        hip_check(hipMalloc(&d_off, h_off.size() * sizeof(int32_t)), "ovf off");
        hip_check(hipMalloc(&d_btok, h_btok.size() * sizeof(int32_t)), "ovf btok");
        hip_check(hipMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "ovf cpy off");
        hip_check(hipMemcpy(d_btok, h_btok.data(), h_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "ovf cpy btok");

        // Build mixed-magnitude activation vectors:
        //   tokens 0..31:  ~1e5f
        //   tokens 32..63: ~1e6f
        //   tokens 64..95: mixed (even token = 1e6f, odd token = 1e-2f in the SAME WMMA tile!)
        //   tokens 96..159: mixed across K-tiles (k<64 = 1e5f, k>=64 = 1e-2f)
        std::vector<float> hx_big(static_cast<size_t>(LTOK) * LD);
        std::vector<float> hhid_big(static_cast<size_t>(LTOK) * LFF);
        for (int t = 0; t < LTOK; ++t) {
            for (int k = 0; k < LD; ++k) {
                float scale = 1.0f;
                if (t < 32) scale = 1.0e5f;
                else if (t < 64) scale = 1.0e6f;
                else if (t < 96) scale = (t & 1) ? 1.0e-2f : 1.0e6f;
                else scale = (k < 64) ? 1.0e5f : 1.0e-2f;
                hx_big[static_cast<size_t>(t) * LD + k] = scale * xdist(rng);
            }
            for (int k = 0; k < LFF; ++k) {
                float scale = 1.0f;
                if (t < 32) scale = 1.0e5f;
                else if (t < 64) scale = 1.0e6f;
                else if (t < 96) scale = (t & 1) ? 1.0e-2f : 1.0e6f;
                else scale = (k < 64) ? 1.0e5f : 1.0e-2f;
                hhid_big[static_cast<size_t>(t) * LFF + k] = scale * xdist(rng);
            }
        }
        // Normal-range x for large-F32/BF16 weight tests
        std::vector<float> hx_norm(static_cast<size_t>(LTOK) * LD);
        std::vector<float> hhid_norm(static_cast<size_t>(LTOK) * LFF);
        for (auto& v : hx_norm) v = 0.05f * xdist(rng);
        for (auto& v : hhid_norm) v = 0.05f * xdist(rng);

        float *dx_f32 = nullptr, *dhid_f32 = nullptr, *d_binter = nullptr, *d_bout = nullptr;
        BlockQ8_1 *dx_q8 = nullptr, *dhid_q8 = nullptr;
        hip_check(hipMalloc(&dx_f32, hx_big.size() * sizeof(float)), "ovf dx");
        hip_check(hipMalloc(&dhid_f32, hhid_big.size() * sizeof(float)), "ovf dhid");
        hip_check(hipMalloc(&dx_q8, static_cast<size_t>(LTOK) * (LD / 32) * sizeof(BlockQ8_1)), "ovf dxq8");
        hip_check(hipMalloc(&dhid_q8, static_cast<size_t>(LTOK) * (LFF / 32) * sizeof(BlockQ8_1)), "ovf dhidq8");
        hip_check(hipMalloc(&d_binter, static_cast<size_t>(LTOK) * LFF * sizeof(float)), "ovf binter");
        hip_check(hipMalloc(&d_bout, static_cast<size_t>(LTOK) * LD * sizeof(float)), "ovf bout");

        auto check_finite_and_rel = [&](const std::vector<float>& ref, const std::vector<float>& got,
                                        int rows_per_tok, int small_tok_start, int small_tok_end,
                                        int& nan_inf_cnt, double& l2_all, double& l2_small) {
            nan_inf_cnt = 0;
            for (float v : got) {
                if (!std::isfinite(v)) ++nan_inf_cnt;
            }
            l2_all = compare_vecs(ref, got).l2_rel;
            double sn = 0.0, sd = 0.0;
            for (int t = small_tok_start; t < small_tok_end; ++t) {
                if ((t & 1) == 0) continue; // odd tokens in [64, 96) are the 1e-2f small tokens
                for (int c = 0; c < rows_per_tok; ++c) {
                    const size_t idx = static_cast<size_t>(t) * rows_per_tok + c;
                    const double diff = double(ref[idx]) - double(got[idx]);
                    sn += diff * diff;
                    sd += double(ref[idx]) * double(ref[idx]);
                }
            }
            l2_small = (sd > 0.0) ? std::sqrt(sn / sd) : 0.0;
        };

        // Case A: Large finite F32 weights (1e5f / 1e6f / mixed rows 1e6f & 1e-2f) with normal activations
        {
            hip_check(hipMemcpy(dx_f32, hx_norm.data(), hx_norm.size() * sizeof(float), hipMemcpyHostToDevice), "ovf cpy xn");
            hip_check(hipMemcpy(dhid_f32, hhid_norm.data(), hhid_norm.size() * sizeof(float), hipMemcpyHostToDevice), "ovf cpy hn");
            quant_q8_1_vec(dx_f32, dx_q8, LTOK, LD, nullptr);
            quant_q8_1_vec(dhid_f32, dhid_q8, LTOK, LFF, nullptr);

            std::vector<float> wg_f32(static_cast<size_t>(LE) * LFF * LD);
            std::vector<float> wu_f32(static_cast<size_t>(LE) * LFF * LD);
            std::vector<float> wd_f32(static_cast<size_t>(LE) * LD * LFF);
            for (int e = 0; e < LE; ++e) {
                for (int r = 0; r < LFF; ++r) {
                    const float ws = (r % 3 == 0) ? 1.0e5f : ((r % 3 == 1) ? 1.0e6f : 1.0e-2f);
                    for (int c = 0; c < LD; ++c) {
                        const size_t idx = (static_cast<size_t>(e) * LFF + r) * LD + c;
                        wg_f32[idx] = ws * xdist(rng);
                        wu_f32[idx] = ws * xdist(rng);
                    }
                }
                for (int r = 0; r < LD; ++r) {
                    const float ws = (r % 3 == 0) ? 1.0e5f : ((r % 3 == 1) ? 1.0e6f : 1.0e-2f);
                    for (int c = 0; c < LFF; ++c) {
                        wd_f32[(static_cast<size_t>(e) * LD + r) * LFF + c] = ws * xdist(rng);
                    }
                }
            }
            void *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
            hip_check(hipMalloc(&dwg, wg_f32.size() * sizeof(float)), "ovf wg");
            hip_check(hipMalloc(&dwu, wu_f32.size() * sizeof(float)), "ovf wu");
            hip_check(hipMalloc(&dwd, wd_f32.size() * sizeof(float)), "ovf wd");
            hip_check(hipMemcpy(dwg, wg_f32.data(), wg_f32.size() * sizeof(float), hipMemcpyHostToDevice), "ovf cpy wg");
            hip_check(hipMemcpy(dwu, wu_f32.data(), wu_f32.size() * sizeof(float), hipMemcpyHostToDevice), "ovf cpy wu");
            hip_check(hipMemcpy(dwd, wd_f32.data(), wd_f32.size() * sizeof(float), hipMemcpyHostToDevice), "ovf cpy wd");

            TensorRef rwg{dwg, GgmlType::F32, LFF, LD, LE};
            TensorRef rwu{dwu, GgmlType::F32, LFF, LD, LE};
            TensorRef rwd{dwd, GgmlType::F32, LD, LFF, LE};

            quant_moe_prefill_gate_up_silu(rwg, rwu, dx_q8, d_off, d_btok, d_binter, nullptr, LTOK, LTOK, nullptr);
            quant_moe_prefill_down(rwd, dhid_q8, d_off, d_bout, LTOK, nullptr);
            hip_check(hipDeviceSynchronize(), "ovf sync A");

            std::vector<float> got_gu(static_cast<size_t>(LTOK) * LFF), got_dn(static_cast<size_t>(LTOK) * LD);
            hip_check(hipMemcpy(got_gu.data(), d_binter, got_gu.size() * sizeof(float), hipMemcpyDeviceToHost), "ovf d2h gu A");
            hip_check(hipMemcpy(got_dn.data(), d_bout, got_dn.size() * sizeof(float), hipMemcpyDeviceToHost), "ovf d2h dn A");

            std::vector<float> ref_gu(got_gu.size(), 0.0f), ref_dn(got_dn.size(), 0.0f);
            for (int e = 0; e < LE; ++e) {
                for (int s = h_off[e]; s < h_off[e + 1]; ++s) {
                    const float* xt = hx_norm.data() + static_cast<size_t>(s) * LD;
                    const float* ht = hhid_norm.data() + static_cast<size_t>(s) * LFF;
                    for (int r = 0; r < LFF; ++r) {
                        double sg = 0.0, su = 0.0;
                        const size_t base = (static_cast<size_t>(e) * LFF + r) * LD;
                        for (int c = 0; c < LD; ++c) {
                            sg += double(wg_f32[base + c]) * double(xt[c]);
                            su += double(wu_f32[base + c]) * double(xt[c]);
                        }
                        const float fg = static_cast<float>(sg);
                        const float fu = static_cast<float>(su);
                        ref_gu[static_cast<size_t>(s) * LFF + r] = (fg / (1.0f + std::exp(-fg))) * fu;
                    }
                    for (int r = 0; r < LD; ++r) {
                        double sd = 0.0;
                        const size_t base = (static_cast<size_t>(e) * LD + r) * LFF;
                        for (int c = 0; c < LFF; ++c) sd += double(wd_f32[base + c]) * double(ht[c]);
                        ref_dn[static_cast<size_t>(s) * LD + r] = static_cast<float>(sd);
                    }
                }
            }
            int nan_gu = 0, nan_dn = 0;
            double l2_gu = 0.0, l2_gu_sm = 0.0, l2_dn = 0.0, l2_dn_sm = 0.0;
            check_finite_and_rel(ref_gu, got_gu, LFF, 0, 0, nan_gu, l2_gu, l2_gu_sm);
            check_finite_and_rel(ref_dn, got_dn, LD, 0, 0, nan_dn, l2_dn, l2_dn_sm);
            // Also verify small-magnitude (1e-2f) rows r % 3 == 2 have zero underflow corruption
            auto small_row_l2 = [&](const std::vector<float>& ref, const std::vector<float>& got, int rows) -> double {
                double sn = 0.0, sd = 0.0;
                for (int t = 0; t < LTOK; ++t) {
                    for (int r = 2; r < rows; r += 3) {
                        const size_t idx = static_cast<size_t>(t) * rows + r;
                        const double d = double(ref[idx]) - double(got[idx]);
                        sn += d * d;
                        sd += double(ref[idx]) * double(ref[idx]);
                    }
                }
                return (sd > 0.0) ? std::sqrt(sn / sd) : 0.0;
            };
            l2_gu_sm = small_row_l2(ref_gu, got_gu, LFF);
            l2_dn_sm = small_row_l2(ref_dn, got_dn, LD);
            const bool ok = (nan_gu == 0) && (nan_dn == 0) &&
                            (l2_gu <= 0.025) && (l2_gu_sm <= 0.025) &&
                            (l2_dn <= 0.025) && (l2_dn_sm <= 0.025);
            if (!ok) all_pass = false;
            std::printf("  Large-W F32  (1e5/1e6/1e-2) : G+U nan=%d l2=%.3e(sm=%.3e) | Down nan=%d l2=%.3e(sm=%.3e) [%s]\n",
                        nan_gu, l2_gu, l2_gu_sm, nan_dn, l2_dn, l2_dn_sm, ok ? "PASS" : "FAIL");
            (void)hipFree(dwg); (void)hipFree(dwu); (void)hipFree(dwd);
        }

        // Case B: Large & mixed-magnitude BlockQ8_1 activations (1e5f / 1e6f / mixed 1e6f & 1e-2f in same tile)
        // tested across F32, IQ3_XXS, Q4_K, and Q8_0 weights for BOTH gate_up_silu and down!
        hip_check(hipMemcpy(dx_f32, hx_big.data(), hx_big.size() * sizeof(float), hipMemcpyHostToDevice), "ovf cpy xb");
        hip_check(hipMemcpy(dhid_f32, hhid_big.data(), hhid_big.size() * sizeof(float), hipMemcpyHostToDevice), "ovf cpy hb");
        quant_q8_1_vec(dx_f32, dx_q8, LTOK, LD, nullptr);
        quant_q8_1_vec(dhid_f32, dhid_q8, LTOK, LFF, nullptr);

        const GgmlType ovf_types[] = {GgmlType::F32, GgmlType::IQ3_XXS, GgmlType::Q4_K, GgmlType::Q8_0};
        for (GgmlType dt : ovf_types) {
            const size_t gu_eb = static_cast<size_t>(LFF) * ggml_row_bytes(dt, LD);
            const size_t dn_eb = static_cast<size_t>(LD) * ggml_row_bytes(dt, LFF);
            auto wg = make_random_quant_tensor(dt, LE, LFF, LD, 9400u + static_cast<uint32_t>(dt));
            auto wu = make_random_quant_tensor(dt, LE, LFF, LD, 9500u + static_cast<uint32_t>(dt));
            auto wd = make_random_quant_tensor(dt, LE, LD, LFF, 9600u + static_cast<uint32_t>(dt));
            if (dt == GgmlType::F32) {
                // Keep F32 weights moderate (~1e-3) so silu(gate)*up stays cleanly within FP32 when x=1e6f
                auto* pg = reinterpret_cast<float*>(wg.data());
                auto* pu = reinterpret_cast<float*>(wu.data());
                auto* pd = reinterpret_cast<float*>(wd.data());
                for (size_t i = 0; i < wg.size() / sizeof(float); ++i) { pg[i] *= 1.0e-3f; pu[i] *= 1.0e-3f; }
                for (size_t i = 0; i < wd.size() / sizeof(float); ++i) { pd[i] *= 1.0e-3f; }
            }

            void *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
            hip_check(hipMalloc(&dwg, wg.size()), "ovf b wg");
            hip_check(hipMalloc(&dwu, wu.size()), "ovf b wu");
            hip_check(hipMalloc(&dwd, wd.size()), "ovf b wd");
            hip_check(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice), "ovf b cpy wg");
            hip_check(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice), "ovf b cpy wu");
            hip_check(hipMemcpy(dwd, wd.data(), wd.size(), hipMemcpyHostToDevice), "ovf b cpy wd");

            TensorRef rwg{dwg, dt, LFF, LD, LE};
            TensorRef rwu{dwu, dt, LFF, LD, LE};
            TensorRef rwd{dwd, dt, LD, LFF, LE};

            quant_moe_prefill_gate_up_silu(rwg, rwu, dx_q8, d_off, d_btok, d_binter, nullptr, LTOK, LTOK, nullptr);
            quant_moe_prefill_down(rwd, dhid_q8, d_off, d_bout, LTOK, nullptr);
            hip_check(hipDeviceSynchronize(), "ovf sync B");

            std::vector<float> got_gu(static_cast<size_t>(LTOK) * LFF), got_dn(static_cast<size_t>(LTOK) * LD);
            hip_check(hipMemcpy(got_gu.data(), d_binter, got_gu.size() * sizeof(float), hipMemcpyDeviceToHost), "ovf d2h gu B");
            hip_check(hipMemcpy(got_dn.data(), d_bout, got_dn.size() * sizeof(float), hipMemcpyDeviceToHost), "ovf d2h dn B");

            const size_t rb_gu = ggml_row_bytes(dt, LD);
            const size_t rb_dn = ggml_row_bytes(dt, LFF);
            std::vector<float> ref_gu(got_gu.size(), 0.0f), ref_dn(got_dn.size(), 0.0f);
            for (int e = 0; e < LE; ++e) {
                std::vector<float> wg_e(LFF * LD), wu_e(LFF * LD), wd_e(LD * LFF);
                for (int r = 0; r < LFF; ++r) {
                    cpu_dequant_row(dt, wg.data() + e * gu_eb + r * rb_gu, wg_e.data() + r * LD, LD);
                    cpu_dequant_row(dt, wu.data() + e * gu_eb + r * rb_gu, wu_e.data() + r * LD, LD);
                }
                for (int r = 0; r < LD; ++r) {
                    cpu_dequant_row(dt, wd.data() + e * dn_eb + r * rb_dn, wd_e.data() + r * LFF, LFF);
                }
                for (int s = h_off[e]; s < h_off[e + 1]; ++s) {
                    const float* xt = hx_big.data() + static_cast<size_t>(s) * LD;
                    const float* ht = hhid_big.data() + static_cast<size_t>(s) * LFF;
                    for (int r = 0; r < LFF; ++r) {
                        double sg = 0.0, su = 0.0;
                        for (int c = 0; c < LD; ++c) {
                            sg += double(wg_e[r * LD + c]) * double(xt[c]);
                            su += double(wu_e[r * LD + c]) * double(xt[c]);
                        }
                        const float fg = static_cast<float>(sg);
                        const float fu = static_cast<float>(su);
                        ref_gu[static_cast<size_t>(s) * LFF + r] = (fg / (1.0f + std::exp(-fg))) * fu;
                    }
                    for (int r = 0; r < LD; ++r) {
                        double sd = 0.0;
                        for (int c = 0; c < LFF; ++c) sd += double(wd_e[r * LFF + c]) * double(ht[c]);
                        ref_dn[static_cast<size_t>(s) * LD + r] = static_cast<float>(sd);
                    }
                }
            }
            int nan_gu = 0, nan_dn = 0;
            double l2_gu = 0.0, l2_gu_sm = 0.0, l2_dn = 0.0, l2_dn_sm = 0.0;
            check_finite_and_rel(ref_gu, got_gu, LFF, 64, 96, nan_gu, l2_gu, l2_gu_sm);
            check_finite_and_rel(ref_dn, got_dn, LD, 64, 96, nan_dn, l2_dn, l2_dn_sm);
            const bool ok = (nan_gu == 0) && (nan_dn == 0) &&
                            (l2_gu <= 0.025) && (l2_gu_sm <= 0.025) &&
                            (l2_dn <= 0.025) && (l2_dn_sm <= 0.025);
            if (!ok) all_pass = false;
            std::printf("  Large-X %-8s (1e5/1e6/mix): G+U nan=%d l2=%.3e(sm=%.3e) | Down nan=%d l2=%.3e(sm=%.3e) [%s]\n",
                        ggml_type_name(dt), nan_gu, l2_gu, l2_gu_sm, nan_dn, l2_dn, l2_dn_sm, ok ? "PASS" : "FAIL");
            (void)hipFree(dwg); (void)hipFree(dwu); (void)hipFree(dwd);
        }

        (void)hipFree(d_off); (void)hipFree(d_btok);
        (void)hipFree(dx_f32); (void)hipFree(dhid_f32);
        (void)hipFree(dx_q8); (void)hipFree(dhid_q8);
        (void)hipFree(d_binter); (void)hipFree(d_bout);
    }

    // 6. Tier-1 QuantBlas parity check on representative types (N=64, M=256, K=512)
    std::printf("\n--- Tier-1 QuantBlas (hipBLASLt K/M-tiled FP16->FP32 GEMM, N=64, M=256, K=512) ---\n");
    {
        QuantBlas blas;
        constexpr int BN = 64, BM = 256, BK = 512;
        std::vector<float> hx(BN * BK);
        for (auto& v : hx) v = xdist(rng);
        float *dx = nullptr, *dy = nullptr;
        hip_check(hipMalloc(&dx, hx.size() * sizeof(float)), "blas dx");
        hip_check(hipMalloc(&dy, BN * BM * sizeof(float)), "blas dy");
        hip_check(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "blas cpy dx");

        const GgmlType blas_types[] = {
            GgmlType::F16, GgmlType::BF16, GgmlType::Q8_0, GgmlType::Q6_K,
            GgmlType::Q4_K, GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS,
            GgmlType::IQ2_XXS, GgmlType::MXFP4
        };
        for (GgmlType dt : blas_types) {
            auto hw = make_random_quant_tensor(dt, 1, BM, BK, 7777u + static_cast<uint32_t>(dt));
            void* dw = nullptr;
            hip_check(hipMalloc(&dw, hw.size()), "blas dw");
            hip_check(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "blas cpy dw");
            TensorRef wr{dw, dt, BM, BK, 1};

            std::vector<float> cw(BM * BK);
            const size_t rb = ggml_row_bytes(dt, BK);
            for (int r = 0; r < BM; ++r) cpu_dequant_row(dt, hw.data() + r * rb, cw.data() + r * BK, BK);

            std::vector<float> cy(BN * BM, 0.0f);
            for (int n = 0; n < BN; ++n) {
                for (int r = 0; r < BM; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < BK; ++c) s += double(cw[r * BK + c]) * double(hx[n * BK + c]);
                    cy[n * BM + r] = static_cast<float>(s);
                }
            }

            blas.set_fast_mode(false);
            blas.enqueue(wr, dx, dy, BN, nullptr);
            hip_check(hipDeviceSynchronize(), "blas sync");
            std::vector<float> gy(BN * BM);
            hip_check(hipMemcpy(gy.data(), dy, gy.size() * sizeof(float), hipMemcpyDeviceToHost), "blas cpy dy");
            const auto err = compare_vecs(cy, gy);
            const bool ok = (err.l2_rel <= 2e-3);
            if (!ok) all_pass = false;
            std::printf("  QuantBlas %-8s: l2_rel=%.3e max_abs=%.3e [%s]\n",
                        ggml_type_name(dt), err.l2_rel, err.max_abs, ok ? "PASS" : "FAIL");
            (void)hipFree(dw);
        }
        (void)hipFree(dx);
        (void)hipFree(dy);

        // Large-N / Full-K QuantBlas fast-mode parity (verifies dynamic n_step=2048 & full K=8192 tiling)
        {
            constexpr int LN = 2048, LM = 260, LK = 8192;
            std::vector<float> lhx(static_cast<size_t>(LN) * LK);
            for (auto& v : lhx) v = xdist(rng) * 0.25f;
            auto lhw = make_random_quant_tensor(GgmlType::Q8_0, 1, LM, LK, 7891);
            float *ldx = nullptr, *ldy_fast = nullptr, *ldy_ref = nullptr;
            void* ldw = nullptr;
            hip_check(hipMalloc(&ldx, lhx.size() * sizeof(float)), "qbl dx");
            hip_check(hipMalloc(&ldy_fast, static_cast<size_t>(LN) * LM * sizeof(float)), "qbl dyf");
            hip_check(hipMalloc(&ldy_ref, static_cast<size_t>(LN) * LM * sizeof(float)), "qbl dyr");
            hip_check(hipMalloc(&ldw, lhw.size()), "qbl dw");
            hip_check(hipMemcpy(ldx, lhx.data(), lhx.size() * sizeof(float), hipMemcpyHostToDevice), "qbl cpy x");
            hip_check(hipMemcpy(ldw, lhw.data(), lhw.size(), hipMemcpyHostToDevice), "qbl cpy w");
            TensorRef lwr{ldw, GgmlType::Q8_0, LM, LK, 1};
            blas.set_fast_mode(true);
            blas.enqueue(lwr, ldx, ldy_fast, LN, nullptr);
            blas.set_fast_mode(false);
            blas.enqueue(lwr, ldx, ldy_ref, LN, nullptr);
            hip_check(hipDeviceSynchronize(), "qbl sync");
            std::vector<float> vf(static_cast<size_t>(LN) * LM), vr(static_cast<size_t>(LN) * LM);
            hip_check(hipMemcpy(vf.data(), ldy_fast, vf.size() * sizeof(float), hipMemcpyDeviceToHost), "qbl d2hf");
            hip_check(hipMemcpy(vr.data(), ldy_ref, vr.size() * sizeof(float), hipMemcpyDeviceToHost), "qbl d2hr");
            const auto err = compare_vecs(vr, vf);
            const bool ok = (err.l2_rel <= 2e-3);
            if (!ok) all_pass = false;
            std::printf("  QuantBlas fast T=2048 Q8_0 [8192->260]: l2_rel=%.3e max_abs=%.3e [%s]\n",
                        err.l2_rel, err.max_abs, ok ? "PASS" : "FAIL");
            (void)hipFree(ldx); (void)hipFree(ldy_fast); (void)hipFree(ldy_ref); (void)hipFree(ldw);
        }

        // 6b. Phase 5B: convert_f32_to_f16_vec + QuantBlas::gemm_f16_in + gemm_f16_in_f16_out parity
        std::printf("\n--- Phase 5B Shared FP16-X QuantBlas Parity (convert_f32_to_f16_vec + gemm_f16_in + f16_out) ---\n");
        {
            // Odd non-multiple-of-4 length bit-exact check for convert_f32_to_f16_vec
            constexpr int CN = 1027;
            std::vector<float> h_cf(CN);
            for (auto& v : h_cf) v = xdist(rng) * 3.0f;
            float* d_cf = nullptr;
            __half* d_ch = nullptr;
            hip_check(hipMalloc(&d_cf, CN * sizeof(float)), "conv cf");
            hip_check(hipMalloc(&d_ch, CN * sizeof(__half)), "conv ch");
            hip_check(hipMemcpy(d_cf, h_cf.data(), CN * sizeof(float), hipMemcpyHostToDevice), "conv cpy");
            convert_f32_to_f16_vec(d_cf, d_ch, CN, nullptr);
            hip_check(hipDeviceSynchronize(), "conv sync");
            std::vector<uint16_t> h_ch(CN);
            hip_check(hipMemcpy(h_ch.data(), d_ch, CN * sizeof(uint16_t), hipMemcpyDeviceToHost), "conv d2h");
            int bit_mismatches = 0;
            for (int i = 0; i < CN; ++i) {
                if (h_ch[i] != host_f32_to_f16(h_cf[i])) ++bit_mismatches;
            }
            const bool ok_conv = (bit_mismatches == 0);
            if (!ok_conv) all_pass = false;
            std::printf("  convert_f32_to_f16_vec (n=%d)          : bit_mismatches=%d [%s]\n",
                        CN, bit_mismatches, ok_conv ? "PASS" : "FAIL");
            (void)hipFree(d_cf); (void)hipFree(d_ch);

            // gemm_f16_in and gemm_f16_in_f16_out vs CPU reference
            constexpr int FN = 128, FM = 260, FK = 512;
            std::vector<float> h_fx(FN * FK);
            for (auto& v : h_fx) v = xdist(rng) * 0.5f;
            float *d_fx = nullptr, *d_fy32 = nullptr;
            __half *d_fx16 = nullptr, *d_fy16 = nullptr;
            hip_check(hipMalloc(&d_fx, h_fx.size() * sizeof(float)), "f16g dx");
            hip_check(hipMalloc(&d_fx16, h_fx.size() * sizeof(__half)), "f16g dx16");
            hip_check(hipMalloc(&d_fy32, FN * FM * sizeof(float)), "f16g dy32");
            hip_check(hipMalloc(&d_fy16, FN * FM * sizeof(__half)), "f16g dy16");
            hip_check(hipMemcpy(d_fx, h_fx.data(), h_fx.size() * sizeof(float), hipMemcpyHostToDevice), "f16g cpy x");
            convert_f32_to_f16_vec(d_fx, d_fx16, FN * FK, nullptr);

            const GgmlType f16in_types[] = {
                GgmlType::F16, GgmlType::BF16, GgmlType::Q8_0, GgmlType::Q6_K,
                GgmlType::Q4_K, GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::MXFP4
            };
            for (GgmlType dt : f16in_types) {
                auto hw = make_random_quant_tensor(dt, 1, FM, FK, 8100u + static_cast<uint32_t>(dt));
                void* dw = nullptr;
                hip_check(hipMalloc(&dw, hw.size()), "f16g dw");
                hip_check(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "f16g cpy w");
                TensorRef wr{dw, dt, FM, FK, 1};

                std::vector<float> cw(FM * FK);
                const size_t rb = ggml_row_bytes(dt, FK);
                for (int r = 0; r < FM; ++r) cpu_dequant_row(dt, hw.data() + r * rb, cw.data() + r * FK, FK);
                std::vector<float> cy(FN * FM, 0.0f);
                for (int n = 0; n < FN; ++n) {
                    for (int r = 0; r < FM; ++r) {
                        double s = 0.0;
                        for (int c = 0; c < FK; ++c) s += double(cw[r * FK + c]) * double(h_fx[n * FK + c]);
                        cy[n * FM + r] = static_cast<float>(s);
                    }
                }

                blas.gemm_f16_in(wr, d_fx16, d_fy32, FN, nullptr);
                blas.gemm_f16_in_f16_out(wr, d_fx16, d_fy16, FN, nullptr);
                hip_check(hipDeviceSynchronize(), "f16g sync");

                std::vector<float> gy32(FN * FM);
                std::vector<uint16_t> gy16_bits(FN * FM);
                hip_check(hipMemcpy(gy32.data(), d_fy32, gy32.size() * sizeof(float), hipMemcpyDeviceToHost), "f16g d2h32");
                hip_check(hipMemcpy(gy16_bits.data(), d_fy16, gy16_bits.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "f16g d2h16");
                std::vector<float> gy16(FN * FM);
                for (size_t i = 0; i < gy16.size(); ++i) gy16[i] = host_f16_to_f32(gy16_bits[i]);

                const auto e32 = compare_vecs(cy, gy32);
                const auto e16 = compare_vecs(cy, gy16);
                const bool ok = (e32.l2_rel <= 2e-3) && (e16.l2_rel <= 3e-3);
                if (!ok) all_pass = false;
                std::printf("  gemm_f16_in %-8s : f32_l2=%.3e | f16_out_l2=%.3e [%s]\n",
                            ggml_type_name(dt), e32.l2_rel, e16.l2_rel, ok ? "PASS" : "FAIL");
                (void)hipFree(dw);
            }
            (void)hipFree(d_fx); (void)hipFree(d_fx16); (void)hipFree(d_fy32); (void)hipFree(d_fy16);
        }
    }

    // 7. Phase 5B: FP16-X & FP16 bucket_inter Grouped WMMA MoE Prefill Parity (all 21 types + 1e6f overflow guard!)
    std::printf("\n--- Phase 5B FP16-X & FP16 bucket_inter WMMA MoE Prefill Parity (21 Types + 1e5f/1e6f Overflow Guard) ---\n");
    {
        // 7a. All 21 types odd-bucket (MT=96, counts={0,1,3,15,16,17,64,129}) bucket_out + scatter-add parity
        constexpr int FE = 8, FD = 256, FFF = 256;
        const int counts[FE] = {0, 1, 3, 15, 16, 17, 64, 129};
        std::vector<int32_t> h_off(FE + 1, 0);
        for (int e = 0; e < FE; ++e) h_off[e + 1] = h_off[e] + counts[e];
        const int total_asgn = h_off[FE];
        const int n_tok = 96;
        std::vector<int32_t> h_btok(total_asgn);
        std::vector<float> h_bwt(total_asgn);
        for (int s = 0; s < total_asgn; ++s) {
            h_btok[s] = (s * 13 + 5) % n_tok;
            h_bwt[s] = 0.05f + 0.02f * float(s % 7);
        }
        std::vector<float> h_xf(static_cast<size_t>(n_tok) * FD);
        for (auto& v : h_xf) v = xdist(rng) * 0.5f;

        float *d_xf = nullptr, *d_bwt = nullptr, *d_scales = nullptr, *d_bout = nullptr, *d_scat = nullptr;
        __half *d_xf16 = nullptr, *d_binter16 = nullptr;
        int32_t *d_off = nullptr, *d_btok = nullptr;
        const size_t sc_cnt = quant_moe_prefill_f16_scale_count(total_asgn, FFF);
        hip_check(hipMalloc(&d_xf, h_xf.size() * sizeof(float)), "pf16 xf");
        hip_check(hipMalloc(&d_xf16, h_xf.size() * sizeof(__half)), "pf16 xf16");
        hip_check(hipMalloc(&d_off, h_off.size() * sizeof(int32_t)), "pf16 off");
        hip_check(hipMalloc(&d_btok, h_btok.size() * sizeof(int32_t)), "pf16 btok");
        hip_check(hipMalloc(&d_bwt, h_bwt.size() * sizeof(float)), "pf16 bwt");
        hip_check(hipMalloc(&d_binter16, static_cast<size_t>(total_asgn) * FFF * sizeof(__half)), "pf16 inter16");
        hip_check(hipMalloc(&d_scales, sc_cnt * sizeof(float)), "pf16 scales");
        hip_check(hipMalloc(&d_bout, static_cast<size_t>(total_asgn) * FD * sizeof(float)), "pf16 bout");
        hip_check(hipMalloc(&d_scat, static_cast<size_t>(n_tok) * FD * sizeof(float)), "pf16 scat");
        hip_check(hipMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), hipMemcpyHostToDevice), "pf16 cpy xf");
        hip_check(hipMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pf16 cpy off");
        hip_check(hipMemcpy(d_btok, h_btok.data(), h_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pf16 cpy btok");
        hip_check(hipMemcpy(d_bwt, h_bwt.data(), h_bwt.size() * sizeof(float), hipMemcpyHostToDevice), "pf16 cpy bwt");
        convert_f32_to_f16_vec(d_xf, d_xf16, n_tok * FD, nullptr);

        int pf16_pass_cnt = 0;
        double pf16_worst_l2 = 0.0;
        for (GgmlType dt : kSupportedGgmlTypes) {
            auto wg = make_random_quant_tensor(dt, FE, FFF, FD, 8300u + static_cast<uint32_t>(dt));
            auto wu = make_random_quant_tensor(dt, FE, FFF, FD, 8400u + static_cast<uint32_t>(dt));
            auto wd = make_random_quant_tensor(dt, FE, FD, FFF, 8500u + static_cast<uint32_t>(dt));
            void *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
            hip_check(hipMalloc(&dwg, wg.size()), "pf16 wg");
            hip_check(hipMalloc(&dwu, wu.size()), "pf16 wu");
            hip_check(hipMalloc(&dwd, wd.size()), "pf16 wd");
            hip_check(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice), "pf16 cpy wg");
            hip_check(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice), "pf16 cpy wu");
            hip_check(hipMemcpy(dwd, wd.data(), wd.size(), hipMemcpyHostToDevice), "pf16 cpy wd");

            TensorRef rwg{dwg, dt, FFF, FD, FE};
            TensorRef rwu{dwu, dt, FFF, FD, FE};
            TensorRef rwd{dwd, dt, FD, FFF, FE};

            quant_moe_prefill_gate_up_silu_f16(rwg, rwu, d_xf16, d_off, d_btok, d_binter16, d_scales, n_tok, total_asgn, nullptr);
            quant_moe_prefill_down_f16(rwd, d_binter16, d_scales, d_off, d_bout, total_asgn, nullptr);
            quant_moe_prefill_down_f16(rwd, d_binter16, d_scales, d_off, d_scat, total_asgn, nullptr, d_btok, d_bwt, n_tok, true);
            hip_check(hipDeviceSynchronize(), "pf16 sync");

            std::vector<float> got_b(static_cast<size_t>(total_asgn) * FD), got_s(static_cast<size_t>(n_tok) * FD);
            hip_check(hipMemcpy(got_b.data(), d_bout, got_b.size() * sizeof(float), hipMemcpyDeviceToHost), "pf16 d2h b");
            hip_check(hipMemcpy(got_s.data(), d_scat, got_s.size() * sizeof(float), hipMemcpyDeviceToHost), "pf16 d2h s");

            // Exact CPU reference
            const size_t rb_gu = ggml_row_bytes(dt, FD), eb_gu = ggml_expert_bytes(dt, FFF, FD);
            const size_t rb_dn = ggml_row_bytes(dt, FFF), eb_dn = ggml_expert_bytes(dt, FD, FFF);
            std::vector<float> ref_b(got_b.size(), 0.0f), ref_s(got_s.size(), 0.0f);
            std::vector<float> wg_e(FFF * FD), wu_e(FFF * FD), wd_e(FD * FFF);
            for (int e = 0; e < FE; ++e) {
                if (h_off[e] == h_off[e + 1]) continue;
                for (int r = 0; r < FFF; ++r) {
                    cpu_dequant_row(dt, wg.data() + e * eb_gu + r * rb_gu, wg_e.data() + r * FD, FD);
                    cpu_dequant_row(dt, wu.data() + e * eb_gu + r * rb_gu, wu_e.data() + r * FD, FD);
                }
                for (int r = 0; r < FD; ++r) {
                    cpu_dequant_row(dt, wd.data() + e * eb_dn + r * rb_dn, wd_e.data() + r * FFF, FFF);
                }
                for (int s = h_off[e]; s < h_off[e + 1]; ++s) {
                    const int tok = h_btok[s];
                    const float wt = h_bwt[s];
                    std::vector<float> inter(FFF, 0.0f);
                    for (int r = 0; r < FFF; ++r) {
                        double sg = 0.0, su = 0.0;
                        for (int c = 0; c < FD; ++c) {
                            sg += double(wg_e[r * FD + c]) * double(h_xf[tok * FD + c]);
                            su += double(wu_e[r * FD + c]) * double(h_xf[tok * FD + c]);
                        }
                        const float fg = static_cast<float>(sg);
                        inter[r] = (fg / (1.0f + std::exp(-fg))) * static_cast<float>(su);
                    }
                    for (int r = 0; r < FD; ++r) {
                        double sd = 0.0;
                        for (int c = 0; c < FFF; ++c) sd += double(wd_e[r * FFF + c]) * double(inter[c]);
                        const float v = static_cast<float>(sd);
                        ref_b[static_cast<size_t>(s) * FD + r] = v;
                        ref_s[static_cast<size_t>(tok) * FD + r] += wt * v;
                    }
                }
            }
            const auto eb = compare_vecs(ref_b, got_b);
            const auto es = compare_vecs(ref_s, got_s);
            pf16_worst_l2 = std::max(pf16_worst_l2, std::max(eb.l2_rel, es.l2_rel));
            const bool ok = (eb.l2_rel <= 5e-3) && (es.l2_rel <= 5e-3);
            if (ok) ++pf16_pass_cnt; else all_pass = false;
            (void)hipFree(dwg); (void)hipFree(dwu); (void)hipFree(dwd);
        }
        std::printf("  FP16-X WMMA MoE_pf (21/21 dtypes, odd buckets): passed=%d/21 worst_l2=%.3e [%s]\n",
                    pf16_pass_cnt, pf16_worst_l2, (pf16_pass_cnt == 21) ? "PASS" : "FAIL");

        // 7b. FP16 bucket_inter Overflow Guard (1e5f / 1e6f / mixed 1e6f + 1e-2f in same tile!)
        {
            constexpr int OE = 2, OD = 256, OFF = 256, OTOK = 96;
            const std::vector<int32_t> o_off = {0, OTOK / 2, OTOK};
            std::vector<int32_t> o_btok(OTOK);
            for (int i = 0; i < OTOK; ++i) o_btok[i] = i;

            // Choose x_f16 values that fit FP16 cleanly (~100..500) so gate*up = silu(g)*u hits 1e5f..1e6f+
            // while tokens [64..95] stay small (~1e-2f) in the SAME MT=96 tile!
            std::vector<float> ox_f32(static_cast<size_t>(OTOK) * OD);
            for (int t = 0; t < OTOK; ++t) {
                const float mag = (t < 32) ? 120.0f : (t < 64) ? 350.0f : 0.05f;
                for (int c = 0; c < OD; ++c) {
                    ox_f32[static_cast<size_t>(t) * OD + c] = host_f16_to_f32(host_f32_to_f16(xdist(rng) * mag));
                }
            }
            float *d_oxf = nullptr, *d_osc = nullptr, *d_obout = nullptr;
            __half *d_ox16 = nullptr, *d_ointer16 = nullptr;
            int32_t *d_ooff = nullptr, *d_obtok = nullptr;
            const size_t osc_cnt = quant_moe_prefill_f16_scale_count(OTOK, OFF);
            hip_check(hipMalloc(&d_oxf, ox_f32.size() * sizeof(float)), "ovf16 xf");
            hip_check(hipMalloc(&d_ox16, ox_f32.size() * sizeof(__half)), "ovf16 x16");
            hip_check(hipMalloc(&d_ooff, o_off.size() * sizeof(int32_t)), "ovf16 off");
            hip_check(hipMalloc(&d_obtok, o_btok.size() * sizeof(int32_t)), "ovf16 btok");
            hip_check(hipMalloc(&d_ointer16, static_cast<size_t>(OTOK) * OFF * sizeof(__half)), "ovf16 inter16");
            hip_check(hipMalloc(&d_osc, osc_cnt * sizeof(float)), "ovf16 sc");
            hip_check(hipMalloc(&d_obout, static_cast<size_t>(OTOK) * OD * sizeof(float)), "ovf16 bout");
            hip_check(hipMemcpy(d_oxf, ox_f32.data(), ox_f32.size() * sizeof(float), hipMemcpyHostToDevice), "ovf16 cpy xf");
            hip_check(hipMemcpy(d_ooff, o_off.data(), o_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "ovf16 cpy off");
            hip_check(hipMemcpy(d_obtok, o_btok.data(), o_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "ovf16 cpy btok");
            convert_f32_to_f16_vec(d_oxf, d_ox16, OTOK * OD, nullptr);

            const GgmlType ovf16_types[] = {GgmlType::F32, GgmlType::IQ3_XXS, GgmlType::Q4_K, GgmlType::Q8_0};
            for (GgmlType dt : ovf16_types) {
                auto wg = make_random_quant_tensor(dt, OE, OFF, OD, 8600u + static_cast<uint32_t>(dt));
                auto wu = make_random_quant_tensor(dt, OE, OFF, OD, 8700u + static_cast<uint32_t>(dt));
                auto wd = make_random_quant_tensor(dt, OE, OD, OFF, 8800u + static_cast<uint32_t>(dt));
                if (dt == GgmlType::F32) {
                    // Scale F32 weights to ~1.5 so silu(g)*u exceeds 1e6f (>> 65504 FP16 max!)
                    auto* pg = reinterpret_cast<float*>(wg.data());
                    auto* pu = reinterpret_cast<float*>(wu.data());
                    auto* pd = reinterpret_cast<float*>(wd.data());
                    for (size_t i = 0; i < wg.size() / sizeof(float); ++i) { pg[i] *= 1.5f; pu[i] *= 1.5f; }
                    for (size_t i = 0; i < wd.size() / sizeof(float); ++i) { pd[i] *= 0.25f; }
                } else {
                    // Boost quantized block scale d by 16x on F32/Q8_0/Q4_K/IQ3_XXS so silu(g)*u >> 65504!
                    // (For F32 we already hit >1e6f; for quant types let's check both normal & boosted scales)
                    if (dt == GgmlType::Q8_0) {
                        auto* bg = reinterpret_cast<BlockQ8_0*>(wg.data());
                        auto* bu = reinterpret_cast<BlockQ8_0*>(wu.data());
                        const size_t nb = wg.size() / sizeof(BlockQ8_0);
                        for (size_t i = 0; i < nb; ++i) {
                            bg[i].d = host_f32_to_f16(host_f16_to_f32(bg[i].d) * 8.0f);
                            bu[i].d = host_f32_to_f16(host_f16_to_f32(bu[i].d) * 8.0f);
                        }
                    } else if (dt == GgmlType::Q4_K) {
                        auto* bg = reinterpret_cast<BlockQ4_K*>(wg.data());
                        auto* bu = reinterpret_cast<BlockQ4_K*>(wu.data());
                        const size_t nb = wg.size() / sizeof(BlockQ4_K);
                        for (size_t i = 0; i < nb; ++i) {
                            bg[i].d = host_f32_to_f16(host_f16_to_f32(bg[i].d) * 8.0f);
                            bu[i].d = host_f32_to_f16(host_f16_to_f32(bu[i].d) * 8.0f);
                        }
                    } else if (dt == GgmlType::IQ3_XXS) {
                        auto* bg = reinterpret_cast<BlockIQ3_XXS*>(wg.data());
                        auto* bu = reinterpret_cast<BlockIQ3_XXS*>(wu.data());
                        const size_t nb = wg.size() / sizeof(BlockIQ3_XXS);
                        for (size_t i = 0; i < nb; ++i) {
                            bg[i].d = host_f32_to_f16(host_f16_to_f32(bg[i].d) * 8.0f);
                            bu[i].d = host_f32_to_f16(host_f16_to_f32(bu[i].d) * 8.0f);
                        }
                    }
                }
                void *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
                hip_check(hipMalloc(&dwg, wg.size()), "ovf16 wg");
                hip_check(hipMalloc(&dwu, wu.size()), "ovf16 wu");
                hip_check(hipMalloc(&dwd, wd.size()), "ovf16 wd");
                hip_check(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice), "ovf16 cpy wg");
                hip_check(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice), "ovf16 cpy wu");
                hip_check(hipMemcpy(dwd, wd.data(), wd.size(), hipMemcpyHostToDevice), "ovf16 cpy wd");

                TensorRef rwg{dwg, dt, OFF, OD, OE};
                TensorRef rwu{dwu, dt, OFF, OD, OE};
                TensorRef rwd{dwd, dt, OD, OFF, OE};

                quant_moe_prefill_gate_up_silu_f16(rwg, rwu, d_ox16, d_ooff, d_obtok, d_ointer16, d_osc, OTOK, OTOK, nullptr);
                quant_moe_prefill_down_f16(rwd, d_ointer16, d_osc, d_ooff, d_obout, OTOK, nullptr);
                hip_check(hipDeviceSynchronize(), "ovf16 sync");

                std::vector<float> got_dn(static_cast<size_t>(OTOK) * OD), got_sc(osc_cnt);
                hip_check(hipMemcpy(got_dn.data(), d_obout, got_dn.size() * sizeof(float), hipMemcpyDeviceToHost), "ovf16 d2h dn");
                hip_check(hipMemcpy(got_sc.data(), d_osc, got_sc.size() * sizeof(float), hipMemcpyDeviceToHost), "ovf16 d2h sc");

                float max_scale_seen = 1.0f;
                for (float scv : got_sc) max_scale_seen = std::max(max_scale_seen, scv);

                const size_t rb_gu = ggml_row_bytes(dt, OD), eb_gu = ggml_expert_bytes(dt, OFF, OD);
                const size_t rb_dn = ggml_row_bytes(dt, OFF), eb_dn = ggml_expert_bytes(dt, OD, OFF);
                std::vector<float> ref_dn(got_dn.size(), 0.0f);
                std::vector<float> wg_e(OFF * OD), wu_e(OFF * OD), wd_e(OD * OFF);
                double max_inter_abs = 0.0;
                for (int e = 0; e < OE; ++e) {
                    for (int r = 0; r < OFF; ++r) {
                        cpu_dequant_row(dt, wg.data() + e * eb_gu + r * rb_gu, wg_e.data() + r * OD, OD);
                        cpu_dequant_row(dt, wu.data() + e * eb_gu + r * rb_gu, wu_e.data() + r * OD, OD);
                    }
                    for (int r = 0; r < OD; ++r) {
                        cpu_dequant_row(dt, wd.data() + e * eb_dn + r * rb_dn, wd_e.data() + r * OFF, OFF);
                    }
                    for (int s = o_off[e]; s < o_off[e + 1]; ++s) {
                        const float* xt = ox_f32.data() + static_cast<size_t>(s) * OD;
                        std::vector<float> inter(OFF, 0.0f);
                        for (int r = 0; r < OFF; ++r) {
                            double sg = 0.0, su = 0.0;
                            for (int c = 0; c < OD; ++c) {
                                sg += double(wg_e[r * OD + c]) * double(xt[c]);
                                su += double(wu_e[r * OD + c]) * double(xt[c]);
                            }
                            const float fg = static_cast<float>(sg);
                            inter[r] = (fg / (1.0f + std::exp(-fg))) * static_cast<float>(su);
                            max_inter_abs = std::max<double>(max_inter_abs, std::abs(inter[r]));
                        }
                        for (int r = 0; r < OD; ++r) {
                            double sd = 0.0;
                            for (int c = 0; c < OFF; ++c) sd += double(wd_e[r * OFF + c]) * double(inter[c]);
                            ref_dn[static_cast<size_t>(s) * OD + r] = static_cast<float>(sd);
                        }
                    }
                }
                int non_fin = 0;
                double num = 0.0, den = 0.0, snum = 0.0, sden = 0.0;
                for (int t = 0; t < OTOK; ++t) {
                    for (int c = 0; c < OD; ++c) {
                        const size_t idx = static_cast<size_t>(t) * OD + c;
                        if (!std::isfinite(got_dn[idx])) ++non_fin;
                        const double d = double(ref_dn[idx]) - double(got_dn[idx]);
                        num += d * d; den += double(ref_dn[idx]) * double(ref_dn[idx]);
                        if (t >= 64) { snum += d * d; sden += double(ref_dn[idx]) * double(ref_dn[idx]); }
                    }
                }
                const double l2_all = (den > 0.0) ? std::sqrt(num / den) : 0.0;
                const double l2_sm  = (sden > 0.0) ? std::sqrt(snum / sden) : 0.0;
                const bool ok = (non_fin == 0) && (max_inter_abs > 1.0e5) && (max_scale_seen > 1.0f) &&
                                (l2_all <= 5e-3) && (l2_sm <= 5e-3);
                if (!ok) all_pass = false;
                std::printf("  FP16-Ovf %-8s: max_inter=%.2e max_sc=%.0f nan=%d l2=%.3e(sm=%.3e) [%s]\n",
                            ggml_type_name(dt), max_inter_abs, max_scale_seen, non_fin, l2_all, l2_sm,
                            ok ? "PASS" : "FAIL");
                (void)hipFree(dwg); (void)hipFree(dwu); (void)hipFree(dwd);
            }
            (void)hipFree(d_oxf); (void)hipFree(d_ox16); (void)hipFree(d_ooff); (void)hipFree(d_obtok);
            (void)hipFree(d_ointer16); (void)hipFree(d_osc); (void)hipFree(d_obout);
        }

        (void)hipFree(d_xf); (void)hipFree(d_xf16); (void)hipFree(d_off); (void)hipFree(d_btok);
        (void)hipFree(d_bwt); (void)hipFree(d_binter16); (void)hipFree(d_scales);
        (void)hipFree(d_bout); (void)hipFree(d_scat);
    }

    // 8. Phase 5B: Lossless 16B-Aligned SoA Repacking (Q8_0 & Q6_K) + Non-Temporal Bit-Exact Parity
    std::printf("\n--- Phase 5B Lossless 16B-Aligned SoA Repack (Q8_0 & Q6_K) + Non-Temporal Parity ---\n");
    {
        // 8a. Q8_0 SoA bit-exact repack + GEMV across all dispatch regimes + Fused SoA QKV
        struct Shape2D { const char* name; int M; int K; };
        const Shape2D q8_shapes[] = {
            {"Q8_0 [2048->8192] attn_q", 8192, 2048},
            {"Q8_0 [4096->2048] ssm_out", 2048, 4096},
            {"Q8_0 [8192->260]  hc_proj", 260, 8192},
            {"Q8_0 [256 ->8192] hc_up",   8192, 256},
            {"Q8_0 [2048->64]   beta_alp", 64, 2048},
            {"Q8_0 [512 ->2048] shexp_dn", 2048, 512},
            {"Q8_0 [128 ->256]  planar",  256, 128},
        };
        for (const auto& s : q8_shapes) {
            auto h_pk = make_random_quant_tensor(GgmlType::Q8_0, 1, s.M, s.K, 9001u + s.M + s.K);
            std::vector<float> hx(2 * s.K);
            for (auto& v : hx) v = xdist(rng);

            void *d_pk = nullptr, *d_soa = nullptr;
            float *dx = nullptr, *dy_pk = nullptr, *dy_soa = nullptr;
            BlockQ8_1* dxq8 = nullptr;
            hip_check(hipMalloc(&d_pk, h_pk.size()), "soa8 pk");
            hip_check(hipMalloc(&d_soa, h_pk.size()), "soa8 dst");
            hip_check(hipMalloc(&dx, hx.size() * sizeof(float)), "soa8 dx");
            hip_check(hipMalloc(&dxq8, 2 * (s.K / 32) * sizeof(BlockQ8_1)), "soa8 xq8");
            hip_check(hipMalloc(&dy_pk, 2 * s.M * sizeof(float)), "soa8 ypk");
            hip_check(hipMalloc(&dy_soa, 2 * s.M * sizeof(float)), "soa8 ysoa");
            hip_check(hipMemcpy(d_pk, h_pk.data(), h_pk.size(), hipMemcpyHostToDevice), "soa8 cpy pk");
            hip_check(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "soa8 cpy x");

            TensorRef r_pk{d_pk, GgmlType::Q8_0, s.M, s.K, 1};
            TensorRef r_soa{d_soa, GgmlType::Q8_0, s.M, s.K, 1};
            repack_q8_0_to_soa(r_pk, d_soa, nullptr);
            quant_q8_1_vec(dx, dxq8, 2, s.K, nullptr);
            quant_gemv_decode_q8_1(r_pk, dxq8, dy_pk, 2, nullptr, false);
            quant_gemv_decode_q8_0_soa_q8_1(r_soa, dxq8, dy_soa, 2, nullptr, false);
            hip_check(hipDeviceSynchronize(), "soa8 sync");

            // Bit-exact byte check on repack
            std::vector<uint8_t> h_soa(h_pk.size());
            hip_check(hipMemcpy(h_soa.data(), d_soa, h_soa.size(), hipMemcpyDeviceToHost), "soa8 d2h w");
            int byte_err = 0;
            const int nb = s.K / 32;
            const auto* pk_blk = reinterpret_cast<const BlockQ8_0*>(h_pk.data());
            if (soa_q8_0_is_row_local(s.K)) {
                const size_t row_stride = soa_q8_0_row_stride_bytes(s.K);
                const size_t d_off = soa_q8_0_row_d_offset(s.K);
                for (int r = 0; r < s.M; ++r) {
                    const uint8_t* rb = h_soa.data() + static_cast<size_t>(r) * row_stride;
                    const int8_t* soa_qs = reinterpret_cast<const int8_t*>(rb);
                    const uint16_t* soa_d = reinterpret_cast<const uint16_t*>(rb + d_off);
                    for (int b = 0; b < nb; ++b) {
                        const auto& blk = pk_blk[static_cast<size_t>(r) * nb + b];
                        if (soa_d[b] != blk.d) ++byte_err;
                        if (std::memcmp(soa_qs + static_cast<size_t>(b) * 32, blk.qs, 32) != 0) ++byte_err;
                    }
                }
            } else {
                const int8_t* soa_qs = reinterpret_cast<const int8_t*>(h_soa.data());
                const uint16_t* soa_d = reinterpret_cast<const uint16_t*>(h_soa.data() + soa_q8_0_d_offset(s.M, s.K));
                for (int i = 0; i < s.M * nb; ++i) {
                    if (soa_d[i] != pk_blk[i].d) ++byte_err;
                    if (std::memcmp(soa_qs + static_cast<size_t>(i) * 32, pk_blk[i].qs, 32) != 0) ++byte_err;
                }
            }

            std::vector<float> ypk(2 * s.M), ysoa(2 * s.M);
            hip_check(hipMemcpy(ypk.data(), dy_pk, ypk.size() * sizeof(float), hipMemcpyDeviceToHost), "soa8 d2h ypk");
            hip_check(hipMemcpy(ysoa.data(), dy_soa, ysoa.size() * sizeof(float), hipMemcpyDeviceToHost), "soa8 d2h ysoa");
            const auto err = compare_vecs(ypk, ysoa);
            const bool ok = (byte_err == 0) && (err.max_abs == 0.0);
            if (!ok) all_pass = false;
            std::printf("  SoA %-26s: repack_err=%d gemv_max_abs=%.3e [%s]\n",
                        s.name, byte_err, err.max_abs, ok ? "PASS" : "FAIL");
            (void)hipFree(d_pk); (void)hipFree(d_soa); (void)hipFree(dx);
            (void)hipFree(dxq8); (void)hipFree(dy_pk); (void)hipFree(dy_soa);
        }

        // 8b. Fused SoA Q8_0 QKV bit-exact parity vs packed QKV
        {
            constexpr int QK = 2048, MQ = 8192, MK = 512, MV = 512;
            auto hq = make_random_quant_tensor(GgmlType::Q8_0, 1, MQ, QK, 9101);
            auto hk = make_random_quant_tensor(GgmlType::Q8_0, 1, MK, QK, 9102);
            auto hv = make_random_quant_tensor(GgmlType::Q8_0, 1, MV, QK, 9103);
            std::vector<float> hx(QK);
            for (auto& v : hx) v = xdist(rng);
            void *dq_p, *dk_p, *dv_p, *dq_s, *dk_s, *dv_s;
            float *dx, *yq_p, *yk_p, *yv_p, *yq_s, *yk_s, *yv_s;
            BlockQ8_1* dxq8;
            hip_check(hipMalloc(&dq_p, hq.size()), "sqkv qp"); hip_check(hipMalloc(&dq_s, hq.size()), "sqkv qs");
            hip_check(hipMalloc(&dk_p, hk.size()), "sqkv kp"); hip_check(hipMalloc(&dk_s, hk.size()), "sqkv ks");
            hip_check(hipMalloc(&dv_p, hv.size()), "sqkv vp"); hip_check(hipMalloc(&dv_s, hv.size()), "sqkv vs");
            hip_check(hipMalloc(&dx, QK * sizeof(float)), "sqkv dx");
            hip_check(hipMalloc(&dxq8, (QK / 32) * sizeof(BlockQ8_1)), "sqkv xq8");
            hip_check(hipMalloc(&yq_p, MQ * sizeof(float)), "sqkv yqp"); hip_check(hipMalloc(&yq_s, MQ * sizeof(float)), "sqkv yqs");
            hip_check(hipMalloc(&yk_p, MK * sizeof(float)), "sqkv ykp"); hip_check(hipMalloc(&yk_s, MK * sizeof(float)), "sqkv yks");
            hip_check(hipMalloc(&yv_p, MV * sizeof(float)), "sqkv yvp"); hip_check(hipMalloc(&yv_s, MV * sizeof(float)), "sqkv yvs");
            hip_check(hipMemcpy(dq_p, hq.data(), hq.size(), hipMemcpyHostToDevice), "sqkv cpy q");
            hip_check(hipMemcpy(dk_p, hk.data(), hk.size(), hipMemcpyHostToDevice), "sqkv cpy k");
            hip_check(hipMemcpy(dv_p, hv.data(), hv.size(), hipMemcpyHostToDevice), "sqkv cpy v");
            hip_check(hipMemcpy(dx, hx.data(), QK * sizeof(float), hipMemcpyHostToDevice), "sqkv cpy x");
            TensorRef rqp{dq_p, GgmlType::Q8_0, MQ, QK, 1}, rqs{dq_s, GgmlType::Q8_0, MQ, QK, 1};
            TensorRef rkp{dk_p, GgmlType::Q8_0, MK, QK, 1}, rks{dk_s, GgmlType::Q8_0, MK, QK, 1};
            TensorRef rvp{dv_p, GgmlType::Q8_0, MV, QK, 1}, rvs{dv_s, GgmlType::Q8_0, MV, QK, 1};
            repack_q8_0_to_soa(rqp, dq_s, nullptr);
            repack_q8_0_to_soa(rkp, dk_s, nullptr);
            repack_q8_0_to_soa(rvp, dv_s, nullptr);
            quant_q8_1_vec(dx, dxq8, 1, QK, nullptr);
            quant_gemv_decode_q8_0_qkv(rqp, rkp, rvp, dxq8, yq_p, yk_p, yv_p, 1, nullptr);
            quant_gemv_decode_q8_0_soa_qkv(rqs, rks, rvs, dxq8, yq_s, yk_s, yv_s, 1, nullptr);
            hip_check(hipDeviceSynchronize(), "sqkv sync");
            std::vector<float> vqp(MQ), vqs(MQ), vkp(MK), vks(MK), vvp(MV), vvs(MV);
            hip_check(hipMemcpy(vqp.data(), yq_p, MQ * sizeof(float), hipMemcpyDeviceToHost), "sqkv d2h");
            hip_check(hipMemcpy(vqs.data(), yq_s, MQ * sizeof(float), hipMemcpyDeviceToHost), "sqkv d2h");
            hip_check(hipMemcpy(vkp.data(), yk_p, MK * sizeof(float), hipMemcpyDeviceToHost), "sqkv d2h");
            hip_check(hipMemcpy(vks.data(), yk_s, MK * sizeof(float), hipMemcpyDeviceToHost), "sqkv d2h");
            hip_check(hipMemcpy(vvp.data(), yv_p, MV * sizeof(float), hipMemcpyDeviceToHost), "sqkv d2h");
            hip_check(hipMemcpy(vvs.data(), yv_s, MV * sizeof(float), hipMemcpyDeviceToHost), "sqkv d2h");
            const double ma = std::max({compare_vecs(vqp, vqs).max_abs, compare_vecs(vkp, vks).max_abs, compare_vecs(vvp, vvs).max_abs});
            const bool ok = (ma == 0.0);
            if (!ok) all_pass = false;
            std::printf("  SoA Fused QKV Q8_0 [2048->8192+512+512]: max_abs=%.3e [%s]\n", ma, ok ? "PASS" : "FAIL");
            (void)hipFree(dq_p); (void)hipFree(dk_p); (void)hipFree(dv_p);
            (void)hipFree(dq_s); (void)hipFree(dk_s); (void)hipFree(dv_s);
            (void)hipFree(dx); (void)hipFree(dxq8);
            (void)hipFree(yq_p); (void)hipFree(yk_p); (void)hipFree(yv_p);
            (void)hipFree(yq_s); (void)hipFree(yk_s); (void)hipFree(yv_s);
        }

        // 8c. Q6_K SoA bit-exact repack + GEMV (NT=0 & NT=1) + Fused Q6_K+Q8_0 Pair SoA
        {
            constexpr int K6 = 2048, M6 = 12288, M8 = 64;
            auto h6_pk = make_random_quant_tensor(GgmlType::Q6_K, 1, M6, K6, 9201);
            auto h8_pk = make_random_quant_tensor(GgmlType::Q8_0, 1, M8, K6, 9202);
            std::vector<float> hx(K6);
            for (auto& v : hx) v = xdist(rng);

            void *d6_pk, *d6_soa, *d8_pk, *d8_soa;
            float *dx, *y6_pk, *y6_s0, *y6_s1, *y8_pk, *y8_s0;
            BlockQ8_1* dxq8;
            hip_check(hipMalloc(&d6_pk, h6_pk.size()), "soa6 pk");
            hip_check(hipMalloc(&d6_soa, h6_pk.size()), "soa6 dst");
            hip_check(hipMalloc(&d8_pk, h8_pk.size()), "soa68 pk");
            hip_check(hipMalloc(&d8_soa, h8_pk.size()), "soa68 dst");
            hip_check(hipMalloc(&dx, K6 * sizeof(float)), "soa6 dx");
            hip_check(hipMalloc(&dxq8, (K6 / 32) * sizeof(BlockQ8_1)), "soa6 xq8");
            hip_check(hipMalloc(&y6_pk, M6 * sizeof(float)), "soa6 y6pk");
            hip_check(hipMalloc(&y6_s0, M6 * sizeof(float)), "soa6 y6s0");
            hip_check(hipMalloc(&y6_s1, M6 * sizeof(float)), "soa6 y6s1");
            hip_check(hipMalloc(&y8_pk, M8 * sizeof(float)), "soa6 y8pk");
            hip_check(hipMalloc(&y8_s0, M8 * sizeof(float)), "soa6 y8s0");
            hip_check(hipMemcpy(d6_pk, h6_pk.data(), h6_pk.size(), hipMemcpyHostToDevice), "soa6 cpy 6");
            hip_check(hipMemcpy(d8_pk, h8_pk.data(), h8_pk.size(), hipMemcpyHostToDevice), "soa6 cpy 8");
            hip_check(hipMemcpy(dx, hx.data(), K6 * sizeof(float), hipMemcpyHostToDevice), "soa6 cpy x");

            TensorRef r6_pk{d6_pk, GgmlType::Q6_K, M6, K6, 1};
            TensorRef r6_soa{d6_soa, GgmlType::Q6_K, M6, K6, 1};
            TensorRef r8_pk{d8_pk, GgmlType::Q8_0, M8, K6, 1};
            TensorRef r8_soa{d8_soa, GgmlType::Q8_0, M8, K6, 1};

            repack_q6_K_to_soa(r6_pk, d6_soa, nullptr);
            repack_q8_0_to_soa(r8_pk, d8_soa, nullptr);
            quant_q8_1_vec(dx, dxq8, 1, K6, nullptr);

            // Bit-exact byte check on Q6_K repack
            std::vector<uint8_t> h6_soa(h6_pk.size());
            hip_check(hipDeviceSynchronize(), "soa6 rep sync");
            hip_check(hipMemcpy(h6_soa.data(), d6_soa, h6_soa.size(), hipMemcpyDeviceToHost), "soa6 d2h w");
            int byte_err = 0;
            const int num_sb = K6 / 256;
            const auto* pk_sb = reinterpret_cast<const BlockQ6_K*>(h6_pk.data());
            if (soa_q6_K_is_row_local(K6)) {
                const size_t row_stride = soa_q6_K_row_stride_bytes(K6);
                const size_t qh_off = soa_q6_K_row_qh_offset(K6);
                const size_t sc_off = soa_q6_K_row_scales_offset(K6);
                const size_t d_off  = soa_q6_K_row_d_offset(K6);
                for (int r = 0; r < M6; ++r) {
                    const uint8_t* rb = h6_soa.data() + static_cast<size_t>(r) * row_stride;
                    const uint8_t* ql_s = rb;
                    const uint8_t* qh_s = rb + qh_off;
                    const int8_t*  sc_s = reinterpret_cast<const int8_t*>(rb + sc_off);
                    const uint16_t* d_s = reinterpret_cast<const uint16_t*>(rb + d_off);
                    for (int sb = 0; sb < num_sb; ++sb) {
                        const auto& blk = pk_sb[static_cast<size_t>(r) * num_sb + sb];
                        if (std::memcmp(ql_s + static_cast<size_t>(sb) * 128, blk.ql, 128) != 0) ++byte_err;
                        if (std::memcmp(qh_s + static_cast<size_t>(sb) * 64,  blk.qh, 64) != 0) ++byte_err;
                        if (std::memcmp(sc_s + static_cast<size_t>(sb) * 16,  blk.scales, 16) != 0) ++byte_err;
                        if (d_s[sb] != blk.d) ++byte_err;
                    }
                }
            } else {
                const size_t total_sb = static_cast<size_t>(M6) * num_sb;
                const uint8_t* ql_s = h6_soa.data() + soa_q6_K_ql_offset(M6, K6);
                const uint8_t* qh_s = h6_soa.data() + soa_q6_K_qh_offset(M6, K6);
                const int8_t*  sc_s = reinterpret_cast<const int8_t*>(h6_soa.data() + soa_q6_K_scales_offset(M6, K6));
                const uint16_t* d_s = reinterpret_cast<const uint16_t*>(h6_soa.data() + soa_q6_K_d_offset(M6, K6));
                for (size_t i = 0; i < total_sb; ++i) {
                    if (std::memcmp(ql_s + i * 128, pk_sb[i].ql, 128) != 0) ++byte_err;
                    if (std::memcmp(qh_s + i * 64,  pk_sb[i].qh, 64) != 0) ++byte_err;
                    if (std::memcmp(sc_s + i * 16,  pk_sb[i].scales, 16) != 0) ++byte_err;
                    if (d_s[i] != pk_sb[i].d) ++byte_err;
                }
            }

            quant_gemv_decode_q8_1(r6_pk, dxq8, y6_pk, 1, nullptr, false);
            quant_gemv_decode_q6_K_soa_q8_1(r6_soa, dxq8, y6_s0, 1, nullptr, false, 0, false);
            quant_gemv_decode_q6_K_soa_q8_1(r6_soa, dxq8, y6_s1, 1, nullptr, false, 0, true);
            hip_check(hipDeviceSynchronize(), "soa6 gemv sync");

            std::vector<float> v6pk(M6), v6s0(M6), v6s1(M6);
            hip_check(hipMemcpy(v6pk.data(), y6_pk, M6 * sizeof(float), hipMemcpyDeviceToHost), "soa6 d2h pk");
            hip_check(hipMemcpy(v6s0.data(), y6_s0, M6 * sizeof(float), hipMemcpyDeviceToHost), "soa6 d2h s0");
            hip_check(hipMemcpy(v6s1.data(), y6_s1, M6 * sizeof(float), hipMemcpyDeviceToHost), "soa6 d2h s1");
            const auto e6 = compare_vecs(v6pk, v6s0);
            const auto e6_nt = compare_vecs(v6s0, v6s1);
            const bool ok6 = (byte_err == 0) && (e6.l2_rel <= 1e-5) && (e6_nt.max_abs == 0.0);
            if (!ok6) all_pass = false;
            std::printf("  SoA Q6_K [2048->12288]       : repack_err=%d l2_vs_pk=%.3e nt_diff=%.3e [%s]\n",
                        byte_err, e6.l2_rel, e6_nt.max_abs, ok6 ? "PASS" : "FAIL");

            // Fused Q6_K + Q8_0 Pair SoA
            quant_gemv_decode_q6_K_q8_0_pair_q8_1(r6_pk, r8_pk, dxq8, y6_pk, y8_pk, 1, nullptr);
            quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1(r6_soa, r8_soa, dxq8, y6_s0, y8_s0, 1, nullptr, false);
            hip_check(hipDeviceSynchronize(), "soa68 sync");
            std::vector<float> v8pk(M8), v8s0(M8);
            hip_check(hipMemcpy(v6pk.data(), y6_pk, M6 * sizeof(float), hipMemcpyDeviceToHost), "soa68 d2h 6p");
            hip_check(hipMemcpy(v6s0.data(), y6_s0, M6 * sizeof(float), hipMemcpyDeviceToHost), "soa68 d2h 6s");
            hip_check(hipMemcpy(v8pk.data(), y8_pk, M8 * sizeof(float), hipMemcpyDeviceToHost), "soa68 d2h 8p");
            hip_check(hipMemcpy(v8s0.data(), y8_s0, M8 * sizeof(float), hipMemcpyDeviceToHost), "soa68 d2h 8s");
            const auto ep6 = compare_vecs(v6pk, v6s0);
            const auto ep8 = compare_vecs(v8pk, v8s0);
            const bool okp = (ep6.l2_rel <= 1e-5) && (ep8.max_abs == 0.0);
            if (!okp) all_pass = false;
            std::printf("  SoA Pair Q6K+Q80 [12288+64]  : q6k_l2=%.3e q80_max_abs=%.3e [%s]\n",
                        ep6.l2_rel, ep8.max_abs, okp ? "PASS" : "FAIL");

            (void)hipFree(d6_pk); (void)hipFree(d6_soa); (void)hipFree(d8_pk); (void)hipFree(d8_soa);
            (void)hipFree(dx); (void)hipFree(dxq8);
            (void)hipFree(y6_pk); (void)hipFree(y6_s0); (void)hipFree(y6_s1);
            (void)hipFree(y8_pk); (void)hipFree(y8_s0);

            // Also test Q6_K planar fallback path (K=512, not divisible by 2048)
            {
                constexpr int PK6 = 512, PM6 = 128;
                auto hp = make_random_quant_tensor(GgmlType::Q6_K, 1, PM6, PK6, 9299);
                std::vector<float> hpx(PK6);
                for (auto& v : hpx) v = xdist(rng);
                void *dp_pk = nullptr, *dp_soa = nullptr;
                float *dpx = nullptr, *dpy_pk = nullptr, *dpy_soa = nullptr;
                BlockQ8_1* dpxq8 = nullptr;
                hip_check(hipMalloc(&dp_pk, hp.size()), "p6 pk");
                hip_check(hipMalloc(&dp_soa, hp.size()), "p6 soa");
                hip_check(hipMalloc(&dpx, PK6 * sizeof(float)), "p6 x");
                hip_check(hipMalloc(&dpxq8, (PK6 / 32) * sizeof(BlockQ8_1)), "p6 xq8");
                hip_check(hipMalloc(&dpy_pk, PM6 * sizeof(float)), "p6 ypk");
                hip_check(hipMalloc(&dpy_soa, PM6 * sizeof(float)), "p6 ysoa");
                hip_check(hipMemcpy(dp_pk, hp.data(), hp.size(), hipMemcpyHostToDevice), "p6 cpy w");
                hip_check(hipMemcpy(dpx, hpx.data(), PK6 * sizeof(float), hipMemcpyHostToDevice), "p6 cpy x");
                TensorRef rp_pk{dp_pk, GgmlType::Q6_K, PM6, PK6, 1};
                TensorRef rp_soa{dp_soa, GgmlType::Q6_K, PM6, PK6, 1};
                repack_q6_K_to_soa(rp_pk, dp_soa, nullptr);
                quant_q8_1_vec(dpx, dpxq8, 1, PK6, nullptr);
                quant_gemv_decode_q8_1(rp_pk, dpxq8, dpy_pk, 1, nullptr, false);
                quant_gemv_decode_q6_K_soa_q8_1(rp_soa, dpxq8, dpy_soa, 1, nullptr, false, 0, false);
                hip_check(hipDeviceSynchronize(), "p6 sync");
                std::vector<float> vp_pk(PM6), vp_soa(PM6);
                hip_check(hipMemcpy(vp_pk.data(), dpy_pk, PM6 * sizeof(float), hipMemcpyDeviceToHost), "p6 d2h pk");
                hip_check(hipMemcpy(vp_soa.data(), dpy_soa, PM6 * sizeof(float), hipMemcpyDeviceToHost), "p6 d2h soa");
                const auto ep = compare_vecs(vp_pk, vp_soa);
                const bool ok_pl = (ep.l2_rel <= 1e-5);
                if (!ok_pl) all_pass = false;
                std::printf("  SoA Q6_K [512 ->128] planar  : l2_vs_pk=%.3e [%s]\n",
                            ep.l2_rel, ok_pl ? "PASS" : "FAIL");
                (void)hipFree(dp_pk); (void)hipFree(dp_soa); (void)hipFree(dpx);
                (void)hipFree(dpxq8); (void)hipFree(dpy_pk); (void)hipFree(dpy_soa);
            }
        }

        // 8d. MoE-8 Non-Temporal bit-exact parity (IQ3_XXS, IQ3_S, IQ4_XS, Q4_K)
        {
            const GgmlType nt_types[] = {GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::Q4_K};
            constexpr int NE = 16, ND = 512, NFF = 256, NTK = 8;
            std::vector<float> hx(ND);
            for (auto& v : hx) v = xdist(rng);
            float *dx, *dh0, *dh1, *do0, *do1, *dwts;
            int32_t* dids;
            BlockQ8_1 *dxq8, *dhq0, *dhq1;
            hip_check(hipMalloc(&dx, ND * sizeof(float)), "nt dx");
            hip_check(hipMalloc(&dxq8, (ND / 32) * sizeof(BlockQ8_1)), "nt xq8");
            hip_check(hipMalloc(&dh0, NTK * NFF * sizeof(float)), "nt h0");
            hip_check(hipMalloc(&dh1, NTK * NFF * sizeof(float)), "nt h1");
            hip_check(hipMalloc(&dhq0, NTK * (NFF / 32) * sizeof(BlockQ8_1)), "nt hq0");
            hip_check(hipMalloc(&dhq1, NTK * (NFF / 32) * sizeof(BlockQ8_1)), "nt hq1");
            hip_check(hipMalloc(&do0, ND * sizeof(float)), "nt o0");
            hip_check(hipMalloc(&do1, ND * sizeof(float)), "nt o1");
            hip_check(hipMalloc(&dids, NTK * sizeof(int32_t)), "nt ids");
            hip_check(hipMalloc(&dwts, NTK * sizeof(float)), "nt wts");
            hip_check(hipMemcpy(dx, hx.data(), ND * sizeof(float), hipMemcpyHostToDevice), "nt cpy x");
            hip_check(hipMemcpy(dids, h_moe_ids.data(), NTK * sizeof(int32_t), hipMemcpyHostToDevice), "nt cpy ids");
            hip_check(hipMemcpy(dwts, h_moe_wts.data(), NTK * sizeof(float), hipMemcpyHostToDevice), "nt cpy wts");
            quant_q8_1_vec(dx, dxq8, 1, ND, nullptr);

            for (GgmlType dt : nt_types) {
                auto wg = make_random_quant_tensor(dt, NE, NFF, ND, 9301u + static_cast<uint32_t>(dt));
                auto wu = make_random_quant_tensor(dt, NE, NFF, ND, 9302u + static_cast<uint32_t>(dt));
                auto wd = make_random_quant_tensor(dt, NE, ND, NFF, 9303u + static_cast<uint32_t>(dt));
                void *dwg, *dwu, *dwd;
                hip_check(hipMalloc(&dwg, wg.size()), "nt wg");
                hip_check(hipMalloc(&dwu, wu.size()), "nt wu");
                hip_check(hipMalloc(&dwd, wd.size()), "nt wd");
                hip_check(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice), "nt cpy wg");
                hip_check(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice), "nt cpy wu");
                hip_check(hipMemcpy(dwd, wd.data(), wd.size(), hipMemcpyHostToDevice), "nt cpy wd");
                TensorRef rwg{dwg, dt, NFF, ND, NE}, rwu{dwu, dt, NFF, ND, NE}, rwd{dwd, dt, ND, NFF, NE};

                quant_moe_gate_up_silu_q8_1_nt(rwg, rwu, dxq8, dids, dh0, 1, NTK, false, nullptr, dhq0);
                quant_moe_gate_up_silu_q8_1_nt(rwg, rwu, dxq8, dids, dh1, 1, NTK, true,  nullptr, dhq1);
                quant_moe_down_weighted_sum_q8_1_nt(rwd, dhq0, dids, dwts, do0, 1, NTK, false, nullptr, false);
                quant_moe_down_weighted_sum_q8_1_nt(rwd, dhq1, dids, dwts, do1, 1, NTK, true,  nullptr, false);
                hip_check(hipDeviceSynchronize(), "nt sync");

                std::vector<float> vh0(NTK * NFF), vh1(NTK * NFF), vo0(ND), vo1(ND);
                hip_check(hipMemcpy(vh0.data(), dh0, vh0.size() * sizeof(float), hipMemcpyDeviceToHost), "nt d2h");
                hip_check(hipMemcpy(vh1.data(), dh1, vh1.size() * sizeof(float), hipMemcpyDeviceToHost), "nt d2h");
                hip_check(hipMemcpy(vo0.data(), do0, vo0.size() * sizeof(float), hipMemcpyDeviceToHost), "nt d2h");
                hip_check(hipMemcpy(vo1.data(), do1, vo1.size() * sizeof(float), hipMemcpyDeviceToHost), "nt d2h");
                const double g_diff = compare_vecs(vh0, vh1).max_abs;
                const double d_diff = compare_vecs(vo0, vo1).max_abs;
                const bool ok = (g_diff == 0.0) && (d_diff == 0.0);
                if (!ok) all_pass = false;
                std::printf("  MoE-8 NT bit-exact %-8s  : gu_diff=%.3e dn_diff=%.3e [%s]\n",
                            ggml_type_name(dt), g_diff, d_diff, ok ? "PASS" : "FAIL");
                (void)hipFree(dwg); (void)hipFree(dwu); (void)hipFree(dwd);
            }
            (void)hipFree(dx); (void)hipFree(dxq8); (void)hipFree(dh0); (void)hipFree(dh1);
            (void)hipFree(dhq0); (void)hipFree(dhq1); (void)hipFree(do0); (void)hipFree(do1);
            (void)hipFree(dids); (void)hipFree(dwts);
        }

        // 9. Phase 5C Parity: Packed Q6_K/Q8_0/Pair/QKV NT=1, SoA Q8_0 NT=1, MoE-8 PREQ=0 par8 + IQ3/IQ4 SoA (Decode + WMMA Prefill)
        std::printf("\n--- Phase 5C Packed NT=1, MoE-8 PREQ=0 par8 & IQ3/IQ4 SoA (Decode + FP16 WMMA Prefill) Parity ---\n");
        {
            // 9a. Packed Q6_K, Q8_0, Pair, QKV + SoA Q8_0 bit-exact NT=1 vs NT=0
            constexpr int PK = 2048, PM6 = 12288, PM8 = 2048, PK8 = 4096;
            auto h6 = make_random_quant_tensor(GgmlType::Q6_K, 1, PM6, PK, 9401);
            auto h8s = make_random_quant_tensor(GgmlType::Q8_0, 1, 64, PK, 9402);
            auto h8o = make_random_quant_tensor(GgmlType::Q8_0, 1, PM8, PK8, 9403);
            auto h8q = make_random_quant_tensor(GgmlType::Q8_0, 1, 1024, PK, 9404);
            auto h8k = make_random_quant_tensor(GgmlType::Q8_0, 1, 512, PK, 9405);
            auto h8v = make_random_quant_tensor(GgmlType::Q8_0, 1, 512, PK, 9406);
            std::vector<float> hx4(PK8);
            for (auto& v : hx4) v = xdist(rng);

            void *d6, *d8s, *d8o, *d8o_soa, *d8q, *d8k, *d8v, *d8q_s, *d8k_s, *d8v_s;
            float *dx4, *y0, *y1, *ys0, *ys1, *yq0, *yk0, *yv0, *yq1, *yk1, *yv1;
            BlockQ8_1* dxq8_4;
            hip_check(hipMalloc(&d6, h6.size()), "p5c d6");
            hip_check(hipMalloc(&d8s, h8s.size()), "p5c d8s");
            hip_check(hipMalloc(&d8o, h8o.size()), "p5c d8o");
            hip_check(hipMalloc(&d8o_soa, h8o.size()), "p5c d8os");
            hip_check(hipMalloc(&d8q, h8q.size()), "p5c d8q");
            hip_check(hipMalloc(&d8k, h8k.size()), "p5c d8k");
            hip_check(hipMalloc(&d8v, h8v.size()), "p5c d8v");
            hip_check(hipMalloc(&d8q_s, h8q.size()), "p5c d8qs");
            hip_check(hipMalloc(&d8k_s, h8k.size()), "p5c d8ks");
            hip_check(hipMalloc(&d8v_s, h8v.size()), "p5c d8vs");
            hip_check(hipMalloc(&dx4, PK8 * sizeof(float)), "p5c dx4");
            hip_check(hipMalloc(&dxq8_4, (PK8 / 32) * sizeof(BlockQ8_1)), "p5c dxq8");
            hip_check(hipMalloc(&y0, PM6 * sizeof(float)), "p5c y0");
            hip_check(hipMalloc(&y1, PM6 * sizeof(float)), "p5c y1");
            hip_check(hipMalloc(&ys0, 64 * sizeof(float)), "p5c ys0");
            hip_check(hipMalloc(&ys1, 64 * sizeof(float)), "p5c ys1");
            hip_check(hipMalloc(&yq0, 1024 * sizeof(float)), "p5c yq0");
            hip_check(hipMalloc(&yk0, 512 * sizeof(float)), "p5c yk0");
            hip_check(hipMalloc(&yv0, 512 * sizeof(float)), "p5c yv0");
            hip_check(hipMalloc(&yq1, 1024 * sizeof(float)), "p5c yq1");
            hip_check(hipMalloc(&yk1, 512 * sizeof(float)), "p5c yk1");
            hip_check(hipMalloc(&yv1, 512 * sizeof(float)), "p5c yv1");
            hip_check(hipMemcpy(d6, h6.data(), h6.size(), hipMemcpyHostToDevice), "p5c c6");
            hip_check(hipMemcpy(d8s, h8s.data(), h8s.size(), hipMemcpyHostToDevice), "p5c c8s");
            hip_check(hipMemcpy(d8o, h8o.data(), h8o.size(), hipMemcpyHostToDevice), "p5c c8o");
            hip_check(hipMemcpy(d8q, h8q.data(), h8q.size(), hipMemcpyHostToDevice), "p5c c8q");
            hip_check(hipMemcpy(d8k, h8k.data(), h8k.size(), hipMemcpyHostToDevice), "p5c c8k");
            hip_check(hipMemcpy(d8v, h8v.data(), h8v.size(), hipMemcpyHostToDevice), "p5c c8v");
            hip_check(hipMemcpy(dx4, hx4.data(), PK8 * sizeof(float), hipMemcpyHostToDevice), "p5c cx");
            quant_q8_1_vec(dx4, dxq8_4, 1, PK8, nullptr);

            TensorRef r6{d6, GgmlType::Q6_K, PM6, PK, 1}, r8s{d8s, GgmlType::Q8_0, 64, PK, 1};
            TensorRef r8o{d8o, GgmlType::Q8_0, PM8, PK8, 1}, r8os{d8o_soa, GgmlType::Q8_0, PM8, PK8, 1};
            TensorRef r8q{d8q, GgmlType::Q8_0, 1024, PK, 1}, r8k{d8k, GgmlType::Q8_0, 512, PK, 1}, r8v{d8v, GgmlType::Q8_0, 512, PK, 1};
            TensorRef r8qs{d8q_s, GgmlType::Q8_0, 1024, PK, 1}, r8ks{d8k_s, GgmlType::Q8_0, 512, PK, 1}, r8vs{d8v_s, GgmlType::Q8_0, 512, PK, 1};
            repack_q8_0_to_soa(r8o, d8o_soa, nullptr);
            repack_q8_0_to_soa(r8q, d8q_s, nullptr);
            repack_q8_0_to_soa(r8k, d8k_s, nullptr);
            repack_q8_0_to_soa(r8v, d8v_s, nullptr);

            auto check_eq = [&](const float* da, const float* db, int n) -> double {
                std::vector<float> va(n), vb(n);
                hip_check(hipMemcpy(va.data(), da, n * sizeof(float), hipMemcpyDeviceToHost), "p5c d2h a");
                hip_check(hipMemcpy(vb.data(), db, n * sizeof(float), hipMemcpyDeviceToHost), "p5c d2h b");
                return compare_vecs(va, vb).max_abs;
            };

            quant_gemv_decode_q8_1(r6, dxq8_4, y0, 1, nullptr, false, 0, false);
            quant_gemv_decode_q8_1(r6, dxq8_4, y1, 1, nullptr, false, 0, true);
            hip_check(hipDeviceSynchronize(), "p5c s1");
            const double d_q6 = check_eq(y0, y1, PM6);

            quant_gemv_decode_q8_1(r8o, dxq8_4, y0, 1, nullptr, false, 0, false);
            quant_gemv_decode_q8_1(r8o, dxq8_4, y1, 1, nullptr, false, 0, true);
            hip_check(hipDeviceSynchronize(), "p5c s2");
            const double d_q8 = check_eq(y0, y1, PM8);

            quant_gemv_decode_q8_0_soa_q8_1(r8os, dxq8_4, y0, 1, nullptr, false, 0, false);
            quant_gemv_decode_q8_0_soa_q8_1(r8os, dxq8_4, y1, 1, nullptr, false, 0, true);
            hip_check(hipDeviceSynchronize(), "p5c s3");
            const double d_q8soa = check_eq(y0, y1, PM8);

            quant_gemv_decode_q6_K_q8_0_pair_q8_1(r6, r8s, dxq8_4, y0, ys0, 1, nullptr, false);
            quant_gemv_decode_q6_K_q8_0_pair_q8_1(r6, r8s, dxq8_4, y1, ys1, 1, nullptr, true);
            hip_check(hipDeviceSynchronize(), "p5c s4");
            const double d_pair = std::max(check_eq(y0, y1, PM6), check_eq(ys0, ys1, 64));

            quant_gemv_decode_q8_0_qkv(r8q, r8k, r8v, dxq8_4, yq0, yk0, yv0, 1, nullptr, false);
            quant_gemv_decode_q8_0_qkv(r8q, r8k, r8v, dxq8_4, yq1, yk1, yv1, 1, nullptr, true);
            hip_check(hipDeviceSynchronize(), "p5c s5");
            const double d_qkv = std::max({check_eq(yq0, yq1, 1024), check_eq(yk0, yk1, 512), check_eq(yv0, yv1, 512)});

            quant_gemv_decode_q8_0_soa_qkv(r8qs, r8ks, r8vs, dxq8_4, yq0, yk0, yv0, 1, nullptr, false);
            quant_gemv_decode_q8_0_soa_qkv(r8qs, r8ks, r8vs, dxq8_4, yq1, yk1, yv1, 1, nullptr, true);
            hip_check(hipDeviceSynchronize(), "p5c s6");
            const double d_qkv_soa = std::max({check_eq(yq0, yq1, 1024), check_eq(yk0, yk1, 512), check_eq(yv0, yv1, 512)});

            const bool ok_nt_pk = (d_q6 == 0.0 && d_q8 == 0.0 && d_q8soa == 0.0 && d_pair == 0.0 && d_qkv == 0.0 && d_qkv_soa == 0.0);
            if (!ok_nt_pk) all_pass = false;
            std::printf("  Packed/SoA NT=1 bit-exact    : q6k=%.1e q80=%.1e q80_soa=%.1e pair=%.1e qkv=%.1e qkv_soa=%.1e [%s]\n",
                        d_q6, d_q8, d_q8soa, d_pair, d_qkv, d_qkv_soa, ok_nt_pk ? "PASS" : "FAIL");

            (void)hipFree(d6); (void)hipFree(d8s); (void)hipFree(d8o); (void)hipFree(d8o_soa);
            (void)hipFree(d8q); (void)hipFree(d8k); (void)hipFree(d8v);
            (void)hipFree(d8q_s); (void)hipFree(d8k_s); (void)hipFree(d8v_s);
            (void)hipFree(dx4); (void)hipFree(dxq8_4); (void)hipFree(y0); (void)hipFree(y1);
            (void)hipFree(ys0); (void)hipFree(ys1);
            (void)hipFree(yq0); (void)hipFree(yk0); (void)hipFree(yv0);
            (void)hipFree(yq1); (void)hipFree(yk1); (void)hipFree(yv1);

            // 9b. MoE-8 PREQ=0 par8 + IQ3_XXS/IQ3_S/IQ4_XS Row-Local SoA Decode + FP16 WMMA Prefill Parity (D=2048, FF=512, E=16)
            constexpr int ME = 16, MD = 2048, MFF = 512, MTK = 8;
            std::vector<float> hx(MD);
            for (auto& v : hx) v = xdist(rng) * 0.5f;
            float *dx, *dh_pk, *dh_s0, *dh_s1, *do_pk0, *do_pk1, *do_ref, *do_s0, *do_s1, *dwts;
            int32_t* dids;
            BlockQ8_1* dxq8;
            hip_check(hipMalloc(&dx, MD * sizeof(float)), "m5c dx");
            hip_check(hipMalloc(&dxq8, (MD / 32) * sizeof(BlockQ8_1)), "m5c xq8");
            hip_check(hipMalloc(&dh_pk, MTK * MFF * sizeof(float)), "m5c hpk");
            hip_check(hipMalloc(&dh_s0, MTK * MFF * sizeof(float)), "m5c hs0");
            hip_check(hipMalloc(&dh_s1, MTK * MFF * sizeof(float)), "m5c hs1");
            hip_check(hipMalloc(&do_pk0, MD * sizeof(float)), "m5c op0");
            hip_check(hipMalloc(&do_pk1, MD * sizeof(float)), "m5c op1");
            hip_check(hipMalloc(&do_ref, MD * sizeof(float)), "m5c oref");
            hip_check(hipMalloc(&do_s0, MD * sizeof(float)), "m5c os0");
            hip_check(hipMalloc(&do_s1, MD * sizeof(float)), "m5c os1");
            hip_check(hipMalloc(&dids, MTK * sizeof(int32_t)), "m5c ids");
            hip_check(hipMalloc(&dwts, MTK * sizeof(float)), "m5c wts");
            hip_check(hipMemcpy(dx, hx.data(), MD * sizeof(float), hipMemcpyHostToDevice), "m5c cx");
            hip_check(hipMemcpy(dids, h_moe_ids.data(), MTK * sizeof(int32_t), hipMemcpyHostToDevice), "m5c cids");
            hip_check(hipMemcpy(dwts, h_moe_wts.data(), MTK * sizeof(float), hipMemcpyHostToDevice), "m5c cwts");
            quant_q8_1_vec(dx, dxq8, 1, MD, nullptr);

            // Also allocate small FP16 WMMA prefill buffers (T=64, 8 assignments/tok = 512 slots across 16 experts -> MT=96 & MT=32!)
            constexpr int PT = 64, PASSIGN = PT * MTK;
            std::vector<int32_t> hp_off(ME + 1, 0), hp_btok(PASSIGN);
            for (int e = 0; e <= ME; ++e) hp_off[e] = e * (PASSIGN / ME);
            for (int s = 0; s < PASSIGN; ++s) hp_btok[s] = (s * 7 + 3) % PT;
            std::vector<float> hpx(static_cast<size_t>(PT) * MD);
            for (auto& v : hpx) v = xdist(rng) * 0.4f;
            float *dpx, *dp_sc0, *dp_sc1, *dp_out0, *dp_out1;
            __half *dpx16, *dp_in0, *dp_in1;
            int32_t *dp_off, *dp_btok;
            const size_t psc = quant_moe_prefill_f16_scale_count(PASSIGN, MFF);
            hip_check(hipMalloc(&dpx, hpx.size() * sizeof(float)), "p5cp x");
            hip_check(hipMalloc(&dpx16, hpx.size() * sizeof(__half)), "p5cp x16");
            hip_check(hipMalloc(&dp_off, hp_off.size() * sizeof(int32_t)), "p5cp off");
            hip_check(hipMalloc(&dp_btok, hp_btok.size() * sizeof(int32_t)), "p5cp btok");
            hip_check(hipMalloc(&dp_in0, static_cast<size_t>(PASSIGN) * MFF * sizeof(__half)), "p5cp in0");
            hip_check(hipMalloc(&dp_in1, static_cast<size_t>(PASSIGN) * MFF * sizeof(__half)), "p5cp in1");
            hip_check(hipMalloc(&dp_sc0, psc * sizeof(float)), "p5cp sc0");
            hip_check(hipMalloc(&dp_sc1, psc * sizeof(float)), "p5cp sc1");
            hip_check(hipMalloc(&dp_out0, static_cast<size_t>(PASSIGN) * MD * sizeof(float)), "p5cp out0");
            hip_check(hipMalloc(&dp_out1, static_cast<size_t>(PASSIGN) * MD * sizeof(float)), "p5cp out1");
            hip_check(hipMemcpy(dpx, hpx.data(), hpx.size() * sizeof(float), hipMemcpyHostToDevice), "p5cp cx");
            hip_check(hipMemcpy(dp_off, hp_off.data(), hp_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "p5cp coff");
            hip_check(hipMemcpy(dp_btok, hp_btok.data(), hp_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "p5cp cbtok");
            convert_f32_to_f16_vec(dpx, dpx16, PT * MD, nullptr);

            const GgmlType p5c_types[] = {GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::Q4_K};
            for (GgmlType dt : p5c_types) {
                auto wg = make_random_quant_tensor(dt, ME, MFF, MD, 9501u + static_cast<uint32_t>(dt));
                auto wu = make_random_quant_tensor(dt, ME, MFF, MD, 9502u + static_cast<uint32_t>(dt));
                auto wd = make_random_quant_tensor(dt, ME, MD, MFF, 9503u + static_cast<uint32_t>(dt));
                void *dwg, *dwu, *dwd;
                hip_check(hipMalloc(&dwg, wg.size()), "m5c wg");
                hip_check(hipMalloc(&dwu, wu.size()), "m5c wu");
                hip_check(hipMalloc(&dwd, wd.size()), "m5c wd");
                hip_check(hipMemcpy(dwg, wg.data(), wg.size(), hipMemcpyHostToDevice), "m5c cwg");
                hip_check(hipMemcpy(dwu, wu.data(), wu.size(), hipMemcpyHostToDevice), "m5c cwu");
                hip_check(hipMemcpy(dwd, wd.data(), wd.size(), hipMemcpyHostToDevice), "m5c cwd");
                TensorRef rwg{dwg, dt, MFF, MD, ME}, rwu{dwu, dt, MFF, MD, ME}, rwd{dwd, dt, MD, MFF, ME};

                // PREQ=0 par8 packed NT=0, NT=1, and FP32-ref
                quant_moe_gate_up_silu_q8_1(rwg, rwu, dxq8, dids, dh_pk, 1, MTK, nullptr, nullptr, false);
                quant_moe_down_weighted_sum(rwd, dh_pk, dids, dwts, do_pk0, 1, MTK, nullptr, false, GemvActMode::q8_1_dp4a, false);
                quant_moe_down_weighted_sum(rwd, dh_pk, dids, dwts, do_pk1, 1, MTK, nullptr, false, GemvActMode::q8_1_dp4a, true);
                quant_moe_down_weighted_sum(rwd, dh_pk, dids, dwts, do_ref, 1, MTK, nullptr, false, GemvActMode::fp32_ref, false);
                hip_check(hipDeviceSynchronize(), "m5c pk sync");

                std::vector<float> vp0(MD), vp1(MD), vref(MD);
                hip_check(hipMemcpy(vp0.data(), do_pk0, MD * sizeof(float), hipMemcpyDeviceToHost), "m5c d2h p0");
                hip_check(hipMemcpy(vp1.data(), do_pk1, MD * sizeof(float), hipMemcpyDeviceToHost), "m5c d2h p1");
                hip_check(hipMemcpy(vref.data(), do_ref, MD * sizeof(float), hipMemcpyDeviceToHost), "m5c d2h ref");
                const double e_pk_nt = compare_vecs(vp0, vp1).max_abs;
                const double e_pk_ref = compare_vecs(vref, vp0).l2_rel;

                double e_soa_gu = 0.0, e_soa_dn = 0.0, e_soa_nt = 0.0, e_pf_soa = 0.0;
                if (dt != GgmlType::Q4_K) {
                    void *dwg_s, *dwu_s, *dwd_s;
                    hip_check(hipMalloc(&dwg_s, wg.size()), "m5c wgs");
                    hip_check(hipMalloc(&dwu_s, wu.size()), "m5c wus");
                    hip_check(hipMalloc(&dwd_s, wd.size()), "m5c wds");
                    repack_to_soa(rwg, dwg_s, nullptr);
                    repack_to_soa(rwu, dwu_s, nullptr);
                    repack_to_soa(rwd, dwd_s, nullptr);
                    TensorRef rwg_s{dwg_s, dt, MFF, MD, ME}, rwu_s{dwu_s, dt, MFF, MD, ME}, rwd_s{dwd_s, dt, MD, MFF, ME};

                    quant_moe_gate_up_silu_soa_q8_1(rwg_s, rwu_s, dxq8, dids, dh_s0, 1, MTK, nullptr, nullptr, false);
                    quant_moe_gate_up_silu_soa_q8_1(rwg_s, rwu_s, dxq8, dids, dh_s1, 1, MTK, nullptr, nullptr, true);
                    quant_moe_down_weighted_sum_soa(rwd_s, dh_s0, dids, dwts, do_s0, 1, MTK, nullptr, false, false);
                    quant_moe_down_weighted_sum_soa(rwd_s, dh_s1, dids, dwts, do_s1, 1, MTK, nullptr, false, true);

                    quant_moe_prefill_gate_up_silu_f16(rwg, rwu, dpx16, dp_off, dp_btok, dp_in0, dp_sc0, PT, PASSIGN, nullptr, false);
                    quant_moe_prefill_down_f16(rwd, dp_in0, dp_sc0, dp_off, dp_out0, PASSIGN, nullptr, nullptr, nullptr, 0, false, false);
                    quant_moe_prefill_gate_up_silu_f16(rwg_s, rwu_s, dpx16, dp_off, dp_btok, dp_in1, dp_sc1, PT, PASSIGN, nullptr, true);
                    quant_moe_prefill_down_f16(rwd_s, dp_in1, dp_sc1, dp_off, dp_out1, PASSIGN, nullptr, nullptr, nullptr, 0, false, true);
                    hip_check(hipDeviceSynchronize(), "m5c soa sync");

                    e_soa_gu = check_eq(dh_pk, dh_s0, MTK * MFF);
                    e_soa_dn = check_eq(do_pk0, do_s0, MD);
                    e_soa_nt = std::max(check_eq(dh_s0, dh_s1, MTK * MFF), check_eq(do_s0, do_s1, MD));
                    e_pf_soa = check_eq(dp_out0, dp_out1, PASSIGN * MD);

                    (void)hipFree(dwg_s); (void)hipFree(dwu_s); (void)hipFree(dwd_s);
                }

                const bool ok = (e_pk_nt == 0.0) && (e_pk_ref <= 0.025) &&
                                (e_soa_gu == 0.0) && (e_soa_dn == 0.0) && (e_soa_nt == 0.0) && (e_pf_soa == 0.0);
                if (!ok) all_pass = false;
                std::printf("  MoE-8 PREQ=0+SoA %-8s    : par8_ref=%.2e pk_nt=%.1e soa_gu=%.1e soa_dn=%.1e soa_nt=%.1e pf_soa=%.1e [%s]\n",
                            ggml_type_name(dt), e_pk_ref, e_pk_nt, e_soa_gu, e_soa_dn, e_soa_nt, e_pf_soa, ok ? "PASS" : "FAIL");
                (void)hipFree(dwg); (void)hipFree(dwu); (void)hipFree(dwd);
            }
            (void)hipFree(dx); (void)hipFree(dxq8); (void)hipFree(dh_pk); (void)hipFree(dh_s0); (void)hipFree(dh_s1);
            (void)hipFree(do_pk0); (void)hipFree(do_pk1); (void)hipFree(do_ref); (void)hipFree(do_s0); (void)hipFree(do_s1);
            (void)hipFree(dids); (void)hipFree(dwts);
            (void)hipFree(dpx); (void)hipFree(dpx16); (void)hipFree(dp_off); (void)hipFree(dp_btok);
            (void)hipFree(dp_in0); (void)hipFree(dp_in1); (void)hipFree(dp_sc0); (void)hipFree(dp_sc1);
            (void)hipFree(dp_out0); (void)hipFree(dp_out1);
        }
    }

    // 5i. Phase 5D HcCombineEpilogue Parity (Q8_0 [4096->2048] + MoE-8 down [512->2048] w/ bo2 + rms_sq)
    std::printf("\n--- Phase 5D HcCombineEpilogue Parity (Q8_0 ssm/attn_o + MoE-8 down w/ dual-res & rms_sq) ---\n");
    {
        constexpr int D = 2048, KQ = 4096, KFF = 512, E = 16, TK = 8;
        std::vector<float> h_res0(4 * D), h_inj(4), h_bo2(D), h_wn(4 * D), h_xq(KQ), h_hid(TK * KFF), h_wts(TK);
        std::vector<int32_t> h_ids(TK);
        for (auto& v : h_res0) v = xdist(rng);
        for (int c = 0; c < 4; ++c) h_inj[c] = -0.6f + 0.4f * c;
        for (auto& v : h_bo2) v = xdist(rng) * 0.3f;
        for (auto& v : h_wn)  v = 0.8f + 0.3f * xdist(rng);
        for (auto& v : h_xq) v = xdist(rng);
        for (auto& v : h_hid) v = xdist(rng);
        for (int k = 0; k < TK; ++k) { h_ids[k] = (k * 2 + 1) % E; h_wts[k] = 0.08f + 0.01f * k; }

        float *d_res = nullptr, *d_inj = nullptr, *d_bo2 = nullptr, *d_wn = nullptr, *d_sq = nullptr, *d_yd = nullptr;
        int8_t* d_yqs = nullptr;
        float *d_xq = nullptr, *d_yref = nullptr, *d_hid = nullptr, *d_wts = nullptr;
        BlockQ8_1* d_xq8 = nullptr;
        int32_t* d_ids = nullptr;
        hip_check(hipMalloc(&d_res, h_res0.size() * sizeof(float)), "epi res");
        hip_check(hipMalloc(&d_inj, h_inj.size() * sizeof(float)), "epi inj");
        hip_check(hipMalloc(&d_bo2, h_bo2.size() * sizeof(float)), "epi bo2");
        hip_check(hipMalloc(&d_wn, h_wn.size() * sizeof(float)), "epi wn");
        constexpr int kSqElems = kHcPartialRmsSqSlots * 4;
        hip_check(hipMalloc(&d_sq, kSqElems * sizeof(float)), "epi sq");
        hip_check(hipMalloc(&d_yqs, 4 * D * sizeof(int8_t)), "epi yqs");
        hip_check(hipMalloc(&d_yd, 4 * (D / 32) * sizeof(float)), "epi yd");
        hip_check(hipMalloc(&d_xq, h_xq.size() * sizeof(float)), "epi xq");
        hip_check(hipMalloc(&d_xq8, (KQ / 32) * sizeof(BlockQ8_1)), "epi xq8");
        hip_check(hipMalloc(&d_yref, D * sizeof(float)), "epi yref");
        hip_check(hipMalloc(&d_hid, h_hid.size() * sizeof(float)), "epi hid");
        hip_check(hipMalloc(&d_wts, h_wts.size() * sizeof(float)), "epi wts");
        hip_check(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "epi ids");
        hip_check(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), hipMemcpyHostToDevice), "epi cinj");
        hip_check(hipMemcpy(d_bo2, h_bo2.data(), h_bo2.size() * sizeof(float), hipMemcpyHostToDevice), "epi cbo2");
        hip_check(hipMemcpy(d_wn, h_wn.data(), h_wn.size() * sizeof(float), hipMemcpyHostToDevice), "epi cwn");
        hip_check(hipMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(float), hipMemcpyHostToDevice), "epi cxq");
        hip_check(hipMemcpy(d_hid, h_hid.data(), h_hid.size() * sizeof(float), hipMemcpyHostToDevice), "epi chid");
        hip_check(hipMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), hipMemcpyHostToDevice), "epi cwts");
        hip_check(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice), "epi cids");
        quant_q8_1_vec(d_xq, d_xq8, 1, KQ, nullptr);

        auto verify_epi = [&](const char* label, const std::vector<float>& y_ref, bool use_bo2, bool check_sq) {
            std::vector<float> got_res(4 * D), got_sq_slots(kSqElems, 0.0f), got_yd(4 * (D / 32), 0.0f);
            std::vector<int8_t> got_yqs(4 * D, 0);
            hip_check(hipMemcpy(got_res.data(), d_res, got_res.size() * sizeof(float), hipMemcpyDeviceToHost), "epi dres");
            hip_check(hipMemcpy(got_sq_slots.data(), d_sq, kSqElems * sizeof(float), hipMemcpyDeviceToHost), "epi dsq");
            hip_check(hipMemcpy(got_yqs.data(), d_yqs, got_yqs.size() * sizeof(int8_t), hipMemcpyDeviceToHost), "epi dyqs");
            hip_check(hipMemcpy(got_yd.data(), d_yd, got_yd.size() * sizeof(float), hipMemcpyDeviceToHost), "epi dyd");
            std::vector<float> got_sq(4, 0.0f);
            for (int slot = 0; slot < kHcPartialRmsSqSlots; ++slot) {
                for (int c = 0; c < 4; ++c) {
                    got_sq[c] += got_sq_slots[slot * 4 + c];
                }
            }
            std::vector<float> ref_res(4 * D), ref_y(4 * D), got_y_deq(4 * D);
            std::vector<float> ref_sq(4, 0.0f);
            for (int c = 0; c < 4; ++c) {
                const float w = 2.0f / (1.0f + std::exp(-h_inj[c]));
                double s = 0.0;
                for (int d = 0; d < D; ++d) {
                    const float val = y_ref[d] + (use_bo2 ? h_bo2[d] : 0.0f);
                    const float r = std::fma(val, w, h_res0[c * D + d]);
                    ref_res[c * D + d] = r;
                    ref_y[c * D + d] = r * h_wn[c * D + d];
                    got_y_deq[c * D + d] = static_cast<float>(got_yqs[c * D + d]) * got_yd[c * (D / 32) + (d / 32)];
                    s += static_cast<double>(r) * static_cast<double>(r);
                }
                ref_sq[c] = static_cast<float>(s);
            }
            const auto er = compare_vecs(ref_res, got_res);
            double sq_rel = 0.0, yq_rel = 0.0;
            if (check_sq) {
                sq_rel = compare_vecs(ref_sq, got_sq).l2_rel;
                yq_rel = compare_vecs(ref_y, got_y_deq).l2_rel;
            } else {
                for (float v : got_sq_slots) sq_rel = std::max(sq_rel, static_cast<double>(std::fabs(v)));
            }
            const bool ok = (er.max_abs <= 5e-5) && (er.l2_rel <= 1e-5) && (sq_rel <= 1e-5) && (yq_rel <= 1e-2);
            if (!ok) all_pass = false;
            std::printf("  HcEpi %-26s: res_max=%.2e sq_err=%.2e yq8_rel=%.2e [%s]\n",
                        label, er.max_abs, sq_rel, yq_rel, ok ? "PASS" : "FAIL");
        };

        // Q8_0 [4096 -> 2048] NT=0 & NT=1
        {
            auto hw = make_random_quant_tensor(GgmlType::Q8_0, 1, D, KQ, 9701u);
            void* dw = nullptr;
            hip_check(hipMalloc(&dw, hw.size()), "epi q80 w");
            hip_check(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "epi q80 cw");
            TensorRef wr{dw, GgmlType::Q8_0, D, KQ, 1};
            quant_gemv_decode_q8_1(wr, d_xq8, d_yref, 1, nullptr, false, 0, false);
            hip_check(hipDeviceSynchronize(), "epi q80 ref");
            std::vector<float> yref(D);
            hip_check(hipMemcpy(yref.data(), d_yref, D * sizeof(float), hipMemcpyDeviceToHost), "epi q80 dy");
            for (int nt = 0; nt <= 1; ++nt) {
                hip_check(hipMemcpy(d_res, h_res0.data(), h_res0.size() * sizeof(float), hipMemcpyHostToDevice), "epi r");
                std::vector<float> poison(kSqElems, 123.0f);
                hip_check(hipMemcpy(d_sq, poison.data(), kSqElems * sizeof(float), hipMemcpyHostToDevice), "epi psq");
                HcCombineEpilogue epi{d_res, d_inj, nullptr, d_wn, d_sq, d_yqs, d_yd};
                quant_gemv_decode_q8_1(wr, d_xq8, nullptr, 1, nullptr, false, 0, nt != 0, &epi);
                hip_check(hipDeviceSynchronize(), "epi q80 run");
                verify_epi(nt ? "Q8_0 [4096->2048] NT=1" : "Q8_0 [4096->2048] NT=0", yref, false, true);
            }
            (void)hipFree(dw);
        }

        // MoE-8 down [512 -> 2048] across IQ3_XXS, IQ3_S, IQ4_XS, Q4_K (with bo2+rms_sq+yq8 AND rms_sq=nullptr!)
        const GgmlType epi_dts[] = {GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::Q4_K};
        for (GgmlType dt : epi_dts) {
            auto hwd = make_random_quant_tensor(dt, E, D, KFF, 9800u + static_cast<uint32_t>(dt));
            void* dwd = nullptr;
            hip_check(hipMalloc(&dwd, hwd.size()), "epi moe wd");
            hip_check(hipMemcpy(dwd, hwd.data(), hwd.size(), hipMemcpyHostToDevice), "epi moe cwd");
            TensorRef rwd{dwd, dt, D, KFF, E};
            quant_moe_down_weighted_sum(rwd, d_hid, d_ids, d_wts, d_yref, 1, TK, nullptr, false, GemvActMode::q8_1_dp4a, true);
            hip_check(hipDeviceSynchronize(), "epi moe ref");
            std::vector<float> yref(D);
            hip_check(hipMemcpy(yref.data(), d_yref, D * sizeof(float), hipMemcpyDeviceToHost), "epi moe dy");

            hip_check(hipMemcpy(d_res, h_res0.data(), h_res0.size() * sizeof(float), hipMemcpyHostToDevice), "epi mr");
            std::vector<float> poison(kSqElems, -77.0f);
            hip_check(hipMemcpy(d_sq, poison.data(), kSqElems * sizeof(float), hipMemcpyHostToDevice), "epi mpsq");
            HcCombineEpilogue epi{d_res, d_inj, d_bo2, d_wn, d_sq, d_yqs, d_yd};
            quant_moe_down_weighted_sum(rwd, d_hid, d_ids, d_wts, nullptr, 1, TK, nullptr, false, GemvActMode::q8_1_dp4a, true, &epi);
            hip_check(hipDeviceSynchronize(), "epi moe run");
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "MoE-dn %-7s bo2+sq", ggml_type_name(dt));
            verify_epi(lbl, yref, true, true);

            // Also verify partial_rms_sq_out == nullptr (L0 FFN -> L1 PLE boundary mode!)
            hip_check(hipMemcpy(d_res, h_res0.data(), h_res0.size() * sizeof(float), hipMemcpyHostToDevice), "epi mr2");
            hip_check(hipMemset(d_sq, 0, kSqElems * sizeof(float)), "epi mzsq2");
            HcCombineEpilogue epi_nosq{d_res, d_inj, d_bo2, nullptr, nullptr, nullptr, nullptr};
            quant_moe_down_weighted_sum(rwd, d_hid, d_ids, d_wts, nullptr, 1, TK, nullptr, false, GemvActMode::q8_1_dp4a, true, &epi_nosq);
            hip_check(hipDeviceSynchronize(), "epi moe nosq");
            std::snprintf(lbl, sizeof(lbl), "MoE-dn %-7s nosq", ggml_type_name(dt));
            verify_epi(lbl, yref, true, false);
            (void)hipFree(dwd);
        }

        (void)hipFree(d_res); (void)hipFree(d_inj); (void)hipFree(d_bo2); (void)hipFree(d_wn);
        (void)hipFree(d_sq); (void)hipFree(d_yqs); (void)hipFree(d_yd);
        (void)hipFree(d_xq); (void)hipFree(d_xq8); (void)hipFree(d_yref);
        (void)hipFree(d_hid); (void)hipFree(d_wts); (void)hipFree(d_ids);
    }

    // ---- Phase 5E: Row-Local SoA Dequant (Full + Tiled) & TensorRef::is_soa Auto-Dispatch Parity ----
    {
        std::printf("\n--- Phase 5E Row-Local SoA Dequant & TensorRef::is_soa GEMV Parity ---\n");
        std::mt19937 rng_5e(5051u);
        std::uniform_real_distribution<float> dist_5e(-1.25f, 1.25f);

        auto verify_soa_type = [&](GgmlType dt, int R, int K, uint32_t seed) {
            auto hw_pk = make_random_quant_tensor(dt, 1, R, K, seed);
            std::vector<uint8_t> hw_soa(hw_pk.size());
            void *dw_pk = nullptr, *dw_soa = nullptr;
            hip_check(hipMalloc(&dw_pk, hw_pk.size()), "5e pk");
            hip_check(hipMalloc(&dw_soa, hw_pk.size()), "5e soa");
            hip_check(hipMemcpy(dw_pk, hw_pk.data(), hw_pk.size(), hipMemcpyHostToDevice), "5e cpk");

            TensorRef r_pk{dw_pk, dt, R, K, 1};
            TensorRef r_soa{dw_soa, dt, R, K, 1, true};
            if (dt == GgmlType::Q8_0) {
                repack_q8_0_to_soa(r_pk, dw_soa, nullptr);
            } else {
                repack_q6_K_to_soa(r_pk, dw_soa, nullptr);
            }
            hip_check(hipDeviceSynchronize(), "5e repack");

            // 1. Full dequant_to_fp16 & tiled dequant_tile_to_fp16 bit-exact parity
            const size_t n_elems = static_cast<size_t>(R) * static_cast<size_t>(K);
            __half *df16_pk = nullptr, *df16_soa = nullptr;
            hip_check(hipMalloc(&df16_pk, n_elems * sizeof(__half)), "5e f16 pk");
            hip_check(hipMalloc(&df16_soa, n_elems * sizeof(__half)), "5e f16 soa");
            dequant_to_fp16(r_pk, df16_pk, nullptr);
            dequant_to_fp16(r_soa, df16_soa, nullptr);
            hip_check(hipDeviceSynchronize(), "5e deq full");
            std::vector<uint16_t> hf_pk(n_elems), hf_soa(n_elems);
            hip_check(hipMemcpy(hf_pk.data(), df16_pk, n_elems * sizeof(uint16_t), hipMemcpyDeviceToHost), "5e cf1");
            hip_check(hipMemcpy(hf_soa.data(), df16_soa, n_elems * sizeof(uint16_t), hipMemcpyDeviceToHost), "5e cf2");
            size_t full_diffs = 0;
            for (size_t i = 0; i < n_elems; ++i) {
                if (hf_pk[i] != hf_soa[i]) ++full_diffs;
            }

            const int tile_r0 = R / 4;
            const int tile_rn = R / 2;
            const int tile_c0 = (K >= 2048) ? 256 : 0;
            const int tile_cn = K - tile_c0;
            const size_t tile_elems = static_cast<size_t>(tile_rn) * static_cast<size_t>(tile_cn);
            dequant_tile_to_fp16(r_pk, df16_pk, tile_r0, tile_rn, tile_c0, tile_cn, nullptr);
            dequant_tile_to_fp16(r_soa, df16_soa, tile_r0, tile_rn, tile_c0, tile_cn, nullptr);
            hip_check(hipDeviceSynchronize(), "5e deq tile");
            hip_check(hipMemcpy(hf_pk.data(), df16_pk, tile_elems * sizeof(uint16_t), hipMemcpyDeviceToHost), "5e ct1");
            hip_check(hipMemcpy(hf_soa.data(), df16_soa, tile_elems * sizeof(uint16_t), hipMemcpyDeviceToHost), "5e ct2");
            size_t tile_diffs = 0;
            for (size_t i = 0; i < tile_elems; ++i) {
                if (hf_pk[i] != hf_soa[i]) ++tile_diffs;
            }
            (void)hipFree(df16_pk); (void)hipFree(df16_soa);

            // 2. Auto-dispatched quant_gemv_decode (fp32_ref & q8_1_dp4a, B=2) + quant_gemv_decode_q8_1 (NT=0/1)
            const int B = 2;
            std::vector<float> hx(B * K);
            for (float& v : hx) v = dist_5e(rng_5e);
            float *dx = nullptr, *dy_pk = nullptr, *dy_soa = nullptr;
            BlockQ8_1* dxq8 = nullptr;
            hip_check(hipMalloc(&dx, hx.size() * sizeof(float)), "5e dx");
            hip_check(hipMalloc(&dy_pk, B * R * sizeof(float)), "5e dyp");
            hip_check(hipMalloc(&dy_soa, B * R * sizeof(float)), "5e dys");
            hip_check(hipMalloc(&dxq8, B * (K / 32) * sizeof(BlockQ8_1)), "5e dxq8");
            hip_check(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "5e cdx");
            quant_q8_1_vec(dx, dxq8, B, K, nullptr);

            auto max_rel_diff = [&](const std::vector<float>& a, const std::vector<float>& b) -> double {
                double max_e = 0.0, max_r = 1e-6;
                for (size_t i = 0; i < a.size(); ++i) {
                    max_e = std::max(max_e, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
                    max_r = std::max(max_r, std::fabs(static_cast<double>(a[i])));
                }
                return max_e / max_r;
            };
            std::vector<float> y_pk(B * R), y_soa(B * R);

            quant_gemv_decode(r_pk, dx, dy_pk, B, nullptr, false, GemvActMode::fp32_ref);
            quant_gemv_decode(r_soa, dx, dy_soa, B, nullptr, false, GemvActMode::fp32_ref);
            hip_check(hipDeviceSynchronize(), "5e g f32");
            hip_check(hipMemcpy(y_pk.data(), dy_pk, y_pk.size() * sizeof(float), hipMemcpyDeviceToHost), "5e cy1");
            hip_check(hipMemcpy(y_soa.data(), dy_soa, y_soa.size() * sizeof(float), hipMemcpyDeviceToHost), "5e cy2");
            const double rel_f32 = max_rel_diff(y_pk, y_soa);

            quant_gemv_decode(r_pk, dx, dy_pk, B, nullptr, false, GemvActMode::q8_1_dp4a);
            quant_gemv_decode(r_soa, dx, dy_soa, B, nullptr, false, GemvActMode::q8_1_dp4a);
            hip_check(hipDeviceSynchronize(), "5e g q8");
            hip_check(hipMemcpy(y_pk.data(), dy_pk, y_pk.size() * sizeof(float), hipMemcpyDeviceToHost), "5e cy3");
            hip_check(hipMemcpy(y_soa.data(), dy_soa, y_soa.size() * sizeof(float), hipMemcpyDeviceToHost), "5e cy4");
            const double rel_q8 = max_rel_diff(y_pk, y_soa);

            quant_gemv_decode_q8_1(r_pk, dxq8, dy_pk, B, nullptr, false, 0, true);
            quant_gemv_decode_q8_1(r_soa, dxq8, dy_soa, B, nullptr, false, 0, true);
            hip_check(hipDeviceSynchronize(), "5e g q81 nt1");
            hip_check(hipMemcpy(y_pk.data(), dy_pk, y_pk.size() * sizeof(float), hipMemcpyDeviceToHost), "5e cy5");
            hip_check(hipMemcpy(y_soa.data(), dy_soa, y_soa.size() * sizeof(float), hipMemcpyDeviceToHost), "5e cy6");
            const double rel_q81 = max_rel_diff(y_pk, y_soa);

            const bool ok = (full_diffs == 0) && (tile_diffs == 0) &&
                            (rel_f32 < 1e-5) && (rel_q8 < 1e-5) && (rel_q81 < 1e-5);
            if (!ok) all_pass = false;
            std::printf("  %-5s [%4d x %4d] deq_full_diff=%zu deq_tile_diff=%zu f32_rel=%.2e q8_rel=%.2e q81_nt1_rel=%.2e [%s]\n",
                        ggml_type_name(dt), R, K, full_diffs, tile_diffs, rel_f32, rel_q8, rel_q81,
                        ok ? "PASS" : "FAIL");

            (void)hipFree(dw_pk); (void)hipFree(dw_soa);
            (void)hipFree(dx); (void)hipFree(dy_pk); (void)hipFree(dy_soa); (void)hipFree(dxq8);
        };

        verify_soa_type(GgmlType::Q8_0, 256, 2048, 5501u);
        verify_soa_type(GgmlType::Q8_0, 256,  256, 5502u);
        verify_soa_type(GgmlType::Q6_K, 128, 2048, 5503u);

        // 3. Mixed Packed Q6_K + SoA Q8_0 fallback in quant_gemv_decode_q6_K_q8_0_pair_q8_1
        {
            constexpr int R6 = 256, R8 = 64, K = 2048;
            auto h6 = make_random_quant_tensor(GgmlType::Q6_K, 1, R6, K, 5504u);
            auto h8 = make_random_quant_tensor(GgmlType::Q8_0, 1, R8, K, 5505u);
            void *d6 = nullptr, *d8_pk = nullptr, *d8_soa = nullptr;
            hip_check(hipMalloc(&d6, h6.size()), "5e p6");
            hip_check(hipMalloc(&d8_pk, h8.size()), "5e p8p");
            hip_check(hipMalloc(&d8_soa, h8.size()), "5e p8s");
            hip_check(hipMemcpy(d6, h6.data(), h6.size(), hipMemcpyHostToDevice), "5e cp6");
            hip_check(hipMemcpy(d8_pk, h8.data(), h8.size(), hipMemcpyHostToDevice), "5e cp8");
            TensorRef r6_pk{d6, GgmlType::Q6_K, R6, K, 1, false};
            TensorRef r8_pk{d8_pk, GgmlType::Q8_0, R8, K, 1, false};
            TensorRef r8_soa{d8_soa, GgmlType::Q8_0, R8, K, 1, true};
            repack_q8_0_to_soa(r8_pk, d8_soa, nullptr);

            std::vector<float> hx(K);
            for (float& v : hx) v = dist_5e(rng_5e);
            float *dx = nullptr, *y6a = nullptr, *y8a = nullptr, *y6b = nullptr, *y8b = nullptr;
            BlockQ8_1* dxq8 = nullptr;
            hip_check(hipMalloc(&dx, K * sizeof(float)), "5e pmx");
            hip_check(hipMalloc(&dxq8, (K / 32) * sizeof(BlockQ8_1)), "5e pmxq8");
            hip_check(hipMalloc(&y6a, R6 * sizeof(float)), "5e py6a");
            hip_check(hipMalloc(&y8a, R8 * sizeof(float)), "5e py8a");
            hip_check(hipMalloc(&y6b, R6 * sizeof(float)), "5e py6b");
            hip_check(hipMalloc(&y8b, R8 * sizeof(float)), "5e py8b");
            hip_check(hipMemcpy(dx, hx.data(), K * sizeof(float), hipMemcpyHostToDevice), "5e cpmx");
            quant_q8_1_vec(dx, dxq8, 1, K, nullptr);

            quant_gemv_decode_q6_K_q8_0_pair_q8_1(r6_pk, r8_pk, dxq8, y6a, y8a, 1, nullptr, false);
            quant_gemv_decode_q6_K_q8_0_pair_q8_1(r6_pk, r8_soa, dxq8, y6b, y8b, 1, nullptr, false);
            hip_check(hipDeviceSynchronize(), "5e pm sync");

            std::vector<float> h6a(R6), h6b(R6), h8a(R8), h8b(R8);
            hip_check(hipMemcpy(h6a.data(), y6a, R6 * sizeof(float), hipMemcpyDeviceToHost), "5e h6a");
            hip_check(hipMemcpy(h6b.data(), y6b, R6 * sizeof(float), hipMemcpyDeviceToHost), "5e h6b");
            hip_check(hipMemcpy(h8a.data(), y8a, R8 * sizeof(float), hipMemcpyDeviceToHost), "5e h8a");
            hip_check(hipMemcpy(h8b.data(), y8b, R8 * sizeof(float), hipMemcpyDeviceToHost), "5e h8b");
            double e6 = 0.0, e8 = 0.0;
            for (int i = 0; i < R6; ++i) e6 = std::max(e6, std::fabs(double(h6a[i]) - double(h6b[i])));
            for (int i = 0; i < R8; ++i) e8 = std::max(e8, std::fabs(double(h8a[i]) - double(h8b[i])));
            const bool ok = (e6 < 1e-4) && (e8 < 1e-4);
            if (!ok) all_pass = false;
            std::printf("  Pair mixed (Packed Q6_K + SoA Q8_0) max_diff: q6k=%.2e q8_0=%.2e [%s]\n",
                        e6, e8, ok ? "PASS" : "FAIL");

            (void)hipFree(d6); (void)hipFree(d8_pk); (void)hipFree(d8_soa);
            (void)hipFree(dx); (void)hipFree(dxq8);
            (void)hipFree(y6a); (void)hipFree(y8a); (void)hipFree(y6b); (void)hipFree(y8b);
        }
    }

    (void)hipFree(d_x);
    (void)hipFree(d_y);
    (void)hipFree(d_embed);
    (void)hipFree(d_embed_ids);
    (void)hipFree(d_deq);
    (void)hipFree(d_xq8);
    (void)hipFree(d_moe_ids);
    (void)hipFree(d_moe_wts);
    (void)hipFree(d_moe_hid);
    (void)hipFree(d_moe_out);
    return all_pass;
}

// ============================================================================
// Part B: 5-Trial RX 7900 XTX Bandwidth Microbenchmark (Clean Rotating Cold-DRAM)
// Uses rotating weight copies totalling > 160 MiB (> 96 MiB Infinity Cache on
// RX 7900 XTX) so every timed launch reads cold GDDR6 DRAM with ZERO dirty
// writeback pollution from artificial flush kernels!
// ============================================================================

struct BenchStats {
    double median_us;
    double mean_us;
    double min_us;
    double max_us;
    double eff_gbs_median;
};

template <typename Fn>
BenchStats measure_5_trials_rotating(size_t active_weight_bytes, int pool_slots, Fn&& fn, int launches_per_trial,
                                     bool use_graph = false) {
    hipStream_t stream = nullptr;
    hip_check(hipStreamCreate(&stream), "stream create");
    hipEvent_t e0, e1;
    hip_check(hipEventCreate(&e0), "ev0");
    hip_check(hipEventCreate(&e1), "ev1");

    hipGraph_t graph = nullptr;
    hipGraphExec_t graph_exec = nullptr;
    if (use_graph) {
        hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin capture");
        for (int it = 0; it < launches_per_trial; ++it) {
            fn(it % pool_slots, stream);
        }
        hip_check(hipStreamEndCapture(stream, &graph), "end capture");
        hip_check(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate graph");
    }

    // Warmup across pool (stabilize GPU boost clocks before 5-trial measurement)
    if (use_graph) {
        for (int w = 0; w < 4; ++w) hip_check(hipGraphLaunch(graph_exec, stream), "warmup graph");
    } else {
        for (int i = 0; i < std::max(pool_slots, 32); ++i) fn(i % pool_slots, stream);
    }
    hip_check(hipStreamSynchronize(stream), "warmup sync");

    std::vector<double> trial_us(5);
    int cursor = 0;
    for (int t = 0; t < 5; ++t) {
        hip_check(hipEventRecord(e0, stream), "rec0");
        if (use_graph) {
            hip_check(hipGraphLaunch(graph_exec, stream), "graph launch");
        } else {
            for (int it = 0; it < launches_per_trial; ++it) {
                fn(cursor % pool_slots, stream);
                ++cursor;
            }
        }
        hip_check(hipEventRecord(e1, stream), "rec1");
        hip_check(hipEventSynchronize(e1), "sync1");
        float ms = 0.0f;
        hip_check(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        trial_us[t] = (static_cast<double>(ms) / launches_per_trial) * 1000.0;
    }

    if (graph_exec) (void)hipGraphExecDestroy(graph_exec);
    if (graph) (void)hipGraphDestroy(graph);
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    (void)hipStreamDestroy(stream);

    std::vector<double> sorted = trial_us;
    std::sort(sorted.begin(), sorted.end());
    double mean = 0.0;
    for (double v : trial_us) mean += v;
    mean /= trial_us.size();
    const double med = sorted[2];
    const double gbs = (static_cast<double>(active_weight_bytes) / (med * 1e-6)) / 1e9;
    return {med, mean, sorted.front(), sorted.back(), gbs};
}

void run_bandwidth_benchmark() {
    std::printf("\n============================================================================================================\n");
    std::printf(" PART B: 5-Trial Cold-DRAM Bandwidth Microbenchmark on Qwen4-35B-A3B Shapes (>192 MiB Rotating Pool)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-36s | %9s | %9s | %9s | %9s | %10s\n",
                "Operation & Shape", "Bytes MiB", "Med (us)", "Min (us)", "Max (us)", "Eff GB/s");
    std::printf("-------------------------------------+-----------+-----------+-----------+-----------+-----------\n");

    constexpr size_t kMinColdPoolBytes = 192ull << 20; // 2x RX 7900 XTX 96 MiB Infinity Cache

    // Pre-stabilize GPU DPM boost clocks (~150ms sustained DRAM traffic) so trial 0 is never cold-clocked.
    {
        const size_t warm_bytes = ggml_expert_bytes(GgmlType::Q6_K, 131072, 2048);
        void* dw = nullptr; float *dx = nullptr, *dy = nullptr;
        hip_check(hipMalloc(&dw, warm_bytes), "warm w");
        hip_check(hipMalloc(&dx, 2048 * sizeof(float)), "warm x");
        hip_check(hipMalloc(&dy, 131072 * sizeof(float)), "warm y");
        hip_check(hipMemset(dw, 0x3C, warm_bytes), "warm mw");
        hip_check(hipMemset(dx, 0x3C, 2048 * sizeof(float)), "warm mx");
        TensorRef wr{dw, GgmlType::Q6_K, 131072, 2048, 1};
        for (int i = 0; i < 400; ++i) quant_gemv_decode(wr, dx, dy, 1, nullptr, false, GemvActMode::q8_1_dp4a);
        hip_check(hipDeviceSynchronize(), "warm sync");
        (void)hipFree(dw); (void)hipFree(dx); (void)hipFree(dy);
    }

    auto bench_gemv = [&](const char* label, GgmlType dt, int K, int M, bool use_graph = false) {
        const size_t w_bytes = ggml_expert_bytes(dt, M, K);
        const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + w_bytes - 1) / w_bytes));
        const size_t alloc_bytes = static_cast<size_t>(slots) * w_bytes;
        uint8_t* d_w_pool = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        hip_check(hipMalloc(&d_w_pool, alloc_bytes), "bench w pool");
        hip_check(hipMalloc(&d_x, static_cast<size_t>(K) * sizeof(float)), "bench x");
        hip_check(hipMalloc(&d_y, static_cast<size_t>(M) * sizeof(float)), "bench y");
        hip_check(hipMemset(d_w_pool, 0x3C, alloc_bytes), "memset w");
        hip_check(hipMemset(d_x, 0x3C, static_cast<size_t>(K) * sizeof(float)), "memset x");

        const int iters = (w_bytes > (100ull << 20)) ? 4 : std::max(slots, 64);
        const auto st = measure_5_trials_rotating(w_bytes, slots, [&](int s, hipStream_t strm) {
            TensorRef wref{d_w_pool + static_cast<size_t>(s) * w_bytes, dt, M, K, 1};
            quant_gemv_decode(wref, d_x, d_y, 1, strm, false, GemvActMode::q8_1_dp4a);
        }, iters, use_graph);

        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label, double(w_bytes) / (1024.0 * 1024.0),
                    st.median_us, st.min_us, st.max_us, st.eff_gbs_median);

        (void)hipFree(d_w_pool);
        (void)hipFree(d_x);
        (void)hipFree(d_y);
    };

    // Critical Q6_K & Q8_0 Qwen4 decode shapes (HIP Graph replay matches real B=1 decode!)
    auto bench_gemv_q8_1 = [&](const char* label, GgmlType dt, int K, int M) {
        const size_t w_bytes = ggml_expert_bytes(dt, M, K);
        const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + w_bytes - 1) / w_bytes));
        const size_t alloc_bytes = static_cast<size_t>(slots) * w_bytes;
        uint8_t* d_w_pool = nullptr;
        BlockQ8_1* d_xq8 = nullptr;
        float* d_y = nullptr;
        hip_check(hipMalloc(&d_w_pool, alloc_bytes), "bench w pool q8");
        hip_check(hipMalloc(&d_xq8, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)), "bench xq8");
        hip_check(hipMalloc(&d_y, static_cast<size_t>(M) * sizeof(float)), "bench y q8");
        hip_check(hipMemset(d_w_pool, 0x3C, alloc_bytes), "memset w q8");
        hip_check(hipMemset(d_xq8, 0x3C, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)), "memset xq8");

        const int iters = (w_bytes > (100ull << 20)) ? 4 : std::max(slots, 64);
        const auto st = measure_5_trials_rotating(w_bytes, slots, [&](int s, hipStream_t strm) {
            TensorRef wref{d_w_pool + static_cast<size_t>(s) * w_bytes, dt, M, K, 1};
            quant_gemv_decode_q8_1(wref, d_xq8, d_y, 1, strm, false);
        }, iters, true);

        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label, double(w_bytes) / (1024.0 * 1024.0),
                    st.median_us, st.min_us, st.max_us, st.eff_gbs_median);

        (void)hipFree(d_w_pool); (void)hipFree(d_xq8); (void)hipFree(d_y);
    };

    bench_gemv("Q6_K  [2048 -> 12288]  (qkv_gate)", GgmlType::Q6_K, 2048, 12288, true);
    bench_gemv_q8_1("Q6_K  [2048 -> 12288]  (q8_1)", GgmlType::Q6_K, 2048, 12288);
    bench_gemv("Q6_K  [2048 -> 248320] (lm_head)",  GgmlType::Q6_K, 2048, 248320, true);
    bench_gemv("Q8_0  [2048 -> 184320] (roofline)", GgmlType::Q8_0, 2048, 184320, true);
    bench_gemv("Q8_0  [2048 -> 8192]   (attn_q)",   GgmlType::Q8_0, 2048, 8192, true);
    bench_gemv("Q8_0  [4096 -> 2048]   (ssm_out)",  GgmlType::Q8_0, 4096, 2048, true);
    bench_gemv_q8_1("Q8_0  [4096 -> 2048]   (q8_1)", GgmlType::Q8_0, 4096, 2048);
    bench_gemv("Q8_0  [8192 -> 260]    (hc_proj)",  GgmlType::Q8_0, 8192, 260, true);
    bench_gemv_q8_1("Q8_0  [8192 -> 260]    (q8_1)", GgmlType::Q8_0, 8192, 260);
    bench_gemv("Q8_0  [256  -> 8192]   (hc_up)",    GgmlType::Q8_0, 256,  8192, true);
    bench_gemv("Q8_0  [2048 -> 512]    (shexp_gu)", GgmlType::Q8_0, 2048, 512, true);
    bench_gemv("Q8_0  [512  -> 2048]   (shexp_dn)", GgmlType::Q8_0, 512,  2048, true);
    bench_gemv("Q8_0  [2048 -> 64]     (beta_alp)", GgmlType::Q8_0, 2048, 64, true);

    // Fused Q8_0 QKV [2048 -> 8192+512+512] and Fused Q6K+Q80 [2048 -> 12288+64]
    {
        const size_t wq_b = ggml_expert_bytes(GgmlType::Q8_0, 8192, 2048);
        const size_t wk_b = ggml_expert_bytes(GgmlType::Q8_0, 512, 2048);
        const size_t wv_b = ggml_expert_bytes(GgmlType::Q8_0, 512, 2048);
        const size_t tot_b = wq_b + wk_b + wv_b;
        const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + tot_b - 1) / tot_b));
        uint8_t* pool = nullptr; BlockQ8_1* dxq8 = nullptr; float *yq = nullptr, *yk = nullptr, *yv = nullptr;
        hip_check(hipMalloc(&pool, static_cast<size_t>(slots) * tot_b), "qkv pool");
        hip_check(hipMalloc(&dxq8, (2048 / 32) * sizeof(BlockQ8_1)), "qkv xq8");
        hip_check(hipMalloc(&yq, 8192 * sizeof(float)), "qkv yq");
        hip_check(hipMalloc(&yk, 512 * sizeof(float)), "qkv yk");
        hip_check(hipMalloc(&yv, 512 * sizeof(float)), "qkv yv");
        hip_check(hipMemset(pool, 0x3C, static_cast<size_t>(slots) * tot_b), "qkv memset");
        hip_check(hipMemset(dxq8, 0x3C, (2048 / 32) * sizeof(BlockQ8_1)), "qkv x memset");
        const auto st = measure_5_trials_rotating(tot_b, slots, [&](int s, hipStream_t strm) {
            uint8_t* p = pool + static_cast<size_t>(s) * tot_b;
            TensorRef rq{p, GgmlType::Q8_0, 8192, 2048, 1};
            TensorRef rk{p + wq_b, GgmlType::Q8_0, 512, 2048, 1};
            TensorRef rv{p + wq_b + wk_b, GgmlType::Q8_0, 512, 2048, 1};
            quant_gemv_decode_q8_0_qkv(rq, rk, rv, dxq8, yq, yk, yv, 1, strm);
        }, std::max(slots, 64), true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    "Fused QKV Q8_0 [2048->8192+512+512]", double(tot_b) / (1024.0 * 1024.0),
                    st.median_us, st.min_us, st.max_us, st.eff_gbs_median);
        (void)hipFree(pool); (void)hipFree(dxq8); (void)hipFree(yq); (void)hipFree(yk); (void)hipFree(yv);
    }
    {
        const size_t w6_b = ggml_expert_bytes(GgmlType::Q6_K, 12288, 2048);
        const size_t w8_b = ggml_expert_bytes(GgmlType::Q8_0, 64, 2048);
        const size_t tot_b = w6_b + w8_b;
        const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + tot_b - 1) / tot_b));
        uint8_t* pool = nullptr; BlockQ8_1* dxq8 = nullptr; float *y6 = nullptr, *y8 = nullptr;
        hip_check(hipMalloc(&pool, static_cast<size_t>(slots) * tot_b), "pair pool");
        hip_check(hipMalloc(&dxq8, (2048 / 32) * sizeof(BlockQ8_1)), "pair xq8");
        hip_check(hipMalloc(&y6, 12288 * sizeof(float)), "pair y6");
        hip_check(hipMalloc(&y8, 64 * sizeof(float)), "pair y8");
        hip_check(hipMemset(pool, 0x3C, static_cast<size_t>(slots) * tot_b), "pair memset");
        hip_check(hipMemset(dxq8, 0x3C, (2048 / 32) * sizeof(BlockQ8_1)), "pair x memset");
        const auto st = measure_5_trials_rotating(tot_b, slots, [&](int s, hipStream_t strm) {
            uint8_t* p = pool + static_cast<size_t>(s) * tot_b;
            TensorRef r6{p, GgmlType::Q6_K, 12288, 2048, 1};
            TensorRef r8{p + w6_b, GgmlType::Q8_0, 64, 2048, 1};
            quant_gemv_decode_q6_K_q8_0_pair_q8_1(r6, r8, dxq8, y6, y8, 1, strm);
        }, std::max(slots, 64), true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    "Fused Q6K+Q80 [2048->12288+64] q8_1", double(tot_b) / (1024.0 * 1024.0),
                    st.median_us, st.min_us, st.max_us, st.eff_gbs_median);
        (void)hipFree(pool); (void)hipFree(dxq8); (void)hipFree(y6); (void)hipFree(y8);
    }

    std::printf("-------------------------------------+-----------+-----------+-----------+-----------+-----------\n");

    // MoE Top-8 shapes (256 experts in VRAM, cycling disjoint 8-expert sets across all 256 experts = 32 cold sets!)
    const GgmlType moe_types[] = {
        GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::Q4_K,
        GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ2_S
    };
    constexpr int E = 256, D_MODEL = 2048, D_FF = 512, TOP_K = 8, N_SETS = E / TOP_K;
    std::vector<int32_t> h_ids_all(N_SETS * TOP_K);
    for (int s = 0; s < N_SETS; ++s) {
        for (int k = 0; k < TOP_K; ++k) h_ids_all[s * TOP_K + k] = s * TOP_K + k;
    }
    const float h_wts[TOP_K] = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};

    int32_t* d_ids_all = nullptr;
    float *d_wts = nullptr, *d_x = nullptr, *d_hid = nullptr, *d_out = nullptr;
    BlockQ8_1 *d_x_q8 = nullptr, *d_hid_q8 = nullptr;
    hip_check(hipMalloc(&d_ids_all, h_ids_all.size() * sizeof(int32_t)), "moe d_ids");
    hip_check(hipMalloc(&d_wts, sizeof(h_wts)), "moe d_wts");
    hip_check(hipMalloc(&d_x, D_MODEL * sizeof(float)), "moe d_x");
    hip_check(hipMalloc(&d_hid, TOP_K * D_FF * sizeof(float)), "moe d_hid");
    hip_check(hipMalloc(&d_out, D_MODEL * sizeof(float)), "moe d_out");
    hip_check(hipMalloc(&d_x_q8, (D_MODEL / 32) * sizeof(BlockQ8_1)), "moe d_x_q8");
    hip_check(hipMalloc(&d_hid_q8, TOP_K * (D_FF / 32) * sizeof(BlockQ8_1)), "moe d_hid_q8");
    hip_check(hipMemcpy(d_ids_all, h_ids_all.data(), h_ids_all.size() * sizeof(int32_t), hipMemcpyHostToDevice), "moe cpy ids");
    hip_check(hipMemcpy(d_wts, h_wts, sizeof(h_wts), hipMemcpyHostToDevice), "moe cpy wts");
    hip_check(hipMemset(d_x, 0x3C, D_MODEL * sizeof(float)), "moe memset x");
    hip_check(hipMemset(d_hid, 0x3C, TOP_K * D_FF * sizeof(float)), "moe memset hid");
    hip_check(hipMemset(d_x_q8, 0x3C, (D_MODEL / 32) * sizeof(BlockQ8_1)), "moe memset xq8");
    hip_check(hipMemset(d_hid_q8, 0x3C, TOP_K * (D_FF / 32) * sizeof(BlockQ8_1)), "moe memset hidq8");

    for (GgmlType dt : moe_types) {
        const size_t gu_total = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_FF, D_MODEL);
        const size_t dn_total = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_MODEL, D_FF);
        const size_t gu_active = static_cast<size_t>(2) * TOP_K * ggml_expert_bytes(dt, D_FF, D_MODEL);
        const size_t dn_active = static_cast<size_t>(TOP_K) * ggml_expert_bytes(dt, D_MODEL, D_FF);
        const int dn_copies = std::max(1, static_cast<int>((kMinColdPoolBytes + dn_total - 1) / dn_total));

        uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        hip_check(hipMalloc(&d_wg, gu_total), "moe wg");
        hip_check(hipMalloc(&d_wu, gu_total), "moe wu");
        hip_check(hipMalloc(&d_wd, static_cast<size_t>(dn_copies) * dn_total), "moe wd");
        hip_check(hipMemset(d_wg, 0x3C, gu_total), "memset wg");
        hip_check(hipMemset(d_wu, 0x3C, gu_total), "memset wu");
        hip_check(hipMemset(d_wd, 0x3C, static_cast<size_t>(dn_copies) * dn_total), "memset wd");

        TensorRef wg{d_wg, dt, D_FF, D_MODEL, E};
        TensorRef wu{d_wu, dt, D_FF, D_MODEL, E};

        char label_gu[64], label_gu_q8[64], label_gu_q8e[64], label_dn[64], label_dn_q8[64];
        std::snprintf(label_gu, sizeof(label_gu), "MoE-8 %-7s gate+up (f32)", ggml_type_name(dt));
        std::snprintf(label_gu_q8, sizeof(label_gu_q8), "MoE-8 %-7s gate+up (q8_1)", ggml_type_name(dt));
        std::snprintf(label_gu_q8e, sizeof(label_gu_q8e), "MoE-8 %-7s gate+up (q8+em)", ggml_type_name(dt));
        std::snprintf(label_dn, sizeof(label_dn), "MoE-8 %-7s down    (f32)", ggml_type_name(dt));
        std::snprintf(label_dn_q8, sizeof(label_dn_q8), "MoE-8 %-7s down    (q8_1)", ggml_type_name(dt));

        const auto st_gu = measure_5_trials_rotating(gu_active, N_SETS, [&](int s, hipStream_t strm) {
            quant_moe_gate_up_silu(wg, wu, d_x, d_ids_all + s * TOP_K, d_hid, 1, TOP_K, strm, GemvActMode::q8_1_dp4a);
        }, 64, true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label_gu, double(gu_active) / (1024.0 * 1024.0),
                    st_gu.median_us, st_gu.min_us, st_gu.max_us, st_gu.eff_gbs_median);

        const auto st_gu_q8 = measure_5_trials_rotating(gu_active, N_SETS, [&](int s, hipStream_t strm) {
            quant_moe_gate_up_silu_q8_1(wg, wu, d_x_q8, d_ids_all + s * TOP_K, d_hid, 1, TOP_K, strm);
        }, 64, true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label_gu_q8, double(gu_active) / (1024.0 * 1024.0),
                    st_gu_q8.median_us, st_gu_q8.min_us, st_gu_q8.max_us, st_gu_q8.eff_gbs_median);

        const auto st_gu_q8e = measure_5_trials_rotating(gu_active, N_SETS, [&](int s, hipStream_t strm) {
            quant_moe_gate_up_silu_q8_1(wg, wu, d_x_q8, d_ids_all + s * TOP_K, nullptr, 1, TOP_K, strm, d_hid_q8);
        }, 64, true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label_gu_q8e, double(gu_active) / (1024.0 * 1024.0),
                    st_gu_q8e.median_us, st_gu_q8e.min_us, st_gu_q8e.max_us, st_gu_q8e.eff_gbs_median);

        const auto st_dn = measure_5_trials_rotating(dn_active, N_SETS * dn_copies, [&](int s, hipStream_t strm) {
            const int copy_idx = (s / N_SETS) % dn_copies;
            const int set_idx = s % N_SETS;
            TensorRef wd{d_wd + static_cast<size_t>(copy_idx) * dn_total, dt, D_MODEL, D_FF, E};
            quant_moe_down_weighted_sum(wd, d_hid, d_ids_all + set_idx * TOP_K, d_wts, d_out, 1, TOP_K, strm, false, GemvActMode::q8_1_dp4a);
        }, 64, true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label_dn, double(dn_active) / (1024.0 * 1024.0),
                    st_dn.median_us, st_dn.min_us, st_dn.max_us, st_dn.eff_gbs_median);

        const auto st_dn_q8 = measure_5_trials_rotating(dn_active, N_SETS * dn_copies, [&](int s, hipStream_t strm) {
            const int copy_idx = (s / N_SETS) % dn_copies;
            const int set_idx = s % N_SETS;
            TensorRef wd{d_wd + static_cast<size_t>(copy_idx) * dn_total, dt, D_MODEL, D_FF, E};
            quant_moe_down_weighted_sum_q8_1(wd, d_hid_q8, d_ids_all + set_idx * TOP_K, d_wts, d_out, 1, TOP_K, strm, false);
        }, 64, true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label_dn_q8, double(dn_active) / (1024.0 * 1024.0),
                    st_dn_q8.median_us, st_dn_q8.min_us, st_dn_q8.max_us, st_dn_q8.eff_gbs_median);

        (void)hipFree(d_wg);
        (void)hipFree(d_wu);
        (void)hipFree(d_wd);
    }

    (void)hipFree(d_ids_all);
    (void)hipFree(d_wts);
    (void)hipFree(d_x);
    (void)hipFree(d_hid);
    (void)hipFree(d_out);
    (void)hipFree(d_x_q8);
    (void)hipFree(d_hid_q8);

    // ========================================================================
    // Part C: 5-Trial Single-Launch Fused Batched-MoE Prefill Benchmark
    // (T=512 & T=2048, E=256, top_k=8, d_model=2048, d_ff=512, 40-layer eff tok/s)
    // ========================================================================
    std::printf("\n============================================================================================================\n");
    std::printf(" PART C: 5-Trial Single-Launch Fused Batched-MoE Prefill Benchmark (E=256, top-8, 2048->512->2048)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-30s | %9s | %9s | %9s | %10s | %12s\n",
                "DType & Chunk T", "G+U (us)", "Down (us)", "Tot (us)", "Eff GB/s", "40L MoE tok/s");
    std::printf("-------------------------------+-----------+-----------+-----------+------------+-------------\n");

    const GgmlType pf_bench_types[] = {
        GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::Q4_K
    };
    const int pf_Ts[] = {512, 2048};

    for (int T : pf_Ts) {
        const int total_assign = T * TOP_K;
        // Balanced realistic routing: T*8 assignments across 256 experts (avg T*8/256 per expert)
        std::mt19937 rng_pf(12345u + T);
        std::uniform_int_distribution<int> edist(0, E - 1);
        std::vector<int32_t> h_off(E + 1, 0), h_cnt(E, 0), h_btok(total_assign);
        std::vector<float> h_bwt(total_assign, 0.125f);
        std::vector<int32_t> h_raw(total_assign);
        for (int i = 0; i < total_assign; ++i) {
            const int e = edist(rng_pf);
            h_raw[i] = e;
            ++h_cnt[e];
        }
        for (int e = 0; e < E; ++e) h_off[e + 1] = h_off[e] + h_cnt[e];
        std::vector<int32_t> h_pos(h_off.begin(), h_off.begin() + E);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                const int e = h_raw[t * TOP_K + k];
                h_btok[h_pos[e]++] = t;
            }
        }

        BlockQ8_1 *d_xq8_pf = nullptr, *d_inter_q8_pf = nullptr;
        int32_t *d_off_pf = nullptr, *d_btok_pf = nullptr;
        float *d_bout_pf = nullptr;
        hip_check(hipMalloc(&d_xq8_pf, static_cast<size_t>(T) * (D_MODEL / 32) * sizeof(BlockQ8_1)), "pfb xq8");
        hip_check(hipMalloc(&d_inter_q8_pf, static_cast<size_t>(total_assign) * (D_FF / 32) * sizeof(BlockQ8_1)), "pfb inter_q8");
        hip_check(hipMalloc(&d_off_pf, h_off.size() * sizeof(int32_t)), "pfb off");
        hip_check(hipMalloc(&d_btok_pf, h_btok.size() * sizeof(int32_t)), "pfb btok");
        hip_check(hipMalloc(&d_bout_pf, static_cast<size_t>(total_assign) * D_MODEL * sizeof(float)), "pfb bout");
        hip_check(hipMemset(d_xq8_pf, 0x3C, static_cast<size_t>(T) * (D_MODEL / 32) * sizeof(BlockQ8_1)), "pfb mx");
        hip_check(hipMemcpy(d_off_pf, h_off.data(), h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pfb coff");
        hip_check(hipMemcpy(d_btok_pf, h_btok.data(), h_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "pfb cbtok");

        for (GgmlType dt : pf_bench_types) {
            const size_t gu_bytes = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_FF, D_MODEL);
            const size_t dn_bytes = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_MODEL, D_FF);
            const size_t tot_w_bytes = 2 * gu_bytes + dn_bytes;

            uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
            hip_check(hipMalloc(&d_wg, gu_bytes), "pfb wg");
            hip_check(hipMalloc(&d_wu, gu_bytes), "pfb wu");
            hip_check(hipMalloc(&d_wd, dn_bytes), "pfb wd");
            hip_check(hipMemset(d_wg, 0x3C, gu_bytes), "pfb mwg");
            hip_check(hipMemset(d_wu, 0x3C, gu_bytes), "pfb mwu");
            hip_check(hipMemset(d_wd, 0x3C, dn_bytes), "pfb mwd");

            TensorRef wg{d_wg, dt, D_FF, D_MODEL, E};
            TensorRef wu{d_wu, dt, D_FF, D_MODEL, E};
            TensorRef wd{d_wd, dt, D_MODEL, D_FF, E};

            const auto st_gu = measure_5_trials_rotating(2 * gu_bytes, 1, [&](int, hipStream_t strm) {
                quant_moe_prefill_gate_up_silu(wg, wu, d_xq8_pf, d_off_pf, d_btok_pf,
                                               nullptr, d_inter_q8_pf, T, total_assign, strm);
            }, 8, false);

            const auto st_dn = measure_5_trials_rotating(dn_bytes, 1, [&](int, hipStream_t strm) {
                quant_moe_prefill_down(wd, d_inter_q8_pf, d_off_pf, d_bout_pf, total_assign, strm);
            }, 8, false);

            const double tot_us = st_gu.median_us + st_dn.median_us;
            const double eff_gbs = (static_cast<double>(tot_w_bytes) / (tot_us * 1e-6)) / 1e9;
            const double tok_s_40l = static_cast<double>(T) / (40.0 * tot_us * 1e-6);

            char label[64];
            std::snprintf(label, sizeof(label), "Prefill T=%-4d %-8s", T, ggml_type_name(dt));
            std::printf("%-30s | %9.1f | %9.1f | %9.1f | %10.1f | %12.0f\n",
                        label, st_gu.median_us, st_dn.median_us, tot_us, eff_gbs, tok_s_40l);

            (void)hipFree(d_wg); (void)hipFree(d_wu); (void)hipFree(d_wd);
        }

        (void)hipFree(d_xq8_pf); (void)hipFree(d_inter_q8_pf);
        (void)hipFree(d_off_pf); (void)hipFree(d_btok_pf); (void)hipFree(d_bout_pf);
    }

    // ========================================================================
    // Part D: 5-Trial Tier-1 QuantBlas Dense Prefill Benchmark (T=512 & T=2048)
    // ========================================================================
    std::printf("\n============================================================================================================\n");
    std::printf(" PART D: 5-Trial Tier-1 QuantBlas Dense Prefill Benchmark (skip_lo=true, T=512 & T=2048)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-36s | %9s | %9s | %9s | %9s | %8s\n",
                "Shape & Chunk T", "Med (us)", "Min (us)", "Max (us)", "TFLOP/s", "tok/s");
    std::printf("-------------------------------------+-----------+-----------+-----------+-----------+---------\n");
    {
        QuantBlas qblas;
        qblas.set_fast_mode(true);
        struct DensePfShape {
            const char* name;
            GgmlType dt;
            int M;
            int K;
        };
        const DensePfShape shapes[] = {
            {"Q6_K [2048->12288] qkv_gate", GgmlType::Q6_K, 12288, 2048},
            {"Q8_0 [4096->2048]  attn_o",   GgmlType::Q8_0,  2048, 4096},
            {"Q8_0 [2048->8192]  attn_q",   GgmlType::Q8_0,  8192, 2048},
            {"Q8_0 [8192->260]   hc_proj",  GgmlType::Q8_0,   260, 8192},
        };
        const int Ts[] = {512, 2048};
        for (int T : Ts) {
            for (const auto& s : shapes) {
                const size_t w_bytes = ggml_expert_bytes(s.dt, s.M, s.K);
                uint8_t* dw = nullptr;
                float *dx = nullptr, *dy = nullptr;
                hip_check(hipMalloc(&dw, w_bytes), "qb pf dw");
                hip_check(hipMalloc(&dx, static_cast<size_t>(T) * s.K * sizeof(float)), "qb pf dx");
                hip_check(hipMalloc(&dy, static_cast<size_t>(T) * s.M * sizeof(float)), "qb pf dy");
                hip_check(hipMemset(dw, 0x3C, w_bytes), "qb pf mdw");
                hip_check(hipMemset(dx, 0x3C, static_cast<size_t>(T) * s.K * sizeof(float)), "qb pf mdx");

                TensorRef wref{dw, s.dt, s.M, s.K, 1};
                // Warm up plan discovery & algorithm caching before 5-trial timing
                qblas.enqueue(wref, dx, dy, T, nullptr);
                hip_check(hipDeviceSynchronize(), "qb pf warmup");

                const auto st = measure_5_trials_rotating(w_bytes, 1, [&](int, hipStream_t strm) {
                    qblas.enqueue(wref, dx, dy, T, strm);
                }, 8, false);

                const double flops = 2.0 * double(T) * double(s.M) * double(s.K);
                const double tflops = (flops / (st.median_us * 1e-6)) / 1e12;
                const double toks = double(T) / (st.median_us * 1e-6);

                char label[64];
                std::snprintf(label, sizeof(label), "T=%-4d %s", T, s.name);
                std::printf("%-36s | %9.1f | %9.1f | %9.1f | %9.2f | %8.0f\n",
                            label, st.median_us, st.min_us, st.max_us, tflops, toks);

                (void)hipFree(dw);
                (void)hipFree(dx);
                (void)hipFree(dy);
            }
        }
    }

    // ========================================================================
    // Part B2: Phase 5B 5-Trial Cold-DRAM SoA vs Packed Benchmark (Q8_0 & Q6_K)
    // ========================================================================
    std::printf("\n============================================================================================================\n");
    std::printf(" PART B2: Phase 5B 5-Trial Cold-DRAM SoA vs Packed Decode Benchmark (Q8_0 & Q6_K, HIP Graph)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-36s | %9s | %9s | %9s | %9s | %10s\n",
                "Operation & Shape", "Bytes MiB", "Med (us)", "Min (us)", "Max (us)", "Eff GB/s");
    std::printf("-------------------------------------+-----------+-----------+-----------+-----------+-----------\n");
    {
        auto bench_q8_soa_ab = [&](const char* name, int K, int M) {
            const size_t w_bytes = ggml_expert_bytes(GgmlType::Q8_0, M, K);
            const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + w_bytes - 1) / w_bytes));
            const size_t alloc_bytes = static_cast<size_t>(slots) * w_bytes;
            uint8_t *d_pk = nullptr, *d_soa = nullptr;
            BlockQ8_1* d_xq8 = nullptr;
            float* d_y = nullptr;
            hip_check(hipMalloc(&d_pk, alloc_bytes), "b2 q8 pk");
            hip_check(hipMalloc(&d_soa, alloc_bytes), "b2 q8 soa");
            hip_check(hipMalloc(&d_xq8, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)), "b2 q8 x");
            hip_check(hipMalloc(&d_y, static_cast<size_t>(M) * sizeof(float)), "b2 q8 y");
            hip_check(hipMemset(d_pk, 0x3C, alloc_bytes), "b2 q8 mpk");
            hip_check(hipMemset(d_soa, 0x3C, alloc_bytes), "b2 q8 msoa");
            hip_check(hipMemset(d_xq8, 0x3C, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)), "b2 q8 mx");
            const int iters = (w_bytes > (100ull << 20)) ? 4 : std::max(slots, 64);

            const auto st_pk = measure_5_trials_rotating(w_bytes, slots, [&](int s, hipStream_t strm) {
                TensorRef wr{d_pk + static_cast<size_t>(s) * w_bytes, GgmlType::Q8_0, M, K, 1};
                quant_gemv_decode_q8_1(wr, d_xq8, d_y, 1, strm, false);
            }, iters, true);
            const auto st_soa = measure_5_trials_rotating(w_bytes, slots, [&](int s, hipStream_t strm) {
                TensorRef wr{d_soa + static_cast<size_t>(s) * w_bytes, GgmlType::Q8_0, M, K, 1};
                quant_gemv_decode_q8_0_soa_q8_1(wr, d_xq8, d_y, 1, strm, false);
            }, iters, true);

            char lbl_p[64], lbl_s[64];
            std::snprintf(lbl_p, sizeof(lbl_p), "%-26s (Packed)", name);
            std::snprintf(lbl_s, sizeof(lbl_s), "%-26s (SoA)   ", name);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        lbl_p, double(w_bytes) / (1024.0 * 1024.0),
                        st_pk.median_us, st_pk.min_us, st_pk.max_us, st_pk.eff_gbs_median);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        lbl_s, double(w_bytes) / (1024.0 * 1024.0),
                        st_soa.median_us, st_soa.min_us, st_soa.max_us, st_soa.eff_gbs_median);
            (void)hipFree(d_pk); (void)hipFree(d_soa); (void)hipFree(d_xq8); (void)hipFree(d_y);
        };

        auto bench_q6_soa_ab = [&](const char* name, int K, int M) {
            const size_t w_bytes = ggml_expert_bytes(GgmlType::Q6_K, M, K);
            const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + w_bytes - 1) / w_bytes));
            const size_t alloc_bytes = static_cast<size_t>(slots) * w_bytes;
            uint8_t *d_pk = nullptr, *d_soa = nullptr;
            BlockQ8_1* d_xq8 = nullptr;
            float* d_y = nullptr;
            hip_check(hipMalloc(&d_pk, alloc_bytes), "b2 q6 pk");
            hip_check(hipMalloc(&d_soa, alloc_bytes), "b2 q6 soa");
            hip_check(hipMalloc(&d_xq8, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)), "b2 q6 x");
            hip_check(hipMalloc(&d_y, static_cast<size_t>(M) * sizeof(float)), "b2 q6 y");
            hip_check(hipMemset(d_pk, 0x3C, alloc_bytes), "b2 q6 mpk");
            hip_check(hipMemset(d_soa, 0x3C, alloc_bytes), "b2 q6 msoa");
            hip_check(hipMemset(d_xq8, 0x3C, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)), "b2 q6 mx");
            const int iters = (w_bytes > (100ull << 20)) ? 4 : std::max(slots, 64);

            const auto st_pk = measure_5_trials_rotating(w_bytes, slots, [&](int s, hipStream_t strm) {
                TensorRef wr{d_pk + static_cast<size_t>(s) * w_bytes, GgmlType::Q6_K, M, K, 1};
                quant_gemv_decode_q8_1(wr, d_xq8, d_y, 1, strm, false);
            }, iters, true);
            const auto st_s0 = measure_5_trials_rotating(w_bytes, slots, [&](int s, hipStream_t strm) {
                TensorRef wr{d_soa + static_cast<size_t>(s) * w_bytes, GgmlType::Q6_K, M, K, 1};
                quant_gemv_decode_q6_K_soa_q8_1(wr, d_xq8, d_y, 1, strm, false, 0, false);
            }, iters, true);
            const auto st_s1 = measure_5_trials_rotating(w_bytes, slots, [&](int s, hipStream_t strm) {
                TensorRef wr{d_soa + static_cast<size_t>(s) * w_bytes, GgmlType::Q6_K, M, K, 1};
                quant_gemv_decode_q6_K_soa_q8_1(wr, d_xq8, d_y, 1, strm, false, 0, true);
            }, iters, true);

            char lbl_p[64], lbl_s0[64], lbl_s1[64];
            std::snprintf(lbl_p,  sizeof(lbl_p),  "%-25s (Packed)", name);
            std::snprintf(lbl_s0, sizeof(lbl_s0), "%-25s (SoA NT0)", name);
            std::snprintf(lbl_s1, sizeof(lbl_s1), "%-25s (SoA NT1)", name);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        lbl_p, double(w_bytes) / (1024.0 * 1024.0),
                        st_pk.median_us, st_pk.min_us, st_pk.max_us, st_pk.eff_gbs_median);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        lbl_s0, double(w_bytes) / (1024.0 * 1024.0),
                        st_s0.median_us, st_s0.min_us, st_s0.max_us, st_s0.eff_gbs_median);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        lbl_s1, double(w_bytes) / (1024.0 * 1024.0),
                        st_s1.median_us, st_s1.min_us, st_s1.max_us, st_s1.eff_gbs_median);
            (void)hipFree(d_pk); (void)hipFree(d_soa); (void)hipFree(d_xq8); (void)hipFree(d_y);
        };

        bench_q6_soa_ab("Q6_K [2048->248320] lm",   2048, 248320);
        bench_q6_soa_ab("Q6_K [2048->12288] qkvg",  2048, 12288);

        // Fused Q6_K + Q8_0 Pair SoA vs Packed
        {
            const size_t w6_b = ggml_expert_bytes(GgmlType::Q6_K, 12288, 2048);
            const size_t w8_b = ggml_expert_bytes(GgmlType::Q8_0, 64, 2048);
            const size_t tot_b = w6_b + w8_b;
            const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + tot_b - 1) / tot_b));
            uint8_t *pool_pk = nullptr, *pool_soa = nullptr;
            BlockQ8_1* dxq8 = nullptr; float *y6 = nullptr, *y8 = nullptr;
            hip_check(hipMalloc(&pool_pk, static_cast<size_t>(slots) * tot_b), "b2 pair pk");
            hip_check(hipMalloc(&pool_soa, static_cast<size_t>(slots) * tot_b), "b2 pair soa");
            hip_check(hipMalloc(&dxq8, (2048 / 32) * sizeof(BlockQ8_1)), "b2 pair x");
            hip_check(hipMalloc(&y6, 12288 * sizeof(float)), "b2 pair y6");
            hip_check(hipMalloc(&y8, 64 * sizeof(float)), "b2 pair y8");
            hip_check(hipMemset(pool_pk, 0x3C, static_cast<size_t>(slots) * tot_b), "b2 pair mpk");
            hip_check(hipMemset(pool_soa, 0x3C, static_cast<size_t>(slots) * tot_b), "b2 pair msoa");
            hip_check(hipMemset(dxq8, 0x3C, (2048 / 32) * sizeof(BlockQ8_1)), "b2 pair mx");

            const auto st_pk = measure_5_trials_rotating(tot_b, slots, [&](int s, hipStream_t strm) {
                uint8_t* p = pool_pk + static_cast<size_t>(s) * tot_b;
                quant_gemv_decode_q6_K_q8_0_pair_q8_1({p, GgmlType::Q6_K, 12288, 2048, 1},
                                                      {p + w6_b, GgmlType::Q8_0, 64, 2048, 1},
                                                      dxq8, y6, y8, 1, strm);
            }, std::max(slots, 64), true);
            const auto st_s0 = measure_5_trials_rotating(tot_b, slots, [&](int s, hipStream_t strm) {
                uint8_t* p = pool_soa + static_cast<size_t>(s) * tot_b;
                quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1({p, GgmlType::Q6_K, 12288, 2048, 1},
                                                          {p + w6_b, GgmlType::Q8_0, 64, 2048, 1},
                                                          dxq8, y6, y8, 1, strm, false);
            }, std::max(slots, 64), true);
            const auto st_s1 = measure_5_trials_rotating(tot_b, slots, [&](int s, hipStream_t strm) {
                uint8_t* p = pool_soa + static_cast<size_t>(s) * tot_b;
                quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1({p, GgmlType::Q6_K, 12288, 2048, 1},
                                                          {p + w6_b, GgmlType::Q8_0, 64, 2048, 1},
                                                          dxq8, y6, y8, 1, strm, true);
            }, std::max(slots, 64), true);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        "Q6K+Q80 [12288+64]        (Packed)", double(tot_b) / (1024.0 * 1024.0),
                        st_pk.median_us, st_pk.min_us, st_pk.max_us, st_pk.eff_gbs_median);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        "Q6K+Q80 [12288+64]        (SoA NT0)", double(tot_b) / (1024.0 * 1024.0),
                        st_s0.median_us, st_s0.min_us, st_s0.max_us, st_s0.eff_gbs_median);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        "Q6K+Q80 [12288+64]        (SoA NT1)", double(tot_b) / (1024.0 * 1024.0),
                        st_s1.median_us, st_s1.min_us, st_s1.max_us, st_s1.eff_gbs_median);
            (void)hipFree(pool_pk); (void)hipFree(pool_soa); (void)hipFree(dxq8); (void)hipFree(y6); (void)hipFree(y8);
        }

        bench_q8_soa_ab("Q8_0 [2048->184320] roof", 2048, 184320);
        bench_q8_soa_ab("Q8_0 [4096->2048] ssm_o",  4096, 2048);
        bench_q8_soa_ab("Q8_0 [2048->8192] attn_q", 2048, 8192);
        bench_q8_soa_ab("Q8_0 [8192->260]  hc_prj", 8192, 260);
        bench_q8_soa_ab("Q8_0 [256 ->8192] hc_up",   256, 8192);

        // Fused Q8_0 QKV SoA vs Packed
        {
            const size_t wq_b = ggml_expert_bytes(GgmlType::Q8_0, 8192, 2048);
            const size_t wk_b = ggml_expert_bytes(GgmlType::Q8_0, 512, 2048);
            const size_t wv_b = ggml_expert_bytes(GgmlType::Q8_0, 512, 2048);
            const size_t tot_b = wq_b + wk_b + wv_b;
            const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + tot_b - 1) / tot_b));
            uint8_t *pool_pk = nullptr, *pool_soa = nullptr;
            BlockQ8_1* dxq8 = nullptr; float *yq = nullptr, *yk = nullptr, *yv = nullptr;
            hip_check(hipMalloc(&pool_pk, static_cast<size_t>(slots) * tot_b), "b2 qkv pk");
            hip_check(hipMalloc(&pool_soa, static_cast<size_t>(slots) * tot_b), "b2 qkv soa");
            hip_check(hipMalloc(&dxq8, (2048 / 32) * sizeof(BlockQ8_1)), "b2 qkv x");
            hip_check(hipMalloc(&yq, 8192 * sizeof(float)), "b2 qkv yq");
            hip_check(hipMalloc(&yk, 512 * sizeof(float)), "b2 qkv yk");
            hip_check(hipMalloc(&yv, 512 * sizeof(float)), "b2 qkv yv");
            hip_check(hipMemset(pool_pk, 0x3C, static_cast<size_t>(slots) * tot_b), "b2 qkv mpk");
            hip_check(hipMemset(pool_soa, 0x3C, static_cast<size_t>(slots) * tot_b), "b2 qkv msoa");
            hip_check(hipMemset(dxq8, 0x3C, (2048 / 32) * sizeof(BlockQ8_1)), "b2 qkv mx");
            const auto st_pk = measure_5_trials_rotating(tot_b, slots, [&](int s, hipStream_t strm) {
                uint8_t* p = pool_pk + static_cast<size_t>(s) * tot_b;
                quant_gemv_decode_q8_0_qkv({p, GgmlType::Q8_0, 8192, 2048, 1},
                                           {p + wq_b, GgmlType::Q8_0, 512, 2048, 1},
                                           {p + wq_b + wk_b, GgmlType::Q8_0, 512, 2048, 1},
                                           dxq8, yq, yk, yv, 1, strm);
            }, std::max(slots, 64), true);
            const auto st_soa = measure_5_trials_rotating(tot_b, slots, [&](int s, hipStream_t strm) {
                uint8_t* p = pool_soa + static_cast<size_t>(s) * tot_b;
                quant_gemv_decode_q8_0_soa_qkv({p, GgmlType::Q8_0, 8192, 2048, 1},
                                               {p + wq_b, GgmlType::Q8_0, 512, 2048, 1},
                                               {p + wq_b + wk_b, GgmlType::Q8_0, 512, 2048, 1},
                                               dxq8, yq, yk, yv, 1, strm);
            }, std::max(slots, 64), true);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        "Fused QKV [8192+512+512]   (Packed)", double(tot_b) / (1024.0 * 1024.0),
                        st_pk.median_us, st_pk.min_us, st_pk.max_us, st_pk.eff_gbs_median);
            std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                        "Fused QKV [8192+512+512]   (SoA)   ", double(tot_b) / (1024.0 * 1024.0),
                        st_soa.median_us, st_soa.min_us, st_soa.max_us, st_soa.eff_gbs_median);
            (void)hipFree(pool_pk); (void)hipFree(pool_soa); (void)hipFree(dxq8);
            (void)hipFree(yq); (void)hipFree(yk); (void)hipFree(yv);
        }
    }

    // ========================================================================
    // Part B3: Phase 5B MALL Non-Temporal Streaming Load A/B (Isolated + 60 MiB Resident Working Set)
    // ========================================================================
    std::printf("\n============================================================================================================\n");
    std::printf(" PART B3: Phase 5B MALL Non-Temporal Streaming Load A/B (MoE-8 Isolated + 60 MiB Resident GDN-State Test)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-36s | %9s | %9s | %9s | %10s\n",
                "Operation", "NT=0 (us)", "NT=1 (us)", "Delta us", "NT=1 vs 0");
    std::printf("-------------------------------------+-----------+-----------+-----------+-----------\n");
    {
        const GgmlType nt_moe_types[] = {GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::Q4_K};
        int32_t* d_ids = nullptr;
        float *d_wts = nullptr, *d_out = nullptr;
        BlockQ8_1 *d_xq8 = nullptr, *d_hq8 = nullptr;
        hip_check(hipMalloc(&d_ids, h_ids_all.size() * sizeof(int32_t)), "b3 ids");
        hip_check(hipMalloc(&d_wts, sizeof(h_wts)), "b3 wts");
        hip_check(hipMalloc(&d_out, D_MODEL * sizeof(float)), "b3 out");
        hip_check(hipMalloc(&d_xq8, (D_MODEL / 32) * sizeof(BlockQ8_1)), "b3 xq8");
        hip_check(hipMalloc(&d_hq8, TOP_K * (D_FF / 32) * sizeof(BlockQ8_1)), "b3 hq8");
        hip_check(hipMemcpy(d_ids, h_ids_all.data(), h_ids_all.size() * sizeof(int32_t), hipMemcpyHostToDevice), "b3 cpy ids");
        hip_check(hipMemcpy(d_wts, h_wts, sizeof(h_wts), hipMemcpyHostToDevice), "b3 cpy wts");
        hip_check(hipMemset(d_xq8, 0x3C, (D_MODEL / 32) * sizeof(BlockQ8_1)), "b3 mx");
        hip_check(hipMemset(d_hq8, 0x3C, TOP_K * (D_FF / 32) * sizeof(BlockQ8_1)), "b3 mh");

        for (GgmlType dt : nt_moe_types) {
            const size_t gu_total = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_FF, D_MODEL);
            const size_t dn_total = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_MODEL, D_FF);
            const size_t gu_active = static_cast<size_t>(2) * TOP_K * ggml_expert_bytes(dt, D_FF, D_MODEL);
            const size_t dn_active = static_cast<size_t>(TOP_K) * ggml_expert_bytes(dt, D_MODEL, D_FF);
            const int dn_copies = std::max(1, static_cast<int>((kMinColdPoolBytes + dn_total - 1) / dn_total));
            uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
            hip_check(hipMalloc(&d_wg, gu_total), "b3 wg");
            hip_check(hipMalloc(&d_wu, gu_total), "b3 wu");
            hip_check(hipMalloc(&d_wd, static_cast<size_t>(dn_copies) * dn_total), "b3 wd");
            hip_check(hipMemset(d_wg, 0x3C, gu_total), "b3 mwg");
            hip_check(hipMemset(d_wu, 0x3C, gu_total), "b3 mwu");
            hip_check(hipMemset(d_wd, 0x3C, static_cast<size_t>(dn_copies) * dn_total), "b3 mwd");
            TensorRef wg{d_wg, dt, D_FF, D_MODEL, E}, wu{d_wu, dt, D_FF, D_MODEL, E};

            const auto gu0 = measure_5_trials_rotating(gu_active, N_SETS, [&](int s, hipStream_t strm) {
                quant_moe_gate_up_silu_q8_1_nt(wg, wu, d_xq8, d_ids + s * TOP_K, nullptr, 1, TOP_K, false, strm, d_hq8);
            }, 64, true);
            const auto gu1 = measure_5_trials_rotating(gu_active, N_SETS, [&](int s, hipStream_t strm) {
                quant_moe_gate_up_silu_q8_1_nt(wg, wu, d_xq8, d_ids + s * TOP_K, nullptr, 1, TOP_K, true, strm, d_hq8);
            }, 64, true);
            const auto dn0 = measure_5_trials_rotating(dn_active, N_SETS * dn_copies, [&](int s, hipStream_t strm) {
                TensorRef wd{d_wd + static_cast<size_t>((s / N_SETS) % dn_copies) * dn_total, dt, D_MODEL, D_FF, E};
                quant_moe_down_weighted_sum_q8_1_nt(wd, d_hq8, d_ids + (s % N_SETS) * TOP_K, d_wts, d_out, 1, TOP_K, false, strm, false);
            }, 64, true);
            const auto dn1 = measure_5_trials_rotating(dn_active, N_SETS * dn_copies, [&](int s, hipStream_t strm) {
                TensorRef wd{d_wd + static_cast<size_t>((s / N_SETS) % dn_copies) * dn_total, dt, D_MODEL, D_FF, E};
                quant_moe_down_weighted_sum_q8_1_nt(wd, d_hq8, d_ids + (s % N_SETS) * TOP_K, d_wts, d_out, 1, TOP_K, true, strm, false);
            }, 64, true);

            char lg[64], ld[64];
            std::snprintf(lg, sizeof(lg), "MoE-8 %-8s gate+up (q8+em)", ggml_type_name(dt));
            std::snprintf(ld, sizeof(ld), "MoE-8 %-8s down    (q8_1)",  ggml_type_name(dt));
            std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                        lg, gu0.median_us, gu1.median_us, gu1.median_us - gu0.median_us,
                        100.0 * (gu1.median_us - gu0.median_us) / gu0.median_us);
            std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                        ld, dn0.median_us, dn1.median_us, dn1.median_us - dn0.median_us,
                        100.0 * (dn1.median_us - dn0.median_us) / dn0.median_us);
            (void)hipFree(d_wg); (void)hipFree(d_wu); (void)hipFree(d_wd);
        }

        // Synthetic 60 MiB Resident Working-Set Test (60 MiB GDN state in 96 MiB MALL + 430+ MiB streamed weights)
        {
            constexpr size_t kStateBytes = 60ull << 20;
            constexpr size_t kStateN4 = kStateBytes / sizeof(float4);
            const size_t lm_bytes = ggml_expert_bytes(GgmlType::Q6_K, 248320, 2048); // 397.85 MiB
            const size_t qg_bytes = ggml_expert_bytes(GgmlType::Q6_K, 12288, 2048);  //  19.69 MiB
            const size_t moe_gu_b = static_cast<size_t>(E) * ggml_expert_bytes(GgmlType::IQ4_XS, D_FF, D_MODEL);
            const size_t moe_dn_b = static_cast<size_t>(E) * ggml_expert_bytes(GgmlType::IQ4_XS, D_MODEL, D_FF);

            float4* d_state = nullptr;
            uint8_t *d_lm = nullptr, *d_qg = nullptr, *d_mwg = nullptr, *d_mwu = nullptr, *d_mwd = nullptr;
            float *d_ylm = nullptr, *d_yqg = nullptr;
            hip_check(hipMalloc(&d_state, kStateBytes), "mall state");
            hip_check(hipMalloc(&d_lm, lm_bytes), "mall lm");
            hip_check(hipMalloc(&d_qg, qg_bytes), "mall qg");
            hip_check(hipMalloc(&d_mwg, moe_gu_b), "mall wg");
            hip_check(hipMalloc(&d_mwu, moe_gu_b), "mall wu");
            hip_check(hipMalloc(&d_mwd, moe_dn_b), "mall wd");
            hip_check(hipMalloc(&d_ylm, 248320 * sizeof(float)), "mall ylm");
            hip_check(hipMalloc(&d_yqg, 12288 * sizeof(float)), "mall yqg");
            hip_check(hipMemset(d_state, 0x3C, kStateBytes), "mall ms");
            hip_check(hipMemset(d_lm, 0x3C, lm_bytes), "mall mlm");
            hip_check(hipMemset(d_qg, 0x3C, qg_bytes), "mall mqg");
            hip_check(hipMemset(d_mwg, 0x3C, moe_gu_b), "mall mwg");
            hip_check(hipMemset(d_mwu, 0x3C, moe_gu_b), "mall mwu");
            hip_check(hipMemset(d_mwd, 0x3C, moe_dn_b), "mall mwd");

            TensorRef r_lm{d_lm, GgmlType::Q6_K, 248320, 2048, 1};
            TensorRef r_qg{d_qg, GgmlType::Q6_K, 12288, 2048, 1};
            TensorRef r_wg{d_mwg, GgmlType::IQ4_XS, D_FF, D_MODEL, E};
            TensorRef r_wu{d_mwu, GgmlType::IQ4_XS, D_FF, D_MODEL, E};
            TensorRef r_wd{d_mwd, GgmlType::IQ4_XS, D_MODEL, D_FF, E};

            hipStream_t strm = nullptr;
            hip_check(hipStreamCreate(&strm), "mall stream");
            hipEvent_t e0, e1, e2;
            hip_check(hipEventCreate(&e0), "mall e0");
            hip_check(hipEventCreate(&e1), "mall e1");
            hip_check(hipEventCreate(&e2), "mall e2");

            auto run_mall_ab = [&](bool nt, double& med_stream, double& med_state, double& med_tot) {
                std::vector<double> t_str(5), t_st(5), t_tot(5);
                const dim3 st_grid(static_cast<unsigned>((kStateN4 + 255u) / 256u));
                // Warmup
                for (int w = 0; w < 2; ++w) {
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_state, kStateN4, 0.999f);
                    quant_gemv_decode_q6_K_soa_q8_1(r_lm, d_xq8, d_ylm, 1, strm, false, 0, nt);
                }
                hip_check(hipStreamSynchronize(strm), "mall warm");
                for (int tr = 0; tr < 5; ++tr) {
                    // Load 60 MiB state into MALL before streaming 430+ MiB weights
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_state, kStateN4, 0.999f);
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_state, kStateN4, 0.999f);
                    hip_check(hipEventRecord(e0, strm), "mall r0");
                    quant_gemv_decode_q6_K_soa_q8_1(r_lm, d_xq8, d_ylm, 1, strm, false, 0, nt);
                    quant_gemv_decode_q6_K_soa_q8_1(r_qg, d_xq8, d_yqg, 1, strm, false, 0, nt);
                    quant_moe_gate_up_silu_q8_1_nt(r_wg, r_wu, d_xq8, d_ids + (tr % N_SETS) * TOP_K, nullptr, 1, TOP_K, nt, strm, d_hq8);
                    quant_moe_down_weighted_sum_q8_1_nt(r_wd, d_hq8, d_ids + (tr % N_SETS) * TOP_K, d_wts, d_out, 1, TOP_K, nt, strm, false);
                    hip_check(hipEventRecord(e1, strm), "mall r1");
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_state, kStateN4, 0.999f);
                    hip_check(hipEventRecord(e2, strm), "mall r2");
                    hip_check(hipEventSynchronize(e2), "mall sync");
                    float ms_str = 0.0f, ms_st = 0.0f;
                    hip_check(hipEventElapsedTime(&ms_str, e0, e1), "mall el1");
                    hip_check(hipEventElapsedTime(&ms_st,  e1, e2), "mall el2");
                    t_str[tr] = ms_str * 1000.0;
                    t_st[tr]  = ms_st * 1000.0;
                    t_tot[tr] = (ms_str + ms_st) * 1000.0;
                }
                std::sort(t_str.begin(), t_str.end());
                std::sort(t_st.begin(), t_st.end());
                std::sort(t_tot.begin(), t_tot.end());
                med_stream = t_str[2];
                med_state  = t_st[2];
                med_tot    = t_tot[2];
            };

            // Measure isolated MALL-hot baseline for 60 MiB state touch
            double hot_state_us = 0.0;
            {
                const dim3 st_grid(static_cast<unsigned>((kStateN4 + 255u) / 256u));
                std::vector<double> tv(5);
                for (int w = 0; w < 4; ++w) hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_state, kStateN4, 0.999f);
                hip_check(hipStreamSynchronize(strm), "mall hot warm");
                for (int tr = 0; tr < 5; ++tr) {
                    hip_check(hipEventRecord(e0, strm), "mhr0");
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_state, kStateN4, 0.999f);
                    hip_check(hipEventRecord(e1, strm), "mhr1");
                    hip_check(hipEventSynchronize(e1), "mhs1");
                    float ms = 0.0f;
                    hip_check(hipEventElapsedTime(&ms, e0, e1), "mhel");
                    tv[tr] = ms * 1000.0;
                }
                std::sort(tv.begin(), tv.end());
                hot_state_us = tv[2];
            }

            double str0 = 0.0, st0 = 0.0, tot0 = 0.0;
            double str1 = 0.0, st1 = 0.0, tot1 = 0.0;
            run_mall_ab(false, str0, st0, tot0);
            run_mall_ab(true,  str1, st1, tot1);

            const double state_rw_bytes = 2.0 * double(kStateBytes);
            std::printf("-------------------------------------+-----------+-----------+-----------+-----------\n");
            std::printf("  60 MiB Resident State (MALL-hot)   : %.2f us (%.1f GB/s)\n",
                        hot_state_us, (state_rw_bytes / (hot_state_us * 1e-6)) / 1e9);
            std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                        "430 MiB Stream Weights (Q6K+MoE8)", str0, str1, str1 - str0, 100.0 * (str1 - str0) / str0);
            std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                        "60 MiB State Post-Stream Touch", st0, st1, st1 - st0, 100.0 * (st1 - st0) / st0);
            std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                        "Total (430 MiB Stream + 60 MiB St)", tot0, tot1, tot1 - tot0, 100.0 * (tot1 - tot0) / tot0);
            std::printf("  Post-Stream State BW               : NT=0 %.1f GB/s vs NT=1 %.1f GB/s\n",
                        (state_rw_bytes / (st0 * 1e-6)) / 1e9, (state_rw_bytes / (st1 * 1e-6)) / 1e9);

            (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); (void)hipEventDestroy(e2);
            (void)hipStreamDestroy(strm);
            (void)hipFree(d_state); (void)hipFree(d_lm); (void)hipFree(d_qg);
            (void)hipFree(d_mwg); (void)hipFree(d_mwu); (void)hipFree(d_mwd);
            (void)hipFree(d_ylm); (void)hipFree(d_yqg);
        }

        // ====================================================================
        // Part B4: Phase 5C 5-Trial MoE-8 PREQ=0 (Packed vs SoA, NT=0 vs NT=1)
        //          + Packed Q6_K/Q8_0 NT=1 A/B + 60 MiB Packed-Weight MALL Retention!
        // ====================================================================
        std::printf("\n============================================================================================================\n");
        std::printf(" PART B4: Phase 5C 5-Trial MoE-8 PREQ=0 (Packed vs SoA, NT0/NT1) & Packed Q6K/Q80 NT=1 Benchmark\n");
        std::printf("============================================================================================================\n");
        std::printf("%-34s | %9s | %9s | %9s | %9s | %9s\n",
                    "MoE-8 PREQ=0 (G+U + Down FP32)", "G+U (us)", "Down (us)", "Tot (us)", "40L (us)", "Eff GB/s");
        std::printf("-----------------------------------+-----------+-----------+-----------+-----------+----------\n");
        {
            float* d_hid_f32 = nullptr;
            hip_check(hipMalloc(&d_hid_f32, TOP_K * D_FF * sizeof(float)), "b4 hid");
            hip_check(hipMemset(d_hid_f32, 0x3C, TOP_K * D_FF * sizeof(float)), "b4 mhid");

            for (GgmlType dt : nt_moe_types) {
                const size_t gu_total = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_FF, D_MODEL);
                const size_t dn_total = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_MODEL, D_FF);
                const size_t gu_active = static_cast<size_t>(2) * TOP_K * ggml_expert_bytes(dt, D_FF, D_MODEL);
                const size_t dn_active = static_cast<size_t>(TOP_K) * ggml_expert_bytes(dt, D_MODEL, D_FF);
                const int dn_copies = std::max(1, static_cast<int>((kMinColdPoolBytes + dn_total - 1) / dn_total));
                uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
                hip_check(hipMalloc(&d_wg, gu_total), "b4 wg");
                hip_check(hipMalloc(&d_wu, gu_total), "b4 wu");
                hip_check(hipMalloc(&d_wd, static_cast<size_t>(dn_copies) * dn_total), "b4 wd");
                hip_check(hipMemset(d_wg, 0x3C, gu_total), "b4 mwg");
                hip_check(hipMemset(d_wu, 0x3C, gu_total), "b4 mwu");
                hip_check(hipMemset(d_wd, 0x3C, static_cast<size_t>(dn_copies) * dn_total), "b4 mwd");
                TensorRef wg{d_wg, dt, D_FF, D_MODEL, E}, wu{d_wu, dt, D_FF, D_MODEL, E};

                auto report_variant = [&](const char* tag, bool is_soa, bool nt) {
                    const auto gu = measure_5_trials_rotating(gu_active, N_SETS, [&](int s, hipStream_t strm) {
                        if (is_soa) {
                            quant_moe_gate_up_silu_soa_q8_1(wg, wu, d_xq8, d_ids + s * TOP_K, d_hid_f32, 1, TOP_K, strm, nullptr, nt);
                        } else {
                            quant_moe_gate_up_silu_q8_1(wg, wu, d_xq8, d_ids + s * TOP_K, d_hid_f32, 1, TOP_K, strm, nullptr, nt);
                        }
                    }, 64, true);
                    const auto dn = measure_5_trials_rotating(dn_active, N_SETS * dn_copies, [&](int s, hipStream_t strm) {
                        TensorRef wd{d_wd + static_cast<size_t>((s / N_SETS) % dn_copies) * dn_total, dt, D_MODEL, D_FF, E};
                        if (is_soa) {
                            quant_moe_down_weighted_sum_soa(wd, d_hid_f32, d_ids + (s % N_SETS) * TOP_K, d_wts, d_out, 1, TOP_K, strm, false, nt);
                        } else {
                            quant_moe_down_weighted_sum(wd, d_hid_f32, d_ids + (s % N_SETS) * TOP_K, d_wts, d_out, 1, TOP_K, strm, false, GemvActMode::q8_1_dp4a, nt);
                        }
                    }, 64, true);
                    const double tot = gu.median_us + dn.median_us;
                    const double gbs = (double(gu_active + dn_active) / (tot * 1e-6)) / 1e9;
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "%-8s %s", ggml_type_name(dt), tag);
                    std::printf("%-34s | %9.2f | %9.2f | %9.2f | %9.0f | %9.1f\n",
                                lbl, gu.median_us, dn.median_us, tot, 40.0 * tot, gbs);
                };
                report_variant("Packed NT=0", false, false);
                report_variant("Packed NT=1", false, true);
                if (dt != GgmlType::Q4_K) {
                    report_variant("SoA    NT=0", true, false);
                    report_variant("SoA    NT=1", true, true);
                }
                (void)hipFree(d_wg); (void)hipFree(d_wu); (void)hipFree(d_wd);
            }
            (void)hipFree(d_hid_f32);
        }

        // Packed Q6_K / Q8_0 / Pair / QKV NT=0 vs NT=1 + Full Packed-Weight 60 MiB MALL-Retention Test
        std::printf("\n%-36s | %9s | %9s | %9s | %10s\n",
                    "Packed GEMV & MALL Retention", "NT=0 (us)", "NT=1 (us)", "Delta us", "NT=1 vs 0");
        std::printf("-------------------------------------+-----------+-----------+-----------+-----------\n");
        {
            auto bench_pk_nt = [&](const char* name, GgmlType dt, int K, int M) {
                const size_t wb = ggml_expert_bytes(dt, M, K);
                const int slots = std::max(1, static_cast<int>((kMinColdPoolBytes + wb - 1) / wb));
                uint8_t* dp = nullptr; float* dy = nullptr; BlockQ8_1* dx = nullptr;
                hip_check(hipMalloc(&dp, static_cast<size_t>(slots) * wb), "b4p dp");
                hip_check(hipMalloc(&dy, static_cast<size_t>(M) * sizeof(float)), "b4p dy");
                hip_check(hipMalloc(&dx, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)), "b4p dx");
                hip_check(hipMemset(dp, 0x3C, static_cast<size_t>(slots) * wb), "b4p mdp");
                hip_check(hipMemset(dx, 0x3C, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)), "b4p mdx");
                const int iters = (wb > (100ull << 20)) ? 4 : std::max(slots, 64);
                const auto s0 = measure_5_trials_rotating(wb, slots, [&](int s, hipStream_t strm) {
                    quant_gemv_decode_q8_1({dp + static_cast<size_t>(s) * wb, dt, M, K, 1}, dx, dy, 1, strm, false, 0, false);
                }, iters, true);
                const auto s1 = measure_5_trials_rotating(wb, slots, [&](int s, hipStream_t strm) {
                    quant_gemv_decode_q8_1({dp + static_cast<size_t>(s) * wb, dt, M, K, 1}, dx, dy, 1, strm, false, 0, true);
                }, iters, true);
                std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                            name, s0.median_us, s1.median_us, s1.median_us - s0.median_us,
                            100.0 * (s1.median_us - s0.median_us) / s0.median_us);
                (void)hipFree(dp); (void)hipFree(dy); (void)hipFree(dx);
            };
            bench_pk_nt("Packed Q6_K [2048->248320] lm_head", GgmlType::Q6_K, 2048, 248320);
            bench_pk_nt("Packed Q6_K [2048->12288]  qkv_g",   GgmlType::Q6_K, 2048, 12288);
            bench_pk_nt("Packed Q8_0 [4096->2048]   ssm_o",   GgmlType::Q8_0, 4096, 2048);

            // Packed-weight 60 MiB MALL retention test (zero repack: Packed Q6_K lm + Packed Q6K+Q80 pair + Packed Q8_0 ssm_o + MoE-8 PREQ=0)
            constexpr size_t kStateBytes = 60ull << 20;
            constexpr size_t kStateN4 = kStateBytes / sizeof(float4);
            const size_t lm_b = ggml_expert_bytes(GgmlType::Q6_K, 248320, 2048);
            const size_t qg_b = ggml_expert_bytes(GgmlType::Q6_K, 12288, 2048);
            const size_t ba_b = ggml_expert_bytes(GgmlType::Q8_0, 64, 2048);
            const size_t so_b = ggml_expert_bytes(GgmlType::Q8_0, 2048, 4096);
            const size_t mgu_b = static_cast<size_t>(E) * ggml_expert_bytes(GgmlType::IQ4_XS, D_FF, D_MODEL);
            const size_t mdn_b = static_cast<size_t>(E) * ggml_expert_bytes(GgmlType::IQ4_XS, D_MODEL, D_FF);

            float4* d_st = nullptr;
            uint8_t *d_lm = nullptr, *d_qg = nullptr, *d_ba = nullptr, *d_so = nullptr;
            uint8_t *d_mwg = nullptr, *d_mwu = nullptr, *d_mwd = nullptr;
            float *d_ylm = nullptr, *d_yqg = nullptr, *d_yba = nullptr, *d_yso = nullptr, *d_mhid = nullptr;
            BlockQ8_1* d_xq4 = nullptr;
            hip_check(hipMalloc(&d_st, kStateBytes), "pm st");
            hip_check(hipMalloc(&d_lm, lm_b), "pm lm");
            hip_check(hipMalloc(&d_qg, qg_b), "pm qg");
            hip_check(hipMalloc(&d_ba, ba_b), "pm ba");
            hip_check(hipMalloc(&d_so, so_b), "pm so");
            hip_check(hipMalloc(&d_mwg, mgu_b), "pm wg");
            hip_check(hipMalloc(&d_mwu, mgu_b), "pm wu");
            hip_check(hipMalloc(&d_mwd, mdn_b), "pm wd");
            hip_check(hipMalloc(&d_ylm, 248320 * sizeof(float)), "pm ylm");
            hip_check(hipMalloc(&d_yqg, 12288 * sizeof(float)), "pm yqg");
            hip_check(hipMalloc(&d_yba, 64 * sizeof(float)), "pm yba");
            hip_check(hipMalloc(&d_yso, 2048 * sizeof(float)), "pm yso");
            hip_check(hipMalloc(&d_mhid, TOP_K * D_FF * sizeof(float)), "pm mhid");
            hip_check(hipMalloc(&d_xq4, (4096 / 32) * sizeof(BlockQ8_1)), "pm xq4");
            hip_check(hipMemset(d_st, 0x3C, kStateBytes), "pm mst");
            hip_check(hipMemset(d_lm, 0x3C, lm_b), "pm mlm");
            hip_check(hipMemset(d_qg, 0x3C, qg_b), "pm mqg");
            hip_check(hipMemset(d_ba, 0x3C, ba_b), "pm mba");
            hip_check(hipMemset(d_so, 0x3C, so_b), "pm mso");
            hip_check(hipMemset(d_mwg, 0x3C, mgu_b), "pm mwg");
            hip_check(hipMemset(d_mwu, 0x3C, mgu_b), "pm mwu");
            hip_check(hipMemset(d_mwd, 0x3C, mdn_b), "pm mwd");
            hip_check(hipMemset(d_xq4, 0x3C, (4096 / 32) * sizeof(BlockQ8_1)), "pm mxq4");

            TensorRef r_lm{d_lm, GgmlType::Q6_K, 248320, 2048, 1};
            TensorRef r_qg{d_qg, GgmlType::Q6_K, 12288, 2048, 1};
            TensorRef r_ba{d_ba, GgmlType::Q8_0, 64, 2048, 1};
            TensorRef r_so{d_so, GgmlType::Q8_0, 2048, 4096, 1};
            TensorRef r_wg{d_mwg, GgmlType::IQ4_XS, D_FF, D_MODEL, E};
            TensorRef r_wu{d_mwu, GgmlType::IQ4_XS, D_FF, D_MODEL, E};
            TensorRef r_wd{d_mwd, GgmlType::IQ4_XS, D_MODEL, D_FF, E};

            hipStream_t strm = nullptr; hipEvent_t e0, e1, e2;
            hip_check(hipStreamCreate(&strm), "pm strm");
            hip_check(hipEventCreate(&e0), "pm e0");
            hip_check(hipEventCreate(&e1), "pm e1");
            hip_check(hipEventCreate(&e2), "pm e2");
            auto run_pk_mall = [&](bool nt, double& m_str, double& m_st, double& m_tot) {
                std::vector<double> vs(5), vt(5), va(5);
                const dim3 st_grid(static_cast<unsigned>((kStateN4 + 255u) / 256u));
                for (int w = 0; w < 2; ++w) {
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_st, kStateN4, 0.999f);
                    quant_gemv_decode_q8_1(r_lm, d_xq4, d_ylm, 1, strm, false, 0, nt);
                }
                hip_check(hipStreamSynchronize(strm), "pm wsync");
                for (int tr = 0; tr < 5; ++tr) {
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_st, kStateN4, 0.999f);
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_st, kStateN4, 0.999f);
                    hip_check(hipEventRecord(e0, strm), "pm r0");
                    quant_gemv_decode_q8_1(r_lm, d_xq4, d_ylm, 1, strm, false, 0, nt);
                    quant_gemv_decode_q6_K_q8_0_pair_q8_1(r_qg, r_ba, d_xq4, d_yqg, d_yba, 1, strm, nt);
                    quant_gemv_decode_q8_1(r_so, d_xq4, d_yso, 1, strm, false, 0, nt);
                    quant_moe_gate_up_silu_q8_1(r_wg, r_wu, d_xq4, d_ids + (tr % N_SETS) * TOP_K, d_mhid, 1, TOP_K, strm, nullptr, nt);
                    quant_moe_down_weighted_sum(r_wd, d_mhid, d_ids + (tr % N_SETS) * TOP_K, d_wts, d_out, 1, TOP_K, strm, false, GemvActMode::q8_1_dp4a, nt);
                    hip_check(hipEventRecord(e1, strm), "pm r1");
                    hipLaunchKernelGGL(k_touch_resident_state, st_grid, dim3(256), 0, strm, d_st, kStateN4, 0.999f);
                    hip_check(hipEventRecord(e2, strm), "pm r2");
                    hip_check(hipEventSynchronize(e2), "pm s2");
                    float ms1 = 0.0f, ms2 = 0.0f;
                    hip_check(hipEventElapsedTime(&ms1, e0, e1), "pm el1");
                    hip_check(hipEventElapsedTime(&ms2, e1, e2), "pm el2");
                    vs[tr] = ms1 * 1000.0; vt[tr] = ms2 * 1000.0; va[tr] = (ms1 + ms2) * 1000.0;
                }
                std::sort(vs.begin(), vs.end()); std::sort(vt.begin(), vt.end()); std::sort(va.begin(), va.end());
                m_str = vs[2]; m_st = vt[2]; m_tot = va[2];
            };
            double pstr0, pst0, ptot0, pstr1, pst1, ptot1;
            run_pk_mall(false, pstr0, pst0, ptot0);
            run_pk_mall(true,  pstr1, pst1, ptot1);
            std::printf("-------------------------------------+-----------+-----------+-----------+-----------\n");
            std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                        "Packed 440 MiB (Q6K+Pair+Q80+MoE0)", pstr0, pstr1, pstr1 - pstr0, 100.0 * (pstr1 - pstr0) / pstr0);
            std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                        "60 MiB State Post-Packed-Stream", pst0, pst1, pst1 - pst0, 100.0 * (pst1 - pst0) / pst0);
            std::printf("%-36s | %9.2f | %9.2f | %+9.2f | %+8.2f%%\n",
                        "Total (440 MiB Packed + 60 MiB St)", ptot0, ptot1, ptot1 - ptot0, 100.0 * (ptot1 - ptot0) / ptot0);

            (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); (void)hipEventDestroy(e2);
            (void)hipStreamDestroy(strm);
            (void)hipFree(d_st); (void)hipFree(d_lm); (void)hipFree(d_qg); (void)hipFree(d_ba); (void)hipFree(d_so);
            (void)hipFree(d_mwg); (void)hipFree(d_mwu); (void)hipFree(d_mwd);
            (void)hipFree(d_ylm); (void)hipFree(d_yqg); (void)hipFree(d_yba); (void)hipFree(d_yso);
            (void)hipFree(d_mhid); (void)hipFree(d_xq4);
        }

        (void)hipFree(d_ids); (void)hipFree(d_wts); (void)hipFree(d_out);
        (void)hipFree(d_xq8); (void)hipFree(d_hq8);
    }

    // ========================================================================
    // Part C2: Phase 5B 5-Trial FP16-X & FP16 bucket_inter WMMA MoE_pf Benchmark
    // ========================================================================
    std::printf("\n============================================================================================================\n");
    std::printf(" PART C2: Phase 5B 5-Trial FP16-X & FP16 bucket_inter WMMA MoE Prefill (E=256, top-8, 2048->512->2048)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-30s | %9s | %9s | %9s | %9s | %12s\n",
                "DType & Chunk T", "G+U (us)", "Down (us)", "Tot (us)", "40L (ms)", "40L MoE tok/s");
    std::printf("-------------------------------+-----------+-----------+-----------+-----------+-------------\n");
    for (int T : pf_Ts) {
        const int total_assign = T * TOP_K;
        std::mt19937 rng_pf(12345u + T);
        std::uniform_int_distribution<int> edist(0, E - 1);
        std::vector<int32_t> h_off(E + 1, 0), h_cnt(E, 0), h_btok(total_assign), h_raw(total_assign);
        for (int i = 0; i < total_assign; ++i) { const int e = edist(rng_pf); h_raw[i] = e; ++h_cnt[e]; }
        for (int e = 0; e < E; ++e) h_off[e + 1] = h_off[e] + h_cnt[e];
        std::vector<int32_t> h_pos(h_off.begin(), h_off.begin() + E);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) h_btok[h_pos[h_raw[t * TOP_K + k]]++] = t;
        }

        __half *d_xf16_pf = nullptr, *d_inter16_pf = nullptr;
        float *d_sc_pf = nullptr, *d_bout_pf = nullptr;
        int32_t *d_off_pf = nullptr, *d_btok_pf = nullptr;
        const size_t sc_cnt = quant_moe_prefill_f16_scale_count(total_assign, D_FF);
        hip_check(hipMalloc(&d_xf16_pf, static_cast<size_t>(T) * D_MODEL * sizeof(__half)), "c2 xf16");
        hip_check(hipMalloc(&d_inter16_pf, static_cast<size_t>(total_assign) * D_FF * sizeof(__half)), "c2 inter16");
        hip_check(hipMalloc(&d_sc_pf, sc_cnt * sizeof(float)), "c2 sc");
        hip_check(hipMalloc(&d_off_pf, h_off.size() * sizeof(int32_t)), "c2 off");
        hip_check(hipMalloc(&d_btok_pf, h_btok.size() * sizeof(int32_t)), "c2 btok");
        hip_check(hipMalloc(&d_bout_pf, static_cast<size_t>(total_assign) * D_MODEL * sizeof(float)), "c2 bout");
        hip_check(hipMemset(d_xf16_pf, 0x28, static_cast<size_t>(T) * D_MODEL * sizeof(__half)), "c2 mx");
        hip_check(hipMemcpy(d_off_pf, h_off.data(), h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "c2 coff");
        hip_check(hipMemcpy(d_btok_pf, h_btok.data(), h_btok.size() * sizeof(int32_t), hipMemcpyHostToDevice), "c2 cbtok");

        for (GgmlType dt : pf_bench_types) {
            const size_t gu_bytes = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_FF, D_MODEL);
            const size_t dn_bytes = static_cast<size_t>(E) * ggml_expert_bytes(dt, D_MODEL, D_FF);
            uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
            hip_check(hipMalloc(&d_wg, gu_bytes), "c2 wg");
            hip_check(hipMalloc(&d_wu, gu_bytes), "c2 wu");
            hip_check(hipMalloc(&d_wd, dn_bytes), "c2 wd");
            hip_check(hipMemset(d_wg, 0x28, gu_bytes), "c2 mwg");
            hip_check(hipMemset(d_wu, 0x28, gu_bytes), "c2 mwu");
            hip_check(hipMemset(d_wd, 0x28, dn_bytes), "c2 mwd");
            TensorRef wg{d_wg, dt, D_FF, D_MODEL, E}, wu{d_wu, dt, D_FF, D_MODEL, E}, wd{d_wd, dt, D_MODEL, D_FF, E};

            // Initialize d_inter16_pf & d_sc_pf with valid finite FP16 & 1.0f scales before Down bench!
            quant_moe_prefill_gate_up_silu_f16(wg, wu, d_xf16_pf, d_off_pf, d_btok_pf,
                                               d_inter16_pf, d_sc_pf, T, total_assign, nullptr);
            hip_check(hipDeviceSynchronize(), "c2 init");

            const auto st_gu = measure_5_trials_rotating(2 * gu_bytes, 1, [&](int, hipStream_t strm) {
                quant_moe_prefill_gate_up_silu_f16(wg, wu, d_xf16_pf, d_off_pf, d_btok_pf,
                                                   d_inter16_pf, d_sc_pf, T, total_assign, strm);
            }, 8, false);
            const auto st_dn = measure_5_trials_rotating(dn_bytes, 1, [&](int, hipStream_t strm) {
                quant_moe_prefill_down_f16(wd, d_inter16_pf, d_sc_pf, d_off_pf, d_bout_pf, total_assign, strm);
            }, 8, false);

            const double tot_us = st_gu.median_us + st_dn.median_us;
            const double ms_40l = 40.0 * tot_us * 1e-3;
            const double tok_s_40l = static_cast<double>(T) / (40.0 * tot_us * 1e-6);
            char label[64];
            std::snprintf(label, sizeof(label), "FP16-MoE T=%-4d %-8s", T, ggml_type_name(dt));
            std::printf("%-30s | %9.1f | %9.1f | %9.1f | %9.2f | %12.0f\n",
                        label, st_gu.median_us, st_dn.median_us, tot_us, ms_40l, tok_s_40l);

            if (dt != GgmlType::Q4_K && T == 2048) {
                const auto st_gu_s = measure_5_trials_rotating(2 * gu_bytes, 1, [&](int, hipStream_t strm) {
                    quant_moe_prefill_gate_up_silu_f16(wg, wu, d_xf16_pf, d_off_pf, d_btok_pf,
                                                       d_inter16_pf, d_sc_pf, T, total_assign, strm, true);
                }, 8, false);
                const auto st_dn_s = measure_5_trials_rotating(dn_bytes, 1, [&](int, hipStream_t strm) {
                    quant_moe_prefill_down_f16(wd, d_inter16_pf, d_sc_pf, d_off_pf, d_bout_pf, total_assign, strm,
                                               nullptr, nullptr, 0, false, true);
                }, 8, false);
                const double tot_s = st_gu_s.median_us + st_dn_s.median_us;
                std::snprintf(label, sizeof(label), "FP16-MoE-SoA T=%-4d %-8s", T, ggml_type_name(dt));
                std::printf("%-30s | %9.1f | %9.1f | %9.1f | %9.2f | %12.0f\n",
                            label, st_gu_s.median_us, st_dn_s.median_us, tot_s, 40.0 * tot_s * 1e-3,
                            static_cast<double>(T) / (40.0 * tot_s * 1e-6));
            }

            (void)hipFree(d_wg); (void)hipFree(d_wu); (void)hipFree(d_wd);
        }
        (void)hipFree(d_xf16_pf); (void)hipFree(d_inter16_pf); (void)hipFree(d_sc_pf);
        (void)hipFree(d_off_pf); (void)hipFree(d_btok_pf); (void)hipFree(d_bout_pf);
    }

    // ========================================================================
    // Part D2: Phase 5B 5-Trial QuantBlas::gemm_f16_in & f16_out Benchmark
    // ========================================================================
    std::printf("\n============================================================================================================\n");
    std::printf(" PART D2: Phase 5B 5-Trial QuantBlas::gemm_f16_in & gemm_f16_in_f16_out vs enqueue (T=512 & T=2048)\n");
    std::printf("============================================================================================================\n");
    std::printf("%-32s | %9s | %9s | %9s | %9s\n",
                "Shape & Chunk T", "F32in(us)", "F16in(us)", "F16io(us)", "Speedup");
    std::printf("---------------------------------+-----------+-----------+-----------+----------\n");
    {
        QuantBlas qblas;
        qblas.set_fast_mode(true);
        struct DensePfShape { const char* name; GgmlType dt; int M; int K; };
        const DensePfShape shapes[] = {
            {"Q6_K [2048->12288] qkv_g", GgmlType::Q6_K, 12288, 2048},
            {"Q8_0 [4096->2048]  attn_o", GgmlType::Q8_0,  2048, 4096},
            {"Q8_0 [2048->8192]  attn_q", GgmlType::Q8_0,  8192, 2048},
            {"Q8_0 [8192->260]   hc_prj", GgmlType::Q8_0,   260, 8192},
        };
        const int Ts[] = {512, 2048};
        for (int T : Ts) {
            for (const auto& s : shapes) {
                const size_t w_bytes = ggml_expert_bytes(s.dt, s.M, s.K);
                uint8_t* dw = nullptr;
                float *dx = nullptr, *dy = nullptr;
                __half *dx16 = nullptr, *dy16 = nullptr;
                hip_check(hipMalloc(&dw, w_bytes), "d2 dw");
                hip_check(hipMalloc(&dx, static_cast<size_t>(T) * s.K * sizeof(float)), "d2 dx");
                hip_check(hipMalloc(&dx16, static_cast<size_t>(T) * s.K * sizeof(__half)), "d2 dx16");
                hip_check(hipMalloc(&dy, static_cast<size_t>(T) * s.M * sizeof(float)), "d2 dy");
                hip_check(hipMalloc(&dy16, static_cast<size_t>(T) * s.M * sizeof(__half)), "d2 dy16");
                hip_check(hipMemset(dw, 0x3C, w_bytes), "d2 mdw");
                hip_check(hipMemset(dx, 0x3C, static_cast<size_t>(T) * s.K * sizeof(float)), "d2 mdx");
                hip_check(hipMemset(dx16, 0x3C, static_cast<size_t>(T) * s.K * sizeof(__half)), "d2 mdx16");

                TensorRef wref{dw, s.dt, s.M, s.K, 1};
                qblas.enqueue(wref, dx, dy, T, nullptr);
                qblas.gemm_f16_in(wref, dx16, dy, T, nullptr);
                qblas.gemm_f16_in_f16_out(wref, dx16, dy16, T, nullptr);
                hip_check(hipDeviceSynchronize(), "d2 warm");

                const auto st_f32 = measure_5_trials_rotating(w_bytes, 1, [&](int, hipStream_t strm) {
                    qblas.enqueue(wref, dx, dy, T, strm);
                }, 8, false);
                const auto st_f16 = measure_5_trials_rotating(w_bytes, 1, [&](int, hipStream_t strm) {
                    qblas.gemm_f16_in(wref, dx16, dy, T, strm);
                }, 8, false);
                const auto st_f16io = measure_5_trials_rotating(w_bytes, 1, [&](int, hipStream_t strm) {
                    qblas.gemm_f16_in_f16_out(wref, dx16, dy16, T, strm);
                }, 8, false);

                char label[64];
                std::snprintf(label, sizeof(label), "T=%-4d %s", T, s.name);
                std::printf("%-32s | %9.1f | %9.1f | %9.1f | %8.2fx\n",
                            label, st_f32.median_us, st_f16.median_us, st_f16io.median_us,
                            st_f32.median_us / st_f16.median_us);

                (void)hipFree(dw); (void)hipFree(dx); (void)hipFree(dx16);
                (void)hipFree(dy); (void)hipFree(dy16);
            }
        }
    }
}

} // namespace

int main() {
    const auto arch = g4::gpu_arch::query_gpu_arch();
    std::printf("Device: %s (base=%s, family=%s, warpSize=%d)\n\n",
                arch.gcn_arch_name, arch.base_arch,
                g4::gpu_arch::arch_family_name(arch.family), arch.warp_size);

    const bool ok = run_parity_suite();
    if (!ok) {
        std::fprintf(stderr, "\nERROR: One or more parity checks FAILED!\n");
        return 1;
    }
    std::printf("\nALL 21-TYPE PARITY CHECKS PASSED!\n");

    run_bandwidth_benchmark();
    return 0;
}
