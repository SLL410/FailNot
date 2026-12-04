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
    bench_gemv("Q6_K  [2048 -> 12288]  (qkv_gate)", GgmlType::Q6_K, 2048, 12288, true);
    bench_gemv("Q6_K  [2048 -> 248320] (lm_head)",  GgmlType::Q6_K, 2048, 248320, true);
    bench_gemv("Q8_0  [2048 -> 184320] (roofline)", GgmlType::Q8_0, 2048, 184320, true);
    bench_gemv("Q8_0  [2048 -> 8192]   (attn_q)",   GgmlType::Q8_0, 2048, 8192, true);
    bench_gemv("Q8_0  [4096 -> 2048]   (ssm_out)",  GgmlType::Q8_0, 4096, 2048, true);
    bench_gemv("Q8_0  [8192 -> 260]    (hc_proj)",  GgmlType::Q8_0, 8192, 260, true);
    bench_gemv("Q8_0  [256  -> 8192]   (hc_up)",    GgmlType::Q8_0, 256,  8192, true);
    bench_gemv("Q8_0  [2048 -> 512]    (shexp_gu)", GgmlType::Q8_0, 2048, 512, true);
    bench_gemv("Q8_0  [512  -> 2048]   (shexp_dn)", GgmlType::Q8_0, 512,  2048, true);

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
    hip_check(hipMalloc(&d_ids_all, h_ids_all.size() * sizeof(int32_t)), "moe d_ids");
    hip_check(hipMalloc(&d_wts, sizeof(h_wts)), "moe d_wts");
    hip_check(hipMalloc(&d_x, D_MODEL * sizeof(float)), "moe d_x");
    hip_check(hipMalloc(&d_hid, TOP_K * D_FF * sizeof(float)), "moe d_hid");
    hip_check(hipMalloc(&d_out, D_MODEL * sizeof(float)), "moe d_out");
    hip_check(hipMemcpy(d_ids_all, h_ids_all.data(), h_ids_all.size() * sizeof(int32_t), hipMemcpyHostToDevice), "moe cpy ids");
    hip_check(hipMemcpy(d_wts, h_wts, sizeof(h_wts), hipMemcpyHostToDevice), "moe cpy wts");
    hip_check(hipMemset(d_x, 0x3C, D_MODEL * sizeof(float)), "moe memset x");
    hip_check(hipMemset(d_hid, 0x3C, TOP_K * D_FF * sizeof(float)), "moe memset hid");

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

        char label_gu[64], label_dn[64];
        std::snprintf(label_gu, sizeof(label_gu), "MoE-8 %-7s gate+up [2048->512]", ggml_type_name(dt));
        std::snprintf(label_dn, sizeof(label_dn), "MoE-8 %-7s down    [512->2048]", ggml_type_name(dt));

        const auto st_gu = measure_5_trials_rotating(gu_active, N_SETS, [&](int s, hipStream_t strm) {
            quant_moe_gate_up_silu(wg, wu, d_x, d_ids_all + s * TOP_K, d_hid, 1, TOP_K, strm, GemvActMode::q8_1_dp4a);
        }, 64, true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label_gu, double(gu_active) / (1024.0 * 1024.0),
                    st_gu.median_us, st_gu.min_us, st_gu.max_us, st_gu.eff_gbs_median);

        const auto st_dn = measure_5_trials_rotating(dn_active, N_SETS * dn_copies, [&](int s, hipStream_t strm) {
            const int copy_idx = (s / N_SETS) % dn_copies;
            const int set_idx = s % N_SETS;
            TensorRef wd{d_wd + static_cast<size_t>(copy_idx) * dn_total, dt, D_MODEL, D_FF, E};
            quant_moe_down_weighted_sum(wd, d_hid, d_ids_all + set_idx * TOP_K, d_wts, d_out, 1, TOP_K, strm, false, GemvActMode::q8_1_dp4a);
        }, 64, true);
        std::printf("%-36s | %9.2f | %9.2f | %9.2f | %9.2f | %8.1f\n",
                    label_dn, double(dn_active) / (1024.0 * 1024.0),
                    st_dn.median_us, st_dn.min_us, st_dn.max_us, st_dn.eff_gbs_median);

        (void)hipFree(d_wg);
        (void)hipFree(d_wu);
        (void)hipFree(d_wd);
    }

    (void)hipFree(d_ids_all);
    (void)hipFree(d_wts);
    (void)hipFree(d_x);
    (void)hipFree(d_hid);
    (void)hipFree(d_out);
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
