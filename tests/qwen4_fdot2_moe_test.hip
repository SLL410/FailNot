// Comprehensive unit test, bit-exactness verifier, and 5-trial DRAM-cold benchmark
// for MoE v_dot2_f32_f16 (f16_fdot2) Decode & GPU-Bucketed Verify HIP kernels.
//
// Covers all 8 active Qwen4 quant dtypes (IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q4_K,
// Q5_K, Q6_K, Q8_0) in packed and SoA layouts across B in {1, 2, 4, 8, 16}.

#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/gemv_f16.hpp"
#include "g4/quant/gemv_f16_moe.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/soa_repack.hpp"
#include "g4/quant/types.hpp"
#include "qwen4_35b_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g4::quant;
using namespace g4::qwen4;

namespace {

void check_hip(hipError_t err, const char* ctx) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(err));
    }
}

float host_fp16_to_f32(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(static_cast<__half>(r));
}

uint16_t host_f32_to_fp16_bits(float f) {
    const __half h = __float2half_rn(f);
    const __half_raw r = static_cast<__half_raw>(h);
    return r.x;
}

double host_round_f16_to_f64(float x) {
    return static_cast<double>(host_fp16_to_f32(host_f32_to_fp16_bits(x)));
}

void host_cast_f32_to_f16(const std::vector<float>& src, std::vector<__half>& dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = __float2half_rn(src[i]);
    }
}

// ============================================================================
// Exact Host FP64 Dequantizer for All 8 Supported Qwen4 Quant Dtypes
// ============================================================================
void dequant_row_f64(GgmlType dtype, const uint8_t* rp, int cols, std::vector<double>& out) {
    out.resize(static_cast<size_t>(cols));
    if (dtype == GgmlType::Q8_0) {
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const auto* blk = reinterpret_cast<const BlockQ8_0*>(rp) + b;
            const double d = host_fp16_to_f32(blk->d);
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * static_cast<double>(blk->qs[i]);
        }
    } else if (dtype == GgmlType::IQ4_NL) {
        const int8_t* lut = host_kvalues_iq4nl();
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const auto* blk = reinterpret_cast<const BlockIQ4_NL*>(rp) + b;
            const double d = host_fp16_to_f32(blk->d);
            for (int j = 0; j < 16; ++j) {
                out[b * 32 + j]      = d * static_cast<double>(lut[blk->qs[j] & 0x0Fu]);
                out[b * 32 + j + 16] = d * static_cast<double>(lut[blk->qs[j] >> 4]);
            }
        }
    } else if (dtype == GgmlType::Q4_K) {
        const int nsb = cols / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const auto* blk = reinterpret_cast<const BlockQ4_K*>(rp) + sb;
            const double d = host_fp16_to_f32(blk->d);
            const double dmin = host_fp16_to_f32(blk->dmin);
            auto get_sc_m = [&](int j, uint8_t& sc, uint8_t& m) {
                if (j < 4) {
                    sc = blk->scales[j] & 63u;
                    m  = blk->scales[j + 4] & 63u;
                } else {
                    sc = static_cast<uint8_t>((blk->scales[j + 4] & 0x0Fu) | ((blk->scales[j - 4] >> 6) << 4));
                    m  = static_cast<uint8_t>((blk->scales[j + 4] >> 4)    | ((blk->scales[j]     >> 6) << 4));
                }
            };
            double* y = out.data() + sb * 256;
            const uint8_t* q = blk->qs;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc0, m0, sc1, m1;
                get_sc_m(is + 0, sc0, m0);
                get_sc_m(is + 1, sc1, m1);
                const double d1 = d * sc0, m1v = dmin * m0;
                const double d2 = d * sc1, m2v = dmin * m1;
                for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (q[l] & 0x0Fu) - m1v;
                for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4)    - m2v;
                q += 32;
                is += 2;
            }
        }
    } else if (dtype == GgmlType::Q5_K) {
        const int nsb = cols / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const auto* blk = reinterpret_cast<const BlockQ5_K*>(rp) + sb;
            const double d = host_fp16_to_f32(blk->d);
            const double dmin = host_fp16_to_f32(blk->dmin);
            auto get_sc_m = [&](int j, uint8_t& sc, uint8_t& m) {
                if (j < 4) {
                    sc = blk->scales[j] & 63u;
                    m  = blk->scales[j + 4] & 63u;
                } else {
                    sc = static_cast<uint8_t>((blk->scales[j + 4] & 0x0Fu) | ((blk->scales[j - 4] >> 6) << 4));
                    m  = static_cast<uint8_t>((blk->scales[j + 4] >> 4)    | ((blk->scales[j]     >> 6) << 4));
                }
            };
            double* y = out.data() + sb * 256;
            const uint8_t* ql = blk->qs;
            const uint8_t* qh = blk->qh;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc0, m0, sc1, m1;
                get_sc_m(is + 0, sc0, m0);
                get_sc_m(is + 1, sc1, m1);
                const double d1 = d * sc0, m1v = dmin * m0;
                const double d2 = d * sc1, m2v = dmin * m1;
                for (int l = 0; l < 32; ++l) {
                    const int q = (ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                    y[j + l] = d1 * q - m1v;
                }
                for (int l = 0; l < 32; ++l) {
                    const int q = (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                    y[j + 32 + l] = d2 * q - m2v;
                }
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if (dtype == GgmlType::Q6_K) {
        const int nsb = cols / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const auto* blk = reinterpret_cast<const BlockQ6_K*>(rp) + sb;
            const double d = host_fp16_to_f32(blk->d);
            const uint8_t* ql = blk->ql;
            const uint8_t* qh = blk->qh;
            const int8_t* sc = blk->scales;
            double* y = out.data() + sb * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu)  | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[l + 0] >> 4)     | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0]  = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
    } else if (dtype == GgmlType::IQ4_XS) {
        const int8_t* lut = host_kvalues_iq4nl();
        const int nsb = cols / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const auto* blk = reinterpret_cast<const BlockIQ4_XS*>(rp) + sb;
            const double d = host_fp16_to_f32(blk->d);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                               (((blk->scales_h >> (2 * ib)) & 3u) << 4);
                const double dl = d * static_cast<double>(ls - 32);
                const uint8_t* q = blk->qs + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    out[sb * 256 + ib * 32 + j]      = dl * lut[q[j] & 0x0Fu];
                    out[sb * 256 + ib * 32 + j + 16] = dl * lut[q[j] >> 4];
                }
            }
        }
    } else if (dtype == GgmlType::IQ3_XXS) {
        const uint32_t* grid = host_iq3xxs_grid();
        const uint8_t* signs_tbl = host_ksigns_iq2xs();
        const uint8_t* mask_tbl  = host_kmask_iq2xs();
        const int nsb = cols / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const auto* blk = reinterpret_cast<const BlockIQ3_XXS*>(rp) + sb;
            const double d = host_fp16_to_f32(blk->d);
            const uint8_t* q3 = blk->qs;
            const uint8_t* scales_and_signs = blk->qs + 64;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32;
                std::memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
                const double db = d * (0.5 + static_cast<double>(aux32 >> 28)) * 0.5;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = signs_tbl[(aux32 >> (7 * l)) & 127u];
                    const uint32_t g1 = grid[q3[8 * ib32 + 2 * l + 0]];
                    const uint32_t g2 = grid[q3[8 * ib32 + 2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                        const int v2 = static_cast<int>((g2 >> (8 * j)) & 0xFFu);
                        out[sb * 256 + ib32 * 32 + 8 * l + j]     = db * v1 * ((signs & mask_tbl[j])     ? -1.0 : 1.0);
                        out[sb * 256 + ib32 * 32 + 8 * l + j + 4] = db * v2 * ((signs & mask_tbl[j + 4]) ? -1.0 : 1.0);
                    }
                }
            }
        }
    } else if (dtype == GgmlType::IQ3_S) {
        const uint32_t* grid = host_iq3s_grid();
        const uint8_t* mask_tbl = host_kmask_iq2xs();
        const int nsb = cols / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const auto* blk = reinterpret_cast<const BlockIQ3_S*>(rp) + sb;
            const double d = host_fp16_to_f32(blk->d);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t sc = blk->scales[ib32 / 2];
                const int ls = (ib32 & 1) ? (sc >> 4) : (sc & 0x0Fu);
                const double db = d * static_cast<double>(1 + 2 * ls);
                const uint8_t qh = blk->qh[ib32];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx1 = static_cast<uint32_t>(blk->qs[8 * ib32 + 2 * l + 0]) |
                                          ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x100u);
                    const uint32_t idx2 = static_cast<uint32_t>(blk->qs[8 * ib32 + 2 * l + 1]) |
                                          ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 0x100u);
                    const uint8_t signs = blk->signs[4 * ib32 + l];
                    const uint32_t g1 = grid[idx1];
                    const uint32_t g2 = grid[idx2];
                    for (int j = 0; j < 4; ++j) {
                        const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                        const int v2 = static_cast<int>((g2 >> (8 * j)) & 0xFFu);
                        out[sb * 256 + ib32 * 32 + 8 * l + j]     = db * v1 * ((signs & mask_tbl[j])     ? -1.0 : 1.0);
                        out[sb * 256 + ib32 * 32 + 8 * l + j + 4] = db * v2 * ((signs & mask_tbl[j + 4]) ? -1.0 : 1.0);
                    }
                }
            }
        }
    } else {
        throw std::invalid_argument("dequant_row_f64: unsupported dtype");
    }
}

void fill_random_quant_weights(GgmlType dtype, std::vector<uint8_t>& buf, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (auto& b : buf) b = static_cast<uint8_t>(byte_dist(rng));

    // Realistic Qwen4 weight magnitudes ~O(0.01..0.05) to keep SiLU*up well within FP16 range.
    float s_lo = 1.0e-4f, s_hi = 4.0e-4f;
    if (dtype == GgmlType::IQ4_XS)       { s_lo = 1.0e-5f; s_hi = 3.0e-5f; }
    else if (dtype == GgmlType::IQ4_NL)  { s_lo = 1.0e-4f; s_hi = 4.0e-4f; }
    else if (dtype == GgmlType::IQ3_XXS) { s_lo = 3.0e-4f; s_hi = 1.2e-3f; }
    else if (dtype == GgmlType::IQ3_S)   { s_lo = 5.0e-5f; s_hi = 2.0e-4f; }
    else if (dtype == GgmlType::Q4_K)    { s_lo = 2.0e-4f; s_hi = 6.0e-4f; }
    else if (dtype == GgmlType::Q5_K)    { s_lo = 1.5e-4f; s_hi = 5.0e-4f; }
    else if (dtype == GgmlType::Q6_K)    { s_lo = 1.0e-4f; s_hi = 3.0e-4f; }
    else if (dtype == GgmlType::Q8_0)    { s_lo = 2.0e-4f; s_hi = 7.0e-4f; }

    std::uniform_real_distribution<float> scale_dist(s_lo, s_hi);
    const auto tr = ggml_type_traits(dtype);
    const size_t nblk = buf.size() / static_cast<size_t>(tr.block_bytes);
    for (size_t i = 0; i < nblk; ++i) {
        uint8_t* bp = buf.data() + i * static_cast<size_t>(tr.block_bytes);
        const uint16_t d = host_f32_to_fp16_bits(scale_dist(rng));
        const uint16_t dm = host_f32_to_fp16_bits(scale_dist(rng) * 0.5f);
        if (dtype == GgmlType::Q8_0 || dtype == GgmlType::IQ4_XS ||
            dtype == GgmlType::IQ4_NL || dtype == GgmlType::IQ3_XXS || dtype == GgmlType::IQ3_S) {
            std::memcpy(bp, &d, 2);
        } else if (dtype == GgmlType::Q6_K) {
            std::memcpy(bp + 208, &d, 2);
            for (int k = 0; k < 16; ++k) {
                bp[192 + k] = static_cast<uint8_t>(static_cast<int8_t>((byte_dist(rng) % 63) - 31));
            }
        } else if (dtype == GgmlType::Q4_K || dtype == GgmlType::Q5_K) {
            std::memcpy(bp, &d, 2);
            std::memcpy(bp + 2, &dm, 2);
        }
    }
}

bool dtype_supports_soa(GgmlType t) {
    return t == GgmlType::IQ3_XXS || t == GgmlType::IQ3_S || t == GgmlType::IQ4_XS ||
           t == GgmlType::Q6_K || t == GgmlType::Q8_0;
}

struct DtypeLayoutCase {
    GgmlType dtype;
    bool use_soa;
};

std::vector<DtypeLayoutCase> all_dtype_layout_cases() {
    std::vector<DtypeLayoutCase> v;
    const GgmlType types[8] = {
        GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::IQ4_NL,
        GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0
    };
    for (GgmlType t : types) {
        v.push_back({t, false});
        if (dtype_supports_soa(t)) v.push_back({t, true});
    }
    return v;
}

// ============================================================================
// Test 1 & Test 2: FP64 Parity + 0.0e+00 B=1 Decode vs B=4/8/16 Verify Parity
// ============================================================================
void run_parity_and_bitexact_tests(hipStream_t stream) {
    std::cout << "=== Test 1 & 2: All 8 Dtypes (Packed + SoA) FP64 Parity & 0.0e+00 B=1==Verify Parity ===\n";
    constexpr int kExperts = 256;
    constexpr int kDModel  = 2048;
    constexpr int kDFf     = 512;
    constexpr int kTopK    = 8;
    constexpr int kMaxB    = 16;

    std::mt19937 rng(20261206u);
    std::normal_distribution<float> x_dist(0.0f, 0.45f);
    std::vector<float> h_x_f32(static_cast<size_t>(kMaxB) * kDModel);
    for (auto& v : h_x_f32) v = x_dist(rng);
    std::vector<__half> h_x_f16;
    host_cast_f32_to_f16(h_x_f32, h_x_f16);

    // Construct realistic routing for B=16 with intentional hot-expert collisions (buckets of size 1, 2, 3, 4, 5, 6+)
    // AND unique experts (so all t_cur branches 1, 2, 3..4, 5..8 are exercised!).
    std::vector<int32_t> h_eids(static_cast<size_t>(kMaxB) * kTopK);
    std::vector<float> h_ewts(static_cast<size_t>(kMaxB) * kTopK);
    for (int b = 0; b < kMaxB; ++b) {
        // Slot 0: shared across all 16 tokens (bucket size 16 -> exercises MaxTile=8 / multiple tiles!)
        // Slot 1: shared across 5 tokens (bucket size 5)
        // Slot 2: shared across 3 tokens (bucket size 3)
        // Slot 3: shared across 2 tokens (bucket size 2)
        // Slots 4..7: distinct per token (bucket size 1)
        h_eids[b * kTopK + 0] = 7;
        h_eids[b * kTopK + 1] = 20 + (b / 5);
        h_eids[b * kTopK + 2] = 40 + (b / 3);
        h_eids[b * kTopK + 3] = 60 + (b / 2);
        h_eids[b * kTopK + 4] = 80 + b;
        h_eids[b * kTopK + 5] = 112 + b;
        h_eids[b * kTopK + 6] = 144 + b;
        h_eids[b * kTopK + 7] = 176 + b;
        float wsum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            const float w = 0.05f + 0.03f * static_cast<float>((b * 3 + k * 5) % 11);
            h_ewts[b * kTopK + k] = w;
            wsum += w;
        }
        for (int k = 0; k < kTopK; ++k) h_ewts[b * kTopK + k] /= wsum;
    }

    __half *d_x_f16 = nullptr, *d_inter_dec_f16 = nullptr, *d_inter_ver_f16 = nullptr;
    float *d_inter_dec_f32 = nullptr, *d_inter_ver_f32 = nullptr;
    float *d_out_dec = nullptr, *d_out_ver_bucket = nullptr, *d_out_ver = nullptr;
    int32_t *d_eids = nullptr, *d_offsets = nullptr, *d_sorted_tok = nullptr, *d_slot_to_sorted = nullptr;
    int32_t *d_active_exp = nullptr, *d_num_active = nullptr;
    float *d_ewts = nullptr, *d_sorted_wts = nullptr;

    check_hip(hipMalloc(&d_x_f16, h_x_f16.size() * sizeof(__half)), "m x16");
    check_hip(hipMemcpy(d_x_f16, h_x_f16.data(), h_x_f16.size() * sizeof(__half), hipMemcpyHostToDevice), "cp x16");
    check_hip(hipMalloc(&d_eids, h_eids.size() * sizeof(int32_t)), "m eids");
    check_hip(hipMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp eids");
    check_hip(hipMalloc(&d_ewts, h_ewts.size() * sizeof(float)), "m ewts");
    check_hip(hipMemcpy(d_ewts, h_ewts.data(), h_ewts.size() * sizeof(float), hipMemcpyHostToDevice), "cp ewts");
    check_hip(hipMalloc(&d_inter_dec_f32, static_cast<size_t>(kMaxB) * kTopK * kDFf * sizeof(float)), "m idf32");
    check_hip(hipMalloc(&d_inter_dec_f16, static_cast<size_t>(kMaxB) * kTopK * kDFf * sizeof(__half)), "m idf16");
    check_hip(hipMalloc(&d_inter_ver_f32, static_cast<size_t>(kMaxB) * kTopK * kDFf * sizeof(float)), "m ivf32");
    check_hip(hipMalloc(&d_inter_ver_f16, static_cast<size_t>(kMaxB) * kTopK * kDFf * sizeof(__half)), "m ivf16");
    check_hip(hipMalloc(&d_out_dec, static_cast<size_t>(kMaxB) * kDModel * sizeof(float)), "m odec");
    check_hip(hipMalloc(&d_out_ver_bucket, static_cast<size_t>(kMaxB) * kTopK * kDModel * sizeof(float)), "m ovb");
    check_hip(hipMalloc(&d_out_ver, static_cast<size_t>(kMaxB) * kDModel * sizeof(float)), "m over");
    check_hip(hipMalloc(&d_offsets, (kExperts + 1) * sizeof(int32_t)), "m off");
    check_hip(hipMalloc(&d_sorted_tok, static_cast<size_t>(kMaxB) * kTopK * sizeof(int32_t)), "m stok");
    check_hip(hipMalloc(&d_sorted_wts, static_cast<size_t>(kMaxB) * kTopK * sizeof(float)), "m swts");
    check_hip(hipMalloc(&d_slot_to_sorted, static_cast<size_t>(kMaxB) * kTopK * sizeof(int32_t)), "m s2s");
    check_hip(hipMalloc(&d_active_exp, kExperts * sizeof(int32_t)), "m aexp");
    check_hip(hipMalloc(&d_num_active, sizeof(int32_t)), "m nact");

    const auto cases = all_dtype_layout_cases();
    for (const auto& tc : cases) {
        const GgmlType dt = tc.dtype;
        const size_t gu_exp_bytes = ggml_expert_bytes(dt, kDFf, kDModel);
        const size_t dn_exp_bytes = ggml_expert_bytes(dt, kDModel, kDFf);
        const size_t gu_total = static_cast<size_t>(kExperts) * gu_exp_bytes;
        const size_t dn_total = static_cast<size_t>(kExperts) * dn_exp_bytes;

        std::vector<uint8_t> h_wg(gu_total), h_wu(gu_total), h_wd(dn_total);
        fill_random_quant_weights(dt, h_wg, 100u + static_cast<uint32_t>(dt) * 17u);
        fill_random_quant_weights(dt, h_wu, 200u + static_cast<uint32_t>(dt) * 17u);
        fill_random_quant_weights(dt, h_wd, 300u + static_cast<uint32_t>(dt) * 17u);

        void *d_wg_p = nullptr, *d_wu_p = nullptr, *d_wd_p = nullptr;
        void *d_wg_s = nullptr, *d_wu_s = nullptr, *d_wd_s = nullptr;
        check_hip(hipMalloc(&d_wg_p, gu_total), "m wgp");
        check_hip(hipMalloc(&d_wu_p, gu_total), "m wup");
        check_hip(hipMalloc(&d_wd_p, dn_total), "m wdp");
        check_hip(hipMemcpy(d_wg_p, h_wg.data(), gu_total, hipMemcpyHostToDevice), "cp wgp");
        check_hip(hipMemcpy(d_wu_p, h_wu.data(), gu_total, hipMemcpyHostToDevice), "cp wup");
        check_hip(hipMemcpy(d_wd_p, h_wd.data(), dn_total, hipMemcpyHostToDevice), "cp wdp");

        TensorRef wg{d_wg_p, dt, kDFf, kDModel, kExperts, false};
        TensorRef wu{d_wu_p, dt, kDFf, kDModel, kExperts, false};
        TensorRef wd{d_wd_p, dt, kDModel, kDFf, kExperts, false};

        if (tc.use_soa) {
            check_hip(hipMalloc(&d_wg_s, gu_total), "m wgs");
            check_hip(hipMalloc(&d_wu_s, gu_total), "m wus");
            check_hip(hipMalloc(&d_wd_s, dn_total), "m wds");
            repack_to_soa(wg, d_wg_s, stream);
            repack_to_soa(wu, d_wu_s, stream);
            repack_to_soa(wd, d_wd_s, stream);
            check_hip(hipStreamSynchronize(stream), "repack sync");
            wg = TensorRef{d_wg_s, dt, kDFf, kDModel, kExperts, true};
            wu = TensorRef{d_wu_s, dt, kDFf, kDModel, kExperts, true};
            wd = TensorRef{d_wd_s, dt, kDModel, kDFf, kExperts, true};
        }

        // Run B=1 decode for each individual token b in [0, 16) so we can check 0.0e+00 parity
        // against B=4, 8, 16 GPU-bucketed verify!
        std::vector<float> h_b1_inter_f32(static_cast<size_t>(kMaxB) * kTopK * kDFf);
        std::vector<uint16_t> h_b1_inter_f16_bits(static_cast<size_t>(kMaxB) * kTopK * kDFf);
        std::vector<float> h_b1_down(static_cast<size_t>(kMaxB) * kDModel);

        for (int b = 0; b < kMaxB; ++b) {
            const bool nt = ((b & 1) == 0); // exercise BOTH NT=true and NT=false!
            quant_moe_gate_up_silu_f16(
                wg, wu,
                d_x_f16 + static_cast<size_t>(b) * kDModel,
                d_eids + static_cast<size_t>(b) * kTopK,
                d_inter_dec_f32 + static_cast<size_t>(b) * kTopK * kDFf,
                1, kTopK, stream,
                d_inter_dec_f16 + static_cast<size_t>(b) * kTopK * kDFf,
                nt);
            quant_moe_down_weighted_sum_f16(
                wd,
                d_inter_dec_f16 + static_cast<size_t>(b) * kTopK * kDFf,
                d_eids + static_cast<size_t>(b) * kTopK,
                d_ewts + static_cast<size_t>(b) * kTopK,
                d_out_dec + static_cast<size_t>(b) * kDModel,
                1, kTopK, stream, false, nt);
        }
        check_hip(hipStreamSynchronize(stream), "b1 sync");
        check_hip(hipMemcpy(h_b1_inter_f32.data(), d_inter_dec_f32, h_b1_inter_f32.size() * sizeof(float), hipMemcpyDeviceToHost), "cp idf32");
        check_hip(hipMemcpy(h_b1_inter_f16_bits.data(), d_inter_dec_f16, h_b1_inter_f16_bits.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "cp idf16");
        check_hip(hipMemcpy(h_b1_down.data(), d_out_dec, h_b1_down.size() * sizeof(float), hipMemcpyDeviceToHost), "cp odec");

        // 1a. Verify fused out_f16_opt is bit-exact with __float2half_rn(out_f32)
        for (size_t i = 0; i < h_b1_inter_f32.size(); ++i) {
            if (h_b1_inter_f16_bits[i] != host_f32_to_fp16_bits(h_b1_inter_f32[i])) {
                throw std::runtime_error("out_f16_opt mismatch vs __float2half_rn(out_f32)");
            }
        }

        // 1b. Verify FP64 CPU reference parity (with FP16-rounded x_f16) on sampled rows of B=0,1
        double max_gu_err = 0.0;
        double max_dn_err = 0.0;
        std::vector<double> wg_row, wu_row, wd_row;
        const size_t gu_rs = ggml_row_bytes(dt, kDModel);
        const size_t dn_rs = ggml_row_bytes(dt, kDFf);
        for (int b = 0; b < 2; ++b) {
            for (int k = 0; k < kTopK; ++k) {
                const int e = h_eids[b * kTopK + k];
                for (int r = 0; r < kDFf; r += 32) {
                    dequant_row_f64(dt, h_wg.data() + static_cast<size_t>(e) * gu_exp_bytes + static_cast<size_t>(r) * gu_rs, kDModel, wg_row);
                    dequant_row_f64(dt, h_wu.data() + static_cast<size_t>(e) * gu_exp_bytes + static_cast<size_t>(r) * gu_rs, kDModel, wu_row);
                    double g = 0.0, u = 0.0;
                    for (int c = 0; c < kDModel; ++c) {
                        const double xh = host_round_f16_to_f64(h_x_f32[static_cast<size_t>(b) * kDModel + c]);
                        g += wg_row[c] * xh;
                        u += wu_row[c] * xh;
                    }
                    const double ref = (g / (1.0 + std::exp(-g))) * u;
                    const double got = static_cast<double>(h_b1_inter_f32[(static_cast<size_t>(b) * kTopK + k) * kDFf + r]);
                    max_gu_err = std::max(max_gu_err, std::abs(got - ref));
                }
            }
            for (int r = 0; r < kDModel; r += 64) {
                double ref_sum = 0.0;
                for (int k = 0; k < kTopK; ++k) {
                    const int e = h_eids[b * kTopK + k];
                    dequant_row_f64(dt, h_wd.data() + static_cast<size_t>(e) * dn_exp_bytes + static_cast<size_t>(r) * dn_rs, kDFf, wd_row);
                    double dot = 0.0;
                    for (int c = 0; c < kDFf; ++c) {
                        const double hh = static_cast<double>(host_fp16_to_f32(
                            h_b1_inter_f16_bits[(static_cast<size_t>(b) * kTopK + k) * kDFf + c]));
                        dot += wd_row[c] * hh;
                    }
                    ref_sum += static_cast<double>(h_ewts[b * kTopK + k]) * dot;
                }
                const double got = static_cast<double>(h_b1_down[static_cast<size_t>(b) * kDModel + r]);
                max_dn_err = std::max(max_dn_err, std::abs(got - ref_sum));
            }
        }
        if (max_gu_err >= 1e-4 || max_dn_err >= 1e-4) {
            throw std::runtime_error(std::string("FP64 parity failed for ") + ggml_type_name(dt) +
                                     (tc.use_soa ? "(SoA)" : "(packed)") +
                                     ": gu=" + std::to_string(max_gu_err) + " dn=" + std::to_string(max_dn_err));
        }

        // 2. Check batched decode (B=4,8,16) AND GPU-bucketed verify (B=2,4,8,16) == 0.0e+00 bit-exact vs B=1!
        const int test_batches[4] = {2, 4, 8, 16};
        for (int B : test_batches) {
            // 2a. Batched decode B>1 vs B=1
            quant_moe_gate_up_silu_f16(wg, wu, d_x_f16, d_eids, d_inter_ver_f32, B, kTopK, stream, d_inter_ver_f16, true);
            quant_moe_down_weighted_sum_f16(wd, d_inter_ver_f16, d_eids, d_ewts, d_out_ver, B, kTopK, stream, false, true);
            check_hip(hipStreamSynchronize(stream), "batched dec sync");
            std::vector<float> h_bd(static_cast<size_t>(B) * kDModel);
            check_hip(hipMemcpy(h_bd.data(), d_out_ver, h_bd.size() * sizeof(float), hipMemcpyDeviceToHost), "cp bd");
            for (size_t i = 0; i < h_bd.size(); ++i) {
                uint32_t a, bb;
                std::memcpy(&a, &h_bd[i], 4);
                std::memcpy(&bb, &h_b1_down[i], 4);
                if (a != bb) {
                    throw std::runtime_error("Batched decode != B=1 decode bit-exact!");
                }
            }

            // 2b. GPU-bucketed verify (exercise both max_active <= 128 AND max_active = 192 > 128 at B=16!)
            const int max_act = (B == 16) ? 192 : std::min(kExperts, B * kTopK);
            moe_build_buckets_gpu(d_eids, d_ewts, d_offsets, d_sorted_tok, d_sorted_wts,
                                  d_slot_to_sorted, B, kExperts, kTopK, stream,
                                  d_active_exp, d_num_active);
            quant_moe_verify_gate_up_silu_f16(wg, wu, d_x_f16, d_offsets, d_sorted_tok,
                                              d_active_exp, d_num_active,
                                              d_inter_ver_f32, max_act, stream,
                                              d_inter_ver_f16, true);
            quant_moe_verify_down_f16(wd, d_inter_ver_f16, d_offsets,
                                      d_active_exp, d_num_active,
                                      d_out_ver_bucket, max_act, stream, true);
            moe_gather_weighted_sum(d_out_ver_bucket, d_slot_to_sorted, d_ewts,
                                    d_out_ver, B, kTopK, kDModel, stream);
            check_hip(hipStreamSynchronize(stream), "verify sync");

            // Check 0.0e+00 bit-exact gate_up_silu (both f32 and f16) via slot_to_sorted!
            std::vector<int32_t> h_s2s(static_cast<size_t>(B) * kTopK);
            std::vector<float> h_vf32(static_cast<size_t>(B) * kTopK * kDFf);
            std::vector<uint16_t> h_vf16(static_cast<size_t>(B) * kTopK * kDFf);
            std::vector<float> h_vout(static_cast<size_t>(B) * kDModel);
            check_hip(hipMemcpy(h_s2s.data(), d_slot_to_sorted, h_s2s.size() * sizeof(int32_t), hipMemcpyDeviceToHost), "cp s2s");
            check_hip(hipMemcpy(h_vf32.data(), d_inter_ver_f32, h_vf32.size() * sizeof(float), hipMemcpyDeviceToHost), "cp vf32");
            check_hip(hipMemcpy(h_vf16.data(), d_inter_ver_f16, h_vf16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "cp vf16");
            check_hip(hipMemcpy(h_vout.data(), d_out_ver, h_vout.size() * sizeof(float), hipMemcpyDeviceToHost), "cp vout");

            for (int slot = 0; slot < B * kTopK; ++slot) {
                const int s = h_s2s[slot];
                for (int r = 0; r < kDFf; ++r) {
                    uint32_t b1_u, vf_u;
                    std::memcpy(&b1_u, &h_b1_inter_f32[static_cast<size_t>(slot) * kDFf + r], 4);
                    std::memcpy(&vf_u, &h_vf32[static_cast<size_t>(s) * kDFf + r], 4);
                    if (b1_u != vf_u ||
                        h_b1_inter_f16_bits[static_cast<size_t>(slot) * kDFf + r] != h_vf16[static_cast<size_t>(s) * kDFf + r]) {
                        throw std::runtime_error(std::string("gate_up verify != B=1 bit-exact for ") +
                                                 ggml_type_name(dt) + (tc.use_soa ? "(SoA)" : "(packed)") +
                                                 " B=" + std::to_string(B));
                    }
                }
            }
            for (size_t i = 0; i < h_vout.size(); ++i) {
                uint32_t b1_u, vo_u;
                std::memcpy(&b1_u, &h_b1_down[i], 4);
                std::memcpy(&vo_u, &h_vout[i], 4);
                if (b1_u != vo_u) {
                    throw std::runtime_error(std::string("down verify+gather != B=1 bit-exact for ") +
                                             ggml_type_name(dt) + (tc.use_soa ? "(SoA)" : "(packed)") +
                                             " B=" + std::to_string(B) +
                                             " diff=" + std::to_string(std::abs(h_b1_down[i] - h_vout[i])));
                }
            }
        }

        std::cout << "  PASS " << std::setw(8) << ggml_type_name(dt)
                  << (tc.use_soa ? " [SoA   ]" : " [packed]")
                  << "  fp64_gu=" << std::scientific << std::setprecision(2) << max_gu_err
                  << "  fp64_dn=" << max_dn_err
                  << "  B1==verify(B=2,4,8,16): 0.0e+00 BIT-EXACT\n";

        if (d_wg_s) check_hip(hipFree(d_wg_s), "f");
        if (d_wu_s) check_hip(hipFree(d_wu_s), "f");
        if (d_wd_s) check_hip(hipFree(d_wd_s), "f");
        check_hip(hipFree(d_wg_p), "f");
        check_hip(hipFree(d_wu_p), "f");
        check_hip(hipFree(d_wd_p), "f");
    }

    // General-shape coverage: top_k = 4, d_ff = 768 (!= 512), planar SoA (d_ff = 256), add_residual = true!
    {
        const int E = 16, d_m = 512, d_f = 768, top_k = 4, B = 3;
        std::vector<float> hx(static_cast<size_t>(B) * d_m);
        for (auto& v : hx) v = x_dist(rng);
        std::vector<__half> hx16;
        host_cast_f32_to_f16(hx, hx16);
        std::vector<int32_t> heids = {0, 3, 5, 7,  3, 5, 8, 9,  0, 7, 9, 15};
        std::vector<float> hewts(B * top_k, 0.25f);

        const GgmlType gen_dts[4] = {GgmlType::IQ4_XS, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0};
        for (GgmlType dt : gen_dts) {
            const size_t gub = static_cast<size_t>(E) * ggml_expert_bytes(dt, d_f, d_m);
            const size_t dnb = static_cast<size_t>(E) * ggml_expert_bytes(dt, d_m, d_f);
            std::vector<uint8_t> hwg(gub), hwu(gub), hwd(dnb);
            fill_random_quant_weights(dt, hwg, 901u + static_cast<uint32_t>(dt));
            fill_random_quant_weights(dt, hwu, 902u + static_cast<uint32_t>(dt));
            fill_random_quant_weights(dt, hwd, 903u + static_cast<uint32_t>(dt));

            void *dwg, *dwu, *dwd, *dwg_s = nullptr, *dwu_s = nullptr, *dwd_s = nullptr;
            __half *dx16, *dinter16;
            float *dout;
            int32_t *deid;
            float *dewt;
            check_hip(hipMalloc(&dwg, gub), "m"); check_hip(hipMalloc(&dwu, gub), "m"); check_hip(hipMalloc(&dwd, dnb), "m");
            check_hip(hipMemcpy(dwg, hwg.data(), gub, hipMemcpyHostToDevice), "cp");
            check_hip(hipMemcpy(dwu, hwu.data(), gub, hipMemcpyHostToDevice), "cp");
            check_hip(hipMemcpy(dwd, hwd.data(), dnb, hipMemcpyHostToDevice), "cp");
            check_hip(hipMalloc(&dx16, hx16.size() * sizeof(__half)), "m");
            check_hip(hipMemcpy(dx16, hx16.data(), hx16.size() * sizeof(__half), hipMemcpyHostToDevice), "cp");
            check_hip(hipMalloc(&dinter16, static_cast<size_t>(B) * top_k * d_f * sizeof(__half)), "m");
            check_hip(hipMalloc(&dout, static_cast<size_t>(B) * d_m * sizeof(float)), "m");
            check_hip(hipMalloc(&deid, heids.size() * sizeof(int32_t)), "m");
            check_hip(hipMemcpy(deid, heids.data(), heids.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp");
            check_hip(hipMalloc(&dewt, hewts.size() * sizeof(float)), "m");
            check_hip(hipMemcpy(dewt, hewts.data(), hewts.size() * sizeof(float), hipMemcpyHostToDevice), "cp");

            TensorRef wg{dwg, dt, d_f, d_m, E, false}, wu{dwu, dt, d_f, d_m, E, false}, wd{dwd, dt, d_m, d_f, E, false};
            if (dtype_supports_soa(dt)) {
                check_hip(hipMalloc(&dwg_s, gub), "m"); check_hip(hipMalloc(&dwu_s, gub), "m"); check_hip(hipMalloc(&dwd_s, dnb), "m");
                repack_to_soa(wg, dwg_s, stream); repack_to_soa(wu, dwu_s, stream); repack_to_soa(wd, dwd_s, stream);
                wg = TensorRef{dwg_s, dt, d_f, d_m, E, true};
                wu = TensorRef{dwu_s, dt, d_f, d_m, E, true};
                wd = TensorRef{dwd_s, dt, d_m, d_f, E, true};
            }

            std::vector<float> h_res(static_cast<size_t>(B) * d_m, 1.25f);
            check_hip(hipMemcpy(dout, h_res.data(), h_res.size() * sizeof(float), hipMemcpyHostToDevice), "cp res");
            quant_moe_gate_up_silu_f16(wg, wu, dx16, deid, nullptr, B, top_k, stream, dinter16, true);
            quant_moe_down_weighted_sum_f16(wd, dinter16, deid, dewt, dout, B, top_k, stream, true, true);
            check_hip(hipStreamSynchronize(stream), "gen sync");

            std::vector<uint16_t> h_i16(static_cast<size_t>(B) * top_k * d_f);
            std::vector<float> h_out(static_cast<size_t>(B) * d_m);
            check_hip(hipMemcpy(h_i16.data(), dinter16, h_i16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "cp");
            check_hip(hipMemcpy(h_out.data(), dout, h_out.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");

            double max_err = 0.0;
            std::vector<double> wrow;
            const size_t dn_eb = ggml_expert_bytes(dt, d_m, d_f);
            const size_t dn_rs = ggml_row_bytes(dt, d_f);
            for (int r = 0; r < d_m; r += 32) {
                double ref = 1.25;
                for (int k = 0; k < top_k; ++k) {
                    const int e = heids[k];
                    dequant_row_f64(dt, hwd.data() + static_cast<size_t>(e) * dn_eb + static_cast<size_t>(r) * dn_rs, d_f, wrow);
                    double dot = 0.0;
                    for (int c = 0; c < d_f; ++c) dot += wrow[c] * host_fp16_to_f32(h_i16[static_cast<size_t>(k) * d_f + c]);
                    ref += 0.25 * dot;
                }
                max_err = std::max(max_err, std::abs(static_cast<double>(h_out[r]) - ref));
            }
            if (max_err >= 1e-4) {
                throw std::runtime_error(std::string("General shape test failed for ") + ggml_type_name(dt));
            }

            if (dwg_s) check_hip(hipFree(dwg_s), "f");
            if (dwu_s) check_hip(hipFree(dwu_s), "f");
            if (dwd_s) check_hip(hipFree(dwd_s), "f");
            check_hip(hipFree(dwg), "f"); check_hip(hipFree(dwu), "f"); check_hip(hipFree(dwd), "f");
            check_hip(hipFree(dx16), "f"); check_hip(hipFree(dinter16), "f"); check_hip(hipFree(dout), "f");
            check_hip(hipFree(deid), "f"); check_hip(hipFree(dewt), "f");
        }
        std::cout << "  PASS general shapes (top_k=4, d_ff=768, planar SoA, add_residual=true, out_f32=nullptr)\n";
    }

    check_hip(hipFree(d_num_active), "f"); check_hip(hipFree(d_active_exp), "f");
    check_hip(hipFree(d_slot_to_sorted), "f"); check_hip(hipFree(d_sorted_wts), "f");
    check_hip(hipFree(d_sorted_tok), "f"); check_hip(hipFree(d_offsets), "f");
    check_hip(hipFree(d_out_ver), "f"); check_hip(hipFree(d_out_ver_bucket), "f"); check_hip(hipFree(d_out_dec), "f");
    check_hip(hipFree(d_inter_ver_f16), "f"); check_hip(hipFree(d_inter_ver_f32), "f");
    check_hip(hipFree(d_inter_dec_f16), "f"); check_hip(hipFree(d_inter_dec_f32), "f");
    check_hip(hipFree(d_ewts), "f"); check_hip(hipFree(d_eids), "f"); check_hip(hipFree(d_x_f16), "f");
}

// ============================================================================
// Test 3: CPU Offload (expert_id == -1 + cold_outputs) & HcF16Epilogue
// ============================================================================
void run_offload_and_hc_epilogue_tests(hipStream_t stream) {
    std::cout << "=== Test 3: CPU Offload (expert_id == -1 + cold_outputs) & HcF16Epilogue ===\n";
    constexpr int kExperts = 32;
    constexpr int kDModel  = 2048;
    constexpr int kDFf     = 512;
    constexpr int kTopK    = 8;
    constexpr int kB       = 4;
    const GgmlType dt = GgmlType::IQ4_XS;

    std::mt19937 rng(778899u);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    const size_t gu_total = static_cast<size_t>(kExperts) * ggml_expert_bytes(dt, kDFf, kDModel);
    const size_t dn_total = static_cast<size_t>(kExperts) * ggml_expert_bytes(dt, kDModel, kDFf);
    std::vector<uint8_t> h_wg(gu_total), h_wu(gu_total), h_wd(dn_total);
    fill_random_quant_weights(dt, h_wg, 511u);
    fill_random_quant_weights(dt, h_wu, 512u);
    fill_random_quant_weights(dt, h_wd, 513u);

    std::vector<float> h_x_f32(kB * kDModel);
    for (auto& v : h_x_f32) v = dist(rng);
    std::vector<__half> h_x_f16;
    host_cast_f32_to_f16(h_x_f32, h_x_f16);

    // Mix hot experts and cold offloaded experts (-1) at even & odd slots!
    std::vector<int32_t> h_eids_all_hot(kB * kTopK);
    std::vector<int32_t> h_eids_mixed(kB * kTopK);
    std::vector<float> h_ewts(kB * kTopK);
    for (int b = 0; b < kB; ++b) {
        for (int k = 0; k < kTopK; ++k) {
            const int e = (b * 7 + k * 3 + 1) % kExperts;
            h_eids_all_hot[b * kTopK + k] = e;
            // Make slots 0, 3, 7 cold (-1) on alternating batches
            const bool is_cold = (k == 0) || (k == 3) || ((b & 1) && k == 7);
            h_eids_mixed[b * kTopK + k] = is_cold ? -1 : e;
            h_ewts[b * kTopK + k] = 0.08f + 0.02f * static_cast<float>(k);
        }
    }

    // Synthetic cold_outputs [B * top_k, d_model]
    std::vector<float> h_cold(static_cast<size_t>(kB) * kTopK * kDModel);
    for (auto& v : h_cold) v = dist(rng);

    void *d_wg, *d_wu, *d_wd, *d_wd_soa;
    __half *d_x16, *d_inter16;
    float *d_inter32, *d_cold, *d_out_mixed, *d_out_ref_slot;
    int32_t *d_eids_mixed, *d_eids_single;
    float *d_ewts, *d_ewts_one;

    check_hip(hipMalloc(&d_wg, gu_total), "m"); check_hip(hipMalloc(&d_wu, gu_total), "m");
    check_hip(hipMalloc(&d_wd, dn_total), "m"); check_hip(hipMalloc(&d_wd_soa, dn_total), "m");
    check_hip(hipMemcpy(d_wg, h_wg.data(), gu_total, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_wu, h_wu.data(), gu_total, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_wd, h_wd.data(), dn_total, hipMemcpyHostToDevice), "cp");
    TensorRef wg{d_wg, dt, kDFf, kDModel, kExperts, false};
    TensorRef wu{d_wu, dt, kDFf, kDModel, kExperts, false};
    TensorRef wd_p{d_wd, dt, kDModel, kDFf, kExperts, false};
    repack_to_soa(wd_p, d_wd_soa, stream);
    TensorRef wd_s{d_wd_soa, dt, kDModel, kDFf, kExperts, true};

    check_hip(hipMalloc(&d_x16, h_x_f16.size() * sizeof(__half)), "m");
    check_hip(hipMemcpy(d_x16, h_x_f16.data(), h_x_f16.size() * sizeof(__half), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_inter32, static_cast<size_t>(kB) * kTopK * kDFf * sizeof(float)), "m");
    check_hip(hipMalloc(&d_inter16, static_cast<size_t>(kB) * kTopK * kDFf * sizeof(__half)), "m");
    check_hip(hipMalloc(&d_cold, h_cold.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_cold, h_cold.data(), h_cold.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_out_mixed, kB * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_out_ref_slot, kB * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_eids_mixed, h_eids_mixed.size() * sizeof(int32_t)), "m");
    check_hip(hipMemcpy(d_eids_mixed, h_eids_mixed.data(), h_eids_mixed.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_eids_single, kB * kTopK * sizeof(int32_t)), "m");
    check_hip(hipMalloc(&d_ewts, h_ewts.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_ewts, h_ewts.data(), h_ewts.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_ewts_one, kB * kTopK * sizeof(float)), "m");

    // Pre-fill inter buffers with NaN to ensure -1 slots are overwritten cleanly with 0!
    std::vector<float> h_nan(static_cast<size_t>(kB) * kTopK * kDFf, std::numeric_limits<float>::quiet_NaN());
    check_hip(hipMemcpy(d_inter32, h_nan.data(), h_nan.size() * sizeof(float), hipMemcpyHostToDevice), "cp nan");

    quant_moe_gate_up_silu_f16(wg, wu, d_x16, d_eids_mixed, d_inter32, kB, kTopK, stream, d_inter16, true);
    quant_moe_down_weighted_sum_f16(wd_s, d_inter16, d_eids_mixed, d_ewts, d_out_mixed, kB, kTopK,
                                    stream, false, true, nullptr, d_cold);
    check_hip(hipStreamSynchronize(stream), "offload sync");

    // Check -1 slots in gate_up output are exact 0.0f / 0.0h
    std::vector<float> h_i32(h_nan.size());
    std::vector<uint16_t> h_i16(h_nan.size());
    check_hip(hipMemcpy(h_i32.data(), d_inter32, h_i32.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(h_i16.data(), d_inter16, h_i16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "cp");
    for (int slot = 0; slot < kB * kTopK; ++slot) {
        if (h_eids_mixed[slot] < 0) {
            for (int r = 0; r < kDFf; ++r) {
                if (h_i32[static_cast<size_t>(slot) * kDFf + r] != 0.0f ||
                    h_i16[static_cast<size_t>(slot) * kDFf + r] != 0u) {
                    throw std::runtime_error("gate_up_silu_f16 did not zero expert_id == -1 slot");
                }
            }
        }
    }

    // Compute exact per-slot reference by isolating each hot slot with top_k=1 and merging with cold_outputs
    // using the exact balanced pair-tree order!
    std::vector<std::vector<float>> slot_outs(kB * kTopK, std::vector<float>(kDModel, 0.0f));
    for (int slot = 0; slot < kB * kTopK; ++slot) {
        if (h_eids_mixed[slot] < 0) {
            std::memcpy(slot_outs[slot].data(), h_cold.data() + static_cast<size_t>(slot) * kDModel, kDModel * sizeof(float));
        } else {
            const int32_t e1 = h_eids_mixed[slot];
            const float w1 = 1.0f;
            check_hip(hipMemcpy(d_eids_single, &e1, sizeof(int32_t), hipMemcpyHostToDevice), "cp e1");
            check_hip(hipMemcpy(d_ewts_one, &w1, sizeof(float), hipMemcpyHostToDevice), "cp w1");
            quant_moe_down_weighted_sum_f16(wd_s, d_inter16 + static_cast<size_t>(slot) * kDFf,
                                            d_eids_single, d_ewts_one, d_out_ref_slot, 1, 1, stream, false, true);
            check_hip(hipStreamSynchronize(stream), "slot sync");
            check_hip(hipMemcpy(slot_outs[slot].data(), d_out_ref_slot, kDModel * sizeof(float), hipMemcpyDeviceToHost), "cp s");
        }
    }

    std::vector<float> h_mixed(kB * kDModel);
    check_hip(hipMemcpy(h_mixed.data(), d_out_mixed, h_mixed.size() * sizeof(float), hipMemcpyDeviceToHost), "cp mixed");
    float max_offload_diff = 0.0f;
    for (int b = 0; b < kB; ++b) {
        for (int r = 0; r < kDModel; ++r) {
#pragma clang fp contract(off)
            float p[4];
            for (int pair = 0; pair < 4; ++pair) {
                const int s0 = b * 8 + pair * 2 + 0;
                const int s1 = b * 8 + pair * 2 + 1;
                p[pair] = (slot_outs[s0][r] * h_ewts[s0]) + (slot_outs[s1][r] * h_ewts[s1]);
            }
            const float ref = (p[0] + p[1]) + (p[2] + p[3]);
            max_offload_diff = std::max(max_offload_diff, std::abs(h_mixed[b * kDModel + r] - ref));
        }
    }
    if (max_offload_diff != 0.0f) {
        throw std::runtime_error("cold_outputs offload merge diff != 0: " + std::to_string(max_offload_diff));
    }
    std::cout << "  PASS CPU offload expert_id==-1 + cold_outputs merge: max_abs = 0.0e+00 BIT-EXACT\n";

    // Test HcF16Epilogue (fused 64-CTA x 512T fast path WITH cold_outputs & block_out2_opt, out == nullptr!)
    std::vector<float> h_res_hc_init(kB * 4 * kDModel);
    std::vector<float> h_inject(kB * 4);
    std::vector<float> h_bo2(kB * kDModel);
    std::vector<float> h_wnorm(4 * kDModel);
    for (auto& v : h_res_hc_init) v = dist(rng);
    for (auto& v : h_inject) v = dist(rng);
    for (auto& v : h_bo2) v = dist(rng);
    for (auto& v : h_wnorm) v = 0.5f + std::abs(dist(rng));

    float *d_res_hc, *d_inject, *d_bo2, *d_wnorm, *d_part_sq;
    __half *d_yf16;
    check_hip(hipMalloc(&d_res_hc, h_res_hc_init.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_res_hc, h_res_hc_init.data(), h_res_hc_init.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_inject, h_inject.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_inject, h_inject.data(), h_inject.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_bo2, h_bo2.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_bo2, h_bo2.data(), h_bo2.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_wnorm, h_wnorm.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_wnorm, h_wnorm.data(), h_wnorm.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_part_sq, kB * kHcPartialRmsSqSlots * 4 * sizeof(float)), "m");
    check_hip(hipMalloc(&d_yf16, kB * 4 * kDModel * sizeof(__half)), "m");

    HcF16Epilogue epi{};
    epi.res_hc             = d_res_hc;
    epi.inject             = d_inject;
    epi.block_out2_opt     = d_bo2;
    epi.w_norm             = d_wnorm;
    epi.partial_rms_sq_out = d_part_sq;
    epi.y_f16_out          = d_yf16;

    quant_moe_down_weighted_sum_f16(wd_s, d_inter16, d_eids_mixed, d_ewts, nullptr, kB, kTopK,
                                    stream, false, true, &epi, d_cold);
    check_hip(hipStreamSynchronize(stream), "hc epi sync");

    std::vector<float> h_res_got(h_res_hc_init.size());
    std::vector<float> h_sq_got(kB * kHcPartialRmsSqSlots * 4);
    std::vector<uint16_t> h_yf16_got(kB * 4 * kDModel);
    check_hip(hipMemcpy(h_res_got.data(), d_res_hc, h_res_got.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(h_sq_got.data(), d_part_sq, h_sq_got.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(h_yf16_got.data(), d_yf16, h_yf16_got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "cp");

    double max_res_err = 0.0, max_sq_err = 0.0;
    int yf16_mismatches = 0;
    for (int b = 0; b < kB; ++b) {
        for (int c = 0; c < 4; ++c) {
            const float w_inj = 2.0f / (1.0f + std::exp(-h_inject[b * 4 + c]));
            for (int cta = 0; cta < kHcPartialRmsSqSlots; ++cta) {
                double sq_ref = 0.0;
                for (int l = 0; l < 32; ++l) {
                    const int d = cta * 32 + l;
                    const float val = h_mixed[b * kDModel + d] + h_bo2[b * kDModel + d];
                    const size_t idx = (static_cast<size_t>(b) * 4 + c) * kDModel + d;
                    const float r_ref = std::fmaf(val, w_inj, h_res_hc_init[idx]);
                    max_res_err = std::max(max_res_err, std::abs(static_cast<double>(h_res_got[idx]) - r_ref));
                    sq_ref += static_cast<double>(r_ref) * static_cast<double>(r_ref);
                    // GPU compiles r * w_norm -> __float2half_rn into single-rounding v_fma_mixlo_f16
                    // (strictly more accurate than double-rounding via FP32 on exact FP16 midpoints).
                    const double y_exact = static_cast<double>(h_res_got[idx]) * static_cast<double>(h_wnorm[c * kDModel + d]);
                    const uint16_t y16_ref_f32 = host_f32_to_fp16_bits(static_cast<float>(y_exact));
                    const uint16_t y16_ref_f64 = host_f32_to_fp16_bits(static_cast<float>(
                        std::nextafter(static_cast<float>(y_exact), y_exact > static_cast<double>(static_cast<float>(y_exact))
                                                                      ? std::numeric_limits<float>::infinity()
                                                                      : -std::numeric_limits<float>::infinity())));
                    const bool exact_or_single_round = (h_yf16_got[idx] == y16_ref_f32) ||
                        (std::abs(y_exact - static_cast<double>(host_fp16_to_f32(h_yf16_got[idx]))) <=
                         std::abs(y_exact - static_cast<double>(host_fp16_to_f32(y16_ref_f32))) &&
                         h_yf16_got[idx] == y16_ref_f64);
                    if (!exact_or_single_round) ++yf16_mismatches;
                }
                const float sq_got = h_sq_got[(b * kHcPartialRmsSqSlots + cta) * 4 + c];
                max_sq_err = std::max(max_sq_err, std::abs(static_cast<double>(sq_got) - sq_ref));
            }
        }
    }
    if (max_res_err >= 1e-5 || max_sq_err >= 1e-3 || yf16_mismatches > 0) {
        throw std::runtime_error("HcF16Epilogue mismatch: res=" + std::to_string(max_res_err) +
                                 " sq=" + std::to_string(max_sq_err) +
                                 " yf16_mis=" + std::to_string(yf16_mismatches));
    }
    std::cout << "  PASS HcF16Epilogue (fused 64-CTA, out=nullptr, cold_outputs+bo2): "
              << "res_err=" << std::scientific << std::setprecision(2) << max_res_err
              << " sq_err=" << max_sq_err << " y_f16_mismatches=0\n";

    // Also test k_hc_f16_combine_fallback (add_residual = true routes through the fixed 64-CTA fallback kernel!)
    {
        check_hip(hipMemcpy(d_res_hc, h_res_hc_init.data(), h_res_hc_init.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
        check_hip(hipMemset(d_out_mixed, 0, kB * kDModel * sizeof(float)), "zero out");
        check_hip(hipMemset(d_part_sq, 0xFF, kB * kHcPartialRmsSqSlots * 4 * sizeof(float)), "poison sq");
        quant_moe_down_weighted_sum_f16(wd_s, d_inter16, d_eids_mixed, d_ewts, d_out_mixed, kB, kTopK,
                                        stream, /*add_residual=*/true, true, &epi, d_cold);
        check_hip(hipStreamSynchronize(stream), "hc epi fb sync");

        std::vector<float> h_res_fb(h_res_hc_init.size());
        std::vector<float> h_sq_fb(kB * kHcPartialRmsSqSlots * 4);
        std::vector<uint16_t> h_yf16_fb(kB * 4 * kDModel);
        check_hip(hipMemcpy(h_res_fb.data(), d_res_hc, h_res_fb.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");
        check_hip(hipMemcpy(h_sq_fb.data(), d_part_sq, h_sq_fb.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");
        check_hip(hipMemcpy(h_yf16_fb.data(), d_yf16, h_yf16_fb.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "cp");

        float max_fb_res = 0.0f, max_fb_sq = 0.0f;
        int fb_yf16_mis = 0;
        for (size_t i = 0; i < h_res_fb.size(); ++i) {
            max_fb_res = std::max(max_fb_res, std::abs(h_res_fb[i] - h_res_got[i]));
            if (h_yf16_fb[i] != h_yf16_got[i]) ++fb_yf16_mis;
        }
        for (size_t i = 0; i < h_sq_fb.size(); ++i) {
            max_fb_sq = std::max(max_fb_sq, std::abs(h_sq_fb[i] - h_sq_got[i]));
        }
        if (max_fb_res != 0.0f || max_fb_sq >= 1e-5f || fb_yf16_mis != 0) {
            throw std::runtime_error("HcF16Epilogue fallback mismatch: res=" + std::to_string(max_fb_res) +
                                     " sq=" + std::to_string(max_fb_sq) + " yf16=" + std::to_string(fb_yf16_mis));
        }
        std::cout << "  PASS HcF16Epilogue fallback (64-CTA grid-stride, add_residual=true): "
                  << "res_diff=0.0e+00 sq_diff=" << std::scientific << std::setprecision(2) << max_fb_sq
                  << " y_f16_mismatches=0\n";
    }

    // Also test verify kernels with negative expert sentinel in active_experts
    {
        int32_t *d_off, *d_stok, *d_aexp, *d_nact;
        check_hip(hipMalloc(&d_off, (kExperts + 1) * sizeof(int32_t)), "m");
        check_hip(hipMalloc(&d_stok, 4 * sizeof(int32_t)), "m");
        check_hip(hipMalloc(&d_aexp, 2 * sizeof(int32_t)), "m");
        check_hip(hipMalloc(&d_nact, sizeof(int32_t)), "m");
        std::vector<int32_t> h_off(kExperts + 1, 0);
        h_off[1] = 1;
        for (int i = 2; i <= kExperts; ++i) h_off[i] = 1;
        int32_t h_st[4] = {0, 0, 0, 0};
        int32_t h_ae[2] = {-1, 0};
        int32_t h_na = 2;
        check_hip(hipMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp");
        check_hip(hipMemcpy(d_stok, h_st, sizeof(h_st), hipMemcpyHostToDevice), "cp");
        check_hip(hipMemcpy(d_aexp, h_ae, sizeof(h_ae), hipMemcpyHostToDevice), "cp");
        check_hip(hipMemcpy(d_nact, &h_na, sizeof(int32_t), hipMemcpyHostToDevice), "cp");
        quant_moe_verify_gate_up_silu_f16(wg, wu, d_x16, d_off, d_stok, d_aexp, d_nact, d_inter32, 2, stream, d_inter16, true);
        quant_moe_verify_down_f16(wd_s, d_inter16, d_off, d_aexp, d_nact, d_out_ref_slot, 2, stream, true);
        check_hip(hipStreamSynchronize(stream), "neg act sync");
        check_hip(hipFree(d_nact), "f"); check_hip(hipFree(d_aexp), "f");
        check_hip(hipFree(d_stok), "f"); check_hip(hipFree(d_off), "f");
        std::cout << "  PASS verify negative active_experts sentinel handling\n";
    }

    check_hip(hipFree(d_yf16), "f"); check_hip(hipFree(d_part_sq), "f");
    check_hip(hipFree(d_wnorm), "f"); check_hip(hipFree(d_bo2), "f");
    check_hip(hipFree(d_inject), "f"); check_hip(hipFree(d_res_hc), "f");
    check_hip(hipFree(d_ewts_one), "f"); check_hip(hipFree(d_ewts), "f");
    check_hip(hipFree(d_eids_single), "f"); check_hip(hipFree(d_eids_mixed), "f");
    check_hip(hipFree(d_out_ref_slot), "f"); check_hip(hipFree(d_out_mixed), "f");
    check_hip(hipFree(d_cold), "f"); check_hip(hipFree(d_inter16), "f"); check_hip(hipFree(d_inter32), "f");
    check_hip(hipFree(d_x16), "f");
    check_hip(hipFree(d_wd_soa), "f"); check_hip(hipFree(d_wd), "f");
    check_hip(hipFree(d_wu), "f"); check_hip(hipFree(d_wg), "f");
}

// ============================================================================
// Test 4: HIP-Graph Capture & Replay Test (Decode + Verify Pipelines)
// ============================================================================
void run_hip_graph_test(hipStream_t stream) {
    std::cout << "=== Test 4: HIP-Graph Capture & Replay (Decode + Bucketed Verify) ===\n";
    constexpr int kExperts = 256;
    constexpr int kDModel  = 2048;
    constexpr int kDFf     = 512;
    constexpr int kTopK    = 8;
    constexpr int kB       = 8;
    const GgmlType dt = GgmlType::IQ3_XXS;

    const size_t gu_total = static_cast<size_t>(kExperts) * ggml_expert_bytes(dt, kDFf, kDModel);
    const size_t dn_total = static_cast<size_t>(kExperts) * ggml_expert_bytes(dt, kDModel, kDFf);
    std::vector<uint8_t> h_wg(gu_total), h_wu(gu_total), h_wd(dn_total);
    fill_random_quant_weights(dt, h_wg, 601u);
    fill_random_quant_weights(dt, h_wu, 602u);
    fill_random_quant_weights(dt, h_wd, 603u);

    std::mt19937 rng(604u);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    std::vector<float> h_x_f32(kB * kDModel);
    for (auto& v : h_x_f32) v = dist(rng);
    std::vector<__half> h_x16;
    host_cast_f32_to_f16(h_x_f32, h_x16);

    std::vector<int32_t> h_eids(kB * kTopK);
    std::vector<float> h_ewts(kB * kTopK, 0.125f);
    for (int i = 0; i < kB * kTopK; ++i) h_eids[i] = (i * 13 + 5) % kExperts;

    void *d_wg, *d_wu, *d_wd, *d_wg_s, *d_wu_s, *d_wd_s;
    __half *d_x16, *d_inter_dec16, *d_inter_ver16;
    float *d_out_dec, *d_out_ver_b, *d_out_ver;
    int32_t *d_eids, *d_off, *d_stok, *d_s2s, *d_aexp, *d_nact;
    float *d_ewts, *d_swts;

    check_hip(hipMalloc(&d_wg, gu_total), "m"); check_hip(hipMalloc(&d_wu, gu_total), "m"); check_hip(hipMalloc(&d_wd, dn_total), "m");
    check_hip(hipMalloc(&d_wg_s, gu_total), "m"); check_hip(hipMalloc(&d_wu_s, gu_total), "m"); check_hip(hipMalloc(&d_wd_s, dn_total), "m");
    check_hip(hipMemcpy(d_wg, h_wg.data(), gu_total, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_wu, h_wu.data(), gu_total, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_wd, h_wd.data(), dn_total, hipMemcpyHostToDevice), "cp");
    repack_to_soa(TensorRef{d_wg, dt, kDFf, kDModel, kExperts, false}, d_wg_s, stream);
    repack_to_soa(TensorRef{d_wu, dt, kDFf, kDModel, kExperts, false}, d_wu_s, stream);
    repack_to_soa(TensorRef{d_wd, dt, kDModel, kDFf, kExperts, false}, d_wd_s, stream);
    TensorRef wg{d_wg_s, dt, kDFf, kDModel, kExperts, true};
    TensorRef wu{d_wu_s, dt, kDFf, kDModel, kExperts, true};
    TensorRef wd{d_wd_s, dt, kDModel, kDFf, kExperts, true};

    check_hip(hipMalloc(&d_x16, h_x16.size() * sizeof(__half)), "m");
    check_hip(hipMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(__half), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_inter_dec16, kB * kTopK * kDFf * sizeof(__half)), "m");
    check_hip(hipMalloc(&d_inter_ver16, kB * kTopK * kDFf * sizeof(__half)), "m");
    check_hip(hipMalloc(&d_out_dec, kB * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_out_ver_b, kB * kTopK * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_out_ver, kB * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_eids, h_eids.size() * sizeof(int32_t)), "m");
    check_hip(hipMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_ewts, h_ewts.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_ewts, h_ewts.data(), h_ewts.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_off, (kExperts + 1) * sizeof(int32_t)), "m");
    check_hip(hipMalloc(&d_stok, kB * kTopK * sizeof(int32_t)), "m");
    check_hip(hipMalloc(&d_swts, kB * kTopK * sizeof(float)), "m");
    check_hip(hipMalloc(&d_s2s, kB * kTopK * sizeof(int32_t)), "m");
    check_hip(hipMalloc(&d_aexp, kExperts * sizeof(int32_t)), "m");
    check_hip(hipMalloc(&d_nact, sizeof(int32_t)), "m");

    // Eager run
    auto run_pipeline = [&](hipStream_t s) {
        quant_moe_gate_up_silu_f16(wg, wu, d_x16, d_eids, nullptr, 1, kTopK, s, d_inter_dec16, true);
        quant_moe_down_weighted_sum_f16(wd, d_inter_dec16, d_eids, d_ewts, d_out_dec, 1, kTopK, s, false, true);
        moe_build_buckets_gpu(d_eids, d_ewts, d_off, d_stok, d_swts, d_s2s, kB, kExperts, kTopK, s, d_aexp, d_nact);
        quant_moe_verify_gate_up_silu_f16(wg, wu, d_x16, d_off, d_stok, d_aexp, d_nact, nullptr, kB * kTopK, s, d_inter_ver16, true);
        quant_moe_verify_down_f16(wd, d_inter_ver16, d_off, d_aexp, d_nact, d_out_ver_b, kB * kTopK, s, true);
        moe_gather_weighted_sum(d_out_ver_b, d_s2s, d_ewts, d_out_ver, kB, kTopK, kDModel, s);
    };

    run_pipeline(stream);
    check_hip(hipStreamSynchronize(stream), "eager sync");
    std::vector<float> h_eager_dec(kDModel), h_eager_ver(kB * kDModel);
    check_hip(hipMemcpy(h_eager_dec.data(), d_out_dec, h_eager_dec.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(h_eager_ver.data(), d_out_ver, h_eager_ver.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");

    // Capture & replay 3x
    check_hip(hipMemsetAsync(d_out_dec, 0, kDModel * sizeof(float), stream), "z1");
    check_hip(hipMemsetAsync(d_out_ver, 0, kB * kDModel * sizeof(float), stream), "z2");
    check_hip(hipStreamSynchronize(stream), "z sync");

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin cap");
    run_pipeline(stream);
    check_hip(hipStreamEndCapture(stream, &graph), "end cap");
    check_hip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inst");

    for (int r = 0; r < 3; ++r) {
        check_hip(hipGraphLaunch(exec, stream), "launch graph");
    }
    check_hip(hipStreamSynchronize(stream), "graph sync");

    std::vector<float> h_gr_dec(kDModel), h_gr_ver(kB * kDModel);
    check_hip(hipMemcpy(h_gr_dec.data(), d_out_dec, h_gr_dec.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(h_gr_ver.data(), d_out_ver, h_gr_ver.size() * sizeof(float), hipMemcpyDeviceToHost), "cp");

    if (std::memcmp(h_eager_dec.data(), h_gr_dec.data(), h_eager_dec.size() * sizeof(float)) != 0 ||
        std::memcmp(h_eager_ver.data(), h_gr_ver.data(), h_eager_ver.size() * sizeof(float)) != 0) {
        throw std::runtime_error("HIP-Graph replay mismatch vs eager!");
    }
    std::cout << "  PASS HIP-Graph capture & 3x replay (decode + verify): 0.0e+00 BIT-EXACT\n";

    check_hip(hipGraphExecDestroy(exec), "d exec");
    check_hip(hipGraphDestroy(graph), "d graph");
    check_hip(hipFree(d_nact), "f"); check_hip(hipFree(d_aexp), "f"); check_hip(hipFree(d_s2s), "f");
    check_hip(hipFree(d_swts), "f"); check_hip(hipFree(d_stok), "f"); check_hip(hipFree(d_off), "f");
    check_hip(hipFree(d_ewts), "f"); check_hip(hipFree(d_eids), "f");
    check_hip(hipFree(d_out_ver), "f"); check_hip(hipFree(d_out_ver_b), "f"); check_hip(hipFree(d_out_dec), "f");
    check_hip(hipFree(d_inter_ver16), "f"); check_hip(hipFree(d_inter_dec16), "f"); check_hip(hipFree(d_x16), "f");
    check_hip(hipFree(d_wd_s), "f"); check_hip(hipFree(d_wu_s), "f"); check_hip(hipFree(d_wg_s), "f");
    check_hip(hipFree(d_wd), "f"); check_hip(hipFree(d_wu), "f"); check_hip(hipFree(d_wg), "f");
}

// ============================================================================
// Test 5: 5-Trial hipEvent DRAM-Cold Speed Comparison vs q8_1_dp4a
// Uses multi-layer / rotating 256-expert banks (> 196 MiB > 96 MiB MALL) so
// every timed iteration streams cold weights from HBM/GDDR6!
// ============================================================================
struct BenchEntry {
    double median_us = 0.0;
    std::array<double, 5> trials_us{};
};

template <typename Fn>
BenchEntry measure_5trial_cold(int iters, hipStream_t stream, Fn&& fn) {
    for (int w = 0; w < 4; ++w) fn(w);
    check_hip(hipStreamSynchronize(stream), "warmup");

    hipEvent_t ev0, ev1;
    check_hip(hipEventCreate(&ev0), "ev0");
    check_hip(hipEventCreate(&ev1), "ev1");

    BenchEntry r;
    for (int t = 0; t < 5; ++t) {
        check_hip(hipEventRecord(ev0, stream), "rec0");
        for (int i = 0; i < iters; ++i) fn(t * iters + i);
        check_hip(hipEventRecord(ev1, stream), "rec1");
        check_hip(hipEventSynchronize(ev1), "sync1");
        float ms = 0.0f;
        check_hip(hipEventElapsedTime(&ms, ev0, ev1), "elapsed");
        r.trials_us[t] = static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
    }
    check_hip(hipEventDestroy(ev0), "d0");
    check_hip(hipEventDestroy(ev1), "d1");
    auto s = r.trials_us;
    std::sort(s.begin(), s.end());
    r.median_us = s[2];
    return r;
}

void run_benchmarks(hipStream_t stream) {
    std::cout << "\n=== Test 5: 5-Trial hipEvent DRAM-Cold Speed Comparison (f16_fdot2 vs q8_1_dp4a) ===\n";
    std::cout << "Note: Rotating 2-bank x 256-expert sets (>= 196 MiB/matrix, > 96 MiB RX 7900 XTX MALL) -> DRAM-cold.\n\n";

    constexpr int kExperts = 256;
    constexpr int kDModel  = 2048;
    constexpr int kDFf     = 512;
    constexpr int kTopK    = 8;
    constexpr int kMaxB    = 16;
    constexpr int kRotSets = 16; // rotate across 16 disjoint expert schedules & 2 weight banks

    std::mt19937 rng(998877u);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    std::vector<float> h_x_f32(kMaxB * kDModel);
    for (auto& v : h_x_f32) v = dist(rng);
    std::vector<__half> h_x_f16;
    host_cast_f32_to_f16(h_x_f32, h_x_f16);

    float *d_x_f32 = nullptr, *d_inter_f32 = nullptr, *d_out_f32 = nullptr, *d_bucket_out = nullptr;
    __half *d_x_f16 = nullptr, *d_inter_f16 = nullptr;
    BlockQ8_1 *d_x_q8 = nullptr, *d_inter_q8 = nullptr;
    check_hip(hipMalloc(&d_x_f32, h_x_f32.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_x_f32, h_x_f32.data(), h_x_f32.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_x_f16, h_x_f16.size() * sizeof(__half)), "m");
    check_hip(hipMemcpy(d_x_f16, h_x_f16.data(), h_x_f16.size() * sizeof(__half), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_x_q8, kMaxB * (kDModel / 32) * sizeof(BlockQ8_1)), "m");
    quant_q8_1_vec(d_x_f32, d_x_q8, kMaxB, kDModel, stream);
    check_hip(hipMalloc(&d_inter_f32, kMaxB * kTopK * kDFf * sizeof(float)), "m");
    check_hip(hipMalloc(&d_inter_f16, kMaxB * kTopK * kDFf * sizeof(__half)), "m");
    check_hip(hipMalloc(&d_inter_q8, kMaxB * kTopK * (kDFf / 32) * sizeof(BlockQ8_1)), "m");
    check_hip(hipMalloc(&d_out_f32, kMaxB * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_bucket_out, kMaxB * kTopK * kDModel * sizeof(float)), "m");

    // Pre-build kRotSets distinct routing schedules (realistic ~1.0-1.6 tokens/active-expert at B=2..16)
    struct RotRouting {
        int32_t* d_eids = nullptr;
        float*   d_ewts = nullptr;
        int32_t* d_off  = nullptr;
        int32_t* d_stok = nullptr;
        float*   d_swts = nullptr;
        int32_t* d_s2s  = nullptr;
        int32_t* d_aexp = nullptr;
        int32_t* d_nact = nullptr;
    };

    const int batches[5] = {1, 2, 4, 8, 16};
    std::array<std::vector<RotRouting>, 5> routings;
    for (int bi = 0; bi < 5; ++bi) {
        const int B = batches[bi];
        routings[bi].resize(kRotSets);
        for (int s = 0; s < kRotSets; ++s) {
            auto& rr = routings[bi][s];
            std::vector<int32_t> he(B * kTopK);
            std::vector<float> hw(B * kTopK, 0.125f);
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < kTopK; ++k) {
                    // Stride across all 256 experts across rotation sets; some natural collisions at B>=4
                    he[b * kTopK + k] = ((s * 16 + b) * 7 + k * 29 + (b / 2)) % kExperts;
                }
            }
            check_hip(hipMalloc(&rr.d_eids, he.size() * sizeof(int32_t)), "m");
            check_hip(hipMemcpy(rr.d_eids, he.data(), he.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp");
            check_hip(hipMalloc(&rr.d_ewts, hw.size() * sizeof(float)), "m");
            check_hip(hipMemcpy(rr.d_ewts, hw.data(), hw.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
            check_hip(hipMalloc(&rr.d_off, (kExperts + 1) * sizeof(int32_t)), "m");
            check_hip(hipMalloc(&rr.d_stok, B * kTopK * sizeof(int32_t)), "m");
            check_hip(hipMalloc(&rr.d_swts, B * kTopK * sizeof(float)), "m");
            check_hip(hipMalloc(&rr.d_s2s, B * kTopK * sizeof(int32_t)), "m");
            check_hip(hipMalloc(&rr.d_aexp, kExperts * sizeof(int32_t)), "m");
            check_hip(hipMalloc(&rr.d_nact, sizeof(int32_t)), "m");
            moe_build_buckets_gpu(rr.d_eids, rr.d_ewts, rr.d_off, rr.d_stok, rr.d_swts, rr.d_s2s,
                                  B, kExperts, kTopK, stream, rr.d_aexp, rr.d_nact);
        }
    }
    check_hip(hipStreamSynchronize(stream), "rot init");

    struct BenchSpec { GgmlType dtype; bool use_soa; };
    const BenchSpec specs[] = {
        {GgmlType::IQ3_XXS, false},
        {GgmlType::IQ3_XXS, true},
        {GgmlType::IQ4_XS,  false},
        {GgmlType::IQ4_XS,  true},
        {GgmlType::Q4_K,    false},
        {GgmlType::Q5_K,    false},
        {GgmlType::Q6_K,    false},
        {GgmlType::Q8_0,    false},
    };

    std::cout << "| Dtype/Layout    | Kernel         | B  | q8_1_dp4a (us) | f16_fdot2 (us) | Delta   |\n";
    std::cout << "|-----------------|----------------|----|----------------|----------------|---------|\n";

    for (const auto& sp : specs) {
        const GgmlType dt = sp.dtype;
        const size_t gu_total = static_cast<size_t>(kExperts) * ggml_expert_bytes(dt, kDFf, kDModel);
        const size_t dn_total = static_cast<size_t>(kExperts) * ggml_expert_bytes(dt, kDModel, kDFf);
        // 2 rotating banks -> >= 196 MiB per matrix (> 96 MiB MALL -> DRAM-cold!)
        const int kBanks = 2;
        std::vector<uint8_t> h_tmp(std::max(gu_total, dn_total));
        fill_random_quant_weights(dt, h_tmp, 1234u + static_cast<uint32_t>(dt));

        void* d_wg[kBanks] = {};
        void* d_wu[kBanks] = {};
        void* d_wd[kBanks] = {};
        TensorRef wg_ref[kBanks], wu_ref[kBanks], wd_ref[kBanks];
        void* d_stage = nullptr;
        if (sp.use_soa) check_hip(hipMalloc(&d_stage, std::max(gu_total, dn_total)), "m stage");

        for (int bk = 0; bk < kBanks; ++bk) {
            check_hip(hipMalloc(&d_wg[bk], gu_total), "m bwg");
            check_hip(hipMalloc(&d_wu[bk], gu_total), "m bwu");
            check_hip(hipMalloc(&d_wd[bk], dn_total), "m bwd");
            if (sp.use_soa) {
                check_hip(hipMemcpy(d_stage, h_tmp.data(), gu_total, hipMemcpyHostToDevice), "cp");
                repack_to_soa(TensorRef{d_stage, dt, kDFf, kDModel, kExperts, false}, d_wg[bk], stream);
                repack_to_soa(TensorRef{d_stage, dt, kDFf, kDModel, kExperts, false}, d_wu[bk], stream);
                check_hip(hipMemcpy(d_stage, h_tmp.data(), dn_total, hipMemcpyHostToDevice), "cp");
                repack_to_soa(TensorRef{d_stage, dt, kDModel, kDFf, kExperts, false}, d_wd[bk], stream);
                wg_ref[bk] = TensorRef{d_wg[bk], dt, kDFf, kDModel, kExperts, true};
                wu_ref[bk] = TensorRef{d_wu[bk], dt, kDFf, kDModel, kExperts, true};
                wd_ref[bk] = TensorRef{d_wd[bk], dt, kDModel, kDFf, kExperts, true};
            } else {
                check_hip(hipMemcpy(d_wg[bk], h_tmp.data(), gu_total, hipMemcpyHostToDevice), "cp");
                check_hip(hipMemcpy(d_wu[bk], h_tmp.data(), gu_total, hipMemcpyHostToDevice), "cp");
                check_hip(hipMemcpy(d_wd[bk], h_tmp.data(), dn_total, hipMemcpyHostToDevice), "cp");
                wg_ref[bk] = TensorRef{d_wg[bk], dt, kDFf, kDModel, kExperts, false};
                wu_ref[bk] = TensorRef{d_wu[bk], dt, kDFf, kDModel, kExperts, false};
                wd_ref[bk] = TensorRef{d_wd[bk], dt, kDModel, kDFf, kExperts, false};
            }
        }
        if (d_stage) check_hip(hipFree(d_stage), "f stage");
        check_hip(hipStreamSynchronize(stream), "bank sync");

        // Populate realistic intermediates for down benchmarks
        quant_moe_gate_up_silu_f16(wg_ref[0], wu_ref[0], d_x_f16, routings[4][0].d_eids,
                                   d_inter_f32, kMaxB, kTopK, stream, d_inter_f16, true);
        quant_q8_1_vec(d_inter_f32, d_inter_q8, kMaxB * kTopK, kDFf, stream);
        check_hip(hipStreamSynchronize(stream), "inter prep");

        const std::string label = std::string(ggml_type_name(dt)) + (sp.use_soa ? " SoA" : " pkd");
        auto print_row = [&](const char* kname, int B, double q8_us, double f16_us) {
            const double pct = (f16_us - q8_us) / q8_us * 100.0;
            std::cout << "| " << std::left << std::setw(15) << label
                      << " | " << std::setw(14) << kname
                      << " | " << std::right << std::setw(2) << B
                      << " | " << std::fixed << std::setprecision(2) << std::setw(14) << q8_us
                      << " | " << std::setw(14) << f16_us
                      << " | " << std::showpos << std::setprecision(1) << std::setw(6) << pct << "% |\n"
                      << std::noshowpos;
        };

        for (int bi = 0; bi < 5; ++bi) {
            const int B = batches[bi];
            const int iters = (B >= 8) ? 16 : 32;

            // 1. Decode gate_up_silu
            auto t_gu_q8 = measure_5trial_cold(iters, stream, [&](int step) {
                const int bk = step & 1;
                const auto& rr = routings[bi][step % kRotSets];
                if (sp.use_soa) {
                    quant_moe_gate_up_silu_soa_q8_1(wg_ref[bk], wu_ref[bk], d_x_q8, rr.d_eids,
                                                    d_inter_f32, B, kTopK, stream, nullptr, true);
                } else {
                    quant_moe_gate_up_silu_q8_1_nt(wg_ref[bk], wu_ref[bk], d_x_q8, rr.d_eids,
                                                   d_inter_f32, B, kTopK, true, stream, nullptr);
                }
            });
            auto t_gu_f16 = measure_5trial_cold(iters, stream, [&](int step) {
                const int bk = step & 1;
                const auto& rr = routings[bi][step % kRotSets];
                quant_moe_gate_up_silu_f16(wg_ref[bk], wu_ref[bk], d_x_f16, rr.d_eids,
                                           nullptr, B, kTopK, stream, d_inter_f16, true);
            });
            print_row("dec_gate_up", B, t_gu_q8.median_us, t_gu_f16.median_us);

            // 2. Decode down_weighted_sum
            auto t_dn_q8 = measure_5trial_cold(iters, stream, [&](int step) {
                const int bk = step & 1;
                const auto& rr = routings[bi][step % kRotSets];
                if (sp.use_soa) {
                    quant_moe_down_weighted_sum_soa(wd_ref[bk], d_inter_f32, rr.d_eids, rr.d_ewts,
                                                    d_out_f32, B, kTopK, stream, false, true);
                } else {
                    quant_moe_down_weighted_sum(wd_ref[bk], d_inter_f32, rr.d_eids, rr.d_ewts,
                                                d_out_f32, B, kTopK, stream, false, GemvActMode::q8_1_dp4a, true);
                }
            });
            auto t_dn_f16 = measure_5trial_cold(iters, stream, [&](int step) {
                const int bk = step & 1;
                const auto& rr = routings[bi][step % kRotSets];
                quant_moe_down_weighted_sum_f16(wd_ref[bk], d_inter_f16, rr.d_eids, rr.d_ewts,
                                                d_out_f32, B, kTopK, stream, false, true);
            });
            print_row("dec_down", B, t_dn_q8.median_us, t_dn_f16.median_us);

            // 3 & 4. GPU-Bucketed Verify (B >= 2, packed weights for apples-to-apples vs existing verify;
            //        also time SoA f16 verify against packed q8 verify!)
            if (B >= 2) {
                const int max_act = std::min(kExperts, B * kTopK);
                if (!sp.use_soa) {
                    auto t_vgu_q8 = measure_5trial_cold(iters, stream, [&](int step) {
                        const int bk = step & 1;
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_verify_gate_up_silu(wg_ref[bk], wu_ref[bk], d_x_q8,
                                                      rr.d_off, rr.d_stok, rr.d_aexp, rr.d_nact,
                                                      d_inter_f32, max_act, stream);
                    });
                    auto t_vgu_f16 = measure_5trial_cold(iters, stream, [&](int step) {
                        const int bk = step & 1;
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_verify_gate_up_silu_f16(wg_ref[bk], wu_ref[bk], d_x_f16,
                                                          rr.d_off, rr.d_stok, rr.d_aexp, rr.d_nact,
                                                          nullptr, max_act, stream, d_inter_f16, true);
                    });
                    print_row("ver_gate_up", B, t_vgu_q8.median_us, t_vgu_f16.median_us);

                    auto t_vdn_q8 = measure_5trial_cold(iters, stream, [&](int step) {
                        const int bk = step & 1;
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_verify_down_f32(wd_ref[bk], d_inter_f32, rr.d_off,
                                                  rr.d_aexp, rr.d_nact, d_bucket_out, max_act, stream);
                    });
                    auto t_vdn_f16 = measure_5trial_cold(iters, stream, [&](int step) {
                        const int bk = step & 1;
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_verify_down_f16(wd_ref[bk], d_inter_f16, rr.d_off,
                                                  rr.d_aexp, rr.d_nact, d_bucket_out, max_act, stream, true);
                    });
                    print_row("ver_down", B, t_vdn_q8.median_us, t_vdn_f16.median_us);
                } else {
                    auto t_vgu_f16 = measure_5trial_cold(iters, stream, [&](int step) {
                        const int bk = step & 1;
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_verify_gate_up_silu_f16(wg_ref[bk], wu_ref[bk], d_x_f16,
                                                          rr.d_off, rr.d_stok, rr.d_aexp, rr.d_nact,
                                                          nullptr, max_act, stream, d_inter_f16, true);
                    });
                    auto t_vdn_f16 = measure_5trial_cold(iters, stream, [&](int step) {
                        const int bk = step & 1;
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_verify_down_f16(wd_ref[bk], d_inter_f16, rr.d_off,
                                                  rr.d_aexp, rr.d_nact, d_bucket_out, max_act, stream, true);
                    });
                    std::cout << "| " << std::left << std::setw(15) << label
                              << " | " << std::setw(14) << "ver_gu_soa"
                              << " | " << std::right << std::setw(2) << B
                              << " | " << std::setw(14) << "N/A"
                              << " | " << std::fixed << std::setprecision(2) << std::setw(14) << t_vgu_f16.median_us
                              << " |     -   |\n";
                    std::cout << "| " << std::left << std::setw(15) << label
                              << " | " << std::setw(14) << "ver_dn_soa"
                              << " | " << std::right << std::setw(2) << B
                              << " | " << std::setw(14) << "N/A"
                              << " | " << std::fixed << std::setprecision(2) << std::setw(14) << t_vdn_f16.median_us
                              << " |     -   |\n";
                }
            }
        }

        for (int bk = 0; bk < kBanks; ++bk) {
            check_hip(hipFree(d_wd[bk]), "f");
            check_hip(hipFree(d_wu[bk]), "f");
            check_hip(hipFree(d_wg[bk]), "f");
        }
    }

    for (int bi = 0; bi < 5; ++bi) {
        for (auto& rr : routings[bi]) {
            check_hip(hipFree(rr.d_nact), "f"); check_hip(hipFree(rr.d_aexp), "f");
            check_hip(hipFree(rr.d_s2s), "f"); check_hip(hipFree(rr.d_swts), "f");
            check_hip(hipFree(rr.d_stok), "f"); check_hip(hipFree(rr.d_off), "f");
            check_hip(hipFree(rr.d_ewts), "f"); check_hip(hipFree(rr.d_eids), "f");
        }
    }
    check_hip(hipFree(d_bucket_out), "f"); check_hip(hipFree(d_out_f32), "f");
    check_hip(hipFree(d_inter_q8), "f"); check_hip(hipFree(d_inter_f16), "f"); check_hip(hipFree(d_inter_f32), "f");
    check_hip(hipFree(d_x_q8), "f"); check_hip(hipFree(d_x_f16), "f"); check_hip(hipFree(d_x_f32), "f");
}

// ============================================================================
// Production-Matched D5 Profiler (--profile-d5):
// 5 interleaved DRAM-cold trials comparing ACTUAL production q8_1_dp4a
// (out_q8_opt != nullptr -> k_moe_gate_up_silu_q8_blk32 + prequant down)
// vs f16_fdot2 across IQ4_XS, Q4_K, IQ3_XXS, IQ3_S, B=1,2,4, NT=true/false,
// HcF16Epilogue on/off, plus B=2/4 bucketed verify, and 40-layer model sums.
// ============================================================================
template <typename FnA, typename FnB>
std::pair<BenchEntry, BenchEntry> measure_5trial_interleaved(int iters, hipStream_t stream,
                                                             FnA&& fn_a, FnB&& fn_b) {
    for (int w = 0; w < 4; ++w) { fn_a(w); fn_b(w); }
    check_hip(hipStreamSynchronize(stream), "warmup");

    hipEvent_t ev0, ev1;
    check_hip(hipEventCreate(&ev0), "ev0");
    check_hip(hipEventCreate(&ev1), "ev1");

    BenchEntry ra{}, rb{};
    for (int t = 0; t < 5; ++t) {
        auto run_one = [&](auto&& fn, double& dst) {
            check_hip(hipEventRecord(ev0, stream), "rec0");
            for (int i = 0; i < iters; ++i) fn(t * iters + i);
            check_hip(hipEventRecord(ev1, stream), "rec1");
            check_hip(hipEventSynchronize(ev1), "sync1");
            float ms = 0.0f;
            check_hip(hipEventElapsedTime(&ms, ev0, ev1), "elapsed");
            dst = static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
        };
        if ((t & 1) == 0) {
            run_one(fn_a, ra.trials_us[t]);
            run_one(fn_b, rb.trials_us[t]);
        } else {
            run_one(fn_b, rb.trials_us[t]);
            run_one(fn_a, ra.trials_us[t]);
        }
    }
    check_hip(hipEventDestroy(ev0), "d0");
    check_hip(hipEventDestroy(ev1), "d1");
    auto sa = ra.trials_us; std::sort(sa.begin(), sa.end()); ra.median_us = sa[2];
    auto sb = rb.trials_us; std::sort(sb.begin(), sb.end()); rb.median_us = sb[2];
    return {ra, rb};
}

void run_profile_d5(hipStream_t stream) {
    std::cout << "\n=== Production-Matched D5 MoE Profile (5 Interleaved DRAM-Cold Trials, 4-Bank >1.7 GiB, moe_preq=0) ===\n";
    constexpr int kExperts = 256;
    constexpr int kDModel  = 2048;
    constexpr int kDFf     = 512;
    constexpr int kTopK    = 8;
    constexpr int kMaxB    = 4;
    constexpr int kRotSets = 64;
    constexpr int kBanks   = 4;

    std::mt19937 rng(424242u);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    std::vector<float> h_x_f32(kMaxB * kDModel);
    for (auto& v : h_x_f32) v = dist(rng);
    std::vector<__half> h_x_f16;
    host_cast_f32_to_f16(h_x_f32, h_x_f16);

    float *d_x_f32 = nullptr, *d_inter_f32 = nullptr, *d_out_f32 = nullptr, *d_bucket_out = nullptr;
    __half *d_x_f16 = nullptr, *d_inter_f16 = nullptr;
    BlockQ8_1 *d_x_q8 = nullptr, *d_inter_q8 = nullptr;
    float *d_res_hc = nullptr, *d_inject = nullptr, *d_bo2 = nullptr, *d_wnorm = nullptr, *d_part_sq = nullptr;
    __half *d_yf16 = nullptr;
    int8_t *d_yq8_qs = nullptr;
    float *d_yq8_d = nullptr;

    check_hip(hipMalloc(&d_x_f32, h_x_f32.size() * sizeof(float)), "m");
    check_hip(hipMemcpy(d_x_f32, h_x_f32.data(), h_x_f32.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_x_f16, h_x_f16.size() * sizeof(__half)), "m");
    check_hip(hipMemcpy(d_x_f16, h_x_f16.data(), h_x_f16.size() * sizeof(__half), hipMemcpyHostToDevice), "cp");
    check_hip(hipMalloc(&d_x_q8, kMaxB * (kDModel / 32) * sizeof(BlockQ8_1)), "m");
    quant_q8_1_vec(d_x_f32, d_x_q8, kMaxB, kDModel, stream);
    check_hip(hipMalloc(&d_inter_f32, kMaxB * kTopK * kDFf * sizeof(float)), "m");
    check_hip(hipMalloc(&d_inter_f16, kMaxB * kTopK * kDFf * sizeof(__half)), "m");
    check_hip(hipMalloc(&d_inter_q8, kMaxB * kTopK * (kDFf / 32) * sizeof(BlockQ8_1)), "m");
    check_hip(hipMalloc(&d_out_f32, kMaxB * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_bucket_out, kMaxB * kTopK * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_res_hc, kMaxB * 4 * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_inject, kMaxB * 4 * sizeof(float)), "m");
    check_hip(hipMalloc(&d_bo2, kMaxB * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_wnorm, 4 * kDModel * sizeof(float)), "m");
    check_hip(hipMalloc(&d_part_sq, kMaxB * kHcPartialRmsSqSlots * 4 * sizeof(float)), "m");
    check_hip(hipMalloc(&d_yf16, kMaxB * 4 * kDModel * sizeof(__half)), "m");
    check_hip(hipMalloc(&d_yq8_qs, kMaxB * 4 * kDModel * sizeof(int8_t)), "m");
    check_hip(hipMalloc(&d_yq8_d, kMaxB * 4 * (kDModel / 32) * sizeof(float)), "m");
    check_hip(hipMemset(d_res_hc, 0, kMaxB * 4 * kDModel * sizeof(float)), "z");
    check_hip(hipMemset(d_inject, 0, kMaxB * 4 * sizeof(float)), "z");
    check_hip(hipMemset(d_bo2, 0, kMaxB * kDModel * sizeof(float)), "z");
    check_hip(hipMemset(d_wnorm, 0, 4 * kDModel * sizeof(float)), "z");

    HcF16Epilogue f16_epi{d_res_hc, d_inject, d_bo2, d_wnorm, d_part_sq, d_yf16};
    HcCombineEpilogue q8_epi{d_res_hc, d_inject, d_bo2, d_wnorm, d_part_sq, d_yq8_qs, d_yq8_d};

    struct RotRouting {
        int32_t *d_eids = nullptr, *d_off = nullptr, *d_stok = nullptr, *d_s2s = nullptr, *d_aexp = nullptr, *d_nact = nullptr;
        float *d_ewts = nullptr, *d_swts = nullptr;
    };
    const int batches[3] = {1, 2, 4};
    std::array<std::vector<RotRouting>, 3> routings;
    for (int bi = 0; bi < 3; ++bi) {
        const int B = batches[bi];
        routings[bi].resize(kRotSets);
        for (int s = 0; s < kRotSets; ++s) {
            auto& rr = routings[bi][s];
            std::vector<int32_t> he(B * kTopK);
            std::vector<float> hw(B * kTopK, 0.125f);
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < kTopK; ++k) {
                    // Coprime stride (23) across all 256 experts so every iteration is 100% DRAM-cold
                    he[b * kTopK + k] = (s * 23 + b * 7 + k * 31) % kExperts;
                }
            }
            check_hip(hipMalloc(&rr.d_eids, he.size() * sizeof(int32_t)), "m");
            check_hip(hipMemcpy(rr.d_eids, he.data(), he.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp");
            check_hip(hipMalloc(&rr.d_ewts, hw.size() * sizeof(float)), "m");
            check_hip(hipMemcpy(rr.d_ewts, hw.data(), hw.size() * sizeof(float), hipMemcpyHostToDevice), "cp");
            check_hip(hipMalloc(&rr.d_off, (kExperts + 1) * sizeof(int32_t)), "m");
            check_hip(hipMalloc(&rr.d_stok, B * kTopK * sizeof(int32_t)), "m");
            check_hip(hipMalloc(&rr.d_swts, B * kTopK * sizeof(float)), "m");
            check_hip(hipMalloc(&rr.d_s2s, B * kTopK * sizeof(int32_t)), "m");
            check_hip(hipMalloc(&rr.d_aexp, kExperts * sizeof(int32_t)), "m");
            check_hip(hipMalloc(&rr.d_nact, sizeof(int32_t)), "m");
            moe_build_buckets_gpu(rr.d_eids, rr.d_ewts, rr.d_off, rr.d_stok, rr.d_swts, rr.d_s2s,
                                  B, kExperts, kTopK, stream, rr.d_aexp, rr.d_nact);
        }
    }
    check_hip(hipStreamSynchronize(stream), "rot init");

    // Store per-dtype medians for 40-layer UD-IQ4_XS and UD-IQ3_XXS projections (B=1,2,4, NT=true)
    struct DtStat {
        double gu_q8[3]{}, gu_f16[3]{}, gu_f16_nt0[3]{};
        double dn_q8[3]{}, dn_f16[3]{}, dn_f16_nt0[3]{};
        double dn_epi_q8[3]{}, dn_epi_f16[3]{};
        double bkt_f16[3]{}; // full bucketed gate_up+down+gather+build
    };
    DtStat st_iq4xs{}, st_q4k{}, st_iq3xxs{}, st_iq3s{};

    const std::pair<GgmlType, DtStat*> dts[4] = {
        {GgmlType::IQ4_XS,  &st_iq4xs},
        {GgmlType::Q4_K,    &st_q4k},
        {GgmlType::IQ3_XXS, &st_iq3xxs},
        {GgmlType::IQ3_S,   &st_iq3s},
    };

    std::cout << "| Dtype   | Op              | B | NT | q8_prod (us) | f16_fdot2 (us) | Delta   | f16 trials (us) |\n";
    std::cout << "|---------|-----------------|---|----|--------------|----------------|---------|-----------------|\n";

    auto print_tr = [](const char* dt_name, const char* op, int B, int nt,
                       const BenchEntry& qa, const BenchEntry& fb) {
        const double pct = (fb.median_us - qa.median_us) / qa.median_us * 100.0;
        std::cout << "| " << std::left << std::setw(7) << dt_name
                  << " | " << std::setw(15) << op
                  << " | " << std::right << B
                  << " | " << std::setw(2) << nt
                  << " | " << std::fixed << std::setprecision(2) << std::setw(12) << qa.median_us
                  << " | " << std::setw(14) << fb.median_us
                  << " | " << std::showpos << std::setprecision(1) << std::setw(6) << pct << "%"
                  << std::noshowpos << " | ";
        for (int i = 0; i < 5; ++i) {
            std::cout << std::setprecision(2) << fb.trials_us[i] << (i < 4 ? "," : "");
        }
        std::cout << " |\n";
    };

    for (auto [dt, st] : dts) {
        const size_t gu_total = static_cast<size_t>(kExperts) * ggml_expert_bytes(dt, kDFf, kDModel);
        const size_t dn_total = static_cast<size_t>(kExperts) * ggml_expert_bytes(dt, kDModel, kDFf);
        std::vector<uint8_t> h_tmp(std::max(gu_total, dn_total));
        fill_random_quant_weights(dt, h_tmp, 3333u + static_cast<uint32_t>(dt));

        void *d_wg[kBanks]{}, *d_wu[kBanks]{}, *d_wd[kBanks]{};
        TensorRef wg_ref[kBanks], wu_ref[kBanks], wd_ref[kBanks];
        for (int bk = 0; bk < kBanks; ++bk) {
            check_hip(hipMalloc(&d_wg[bk], gu_total), "m");
            check_hip(hipMalloc(&d_wu[bk], gu_total), "m");
            check_hip(hipMalloc(&d_wd[bk], dn_total), "m");
            check_hip(hipMemcpy(d_wg[bk], h_tmp.data(), gu_total, hipMemcpyHostToDevice), "cp");
            check_hip(hipMemcpy(d_wu[bk], h_tmp.data(), gu_total, hipMemcpyHostToDevice), "cp");
            check_hip(hipMemcpy(d_wd[bk], h_tmp.data(), dn_total, hipMemcpyHostToDevice), "cp");
            wg_ref[bk] = TensorRef{d_wg[bk], dt, kDFf, kDModel, kExperts, false};
            wu_ref[bk] = TensorRef{d_wu[bk], dt, kDFf, kDModel, kExperts, false};
            wd_ref[bk] = TensorRef{d_wd[bk], dt, kDModel, kDFf, kExperts, false};
        }
        quant_moe_gate_up_silu_f16(wg_ref[0], wu_ref[0], d_x_f16, routings[2][0].d_eids,
                                   d_inter_f32, kMaxB, kTopK, stream, d_inter_f16, true);
        quant_q8_1_vec(d_inter_f32, d_inter_q8, kMaxB * kTopK, kDFf, stream);
        // Clock-warmup (~30-50ms) so trial 0 never suffers from idle clock ramp
        for (int w = 0; w < 128; ++w) {
            const int bk = w & (kBanks - 1);
            const auto& rr = routings[2][w % kRotSets];
            quant_moe_gate_up_silu_f16(wg_ref[bk], wu_ref[bk], d_x_f16, rr.d_eids,
                                       nullptr, kMaxB, kTopK, stream, d_inter_f16, true);
            quant_moe_down_weighted_sum_f16(wd_ref[bk], d_inter_f16, rr.d_eids, rr.d_ewts,
                                            d_out_f32, kMaxB, kTopK, stream, false, true);
        }
        check_hip(hipStreamSynchronize(stream), "prep");

        const int iters = 40;
        for (int bi = 0; bi < 3; ++bi) {
            const int B = batches[bi];
            for (int nt_i = 1; nt_i >= 0; --nt_i) {
                const bool nt = (nt_i != 0);
                // 1. gate_up_silu (production default moe_preq=0 q8_1 vs f16 with out_f16_opt)
                auto [gu_q, gu_f] = measure_5trial_interleaved(
                    iters, stream,
                    [&](int step) {
                        const int bk = step & (kBanks - 1);
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_gate_up_silu_q8_1_nt(wg_ref[bk], wu_ref[bk], d_x_q8, rr.d_eids,
                                                       d_inter_f32, B, kTopK, nt, stream, nullptr);
                    },
                    [&](int step) {
                        const int bk = step & (kBanks - 1);
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_gate_up_silu_f16(wg_ref[bk], wu_ref[bk], d_x_f16, rr.d_eids,
                                                   nullptr, B, kTopK, stream, d_inter_f16, nt);
                    });
                print_tr(ggml_type_name(dt), "gate_up_silu", B, nt_i, gu_q, gu_f);
                if (nt) { st->gu_q8[bi] = gu_q.median_us; st->gu_f16[bi] = gu_f.median_us; }
                else    { st->gu_f16_nt0[bi] = gu_f.median_us; }

                // 2. down_weighted_sum (no epi: production default moe_preq=0 RegQuant512 q8_1 vs f16)
                auto [dn_q, dn_f] = measure_5trial_interleaved(
                    iters, stream,
                    [&](int step) {
                        const int bk = step & (kBanks - 1);
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_down_weighted_sum(wd_ref[bk], d_inter_f32, rr.d_eids, rr.d_ewts,
                                                    d_out_f32, B, kTopK, stream, false, GemvActMode::q8_1_dp4a, nt);
                    },
                    [&](int step) {
                        const int bk = step & (kBanks - 1);
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_down_weighted_sum_f16(wd_ref[bk], d_inter_f16, rr.d_eids, rr.d_ewts,
                                                        d_out_f32, B, kTopK, stream, false, nt);
                    });
                print_tr(ggml_type_name(dt), "down_no_epi", B, nt_i, dn_q, dn_f);
                if (nt) { st->dn_q8[bi] = dn_q.median_us; st->dn_f16[bi] = dn_f.median_us; }
                else    { st->dn_f16_nt0[bi] = dn_f.median_us; }

                // 3. down_weighted_sum WITH HcF16Epilogue (NT=true, plus NT=false on B=1)
                if (nt || B == 1) {
                    auto [de_q, de_f] = measure_5trial_interleaved(
                        iters, stream,
                        [&](int step) {
                            const int bk = step & (kBanks - 1);
                            const auto& rr = routings[bi][step % kRotSets];
                            quant_moe_down_weighted_sum(wd_ref[bk], d_inter_f32, rr.d_eids, rr.d_ewts,
                                                        nullptr, B, kTopK, stream, false, GemvActMode::q8_1_dp4a, nt, &q8_epi);
                        },
                        [&](int step) {
                            const int bk = step & (kBanks - 1);
                            const auto& rr = routings[bi][step % kRotSets];
                            quant_moe_down_weighted_sum_f16(wd_ref[bk], d_inter_f16, rr.d_eids, rr.d_ewts,
                                                            nullptr, B, kTopK, stream, false, nt, &f16_epi);
                        });
                    print_tr(ggml_type_name(dt), "down_hc_epi", B, nt_i, de_q, de_f);
                    if (nt) { st->dn_epi_q8[bi] = de_q.median_us; st->dn_epi_f16[bi] = de_f.median_us; }
                }
            }
            // 4. Bucketed f16 (build + ver_gu + ver_dn + gather) vs non-bucketed f16 (gu + dn) for B>=2
            if (B >= 2) {
                const int max_act = std::min(kExperts, B * kTopK);
                auto [nb_f, bk_f] = measure_5trial_interleaved(
                    iters, stream,
                    [&](int step) {
                        const int bk = step & (kBanks - 1);
                        const auto& rr = routings[bi][step % kRotSets];
                        quant_moe_gate_up_silu_f16(wg_ref[bk], wu_ref[bk], d_x_f16, rr.d_eids,
                                                   nullptr, B, kTopK, stream, d_inter_f16, true);
                        quant_moe_down_weighted_sum_f16(wd_ref[bk], d_inter_f16, rr.d_eids, rr.d_ewts,
                                                        d_out_f32, B, kTopK, stream, false, true);
                    },
                    [&](int step) {
                        const int bk = step & (kBanks - 1);
                        const auto& rr = routings[bi][step % kRotSets];
                        moe_build_buckets_gpu(rr.d_eids, rr.d_ewts, rr.d_off, rr.d_stok, nullptr, rr.d_s2s,
                                              B, kExperts, kTopK, stream, rr.d_aexp, rr.d_nact);
                        quant_moe_verify_gate_up_silu_f16(wg_ref[bk], wu_ref[bk], d_x_f16,
                                                          rr.d_off, rr.d_stok, rr.d_aexp, rr.d_nact,
                                                          nullptr, max_act, stream, d_inter_f16, true);
                        quant_moe_verify_down_f16(wd_ref[bk], d_inter_f16, rr.d_off,
                                                  rr.d_aexp, rr.d_nact, d_bucket_out, max_act, stream, true);
                        moe_gather_weighted_sum(d_bucket_out, rr.d_s2s, rr.d_ewts,
                                                d_out_f32, B, kTopK, kDModel, stream);
                    });
                print_tr(ggml_type_name(dt), "nonbkt_vs_bkt", B, 1, nb_f, bk_f);
                st->bkt_f16[bi] = bk_f.median_us;
            }
        }
        for (int bk = 0; bk < kBanks; ++bk) {
            check_hip(hipFree(d_wd[bk]), "f");
            check_hip(hipFree(d_wu[bk]), "f");
            check_hip(hipFree(d_wg[bk]), "f");
        }
    }

    std::cout << "\n=== 40-Layer Projected MoE Totals (us/step, NT=true) ===\n";
    for (int bi = 0; bi < 3; ++bi) {
        const int B = batches[bi];
        const double iq4_gu_q8  = 40.0 * st_iq4xs.gu_q8[bi];
        const double iq4_gu_f16 = 40.0 * st_iq4xs.gu_f16[bi];
        const double iq4_dn_q8  = 40.0 * st_q4k.dn_q8[bi];
        const double iq4_dn_f16 = 40.0 * st_q4k.dn_f16[bi];
        const double iq4_de_q8  = 40.0 * st_q4k.dn_epi_q8[bi];
        const double iq4_de_f16 = 40.0 * st_q4k.dn_epi_f16[bi];

        const double iq3_gu_q8  = 24.0 * st_iq3xxs.gu_q8[bi]  + 8.0 * st_iq3s.gu_q8[bi]  + 8.0 * st_iq4xs.gu_q8[bi];
        const double iq3_gu_f16 = 24.0 * st_iq3xxs.gu_f16[bi] + 8.0 * st_iq3s.gu_f16[bi] + 8.0 * st_iq4xs.gu_f16[bi];
        const double iq3_dn_q8  = 24.0 * st_iq3s.dn_q8[bi]    + 8.0 * st_iq4xs.dn_q8[bi] + 8.0 * st_q4k.dn_q8[bi];
        const double iq3_dn_f16 = 24.0 * st_iq3s.dn_f16[bi]   + 8.0 * st_iq4xs.dn_f16[bi]+ 8.0 * st_q4k.dn_f16[bi];

        std::cout << std::fixed << std::setprecision(1);
        std::cout << "UD-IQ4_XS  B=" << B
                  << " | gu: " << iq4_gu_q8 << " -> " << iq4_gu_f16 << " (" << std::showpos << (iq4_gu_f16 - iq4_gu_q8) << std::noshowpos << " us)"
                  << " | dn(no_epi): " << iq4_dn_q8 << " -> " << iq4_dn_f16 << " (" << std::showpos << (iq4_dn_f16 - iq4_dn_q8) << std::noshowpos << " us)"
                  << " | tot: " << (iq4_gu_q8 + iq4_dn_q8) << " -> " << (iq4_gu_f16 + iq4_dn_f16)
                  << " (" << std::showpos << ((iq4_gu_f16 + iq4_dn_f16) - (iq4_gu_q8 + iq4_dn_q8)) << std::noshowpos << " us)"
                  << " | dn(hc_epi): " << iq4_de_q8 << " -> " << iq4_de_f16 << " (" << std::showpos << (iq4_de_f16 - iq4_de_q8) << std::noshowpos << " us)\n";
        std::cout << "UD-IQ3_XXS B=" << B
                  << " | gu: " << iq3_gu_q8 << " -> " << iq3_gu_f16 << " (" << std::showpos << (iq3_gu_f16 - iq3_gu_q8) << std::noshowpos << " us)"
                  << " | dn(no_epi): " << iq3_dn_q8 << " -> " << iq3_dn_f16 << " (" << std::showpos << (iq3_dn_f16 - iq3_dn_q8) << std::noshowpos << " us)"
                  << " | tot: " << (iq3_gu_q8 + iq3_dn_q8) << " -> " << (iq3_gu_f16 + iq3_dn_f16)
                  << " (" << std::showpos << ((iq3_gu_f16 + iq3_dn_f16) - (iq3_gu_q8 + iq3_dn_q8)) << std::noshowpos << " us)\n";
    }

    for (int bi = 0; bi < 3; ++bi) {
        for (auto& rr : routings[bi]) {
            check_hip(hipFree(rr.d_nact), "f"); check_hip(hipFree(rr.d_aexp), "f");
            check_hip(hipFree(rr.d_s2s), "f"); check_hip(hipFree(rr.d_swts), "f");
            check_hip(hipFree(rr.d_stok), "f"); check_hip(hipFree(rr.d_off), "f");
            check_hip(hipFree(rr.d_ewts), "f"); check_hip(hipFree(rr.d_eids), "f");
        }
    }
    check_hip(hipFree(d_yq8_d), "f"); check_hip(hipFree(d_yq8_qs), "f");
    check_hip(hipFree(d_yf16), "f"); check_hip(hipFree(d_part_sq), "f");
    check_hip(hipFree(d_wnorm), "f"); check_hip(hipFree(d_bo2), "f");
    check_hip(hipFree(d_inject), "f"); check_hip(hipFree(d_res_hc), "f");
    check_hip(hipFree(d_bucket_out), "f"); check_hip(hipFree(d_out_f32), "f");
    check_hip(hipFree(d_inter_q8), "f"); check_hip(hipFree(d_inter_f16), "f"); check_hip(hipFree(d_inter_f32), "f");
    check_hip(hipFree(d_x_q8), "f"); check_hip(hipFree(d_x_f16), "f"); check_hip(hipFree(d_x_f32), "f");
}

} // namespace

int main(int argc, char** argv) try {
    bool run_tests = true;
    bool run_bench = true;
    bool run_prof  = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tests-only") == 0) run_bench = false;
        if (std::strcmp(argv[i], "--bench-only") == 0) run_tests = false;
        if (std::strcmp(argv[i], "--profile-d5") == 0) { run_tests = false; run_bench = false; run_prof = true; }
    }

    hipDeviceProp_t prop{};
    check_hip(hipGetDeviceProperties(&prop, 0), "get prop");
    std::cout << "Device: " << prop.name << " (" << prop.gcnArchName << ")\n";

    hipStream_t stream = nullptr;
    check_hip(hipStreamCreate(&stream), "stream create");

    if (run_tests) {
        run_parity_and_bitexact_tests(stream);
        run_offload_and_hc_epilogue_tests(stream);
        run_hip_graph_test(stream);
    }
    if (run_bench) {
        run_benchmarks(stream);
    }
    if (run_prof) {
        run_profile_d5(stream);
    }

    check_hip(hipStreamDestroy(stream), "stream destroy");
    std::cout << "\nALL CHECKS PASSED!\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
}
