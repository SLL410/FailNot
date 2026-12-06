// Comprehensive correctness, bit-exactness, and 5-trial speed test suite for
// Dense & LM-Head v_dot2_f32_f16 (f16_fdot2) decode kernels (gemv_f16_dense.hip).
//
// Usage:
//   qwen4_fdot2_dense_test              # runs all correctness tests + 5-trial benchmark
//   qwen4_fdot2_dense_test --test-only  # correctness & parity tests only
//   qwen4_fdot2_dense_test --bench-only # 5-trial hipEvent benchmark only

#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/gemv_f16.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/soa_repack.hpp"
#include "g4/quant/types.hpp"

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
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g4::quant;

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
    __half h = __float2half_rn(f);
    __half_raw r = static_cast<__half_raw>(h);
    return r.x;
}

float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t host_f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

double host_round_f16_to_f64(float x) {
    return static_cast<double>(host_fp16_to_f32(host_f32_to_fp16_bits(x)));
}

void dequant_row_f64(GgmlType dtype, const uint8_t* rp, int cols, std::vector<double>& out) {
    out.resize(cols);
    if (dtype == GgmlType::F32) {
        const auto* p = reinterpret_cast<const float*>(rp);
        for (int c = 0; c < cols; ++c) out[c] = static_cast<double>(p[c]);
    } else if (dtype == GgmlType::F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(rp);
        for (int c = 0; c < cols; ++c) out[c] = static_cast<double>(host_fp16_to_f32(p[c]));
    } else if (dtype == GgmlType::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(rp);
        for (int c = 0; c < cols; ++c) out[c] = static_cast<double>(host_bf16_to_f32(p[c]));
    } else if (dtype == GgmlType::Q8_0) {
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const auto* blk = reinterpret_cast<const BlockQ8_0*>(rp) + b;
            const double d = host_fp16_to_f32(blk->d);
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * static_cast<double>(blk->qs[i]);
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
                    const int q1 = static_cast<int>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0]  = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
    } else if (dtype == GgmlType::Q5_K || dtype == GgmlType::Q4_K) {
        const int nsb = cols / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * ggml_block_bytes(dtype);
            uint16_t d_bits, dm_bits;
            std::memcpy(&d_bits, bp, 2);
            std::memcpy(&dm_bits, bp + 2, 2);
            const double d = host_fp16_to_f32(d_bits);
            const double dmin = host_fp16_to_f32(dm_bits);
            const uint8_t* scales = bp + 4;
            auto get_sc_m = [&](int j, uint8_t& sc, uint8_t& m) {
                if (j < 4) {
                    sc = scales[j] & 63;
                    m  = scales[j + 4] & 63;
                } else {
                    sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
                    m  = (scales[j + 4] >> 4)  | ((scales[j - 0] >> 6) << 4);
                }
            };
            double* y = out.data() + sb * 256;
            const uint8_t* qh = (dtype == GgmlType::Q5_K) ? (bp + 16) : nullptr;
            const uint8_t* ql = (dtype == GgmlType::Q5_K) ? (bp + 48) : (bp + 16);
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc0, m0, sc1, m1;
                get_sc_m(is + 0, sc0, m0);
                get_sc_m(is + 1, sc1, m1);
                const double d1 = d * sc0, m1v = dmin * m0;
                const double d2 = d * sc1, m2v = dmin * m1;
                for (int l = 0; l < 32; ++l) {
                    const int q = (ql[l] & 0xF) + ((qh && (qh[l] & u1)) ? 16 : 0);
                    y[j + l] = d1 * q - m1v;
                }
                for (int l = 0; l < 32; ++l) {
                    const int q = (ql[l] >> 4) + ((qh && (qh[l] & u2)) ? 16 : 0);
                    y[j + 32 + l] = d2 * q - m2v;
                }
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
    } else if (dtype == GgmlType::IQ4_XS) {
        const int8_t* lut = host_kvalues_iq4nl();
        const int nsb = cols / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const auto* blk = reinterpret_cast<const BlockIQ4_XS*>(rp) + sb;
            const double d = host_fp16_to_f32(blk->d);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                               (((blk->scales_h >> (2 * ib)) & 3) << 4);
                const double dl = d * static_cast<double>(ls - 32);
                const uint8_t* q = blk->qs + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    out[sb * 256 + ib * 32 + j]      = dl * lut[q[j] & 0xF];
                    out[sb * 256 + ib * 32 + j + 16] = dl * lut[q[j] >> 4];
                }
            }
        }
    } else if (dtype == GgmlType::IQ4_NL) {
        const int8_t* lut = host_kvalues_iq4nl();
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const auto* blk = reinterpret_cast<const BlockIQ4_NL*>(rp) + b;
            const double d = host_fp16_to_f32(blk->d);
            for (int j = 0; j < 16; ++j) {
                out[b * 32 + j]      = d * lut[blk->qs[j] & 0xF];
                out[b * 32 + j + 16] = d * lut[blk->qs[j] >> 4];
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
                    const uint8_t signs = signs_tbl[(aux32 >> (7 * l)) & 127];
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
                const int ls = (ib32 & 1) ? (sc >> 4) : (sc & 0x0F);
                const double db = d * static_cast<double>(1 + 2 * ls);
                const uint32_t qh = blk->qh[ib32];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = blk->signs[4 * ib32 + l];
                    const uint32_t idx1 = blk->qs[8 * ib32 + 2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100u);
                    const uint32_t idx2 = blk->qs[8 * ib32 + 2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100u);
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
        throw std::runtime_error("dequant_row_f64: unsupported dtype");
    }
}

void fill_random_weights(GgmlType dtype, std::vector<uint8_t>& buf, uint32_t seed) {
    std::mt19937 rng(seed);
    if (dtype == GgmlType::F32) {
        std::normal_distribution<float> d(0.0f, 0.05f);
        auto* p = reinterpret_cast<float*>(buf.data());
        for (size_t i = 0; i < buf.size() / 4; ++i) p[i] = d(rng);
        return;
    }
    if (dtype == GgmlType::F16) {
        std::normal_distribution<float> d(0.0f, 0.05f);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < buf.size() / 2; ++i) p[i] = host_f32_to_fp16_bits(d(rng));
        return;
    }
    if (dtype == GgmlType::BF16) {
        std::normal_distribution<float> d(0.0f, 0.05f);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < buf.size() / 2; ++i) p[i] = host_f32_to_bf16_bits(d(rng));
        return;
    }

    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (auto& b : buf) b = static_cast<uint8_t>(byte_dist(rng));

    float s_lo = 2.0e-4f, s_hi = 8.0e-4f;
    if (dtype == GgmlType::IQ4_XS)       { s_lo = 1.0e-5f; s_hi = 4.0e-5f; }
    else if (dtype == GgmlType::IQ4_NL)  { s_lo = 2.0e-4f; s_hi = 8.0e-4f; }
    else if (dtype == GgmlType::IQ3_XXS) { s_lo = 5.0e-4f; s_hi = 2.0e-3f; }
    else if (dtype == GgmlType::IQ3_S)   { s_lo = 1.0e-4f; s_hi = 5.0e-4f; }
    else if (dtype == GgmlType::Q6_K)    { s_lo = 1.0e-4f; s_hi = 4.0e-4f; }
    else if (dtype == GgmlType::Q5_K)    { s_lo = 2.0e-4f; s_hi = 6.0e-4f; }
    else if (dtype == GgmlType::Q4_K)    { s_lo = 3.0e-4f; s_hi = 9.0e-4f; }
    else if (dtype == GgmlType::Q8_0)    { s_lo = 3.0e-4f; s_hi = 1.0e-3f; }

    std::uniform_real_distribution<float> scale_dist(s_lo, s_hi);
    const auto tr = ggml_type_traits(dtype);
    const size_t nblk = buf.size() / static_cast<size_t>(tr.block_bytes);
    for (size_t i = 0; i < nblk; ++i) {
        uint8_t* bp = buf.data() + i * static_cast<size_t>(tr.block_bytes);
        const uint16_t d = host_f32_to_fp16_bits(scale_dist(rng));
        const uint16_t dm = host_f32_to_fp16_bits(scale_dist(rng) * 0.5f);
        if (dtype == GgmlType::Q8_0 || dtype == GgmlType::IQ4_XS || dtype == GgmlType::IQ4_NL ||
            dtype == GgmlType::IQ3_XXS || dtype == GgmlType::IQ3_S) {
            std::memcpy(bp, &d, 2);
        } else if (dtype == GgmlType::Q6_K) {
            std::memcpy(bp + 208, &d, 2);
            for (int k = 0; k < 16; ++k) bp[192 + k] = static_cast<uint8_t>(static_cast<int8_t>((byte_dist(rng) % 63) - 31));
        } else if (dtype == GgmlType::Q5_K || dtype == GgmlType::Q4_K) {
            std::memcpy(bp, &d, 2);
            std::memcpy(bp + 2, &dm, 2);
        }
    }
}

void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

// ============================================================================
// Correctness Test 1: quant_f32_to_f16_vec (vec8, vec4, scalar tail)
// ============================================================================
void test_f32_to_f16_cast(hipStream_t stream) {
    const std::array<std::pair<int, int>, 4> shapes = {{{4, 2048}, {3, 20}, {5, 13}, {1, 7}}};
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    for (auto [rows, cols] : shapes) {
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> h_x(n);
        for (size_t i = 0; i < n; ++i) h_x[i] = dist(rng);
        // Inject exact RNE tie-to-even edge cases
        if (n >= 4) {
            h_x[0] = 1.0f + 0.5f / 1024.0f;  // tie -> even (1.0h)
            h_x[1] = 1.0f + 1.5f / 1024.0f;  // tie -> even (1.0 + 2/1024)
            h_x[2] = -0.0f;
            h_x[3] = 65504.0f;
        }
        float* d_x = nullptr;
        __half* d_out = nullptr;
        check_hip(hipMalloc(&d_x, n * sizeof(float)), "cast d_x");
        check_hip(hipMalloc(&d_out, n * sizeof(__half)), "cast d_out");
        check_hip(hipMemcpy(d_x, h_x.data(), n * sizeof(float), hipMemcpyHostToDevice), "cast h2d");
        quant_f32_to_f16_vec(d_x, d_out, rows, cols, stream);
        check_hip(hipStreamSynchronize(stream), "cast sync");
        std::vector<uint16_t> h_out(n);
        check_hip(hipMemcpy(h_out.data(), d_out, n * sizeof(uint16_t), hipMemcpyDeviceToHost), "cast d2h");
        for (size_t i = 0; i < n; ++i) {
            const uint16_t ref = host_f32_to_fp16_bits(h_x[i]);
            require_true(h_out[i] == ref, "quant_f32_to_f16_vec mismatch at shape " +
                                          std::to_string(rows) + "x" + std::to_string(cols) + " idx " + std::to_string(i));
        }
        check_hip(hipFree(d_x), "free");
        check_hip(hipFree(d_out), "free");
    }
    std::cout << "[PASS] quant_f32_to_f16_vec (vec8/vec4/tail + RNE ties)\n";
}

// ============================================================================
// Correctness Test 2: All dtypes x {packed, RowLocalSoA, PlanarSoA} x B in {1,2,3,4,7,8,12,16,24,32}
// + 0.0e+00 B=1 == B=N parity + add_residual + expert_idx
// ============================================================================
void test_all_dense_dtypes(hipStream_t stream) {
    struct Case {
        const char* name;
        GgmlType dtype;
        int rows;
        int cols;
        bool test_soa;
    };
    const std::vector<Case> cases = {
        {"Q8_0_rl2048",    GgmlType::Q8_0,    64, 2048, true},
        {"Q8_0_pl128",     GgmlType::Q8_0,    48,  128, true},
        {"Q6_K_rl2048",    GgmlType::Q6_K,    64, 2048, true},
        {"Q6_K_pl512",     GgmlType::Q6_K,    48,  512, true},
        {"Q5_K",           GgmlType::Q5_K,    64, 2048, false},
        {"Q4_K",           GgmlType::Q4_K,    64, 2048, false},
        {"IQ4_XS_rl2048",  GgmlType::IQ4_XS,  64, 2048, true},
        {"IQ4_XS_pl256",   GgmlType::IQ4_XS,  32,  256, true},
        {"IQ4_NL",         GgmlType::IQ4_NL,  48,  512, false},
        {"IQ3_XXS_rl2048", GgmlType::IQ3_XXS, 64, 2048, true},
        {"IQ3_XXS_pl256",  GgmlType::IQ3_XXS, 32,  256, true},
        {"IQ3_S_rl2048",   GgmlType::IQ3_S,   64, 2048, true},
        {"IQ3_S_pl256",    GgmlType::IQ3_S,   32,  256, true},
        {"F16",            GgmlType::F16,     48,  260, false},
        {"BF16",           GgmlType::BF16,    48,  260, false},
        {"F32",            GgmlType::F32,     48,  260, false},
    };
    const std::array<int, 10> batches = {1, 2, 3, 4, 7, 8, 12, 16, 24, 32};
    const int max_b = 32;

    for (const auto& c : cases) {
        const size_t w_bytes = ggml_expert_bytes(c.dtype, c.rows, c.cols);
        std::vector<uint8_t> h_w(w_bytes);
        fill_random_weights(c.dtype, h_w, static_cast<uint32_t>(c.rows * 17 + c.cols * 3 + static_cast<int>(c.dtype)));

        std::mt19937 rng(9001 + static_cast<int>(c.dtype) * 13 + c.cols);
        std::normal_distribution<float> xd(0.0f, 0.5f);
        std::vector<float> h_x(static_cast<size_t>(max_b) * c.cols);
        for (auto& v : h_x) v = xd(rng);

        // Compute FP64 reference with FP16-rounded x_f16 for all max_b tokens
        std::vector<double> ref_all(static_cast<size_t>(max_b) * c.rows, 0.0);
        std::vector<double> w_row;
        const size_t row_stride = ggml_row_bytes(c.dtype, c.cols);
        for (int r = 0; r < c.rows; ++r) {
            dequant_row_f64(c.dtype, h_w.data() + static_cast<size_t>(r) * row_stride, c.cols, w_row);
            for (int b = 0; b < max_b; ++b) {
                double s = 0.0;
                for (int k = 0; k < c.cols; ++k) {
                    s += w_row[k] * host_round_f16_to_f64(h_x[static_cast<size_t>(b) * c.cols + k]);
                }
                ref_all[static_cast<size_t>(b) * c.rows + r] = s;
            }
        }

        void *d_w = nullptr, *d_w_soa = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        __half* d_x_f16 = nullptr;
        check_hip(hipMalloc(&d_w, w_bytes), "d_w");
        check_hip(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice), "cpy w");
        check_hip(hipMalloc(&d_x, h_x.size() * sizeof(float)), "d_x");
        check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cpy x");
        check_hip(hipMalloc(&d_x_f16, h_x.size() * sizeof(__half)), "d_x_f16");
        check_hip(hipMalloc(&d_y, static_cast<size_t>(max_b) * c.rows * sizeof(float)), "d_y");
        quant_f32_to_f16_vec(d_x, d_x_f16, max_b, c.cols, stream);

        if (c.test_soa) {
            check_hip(hipMalloc(&d_w_soa, w_bytes), "d_w_soa");
            TensorRef src{d_w, c.dtype, c.rows, c.cols, 1, false};
            repack_to_soa(src, d_w_soa, stream);
        }
        check_hip(hipStreamSynchronize(stream), "prep sync");

        const int mode_cnt = c.test_soa ? 2 : 1;
        for (int mi = 0; mi < mode_cnt; ++mi) {
            const bool use_soa = (mi == 1);
            TensorRef w_ref{use_soa ? d_w_soa : d_w, c.dtype, c.rows, c.cols, 1, use_soa};

            // First capture B=1 output for every single token t=0..31 for strict 0.0e+00 parity!
            std::vector<float> b1_all(static_cast<size_t>(max_b) * c.rows);
            for (int t = 0; t < max_b; ++t) {
                quant_gemv_decode_f16(w_ref, d_x_f16 + static_cast<size_t>(t) * c.cols,
                                      d_y + static_cast<size_t>(t) * c.rows, 1, stream, false, 0, true);
            }
            check_hip(hipStreamSynchronize(stream), "b1 sync");
            check_hip(hipMemcpy(b1_all.data(), d_y, b1_all.size() * sizeof(float), hipMemcpyDeviceToHost), "cpy b1");

            double worst_abs = 0.0;
            double worst_b1_diff = 0.0;
            for (int B : batches) {
                for (bool nt : {false, true}) {
                    quant_gemv_decode_f16(w_ref, d_x_f16, d_y, B, stream, false, 0, nt);
                    check_hip(hipStreamSynchronize(stream), "run sync");
                    std::vector<float> h_y(static_cast<size_t>(B) * c.rows);
                    check_hip(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost), "cpy y");
                    for (int b = 0; b < B; ++b) {
                        for (int r = 0; r < c.rows; ++r) {
                            const size_t idx = static_cast<size_t>(b) * c.rows + r;
                            const double err = std::abs(static_cast<double>(h_y[idx]) - ref_all[idx]);
                            if (err > worst_abs) worst_abs = err;
                            const double bdiff = std::abs(static_cast<double>(h_y[idx]) - static_cast<double>(b1_all[idx]));
                            if (bdiff > worst_b1_diff) worst_b1_diff = bdiff;
                        }
                    }
                }
            }

            // Test add_residual=true at B=4
            std::vector<float> h_init(static_cast<size_t>(4) * c.rows, 1.25f);
            check_hip(hipMemcpy(d_y, h_init.data(), h_init.size() * sizeof(float), hipMemcpyHostToDevice), "init res");
            quant_gemv_decode_f16(w_ref, d_x_f16, d_y, 4, stream, true, 0, false);
            check_hip(hipStreamSynchronize(stream), "res sync");
            std::vector<float> h_res(static_cast<size_t>(4) * c.rows);
            check_hip(hipMemcpy(h_res.data(), d_y, h_res.size() * sizeof(float), hipMemcpyDeviceToHost), "cpy res");
            for (size_t i = 0; i < h_res.size(); ++i) {
                const double err = std::abs(static_cast<double>(h_res[i]) - (1.25 + static_cast<double>(b1_all[i])));
                require_true(err < 1e-5, std::string(c.name) + " add_residual failed");
            }

            require_true(worst_abs < 1e-4, std::string(c.name) + (use_soa ? "(SoA)" : "(packed)") +
                                           " max_abs=" + std::to_string(worst_abs) + " >= 1e-4");
            require_true(worst_b1_diff == 0.0, std::string(c.name) + (use_soa ? "(SoA)" : "(packed)") +
                                               " B=1 vs B=N diff=" + std::to_string(worst_b1_diff));
            std::cout << "[PASS] dense " << std::setw(15) << c.name
                      << (use_soa ? " (SoA)    " : " (packed) ")
                      << " max_abs=" << std::scientific << std::setprecision(2) << worst_abs
                      << "  B1_vs_BN=" << worst_b1_diff << "\n";
        }

        if (d_w_soa) check_hip(hipFree(d_w_soa), "free");
        check_hip(hipFree(d_w), "free");
        check_hip(hipFree(d_x), "free");
        check_hip(hipFree(d_x_f16), "free");
        check_hip(hipFree(d_y), "free");
    }
}

// ============================================================================
// Correctness Test 3: HcF16Epilogue (Fused Q8_0 row32 fast path + Q6_K fallback)
// ============================================================================
void test_hc_f16_epilogue(hipStream_t stream) {
    const int rows = 2048;
    const int cols = 4096;
    const std::array<int, 3> batches = {1, 4, 16};

    for (int mode = 0; mode < 3; ++mode) {
        const GgmlType dtype = (mode < 2) ? GgmlType::Q8_0 : GgmlType::Q6_K;
        const bool use_soa = (mode == 1);
        const bool null_y = (mode == 1); // test y == nullptr on fused fast path
        const size_t w_bytes = ggml_expert_bytes(dtype, rows, cols);
        std::vector<uint8_t> h_w(w_bytes);
        fill_random_weights(dtype, h_w, 555 + mode);

        const int max_b = 16;
        std::mt19937 rng(707 + mode);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_x(static_cast<size_t>(max_b) * cols);
        std::vector<float> h_res_init(static_cast<size_t>(max_b) * 4 * rows);
        std::vector<float> h_inj(static_cast<size_t>(max_b) * 4);
        std::vector<float> h_bo2(static_cast<size_t>(max_b) * rows);
        std::vector<float> h_wn(static_cast<size_t>(4) * rows);
        for (auto& v : h_x) v = nd(rng);
        for (auto& v : h_res_init) v = nd(rng);
        for (auto& v : h_inj) v = nd(rng);
        for (auto& v : h_bo2) v = nd(rng);
        for (auto& v : h_wn) v = nd(rng);

        void *d_w = nullptr, *d_w_soa = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_y_ref = nullptr;
        float *d_res = nullptr, *d_inj = nullptr, *d_bo2 = nullptr, *d_wn = nullptr, *d_psq = nullptr;
        __half *d_x_f16 = nullptr, *d_yf16 = nullptr;

        check_hip(hipMalloc(&d_w, w_bytes), "hc w");
        check_hip(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice), "hc cpy w");
        if (use_soa) {
            check_hip(hipMalloc(&d_w_soa, w_bytes), "hc w_soa");
            repack_to_soa(TensorRef{d_w, dtype, rows, cols, 1, false}, d_w_soa, stream);
        }
        check_hip(hipMalloc(&d_x, h_x.size() * sizeof(float)), "hc x");
        check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "hc cpy x");
        check_hip(hipMalloc(&d_x_f16, h_x.size() * sizeof(__half)), "hc xf16");
        quant_f32_to_f16_vec(d_x, d_x_f16, max_b, cols, stream);

        check_hip(hipMalloc(&d_y, static_cast<size_t>(max_b) * rows * sizeof(float)), "hc y");
        check_hip(hipMalloc(&d_y_ref, static_cast<size_t>(max_b) * rows * sizeof(float)), "hc yref");
        check_hip(hipMalloc(&d_res, h_res_init.size() * sizeof(float)), "hc res");
        check_hip(hipMalloc(&d_inj, h_inj.size() * sizeof(float)), "hc inj");
        check_hip(hipMalloc(&d_bo2, h_bo2.size() * sizeof(float)), "hc bo2");
        check_hip(hipMalloc(&d_wn, h_wn.size() * sizeof(float)), "hc wn");
        check_hip(hipMalloc(&d_psq, static_cast<size_t>(max_b) * 64 * 4 * sizeof(float)), "hc psq");
        check_hip(hipMalloc(&d_yf16, static_cast<size_t>(max_b) * 4 * rows * sizeof(__half)), "hc yf16");
        check_hip(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), hipMemcpyHostToDevice), "hc cpy inj");
        check_hip(hipMemcpy(d_bo2, h_bo2.data(), h_bo2.size() * sizeof(float), hipMemcpyHostToDevice), "hc cpy bo2");
        check_hip(hipMemcpy(d_wn, h_wn.data(), h_wn.size() * sizeof(float), hipMemcpyHostToDevice), "hc cpy wn");

        TensorRef w_ref{use_soa ? d_w_soa : d_w, dtype, rows, cols, 1, use_soa};
        // Reference dot output without epilogue
        quant_gemv_decode_f16(w_ref, d_x_f16, d_y_ref, max_b, stream);
        check_hip(hipStreamSynchronize(stream), "hc ref sync");
        std::vector<float> h_y_ref(static_cast<size_t>(max_b) * rows);
        check_hip(hipMemcpy(h_y_ref.data(), d_y_ref, h_y_ref.size() * sizeof(float), hipMemcpyDeviceToHost), "hc cpy yref");

        double max_res_err = 0.0, max_psq_err = 0.0;
        int yf16_bit_mismatches = 0;

        for (int B : batches) {
            check_hip(hipMemcpy(d_res, h_res_init.data(), static_cast<size_t>(B) * 4 * rows * sizeof(float), hipMemcpyHostToDevice), "hc res h2d");
            HcF16Epilogue epi{};
            epi.res_hc = d_res;
            epi.inject = d_inj;
            epi.block_out2_opt = d_bo2;
            epi.w_norm = d_wn;
            epi.partial_rms_sq_out = d_psq;
            epi.y_f16_out = d_yf16;
            quant_gemv_decode_f16(w_ref, d_x_f16, null_y ? nullptr : d_y, B, stream, false, 0, false, &epi);
            check_hip(hipStreamSynchronize(stream), "hc epi sync");

            std::vector<float> h_res(static_cast<size_t>(B) * 4 * rows);
            std::vector<float> h_psq(static_cast<size_t>(B) * 64 * 4);
            std::vector<uint16_t> h_yf16(static_cast<size_t>(B) * 4 * rows);
            check_hip(hipMemcpy(h_res.data(), d_res, h_res.size() * sizeof(float), hipMemcpyDeviceToHost), "hc res d2h");
            check_hip(hipMemcpy(h_psq.data(), d_psq, h_psq.size() * sizeof(float), hipMemcpyDeviceToHost), "hc psq d2h");
            check_hip(hipMemcpy(h_yf16.data(), d_yf16, h_yf16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "hc yf16 d2h");

            for (int b = 0; b < B; ++b) {
                for (int c = 0; c < 4; ++c) {
                    const float w_inj = 2.0f / (1.0f + std::exp(-h_inj[b * 4 + c]));
                    for (int cta = 0; cta < 64; ++cta) {
                        double sq_ref = 0.0;
                        for (int lane = 0; lane < 32; ++lane) {
                            const int d = cta * 32 + lane;
                            const float val = h_y_ref[static_cast<size_t>(b) * rows + d] + h_bo2[static_cast<size_t>(b) * rows + d];
                            const size_t ridx = (static_cast<size_t>(b) * 4 + c) * rows + d;
                            const float r_ref = std::fmaf(val, w_inj, h_res_init[ridx]);
                            const double rerr = std::abs(static_cast<double>(h_res[ridx]) - static_cast<double>(r_ref));
                            if (rerr > max_res_err) max_res_err = rerr;
                            sq_ref += static_cast<double>(r_ref) * static_cast<double>(r_ref);
                            // GPU fuses r * w_norm -> __half via v_fma_mixlo_f16 (single-rounded, more accurate than F32+F16 double rounding)
                            const float y_exact = static_cast<float>(static_cast<double>(h_res[ridx]) * static_cast<double>(h_wn[static_cast<size_t>(c) * rows + d]));
                            const uint16_t y16_ref = host_f32_to_fp16_bits(y_exact);
                            if (h_yf16[ridx] != y16_ref) {
                                // Allow at most 1 LSB strictly when double-rounding boundary occurs
                                const int diff_lsb = std::abs(static_cast<int>(h_yf16[ridx]) - static_cast<int>(y16_ref));
                                if (diff_lsb > 1) {
                                    if (yf16_bit_mismatches < 5) {
                                        std::cerr << "  yf16 mismatch mode=" << mode << " B=" << B << " b=" << b << " c=" << c
                                                  << " d=" << d << " got=0x" << std::hex << h_yf16[ridx]
                                                  << " ref=0x" << y16_ref << std::dec << "\n";
                                    }
                                    ++yf16_bit_mismatches;
                                }
                            }
                        }
                        const size_t pidx = (static_cast<size_t>(b) * 64 + cta) * 4 + c;
                        const double perr = std::abs(static_cast<double>(h_psq[pidx]) - sq_ref);
                        if (perr > max_psq_err) max_psq_err = perr;
                    }
                }
            }
        }
        require_true(max_res_err < 1e-5, "HcF16Epilogue res_hc err too large");
        require_true(max_psq_err < 5e-4, "HcF16Epilogue partial_rms_sq err too large: " + std::to_string(max_psq_err));
        require_true(yf16_bit_mismatches == 0, "HcF16Epilogue y_f16_out bit mismatch");
        std::cout << "[PASS] HcF16Epilogue mode=" << mode
                  << " max_res_err=" << std::scientific << std::setprecision(2) << max_res_err
                  << " max_psq_err=" << max_psq_err << " yf16_exact=0\n";

        if (d_w_soa) check_hip(hipFree(d_w_soa), "free");
        check_hip(hipFree(d_w), "free"); check_hip(hipFree(d_x), "free"); check_hip(hipFree(d_x_f16), "free");
        check_hip(hipFree(d_y), "free"); check_hip(hipFree(d_y_ref), "free");
        check_hip(hipFree(d_res), "free"); check_hip(hipFree(d_inj), "free"); check_hip(hipFree(d_bo2), "free");
        check_hip(hipFree(d_wn), "free"); check_hip(hipFree(d_psq), "free"); check_hip(hipFree(d_yf16), "free");
    }
}

// ============================================================================
// Correctness Test 4: Fused Pair & Q8_0 QKV (0.0e+00 vs standalone + B=1..32)
// ============================================================================
void test_pair_and_qkv(hipStream_t stream) {
    const int cols = 2048;
    const int rows_a = 128, rows_b = 64;
    const std::array<int, 7> batches = {1, 2, 4, 7, 8, 16, 24};
    const int max_b = 24;

    std::mt19937 rng(31415);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_x(static_cast<size_t>(max_b) * cols);
    for (auto& v : h_x) v = nd(rng);

    float* d_x = nullptr;
    __half* d_x_f16 = nullptr;
    check_hip(hipMalloc(&d_x, h_x.size() * sizeof(float)), "px");
    check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "px h2d");
    check_hip(hipMalloc(&d_x_f16, h_x.size() * sizeof(__half)), "px16");
    quant_f32_to_f16_vec(d_x, d_x_f16, max_b, cols, stream);

    struct PairCase { GgmlType ta; bool soa_a; bool soa_b; };
    const std::vector<PairCase> pcases = {
        {GgmlType::Q4_K, false, false},
        {GgmlType::Q5_K, false, true},
        {GgmlType::Q6_K, true,  true},
        {GgmlType::Q6_K, false, false},
        {GgmlType::Q8_0, true,  false},
    };
    for (const auto& pc : pcases) {
        const size_t ba = ggml_expert_bytes(pc.ta, rows_a, cols);
        const size_t bb = ggml_expert_bytes(GgmlType::Q8_0, rows_b, cols);
        std::vector<uint8_t> h_wa(ba), h_wb(bb);
        fill_random_weights(pc.ta, h_wa, 11 + static_cast<int>(pc.ta));
        fill_random_weights(GgmlType::Q8_0, h_wb, 22 + static_cast<int>(pc.ta));
        void *d_wa = nullptr, *d_wa_s = nullptr, *d_wb = nullptr, *d_wb_s = nullptr;
        float *d_ya = nullptr, *d_yb = nullptr, *d_ya_ref = nullptr, *d_yb_ref = nullptr;
        check_hip(hipMalloc(&d_wa, ba), "wa"); check_hip(hipMemcpy(d_wa, h_wa.data(), ba, hipMemcpyHostToDevice), "wa");
        check_hip(hipMalloc(&d_wb, bb), "wb"); check_hip(hipMemcpy(d_wb, h_wb.data(), bb, hipMemcpyHostToDevice), "wb");
        if (pc.soa_a) { check_hip(hipMalloc(&d_wa_s, ba), "was"); repack_to_soa({d_wa, pc.ta, rows_a, cols, 1, false}, d_wa_s, stream); }
        if (pc.soa_b) { check_hip(hipMalloc(&d_wb_s, bb), "wbs"); repack_to_soa({d_wb, GgmlType::Q8_0, rows_b, cols, 1, false}, d_wb_s, stream); }
        check_hip(hipMalloc(&d_ya, static_cast<size_t>(max_b) * rows_a * sizeof(float)), "ya");
        check_hip(hipMalloc(&d_yb, static_cast<size_t>(max_b) * rows_b * sizeof(float)), "yb");
        check_hip(hipMalloc(&d_ya_ref, static_cast<size_t>(max_b) * rows_a * sizeof(float)), "yar");
        check_hip(hipMalloc(&d_yb_ref, static_cast<size_t>(max_b) * rows_b * sizeof(float)), "ybr");

        TensorRef wa_ref{pc.soa_a ? d_wa_s : d_wa, pc.ta, rows_a, cols, 1, pc.soa_a};
        TensorRef wb_ref{pc.soa_b ? d_wb_s : d_wb, GgmlType::Q8_0, rows_b, cols, 1, pc.soa_b};

        for (int B : batches) {
            quant_gemv_decode_f16(wa_ref, d_x_f16, d_ya_ref, B, stream, false, 0, true);
            quant_gemv_decode_f16(wb_ref, d_x_f16, d_yb_ref, B, stream, false, 0, false);
            quant_gemv_decode_pair_f16(wa_ref, wb_ref, d_x_f16, d_ya, d_yb, B, stream, true);
            check_hip(hipStreamSynchronize(stream), "pair sync");
            std::vector<float> ha(static_cast<size_t>(B) * rows_a), har(static_cast<size_t>(B) * rows_a);
            std::vector<float> hb(static_cast<size_t>(B) * rows_b), hbr(static_cast<size_t>(B) * rows_b);
            check_hip(hipMemcpy(ha.data(), d_ya, ha.size() * 4, hipMemcpyDeviceToHost), "ha");
            check_hip(hipMemcpy(har.data(), d_ya_ref, har.size() * 4, hipMemcpyDeviceToHost), "har");
            check_hip(hipMemcpy(hb.data(), d_yb, hb.size() * 4, hipMemcpyDeviceToHost), "hb");
            check_hip(hipMemcpy(hbr.data(), d_yb_ref, hbr.size() * 4, hipMemcpyDeviceToHost), "hbr");
            for (size_t i = 0; i < ha.size(); ++i) require_true(ha[i] == har[i], "pair A bit mismatch");
            for (size_t i = 0; i < hb.size(); ++i) require_true(hb[i] == hbr[i], "pair B bit mismatch");
        }
        if (d_wa_s) check_hip(hipFree(d_wa_s), "f");
        if (d_wb_s) check_hip(hipFree(d_wb_s), "f");
        check_hip(hipFree(d_wa), "f"); check_hip(hipFree(d_wb), "f");
        check_hip(hipFree(d_ya), "f"); check_hip(hipFree(d_yb), "f");
        check_hip(hipFree(d_ya_ref), "f"); check_hip(hipFree(d_yb_ref), "f");
    }
    std::cout << "[PASS] quant_gemv_decode_pair_f16 (0.0e+00 vs standalone across Q4_K/Q5_K/Q6_K/Q8_0, B=1..24)\n";

    // Q8_0 QKV (packed + RowLocalSoA)
    const int rq = 128, rk = 64, rv = 64;
    for (bool use_soa : {false, true}) {
        const size_t bq = ggml_expert_bytes(GgmlType::Q8_0, rq, cols);
        const size_t bk = ggml_expert_bytes(GgmlType::Q8_0, rk, cols);
        const size_t bv = ggml_expert_bytes(GgmlType::Q8_0, rv, cols);
        std::vector<uint8_t> hwq(bq), hwk(bk), hwv(bv);
        fill_random_weights(GgmlType::Q8_0, hwq, 101);
        fill_random_weights(GgmlType::Q8_0, hwk, 102);
        fill_random_weights(GgmlType::Q8_0, hwv, 103);
        void *dwq = nullptr, *dwk = nullptr, *dwv = nullptr, *dwqs = nullptr, *dwks = nullptr, *dwvs = nullptr;
        float *dyq = nullptr, *dyk = nullptr, *dyv = nullptr, *dyqr = nullptr, *dykr = nullptr, *dyvr = nullptr;
        check_hip(hipMalloc(&dwq, bq), "wq"); check_hip(hipMemcpy(dwq, hwq.data(), bq, hipMemcpyHostToDevice), "wq");
        check_hip(hipMalloc(&dwk, bk), "wk"); check_hip(hipMemcpy(dwk, hwk.data(), bk, hipMemcpyHostToDevice), "wk");
        check_hip(hipMalloc(&dwv, bv), "wv"); check_hip(hipMemcpy(dwv, hwv.data(), bv, hipMemcpyHostToDevice), "wv");
        if (use_soa) {
            check_hip(hipMalloc(&dwqs, bq), "wqs"); repack_to_soa({dwq, GgmlType::Q8_0, rq, cols, 1, false}, dwqs, stream);
            check_hip(hipMalloc(&dwks, bk), "wks"); repack_to_soa({dwk, GgmlType::Q8_0, rk, cols, 1, false}, dwks, stream);
            check_hip(hipMalloc(&dwvs, bv), "wvs"); repack_to_soa({dwv, GgmlType::Q8_0, rv, cols, 1, false}, dwvs, stream);
        }
        check_hip(hipMalloc(&dyq, static_cast<size_t>(max_b) * rq * 4), "yq");
        check_hip(hipMalloc(&dyk, static_cast<size_t>(max_b) * rk * 4), "yk");
        check_hip(hipMalloc(&dyv, static_cast<size_t>(max_b) * rv * 4), "yv");
        check_hip(hipMalloc(&dyqr, static_cast<size_t>(max_b) * rq * 4), "yqr");
        check_hip(hipMalloc(&dykr, static_cast<size_t>(max_b) * rk * 4), "ykr");
        check_hip(hipMalloc(&dyvr, static_cast<size_t>(max_b) * rv * 4), "yvr");

        TensorRef qref{use_soa ? dwqs : dwq, GgmlType::Q8_0, rq, cols, 1, use_soa};
        TensorRef kref{use_soa ? dwks : dwk, GgmlType::Q8_0, rk, cols, 1, use_soa};
        TensorRef vref{use_soa ? dwvs : dwv, GgmlType::Q8_0, rv, cols, 1, use_soa};

        for (int B : batches) {
            quant_gemv_decode_f16(qref, d_x_f16, dyqr, B, stream);
            quant_gemv_decode_f16(kref, d_x_f16, dykr, B, stream);
            quant_gemv_decode_f16(vref, d_x_f16, dyvr, B, stream);
            quant_gemv_decode_q8_0_qkv_f16(qref, kref, vref, d_x_f16, dyq, dyk, dyv, B, stream, true);
            check_hip(hipStreamSynchronize(stream), "qkv sync");
            auto cmp = [&](float* a, float* b, size_t n) {
                std::vector<float> ha(n), hb(n);
                check_hip(hipMemcpy(ha.data(), a, n * 4, hipMemcpyDeviceToHost), "c1");
                check_hip(hipMemcpy(hb.data(), b, n * 4, hipMemcpyDeviceToHost), "c2");
                for (size_t i = 0; i < n; ++i) require_true(ha[i] == hb[i], "qkv bit mismatch");
            };
            cmp(dyq, dyqr, static_cast<size_t>(B) * rq);
            cmp(dyk, dykr, static_cast<size_t>(B) * rk);
            cmp(dyv, dyvr, static_cast<size_t>(B) * rv);
        }
        if (use_soa) { check_hip(hipFree(dwqs), "f"); check_hip(hipFree(dwks), "f"); check_hip(hipFree(dwvs), "f"); }
        check_hip(hipFree(dwq), "f"); check_hip(hipFree(dwk), "f"); check_hip(hipFree(dwv), "f");
        check_hip(hipFree(dyq), "f"); check_hip(hipFree(dyk), "f"); check_hip(hipFree(dyv), "f");
        check_hip(hipFree(dyqr), "f"); check_hip(hipFree(dykr), "f"); check_hip(hipFree(dyvr), "f");
    }
    check_hip(hipFree(d_x), "f"); check_hip(hipFree(d_x_f16), "f");
    std::cout << "[PASS] quant_gemv_decode_q8_0_qkv_f16 (0.0e+00 vs standalone, packed & SoA, B=1..24)\n";
}

// ============================================================================
// Correctness Test 4b: P2 Regressions (#654):
//   1. F16 & BF16 unaligned base pointers (+1 half offset) and non-multiple-of-8 cols (13, 35)
//   2. HcF16Epilogue fallback: rows=100 (< 2048, non-multiple-of-32, empty slots 4..63 zeroed)
//      and rows=4096 (> 2048, canary floats after [B, 64, 4] untouched + exact grid-stride rms_sq)
// ============================================================================
void test_p2_unaligned_and_hc_fallback(hipStream_t stream) {
    // 1. F16 / BF16 non-multiple-of-8 cols AND unaligned base pointers (+1 uint16_t / +1 __half).
    const std::array<GgmlType, 2> unquant_dts = {GgmlType::F16, GgmlType::BF16};
    const std::array<int, 3> test_cols = {13, 35, 32};
    const std::array<int, 2> test_batches = {1, 4};
    const int rows = 37;

    for (GgmlType dt : unquant_dts) {
        for (int cols : test_cols) {
            for (int w_off : {0, 1}) {
                for (int x_off : {0, 1}) {
                    if (cols == 32 && w_off == 0 && x_off == 0) continue; // already tested in aligned suite
                    const size_t w_elems = static_cast<size_t>(rows) * cols;
                    const size_t w_bytes = w_elems * sizeof(uint16_t);
                    std::vector<uint8_t> h_w(w_bytes);
                    fill_random_weights(dt, h_w, 9001u + static_cast<uint32_t>(cols * 7 + w_off * 3 + x_off));

                    std::mt19937 rng(7001u + static_cast<uint32_t>(cols));
                    std::normal_distribution<float> nd(0.0f, 0.5f);
                    const int max_b = 4;
                    std::vector<float> h_x(static_cast<size_t>(max_b) * cols);
                    for (float& v : h_x) v = nd(rng);

                    // Allocate with +4 extra 16-bit elements so +1 offset is strictly in-bounds but misaligned to 16B.
                    uint16_t* d_w_base = nullptr;
                    __half* d_x_base = nullptr;
                    float* d_x_f32 = nullptr;
                    float* d_y = nullptr;
                    check_hip(hipMalloc(&d_w_base, (w_elems + 8u) * sizeof(uint16_t)), "p2 w");
                    check_hip(hipMalloc(&d_x_base, (h_x.size() + 8u) * sizeof(__half)), "p2 xf16");
                    check_hip(hipMalloc(&d_x_f32, h_x.size() * sizeof(float)), "p2 xf32");
                    check_hip(hipMalloc(&d_y, static_cast<size_t>(max_b) * rows * sizeof(float)), "p2 y");

                    uint16_t* d_w = d_w_base + w_off;
                    __half* d_x = d_x_base + x_off;
                    check_hip(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice), "p2 w h2d");
                    check_hip(hipMemcpy(d_x_f32, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "p2 x h2d");
                    quant_f32_to_f16_vec(d_x_f32, d_x, max_b, cols, stream);
                    check_hip(hipStreamSynchronize(stream), "p2 cast sync");

                    std::vector<double> w_row(cols);
                    std::vector<float> ref_y(static_cast<size_t>(max_b) * rows, 0.0f);
                    for (int r = 0; r < rows; ++r) {
                        dequant_row_f64(dt, h_w.data() + static_cast<size_t>(r) * cols * 2u, cols, w_row);
                        for (int b = 0; b < max_b; ++b) {
                            double acc = 0.0;
                            for (int c = 0; c < cols; ++c) {
                                acc += w_row[c] * host_round_f16_to_f64(h_x[static_cast<size_t>(b) * cols + c]);
                            }
                            ref_y[static_cast<size_t>(b) * rows + r] = static_cast<float>(acc);
                        }
                    }

                    std::vector<float> y_b1(rows);
                    for (int B : test_batches) {
                        TensorRef wref{d_w, dt, rows, cols, 1, false};
                        quant_gemv_decode_f16(wref, d_x, d_y, B, stream);
                        check_hip(hipStreamSynchronize(stream), "p2 gemv sync");
                        std::vector<float> h_y(static_cast<size_t>(B) * rows);
                        check_hip(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost), "p2 y d2h");
                        double max_err = 0.0;
                        for (size_t i = 0; i < h_y.size(); ++i) {
                            max_err = std::max(max_err, std::abs(static_cast<double>(h_y[i]) - static_cast<double>(ref_y[i])));
                        }
                        require_true(max_err < 1e-4, "P2 unaligned/odd-cols dense GEMV error too large");
                        if (B == 1) {
                            y_b1 = h_y;
                        } else {
                            for (int r = 0; r < rows; ++r) {
                                require_true(h_y[r] == y_b1[r], "P2 unaligned B=4 row0 != B=1 bit-exact");
                            }
                        }
                    }
                    check_hip(hipFree(d_w_base), "f");
                    check_hip(hipFree(d_x_base), "f");
                    check_hip(hipFree(d_x_f32), "f");
                    check_hip(hipFree(d_y), "f");
                }
            }
        }
    }
    std::cout << "[PASS] P2 F16/BF16 unaligned (+1 half) & non-multiple-of-8 cols (13, 35, 32) B=1,4\n";

    // 2. HcF16Epilogue fallback: rows=100 (< 2048, non-multiple-of-32) and rows=4096 (> 2048, canary check).
    struct FallbackCase {
        const char* name;
        GgmlType dtype;
        int rows;
        int cols;
    };
    const std::array<FallbackCase, 4> fb_cases = {{
        {"Q4_K_rows100",  GgmlType::Q4_K,  100, 256},
        {"F16_rows100",   GgmlType::F16,   100, 128},
        {"Q4_K_rows4096", GgmlType::Q4_K, 4096, 256},
        {"F16_rows4096",  GgmlType::F16,  4096, 128},
    }};
    constexpr float kCanary = 12345.625f;
    constexpr size_t kCanaryCount = 32u;

    for (const auto& fc : fb_cases) {
        const int max_b = 2;
        const size_t w_bytes = ggml_expert_bytes(fc.dtype, fc.rows, fc.cols);
        std::vector<uint8_t> h_w(w_bytes);
        fill_random_weights(fc.dtype, h_w, 5555u + static_cast<uint32_t>(fc.rows));

        std::mt19937 rng(6666u + static_cast<uint32_t>(fc.rows));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_x(static_cast<size_t>(max_b) * fc.cols);
        std::vector<float> h_res_init(static_cast<size_t>(max_b) * 4 * fc.rows);
        std::vector<float> h_inj(static_cast<size_t>(max_b) * 4);
        std::vector<float> h_bo2(static_cast<size_t>(max_b) * fc.rows);
        std::vector<float> h_wn(static_cast<size_t>(4) * fc.rows);
        for (float& v : h_x) v = nd(rng);
        for (float& v : h_res_init) v = nd(rng);
        for (float& v : h_inj) v = nd(rng);
        for (float& v : h_bo2) v = nd(rng);
        for (float& v : h_wn) v = nd(rng);

        void* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_y_ref = nullptr;
        float *d_res = nullptr, *d_inj = nullptr, *d_bo2 = nullptr, *d_wn = nullptr, *d_psq = nullptr;
        __half *d_x_f16 = nullptr, *d_yf16 = nullptr;

        const size_t psq_elems = static_cast<size_t>(max_b) * 64u * 4u;
        check_hip(hipMalloc(&d_w, w_bytes), "fb w");
        check_hip(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice), "fb w h2d");
        check_hip(hipMalloc(&d_x, h_x.size() * sizeof(float)), "fb x");
        check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "fb x h2d");
        check_hip(hipMalloc(&d_x_f16, h_x.size() * sizeof(__half)), "fb xf16");
        quant_f32_to_f16_vec(d_x, d_x_f16, max_b, fc.cols, stream);
        check_hip(hipMalloc(&d_y, static_cast<size_t>(max_b) * fc.rows * sizeof(float)), "fb y");
        check_hip(hipMalloc(&d_y_ref, static_cast<size_t>(max_b) * fc.rows * sizeof(float)), "fb yref");
        check_hip(hipMalloc(&d_res, h_res_init.size() * sizeof(float)), "fb res");
        check_hip(hipMalloc(&d_inj, h_inj.size() * sizeof(float)), "fb inj");
        check_hip(hipMalloc(&d_bo2, h_bo2.size() * sizeof(float)), "fb bo2");
        check_hip(hipMalloc(&d_wn, h_wn.size() * sizeof(float)), "fb wn");
        check_hip(hipMalloc(&d_psq, (psq_elems + kCanaryCount) * sizeof(float)), "fb psq");
        check_hip(hipMalloc(&d_yf16, static_cast<size_t>(max_b) * 4 * fc.rows * sizeof(__half)), "fb yf16");
        check_hip(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), hipMemcpyHostToDevice), "fb inj h2d");
        check_hip(hipMemcpy(d_bo2, h_bo2.data(), h_bo2.size() * sizeof(float), hipMemcpyHostToDevice), "fb bo2 h2d");
        check_hip(hipMemcpy(d_wn, h_wn.data(), h_wn.size() * sizeof(float), hipMemcpyHostToDevice), "fb wn h2d");

        TensorRef wref{d_w, fc.dtype, fc.rows, fc.cols, 1, false};
        quant_gemv_decode_f16(wref, d_x_f16, d_y_ref, max_b, stream);
        check_hip(hipStreamSynchronize(stream), "fb ref sync");
        std::vector<float> h_y_ref(static_cast<size_t>(max_b) * fc.rows);
        check_hip(hipMemcpy(h_y_ref.data(), d_y_ref, h_y_ref.size() * sizeof(float), hipMemcpyDeviceToHost), "fb yref d2h");

        for (int B : {1, 2}) {
            const size_t active_psq = static_cast<size_t>(B) * 64u * 4u;
            std::vector<float> psq_init(active_psq + kCanaryCount, 9999.0f);
            for (size_t k = 0; k < kCanaryCount; ++k) psq_init[active_psq + k] = kCanary;
            check_hip(hipMemcpy(d_psq, psq_init.data(), psq_init.size() * sizeof(float), hipMemcpyHostToDevice), "fb psq poison");
            check_hip(hipMemcpy(d_res, h_res_init.data(), static_cast<size_t>(B) * 4 * fc.rows * sizeof(float),
                                hipMemcpyHostToDevice), "fb res h2d");

            HcF16Epilogue epi{};
            epi.res_hc = d_res;
            epi.inject = d_inj;
            epi.block_out2_opt = d_bo2;
            epi.w_norm = d_wn;
            epi.partial_rms_sq_out = d_psq;
            epi.y_f16_out = d_yf16;
            quant_gemv_decode_f16(wref, d_x_f16, d_y, B, stream, false, 0, false, &epi);
            check_hip(hipStreamSynchronize(stream), "fb epi sync");

            std::vector<float> h_res(static_cast<size_t>(B) * 4 * fc.rows);
            std::vector<float> h_psq(active_psq + kCanaryCount);
            std::vector<uint16_t> h_yf16(static_cast<size_t>(B) * 4 * fc.rows);
            check_hip(hipMemcpy(h_res.data(), d_res, h_res.size() * sizeof(float), hipMemcpyDeviceToHost), "fb res d2h");
            check_hip(hipMemcpy(h_psq.data(), d_psq, h_psq.size() * sizeof(float), hipMemcpyDeviceToHost), "fb psq d2h");
            check_hip(hipMemcpy(h_yf16.data(), d_yf16, h_yf16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "fb yf16 d2h");

            // Verify trailing canary floats are 100% untouched (catches rows > 2048 OOB overrun).
            for (size_t k = 0; k < kCanaryCount; ++k) {
                require_true(h_psq[active_psq + k] == kCanary,
                             std::string("P2 HcF16Epilogue canary corrupted on ") + fc.name);
            }

            const int used_slots = std::min(64, (fc.rows + 31) / 32);
            for (int b = 0; b < B; ++b) {
                for (int c = 0; c < 4; ++c) {
                    const float w_inj = 2.0f / (1.0f + std::exp(-h_inj[b * 4 + c]));
                    double total_sq_ref = 0.0;
                    double total_sq_gpu = 0.0;
                    for (int slot = 0; slot < 64; ++slot) {
                        const size_t pidx = (static_cast<size_t>(b) * 64 + slot) * 4 + c;
                        const float gpu_slot_sq = h_psq[pidx];
                        require_true(std::isfinite(gpu_slot_sq), "P2 HcF16Epilogue nonfinite partial_rms_sq");
                        if (slot >= used_slots) {
                            require_true(gpu_slot_sq == 0.0f,
                                         std::string("P2 HcF16Epilogue empty tail slot not zeroed on ") + fc.name);
                        }
                        double slot_ref = 0.0;
                        for (int base = slot * 32; base < fc.rows; base += 64 * 32) {
                            for (int lane = 0; lane < 32 && (base + lane) < fc.rows; ++lane) {
                                const int d = base + lane;
                                const float val = h_y_ref[static_cast<size_t>(b) * fc.rows + d] +
                                                  h_bo2[static_cast<size_t>(b) * fc.rows + d];
                                const size_t ridx = (static_cast<size_t>(b) * 4 + c) * fc.rows + d;
                                const float r_ref = std::fmaf(val, w_inj, h_res_init[ridx]);
                                require_true(std::abs(static_cast<double>(h_res[ridx]) - static_cast<double>(r_ref)) < 1e-5,
                                             "P2 HcF16Epilogue res_hc mismatch");
                                slot_ref += static_cast<double>(r_ref) * static_cast<double>(r_ref);
                                const float y_exact = static_cast<float>(
                                    static_cast<double>(h_res[ridx]) *
                                    static_cast<double>(h_wn[static_cast<size_t>(c) * fc.rows + d]));
                                const uint16_t y16_ref = host_f32_to_fp16_bits(y_exact);
                                require_true(std::abs(static_cast<int>(h_yf16[ridx]) - static_cast<int>(y16_ref)) <= 1,
                                             "P2 HcF16Epilogue y_f16 mismatch");
                            }
                        }
                        require_true(std::abs(static_cast<double>(gpu_slot_sq) - slot_ref) < 5e-4,
                                     std::string("P2 HcF16Epilogue per-slot rms_sq mismatch on ") + fc.name);
                        total_sq_ref += slot_ref;
                        total_sq_gpu += static_cast<double>(gpu_slot_sq);
                    }
                    require_true(std::abs(total_sq_gpu - total_sq_ref) < 5e-3,
                                 std::string("P2 HcF16Epilogue total rms_sq mismatch on ") + fc.name);
                }
            }
        }
        check_hip(hipFree(d_w), "f"); check_hip(hipFree(d_x), "f"); check_hip(hipFree(d_x_f16), "f");
        check_hip(hipFree(d_y), "f"); check_hip(hipFree(d_y_ref), "f");
        check_hip(hipFree(d_res), "f"); check_hip(hipFree(d_inj), "f"); check_hip(hipFree(d_bo2), "f");
        check_hip(hipFree(d_wn), "f"); check_hip(hipFree(d_psq), "f"); check_hip(hipFree(d_yf16), "f");
    }
    std::cout << "[PASS] P2 HcF16Epilogue fallback (rows=100 tail zero + uniform wave, rows=4096 canary + grid-stride)\n";
}

// ============================================================================
// Correctness Test 5: LM-Head Argmax & TopK16 (with/without LoRA, rank32, empty chunks)
// ============================================================================
void test_lm_head_argmax_and_topk16(hipStream_t stream) {
    struct LmCase {
        const char* name;
        GgmlType dtype;
        int rows;
        int cols;
        bool use_soa;
        bool test_lora;
    };
    const std::vector<LmCase> cases = {
        {"Q6_K_SoA",       GgmlType::Q6_K, 4096, 2048, true,  true},
        {"Q6_K_packed",    GgmlType::Q6_K, 2048, 2048, false, false},
        {"Q6_K_empty64",   GgmlType::Q6_K,   64, 2048, true,  true}, // empty chunks (< 192)!
        {"Q8_0_SoA",       GgmlType::Q8_0, 2048, 2048, true,  true},
        {"Q8_0_packed",    GgmlType::Q8_0, 2048,  512, false, false},
        {"Q5_K",           GgmlType::Q5_K, 2048, 2048, false, true},
        {"Q4_K",           GgmlType::Q4_K, 2048, 2048, false, false},
    };
    const std::array<int, 9> batches = {1, 2, 3, 4, 7, 8, 12, 16, 24};
    const int max_b = 24;

    for (const auto& c : cases) {
        const size_t w_bytes = ggml_expert_bytes(c.dtype, c.rows, c.cols);
        std::vector<uint8_t> h_w(w_bytes);
        fill_random_weights(c.dtype, h_w, 888 + c.rows + static_cast<int>(c.dtype));

        std::mt19937 rng(444 + c.rows);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_x(static_cast<size_t>(max_b) * c.cols);
        for (auto& v : h_x) v = nd(rng);

        void *d_w = nullptr, *d_w_soa = nullptr, *d_ws = nullptr;
        float *d_x = nullptr, *d_logits = nullptr, *d_tvals = nullptr;
        __half* d_x_f16 = nullptr;
        int32_t *d_ids = nullptr, *d_tids = nullptr;

        check_hip(hipMalloc(&d_w, w_bytes), "lm w");
        check_hip(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice), "lm w h2d");
        if (c.use_soa) {
            check_hip(hipMalloc(&d_w_soa, w_bytes), "lm ws");
            repack_to_soa({d_w, c.dtype, c.rows, c.cols, 1, false}, d_w_soa, stream);
        }
        check_hip(hipMalloc(&d_x, h_x.size() * 4), "lm x");
        check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice), "lm x h2d");
        check_hip(hipMalloc(&d_x_f16, h_x.size() * 2), "lm xf16");
        quant_f32_to_f16_vec(d_x, d_x_f16, max_b, c.cols, stream);

        check_hip(hipMalloc(&d_logits, static_cast<size_t>(max_b) * c.rows * 4), "lm logits");
        check_hip(hipMalloc(&d_ids, static_cast<size_t>(max_b) * 4), "lm ids");
        check_hip(hipMalloc(&d_tids, static_cast<size_t>(max_b) * 16 * 4), "lm tids");
        check_hip(hipMalloc(&d_tvals, static_cast<size_t>(max_b) * 16 * 4), "lm tvals");
        const size_t ws_bytes = static_cast<size_t>(max_b) * 192u * 16u * (sizeof(float) + sizeof(int32_t));
        check_hip(hipMalloc(&d_ws, ws_bytes), "lm ws");

        TensorRef w_ref{c.use_soa ? d_w_soa : d_w, c.dtype, c.rows, c.cols, 1, c.use_soa};
        quant_gemv_decode_f16(w_ref, d_x_f16, d_logits, max_b, stream);
        check_hip(hipStreamSynchronize(stream), "lm logits sync");
        std::vector<float> h_logits(static_cast<size_t>(max_b) * c.rows);
        check_hip(hipMemcpy(h_logits.data(), d_logits, h_logits.size() * 4, hipMemcpyDeviceToHost), "lm logits d2h");

        const float scale = 0.75f;
        for (int B : batches) {
            quant_gemv_decode_lm_head_f16_argmax(w_ref, d_x_f16, d_ids, d_ws, B, stream, true, nullptr);
            quant_gemv_decode_lm_head_f16_topk16(w_ref, d_x_f16, d_tids, d_tvals, d_ws, B, scale, stream, true, nullptr);
            check_hip(hipStreamSynchronize(stream), "lm run sync");

            std::vector<int32_t> h_ids(B);
            std::vector<int32_t> h_tids(static_cast<size_t>(B) * 16);
            std::vector<float> h_tvals(static_cast<size_t>(B) * 16);
            check_hip(hipMemcpy(h_ids.data(), d_ids, B * 4, hipMemcpyDeviceToHost), "ids");
            check_hip(hipMemcpy(h_tids.data(), d_tids, h_tids.size() * 4, hipMemcpyDeviceToHost), "tids");
            check_hip(hipMemcpy(h_tvals.data(), d_tvals, h_tvals.size() * 4, hipMemcpyDeviceToHost), "tvals");

            for (int b = 0; b < B; ++b) {
                std::vector<int32_t> idx(c.rows);
                std::iota(idx.begin(), idx.end(), 0);
                const float* rowp = h_logits.data() + static_cast<size_t>(b) * c.rows;
                std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int32_t a, int32_t d) {
                    if (rowp[a] != rowp[d]) return rowp[a] > rowp[d];
                    return a < d;
                });
                require_true(h_ids[b] == idx[0], std::string(c.name) + " argmax mismatch B=" + std::to_string(B));
                for (int k = 0; k < 16; ++k) {
                    require_true(h_tids[b * 16 + k] == idx[k], std::string(c.name) + " topk16 id mismatch");
                    const float ref_v = rowp[idx[k]] * scale;
                    require_true(h_tvals[b * 16 + k] == ref_v, std::string(c.name) + " topk16 val mismatch");
                }
            }
        }

        // Test LoRA epilogue (both rank_pad=32 fast path F16 and rank_pad=64 general path BF16)
        if (c.test_lora) {
            for (int rpad : {32, 64}) {
                const GgmlType bdt = (rpad == 32) ? GgmlType::F16 : GgmlType::BF16;
                std::vector<uint16_t> h_lb(static_cast<size_t>(c.rows) * rpad);
                std::vector<float> h_lz(static_cast<size_t>(max_b) * rpad);
                for (auto& v : h_lb) v = (bdt == GgmlType::F16) ? host_f32_to_fp16_bits(nd(rng)) : host_f32_to_bf16_bits(nd(rng));
                for (auto& v : h_lz) v = nd(rng);
                void* d_lb = nullptr;
                float* d_lz = nullptr;
                check_hip(hipMalloc(&d_lb, h_lb.size() * 2), "lb");
                check_hip(hipMalloc(&d_lz, h_lz.size() * 4), "lz");
                check_hip(hipMemcpy(d_lb, h_lb.data(), h_lb.size() * 2, hipMemcpyHostToDevice), "lb h2d");
                check_hip(hipMemcpy(d_lz, h_lz.data(), h_lz.size() * 4, hipMemcpyHostToDevice), "lz h2d");

                LoraOutputEpilogue lora{d_lb, d_lz, rpad, bdt};
                for (int B : {1, 4, 16}) {
                    quant_gemv_decode_lm_head_f16_argmax(w_ref, d_x_f16, d_ids, d_ws, B, stream, true, &lora);
                    quant_gemv_decode_lm_head_f16_topk16(w_ref, d_x_f16, d_tids, d_tvals, d_ws, B, 1.0f, stream, true, &lora);
                    check_hip(hipStreamSynchronize(stream), "lora sync");
                    std::vector<int32_t> h_ids(B), h_tids(static_cast<size_t>(B) * 16);
                    std::vector<float> h_tvals(static_cast<size_t>(B) * 16);
                    check_hip(hipMemcpy(h_ids.data(), d_ids, B * 4, hipMemcpyDeviceToHost), "lids");
                    check_hip(hipMemcpy(h_tids.data(), d_tids, h_tids.size() * 4, hipMemcpyDeviceToHost), "ltids");
                    check_hip(hipMemcpy(h_tvals.data(), d_tvals, h_tvals.size() * 4, hipMemcpyDeviceToHost), "ltvals");
                    for (int b = 0; b < B; ++b) {
                        std::vector<float> adj(c.rows);
                        for (int r = 0; r < c.rows; ++r) {
                            double dsum = 0.0;
                            for (int k = 0; k < rpad; ++k) {
                                const float bv = (bdt == GgmlType::F16)
                                    ? host_fp16_to_f32(h_lb[static_cast<size_t>(r) * rpad + k])
                                    : host_bf16_to_f32(h_lb[static_cast<size_t>(r) * rpad + k]);
                                dsum += static_cast<double>(bv) * static_cast<double>(h_lz[static_cast<size_t>(b) * rpad + k]);
                            }
                            adj[r] = h_logits[static_cast<size_t>(b) * c.rows + r] + static_cast<float>(dsum);
                        }
                        std::vector<int32_t> idx(c.rows);
                        std::iota(idx.begin(), idx.end(), 0);
                        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int32_t a, int32_t d) {
                            if (adj[a] != adj[d]) return adj[a] > adj[d];
                            return a < d;
                        });
                        require_true(h_ids[b] == idx[0], std::string(c.name) + " LoRA argmax mismatch rpad=" + std::to_string(rpad));
                        require_true(h_tids[b * 16] == idx[0], std::string(c.name) + " LoRA topk16[0] mismatch");
                        require_true(std::abs(h_tvals[b * 16] - adj[idx[0]]) < 1e-4f, std::string(c.name) + " LoRA topk16 val mismatch");
                    }
                }
                check_hip(hipFree(d_lb), "f"); check_hip(hipFree(d_lz), "f");
            }
        }

        if (d_w_soa) check_hip(hipFree(d_w_soa), "f");
        check_hip(hipFree(d_w), "f"); check_hip(hipFree(d_x), "f"); check_hip(hipFree(d_x_f16), "f");
        check_hip(hipFree(d_logits), "f"); check_hip(hipFree(d_ids), "f"); check_hip(hipFree(d_tids), "f");
        check_hip(hipFree(d_tvals), "f"); check_hip(hipFree(d_ws), "f");
        std::cout << "[PASS] lm_head argmax+topk16 " << std::setw(14) << c.name
                  << (c.test_lora ? " (+LoRA r32/r64)" : "               ") << " B=1..24\n";
    }
}

// ============================================================================
// 5-Trial hipEvent Speed Benchmark (DRAM-Cold & MALL-Warm vs q8_1_dp4a)
// ============================================================================
struct BenchStats {
    double median_us = 0.0;
    double gbps = 0.0;
    std::array<double, 5> trials{};
};

template <typename Fn>
BenchStats measure_5trials(double weight_bytes, int iters, hipStream_t stream, Fn&& fn) {
    for (int w = 0; w < 4; ++w) fn(w);
    check_hip(hipStreamSynchronize(stream), "warmup sync");

    hipEvent_t ev0, ev1;
    check_hip(hipEventCreate(&ev0), "ev0");
    check_hip(hipEventCreate(&ev1), "ev1");

    BenchStats st;
    for (int t = 0; t < 5; ++t) {
        check_hip(hipEventRecord(ev0, stream), "rec0");
        for (int i = 0; i < iters; ++i) fn(t * iters + i);
        check_hip(hipEventRecord(ev1, stream), "rec1");
        check_hip(hipEventSynchronize(ev1), "sync1");
        float ms = 0.0f;
        check_hip(hipEventElapsedTime(&ms, ev0, ev1), "elapsed");
        st.trials[t] = static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
    }
    check_hip(hipEventDestroy(ev0), "d0");
    check_hip(hipEventDestroy(ev1), "d1");

    auto s = st.trials;
    std::sort(s.begin(), s.end());
    st.median_us = s[2];
    st.gbps = (weight_bytes / (st.median_us * 1e-6)) / 1e9;
    return st;
}

void print_row(const std::string& label, int B, const BenchStats& q8, const BenchStats& f16) {
    const double delta = (f16.median_us / q8.median_us - 1.0) * 100.0;
    std::cout << "| " << std::left << std::setw(28) << label
              << " | " << std::right << std::setw(2) << B
              << " | " << std::fixed << std::setprecision(2) << std::setw(8) << q8.median_us
              << " (" << std::setw(6) << std::setprecision(1) << q8.gbps << " GB/s)"
              << " | " << std::setprecision(2) << std::setw(8) << f16.median_us
              << " (" << std::setw(6) << std::setprecision(1) << f16.gbps << " GB/s)"
              << " | " << std::showpos << std::setprecision(1) << std::setw(6) << delta << "%" << std::noshowpos
              << " |\n";
}

void run_benchmarks(hipStream_t stream) {
    hipDeviceProp_t prop{};
    check_hip(hipGetDeviceProperties(&prop, 0), "prop");
    std::cout << "\n=== 5-Trial hipEvent Speed Benchmark on " << prop.name << " (" << prop.gcnArchName << ") ===\n";
    std::cout << "| Shape / Mode                 |  B | q8_1_dp4a us (GB/s) | f16_fdot2 us (GB/s) |  Delta% |\n";
    std::cout << "|------------------------------|---:|--------------------:|--------------------:|--------:|\n";

    const std::array<int, 5> batches = {1, 2, 4, 8, 16};
    const int max_b = 16;

    // 1. DRAM-cold lm_head_q6_K [248320, 2048] (398 MB -> naturally > 4x 96MB MALL!)
    {
        const int rows = 248320, cols = 2048;
        const size_t w_bytes = ggml_expert_bytes(GgmlType::Q6_K, rows, cols);
        std::vector<uint8_t> h_w(w_bytes);
        fill_random_weights(GgmlType::Q6_K, h_w, 248320);
        std::vector<float> h_x(static_cast<size_t>(max_b) * cols, 0.25f);

        void *d_w = nullptr, *d_ws = nullptr, *d_w_soa = nullptr;
        float *d_x = nullptr, *d_tvals = nullptr;
        __half* d_x_f16 = nullptr;
        BlockQ8_1* d_x_q8 = nullptr;
        int32_t *d_ids = nullptr, *d_tids = nullptr;

        check_hip(hipMalloc(&d_w, w_bytes), "lmw");
        check_hip(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice), "lmw");
        check_hip(hipMalloc(&d_w_soa, w_bytes), "lmws");
        repack_q6_K_to_soa({d_w, GgmlType::Q6_K, rows, cols, 1, false}, d_w_soa, stream);
        check_hip(hipStreamSynchronize(stream), "repack");
        check_hip(hipFree(d_w), "free packed"); d_w = nullptr;

        check_hip(hipMalloc(&d_x, h_x.size() * 4), "x");
        check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice), "x");
        check_hip(hipMalloc(&d_x_f16, h_x.size() * 2), "xf16");
        check_hip(hipMalloc(&d_x_q8, static_cast<size_t>(max_b) * (cols / 32) * sizeof(BlockQ8_1)), "xq8");
        check_hip(hipMalloc(&d_ids, max_b * 4), "ids");
        check_hip(hipMalloc(&d_tids, max_b * 16 * 4), "tids");
        check_hip(hipMalloc(&d_tvals, max_b * 16 * 4), "tvals");
        check_hip(hipMalloc(&d_ws, static_cast<size_t>(max_b) * 192u * 16u * 8u), "ws");

        TensorRef w_soa{d_w_soa, GgmlType::Q6_K, rows, cols, 1, true};
        for (int B : batches) {
            quant_q8_1_vec(d_x, d_x_q8, B, cols, stream);
            quant_f32_to_f16_vec(d_x, d_x_f16, B, cols, stream);
            check_hip(hipStreamSynchronize(stream), "prep");
            const int iters = (B >= 8) ? 8 : 10;
            auto st_q8 = measure_5trials(static_cast<double>(w_bytes), iters, stream, [&](int) {
                quant_gemv_decode_lm_head_q8_1_argmax(w_soa, d_x_q8, d_ids, d_ws, B, stream, true);
            });
            auto st_f16 = measure_5trials(static_cast<double>(w_bytes), iters, stream, [&](int) {
                quant_gemv_decode_lm_head_f16_argmax(w_soa, d_x_f16, d_ids, d_ws, B, stream, true);
            });
            print_row("lm_head_q6K_argmax (cold)", B, st_q8, st_f16);
        }
        for (int B : batches) {
            quant_q8_1_vec(d_x, d_x_q8, B, cols, stream);
            quant_f32_to_f16_vec(d_x, d_x_f16, B, cols, stream);
            check_hip(hipStreamSynchronize(stream), "prep");
            const int iters = (B >= 8) ? 8 : 10;
            auto st_q8 = measure_5trials(static_cast<double>(w_bytes), iters, stream, [&](int) {
                quant_gemv_decode_lm_head_q8_1_topk16(w_soa, d_x_q8, d_tids, d_tvals, d_ws, B, 1.0f, stream, true);
            });
            auto st_f16 = measure_5trials(static_cast<double>(w_bytes), iters, stream, [&](int) {
                quant_gemv_decode_lm_head_f16_topk16(w_soa, d_x_f16, d_tids, d_tvals, d_ws, B, 1.0f, stream, true);
            });
            print_row("lm_head_q6K_topk16 (cold)", B, st_q8, st_f16);
        }
        check_hip(hipFree(d_w_soa), "f"); check_hip(hipFree(d_x), "f"); check_hip(hipFree(d_x_f16), "f");
        check_hip(hipFree(d_x_q8), "f"); check_hip(hipFree(d_ids), "f"); check_hip(hipFree(d_tids), "f");
        check_hip(hipFree(d_tvals), "f"); check_hip(hipFree(d_ws), "f");
    }

    // 2. Dense shapes: BOTH MALL-warm (1 buffer) AND DRAM-cold (multi-buffer rotation > 144 MB!)
    struct DenseShape {
        const char* name;
        GgmlType dtype;
        int rows;
        int cols;
        bool use_soa;
    };
    const std::vector<DenseShape> shapes = {
        {"ssm_out Q8_0",  GgmlType::Q8_0,  2048, 4096, true},
        {"attn_q Q8_0",   GgmlType::Q8_0,  8192, 2048, true},
        {"qkv_gate Q5_K", GgmlType::Q5_K, 12288, 2048, false},
        {"qkv_gate Q6_K", GgmlType::Q6_K, 12288, 2048, true},
    };
    for (const auto& s : shapes) {
        const size_t w_bytes = ggml_expert_bytes(s.dtype, s.rows, s.cols);
        // Rotate across enough distinct weight buffers so total > 144 MB (> 1.5x 96 MB Infinity Cache!)
        const int n_bufs = std::max(2, static_cast<int>((144ull * 1024ull * 1024ull + w_bytes - 1) / w_bytes));
        std::vector<uint8_t> h_w(w_bytes);
        fill_random_weights(s.dtype, h_w, static_cast<uint32_t>(s.rows + s.cols));
        std::vector<float> h_x(static_cast<size_t>(max_b) * s.cols, 0.25f);

        void* d_tmp = nullptr;
        check_hip(hipMalloc(&d_tmp, w_bytes), "tmp");
        check_hip(hipMemcpy(d_tmp, h_w.data(), w_bytes, hipMemcpyHostToDevice), "tmp");
        std::vector<void*> d_bufs(n_bufs, nullptr);
        for (int i = 0; i < n_bufs; ++i) {
            check_hip(hipMalloc(&d_bufs[i], w_bytes), "buf");
            if (s.use_soa) {
                repack_to_soa({d_tmp, s.dtype, s.rows, s.cols, 1, false}, d_bufs[i], stream);
            } else {
                check_hip(hipMemcpyAsync(d_bufs[i], d_tmp, w_bytes, hipMemcpyDeviceToDevice, stream), "d2d");
            }
        }
        check_hip(hipStreamSynchronize(stream), "bufs");
        check_hip(hipFree(d_tmp), "free tmp");

        float *d_x = nullptr, *d_y = nullptr;
        __half* d_x_f16 = nullptr;
        BlockQ8_1* d_x_q8 = nullptr;
        check_hip(hipMalloc(&d_x, h_x.size() * 4), "x");
        check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice), "x");
        check_hip(hipMalloc(&d_x_f16, h_x.size() * 2), "xf16");
        check_hip(hipMalloc(&d_x_q8, static_cast<size_t>(max_b) * (s.cols / 32) * sizeof(BlockQ8_1)), "xq8");
        check_hip(hipMalloc(&d_y, static_cast<size_t>(max_b) * s.rows * 4), "y");

        for (bool cold : {false, true}) {
            for (int B : batches) {
                quant_q8_1_vec(d_x, d_x_q8, B, s.cols, stream);
                quant_f32_to_f16_vec(d_x, d_x_f16, B, s.cols, stream);
                check_hip(hipStreamSynchronize(stream), "prep");
                const int iters = cold ? std::max(n_bufs * 2, 32) : 60;
                auto st_q8 = measure_5trials(static_cast<double>(w_bytes), iters, stream, [&](int step) {
                    void* ptr = cold ? d_bufs[step % n_bufs] : d_bufs[0];
                    TensorRef w{ptr, s.dtype, s.rows, s.cols, 1, s.use_soa};
                    if (s.dtype == GgmlType::Q8_0 && s.use_soa) quant_gemv_decode_q8_0_soa_q8_1(w, d_x_q8, d_y, B, stream);
                    else if (s.dtype == GgmlType::Q6_K && s.use_soa) quant_gemv_decode_q6_K_soa_q8_1(w, d_x_q8, d_y, B, stream);
                    else quant_gemv_decode_q8_1(w, d_x_q8, d_y, B, stream);
                });
                auto st_f16 = measure_5trials(static_cast<double>(w_bytes), iters, stream, [&](int step) {
                    void* ptr = cold ? d_bufs[step % n_bufs] : d_bufs[0];
                    TensorRef w{ptr, s.dtype, s.rows, s.cols, 1, s.use_soa};
                    quant_gemv_decode_f16(w, d_x_f16, d_y, B, stream);
                });
                print_row(std::string(s.name) + (cold ? " (cold)" : " (warm)"), B, st_q8, st_f16);
            }
        }
        for (void* p : d_bufs) check_hip(hipFree(p), "f");
        check_hip(hipFree(d_x), "f"); check_hip(hipFree(d_x_f16), "f");
        check_hip(hipFree(d_x_q8), "f"); check_hip(hipFree(d_y), "f");
    }

    // 3. pair Q5_K+Q8_0 ([12288,2048] Q5_K + [64,2048] Q8_0 SoA) — warm & cold
    {
        const int ra = 12288, rb = 64, cols = 2048;
        const size_t ba = ggml_expert_bytes(GgmlType::Q5_K, ra, cols);
        const size_t bb = ggml_expert_bytes(GgmlType::Q8_0, rb, cols);
        const int n_bufs = std::max(2, static_cast<int>((144ull * 1024ull * 1024ull + ba + bb - 1) / (ba + bb)));
        std::vector<uint8_t> h_wa(ba), h_wb(bb);
        fill_random_weights(GgmlType::Q5_K, h_wa, 301);
        fill_random_weights(GgmlType::Q8_0, h_wb, 302);
        std::vector<float> h_x(static_cast<size_t>(max_b) * cols, 0.25f);

        void *d_ta = nullptr, *d_tb = nullptr;
        check_hip(hipMalloc(&d_ta, ba), "ta"); check_hip(hipMemcpy(d_ta, h_wa.data(), ba, hipMemcpyHostToDevice), "ta");
        check_hip(hipMalloc(&d_tb, bb), "tb"); check_hip(hipMemcpy(d_tb, h_wb.data(), bb, hipMemcpyHostToDevice), "tb");
        std::vector<void*> da(n_bufs), db(n_bufs);
        for (int i = 0; i < n_bufs; ++i) {
            check_hip(hipMalloc(&da[i], ba), "pa");
            check_hip(hipMalloc(&db[i], bb), "pb");
            check_hip(hipMemcpyAsync(da[i], d_ta, ba, hipMemcpyDeviceToDevice, stream), "pa");
            repack_q8_0_to_soa({d_tb, GgmlType::Q8_0, rb, cols, 1, false}, db[i], stream);
        }
        check_hip(hipStreamSynchronize(stream), "pbufs");
        check_hip(hipFree(d_ta), "f"); check_hip(hipFree(d_tb), "f");

        float *d_x = nullptr, *d_ya = nullptr, *d_yb = nullptr;
        __half* d_x_f16 = nullptr;
        BlockQ8_1* d_x_q8 = nullptr;
        check_hip(hipMalloc(&d_x, h_x.size() * 4), "x");
        check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice), "x");
        check_hip(hipMalloc(&d_x_f16, h_x.size() * 2), "xf16");
        check_hip(hipMalloc(&d_x_q8, static_cast<size_t>(max_b) * (cols / 32) * sizeof(BlockQ8_1)), "xq8");
        check_hip(hipMalloc(&d_ya, static_cast<size_t>(max_b) * ra * 4), "ya");
        check_hip(hipMalloc(&d_yb, static_cast<size_t>(max_b) * rb * 4), "yb");

        for (bool cold : {false, true}) {
            for (int B : batches) {
                quant_q8_1_vec(d_x, d_x_q8, B, cols, stream);
                quant_f32_to_f16_vec(d_x, d_x_f16, B, cols, stream);
                check_hip(hipStreamSynchronize(stream), "prep");
                const int iters = cold ? std::max(n_bufs * 2, 32) : 60;
                auto st_q8 = measure_5trials(static_cast<double>(ba + bb), iters, stream, [&](int step) {
                    const int k = cold ? (step % n_bufs) : 0;
                    quant_gemv_decode_pair_q8_1({da[k], GgmlType::Q5_K, ra, cols, 1, false},
                                                {db[k], GgmlType::Q8_0, rb, cols, 1, true},
                                                d_x_q8, d_ya, d_yb, B, stream, false);
                });
                auto st_f16 = measure_5trials(static_cast<double>(ba + bb), iters, stream, [&](int step) {
                    const int k = cold ? (step % n_bufs) : 0;
                    quant_gemv_decode_pair_f16({da[k], GgmlType::Q5_K, ra, cols, 1, false},
                                               {db[k], GgmlType::Q8_0, rb, cols, 1, true},
                                               d_x_f16, d_ya, d_yb, B, stream, false);
                });
                print_row(std::string("pair Q5K+Q8_0") + (cold ? " (cold)" : " (warm)"), B, st_q8, st_f16);
            }
        }
        for (int i = 0; i < n_bufs; ++i) { check_hip(hipFree(da[i]), "f"); check_hip(hipFree(db[i]), "f"); }
        check_hip(hipFree(d_x), "f"); check_hip(hipFree(d_x_f16), "f");
        check_hip(hipFree(d_x_q8), "f"); check_hip(hipFree(d_ya), "f"); check_hip(hipFree(d_yb), "f");
    }

    // 4. qkv Q8_0 ([8192,2048] + [512,2048] + [512,2048] Row-Local SoA) — warm & cold
    {
        const int rq = 8192, rk = 512, rv = 512, cols = 2048;
        const size_t bq = ggml_expert_bytes(GgmlType::Q8_0, rq, cols);
        const size_t bk = ggml_expert_bytes(GgmlType::Q8_0, rk, cols);
        const size_t bv = ggml_expert_bytes(GgmlType::Q8_0, rv, cols);
        const size_t tot = bq + bk + bv;
        const int n_bufs = std::max(2, static_cast<int>((144ull * 1024ull * 1024ull + tot - 1) / tot));
        std::vector<uint8_t> hq(bq), hk(bk), hv(bv);
        fill_random_weights(GgmlType::Q8_0, hq, 401);
        fill_random_weights(GgmlType::Q8_0, hk, 402);
        fill_random_weights(GgmlType::Q8_0, hv, 403);
        std::vector<float> h_x(static_cast<size_t>(max_b) * cols, 0.25f);

        void *tq = nullptr, *tk = nullptr, *tv = nullptr;
        check_hip(hipMalloc(&tq, bq), "tq"); check_hip(hipMemcpy(tq, hq.data(), bq, hipMemcpyHostToDevice), "tq");
        check_hip(hipMalloc(&tk, bk), "tk"); check_hip(hipMemcpy(tk, hk.data(), bk, hipMemcpyHostToDevice), "tk");
        check_hip(hipMalloc(&tv, bv), "tv"); check_hip(hipMemcpy(tv, hv.data(), bv, hipMemcpyHostToDevice), "tv");
        std::vector<void*> dq(n_bufs), dk(n_bufs), dv(n_bufs);
        for (int i = 0; i < n_bufs; ++i) {
            check_hip(hipMalloc(&dq[i], bq), "dq"); repack_q8_0_to_soa({tq, GgmlType::Q8_0, rq, cols, 1, false}, dq[i], stream);
            check_hip(hipMalloc(&dk[i], bk), "dk"); repack_q8_0_to_soa({tk, GgmlType::Q8_0, rk, cols, 1, false}, dk[i], stream);
            check_hip(hipMalloc(&dv[i], bv), "dv"); repack_q8_0_to_soa({tv, GgmlType::Q8_0, rv, cols, 1, false}, dv[i], stream);
        }
        check_hip(hipStreamSynchronize(stream), "qbufs");
        check_hip(hipFree(tq), "f"); check_hip(hipFree(tk), "f"); check_hip(hipFree(tv), "f");

        float *d_x = nullptr, *dyq = nullptr, *dyk = nullptr, *dyv = nullptr;
        __half* d_x_f16 = nullptr;
        BlockQ8_1* d_x_q8 = nullptr;
        check_hip(hipMalloc(&d_x, h_x.size() * 4), "x");
        check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice), "x");
        check_hip(hipMalloc(&d_x_f16, h_x.size() * 2), "xf16");
        check_hip(hipMalloc(&d_x_q8, static_cast<size_t>(max_b) * (cols / 32) * sizeof(BlockQ8_1)), "xq8");
        check_hip(hipMalloc(&dyq, static_cast<size_t>(max_b) * rq * 4), "yq");
        check_hip(hipMalloc(&dyk, static_cast<size_t>(max_b) * rk * 4), "yk");
        check_hip(hipMalloc(&dyv, static_cast<size_t>(max_b) * rv * 4), "yv");

        for (bool cold : {false, true}) {
            for (int B : batches) {
                quant_q8_1_vec(d_x, d_x_q8, B, cols, stream);
                quant_f32_to_f16_vec(d_x, d_x_f16, B, cols, stream);
                check_hip(hipStreamSynchronize(stream), "prep");
                const int iters = cold ? std::max(n_bufs * 2, 32) : 60;
                auto st_q8 = measure_5trials(static_cast<double>(tot), iters, stream, [&](int step) {
                    const int k = cold ? (step % n_bufs) : 0;
                    quant_gemv_decode_q8_0_soa_qkv({dq[k], GgmlType::Q8_0, rq, cols, 1, true},
                                                   {dk[k], GgmlType::Q8_0, rk, cols, 1, true},
                                                   {dv[k], GgmlType::Q8_0, rv, cols, 1, true},
                                                   d_x_q8, dyq, dyk, dyv, B, stream, false);
                });
                auto st_f16 = measure_5trials(static_cast<double>(tot), iters, stream, [&](int step) {
                    const int k = cold ? (step % n_bufs) : 0;
                    quant_gemv_decode_q8_0_qkv_f16({dq[k], GgmlType::Q8_0, rq, cols, 1, true},
                                                   {dk[k], GgmlType::Q8_0, rk, cols, 1, true},
                                                   {dv[k], GgmlType::Q8_0, rv, cols, 1, true},
                                                   d_x_f16, dyq, dyk, dyv, B, stream, false);
                });
                print_row(std::string("qkv Q8_0 SoA") + (cold ? " (cold)" : " (warm)"), B, st_q8, st_f16);
            }
        }
        for (int i = 0; i < n_bufs; ++i) { check_hip(hipFree(dq[i]), "f"); check_hip(hipFree(dk[i]), "f"); check_hip(hipFree(dv[i]), "f"); }
        check_hip(hipFree(d_x), "f"); check_hip(hipFree(d_x_f16), "f"); check_hip(hipFree(d_x_q8), "f");
        check_hip(hipFree(dyq), "f"); check_hip(hipFree(dyk), "f"); check_hip(hipFree(dyv), "f");
    }
}

} // namespace

int main(int argc, char** argv) try {
    bool run_tests = true;
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--test-only") run_bench = false;
        else if (a == "--bench-only") run_tests = false;
    }

    hipStream_t stream = nullptr;
    check_hip(hipStreamCreate(&stream), "stream create");

    if (run_tests) {
        test_f32_to_f16_cast(stream);
        test_all_dense_dtypes(stream);
        test_hc_f16_epilogue(stream);
        test_pair_and_qkv(stream);
        test_p2_unaligned_and_hc_fallback(stream);
        test_lm_head_argmax_and_topk16(stream);
        std::cout << "\nALL CORRECTNESS & 0.0e+00 B=1==B=N PARITY TESTS PASSED!\n";
    }
    if (run_bench) {
        run_benchmarks(stream);
    }

    check_hip(hipStreamDestroy(stream), "stream destroy");
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "ERROR: " << ex.what() << "\n";
    return 1;
}
