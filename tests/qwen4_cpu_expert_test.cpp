#include "qwen4_cpu_expert.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using g4::CpuMoeIsa;
using g4::CpuMoePool;
using g4::quant::GgmlType;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << '\n';
        std::exit(1);
    }
}

uint32_t f32_bits(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

float bits_f32(uint32_t b) noexcept {
    float v = 0.f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

bool float_bits_equal(float a, float b) noexcept {
    return f32_bits(a) == f32_bits(b);
}

uint16_t encode_f16_clean(float f) noexcept {
    return g4::qwen4::cpu_f32_to_f16_rne_scalar(f);
}

// Fill quantized matrix [rows, cols] with random valid payloads and finite FP16 block scales.
std::vector<uint8_t> make_random_quant_matrix(GgmlType dt, int rows, int cols, uint32_t seed,
                                              float scale_range = 0.002f) {
    const auto tr = g4::quant::ggml_type_traits(dt);
    require(tr.block_elements > 0 && (cols % tr.block_elements) == 0, "invalid quant shape");
    const size_t rb = g4::quant::ggml_row_bytes(dt, cols);
    const size_t nblk = size_t(cols / tr.block_elements);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> sdist(-scale_range, scale_range);

    std::vector<uint8_t> buf(size_t(rows) * rb);
    for (uint8_t& b : buf) b = static_cast<uint8_t>(bdist(rng));

    for (int r = 0; r < rows; ++r) {
        for (size_t bi = 0; bi < nblk; ++bi) {
            uint8_t* bp = buf.data() + size_t(r) * rb + bi * size_t(tr.block_bytes);
            const uint16_t d = encode_f16_clean(sdist(rng));
            if (dt == GgmlType::Q6_K) {
                std::memcpy(bp + 208, &d, 2);
            } else {
                std::memcpy(bp, &d, 2);
                if (dt == GgmlType::Q4_K || dt == GgmlType::Q5_K) {
                    const uint16_t dm = encode_f16_clean(sdist(rng));
                    std::memcpy(bp + 2, &dm, 2);
                }
            }
        }
    }
    return buf;
}

std::vector<CpuMoeIsa> supported_host_isas() {
    const CpuMoeIsa host = g4::detect_cpu_moe_isa();
    std::vector<CpuMoeIsa> out = {CpuMoeIsa::scalar};
    if (host == CpuMoeIsa::avx2 || host == CpuMoeIsa::avx512 || host == CpuMoeIsa::avx512_vnni) {
        out.push_back(CpuMoeIsa::avx2);
    }
    if (host == CpuMoeIsa::avx512 || host == CpuMoeIsa::avx512_vnni) {
        out.push_back(CpuMoeIsa::avx512);
    }
    if (host == CpuMoeIsa::avx512_vnni) {
        out.push_back(CpuMoeIsa::avx512_vnni);
    }
    return out;
}

// ============================================================================
// Test 1: cpu_round_f16 bit-exact across 100k+ values (normals, subnormals,
//         tie-to-even, overflow, Inf, NaN, signed zero, and odd tail lengths)
// ============================================================================
void test_round_f16_bit_exact(const std::vector<CpuMoeIsa>& isas) {
    std::vector<float> vals;
    vals.reserve(140000);

    // Exhaustively test every exact binary16 value plus nearby FP32 neighbors & midpoints.
    for (uint32_t h = 0; h < 65536u; ++h) {
        const float f = g4::qwen4::kv_host_fp16_to_f32(static_cast<uint16_t>(h));
        vals.push_back(f);
        if (std::isfinite(f) && h != 0x0000u && h != 0x8000u) {
            const uint32_t b = f32_bits(f);
            // Midpoint between adjacent FP16 values (exact tie-to-even test).
            vals.push_back(bits_f32(b | 0x00001000u));
        }
    }

    // Explicit edge cases: signed zeros, subnormal boundaries, exact halfways, overflow, Inf, NaN.
    const uint32_t special_bits[] = {
        0x00000000u, 0x80000000u, // +0.0, -0.0
        0x33000000u, 0xB3000000u, // +/- 2^-25 (exact halfway to smallest subnormal -> ties to even 0)
        0x33000001u, 0xB3000001u, // +/- just above 2^-25 -> rounds up to 0x0001 / 0x8001
        0x33800000u, 0xB3800000u, // +/- 2^-24 (smallest subnormal)
        0x33C00000u, 0xB3C00000u, // +/- 1.5 * 2^-24 (tie between 0x0001 and 0x0002 -> rounds to even 0x0002)
        0x34200000u, 0xB4200000u, // +/- 2.5 * 2^-24 (tie between 0x0002 and 0x0003 -> rounds to even 0x0002)
        0x387FE000u, 0x387FF000u, // largest subnormal / tie to smallest normal 2^-14
        0x38800000u, 0xB8800000u, // +/- 2^-14 (smallest normal)
        0x477FE000u, 0x477FF000u, // max finite FP16 (65504) & overflow tie (65520 -> +Inf)
        0xC77FE000u, 0xC77FF000u, // -65504 & -65520 -> -Inf
        0x47800000u, 0xC7800000u, // +/- 65536 -> +/- Inf
        0x7F800000u, 0xFF800000u, // +Inf, -Inf
        0x7FC00000u, 0xFFC00000u, // +QNaN, -QNaN
        0x7FC02000u, 0xFFD54000u, // QNaN with payload
        0x7F802000u, 0xFF804000u, // SNaN -> quieted identically
    };
    for (uint32_t sb : special_bits) vals.push_back(bits_f32(sb));

    // Random bit patterns across normal/subnormal range.
    std::mt19937 rng(20261206u);
    std::uniform_int_distribution<uint32_t> udist(0u, 0xFFFFFFFFu);
    for (int i = 0; i < 20000; ++i) {
        const uint32_t b = udist(rng);
        // Include all finite, inf, and NaN patterns.
        vals.push_back(bits_f32(b));
    }

    const int n = static_cast<int>(vals.size());
    std::vector<float> ref(static_cast<size_t>(n)), got(static_cast<size_t>(n));
    g4::qwen4::cpu_round_f16(vals.data(), ref.data(), n, CpuMoeIsa::scalar);

    for (CpuMoeIsa isa : isas) {
        if (isa == CpuMoeIsa::scalar) continue;
        std::fill(got.begin(), got.end(), 0.f);
        g4::qwen4::cpu_round_f16(vals.data(), got.data(), n, isa);
        for (int i = 0; i < n; ++i) {
            if (!float_bits_equal(ref[size_t(i)], got[size_t(i)])) {
                // Note: SNaN vs QNaN quieting: verify exact payload equality for non-NaN and check NaN bits.
                std::cerr << "cpu_round_f16 mismatch isa=" << g4::cpu_moe_isa_name(isa)
                          << " idx=" << i << " in=0x" << std::hex << f32_bits(vals[size_t(i)])
                          << " ref=0x" << f32_bits(ref[size_t(i)])
                          << " got=0x" << f32_bits(got[size_t(i)]) << std::dec << '\n';
                require(false, "cpu_round_f16 bit-exact mismatch");
            }
        }
        // Test unaligned/non-multiple-of-16 lengths (1..65) and in-place operation.
        for (int len = 1; len <= 65; ++len) {
            std::vector<float> tmp(vals.begin() + 17, vals.begin() + 17 + len);
            std::vector<float> tmp_ref = tmp;
            g4::qwen4::cpu_round_f16(tmp_ref.data(), tmp_ref.data(), len, CpuMoeIsa::scalar);
            g4::qwen4::cpu_round_f16(tmp.data(), tmp.data(), len, isa);
            for (int j = 0; j < len; ++j) {
                require(float_bits_equal(tmp_ref[size_t(j)], tmp[size_t(j)]),
                        "cpu_round_f16 tail/in-place mismatch");
            }
        }
    }

    std::cout << "[PASS] cpu_round_f16 bit-exact across " << n
              << " values (all 65536 FP16 + ties + subnormals + Inf/NaN + tails 1..65)\n";
}

// ============================================================================
// Test 2: Single-row FP32 / f16_round dot vs scalar reference (all 8 dtypes)
//         AND single-row q8_1 bit-exact vs scalar (all 5 q8_1 dtypes)
// ============================================================================
void test_single_row_dots(const std::vector<CpuMoeIsa>& isas) {
    const std::array<GgmlType, 8> fp32_dtypes = {
        GgmlType::IQ4_XS, GgmlType::IQ4_NL, GgmlType::Q4_K, GgmlType::Q5_K,
        GgmlType::Q6_K,   GgmlType::Q8_0,   GgmlType::IQ3_XXS, GgmlType::IQ3_S,
    };
    const std::array<GgmlType, 5> q8_dtypes = {
        GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::IQ4_XS, GgmlType::IQ3_XXS, GgmlType::IQ3_S,
    };
    const std::array<std::pair<int, unsigned>, 2> shapes = {{{2048, 32u}, {512, 16u}}};

    std::mt19937 rng(123456u);
    std::uniform_real_distribution<float> fdist(-1.5f, 1.5f);
    std::vector<float> x_raw(2048), x_f16(2048);
    for (float& v : x_raw) v = fdist(rng);
    g4::qwen4::cpu_round_f16(x_raw.data(), x_f16.data(), 2048, CpuMoeIsa::scalar);

    std::vector<g4::qwen4::CpuActivationBlock> x_q8(64);
    for (int b = 0; b < 64; ++b) {
        x_q8[size_t(b)] = g4::qwen4::cpu_activation(x_raw.data() + b * 32, false, CpuMoeIsa::scalar);
    }

    std::cout << "  FP32/f16_round single-row accuracy vs scalar dequant_ggml_row_f32 & FP64 reference:\n";
    for (GgmlType dt : fp32_dtypes) {
        const auto tr = g4::quant::ggml_type_traits(dt);
        for (CpuMoeIsa isa : isas) {
            if (isa == CpuMoeIsa::scalar || isa == CpuMoeIsa::avx512_vnni) continue;
            float worst_abs = 0.f, worst_rel = 0.f, worst_rel_l1 = 0.f;
            double worst_vs_f64_simd = 0.0, worst_vs_f64_scalar = 0.0;
            for (auto [cols, lanes] : shapes) {
                auto mat = make_random_quant_matrix(dt, 16, cols, 1000u + uint32_t(dt) * 17u + uint32_t(cols));
                const size_t rb = g4::quant::ggml_row_bytes(dt, cols);
                float wbuf[2048];
                for (int r = 0; r < 16; ++r) {
                    const uint8_t* rp = mat.data() + size_t(r) * rb;
                    g4::qwen4::dequant_ggml_row_f32(dt, rp, wbuf, cols);
                    double ref64 = 0.0, l1 = 0.0;
                    for (int j = 0; j < cols; ++j) {
                        const double p = double(wbuf[j]) * double(x_f16[size_t(j)]);
                        ref64 += p;
                        l1 += std::fabs(p);
                    }
                    const float ref = g4::qwen4::cpu_expert_row_dot(
                        dt, rp, cols, x_f16.data(), nullptr, lanes, CpuMoeIsa::scalar);
                    const float got = g4::qwen4::cpu_expert_row_dot(
                        dt, rp, cols, x_f16.data(), nullptr, lanes, isa);
                    require(std::isfinite(ref) && std::isfinite(got), "nonfinite fp32 dot");
                    const float abs_err = std::fabs(ref - got);
                    const float denom = std::max(1.0f, std::fabs(ref));
                    const float rel_err = abs_err / denom;
                    const float rel_l1 = float(double(abs_err) / std::max(1.0, l1));
                    const double err_simd_f64 = std::fabs(double(got) - ref64);
                    const double err_scalar_f64 = std::fabs(double(ref) - ref64);
                    const double rel_simd_f64_l1 = err_simd_f64 / std::max(1.0, l1);
                    worst_abs = std::max(worst_abs, abs_err);
                    worst_rel = std::max(worst_rel, rel_err);
                    worst_rel_l1 = std::max(worst_rel_l1, rel_l1);
                    worst_vs_f64_simd = std::max(worst_vs_f64_simd, err_simd_f64);
                    worst_vs_f64_scalar = std::max(worst_vs_f64_scalar, err_scalar_f64);
                    if (rel_l1 > 1e-6f || rel_simd_f64_l1 > 5e-7) {
                        std::cerr << "FP32 dot accuracy fail dtype=" << tr.name
                                  << " isa=" << g4::cpu_moe_isa_name(isa)
                                  << " cols=" << cols << " ref=" << ref << " got=" << got
                                  << " ref64=" << ref64 << " l1=" << l1
                                  << " abs=" << abs_err << " rel_l1=" << rel_l1
                                  << " simd_f64_l1=" << rel_simd_f64_l1 << '\n';
                        require(false, "FP32 SIMD dot exceeded tolerance");
                    }
                }
            }
            std::cout << "    " << std::left << std::setw(8) << tr.name
                      << " " << std::setw(8) << g4::cpu_moe_isa_name(isa)
                      << " max_abs=" << std::scientific << std::setprecision(2) << worst_abs
                      << " max_rel=" << worst_rel
                      << " rel_l1=" << worst_rel_l1
                      << " vs_f64(simd=" << worst_vs_f64_simd << ",scalar=" << worst_vs_f64_scalar << ")"
                      << std::fixed << '\n';
        }
        // Verify avx512 and avx512_vnni are bit-exact for FP32 path.
        if (std::find(isas.begin(), isas.end(), CpuMoeIsa::avx512_vnni) != isas.end()) {
            auto mat = make_random_quant_matrix(dt, 4, 2048, 777u + uint32_t(dt));
            const size_t rb = g4::quant::ggml_row_bytes(dt, 2048);
            for (int r = 0; r < 4; ++r) {
                const float a = g4::qwen4::cpu_expert_row_dot(dt, mat.data() + size_t(r) * rb, 2048, x_f16.data(), nullptr, 32, CpuMoeIsa::avx512);
                const float b = g4::qwen4::cpu_expert_row_dot(dt, mat.data() + size_t(r) * rb, 2048, x_f16.data(), nullptr, 32, CpuMoeIsa::avx512_vnni);
                require(float_bits_equal(a, b), "avx512 vs avx512_vnni FP32 dot mismatch");
            }
        }
    }

    // Verify q8_1 bit-exact vs scalar across all 5 dtypes.
    for (GgmlType dt : q8_dtypes) {
        for (auto [cols, lanes] : shapes) {
            auto mat = make_random_quant_matrix(dt, 8, cols, 2000u + uint32_t(dt) * 13u + uint32_t(cols));
            const size_t rb = g4::quant::ggml_row_bytes(dt, cols);
            for (int r = 0; r < 8; ++r) {
                const uint8_t* rp = mat.data() + size_t(r) * rb;
                const float ref = g4::qwen4::cpu_expert_row_dot(dt, rp, cols, x_raw.data(), x_q8.data(), lanes, CpuMoeIsa::scalar);
                for (CpuMoeIsa isa : isas) {
                    const float got = g4::qwen4::cpu_expert_row_dot(dt, rp, cols, x_raw.data(), x_q8.data(), lanes, isa);
                    require(float_bits_equal(ref, got), "q8_1 SIMD dot not bit-exact with scalar");
                }
            }
        }
    }
    std::cout << "[PASS] Single-row FP32 (all 8 dtypes <= 1e-5) & q8_1 (all 5 dtypes bit-exact)\n";
}

// ============================================================================
// Test 3: Direct multi-row cpu_expert_row_dot_m<M> bit-exact vs M x single-row
// ============================================================================
template <int M>
void check_multi_row_m(GgmlType dt, int cols, unsigned lanes, CpuMoeIsa isa,
                       bool use_q8, const std::vector<uint8_t>& mat,
                       const float* const xs[M], const g4::qwen4::CpuActivationBlock* const qs[M]) {
    const size_t rb = g4::quant::ggml_row_bytes(dt, cols);
    for (int r = 0; r < 8; ++r) {
        const uint8_t* rp = mat.data() + size_t(r) * rb;
        float ref[M]{};
        float got[M]{};
        for (int m = 0; m < M; ++m) {
            ref[m] = g4::qwen4::cpu_expert_row_dot(dt, rp, cols, xs[m], use_q8 ? qs[m] : nullptr, lanes, isa);
        }
        g4::qwen4::cpu_expert_row_dot_m<M>(dt, rp, cols, xs, qs, use_q8, lanes, isa, got);
        for (int m = 0; m < M; ++m) {
            if (!float_bits_equal(ref[m], got[m])) {
                std::cerr << "multi-row M=" << M << " mismatch dtype=" << g4::quant::ggml_type_name(dt)
                          << " isa=" << g4::cpu_moe_isa_name(isa) << " use_q8=" << use_q8
                          << " cols=" << cols << " m=" << m
                          << " ref=0x" << std::hex << f32_bits(ref[m])
                          << " got=0x" << f32_bits(got[m]) << std::dec << '\n';
                require(false, "cpu_expert_row_dot_m not bit-exact with M x single-row");
            }
        }
    }
}

void test_multi_row_bit_exact(const std::vector<CpuMoeIsa>& isas) {
    const std::array<GgmlType, 8> all_dtypes = {
        GgmlType::IQ4_XS, GgmlType::IQ4_NL, GgmlType::Q4_K, GgmlType::Q5_K,
        GgmlType::Q6_K,   GgmlType::Q8_0,   GgmlType::IQ3_XXS, GgmlType::IQ3_S,
    };
    std::mt19937 rng(987654u);
    std::uniform_real_distribution<float> fdist(-1.25f, 1.25f);
    std::array<std::vector<float>, 4> xs_buf;
    std::array<std::vector<g4::qwen4::CpuActivationBlock>, 4> qs_buf;
    const float* xs[4]{};
    const g4::qwen4::CpuActivationBlock* qs[4]{};
    for (int m = 0; m < 4; ++m) {
        xs_buf[size_t(m)].resize(2048);
        for (float& v : xs_buf[size_t(m)]) v = fdist(rng);
        g4::qwen4::cpu_round_f16(xs_buf[size_t(m)].data(), xs_buf[size_t(m)].data(), 2048, CpuMoeIsa::scalar);
        qs_buf[size_t(m)].resize(64);
        for (int b = 0; b < 64; ++b) {
            qs_buf[size_t(m)][size_t(b)] = g4::qwen4::cpu_activation(xs_buf[size_t(m)].data() + b * 32, false, CpuMoeIsa::scalar);
        }
        xs[m] = xs_buf[size_t(m)].data();
        qs[m] = qs_buf[size_t(m)].data();
    }

    for (GgmlType dt : all_dtypes) {
        for (auto [cols, lanes] : std::array<std::pair<int, unsigned>, 2>{{{2048, 32u}, {512, 16u}}}) {
            auto mat = make_random_quant_matrix(dt, 8, cols, 3000u + uint32_t(dt) * 29u + uint32_t(cols));
            for (CpuMoeIsa isa : isas) {
                for (bool use_q8 : {false, true}) {
                    check_multi_row_m<2>(dt, cols, lanes, isa, use_q8, mat, xs, qs);
                    check_multi_row_m<3>(dt, cols, lanes, isa, use_q8, mat, xs, qs);
                    check_multi_row_m<4>(dt, cols, lanes, isa, use_q8, mat, xs, qs);
                }
            }
        }
    }
    std::cout << "[PASS] cpu_expert_row_dot_m<2,3,4> 0.0 bit-exact vs M x single-row across all 8 dtypes & ISAs\n";
}

// ============================================================================
// Test 4: Batched CpuExpertBatch::evaluate_resolved 0.0 bit-exact match
//         (groups of size 1, 2, 3, 4, >4 split, independent gate/up vs down
//          grouping, mixed gate_dt != up_dt, packed_output false/true,
//          f16_round / fp32 / q8_1)
// ============================================================================
void test_batched_evaluate_resolved(const std::vector<CpuMoeIsa>& isas) {
    struct DTypeCombo {
        GgmlType gate_dt;
        GgmlType up_dt;
        GgmlType down_dt;
    };
    const std::array<DTypeCombo, 5> combos = {{
        {GgmlType::IQ4_XS,  GgmlType::IQ4_XS,  GgmlType::IQ4_XS},
        {GgmlType::IQ3_XXS, GgmlType::IQ3_XXS, GgmlType::IQ3_S},
        {GgmlType::IQ4_XS,  GgmlType::Q4_K,    GgmlType::Q5_K},   // mixed gate_dt != up_dt
        {GgmlType::Q6_K,    GgmlType::Q8_0,    GgmlType::IQ4_NL}, // FP32-only SIMD dtypes
        {GgmlType::Q4_0,    GgmlType::IQ4_XS,  GgmlType::Q4_K},   // unsupported + supported mix
    }};

    constexpr int batch = 4;
    constexpr int hidden = g4::qwen4::CpuExpertBatch::hidden;
    constexpr int ff = g4::qwen4::CpuExpertBatch::ff;
    constexpr int top = g4::qwen4::CpuExpertBatch::top;

    std::mt19937 rng(5551234u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> in_f32(batch * hidden);
    for (float& v : in_f32) v = fdist(rng);

    std::vector<g4::quant::BlockQ8_1> in_q8(batch * (hidden / 32));
    for (int i = 0; i < batch * (hidden / 32); ++i) {
        const auto blk = g4::qwen4::cpu_activation(in_f32.data() + size_t(i) * 32u, true, CpuMoeIsa::scalar);
        in_q8[size_t(i)].d = g4::qwen4::kv_host_f32_to_fp16(blk.scale);
        in_q8[size_t(i)].s = g4::qwen4::kv_host_f32_to_fp16(blk.sum);
        std::memcpy(in_q8[size_t(i)].qs, blk.values, 32);
    }

    // Build 15 cold assignments across 4 batch rows with group sizes:
    //   Gate/Up: expert 0 (size 4), expert 1 (size 3), expert 2 (size 2),
    //            expert 3 (size 1), expert 4 (size 5 -> splits into 4 + 1!).
    //   Down:    independently permuted so some assignments share down_ptr
    //            without sharing gate_ptr/up_ptr and vice versa!
    constexpr int num_experts = 6;
    constexpr int count = 15;
    const std::array<int, count> gu_eid = {0, 1, 2, 0, 4, 3, 1, 4, 0, 2, 4, 1, 0, 4, 4};
    const std::array<int, count> dn_eid = {2, 2, 2, 2, 0, 0, 1, 5, 1, 1, 3, 4, 4, 4, 0};
    const std::array<int, count> slot_ids = {0, 1, 3, 8, 9, 10, 16, 17, 18, 24, 25, 26, 27, 29, 31};

    g4::qwen4::CpuExpertBatch cb;
    std::vector<float> out_ref(batch * top * hidden);
    std::vector<float> out_grp(batch * top * hidden);
    std::array<float, g4::qwen4::CpuExpertBatch::max_batch * top * ff> mid_ref{};

    for (CpuMoeIsa isa : isas) {
        CpuMoePool pool(4, isa);
        for (const auto& c : combos) {
            std::vector<std::vector<uint8_t>> g_w(num_experts), u_w(num_experts), d_w(num_experts);
            for (int e = 0; e < num_experts; ++e) {
                g_w[size_t(e)] = make_random_quant_matrix(c.gate_dt, ff, hidden, 4000u + uint32_t(e) * 11u + uint32_t(c.gate_dt));
                u_w[size_t(e)] = make_random_quant_matrix(c.up_dt,   ff, hidden, 5000u + uint32_t(e) * 13u + uint32_t(c.up_dt));
                d_w[size_t(e)] = make_random_quant_matrix(c.down_dt, hidden, ff, 6000u + uint32_t(e) * 17u + uint32_t(c.down_dt));
            }
            for (int k = 0; k < count; ++k) {
                cb.gate_ptrs[size_t(k)] = g_w[size_t(gu_eid[size_t(k)])].data();
                cb.up_ptrs[size_t(k)]   = u_w[size_t(gu_eid[size_t(k)])].data();
                cb.down_ptrs[size_t(k)] = d_w[size_t(dn_eid[size_t(k)])].data();
                cb.slots[size_t(k)]     = slot_ids[size_t(k)];
            }

            const std::array<g4::qwen4::CpuActMode, 3> modes = {
                g4::qwen4::CpuActMode::f16_round,
                g4::qwen4::CpuActMode::q8_1,
                g4::qwen4::CpuActMode::fp32,
            };
            for (auto act_mode : modes) {
                for (bool packed_output : {false, true}) {
                    for (bool prequant_down : {false, true}) {
                        if (act_mode != g4::qwen4::CpuActMode::q8_1 && prequant_down) continue;
                        const size_t check_elems = packed_output ? size_t(count) * hidden : size_t(batch) * top * hidden;

                        std::fill(out_ref.begin(), out_ref.end(), -123.456f);
                        std::fill(out_grp.begin(), out_grp.end(), -123.456f);

                        g4::qwen4::set_cpu_group_reuse_override(0); // ungrouped M=1 reference
                        cb.evaluate_resolved(pool, c.gate_dt, c.up_dt, c.down_dt, count, batch,
                                             in_f32.data(), in_q8.data(), out_ref.data(),
                                             act_mode, prequant_down, packed_output);
                        mid_ref = cb.mid;

                        g4::qwen4::set_cpu_group_reuse_override(1); // grouped M=2,3,4
                        cb.evaluate_resolved(pool, c.gate_dt, c.up_dt, c.down_dt, count, batch,
                                             in_f32.data(), in_q8.data(), out_grp.data(),
                                             act_mode, prequant_down, packed_output);

                        for (size_t i = 0; i < size_t(count) * ff; ++i) {
                            require(float_bits_equal(mid_ref[i], cb.mid[i]),
                                    "evaluate_resolved grouped mid not bit-exact with ungrouped");
                        }
                        for (size_t i = 0; i < check_elems; ++i) {
                            if (!float_bits_equal(out_ref[i], out_grp[i])) {
                                std::cerr << "evaluate_resolved output mismatch isa=" << g4::cpu_moe_isa_name(isa)
                                          << " gate=" << g4::quant::ggml_type_name(c.gate_dt)
                                          << " up=" << g4::quant::ggml_type_name(c.up_dt)
                                          << " down=" << g4::quant::ggml_type_name(c.down_dt)
                                          << " mode=" << int(act_mode) << " packed=" << packed_output
                                          << " idx=" << i
                                          << " ref=0x" << std::hex << f32_bits(out_ref[i])
                                          << " got=0x" << f32_bits(out_grp[i]) << std::dec << '\n';
                                require(false, "evaluate_resolved grouped output not bit-exact");
                            }
                        }
                    }
                }
            }
        }
    }
    g4::qwen4::set_cpu_group_reuse_override(-1);
    std::cout << "[PASS] Batched CpuExpertBatch::evaluate_resolved 0.0 bit-exact (groups 1/2/3/4/5->4+1, mixed dtypes, packed/unpacked, f16_round/q8_1/fp32)\n";
}

// ============================================================================
// 5-Trial Interleaved Microbenchmarks
// ============================================================================
double median5(std::array<double, 5> v) {
    std::sort(v.begin(), v.end());
    return v[2];
}

void print_trials(const std::array<double, 5>& t) {
    std::cout << "[";
    for (int i = 0; i < 5; ++i) {
        if (i) std::cout << ", ";
        std::cout << std::fixed << std::setprecision(1) << t[size_t(i)];
    }
    std::cout << "]";
}

void run_benchmarks(const std::vector<CpuMoeIsa>& isas) {
    constexpr int hidden = g4::qwen4::CpuExpertBatch::hidden;
    constexpr int ff = g4::qwen4::CpuExpertBatch::ff;
    constexpr int top = g4::qwen4::CpuExpertBatch::top;
    const uint32_t mt_threads = std::max<uint32_t>(2u, g4::default_cpu_moe_threads());

    std::cout << "\n====================================================================\n";
    std::cout << "5-Trial Interleaved Microbenchmarks (hidden=2048, ff=512, MT=" << mt_threads << " threads)\n";
    std::cout << "====================================================================\n";

    std::mt19937 rng(777777u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> in_f32(4 * hidden);
    for (float& v : in_f32) v = fdist(rng);

    const bool has_avx2 = std::find(isas.begin(), isas.end(), CpuMoeIsa::avx2) != isas.end();
    const bool has_avx512 = std::find(isas.begin(), isas.end(), CpuMoeIsa::avx512) != isas.end();
    const bool has_vnni = std::find(isas.begin(), isas.end(), CpuMoeIsa::avx512_vnni) != isas.end();

    // --- Benchmark A: Part A single-row f16_round (scalar vs avx2 vs avx512), 1 expert eval ---
    std::cout << "\n--- Part A: Single-Expert f16_round (M=1, gate+up [512x2048] + down [2048x512]) ---\n";
    const std::array<GgmlType, 8> all_dtypes = {
        GgmlType::IQ4_XS, GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::Q4_K,
        GgmlType::Q5_K,   GgmlType::Q6_K,    GgmlType::Q8_0,  GgmlType::IQ4_NL,
    };

    for (uint32_t nthr : {1u, mt_threads}) {
        std::cout << "\n[Threads = " << nthr << "] (us per expert evaluation; 5 interleaved trials, 20 iters/trial for scalar, 200 for SIMD)\n";
        CpuMoePool pool_s(nthr, CpuMoeIsa::scalar);
        CpuMoePool pool_a2(nthr, has_avx2 ? CpuMoeIsa::avx2 : CpuMoeIsa::scalar);
        CpuMoePool pool_a5(nthr, has_avx512 ? CpuMoeIsa::avx512 : CpuMoeIsa::scalar);
        g4::qwen4::CpuExpertBatch cb;
        std::vector<float> out_buf(top * hidden);

        g4::qwen4::set_cpu_group_reuse_override(0);
        for (GgmlType dt : all_dtypes) {
            auto g_w = make_random_quant_matrix(dt, ff, hidden, 100u + uint32_t(dt));
            auto u_w = make_random_quant_matrix(dt, ff, hidden, 200u + uint32_t(dt));
            auto d_w = make_random_quant_matrix(dt, hidden, ff, 300u + uint32_t(dt));
            cb.gate_ptrs[0] = g_w.data();
            cb.up_ptrs[0] = u_w.data();
            cb.down_ptrs[0] = d_w.data();
            cb.slots[0] = 0;

            auto time_one = [&](CpuMoePool& p, int iters) -> double {
                // Warmup
                cb.evaluate_resolved(p, dt, dt, dt, 1, 1, in_f32.data(), nullptr,
                                     out_buf.data(), g4::qwen4::CpuActMode::f16_round, false, true);
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) {
                    cb.evaluate_resolved(p, dt, dt, dt, 1, 1, in_f32.data(), nullptr,
                                         out_buf.data(), g4::qwen4::CpuActMode::f16_round, false, true);
                }
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
            };

            const int it_s = (nthr == 1u) ? 8 : 20;
            const int it_v = (nthr == 1u) ? 60 : 150;
            std::array<double, 5> ts{}, ta2{}, ta5{};
            for (int tr = 0; tr < 5; ++tr) {
                ts[size_t(tr)] = time_one(pool_s, it_s);
                if (has_avx2) ta2[size_t(tr)] = time_one(pool_a2, it_v);
                if (has_avx512) ta5[size_t(tr)] = time_one(pool_a5, it_v);
            }
            const double ms = median5(ts);
            const double ma2 = has_avx2 ? median5(ta2) : 0.0;
            const double ma5 = has_avx512 ? median5(ta5) : 0.0;
            std::cout << "  " << std::left << std::setw(8) << g4::quant::ggml_type_name(dt)
                      << " scalar=" << std::right << std::setw(7) << std::fixed << std::setprecision(1) << ms << " us";
            if (has_avx2) {
                std::cout << " | avx2=" << std::setw(6) << ma2 << " us (" << std::setprecision(2) << (ms / ma2) << "x)";
            }
            if (has_avx512) {
                std::cout << " | avx512=" << std::setw(6) << std::setprecision(1) << ma5 << " us ("
                          << std::setprecision(2) << (ms / ma5) << "x vs scalar, " << (ma2 / ma5) << "x vs avx2)";
            }
            std::cout << "\n      trials scalar=";
            print_trials(ts);
            if (has_avx2) { std::cout << " avx2="; print_trials(ta2); }
            if (has_avx512) { std::cout << " avx512="; print_trials(ta5); }
            std::cout << '\n';
        }
    }

    // --- Benchmark B: Part B Grouped weight reuse (M=1 ungrouped vs M=2,3,4 grouped) ---
    std::cout << "\n--- Part B: Grouped Weight-Row Reuse (M=2,3,4 shared physical experts vs M=1 ungrouped) ---\n";
    // Use 4 shared physical experts per group size M (so count = 4*M assignments, realistic multi-expert cold batch).
    constexpr int num_shared_experts = 4;

    struct BenchCfg {
        const char* label;
        g4::qwen4::CpuActMode mode;
        CpuMoeIsa isa;
        std::vector<GgmlType> dtypes;
    };
    std::vector<BenchCfg> cfgs;
    if (has_avx2) {
        cfgs.push_back({"f16_round/avx2", g4::qwen4::CpuActMode::f16_round, CpuMoeIsa::avx2,
                        {GgmlType::IQ4_XS, GgmlType::IQ3_XXS, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::IQ3_S, GgmlType::IQ4_NL}});
    }
    if (has_avx512) {
        cfgs.push_back({"f16_round/avx512", g4::qwen4::CpuActMode::f16_round, CpuMoeIsa::avx512,
                        {GgmlType::IQ4_XS, GgmlType::IQ3_XXS, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::IQ3_S, GgmlType::IQ4_NL}});
    }
    if (has_avx2) {
        cfgs.push_back({"q8_1/avx2", g4::qwen4::CpuActMode::q8_1, CpuMoeIsa::avx2,
                        {GgmlType::IQ4_XS, GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::Q4_K, GgmlType::Q5_K}});
    }
    if (has_vnni) {
        cfgs.push_back({"q8_1/avx512_vnni", g4::qwen4::CpuActMode::q8_1, CpuMoeIsa::avx512_vnni,
                        {GgmlType::IQ4_XS, GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::Q4_K, GgmlType::Q5_K}});
    }

    std::vector<g4::quant::BlockQ8_1> in_q8(4 * (hidden / 32));
    for (int i = 0; i < 4 * (hidden / 32); ++i) {
        const auto blk = g4::qwen4::cpu_activation(in_f32.data() + size_t(i) * 32u, true, CpuMoeIsa::scalar);
        in_q8[size_t(i)].d = g4::qwen4::kv_host_f32_to_fp16(blk.scale);
        in_q8[size_t(i)].s = g4::qwen4::kv_host_f32_to_fp16(blk.sum);
        std::memcpy(in_q8[size_t(i)].qs, blk.values, 32);
    }

    for (uint32_t nthr : {1u, mt_threads}) {
        std::cout << "\n[Part B — Threads = " << nthr << ", " << num_shared_experts
                  << " physical experts each shared by M batch rows] (us per evaluate_resolved)\n";
        g4::qwen4::CpuExpertBatch cb;
        std::vector<float> out_buf(4 * top * hidden);
        for (const auto& cfg : cfgs) {
            CpuMoePool pool(nthr, cfg.isa);
            std::cout << "\n  Mode: " << cfg.label << "\n";
            for (GgmlType dt : cfg.dtypes) {
                std::vector<std::vector<uint8_t>> g_w(num_shared_experts), u_w(num_shared_experts), d_w(num_shared_experts);
                for (int e = 0; e < num_shared_experts; ++e) {
                    g_w[size_t(e)] = make_random_quant_matrix(dt, ff, hidden, 7000u + uint32_t(e) * 19u + uint32_t(dt));
                    u_w[size_t(e)] = make_random_quant_matrix(dt, ff, hidden, 8000u + uint32_t(e) * 23u + uint32_t(dt));
                    d_w[size_t(e)] = make_random_quant_matrix(dt, hidden, ff, 9000u + uint32_t(e) * 29u + uint32_t(dt));
                }
                for (int M = 2; M <= 4; ++M) {
                    const int count = num_shared_experts * M;
                    for (int e = 0; e < num_shared_experts; ++e) {
                        for (int m = 0; m < M; ++m) {
                            const int k = m * num_shared_experts + e;
                            cb.gate_ptrs[size_t(k)] = g_w[size_t(e)].data();
                            cb.up_ptrs[size_t(k)]   = u_w[size_t(e)].data();
                            cb.down_ptrs[size_t(k)] = d_w[size_t(e)].data();
                            cb.slots[size_t(k)]     = m * top + e;
                        }
                    }

                    const int iters = (nthr == 1u) ? 15 : 40;
                    auto time_mode = [&](int reuse_mode) -> double {
                        g4::qwen4::set_cpu_group_reuse_override(reuse_mode);
                        cb.evaluate_resolved(pool, dt, dt, dt, count, M, in_f32.data(), in_q8.data(),
                                             out_buf.data(), cfg.mode, false, true);
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int it = 0; it < iters; ++it) {
                            cb.evaluate_resolved(pool, dt, dt, dt, count, M, in_f32.data(), in_q8.data(),
                                                 out_buf.data(), cfg.mode, false, true);
                        }
                        const auto t1 = std::chrono::steady_clock::now();
                        return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
                    };

                    std::array<double, 5> t_off{}, t_on{};
                    for (int tr = 0; tr < 5; ++tr) {
                        // Interleave order across trials to cancel thermal/frequency drift.
                        if ((tr & 1) == 0) {
                            t_off[size_t(tr)] = time_mode(0);
                            t_on[size_t(tr)]  = time_mode(1);
                        } else {
                            t_on[size_t(tr)]  = time_mode(1);
                            t_off[size_t(tr)] = time_mode(0);
                        }
                    }
                    const double m_off = median5(t_off);
                    const double m_on  = median5(t_on);
                    std::cout << "    " << std::left << std::setw(8) << g4::quant::ggml_type_name(dt)
                              << " M=" << M
                              << " ungrouped=" << std::right << std::setw(7) << std::fixed << std::setprecision(1) << m_off << " us"
                              << " grouped=" << std::setw(7) << m_on << " us"
                              << " speedup=" << std::setprecision(2) << (m_off / m_on) << "x"
                              << " | off=";
                    print_trials(t_off);
                    std::cout << " on=";
                    print_trials(t_on);
                    std::cout << '\n';
                }
            }
        }
    }
    g4::qwen4::set_cpu_group_reuse_override(-1);
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--bench") do_bench = true;
    }

    const auto isas = supported_host_isas();
    std::cout << "Host CPU MoE ISA: " << g4::cpu_moe_isa_name(g4::detect_cpu_moe_isa())
              << " (testing " << isas.size() << " ISA levels)\n";

    test_round_f16_bit_exact(isas);
    test_single_row_dots(isas);
    test_multi_row_bit_exact(isas);
    test_batched_evaluate_resolved(isas);

    if (do_bench) {
        run_benchmarks(isas);
    }

    std::cout << "[ALL PASS] qwen4_cpu_expert_test\n";
    return 0;
}
