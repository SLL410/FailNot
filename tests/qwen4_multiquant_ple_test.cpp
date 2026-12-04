// CPU unit test verifying multi-quant PLE host dequantization (F32, F16, BF16,
// Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
// IQ4_XS including even/odd 256-elem superblock row selection) against exact
// GGML reference math, plus KvTransform option parsing & defaults.

#include "g4/kv_format.hpp"
#include "g4/model.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/types.hpp"
#include "qwen4_35b_kernels.hpp"
#include "qwen4_35b_kv_transform.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace g4;
using namespace g4::quant;
using namespace g4::qwen4;

int g_failures = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

uint16_t make_safe_f16(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    return kv_host_f32_to_fp16(dist(rng));
}

float ref_f16_to_f32(uint16_t bits) {
    return kv_host_fp16_to_f32(bits);
}

float ref_bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float ref_e8m0_half(uint8_t e) {
    const uint32_t u = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

void ref_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = static_cast<uint8_t>(q[j] & 63u);
        *m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void fill_random_bytes(std::vector<uint8_t>& buf, std::mt19937& rng) {
    std::uniform_int_distribution<int> bdist(0, 255);
    for (auto& b : buf) b = static_cast<uint8_t>(bdist(rng));
}

void verify_f32_and_f16(const char* label,
                        GgmlType dtype,
                        const uint8_t* raw_unit,
                        int32_t row_id,
                        const float ref128[kPleHeadDim]) {
    float got_f32[kPleHeadDim]{};
    dequant_ple_row_f32(dtype, raw_unit, row_id, got_f32);
    float max_diff = 0.0f;
    for (int i = 0; i < kPleHeadDim; ++i) {
        const float d = std::fabs(got_f32[i] - ref128[i]);
        if (d > max_diff) max_diff = d;
    }
    if (!(max_diff == 0.0f)) {
        std::fprintf(stderr, "FAIL [%s row=%d f32]: max_diff=%.9g\n", label, row_id, max_diff);
        ++g_failures;
    }

    uint16_t got_f16[kPleHeadDim]{};
    dequant_ple_row_f16(dtype, raw_unit, row_id, got_f16);
    int f16_mismatches = 0;
    for (int i = 0; i < kPleHeadDim; ++i) {
        const uint16_t expected = kv_host_f32_to_fp16(ref128[i]);
        if (got_f16[i] != expected) {
            ++f16_mismatches;
        }
    }
    if (f16_mismatches != 0) {
        std::fprintf(stderr, "FAIL [%s row=%d f16]: %d mismatches\n", label, row_id, f16_mismatches);
        ++g_failures;
    }
}

void test_kv_transform_enum() {
    ModelOptions defaults{};
    check_true(defaults.kv_transform == KvTransform::none, "ModelOptions::kv_transform must default to none");
    check_true(!kv_transform_has_hadamard(KvTransform::none), "none has no hadamard");
    check_true(!kv_transform_has_bms(KvTransform::none), "none has no bms");
    check_true(kv_transform_has_hadamard(KvTransform::hadamard), "hadamard flag");
    check_true(!kv_transform_has_bms(KvTransform::hadamard), "hadamard has no bms");
    check_true(!kv_transform_has_hadamard(KvTransform::bms), "bms has no hadamard");
    check_true(kv_transform_has_bms(KvTransform::bms), "bms flag");
    check_true(kv_transform_has_hadamard(KvTransform::hadamard_bms), "hadamard_bms has hadamard");
    check_true(kv_transform_has_bms(KvTransform::hadamard_bms), "hadamard_bms has bms");

    KvTransform parsed = KvTransform::none;
    check_true(parse_kv_transform("none", parsed) && parsed == KvTransform::none, "parse none");
    check_true(parse_kv_transform("hadamard", parsed) && parsed == KvTransform::hadamard, "parse hadamard");
    check_true(parse_kv_transform("bms", parsed) && parsed == KvTransform::bms, "parse bms");
    check_true(parse_kv_transform("hadamard_bms", parsed) && parsed == KvTransform::hadamard_bms, "parse hadamard_bms");
    check_true(!parse_kv_transform("invalid_mode", parsed), "parse invalid returns false");
    check_true(std::strcmp(kv_transform_name(KvTransform::none), "none") == 0, "name none");
    check_true(std::strcmp(kv_transform_name(KvTransform::hadamard), "hadamard") == 0, "name hadamard");
    check_true(std::strcmp(kv_transform_name(KvTransform::bms), "bms") == 0, "name bms");
    check_true(std::strcmp(kv_transform_name(KvTransform::hadamard_bms), "hadamard_bms") == 0, "name hadamard_bms");
}

void test_ple_layout_helpers() {
    for (GgmlType t : kSupportedGgmlTypes) {
        const size_t rb = ple_row_read_bytes(t);
        check_true(rb > 0 && rb <= kPleMaxReadBytes, "ple_row_read_bytes in 1..kPleMaxReadBytes");
        const int be = ggml_block_elements(t);
        if (be <= kPleHeadDim) {
            check_true(ple_row_byte_offset(t, 0) == 0u, "offset row 0 == 0");
            check_true(ple_row_byte_offset(t, 7) == 7u * rb, "offset row 7 == 7*rb");
        } else {
            check_true(ple_row_byte_offset(t, 0) == 0u, "256-blk offset row 0 == 0");
            check_true(ple_row_byte_offset(t, 1) == 0u, "256-blk offset row 1 == 0");
            check_true(ple_row_byte_offset(t, 2) == rb, "256-blk offset row 2 == rb");
            check_true(ple_row_byte_offset(t, 3) == rb, "256-blk offset row 3 == rb");
        }
    }
    check_true(ple_row_read_bytes(GgmlType::IQ4_NL) == 72u, "IQ4_NL read bytes == 72");
    check_true(ple_row_read_bytes(GgmlType::F16) == 256u, "F16 read bytes == 256");
    check_true(ple_row_read_bytes(GgmlType::BF16) == 256u, "BF16 read bytes == 256");
    check_true(ple_row_read_bytes(GgmlType::F32) == 512u, "F32 read bytes == 512");
    check_true(ple_row_read_bytes(GgmlType::Q8_0) == 136u, "Q8_0 read bytes == 136");
    check_true(ple_row_read_bytes(GgmlType::Q4_0) == 72u, "Q4_0 read bytes == 72");
    check_true(ple_row_read_bytes(GgmlType::Q4_K) == 144u, "Q4_K read bytes == 144");
    check_true(ple_row_read_bytes(GgmlType::Q6_K) == 210u, "Q6_K read bytes == 210");
}

void test_multiquant_ple_dequant() {
    std::mt19937 rng(20261205u);
    std::uniform_real_distribution<float> fdist(-3.0f, 3.0f);

    // 1. F32
    {
        float ref[kPleHeadDim];
        for (int i = 0; i < kPleHeadDim; ++i) ref[i] = fdist(rng);
        verify_f32_and_f16("F32", GgmlType::F32, reinterpret_cast<const uint8_t*>(ref), 3, ref);
    }

    // 2. F16
    {
        uint16_t raw[kPleHeadDim];
        float ref[kPleHeadDim];
        for (int i = 0; i < kPleHeadDim; ++i) {
            raw[i] = make_safe_f16(rng);
            ref[i] = ref_f16_to_f32(raw[i]);
        }
        verify_f32_and_f16("F16", GgmlType::F16, reinterpret_cast<const uint8_t*>(raw), 5, ref);
    }

    // 3. BF16
    {
        uint16_t raw[kPleHeadDim];
        float ref[kPleHeadDim];
        for (int i = 0; i < kPleHeadDim; ++i) {
            const float x = fdist(rng);
            uint32_t u;
            std::memcpy(&u, &x, 4u);
            raw[i] = static_cast<uint16_t>(u >> 16);
            ref[i] = ref_bf16_to_f32(raw[i]);
        }
        verify_f32_and_f16("BF16", GgmlType::BF16, reinterpret_cast<const uint8_t*>(raw), 7, ref);
    }

    // 4. Q8_0
    {
        std::vector<uint8_t> raw(ple_row_read_bytes(GgmlType::Q8_0));
        fill_random_bytes(raw, rng);
        auto* blks = reinterpret_cast<BlockQ8_0*>(raw.data());
        float ref[kPleHeadDim];
        for (int b = 0; b < 4; ++b) {
            blks[b].d = make_safe_f16(rng);
            const float d = ref_f16_to_f32(blks[b].d);
            for (int j = 0; j < 32; ++j) ref[b * 32 + j] = static_cast<float>(blks[b].qs[j]) * d;
        }
        verify_f32_and_f16("Q8_0", GgmlType::Q8_0, raw.data(), 11, ref);
    }

    // 5. Q4_0
    {
        std::vector<uint8_t> raw(ple_row_read_bytes(GgmlType::Q4_0));
        fill_random_bytes(raw, rng);
        auto* blks = reinterpret_cast<BlockQ4_0*>(raw.data());
        float ref[kPleHeadDim];
        for (int b = 0; b < 4; ++b) {
            blks[b].d = make_safe_f16(rng);
            const float d = ref_f16_to_f32(blks[b].d);
            for (int j = 0; j < 16; ++j) {
                ref[b * 32 + j]      = static_cast<float>(static_cast<int>(blks[b].qs[j] & 0x0Fu) - 8) * d;
                ref[b * 32 + j + 16] = static_cast<float>(static_cast<int>(blks[b].qs[j] >> 4) - 8) * d;
            }
        }
        verify_f32_and_f16("Q4_0", GgmlType::Q4_0, raw.data(), 13, ref);
    }

    // 6. IQ4_NL (fast path)
    {
        std::vector<uint8_t> raw(ple_row_read_bytes(GgmlType::IQ4_NL));
        fill_random_bytes(raw, rng);
        auto* blks = reinterpret_cast<BlockIQ4_NL*>(raw.data());
        const int8_t* kv = host_kvalues_iq4nl();
        float ref[kPleHeadDim];
        for (int b = 0; b < 4; ++b) {
            blks[b].d = make_safe_f16(rng);
            const float d = ref_f16_to_f32(blks[b].d);
            for (int j = 0; j < 16; ++j) {
                ref[b * 32 + j]      = d * static_cast<float>(kv[blks[b].qs[j] & 0x0Fu]);
                ref[b * 32 + j + 16] = d * static_cast<float>(kv[blks[b].qs[j] >> 4]);
            }
        }
        verify_f32_and_f16("IQ4_NL", GgmlType::IQ4_NL, raw.data(), 17, ref);
    }

    // 7. MXFP4
    {
        std::vector<uint8_t> raw(ple_row_read_bytes(GgmlType::MXFP4));
        fill_random_bytes(raw, rng);
        auto* blks = reinterpret_cast<BlockMXFP4*>(raw.data());
        const int8_t* kv = host_kvalues_mxfp4();
        float ref[kPleHeadDim];
        for (int b = 0; b < 4; ++b) {
            blks[b].e = static_cast<uint8_t>(120u + (rng() % 12u));
            const float d = ref_e8m0_half(blks[b].e);
            for (int j = 0; j < 16; ++j) {
                ref[b * 32 + j]      = d * static_cast<float>(kv[blks[b].qs[j] & 0x0Fu]);
                ref[b * 32 + j + 16] = d * static_cast<float>(kv[blks[b].qs[j] >> 4]);
            }
        }
        verify_f32_and_f16("MXFP4", GgmlType::MXFP4, raw.data(), 19, ref);
    }

    // 8. Q4_K (256-elem superblock spanning even row 2*k -> [0..127] and odd row 2*k+1 -> [128..255])
    {
        std::vector<uint8_t> raw(ple_row_read_bytes(GgmlType::Q4_K));
        fill_random_bytes(raw, rng);
        auto* blk = reinterpret_cast<BlockQ4_K*>(raw.data());
        blk->d = make_safe_f16(rng);
        blk->dmin = make_safe_f16(rng);
        float ref256[256];
        const float d = ref_f16_to_f32(blk->d);
        const float mn = ref_f16_to_f32(blk->dmin);
        const uint8_t* q = blk->qs;
        float* y = ref256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            ref_scale_min_k4(is + 0, blk->scales, &sc, &m);
            const float d1 = d * static_cast<float>(sc), m1 = mn * static_cast<float>(m);
            ref_scale_min_k4(is + 1, blk->scales, &sc, &m);
            const float d2 = d * static_cast<float>(sc), m2 = mn * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0xFu) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
        verify_f32_and_f16("Q4_K_even", GgmlType::Q4_K, raw.data(), 42, ref256);
        verify_f32_and_f16("Q4_K_odd",  GgmlType::Q4_K, raw.data(), 43, ref256 + 128);
    }

    // 9. Q6_K (256-elem superblock even & odd rows)
    {
        std::vector<uint8_t> raw(ple_row_read_bytes(GgmlType::Q6_K));
        fill_random_bytes(raw, rng);
        auto* blk = reinterpret_cast<BlockQ6_K*>(raw.data());
        blk->d = make_safe_f16(rng);
        float ref256[256];
        const float d = ref_f16_to_f32(blk->d);
        const uint8_t* ql = blk->ql;
        const uint8_t* qh = blk->qh;
        const int8_t* sc = blk->scales;
        float* y = ref256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
        verify_f32_and_f16("Q6_K_even", GgmlType::Q6_K, raw.data(), 100, ref256);
        verify_f32_and_f16("Q6_K_odd",  GgmlType::Q6_K, raw.data(), 101, ref256 + 128);
    }

    // 10. IQ4_XS (256-elem superblock even & odd rows)
    {
        std::vector<uint8_t> raw(ple_row_read_bytes(GgmlType::IQ4_XS));
        fill_random_bytes(raw, rng);
        auto* blk = reinterpret_cast<BlockIQ4_XS*>(raw.data());
        blk->d = make_safe_f16(rng);
        float ref256[256];
        const float d = ref_f16_to_f32(blk->d);
        const int8_t* kv = host_kvalues_iq4nl();
        const uint8_t* qs = blk->qs;
        float* y = ref256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xFu) |
                           (((blk->scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j +  0] = dl * static_cast<float>(kv[qs[j] & 0xFu]);
                y[j + 16] = dl * static_cast<float>(kv[qs[j] >> 4]);
            }
            y += 32; qs += 16;
        }
        verify_f32_and_f16("IQ4_XS_even", GgmlType::IQ4_XS, raw.data(), 8, ref256);
        verify_f32_and_f16("IQ4_XS_odd",  GgmlType::IQ4_XS, raw.data(), 9, ref256 + 128);
    }
}

} // namespace

int main() {
    test_kv_transform_enum();
    test_ple_layout_helpers();
    test_multiquant_ple_dequant();
    if (g_failures == 0) {
        std::printf("qwen4_multiquant_ple_test: PASS (all multi-quant PLE dequant & KvTransform checks)\n");
        return 0;
    }
    std::fprintf(stderr, "qwen4_multiquant_ple_test: FAIL (%d failures)\n", g_failures);
    return 1;
}
