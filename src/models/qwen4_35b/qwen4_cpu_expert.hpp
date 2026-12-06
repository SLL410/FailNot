#pragma once

#include "g4/cpu_moe_q4.hpp"
#include "g4/quant/lut_tables.hpp"
#include "qwen4_35b_kernels.hpp"
#include "qwen4_35b_kv_transform.hpp"
#include "qwen4_offload.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define G4_QWEN4_HAS_X86_SIMD 1
#else
#define G4_QWEN4_HAS_X86_SIMD 0
#endif

namespace g4::qwen4 {

enum class CpuActMode : uint8_t {
    fp32      = 0,
    q8_1      = 1,
    f16_round = 2,
};

// Exact IEEE-754 round-to-nearest-even float32 -> binary16 bits (matching F16C
// _MM_FROUND_TO_NEAREST_INT and HIP __float2half_rn, including subnormal tie-to-even).
inline uint16_t cpu_f32_to_f16_rne_scalar(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased < -25) return sign;
    if (unbiased == -25) {
        // Value is 2^-25 * (1 + mant / 2^23): exact halfway (mant == 0) rounds to even (0),
        // strictly above halfway (mant > 0) rounds up to smallest subnormal 0x0001.
        return mant > 0u ? static_cast<uint16_t>(sign | 0x0001u) : sign;
    }
    if (unbiased < -14) {
        const uint32_t sig = mant | 0x00800000u;
        const int shift = -unbiased - 1; // 14..23
        uint32_t hmant = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hmant & 1u))) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }
    uint32_t hexp = static_cast<uint32_t>(unbiased + 15);
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0u;
            ++hexp;
            if (hexp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
}

inline void cpu_round_f16_scalar(const float* src, float* dst, int n) noexcept {
    for (int i = 0; i < n; ++i) {
        dst[i] = kv_host_fp16_to_f32(cpu_f32_to_f16_rne_scalar(src[i]));
    }
}

// The input scale in the native gate/up prequant buffer is binary16. PREQ=0
// down uses the original FP32 block scale; rounding it to half changes logits.
struct alignas(32) CpuActivationBlock {
    float scale = 0.f;
    float sum = 0.f;
    int32_t pad[6]{};
    int8_t values[32]{};
};

inline CpuActivationBlock cpu_activation_scalar(const float* x, bool half_scale) noexcept {
    CpuActivationBlock b{};
    float peak = 0.f;
    for (int i = 0; i < 32; ++i) peak = std::max(peak, std::fabs(x[i]));
    const float inv = peak ? 127.f / peak : 0.f;
    b.scale = peak * (1.f / 127.f);
    int sum = 0;
    for (int i = 0; i < 32; ++i) {
        b.values[i] = static_cast<int8_t>(std::nearbyint(x[i] * inv));
        sum += b.values[i];
    }
    b.sum = b.scale * float(sum);
    if (half_scale) {
        b.scale = kv_host_fp16_to_f32(kv_host_f32_to_fp16(b.scale));
        b.sum = kv_host_fp16_to_f32(kv_host_f32_to_fp16(b.sum));
    }
    return b;
}

#if G4_QWEN4_HAS_X86_SIMD

__attribute__((target("avx2,fma,f16c")))
inline void cpu_round_f16_avx2(const float* src, float* dst, int n) noexcept {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; ++i) {
        const __m128 v = _mm_set_ss(src[i]);
        const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(h));
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
inline void cpu_round_f16_avx512(const float* src, float* dst, int n) noexcept {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(h));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; ++i) {
        const __m128 v = _mm_set_ss(src[i]);
        const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(h));
    }
}

__attribute__((target("avx2,fma,f16c")))
inline float q4_fp16_f16c(const uint8_t* p) noexcept {
    uint16_t bits;
    std::memcpy(&bits, p, sizeof(bits));
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(bits))));
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
inline float q4_fp16_avx512(const uint8_t* p) noexcept {
    uint16_t bits;
    std::memcpy(&bits, p, sizeof(bits));
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(bits))));
}

__attribute__((target("avx2,fma,f16c")))
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
inline float hsum512_ps(__m512 v) noexcept {
    const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(v), hi);
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

__attribute__((target("avx2,fma,f16c")))
inline int hsum128_epi32(__m128i v) noexcept {
    v = _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 1));
    return _mm_cvtsi128_si32(v);
}

__attribute__((target("avx2,fma,f16c")))
inline int hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    return hsum128_epi32(_mm_add_epi32(lo, hi));
}

__attribute__((target("avx2,fma,f16c")))
inline CpuActivationBlock cpu_activation_avx2(const float* x, bool half_scale) noexcept {
    CpuActivationBlock b{};
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 x0 = _mm256_loadu_ps(x + 0);
    const __m256 x1 = _mm256_loadu_ps(x + 8);
    const __m256 x2 = _mm256_loadu_ps(x + 16);
    const __m256 x3 = _mm256_loadu_ps(x + 24);
    const __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1));
    const __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3));
    const __m256 m = _mm256_max_ps(m01, m23);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float peak = _mm_cvtss_f32(m128);
    const float inv = peak ? 127.f / peak : 0.f;
    b.scale = peak * (1.f / 127.f);
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, vinv));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, vinv));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, vinv));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, vinv));
    const int sum = hsum256_epi32(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
    const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
    _mm_store_si128(reinterpret_cast<__m128i*>(b.values + 0), _mm_packs_epi16(p0, p1));
    _mm_store_si128(reinterpret_cast<__m128i*>(b.values + 16), _mm_packs_epi16(p2, p3));
    b.sum = b.scale * float(sum);
    if (half_scale) {
        b.scale = kv_host_fp16_to_f32(kv_host_f32_to_fp16(b.scale));
        b.sum = kv_host_fp16_to_f32(kv_host_f32_to_fp16(b.sum));
    }
    return b;
}

// Expands a 32-bit sign mask into 32 byte masks (0xFF if bit is 1, 0x00 if 0) using AVX2 only.
__attribute__((target("avx2,fma,f16c")))
inline __m256i expand_mask32_avx2(uint32_t mask) noexcept {
    const __m256i v = _mm256_set1_epi32(int(mask));
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i b = _mm256_shuffle_epi8(v, shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(b, bits), bits);
}

// Direct quantized-weight x FP32-activation FMA dot product (AVX2 + FMA + F16C).
// Decodes each weight block directly in vector registers (zero stack float buffer)
// and reuses decoded weights across M independent activation vectors (M in 1..4).
// Deterministic per-lane accumulation guarantees 0.0 bit-exact M==1 vs M==2..4 parity.
template <quant::GgmlType Type, int M>
__attribute__((target("avx2,fma,f16c")))
inline void cpu_fp32_dot_avx2_m(const uint8_t* row, int cols,
                                const float* const xs[M], float out[M]) noexcept {
    using namespace quant;
    static_assert(M >= 1 && M <= 4);
    __m256 acc0[M];
    __m256 acc1[M];
    for (int m = 0; m < M; ++m) {
        acc0[m] = _mm256_setzero_ps();
        acc1[m] = _mm256_setzero_ps();
    }

    if constexpr (Type == GgmlType::Q8_0) {
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* w = row + size_t(b) * 34u;
            const __m256 vd = _mm256_set1_ps(q4_fp16_f16c(w));
            const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 2));
            const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 18));
            const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vd);
            const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vd);
            const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vd);
            const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vd);
            const int base = b * 32;
            for (int m = 0; m < M; ++m) {
                const float* xp = xs[m] + base;
                acc0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc0[m]);
                acc1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1[m]);
                acc0[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc0[m]);
                acc1[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc1[m]);
            }
        }
    } else if constexpr (Type == GgmlType::IQ4_NL) {
        const __m128i iq4_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(host_kvalues_iq4nl()));
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* w = row + size_t(b) * 18u;
            const __m256 vd = _mm256_set1_ps(q4_fp16_f16c(w));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 2));
            const __m128i lo16 = _mm_shuffle_epi8(iq4_lut, _mm_and_si128(raw, mask0f));
            const __m128i hi16 = _mm_shuffle_epi8(iq4_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
            const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vd);
            const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vd);
            const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vd);
            const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vd);
            const int base = b * 32;
            for (int m = 0; m < M; ++m) {
                const float* xp = xs[m] + base;
                acc0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc0[m]);
                acc1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1[m]);
                acc0[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc0[m]);
                acc1[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc1[m]);
            }
        }
    } else if constexpr (Type == GgmlType::IQ4_XS) {
        const __m128i iq4_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(host_kvalues_iq4nl()));
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (int sb = 0; sb < cols / 256; ++sb) {
            const uint8_t* w = row + size_t(sb) * 136u;
            const float d = q4_fp16_f16c(w);
            uint16_t hi_bits;
            std::memcpy(&hi_bits, w + 2, 2);
            for (unsigned sub = 0; sub < 8; ++sub) {
                const int ls = int(((w[4 + sub / 2] >> (4 * (sub % 2))) & 15) |
                                   (((hi_bits >> (2 * sub)) & 3) << 4));
                const __m256 vdl = _mm256_set1_ps(d * float(ls - 32));
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8 + sub * 16));
                const __m128i lo16 = _mm_shuffle_epi8(iq4_lut, _mm_and_si128(raw, mask0f));
                const __m128i hi16 = _mm_shuffle_epi8(iq4_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vdl);
                const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vdl);
                const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vdl);
                const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vdl);
                const int base = sb * 256 + int(sub) * 32;
                for (int m = 0; m < M; ++m) {
                    const float* xp = xs[m] + base;
                    acc0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc0[m]);
                    acc1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1[m]);
                    acc0[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc0[m]);
                    acc1[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc1[m]);
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i add16 = _mm_set1_epi8(16);
        for (int sb = 0; sb < cols / 256; ++sb) {
            const uint8_t* w = row + size_t(sb) * size_t(ggml_block_bytes(Type));
            const float d = q4_fp16_f16c(w);
            const float dmin = q4_fp16_f16c(w + 2);
            const uint8_t* sc = w + 4;
            auto scale_min = [&](unsigned n) {
                return n < 4 ? std::pair{int(sc[n] & 63), int(sc[n + 4] & 63)}
                             : std::pair{int((sc[n + 4] & 15) | ((sc[n - 4] >> 6) << 4)),
                                         int((sc[n + 4] >> 4) | ((sc[n] >> 6) << 4))};
            };
            const uint8_t* qs_base = w + (Type == GgmlType::Q4_K ? 16 : 48);
            for (unsigned group = 0; group < 4; ++group) {
                auto [s0, m0] = scale_min(2 * group);
                auto [s1, m1] = scale_min(2 * group + 1);
                const __m256 vd0 = _mm256_set1_ps(d * float(s0));
                const __m256 vm0 = _mm256_set1_ps(dmin * float(m0));
                const __m256 vd1 = _mm256_set1_ps(d * float(s1));
                const __m256 vm1 = _mm256_set1_ps(dmin * float(m1));
                const int gbase = sb * 256 + int(group) * 64;
                for (unsigned half = 0; half < 2; ++half) {
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_base + group * 32 + 16 * half));
                    __m128i q0 = _mm_and_si128(raw, mask0f);
                    __m128i q1 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                    if constexpr (Type == GgmlType::Q5_K) {
                        const __m128i qh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16 + 16 * half));
                        const __m128i b0 = _mm_set1_epi8(char(1u << (2 * group)));
                        const __m128i b1 = _mm_set1_epi8(char(1u << (2 * group + 1)));
                        q0 = _mm_add_epi8(q0, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh, b0), b0), add16));
                        q1 = _mm_add_epi8(q1, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh, b1), b1), add16));
                    }
                    const __m256 w0a = _mm256_fmsub_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0)), vm0);
                    const __m256 w0b = _mm256_fmsub_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q0, 8))), vm0);
                    const __m256 w1a = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1)), vm1);
                    const __m256 w1b = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q1, 8))), vm1);
                    const int off = gbase + int(half) * 16;
                    for (int m = 0; m < M; ++m) {
                        const float* xp = xs[m] + off;
                        acc0[m] = _mm256_fmadd_ps(w0a, _mm256_loadu_ps(xp + 0), acc0[m]);
                        acc1[m] = _mm256_fmadd_ps(w0b, _mm256_loadu_ps(xp + 8), acc1[m]);
                        acc0[m] = _mm256_fmadd_ps(w1a, _mm256_loadu_ps(xp + 32), acc0[m]);
                        acc1[m] = _mm256_fmadd_ps(w1b, _mm256_loadu_ps(xp + 40), acc1[m]);
                    }
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q6_K) {
        const __m256i m0f = _mm256_set1_epi32(0x0F);
        const __m256i m03 = _mm256_set1_epi32(0x03);
        const __m256i v32 = _mm256_set1_epi32(32);
        for (int sb = 0; sb < cols / 256; ++sb) {
            const uint8_t* w = row + size_t(sb) * 210u;
            const float d = q4_fp16_f16c(w + 208);
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = w + half * 64;
                const uint8_t* qh = w + 128 + half * 32;
                const int8_t* sc = reinterpret_cast<const int8_t*>(w + 192) + half * 8;
                const int hbase = sb * 256 + half * 128;
                for (int is = 0; is < 2; ++is) {
                    const __m256 vs0 = _mm256_set1_ps(d * float(sc[is + 0]));
                    const __m256 vs2 = _mm256_set1_ps(d * float(sc[is + 2]));
                    const __m256 vs4 = _mm256_set1_ps(d * float(sc[is + 4]));
                    const __m256 vs6 = _mm256_set1_ps(d * float(sc[is + 6]));
                    for (int sub = 0; sub < 2; ++sub) {
                        const int off = is * 16 + sub * 8;
                        const __m256i ql0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + off)));
                        const __m256i ql1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + 32 + off)));
                        const __m256i qh0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + off)));
                        const __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi32(_mm256_and_si256(qh0, m03), 4)), v32);
                        const __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 2), m03), 4)), v32);
                        const __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql0, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 4), m03), 4)), v32);
                        const __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql1, 4), _mm256_slli_epi32(_mm256_srli_epi32(qh0, 6), 4)), v32);
                        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(q1), vs0);
                        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(q2), vs2);
                        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(q3), vs4);
                        const __m256 w4 = _mm256_mul_ps(_mm256_cvtepi32_ps(q4), vs6);
                        const int base = hbase + off;
                        for (int m = 0; m < M; ++m) {
                            const float* xp = xs[m] + base;
                            acc0[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 0), acc0[m]);
                            acc1[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 32), acc1[m]);
                            acc0[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 64), acc0[m]);
                            acc1[m] = _mm256_fmadd_ps(w4, _mm256_loadu_ps(xp + 96), acc1[m]);
                        }
                    }
                }
            }
        }
    } else if constexpr (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S) {
        const auto* grids = Type == GgmlType::IQ3_S ? host_iq3s_grid() : host_iq3xxs_grid();
        const auto* signs = host_ksigns_iq2xs();
        const __m256i sh0 = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        const __m256i sh1 = _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16);
        const __m256i sh2 = _mm256_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8);
        const __m256i sh3 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        const __m256i sign_bit = _mm256_set1_epi32(int(0x80000000u));
        for (int sb = 0; sb < cols / 256; ++sb) {
            const uint8_t* w = row + size_t(sb) * size_t(ggml_block_bytes(Type));
            const float d = q4_fp16_f16c(w);
            for (unsigned sub = 0; sub < 8; ++sub) {
                float db = d;
                uint32_t s_mask = 0;
                uint32_t g0, g1, g2, g3, g4, g5, g6, g7;
                if constexpr (Type == GgmlType::IQ3_XXS) {
                    uint32_t aux = 0;
                    std::memcpy(&aux, w + 66 + 4 * sub, 4);
                    db = d * (0.5f + float(aux >> 28)) * 0.5f;
                    const uint8_t* idx = w + 2 + 8 * sub;
                    g0 = grids[idx[0]]; g1 = grids[idx[1]]; g2 = grids[idx[2]]; g3 = grids[idx[3]];
                    g4 = grids[idx[4]]; g5 = grids[idx[5]]; g6 = grids[idx[6]]; g7 = grids[idx[7]];
                    s_mask = uint32_t(signs[(aux >> 0) & 127]) |
                             (uint32_t(signs[(aux >> 7) & 127]) << 8) |
                             (uint32_t(signs[(aux >> 14) & 127]) << 16) |
                             (uint32_t(signs[(aux >> 21) & 127]) << 24);
                } else {
                    db = d * float(1 + 2 * ((w[106 + sub / 2] >> (4 * (sub % 2))) & 15));
                    const uint8_t* idx = w + 2 + 8 * sub;
                    const uint8_t qh = w[66 + sub];
                    g0 = grids[idx[0] | (((qh >> 0) & 1u) << 8)];
                    g1 = grids[idx[1] | (((qh >> 1) & 1u) << 8)];
                    g2 = grids[idx[2] | (((qh >> 2) & 1u) << 8)];
                    g3 = grids[idx[3] | (((qh >> 3) & 1u) << 8)];
                    g4 = grids[idx[4] | (((qh >> 4) & 1u) << 8)];
                    g5 = grids[idx[5] | (((qh >> 5) & 1u) << 8)];
                    g6 = grids[idx[6] | (((qh >> 6) & 1u) << 8)];
                    g7 = grids[idx[7] | (((qh >> 7) & 1u) << 8)];
                    std::memcpy(&s_mask, w + 74 + 4 * sub, 4);
                }
                const __m256 vdb = _mm256_set1_ps(db);
                const __m256i vm = _mm256_set1_epi32(int(s_mask));
                const __m256 s0 = _mm256_xor_ps(vdb, _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vm, sh0), sign_bit)));
                const __m256 s1 = _mm256_xor_ps(vdb, _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vm, sh1), sign_bit)));
                const __m256 s2 = _mm256_xor_ps(vdb, _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vm, sh2), sign_bit)));
                const __m256 s3 = _mm256_xor_ps(vdb, _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vm, sh3), sign_bit)));
                const __m128i m01 = _mm_set_epi32(int(g3), int(g2), int(g1), int(g0));
                const __m128i m23 = _mm_set_epi32(int(g7), int(g6), int(g5), int(g4));
                const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m01)), s0);
                const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(m01, 8))), s1);
                const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m23)), s2);
                const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(m23, 8))), s3);
                const int base = sb * 256 + int(sub) * 32;
                for (int m = 0; m < M; ++m) {
                    const float* xp = xs[m] + base;
                    acc0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc0[m]);
                    acc1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1[m]);
                    acc0[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc0[m]);
                    acc1[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc1[m]);
                }
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        out[m] = hsum256_ps(_mm256_add_ps(acc0[m], acc1[m]));
    }
}

// Direct quantized-weight x FP32-activation FMA dot product (AVX-512F + BW + VL + FMA + F16C).
// Uses pure AVX-512F/BW/VL (no DQ dependency) and zero stack float buffer.
// Deterministic per-lane accumulation guarantees 0.0 bit-exact M==1 vs M==2..4 parity.
template <quant::GgmlType Type, int M>
__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
inline void cpu_fp32_dot_avx512_m(const uint8_t* row, int cols,
                                  const float* const xs[M], float out[M]) noexcept {
    using namespace quant;
    static_assert(M >= 1 && M <= 4);
    __m512 acc0[M];
    __m512 acc1[M];
    for (int m = 0; m < M; ++m) {
        acc0[m] = _mm512_setzero_ps();
        acc1[m] = _mm512_setzero_ps();
    }

    if constexpr (Type == GgmlType::Q8_0) {
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* w = row + size_t(b) * 34u;
            const __m512 vd = _mm512_set1_ps(q4_fp16_avx512(w));
            const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 2)))), vd);
            const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 18)))), vd);
            const int base = b * 32;
            for (int m = 0; m < M; ++m) {
                const float* xp = xs[m] + base;
                acc0[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp + 0), acc0[m]);
                acc1[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc1[m]);
            }
        }
    } else if constexpr (Type == GgmlType::IQ4_NL) {
        const __m512 iq4_lut_f32 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(host_kvalues_iq4nl()))));
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* w = row + size_t(b) * 18u;
            const __m512 vd = _mm512_set1_ps(q4_fp16_avx512(w));
            const __m512i raw32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 2)));
            const __m512 w0 = _mm512_mul_ps(_mm512_permutexvar_ps(raw32, iq4_lut_f32), vd);
            const __m512 w1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(raw32, 4), iq4_lut_f32), vd);
            const int base = b * 32;
            for (int m = 0; m < M; ++m) {
                const float* xp = xs[m] + base;
                acc0[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp + 0), acc0[m]);
                acc1[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc1[m]);
            }
        }
    } else if constexpr (Type == GgmlType::IQ4_XS) {
        const __m512 iq4_lut_f32 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(host_kvalues_iq4nl()))));
        for (int sb = 0; sb < cols / 256; ++sb) {
            const uint8_t* w = row + size_t(sb) * 136u;
            const float d = q4_fp16_avx512(w);
            uint16_t hi_bits;
            std::memcpy(&hi_bits, w + 2, 2);
            for (unsigned sub = 0; sub < 8; ++sub) {
                const int ls = int(((w[4 + sub / 2] >> (4 * (sub % 2))) & 15) |
                                   (((hi_bits >> (2 * sub)) & 3) << 4));
                const __m512 vdl = _mm512_set1_ps(d * float(ls - 32));
                const __m512i raw32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8 + sub * 16)));
                const __m512 w0 = _mm512_mul_ps(_mm512_permutexvar_ps(raw32, iq4_lut_f32), vdl);
                const __m512 w1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(raw32, 4), iq4_lut_f32), vdl);
                const int base = sb * 256 + int(sub) * 32;
                for (int m = 0; m < M; ++m) {
                    const float* xp = xs[m] + base;
                    acc0[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp + 0), acc0[m]);
                    acc1[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc1[m]);
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        const __m512 u4_lut = _mm512_setr_ps(
            0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
            8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f);
        const __m512 v16 = _mm512_set1_ps(16.f);
        for (int sb = 0; sb < cols / 256; ++sb) {
            const uint8_t* w = row + size_t(sb) * size_t(ggml_block_bytes(Type));
            const float d = q4_fp16_avx512(w);
            const float dmin = q4_fp16_avx512(w + 2);
            const uint8_t* sc = w + 4;
            auto scale_min = [&](unsigned n) {
                return n < 4 ? std::pair{int(sc[n] & 63), int(sc[n + 4] & 63)}
                             : std::pair{int((sc[n + 4] & 15) | ((sc[n - 4] >> 6) << 4)),
                                         int((sc[n + 4] >> 4) | ((sc[n] >> 6) << 4))};
            };
            const uint8_t* qs_base = w + (Type == GgmlType::Q4_K ? 16 : 48);
            for (unsigned group = 0; group < 4; ++group) {
                auto [s0, m0] = scale_min(2 * group);
                auto [s1, m1] = scale_min(2 * group + 1);
                const __m512 vd0 = _mm512_set1_ps(d * float(s0));
                const __m512 vm0 = _mm512_set1_ps(dmin * float(m0));
                const __m512 vd1 = _mm512_set1_ps(d * float(s1));
                const __m512 vm1 = _mm512_set1_ps(dmin * float(m1));
                const int gbase = sb * 256 + int(group) * 64;
                for (unsigned half = 0; half < 2; ++half) {
                    const __m512i raw32 = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_base + group * 32 + 16 * half)));
                    __m512 q0 = _mm512_permutexvar_ps(raw32, u4_lut);
                    __m512 q1 = _mm512_permutexvar_ps(_mm512_srli_epi32(raw32, 4), u4_lut);
                    if constexpr (Type == GgmlType::Q5_K) {
                        const __m128i qh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16 + 16 * half));
                        const __mmask16 mk0 = _mm_test_epi8_mask(qh, _mm_set1_epi8(char(1u << (2 * group))));
                        const __mmask16 mk1 = _mm_test_epi8_mask(qh, _mm_set1_epi8(char(1u << (2 * group + 1))));
                        q0 = _mm512_mask_add_ps(q0, mk0, q0, v16);
                        q1 = _mm512_mask_add_ps(q1, mk1, q1, v16);
                    }
                    const __m512 w0 = _mm512_fmsub_ps(vd0, q0, vm0);
                    const __m512 w1 = _mm512_fmsub_ps(vd1, q1, vm1);
                    const int off = gbase + int(half) * 16;
                    for (int m = 0; m < M; ++m) {
                        const float* xp = xs[m] + off;
                        acc0[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp + 0), acc0[m]);
                        acc1[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 32), acc1[m]);
                    }
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q6_K) {
        const __m512i m0f = _mm512_set1_epi32(0x0F);
        const __m512i m03 = _mm512_set1_epi32(0x03);
        const __m512i v32 = _mm512_set1_epi32(32);
        for (int sb = 0; sb < cols / 256; ++sb) {
            const uint8_t* w = row + size_t(sb) * 210u;
            const float d = q4_fp16_avx512(w + 208);
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = w + half * 64;
                const uint8_t* qh = w + 128 + half * 32;
                const int8_t* sc = reinterpret_cast<const int8_t*>(w + 192) + half * 8;
                const int hbase = sb * 256 + half * 128;
                for (int is = 0; is < 2; ++is) {
                    const int off = is * 16;
                    const __m512i ql0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off)));
                    const __m512i ql1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 32 + off)));
                    const __m512i qh0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off)));
                    const __m512i q1 = _mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(ql0, m0f), _mm512_slli_epi32(_mm512_and_si512(qh0, m03), 4)), v32);
                    const __m512i q2 = _mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(ql1, m0f), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qh0, 2), m03), 4)), v32);
                    const __m512i q3 = _mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(ql0, 4), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qh0, 4), m03), 4)), v32);
                    const __m512i q4 = _mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(ql1, 4), _mm512_slli_epi32(_mm512_srli_epi32(qh0, 6), 4)), v32);
                    const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(q1), _mm512_set1_ps(d * float(sc[is + 0])));
                    const __m512 w2 = _mm512_mul_ps(_mm512_cvtepi32_ps(q2), _mm512_set1_ps(d * float(sc[is + 2])));
                    const __m512 w3 = _mm512_mul_ps(_mm512_cvtepi32_ps(q3), _mm512_set1_ps(d * float(sc[is + 4])));
                    const __m512 w4 = _mm512_mul_ps(_mm512_cvtepi32_ps(q4), _mm512_set1_ps(d * float(sc[is + 6])));
                    const int base = hbase + off;
                    for (int m = 0; m < M; ++m) {
                        const float* xp = xs[m] + base;
                        acc0[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 0), acc0[m]);
                        acc1[m] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp + 32), acc1[m]);
                        acc0[m] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 64), acc0[m]);
                        acc1[m] = _mm512_fmadd_ps(w4, _mm512_loadu_ps(xp + 96), acc1[m]);
                    }
                }
            }
        }
    } else if constexpr (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S) {
        const auto* grids = Type == GgmlType::IQ3_S ? host_iq3s_grid() : host_iq3xxs_grid();
        const auto* signs = host_ksigns_iq2xs();
        const __m512i sign_bit = _mm512_set1_epi32(int(0x80000000u));
        for (int sb = 0; sb < cols / 256; ++sb) {
            const uint8_t* w = row + size_t(sb) * size_t(ggml_block_bytes(Type));
            const float d = q4_fp16_avx512(w);
            for (unsigned sub = 0; sub < 8; ++sub) {
                float db = d;
                uint32_t s_mask = 0;
                uint32_t g0, g1, g2, g3, g4, g5, g6, g7;
                if constexpr (Type == GgmlType::IQ3_XXS) {
                    uint32_t aux = 0;
                    std::memcpy(&aux, w + 66 + 4 * sub, 4);
                    db = d * (0.5f + float(aux >> 28)) * 0.5f;
                    const uint8_t* idx = w + 2 + 8 * sub;
                    g0 = grids[idx[0]]; g1 = grids[idx[1]]; g2 = grids[idx[2]]; g3 = grids[idx[3]];
                    g4 = grids[idx[4]]; g5 = grids[idx[5]]; g6 = grids[idx[6]]; g7 = grids[idx[7]];
                    s_mask = uint32_t(signs[(aux >> 0) & 127]) |
                             (uint32_t(signs[(aux >> 7) & 127]) << 8) |
                             (uint32_t(signs[(aux >> 14) & 127]) << 16) |
                             (uint32_t(signs[(aux >> 21) & 127]) << 24);
                } else {
                    db = d * float(1 + 2 * ((w[106 + sub / 2] >> (4 * (sub % 2))) & 15));
                    const uint8_t* idx = w + 2 + 8 * sub;
                    const uint8_t qh = w[66 + sub];
                    g0 = grids[idx[0] | (((qh >> 0) & 1u) << 8)];
                    g1 = grids[idx[1] | (((qh >> 1) & 1u) << 8)];
                    g2 = grids[idx[2] | (((qh >> 2) & 1u) << 8)];
                    g3 = grids[idx[3] | (((qh >> 3) & 1u) << 8)];
                    g4 = grids[idx[4] | (((qh >> 4) & 1u) << 8)];
                    g5 = grids[idx[5] | (((qh >> 5) & 1u) << 8)];
                    g6 = grids[idx[6] | (((qh >> 6) & 1u) << 8)];
                    g7 = grids[idx[7] | (((qh >> 7) & 1u) << 8)];
                    std::memcpy(&s_mask, w + 74 + 4 * sub, 4);
                }
                const __m512i vdb_i = _mm512_castps_si512(_mm512_set1_ps(db));
                const __m512 s0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(vdb_i, static_cast<__mmask16>(s_mask & 0xFFFFu), vdb_i, sign_bit));
                const __m512 s1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(vdb_i, static_cast<__mmask16>(s_mask >> 16), vdb_i, sign_bit));
                const __m128i m01 = _mm_set_epi32(int(g3), int(g2), int(g1), int(g0));
                const __m128i m23 = _mm_set_epi32(int(g7), int(g6), int(g5), int(g4));
                const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(m01)), s0);
                const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(m23)), s1);
                const int base = sb * 256 + int(sub) * 32;
                for (int m = 0; m < M; ++m) {
                    const float* xp = xs[m] + base;
                    acc0[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp + 0), acc0[m]);
                    acc1[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc1[m]);
                }
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        out[m] = hsum512_ps(_mm512_add_ps(acc0[m], acc1[m]));
    }
}

// Exact integer dot product matching cpu_quant_dot_scalar bit-for-bit across all 5 core Qwen4 dtypes,
// generalized to M independent activation vectors (M in 1..4) sharing the same quantized weight row.
template <quant::GgmlType Type, int M>
__attribute__((target("avx2,fma,f16c")))
inline void cpu_quant_dot_avx2_m(const uint8_t* row, int cols,
                                 const CpuActivationBlock* const xs[M], unsigned lanes,
                                 float out[M]) noexcept {
    using namespace quant;
    static_assert(M >= 1 && M <= 4);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[M][32]{};

    for (int sb = 0; sb < cols / 256; ++sb) {
        const uint8_t* w = row + sb * ggml_block_bytes(Type);
        const float d = q4_fp16_f16c(w);
        if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            const float dmin = q4_fp16_f16c(w + 2);
            const uint8_t* sc = w + 4;
            auto scale_min = [&](unsigned n) {
                return n < 4 ? std::pair{int(sc[n] & 63), int(sc[n + 4] & 63)}
                             : std::pair{int((sc[n + 4] & 15) | ((sc[n - 4] >> 6) << 4)),
                                         int((sc[n + 4] >> 4) | ((sc[n] >> 6) << 4))};
            };
            const uint8_t* qs_base = w + (Type == GgmlType::Q4_K ? 16 : 48);
            for (unsigned sub = 0; sub < 8; ++sub) {
                const unsigned i = sb * 8 + sub;
                const unsigned group = sub / 2, half = sub % 2;
                auto [s0, m0] = scale_min(2 * group);
                auto [s1, m1] = scale_min(2 * group + 1);
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_base + group * 32 + 16 * half));
                __m128i q0 = _mm_and_si128(raw, mask0f);
                __m128i q1 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                if constexpr (Type == GgmlType::Q5_K) {
                    const __m128i qh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16 + 16 * half));
                    const __m128i b0 = _mm_set1_epi8(char(1u << (2 * group)));
                    const __m128i b1 = _mm_set1_epi8(char(1u << (2 * group + 1)));
                    const __m128i add16 = _mm_set1_epi8(16);
                    q0 = _mm_add_epi8(q0, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh, b0), b0), add16));
                    q1 = _mm_add_epi8(q1, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh, b1), b1), add16));
                }
                const __m256i q01 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
                for (int m = 0; m < M; ++m) {
                    const auto& a0 = xs[m][sb * 8 + 2 * group];
                    const auto& a1 = xs[m][sb * 8 + 2 * group + 1];
                    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0.values + 16 * half));
                    const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1.values + 16 * half));
                    const __m256i x01 = _mm256_inserti128_si256(_mm256_castsi128_si256(x0), x1, 1);
                    // Max term: 31 * 127 * 2 = 7874 << 32767 (zero int16 saturation).
                    const __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(q01, x01), ones16);
                    const int lo = hsum128_epi32(_mm256_castsi256_si128(prod));
                    const int hi = hsum128_epi32(_mm256_extracti128_si256(prod, 1));
                    const float fd = std::fma(a1.scale, float(hi * s1), a0.scale * float(lo * s0));
                    const float fm = half ? 0.f : std::fma(a1.sum, float(m1), a0.sum * float(m0));
                    acc[m][i % lanes] += std::fma(d, fd, -dmin * fm);
                }
            }
        } else if constexpr (Type == GgmlType::IQ4_XS) {
            const __m128i iq4_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(host_kvalues_iq4nl()));
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            uint16_t hi_bits;
            std::memcpy(&hi_bits, w + 2, 2);
            for (unsigned sub = 0; sub < 8; ++sub) {
                const unsigned i = sb * 8 + sub;
                const int mult = int(((w[4 + sub / 2] >> (4 * (sub % 2))) & 15) |
                                     (((hi_bits >> (2 * sub)) & 3) << 4)) - 32;
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8 + sub * 16));
                const __m128i w_lo = _mm_shuffle_epi8(iq4_lut, _mm_and_si128(raw, mask0f));
                const __m128i w_hi = _mm_shuffle_epi8(iq4_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                const __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
                // iq4 values in [-127, 113], b.values in [-127, 127]: max 127*127*2 = 32258 <= 32767.
                const __m256i aw = _mm256_abs_epi8(w32);
                for (int m = 0; m < M; ++m) {
                    const auto& b = xs[m][i];
                    const __m256i x32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.values));
                    const __m256i sx = _mm256_sign_epi8(x32, w32);
                    const int dot = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16));
                    acc[m][i % lanes] = std::fma(d * b.scale, float(mult * dot), acc[m][i % lanes]);
                }
            }
        } else {
            const auto* grids = Type == GgmlType::IQ3_S ? host_iq3s_grid() : host_iq3xxs_grid();
            const auto* signs = host_ksigns_iq2xs();
            const __m256i zero = _mm256_setzero_si256();
            for (unsigned sub = 0; sub < 8; ++sub) {
                const unsigned i = sb * 8 + sub;
                float scale = d;
                int mult = 1;
                uint32_t s_mask = 0;
                alignas(32) uint32_t g_vals[8];
                if constexpr (Type == GgmlType::IQ3_XXS) {
                    uint32_t aux = 0;
                    std::memcpy(&aux, w + 66 + 4 * sub, 4);
                    scale *= (0.5f + float(aux >> 28)) * 0.5f;
                    const uint8_t* idx = w + 2 + 8 * sub;
                    for (unsigned g = 0; g < 8; ++g) g_vals[g] = grids[idx[g]];
                    s_mask = uint32_t(signs[(aux >> 0) & 127]) |
                             (uint32_t(signs[(aux >> 7) & 127]) << 8) |
                             (uint32_t(signs[(aux >> 14) & 127]) << 16) |
                             (uint32_t(signs[(aux >> 21) & 127]) << 24);
                } else {
                    mult = 1 + 2 * ((w[106 + sub / 2] >> (4 * (sub % 2))) & 15);
                    const uint8_t* idx = w + 2 + 8 * sub;
                    const uint8_t qh = w[66 + sub];
                    for (unsigned g = 0; g < 8; ++g) g_vals[g] = grids[idx[g] | (((qh >> g) & 1u) << 8)];
                    std::memcpy(&s_mask, w + 74 + 4 * sub, 4);
                }
                const __m256i mag = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_vals));
                const __m256i sm = expand_mask32_avx2(s_mask);
                for (int m = 0; m < M; ++m) {
                    const auto& b = xs[m][i];
                    const __m256i x32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.values));
                    const __m256i sx = _mm256_blendv_epi8(x32, _mm256_sub_epi8(zero, x32), sm);
                    const int dot = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(mag, sx), ones16));
                    acc[m][i % lanes] = std::fma(scale * b.scale, float(mult * dot), acc[m][i % lanes]);
                }
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (unsigned n = lanes / 2; n; n /= 2) {
            for (unsigned j = 0; j < n; ++j) acc[m][j] += acc[m][j + n];
        }
        out[m] = acc[m][0];
    }
}

template <quant::GgmlType Type>
__attribute__((target("avx2,fma,f16c")))
inline float cpu_quant_dot_avx2(const uint8_t* row, int cols, const CpuActivationBlock* x, unsigned lanes) noexcept {
    const CpuActivationBlock* const xs[1] = {x};
    float out[1]{};
    cpu_quant_dot_avx2_m<Type, 1>(row, cols, xs, lanes, out);
    return out[0];
}

template <quant::GgmlType Type, int M>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline void cpu_quant_dot_avx512_vnni_m(const uint8_t* row, int cols,
                                        const CpuActivationBlock* const xs[M], unsigned lanes,
                                        float out[M]) noexcept {
    using namespace quant;
    static_assert(M >= 1 && M <= 4);
    const __m256i zero = _mm256_setzero_si256();
    float acc[M][32]{};

    for (int sb = 0; sb < cols / 256; ++sb) {
        const uint8_t* w = row + sb * ggml_block_bytes(Type);
        uint16_t dbits;
        std::memcpy(&dbits, w, 2);
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(dbits))));
        if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            uint16_t mbits;
            std::memcpy(&mbits, w + 2, 2);
            const float dmin = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(mbits))));
            const uint8_t* sc = w + 4;
            auto scale_min = [&](unsigned n) {
                return n < 4 ? std::pair{int(sc[n] & 63), int(sc[n + 4] & 63)}
                             : std::pair{int((sc[n + 4] & 15) | ((sc[n - 4] >> 6) << 4)),
                                         int((sc[n + 4] >> 4) | ((sc[n] >> 6) << 4))};
            };
            const uint8_t* qs_base = w + (Type == GgmlType::Q4_K ? 16 : 48);
            for (unsigned sub = 0; sub < 8; ++sub) {
                const unsigned i = sb * 8 + sub;
                const unsigned group = sub / 2, half = sub % 2;
                auto [s0, m0] = scale_min(2 * group);
                auto [s1, m1] = scale_min(2 * group + 1);
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_base + group * 32 + 16 * half));
                __m128i q0 = _mm_and_si128(raw, mask0f);
                __m128i q1 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                if constexpr (Type == GgmlType::Q5_K) {
                    const __m128i qh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16 + 16 * half));
                    const __mmask16 mk0 = _mm_test_epi8_mask(qh, _mm_set1_epi8(char(1u << (2 * group))));
                    const __mmask16 mk1 = _mm_test_epi8_mask(qh, _mm_set1_epi8(char(1u << (2 * group + 1))));
                    const __m128i add16 = _mm_set1_epi8(16);
                    q0 = _mm_mask_add_epi8(q0, mk0, q0, add16);
                    q1 = _mm_mask_add_epi8(q1, mk1, q1, add16);
                }
                const __m256i q01 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
                for (int m = 0; m < M; ++m) {
                    const auto& a0 = xs[m][sb * 8 + 2 * group];
                    const auto& a1 = xs[m][sb * 8 + 2 * group + 1];
                    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0.values + 16 * half));
                    const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1.values + 16 * half));
                    const __m256i x01 = _mm256_inserti128_si256(_mm256_castsi128_si256(x0), x1, 1);
                    const __m256i prod = _mm256_dpbusd_epi32(zero, q01, x01);
                    __m128i plo = _mm256_castsi256_si128(prod);
                    __m128i phi = _mm256_extracti128_si256(prod, 1);
                    plo = _mm_add_epi32(plo, _mm_unpackhi_epi64(plo, plo));
                    plo = _mm_add_epi32(plo, _mm_shuffle_epi32(plo, 1));
                    phi = _mm_add_epi32(phi, _mm_unpackhi_epi64(phi, phi));
                    phi = _mm_add_epi32(phi, _mm_shuffle_epi32(phi, 1));
                    const int lo = _mm_cvtsi128_si32(plo);
                    const int hi = _mm_cvtsi128_si32(phi);
                    const float fd = std::fma(a1.scale, float(hi * s1), a0.scale * float(lo * s0));
                    const float fm = half ? 0.f : std::fma(a1.sum, float(m1), a0.sum * float(m0));
                    acc[m][i % lanes] += std::fma(d, fd, -dmin * fm);
                }
            }
        } else if constexpr (Type == GgmlType::IQ4_XS) {
            const __m128i iq4_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(host_kvalues_iq4nl()));
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            uint16_t hi_bits;
            std::memcpy(&hi_bits, w + 2, 2);
            for (unsigned sub = 0; sub < 8; ++sub) {
                const unsigned i = sb * 8 + sub;
                const int mult = int(((w[4 + sub / 2] >> (4 * (sub % 2))) & 15) |
                                     (((hi_bits >> (2 * sub)) & 3) << 4)) - 32;
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8 + sub * 16));
                const __m128i w_lo = _mm_shuffle_epi8(iq4_lut, _mm_and_si128(raw, mask0f));
                const __m128i w_hi = _mm_shuffle_epi8(iq4_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                const __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
                const __m256i aw = _mm256_abs_epi8(w32);
                for (int m = 0; m < M; ++m) {
                    const auto& b = xs[m][i];
                    const __m256i x32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.values));
                    const __m256i sx = _mm256_sign_epi8(x32, w32);
                    const __m256i p = _mm256_dpbusd_epi32(zero, aw, sx);
                    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                    s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
                    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 1));
                    acc[m][i % lanes] = std::fma(d * b.scale, float(mult * _mm_cvtsi128_si32(s)), acc[m][i % lanes]);
                }
            }
        } else {
            const auto* grids = Type == GgmlType::IQ3_S ? host_iq3s_grid() : host_iq3xxs_grid();
            const auto* signs = host_ksigns_iq2xs();
            for (unsigned sub = 0; sub < 8; ++sub) {
                const unsigned i = sb * 8 + sub;
                float scale = d;
                int mult = 1;
                uint32_t s_mask = 0;
                alignas(32) uint32_t g_vals[8];
                if constexpr (Type == GgmlType::IQ3_XXS) {
                    uint32_t aux = 0;
                    std::memcpy(&aux, w + 66 + 4 * sub, 4);
                    scale *= (0.5f + float(aux >> 28)) * 0.5f;
                    const uint8_t* idx = w + 2 + 8 * sub;
                    for (unsigned g = 0; g < 8; ++g) g_vals[g] = grids[idx[g]];
                    s_mask = uint32_t(signs[(aux >> 0) & 127]) |
                             (uint32_t(signs[(aux >> 7) & 127]) << 8) |
                             (uint32_t(signs[(aux >> 14) & 127]) << 16) |
                             (uint32_t(signs[(aux >> 21) & 127]) << 24);
                } else {
                    mult = 1 + 2 * ((w[106 + sub / 2] >> (4 * (sub % 2))) & 15);
                    const uint8_t* idx = w + 2 + 8 * sub;
                    const uint8_t qh = w[66 + sub];
                    for (unsigned g = 0; g < 8; ++g) g_vals[g] = grids[idx[g] | (((qh >> g) & 1u) << 8)];
                    std::memcpy(&s_mask, w + 74 + 4 * sub, 4);
                }
                const __m256i mag = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_vals));
                const __mmask32 smk = static_cast<__mmask32>(s_mask);
                for (int m = 0; m < M; ++m) {
                    const auto& b = xs[m][i];
                    const __m256i x32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.values));
                    const __m256i sx = _mm256_mask_sub_epi8(x32, smk, zero, x32);
                    const __m256i p = _mm256_dpbusd_epi32(zero, mag, sx);
                    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                    s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
                    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 1));
                    acc[m][i % lanes] = std::fma(scale * b.scale, float(mult * _mm_cvtsi128_si32(s)), acc[m][i % lanes]);
                }
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (unsigned n = lanes / 2; n; n /= 2) {
            for (unsigned j = 0; j < n; ++j) acc[m][j] += acc[m][j + n];
        }
        out[m] = acc[m][0];
    }
}

template <quant::GgmlType Type>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline float cpu_quant_dot_avx512_vnni(const uint8_t* row, int cols, const CpuActivationBlock* x,
                                       unsigned lanes) noexcept {
    const CpuActivationBlock* const xs[1] = {x};
    float out[1]{};
    cpu_quant_dot_avx512_vnni_m<Type, 1>(row, cols, xs, lanes, out);
    return out[0];
}

#endif // G4_QWEN4_HAS_X86_SIMD

template <quant::GgmlType Type>
inline float cpu_quant_dot_scalar(const uint8_t* row, int cols, const CpuActivationBlock* x, unsigned lanes) noexcept {
    using namespace quant;
    const auto* grids = Type == GgmlType::IQ3_S ? host_iq3s_grid() : host_iq3xxs_grid();
    const auto* signs = host_ksigns_iq2xs();
    const auto* iq4 = host_kvalues_iq4nl();
    float acc[32]{};
    for (int sb = 0; sb < cols / 256; ++sb) {
        const uint8_t* w = row + sb * ggml_block_bytes(Type);
        uint16_t bits;
        std::memcpy(&bits, w, sizeof(bits));
        const float d = kv_host_fp16_to_f32(bits);
        for (unsigned sub = 0; sub < 8; ++sub) {
            const unsigned i = sb * 8 + sub;
            const auto& b = x[i];
            int dot = 0;
            float scale = d;
            int mult = 1;
            if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
                const unsigned group = sub / 2, half = sub % 2;
                const uint8_t* sc = w + 4;
                auto scale_min = [&](unsigned n) {
                    return n < 4 ? std::pair{int(sc[n] & 63), int(sc[n + 4] & 63)}
                                 : std::pair{int((sc[n + 4] & 15) | ((sc[n - 4] >> 6) << 4)),
                                             int((sc[n + 4] >> 4) | ((sc[n] >> 6) << 4))};
                };
                auto [s0, m0] = scale_min(2 * group);
                auto [s1, m1] = scale_min(2 * group + 1);
                const auto& a0 = x[sb * 8 + 2 * group];
                const auto& a1 = x[sb * 8 + 2 * group + 1];
                int lo = 0, hi = 0;
                for (unsigned j = 16 * half; j < 16 * (half + 1); ++j) {
                    const unsigned q = w[(Type == GgmlType::Q4_K ? 16 : 48) + group * 32 + j];
                    unsigned q0 = q & 15, q1 = q >> 4;
                    if constexpr (Type == GgmlType::Q5_K) {
                        q0 += 16 * ((w[16 + j] >> (2 * group)) & 1);
                        q1 += 16 * ((w[16 + j] >> (2 * group + 1)) & 1);
                    }
                    lo += int(q0) * a0.values[j];
                    hi += int(q1) * a1.values[j];
                }
                uint16_t min_bits;
                std::memcpy(&min_bits, w + 2, sizeof(min_bits));
                const float fd = std::fma(a1.scale, float(hi * s1), a0.scale * float(lo * s0));
                const float fm = half ? 0.f : std::fma(a1.sum, float(m1), a0.sum * float(m0));
                acc[i % lanes] += std::fma(d, fd, -kv_host_fp16_to_f32(min_bits) * fm);
                continue;
            } else if constexpr (Type == GgmlType::IQ4_XS) {
                uint16_t hi;
                std::memcpy(&hi, w + 2, 2);
                mult = int(((w[4 + sub / 2] >> (4 * (sub % 2))) & 15) | (((hi >> (2 * sub)) & 3) << 4)) - 32;
                for (unsigned j = 0; j < 16; ++j) {
                    const auto q = w[8 + sub * 16 + j];
                    dot += iq4[q & 15] * b.values[j] + iq4[q >> 4] * b.values[j + 16];
                }
            } else {
                uint32_t aux = 0;
                if constexpr (Type == GgmlType::IQ3_XXS) {
                    std::memcpy(&aux, w + 66 + 4 * sub, 4);
                    scale *= (0.5f + float(aux >> 28)) * 0.5f;
                } else {
                    mult = 1 + 2 * ((w[106 + sub / 2] >> (4 * (sub % 2))) & 15);
                }
                for (unsigned g = 0; g < 8; ++g) {
                    unsigned index = w[2 + 8 * sub + g];
                    unsigned mask;
                    if constexpr (Type == GgmlType::IQ3_XXS) {
                        mask = signs[(aux >> (7 * (g / 2))) & 127];
                    } else {
                        index |= ((w[66 + sub] >> g) & 1) << 8;
                        mask = w[74 + 4 * sub + g / 2];
                    }
                    const auto grid = grids[index];
                    mask >>= 4 * (g % 2);
                    for (unsigned j = 0; j < 4; ++j) {
                        const int value = int((grid >> (8 * j)) & 255);
                        dot += (mask & (1u << j) ? -value : value) * b.values[4 * g + j];
                    }
                }
            }
            acc[i % lanes] = std::fma(scale * b.scale, float(mult * dot), acc[i % lanes]);
        }
    }
    for (unsigned n = lanes / 2; n; n /= 2) {
        for (unsigned j = 0; j < n; ++j) acc[j] += acc[j + n];
    }
    return acc[0];
}

template <quant::GgmlType Type>
inline float cpu_quant_dot(const uint8_t* row, int cols, const CpuActivationBlock* x,
                           unsigned lanes, CpuMoeIsa isa) noexcept {
#if G4_QWEN4_HAS_X86_SIMD
    if (isa == CpuMoeIsa::avx512_vnni) return cpu_quant_dot_avx512_vnni<Type>(row, cols, x, lanes);
    if (isa == CpuMoeIsa::avx512 || isa == CpuMoeIsa::avx2) return cpu_quant_dot_avx2<Type>(row, cols, x, lanes);
#else
    (void)isa;
#endif
    return cpu_quant_dot_scalar<Type>(row, cols, x, lanes);
}

inline void cpu_round_f16(const float* src, float* dst, int n, CpuMoeIsa isa = CpuMoeIsa::scalar) noexcept {
#if G4_QWEN4_HAS_X86_SIMD
    if (isa == CpuMoeIsa::avx512_vnni || isa == CpuMoeIsa::avx512) {
        cpu_round_f16_avx512(src, dst, n);
        return;
    }
    if (isa == CpuMoeIsa::avx2) {
        cpu_round_f16_avx2(src, dst, n);
        return;
    }
#else
    (void)isa;
#endif
    cpu_round_f16_scalar(src, dst, n);
}

inline CpuActivationBlock cpu_activation(const float* x, bool half_scale, CpuMoeIsa isa = CpuMoeIsa::scalar) noexcept {
#if G4_QWEN4_HAS_X86_SIMD
    if (isa != CpuMoeIsa::scalar) return cpu_activation_avx2(x, half_scale);
#else
    (void)isa;
#endif
    return cpu_activation_scalar(x, half_scale);
}

constexpr bool cpu_fp32_simd_dtype_supported(quant::GgmlType dtype, int cols) noexcept {
    using enum quant::GgmlType;
    if (cols <= 0) return false;
    switch (dtype) {
        case Q8_0:
        case IQ4_NL:
            return (cols % 32) == 0;
        case Q4_K:
        case Q5_K:
        case Q6_K:
        case IQ4_XS:
        case IQ3_XXS:
        case IQ3_S:
            return (cols % 256) == 0;
        default:
            return false;
    }
}

constexpr bool cpu_q8_simd_dtype_supported(quant::GgmlType dtype, int cols) noexcept {
    using enum quant::GgmlType;
    if (cols <= 0 || (cols % 256) != 0) return false;
    switch (dtype) {
        case Q4_K:
        case Q5_K:
        case IQ3_XXS:
        case IQ3_S:
        case IQ4_XS:
            return true;
        default:
            return false;
    }
}

// Runtime override for testing & benchmarking (-1 = env/default, 0 = force off, 1 = force on).
inline std::atomic<int>& cpu_group_reuse_override_slot() noexcept {
    static std::atomic<int> override_mode{-1};
    return override_mode;
}

inline void set_cpu_group_reuse_override(int mode) noexcept {
    cpu_group_reuse_override_slot().store(mode, std::memory_order_relaxed);
}

inline int resolve_cpu_group_reuse_mode() noexcept {
    const int ov = cpu_group_reuse_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0 ? 1 : 0;
    static const int env_mode = []() noexcept -> int {
        const char* v = std::getenv("G4_QWEN4_CPU_GROUP_REUSE");
        if (!v || !*v) return -1;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0) return 0;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0) return 1;
        return -1;
    }();
    return env_mode;
}

// Default measured-win gate for grouped physical-expert weight-row reuse (M in 2..4).
// Updated to enable only (mode, isa, M) pairs with a verified 5-trial speedup.
inline bool cpu_group_reuse_default_enabled(bool use_q8, CpuMoeIsa isa, int group_size) noexcept {
    (void)use_q8;
    if (isa == CpuMoeIsa::scalar) return false;
    return group_size >= 2 && group_size <= 4;
}

inline bool cpu_group_reuse_enabled(bool use_q8, CpuMoeIsa isa, int group_size) noexcept {
    if (group_size < 2 || group_size > 4 || isa == CpuMoeIsa::scalar) return false;
    const int mode = resolve_cpu_group_reuse_mode();
    if (mode == 0) return false;
    if (mode == 1) return true;
    return cpu_group_reuse_default_enabled(use_q8, isa, group_size);
}

inline float cpu_expert_row_dot(quant::GgmlType dtype, const uint8_t* row_ptr, int cols,
                                const float* input, const CpuActivationBlock* q,
                                unsigned lanes, CpuMoeIsa isa) noexcept {
    using enum quant::GgmlType;
    if (q) {
        switch (dtype) {
            case Q4_K:    return cpu_quant_dot<Q4_K>(row_ptr, cols, q, lanes, isa);
            case Q5_K:    return cpu_quant_dot<Q5_K>(row_ptr, cols, q, lanes, isa);
            case IQ3_XXS: return cpu_quant_dot<IQ3_XXS>(row_ptr, cols, q, lanes, isa);
            case IQ3_S:   return cpu_quant_dot<IQ3_S>(row_ptr, cols, q, lanes, isa);
            case IQ4_XS:  return cpu_quant_dot<IQ4_XS>(row_ptr, cols, q, lanes, isa);
            default: break;
        }
    } else {
#if G4_QWEN4_HAS_X86_SIMD
        if (isa != CpuMoeIsa::scalar && cpu_fp32_simd_dtype_supported(dtype, cols)) {
            const float* const xs[1] = {input};
            float out[1]{};
            const bool use_avx512 = (isa == CpuMoeIsa::avx512_vnni || isa == CpuMoeIsa::avx512);
            switch (dtype) {
                case IQ4_XS:
                    if (use_avx512) cpu_fp32_dot_avx512_m<IQ4_XS, 1>(row_ptr, cols, xs, out);
                    else            cpu_fp32_dot_avx2_m<IQ4_XS, 1>(row_ptr, cols, xs, out);
                    return out[0];
                case IQ4_NL:
                    if (use_avx512) cpu_fp32_dot_avx512_m<IQ4_NL, 1>(row_ptr, cols, xs, out);
                    else            cpu_fp32_dot_avx2_m<IQ4_NL, 1>(row_ptr, cols, xs, out);
                    return out[0];
                case Q4_K:
                    if (use_avx512) cpu_fp32_dot_avx512_m<Q4_K, 1>(row_ptr, cols, xs, out);
                    else            cpu_fp32_dot_avx2_m<Q4_K, 1>(row_ptr, cols, xs, out);
                    return out[0];
                case Q5_K:
                    if (use_avx512) cpu_fp32_dot_avx512_m<Q5_K, 1>(row_ptr, cols, xs, out);
                    else            cpu_fp32_dot_avx2_m<Q5_K, 1>(row_ptr, cols, xs, out);
                    return out[0];
                case Q6_K:
                    if (use_avx512) cpu_fp32_dot_avx512_m<Q6_K, 1>(row_ptr, cols, xs, out);
                    else            cpu_fp32_dot_avx2_m<Q6_K, 1>(row_ptr, cols, xs, out);
                    return out[0];
                case Q8_0:
                    if (use_avx512) cpu_fp32_dot_avx512_m<Q8_0, 1>(row_ptr, cols, xs, out);
                    else            cpu_fp32_dot_avx2_m<Q8_0, 1>(row_ptr, cols, xs, out);
                    return out[0];
                case IQ3_XXS:
                    if (use_avx512) cpu_fp32_dot_avx512_m<IQ3_XXS, 1>(row_ptr, cols, xs, out);
                    else            cpu_fp32_dot_avx2_m<IQ3_XXS, 1>(row_ptr, cols, xs, out);
                    return out[0];
                case IQ3_S:
                    if (use_avx512) cpu_fp32_dot_avx512_m<IQ3_S, 1>(row_ptr, cols, xs, out);
                    else            cpu_fp32_dot_avx2_m<IQ3_S, 1>(row_ptr, cols, xs, out);
                    return out[0];
                default: break;
            }
        }
#endif
    }
    float weights[2048];
    dequant_ggml_row_f32(dtype, row_ptr, weights, cols);
    float sum = 0.f;
    const bool block_quant = q && quant::ggml_block_elements(dtype) > 1;
    for (int j = 0; j < cols; ++j) {
        const float a = block_quant ? q[j / 32].values[j % 32] * q[j / 32].scale : input[j];
        sum = std::fma(weights[j], a, sum);
    }
    return sum;
}

// Multi-activation row dot (M in 2..4) reusing a single decoded weight row across M activations.
// Guaranteed 0.0 bit-exact with M independent calls to cpu_expert_row_dot().
template <int M>
inline void cpu_expert_row_dot_m(quant::GgmlType dtype, const uint8_t* row_ptr, int cols,
                                 const float* const inputs[M], const CpuActivationBlock* const qs[M],
                                 bool use_q8, unsigned lanes, CpuMoeIsa isa, float out[M]) noexcept {
    static_assert(M >= 2 && M <= 4);
    using enum quant::GgmlType;
#if G4_QWEN4_HAS_X86_SIMD
    if (use_q8) {
        if (isa != CpuMoeIsa::scalar && cpu_q8_simd_dtype_supported(dtype, cols)) {
            const bool use_vnni = (isa == CpuMoeIsa::avx512_vnni);
            switch (dtype) {
                case Q4_K:
                    if (use_vnni) cpu_quant_dot_avx512_vnni_m<Q4_K, M>(row_ptr, cols, qs, lanes, out);
                    else          cpu_quant_dot_avx2_m<Q4_K, M>(row_ptr, cols, qs, lanes, out);
                    return;
                case Q5_K:
                    if (use_vnni) cpu_quant_dot_avx512_vnni_m<Q5_K, M>(row_ptr, cols, qs, lanes, out);
                    else          cpu_quant_dot_avx2_m<Q5_K, M>(row_ptr, cols, qs, lanes, out);
                    return;
                case IQ3_XXS:
                    if (use_vnni) cpu_quant_dot_avx512_vnni_m<IQ3_XXS, M>(row_ptr, cols, qs, lanes, out);
                    else          cpu_quant_dot_avx2_m<IQ3_XXS, M>(row_ptr, cols, qs, lanes, out);
                    return;
                case IQ3_S:
                    if (use_vnni) cpu_quant_dot_avx512_vnni_m<IQ3_S, M>(row_ptr, cols, qs, lanes, out);
                    else          cpu_quant_dot_avx2_m<IQ3_S, M>(row_ptr, cols, qs, lanes, out);
                    return;
                case IQ4_XS:
                    if (use_vnni) cpu_quant_dot_avx512_vnni_m<IQ4_XS, M>(row_ptr, cols, qs, lanes, out);
                    else          cpu_quant_dot_avx2_m<IQ4_XS, M>(row_ptr, cols, qs, lanes, out);
                    return;
                default: break;
            }
        }
    } else {
        if (isa != CpuMoeIsa::scalar && cpu_fp32_simd_dtype_supported(dtype, cols)) {
            const bool use_avx512 = (isa == CpuMoeIsa::avx512_vnni || isa == CpuMoeIsa::avx512);
            switch (dtype) {
                case IQ4_XS:
                    if (use_avx512) cpu_fp32_dot_avx512_m<IQ4_XS, M>(row_ptr, cols, inputs, out);
                    else            cpu_fp32_dot_avx2_m<IQ4_XS, M>(row_ptr, cols, inputs, out);
                    return;
                case IQ4_NL:
                    if (use_avx512) cpu_fp32_dot_avx512_m<IQ4_NL, M>(row_ptr, cols, inputs, out);
                    else            cpu_fp32_dot_avx2_m<IQ4_NL, M>(row_ptr, cols, inputs, out);
                    return;
                case Q4_K:
                    if (use_avx512) cpu_fp32_dot_avx512_m<Q4_K, M>(row_ptr, cols, inputs, out);
                    else            cpu_fp32_dot_avx2_m<Q4_K, M>(row_ptr, cols, inputs, out);
                    return;
                case Q5_K:
                    if (use_avx512) cpu_fp32_dot_avx512_m<Q5_K, M>(row_ptr, cols, inputs, out);
                    else            cpu_fp32_dot_avx2_m<Q5_K, M>(row_ptr, cols, inputs, out);
                    return;
                case Q6_K:
                    if (use_avx512) cpu_fp32_dot_avx512_m<Q6_K, M>(row_ptr, cols, inputs, out);
                    else            cpu_fp32_dot_avx2_m<Q6_K, M>(row_ptr, cols, inputs, out);
                    return;
                case Q8_0:
                    if (use_avx512) cpu_fp32_dot_avx512_m<Q8_0, M>(row_ptr, cols, inputs, out);
                    else            cpu_fp32_dot_avx2_m<Q8_0, M>(row_ptr, cols, inputs, out);
                    return;
                case IQ3_XXS:
                    if (use_avx512) cpu_fp32_dot_avx512_m<IQ3_XXS, M>(row_ptr, cols, inputs, out);
                    else            cpu_fp32_dot_avx2_m<IQ3_XXS, M>(row_ptr, cols, inputs, out);
                    return;
                case IQ3_S:
                    if (use_avx512) cpu_fp32_dot_avx512_m<IQ3_S, M>(row_ptr, cols, inputs, out);
                    else            cpu_fp32_dot_avx2_m<IQ3_S, M>(row_ptr, cols, inputs, out);
                    return;
                default: break;
            }
        }
    }
#endif
    for (int m = 0; m < M; ++m) {
        out[m] = cpu_expert_row_dot(dtype, row_ptr, cols, inputs[m], use_q8 ? qs[m] : nullptr, lanes, isa);
    }
}

// Reusable scratch + pinned DMA staging buffers for both eager fallback and coherent mailbox CPU execution.
struct CpuExpertBatch {
    static constexpr int hidden = 2048, ff = 512, top = 8, max_batch = 4;

    struct PinnedTransfer {
        int32_t ids[max_batch * top]{};
        float input[max_batch * hidden]{};
        float output[max_batch * top * hidden]{};
        quant::BlockQ8_1 packed[max_batch * hidden / 32]{};
    };

    PinnedHostBuf transfer_buf;
    PinnedTransfer* xfer = nullptr;

    std::array<CpuActivationBlock, max_batch * hidden / 32> input_blocks{};
    std::array<CpuActivationBlock, max_batch * top * ff / 32> mid_blocks{};
    std::array<float, max_batch * hidden> input_f16_f32{};
    std::array<int, max_batch * top> slots{};
    std::array<const uint8_t*, max_batch * top> gate_ptrs{};
    std::array<const uint8_t*, max_batch * top> up_ptrs{};
    std::array<const uint8_t*, max_batch * top> down_ptrs{};
    std::array<float, max_batch * top * ff> mid{};

    CpuExpertBatch() : transfer_buf(sizeof(PinnedTransfer)) {
        xfer = new (transfer_buf.p) PinnedTransfer();
    }

    // The GPU applies the routing weights and reduction in the original slot order.
    // The mailbox transports only evaluated rows. Eager DMA uses a single dense transfer.
    // When `f16_round` is true, activations are IEEE-754 RNE rounded f32->f16->f32 before
    // gate/up and again after SiLU*up before down, matching GPU v_dot2_f32_f16 semantics.
    void evaluate_resolved(CpuMoePool& pool,
                           quant::GgmlType gate_dt, quant::GgmlType up_dt, quant::GgmlType down_dt,
                           int count, int batch,
                           const float* in_f32, const quant::BlockQ8_1* in_q8,
                           float* out_f32, bool q8, bool prequant_down, bool packed_output,
                           bool f16_round = false) noexcept {
        if (!packed_output) std::fill_n(out_f32, size_t(batch) * top * hidden, 0.f);
        if (count <= 0) return;

        const CpuMoeIsa isa = pool.isa();
        const bool use_q8 = q8 && !f16_round;
        const size_t gate_rb = quant::ggml_row_bytes(gate_dt, hidden);
        const size_t up_rb = quant::ggml_row_bytes(up_dt, hidden);
        const size_t down_rb = quant::ggml_row_bytes(down_dt, ff);

        if (f16_round) {
            cpu_round_f16(in_f32, input_f16_f32.data(), batch * hidden, isa);
        } else if (use_q8) {
            for (int i = 0; i < batch * (hidden / 32); ++i) {
                if (gate_dt != up_dt || !in_q8) {
                    input_blocks[size_t(i)] = cpu_activation(in_f32 + size_t(i) * 32u, false, isa);
                    continue;
                }
                auto& dst = input_blocks[size_t(i)];
                dst.scale = kv_host_fp16_to_f32(in_q8[i].d);
                dst.sum = kv_host_fp16_to_f32(in_q8[i].s);
                std::memcpy(dst.values, in_q8[i].qs, 32);
            }
        }

        const float* in_active = f16_round ? input_f16_f32.data() : in_f32;

        struct ExpertGroup {
            int size = 0;
            std::array<int, max_batch> k{};
        };

        const auto dtype_supports_group = [&](quant::GgmlType dt, int cols) noexcept -> bool {
            return use_q8 ? cpu_q8_simd_dtype_supported(dt, cols)
                          : cpu_fp32_simd_dtype_supported(dt, cols);
        };

        // Stage 1: Group resolved cold assignments by physical (gate_ptr, up_ptr) pair.
        std::array<ExpertGroup, max_batch * top> gu_groups{};
        int num_gu_groups = 0;
        const bool can_group_gu =
            count > 1 && isa != CpuMoeIsa::scalar &&
            (dtype_supports_group(gate_dt, hidden) || dtype_supports_group(up_dt, hidden));
        if (can_group_gu) {
            for (int k = 0; k < count; ++k) {
                int found = -1;
                for (int gi = 0; gi < num_gu_groups; ++gi) {
                    const int k0 = gu_groups[size_t(gi)].k[0];
                    if (gu_groups[size_t(gi)].size < max_batch &&
                        gate_ptrs[size_t(k0)] == gate_ptrs[size_t(k)] &&
                        up_ptrs[size_t(k0)] == up_ptrs[size_t(k)]) {
                        found = gi;
                        break;
                    }
                }
                if (found >= 0) {
                    auto& grp = gu_groups[size_t(found)];
                    grp.k[size_t(grp.size++)] = k;
                } else {
                    auto& grp = gu_groups[size_t(num_gu_groups++)];
                    grp.size = 1;
                    grp.k[0] = k;
                }
            }
            // Split any group whose size M is not enabled by the measured-win policy.
            std::array<ExpertGroup, max_batch * top> filtered{};
            int num_filtered = 0;
            for (int gi = 0; gi < num_gu_groups; ++gi) {
                const auto& grp = gu_groups[size_t(gi)];
                if (grp.size == 1 || cpu_group_reuse_enabled(use_q8, isa, grp.size)) {
                    filtered[size_t(num_filtered++)] = grp;
                } else {
                    for (int m = 0; m < grp.size; ++m) {
                        auto& s = filtered[size_t(num_filtered++)];
                        s.size = 1;
                        s.k[0] = grp.k[size_t(m)];
                    }
                }
            }
            gu_groups = filtered;
            num_gu_groups = num_filtered;
        } else {
            for (int k = 0; k < count; ++k) {
                auto& grp = gu_groups[size_t(num_gu_groups++)];
                grp.size = 1;
                grp.k[0] = k;
            }
        }

        auto eval_gu_group_m = [&]<int M>(const ExpertGroup& grp, size_t first, size_t end) noexcept {
            const float* xs[M]{};
            const CpuActivationBlock* qs[M]{};
            for (int m = 0; m < M; ++m) {
                const int b = slots[size_t(grp.k[size_t(m)])] / top;
                xs[m] = in_active + size_t(b) * hidden;
                qs[m] = use_q8 ? (input_blocks.data() + size_t(b) * (hidden / 32)) : nullptr;
            }
            const uint8_t* gp = gate_ptrs[size_t(grp.k[0])];
            const uint8_t* up = up_ptrs[size_t(grp.k[0])];
            for (size_t row = first; row < end; ++row) {
                float g_out[M]{};
                float u_out[M]{};
                cpu_expert_row_dot_m<M>(gate_dt, gp + row * gate_rb, hidden, xs, qs, use_q8, 32, isa, g_out);
                cpu_expert_row_dot_m<M>(up_dt, up + row * up_rb, hidden, xs, qs, use_q8, 32, isa, u_out);
                for (int m = 0; m < M; ++m) {
                    const size_t k = size_t(grp.k[size_t(m)]);
                    mid[k * ff + row] = (g_out[m] / (1.f + std::exp(-g_out[m]))) * u_out[m];
                }
            }
        };

        auto gate_up = [&](size_t first, size_t end) noexcept {
            for (int gi = 0; gi < num_gu_groups; ++gi) {
                const auto& grp = gu_groups[size_t(gi)];
                if (grp.size == 1) {
                    const size_t k = size_t(grp.k[0]);
                    const int b = slots[k] / top;
                    const float* x = in_active + size_t(b) * hidden;
                    const auto* q = use_q8 ? (input_blocks.data() + size_t(b) * (hidden / 32)) : nullptr;
                    const uint8_t* gp = gate_ptrs[k];
                    const uint8_t* up = up_ptrs[k];
                    for (size_t row = first; row < end; ++row) {
                        const float g = cpu_expert_row_dot(gate_dt, gp + row * gate_rb, hidden, x, q, 32, isa);
                        const float u = cpu_expert_row_dot(up_dt, up + row * up_rb, hidden, x, q, 32, isa);
                        mid[k * ff + row] = (g / (1.f + std::exp(-g))) * u;
                    }
                } else if (grp.size == 2) {
                    eval_gu_group_m.template operator()<2>(grp, first, end);
                } else if (grp.size == 3) {
                    eval_gu_group_m.template operator()<3>(grp, first, end);
                } else {
                    eval_gu_group_m.template operator()<4>(grp, first, end);
                }
            }
        };
        run(pool, size_t(ff), gate_up);

        if (f16_round) {
            cpu_round_f16(mid.data(), mid.data(), count * ff, isa);
        } else if (use_q8) {
            for (int i = 0; i < count * (ff / 32); ++i) {
                mid_blocks[size_t(i)] = cpu_activation(mid.data() + size_t(i) * 32u, prequant_down, isa);
            }
        }

        // Stage 2: Group resolved cold assignments independently by physical down_ptr.
        std::array<ExpertGroup, max_batch * top> dn_groups{};
        int num_dn_groups = 0;
        const bool can_group_dn =
            count > 1 && isa != CpuMoeIsa::scalar && dtype_supports_group(down_dt, ff);
        if (can_group_dn) {
            for (int k = 0; k < count; ++k) {
                int found = -1;
                for (int gi = 0; gi < num_dn_groups; ++gi) {
                    const int k0 = dn_groups[size_t(gi)].k[0];
                    if (dn_groups[size_t(gi)].size < max_batch &&
                        down_ptrs[size_t(k0)] == down_ptrs[size_t(k)]) {
                        found = gi;
                        break;
                    }
                }
                if (found >= 0) {
                    auto& grp = dn_groups[size_t(found)];
                    grp.k[size_t(grp.size++)] = k;
                } else {
                    auto& grp = dn_groups[size_t(num_dn_groups++)];
                    grp.size = 1;
                    grp.k[0] = k;
                }
            }
            std::array<ExpertGroup, max_batch * top> filtered{};
            int num_filtered = 0;
            for (int gi = 0; gi < num_dn_groups; ++gi) {
                const auto& grp = dn_groups[size_t(gi)];
                if (grp.size == 1 || cpu_group_reuse_enabled(use_q8, isa, grp.size)) {
                    filtered[size_t(num_filtered++)] = grp;
                } else {
                    for (int m = 0; m < grp.size; ++m) {
                        auto& s = filtered[size_t(num_filtered++)];
                        s.size = 1;
                        s.k[0] = grp.k[size_t(m)];
                    }
                }
            }
            dn_groups = filtered;
            num_dn_groups = num_filtered;
        } else {
            for (int k = 0; k < count; ++k) {
                auto& grp = dn_groups[size_t(num_dn_groups++)];
                grp.size = 1;
                grp.k[0] = k;
            }
        }

        auto eval_dn_group_m = [&]<int M>(const ExpertGroup& grp, size_t first, size_t end) noexcept {
            const float* xs[M]{};
            const CpuActivationBlock* qs[M]{};
            size_t out_slots[M]{};
            for (int m = 0; m < M; ++m) {
                const size_t k = size_t(grp.k[size_t(m)]);
                xs[m] = mid.data() + k * ff;
                qs[m] = use_q8 ? (mid_blocks.data() + k * (ff / 32)) : nullptr;
                out_slots[m] = packed_output ? k : size_t(slots[k]);
            }
            const uint8_t* dp = down_ptrs[size_t(grp.k[0])];
            for (size_t row = first; row < end; ++row) {
                float d_out[M]{};
                cpu_expert_row_dot_m<M>(down_dt, dp + row * down_rb, ff, xs, qs, use_q8, 16, isa, d_out);
                for (int m = 0; m < M; ++m) {
                    out_f32[out_slots[m] * hidden + row] = d_out[m];
                }
            }
        };

        auto project = [&](size_t first, size_t end) noexcept {
            for (int gi = 0; gi < num_dn_groups; ++gi) {
                const auto& grp = dn_groups[size_t(gi)];
                if (grp.size == 1) {
                    const size_t k = size_t(grp.k[0]);
                    const auto* q = use_q8 ? (mid_blocks.data() + k * (ff / 32)) : nullptr;
                    const size_t out_slot = packed_output ? k : size_t(slots[k]);
                    const uint8_t* dp = down_ptrs[k];
                    const float* mp = mid.data() + k * ff;
                    for (size_t row = first; row < end; ++row) {
                        out_f32[out_slot * hidden + row] =
                            cpu_expert_row_dot(down_dt, dp + row * down_rb, ff, mp, q, 16, isa);
                    }
                } else if (grp.size == 2) {
                    eval_dn_group_m.template operator()<2>(grp, first, end);
                } else if (grp.size == 3) {
                    eval_dn_group_m.template operator()<3>(grp, first, end);
                } else {
                    eval_dn_group_m.template operator()<4>(grp, first, end);
                }
            }
        };
        run(pool, size_t(hidden), project);
    }

    void evaluate_resolved(CpuMoePool& pool,
                           quant::GgmlType gate_dt, quant::GgmlType up_dt, quant::GgmlType down_dt,
                           int count, int batch,
                           const float* in_f32, const quant::BlockQ8_1* in_q8,
                           float* out_f32, CpuActMode act_mode, bool prequant_down, bool packed_output) noexcept {
        evaluate_resolved(pool, gate_dt, up_dt, down_dt, count, batch,
                          in_f32, in_q8, out_f32,
                          act_mode == CpuActMode::q8_1, prequant_down, packed_output,
                          act_mode == CpuActMode::f16_round);
    }

    // Eager pinned-staging evaluation resolves cold assignments and records logical expert hits.
    int prepare_and_evaluate(CpuMoePool& pool, ExpertOffload& offload, unsigned layer,
                             quant::GgmlType gate_dt, quant::GgmlType up_dt, quant::GgmlType down_dt,
                             int batch, bool q8, bool prequant_down, bool has_packed_input,
                             bool f16_round = false, bool record_hits = true) {
        const unsigned hot = offload.hot_count(layer);
        const auto& perm = offload.perm(layer);
        int count = 0;
        for (int i = 0; i < batch * top; ++i) {
            const int32_t logical = xfer->ids[i];
            if (logical < 0 || logical >= int(ExpertOffload::experts)) {
                throw std::runtime_error("invalid Qwen4 CPU expert ID");
            }
            if (record_hits) {
                offload.add_hit(layer, unsigned(logical), 1u);
            }
            const int32_t phys = perm[size_t(logical)];
            if (unsigned(phys) >= hot) {
                const uint8_t* gp = offload.host_expert_ptr(layer, unsigned(phys), 0);
                const uint8_t* up = offload.host_expert_ptr(layer, unsigned(phys), 1);
                const uint8_t* dp = offload.host_expert_ptr(layer, unsigned(phys), 2);
                if (!gp || !up || !dp) {
                    throw std::runtime_error("Qwen4 offload: missing host mirror for cold expert");
                }
                gate_ptrs[size_t(count)] = gp;
                up_ptrs[size_t(count)] = up;
                down_ptrs[size_t(count)] = dp;
                slots[size_t(count)] = i;
                ++count;
            }
        }
        evaluate_resolved(pool, gate_dt, up_dt, down_dt, count, batch,
                          xfer->input, has_packed_input ? xfer->packed : nullptr, xfer->output,
                          q8, prequant_down, false, f16_round);
        return count;
    }

    int prepare_and_evaluate(CpuMoePool& pool, ExpertOffload& offload, unsigned layer,
                             quant::GgmlType gate_dt, quant::GgmlType up_dt, quant::GgmlType down_dt,
                             int batch, CpuActMode act_mode, bool prequant_down, bool has_packed_input) {
        return prepare_and_evaluate(pool, offload, layer, gate_dt, up_dt, down_dt, batch,
                                    act_mode == CpuActMode::q8_1, prequant_down, has_packed_input,
                                    act_mode == CpuActMode::f16_round);
    }

private:
    template <class F>
    static void run(CpuMoePool& pool, size_t rows, F& f) noexcept {
        pool.run_rows(rows, [](void* ctx, size_t a, size_t b) noexcept { (*static_cast<F*>(ctx))(a, b); }, &f);
    }
};

} // namespace g4::qwen4
