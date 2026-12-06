#include "g4/cpu_moe_q4.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#endif

namespace g4 {
namespace {

constexpr float kGeluSqrt2OverPi = 0.7978845608028654f;
constexpr float kGeluCoeff = 0.044715f;
constexpr int kMaxBlocks = 128; // supports up to 4096 cols (Gemma 4 H=2816 => 88 blocks)

inline float gelu_tanh_f32(float g) noexcept {
    const float inner = kGeluSqrt2OverPi * (g + kGeluCoeff * g * g * g);
    return 0.5f * g * (1.0f + std::tanh(inner));
}

// IEEE-754 binary16 -> FP32 scalar fallback (matches GPU __half2float exactly).
inline float fp16_bits_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (frac == 0) {
            out = sign;
        } else {
            uint32_t e = 127 - 14;
            uint32_t f = frac;
            while ((f & 0x0400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x03FFu;
            out = sign | (e << 23) | (f << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (frac << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
}

// Per-32-element Q8_0 activation block with precomputed 8 * sum(qs) for unsigned Q4_0 dot.
struct alignas(32) Q8ActBlock {
    float d = 0.0f;
    int32_t xsum8 = 0;
    int32_t _pad[6]{};
    int8_t qs[32]{};
};

void quantize_q8_0_scalar(const float* x, Q8ActBlock* out, int n_blocks) noexcept {
    for (int b = 0; b < n_blocks; ++b) {
        const float* xp = x + size_t(b) * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xp[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        out[b].d = d;
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            const int32_t v = static_cast<int32_t>(std::lrintf(xp[i] * id));
            const int32_t clamped = std::clamp(v, -127, 127);
            out[b].qs[i] = static_cast<int8_t>(clamped);
            s += clamped;
        }
        out[b].xsum8 = s * 8;
    }
}

// --- Scalar Q4_0 FP32 & Q8_0 GEMV ---
void q4_0_gemv_rows_scalar_f32(const unsigned char* w,
                               const float* x,
                               float* y,
                               int row_begin,
                               int row_end,
                               int cols) noexcept {
    const int n_blocks = cols / 32;
    const size_t row_bytes = size_t(n_blocks) * 18u;
    for (int r = row_begin; r < row_end; ++r) {
        const unsigned char* rp = w + size_t(r) * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const unsigned char* bp = rp + size_t(b) * 18u;
            uint16_t sb = 0;
            std::memcpy(&sb, bp, 2);
            const float d = fp16_bits_to_f32_scalar(sb);
            const float* xp = x + size_t(b) * 32u;
            float bsum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = bp[2 + j];
                const int lo = int(q & 0x0Fu) - 8;
                const int hi = int(q >> 4) - 8;
                bsum += float(lo) * xp[j] + float(hi) * xp[j + 16];
            }
            sum += bsum * d;
        }
        y[r] = sum;
    }
}

void q4_0_gemv_rows_scalar_q8(const unsigned char* w,
                              const Q8ActBlock* xb,
                              float* y,
                              int row_begin,
                              int row_end,
                              int n_blocks) noexcept {
    const size_t row_bytes = size_t(n_blocks) * 18u;
    for (int r = row_begin; r < row_end; ++r) {
        const unsigned char* rp = w + size_t(r) * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const unsigned char* bp = rp + size_t(b) * 18u;
            uint16_t sb = 0;
            std::memcpy(&sb, bp, 2);
            const float dw = fp16_bits_to_f32_scalar(sb);
            int32_t acc = 0;
            const int8_t* xq = xb[b].qs;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = bp[2 + j];
                acc += int32_t(q & 0x0Fu) * int32_t(xq[j]) + int32_t(q >> 4) * int32_t(xq[j + 16]);
            }
            sum += (dw * xb[b].d) * float(acc - xb[b].xsum8);
        }
        y[r] = sum;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

// --- AVX2 + FMA + F16C helpers (ZERO zmm registers — safe on Zen 3 / Intel 10th-14th gen) ---
__attribute__((target("avx2,fma,f16c")))
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
inline float fp16_f16c(const unsigned char* bp) noexcept {
    uint16_t sb = 0;
    std::memcpy(&sb, bp, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(sb))));
}

__attribute__((target("avx2,fma,f16c")))
void quantize_q8_0_avx2(const float* x, Q8ActBlock* out, int n_blocks) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n_blocks; ++b) {
        const float* xp = x + size_t(b) * 32u;
        const __m256 x0 = _mm256_loadu_ps(xp + 0);
        const __m256 x1 = _mm256_loadu_ps(xp + 8);
        const __m256 x2 = _mm256_loadu_ps(xp + 16);
        const __m256 x3 = _mm256_loadu_ps(xp + 24);
        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        const float amax = _mm_cvtss_f32(m128);
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        out[b].d = d;
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, vid));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, vid));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, vid));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, vid));
        // Sum 32 int32s for xsum8.
        const __m256i s01 = _mm256_add_epi32(i0, i1);
        const __m256i s23 = _mm256_add_epi32(i2, i3);
        const __m256i s = _mm256_add_epi32(s01, s23);
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        s128 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 1));
        out[b].xsum8 = _mm_cvtsi128_si32(s128) * 8;
        // Pack 32x int32 -> 32x int8 in original lane order!
        // Note: _mm256_packs_* operates per-128-bit lane, so unpack/pack via 128-bit halves cleanly.
        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_store_si128(reinterpret_cast<__m128i*>(out[b].qs + 0), _mm_packs_epi16(p0, p1));
        _mm_store_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm_packs_epi16(p2, p3));
    }
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i q4_unpack_u8_avx2(const unsigned char* bp, __m128i mask0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
    const __m128i lo = _mm_and_si128(raw, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i q4_block_dot8_avx2(const unsigned char* bp,
                                  __m256i x_i8,
                                  __m128i mask0f,
                                  __m256i ones16) noexcept {
    const __m256i q_u8 = q4_unpack_u8_avx2(bp, mask0f);
    const __m256i p16 = _mm256_maddubs_epi16(q_u8, x_i8);
    return _mm256_madd_epi16(p16, ones16);
}

__attribute__((target("avx2,fma,f16c")))
inline __m128i hsum4x8_epi32_avx2(__m256i v0, __m256i v1, __m256i v2, __m256i v3) noexcept {
    // Reduce 4x 8-lane int32 vectors -> 1x 4-lane int32 [sum(v0), sum(v1), sum(v2), sum(v3)].
    const __m256i h01 = _mm256_hadd_epi32(v0, v1); // [0a,0b,1a,1b | 0c,0d,1c,1d]
    const __m256i h23 = _mm256_hadd_epi32(v2, v3); // [2a,2b,3a,3b | 2c,2d,3c,3d]
    const __m256i h = _mm256_hadd_epi32(h01, h23); // [0lo,1lo,2lo,3lo | 0hi,1hi,2hi,3hi]
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

__attribute__((target("avx2,fma,f16c")))
inline __m128 load4_fp16_scales_avx2(const unsigned char* p0,
                                     const unsigned char* p1,
                                     const unsigned char* p2,
                                     const unsigned char* p3) noexcept {
    uint16_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::memcpy(&s0, p0, 2);
    std::memcpy(&s1, p1, 2);
    std::memcpy(&s2, p2, 2);
    std::memcpy(&s3, p3, 2);
    const uint64_t packed = uint64_t(s0) | (uint64_t(s1) << 16) |
                            (uint64_t(s2) << 32) | (uint64_t(s3) << 48);
    return _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(packed)));
}

__attribute__((target("avx2,fma,f16c")))
void q4_0_gemv_rows_avx2_q8(const unsigned char* w,
                            const Q8ActBlock* xb,
                            float* y,
                            int row_begin,
                            int row_end,
                            int n_blocks) noexcept {
    const size_t row_bytes = size_t(n_blocks) * 18u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
        const unsigned char* r0 = w + size_t(r + 0) * row_bytes;
        const unsigned char* r1 = w + size_t(r + 1) * row_bytes;
        const unsigned char* r2 = w + size_t(r + 2) * row_bytes;
        const unsigned char* r3 = w + size_t(r + 3) * row_bytes;
        __m128 acc = _mm_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            if (b + 12 < n_blocks) {
                const size_t pfoff = boff + 12u * 18u;
                _mm_prefetch(reinterpret_cast<const char*>(r0 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r1 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r2 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r3 + pfoff), _MM_HINT_T0);
            }
            const __m256i x_i8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb[b].qs));
            const __m256i v0 = q4_block_dot8_avx2(r0 + boff, x_i8, mask0f, ones16);
            const __m256i v1 = q4_block_dot8_avx2(r1 + boff, x_i8, mask0f, ones16);
            const __m256i v2 = q4_block_dot8_avx2(r2 + boff, x_i8, mask0f, ones16);
            const __m256i v3 = q4_block_dot8_avx2(r3 + boff, x_i8, mask0f, ones16);
            const __m128i dots = _mm_sub_epi32(hsum4x8_epi32_avx2(v0, v1, v2, v3),
                                               _mm_set1_epi32(xb[b].xsum8));
            const __m128 dw = load4_fp16_scales_avx2(r0 + boff, r1 + boff, r2 + boff, r3 + boff);
            const __m128 sc = _mm_mul_ps(dw, _mm_set1_ps(xb[b].d));
            acc = _mm_fmadd_ps(sc, _mm_cvtepi32_ps(dots), acc);
        }
        _mm_storeu_ps(y + r, acc);
    }
    for (; r < row_end; ++r) {
        const unsigned char* rp = w + size_t(r) * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            const __m256i x_i8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb[b].qs));
            const __m256i v = q4_block_dot8_avx2(rp + boff, x_i8, mask0f, ones16);
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 1));
            const int32_t dot = _mm_cvtsi128_si32(s) - xb[b].xsum8;
            acc += (fp16_f16c(rp + boff) * xb[b].d) * float(dot);
        }
        y[r] = acc;
    }
}

// Multi-token (B=2..4) AVX2 Q8_0 GEMV: reads each Q4_0 weight row ONCE for all B inputs!
__attribute__((target("avx2,fma,f16c")))
void q4_0_gemv_rows_multi_avx2_q8(const unsigned char* w,
                                  const Q8ActBlock* const* xbs,
                                  float* const* ys,
                                  int n_tok,
                                  int row_begin,
                                  int row_end,
                                  int n_blocks) noexcept {
    const size_t row_bytes = size_t(n_blocks) * 18u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
        const unsigned char* r0 = w + size_t(r + 0) * row_bytes;
        const unsigned char* r1 = w + size_t(r + 1) * row_bytes;
        const unsigned char* r2 = w + size_t(r + 2) * row_bytes;
        const unsigned char* r3 = w + size_t(r + 3) * row_bytes;
        __m128 acc[4];
        for (int t = 0; t < n_tok; ++t) acc[t] = _mm_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            const __m128 dw = load4_fp16_scales_avx2(r0 + boff, r1 + boff, r2 + boff, r3 + boff);
            const __m256i q0 = q4_unpack_u8_avx2(r0 + boff, mask0f);
            const __m256i q1 = q4_unpack_u8_avx2(r1 + boff, mask0f);
            const __m256i q2 = q4_unpack_u8_avx2(r2 + boff, mask0f);
            const __m256i q3 = q4_unpack_u8_avx2(r3 + boff, mask0f);
            for (int t = 0; t < n_tok; ++t) {
                const __m256i x_i8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xbs[t][b].qs));
                const __m256i v0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x_i8), ones16);
                const __m256i v1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x_i8), ones16);
                const __m256i v2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x_i8), ones16);
                const __m256i v3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x_i8), ones16);
                const __m128i dots = _mm_sub_epi32(hsum4x8_epi32_avx2(v0, v1, v2, v3),
                                                   _mm_set1_epi32(xbs[t][b].xsum8));
                const __m128 sc = _mm_mul_ps(dw, _mm_set1_ps(xbs[t][b].d));
                acc[t] = _mm_fmadd_ps(sc, _mm_cvtepi32_ps(dots), acc[t]);
            }
        }
        for (int t = 0; t < n_tok; ++t) _mm_storeu_ps(ys[t] + r, acc[t]);
    }
    if (r < row_end) {
        for (int t = 0; t < n_tok; ++t) {
            q4_0_gemv_rows_avx2_q8(w, xbs[t], ys[t], r, row_end, n_blocks);
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
inline __m256 q4_0_block_dot_avx2_f32(const unsigned char* bp,
                                      __m256 x0, __m256 x1, __m256 x2, __m256 x3,
                                      __m128i mask0f, __m128i sub8) noexcept {
    const __m256 vd = _mm256_set1_ps(fp16_f16c(bp));
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
    const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, mask0f), sub8);
    const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f), sub8);
    const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
    const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
    const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
    const __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
    __m256 p = _mm256_mul_ps(q0, x0);
    p = _mm256_fmadd_ps(q1, x1, p);
    p = _mm256_fmadd_ps(q2, x2, p);
    p = _mm256_fmadd_ps(q3, x3, p);
    return _mm256_mul_ps(p, vd);
}

__attribute__((target("avx2,fma,f16c")))
void q4_0_gemv_rows_avx2_f32(const unsigned char* w,
                             const float* x,
                             float* y,
                             int row_begin,
                             int row_end,
                             int cols) noexcept {
    const int n_blocks = cols / 32;
    const size_t row_bytes = size_t(n_blocks) * 18u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i sub8 = _mm_set1_epi8(8);

    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
        const unsigned char* r0 = w + size_t(r + 0) * row_bytes;
        const unsigned char* r1 = w + size_t(r + 1) * row_bytes;
        const unsigned char* r2 = w + size_t(r + 2) * row_bytes;
        const unsigned char* r3 = w + size_t(r + 3) * row_bytes;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            if (b + 12 < n_blocks) {
                const size_t pfoff = boff + 12u * 18u;
                _mm_prefetch(reinterpret_cast<const char*>(r0 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r1 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r2 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r3 + pfoff), _MM_HINT_T0);
            }
            const float* xp = x + size_t(b) * 32u;
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            a0 = _mm256_add_ps(a0, q4_0_block_dot_avx2_f32(r0 + boff, x0, x1, x2, x3, mask0f, sub8));
            a1 = _mm256_add_ps(a1, q4_0_block_dot_avx2_f32(r1 + boff, x0, x1, x2, x3, mask0f, sub8));
            a2 = _mm256_add_ps(a2, q4_0_block_dot_avx2_f32(r2 + boff, x0, x1, x2, x3, mask0f, sub8));
            a3 = _mm256_add_ps(a3, q4_0_block_dot_avx2_f32(r3 + boff, x0, x1, x2, x3, mask0f, sub8));
        }
        y[r + 0] = hsum256_ps(a0);
        y[r + 1] = hsum256_ps(a1);
        y[r + 2] = hsum256_ps(a2);
        y[r + 3] = hsum256_ps(a3);
    }
    for (; r < row_end; ++r) {
        const unsigned char* rp = w + size_t(r) * row_bytes;
        __m256 a0 = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const float* xp = x + size_t(b) * 32u;
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            a0 = _mm256_add_ps(a0, q4_0_block_dot_avx2_f32(rp + size_t(b) * 18u, x0, x1, x2, x3, mask0f, sub8));
        }
        y[r] = hsum256_ps(a0);
    }
}

// --- AVX-512F + BW + VL + F16C + FMA (FP32 exact) ---
__attribute__((target("avx512f,avx512bw,avx512vl,f16c,fma")))
inline __m512 q4_0_block_dot_avx512_f32(const unsigned char* bp,
                                        __m512 x_lo, __m512 x_hi,
                                        __m128i mask0f, __m128i sub8) noexcept {
    uint16_t sb = 0;
    std::memcpy(&sb, bp, 2);
    const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(sb))));
    const __m512 vd = _mm512_set1_ps(d);
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
    const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, mask0f), sub8);
    const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f), sub8);
    const __m512 q_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
    const __m512 q_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
    const __m512 p = _mm512_fmadd_ps(q_lo, x_lo, _mm512_mul_ps(q_hi, x_hi));
    return _mm512_mul_ps(p, vd);
}

__attribute__((target("avx512f,avx512bw,avx512vl,f16c,fma")))
void q4_0_gemv_rows_avx512_f32(const unsigned char* w,
                               const float* x,
                               float* y,
                               int row_begin,
                               int row_end,
                               int cols) noexcept {
    const int n_blocks = cols / 32;
    const size_t row_bytes = size_t(n_blocks) * 18u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i sub8 = _mm_set1_epi8(8);

    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
        const unsigned char* r0 = w + size_t(r + 0) * row_bytes;
        const unsigned char* r1 = w + size_t(r + 1) * row_bytes;
        const unsigned char* r2 = w + size_t(r + 2) * row_bytes;
        const unsigned char* r3 = w + size_t(r + 3) * row_bytes;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            if (b + 12 < n_blocks) {
                const size_t pfoff = boff + 12u * 18u;
                _mm_prefetch(reinterpret_cast<const char*>(r0 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r1 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r2 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r3 + pfoff), _MM_HINT_T0);
            }
            const float* xp = x + size_t(b) * 32u;
            const __m512 x_lo = _mm512_loadu_ps(xp + 0);
            const __m512 x_hi = _mm512_loadu_ps(xp + 16);
            a0 = _mm512_add_ps(a0, q4_0_block_dot_avx512_f32(r0 + boff, x_lo, x_hi, mask0f, sub8));
            a1 = _mm512_add_ps(a1, q4_0_block_dot_avx512_f32(r1 + boff, x_lo, x_hi, mask0f, sub8));
            a2 = _mm512_add_ps(a2, q4_0_block_dot_avx512_f32(r2 + boff, x_lo, x_hi, mask0f, sub8));
            a3 = _mm512_add_ps(a3, q4_0_block_dot_avx512_f32(r3 + boff, x_lo, x_hi, mask0f, sub8));
        }
        y[r + 0] = _mm512_reduce_add_ps(a0);
        y[r + 1] = _mm512_reduce_add_ps(a1);
        y[r + 2] = _mm512_reduce_add_ps(a2);
        y[r + 3] = _mm512_reduce_add_ps(a3);
    }
    for (; r < row_end; ++r) {
        const unsigned char* rp = w + size_t(r) * row_bytes;
        __m512 a0 = _mm512_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const float* xp = x + size_t(b) * 32u;
            const __m512 x_lo = _mm512_loadu_ps(xp + 0);
            const __m512 x_hi = _mm512_loadu_ps(xp + 16);
            a0 = _mm512_add_ps(a0, q4_0_block_dot_avx512_f32(rp + size_t(b) * 18u, x_lo, x_hi, mask0f, sub8));
        }
        y[r] = _mm512_reduce_add_ps(a0);
    }
}

// Multi-token (B=2..4) lossless AVX2 FP32 GEMV (ZERO zmm registers):
// Reads and dequantizes each Q4_0 weight block ONCE across all B inputs.
__attribute__((target("avx2,fma,f16c")))
void q4_0_gemv_rows_multi_avx2_f32(const unsigned char* w,
                                   const float* const* xs,
                                   float* const* ys,
                                   int n_tok,
                                   int row_begin,
                                   int row_end,
                                   int cols) noexcept {
    const int n_blocks = cols / 32;
    const size_t row_bytes = size_t(n_blocks) * 18u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i sub8 = _mm_set1_epi8(8);

    for (int r = row_begin; r < row_end; ++r) {
        const unsigned char* rp = w + size_t(r) * row_bytes;
        __m256 acc[4];
        for (int t = 0; t < n_tok; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            if (b + 12 < n_blocks) {
                _mm_prefetch(reinterpret_cast<const char*>(rp + boff + 12u * 18u), _MM_HINT_T0);
            }
            const __m256 vd = _mm256_set1_ps(fp16_f16c(rp + boff));
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp + boff + 2));
            const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, mask0f), sub8);
            const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f), sub8);
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
            const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
            const __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
            const size_t xoff = size_t(b) * 32u;
            for (int t = 0; t < n_tok; ++t) {
                const float* xp = xs[t] + xoff;
                __m256 p = _mm256_mul_ps(q0, _mm256_loadu_ps(xp + 0));
                p = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp + 8), p);
                p = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xp + 16), p);
                p = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp + 24), p);
                acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(p, vd));
            }
        }
        for (int t = 0; t < n_tok; ++t) ys[t][r] = hsum256_ps(acc[t]);
    }
}

// Multi-token (B=2..4) lossless AVX-512 FP32 GEMV (2 rows x B tokens, 14/32 ZMMs):
// Reads and dequantizes each Q4_0 weight block ONCE across all B inputs!
__attribute__((target("avx512f,avx512bw,avx512vl,f16c,fma")))
void q4_0_gemv_rows_multi_avx512_f32(const unsigned char* w,
                                     const float* const* xs,
                                     float* const* ys,
                                     int n_tok,
                                     int row_begin,
                                     int row_end,
                                     int cols) noexcept {
    const int n_blocks = cols / 32;
    const size_t row_bytes = size_t(n_blocks) * 18u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i sub8 = _mm_set1_epi8(8);

    int r = row_begin;
    for (; r + 1 < row_end; r += 2) {
        const unsigned char* r0 = w + size_t(r + 0) * row_bytes;
        const unsigned char* r1 = w + size_t(r + 1) * row_bytes;
        __m512 a0[4], a1[4];
        for (int t = 0; t < n_tok; ++t) {
            a0[t] = _mm512_setzero_ps();
            a1[t] = _mm512_setzero_ps();
        }
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            if (b + 12 < n_blocks) {
                const size_t pfoff = boff + 12u * 18u;
                _mm_prefetch(reinterpret_cast<const char*>(r0 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r1 + pfoff), _MM_HINT_T0);
            }
            uint16_t s0 = 0, s1 = 0;
            std::memcpy(&s0, r0 + boff, 2);
            std::memcpy(&s1, r1 + boff, 2);
            const __m512 d0 = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(s0)))));
            const __m512 d1 = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(s1)))));

            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + boff + 2));
            const __m512 q0_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b0, mask0f), sub8)));
            const __m512 q0_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b0, 4), mask0f), sub8)));

            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + boff + 2));
            const __m512 q1_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(b1, mask0f), sub8)));
            const __m512 q1_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b1, 4), mask0f), sub8)));

            const size_t xoff = size_t(b) * 32u;
            for (int t = 0; t < n_tok; ++t) {
                const float* xp = xs[t] + xoff;
                const __m512 x_lo = _mm512_loadu_ps(xp + 0);
                const __m512 x_hi = _mm512_loadu_ps(xp + 16);
                const __m512 p0 = _mm512_fmadd_ps(q0_lo, x_lo, _mm512_mul_ps(q0_hi, x_hi));
                const __m512 p1 = _mm512_fmadd_ps(q1_lo, x_lo, _mm512_mul_ps(q1_hi, x_hi));
                a0[t] = _mm512_add_ps(a0[t], _mm512_mul_ps(p0, d0));
                a1[t] = _mm512_add_ps(a1[t], _mm512_mul_ps(p1, d1));
            }
        }
        for (int t = 0; t < n_tok; ++t) {
            ys[t][r + 0] = _mm512_reduce_add_ps(a0[t]);
            ys[t][r + 1] = _mm512_reduce_add_ps(a1[t]);
        }
    }
    if (r < row_end) {
        for (int t = 0; t < n_tok; ++t) {
            q4_0_gemv_rows_avx512_f32(w, xs[t], ys[t], r, row_end, cols);
        }
    }
}

// --- AVX-512 VNNI Q8_0 GEMV (vpdpbusd: 1 instruction per 32-weight Q4_0 block!) ---
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
inline __m256i q4_unpack_u8_vnni(const unsigned char* bp, __m128i mask0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
    const __m128i lo = _mm_and_si128(raw, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
inline __m256i q4_block_dot8_vnni(const unsigned char* bp,
                                  __m256i x_i8,
                                  __m128i mask0f) noexcept {
    const __m256i q_u8 = q4_unpack_u8_vnni(bp, mask0f);
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_u8, x_i8);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
inline __m128i hsum4x8_epi32_vnni(__m256i v0, __m256i v1, __m256i v2, __m256i v3) noexcept {
    const __m256i h01 = _mm256_hadd_epi32(v0, v1);
    const __m256i h23 = _mm256_hadd_epi32(v2, v3);
    const __m256i h = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
inline __m128 load4_fp16_scales_vnni(const unsigned char* p0,
                                     const unsigned char* p1,
                                     const unsigned char* p2,
                                     const unsigned char* p3) noexcept {
    uint16_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::memcpy(&s0, p0, 2);
    std::memcpy(&s1, p1, 2);
    std::memcpy(&s2, p2, 2);
    std::memcpy(&s3, p3, 2);
    const uint64_t packed = uint64_t(s0) | (uint64_t(s1) << 16) |
                            (uint64_t(s2) << 32) | (uint64_t(s3) << 48);
    return _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(packed)));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
void q4_0_gemv_rows_vnni_q8(const unsigned char* w,
                            const Q8ActBlock* xb,
                            float* y,
                            int row_begin,
                            int row_end,
                            int n_blocks) noexcept {
    const size_t row_bytes = size_t(n_blocks) * 18u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    int r = row_begin;
    // 4-row blocking matches x86 L1/L2 hardware prefetcher stream count (4 streams/core).
    for (; r + 3 < row_end; r += 4) {
        const unsigned char* r0 = w + size_t(r + 0) * row_bytes;
        const unsigned char* r1 = w + size_t(r + 1) * row_bytes;
        const unsigned char* r2 = w + size_t(r + 2) * row_bytes;
        const unsigned char* r3 = w + size_t(r + 3) * row_bytes;
        __m128 acc = _mm_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            if (b + 12 < n_blocks) {
                const size_t pfoff = boff + 12u * 18u;
                _mm_prefetch(reinterpret_cast<const char*>(r0 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r1 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r2 + pfoff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r3 + pfoff), _MM_HINT_T0);
            }
            const __m256i x_i8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb[b].qs));
            const __m256i v0 = q4_block_dot8_vnni(r0 + boff, x_i8, mask0f);
            const __m256i v1 = q4_block_dot8_vnni(r1 + boff, x_i8, mask0f);
            const __m256i v2 = q4_block_dot8_vnni(r2 + boff, x_i8, mask0f);
            const __m256i v3 = q4_block_dot8_vnni(r3 + boff, x_i8, mask0f);
            const __m128i dots = _mm_sub_epi32(hsum4x8_epi32_vnni(v0, v1, v2, v3),
                                               _mm_set1_epi32(xb[b].xsum8));
            const __m128 dw = load4_fp16_scales_vnni(r0 + boff, r1 + boff, r2 + boff, r3 + boff);
            acc = _mm_fmadd_ps(_mm_mul_ps(dw, _mm_set1_ps(xb[b].d)), _mm_cvtepi32_ps(dots), acc);
        }
        _mm_storeu_ps(y + r, acc);
    }
    for (; r < row_end; ++r) {
        const unsigned char* rp = w + size_t(r) * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            const __m256i x_i8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb[b].qs));
            const __m256i v = q4_block_dot8_vnni(rp + boff, x_i8, mask0f);
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 1));
            uint16_t sb = 0;
            std::memcpy(&sb, rp + boff, 2);
            const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(sb))));
            acc += (dw * xb[b].d) * float(_mm_cvtsi128_si32(s) - xb[b].xsum8);
        }
        y[r] = acc;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
void q4_0_gemv_rows_multi_vnni_q8(const unsigned char* w,
                                  const Q8ActBlock* const* xbs,
                                  float* const* ys,
                                  int n_tok,
                                  int row_begin,
                                  int row_end,
                                  int n_blocks) noexcept {
    const size_t row_bytes = size_t(n_blocks) * 18u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
        const unsigned char* r0 = w + size_t(r + 0) * row_bytes;
        const unsigned char* r1 = w + size_t(r + 1) * row_bytes;
        const unsigned char* r2 = w + size_t(r + 2) * row_bytes;
        const unsigned char* r3 = w + size_t(r + 3) * row_bytes;
        __m128 acc[4];
        for (int t = 0; t < n_tok; ++t) acc[t] = _mm_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const size_t boff = size_t(b) * 18u;
            const __m128 dw = load4_fp16_scales_vnni(r0 + boff, r1 + boff, r2 + boff, r3 + boff);
            const __m256i q0 = q4_unpack_u8_vnni(r0 + boff, mask0f);
            const __m256i q1 = q4_unpack_u8_vnni(r1 + boff, mask0f);
            const __m256i q2 = q4_unpack_u8_vnni(r2 + boff, mask0f);
            const __m256i q3 = q4_unpack_u8_vnni(r3 + boff, mask0f);
            for (int t = 0; t < n_tok; ++t) {
                const __m256i x_i8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xbs[t][b].qs));
                const __m256i v0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q0, x_i8);
                const __m256i v1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q1, x_i8);
                const __m256i v2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q2, x_i8);
                const __m256i v3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q3, x_i8);
                const __m128i dots = _mm_sub_epi32(hsum4x8_epi32_vnni(v0, v1, v2, v3),
                                                   _mm_set1_epi32(xbs[t][b].xsum8));
                acc[t] = _mm_fmadd_ps(_mm_mul_ps(dw, _mm_set1_ps(xbs[t][b].d)), _mm_cvtepi32_ps(dots), acc[t]);
            }
        }
        for (int t = 0; t < n_tok; ++t) _mm_storeu_ps(ys[t] + r, acc[t]);
    }
    if (r < row_end) {
        for (int t = 0; t < n_tok; ++t) {
            q4_0_gemv_rows_vnni_q8(w, xbs[t], ys[t], r, row_end, n_blocks);
        }
    }
}

#endif // __x86_64__

void quantize_q8_0(const float* x, Q8ActBlock* out, int n_blocks, CpuMoeIsa isa) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (isa != CpuMoeIsa::scalar) {
        quantize_q8_0_avx2(x, out, n_blocks);
        return;
    }
#else
    (void)isa;
#endif
    quantize_q8_0_scalar(x, out, n_blocks);
}

void dispatch_q4_0_gemv_f32(const unsigned char* w,
                            const float* x,
                            float* y,
                            int row_begin,
                            int row_end,
                            int cols,
                            CpuMoeIsa isa) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (isa == CpuMoeIsa::avx512_vnni || isa == CpuMoeIsa::avx512) {
        q4_0_gemv_rows_avx512_f32(w, x, y, row_begin, row_end, cols);
        return;
    }
    if (isa == CpuMoeIsa::avx2) {
        q4_0_gemv_rows_avx2_f32(w, x, y, row_begin, row_end, cols);
        return;
    }
#else
    (void)isa;
#endif
    q4_0_gemv_rows_scalar_f32(w, x, y, row_begin, row_end, cols);
}

void dispatch_q4_0_gemv_multi_f32(const unsigned char* w,
                                  const float* const* xs,
                                  float* const* ys,
                                  int n_tok,
                                  int row_begin,
                                  int row_end,
                                  int cols,
                                  CpuMoeIsa isa) noexcept {
    if (n_tok == 1) {
        dispatch_q4_0_gemv_f32(w, xs[0], ys[0], row_begin, row_end, cols, isa);
        return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (isa == CpuMoeIsa::avx512_vnni || isa == CpuMoeIsa::avx512) {
        q4_0_gemv_rows_multi_avx512_f32(w, xs, ys, n_tok, row_begin, row_end, cols);
        return;
    }
    if (isa == CpuMoeIsa::avx2) {
        q4_0_gemv_rows_multi_avx2_f32(w, xs, ys, n_tok, row_begin, row_end, cols);
        return;
    }
#else
    (void)isa;
#endif
    for (int t = 0; t < n_tok; ++t) {
        q4_0_gemv_rows_scalar_f32(w, xs[t], ys[t], row_begin, row_end, cols);
    }
}

void dispatch_q4_0_gemv_q8(const unsigned char* w,
                           const Q8ActBlock* xb,
                           float* y,
                           int row_begin,
                           int row_end,
                           int n_blocks,
                           CpuMoeIsa isa) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (isa == CpuMoeIsa::avx512_vnni) {
        q4_0_gemv_rows_vnni_q8(w, xb, y, row_begin, row_end, n_blocks);
        return;
    }
    if (isa == CpuMoeIsa::avx512 || isa == CpuMoeIsa::avx2) {
        q4_0_gemv_rows_avx2_q8(w, xb, y, row_begin, row_end, n_blocks);
        return;
    }
#else
    (void)isa;
#endif
    q4_0_gemv_rows_scalar_q8(w, xb, y, row_begin, row_end, n_blocks);
}

void dispatch_q4_0_gemv_multi_q8(const unsigned char* w,
                                 const Q8ActBlock* const* xbs,
                                 float* const* ys,
                                 int n_tok,
                                 int row_begin,
                                 int row_end,
                                 int n_blocks,
                                 CpuMoeIsa isa) noexcept {
    if (n_tok == 1) {
        dispatch_q4_0_gemv_q8(w, xbs[0], ys[0], row_begin, row_end, n_blocks, isa);
        return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (isa == CpuMoeIsa::avx512_vnni) {
        q4_0_gemv_rows_multi_vnni_q8(w, xbs, ys, n_tok, row_begin, row_end, n_blocks);
        return;
    }
    if (isa == CpuMoeIsa::avx512 || isa == CpuMoeIsa::avx2) {
        q4_0_gemv_rows_multi_avx2_q8(w, xbs, ys, n_tok, row_begin, row_end, n_blocks);
        return;
    }
#else
    (void)isa;
#endif
    for (int t = 0; t < n_tok; ++t) {
        q4_0_gemv_rows_scalar_q8(w, xbs[t], ys[t], row_begin, row_end, n_blocks);
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
struct X86SimdFeatures {
    bool avx2 = false;
    bool avx512 = false;
    bool avx512_vnni = false;
};

X86SimdFeatures query_x86_simd_features() noexcept {
    X86SimdFeatures f{};
#ifdef _WIN32
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    if (max_leaf < 1) return f;

    __cpuid(regs, 1);
    const bool fma = (regs[2] & (1 << 12)) != 0;
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    const bool f16c = (regs[2] & (1 << 29)) != 0;
    if (!osxsave || !avx || !fma || !f16c) return f;

    const unsigned long long xcr0 = _xgetbv(0);
    const bool os_avx = (xcr0 & 0x6ull) == 0x6ull;
    const bool os_avx512 = os_avx && ((xcr0 & 0xE0ull) == 0xE0ull);
    if (!os_avx || max_leaf < 7) return f;

    __cpuidex(regs, 7, 0);
    const bool has_avx2 = (regs[1] & (1 << 5)) != 0;
    const bool has_avx512f = (regs[1] & (1 << 16)) != 0;
    const bool has_avx512bw = (regs[1] & (1 << 30)) != 0;
    const bool has_avx512vl = (regs[1] & (1 << 31)) != 0;
    const bool has_avx512vnni = (regs[2] & (1 << 11)) != 0;

    f.avx2 = has_avx2;
    f.avx512 = os_avx512 && has_avx512f && has_avx512bw && has_avx512vl;
    f.avx512_vnni = f.avx512 && has_avx512vnni;
#else
    const bool fma_f16c = __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    f.avx2 = fma_f16c && __builtin_cpu_supports("avx2");
    f.avx512 = fma_f16c && __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
    f.avx512_vnni = f.avx512 && __builtin_cpu_supports("avx512vnni");
#endif
    return f;
}
#endif

} // namespace

CpuMoeIsa detect_cpu_moe_isa() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const X86SimdFeatures feat = query_x86_simd_features();
#endif
    if (const char* env = std::getenv("G4_CPU_ISA")) {
        const std::string_view v(env);
        if (v == "scalar") return CpuMoeIsa::scalar;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (v == "avx2") {
            return feat.avx2 ? CpuMoeIsa::avx2 : CpuMoeIsa::scalar;
        }
        if (v == "avx512") {
            if (feat.avx512) return CpuMoeIsa::avx512;
        }
        if (v == "avx512_vnni" || v == "vnni") {
            if (feat.avx512_vnni) return CpuMoeIsa::avx512_vnni;
        }
#endif
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (feat.avx512_vnni) return CpuMoeIsa::avx512_vnni;
    if (feat.avx512) return CpuMoeIsa::avx512;
    if (feat.avx2) return CpuMoeIsa::avx2;
#endif
    return CpuMoeIsa::scalar;
}

const char* cpu_moe_isa_name(CpuMoeIsa isa) noexcept {
    switch (isa) {
        case CpuMoeIsa::avx512_vnni: return "avx512_vnni";
        case CpuMoeIsa::avx512: return "avx512";
        case CpuMoeIsa::avx2: return "avx2";
        case CpuMoeIsa::scalar: return "scalar";
    }
    return "scalar";
}

CpuMoePrecision detect_cpu_moe_precision(CpuMoeIsa isa) noexcept {
    (void)isa;
    if (const char* env = std::getenv("G4_CPU_Q8_ACT")) {
        const std::string_view v(env);
        if (v == "1" || v == "true" || v == "on" || v == "q8") return CpuMoePrecision::q8_act;
        if (v == "0" || v == "false" || v == "off" || v == "fp32") return CpuMoePrecision::fp32;
    }
    // Keep exact FP32 as default so offloaded decode preserves exact greedy parity across k=0..128.
    return CpuMoePrecision::fp32;
}

const char* cpu_moe_precision_name(CpuMoePrecision prec) noexcept {
    switch (prec) {
        case CpuMoePrecision::fp32: return "fp32";
        case CpuMoePrecision::q8_act: return "q8_act";
    }
    return "fp32";
}

uint32_t default_cpu_moe_threads() noexcept {
    const unsigned hw = std::max<unsigned>(1u, std::thread::hardware_concurrency());
    const unsigned phys_est = (hw >= 4u) ? (hw / 2u) : hw;
    return static_cast<uint32_t>(std::clamp<unsigned>(phys_est, 1u, 8u));
}

uint64_t query_available_host_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return static_cast<uint64_t>(st.ullAvailPhys);
    return 0;
#else
    std::ifstream f("/proc/meminfo");
    if (!f) return 0;
    std::string key;
    uint64_t val = 0;
    std::string unit;
    while (f >> key >> val >> unit) {
        if (key == "MemAvailable:") return val * 1024ull;
    }
    return 0;
#endif
}

void cpu_moe_q4_expert_single(const CpuMoeTask& task,
                              int hidden_dim,
                              int intermediate_dim,
                              CpuMoeIsa isa,
                              CpuMoePrecision precision) {
    if (!task.gate_up_q4 || !task.down_q4 || !task.input || !task.output) {
        throw std::invalid_argument("cpu_moe_q4_expert_single: null pointer");
    }
    if (hidden_dim <= 0 || (hidden_dim % 32) != 0 || intermediate_dim <= 0 || (intermediate_dim % 32) != 0) {
        throw std::invalid_argument("cpu_moe_q4_expert_single: dims must be positive multiples of 32");
    }
    std::vector<float> gu(size_t(intermediate_dim) * 2u);
    std::vector<float> act(static_cast<size_t>(intermediate_dim));
    const auto* w_gu = static_cast<const unsigned char*>(task.gate_up_q4);
    const auto* w_dn = static_cast<const unsigned char*>(task.down_q4);
    if (precision == CpuMoePrecision::q8_act && hidden_dim / 32 <= kMaxBlocks && intermediate_dim / 32 <= kMaxBlocks) {
        std::array<Q8ActBlock, kMaxBlocks> qx{};
        quantize_q8_0(task.input, qx.data(), hidden_dim / 32, isa);
        dispatch_q4_0_gemv_q8(w_gu, qx.data(), gu.data(), 0, intermediate_dim * 2, hidden_dim / 32, isa);
        for (int i = 0; i < intermediate_dim; ++i) {
            act[i] = gelu_tanh_f32(gu[i]) * gu[i + intermediate_dim];
        }
        quantize_q8_0(act.data(), qx.data(), intermediate_dim / 32, isa);
        dispatch_q4_0_gemv_q8(w_dn, qx.data(), task.output, 0, hidden_dim, intermediate_dim / 32, isa);
    } else {
        dispatch_q4_0_gemv_f32(w_gu, task.input, gu.data(), 0, intermediate_dim * 2, hidden_dim, isa);
        for (int i = 0; i < intermediate_dim; ++i) {
            act[i] = gelu_tanh_f32(gu[i]) * gu[i + intermediate_dim];
        }
        dispatch_q4_0_gemv_f32(w_dn, act.data(), task.output, 0, hidden_dim, intermediate_dim, isa);
    }
}

struct CpuMoePool::Impl {
    uint32_t n_threads = 1;
    CpuMoeIsa isa = CpuMoeIsa::scalar;
    CpuMoePrecision precision = CpuMoePrecision::fp32;

    // Lock-free hot-path synchronization; mutex/condvar ONLY touched when workers sleep after idle timeout.
    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<uint32_t> active_workers{0};
    alignas(64) std::atomic<uint32_t> sleeping_workers{0};
    alignas(64) std::atomic<bool> stop{false};
    std::mutex mu;
    std::condition_variable cv_work;

    // Per-call immutable dispatch descriptors.
    struct ExpertGroup {
        const unsigned char* gate_up_q4 = nullptr;
        const unsigned char* down_q4 = nullptr;
        int n_tok = 0;
        int task_idx[4]{};
    };

    const CpuMoeTask* cur_tasks = nullptr;
    size_t cur_n_tasks = 0;
    int cur_hidden = 2816;
    int cur_inter = 704;
    // mode 0: 2-phase row-split (phase 0 = gate_up+gelu, phase 1 = down) for small group counts (< n_threads)
    // mode 1: 1-pass expert-group fused (gate_up + gelu + down with L1-hot per-thread scratch) for >= n_threads groups
    CpuMoePool::RowFunction row_fn = nullptr;
    void* row_context = nullptr;
    size_t row_count = 0;
    int cur_mode = 0;
    int cur_phase = 0;

    std::vector<ExpertGroup> groups;
    std::vector<float> scratch_gu;        // [cur_n_tasks * 2 * I]
    std::vector<float> scratch_act;       // [cur_n_tasks * I]
    std::vector<Q8ActBlock> scratch_qx;   // [cur_n_tasks * (H / 32)]
    std::vector<Q8ActBlock> scratch_qact; // [cur_n_tasks * (I / 32)]

    std::vector<std::thread> workers;

    Impl(uint32_t requested_threads, CpuMoeIsa chosen_isa, CpuMoePrecision chosen_prec)
        : n_threads(requested_threads > 0 ? requested_threads : default_cpu_moe_threads()),
          isa(chosen_isa),
          precision(chosen_prec) {
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        n_threads = std::clamp<uint32_t>(n_threads, 1u, hw);
        if (n_threads > 1u) {
            workers.reserve(n_threads - 1u);
            for (uint32_t t = 1u; t < n_threads; ++t) {
                workers.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~Impl() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            epoch.fetch_add(1, std::memory_order_release);
        }
        cv_work.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    void run_group_fused_1pass(const ExpertGroup& g) noexcept {
        const int H = cur_hidden;
        const int I = cur_inter;
        const int h_blk = H / 32;
        const int i_blk = I / 32;
        const bool use_q8 = (precision == CpuMoePrecision::q8_act && h_blk <= kMaxBlocks && i_blk <= kMaxBlocks);
        // Thread-local stack/L1 buffers for intermediate gate/up & act (~11 KiB per token, stays in L1!).
        float local_gu[4][1408];
        float local_act[4][704];
        const bool stack_ok = (I <= 704);
        std::vector<float> heap_gu, heap_act;
        if (!stack_ok) {
            heap_gu.resize(size_t(g.n_tok) * size_t(2 * I));
            heap_act.resize(size_t(g.n_tok) * size_t(I));
        }
        float* gu_ptrs[4]{};
        float* act_ptrs[4]{};
        float* out_ptrs[4]{};
        for (int t = 0; t < g.n_tok; ++t) {
            gu_ptrs[t] = stack_ok ? local_gu[t] : (heap_gu.data() + size_t(t) * size_t(2 * I));
            act_ptrs[t] = stack_ok ? local_act[t] : (heap_act.data() + size_t(t) * size_t(I));
            out_ptrs[t] = cur_tasks[g.task_idx[t]].output;
        }
        if (use_q8) {
            const Q8ActBlock* qx_ptrs[4]{};
            for (int t = 0; t < g.n_tok; ++t) {
                qx_ptrs[t] = scratch_qx.data() + size_t(g.task_idx[t]) * size_t(h_blk);
            }
            dispatch_q4_0_gemv_multi_q8(g.gate_up_q4, qx_ptrs, gu_ptrs, g.n_tok, 0, 2 * I, h_blk, isa);
            Q8ActBlock local_qact[4][24]; // 704/32 = 22 <= 24
            std::vector<Q8ActBlock> heap_qact;
            const Q8ActBlock* qact_ptrs[4]{};
            if (i_blk > 24) heap_qact.resize(size_t(g.n_tok) * size_t(i_blk));
            for (int t = 0; t < g.n_tok; ++t) {
                for (int r = 0; r < I; ++r) {
                    act_ptrs[t][r] = gelu_tanh_f32(gu_ptrs[t][r]) * gu_ptrs[t][r + I];
                }
                Q8ActBlock* dst = (i_blk <= 24) ? local_qact[t] : (heap_qact.data() + size_t(t) * size_t(i_blk));
                quantize_q8_0(act_ptrs[t], dst, i_blk, isa);
                qact_ptrs[t] = dst;
            }
            dispatch_q4_0_gemv_multi_q8(g.down_q4, qact_ptrs, out_ptrs, g.n_tok, 0, H, i_blk, isa);
        } else {
            const float* in_ptrs[4]{};
            for (int t = 0; t < g.n_tok; ++t) in_ptrs[t] = cur_tasks[g.task_idx[t]].input;
            dispatch_q4_0_gemv_multi_f32(g.gate_up_q4, in_ptrs, gu_ptrs, g.n_tok, 0, 2 * I, H, isa);
            const float* act_c_ptrs[4]{};
            for (int t = 0; t < g.n_tok; ++t) {
                for (int r = 0; r < I; ++r) {
                    act_ptrs[t][r] = gelu_tanh_f32(gu_ptrs[t][r]) * gu_ptrs[t][r + I];
                }
                act_c_ptrs[t] = act_ptrs[t];
            }
            dispatch_q4_0_gemv_multi_f32(g.down_q4, act_c_ptrs, out_ptrs, g.n_tok, 0, H, I, isa);
        }
    }

    void execute_slice(uint32_t tid) noexcept {
        if (row_fn) {
            row_fn(row_context, row_count * tid / n_threads, row_count * (tid + 1u) / n_threads);
            return;
        }
        if (cur_mode == 1) {
            const size_t G = groups.size();
            for (size_t gi = tid; gi < G; gi += n_threads) {
                run_group_fused_1pass(groups[gi]);
            }
            return;
        }

        const int H = cur_hidden;
        const int I = cur_inter;
        const int h_blk = H / 32;
        const int i_blk = I / 32;
        const bool use_q8 = (precision == CpuMoePrecision::q8_act && h_blk <= kMaxBlocks && i_blk <= kMaxBlocks);
        const size_t G = groups.size();

        if (cur_phase == 0) {
            const size_t total_pairs = G * size_t(I);
            const size_t beg = (total_pairs * tid) / n_threads;
            const size_t end = (total_pairs * (tid + 1u)) / n_threads;
            size_t pos = beg;
            while (pos < end) {
                const size_t gi = pos / size_t(I);
                const int r_beg = static_cast<int>(pos % size_t(I));
                const int r_end = static_cast<int>(std::min<size_t>(size_t(I), r_beg + (end - pos)));
                const auto& g = groups[gi];
                if (use_q8) {
                    const Q8ActBlock* qx_ptrs[4]{};
                    float* gu_ptrs[4]{};
                    for (int t = 0; t < g.n_tok; ++t) {
                        const int ti = g.task_idx[t];
                        qx_ptrs[t] = scratch_qx.data() + size_t(ti) * size_t(h_blk);
                        gu_ptrs[t] = scratch_gu.data() + size_t(ti) * size_t(2 * I);
                    }
                    dispatch_q4_0_gemv_multi_q8(g.gate_up_q4, qx_ptrs, gu_ptrs, g.n_tok, r_beg, r_end, h_blk, isa);
                    dispatch_q4_0_gemv_multi_q8(g.gate_up_q4, qx_ptrs, gu_ptrs, g.n_tok, r_beg + I, r_end + I, h_blk, isa);
                    for (int t = 0; t < g.n_tok; ++t) {
                        const int ti = g.task_idx[t];
                        float* gu = gu_ptrs[t];
                        float* act = scratch_act.data() + size_t(ti) * size_t(I);
                        for (int r = r_beg; r < r_end; ++r) {
                            act[r] = gelu_tanh_f32(gu[r]) * gu[r + I];
                        }
                    }
                } else {
                    const float* in_ptrs[4]{};
                    float* gu_ptrs[4]{};
                    for (int t = 0; t < g.n_tok; ++t) {
                        const int ti = g.task_idx[t];
                        in_ptrs[t] = cur_tasks[ti].input;
                        gu_ptrs[t] = scratch_gu.data() + size_t(ti) * size_t(2 * I);
                    }
                    dispatch_q4_0_gemv_multi_f32(g.gate_up_q4, in_ptrs, gu_ptrs, g.n_tok, r_beg, r_end, H, isa);
                    dispatch_q4_0_gemv_multi_f32(g.gate_up_q4, in_ptrs, gu_ptrs, g.n_tok, r_beg + I, r_end + I, H, isa);
                    for (int t = 0; t < g.n_tok; ++t) {
                        const int ti = g.task_idx[t];
                        float* gu = gu_ptrs[t];
                        float* act = scratch_act.data() + size_t(ti) * size_t(I);
                        for (int r = r_beg; r < r_end; ++r) {
                            act[r] = gelu_tanh_f32(gu[r]) * gu[r + I];
                        }
                    }
                }
                pos += size_t(r_end - r_beg);
            }
        } else {
            const size_t total_rows = G * size_t(H);
            const size_t beg = (total_rows * tid) / n_threads;
            const size_t end = (total_rows * (tid + 1u)) / n_threads;
            size_t pos = beg;
            while (pos < end) {
                const size_t gi = pos / size_t(H);
                const int r_beg = static_cast<int>(pos % size_t(H));
                const int r_end = static_cast<int>(std::min<size_t>(size_t(H), r_beg + (end - pos)));
                const auto& g = groups[gi];
                if (use_q8) {
                    const Q8ActBlock* qact_ptrs[4]{};
                    float* out_ptrs[4]{};
                    for (int t = 0; t < g.n_tok; ++t) {
                        const int ti = g.task_idx[t];
                        qact_ptrs[t] = scratch_qact.data() + size_t(ti) * size_t(i_blk);
                        out_ptrs[t] = cur_tasks[ti].output;
                    }
                    dispatch_q4_0_gemv_multi_q8(g.down_q4, qact_ptrs, out_ptrs, g.n_tok, r_beg, r_end, i_blk, isa);
                } else {
                    const float* act_ptrs[4]{};
                    float* out_ptrs[4]{};
                    for (int t = 0; t < g.n_tok; ++t) {
                        const int ti = g.task_idx[t];
                        act_ptrs[t] = scratch_act.data() + size_t(ti) * size_t(I);
                        out_ptrs[t] = cur_tasks[ti].output;
                    }
                    dispatch_q4_0_gemv_multi_f32(g.down_q4, act_ptrs, out_ptrs, g.n_tok, r_beg, r_end, I, isa);
                }
                pos += size_t(r_end - r_beg);
            }
        }
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen_epoch = 0;
        while (true) {
            bool woke = false;
            // Pure lock-free pause spin (~150-300 us on modern x86) with zero syscall/steady_clock overhead.
            for (int sp = 0; sp < 40000; ++sp) {
                if (stop.load(std::memory_order_acquire)) return;
                const uint64_t cur = epoch.load(std::memory_order_acquire);
                if (cur != seen_epoch) {
                    seen_epoch = cur;
                    woke = true;
                    break;
                }
#if defined(__x86_64__)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
            }
            if (!woke) {
                std::unique_lock<std::mutex> lk(mu);
                sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                cv_work.wait(lk, [&]() {
                    return stop.load(std::memory_order_seq_cst) ||
                           epoch.load(std::memory_order_seq_cst) != seen_epoch;
                });
                sleeping_workers.fetch_sub(1, std::memory_order_seq_cst);
                if (stop.load(std::memory_order_seq_cst)) return;
                seen_epoch = epoch.load(std::memory_order_seq_cst);
            }
            execute_slice(tid);
            active_workers.fetch_sub(1, std::memory_order_release);
        }
    }

    void dispatch_and_wait() {
        if (n_threads <= 1u) {
            execute_slice(0);
            return;
        }
        active_workers.store(n_threads - 1u, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lk(mu);
            cv_work.notify_all();
        }
        execute_slice(0);
        while (active_workers.load(std::memory_order_acquire) != 0u) {
#if defined(__x86_64__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
    }

    void run_experts(std::span<const CpuMoeTask> tasks, int hidden_dim, int intermediate_dim) {
        if (tasks.empty()) return;
        if (hidden_dim <= 0 || (hidden_dim % 32) != 0 ||
            intermediate_dim <= 0 || (intermediate_dim % 32) != 0) {
            throw std::invalid_argument("CpuMoePool::run_experts: invalid dims");
        }
        const size_t T = tasks.size();
        const int h_blk = hidden_dim / 32;
        const int i_blk = intermediate_dim / 32;
        const bool use_q8 = (precision == CpuMoePrecision::q8_act && h_blk <= kMaxBlocks && i_blk <= kMaxBlocks);

        // Deduplicate tasks that share the exact same expert weights (B=2..4 decode hits the same cold expert).
        groups.clear();
        groups.reserve(T);
        for (size_t i = 0; i < T; ++i) {
            const auto* gu = static_cast<const unsigned char*>(tasks[i].gate_up_q4);
            const auto* dn = static_cast<const unsigned char*>(tasks[i].down_q4);
            bool merged = false;
            for (auto& g : groups) {
                if (g.gate_up_q4 == gu && g.down_q4 == dn && g.n_tok < 4) {
                    g.task_idx[g.n_tok++] = int(i);
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                ExpertGroup g{};
                g.gate_up_q4 = gu;
                g.down_q4 = dn;
                g.n_tok = 1;
                g.task_idx[0] = int(i);
                groups.push_back(g);
            }
        }

        if (use_q8) {
            const size_t need_qx = T * size_t(h_blk);
            if (scratch_qx.size() < need_qx) scratch_qx.resize(need_qx);
            // Quantize each unique input pointer once!
            for (size_t i = 0; i < T; ++i) {
                int dup_of = -1;
                for (size_t j = 0; j < i; ++j) {
                    if (tasks[j].input == tasks[i].input) {
                        dup_of = int(j);
                        break;
                    }
                }
                if (dup_of >= 0) {
                    std::memcpy(scratch_qx.data() + i * size_t(h_blk),
                                scratch_qx.data() + size_t(dup_of) * size_t(h_blk),
                                size_t(h_blk) * sizeof(Q8ActBlock));
                } else {
                    quantize_q8_0(tasks[i].input, scratch_qx.data() + i * size_t(h_blk), h_blk, isa);
                }
            }
        }

        cur_tasks = tasks.data();
        cur_n_tasks = T;
        cur_hidden = hidden_dim;
        cur_inter = intermediate_dim;

        // Use 1-pass expert-fused mode only when groups divide evenly across n_threads (no tail imbalance);
        // otherwise fine-grained row splitting balances all threads 100% evenly.
        if (n_threads > 1u && groups.size() >= size_t(n_threads) && (groups.size() % size_t(n_threads)) == 0u) {
            cur_mode = 1;
            dispatch_and_wait();
            return;
        }

        const size_t need_gu = T * size_t(2 * intermediate_dim);
        const size_t need_act = T * size_t(intermediate_dim);
        if (scratch_gu.size() < need_gu) scratch_gu.resize(need_gu);
        if (scratch_act.size() < need_act) scratch_act.resize(need_act);

        cur_mode = 0;
        cur_phase = 0;
        dispatch_and_wait();

        if (use_q8) {
            const size_t need_qact = T * size_t(i_blk);
            if (scratch_qact.size() < need_qact) scratch_qact.resize(need_qact);
            for (size_t i = 0; i < T; ++i) {
                quantize_q8_0(scratch_act.data() + i * size_t(intermediate_dim),
                              scratch_qact.data() + i * size_t(i_blk), i_blk, isa);
            }
        }

        cur_phase = 1;
        dispatch_and_wait();
    }
};

CpuMoePool::CpuMoePool(uint32_t num_threads, CpuMoeIsa isa, CpuMoePrecision precision)
    : impl_(std::make_unique<Impl>(num_threads, isa, precision)) {}

CpuMoePool::~CpuMoePool() = default;

uint32_t CpuMoePool::num_threads() const noexcept { return impl_->n_threads; }
CpuMoeIsa CpuMoePool::isa() const noexcept { return impl_->isa; }
CpuMoePrecision CpuMoePool::precision() const noexcept { return impl_->precision; }

void CpuMoePool::run_rows(size_t rows, RowFunction fn, void* context) {
    if (!rows) return;
    impl_->row_fn = fn;
    impl_->row_context = context;
    impl_->row_count = rows;
    impl_->dispatch_and_wait();
    impl_->row_fn = nullptr;
}

void CpuMoePool::run_experts(std::span<const CpuMoeTask> tasks, int hidden_dim, int intermediate_dim) {
    impl_->run_experts(tasks, hidden_dim, intermediate_dim);
}

} // namespace g4
