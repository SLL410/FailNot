#include "g4/image.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>

// Vendored stb_image.h v2.32 (dual MIT / Public Domain, third_party/stb/PROVENANCE.md).
// Restricted strictly to in-memory PNG, JPEG, and BMP decoding with no stdio I/O.
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wtype-limits"
#endif
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace g4 {
namespace {

// Standard FIPS 180-4 SHA-256 (self-contained, zero external dependencies).
class Sha256 {
public:
    void update(const uint8_t* data, size_t len) noexcept {
        total_bytes_ += len;
        size_t i = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        if (i < len) {
            buf_len_ = len - i;
            std::memcpy(buf_, data + i, buf_len_);
        }
    }

    std::array<uint8_t, 32> finalize() noexcept {
        const uint64_t total_bits = total_bytes_ * 8ull;
        buf_[buf_len_++] = 0x80;
        if (buf_len_ > 56) {
            std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
            compress(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
        }
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h_[i] & 0xffu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i + 0]) << 24) |
                   (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) |
                   uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_bytes_ = 0;
};

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

int base64_value(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

std::vector<uint8_t> decode_base64(std::string_view b64, size_t max_decoded_bytes) {
    std::vector<uint8_t> out;
    // Upper bound on decoded size before whitespace stripping.
    const size_t est = (b64.size() / 4) * 3 + 3;
    out.reserve(std::min(est, max_decoded_bytes));

    uint32_t buf = 0;
    int bits = 0;
    bool seen_pad = false;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') {
            seen_pad = true;
            continue;
        }
        if (seen_pad) throw std::invalid_argument("image: invalid base64 data after padding");
        const int v = base64_value(c);
        if (v < 0) throw std::invalid_argument("image: invalid base64 character in data URL");
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= max_decoded_bytes) {
                throw std::invalid_argument("image: decoded image exceeds size limit");
            }
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xffu));
        }
    }
    if (out.empty()) throw std::invalid_argument("image: empty base64 payload");
    return out;
}

// Catmull-Rom / Keys bicubic kernel (a = -0.5, matches Pillow Image.Resampling.BICUBIC).
inline double bicubic_weight(double x) noexcept {
    x = std::fabs(x);
    constexpr double a = -0.5;
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

inline double bilinear_weight(double x) noexcept {
    x = std::fabs(x);
    return x < 1.0 ? (1.0 - x) : 0.0;
}

inline uint8_t clip_u8(int32_t v) noexcept {
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return static_cast<uint8_t>(v);
}

template<class RowFunction>
void run_row_workers(uint32_t rows, unsigned n_threads, const RowFunction& run) {
    if (n_threads <= 1) {
        run(0, rows);
        return;
    }
    const auto boundary = [=](unsigned t) {
        return static_cast<uint32_t>(uint64_t(t) * rows / n_threads);
    };
    std::vector<std::exception_ptr> errors(n_threads - 1);
    {
        std::vector<std::jthread> workers;
        workers.reserve(n_threads - 1);
        unsigned t = 1;
        try {
            for (; t < n_threads; ++t) {
                const uint32_t begin = boundary(t), end = boundary(t + 1);
                workers.emplace_back([&run, &error = errors[t - 1], begin, end] {
                    try {
                        run(begin, end);
                    } catch (...) {
                        error = std::current_exception();
                    }
                });
            }
        } catch (const std::system_error&) {
            // Complete ranges whose workers could not start. Existing workers still own their ranges.
            run(boundary(t), rows);
        }
        run(0, boundary(1));
    }
    for (const auto& error : errors) {
        if (error) std::rethrow_exception(error);
    }
}

// Separable antialiased resampler matching Pillow Image.resize (BICUBIC / BILINEAR)
// to 0-LSB uint8 parity: double-precision filter weights quantized to 22-bit fixed-point
// with rounded uint8 clamping between horizontal and vertical passes.
void resize_rgb_u8(const uint8_t* src, uint32_t src_w, uint32_t src_h,
                   uint32_t dst_w, uint32_t dst_h, bool bicubic,
                   std::vector<uint8_t>& tmp, std::vector<uint8_t>& out,
                   std::vector<int>& bounds, std::vector<int32_t>& weights,
                   uint32_t max_threads = 0) {
    if (src_w == dst_w && src_h == dst_h) {
        const size_t n = size_t(dst_w) * dst_h * 3;
        out.resize(n);
        std::memcpy(out.data(), src, n);
        return;
    }

    constexpr int kPrecisionBits = 22; // 32 - 8 (uint8 pixel) - 2 (headroom)
    constexpr int32_t kHalfBit = 1 << (kPrecisionBits - 1);
    constexpr double kFixedScale = static_cast<double>(1 << kPrecisionBits);

    auto build_taps = [](uint32_t in_n, uint32_t out_n, bool use_bicubic,
                         std::vector<int>& tap_bounds, std::vector<int32_t>& tap_weights) {
        const double scale = static_cast<double>(in_n) / static_cast<double>(out_n);
        const double filter_scale = std::max(1.0, scale);
        const double support = (use_bicubic ? 2.0 : 1.0) * filter_scale;
        const int max_taps = static_cast<int>(std::ceil(support)) * 2 + 1;
        tap_bounds.resize(size_t(out_n) * 2);
        tap_weights.resize(size_t(out_n) * max_taps);
        std::fill(tap_weights.begin(), tap_weights.end(), 0);
        std::vector<double> row_d(static_cast<size_t>(max_taps), 0.0);

        const double inv_fs = 1.0 / filter_scale;
        for (uint32_t o = 0; o < out_n; ++o) {
            const double center = (static_cast<double>(o) + 0.5) * scale;
            int x0 = static_cast<int>(center - support + 0.5);
            if (x0 < 0) x0 = 0;
            int x1 = static_cast<int>(center + support + 0.5);
            if (x1 > static_cast<int>(in_n)) x1 = static_cast<int>(in_n);
            int count = x1 - x0;
            if (count > max_taps) count = max_taps;
            if (count < 0) count = 0;
            tap_bounds[2 * o + 0] = x0;
            tap_bounds[2 * o + 1] = count;

            double sum = 0.0;
            for (int k = 0; k < count; ++k) {
                const double d = ((static_cast<double>(x0 + k) + 0.5) - center) * inv_fs;
                const double w = use_bicubic ? bicubic_weight(d) : bilinear_weight(d);
                row_d[k] = w;
                sum += w;
            }
            int32_t* wrow = &tap_weights[size_t(o) * max_taps];
            if (sum != 0.0) {
                const double inv_sum = 1.0 / sum;
                for (int k = 0; k < count; ++k) {
                    const double norm_w = row_d[k] * inv_sum;
                    wrow[k] = norm_w >= 0.0
                        ? static_cast<int32_t>(std::floor(0.5 + norm_w * kFixedScale))
                        : static_cast<int32_t>(std::ceil(-0.5 + norm_w * kFixedScale));
                }
            } else if (count > 0) {
                wrow[0] = 1 << kPrecisionBits;
            }
        }
        return max_taps;
    };

    auto parallel_for_rows = [max_threads](uint32_t total_rows, size_t work_metric, auto&& fn) {
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned cap = (max_threads > 0u) ? std::min<unsigned>(max_threads, std::max<unsigned>(hw, 1u))
                                                : std::min<unsigned>(std::max<unsigned>(hw, 1u), 8u);
        const unsigned n_threads = (work_metric >= 262144u && cap > 1u && total_rows >= 32u)
                                       ? std::min<unsigned>(cap, total_rows / 16u)
                                       : 1u;
        run_row_workers(total_rows, n_threads, fn);
    };

    // Pass 1: horizontal resize [src_h, src_w, 3] -> [src_h, dst_w, 3] (uint8)
    const int h_max_taps = build_taps(src_w, dst_w, bicubic, bounds, weights);

    tmp.resize(size_t(src_h) * dst_w * 3);
    parallel_for_rows(src_h, size_t(src_h) * dst_w, [&](uint32_t y_beg, uint32_t y_end) {
        for (uint32_t y = y_beg; y < y_end; ++y) {
            const uint8_t* srow = src + size_t(y) * src_w * 3;
            uint8_t* drow = tmp.data() + size_t(y) * dst_w * 3;
            for (uint32_t x = 0; x < dst_w; ++x) {
                const int x0 = bounds[2 * x + 0];
                const int cnt = bounds[2 * x + 1];
                const int32_t* wrow = &weights[size_t(x) * h_max_taps];
                int32_t r = kHalfBit, g = kHalfBit, b = kHalfBit;
                for (int k = 0; k < cnt; ++k) {
                    const int32_t w = wrow[k];
                    const uint8_t* p = srow + size_t(x0 + k) * 3;
                    r += static_cast<int32_t>(p[0]) * w;
                    g += static_cast<int32_t>(p[1]) * w;
                    b += static_cast<int32_t>(p[2]) * w;
                }
                drow[3 * x + 0] = clip_u8(r >> kPrecisionBits);
                drow[3 * x + 1] = clip_u8(g >> kPrecisionBits);
                drow[3 * x + 2] = clip_u8(b >> kPrecisionBits);
            }
        }
    });

    // Pass 2: vertical resize [src_h, dst_w, 3] -> [dst_h, dst_w, 3] (uint8)
    const int v_max_taps = build_taps(src_h, dst_h, bicubic, bounds, weights);

    out.resize(size_t(dst_h) * dst_w * 3);
    parallel_for_rows(dst_h, size_t(dst_h) * dst_w, [&](uint32_t y_beg, uint32_t y_end) {
        std::vector<int32_t> acc(size_t(dst_w) * 3);
        for (uint32_t y = y_beg; y < y_end; ++y) {
            const int y0 = bounds[2 * y + 0];
            const int cnt = bounds[2 * y + 1];
            const int32_t* wrow = &weights[size_t(y) * v_max_taps];
            std::fill(acc.begin(), acc.end(), kHalfBit);
            for (int k = 0; k < cnt; ++k) {
                const int32_t w = wrow[k];
                const uint8_t* srow = tmp.data() + size_t(y0 + k) * dst_w * 3;
                for (size_t i = 0; i < acc.size(); ++i) {
                    acc[i] += static_cast<int32_t>(srow[i]) * w;
                }
            }
            uint8_t* drow = out.data() + size_t(y) * dst_w * 3;
            for (size_t i = 0; i < acc.size(); ++i) {
                drow[i] = clip_u8(acc[i] >> kPrecisionBits);
            }
        }
    });
}

void patchify_resized_u8_into(const std::vector<uint8_t>& resized,
                              const ImageGeometry& geom,
                              const ImagePreprocessOptions& opts,
                              float* dst_patches,
                              int32_t* dst_pos_x,
                              int32_t* dst_pos_y) {
    const uint32_t P = opts.patch_size;
    const uint32_t plane_elems = P * P;
    const uint32_t patch_dim = 3 * plane_elems;

    const float inv_std[3] = {
        1.0f / opts.std_dev[0],
        1.0f / opts.std_dev[1],
        1.0f / opts.std_dev[2]
    };

    auto run_patch_rows = [&](uint32_t gy_beg, uint32_t gy_end) {
        for (uint32_t gy = gy_beg; gy < gy_end; ++gy) {
            for (uint32_t gx = 0; gx < geom.grid_w; ++gx) {
                const size_t patch_idx = size_t(gy) * geom.grid_w + gx;
                dst_pos_x[patch_idx] = static_cast<int32_t>(gx);
                dst_pos_y[patch_idx] = static_cast<int32_t>(gy);
                float* dst_r = dst_patches + patch_idx * patch_dim;
                float* dst_g = dst_r + plane_elems;
                float* dst_b = dst_g + plane_elems;
                for (uint32_t py = 0; py < P; ++py) {
                    const uint32_t img_y = gy * P + py;
                    const uint8_t* src_row = resized.data() + (size_t(img_y) * geom.resized_width + gx * P) * 3;
                    const size_t row_off = size_t(py) * P;
                    for (uint32_t px = 0; px < P; ++px) {
                        const float r0 = (static_cast<float>(src_row[3 * px + 0]) * opts.rescale_factor - opts.mean[0]) * inv_std[0];
                        const float g0 = (static_cast<float>(src_row[3 * px + 1]) * opts.rescale_factor - opts.mean[1]) * inv_std[1];
                        const float b0 = (static_cast<float>(src_row[3 * px + 2]) * opts.rescale_factor - opts.mean[2]) * inv_std[2];
                        // Gemma 4 patch pixel range: 2.0 * v - 1.0 maps [0, 1] -> [-1, 1].
                        dst_r[row_off + px] = 2.0f * r0 - 1.0f;
                        dst_g[row_off + px] = 2.0f * g0 - 1.0f;
                        dst_b[row_off + px] = 2.0f * b0 - 1.0f;
                    }
                }
            }
        }
    };
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned cap = (opts.max_threads > 0u) ? std::min<unsigned>(opts.max_threads, std::max<unsigned>(hw, 1u))
                                                 : std::min<unsigned>(std::max<unsigned>(hw, 1u), 8u);
    const unsigned n_threads = (geom.patch_count >= 1024u && cap > 1u && geom.grid_h >= 16u)
                                   ? std::min<unsigned>(cap, geom.grid_h / 4u)
                                   : 1u;
    run_row_workers(geom.grid_h, n_threads, run_patch_rows);
}

void patchify_resized_u8(const std::vector<uint8_t>& resized,
                         const ImageGeometry& geom,
                         const ImageHash& hash,
                         const ImagePreprocessOptions& opts,
                         ImagePreprocessScratch& out) {
    const uint32_t P = opts.patch_size;
    const uint32_t patch_dim = 3u * P * P;
    out.geometry = geom;
    out.content_hash = hash;
    out.patch_size = P;
    out.patches.resize(size_t(geom.patch_count) * patch_dim);
    out.pos_x.resize(geom.patch_count);
    out.pos_y.resize(geom.patch_count);
    patchify_resized_u8_into(resized, geom, opts, out.patches.data(), out.pos_x.data(), out.pos_y.data());
}

// Qwen4-VL patchification: normalizes via (px * rescale_factor - mean) / std and packs
// patches in spatial-merge block order (ty, tx, dy, dx) so contiguous 2x2 patch tuples
// map directly to merged cells with zero device transpose/gather.
void patchify_qwen4_resized_u8_into(const std::vector<uint8_t>& resized,
                                    const ImageGeometry& geom,
                                    const ImagePreprocessOptions& opts,
                                    float* dst_patches,
                                    int32_t* dst_pos_x,
                                    int32_t* dst_pos_y) {
    const uint32_t P = opts.patch_size;
    const uint32_t sm = opts.pooling_kernel;
    if (sm == 0 || (geom.grid_w % sm) != 0 || (geom.grid_h % sm) != 0) {
        throw std::invalid_argument("image: Qwen4 grid dimensions must be divisible by spatial_merge");
    }
    if (!(opts.std_dev[0] > 0.0f) || !(opts.std_dev[1] > 0.0f) || !(opts.std_dev[2] > 0.0f)) {
        throw std::invalid_argument("image: Qwen4 std_dev must be positive");
    }
    const uint32_t nx = geom.grid_w / sm;
    const uint32_t ny = geom.grid_h / sm;
    const uint32_t plane_elems = P * P;
    const uint32_t patch_dim = 3u * plane_elems;

    const float inv_std[3] = {
        1.0f / opts.std_dev[0],
        1.0f / opts.std_dev[1],
        1.0f / opts.std_dev[2]
    };

    auto run_block_rows = [&](uint32_t ty_beg, uint32_t ty_end) {
        for (uint32_t ty = ty_beg; ty < ty_end; ++ty) {
            for (uint32_t tx = 0; tx < nx; ++tx) {
                for (uint32_t dy = 0; dy < sm; ++dy) {
                    const uint32_t gy = ty * sm + dy;
                    for (uint32_t dx = 0; dx < sm; ++dx) {
                        const uint32_t gx = tx * sm + dx;
                        const size_t patch_idx =
                            ((size_t(ty) * nx + tx) * sm + dy) * sm + dx;
                        dst_pos_x[patch_idx] = static_cast<int32_t>(gx);
                        dst_pos_y[patch_idx] = static_cast<int32_t>(gy);
                        float* dst_r = dst_patches + patch_idx * patch_dim;
                        float* dst_g = dst_r + plane_elems;
                        float* dst_b = dst_g + plane_elems;
                        for (uint32_t py = 0; py < P; ++py) {
                            const uint32_t img_y = gy * P + py;
                            const uint8_t* src_row =
                                resized.data() + (size_t(img_y) * geom.resized_width + gx * P) * 3;
                            const size_t row_off = size_t(py) * P;
                            for (uint32_t px = 0; px < P; ++px) {
                                dst_r[row_off + px] =
                                    (static_cast<float>(src_row[3 * px + 0]) * opts.rescale_factor - opts.mean[0]) * inv_std[0];
                                dst_g[row_off + px] =
                                    (static_cast<float>(src_row[3 * px + 1]) * opts.rescale_factor - opts.mean[1]) * inv_std[1];
                                dst_b[row_off + px] =
                                    (static_cast<float>(src_row[3 * px + 2]) * opts.rescale_factor - opts.mean[2]) * inv_std[2];
                            }
                        }
                    }
                }
            }
        }
    };
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned cap = (opts.max_threads > 0u) ? std::min<unsigned>(opts.max_threads, std::max<unsigned>(hw, 1u))
                                                 : std::min<unsigned>(std::max<unsigned>(hw, 1u), 8u);
    const unsigned n_threads = (geom.patch_count >= 1024u && cap > 1u && ny >= 8u)
                                   ? std::min<unsigned>(cap, ny / 2u)
                                   : 1u;
    run_row_workers(ny, n_threads, run_block_rows);
}

void patchify_qwen4_resized_u8(const std::vector<uint8_t>& resized,
                               const ImageGeometry& geom,
                               const ImageHash& hash,
                               const ImagePreprocessOptions& opts,
                               ImagePreprocessScratch& out) {
    const uint32_t P = opts.patch_size;
    const uint32_t patch_dim = 3u * P * P;
    out.geometry = geom;
    out.content_hash = hash;
    out.patch_size = P;
    out.patches.resize(size_t(geom.patch_count) * patch_dim);
    out.pos_x.resize(geom.patch_count);
    out.pos_y.resize(geom.patch_count);
    patchify_qwen4_resized_u8_into(resized, geom, opts, out.patches.data(), out.pos_x.data(), out.pos_y.data());
}

} // namespace

std::string ImageHash::to_hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    uint64_t a = hi, b = lo;
    for (int i = 0; i < 16; ++i) {
        out[15 - i] = kHex[a & 0xfu];
        a >>= 4;
        out[31 - i] = kHex[b & 0xfu];
        b >>= 4;
    }
    return out;
}

bool is_valid_vision_max_tokens(uint32_t n) noexcept {
    return n == 70 || n == 140 || n == 280 || n == 560 || n == 1120;
}

ImageHash compute_image_hash(std::span<const uint8_t> bytes) noexcept {
    Sha256 h;
    if (!bytes.empty()) h.update(bytes.data(), bytes.size());
    const auto digest = h.finalize();
    ImageHash res;
    for (int i = 0; i < 8; ++i) {
        res.hi = (res.hi << 8) | digest[i];
        res.lo = (res.lo << 8) | digest[8 + i];
    }
    return res;
}

std::vector<uint8_t> decode_data_url_image(std::string_view url, const ImageLimits& limits) {
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        throw std::invalid_argument("image: remote HTTP/HTTPS image URLs are not supported; pass a base64 data:image/... URL");
    }
    constexpr std::string_view kPrefix = "data:";
    if (url.rfind(kPrefix, 0) != 0) {
        throw std::invalid_argument("image: expected data:image/...;base64,... URL");
    }
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos) {
        throw std::invalid_argument("image: malformed data URL (missing comma)");
    }
    const std::string header = to_lower_ascii(url.substr(kPrefix.size(), comma - kPrefix.size()));
    const size_t semi = header.find(';');
    if (semi == std::string::npos) {
        throw std::invalid_argument("image: data URL must specify ;base64 encoding");
    }
    const std::string mime = header.substr(0, semi);
    const std::string params = header.substr(semi + 1);
    if (params.find("base64") == std::string::npos) {
        throw std::invalid_argument("image: data URL must use base64 encoding");
    }
    if (mime != "image/png" && mime != "image/jpeg" && mime != "image/jpg" &&
        mime != "image/bmp" && mime != "image/x-ms-bmp") {
        throw std::invalid_argument("image: unsupported MIME type (only PNG, JPEG, BMP are supported): " + mime);
    }
    const std::string_view payload = url.substr(comma + 1);
    // Quick upper-bound check before allocating.
    if (payload.size() > (limits.max_encoded_bytes / 3 + 4) * 4 + 65536) {
        throw std::invalid_argument("image: base64 payload exceeds encoded image size limit");
    }
    return decode_base64(payload, limits.max_encoded_bytes);
}

std::vector<uint8_t> load_image_file_bytes(const std::string& path, const ImageLimits& limits) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("image: cannot open file: " + path);
    const std::streamoff sz = in.tellg();
    if (sz <= 0) throw std::runtime_error("image: empty or unreadable file: " + path);
    if (static_cast<uint64_t>(sz) > limits.max_encoded_bytes) {
        throw std::invalid_argument("image: file exceeds encoded image size limit: " + path);
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("image: failed reading file: " + path);
    }
    return buf;
}

ImageInfo probe_image_bytes(std::span<const uint8_t> encoded_bytes, const ImageLimits& limits) {
    if (encoded_bytes.empty()) {
        throw std::invalid_argument("image: empty image buffer");
    }
    if (encoded_bytes.size() > limits.max_encoded_bytes ||
        encoded_bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("image: encoded image exceeds size limit");
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(encoded_bytes.data(), static_cast<int>(encoded_bytes.size()), &w, &h, &comp)) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("image: unsupported or corrupt PNG/JPEG/BMP header: ") +
                                    (reason ? reason : "unknown error"));
    }
    if (w <= 0 || h <= 0) {
        throw std::invalid_argument("image: invalid zero/negative image dimensions");
    }
    if (static_cast<uint32_t>(w) > limits.max_dimension || static_cast<uint32_t>(h) > limits.max_dimension) {
        throw std::invalid_argument("image: image dimension exceeds safety cap");
    }
    if (static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > limits.max_pixels) {
        throw std::invalid_argument("image: image pixel count exceeds safety cap");
    }
    ImageInfo info;
    info.width = static_cast<uint32_t>(w);
    info.height = static_cast<uint32_t>(h);
    info.channels = static_cast<uint32_t>(comp);
    info.content_hash = compute_image_hash(encoded_bytes);
    return info;
}

ImageGeometry compute_gemma4_image_geometry(uint32_t width, uint32_t height,
                                            uint32_t max_soft_tokens,
                                            uint32_t patch_size,
                                            uint32_t pooling_kernel) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("image: width and height must be positive");
    }
    if (!is_valid_vision_max_tokens(max_soft_tokens)) {
        throw std::invalid_argument("image: vision_max_tokens must be one of 70, 140, 280, 560, 1120");
    }
    if (patch_size == 0 || pooling_kernel == 0) {
        throw std::invalid_argument("image: invalid patch_size or pooling_kernel");
    }

    // Exact HuggingFace Gemma 4 get_aspect_ratio_preserving_size(H, W):
    // Both target height and width must be divisible by side_mult = patch_size * pooling_kernel (48).
    // Maximum raw patches = max_soft_tokens * pooling_kernel^2 (e.g. 280 * 9 = 2520).
    const uint32_t side_mult = patch_size * pooling_kernel;
    const uint64_t max_patches = uint64_t(max_soft_tokens) * pooling_kernel * pooling_kernel;
    const double target_px = static_cast<double>(max_patches) * double(patch_size) * double(patch_size);
    const double orig_px = static_cast<double>(width) * static_cast<double>(height);
    const double factor = std::sqrt(target_px / orig_px);

    const double ideal_h = static_cast<double>(height) * factor;
    const double ideal_w = static_cast<double>(width) * factor;

    uint32_t target_h = static_cast<uint32_t>(std::floor(ideal_h / side_mult)) * side_mult;
    uint32_t target_w = static_cast<uint32_t>(std::floor(ideal_w / side_mult)) * side_mult;

    // Exact HF extreme-aspect-ratio rule:
    if (target_h == 0 && target_w == 0) {
        throw std::invalid_argument("image: aspect ratio cannot be resized to a valid Gemma 4 grid");
    }
    const uint32_t max_side = max_soft_tokens * side_mult;
    if (target_h == 0) {
        target_h = side_mult;
        const uint32_t ratio = std::max<uint32_t>(1u, width / height);
        target_w = std::min<uint32_t>(ratio * side_mult, max_side);
    } else if (target_w == 0) {
        target_w = side_mult;
        const uint32_t ratio = std::max<uint32_t>(1u, height / width);
        target_h = std::min<uint32_t>(ratio * side_mult, max_side);
    }

    // Defensive cap: ensure soft_token_count <= max_soft_tokens.
    uint32_t units_h = target_h / side_mult;
    uint32_t units_w = target_w / side_mult;
    while (uint64_t(units_h) * uint64_t(units_w) > max_soft_tokens) {
        if (units_h >= units_w && units_h > 1) --units_h;
        else if (units_w > 1) --units_w;
        else break;
    }
    target_h = units_h * side_mult;
    target_w = units_w * side_mult;

    ImageGeometry geom;
    geom.orig_width = width;
    geom.orig_height = height;
    geom.resized_width = target_w;
    geom.resized_height = target_h;
    geom.grid_w = target_w / patch_size;
    geom.grid_h = target_h / patch_size;
    geom.patch_count = geom.grid_w * geom.grid_h;
    geom.soft_token_count = units_w * units_h;
    return geom;
}

void preprocess_gemma4_image(std::span<const uint8_t> encoded_bytes,
                             const ImagePreprocessOptions& opts,
                             const ImageLimits& limits,
                             ImagePreprocessScratch* scratch) {
    if (!scratch) {
        throw std::invalid_argument("image: scratch must not be null");
    }
    // Enforce header caps & compute content hash BEFORE allocating any pixel buffer.
    const ImageInfo info = probe_image_bytes(encoded_bytes, limits);
    const ImageGeometry geom = compute_gemma4_image_geometry(
        info.width, info.height, opts.max_soft_tokens, opts.patch_size, opts.pooling_kernel);

    struct StbiDeleter {
        void operator()(stbi_uc* p) const noexcept {
            if (p) stbi_image_free(p);
        }
    };
    int w = 0, h = 0, comp = 0;
    std::unique_ptr<stbi_uc, StbiDeleter> pixels(
        stbi_load_from_memory(encoded_bytes.data(), static_cast<int>(encoded_bytes.size()), &w, &h, &comp, 3));
    if (!pixels || w <= 0 || h <= 0) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("image: failed to decode PNG/JPEG/BMP: ") +
                                    (reason ? reason : "unknown error"));
    }

    // Resize to Gemma 4 target dimensions using reusable scratch, then immediately free raw RGB pixels!
    resize_rgb_u8(
        pixels.get(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
        geom.resized_width, geom.resized_height, opts.bicubic,
        scratch->resize_tmp, scratch->resized_rgb, scratch->tap_bounds, scratch->tap_weights,
        opts.max_threads);
    pixels.reset(); // Release CPU pixel buffer immediately.

    patchify_resized_u8(scratch->resized_rgb, geom, info.content_hash, opts, *scratch);
}

PreprocessedImage preprocess_gemma4_image(std::span<const uint8_t> encoded_bytes,
                                          const ImagePreprocessOptions& opts,
                                          const ImageLimits& limits) {
    ImagePreprocessScratch local;
    preprocess_gemma4_image(encoded_bytes, opts, limits, &local);
    PreprocessedImage out;
    out.geometry = local.geometry;
    out.content_hash = local.content_hash;
    out.patch_size = local.patch_size;
    out.patches = std::move(local.patches);
    out.pos_x = std::move(local.pos_x);
    out.pos_y = std::move(local.pos_y);
    return out;
}

void preprocess_gemma4_rgb(std::span<const uint8_t> rgb_pixels,
                           uint32_t width, uint32_t height,
                           const ImagePreprocessOptions& opts,
                           const ImageLimits& limits,
                           ImagePreprocessScratch* scratch) {
    if (!scratch) {
        throw std::invalid_argument("image: scratch must not be null");
    }
    if (width == 0 || height == 0 || width > limits.max_dimension || height > limits.max_dimension ||
        uint64_t(width) * uint64_t(height) > limits.max_pixels) {
        throw std::invalid_argument("image: synthetic RGB dimensions out of bounds");
    }
    const size_t expected = size_t(width) * height * 3;
    if (rgb_pixels.size() != expected) {
        throw std::invalid_argument("image: RGB buffer size mismatch");
    }
    const ImageHash hash = compute_image_hash(rgb_pixels);
    const ImageGeometry geom = compute_gemma4_image_geometry(
        width, height, opts.max_soft_tokens, opts.patch_size, opts.pooling_kernel);
    resize_rgb_u8(
        rgb_pixels.data(), width, height, geom.resized_width, geom.resized_height, opts.bicubic,
        scratch->resize_tmp, scratch->resized_rgb, scratch->tap_bounds, scratch->tap_weights,
        opts.max_threads);
    patchify_resized_u8(scratch->resized_rgb, geom, hash, opts, *scratch);
}

PreprocessedImage preprocess_gemma4_rgb(std::span<const uint8_t> rgb_pixels,
                                        uint32_t width, uint32_t height,
                                        const ImagePreprocessOptions& opts,
                                        const ImageLimits& limits) {
    ImagePreprocessScratch local;
    preprocess_gemma4_rgb(rgb_pixels, width, height, opts, limits, &local);
    PreprocessedImage out;
    out.geometry = local.geometry;
    out.content_hash = local.content_hash;
    out.patch_size = local.patch_size;
    out.patches = std::move(local.patches);
    out.pos_x = std::move(local.pos_x);
    out.pos_y = std::move(local.pos_y);
    return out;
}

void preprocess_gemma4_images_parallel(std::span<const std::span<const uint8_t>> encoded_images,
                                       const ImagePreprocessOptions& opts,
                                       const ImageLimits& limits,
                                       PackedImageBatch& out,
                                       size_t max_in_flight_decode_bytes) {
    const size_t B = encoded_images.size();
    out.geometries.resize(B);
    out.hashes.resize(B);
    out.patch_offsets.resize(B);
    out.patch_size = opts.patch_size;
    if (B == 0) {
        out.patches.clear();
        out.pos_x.clear();
        out.pos_y.clear();
        return;
    }

    std::vector<size_t> decode_bytes(B, 0);
    uint64_t total_patches = 0;
    for (size_t i = 0; i < B; ++i) {
        const ImageInfo info = probe_image_bytes(encoded_images[i], limits);
        const ImageGeometry geom = compute_gemma4_image_geometry(
            info.width, info.height, opts.max_soft_tokens, opts.patch_size, opts.pooling_kernel);
        out.geometries[i] = geom;
        out.hashes[i] = info.content_hash;
        out.patch_offsets[i] = static_cast<uint32_t>(total_patches);
        total_patches += geom.patch_count;
        decode_bytes[i] = size_t(info.width) * size_t(info.height) * 3u;
    }

    const uint32_t patch_dim = 3u * opts.patch_size * opts.patch_size;
    out.patches.resize(size_t(total_patches) * patch_dim);
    out.pos_x.resize(size_t(total_patches));
    out.pos_y.resize(size_t(total_patches));

    struct StbiDeleter {
        void operator()(stbi_uc* p) const noexcept {
            if (p) stbi_image_free(p);
        }
    };

    const unsigned hw = std::max<unsigned>(1u, std::thread::hardware_concurrency());
    const unsigned thread_cap = (opts.max_threads > 0u)
        ? std::min<unsigned>(opts.max_threads, hw)
        : std::min<unsigned>(hw, 8u);
    const unsigned workers = static_cast<unsigned>(std::min<size_t>(B, thread_cap));

    if (workers <= 1u) {
        out.peak_inflight_rgb_bytes = 0;
        std::vector<uint8_t> resize_tmp, resized_rgb;
        std::vector<int> tap_bounds;
        std::vector<int32_t> tap_weights;
        for (size_t i = 0; i < B; ++i) {
            out.peak_inflight_rgb_bytes = std::max<uint64_t>(out.peak_inflight_rgb_bytes, decode_bytes[i]);
            int w = 0, h = 0, comp = 0;
            std::unique_ptr<stbi_uc, StbiDeleter> pixels(
                stbi_load_from_memory(encoded_images[i].data(),
                                      static_cast<int>(encoded_images[i].size()), &w, &h, &comp, 3));
            if (!pixels || w <= 0 || h <= 0) {
                const char* reason = stbi_failure_reason();
                throw std::invalid_argument(std::string("image: failed to decode PNG/JPEG/BMP: ") +
                                            (reason ? reason : "unknown error"));
            }
            const auto& geom = out.geometries[i];
            resize_rgb_u8(pixels.get(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                          geom.resized_width, geom.resized_height, opts.bicubic,
                          resize_tmp, resized_rgb, tap_bounds, tap_weights, opts.max_threads);
            pixels.reset();
            const uint32_t off = out.patch_offsets[i];
            patchify_resized_u8_into(resized_rgb, geom, opts,
                                     out.patches.data() + size_t(off) * patch_dim,
                                     out.pos_x.data() + off, out.pos_y.data() + off);
        }
        return;
    }

    // Multi-image parallel decode: disable inner nested threading and enforce an in-flight RGB
    // byte semaphore so large (e.g. 64 MP = ~183 MiB) images serialize instead of spiking RSS.
    ImagePreprocessOptions inner_opts = opts;
    inner_opts.max_threads = 1;

    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr first_err;

    std::mutex mem_mu;
    std::condition_variable mem_cv;
    size_t in_flight_bytes = 0;
    size_t peak_in_flight_bytes = 0;
    const size_t byte_budget = std::max<size_t>(max_in_flight_decode_bytes, size_t(1));

    auto worker_fn = [&]() {
        std::vector<uint8_t> resize_tmp, resized_rgb;
        std::vector<int> tap_bounds;
        std::vector<int32_t> tap_weights;
        while (true) {
            if (failed.load(std::memory_order_relaxed)) return;
            const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= B) return;
            try {
                const size_t need = decode_bytes[i];
                {
                    std::unique_lock<std::mutex> lk(mem_mu);
                    mem_cv.wait(lk, [&]() {
                        return failed.load(std::memory_order_relaxed) ||
                               in_flight_bytes == 0 ||
                               in_flight_bytes + need <= byte_budget;
                    });
                    if (failed.load(std::memory_order_relaxed)) return;
                    in_flight_bytes += need;
                    if (in_flight_bytes > peak_in_flight_bytes) peak_in_flight_bytes = in_flight_bytes;
                }
                struct ByteReleaser {
                    std::mutex& mu;
                    std::condition_variable& cv;
                    size_t& cur;
                    size_t amount;
                    bool active = true;
                    void release() noexcept {
                        if (!active) return;
                        active = false;
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            cur -= amount;
                        }
                        cv.notify_all();
                    }
                    ~ByteReleaser() { release(); }
                } byte_guard{mem_mu, mem_cv, in_flight_bytes, need};

                int w = 0, h = 0, comp = 0;
                std::unique_ptr<stbi_uc, StbiDeleter> pixels(
                    stbi_load_from_memory(encoded_images[i].data(),
                                          static_cast<int>(encoded_images[i].size()), &w, &h, &comp, 3));
                if (!pixels || w <= 0 || h <= 0) {
                    const char* reason = stbi_failure_reason();
                    throw std::invalid_argument(std::string("image: failed to decode PNG/JPEG/BMP: ") +
                                                (reason ? reason : "unknown error"));
                }
                const auto& geom = out.geometries[i];
                resize_rgb_u8(pixels.get(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                              geom.resized_width, geom.resized_height, inner_opts.bicubic,
                              resize_tmp, resized_rgb, tap_bounds, tap_weights, 1u);
                pixels.reset();
                byte_guard.release();

                const uint32_t off = out.patch_offsets[i];
                patchify_resized_u8_into(resized_rgb, geom, inner_opts,
                                         out.patches.data() + size_t(off) * patch_dim,
                                         out.pos_x.data() + off, out.pos_y.data() + off);
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
                mem_cv.notify_all();
                return;
            }
        }
    };

    {
        std::vector<std::jthread> pool;
        pool.reserve(workers - 1u);
        for (unsigned t = 1u; t < workers; ++t) {
            try {
                pool.emplace_back(worker_fn);
            } catch (const std::system_error&) {
                break;
            }
        }
        worker_fn();
    }
    out.peak_inflight_rgb_bytes = peak_in_flight_bytes;
    if (first_err) std::rethrow_exception(first_err);
}

ImageGeometry compute_qwen4_image_geometry(uint32_t width, uint32_t height,
                                           uint32_t max_soft_tokens,
                                           uint32_t patch_size,
                                           uint32_t spatial_merge,
                                           uint32_t min_soft_tokens) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("image: width and height must be positive");
    }
    if (patch_size == 0 || spatial_merge == 0 || max_soft_tokens == 0) {
        throw std::invalid_argument("image: invalid Qwen4 patch_size, spatial_merge, or max_soft_tokens");
    }
    const uint64_t hi = std::max<uint64_t>(width, height);
    const uint64_t lo = std::min<uint64_t>(width, height);
    if (hi > 200ull * lo) {
        throw std::invalid_argument("image: aspect ratio exceeds 200:1 limit for Qwen4 smart_resize");
    }
    const uint64_t factor64 = uint64_t(patch_size) * uint64_t(spatial_merge);
    if (factor64 == 0 || factor64 > 4096ull) {
        throw std::invalid_argument("image: invalid Qwen4 resize factor");
    }
    const uint32_t factor = static_cast<uint32_t>(factor64);
    const double factor_d = static_cast<double>(factor);
    const uint32_t eff_min_soft = std::max<uint32_t>(1u, std::min<uint32_t>(min_soft_tokens, max_soft_tokens));
    const uint64_t min_pixels = uint64_t(eff_min_soft) * factor64 * factor64;
    const uint64_t max_pixels = uint64_t(max_soft_tokens) * factor64 * factor64;

    const double h_d = static_cast<double>(height);
    const double w_d = static_cast<double>(width);

    // IEEE double round-half-to-even via std::nearbyint (under default FE_TONEAREST).
    double h_bar = std::nearbyint(h_d / factor_d) * factor_d;
    double w_bar = std::nearbyint(w_d / factor_d) * factor_d;

    if (h_bar * w_bar > static_cast<double>(max_pixels)) {
        const double beta = std::sqrt((h_d * w_d) / static_cast<double>(max_pixels));
        h_bar = std::floor(h_d / beta / factor_d) * factor_d;
        w_bar = std::floor(w_d / beta / factor_d) * factor_d;
    } else if (h_bar * w_bar < static_cast<double>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (h_d * w_d));
        h_bar = std::ceil(h_d * beta / factor_d) * factor_d;
        w_bar = std::ceil(w_d * beta / factor_d) * factor_d;
    }

    uint32_t resized_w = static_cast<uint32_t>(std::max(factor_d, w_bar));
    uint32_t resized_h = static_cast<uint32_t>(std::max(factor_d, h_bar));

    // Spec Fix #4: Post-clamp soft-token budget enforcement.
    // Clamping a thin dimension up to `factor` can cause nx * ny > max_soft_tokens
    // (e.g., 16384x82 @ max_soft_tokens=16 clamps 1792x0 -> 1792x32 = 56 > 16).
    uint32_t nx = std::max<uint32_t>(1u, resized_w / factor);
    uint32_t ny = std::max<uint32_t>(1u, resized_h / factor);
    if (uint64_t(nx) * uint64_t(ny) > uint64_t(max_soft_tokens)) {
        if (nx >= ny) {
            nx = std::max<uint32_t>(1u, max_soft_tokens / ny);
            if (uint64_t(nx) * uint64_t(ny) > uint64_t(max_soft_tokens)) {
                ny = std::max<uint32_t>(1u, max_soft_tokens / nx);
            }
        } else {
            ny = std::max<uint32_t>(1u, max_soft_tokens / nx);
            if (uint64_t(nx) * uint64_t(ny) > uint64_t(max_soft_tokens)) {
                nx = std::max<uint32_t>(1u, max_soft_tokens / ny);
            }
        }
        resized_w = nx * factor;
        resized_h = ny * factor;
    }

    ImageGeometry geom;
    geom.orig_width = width;
    geom.orig_height = height;
    geom.resized_width = resized_w;
    geom.resized_height = resized_h;
    geom.grid_w = nx * spatial_merge;
    geom.grid_h = ny * spatial_merge;
    geom.patch_count = geom.grid_w * geom.grid_h;
    geom.soft_token_count = nx * ny;
    return geom;
}

void preprocess_qwen4_image(std::span<const uint8_t> encoded_bytes,
                            const ImagePreprocessOptions& opts,
                            const ImageLimits& limits,
                            ImagePreprocessScratch* scratch) {
    if (!scratch) {
        throw std::invalid_argument("image: scratch must not be null");
    }
    const ImageInfo info = probe_image_bytes(encoded_bytes, limits);
    const ImageGeometry geom = compute_qwen4_image_geometry(
        info.width, info.height, opts.max_soft_tokens, opts.patch_size, opts.pooling_kernel);

    struct StbiDeleter {
        void operator()(stbi_uc* p) const noexcept {
            if (p) stbi_image_free(p);
        }
    };
    int w = 0, h = 0, comp = 0;
    std::unique_ptr<stbi_uc, StbiDeleter> pixels(
        stbi_load_from_memory(encoded_bytes.data(), static_cast<int>(encoded_bytes.size()), &w, &h, &comp, 3));
    if (!pixels || w <= 0 || h <= 0) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("image: failed to decode PNG/JPEG/BMP: ") +
                                    (reason ? reason : "unknown error"));
    }

    resize_rgb_u8(
        pixels.get(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
        geom.resized_width, geom.resized_height, opts.bicubic,
        scratch->resize_tmp, scratch->resized_rgb, scratch->tap_bounds, scratch->tap_weights,
        opts.max_threads);
    pixels.reset();

    patchify_qwen4_resized_u8(scratch->resized_rgb, geom, info.content_hash, opts, *scratch);
}

PreprocessedImage preprocess_qwen4_image(std::span<const uint8_t> encoded_bytes,
                                         const ImagePreprocessOptions& opts,
                                         const ImageLimits& limits) {
    ImagePreprocessScratch local;
    preprocess_qwen4_image(encoded_bytes, opts, limits, &local);
    PreprocessedImage out;
    out.geometry = local.geometry;
    out.content_hash = local.content_hash;
    out.patch_size = local.patch_size;
    out.patches = std::move(local.patches);
    out.pos_x = std::move(local.pos_x);
    out.pos_y = std::move(local.pos_y);
    return out;
}

void preprocess_qwen4_rgb(std::span<const uint8_t> rgb_pixels,
                          uint32_t width, uint32_t height,
                          const ImagePreprocessOptions& opts,
                          const ImageLimits& limits,
                          ImagePreprocessScratch* scratch) {
    if (!scratch) {
        throw std::invalid_argument("image: scratch must not be null");
    }
    if (width == 0 || height == 0 || width > limits.max_dimension || height > limits.max_dimension ||
        uint64_t(width) * uint64_t(height) > limits.max_pixels) {
        throw std::invalid_argument("image: synthetic RGB dimensions out of bounds");
    }
    const size_t expected = size_t(width) * height * 3;
    if (rgb_pixels.size() != expected) {
        throw std::invalid_argument("image: RGB buffer size mismatch");
    }
    const ImageHash hash = compute_image_hash(rgb_pixels);
    const ImageGeometry geom = compute_qwen4_image_geometry(
        width, height, opts.max_soft_tokens, opts.patch_size, opts.pooling_kernel);
    resize_rgb_u8(
        rgb_pixels.data(), width, height, geom.resized_width, geom.resized_height, opts.bicubic,
        scratch->resize_tmp, scratch->resized_rgb, scratch->tap_bounds, scratch->tap_weights,
        opts.max_threads);
    patchify_qwen4_resized_u8(scratch->resized_rgb, geom, hash, opts, *scratch);
}

PreprocessedImage preprocess_qwen4_rgb(std::span<const uint8_t> rgb_pixels,
                                       uint32_t width, uint32_t height,
                                       const ImagePreprocessOptions& opts,
                                       const ImageLimits& limits) {
    ImagePreprocessScratch local;
    preprocess_qwen4_rgb(rgb_pixels, width, height, opts, limits, &local);
    PreprocessedImage out;
    out.geometry = local.geometry;
    out.content_hash = local.content_hash;
    out.patch_size = local.patch_size;
    out.patches = std::move(local.patches);
    out.pos_x = std::move(local.pos_x);
    out.pos_y = std::move(local.pos_y);
    return out;
}

void preprocess_qwen4_images_parallel(std::span<const std::span<const uint8_t>> encoded_images,
                                      const ImagePreprocessOptions& opts,
                                      const ImageLimits& limits,
                                      PackedImageBatch& out,
                                      size_t max_in_flight_decode_bytes) {
    const size_t B = encoded_images.size();
    out.geometries.resize(B);
    out.hashes.resize(B);
    out.patch_offsets.resize(B);
    out.patch_size = opts.patch_size;
    if (B == 0) {
        out.patches.clear();
        out.pos_x.clear();
        out.pos_y.clear();
        out.peak_inflight_rgb_bytes = 0;
        return;
    }

    std::vector<size_t> decode_bytes(B, 0);
    uint64_t total_patches = 0;
    for (size_t i = 0; i < B; ++i) {
        const ImageInfo info = probe_image_bytes(encoded_images[i], limits);
        const ImageGeometry geom = compute_qwen4_image_geometry(
            info.width, info.height, opts.max_soft_tokens, opts.patch_size, opts.pooling_kernel);
        out.geometries[i] = geom;
        out.hashes[i] = info.content_hash;
        out.patch_offsets[i] = static_cast<uint32_t>(total_patches);
        total_patches += geom.patch_count;
        decode_bytes[i] = size_t(info.width) * size_t(info.height) * 3u;
    }

    const uint32_t patch_dim = 3u * opts.patch_size * opts.patch_size;
    out.patches.resize(size_t(total_patches) * patch_dim);
    out.pos_x.resize(size_t(total_patches));
    out.pos_y.resize(size_t(total_patches));

    struct StbiDeleter {
        void operator()(stbi_uc* p) const noexcept {
            if (p) stbi_image_free(p);
        }
    };

    const unsigned hw = std::max<unsigned>(1u, std::thread::hardware_concurrency());
    const unsigned thread_cap = (opts.max_threads > 0u)
        ? std::min<unsigned>(opts.max_threads, hw)
        : std::min<unsigned>(hw, 8u);
    const unsigned workers = static_cast<unsigned>(std::min<size_t>(B, thread_cap));

    if (workers <= 1u) {
        out.peak_inflight_rgb_bytes = 0;
        std::vector<uint8_t> resize_tmp, resized_rgb;
        std::vector<int> tap_bounds;
        std::vector<int32_t> tap_weights;
        for (size_t i = 0; i < B; ++i) {
            out.peak_inflight_rgb_bytes = std::max<uint64_t>(out.peak_inflight_rgb_bytes, decode_bytes[i]);
            int w = 0, h = 0, comp = 0;
            std::unique_ptr<stbi_uc, StbiDeleter> pixels(
                stbi_load_from_memory(encoded_images[i].data(),
                                      static_cast<int>(encoded_images[i].size()), &w, &h, &comp, 3));
            if (!pixels || w <= 0 || h <= 0) {
                const char* reason = stbi_failure_reason();
                throw std::invalid_argument(std::string("image: failed to decode PNG/JPEG/BMP: ") +
                                            (reason ? reason : "unknown error"));
            }
            const auto& geom = out.geometries[i];
            resize_rgb_u8(pixels.get(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                          geom.resized_width, geom.resized_height, opts.bicubic,
                          resize_tmp, resized_rgb, tap_bounds, tap_weights, opts.max_threads);
            pixels.reset();
            const uint32_t off = out.patch_offsets[i];
            patchify_qwen4_resized_u8_into(resized_rgb, geom, opts,
                                           out.patches.data() + size_t(off) * patch_dim,
                                           out.pos_x.data() + off, out.pos_y.data() + off);
        }
        return;
    }

    ImagePreprocessOptions inner_opts = opts;
    inner_opts.max_threads = 1;

    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr first_err;

    std::mutex mem_mu;
    std::condition_variable mem_cv;
    size_t in_flight_bytes = 0;
    size_t peak_in_flight_bytes = 0;
    const size_t byte_budget = std::max<size_t>(max_in_flight_decode_bytes, size_t(1));

    auto worker_fn = [&]() {
        std::vector<uint8_t> resize_tmp, resized_rgb;
        std::vector<int> tap_bounds;
        std::vector<int32_t> tap_weights;
        while (true) {
            if (failed.load(std::memory_order_relaxed)) return;
            const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= B) return;
            try {
                const size_t need = decode_bytes[i];
                {
                    std::unique_lock<std::mutex> lk(mem_mu);
                    mem_cv.wait(lk, [&]() {
                        return failed.load(std::memory_order_relaxed) ||
                               in_flight_bytes == 0 ||
                               in_flight_bytes + need <= byte_budget;
                    });
                    if (failed.load(std::memory_order_relaxed)) return;
                    in_flight_bytes += need;
                    if (in_flight_bytes > peak_in_flight_bytes) peak_in_flight_bytes = in_flight_bytes;
                }
                struct ByteReleaser {
                    std::mutex& mu;
                    std::condition_variable& cv;
                    size_t& cur;
                    size_t amount;
                    bool active = true;
                    void release() noexcept {
                        if (!active) return;
                        active = false;
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            cur -= amount;
                        }
                        cv.notify_all();
                    }
                    ~ByteReleaser() { release(); }
                } byte_guard{mem_mu, mem_cv, in_flight_bytes, need};

                int w = 0, h = 0, comp = 0;
                std::unique_ptr<stbi_uc, StbiDeleter> pixels(
                    stbi_load_from_memory(encoded_images[i].data(),
                                          static_cast<int>(encoded_images[i].size()), &w, &h, &comp, 3));
                if (!pixels || w <= 0 || h <= 0) {
                    const char* reason = stbi_failure_reason();
                    throw std::invalid_argument(std::string("image: failed to decode PNG/JPEG/BMP: ") +
                                                (reason ? reason : "unknown error"));
                }
                const auto& geom = out.geometries[i];
                resize_rgb_u8(pixels.get(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                              geom.resized_width, geom.resized_height, inner_opts.bicubic,
                              resize_tmp, resized_rgb, tap_bounds, tap_weights, 1u);
                pixels.reset();
                byte_guard.release();

                const uint32_t off = out.patch_offsets[i];
                patchify_qwen4_resized_u8_into(resized_rgb, geom, inner_opts,
                                               out.patches.data() + size_t(off) * patch_dim,
                                               out.pos_x.data() + off, out.pos_y.data() + off);
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
                mem_cv.notify_all();
                return;
            }
        }
    };

    {
        std::vector<std::jthread> pool;
        pool.reserve(workers - 1u);
        for (unsigned t = 1u; t < workers; ++t) {
            try {
                pool.emplace_back(worker_fn);
            } catch (const std::system_error&) {
                break;
            }
        }
        worker_fn();
    }
    out.peak_inflight_rgb_bytes = peak_in_flight_bytes;
    if (first_err) std::rethrow_exception(first_err);
}

} // namespace g4
