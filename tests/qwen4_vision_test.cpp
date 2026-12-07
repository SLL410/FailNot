#include "g4/gguf.hpp"
#include "g4/image.hpp"
#include "g4/vision.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("qwen4_vision_test failed: " + msg);
}

void hip_ok(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
    }
}

uint16_t float_to_bf16_rn_host(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

float bf16_to_float_host(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

uint16_t float_to_fp16_host(float f) {
    uint32_t x = std::bit_cast<uint32_t>(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

float fp16_to_float_host(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            uint32_t f = frac;
            int32_t e = -14;
            while ((f & 0x0400u) == 0) { f <<= 1; --e; }
            f &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return std::bit_cast<float>(bits);
}

float det_val(uint64_t seed, float scale = 1.0f) {
    uint64_t z = seed * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= (z >> 31);
    float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
    return (u * 2.0f - 1.0f) * scale;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        hip_ok(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc DevBuf");
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& v) {
        require(v.size() == count, "DevBuf upload size mismatch");
        hip_ok(hipMemcpy(ptr, v.data(), count * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    std::vector<T> download() const {
        std::vector<T> out(count);
        hip_ok(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost), "download");
        return out;
    }
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "max_abs_diff size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value in comparison");
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "cosine_similarity size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

// Build a minimal uncompressed 24-bit BMP in memory for preprocessing tests.
std::vector<uint8_t> make_test_bmp(uint32_t w, uint32_t h, uint32_t seed) {
    const uint32_t row_stride = ((w * 3u) + 3u) & ~3u;
    const uint32_t pixel_bytes = row_stride * h;
    const uint32_t file_size = 54u + pixel_bytes;
    std::vector<uint8_t> bmp(file_size, 0);
    auto put16 = [&](size_t off, uint16_t v) {
        bmp[off + 0] = uint8_t(v & 0xffu);
        bmp[off + 1] = uint8_t((v >> 8) & 0xffu);
    };
    auto put32 = [&](size_t off, uint32_t v) {
        bmp[off + 0] = uint8_t(v & 0xffu);
        bmp[off + 1] = uint8_t((v >> 8) & 0xffu);
        bmp[off + 2] = uint8_t((v >> 16) & 0xffu);
        bmp[off + 3] = uint8_t((v >> 24) & 0xffu);
    };
    bmp[0] = 'B'; bmp[1] = 'M';
    put32(2, file_size);
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, h);
    put16(26, 1);
    put16(28, 24);
    put32(34, pixel_bytes);
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* dst = bmp.data() + 54u + size_t(h - 1u - y) * row_stride;
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t r = static_cast<uint8_t>((x * 7u + y * 3u + seed * 19u) & 255u);
            const uint8_t g = static_cast<uint8_t>((x * 5u + y * 11u + seed * 31u) & 255u);
            const uint8_t b = static_cast<uint8_t>((x * 13u + y * 17u + seed * 43u) & 255u);
            dst[3 * x + 0] = b;
            dst[3 * x + 1] = g;
            dst[3 * x + 2] = r;
        }
    }
    return bmp;
}

// --- CPU FP64 Reference Ops ---
double gelu_tanh_f64(double x) {
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    constexpr double kCoeff = 0.044715;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

double gelu_erf_f64(double x) {
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    return 0.5 * x * (1.0 + std::erf(x * kInvSqrt2));
}

void cpu_layer_norm_f64(const double* x, const double* w, const double* b,
                        double* out, uint32_t rows, uint32_t cols, double eps) {
    for (uint32_t r = 0; r < rows; ++r) {
        const double* xr = x + size_t(r) * cols;
        double* yr = out + size_t(r) * cols;
        double sum = 0.0;
        for (uint32_t c = 0; c < cols; ++c) sum += xr[c];
        const double mean = sum / double(cols);
        double var = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            const double d = xr[c] - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / double(cols) + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            const double wi = w ? w[c] : 1.0;
            const double bi = b ? b[c] : 0.0;
            yr[c] = (xr[c] - mean) * inv * wi + bi;
        }
    }
}

void cpu_bilinear_pos_embed_f64(double* x, const double* patch_bias, const double* pos_tbl,
                                const int32_t* pos_x, const int32_t* pos_y,
                                uint32_t S, uint32_t gw, uint32_t gh, uint32_t H, uint32_t side) {
    for (uint32_t p = 0; p < S; ++p) {
        const int32_t px = pos_x[p];
        const int32_t py = pos_y[p];
        for (uint32_t d = 0; d < H; ++d) {
            double pe = 0.0;
            if (gw == side && gh == side) {
                pe = pos_tbl[(size_t(py) * side + size_t(px)) * H + d];
            } else {
                const double fy = (gh <= 1u) ? 0.0 : (double(py) * double(side - 1u) / double(gh - 1u));
                const double fx = (gw <= 1u) ? 0.0 : (double(px) * double(side - 1u) / double(gw - 1u));
                const uint32_t y0 = std::min<uint32_t>(static_cast<uint32_t>(std::floor(fy)), side - 1u);
                const uint32_t x0 = std::min<uint32_t>(static_cast<uint32_t>(std::floor(fx)), side - 1u);
                const uint32_t y1 = std::min<uint32_t>(y0 + 1u, side - 1u);
                const uint32_t x1 = std::min<uint32_t>(x0 + 1u, side - 1u);
                const double wy = fy - double(y0);
                const double wx = fx - double(x0);
                const double t00 = pos_tbl[(size_t(y0) * side + x0) * H + d];
                const double t01 = pos_tbl[(size_t(y0) * side + x1) * H + d];
                const double t10 = pos_tbl[(size_t(y1) * side + x0) * H + d];
                const double t11 = pos_tbl[(size_t(y1) * side + x1) * H + d];
                pe = (1.0 - wy) * ((1.0 - wx) * t00 + wx * t01) +
                     wy * ((1.0 - wx) * t10 + wx * t11);
            }
            x[size_t(p) * H + d] += (patch_bias ? patch_bias[d] : 0.0) + pe;
        }
    }
}

void cpu_qkv_bias_rope_vision2d_f64(const double* qkv, const double* bias,
                                    const int32_t* pos_x, const int32_t* pos_y,
                                    double* out_q, double* out_k, double* out_v,
                                    uint32_t S, uint32_t num_heads, uint32_t D, double theta) {
    const uint32_t H = num_heads * D;
    const uint32_t half_d = D / 2;
    const uint32_t quarter_d = D / 4;
    std::vector<double> inv_freq(quarter_d);
    for (uint32_t j = 0; j < quarter_d; ++j) {
        inv_freq[j] = std::pow(theta, -2.0 * double(j) / double(half_d));
    }
    for (uint32_t p = 0; p < S; ++p) {
        const double px = double(pos_x[p]);
        const double py = double(pos_y[p]);
        for (uint32_t h = 0; h < num_heads; ++h) {
            const size_t qkv_base = size_t(p) * 3u * H;
            const size_t dst_base = (size_t(p) * num_heads + h) * D;
            // Q and K
            for (uint32_t kind = 0; kind < 2; ++kind) {
                const double* src = qkv + qkv_base + size_t(kind) * H + size_t(h) * D;
                const double* b = bias ? (bias + size_t(kind) * H + size_t(h) * D) : nullptr;
                double* dst = (kind == 0 ? out_q : out_k) + dst_base;
                for (uint32_t j = 0; j < quarter_d; ++j) {
                    const double ay_ang = py * inv_freq[j];
                    const double cy = std::cos(ay_ang), sy = std::sin(ay_ang);
                    const double y0 = src[j] + (b ? b[j] : 0.0);
                    const double y1 = src[j + half_d] + (b ? b[j + half_d] : 0.0);
                    dst[j] = y0 * cy - y1 * sy;
                    dst[j + half_d] = y0 * sy + y1 * cy;

                    const double ax_ang = px * inv_freq[j];
                    const double cx = std::cos(ax_ang), sx = std::sin(ax_ang);
                    const uint32_t xj0 = quarter_d + j;
                    const uint32_t xj1 = half_d + quarter_d + j;
                    const double x0 = src[xj0] + (b ? b[xj0] : 0.0);
                    const double x1 = src[xj1] + (b ? b[xj1] : 0.0);
                    dst[xj0] = x0 * cx - x1 * sx;
                    dst[xj1] = x0 * sx + x1 * cx;
                }
            }
            // V (bias only)
            const double* src_v = qkv + qkv_base + 2u * H + size_t(h) * D;
            const double* b_v = bias ? (bias + 2u * H + size_t(h) * D) : nullptr;
            double* dst_v = out_v + dst_base;
            for (uint32_t d = 0; d < D; ++d) {
                dst_v[d] = src_v[d] + (b_v ? b_v[d] : 0.0);
            }
        }
    }
}

void cpu_attention_f64(const double* q, const double* k, const double* v, double* out,
                       uint32_t S, uint32_t num_heads, uint32_t D, double scale) {
    const size_t stride = size_t(num_heads) * D;
    std::vector<double> scores(S);
    for (uint32_t h = 0; h < num_heads; ++h) {
        for (uint32_t qi = 0; qi < S; ++qi) {
            double max_s = -std::numeric_limits<double>::infinity();
            for (uint32_t ki = 0; ki < S; ++ki) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += q[qi * stride + h * D + d] * k[ki * stride + h * D + d];
                }
                dot *= scale;
                scores[ki] = dot;
                max_s = std::max(max_s, dot);
            }
            double sum_p = 0.0;
            for (uint32_t ki = 0; ki < S; ++ki) {
                scores[ki] = std::exp(scores[ki] - max_s);
                sum_p += scores[ki];
            }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t ki = 0; ki < S; ++ki) {
                    acc += scores[ki] * v[ki * stride + h * D + d];
                }
                out[qi * stride + h * D + d] = acc / sum_p;
            }
        }
    }
}

void cpu_linear_f64(const double* x, const double* w, const double* bias,
                    double* y, uint32_t N, uint32_t M, uint32_t K) {
    for (uint32_t n = 0; n < N; ++n) {
        const double* xn = x + size_t(n) * K;
        double* yn = y + size_t(n) * M;
        for (uint32_t m = 0; m < M; ++m) {
            const double* wm = w + size_t(m) * K;
            double acc = bias ? bias[m] : 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += xn[k] * wm[k];
            }
            yn[m] = acc;
        }
    }
}

std::vector<double> read_gguf_tensor_f64(const g4::GgufReader& gguf, std::string_view name) {
    const g4::TensorInfo* t = gguf.find_tensor(name);
    require(t != nullptr, "missing GGUF tensor in CPU oracle: " + std::string(name));
    const size_t n = static_cast<size_t>(t->element_count);
    std::vector<double> out(n);
    const auto bytes = gguf.tensor_data(name);
    if (t->dtype == 0) { // F32
        const auto* p = reinterpret_cast<const float*>(bytes.data());
        for (size_t i = 0; i < n; ++i) out[i] = double(p[i]);
    } else if (t->dtype == 1) { // F16
        const auto* p = reinterpret_cast<const uint16_t*>(bytes.data());
        for (size_t i = 0; i < n; ++i) out[i] = double(fp16_to_float_host(p[i]));
    } else if (t->dtype == 30) { // BF16
        const auto* p = reinterpret_cast<const uint16_t*>(bytes.data());
        for (size_t i = 0; i < n; ++i) out[i] = double(bf16_to_float_host(p[i]));
    } else if (t->dtype == 8) { // Q8_0
        const auto* raw = reinterpret_cast<const unsigned char*>(bytes.data());
        const size_t blocks = n / 32;
        for (size_t b = 0; b < blocks; ++b) {
            const unsigned char* blk = raw + b * 34;
            const uint16_t d_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
            const double scale = double(fp16_to_float_host(d_bits));
            for (size_t j = 0; j < 32; ++j) {
                out[b * 32 + j] = scale * double(static_cast<int8_t>(blk[2 + j]));
            }
        }
    } else {
        throw std::runtime_error("unsupported dtype in CPU FP64 oracle: " + std::to_string(t->dtype));
    }
    return out;
}

std::vector<float> cpu_qwen4_vision_forward_f64(const g4::GgufReader& gguf,
                                                const g4::VisionConfig& cfg,
                                                const g4::PatchInput& inp,
                                                g4::vision_gpu::GeluMode vit_gelu,
                                                g4::vision_gpu::GeluMode merger_gelu) {
    const uint32_t S = inp.patch_count;
    const uint32_t H = cfg.hidden_size;
    const uint32_t I = cfg.intermediate_size;
    const uint32_t P = 3u * cfg.patch_size * cfg.patch_size;
    const uint32_t N_soft = S / 4u;
    const uint32_t H4 = 4u * H;
    const uint32_t D_proj = cfg.projection_dim;
    const double eps = double(cfg.norm_eps);
    const double scale = 1.0 / std::sqrt(double(cfg.head_dim));

    std::vector<double> patch_in(size_t(S) * P);
    for (size_t i = 0; i < patch_in.size(); ++i) patch_in[i] = double(inp.patches[i]);

    auto w_patch = read_gguf_tensor_f64(gguf, "v.patch_embd.weight");
    if (gguf.find_tensor("v.patch_embd.weight.1")) {
        auto w_patch1 = read_gguf_tensor_f64(gguf, "v.patch_embd.weight.1");
        for (size_t i = 0; i < w_patch.size(); ++i) w_patch[i] += w_patch1[i];
    }
    std::vector<double> b_patch;
    if (gguf.find_tensor("v.patch_embd.bias")) b_patch = read_gguf_tensor_f64(gguf, "v.patch_embd.bias");
    auto pos_tbl = read_gguf_tensor_f64(gguf, "v.position_embd.weight");

    std::vector<double> x(size_t(S) * H, 0.0);
    cpu_linear_f64(patch_in.data(), w_patch.data(), nullptr, x.data(), S, H, P);
    cpu_bilinear_pos_embed_f64(x.data(), b_patch.empty() ? nullptr : b_patch.data(), pos_tbl.data(),
                               inp.pos_x, inp.pos_y, S, inp.grid_w, inp.grid_h, H, cfg.position_embedding_size);

    std::vector<double> norm_buf(size_t(S) * H);
    std::vector<double> qkv(size_t(S) * 3u * H);
    std::vector<double> q(size_t(S) * H), k(size_t(S) * H), v(size_t(S) * H);
    std::vector<double> attn_ctx(size_t(S) * H), attn_out(size_t(S) * H);
    std::vector<double> ffn_mid(size_t(S) * I), ffn_out(size_t(S) * H);

    auto apply_g = [](double u, g4::vision_gpu::GeluMode m) {
        return (m == g4::vision_gpu::GeluMode::tanh_approx) ? gelu_tanh_f64(u) : gelu_erf_f64(u);
    };

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string pfx = "v.blk." + std::to_string(l) + ".";
        auto ln1_w = read_gguf_tensor_f64(gguf, pfx + "ln1.weight");
        auto ln1_b = read_gguf_tensor_f64(gguf, pfx + "ln1.bias");
        auto qkv_w = read_gguf_tensor_f64(gguf, pfx + "attn_qkv.weight");
        auto qkv_b = read_gguf_tensor_f64(gguf, pfx + "attn_qkv.bias");
        auto out_w = read_gguf_tensor_f64(gguf, pfx + "attn_out.weight");
        auto out_b = read_gguf_tensor_f64(gguf, pfx + "attn_out.bias");
        auto ln2_w = read_gguf_tensor_f64(gguf, pfx + "ln2.weight");
        auto ln2_b = read_gguf_tensor_f64(gguf, pfx + "ln2.bias");
        auto up_w = read_gguf_tensor_f64(gguf, pfx + "ffn_up.weight");
        auto up_b = read_gguf_tensor_f64(gguf, pfx + "ffn_up.bias");
        auto dn_w = read_gguf_tensor_f64(gguf, pfx + "ffn_down.weight");
        auto dn_b = read_gguf_tensor_f64(gguf, pfx + "ffn_down.bias");

        cpu_layer_norm_f64(x.data(), ln1_w.data(), ln1_b.data(), norm_buf.data(), S, H, eps);
        cpu_linear_f64(norm_buf.data(), qkv_w.data(), nullptr, qkv.data(), S, 3u * H, H);
        cpu_qkv_bias_rope_vision2d_f64(qkv.data(), qkv_b.data(), inp.pos_x, inp.pos_y,
                                       q.data(), k.data(), v.data(),
                                       S, cfg.num_heads, cfg.head_dim, double(cfg.rope_theta));
        cpu_attention_f64(q.data(), k.data(), v.data(), attn_ctx.data(), S, cfg.num_heads, cfg.head_dim, scale);
        cpu_linear_f64(attn_ctx.data(), out_w.data(), out_b.data(), attn_out.data(), S, H, H);
        for (size_t i = 0; i < x.size(); ++i) x[i] += attn_out[i];

        cpu_layer_norm_f64(x.data(), ln2_w.data(), ln2_b.data(), norm_buf.data(), S, H, eps);
        cpu_linear_f64(norm_buf.data(), up_w.data(), up_b.data(), ffn_mid.data(), S, I, H);
        for (double& val : ffn_mid) val = apply_g(val, vit_gelu);
        cpu_linear_f64(ffn_mid.data(), dn_w.data(), dn_b.data(), ffn_out.data(), S, H, I);
        for (size_t i = 0; i < x.size(); ++i) x[i] += ffn_out[i];
    }

    auto post_ln_w = read_gguf_tensor_f64(gguf, "v.post_ln.weight");
    auto post_ln_b = read_gguf_tensor_f64(gguf, "v.post_ln.bias");
    auto mm0_w = read_gguf_tensor_f64(gguf, "mm.0.weight");
    auto mm0_b = read_gguf_tensor_f64(gguf, "mm.0.bias");
    auto mm2_w = read_gguf_tensor_f64(gguf, "mm.2.weight");
    auto mm2_b = read_gguf_tensor_f64(gguf, "mm.2.bias");

    cpu_layer_norm_f64(x.data(), post_ln_w.data(), post_ln_b.data(), norm_buf.data(), S, H, eps);
    std::vector<double> mm_mid(size_t(N_soft) * H4);
    cpu_linear_f64(norm_buf.data(), mm0_w.data(), mm0_b.data(), mm_mid.data(), N_soft, H4, H4);
    for (double& val : mm_mid) val = apply_g(val, merger_gelu);
    std::vector<double> out_d(size_t(N_soft) * D_proj);
    cpu_linear_f64(mm_mid.data(), mm2_w.data(), mm2_b.data(), out_d.data(), N_soft, D_proj, H4);

    std::vector<float> out_f(out_d.size());
    for (size_t i = 0; i < out_d.size(); ++i) out_f[i] = static_cast<float>(out_d[i]);
    return out_f;
}

// --- Minimal GGUF v3 Writer for Synthetic qwen3vl_merger Tests ---
struct GgufWriter {
    struct Kv {
        std::string key;
        uint32_t type = 0;
        std::vector<uint8_t> payload;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t dtype = 0;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    static void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xffu));
    }
    static void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xffu));
    }
    static void append_f32(std::vector<uint8_t>& buf, float v) {
        append_u32(buf, std::bit_cast<uint32_t>(v));
    }
    static void append_str(std::vector<uint8_t>& buf, std::string_view s) {
        append_u64(buf, s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }

    void add_string(std::string key, std::string_view val) {
        Kv kv{std::move(key), 8u, {}};
        append_str(kv.payload, val);
        kvs.push_back(std::move(kv));
    }
    void add_bool(std::string key, bool val) {
        Kv kv{std::move(key), 7u, {uint8_t(val ? 1 : 0)}};
        kvs.push_back(std::move(kv));
    }
    void add_u32(std::string key, uint32_t val) {
        Kv kv{std::move(key), 4u, {}};
        append_u32(kv.payload, val);
        kvs.push_back(std::move(kv));
    }
    void add_f32(std::string key, float val) {
        Kv kv{std::move(key), 6u, {}};
        append_f32(kv.payload, val);
        kvs.push_back(std::move(kv));
    }
    void add_bool_array(std::string key, const std::vector<bool>& vals) {
        Kv kv{std::move(key), 9u, {}};
        append_u32(kv.payload, 7u); // bool element type
        append_u64(kv.payload, vals.size());
        for (bool b : vals) kv.payload.push_back(uint8_t(b ? 1 : 0));
        kvs.push_back(std::move(kv));
    }
    void add_f32_array(std::string key, const std::vector<float>& vals) {
        Kv kv{std::move(key), 9u, {}};
        append_u32(kv.payload, 6u); // f32 element type
        append_u64(kv.payload, vals.size());
        for (float f : vals) append_f32(kv.payload, f);
        kvs.push_back(std::move(kv));
    }
    void add_tensor_f32(std::string name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        Tensor t{std::move(name), std::move(dims), 0u, {}};
        t.data.resize(vals.size() * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    }
    void add_tensor_bf16(std::string name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        Tensor t{std::move(name), std::move(dims), 30u, {}};
        t.data.resize(vals.size() * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(t.data.data());
        for (size_t i = 0; i < vals.size(); ++i) dst[i] = float_to_bf16_rn_host(vals[i]);
        tensors.push_back(std::move(t));
    }
    void add_tensor_q8_0(std::string name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        require((vals.size() % 32) == 0, "Q8_0 tensor size must be divisible by 32");
        const size_t nb = vals.size() / 32;
        Tensor t{std::move(name), std::move(dims), 8u, std::vector<uint8_t>(nb * 34u, 0)};
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(vals[b * 32 + j]));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const uint16_t d16 = float_to_fp16_host(d);
            const float df = fp16_to_float_host(d16);
            uint8_t* blk = t.data.data() + b * 34u;
            blk[0] = uint8_t(d16 & 0xffu);
            blk[1] = uint8_t((d16 >> 8) & 0xffu);
            for (size_t j = 0; j < 32; ++j) {
                int q = (df > 0.0f) ? static_cast<int>(std::lround(vals[b * 32 + j] / df)) : 0;
                q = std::clamp(q, -127, 127);
                blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
        tensors.push_back(std::move(t));
    }

    void write(const std::filesystem::path& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        append_u32(hdr, 3u);
        append_u64(hdr, tensors.size());
        append_u64(hdr, kvs.size());
        for (const auto& kv : kvs) {
            append_str(hdr, kv.key);
            append_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
        }
        constexpr uint64_t kAlign = 32;
        uint64_t offset = 0;
        std::vector<uint64_t> offsets;
        offsets.reserve(tensors.size());
        for (const auto& t : tensors) {
            offset = (offset + kAlign - 1u) & ~(kAlign - 1u);
            offsets.push_back(offset);
            offset += t.data.size();
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            append_str(hdr, t.name);
            append_u32(hdr, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) append_u64(hdr, d);
            append_u32(hdr, t.dtype);
            append_u64(hdr, offsets[i]);
        }
        const uint64_t data_start = (hdr.size() + kAlign - 1u) & ~(kAlign - 1u);
        hdr.resize(static_cast<size_t>(data_start), 0);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(out), "cannot open temp GGUF for writing: " + path.string());
        out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        uint64_t written = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            while (written < offsets[i]) {
                char z = 0;
                out.write(&z, 1);
                ++written;
            }
            out.write(reinterpret_cast<const char*>(tensors[i].data.data()),
                      static_cast<std::streamsize>(tensors[i].data.size()));
            written += tensors[i].data.size();
        }
        out.flush();
        require(static_cast<bool>(out), "failed writing temp GGUF");
    }
};

std::filesystem::path write_synthetic_qwen4_gguf(const std::string& tag,
                                                 bool use_q8_0,
                                                 bool deepstack_flag) {
    // Hidden=288 (4 heads * 72 head_dim -> exercises D=72 WMMA & div by 32 for Q8_0!),
    // I=256 (div by 32 for Q8_0!), L=2, P=16, merge=2, proj=64, tbl_side=4.
    constexpr uint32_t H = 288;
    constexpr uint32_t num_heads = 4;
    constexpr uint32_t I = 256;
    constexpr uint32_t L = 2;
    constexpr uint32_t P = 16;
    constexpr uint32_t D_proj = 64;
    constexpr uint32_t side = 4;
    constexpr uint32_t patch_dim = 3u * P * P;

    GgufWriter w;
    w.add_string("general.architecture", "clip");
    w.add_bool("clip.has_vision_encoder", true);
    w.add_string("clip.projector_type", "qwen3vl_merger");
    w.add_bool("clip.use_gelu", true);
    w.add_u32("clip.vision.embedding_length", H);
    w.add_u32("clip.vision.feed_forward_length", I);
    w.add_u32("clip.vision.block_count", L);
    w.add_u32("clip.vision.attention.head_count", num_heads);
    w.add_u32("clip.vision.patch_size", P);
    w.add_u32("clip.vision.spatial_merge_size", 2u);
    w.add_u32("clip.vision.projection_dim", D_proj);
    w.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    w.add_f32("clip.vision.rope.freq_base", 10000.0f);
    w.add_f32_array("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    w.add_f32_array("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    w.add_bool_array("clip.vision.is_deepstack_layers", {false, deepstack_flag});

    uint64_t seed = 1000;
    auto gen = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = det_val(++seed, sc);
        return v;
    };
    auto add_lin = [&](std::string name, uint64_t K, uint64_t M, float sc) {
        auto vals = gen(size_t(M * K), sc);
        if (use_q8_0) w.add_tensor_q8_0(std::move(name), {K, M}, vals);
        else w.add_tensor_bf16(std::move(name), {K, M}, vals);
    };

    w.add_tensor_f32("v.patch_embd.weight", {P, P, 3, H}, gen(size_t(H) * patch_dim, 0.05f));
    w.add_tensor_f32("v.patch_embd.weight.1", {P, P, 3, H}, gen(size_t(H) * patch_dim, 0.05f));
    w.add_tensor_f32("v.patch_embd.bias", {H}, gen(H, 0.1f));
    w.add_tensor_f32("v.position_embd.weight", {H, side * side}, gen(size_t(side) * side * H, 0.1f));

    for (uint32_t l = 0; l < L; ++l) {
        const std::string pfx = "v.blk." + std::to_string(l) + ".";
        auto ln1_w = gen(H, 0.2f);
        for (float& x : ln1_w) x += 1.0f;
        auto ln2_w = gen(H, 0.2f);
        for (float& x : ln2_w) x += 1.0f;
        w.add_tensor_f32(pfx + "ln1.weight", {H}, ln1_w);
        w.add_tensor_f32(pfx + "ln1.bias", {H}, gen(H, 0.05f));
        add_lin(pfx + "attn_qkv.weight", H, 3u * H, 0.08f);
        w.add_tensor_f32(pfx + "attn_qkv.bias", {3u * H}, gen(3u * H, 0.05f));
        add_lin(pfx + "attn_out.weight", H, H, 0.08f);
        w.add_tensor_f32(pfx + "attn_out.bias", {H}, gen(H, 0.05f));
        w.add_tensor_f32(pfx + "ln2.weight", {H}, ln2_w);
        w.add_tensor_f32(pfx + "ln2.bias", {H}, gen(H, 0.05f));
        add_lin(pfx + "ffn_up.weight", H, I, 0.08f);
        w.add_tensor_f32(pfx + "ffn_up.bias", {I}, gen(I, 0.05f));
        add_lin(pfx + "ffn_down.weight", I, H, 0.08f);
        w.add_tensor_f32(pfx + "ffn_down.bias", {H}, gen(H, 0.05f));
    }

    auto pln_w = gen(H, 0.2f);
    for (float& x : pln_w) x += 1.0f;
    w.add_tensor_f32("v.post_ln.weight", {H}, pln_w);
    w.add_tensor_f32("v.post_ln.bias", {H}, gen(H, 0.05f));
    add_lin("mm.0.weight", 4u * H, 4u * H, 0.04f);
    w.add_tensor_f32("mm.0.bias", {4u * H}, gen(4u * H, 0.05f));
    add_lin("mm.2.weight", 4u * H, D_proj, 0.04f);
    w.add_tensor_f32("mm.2.bias", {D_proj}, gen(D_proj, 0.05f));

#ifdef _WIN32
    const auto pid = ::_getpid();
#else
    const auto pid = ::getpid();
#endif
    auto tmp = std::filesystem::temp_directory_path() /
               ("qwen4_vis_syn_" + tag + "_" + std::to_string(pid) + ".gguf");
    w.write(tmp);
    return tmp;
}

// --- Test 1: smart_resize (Spec Fix #4) & 2x2 Spatial-Merge Preprocessing ---
void test_smart_resize_and_preprocess() {
    std::cout << "[test 1] Qwen4 smart_resize (Spec Fix #4) & 2x2 spatial-merge preprocessing...\n";

    require(!g4::is_valid_qwen4_vision_max_tokens(0), "0 must be invalid");
    require(!g4::is_valid_qwen4_vision_max_tokens(15), "15 must be invalid");
    require(g4::is_valid_qwen4_vision_max_tokens(16), "16 must be valid");
    require(g4::is_valid_qwen4_vision_max_tokens(576), "576 must be valid");
    require(g4::is_valid_qwen4_vision_max_tokens(4096), "4096 must be valid");
    require(!g4::is_valid_qwen4_vision_max_tokens(4097), "4097 must be invalid");

    // Spec Fix #4 critical case: 16384x82 @ max_soft_tokens=16 -> 512x32 (16 <= 16, NOT 56!)
    {
        const auto g = g4::compute_qwen4_image_geometry(16384, 82, 16);
        require(g.resized_width == 512 && g.resized_height == 32,
                "16384x82@16 expected 512x32, got " + std::to_string(g.resized_width) + "x" +
                std::to_string(g.resized_height));
        require(g.grid_w == 32 && g.grid_h == 2 && g.patch_count == 64 && g.soft_token_count == 16,
                "16384x82@16 grid/token mismatch");
    }
    // Symmetric transpose: 82x16384 @ max_soft_tokens=16 -> 32x512 (16 <= 16)
    {
        const auto g = g4::compute_qwen4_image_geometry(82, 16384, 16);
        require(g.resized_width == 32 && g.resized_height == 512 && g.soft_token_count == 16,
                "82x16384@16 expected 32x512 (16)");
    }
    // Native 768x768 @ 576 -> 768x768 (576 soft tokens, 48x48 = 2304 patches)
    {
        const auto g = g4::compute_qwen4_image_geometry(768, 768, 576);
        require(g.resized_width == 768 && g.resized_height == 768 &&
                g.grid_w == 48 && g.grid_h == 48 && g.patch_count == 2304 && g.soft_token_count == 576,
                "768x768@576 mismatch");
    }
    // 1920x1080 @ 576 and @ 1024
    for (uint32_t budget : {16u, 64u, 256u, 576u, 1024u, 4096u}) {
        const auto g = g4::compute_qwen4_image_geometry(1920, 1080, budget);
        require(g.resized_width >= 32 && g.resized_height >= 32 &&
                (g.resized_width % 32) == 0 && (g.resized_height % 32) == 0 &&
                g.soft_token_count >= 1 && g.soft_token_count <= budget &&
                g.patch_count == g.soft_token_count * 4u,
                "1920x1080 budget invariant violated for budget=" + std::to_string(budget));
    }
    // Small image upscale to min_soft_tokens=4 (16x16 -> 64x64)
    {
        const auto g = g4::compute_qwen4_image_geometry(16, 16, 576);
        require(g.resized_width == 64 && g.resized_height == 64 && g.soft_token_count == 4,
                "16x16 upscale expected 64x64 (4 soft tok)");
    }
    // Round-half-to-even check via std::nearbyint: 48/32=1.5->2 (64), 80/32=2.5->2 (64)
    {
        const auto g48 = g4::compute_qwen4_image_geometry(48, 48, 576);
        const auto g80 = g4::compute_qwen4_image_geometry(80, 80, 576);
        require(g48.resized_width == 64 && g48.resized_height == 64, "48x48 half-to-even failed");
        require(g80.resized_width == 64 && g80.resized_height == 64, "80x80 half-to-even failed");
    }
    // Boundary aspect ratio: 200:1 accepted, > 200:1 rejected, zero dim rejected
    {
        const auto g200 = g4::compute_qwen4_image_geometry(20000, 100, 576);
        require(g200.soft_token_count <= 576 && g200.soft_token_count >= 1, "200:1 must succeed");
        bool threw = false;
        try { (void)g4::compute_qwen4_image_geometry(20001, 100, 576); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, ">200:1 wide must throw");
        threw = false;
        try { (void)g4::compute_qwen4_image_geometry(100, 20001, 576); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, ">200:1 tall must throw");
        threw = false;
        try { (void)g4::compute_qwen4_image_geometry(0, 64, 576); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "width=0 must throw");
    }

    // Verify (ty, tx, dy, dx) patch order & [-1, 1] normalization on exact 64x64 synthetic RGB
    {
        constexpr uint32_t W = 64, H = 64;
        std::vector<uint8_t> rgb(size_t(W) * H * 3);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const uint32_t gx = x / 16u;
                const uint32_t gy = y / 16u;
                rgb[(size_t(y) * W + x) * 3 + 0] = static_cast<uint8_t>(gx * 60u);
                rgb[(size_t(y) * W + x) * 3 + 1] = static_cast<uint8_t>(gy * 60u);
                rgb[(size_t(y) * W + x) * 3 + 2] = static_cast<uint8_t>(((y % 16u) * 16u + (x % 16u)) & 255u);
            }
        }
        auto img = g4::preprocess_qwen4_rgb(rgb, W, H, g4::make_qwen4_preprocess_options(576));
        require(img.geometry.grid_w == 4 && img.geometry.grid_h == 4 &&
                img.geometry.patch_count == 16 && img.geometry.soft_token_count == 4,
                "64x64 geometry mismatch");
        for (uint32_t ty = 0; ty < 2; ++ty) {
            for (uint32_t tx = 0; tx < 2; ++tx) {
                for (uint32_t dy = 0; dy < 2; ++dy) {
                    for (uint32_t dx = 0; dx < 2; ++dx) {
                        const uint32_t p = ((ty * 2u + tx) * 2u + dy) * 2u + dx;
                        const int32_t gx = int32_t(tx * 2u + dx);
                        const int32_t gy = int32_t(ty * 2u + dy);
                        require(img.pos_x[p] == gx && img.pos_y[p] == gy, "(ty,tx,dy,dx) coord order mismatch");
                        const float exp_r = (float(gx * 60) / 255.0f - 0.5f) / 0.5f;
                        const float exp_g = (float(gy * 60) / 255.0f - 0.5f) / 0.5f;
                        const float* patch = img.patches.data() + size_t(p) * 768u;
                        require(std::fabs(patch[0] - exp_r) < 1e-6f, "R normalization mismatch");
                        require(std::fabs(patch[256] - exp_g) < 1e-6f, "G normalization mismatch");
                        const float exp_b_17 = (17.0f / 255.0f - 0.5f) / 0.5f;
                        require(std::fabs(patch[512 + 17] - exp_b_17) < 1e-6f, "B pixel layout mismatch");
                    }
                }
            }
        }
    }

    // Parallel encoded BMP batch parity vs single-image preprocess_qwen4_image
    {
        auto b0 = make_test_bmp(96, 64, 1);
        auto b1 = make_test_bmp(128, 96, 2);
        auto b2 = make_test_bmp(64, 128, 3);
        const auto opts = g4::make_qwen4_preprocess_options(256);
        const g4::ImageLimits limits{};
        auto s0 = g4::preprocess_qwen4_image(b0, opts, limits);
        auto s1 = g4::preprocess_qwen4_image(b1, opts, limits);
        auto s2 = g4::preprocess_qwen4_image(b2, opts, limits);

        std::array<std::span<const uint8_t>, 3> spans{b0, b1, b2};
        g4::PackedImageBatch batch;
        g4::preprocess_qwen4_images_parallel(spans, opts, limits, batch);
        require(batch.geometries.size() == 3 && batch.peak_inflight_rgb_bytes > 0, "parallel batch metadata");
        const std::array<const g4::PreprocessedImage*, 3> singles{&s0, &s1, &s2};
        for (size_t i = 0; i < 3; ++i) {
            const uint32_t off = batch.patch_offsets[i];
            const uint32_t cnt = singles[i]->geometry.patch_count;
            require(batch.geometries[i].patch_count == cnt, "parallel patch_count mismatch");
            require(batch.hashes[i] == singles[i]->content_hash, "parallel hash mismatch");
            for (size_t j = 0; j < size_t(cnt) * 768u; ++j) {
                require(batch.patches[size_t(off) * 768u + j] == singles[i]->patches[j],
                        "parallel patch bit-exact mismatch");
            }
            for (uint32_t j = 0; j < cnt; ++j) {
                require(batch.pos_x[off + j] == singles[i]->pos_x[j] &&
                        batch.pos_y[off + j] == singles[i]->pos_y[j],
                        "parallel pos mismatch");
            }
        }
    }
    std::cout << "  PASS\n";
}

// --- Test 2: Individual Qwen4 HIP Kernels + WMMA Scale Parity vs CPU FP64 ---
void test_kernels_parity() {
    using namespace g4::vision_gpu;
    std::cout << "[test 2] Qwen4 HIP kernel & WMMA scale=1/sqrt(72) parity vs CPU FP64...\n";

    // 2a. LayerNorm (cols=1152 vectorized + cols=333 scalar, both FP32 & BF16)
    for (uint32_t cols : {1152u, 333u}) {
        const uint32_t rows = 19;
        const float eps = 1e-6f;
        std::vector<float> x(size_t(rows) * cols), w(cols), b(cols);
        std::vector<double> xd(x.size()), wd(cols), bd(cols), refd(x.size());
        for (size_t i = 0; i < x.size(); ++i) { x[i] = det_val(i + 1, 5.0f) + 12.0f; xd[i] = x[i]; }
        for (size_t i = 0; i < cols; ++i) { w[i] = 1.0f + det_val(i + 9000, 0.3f); b[i] = det_val(i + 15000, 0.5f); wd[i] = w[i]; bd[i] = b[i]; }
        cpu_layer_norm_f64(xd.data(), wd.data(), bd.data(), refd.data(), rows, cols, eps);

        DevBuf<float> dx(x.size()), dw(cols), db(cols), dout_f(x.size());
        DevBuf<uint16_t> dout_bf(x.size());
        dx.upload(x); dw.upload(w); db.upload(b);
        layer_norm_fp32(dx.ptr, dw.ptr, db.ptr, dout_f.ptr, rows, cols, eps, nullptr);
        layer_norm_fp32_to_bf16(dx.ptr, dw.ptr, db.ptr, dout_bf.ptr, rows, cols, eps, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync layer_norm");

        auto got_f = dout_f.download();
        auto got_bf = dout_bf.download();
        float max_err_f = 0.0f, max_err_bf = 0.0f;
        for (size_t i = 0; i < x.size(); ++i) {
            max_err_f = std::max(max_err_f, std::fabs(got_f[i] - float(refd[i])));
            max_err_bf = std::max(max_err_bf, std::fabs(bf16_to_float_host(got_bf[i]) - float(refd[i])));
        }
        require(max_err_f < 2e-5f, "layer_norm_fp32 err=" + std::to_string(max_err_f));
        require(max_err_bf < 2e-2f, "layer_norm_bf16 err=" + std::to_string(max_err_bf));
    }

    // 2b. Bias + 2D Bilinear Pos Embed (both 48x48 identity AND non-square 30x18 align_corners=true)
    for (auto [gw, gh] : std::array<std::pair<uint32_t, uint32_t>, 2>{{{48, 48}, {30, 18}}}) {
        constexpr uint32_t H = 1152, side = 48;
        const uint32_t S = gw * gh;
        std::vector<float> x(size_t(S) * H), bias(H), tbl(size_t(side) * side * H);
        std::vector<double> xd(x.size()), bd(H), tbld(tbl.size());
        std::vector<int32_t> px(S), py(S);
        for (size_t i = 0; i < x.size(); ++i) { x[i] = det_val(i + 50, 1.5f); xd[i] = x[i]; }
        for (size_t i = 0; i < H; ++i) { bias[i] = det_val(i + 50000, 0.3f); bd[i] = bias[i]; }
        for (size_t i = 0; i < tbl.size(); ++i) { tbl[i] = det_val(i + 100000, 0.4f); tbld[i] = tbl[i]; }
        const uint32_t nx = gw / 2u, ny = gh / 2u;
        for (uint32_t ty = 0; ty < ny; ++ty)
            for (uint32_t tx = 0; tx < nx; ++tx)
                for (uint32_t dy = 0; dy < 2; ++dy)
                    for (uint32_t dx = 0; dx < 2; ++dx) {
                        const uint32_t p = ((ty * nx + tx) * 2u + dy) * 2u + dx;
                        px[p] = int32_t(tx * 2u + dx);
                        py[p] = int32_t(ty * 2u + dy);
                    }
        cpu_bilinear_pos_embed_f64(xd.data(), bd.data(), tbld.data(), px.data(), py.data(), S, gw, gh, H, side);
        std::vector<float> ref(xd.size());
        for (size_t i = 0; i < xd.size(); ++i) ref[i] = float(xd[i]);

        DevBuf<float> dx(x.size()), db(H), dtbl(tbl.size());
        DevBuf<int32_t> dpx(S), dpy(S);
        dx.upload(x); db.upload(bias); dtbl.upload(tbl); dpx.upload(px); dpy.upload(py);
        add_bias_and_bilinear_pos_embed_2d(dx.ptr, db.ptr, dtbl.ptr, dpx.ptr, dpy.ptr, S, gw, gh, H, side, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync pos_embed");
        const float err = max_abs_diff(dx.download(), ref);
        require(err < 2e-6f, "bilinear pos embed err=" + std::to_string(err));
    }

    // 2c. qkv_bias_rope_vision2d_to_bf16 (y first, x second, theta=10000, V bias-only)
    {
        constexpr uint32_t S = 64, heads = 16, D = 72, H = heads * D;
        constexpr float theta = 10000.0f;
        std::vector<float> qkv(size_t(S) * 3u * H), bias(3u * H);
        std::vector<double> qkvd(qkv.size()), bd(bias.size());
        std::vector<int32_t> px(S), py(S);
        for (size_t i = 0; i < qkv.size(); ++i) { qkv[i] = det_val(i + 77, 1.5f); qkvd[i] = qkv[i]; }
        for (size_t i = 0; i < bias.size(); ++i) { bias[i] = det_val(i + 999, 0.3f); bd[i] = bias[i]; }
        for (uint32_t p = 0; p < S; ++p) { px[p] = int32_t((p * 5u) % 30u); py[p] = int32_t((p * 3u) % 18u); }

        std::vector<double> ref_q(size_t(S) * H), ref_k(size_t(S) * H), ref_v(size_t(S) * H);
        cpu_qkv_bias_rope_vision2d_f64(qkvd.data(), bd.data(), px.data(), py.data(),
                                       ref_q.data(), ref_k.data(), ref_v.data(), S, heads, D, theta);

        DevBuf<float> dqkv(qkv.size()), db(bias.size());
        DevBuf<int32_t> dpx(S), dpy(S);
        DevBuf<uint16_t> dq(size_t(S) * H), dk(size_t(S) * H), dv(size_t(S) * H);
        dqkv.upload(qkv); db.upload(bias); dpx.upload(px); dpy.upload(py);
        qkv_bias_rope_vision2d_to_bf16(dqkv.ptr, db.ptr, dpx.ptr, dpy.ptr, dq.ptr, dk.ptr, dv.ptr,
                                       S, heads, D, theta, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync qkv_rope");
        auto check_bf = [](const std::vector<uint16_t>& got, const std::vector<double>& ref, const char* tag) {
            float me = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                me = std::max(me, std::fabs(bf16_to_float_host(got[i]) - float(ref[i])));
            }
            require(me < 1.5e-2f, std::string(tag) + " max err=" + std::to_string(me));
        };
        check_bf(dq.download(), ref_q, "vision2d_rope Q");
        check_bf(dk.download(), ref_k, "vision2d_rope K");
        check_bf(dv.download(), ref_v, "vision2d_rope V");
    }

    // 2d. bias_gelu_tanh vs bias_gelu_erf independently verified + measurable difference proven
    {
        constexpr uint32_t rows = 16, cols = 4304;
        std::vector<float> x(size_t(rows) * cols), bias(cols);
        for (size_t i = 0; i < x.size(); ++i) {
            // Cover [-3, 3] densely
            x[i] = -3.0f + 6.0f * (float(i % cols) / float(cols - 1u));
        }
        for (uint32_t c = 0; c < cols; ++c) bias[c] = det_val(c + 42, 0.25f);

        DevBuf<float> dx(x.size()), db(cols), out_tanh_f(x.size()), out_erf_f(x.size());
        DevBuf<uint16_t> out_tanh_bf(x.size()), out_erf_bf(x.size());
        dx.upload(x); db.upload(bias);
        bias_gelu_fp32(dx.ptr, db.ptr, out_tanh_f.ptr, rows, cols, GeluMode::tanh_approx, nullptr);
        bias_gelu_fp32(dx.ptr, db.ptr, out_erf_f.ptr, rows, cols, GeluMode::exact_erf, nullptr);
        bias_gelu_tanh_fp32_to_bf16(dx.ptr, db.ptr, out_tanh_bf.ptr, rows, cols, nullptr);
        bias_gelu_erf_fp32_to_bf16(dx.ptr, db.ptr, out_erf_bf.ptr, rows, cols, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync bias_gelu");

        auto gt_f = out_tanh_f.download();
        auto ge_f = out_erf_f.download();
        auto gt_bf = out_tanh_bf.download();
        auto ge_bf = out_erf_bf.download();
        float err_tanh_f = 0.0f, err_erf_f = 0.0f, max_tanh_vs_erf = 0.0f;
        for (size_t i = 0; i < x.size(); ++i) {
            const double v = double(x[i]) + double(bias[i % cols]);
            const double rt = gelu_tanh_f64(v);
            const double re = gelu_erf_f64(v);
            err_tanh_f = std::max(err_tanh_f, std::fabs(gt_f[i] - float(rt)));
            err_erf_f = std::max(err_erf_f, std::fabs(ge_f[i] - float(re)));
            max_tanh_vs_erf = std::max(max_tanh_vs_erf, std::fabs(gt_f[i] - ge_f[i]));
            require(gt_bf[i] == float_to_bf16_rn_host(gt_f[i]), "gelu_tanh bf16 rounding mismatch");
            require(ge_bf[i] == float_to_bf16_rn_host(ge_f[i]), "gelu_erf bf16 rounding mismatch");
        }
        require(err_tanh_f < 2e-6f, "gelu_tanh fp32 err=" + std::to_string(err_tanh_f));
        require(err_erf_f < 2e-6f, "gelu_erf fp32 err=" + std::to_string(err_erf_f));
        require(max_tanh_vs_erf > 2e-4f && max_tanh_vs_erf < 1e-3f,
                "expected tanh vs erf diff ~3e-4..5e-4, got " + std::to_string(max_tanh_vs_erf));
        std::cout << "  gelu_tanh vs gelu_erf max_abs_diff on [-3,3]: " << std::scientific
                  << std::setprecision(4) << max_tanh_vs_erf << std::fixed << "\n";
    }

    // 2e. bias_residual_add_fp32 (aligned 1152 + unaligned 333)
    for (uint32_t cols : {1152u, 333u}) {
        const uint32_t rows = 13;
        std::vector<float> x(size_t(rows) * cols), b(cols), res(size_t(rows) * cols), ref(size_t(rows) * cols);
        for (size_t i = 0; i < x.size(); ++i) { x[i] = det_val(i + 10, 2.0f); res[i] = det_val(i + 5000, 3.0f); }
        for (uint32_t c = 0; c < cols; ++c) b[c] = det_val(c + 9000, 0.5f);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c)
                ref[size_t(r) * cols + c] = res[size_t(r) * cols + c] + x[size_t(r) * cols + c] + b[c];
        DevBuf<float> dx(x.size()), db(cols), dres(res.size());
        dx.upload(x); db.upload(b); dres.upload(res);
        bias_residual_add_fp32(dx.ptr, db.ptr, dres.ptr, rows, cols, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync bias_residual_add");
        require(max_abs_diff(dres.download(), ref) < 1e-6f, "bias_residual_add mismatch");
    }

    // 2f. Spec Fix #2: D=72 WMMA vs scalar at BOTH scale=1/sqrt(72) AND scale=1.0f!
    for (float sc : {1.0f / std::sqrt(72.0f), 1.0f}) {
        constexpr uint32_t S = 197, heads = 16, D = 72; // non-multiple of 64 tests tail masking too!
        constexpr size_t cnt = size_t(S) * heads * D;
        std::vector<uint16_t> q(cnt), k(cnt), v(cnt);
        std::vector<double> qd(cnt), kd(cnt), vd(cnt), refd(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            q[i] = float_to_bf16_rn_host(det_val(i + 1, 1.2f));
            k[i] = float_to_bf16_rn_host(det_val(i + 500001, 1.2f));
            v[i] = float_to_bf16_rn_host(det_val(i + 1000001, 1.2f));
            qd[i] = bf16_to_float_host(q[i]);
            kd[i] = bf16_to_float_host(k[i]);
            vd[i] = bf16_to_float_host(v[i]);
        }
        cpu_attention_f64(qd.data(), kd.data(), vd.data(), refd.data(), S, heads, D, double(sc));
        std::vector<float> ref(cnt);
        for (size_t i = 0; i < cnt; ++i) ref[i] = float(refd[i]);

        DevBuf<uint16_t> dq(cnt), dk(cnt), dv(cnt), out_bf_wmma(cnt);
        DevBuf<float> out_wmma(cnt), out_scalar(cnt);
        dq.upload(q); dk.upload(k); dv.upload(v);

        set_force_scalar_attention(false);
        reset_wmma_attention_launch_count();
        vit_tiled_attention_bf16(dq.ptr, dk.ptr, dv.ptr, out_bf_wmma.ptr, out_wmma.ptr, S, heads, D, sc, nullptr);
        const uint64_t wmma_launches = get_wmma_attention_launch_count();
        vit_tiled_attention_bf16_scalar(dq.ptr, dk.ptr, dv.ptr, nullptr, out_scalar.ptr, S, heads, D, sc, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync wmma attn");

        require(wmma_launches == 1u,
                "expected WMMA launch for D=72 scale=" + std::to_string(sc) + ", got " + std::to_string(wmma_launches));
        const auto got_w = out_wmma.download();
        const auto got_s = out_scalar.download();
        const float diff_ws = max_abs_diff(got_w, got_s);
        const float diff_wc = max_abs_diff(got_w, ref);
        require(diff_ws < 1e-4f, "WMMA vs scalar diff=" + std::to_string(diff_ws));
        require(diff_wc < 1e-4f, "WMMA vs CPU FP64 diff=" + std::to_string(diff_wc));
        std::cout << "  WMMA D=72 scale=" << std::setprecision(6) << sc
                  << " launches=" << wmma_launches
                  << " max_abs(WMMA,scalar)=" << std::scientific << std::setprecision(3) << diff_ws
                  << " max_abs(WMMA,CPU64)=" << diff_wc << std::fixed << "\n";
    }
    std::cout << "  PASS\n";
}

// --- Test 3: Synthetic qwen3vl_merger GGUF (BF16, Q8_0, and DeepStack Fail-Closed) ---
void test_synthetic_qwen4_gguf() {
    std::cout << "[test 3] Synthetic qwen3vl_merger GGUF (BF16, Q8_0, DeepStack fail-closed)...\n";

    // 3a. DeepStack fail-closed check
    {
        auto path = write_synthetic_qwen4_gguf("deepstack", false, true);
        bool threw = false;
        try {
            g4::VisionOptions opts{};
            opts.max_soft_tokens = 16;
            (void)g4::inspect_vision(path, opts);
        } catch (const std::runtime_error& e) {
            threw = std::string_view(e.what()).find("DeepStack") != std::string_view::npos;
        }
        std::filesystem::remove(path);
        require(threw, "DeepStack true flag must fail closed");
    }

    // 3b & 3c. Full BF16 and Q8_0 end-to-end forward parity vs CPU FP64
    for (bool use_q8_0 : {false, true}) {
        const std::string tag = use_q8_0 ? "q8_0" : "bf16";
        auto path = write_synthetic_qwen4_gguf(tag, use_q8_0, false);

        g4::VisionOptions opts{};
        opts.max_soft_tokens = 16;
        opts.max_batch_soft_tokens = 32;
        {
        g4::GgufReader gguf(path);
        g4::VisionEncoder enc(gguf, opts);
        require(enc.config().arch == g4::VisionArch::qwen3vl_merger, "arch detection mismatch");
        require(enc.config().pooling_kernel_size == 2u, "spatial_merge_size mismatch");
        require(enc.config().head_dim == 72u, "head_dim mismatch");

        // Build two different-sized images: 96x64 (6 soft tok, 24 patches) and 64x64 (4 soft tok, 16 patches)
        auto make_rgb = [](uint32_t w, uint32_t h, uint32_t s) {
            std::vector<uint8_t> rgb(size_t(w) * h * 3);
            for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = uint8_t((i * 37u + s * 131u) & 255u);
            return rgb;
        };
        const auto popts = g4::make_qwen4_preprocess_options(16);
        auto img0 = g4::preprocess_qwen4_rgb(make_rgb(96, 64, 1), 96, 64, popts);
        auto img1 = g4::preprocess_qwen4_rgb(make_rgb(64, 64, 2), 64, 64, popts);

        g4::PatchInput p0{img0.patches.data(), img0.pos_x.data(), img0.pos_y.data(),
                          img0.geometry.grid_w, img0.geometry.grid_h, img0.geometry.patch_count};
        g4::PatchInput p1{img1.patches.data(), img1.pos_x.data(), img1.pos_y.data(),
                          img1.geometry.grid_w, img1.geometry.grid_h, img1.geometry.patch_count};

        g4::vision_gpu::set_force_scalar_attention(false);
        g4::vision_gpu::reset_wmma_attention_launch_count();
        auto got0 = enc.encode_image_host(p0);
        const uint64_t launches = g4::vision_gpu::get_wmma_attention_launch_count();
        require(launches == enc.config().num_layers,
                tag + " expected " + std::to_string(enc.config().num_layers) + " WMMA launches, got " + std::to_string(launches));

        auto ref0 = cpu_qwen4_vision_forward_f64(
            gguf, enc.config(), p0,
            g4::vision_gpu::GeluMode::tanh_approx,
            g4::vision_gpu::GeluMode::exact_erf);
        const double cos0 = cosine_similarity(got0, ref0);
        const float err0 = max_abs_diff(got0, ref0);
        require(cos0 >= 0.9999, tag + " synthetic cosine too low: " + std::to_string(cos0));

        // Zero-copy device output bit-exact check
        uint32_t dev_soft = 0;
        const float* d_out = enc.encode_image_device(p0, nullptr, dev_soft);
        hip_ok(hipDeviceSynchronize(), "sync device encode");
        require(dev_soft == img0.geometry.soft_token_count, "device soft count mismatch");
        std::vector<float> got0_dev(got0.size());
        hip_ok(hipMemcpy(got0_dev.data(), d_out, got0.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h");
        require(got0_dev == got0, tag + " encode_image_device not bit-exact vs host");

        // Packed varlen batch B=2 parity vs individual encodes
        auto got1 = enc.encode_image_host(p1);
        std::array<g4::PatchInput, 2> batch_in{p0, p1};
        std::vector<uint32_t> soff, scnt;
        auto got_batch = enc.encode_images_host(batch_in, nullptr, &soff, &scnt);
        require(soff.size() == 2 && soff[0] == 0 && soff[1] == img0.geometry.soft_token_count, "batch offsets");
        require(scnt[0] == img0.geometry.soft_token_count && scnt[1] == img1.geometry.soft_token_count, "batch counts");
        const uint32_t Dp = enc.config().projection_dim;
        std::vector<float> b0(got_batch.begin(), got_batch.begin() + ptrdiff_t(scnt[0] * Dp));
        std::vector<float> b1(got_batch.begin() + ptrdiff_t(soff[1] * Dp), got_batch.end());
        const float db0 = max_abs_diff(b0, got0);
        const float db1 = max_abs_diff(b1, got1);
        const double cos_b0 = cosine_similarity(b0, got0);
        const double cos_b1 = cosine_similarity(b1, got1);
        require(db0 <= 1e-5f && db1 <= 1e-5f,
                tag + " varlen batch drift exceeds G2 1e-5: db0=" + std::to_string(db0) +
                " db1=" + std::to_string(db1) + " cos=(" + std::to_string(cos_b0) + "," + std::to_string(cos_b1) + ")");

        // Order invariance: reversed batch {p1, p0} must also match standalone encodes within G2 <= 1e-5!
        std::array<g4::PatchInput, 2> rev_batch{p1, p0};
        std::vector<uint32_t> rsoff, rscnt;
        auto got_rev = enc.encode_images_host(rev_batch, nullptr, &rsoff, &rscnt);
        std::vector<float> rb1(got_rev.begin(), got_rev.begin() + ptrdiff_t(rscnt[0] * Dp));
        std::vector<float> rb0(got_rev.begin() + ptrdiff_t(rsoff[1] * Dp), got_rev.end());
        require(max_abs_diff(rb0, got0) <= 1e-5f && max_abs_diff(rb1, got1) <= 1e-5f,
                tag + " reversed varlen batch order drift exceeds G2 1e-5");

        // Cross-image isolation: perturbing img0 MUST leave img1 0-bit identical in packed mode!
        std::vector<float> mod_p0 = img0.patches;
        for (float& v : mod_p0) v = -v * 0.5f + 0.25f;
        g4::PatchInput p0_mod{mod_p0.data(), img0.pos_x.data(), img0.pos_y.data(),
                              img0.geometry.grid_w, img0.geometry.grid_h, img0.geometry.patch_count};
        std::array<g4::PatchInput, 2> mod_batch{p0_mod, p1};
        auto got_mod = enc.encode_images_host(mod_batch, nullptr);
        std::vector<float> b1_mod(got_mod.begin() + ptrdiff_t(soff[1] * Dp), got_mod.end());
        const float iso_diff = max_abs_diff(b1_mod, b1);
        require(iso_diff == 0.0f, tag + " cross-image attention leakage: " + std::to_string(iso_diff));
        require(enc.encode_alloc_count() == 0, "encode_alloc_count must be 0");

        std::cout << "  synthetic " << tag << ": cos=" << std::setprecision(7) << cos0
                  << " max_abs=" << std::scientific << std::setprecision(3) << err0
                  << " packed_diff=(" << db0 << "," << db1 << ") iso=" << iso_diff
                  << " wmma_launches=" << launches << std::fixed << "\n";
        }
        std::filesystem::remove(path);
    }
    std::cout << "  PASS\n";
}

// --- Test 4: Real mmproj-BF16.gguf Parity, Contrast, Varlen, Zero-Copy & Speed ---
void test_real_mmproj(const std::filesystem::path& mmproj_path) {
    std::cout << "[test 4] Real Qwen4 mmproj: " << mmproj_path.string() << "\n";

    // 4a. Inspect exact weight_bytes & scratch_bytes at 576 and 1024
    for (uint32_t tok : {576u, 1024u}) {
        g4::VisionOptions o{};
        o.max_soft_tokens = tok;
        auto insp = g4::inspect_vision(mmproj_path, o);
        require(insp.config.arch == g4::VisionArch::qwen3vl_merger, "real mmproj arch mismatch");
        require(insp.projection_dim == 2048u, "real mmproj projection_dim != 2048");
        std::cout << "  inspect(@" << tok << "): weight_bytes=" << insp.weight_bytes
                  << " (" << std::fixed << std::setprecision(2) << double(insp.weight_bytes) / (1024.0 * 1024.0) << " MiB)"
                  << " scratch_bytes=" << insp.scratch_bytes
                  << " (" << double(insp.scratch_bytes) / (1024.0 * 1024.0) << " MiB)"
                  << " total=" << double(insp.total_bytes()) / (1024.0 * 1024.0) << " MiB\n";
    }

    // Load encoder once at max_batch_soft_tokens = 1024 (covers 16, 256, 576, 880, 1024!)
    g4::VisionOptions enc_opts{};
    enc_opts.max_soft_tokens = 1024;
    enc_opts.max_batch_soft_tokens = 1024;
    g4::VisionEncoder enc(mmproj_path, enc_opts);

    auto make_synth_rgb = [](uint32_t w, uint32_t h, uint32_t seed) {
        std::vector<uint8_t> rgb(size_t(w) * h * 3);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t idx = (size_t(y) * w + x) * 3;
                rgb[idx + 0] = uint8_t((x * 3u + y * 5u + seed * 29u) & 255u);
                rgb[idx + 1] = uint8_t((x * 7u + y * 2u + seed * 53u) & 255u);
                rgb[idx + 2] = uint8_t((x * 11u + y * 13u + seed * 97u) & 255u);
            }
        }
        return rgb;
    };

    // 4b. Full 27-layer CPU FP64 parity on 128x128 (16 soft tok, 64 patches) + Spec Fix #1 contrast!
    {
        auto rgb = make_synth_rgb(128, 128, 7);
        auto img = g4::preprocess_qwen4_rgb(rgb, 128, 128, g4::make_qwen4_preprocess_options(16));
        require(img.geometry.soft_token_count == 16 && img.geometry.patch_count == 64, "128x128 geom");
        g4::PatchInput p{img.patches.data(), img.pos_x.data(), img.pos_y.data(),
                         img.geometry.grid_w, img.geometry.grid_h, img.geometry.patch_count};

        g4::vision_gpu::set_force_scalar_attention(false);
        g4::vision_gpu::reset_wmma_attention_launch_count();
        auto gpu_wmma = enc.encode_image_host(p);
        require(g4::vision_gpu::get_wmma_attention_launch_count() == 27u, "expected 27 WMMA launches");

        g4::GgufReader gguf(mmproj_path);
        auto cpu_exact = cpu_qwen4_vision_forward_f64(
            gguf, enc.config(), p,
            g4::vision_gpu::GeluMode::tanh_approx,
            g4::vision_gpu::GeluMode::exact_erf);
        auto cpu_all_tanh = cpu_qwen4_vision_forward_f64(
            gguf, enc.config(), p,
            g4::vision_gpu::GeluMode::tanh_approx,
            g4::vision_gpu::GeluMode::tanh_approx);
        auto cpu_all_erf = cpu_qwen4_vision_forward_f64(
            gguf, enc.config(), p,
            g4::vision_gpu::GeluMode::exact_erf,
            g4::vision_gpu::GeluMode::exact_erf);

        const double cos_exact = cosine_similarity(gpu_wmma, cpu_exact);
        const float err_exact = max_abs_diff(gpu_wmma, cpu_exact);
        const double cos_tanh = cosine_similarity(gpu_wmma, cpu_all_tanh);
        const float err_tanh = max_abs_diff(gpu_wmma, cpu_all_tanh);
        const double cos_erf = cosine_similarity(gpu_wmma, cpu_all_erf);
        const float err_erf = max_abs_diff(gpu_wmma, cpu_all_erf);
        const float ref_tanh_diff = max_abs_diff(cpu_exact, cpu_all_tanh);
        const float ref_erf_diff = max_abs_diff(cpu_exact, cpu_all_erf);

        std::cout << "  128x128 (16 tok, 27L) vs CPU FP64:\n"
                  << "    [exact ViT=tanh, merger=erf]: cos=" << std::setprecision(7) << cos_exact
                  << " max_abs=" << std::scientific << std::setprecision(4) << err_exact << "\n"
                  << "    [wrong all-tanh]:             cos=" << std::fixed << std::setprecision(7) << cos_tanh
                  << " max_abs=" << std::scientific << std::setprecision(4) << err_tanh
                  << " (CPU diff vs exact=" << ref_tanh_diff << ")\n"
                  << "    [wrong all-erf]:              cos=" << std::fixed << std::setprecision(7) << cos_erf
                  << " max_abs=" << std::scientific << std::setprecision(4) << err_erf
                  << " (CPU diff vs exact=" << ref_erf_diff << ")\n" << std::fixed;
        require(cos_exact >= 0.9999, "128x128 cosine vs exact CPU FP64 < 0.9999: " + std::to_string(cos_exact));
    }

    // 4c. 512x512, 768x768 (576 tok), 1280x720: WMMA vs scalar, varlen batch, zero-copy device
    for (auto [w, h, budget] : std::array<std::tuple<uint32_t, uint32_t, uint32_t>, 3>{
             {{512, 512, 576}, {768, 768, 576}, {1280, 720, 1024}}}) {
        auto rgb = make_synth_rgb(w, h, w + h);
        auto img = g4::preprocess_qwen4_rgb(rgb, w, h, g4::make_qwen4_preprocess_options(budget));
        g4::PatchInput p{img.patches.data(), img.pos_x.data(), img.pos_y.data(),
                         img.geometry.grid_w, img.geometry.grid_h, img.geometry.patch_count};

        g4::vision_gpu::set_force_scalar_attention(false);
        g4::vision_gpu::reset_wmma_attention_launch_count();
        auto out_wmma = enc.encode_image_host(p);
        require(g4::vision_gpu::get_wmma_attention_launch_count() == 27u, "expected 27 WMMA launches");

        g4::vision_gpu::set_force_scalar_attention(true);
        g4::vision_gpu::reset_wmma_attention_launch_count();
        auto out_scalar = enc.encode_image_host(p);
        require(g4::vision_gpu::get_wmma_attention_launch_count() == 0u, "expected 0 WMMA launches in scalar mode");
        g4::vision_gpu::set_force_scalar_attention(false);

        const double cos_ws = cosine_similarity(out_wmma, out_scalar);
        const float err_ws = max_abs_diff(out_wmma, out_scalar);

        // Zero-copy device bit-exact vs host
        uint32_t n_soft_dev = 0;
        const float* d_ptr = enc.encode_image_device(p, nullptr, n_soft_dev);
        hip_ok(hipDeviceSynchronize(), "sync real device encode");
        require(n_soft_dev == img.geometry.soft_token_count, "real device soft count mismatch");
        std::vector<float> out_dev(out_wmma.size());
        hip_ok(hipMemcpy(out_dev.data(), d_ptr, out_wmma.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h");
        require(out_dev == out_wmma, "real encode_image_device not bit-exact vs host");

        std::cout << "  " << w << "x" << h << " (" << img.geometry.resized_width << "x" << img.geometry.resized_height
                  << ", " << img.geometry.soft_token_count << " soft tok): WMMA vs scalar cos="
                  << std::setprecision(7) << cos_ws << " max_abs=" << std::scientific << std::setprecision(3)
                  << err_ws << std::fixed << " dev==host=BIT_EXACT\n";
        require(cos_ws >= 0.9998, "WMMA vs scalar cosine < 0.9998: " + std::to_string(cos_ws));
    }

    // Repeat determinism + 0 B VRAM delta check on 768x768
    {
        auto img = g4::preprocess_qwen4_rgb(make_synth_rgb(768, 768, 99), 768, 768, g4::make_qwen4_preprocess_options(576));
        g4::PatchInput p{img.patches.data(), img.pos_x.data(), img.pos_y.data(),
                         img.geometry.grid_w, img.geometry.grid_h, img.geometry.patch_count};
        size_t free_before = 0, total_mem = 0, free_after = 0;
        hip_ok(hipMemGetInfo(&free_before, &total_mem), "hipMemGetInfo before");
        auto r0 = enc.encode_image_host(p);
        for (int i = 0; i < 3; ++i) {
            auto ri = enc.encode_image_host(p);
            require(max_abs_diff(ri, r0) == 0.0f, "non-deterministic repeat on real mmproj!");
        }
        hip_ok(hipMemGetInfo(&free_after, &total_mem), "hipMemGetInfo after");
        require(free_after == free_before && enc.encode_alloc_count() == 0, "VRAM delta during real encode");
        std::cout << "  determinism (3x repeat 768x768) & 0 B VRAM delta: BIT_EXACT PASS\n";
    }

    // 4d. Varlen packed multi-image batch parity (512x512 [256] + 768x768 [576] = 832 <= 1024)
    {
        auto imgA = g4::preprocess_qwen4_rgb(make_synth_rgb(512, 512, 11), 512, 512, g4::make_qwen4_preprocess_options(576));
        auto imgB = g4::preprocess_qwen4_rgb(make_synth_rgb(768, 768, 22), 768, 768, g4::make_qwen4_preprocess_options(576));
        g4::PatchInput pA{imgA.patches.data(), imgA.pos_x.data(), imgA.pos_y.data(),
                          imgA.geometry.grid_w, imgA.geometry.grid_h, imgA.geometry.patch_count};
        g4::PatchInput pB{imgB.patches.data(), imgB.pos_x.data(), imgB.pos_y.data(),
                          imgB.geometry.grid_w, imgB.geometry.grid_h, imgB.geometry.patch_count};
        auto sA = enc.encode_image_host(pA);
        auto sB = enc.encode_image_host(pB);
        std::array<g4::PatchInput, 2> both{pA, pB};
        std::vector<uint32_t> soff, scnt;
        auto packed = enc.encode_images_host(both, nullptr, &soff, &scnt);
        const size_t Dp = enc.config().projection_dim;
        std::vector<float> pA_out(packed.begin(), packed.begin() + ptrdiff_t(scnt[0] * Dp));
        std::vector<float> pB_out(packed.begin() + ptrdiff_t(soff[1] * Dp), packed.end());
        const float dA = max_abs_diff(pA_out, sA);
        const float dB = max_abs_diff(pB_out, sB);
        const double cosA = cosine_similarity(pA_out, sA);
        const double cosB = cosine_similarity(pB_out, sB);

        // Cross-image isolation: perturbing imgA MUST leave imgB 0-bit identical in packed mode!
        std::vector<float> mod_A = imgA.patches;
        for (float& v : mod_A) v = -v * 0.5f + 0.25f;
        g4::PatchInput pA_mod{mod_A.data(), imgA.pos_x.data(), imgA.pos_y.data(),
                              imgA.geometry.grid_w, imgA.geometry.grid_h, imgA.geometry.patch_count};
        std::array<g4::PatchInput, 2> both_mod{pA_mod, pB};
        auto packed_mod = enc.encode_images_host(both_mod, nullptr);
        std::vector<float> pB_mod(packed_mod.begin() + ptrdiff_t(soff[1] * Dp), packed_mod.end());
        const float iso_B = max_abs_diff(pB_mod, pB_out);

        // Reversed batch order {pB, pA} must also match standalone encodes within G2 <= 1e-5!
        std::array<g4::PatchInput, 2> rev_both{pB, pA};
        std::vector<uint32_t> rsoff, rscnt;
        auto packed_rev = enc.encode_images_host(rev_both, nullptr, &rsoff, &rscnt);
        std::vector<float> rB_out(packed_rev.begin(), packed_rev.begin() + ptrdiff_t(rscnt[0] * Dp));
        std::vector<float> rA_out(packed_rev.begin() + ptrdiff_t(rsoff[1] * Dp), packed_rev.end());
        const float rdA = max_abs_diff(rA_out, sA);
        const float rdB = max_abs_diff(rB_out, sB);

        std::cout << "  varlen packed (256+576=832 tok): max_abs_A=" << std::scientific << std::setprecision(3)
                  << dA << " (cos=" << std::fixed << std::setprecision(7) << cosA << ")"
                  << " max_abs_B=" << std::scientific << std::setprecision(3) << dB
                  << " (cos=" << std::fixed << std::setprecision(7) << cosB << ")"
                  << " rev=(" << std::scientific << std::setprecision(3) << rdA << "," << rdB << ")"
                  << " cross_img_iso=" << std::scientific << iso_B << std::fixed << "\n";
        require(dA <= 1e-5f && dB <= 1e-5f, "varlen packed drift exceeds G2 max_abs <= 1e-5");
        require(rdA <= 1e-5f && rdB <= 1e-5f, "reversed varlen packed order drift exceeds G2 max_abs <= 1e-5");
        require(iso_B == 0.0f, "cross-image leakage in real mmproj packed batch!");
        require(enc.encode_alloc_count() == 0, "encode_alloc_count != 0");

        // 5-trial median timing for packed B=2 (256+576=832 tok)
        std::vector<uint32_t> doff, dcnt;
        (void)enc.encode_images_device(both, nullptr, doff, dcnt);
        hip_ok(hipDeviceSynchronize(), "batch warmup sync");
        std::array<double, 5> btrials{};
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)enc.encode_images_device(both, nullptr, doff, dcnt);
            hip_ok(hipDeviceSynchronize(), "batch trial sync");
            const auto t1 = std::chrono::steady_clock::now();
            btrials[t] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        std::sort(btrials.begin(), btrials.end());
        std::cout << "  varlen packed (256+576=832 tok) 5-trial median WMMA: "
                  << std::fixed << std::setprecision(2) << btrials[2] << " ms\n";
    }

    // 4e. 5-trial encode timing at 256 / 576 / 1024 soft tokens (WMMA vs scalar)
    std::cout << "  5-trial encode timing (RX 7900 XTX, WMMA vs scalar):\n";
    for (auto [side_px, tok] : std::array<std::pair<uint32_t, uint32_t>, 3>{
             {{512, 256}, {768, 576}, {1024, 1024}}}) {
        auto img = g4::preprocess_qwen4_rgb(make_synth_rgb(side_px, side_px, side_px),
                                            side_px, side_px, g4::make_qwen4_preprocess_options(tok));
        require(img.geometry.soft_token_count == tok, "timing image soft tok mismatch");
        g4::PatchInput p{img.patches.data(), img.pos_x.data(), img.pos_y.data(),
                         img.geometry.grid_w, img.geometry.grid_h, img.geometry.patch_count};
        auto bench = [&](bool scalar) {
            g4::vision_gpu::set_force_scalar_attention(scalar);
            // 1 warmup
            uint32_t n_soft = 0;
            (void)enc.encode_image_device(p, nullptr, n_soft);
            hip_ok(hipDeviceSynchronize(), "warmup sync");
            std::array<double, 5> trials{};
            for (int t = 0; t < 5; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                (void)enc.encode_image_device(p, nullptr, n_soft);
                hip_ok(hipDeviceSynchronize(), "trial sync");
                const auto t1 = std::chrono::steady_clock::now();
                trials[t] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            std::sort(trials.begin(), trials.end());
            return trials[2]; // median of 5 trials
        };
        const double ms_wmma = bench(false);
        const double ms_scalar = bench(true);
        g4::vision_gpu::set_force_scalar_attention(false);
        std::cout << "    " << side_px << "x" << side_px << " (" << tok << " tok, S=" << tok * 4
                  << "): WMMA=" << std::fixed << std::setprecision(2) << ms_wmma
                  << " ms | scalar=" << ms_scalar
                  << " ms | speedup=" << std::setprecision(2) << (ms_scalar / ms_wmma) << "x\n";
    }
    std::cout << "  PASS\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path mmproj_path;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--mmproj" && i + 1 < argc) {
                mmproj_path = argv[++i];
            } else {
                throw std::invalid_argument("unknown argument: " + std::string(arg));
            }
        }

        test_smart_resize_and_preprocess();
        test_kernels_parity();
        test_synthetic_qwen4_gguf();
        if (!mmproj_path.empty()) {
            test_real_mmproj(mmproj_path);
        } else {
            std::cout << "[test 4] Real mmproj test skipped (pass --mmproj <path> to enable)\n";
        }
        std::cout << "ALL qwen4_vision_test CHECKS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
