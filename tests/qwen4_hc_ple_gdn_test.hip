// Comprehensive CPU-reference vs GPU parity test suite for Qwen4-35B-A3B Phase 3A kernels:
//   (a) PLE exact 16-row N-gram hash IDs (ple_eos=248044 vs eos=248046, reset, cross-batch,
//       snapshot restore), IQ4_NL host dequant, PleRowCache (0 MiB & cached), prefill dedup,
//       and GPU PLE forward + 9-token dilated conv1d (dilation=3, T=1 seq vs T=16 chunked)
//   (b) Hyper-Connections hc_init_from_embed, hc_mix_forward (fused Q8_0 decode, fp32_ref,
//       output_hc_mix, multi-token), and hc_combine_inplace vs CPU FP32 reference
//   (c) Gated DeltaNet T=1 sequential (32 steps) vs T=32 prefill vs exact CPU FP32 reference
//       (explicitly verifying h_qk = h % 16 modulo head-sharing and sigmoid(z) gating)
//   (d) MoE 256->top-8 softmax+renorm (incl. tie-breaking & generic fallback), shared expert
//       fused decode + prefill paths, and prefill token-expert bucketing + gather/reduction

#include "../src/models/qwen4_35b/qwen4_35b_kernels.hpp"
#include "g4/gpu_arch.hpp"
#include "g4/quant/gemv_f16.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/soa_repack.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g4::qwen4;
using namespace g4::quant;

namespace {

void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", ctx, hipGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) hip_check(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc");
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const T* src, size_t n = 0) {
        const size_t k = (n == 0) ? count : n;
        if (k > 0) hip_check(hipMemcpy(ptr, src, k * sizeof(T), hipMemcpyHostToDevice), "H2D");
    }
    void download(T* dst, size_t n = 0) const {
        const size_t k = (n == 0) ? count : n;
        if (k > 0) hip_check(hipMemcpy(dst, ptr, k * sizeof(T), hipMemcpyDeviceToHost), "D2H");
    }
    void zero() {
        if (count > 0) hip_check(hipMemset(ptr, 0, count * sizeof(T)), "memset");
    }
};

inline uint16_t f32_to_fp16(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float fp16_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float cpu_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float cpu_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float cpu_softplus(float x) {
    return (x > 20.0f) ? x : std::log1pf(std::exp(x));
}

struct ErrorMetrics {
    float max_abs = 0.0f;
    float rel_l2  = 0.0f;
};

ErrorMetrics compare_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
    if (ref.size() != got.size()) {
        throw std::runtime_error("compare_vecs: size mismatch");
    }
    double num = 0.0;
    double den = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            throw std::runtime_error("compare_vecs: non-finite output at index " + std::to_string(i));
        }
        const float d = std::fabs(ref[i] - got[i]);
        if (d > max_abs) max_abs = d;
        num += static_cast<double>(d) * static_cast<double>(d);
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const float rel = (den > 0.0) ? static_cast<float>(std::sqrt(num / den)) : static_cast<float>(std::sqrt(num));
    return {max_abs, rel};
}

// Quantize float matrix [rows, cols] to Q8_0 and also return exact dequantized FP32 weights.
void make_q8_0_matrix(std::mt19937& rng,
                      int rows,
                      int cols,
                      float scale_std,
                      std::vector<uint8_t>& raw_q8,
                      std::vector<float>& deq_f32) {
    std::normal_distribution<float> dist(0.0f, scale_std);
    const int nb = cols / 32;
    raw_q8.resize(static_cast<size_t>(rows) * nb * sizeof(BlockQ8_0));
    deq_f32.resize(static_cast<size_t>(rows) * cols);

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = dist(rng);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const float d = amax / 127.0f;
            const uint16_t d_bits = f32_to_fp16(d);
            const float d_f16 = fp16_to_f32(d_bits);
            const float id = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;

            BlockQ8_0 blk{};
            blk.d = d_bits;
            for (int i = 0; i < 32; ++i) {
                int qi = static_cast<int>(std::nearbyint(vals[i] * id));
                qi = std::max(-127, std::min(127, qi));
                blk.qs[i] = static_cast<int8_t>(qi);
                deq_f32[static_cast<size_t>(r) * cols + b * 32 + i] = d_f16 * static_cast<float>(qi);
            }
            std::memcpy(raw_q8.data() + (static_cast<size_t>(r) * nb + b) * sizeof(BlockQ8_0),
                        &blk, sizeof(BlockQ8_0));
        }
    }
}

void make_bf16_matrix(std::mt19937& rng,
                      int rows,
                      int cols,
                      float scale_std,
                      std::vector<uint16_t>& raw_bf16,
                      std::vector<float>& deq_f32) {
    std::normal_distribution<float> dist(0.0f, scale_std);
    const size_t n = static_cast<size_t>(rows) * cols;
    raw_bf16.resize(n);
    deq_f32.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t bits = f32_to_bf16(dist(rng));
        raw_bf16[i] = bits;
        deq_f32[i] = bf16_to_f32(bits);
    }
}

void cpu_matmul(const std::vector<float>& x, // [T, K]
                const std::vector<float>& w, // [M, K]
                std::vector<float>& y,       // [T, M]
                int T, int M, int K) {
    y.assign(static_cast<size_t>(T) * M, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            const float* xr = x.data() + static_cast<size_t>(t) * K;
            const float* wr = w.data() + static_cast<size_t>(m) * K;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            }
            y[static_cast<size_t>(t) * M + m] = static_cast<float>(acc);
        }
    }
}

void cpu_rmsnorm(const float* x, const float* w, float* y, int dim, float eps) {
    double sq = 0.0;
    for (int i = 0; i < dim; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(dim)) + eps);
    for (int i = 0; i < dim; ++i) {
        y[i] = x[i] * inv * (w ? w[i] : 1.0f);
    }
}

// ============================================================================
// Test (a): PLE Hash IDs, IQ4_NL Dequant, Row Cache, Dedup, GPU PLE & Dilated Conv
// ============================================================================

void ref_ple_hash_sequence(const std::vector<int32_t>& seq,
                           const PleHashConfig& cfg,
                           std::vector<int32_t>& out_rows) {
    out_rows.resize(seq.size() * 16u);
    for (size_t p = 0; p < seq.size(); ++p) {
        int64_t ctx[3];
        ctx[0] = seq[p];
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            const int32_t t = (cut || p < static_cast<size_t>(s)) ? -1 : seq[p - static_cast<size_t>(s)];
            cut = cut || (t < 0) || (t == cfg.ple_eos_id);
            ctx[s] = cut ? cfg.ple_eos_id : t;
        }
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.multipliers[j];
            }
            for (int g = 0; g < 8; ++g) {
                const int h = (n - 2) * 8 + g;
                out_rows[p * 16u + static_cast<size_t>(h)] = static_cast<int32_t>(
                    (mixed % cfg.head_vocab_sizes[static_cast<size_t>(h)]) +
                    cfg.head_offsets[static_cast<size_t>(h)]);
            }
        }
    }
}

void test_ple_hash_and_cache() {
    std::printf("[Test A1] PLE 16-row hash IDs (ple_eos=248044 vs eos=248046, reset, cross-batch, snapshot)...\n");
    PleHashConfig cfg{};
    // Sequence explicitly exercising start-of-seq, normal tokens, tokenizer.eos (248046),
    // ple.eos (248044) as current token AND as predecessor p-1 / p-2!
    const std::vector<int32_t> seq = {
        100, 200, kDefaultEosTokenId, 300, 400,
        kPleEosTokenId, 500, 600, 700,
        kDefaultEosTokenId, kPleEosTokenId, kPleEosTokenId, 800
    };

    std::vector<int32_t> ref_rows;
    ref_ple_hash_sequence(seq, cfg, ref_rows);

    // 1. Single-shot batch hash
    PleTokenHistory hist_full{};
    std::vector<int32_t> full_rows(seq.size() * 16u);
    compute_ple_row_ids(seq.data(), static_cast<int>(seq.size()), hist_full, cfg, full_rows.data());
    if (full_rows != ref_rows) {
        throw std::runtime_error("PLE single-shot hash mismatch vs reference");
    }

    // 2. Verify tokenizer.eos (248046) does NOT cut context at position 3 (seq[2]=248046, seq[1]=200)
    //    whereas ple_eos (248044) DOES cut context at position 6 (seq[5]=248044)
    {
        // Position 3: ctx should be [300, 248046, 200], NOT [300, 248044, 248044]!
        const uint64_t m2_no_cut = (300ULL * cfg.multipliers[0]) ^ (248046ULL * cfg.multipliers[1]);
        const int32_t expected_h0 = static_cast<int32_t>((m2_no_cut % cfg.head_vocab_sizes[0]) + cfg.head_offsets[0]);
        if (full_rows[3 * 16 + 0] != expected_h0) {
            throw std::runtime_error("PLE incorrectly cut on tokenizer.eos=248046");
        }
        // Position 5 (cur = 248044): current token MUST NOT be cut; ctx = [248044, 400, 300]!
        const uint64_t m2_self = (248044ULL * cfg.multipliers[0]) ^ (400ULL * cfg.multipliers[1]);
        const uint64_t m3_self = m2_self ^ (300ULL * cfg.multipliers[2]);
        const int32_t exp_self_h8 = static_cast<int32_t>((m3_self % cfg.head_vocab_sizes[8]) + cfg.head_offsets[8]);
        if (full_rows[5 * 16 + 8] != exp_self_h8) {
            throw std::runtime_error("PLE incorrectly cut current token when cur==248044");
        }
        // Position 6 (cur = 500, p-1 = 248044, p-2 = 400): p-1 cut forces p-2 to 248044 too!
        const uint64_t m3_cut = (500ULL * cfg.multipliers[0]) ^
                                (248044ULL * cfg.multipliers[1]) ^
                                (248044ULL * cfg.multipliers[2]);
        const int32_t exp_cut_h8 = static_cast<int32_t>((m3_cut % cfg.head_vocab_sizes[8]) + cfg.head_offsets[8]);
        if (full_rows[6 * 16 + 8] != exp_cut_h8) {
            throw std::runtime_error("PLE p-1=248044 did not cascade cut to p-2");
        }
    }

    // 3. Cross-batch split (chunks of 1, 2, 3, 4, 3) + snapshot restore + session reset
    PleTokenHistory hist_chunk{};
    std::vector<int32_t> chunk_rows(seq.size() * 16u);
    const int chunks[] = {1, 2, 3, 4, 3};
    int pos = 0;
    PleTokenHistory snap_at_6{};
    for (int sz : chunks) {
        if (pos == 6) snap_at_6 = hist_chunk;
        compute_ple_row_ids(seq.data() + pos, sz, hist_chunk, cfg, chunk_rows.data() + pos * 16);
        pos += sz;
    }
    if (chunk_rows != ref_rows) {
        throw std::runtime_error("PLE cross-batch hash mismatch vs single-shot");
    }

    // Snapshot restore at pos=6 and replay remaining tokens
    PleTokenHistory restored = snap_at_6;
    std::vector<int32_t> tail_rows((seq.size() - 6u) * 16u);
    compute_ple_row_ids(seq.data() + 6, static_cast<int>(seq.size() - 6), restored, cfg, tail_rows.data());
    for (size_t i = 0; i < tail_rows.size(); ++i) {
        if (tail_rows[i] != ref_rows[6u * 16u + i]) {
            throw std::runtime_error("PLE snapshot restore hash mismatch");
        }
    }

    // Session reset
    restored.reset();
    std::vector<int32_t> reset_rows(3 * 16);
    compute_ple_row_ids(seq.data(), 3, restored, cfg, reset_rows.data());
    for (size_t i = 0; i < reset_rows.size(); ++i) {
        if (reset_rows[i] != ref_rows[i]) {
            throw std::runtime_error("PLE session reset hash mismatch");
        }
    }

    // 4. IQ4_NL host dequant + PleRowCache (0 MiB vs 1 MiB) + prefill deduplication
    std::printf("[Test A2] IQ4_NL host dequantizer, PleRowCache (0 MiB & 1 MiB), and prefill dedup...\n");
    std::mt19937 rng(42);
    const int kFakeTableRows = 256;
    std::vector<uint8_t> fake_table(static_cast<size_t>(kFakeTableRows) * kPleRowBytesIq4Nl);
    for (auto& b : fake_table) b = static_cast<uint8_t>(rng() & 0xFFu);
    // Set valid finite FP16 scales in every block
    for (int r = 0; r < kFakeTableRows; ++r) {
        for (int b = 0; b < 4; ++b) {
            const uint16_t d = f32_to_fp16(0.01f * static_cast<float>((r % 17) + 1));
            std::memcpy(fake_table.data() + r * kPleRowBytesIq4Nl + b * 18, &d, 2);
        }
    }

    // Build repeated row_ids to test deduplication
    const int T_dedup = 8;
    std::vector<int32_t> dup_row_ids(T_dedup * 16);
    for (int i = 0; i < T_dedup * 16; ++i) {
        dup_row_ids[i] = (i * 7) % 32; // only 32 unique rows out of 128 slots!
    }

    size_t io_reads_uncached = 0;
    PleRowReadFn read_fn_uncached = [&](int32_t rid, uint8_t* dst72) {
        ++io_reads_uncached;
        std::memcpy(dst72, fake_table.data() + static_cast<size_t>(rid) * kPleRowBytesIq4Nl, kPleRowBytesIq4Nl);
    };
    PleRowCache cache_zero(0);
    if (cache_zero.memory_bytes() != 0 || cache_zero.capacity_rows() != 0) {
        throw std::runtime_error("PleRowCache(0) must allocate 0 bytes");
    }
    std::vector<float> emb_uncached(T_dedup * kPleEmbDim);
    const size_t uniq = gather_ple_embeddings_f32(dup_row_ids.data(), T_dedup, &cache_zero,
                                                  read_fn_uncached, emb_uncached.data());
    if (uniq != 32 || io_reads_uncached != 32) {
        throw std::runtime_error("Prefill dedup failed: expected 32 unique reads");
    }

    // Cached path (1 MiB): first pass warms 32 misses, second pass gets 32 hits & 0 IO reads!
    size_t io_reads_cached = 0;
    PleRowReadFn read_fn_cached = [&](int32_t rid, uint8_t* dst72) {
        ++io_reads_cached;
        std::memcpy(dst72, fake_table.data() + static_cast<size_t>(rid) * kPleRowBytesIq4Nl, kPleRowBytesIq4Nl);
    };
    PleRowCache cache_1m(1);
    if (cache_1m.memory_bytes() > (1ull << 20)) {
        throw std::runtime_error("PleRowCache(1) exceeded 1 MiB budget");
    }
    std::vector<float> emb_cached_1(T_dedup * kPleEmbDim);
    std::vector<float> emb_cached_2(T_dedup * kPleEmbDim);
    gather_ple_embeddings_f32(dup_row_ids.data(), T_dedup, &cache_1m, read_fn_cached, emb_cached_1.data());
    gather_ple_embeddings_f32(dup_row_ids.data(), T_dedup, &cache_1m, read_fn_cached, emb_cached_2.data());
    if (io_reads_cached != 32 || cache_1m.hits() != 32 || cache_1m.misses() != 32) {
        throw std::runtime_error("PleRowCache hit/miss count mismatch");
    }
    if (emb_uncached != emb_cached_1 || emb_uncached != emb_cached_2) {
        throw std::runtime_error("PleRowCache output mismatch vs uncached");
    }

    // Verify F16 gather matches exact IEEE-754 binary16 rounding of F32 gather bit-for-bit
    std::vector<uint16_t> emb_f16(T_dedup * kPleEmbDim);
    gather_ple_embeddings_f16(dup_row_ids.data(), T_dedup, &cache_1m, read_fn_cached, emb_f16.data());
    float max_f16_rel = 0.0f;
    for (size_t i = 0; i < emb_uncached.size(); ++i) {
        if (emb_f16[i] != f32_to_fp16(emb_uncached[i])) {
            throw std::runtime_error("IQ4_NL F16 dequant bit mismatch vs __float2half");
        }
        const float denom = std::max(1.0f, std::fabs(emb_uncached[i]));
        max_f16_rel = std::max(max_f16_rel, std::fabs(emb_uncached[i] - fp16_to_f32(emb_f16[i])) / denom);
    }
    if (max_f16_rel > 5e-4f) {
        throw std::runtime_error("IQ4_NL F16 dequant relative error too large");
    }
    std::printf("  PASS (dedup=32/128, cache_1MiB=%zu B, hits=32/32, f16_bit_exact=YES, max_rel=%.2e)\n",
                cache_1m.memory_bytes(), max_f16_rel);
}

void test_ple_gpu_forward_and_dilated_conv() {
    std::printf("[Test A3] GPU PLE forward + 9-token dilated conv1d (dilation=3, T=1 seq vs T=16 chunked vs CPU)...\n");
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const int T = 16;
    std::vector<float> h_emb(T * kPleEmbDim);
    std::vector<float> h_res_init(T * kHcHidden);
    std::vector<float> h_wn_key(kHcHidden), h_wn_query(kHcHidden), h_wn_conv(kHcHidden);
    std::vector<float> h_conv_state_init(kPleConvHistory * kHcHidden);
    for (auto& v : h_emb) v = dist(rng);
    for (auto& v : h_res_init) v = dist(rng);
    for (int i = 0; i < kHcHidden; ++i) {
        h_wn_key[i]   = 0.8f + 0.4f * dist(rng);
        h_wn_query[i] = 0.8f + 0.4f * dist(rng);
        h_wn_conv[i]  = 0.8f + 0.4f * dist(rng);
    }
    for (auto& v : h_conv_state_init) v = dist(rng);

    std::vector<uint16_t> h_ple_key_bf16, h_ple_val_bf16;
    std::vector<float> h_ple_key_f32, h_ple_val_f32;
    make_bf16_matrix(rng, kHcHidden, kPleEmbDim, 0.04f, h_ple_key_bf16, h_ple_key_f32);
    make_bf16_matrix(rng, kHidden,   kPleEmbDim, 0.04f, h_ple_val_bf16, h_ple_val_f32);

    std::vector<uint16_t> h_conv_w_f16(kHcHidden * 4);
    std::vector<float> h_conv_w_f32(kHcHidden * 4);
    for (size_t i = 0; i < h_conv_w_f16.size(); ++i) {
        h_conv_w_f16[i] = f32_to_fp16(dist(rng) * 0.5f);
        h_conv_w_f32[i] = fp16_to_f32(h_conv_w_f16[i]);
    }

    // Exact CPU FP32 reference for all T=16 tokens
    std::vector<float> ref_key, ref_val;
    cpu_matmul(h_emb, h_ple_key_f32, ref_key, T, kHcHidden, kPleEmbDim);
    cpu_matmul(h_emb, h_ple_val_f32, ref_val, T, kHidden,   kPleEmbDim);

    std::vector<float> ref_res = h_res_init;
    std::vector<float> ref_state = h_conv_state_init;
    std::vector<float> tmp_k(kHidden), tmp_q(kHidden), tmp_g(kHidden), tmp_n(kHcHidden);
    std::vector<float> ref_gated(T * kHcHidden), ref_normed(T * kHcHidden);

    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < kHcCount; ++c) {
            const size_t off = (static_cast<size_t>(t) * kHcCount + c) * kHidden;
            const size_t woff = static_cast<size_t>(c) * kHidden;
            cpu_rmsnorm(ref_key.data() + off, h_wn_key.data() + woff, tmp_k.data(), kHidden, kRmsEps);
            cpu_rmsnorm(ref_res.data() + off, h_wn_query.data() + woff, tmp_q.data(), kHidden, kRmsEps);
            double dot = 0.0;
            for (int d = 0; d < kHidden; ++d) dot += static_cast<double>(tmp_k[d]) * static_cast<double>(tmp_q[d]);
            const float s = static_cast<float>(dot) / std::sqrt(static_cast<float>(kHidden));
            const float sgn_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float gate = cpu_sigmoid(sgn_s * std::sqrt(std::max(std::fabs(s), 1e-6f)));
            for (int d = 0; d < kHidden; ++d) {
                const float gv = ref_val[static_cast<size_t>(t) * kHidden + d] * gate;
                ref_gated[off + d] = gv;
                tmp_g[d] = gv;
            }
            cpu_rmsnorm(tmp_g.data(), h_wn_conv.data() + woff, ref_normed.data() + off, kHidden, kRmsEps);
        }
        // Dilated conv1d (dilation = 3, taps t-9, t-6, t-3, t)
        for (int ch = 0; ch < kHcHidden; ++ch) {
            const float w0 = h_conv_w_f32[ch * 4 + 0];
            const float w1 = h_conv_w_f32[ch * 4 + 1];
            const float w2 = h_conv_w_f32[ch * 4 + 2];
            const float w3 = h_conv_w_f32[ch * 4 + 3];
            const float x_cur = ref_normed[static_cast<size_t>(t) * kHcHidden + ch];
            const float conv = w0 * ref_state[0 * kHcHidden + ch] +
                               w1 * ref_state[3 * kHcHidden + ch] +
                               w2 * ref_state[6 * kHcHidden + ch] +
                               w3 * x_cur;
            ref_res[static_cast<size_t>(t) * kHcHidden + ch] +=
                ref_gated[static_cast<size_t>(t) * kHcHidden + ch] + cpu_silu(conv);
            for (int s = 0; s < kPleConvHistory - 1; ++s) {
                ref_state[static_cast<size_t>(s) * kHcHidden + ch] =
                    ref_state[static_cast<size_t>(s + 1) * kHcHidden + ch];
            }
            ref_state[(kPleConvHistory - 1) * kHcHidden + ch] = x_cur;
        }
    }

    // Upload weights & inputs to GPU
    DevBuf<uint16_t> d_ple_key(h_ple_key_bf16.size()); d_ple_key.upload(h_ple_key_bf16.data());
    DevBuf<uint16_t> d_ple_val(h_ple_val_bf16.size()); d_ple_val.upload(h_ple_val_bf16.data());
    DevBuf<float> d_wn_key(kHcHidden);   d_wn_key.upload(h_wn_key.data());
    DevBuf<float> d_wn_query(kHcHidden); d_wn_query.upload(h_wn_query.data());
    DevBuf<float> d_wn_conv(kHcHidden);  d_wn_conv.upload(h_wn_conv.data());
    DevBuf<uint16_t> d_conv_w(h_conv_w_f16.size()); d_conv_w.upload(h_conv_w_f16.data());
    DevBuf<float> d_emb(h_emb.size()); d_emb.upload(h_emb.data());

    TensorRef key_ref{d_ple_key.ptr, GgmlType::BF16, kHcHidden, kPleEmbDim, 1};
    TensorRef val_ref{d_ple_val.ptr, GgmlType::BF16, kHidden,   kPleEmbDim, 1};

    DevBuf<float> d_sc_key(T * kHcHidden), d_sc_val(T * kHidden), d_sc_gated(T * kHcHidden), d_sc_normed(T * kHcHidden);
    PleForwardScratch sc{d_sc_key.ptr, d_sc_val.ptr, d_sc_gated.ptr, d_sc_normed.ptr};

    // Run 1: Chunked T=16 prefill (via QuantBlas)
    QuantBlas blas;
    DevBuf<float> d_res_chunk(h_res_init.size()); d_res_chunk.upload(h_res_init.data());
    DevBuf<float> d_state_chunk(h_conv_state_init.size()); d_state_chunk.upload(h_conv_state_init.data());
    ple_forward(d_emb.ptr, key_ref, val_ref,
                d_wn_key.ptr, d_wn_query.ptr, d_wn_conv.ptr,
                d_conv_w.ptr, d_state_chunk.ptr, d_res_chunk.ptr,
                sc, T, kHcCount, kHidden, kRmsEps, nullptr, &blas, GemvActMode::q8_1_dp4a);
    hip_check(hipDeviceSynchronize(), "ple chunk sync");
    std::vector<float> got_res_chunk(T * kHcHidden), got_state_chunk(h_conv_state_init.size());
    d_res_chunk.download(got_res_chunk.data());
    d_state_chunk.download(got_state_chunk.data());

    // Run 2: Sequential T=1 decode (16 steps)
    DevBuf<float> d_res_seq(h_res_init.size()); d_res_seq.upload(h_res_init.data());
    DevBuf<float> d_state_seq(h_conv_state_init.size()); d_state_seq.upload(h_conv_state_init.data());
    for (int t = 0; t < T; ++t) {
        ple_forward(d_emb.ptr + t * kPleEmbDim, key_ref, val_ref,
                    d_wn_key.ptr, d_wn_query.ptr, d_wn_conv.ptr,
                    d_conv_w.ptr, d_state_seq.ptr, d_res_seq.ptr + t * kHcHidden,
                    sc, 1, kHcCount, kHidden, kRmsEps, nullptr, nullptr, GemvActMode::fp32_ref);
    }
    hip_check(hipDeviceSynchronize(), "ple seq sync");
    std::vector<float> got_res_seq(T * kHcHidden), got_state_seq(h_conv_state_init.size());
    d_res_seq.download(got_res_seq.data());
    d_state_seq.download(got_state_seq.data());

    const auto err_seq_ref   = compare_vecs(ref_res, got_res_seq);
    const auto err_chunk_ref = compare_vecs(ref_res, got_res_chunk);
    const auto err_seq_chunk = compare_vecs(got_res_seq, got_res_chunk);
    const auto err_st_seq    = compare_vecs(ref_state, got_state_seq);
    const auto err_st_chunk  = compare_vecs(got_state_seq, got_state_chunk);
    std::printf("  PASS (seq vs ref: max=%.2e rel=%.2e | chunk vs ref: max=%.2e rel=%.2e | seq vs chunk: max=%.2e state=%.2e)\n",
                err_seq_ref.max_abs, err_seq_ref.rel_l2,
                err_chunk_ref.max_abs, err_chunk_ref.rel_l2,
                err_seq_chunk.max_abs, err_st_chunk.max_abs);
    if (err_seq_ref.max_abs > 5e-4f || err_chunk_ref.max_abs > 2e-3f ||
        err_seq_chunk.max_abs > 2e-3f || err_st_seq.max_abs > 5e-4f || err_st_chunk.max_abs > 2e-3f) {
        throw std::runtime_error("PLE GPU parity tolerance exceeded");
    }
}

// ============================================================================
// Test (b): Hyper-Connections hc_init, hc_mix (fused Q8_0 + fp32_ref + output_hc), hc_combine
// ============================================================================

void test_hyper_connections() {
    std::printf("[Test B] Hyper-Connections (hc_init, fused Q8_0 hc_mix, fp32_ref, output_hc_mix, hc_combine)...\n");
    std::mt19937 rng(456);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    const int T_dec = 1;
    const int T_pre = 8;

    std::vector<float> h_embed(T_pre * kHidden);
    std::vector<float> h_res_hc(T_pre * kHcHidden);
    std::vector<float> h_w_norm(kHcHidden);
    std::vector<float> h_block_out(T_pre * kHidden);
    for (auto& v : h_embed) v = dist(rng);
    for (auto& v : h_res_hc) v = dist(rng);
    for (auto& v : h_w_norm) v = 0.7f + 0.5f * dist(rng);
    for (auto& v : h_block_out) v = dist(rng);

    // Test hc_init_from_embed
    DevBuf<float> d_embed(h_embed.size()); d_embed.upload(h_embed.data());
    DevBuf<float> d_init_out(T_pre * kHcHidden);
    hc_init_from_embed(d_embed.ptr, d_init_out.ptr, T_pre, kHcCount, kHidden);
    hip_check(hipDeviceSynchronize(), "hc_init sync");
    std::vector<float> got_init(T_pre * kHcHidden);
    d_init_out.download(got_init.data());
    for (int t = 0; t < T_pre; ++t) {
        for (int c = 0; c < kHcCount; ++c) {
            for (int d = 0; d < kHidden; ++d) {
                if (got_init[(t * kHcCount + c) * kHidden + d] != h_embed[t * kHidden + d]) {
                    throw std::runtime_error("hc_init_from_embed mismatch");
                }
            }
        }
    }

    // Q8_0 matrices for w_down_inject [260, 8192] and w_up [8192, 256]
    std::vector<uint8_t> raw_down, raw_up;
    std::vector<float> deq_down, deq_up;
    make_q8_0_matrix(rng, kHcDownInjectRows, kHcHidden, 0.03f, raw_down, deq_down);
    make_q8_0_matrix(rng, kHcHidden, kHcLowRank, 0.05f, raw_up, deq_up);

    // Exact CPU reference for hc_mix on T_pre tokens (first token = T_dec)
    std::vector<float> ref_xn(T_pre * kHcHidden);
    for (int t = 0; t < T_pre; ++t) {
        for (int c = 0; c < kHcCount; ++c) {
            const size_t off = (static_cast<size_t>(t) * kHcCount + c) * kHidden;
            cpu_rmsnorm(h_res_hc.data() + off, h_w_norm.data() + static_cast<size_t>(c) * kHidden,
                        ref_xn.data() + off, kHidden, kRmsEps);
        }
    }
    std::vector<float> ref_lo_inj;
    cpu_matmul(ref_xn, deq_down, ref_lo_inj, T_pre, kHcDownInjectRows, kHcHidden);
    std::vector<float> ref_lo_silu(T_pre * kHcLowRank);
    std::vector<float> ref_inject(T_pre * kHcCount);
    for (int t = 0; t < T_pre; ++t) {
        for (int r = 0; r < kHcLowRank; ++r) {
            ref_lo_silu[t * kHcLowRank + r] = cpu_silu(0.25f * ref_lo_inj[t * kHcDownInjectRows + r]);
        }
        for (int c = 0; c < kHcCount; ++c) {
            ref_inject[t * kHcCount + c] = 0.25f * ref_lo_inj[t * kHcDownInjectRows + kHcLowRank + c];
        }
    }
    std::vector<float> ref_gate;
    cpu_matmul(ref_lo_silu, deq_up, ref_gate, T_pre, kHcHidden, kHcLowRank);
    std::vector<float> ref_mixed(T_pre * kHidden, 0.0f);
    for (int t = 0; t < T_pre; ++t) {
        for (int d = 0; d < kHidden; ++d) {
            float sum = 0.0f;
            for (int c = 0; c < kHcCount; ++c) {
                const size_t idx = (static_cast<size_t>(t) * kHcCount + c) * kHidden + d;
                sum += ref_xn[idx] * cpu_sigmoid(ref_gate[idx]);
            }
            ref_mixed[t * kHidden + d] = 0.25f * sum;
        }
    }

    DevBuf<float> d_res(h_res_hc.size()); d_res.upload(h_res_hc.data());
    DevBuf<float> d_wn(h_w_norm.size());  d_wn.upload(h_w_norm.data());
    DevBuf<uint8_t> d_down(raw_down.size()); d_down.upload(raw_down.data());
    DevBuf<uint8_t> d_up(raw_up.size());     d_up.upload(raw_up.data());
    TensorRef down_ref{d_down.ptr, GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
    TensorRef down_head_ref{d_down.ptr, GgmlType::Q8_0, kHcLowRank, kHcHidden, 1}; // output_hc_mix (first 256 rows)
    TensorRef up_ref{d_up.ptr, GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};

    DevBuf<float> d_sc_xn(T_pre * kHcHidden);
    DevBuf<BlockQ8_1> d_sc_xn_q8(T_pre * (kHcHidden / 32));
    DevBuf<float> d_sc_lo_inj(T_pre * kHcDownInjectRows);
    DevBuf<float> d_sc_lo_silu(T_pre * kHcLowRank);
    DevBuf<float> d_sc_gate(T_pre * kHcHidden);
    HcMixScratch sc{d_sc_xn.ptr, d_sc_xn_q8.ptr, d_sc_lo_inj.ptr, d_sc_lo_silu.ptr, d_sc_gate.ptr};

    DevBuf<float> d_mixed(T_pre * kHidden);
    DevBuf<float> d_inject(T_pre * kHcCount);

    // 1. Fused Q8_0 B=1 decode path (3 launches, zero global gate buffer!)
    hc_mix_forward(d_res.ptr, d_wn.ptr, down_ref, up_ref, d_mixed.ptr, d_inject.ptr, sc,
                   T_dec, kHcCount, kHidden, kHcLowRank, kRmsEps, nullptr, nullptr, GemvActMode::q8_1_dp4a);
    hip_check(hipDeviceSynchronize(), "hc_mix decode fused sync");
    std::vector<float> got_mixed_dec(kHidden), got_inj_dec(kHcCount);
    d_mixed.download(got_mixed_dec.data(), kHidden);
    d_inject.download(got_inj_dec.data(), kHcCount);
    std::vector<float> ref_mixed_t0(ref_mixed.begin(), ref_mixed.begin() + kHidden);
    std::vector<float> ref_inj_t0(ref_inject.begin(), ref_inject.begin() + kHcCount);
    const auto err_dec_m = compare_vecs(ref_mixed_t0, got_mixed_dec);
    const auto err_dec_i = compare_vecs(ref_inj_t0, got_inj_dec);

    // 2. Exact FP32-activation decode path
    hc_mix_forward(d_res.ptr, d_wn.ptr, down_ref, up_ref, d_mixed.ptr, d_inject.ptr, sc,
                   T_dec, kHcCount, kHidden, kHcLowRank, kRmsEps, nullptr, nullptr, GemvActMode::fp32_ref);
    hip_check(hipDeviceSynchronize(), "hc_mix fp32_ref sync");
    std::vector<float> got_mixed_ref(kHidden), got_inj_ref(kHcCount);
    d_mixed.download(got_mixed_ref.data(), kHidden);
    d_inject.download(got_inj_ref.data(), kHcCount);
    const auto err_fp32_m = compare_vecs(ref_mixed_t0, got_mixed_ref);
    const auto err_fp32_i = compare_vecs(ref_inj_t0, got_inj_ref);

    // 3. output_hc_mix (inject == nullptr, w_down [256, 8192]) fused Q8_0 B=1
    hc_mix_forward(d_res.ptr, d_wn.ptr, down_head_ref, up_ref, d_mixed.ptr, nullptr, sc,
                   T_dec, kHcCount, kHidden, kHcLowRank, kRmsEps, nullptr, nullptr, GemvActMode::q8_1_dp4a);
    hip_check(hipDeviceSynchronize(), "output_hc_mix sync");
    std::vector<float> got_head_mixed(kHidden);
    d_mixed.download(got_head_mixed.data(), kHidden);
    const auto err_head_m = compare_vecs(ref_mixed_t0, got_head_mixed);

    // 4. Prefill T=8 via QuantBlas
    QuantBlas blas;
    hc_mix_forward(d_res.ptr, d_wn.ptr, down_ref, up_ref, d_mixed.ptr, d_inject.ptr, sc,
                   T_pre, kHcCount, kHidden, kHcLowRank, kRmsEps, nullptr, &blas, GemvActMode::q8_1_dp4a);
    hip_check(hipDeviceSynchronize(), "hc_mix prefill sync");
    std::vector<float> got_mixed_pre(T_pre * kHidden), got_inj_pre(T_pre * kHcCount);
    d_mixed.download(got_mixed_pre.data());
    d_inject.download(got_inj_pre.data());
    const auto err_pre_m = compare_vecs(ref_mixed, got_mixed_pre);
    const auto err_pre_i = compare_vecs(ref_inject, got_inj_pre);

    // 5. hc_combine_inplace
    std::vector<float> ref_comb = h_res_hc;
    for (int t = 0; t < T_pre; ++t) {
        for (int c = 0; c < kHcCount; ++c) {
            const float w = 2.0f * cpu_sigmoid(ref_inject[t * kHcCount + c]);
            for (int d = 0; d < kHidden; ++d) {
                ref_comb[(t * kHcCount + c) * kHidden + d] += h_block_out[t * kHidden + d] * w;
            }
        }
    }
    DevBuf<float> d_blk(h_block_out.size()); d_blk.upload(h_block_out.data());
    DevBuf<float> d_inj_ref(ref_inject.size()); d_inj_ref.upload(ref_inject.data());
    hc_combine_inplace(d_res.ptr, d_blk.ptr, d_inj_ref.ptr, T_pre, kHcCount, kHidden);
    hip_check(hipDeviceSynchronize(), "hc_combine sync");
    std::vector<float> got_comb(T_pre * kHcHidden);
    d_res.download(got_comb.data());
    const auto err_comb = compare_vecs(ref_comb, got_comb);

    // 6. Fused hc_combine_and_norm_q8_1 + hc_mix_from_norm_forward + mixed_q8_out parity (B=1 & B=4)
    std::vector<float> ref_comb_xn(T_pre * kHcHidden);
    for (int t = 0; t < T_pre; ++t) {
        for (int c = 0; c < kHcCount; ++c) {
            const size_t off = (static_cast<size_t>(t) * kHcCount + c) * kHidden;
            cpu_rmsnorm(ref_comb.data() + off, h_w_norm.data() + static_cast<size_t>(c) * kHidden,
                        ref_comb_xn.data() + off, kHidden, kRmsEps);
        }
    }
    d_res.upload(h_res_hc.data());
    hc_combine_and_norm_q8_1(d_res.ptr, d_blk.ptr, d_inj_ref.ptr, d_wn.ptr,
                             d_sc_xn.ptr, d_sc_xn_q8.ptr, 4, kHcCount, kHidden, kRmsEps);
    hip_check(hipDeviceSynchronize(), "hc_combine_and_norm_q8_1 sync");
    std::vector<float> got_cn_res(4 * kHcHidden), got_cn_xn(4 * kHcHidden);
    d_res.download(got_cn_res.data(), 4 * kHcHidden);
    d_sc_xn.download(got_cn_xn.data(), 4 * kHcHidden);
    std::vector<float> ref_comb_4(ref_comb.begin(), ref_comb.begin() + 4 * kHcHidden);
    std::vector<float> ref_comb_xn_4(ref_comb_xn.begin(), ref_comb_xn.begin() + 4 * kHcHidden);
    const auto err_cn_res = compare_vecs(ref_comb_4, got_cn_res);
    const auto err_cn_xn  = compare_vecs(ref_comb_xn_4, got_cn_xn);

    // Verify hc_mix_from_norm_forward + mixed_q8_out matches hc_mix_forward and quant_q8_1_vec!
    DevBuf<BlockQ8_1> d_mixed_q8(kHidden / 32), d_mixed_q8_ref(kHidden / 32);
    d_res.upload(h_res_hc.data());
    hc_grouped_rmsnorm(d_res.ptr, d_wn.ptr, d_sc_xn.ptr, d_sc_xn_q8.ptr, 1, kHcCount, kHidden, kRmsEps);
    // Test 1-pass down path (gate=nullptr) + 32d mixed_q8_out path!
    HcMixScratch sc_1pass{d_sc_xn.ptr, d_sc_xn_q8.ptr, d_sc_lo_inj.ptr, d_sc_lo_silu.ptr, nullptr};
    hc_mix_from_norm_forward(down_ref, up_ref, d_mixed.ptr, d_inject.ptr, sc_1pass,
                             1, kHcCount, kHidden, kHcLowRank, nullptr, nullptr,
                             GemvActMode::q8_1_dp4a, d_mixed_q8.ptr);
    quant_q8_1_vec(d_mixed.ptr, d_mixed_q8_ref.ptr, 1, kHidden);
    hip_check(hipDeviceSynchronize(), "hc_mix_from_norm_q8 sync");
    std::vector<float> got_m_1p(kHidden), got_i_1p(kHcCount);
    d_mixed.download(got_m_1p.data(), kHidden);
    d_inject.download(got_i_1p.data(), kHcCount);
    const auto err_1p_m = compare_vecs(ref_mixed_t0, got_m_1p);
    const auto err_1p_i = compare_vecs(ref_inj_t0, got_i_1p);
    std::vector<BlockQ8_1> h_mq8(kHidden / 32), h_mq8_ref(kHidden / 32);
    d_mixed_q8.download(h_mq8.data());
    d_mixed_q8_ref.download(h_mq8_ref.data());
    if (std::memcmp(h_mq8.data(), h_mq8_ref.data(), h_mq8.size() * sizeof(BlockQ8_1)) != 0) {
        throw std::runtime_error("hc_mix mixed_q8_out mismatch vs quant_q8_1_vec");
    }

    // 7. Phase 4C: Dual-residual hc_combine_and_norm_q8_1 + 1-launch hc_combine_norm_mix_decode_q8_0
    {
        std::vector<float> h_bo2(kHidden);
        for (auto& v : h_bo2) v = dist(rng) * 0.5f;
        DevBuf<float> d_bo2(kHidden); d_bo2.upload(h_bo2.data());
        DevBuf<uint32_t> d_bar(4); d_bar.zero();

        // Exact CPU ref for dual-residual combine -> RMSNorm -> hc_mix (B=1)
        std::vector<float> ref_res2(kHcHidden);
        const float w_inj0[4] = {
            2.0f * cpu_sigmoid(ref_inj_t0[0]), 2.0f * cpu_sigmoid(ref_inj_t0[1]),
            2.0f * cpu_sigmoid(ref_inj_t0[2]), 2.0f * cpu_sigmoid(ref_inj_t0[3]),
        };
        for (int c = 0; c < kHcCount; ++c) {
            for (int d = 0; d < kHidden; ++d) {
                ref_res2[c * kHidden + d] = h_res_hc[c * kHidden + d] + (h_block_out[d] + h_bo2[d]) * w_inj0[c];
            }
        }
        std::vector<float> ref_xn2(kHcHidden);
        for (int c = 0; c < kHcCount; ++c) {
            cpu_rmsnorm(ref_res2.data() + c * kHidden, h_w_norm.data() + c * kHidden,
                        ref_xn2.data() + c * kHidden, kHidden, kRmsEps);
        }
        std::vector<float> ref_li2, ref_g2;
        cpu_matmul(ref_xn2, deq_down, ref_li2, 1, kHcDownInjectRows, kHcHidden);
        std::vector<float> ref_ls2(kHcLowRank), ref_i2(kHcCount);
        for (int r = 0; r < kHcLowRank; ++r) ref_ls2[r] = cpu_silu(0.25f * ref_li2[r]);
        for (int c = 0; c < kHcCount; ++c)   ref_i2[c]  = 0.25f * ref_li2[kHcLowRank + c];
        cpu_matmul(ref_ls2, deq_up, ref_g2, 1, kHcHidden, kHcLowRank);
        std::vector<float> ref_m2(kHidden, 0.0f);
        for (int d = 0; d < kHidden; ++d) {
            float s = 0.0f;
            for (int c = 0; c < kHcCount; ++c) s += ref_xn2[c * kHidden + d] * cpu_sigmoid(ref_g2[c * kHidden + d]);
            ref_m2[d] = 0.25f * s;
        }

        // Run 3 times in a row to verify self-resetting grid_bar!
        for (int rep = 0; rep < 3; ++rep) {
            d_res.upload(h_res_hc.data(), kHcHidden);
            d_inject.upload(ref_inj_t0.data(), kHcCount);
            hc_combine_norm_mix_decode_q8_0(
                d_res.ptr, d_blk.ptr, d_bo2.ptr, d_inject.ptr,
                d_wn.ptr, down_ref, up_ref, d_mixed.ptr, d_inject.ptr,
                sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank, kRmsEps,
                nullptr, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8.ptr);
        }
        quant_q8_1_vec(d_mixed.ptr, d_mixed_q8_ref.ptr, 1, kHidden);
        hip_check(hipDeviceSynchronize(), "hc 1-launch dual-res sync");

        std::vector<float> got_res2(kHcHidden), got_m2(kHidden), got_i2(kHcCount);
        d_res.download(got_res2.data(), kHcHidden);
        d_mixed.download(got_m2.data(), kHidden);
        d_inject.download(got_i2.data(), kHcCount);
        d_mixed_q8.download(h_mq8.data());
        d_mixed_q8_ref.download(h_mq8_ref.data());

        const auto e_r2 = compare_vecs(ref_res2, got_res2);
        const auto e_m2 = compare_vecs(ref_m2, got_m2);
        const auto e_i2 = compare_vecs(ref_i2, got_i2);
        if (e_r2.max_abs > 1e-5f || e_m2.rel_l2 > 5e-3f || e_i2.max_abs > 5e-2f) {
            throw std::runtime_error("1-launch dual-res HC parity tolerance exceeded");
        }
        if (std::memcmp(h_mq8.data(), h_mq8_ref.data(), h_mq8.size() * sizeof(BlockQ8_1)) != 0) {
            throw std::runtime_error("1-launch HC mixed_q8_out mismatch vs quant_q8_1_vec");
        }

        // Also test L39->output_hc_mix (HasCombine=true, HasBlockOut2=true, HasInject=false)!
        d_res.upload(h_res_hc.data(), kHcHidden);
        d_inject.upload(ref_inj_t0.data(), kHcCount);
        hc_combine_norm_mix_decode_q8_0(
            d_res.ptr, d_blk.ptr, d_bo2.ptr, d_inject.ptr,
            d_wn.ptr, down_head_ref, up_ref, d_mixed.ptr, nullptr,
            sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank, kRmsEps,
            nullptr, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8.ptr);
        hip_check(hipDeviceSynchronize(), "hc 1-launch output_hc sync");
        d_mixed.download(got_m2.data(), kHidden);
        const auto e_m2_head = compare_vecs(ref_m2, got_m2);
        if (e_m2_head.rel_l2 > 5e-3f) {
            throw std::runtime_error("1-launch output_hc_mix parity tolerance exceeded");
        }
        std::printf("  [Test B2] 1-launch dual-res HC (3x replay + output_hc): res=%.2e m_rel=%.2e i_max=%.2e mixed_q8=BIT_EXACT\n",
                    e_r2.max_abs, e_m2.rel_l2, e_i2.max_abs);

        // Phase 5C: HC NT=1 bit-exact parity vs NT=0 (both 1-launch & multi-launch hc_mix_forward)
        DevBuf<float> d_res_nt0(kHcHidden), d_res_nt1(kHcHidden);
        DevBuf<float> d_m_nt0(kHidden), d_m_nt1(kHidden), d_i_nt0(kHcCount), d_i_nt1(kHcCount);
        d_res_nt0.upload(h_res_hc.data(), kHcHidden);
        d_res_nt1.upload(h_res_hc.data(), kHcHidden);
        d_inject.upload(ref_inj_t0.data(), kHcCount);
        hc_combine_norm_mix_decode_q8_0(
            d_res_nt0.ptr, d_blk.ptr, d_bo2.ptr, d_inject.ptr,
            d_wn.ptr, down_ref, up_ref, d_m_nt0.ptr, d_i_nt0.ptr,
            sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank, kRmsEps,
            nullptr, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8.ptr, false);
        hc_combine_norm_mix_decode_q8_0(
            d_res_nt1.ptr, d_blk.ptr, d_bo2.ptr, d_inject.ptr,
            d_wn.ptr, down_ref, up_ref, d_m_nt1.ptr, d_i_nt1.ptr,
            sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank, kRmsEps,
            nullptr, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8_ref.ptr, true);
        hip_check(hipDeviceSynchronize(), "hc nt sync");
        std::vector<float> vm0(kHidden), vm1(kHidden), vi0(kHcCount), vi1(kHcCount);
        d_m_nt0.download(vm0.data()); d_m_nt1.download(vm1.data());
        d_i_nt0.download(vi0.data()); d_i_nt1.download(vi1.data());
        const float hc_nt_m = compare_vecs(vm0, vm1).max_abs;
        const float hc_nt_i = compare_vecs(vi0, vi1).max_abs;
        if (hc_nt_m != 0.0f || hc_nt_i != 0.0f) {
            throw std::runtime_error("HC 1-launch NT=1 vs NT=0 bit-exact mismatch");
        }
        hc_mix_forward(d_res_nt0.ptr, d_wn.ptr, down_ref, up_ref, d_m_nt0.ptr, d_i_nt0.ptr,
                       sc, 1, kHcCount, kHidden, kHcLowRank, kRmsEps, nullptr, nullptr, GemvActMode::q8_1_dp4a, nullptr, false);
        hc_mix_forward(d_res_nt0.ptr, d_wn.ptr, down_ref, up_ref, d_m_nt1.ptr, d_i_nt1.ptr,
                       sc, 1, kHcCount, kHidden, kHcLowRank, kRmsEps, nullptr, nullptr, GemvActMode::q8_1_dp4a, nullptr, true);
        hip_check(hipDeviceSynchronize(), "hc mix nt sync");
        d_m_nt0.download(vm0.data()); d_m_nt1.download(vm1.data());
        d_i_nt0.download(vi0.data()); d_i_nt1.download(vi1.data());
        if (compare_vecs(vm0, vm1).max_abs != 0.0f || compare_vecs(vi0, vi1).max_abs != 0.0f) {
            throw std::runtime_error("hc_mix_forward NT=1 vs NT=0 bit-exact mismatch");
        }
        std::printf("  [Test B2-NT] HC NT=1 vs NT=0 bit-exact: 1L=(m=%.1e,i=%.1e) mix=BIT_EXACT [PASS]\n",
                    hc_nt_m, hc_nt_i);
    }

    std::printf("  PASS (fused_q8: m_rel=%.2e i_max=%.2e | 1pass_q8: m_rel=%.2e i_max=%.2e | fp32_ref: m_max=%.2e | output_hc: m_rel=%.2e | prefill_T8: m_rel=%.2e | combine+norm: r=%.2e xn=%.2e | mixed_q8=BIT_EXACT)\n",
                err_dec_m.rel_l2, err_dec_i.max_abs,
                err_1p_m.rel_l2, err_1p_i.max_abs,
                err_fp32_m.max_abs,
                err_head_m.rel_l2, err_pre_m.rel_l2,
                err_cn_res.max_abs, err_cn_xn.max_abs);
    if (err_dec_m.rel_l2 > 5e-3f || err_dec_i.max_abs > 5e-2f ||
        err_1p_m.rel_l2 > 5e-3f || err_1p_i.max_abs > 5e-2f ||
        err_fp32_m.max_abs > 1e-4f || err_fp32_i.max_abs > 1e-4f ||
        err_head_m.rel_l2 > 5e-3f || err_pre_m.rel_l2 > 5e-3f || err_pre_i.max_abs > 5e-3f ||
        err_comb.max_abs > 1e-5f || err_cn_res.max_abs > 1e-5f || err_cn_xn.max_abs > 1e-5f) {
        throw std::runtime_error("Hyper-Connections parity tolerance exceeded");
    }

    // 8. Phase 5B Ultra-Prefill FP16-X HC kernels parity vs CPU FP32 reference!
    {
        std::printf("[Test B3] Phase 5B FP16-X HC prefill kernels (rmsnorm_f16, combine_and_norm_f16, silu_scale_f16, sigmoid_mix_f16)...\n");
        auto download_f16_as_f32 = [](const DevBuf<__half>& buf) {
            std::vector<uint16_t> raw(buf.count);
            hip_check(hipMemcpy(raw.data(), buf.ptr, buf.count * sizeof(uint16_t), hipMemcpyDeviceToHost), "D2H f16");
            std::vector<float> out(buf.count);
            for (size_t i = 0; i < buf.count; ++i) out[i] = fp16_to_f32(raw[i]);
            return out;
        };

        // 8a. hc_grouped_rmsnorm_f16_prefill
        DevBuf<__half> d_xn_f16(T_pre * kHcHidden);
        d_res.upload(h_res_hc.data());
        hc_grouped_rmsnorm_f16_prefill(d_res.ptr, d_wn.ptr, d_xn_f16.ptr, T_pre, kHcCount, kHidden, kRmsEps);
        hip_check(hipDeviceSynchronize(), "hc_grouped_rmsnorm_f16 sync");
        const auto got_xn_f16 = download_f16_as_f32(d_xn_f16);
        const auto err_rms_f16 = compare_vecs(ref_xn, got_xn_f16);

        // 8b. hc_combine_and_norm_f16_prefill (single residual & dual residual)
        std::vector<float> h_bo2_pre(T_pre * kHidden);
        for (auto& v : h_bo2_pre) v = dist(rng) * 0.5f;
        DevBuf<float> d_bo2_pre(h_bo2_pre.size()); d_bo2_pre.upload(h_bo2_pre.data());

        // Single residual
        d_res.upload(h_res_hc.data());
        hc_combine_and_norm_f16_prefill(d_res.ptr, d_blk.ptr, d_inj_ref.ptr, d_wn.ptr,
                                        d_xn_f16.ptr, T_pre, kHcCount, kHidden, kRmsEps);
        hip_check(hipDeviceSynchronize(), "hc_combine_and_norm_f16 single sync");
        std::vector<float> got_cn_f16_res(T_pre * kHcHidden);
        d_res.download(got_cn_f16_res.data());
        const auto got_cn_f16_xn = download_f16_as_f32(d_xn_f16);
        const auto err_cn1_res = compare_vecs(ref_comb, got_cn_f16_res);
        const auto err_cn1_xn  = compare_vecs(ref_comb_xn, got_cn_f16_xn);

        // Dual residual
        std::vector<float> ref_comb2 = h_res_hc;
        std::vector<float> ref_comb2_xn(T_pre * kHcHidden);
        for (int t = 0; t < T_pre; ++t) {
            for (int c = 0; c < kHcCount; ++c) {
                const float w = 2.0f * cpu_sigmoid(ref_inject[t * kHcCount + c]);
                const size_t off = (static_cast<size_t>(t) * kHcCount + c) * kHidden;
                for (int d = 0; d < kHidden; ++d) {
                    ref_comb2[off + d] += (h_block_out[t * kHidden + d] + h_bo2_pre[t * kHidden + d]) * w;
                }
                cpu_rmsnorm(ref_comb2.data() + off, h_w_norm.data() + static_cast<size_t>(c) * kHidden,
                            ref_comb2_xn.data() + off, kHidden, kRmsEps);
            }
        }
        d_res.upload(h_res_hc.data());
        hc_combine_and_norm_f16_prefill(d_res.ptr, d_blk.ptr, d_inj_ref.ptr, d_wn.ptr,
                                        d_xn_f16.ptr, T_pre, kHcCount, kHidden, kRmsEps, nullptr, d_bo2_pre.ptr);
        hip_check(hipDeviceSynchronize(), "hc_combine_and_norm_f16 dual sync");
        d_res.download(got_cn_f16_res.data());
        const auto got_cn2_f16_xn = download_f16_as_f32(d_xn_f16);
        const auto err_cn2_res = compare_vecs(ref_comb2, got_cn_f16_res);
        const auto err_cn2_xn  = compare_vecs(ref_comb2_xn, got_cn2_f16_xn);

        // 8c. hc_silu_scale_to_f16_prefill (with inject & output_hc_mix without inject)
        DevBuf<float> d_lo_inj_ref(ref_lo_inj.size()); d_lo_inj_ref.upload(ref_lo_inj.data());
        DevBuf<__half> d_lo_f16(T_pre * kHcLowRank);
        DevBuf<float> d_inj_f16_out(T_pre * kHcCount);
        hc_silu_scale_to_f16_prefill(d_lo_inj_ref.ptr, d_lo_f16.ptr, d_inj_f16_out.ptr,
                                     T_pre, kHcLowRank, kHcCount);
        hip_check(hipDeviceSynchronize(), "hc_silu_scale_to_f16 sync");
        const auto got_lo_f16 = download_f16_as_f32(d_lo_f16);
        std::vector<float> got_inj_f16(T_pre * kHcCount);
        d_inj_f16_out.download(got_inj_f16.data());
        const auto err_lo_f16  = compare_vecs(ref_lo_silu, got_lo_f16);
        const auto err_inj_f16 = compare_vecs(ref_inject, got_inj_f16);

        // output_hc_mix (inject == nullptr, tightly packed [T_pre, 256])
        std::vector<float> ref_lo_only(T_pre * kHcLowRank);
        for (int t = 0; t < T_pre; ++t) {
            std::memcpy(ref_lo_only.data() + t * kHcLowRank,
                        ref_lo_inj.data() + t * kHcDownInjectRows, kHcLowRank * sizeof(float));
        }
        DevBuf<float> d_lo_only(ref_lo_only.size()); d_lo_only.upload(ref_lo_only.data());
        hc_silu_scale_to_f16_prefill(d_lo_only.ptr, d_lo_f16.ptr, nullptr, T_pre, kHcLowRank, kHcCount);
        hip_check(hipDeviceSynchronize(), "hc_silu_scale_to_f16 no-inj sync");
        const auto got_lo_only = download_f16_as_f32(d_lo_f16);
        const auto err_lo_only = compare_vecs(ref_lo_silu, got_lo_only);

        // 8d. hc_sigmoid_mix_f16_prefill (FP32 gate AND FP16 gate, emitting both mixed_f32 & mixed_f16_opt)
        d_res.upload(h_res_hc.data());
        hc_grouped_rmsnorm_f16_prefill(d_res.ptr, d_wn.ptr, d_xn_f16.ptr, T_pre, kHcCount, kHidden, kRmsEps);
        DevBuf<float> d_gate_ref(ref_gate.size()); d_gate_ref.upload(ref_gate.data());
        std::vector<uint16_t> h_gate_f16(ref_gate.size());
        for (size_t i = 0; i < ref_gate.size(); ++i) h_gate_f16[i] = f32_to_fp16(ref_gate[i]);
        DevBuf<__half> d_gate_f16(ref_gate.size());
        hip_check(hipMemcpy(d_gate_f16.ptr, h_gate_f16.data(), h_gate_f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "H2D gate_f16");
        DevBuf<float> d_mix_f32(T_pre * kHidden);
        DevBuf<__half> d_mix_f16(T_pre * kHidden);

        hc_sigmoid_mix_f16_prefill(d_xn_f16.ptr, d_gate_ref.ptr, d_mix_f32.ptr, d_mix_f16.ptr,
                                   T_pre, kHcCount, kHidden);
        hip_check(hipDeviceSynchronize(), "hc_sigmoid_mix_f16 f32gate sync");
        std::vector<float> got_mix_f32(T_pre * kHidden);
        d_mix_f32.download(got_mix_f32.data());
        const auto got_mix_f16 = download_f16_as_f32(d_mix_f16);
        const auto err_mix_f32 = compare_vecs(ref_mixed, got_mix_f32);
        const auto err_mix_f16 = compare_vecs(ref_mixed, got_mix_f16);

        hc_sigmoid_mix_f16_prefill(d_xn_f16.ptr, d_gate_f16.ptr, d_mix_f32.ptr, d_mix_f16.ptr,
                                   T_pre, kHcCount, kHidden);
        hip_check(hipDeviceSynchronize(), "hc_sigmoid_mix_f16 f16gate sync");
        d_mix_f32.download(got_mix_f32.data());
        const auto got_mix_g16_f16 = download_f16_as_f32(d_mix_f16);
        const auto err_mix_g16_f32 = compare_vecs(ref_mixed, got_mix_f32);
        const auto err_mix_g16_f16 = compare_vecs(ref_mixed, got_mix_g16_f16);

        std::printf("  PASS (rmsnorm_f16: rel=%.2e | comb+norm_f16: res=%.2e xn_rel=%.2e dual_res=%.2e dual_xn=%.2e | silu_f16: lo_rel=%.2e inj=%.2e noinj=%.2e | mix_f16(g32): f32=%.2e f16=%.2e | mix_f16(g16): f32=%.2e f16=%.2e)\n",
                    err_rms_f16.rel_l2, err_cn1_res.max_abs, err_cn1_xn.rel_l2,
                    err_cn2_res.max_abs, err_cn2_xn.rel_l2,
                    err_lo_f16.rel_l2, err_inj_f16.max_abs, err_lo_only.rel_l2,
                    err_mix_f32.rel_l2, err_mix_f16.rel_l2,
                    err_mix_g16_f32.rel_l2, err_mix_g16_f16.rel_l2);
        if (err_rms_f16.rel_l2 > 1e-3f || err_cn1_res.max_abs > 1e-5f || err_cn1_xn.rel_l2 > 1e-3f ||
            err_cn2_res.max_abs > 1e-5f || err_cn2_xn.rel_l2 > 1e-3f ||
            err_lo_f16.rel_l2 > 1e-3f || err_inj_f16.max_abs > 1e-6f || err_lo_only.rel_l2 > 1e-3f ||
            err_mix_f32.rel_l2 > 1e-3f || err_mix_f16.rel_l2 > 1e-3f ||
            err_mix_g16_f32.rel_l2 > 1e-3f || err_mix_g16_f16.rel_l2 > 1e-3f) {
            throw std::runtime_error("Phase 5B FP16-X HC prefill parity tolerance exceeded");
        }
    }
}

// ============================================================================
// Test (c): Gated DeltaNet T=1 sequential vs T=32 prefill vs exact CPU FP32 reference
// Explicitly verifies h_qk = h % 16 modulo head-sharing and sigmoid(z) gating!
// ============================================================================

void test_gated_deltanet() {
    std::printf("[Test C] Gated DeltaNet (n_seqs=2, T=32 prefill vs 32x T=1 decode vs CPU ref; h_qk=h%%16 & sigmoid(z))...\n");
    std::mt19937 rng(789);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const int n_seqs = 2;
    const int T = 32;
    const int total_rows = n_seqs * T;

    std::vector<float> h_qkvz(static_cast<size_t>(total_rows) * kGdnQkvzDim);
    std::vector<float> h_ba(static_cast<size_t>(total_rows) * 2 * kGdnNumVHeads);
    std::vector<float> h_conv_w(kGdnConvChannels * 4);
    std::vector<float> h_ssm_a(kGdnNumVHeads);
    std::vector<float> h_dt_bias(kGdnNumVHeads);
    std::vector<float> h_ssm_norm(kGdnHeadDim);
    std::vector<float> h_conv_state_init(static_cast<size_t>(n_seqs) * 3 * kGdnConvChannels);
    std::vector<float> h_ssm_state_init(static_cast<size_t>(n_seqs) * kGdnNumVHeads * kGdnHeadDim * kGdnHeadDim);

    for (auto& v : h_qkvz) v = dist(rng);
    for (auto& v : h_ba) v = dist(rng);
    // Exercise softplus(x > 20) branch on head 7 at token 5
    h_ba[(0 * T + 5) * 64 + 32 + 7] = 25.0f;
    for (auto& v : h_conv_w) v = dist(rng) * 0.4f;
    for (int h = 0; h < kGdnNumVHeads; ++h) {
        // Real ssm_a is strictly negative (-exp(A_log))
        h_ssm_a[h] = -std::exp(-2.0f + 0.1f * static_cast<float>(h));
        h_dt_bias[h] = -0.5f + 0.05f * static_cast<float>(h);
    }
    for (auto& v : h_ssm_norm) v = 0.8f + 0.3f * dist(rng);
    for (auto& v : h_conv_state_init) v = dist(rng) * 0.3f;
    for (auto& v : h_ssm_state_init) v = dist(rng) * 0.1f;

    // Exact CPU reference (matching ops.cpp:11105-11202 & qwen4exp.cpp:701-711, 1083-1213)
    std::vector<float> ref_conv_state = h_conv_state_init;
    std::vector<float> ref_ssm_state  = h_ssm_state_init;
    std::vector<float> ref_out(static_cast<size_t>(total_rows) * kGdnInnerSize, 0.0f);
    std::vector<float> wrong_silu_out(static_cast<size_t>(total_rows) * kGdnInnerSize, 0.0f);

    const float scale = 1.0f / std::sqrt(static_cast<float>(kGdnHeadDim));
    for (int seq = 0; seq < n_seqs; ++seq) {
        float* cs = ref_conv_state.data() + static_cast<size_t>(seq) * 3 * kGdnConvChannels;
        for (int t = 0; t < T; ++t) {
            const size_t row = static_cast<size_t>(seq) * T + t;
            const float* qkvz_r = h_qkvz.data() + row * kGdnQkvzDim;
            const float* ba_r   = h_ba.data() + row * 64;

            // 1. Conv1d + SiLU + state shift
            std::vector<float> qkv_silu(kGdnConvChannels);
            for (int ch = 0; ch < kGdnConvChannels; ++ch) {
                const float x_cur = qkvz_r[ch];
                const float cval = h_conv_w[ch * 4 + 0] * cs[0 * kGdnConvChannels + ch] +
                                   h_conv_w[ch * 4 + 1] * cs[1 * kGdnConvChannels + ch] +
                                   h_conv_w[ch * 4 + 2] * cs[2 * kGdnConvChannels + ch] +
                                   h_conv_w[ch * 4 + 3] * x_cur;
                qkv_silu[ch] = cpu_silu(cval);
                cs[0 * kGdnConvChannels + ch] = cs[1 * kGdnConvChannels + ch];
                cs[1 * kGdnConvChannels + ch] = cs[2 * kGdnConvChannels + ch];
                cs[2 * kGdnConvChannels + ch] = x_cur;
            }

            // 2. L2 norm on Q (16 heads) and K (16 heads)
            for (int h = 0; h < 32; ++h) {
                float* p = qkv_silu.data() + h * kGdnHeadDim;
                double sq = 0.0;
                for (int i = 0; i < kGdnHeadDim; ++i) sq += static_cast<double>(p[i]) * static_cast<double>(p[i]);
                const float inv = 1.0f / std::sqrt(static_cast<float>(sq) + kRmsEps);
                for (int i = 0; i < kGdnHeadDim; ++i) p[i] *= inv;
            }

            // 3. Recurrence per V-head h in 0..31 with MODULO sharing h_qk = h % 16!
            for (int h = 0; h < kGdnNumVHeads; ++h) {
                const int h_qk = h % kGdnNumKHeads;
                const float* q_h = qkv_silu.data() + h_qk * kGdnHeadDim;
                const float* k_h = qkv_silu.data() + (kGdnNumKHeads + h_qk) * kGdnHeadDim;
                const float* v_h = qkv_silu.data() + (2 * kGdnNumKHeads + h) * kGdnHeadDim;

                const float beta_h = cpu_sigmoid(ba_r[h]);
                const float gate_h = cpu_softplus(ba_r[kGdnNumVHeads + h] + h_dt_bias[h]) * h_ssm_a[h];
                const float g_exp  = std::exp(gate_h);

                float* M = ref_ssm_state.data() +
                           (static_cast<size_t>(seq) * kGdnNumVHeads + h) * kGdnHeadDim * kGdnHeadDim;

                float o_h[kGdnHeadDim];
                for (int j = 0; j < kGdnHeadDim; ++j) {
                    float* Mj = M + j * kGdnHeadDim;
                    double kv = 0.0;
                    for (int i = 0; i < kGdnHeadDim; ++i) {
                        Mj[i] *= g_exp;
                        kv += static_cast<double>(Mj[i]) * static_cast<double>(k_h[i]);
                    }
                    const float delta_j = (v_h[j] - static_cast<float>(kv)) * beta_h;
                    double oq = 0.0;
                    for (int i = 0; i < kGdnHeadDim; ++i) {
                        Mj[i] += k_h[i] * delta_j;
                        oq += static_cast<double>(Mj[i]) * static_cast<double>(q_h[i]);
                    }
                    o_h[j] = static_cast<float>(oq) * scale;
                }

                // 4. Gated RMSNorm with sigmoid(z) (NOT silu(z)!)
                float o_norm[kGdnHeadDim];
                cpu_rmsnorm(o_h, h_ssm_norm.data(), o_norm, kGdnHeadDim, kRmsEps);
                const float* z_h = qkvz_r + kGdnConvChannels + h * kGdnHeadDim;
                float* dst = ref_out.data() + row * kGdnInnerSize + h * kGdnHeadDim;
                float* dst_wrong = wrong_silu_out.data() + row * kGdnInnerSize + h * kGdnHeadDim;
                for (int j = 0; j < kGdnHeadDim; ++j) {
                    dst[j]       = o_norm[j] * cpu_sigmoid(z_h[j]);
                    dst_wrong[j] = o_norm[j] * cpu_silu(z_h[j]);
                }
            }
        }
    }

    // Upload static weights
    DevBuf<float> d_conv_w(h_conv_w.size()); d_conv_w.upload(h_conv_w.data());
    DevBuf<float> d_ssm_a(h_ssm_a.size());   d_ssm_a.upload(h_ssm_a.data());
    DevBuf<float> d_dt_bias(h_dt_bias.size()); d_dt_bias.upload(h_dt_bias.data());
    DevBuf<float> d_ssm_norm(h_ssm_norm.size()); d_ssm_norm.upload(h_ssm_norm.data());

    DevBuf<float> d_sc_q(static_cast<size_t>(total_rows) * kGdnNumKHeads * kGdnHeadDim);
    DevBuf<float> d_sc_k(static_cast<size_t>(total_rows) * kGdnNumKHeads * kGdnHeadDim);
    DevBuf<float> d_sc_v(static_cast<size_t>(total_rows) * kGdnNumVHeads * kGdnHeadDim);
    DevBuf<float> d_sc_beta(static_cast<size_t>(total_rows) * kGdnNumVHeads);
    DevBuf<float> d_sc_gate(static_cast<size_t>(total_rows) * kGdnNumVHeads);
    DevBuf<float> d_sc_o(static_cast<size_t>(total_rows) * kGdnInnerSize);
    GdnStepScratch sc{d_sc_q.ptr, d_sc_k.ptr, d_sc_v.ptr, d_sc_beta.ptr, d_sc_gate.ptr, d_sc_o.ptr};

    // Run 1: Prefill T=32, n_seqs=2 in one call
    DevBuf<float> d_qkvz(h_qkvz.size()); d_qkvz.upload(h_qkvz.data());
    DevBuf<float> d_ba(h_ba.size());     d_ba.upload(h_ba.data());
    DevBuf<float> d_cs_pre(h_conv_state_init.size()); d_cs_pre.upload(h_conv_state_init.data());
    DevBuf<float> d_ss_pre(h_ssm_state_init.size());  d_ss_pre.upload(h_ssm_state_init.data());
    DevBuf<float> d_out_pre(ref_out.size());
    gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_conv_w.ptr, d_ssm_a.ptr, d_dt_bias.ptr, d_ssm_norm.ptr,
                     d_cs_pre.ptr, d_ss_pre.ptr, d_out_pre.ptr, sc, n_seqs, T, kRmsEps);
    hip_check(hipDeviceSynchronize(), "gdn prefill sync");
    std::vector<float> got_out_pre(ref_out.size()), got_cs_pre(ref_conv_state.size()), got_ss_pre(ref_ssm_state.size());
    d_out_pre.download(got_out_pre.data());
    d_cs_pre.download(got_cs_pre.data());
    d_ss_pre.download(got_ss_pre.data());

    // Run 2: Sequential T=1 decode (32 steps with n_seqs=2)
    DevBuf<float> d_cs_seq(h_conv_state_init.size()); d_cs_seq.upload(h_conv_state_init.data());
    DevBuf<float> d_ss_seq(h_ssm_state_init.size());  d_ss_seq.upload(h_ssm_state_init.data());
    DevBuf<float> d_qkvz_step(static_cast<size_t>(n_seqs) * kGdnQkvzDim);
    DevBuf<float> d_ba_step(static_cast<size_t>(n_seqs) * 64);
    DevBuf<float> d_out_step(static_cast<size_t>(n_seqs) * kGdnInnerSize);
    std::vector<float> h_qkvz_step(static_cast<size_t>(n_seqs) * kGdnQkvzDim);
    std::vector<float> h_ba_step(static_cast<size_t>(n_seqs) * 64);
    std::vector<float> h_out_step(static_cast<size_t>(n_seqs) * kGdnInnerSize);
    std::vector<float> got_out_seq(ref_out.size());

    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < n_seqs; ++s) {
            const size_t src_row = static_cast<size_t>(s) * T + t;
            std::memcpy(h_qkvz_step.data() + static_cast<size_t>(s) * kGdnQkvzDim,
                        h_qkvz.data() + src_row * kGdnQkvzDim, kGdnQkvzDim * sizeof(float));
            std::memcpy(h_ba_step.data() + static_cast<size_t>(s) * 64,
                        h_ba.data() + src_row * 64, 64 * sizeof(float));
        }
        d_qkvz_step.upload(h_qkvz_step.data());
        d_ba_step.upload(h_ba_step.data());
        gdn_step_forward(d_qkvz_step.ptr, d_ba_step.ptr, d_conv_w.ptr, d_ssm_a.ptr, d_dt_bias.ptr, d_ssm_norm.ptr,
                         d_cs_seq.ptr, d_ss_seq.ptr, d_out_step.ptr, sc, n_seqs, 1, kRmsEps);
        hip_check(hipDeviceSynchronize(), "gdn seq step sync");
        d_out_step.download(h_out_step.data());
        for (int s = 0; s < n_seqs; ++s) {
            const size_t dst_row = static_cast<size_t>(s) * T + t;
            std::memcpy(got_out_seq.data() + dst_row * kGdnInnerSize,
                        h_out_step.data() + static_cast<size_t>(s) * kGdnInnerSize,
                        kGdnInnerSize * sizeof(float));
        }
    }
    std::vector<float> got_cs_seq(ref_conv_state.size()), got_ss_seq(ref_ssm_state.size());
    d_cs_seq.download(got_cs_seq.data());
    d_ss_seq.download(got_ss_seq.data());

    const auto err_pre_ref  = compare_vecs(ref_out, got_out_pre);
    const auto err_seq_ref  = compare_vecs(ref_out, got_out_seq);
    const auto err_pre_seq  = compare_vecs(got_out_pre, got_out_seq);
    const auto err_ss_ref   = compare_vecs(ref_ssm_state, got_ss_pre);
    const auto err_ss_eq    = compare_vecs(got_ss_pre, got_ss_seq);
    const auto err_cs_eq    = compare_vecs(got_cs_pre, got_cs_seq);
    const auto diff_silu    = compare_vecs(wrong_silu_out, got_out_pre);

    std::printf("  PASS (pre vs ref: max=%.2e rel=%.2e | seq vs ref: max=%.2e | pre vs seq: max=%.2e | state_pre_seq=%.2e | vs_wrong_silu=%.2e)\n",
                err_pre_ref.max_abs, err_pre_ref.rel_l2,
                err_seq_ref.max_abs, err_pre_seq.max_abs, err_ss_eq.max_abs, diff_silu.max_abs);
    if (err_pre_ref.max_abs > 1e-4f || err_seq_ref.max_abs > 1e-4f ||
        err_pre_seq.max_abs > 1e-4f || err_ss_ref.max_abs > 1e-4f ||
        err_ss_eq.max_abs > 1e-4f || err_cs_eq.max_abs > 1e-6f) {
        throw std::runtime_error("Gated DeltaNet parity tolerance exceeded");
    }
    if (diff_silu.max_abs < 0.1f) {
        throw std::runtime_error("Gated DeltaNet failed to distinguish sigmoid(z) from silu(z)");
    }

    // Test C2: Fused 1-launch & 2-kernel decode (head_sq + head_done + qk_done + out_q8) vs CPU ref & quant_q8_1_vec!
    for (int use_1launch : {0, 1}) {
        std::printf("[Test C2-%s] GDN fused %s decode + out_q8 (n_seqs=2, 32 steps) vs CPU ref...\n",
                    use_1launch ? "1L" : "2K", use_1launch ? "1-launch" : "2-kernel");
        DevBuf<float> d_cs_f(h_conv_state_init.size()); d_cs_f.upload(h_conv_state_init.data());
        DevBuf<float> d_ss_f(h_ssm_state_init.size());  d_ss_f.upload(h_ssm_state_init.data());
        DevBuf<float> d_head_sq(static_cast<size_t>(n_seqs) * kGdnNumVHeads * 8u); d_head_sq.zero();
        DevBuf<uint32_t> d_head_done(static_cast<size_t>(n_seqs) * kGdnNumVHeads); d_head_done.zero();
        DevBuf<uint32_t> d_qk_done(static_cast<size_t>(n_seqs) * kGdnNumKHeads); d_qk_done.zero();
        DevBuf<BlockQ8_1> d_out_q8(static_cast<size_t>(n_seqs) * (kGdnInnerSize / 32));
        DevBuf<BlockQ8_1> d_out_q8_ref(static_cast<size_t>(n_seqs) * (kGdnInnerSize / 32));
        GdnStepScratch sc_f{d_sc_q.ptr, d_sc_k.ptr, d_sc_v.ptr, d_sc_beta.ptr, d_sc_gate.ptr, d_sc_o.ptr,
                            d_head_sq.ptr, d_head_done.ptr, d_out_q8.ptr,
                            use_1launch ? d_qk_done.ptr : nullptr};
        std::vector<float> got_out_fused(ref_out.size());
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < n_seqs; ++s) {
                const size_t src_row = static_cast<size_t>(s) * T + t;
                std::memcpy(h_qkvz_step.data() + static_cast<size_t>(s) * kGdnQkvzDim,
                            h_qkvz.data() + src_row * kGdnQkvzDim, kGdnQkvzDim * sizeof(float));
                std::memcpy(h_ba_step.data() + static_cast<size_t>(s) * 64,
                            h_ba.data() + src_row * 64, 64 * sizeof(float));
            }
            d_qkvz_step.upload(h_qkvz_step.data());
            d_ba_step.upload(h_ba_step.data());
            gdn_step_forward(d_qkvz_step.ptr, d_ba_step.ptr, d_conv_w.ptr, d_ssm_a.ptr, d_dt_bias.ptr, d_ssm_norm.ptr,
                             d_cs_f.ptr, d_ss_f.ptr, d_out_step.ptr, sc_f, n_seqs, 1, kRmsEps);
            if (t == T - 1) {
                quant_q8_1_vec(d_out_step.ptr, d_out_q8_ref.ptr, n_seqs, kGdnInnerSize);
            }
            hip_check(hipDeviceSynchronize(), "gdn fused decode sync");
            d_out_step.download(h_out_step.data());
            for (int s = 0; s < n_seqs; ++s) {
                const size_t dst_row = static_cast<size_t>(s) * T + t;
                std::memcpy(got_out_fused.data() + dst_row * kGdnInnerSize,
                            h_out_step.data() + static_cast<size_t>(s) * kGdnInnerSize,
                            kGdnInnerSize * sizeof(float));
            }
        }
        std::vector<float> got_ss_f(ref_ssm_state.size()), got_cs_f(ref_conv_state.size());
        d_ss_f.download(got_ss_f.data());
        d_cs_f.download(got_cs_f.data());
        std::vector<BlockQ8_1> h_oq8(d_out_q8.count), h_oq8_ref(d_out_q8_ref.count);
        d_out_q8.download(h_oq8.data());
        d_out_q8_ref.download(h_oq8_ref.data());
        if (std::memcmp(h_oq8.data(), h_oq8_ref.data(), h_oq8.size() * sizeof(BlockQ8_1)) != 0) {
            throw std::runtime_error("GDN fused decode out_q8 mismatch vs quant_q8_1_vec");
        }
        const auto err_f_ref = compare_vecs(ref_out, got_out_fused);
        const auto err_f_ss  = compare_vecs(ref_ssm_state, got_ss_f);
        const auto err_f_cs  = compare_vecs(ref_conv_state, got_cs_f);
        std::printf("  PASS (fused_decode vs ref: max=%.2e rel=%.2e | state_max=%.2e | conv_max=%.2e | out_q8=BIT_EXACT)\n",
                    err_f_ref.max_abs, err_f_ref.rel_l2, err_f_ss.max_abs, err_f_cs.max_abs);
        if (err_f_ref.max_abs > 1e-4f || err_f_ss.max_abs > 1e-4f || err_f_cs.max_abs > 1e-6f) {
            throw std::runtime_error("GDN fused decode parity tolerance exceeded");
        }
    }

    // Test C3: Multi-chunk GDN chunked WY prefill (T=77 partial tail & T=512 16-chunk) vs T=1 sequential!
    for (int T_test : {77, 512}) {
        std::printf("[Test C3] GDN chunked WY prefill (T=%d) vs %dx T=1 sequential...\n", T_test, T_test);
        std::vector<float> qt(size_t(T_test) * 16 * 128), kt(size_t(T_test) * 16 * 128), vt(size_t(T_test) * 32 * 128);
        std::vector<float> bt(size_t(T_test) * 32), gt(size_t(T_test) * 32);
        for (int t = 0; t < T_test; ++t) {
            for (int h = 0; h < 16; ++h) {
                double sq_q = 0.0, sq_k = 0.0;
                for (int i = 0; i < 128; ++i) {
                    const float qv = dist(rng), kv = dist(rng);
                    qt[(size_t(t) * 16 + h) * 128 + i] = qv;
                    kt[(size_t(t) * 16 + h) * 128 + i] = kv;
                    sq_q += double(qv) * qv;
                    sq_k += double(kv) * kv;
                }
                const float iq = 1.0f / std::sqrt(float(sq_q) + kRmsEps);
                const float ik = 1.0f / std::sqrt(float(sq_k) + kRmsEps);
                for (int i = 0; i < 128; ++i) {
                    qt[(size_t(t) * 16 + h) * 128 + i] *= iq;
                    kt[(size_t(t) * 16 + h) * 128 + i] *= ik;
                }
            }
            for (int h = 0; h < 32; ++h) {
                for (int i = 0; i < 128; ++i) vt[(size_t(t) * 32 + h) * 128 + i] = dist(rng);
                bt[size_t(t) * 32 + h] = cpu_sigmoid(dist(rng));
                gt[size_t(t) * 32 + h] = -std::fabs(dist(rng)) * 0.5f;
            }
        }
        std::vector<float> ss0(32 * 128 * 128);
        for (auto& x : ss0) x = dist(rng) * 0.1f;

        DevBuf<float> dq(qt.size()), dk(kt.size()), dv(vt.size()), db(bt.size()), dg(gt.size());
        dq.upload(qt.data()); dk.upload(kt.data()); dv.upload(vt.data()); db.upload(bt.data()); dg.upload(gt.data());
        DevBuf<float> dss_chunk(ss0.size()), dss_seq(ss0.size());
        DevBuf<float> do_chunk(size_t(T_test) * 32 * 128), do_seq(size_t(T_test) * 32 * 128);
        dss_chunk.upload(ss0.data()); dss_seq.upload(ss0.data());

        gdn_recurrence(dq.ptr, dk.ptr, dv.ptr, db.ptr, dg.ptr, dss_chunk.ptr, do_chunk.ptr, 1, T_test);
        for (int t = 0; t < T_test; ++t) {
            gdn_recurrence(dq.ptr + size_t(t) * 16 * 128, dk.ptr + size_t(t) * 16 * 128,
                           dv.ptr + size_t(t) * 32 * 128, db.ptr + size_t(t) * 32, dg.ptr + size_t(t) * 32,
                           dss_seq.ptr, do_seq.ptr + size_t(t) * 32 * 128, 1, 1);
        }
        hip_check(hipDeviceSynchronize(), "gdn chunked parity sync");
        std::vector<float> ho_chunk(size_t(T_test) * 32 * 128), ho_seq(size_t(T_test) * 32 * 128);
        std::vector<float> hss_chunk(ss0.size()), hss_seq(ss0.size());
        do_chunk.download(ho_chunk.data()); do_seq.download(ho_seq.data());
        dss_chunk.download(hss_chunk.data()); dss_seq.download(hss_seq.data());
        const auto eo = compare_vecs(ho_seq, ho_chunk);
        const auto es = compare_vecs(hss_seq, hss_chunk);
        std::printf("  PASS (T=%d chunked WY vs T=1 seq: out_max=%.2e rel=%.2e | state_max=%.2e rel=%.2e)\n",
                    T_test, eo.max_abs, eo.rel_l2, es.max_abs, es.rel_l2);
        if (eo.max_abs > 1e-4f || es.max_abs > 1e-4f) {
            throw std::runtime_error("GDN chunked WY parity tolerance exceeded");
        }
    }

    // Test C4: Phase 5B 1-WMMA FP16 Chunked WY GDN + Fused Gated RMSNorm + out_f16_opt
    // Verified against exact T=1 sequential GDN at T=32, 77, 512, and 2048!
    for (int T_test : {32, 77, 512, 2048}) {
        std::printf("[Test C4] Phase 5B 1-WMMA fast GDN + fused Gated RMSNorm (T=%d) vs %dx T=1 sequential...\n",
                    T_test, T_test);
        std::vector<float> qt(size_t(T_test) * 16 * 128), kt(size_t(T_test) * 16 * 128), vt(size_t(T_test) * 32 * 128);
        std::vector<float> zt(size_t(T_test) * 32 * 128);
        std::vector<float> bt(size_t(T_test) * 32), gt(size_t(T_test) * 32);
        for (int t = 0; t < T_test; ++t) {
            for (int h = 0; h < 16; ++h) {
                double sq_q = 0.0, sq_k = 0.0;
                for (int i = 0; i < 128; ++i) {
                    const float qv = dist(rng), kv = dist(rng);
                    qt[(size_t(t) * 16 + h) * 128 + i] = qv;
                    kt[(size_t(t) * 16 + h) * 128 + i] = kv;
                    sq_q += double(qv) * qv;
                    sq_k += double(kv) * kv;
                }
                const float iq = 1.0f / std::sqrt(float(sq_q) + kRmsEps);
                const float ik = 1.0f / std::sqrt(float(sq_k) + kRmsEps);
                for (int i = 0; i < 128; ++i) {
                    qt[(size_t(t) * 16 + h) * 128 + i] *= iq;
                    kt[(size_t(t) * 16 + h) * 128 + i] *= ik;
                }
            }
            for (int h = 0; h < 32; ++h) {
                for (int i = 0; i < 128; ++i) {
                    vt[(size_t(t) * 32 + h) * 128 + i] = dist(rng);
                    zt[(size_t(t) * 32 + h) * 128 + i] = dist(rng);
                }
                bt[size_t(t) * 32 + h] = cpu_sigmoid(dist(rng));
                gt[size_t(t) * 32 + h] = -std::fabs(dist(rng)) * 0.5f;
            }
        }
        std::vector<float> ss0(32 * 128 * 128);
        for (auto& x : ss0) x = dist(rng) * 0.1f;

        DevBuf<float> dq(qt.size()), dk(kt.size()), dv(vt.size()), dz(zt.size()), db(bt.size()), dg(gt.size());
        dq.upload(qt.data()); dk.upload(kt.data()); dv.upload(vt.data());
        dz.upload(zt.data()); db.upload(bt.data()); dg.upload(gt.data());
        DevBuf<float> dss_fast(ss0.size()), dss_seq(ss0.size());
        DevBuf<float> do_seq_raw(size_t(T_test) * 32 * 128);
        DevBuf<float> dout_fast(size_t(T_test) * 32 * 128), dout_seq(size_t(T_test) * 32 * 128);
        DevBuf<__half> dout_fast_f16(size_t(T_test) * 32 * 128);
        dss_fast.upload(ss0.data()); dss_seq.upload(ss0.data());

        // Fast 1-WMMA + fused Gated RMSNorm + FP16 emit
        gdn_recurrence_chunked_wmma_fast_f16(
            dq.ptr, dk.ptr, dv.ptr, db.ptr, dg.ptr, d_ssm_norm.ptr, dz.ptr, kGdnInnerSize,
            dss_fast.ptr, dout_fast.ptr, dout_fast_f16.ptr, 1, T_test, kRmsEps);

        // Exact T=1 sequential reference + exact gdn_gated_rmsnorm
        for (int t = 0; t < T_test; ++t) {
            gdn_recurrence(dq.ptr + size_t(t) * 16 * 128, dk.ptr + size_t(t) * 16 * 128,
                           dv.ptr + size_t(t) * 32 * 128, db.ptr + size_t(t) * 32, dg.ptr + size_t(t) * 32,
                           dss_seq.ptr, do_seq_raw.ptr + size_t(t) * 32 * 128, 1, 1);
        }
        gdn_gated_rmsnorm(do_seq_raw.ptr, d_ssm_norm.ptr, dz.ptr, kGdnInnerSize,
                          dout_seq.ptr, 1, T_test, kRmsEps);
        hip_check(hipDeviceSynchronize(), "gdn fast_f16 parity sync");

        std::vector<float> hout_fast(dout_fast.count), hout_seq(dout_seq.count);
        std::vector<float> hss_fast(ss0.size()), hss_seq(ss0.size());
        std::vector<uint16_t> hout_f16_raw(dout_fast_f16.count);
        dout_fast.download(hout_fast.data()); dout_seq.download(hout_seq.data());
        dss_fast.download(hss_fast.data()); dss_seq.download(hss_seq.data());
        hip_check(hipMemcpy(hout_f16_raw.data(), dout_fast_f16.ptr,
                            hout_f16_raw.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "D2H gdn f16");
        std::vector<float> hout_fast_f16(hout_f16_raw.size());
        for (size_t i = 0; i < hout_f16_raw.size(); ++i) hout_fast_f16[i] = fp16_to_f32(hout_f16_raw[i]);

        const auto eo     = compare_vecs(hout_seq, hout_fast);
        const auto eo_f16 = compare_vecs(hout_seq, hout_fast_f16);
        const auto es     = compare_vecs(hss_seq, hss_fast);
        std::printf("  PASS (T=%d 1-WMMA fast vs T=1 seq: out_max=%.2e rel=%.2e | f16_max=%.2e rel=%.2e | state_max=%.2e rel=%.2e)\n",
                    T_test, eo.max_abs, eo.rel_l2, eo_f16.max_abs, eo_f16.rel_l2, es.max_abs, es.rel_l2);
        if (eo.rel_l2 > 1e-3f || es.rel_l2 > 1e-3f || eo.max_abs > 5e-3f || es.max_abs > 1e-3f) {
            throw std::runtime_error("Phase 5B 1-WMMA fast GDN parity tolerance exceeded");
        }
    }

    // Also verify gdn_step_forward with fast_f16_wmma=true + out_f16_opt on T=32, n_seqs=2 vs CPU ref!
    {
        DevBuf<float> d_cs_f5(h_conv_state_init.size()); d_cs_f5.upload(h_conv_state_init.data());
        DevBuf<float> d_ss_f5(h_ssm_state_init.size());  d_ss_f5.upload(h_ssm_state_init.data());
        DevBuf<float> d_out_f5(ref_out.size());
        DevBuf<__half> d_out_f5_h(ref_out.size());
        GdnStepScratch sc_f5{d_sc_q.ptr, d_sc_k.ptr, d_sc_v.ptr, d_sc_beta.ptr, d_sc_gate.ptr, nullptr,
                             nullptr, nullptr, nullptr, nullptr, /*fast_f16_wmma=*/true, d_out_f5_h.ptr};
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_conv_w.ptr, d_ssm_a.ptr, d_dt_bias.ptr, d_ssm_norm.ptr,
                         d_cs_f5.ptr, d_ss_f5.ptr, d_out_f5.ptr, sc_f5, n_seqs, T, kRmsEps);
        hip_check(hipDeviceSynchronize(), "gdn_step_forward fast_f16 sync");
        std::vector<float> got_f5(ref_out.size()), got_ss_f5(ref_ssm_state.size());
        d_out_f5.download(got_f5.data());
        d_ss_f5.download(got_ss_f5.data());
        const auto ef5_o = compare_vecs(ref_out, got_f5);
        const auto ef5_s = compare_vecs(ref_ssm_state, got_ss_f5);
        std::printf("[Test C4b] gdn_step_forward(fast_f16_wmma=true, n_seqs=2, T=32, o=nullptr): out_max=%.2e rel=%.2e state_max=%.2e\n",
                    ef5_o.max_abs, ef5_o.rel_l2, ef5_s.max_abs);
        if (ef5_o.rel_l2 > 1e-3f || ef5_o.max_abs > 5e-3f || ef5_s.max_abs > 1e-3f) {
            throw std::runtime_error("gdn_step_forward fast_f16_wmma parity tolerance exceeded");
        }
    }
}

// ============================================================================
// Test (d): MoE Router (256->top-8), Shared Expert, and Prefill Bucketing
// ============================================================================

void test_moe_router_shared_and_buckets() {
    std::printf("[Test D1] MoE 256->top-8 softmax+renorm (normal, ties, extreme logits, generic fallback)...\n");
    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    const int T = 17;
    std::vector<float> h_logits(T * kMoeNumExperts);
    for (auto& v : h_logits) v = dist(rng);
    // Token 1: exact ties across 12 experts to verify lower-ID tie-breaking
    for (int e = 0; e < kMoeNumExperts; ++e) h_logits[1 * kMoeNumExperts + e] = -5.0f;
    for (int e : {5, 37, 69, 101, 133, 165, 197, 229, 4, 36, 200, 255}) {
        h_logits[1 * kMoeNumExperts + e] = 2.5f;
    }
    // Token 2: extreme large logits to test numerical stability
    for (int e = 0; e < kMoeNumExperts; ++e) h_logits[2 * kMoeNumExperts + e] = 500.0f + 0.1f * static_cast<float>(e);

    // Exact CPU reference
    std::vector<int32_t> ref_ids(T * kMoeTopK);
    std::vector<float>   ref_w(T * kMoeTopK);
    for (int t = 0; t < T; ++t) {
        const float* row = h_logits.data() + t * kMoeNumExperts;
        float max_l = row[0];
        for (int e = 1; e < kMoeNumExperts; ++e) max_l = std::max(max_l, row[e]);
        std::vector<float> probs(kMoeNumExperts);
        double sum_p = 0.0;
        for (int e = 0; e < kMoeNumExperts; ++e) {
            probs[e] = std::exp(row[e] - max_l);
            sum_p += probs[e];
        }
        for (int e = 0; e < kMoeNumExperts; ++e) probs[e] = static_cast<float>(probs[e] / sum_p);

        std::vector<int32_t> idx(kMoeNumExperts);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + kMoeTopK, idx.end(), [&](int32_t a, int32_t b) {
            if (probs[a] != probs[b]) return probs[a] > probs[b];
            return a < b;
        });
        float w_sum = 0.0f;
        for (int k = 0; k < kMoeTopK; ++k) w_sum += probs[idx[k]];
        const float denom = std::max(w_sum, kMoeNormMinSum);
        for (int k = 0; k < kMoeTopK; ++k) {
            ref_ids[t * kMoeTopK + k] = idx[k];
            ref_w[t * kMoeTopK + k]   = probs[idx[k]] / denom;
        }
    }

    DevBuf<float> d_logits(h_logits.size()); d_logits.upload(h_logits.data());
    DevBuf<int32_t> d_ids(T * kMoeTopK);
    DevBuf<float> d_w(T * kMoeTopK);
    moe_router_softmax_topk(d_logits.ptr, d_ids.ptr, d_w.ptr, T, kMoeNumExperts, kMoeTopK);
    hip_check(hipDeviceSynchronize(), "moe router sync");
    std::vector<int32_t> got_ids(T * kMoeTopK);
    std::vector<float>   got_w(T * kMoeTopK);
    d_ids.download(got_ids.data());
    d_w.download(got_w.data());

    for (size_t i = 0; i < ref_ids.size(); ++i) {
        if (got_ids[i] != ref_ids[i]) {
            throw std::runtime_error("MoE router top_id mismatch at " + std::to_string(i) +
                                     " (ref=" + std::to_string(ref_ids[i]) +
                                     ", got=" + std::to_string(got_ids[i]) + ")");
        }
    }
    const auto err_w = compare_vecs(ref_w, got_w);
    if (err_w.max_abs > 1e-5f) {
        throw std::runtime_error("MoE router weight mismatch");
    }

    // Generic fallback test (E=64, K=4)
    const int E_gen = 64, K_gen = 4;
    std::vector<float> h_log_gen(5 * E_gen);
    for (auto& v : h_log_gen) v = dist(rng);
    DevBuf<float> d_log_gen(h_log_gen.size()); d_log_gen.upload(h_log_gen.data());
    DevBuf<int32_t> d_ids_gen(5 * K_gen);
    DevBuf<float> d_w_gen(5 * K_gen);
    moe_router_softmax_topk(d_log_gen.ptr, d_ids_gen.ptr, d_w_gen.ptr, 5, E_gen, K_gen);
    hip_check(hipDeviceSynchronize(), "moe router generic sync");
    std::vector<int32_t> got_ids_gen(5 * K_gen);
    std::vector<float>   got_w_gen(5 * K_gen);
    d_ids_gen.download(got_ids_gen.data());
    d_w_gen.download(got_w_gen.data());
    for (int t = 0; t < 5; ++t) {
        float s = 0.0f;
        for (int k = 0; k < K_gen; ++k) s += got_w_gen[t * K_gen + k];
        if (std::fabs(s - 1.0f) > 1e-5f) throw std::runtime_error("Generic MoE router weights do not sum to 1");
    }
    std::printf("  PASS (256->8 exact IDs=100%%, ties=exact, max_w_err=%.2e, generic 64->4 OK)\n", err_w.max_abs);

    // Test D1b: Fused F32 Router (w_router [256, 2048] + softmax + top-8 + renorm; 1-launch & 2-launch)
    {
        std::printf("[Test D1b] Fused F32 Router (B=1 & B=4, 1-launch atomic epilogue & 2-launch vs CPU ref)...\n");
        const int T_r = 4;
        std::vector<float> h_wr(kMoeNumExperts * kHidden), h_xr(T_r * kHidden);
        for (auto& v : h_wr) v = dist(rng) * 0.05f;
        for (auto& v : h_xr) v = dist(rng) * 0.4f;
        std::vector<float> ref_rlog;
        cpu_matmul(h_xr, h_wr, ref_rlog, T_r, kMoeNumExperts, kHidden);

        std::vector<int32_t> ref_rids(T_r * kMoeTopK);
        std::vector<float>   ref_rw(T_r * kMoeTopK);
        for (int t = 0; t < T_r; ++t) {
            const float* row = ref_rlog.data() + t * kMoeNumExperts;
            float max_l = row[0];
            for (int e = 1; e < kMoeNumExperts; ++e) max_l = std::max(max_l, row[e]);
            std::vector<float> probs(kMoeNumExperts);
            double sum_p = 0.0;
            for (int e = 0; e < kMoeNumExperts; ++e) {
                probs[e] = std::exp(row[e] - max_l);
                sum_p += probs[e];
            }
            for (int e = 0; e < kMoeNumExperts; ++e) probs[e] = static_cast<float>(probs[e] / sum_p);
            std::vector<int32_t> idx(kMoeNumExperts);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + kMoeTopK, idx.end(), [&](int32_t a, int32_t b) {
                if (probs[a] != probs[b]) return probs[a] > probs[b];
                return a < b;
            });
            float ws = 0.0f;
            for (int k = 0; k < kMoeTopK; ++k) ws += probs[idx[k]];
            const float den = std::max(ws, kMoeNormMinSum);
            for (int k = 0; k < kMoeTopK; ++k) {
                ref_rids[t * kMoeTopK + k] = idx[k];
                ref_rw[t * kMoeTopK + k]   = probs[idx[k]] / den;
            }
        }

        DevBuf<float> d_wr(h_wr.size()), d_xr(h_xr.size()), d_rlog(T_r * kMoeNumExperts);
        d_wr.upload(h_wr.data()); d_xr.upload(h_xr.data());
        DevBuf<int32_t> d_rids(T_r * kMoeTopK);
        DevBuf<float> d_rw(T_r * kMoeTopK);
        DevBuf<uint32_t> d_rcnt(T_r); d_rcnt.zero();

        // Run 3 times in a row to verify self-resetting done_counter!
        for (int rep = 0; rep < 3; ++rep) {
            moe_router_f32_fused_decode(d_wr.ptr, d_xr.ptr, d_rids.ptr, d_rw.ptr,
                                        d_rlog.ptr, T_r, kMoeNumExperts, kHidden, kMoeTopK,
                                        nullptr, d_rcnt.ptr);
        }
        hip_check(hipDeviceSynchronize(), "router fused 1-launch sync");
        std::vector<int32_t> got_rids(T_r * kMoeTopK);
        std::vector<float>   got_rw(T_r * kMoeTopK);
        d_rids.download(got_rids.data());
        d_rw.download(got_rw.data());
        for (size_t i = 0; i < ref_rids.size(); ++i) {
            if (got_rids[i] != ref_rids[i]) {
                throw std::runtime_error("Fused F32 router (1-launch) top_id mismatch");
            }
        }
        const auto err_r1 = compare_vecs(ref_rw, got_rw);

        // Also test 2-launch (done_counter == nullptr)
        moe_router_f32_fused_decode(d_wr.ptr, d_xr.ptr, d_rids.ptr, d_rw.ptr,
                                    d_rlog.ptr, T_r, kMoeNumExperts, kHidden, kMoeTopK,
                                    nullptr, nullptr);
        hip_check(hipDeviceSynchronize(), "router fused 2-launch sync");
        d_rids.download(got_rids.data());
        d_rw.download(got_rw.data());
        for (size_t i = 0; i < ref_rids.size(); ++i) {
            if (got_rids[i] != ref_rids[i]) {
                throw std::runtime_error("Fused F32 router (2-launch) top_id mismatch");
            }
        }
        const auto err_r2 = compare_vecs(ref_rw, got_rw);
        if (err_r1.max_abs > 1e-5f || err_r2.max_abs > 1e-5f) {
            throw std::runtime_error("Fused F32 router weight mismatch");
        }
        std::printf("  PASS (1-launch 3x replay: exact IDs, w_max=%.2e | 2-launch: exact IDs, w_max=%.2e)\n",
                    err_r1.max_abs, err_r2.max_abs);
    }

    // Test D2: Shared expert decode + prefill paths
    std::printf("[Test D2] Shared expert gate + SwiGLU + fused add (decode Q8_0 + prefill QuantBlas)...\n");
    const int T_sh = 6;
    std::vector<float> h_x(T_sh * kHidden), h_moe_in(T_sh * kHidden), h_w_gate_inp(kHidden);
    for (auto& v : h_x) v = dist(rng) * 0.3f;
    for (auto& v : h_moe_in) v = dist(rng) * 0.5f;
    for (auto& v : h_w_gate_inp) v = dist(rng) * 0.05f;

    std::vector<uint8_t> raw_g, raw_u, raw_d;
    std::vector<float> deq_g, deq_u, deq_d;
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, raw_g, deq_g);
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, raw_u, deq_u);
    make_q8_0_matrix(rng, kHidden, kSharedIntermediate, 0.04f, raw_d, deq_d);

    std::vector<float> ref_g, ref_u;
    cpu_matmul(h_x, deq_g, ref_g, T_sh, kSharedIntermediate, kHidden);
    cpu_matmul(h_x, deq_u, ref_u, T_sh, kSharedIntermediate, kHidden);
    std::vector<float> ref_hid(T_sh * kSharedIntermediate);
    for (size_t i = 0; i < ref_hid.size(); ++i) ref_hid[i] = cpu_silu(ref_g[i]) * ref_u[i];
    std::vector<float> ref_down;
    cpu_matmul(ref_hid, deq_d, ref_down, T_sh, kHidden, kSharedIntermediate);
    std::vector<float> ref_sh_out = h_moe_in;
    for (int t = 0; t < T_sh; ++t) {
        double dot = 0.0;
        for (int d = 0; d < kHidden; ++d) dot += static_cast<double>(h_w_gate_inp[d]) * static_cast<double>(h_x[t * kHidden + d]);
        const float sg = cpu_sigmoid(static_cast<float>(dot));
        for (int d = 0; d < kHidden; ++d) {
            ref_sh_out[t * kHidden + d] += sg * ref_down[t * kHidden + d];
        }
    }

    DevBuf<uint8_t> d_wg(raw_g.size()); d_wg.upload(raw_g.data());
    DevBuf<uint8_t> d_wu(raw_u.size()); d_wu.upload(raw_u.data());
    DevBuf<uint8_t> d_wd(raw_d.size()); d_wd.upload(raw_d.data());
    TensorRef wg_ref{d_wg.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
    TensorRef wu_ref{d_wu.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
    TensorRef wd_ref{d_wd.ptr, GgmlType::Q8_0, kHidden, kSharedIntermediate, 1};

    DevBuf<float> d_x(h_x.size()); d_x.upload(h_x.data());
    DevBuf<float> d_w_ginp(h_w_gate_inp.size()); d_w_ginp.upload(h_w_gate_inp.data());
    DevBuf<int32_t> d_zero_ids(T_sh); d_zero_ids.zero();
    DevBuf<float> d_sg(T_sh), d_hid(T_sh * kSharedIntermediate);
    DevBuf<float> d_gp(T_sh * kSharedIntermediate), d_up(T_sh * kSharedIntermediate), d_do(T_sh * kHidden);
    SharedExpertScratch sh_sc{d_zero_ids.ptr, d_sg.ptr, d_hid.ptr, d_gp.ptr, d_up.ptr, d_do.ptr};

    // Decode B=1 (q8_1_dp4a fast path via shared_expert_decode_fused_q8_0, on-the-fly & pre-quantized x_q8)
    DevBuf<float> d_moe_dec(kHidden); d_moe_dec.upload(h_moe_in.data(), kHidden);
    shared_expert_gate_swiglu_add(wg_ref, wu_ref, wd_ref, d_w_ginp.ptr, d_x.ptr, d_moe_dec.ptr,
                                  sh_sc, 1, nullptr, nullptr, GemvActMode::q8_1_dp4a);
    hip_check(hipDeviceSynchronize(), "shared expert decode q8_1 sync");
    std::vector<float> got_sh_dec(kHidden);
    d_moe_dec.download(got_sh_dec.data());
    std::vector<float> ref_sh_t0(ref_sh_out.begin(), ref_sh_out.begin() + kHidden);
    const auto err_sh_dec = compare_vecs(ref_sh_t0, got_sh_dec);

    // Decode B=4 with pre-quantized BlockQ8_1 x_q8
    DevBuf<BlockQ8_1> d_x_q8(4 * (kHidden / 32));
    quant_q8_1_vec(d_x.ptr, d_x_q8.ptr, 4, kHidden);
    DevBuf<float> d_moe_dec4(4 * kHidden); d_moe_dec4.upload(h_moe_in.data(), 4 * kHidden);
    shared_expert_decode_fused_q8_0(wg_ref, wu_ref, wd_ref, d_w_ginp.ptr, d_x.ptr, d_x_q8.ptr,
                                    d_moe_dec4.ptr, d_sg.ptr, d_hid.ptr, 4);
    hip_check(hipDeviceSynchronize(), "shared expert decode preq B=4 sync");
    std::vector<float> got_sh_dec4(4 * kHidden);
    d_moe_dec4.download(got_sh_dec4.data());
    std::vector<float> ref_sh_4(ref_sh_out.begin(), ref_sh_out.begin() + 4 * kHidden);
    const auto err_sh_dec4 = compare_vecs(ref_sh_4, got_sh_dec4);
    if (err_sh_dec4.rel_l2 > 1.5e-2f) {
        throw std::runtime_error("Shared expert pre-quantized B=4 parity tolerance exceeded");
    }

    // Also verify add_residual=false mode (for race-free parallel aux_stream execution)!
    DevBuf<float> d_shexp_only(4 * kHidden);
    d_shexp_only.zero();
    shared_expert_decode_fused_q8_0(wg_ref, wu_ref, wd_ref, d_w_ginp.ptr, d_x.ptr, d_x_q8.ptr,
                                    d_shexp_only.ptr, d_sg.ptr, d_hid.ptr, 4, nullptr, /*add_residual=*/false);
    hip_check(hipDeviceSynchronize(), "shared expert add_residual=false sync");
    std::vector<float> got_shexp_only(4 * kHidden);
    d_shexp_only.download(got_shexp_only.data());
    std::vector<float> ref_shexp_only(4 * kHidden);
    for (int i = 0; i < 4 * kHidden; ++i) ref_shexp_only[i] = ref_sh_out[i] - h_moe_in[i];
    const auto err_sh_nores = compare_vecs(ref_shexp_only, got_shexp_only);
    if (err_sh_nores.rel_l2 > 1.5e-2f) {
        throw std::runtime_error("Shared expert add_residual=false parity tolerance exceeded");
    }

    // Phase 4C: Verify 1-launch super-fused Router + SharedExp (3x replay self-resetting grid_bar!)
    {
        std::vector<float> h_wr_f(kMoeNumExperts * kHidden);
        for (auto& v : h_wr_f) v = dist(rng) * 0.05f;
        DevBuf<float> d_wr_f(h_wr_f.size()); d_wr_f.upload(h_wr_f.data());
        DevBuf<float> d_rlog(kMoeNumExperts), d_tw_ref(kMoeTopK), d_tw_f(kMoeTopK), d_sh_f(kHidden);
        DevBuf<int32_t> d_ti_ref(kMoeTopK), d_ti_f(kMoeTopK);
        DevBuf<uint32_t> d_rdone(1), d_rbar(4);
        d_rdone.zero(); d_rbar.zero();

        moe_router_f32_fused_decode(d_wr_f.ptr, d_x.ptr, d_ti_ref.ptr, d_tw_ref.ptr, d_rlog.ptr,
                                    1, kMoeNumExperts, kHidden, kMoeTopK, nullptr, d_rdone.ptr);
        for (int rep = 0; rep < 3; ++rep) {
            moe_router_and_shexp_decode_q8_0(
                d_wr_f.ptr, wg_ref, wu_ref, wd_ref, d_w_ginp.ptr, d_x.ptr, d_x_q8.ptr,
                d_rlog.ptr, d_ti_f.ptr, d_tw_f.ptr, d_sg.ptr, d_hid.ptr, d_sh_f.ptr,
                d_rbar.ptr, d_rdone.ptr, nullptr);
        }
        hip_check(hipDeviceSynchronize(), "router+shexp 1L sync");
        std::vector<int32_t> ti_r(kMoeTopK), ti_f(kMoeTopK);
        std::vector<float> tw_r(kMoeTopK), tw_f(kMoeTopK), sh_f(kHidden);
        d_ti_ref.download(ti_r.data()); d_ti_f.download(ti_f.data());
        d_tw_ref.download(tw_r.data()); d_tw_f.download(tw_f.data());
        d_sh_f.download(sh_f.data());
        for (int k = 0; k < kMoeTopK; ++k) {
            if (ti_r[k] != ti_f[k] || std::fabs(tw_r[k] - tw_f[k]) > 1e-5f) {
                throw std::runtime_error("moe_router_and_shexp_decode_q8_0 router parity mismatch");
            }
        }
        std::vector<float> sh_ref_t0(got_shexp_only.begin(), got_shexp_only.begin() + kHidden);
        const auto err_rsh = compare_vecs(sh_ref_t0, sh_f);
        if (err_rsh.max_abs > 1e-5f) {
            throw std::runtime_error("moe_router_and_shexp_decode_q8_0 shexp parity mismatch");
        }
        std::printf("  [Test D2b] 1-launch Router+SharedExp (3x replay): exact IDs, shexp_max_diff=%.2e\n",
                    err_rsh.max_abs);
    }

    // Decode B=1 (exact fp32_ref path — verifies zero math/wiring error)
    d_moe_dec.upload(h_moe_in.data(), kHidden);
    shared_expert_gate_swiglu_add(wg_ref, wu_ref, wd_ref, d_w_ginp.ptr, d_x.ptr, d_moe_dec.ptr,
                                  sh_sc, 1, nullptr, nullptr, GemvActMode::fp32_ref);
    hip_check(hipDeviceSynchronize(), "shared expert decode fp32_ref sync");
    std::vector<float> got_sh_dec_fp32(kHidden);
    d_moe_dec.download(got_sh_dec_fp32.data());
    const auto err_sh_dec_fp32 = compare_vecs(ref_sh_t0, got_sh_dec_fp32);

    // Prefill T=6 (uses QuantBlas + shared_expert_swiglu + shared_expert_gated_add)
    QuantBlas blas;
    DevBuf<float> d_moe_pre(h_moe_in.size()); d_moe_pre.upload(h_moe_in.data());
    shared_expert_gate_swiglu_add(wg_ref, wu_ref, wd_ref, d_w_ginp.ptr, d_x.ptr, d_moe_pre.ptr,
                                  sh_sc, T_sh, nullptr, &blas, GemvActMode::q8_1_dp4a);
    hip_check(hipDeviceSynchronize(), "shared expert prefill sync");
    std::vector<float> got_sh_pre(T_sh * kHidden);
    d_moe_pre.download(got_sh_pre.data());
    const auto err_sh_pre = compare_vecs(ref_sh_out, got_sh_pre);
    std::printf("  PASS (decode_q8_1: rel=%.2e | decode_fp32_ref: max=%.2e rel=%.2e | prefill_T6: rel=%.2e)\n",
                err_sh_dec.rel_l2, err_sh_dec_fp32.max_abs, err_sh_dec_fp32.rel_l2, err_sh_pre.rel_l2);
    if (err_sh_dec.rel_l2 > 1.5e-2f || err_sh_dec_fp32.rel_l2 > 1e-5f || err_sh_pre.rel_l2 > 5e-3f) {
        throw std::runtime_error("Shared expert parity tolerance exceeded");
    }

    // Test D3: Prefill token-expert bucketing + GPU gather + atomic-free weighted reduction
    std::printf("[Test D3] Prefill MoE bucketing (build_moe_buckets + moe_gather_tokens + moe_gather_weighted_sum)...\n");
    const MoeBuckets buckets = build_moe_buckets(ref_ids.data(), ref_w.data(), T, kMoeNumExperts, kMoeTopK);
    const int total_assign = T * kMoeTopK;
    if (buckets.expert_offsets[kMoeNumExperts] != total_assign) {
        throw std::runtime_error("build_moe_buckets total count mismatch");
    }
    std::vector<float> h_tok_x(T * kHidden);
    for (auto& v : h_tok_x) v = dist(rng);

    // Simulate per-expert scaling factor (1.0f + 0.01f * expert_id) on gathered tokens
    DevBuf<float> d_tok_x(h_tok_x.size()); d_tok_x.upload(h_tok_x.data());
    DevBuf<int32_t> d_sorted_tok(buckets.sorted_token_ids.size()); d_sorted_tok.upload(buckets.sorted_token_ids.data());
    DevBuf<float> d_gathered(static_cast<size_t>(total_assign) * kHidden);
    moe_gather_tokens(d_tok_x.ptr, d_sorted_tok.ptr, d_gathered.ptr, total_assign, kHidden);
    hip_check(hipDeviceSynchronize(), "moe_gather_tokens sync");

    std::vector<float> h_exp_outs(static_cast<size_t>(total_assign) * kHidden);
    d_gathered.download(h_exp_outs.data());
    for (int32_t e : buckets.active_experts) {
        const float factor = 1.0f + 0.01f * static_cast<float>(e);
        for (int32_t s = buckets.expert_offsets[e]; s < buckets.expert_offsets[e + 1]; ++s) {
            for (int d = 0; d < kHidden; ++d) {
                h_exp_outs[static_cast<size_t>(s) * kHidden + d] *= factor;
            }
        }
    }
    d_gathered.upload(h_exp_outs.data());

    DevBuf<int32_t> d_slot_map(buckets.token_slot_to_sorted.size());
    d_slot_map.upload(buckets.token_slot_to_sorted.data());
    DevBuf<float> d_ref_w(ref_w.size()); d_ref_w.upload(ref_w.data());
    DevBuf<float> d_bucket_out(T * kHidden);
    moe_gather_weighted_sum(d_gathered.ptr, d_slot_map.ptr, d_ref_w.ptr, d_bucket_out.ptr,
                            T, kMoeTopK, kHidden);
    hip_check(hipDeviceSynchronize(), "moe_gather_weighted_sum sync");
    std::vector<float> got_bucket_out(T * kHidden);
    d_bucket_out.download(got_bucket_out.data());

    std::vector<float> ref_bucket_out(T * kHidden, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < kMoeTopK; ++k) {
            const float factor = 1.0f + 0.01f * static_cast<float>(ref_ids[t * kMoeTopK + k]);
            const float w = ref_w[t * kMoeTopK + k];
            for (int d = 0; d < kHidden; ++d) {
                ref_bucket_out[t * kHidden + d] += w * factor * h_tok_x[t * kHidden + d];
            }
        }
    }
    const auto err_bkt = compare_vecs(ref_bucket_out, got_bucket_out);
    std::printf("  PASS (active_experts=%zu, max_err=%.2e rel=%.2e)\n",
                buckets.active_experts.size(), err_bkt.max_abs, err_bkt.rel_l2);
    if (err_bkt.max_abs > 1e-4f) {
        throw std::runtime_error("MoE bucketing gather/weighted-sum mismatch");
    }

    // Phase 5C: Router+SharedExp NT=1 bit-exact parity vs NT=0
    {
        std::vector<float> h_wr_nt(kMoeNumExperts * kHidden);
        for (auto& v : h_wr_nt) v = dist(rng) * 0.05f;
        DevBuf<float> d_wr_nt(h_wr_nt.size()); d_wr_nt.upload(h_wr_nt.data());
        DevBuf<uint32_t> d_bar(4), d_cnt(1);
        d_bar.zero(); d_cnt.zero();
        DevBuf<float> d_o0(kHidden), d_o1(kHidden), d_tw0(kMoeTopK), d_tw1(kMoeTopK), d_sg0(1), d_sg1(1);
        DevBuf<float> d_sh_hid0(kSharedIntermediate), d_sh_hid1(kSharedIntermediate);
        DevBuf<int32_t> d_ti0(kMoeTopK), d_ti1(kMoeTopK);
        DevBuf<BlockQ8_1> d_xq8(kHidden / 32);
        quant_q8_1_vec(d_x.ptr, d_xq8.ptr, 1, kHidden);
        moe_router_and_shexp_decode_q8_0(
            d_wr_nt.ptr, wg_ref, wu_ref, wd_ref, d_w_ginp.ptr,
            d_x.ptr, d_xq8.ptr, d_logits.ptr, d_ti0.ptr, d_tw0.ptr,
            d_sg0.ptr, d_sh_hid0.ptr, d_o0.ptr, d_bar.ptr, d_cnt.ptr, nullptr, false);
        moe_router_and_shexp_decode_q8_0(
            d_wr_nt.ptr, wg_ref, wu_ref, wd_ref, d_w_ginp.ptr,
            d_x.ptr, d_xq8.ptr, d_logits.ptr, d_ti1.ptr, d_tw1.ptr,
            d_sg1.ptr, d_sh_hid1.ptr, d_o1.ptr, d_bar.ptr, d_cnt.ptr, nullptr, true);
        hip_check(hipDeviceSynchronize(), "rtr+shexp nt sync");
        std::vector<float> vo0(kHidden), vo1(kHidden), vw0(kMoeTopK), vw1(kMoeTopK);
        std::vector<int32_t> vi0(kMoeTopK), vi1(kMoeTopK);
        d_o0.download(vo0.data()); d_o1.download(vo1.data());
        d_tw0.download(vw0.data()); d_tw1.download(vw1.data());
        d_ti0.download(vi0.data()); d_ti1.download(vi1.data());
        const float eo = compare_vecs(vo0, vo1).max_abs;
        const float ew = compare_vecs(vw0, vw1).max_abs;
        const bool ids_eq = (vi0 == vi1);
        if (eo != 0.0f || ew != 0.0f || !ids_eq) {
            throw std::runtime_error("Router+SharedExp NT=1 vs NT=0 bit-exact mismatch");
        }
        std::printf("  [Test D-NT] Router+SharedExp 1L NT=1 vs NT=0: out=%.1e wt=%.1e ids=BIT_EXACT [PASS]\n", eo, ew);
    }
}

// ============================================================================
// Test (e): Phase 5C GDN BF16 Recurrent State Storage Parity & Drift (T=512 & T=2048)
// Tests BOTH chunked WY prefill (3-WMMA & 1-WMMA) AND sequential T=1 1-launch decode!
// ============================================================================
static inline uint16_t host_f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
static inline float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

void test_gdn_bf16_state_drift() {
    std::printf("[Test E] Phase 5C GDN BF16 Recurrent State Drift (T=512 & T=2048: Sequential 1L Decode + Chunked WY Prefill)...\n");
    std::mt19937 rng(5050);
    std::normal_distribution<float> dist(0.0f, 0.45f);

    std::vector<float> h_cw(kGdnConvChannels * 4), h_sa(32), h_sb(32), h_sn(128);
    for (auto& v : h_cw) v = dist(rng) * 0.35f;
    for (int h = 0; h < 32; ++h) {
        h_sa[h] = -std::exp(-2.2f + 0.08f * float(h));
        h_sb[h] = -0.5f + 0.04f * float(h);
    }
    for (auto& v : h_sn) v = 0.85f + 0.25f * dist(rng);

    DevBuf<float> d_cw(h_cw.size()), d_sa(32), d_sb(32), d_sn(128);
    d_cw.upload(h_cw.data()); d_sa.upload(h_sa.data()); d_sb.upload(h_sb.data()); d_sn.upload(h_sn.data());

    for (int T_test : {512, 2048}) {
        std::vector<float> h_qkvz(size_t(T_test) * kGdnQkvzDim);
        std::vector<float> h_ba(size_t(T_test) * 64);
        for (auto& v : h_qkvz) v = dist(rng);
        for (auto& v : h_ba)   v = dist(rng);
        std::vector<float> h_cs0(3 * kGdnConvChannels);
        std::vector<float> h_ss0(32 * 128 * 128);
        std::vector<uint16_t> h_ss0_bf16(32 * 128 * 128);
        for (auto& v : h_cs0) v = dist(rng) * 0.2f;
        for (size_t i = 0; i < h_ss0.size(); ++i) {
            h_ss0[i] = dist(rng) * 0.1f;
            h_ss0_bf16[i] = host_f32_to_bf16_rne(h_ss0[i]);
        }

        DevBuf<float> d_qkvz(h_qkvz.size()), d_ba(h_ba.size());
        d_qkvz.upload(h_qkvz.data()); d_ba.upload(h_ba.data());
        DevBuf<float> d_q(size_t(T_test) * 16 * 128), d_k(size_t(T_test) * 16 * 128), d_v(size_t(T_test) * 32 * 128);
        DevBuf<float> d_b(size_t(T_test) * 32), d_g(size_t(T_test) * 32), d_o(size_t(T_test) * 32 * 128);
        DevBuf<float> d_out_fp32(size_t(T_test) * kGdnInnerSize), d_out_bf16(size_t(T_test) * kGdnInnerSize);
        DevBuf<float> d_out_fast(size_t(T_test) * kGdnInnerSize);

        // 1. Chunked WY Prefill (3-WMMA FP32 state vs 3-WMMA BF16 state vs 1-WMMA fast_f16 BF16 state)
        DevBuf<float> d_cs_p0(h_cs0.size()), d_cs_p1(h_cs0.size()), d_cs_p2(h_cs0.size());
        DevBuf<float> d_ss_p0(h_ss0.size());
        DevBuf<uint16_t> d_ss_p1(h_ss0.size()), d_ss_p2(h_ss0.size());
        d_cs_p0.upload(h_cs0.data()); d_cs_p1.upload(h_cs0.data()); d_cs_p2.upload(h_cs0.data());
        d_ss_p0.upload(h_ss0.data()); d_ss_p1.upload(h_ss0_bf16.data()); d_ss_p2.upload(h_ss0_bf16.data());

        GdnStepScratch sc_pf{d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_g.ptr, d_o.ptr};
        GdnStepScratch sc_pf_fast{d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_g.ptr, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, /*fast_f16_wmma=*/true, nullptr, d_ss_p2.ptr};

        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs_p0.ptr, d_ss_p0.ptr, d_out_fp32.ptr, sc_pf, 1, T_test, kRmsEps);
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs_p1.ptr, nullptr, d_out_bf16.ptr, sc_pf, 1, T_test, kRmsEps, nullptr, d_ss_p1.ptr);
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs_p2.ptr, nullptr, d_out_fast.ptr, sc_pf_fast, 1, T_test, kRmsEps);
        hip_check(hipDeviceSynchronize(), "gdn bf16 pf sync");

        std::vector<float> o_pf0(d_out_fp32.count), o_pf1(d_out_bf16.count), o_pf2(d_out_fast.count);
        std::vector<float> s_pf0(h_ss0.size()), s_pf1_f(h_ss0.size());
        std::vector<uint16_t> s_pf1(h_ss0.size());
        d_out_fp32.download(o_pf0.data()); d_out_bf16.download(o_pf1.data()); d_out_fast.download(o_pf2.data());
        d_ss_p0.download(s_pf0.data()); d_ss_p1.download(s_pf1.data());
        for (size_t i = 0; i < s_pf1.size(); ++i) s_pf1_f[i] = host_bf16_to_f32(s_pf1[i]);
        const auto ep_3w = compare_vecs(o_pf0, o_pf1);
        const auto ep_1w = compare_vecs(o_pf0, o_pf2);
        const auto ep_st = compare_vecs(s_pf0, s_pf1_f);

        // 2. Sequential T=1 1-Launch Fused Decode across all T_test steps (loads+stores BF16 every single step!)
        DevBuf<float> d_cs_d0(h_cs0.size()), d_cs_d1(h_cs0.size());
        DevBuf<float> d_ss_d0(h_ss0.size());
        DevBuf<uint16_t> d_ss_d1(h_ss0.size());
        d_cs_d0.upload(h_cs0.data()); d_cs_d1.upload(h_cs0.data());
        d_ss_d0.upload(h_ss0.data()); d_ss_d1.upload(h_ss0_bf16.data());
        DevBuf<float> d_hsq(32); d_hsq.zero();
        DevBuf<uint32_t> d_hdn(32), d_qkdn(16); d_hdn.zero(); d_qkdn.zero();
        GdnStepScratch sc_d{d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_g.ptr, d_o.ptr,
                            d_hsq.ptr, d_hdn.ptr, nullptr, d_qkdn.ptr};
        for (int t = 0; t < T_test; ++t) {
            gdn_step_forward(d_qkvz.ptr + size_t(t) * kGdnQkvzDim, d_ba.ptr + size_t(t) * 64,
                             d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                             d_cs_d0.ptr, d_ss_d0.ptr, d_out_fp32.ptr + size_t(t) * kGdnInnerSize,
                             sc_d, 1, 1, kRmsEps);
            gdn_step_forward(d_qkvz.ptr + size_t(t) * kGdnQkvzDim, d_ba.ptr + size_t(t) * 64,
                             d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                             d_cs_d1.ptr, nullptr, d_out_bf16.ptr + size_t(t) * kGdnInnerSize,
                             sc_d, 1, 1, kRmsEps, nullptr, d_ss_d1.ptr);
        }
        hip_check(hipDeviceSynchronize(), "gdn bf16 seq sync");
        std::vector<float> o_d0(d_out_fp32.count), o_d1(d_out_bf16.count), s_d0(h_ss0.size()), s_d1_f(h_ss0.size());
        std::vector<uint16_t> s_d1(h_ss0.size());
        d_out_fp32.download(o_d0.data()); d_out_bf16.download(o_d1.data());
        d_ss_d0.download(s_d0.data()); d_ss_d1.download(s_d1.data());
        for (size_t i = 0; i < s_d1.size(); ++i) s_d1_f[i] = host_bf16_to_f32(s_d1[i]);
        const auto ed_out = compare_vecs(o_d0, o_d1);
        const auto ed_st  = compare_vecs(s_d0, s_d1_f);
        // Also check final-token output drift specifically!
        std::vector<float> last0(o_d0.end() - kGdnInnerSize, o_d0.end());
        std::vector<float> last1(o_d1.end() - kGdnInnerSize, o_d1.end());
        const auto ed_last = compare_vecs(last0, last1);

        std::printf("  T=%-4d | Prefill 3WMMA(out_rel=%.2e, st_rel=%.2e) 1WMMA(out_rel=%.2e) | Seq-1L Decode(out_rel=%.2e, last_rel=%.2e, st_rel=%.2e)\n",
                    T_test, ep_3w.rel_l2, ep_st.rel_l2, ep_1w.rel_l2, ed_out.rel_l2, ed_last.rel_l2, ed_st.rel_l2);
        if (ep_3w.rel_l2 > 5e-3f || ep_st.rel_l2 > 5e-3f || ep_1w.rel_l2 > 5e-3f ||
            ed_out.rel_l2 > 1.5e-2f || ed_last.rel_l2 > 1.5e-2f || ed_st.rel_l2 > 1.5e-2f) {
            throw std::runtime_error("GDN BF16 state drift exceeded tolerance");
        }
    }
    std::printf("  PASS\n");
}

// ============================================================================
// Quick B=1 Decode Microbenchmark (informational latency readout on RX 7900 XTX)
// ============================================================================

void bench_b1_decode_micro() {
    std::printf("[Bench] B=1 decode kernel micro-timings (warmup=10, iters=50)...\n");
    std::mt19937 rng(2026);
    std::vector<uint8_t> raw_down, raw_up;
    std::vector<float> deq_tmp;
    make_q8_0_matrix(rng, kHcDownInjectRows, kHcHidden, 0.03f, raw_down, deq_tmp);
    make_q8_0_matrix(rng, kHcHidden, kHcLowRank, 0.05f, raw_up, deq_tmp);

    DevBuf<float> d_res(kHcHidden), d_wn(kHcHidden), d_mixed(kHidden), d_inj(kHcCount);
    DevBuf<uint8_t> d_down(raw_down.size()), d_up(raw_up.size());
    d_res.zero(); d_wn.zero(); d_down.upload(raw_down.data()); d_up.upload(raw_up.data());
    DevBuf<float> d_xn(kHcHidden), d_lo_inj(kHcDownInjectRows), d_lo_silu(kHcLowRank), d_gate(kHcHidden);
    DevBuf<BlockQ8_1> d_xn_q8(kHcHidden / 32);
    HcMixScratch hc_sc{d_xn.ptr, d_xn_q8.ptr, d_lo_inj.ptr, d_lo_silu.ptr, d_gate.ptr};
    TensorRef down_ref{d_down.ptr, GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
    TensorRef up_ref{d_up.ptr, GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};

    DevBuf<float> d_qkvz(kGdnQkvzDim), d_ba(64), d_cw(kGdnConvChannels * 4), d_sa(32), d_sb(32), d_sn(128);
    DevBuf<float> d_cs(3 * kGdnConvChannels), d_ss(32 * 128 * 128), d_gdn_out(kGdnInnerSize);
    DevBuf<float> d_q(16 * 128), d_k(16 * 128), d_v(32 * 128), d_b(32), d_g(32), d_o(32 * 128);
    d_qkvz.zero(); d_ba.zero(); d_cw.zero(); d_sa.zero(); d_sb.zero(); d_sn.zero(); d_cs.zero(); d_ss.zero();
    GdnStepScratch gdn_sc{d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_g.ptr, d_o.ptr};

    DevBuf<float> d_logits(256), d_tw(8);
    DevBuf<int32_t> d_ti(8);
    d_logits.zero();

    hipEvent_t ev0, ev1;
    hip_check(hipEventCreate(&ev0), "ev0");
    hip_check(hipEventCreate(&ev1), "ev1");

    auto time_graphed_5trials = [&](auto&& fn, int iters = 50) -> float {
        hipStream_t st = nullptr;
        hip_check(hipStreamCreate(&st), "bench stream");
        for (int i = 0; i < 5; ++i) fn(st);
        hip_check(hipStreamSynchronize(st), "bench pre-warmup");

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        hip_check(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal), "begin cap");
        for (int i = 0; i < iters; ++i) fn(st);
        hip_check(hipStreamEndCapture(st, &graph), "end cap");
        hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inst");
        hip_check(hipGraphDestroy(graph), "destroy graph");

        // Warmup graph
        for (int w = 0; w < 3; ++w) hip_check(hipGraphLaunch(exec, st), "warmup graph");
        hip_check(hipStreamSynchronize(st), "warmup graph sync");

        float trials[5];
        for (int tr = 0; tr < 5; ++tr) {
            hip_check(hipEventRecord(ev0, st), "rec0");
            hip_check(hipGraphLaunch(exec, st), "launch graph");
            hip_check(hipEventRecord(ev1, st), "rec1");
            hip_check(hipEventSynchronize(ev1), "ev1 sync");
            float ms = 0.0f;
            hip_check(hipEventElapsedTime(&ms, ev0, ev1), "elapsed");
            trials[tr] = (ms * 1000.0f) / static_cast<float>(iters);
        }
        std::sort(trials, trials + 5);
        (void)hipGraphExecDestroy(exec);
        (void)hipStreamDestroy(st);
        return trials[2]; // median of 5 trials
    };

    // Baseline router & shared expert buffers
    DevBuf<float> d_w_router(256 * kHidden), d_x(kHidden), d_moe_out(kHidden), d_w_ginp(kHidden);
    d_w_router.zero(); d_x.zero(); d_moe_out.zero(); d_w_ginp.zero();
    TensorRef router_ref{d_w_router.ptr, GgmlType::F32, 256, kHidden, 1};

    std::vector<uint8_t> raw_sg, raw_su, raw_sd;
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, raw_sg, deq_tmp);
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, raw_su, deq_tmp);
    make_q8_0_matrix(rng, kHidden, kSharedIntermediate, 0.04f, raw_sd, deq_tmp);
    DevBuf<uint8_t> d_wsg(raw_sg.size()), d_wsu(raw_su.size()), d_wsd(raw_sd.size());
    d_wsg.upload(raw_sg.data()); d_wsu.upload(raw_su.data()); d_wsd.upload(raw_sd.data());
    TensorRef wsg_ref{d_wsg.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
    TensorRef wsu_ref{d_wsu.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
    TensorRef wsd_ref{d_wsd.ptr, GgmlType::Q8_0, kHidden, kSharedIntermediate, 1};
    DevBuf<int32_t> d_zids(1); d_zids.zero();
    DevBuf<float> d_sg_sc(1), d_sh_hid(kSharedIntermediate), d_sh_gp(kSharedIntermediate), d_sh_up(kSharedIntermediate), d_sh_do(kHidden);
    SharedExpertScratch sh_sc{d_zids.ptr, d_sg_sc.ptr, d_sh_hid.ptr, d_sh_gp.ptr, d_sh_up.ptr, d_sh_do.ptr};

    // Lock RX 7900 XTX GPU clocks (~100 ms sustained warmup) before first measurement!
    for (int w = 0; w < 4000; ++w) {
        hc_mix_forward(d_res.ptr, d_wn.ptr, down_ref, up_ref, d_mixed.ptr, d_inj.ptr, hc_sc,
                       1, kHcCount, kHidden, kHcLowRank, kRmsEps);
    }
    hip_check(hipDeviceSynchronize(), "clock warmup");

    DevBuf<float> d_blk_out(kHidden); d_blk_out.zero();
    DevBuf<BlockQ8_1> d_mixed_q8_bench(kHidden / 32);
    DevBuf<uint32_t> d_router_cnt(1); d_router_cnt.zero();
    quant_q8_1_vec(d_x.ptr, d_mixed_q8_bench.ptr, 1, kHidden);

    const float us_hc_mix = time_graphed_5trials([&](hipStream_t st) {
        hc_mix_forward(d_res.ptr, d_wn.ptr, down_ref, up_ref, d_mixed.ptr, d_inj.ptr, hc_sc,
                       1, kHcCount, kHidden, kHcLowRank, kRmsEps, st);
    });
    const float us_hc_comb_norm_old = time_graphed_5trials([&](hipStream_t st) {
        hc_combine_inplace(d_res.ptr, d_blk_out.ptr, d_inj.ptr, 1, kHcCount, kHidden, st);
        hc_grouped_rmsnorm(d_res.ptr, d_wn.ptr, d_xn.ptr, d_xn_q8.ptr, 1, kHcCount, kHidden, kRmsEps, st);
    });
    const float us_hc_comb_norm_fused = time_graphed_5trials([&](hipStream_t st) {
        hc_combine_and_norm_q8_1(d_res.ptr, d_blk_out.ptr, d_inj.ptr, d_wn.ptr,
                                 d_xn.ptr, d_xn_q8.ptr, 1, kHcCount, kHidden, kRmsEps, st);
    });
    const float us_hc_full_cycle = time_graphed_5trials([&](hipStream_t st) {
        hc_combine_and_norm_q8_1(d_res.ptr, d_blk_out.ptr, d_inj.ptr, d_wn.ptr,
                                 d_xn.ptr, d_xn_q8.ptr, 1, kHcCount, kHidden, kRmsEps, st);
        hc_mix_from_norm_forward(down_ref, up_ref, d_mixed.ptr, d_inj.ptr, hc_sc,
                                 1, kHcCount, kHidden, kHcLowRank, st, nullptr,
                                 GemvActMode::q8_1_dp4a, d_mixed_q8_bench.ptr);
    });

    // Cold-HBM streaming test (32 distinct HC/Router/SharedExp sets > 96 MiB Infinity Cache!)
    constexpr int kColdLayers = 32;
    DevBuf<uint8_t> d_down_ring(raw_down.size() * kColdLayers);
    DevBuf<uint8_t> d_up_ring(raw_up.size() * kColdLayers);
    d_down_ring.zero(); d_up_ring.zero();
    auto bench_hc_cold = [&](BlockQ8_1* mq8) -> float {
        int idx = 0;
        return time_graphed_5trials([&](hipStream_t st) {
            const int l = (idx++) % kColdLayers;
            TensorRef dr{d_down_ring.ptr + size_t(l) * raw_down.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
            TensorRef ur{d_up_ring.ptr + size_t(l) * raw_up.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};
            hc_combine_and_norm_q8_1(d_res.ptr, d_blk_out.ptr, d_inj.ptr, d_wn.ptr,
                                     d_xn.ptr, d_xn_q8.ptr, 1, kHcCount, kHidden, kRmsEps, st);
            hc_mix_from_norm_forward(dr, ur, d_mixed.ptr, d_inj.ptr, hc_sc,
                                     1, kHcCount, kHidden, kHcLowRank, st, nullptr,
                                     GemvActMode::q8_1_dp4a, mq8);
        }, kColdLayers);
    };
    const float us_hc_cold_q8 = bench_hc_cold(d_mixed_q8_bench.ptr);
    DevBuf<uint32_t> d_hc_bar_bench(4); d_hc_bar_bench.zero();
    int hc1_idx = 0;
    const float us_hc_1l_cold = time_graphed_5trials([&](hipStream_t st) {
        const int l = (hc1_idx++) % kColdLayers;
        TensorRef dr{d_down_ring.ptr + size_t(l) * raw_down.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
        TensorRef ur{d_up_ring.ptr + size_t(l) * raw_up.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};
        hc_combine_norm_mix_decode_q8_0(
            d_res.ptr, d_blk_out.ptr, nullptr, d_inj.ptr, d_wn.ptr, dr, ur,
            d_mixed.ptr, d_inj.ptr, hc_sc, d_hc_bar_bench.ptr, 1, kHcCount, kHidden, kHcLowRank,
            kRmsEps, st, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8_bench.ptr);
    }, kColdLayers);

    int hc1_nt_idx = 0;
    const float us_hc_1l_cold_nt = time_graphed_5trials([&](hipStream_t st) {
        const int l = (hc1_nt_idx++) % kColdLayers;
        TensorRef dr{d_down_ring.ptr + size_t(l) * raw_down.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
        TensorRef ur{d_up_ring.ptr + size_t(l) * raw_up.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};
        hc_combine_norm_mix_decode_q8_0(
            d_res.ptr, d_blk_out.ptr, nullptr, d_inj.ptr, d_wn.ptr, dr, ur,
            d_mixed.ptr, d_inj.ptr, hc_sc, d_hc_bar_bench.ptr, 1, kHcCount, kHidden, kHcLowRank,
            kRmsEps, st, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8_bench.ptr, true);
    }, kColdLayers);

    // Phase 5D: Phase-0-Free, Single-Barrier HC cold-HBM streaming microbench (NT=0 & NT=1)!
    DevBuf<float> d_hc_rmssq_bench(kHcPartialRmsSqSlots * kHcCount);
    DevBuf<int8_t> d_hc_yqs_bench(kHcHidden);
    DevBuf<float> d_hc_yd_bench(kHcHidden / 32);
    {
        std::vector<float> init_sq(kHcPartialRmsSqSlots * kHcCount, 16.0f);
        d_hc_rmssq_bench.upload(init_sq.data(), init_sq.size());
        d_hc_yqs_bench.zero();
        std::vector<float> init_yd(kHcHidden / 32, 0.01f);
        d_hc_yd_bench.upload(init_yd.data(), init_yd.size());
    }
    int hc1b_idx = 0;
    const float us_hc_1bar_cold = time_graphed_5trials([&](hipStream_t st) {
        const int l = (hc1b_idx++) % kColdLayers;
        TensorRef dr{d_down_ring.ptr + size_t(l) * raw_down.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
        TensorRef ur{d_up_ring.ptr + size_t(l) * raw_up.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};
        hc_mix_from_res_rmssq_decode_q8_0(
            d_res.ptr, d_hc_rmssq_bench.ptr, d_hc_yqs_bench.ptr, d_hc_yd_bench.ptr,
            d_wn.ptr, dr, ur,
            d_mixed.ptr, d_inj.ptr, hc_sc, d_hc_bar_bench.ptr, 1, kHcCount, kHidden, kHcLowRank,
            kRmsEps, st, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8_bench.ptr, false);
    }, kColdLayers);
    int hc1b_nt_idx = 0;
    const float us_hc_1bar_cold_nt = time_graphed_5trials([&](hipStream_t st) {
        const int l = (hc1b_nt_idx++) % kColdLayers;
        TensorRef dr{d_down_ring.ptr + size_t(l) * raw_down.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
        TensorRef ur{d_up_ring.ptr + size_t(l) * raw_up.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};
        hc_mix_from_res_rmssq_decode_q8_0(
            d_res.ptr, d_hc_rmssq_bench.ptr, d_hc_yqs_bench.ptr, d_hc_yd_bench.ptr,
            d_wn.ptr, dr, ur,
            d_mixed.ptr, d_inj.ptr, hc_sc, d_hc_bar_bench.ptr, 1, kHcCount, kHidden, kHcLowRank,
            kRmsEps, st, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8_bench.ptr, true);
    }, kColdLayers);

    const float us_router_old = time_graphed_5trials([&](hipStream_t st) {
        quant_gemv_decode(router_ref, d_x.ptr, d_logits.ptr, 1, st, false, GemvActMode::q8_1_dp4a);
        moe_router_softmax_topk(d_logits.ptr, d_ti.ptr, d_tw.ptr, 1, 256, 8, st);
    });
    const float us_router_1l = time_graphed_5trials([&](hipStream_t st) {
        moe_router_f32_fused_decode(d_w_router.ptr, d_x.ptr, d_ti.ptr, d_tw.ptr,
                                    d_logits.ptr, 1, 256, kHidden, 8, st, d_router_cnt.ptr);
    });
    const float us_router_2l = time_graphed_5trials([&](hipStream_t st) {
        moe_router_f32_fused_decode(d_w_router.ptr, d_x.ptr, d_ti.ptr, d_tw.ptr,
                                    d_logits.ptr, 1, 256, kHidden, 8, st, nullptr);
    });
    // Cold-HBM router (64 layers = 128 MiB > 96 MiB Infinity Cache)
    constexpr int kRouterCold = 64;
    DevBuf<float> d_wr_ring(size_t(kRouterCold) * 256 * kHidden);
    d_wr_ring.zero();
    int r_idx = 0;
    const float us_router_cold = time_graphed_5trials([&](hipStream_t st) {
        const int l = (r_idx++) % kRouterCold;
        moe_router_f32_fused_decode(d_wr_ring.ptr + size_t(l) * 256 * kHidden,
                                    d_x.ptr, d_ti.ptr, d_tw.ptr, d_logits.ptr,
                                    1, 256, kHidden, 8, st, d_router_cnt.ptr);
    }, kRouterCold);

    const float us_shexp_otf = time_graphed_5trials([&](hipStream_t st) {
        shared_expert_gate_swiglu_add(wsg_ref, wsu_ref, wsd_ref, d_w_ginp.ptr, d_x.ptr, d_moe_out.ptr,
                                      sh_sc, 1, st, nullptr, GemvActMode::q8_1_dp4a);
    });
    const float us_shexp_preq = time_graphed_5trials([&](hipStream_t st) {
        shared_expert_decode_fused_q8_0(wsg_ref, wsu_ref, wsd_ref, d_w_ginp.ptr, d_x.ptr,
                                        d_mixed_q8_bench.ptr, d_moe_out.ptr, d_sg_sc.ptr, d_sh_hid.ptr, 1, st);
    });
    // Cold-HBM shared expert (40 layers = 128 MiB > 96 MiB Infinity Cache)
    constexpr int kShexpCold = 40;
    DevBuf<uint8_t> d_wsg_ring(raw_sg.size() * kShexpCold), d_wsu_ring(raw_su.size() * kShexpCold), d_wsd_ring(raw_sd.size() * kShexpCold);
    d_wsg_ring.zero(); d_wsu_ring.zero(); d_wsd_ring.zero();
    int s_idx = 0;
    const float us_shexp_cold = time_graphed_5trials([&](hipStream_t st) {
        const int l = (s_idx++) % kShexpCold;
        TensorRef gr{d_wsg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
        TensorRef ur{d_wsu_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
        TensorRef dr{d_wsd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1};
        shared_expert_decode_fused_q8_0(gr, ur, dr, d_w_ginp.ptr, d_x.ptr,
                                        d_mixed_q8_bench.ptr, d_moe_out.ptr, d_sg_sc.ptr, d_sh_hid.ptr, 1, st);
    }, kShexpCold);
    DevBuf<uint32_t> d_rsh_bar(4); d_rsh_bar.zero();
    int rs_idx = 0;
    const float us_rtr_shexp_1l_cold = time_graphed_5trials([&](hipStream_t st) {
        const int lr = (rs_idx) % kRouterCold;
        const int ls = (rs_idx++) % kShexpCold;
        TensorRef gr{d_wsg_ring.ptr + size_t(ls) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
        TensorRef ur{d_wsu_ring.ptr + size_t(ls) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
        TensorRef dr{d_wsd_ring.ptr + size_t(ls) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1};
        moe_router_and_shexp_decode_q8_0(
            d_wr_ring.ptr + size_t(lr) * 256 * kHidden,
            gr, ur, dr, d_w_ginp.ptr, d_x.ptr, d_mixed_q8_bench.ptr,
            d_logits.ptr, d_ti.ptr, d_tw.ptr, d_sg_sc.ptr, d_sh_hid.ptr,
            d_moe_out.ptr, d_rsh_bar.ptr, d_router_cnt.ptr, st);
    }, kShexpCold);
    int rs_nt_idx = 0;
    const float us_rtr_shexp_1l_cold_nt = time_graphed_5trials([&](hipStream_t st) {
        const int lr = (rs_nt_idx) % kRouterCold;
        const int ls = (rs_nt_idx++) % kShexpCold;
        TensorRef gr{d_wsg_ring.ptr + size_t(ls) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
        TensorRef ur{d_wsu_ring.ptr + size_t(ls) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
        TensorRef dr{d_wsd_ring.ptr + size_t(ls) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1};
        moe_router_and_shexp_decode_q8_0(
            d_wr_ring.ptr + size_t(lr) * 256 * kHidden,
            gr, ur, dr, d_w_ginp.ptr, d_x.ptr, d_mixed_q8_bench.ptr,
            d_logits.ptr, d_ti.ptr, d_tw.ptr, d_sg_sc.ptr, d_sh_hid.ptr,
            d_moe_out.ptr, d_rsh_bar.ptr, d_router_cnt.ptr, st, true);
    }, kShexpCold);
    DevBuf<float> d_gdn_hsq(32); d_gdn_hsq.zero();
    DevBuf<uint32_t> d_gdn_hdn(32); d_gdn_hdn.zero();
    DevBuf<uint32_t> d_gdn_qkdn(16); d_gdn_qkdn.zero();
    DevBuf<BlockQ8_1> d_gdn_oq8(kGdnInnerSize / 32);
    GdnStepScratch gdn_sc_fused{d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_g.ptr, d_o.ptr,
                                d_gdn_hsq.ptr, d_gdn_hdn.ptr, d_gdn_oq8.ptr, d_gdn_qkdn.ptr};

    const float us_gdn_rec = time_graphed_5trials([&](hipStream_t st) {
        gdn_recurrence(d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_g.ptr, d_ss.ptr, d_o.ptr, 1, 1, st);
    });
    const float us_gdn_full = time_graphed_5trials([&](hipStream_t st) {
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs.ptr, d_ss.ptr, d_gdn_out.ptr, gdn_sc, 1, 1, kRmsEps, st);
    });
    const float us_gdn_fused = time_graphed_5trials([&](hipStream_t st) {
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs.ptr, d_ss.ptr, d_gdn_out.ptr, gdn_sc_fused, 1, 1, kRmsEps, st);
    });
    // Cold-HBM GDN decode (30 distinct layers = 60 MiB FP32 / 30 MiB BF16; 60/120 layers = 120 MiB > 96 MiB MALL!)
    constexpr int kGdn30 = 30;
    constexpr int kGdnCold = 60;
    constexpr int kGdnColdBf16 = 120;
    DevBuf<float> d_ss_ring(size_t(kGdnCold) * 32 * 128 * 128);
    DevBuf<uint16_t> d_ss_bf16_ring(size_t(kGdnColdBf16) * 32 * 128 * 128);
    d_ss_ring.zero();
    d_ss_bf16_ring.zero();
    int g_idx = 0;
    const float us_gdn_fused_cold = time_graphed_5trials([&](hipStream_t st) {
        const int l = (g_idx++) % kGdnCold;
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs.ptr, d_ss_ring.ptr + size_t(l) * 32 * 128 * 128,
                         d_gdn_out.ptr, gdn_sc_fused, 1, 1, kRmsEps, st);
    }, kGdnCold);
    int g30_idx = 0;
    const float us_gdn_30l_fp32_mall = time_graphed_5trials([&](hipStream_t st) {
        const int l = (g30_idx++) % kGdn30;
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs.ptr, d_ss_ring.ptr + size_t(l) * 32 * 128 * 128,
                         d_gdn_out.ptr, gdn_sc_fused, 1, 1, kRmsEps, st);
    }, kGdn30);
    int gb_warm = 0;
    const float us_gdn_30l_bf16_mall = time_graphed_5trials([&](hipStream_t st) {
        const int l = (gb_warm++) % kGdn30;
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs.ptr, nullptr,
                         d_gdn_out.ptr, gdn_sc_fused, 1, 1, kRmsEps, st,
                         d_ss_bf16_ring.ptr + size_t(l) * 32 * 128 * 128);
    }, kGdn30);
    int gb_cold = 0;
    const float us_gdn_bf16_cold = time_graphed_5trials([&](hipStream_t st) {
        const int l = (gb_cold++) % kGdnColdBf16;
        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                         d_cs.ptr, nullptr,
                         d_gdn_out.ptr, gdn_sc_fused, 1, 1, kRmsEps, st,
                         d_ss_bf16_ring.ptr + size_t(l) * 32 * 128 * 128);
    }, kGdnColdBf16);

    // Real-kernel 30L GDN (60 MiB FP32 or 30 MiB BF16) + 81x HC (349 MiB) + 40x Router+SharedExp (208 MiB) MALL-Retention A/B!
    auto bench_hc_rtr_gdn_mall = [&](bool use_bf16_state, bool nt) -> float {
        return time_graphed_5trials([&](hipStream_t st) {
            for (int l = 0; l < 40; ++l) {
                const int hc_slot = l % kColdLayers;
                TensorRef dr{d_down_ring.ptr + size_t(hc_slot) * raw_down.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
                TensorRef ur{d_up_ring.ptr + size_t(hc_slot) * raw_up.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};
                hc_combine_norm_mix_decode_q8_0(
                    d_res.ptr, d_blk_out.ptr, nullptr, d_inj.ptr, d_wn.ptr, dr, ur,
                    d_mixed.ptr, d_inj.ptr, hc_sc, d_hc_bar_bench.ptr, 1, kHcCount, kHidden, kHcLowRank,
                    kRmsEps, st, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8_bench.ptr, nt);
                if ((l % 4) != 3) {
                    const int gl = (l - l / 4) % kGdn30;
                    if (use_bf16_state) {
                        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                         d_cs.ptr, nullptr, d_gdn_out.ptr, gdn_sc_fused, 1, 1, kRmsEps, st,
                                         d_ss_bf16_ring.ptr + size_t(gl) * 32 * 128 * 128);
                    } else {
                        gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                         d_cs.ptr, d_ss_ring.ptr + size_t(gl) * 32 * 128 * 128,
                                         d_gdn_out.ptr, gdn_sc_fused, 1, 1, kRmsEps, st);
                    }
                }
                const int hc2_slot = (l + 16) % kColdLayers;
                TensorRef dr2{d_down_ring.ptr + size_t(hc2_slot) * raw_down.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
                TensorRef ur2{d_up_ring.ptr + size_t(hc2_slot) * raw_up.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};
                hc_combine_norm_mix_decode_q8_0(
                    d_res.ptr, d_blk_out.ptr, nullptr, d_inj.ptr, d_wn.ptr, dr2, ur2,
                    d_mixed.ptr, d_inj.ptr, hc_sc, d_hc_bar_bench.ptr, 1, kHcCount, kHidden, kHcLowRank,
                    kRmsEps, st, nullptr, GemvActMode::q8_1_dp4a, d_mixed_q8_bench.ptr, nt);
                const int ls = l % kShexpCold;
                TensorRef gr{d_wsg_ring.ptr + size_t(ls) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
                TensorRef sur{d_wsu_ring.ptr + size_t(ls) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1};
                TensorRef sdr{d_wsd_ring.ptr + size_t(ls) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1};
                moe_router_and_shexp_decode_q8_0(
                    d_wr_ring.ptr + size_t(l) * 256 * kHidden,
                    gr, sur, sdr, d_w_ginp.ptr, d_x.ptr, d_mixed_q8_bench.ptr,
                    d_logits.ptr, d_ti.ptr, d_tw.ptr, d_sg_sc.ptr, d_sh_hid.ptr,
                    d_moe_out.ptr, d_rsh_bar.ptr, d_router_cnt.ptr, st, nt);
            }
        }, 3);
    };
    const float us_40l_fp32_nt0 = bench_hc_rtr_gdn_mall(false, false);
    const float us_40l_fp32_nt1 = bench_hc_rtr_gdn_mall(false, true);
    const float us_40l_bf16_nt0 = bench_hc_rtr_gdn_mall(true,  false);
    const float us_40l_bf16_nt1 = bench_hc_rtr_gdn_mall(true,  true);

    // GDN Prefill T=512 and T=2048: 3-WMMA baseline vs Phase 5B 1-WMMA fused epilogue!
    struct GdnPfResult {
        float rec_3wmma_us = 0.0f;
        float full_3wmma_us = 0.0f;
        float rec_1wmma_fused_us = 0.0f;
        float full_1wmma_fused_us = 0.0f;
    };
    auto bench_gdn_prefill = [&](int T_pf) -> GdnPfResult {
        DevBuf<float> p_qkvz(size_t(T_pf) * kGdnQkvzDim), p_ba(size_t(T_pf) * 64), p_out(size_t(T_pf) * kGdnInnerSize);
        DevBuf<__half> p_out_f16(size_t(T_pf) * kGdnInnerSize);
        DevBuf<float> p_q(size_t(T_pf) * 16 * 128), p_k(size_t(T_pf) * 16 * 128), p_v(size_t(T_pf) * 32 * 128);
        DevBuf<float> p_b(size_t(T_pf) * 32), p_g(size_t(T_pf) * 32), p_o(size_t(T_pf) * 32 * 128);
        p_qkvz.zero(); p_ba.zero(); p_q.zero(); p_k.zero(); p_v.zero(); p_b.zero(); p_g.zero();
        GdnStepScratch p_sc{p_q.ptr, p_k.ptr, p_v.ptr, p_b.ptr, p_g.ptr, p_o.ptr};
        GdnStepScratch p_sc_fast{p_q.ptr, p_k.ptr, p_v.ptr, p_b.ptr, p_g.ptr, nullptr,
                                 nullptr, nullptr, nullptr, nullptr, /*fast_f16_wmma=*/true, p_out_f16.ptr};
        GdnPfResult r{};
        r.rec_3wmma_us = time_graphed_5trials([&](hipStream_t st) {
            gdn_recurrence(p_q.ptr, p_k.ptr, p_v.ptr, p_b.ptr, p_g.ptr, d_ss.ptr, p_o.ptr, 1, T_pf, st);
            gdn_gated_rmsnorm(p_o.ptr, d_sn.ptr, p_qkvz.ptr + kGdnConvChannels, kGdnQkvzDim,
                              p_out.ptr, 1, T_pf, kRmsEps, st);
        }, 5);
        r.full_3wmma_us = time_graphed_5trials([&](hipStream_t st) {
            gdn_step_forward(p_qkvz.ptr, p_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                             d_cs.ptr, d_ss.ptr, p_out.ptr, p_sc, 1, T_pf, kRmsEps, st);
        }, 5);
        r.rec_1wmma_fused_us = time_graphed_5trials([&](hipStream_t st) {
            gdn_recurrence_chunked_wmma_fast_f16(
                p_q.ptr, p_k.ptr, p_v.ptr, p_b.ptr, p_g.ptr, d_sn.ptr,
                p_qkvz.ptr + kGdnConvChannels, kGdnQkvzDim,
                d_ss.ptr, p_out.ptr, p_out_f16.ptr, 1, T_pf, kRmsEps, st);
        }, 5);
        r.full_1wmma_fused_us = time_graphed_5trials([&](hipStream_t st) {
            gdn_step_forward(p_qkvz.ptr, p_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                             d_cs.ptr, d_ss.ptr, p_out.ptr, p_sc_fast, 1, T_pf, kRmsEps, st);
        }, 5);
        return r;
    };
    const auto gdn_pf_512  = bench_gdn_prefill(512);
    const auto gdn_pf_2048 = bench_gdn_prefill(2048);

    // Phase 5B HC Prefill T=2048 (81 mixers) before/after benchmark!
    float us_hc_pf_old_ops = 0.0f, us_hc_pf_f16_ops_g32 = 0.0f, us_hc_pf_f16_ops_g16 = 0.0f;
    float us_hc_pf_old_full = 0.0f;
    {
        constexpr int T_hc = 2048;
        DevBuf<float> p_res(size_t(T_hc) * kHcHidden), p_bo(size_t(T_hc) * kHidden);
        DevBuf<float> p_xn(size_t(T_hc) * kHcHidden), p_gate(size_t(T_hc) * kHcHidden);
        DevBuf<float> p_lo_inj(size_t(T_hc) * kHcDownInjectRows), p_lo_silu(size_t(T_hc) * kHcLowRank);
        DevBuf<float> p_inj(size_t(T_hc) * kHcCount), p_mix(size_t(T_hc) * kHidden);
        DevBuf<__half> p_xn_f16(size_t(T_hc) * kHcHidden), p_lo_f16(size_t(T_hc) * kHcLowRank);
        DevBuf<__half> p_gate_f16(size_t(T_hc) * kHcHidden), p_mix_f16(size_t(T_hc) * kHidden);
        p_res.zero(); p_bo.zero(); p_xn.zero(); p_gate.zero();
        p_lo_inj.zero(); p_lo_silu.zero(); p_inj.zero(); p_mix.zero();
        p_xn_f16.zero(); p_lo_f16.zero(); p_gate_f16.zero(); p_mix_f16.zero();

        us_hc_pf_old_ops = time_graphed_5trials([&](hipStream_t st) {
            hc_combine_and_norm_q8_1(p_res.ptr, p_bo.ptr, p_inj.ptr, d_wn.ptr,
                                     p_xn.ptr, nullptr, T_hc, kHcCount, kHidden, kRmsEps, st);
            hc_scale_split_silu(p_lo_inj.ptr, p_lo_silu.ptr, p_inj.ptr, T_hc, kHcLowRank, kHcCount, st);
            hc_sigmoid_mix(p_xn.ptr, p_gate.ptr, p_mix.ptr, T_hc, kHcCount, kHidden, st);
        }, 10);

        us_hc_pf_f16_ops_g32 = time_graphed_5trials([&](hipStream_t st) {
            hc_combine_and_norm_f16_prefill(p_res.ptr, p_bo.ptr, p_inj.ptr, d_wn.ptr,
                                            p_xn_f16.ptr, T_hc, kHcCount, kHidden, kRmsEps, st);
            hc_silu_scale_to_f16_prefill(p_lo_inj.ptr, p_lo_f16.ptr, p_inj.ptr, T_hc, kHcLowRank, kHcCount, st);
            hc_sigmoid_mix_f16_prefill(p_xn_f16.ptr, p_gate.ptr, p_mix.ptr, p_mix_f16.ptr,
                                       T_hc, kHcCount, kHidden, st);
        }, 10);

        us_hc_pf_f16_ops_g16 = time_graphed_5trials([&](hipStream_t st) {
            hc_combine_and_norm_f16_prefill(p_res.ptr, p_bo.ptr, p_inj.ptr, d_wn.ptr,
                                            p_xn_f16.ptr, T_hc, kHcCount, kHidden, kRmsEps, st);
            hc_silu_scale_to_f16_prefill(p_lo_inj.ptr, p_lo_f16.ptr, p_inj.ptr, T_hc, kHcLowRank, kHcCount, st);
            hc_sigmoid_mix_f16_prefill(p_xn_f16.ptr, p_gate_f16.ptr, p_mix.ptr, p_mix_f16.ptr,
                                       T_hc, kHcCount, kHidden, st);
        }, 10);

        // Full baseline FP32 HC prefill cycle including QuantBlas FAST=1 (non-graphed 5 trials)
        QuantBlas pf_blas;
        pf_blas.set_fast_mode(true);
        HcMixScratch pf_hc_sc{p_xn.ptr, nullptr, p_lo_inj.ptr, p_lo_silu.ptr, p_gate.ptr};
        hipStream_t pst = nullptr;
        hip_check(hipStreamCreate(&pst), "hc pf stream");
        for (int w = 0; w < 3; ++w) {
            hc_combine_and_norm_q8_1(p_res.ptr, p_bo.ptr, p_inj.ptr, d_wn.ptr,
                                     p_xn.ptr, nullptr, T_hc, kHcCount, kHidden, kRmsEps, pst);
            hc_mix_from_norm_forward(down_ref, up_ref, p_mix.ptr, p_inj.ptr, pf_hc_sc,
                                     T_hc, kHcCount, kHidden, kHcLowRank, pst, &pf_blas, GemvActMode::q8_1_dp4a);
        }
        hip_check(hipStreamSynchronize(pst), "hc pf warmup");
        float tr[5];
        for (int i = 0; i < 5; ++i) {
            hip_check(hipEventRecord(ev0, pst), "hc rec0");
            for (int r = 0; r < 5; ++r) {
                hc_combine_and_norm_q8_1(p_res.ptr, p_bo.ptr, p_inj.ptr, d_wn.ptr,
                                         p_xn.ptr, nullptr, T_hc, kHcCount, kHidden, kRmsEps, pst);
                hc_mix_from_norm_forward(down_ref, up_ref, p_mix.ptr, p_inj.ptr, pf_hc_sc,
                                         T_hc, kHcCount, kHidden, kHcLowRank, pst, &pf_blas, GemvActMode::q8_1_dp4a);
            }
            hip_check(hipEventRecord(ev1, pst), "hc rec1");
            hip_check(hipEventSynchronize(ev1), "hc sync");
            float ms = 0.0f;
            hip_check(hipEventElapsedTime(&ms, ev0, ev1), "hc elapsed");
            tr[i] = (ms * 1000.0f) / 5.0f;
        }
        std::sort(tr, tr + 5);
        us_hc_pf_old_full = tr[2];
        (void)hipStreamDestroy(pst);
    }

    std::printf("  [Graphed 5-trial median, locked peak clocks]\n");
    std::printf("    hc_mix=%.2f us | hc_comb+norm: old=%.2f -> fused=%.2f us | hc_cycle(3L): warm=%.2f, cold=%.2f us -> 1L_cold=%.2f us (81x=%.0f us)\n",
                us_hc_mix, us_hc_comb_norm_old, us_hc_comb_norm_fused, us_hc_full_cycle, us_hc_cold_q8, us_hc_1l_cold, us_hc_1l_cold * 81.0f);
    std::printf("    hc_prefill T=2048 (81 mixers): full_fp32_blas=%.1f us (81x=%.2f ms) | ops_only: fp32=%.1f us (81x=%.2f ms) -> f16_g32=%.1f us (81x=%.2f ms) | f16_g16=%.1f us (81x=%.2f ms)\n",
                us_hc_pf_old_full, us_hc_pf_old_full * 81.0f / 1000.0f,
                us_hc_pf_old_ops, us_hc_pf_old_ops * 81.0f / 1000.0f,
                us_hc_pf_f16_ops_g32, us_hc_pf_f16_ops_g32 * 81.0f / 1000.0f,
                us_hc_pf_f16_ops_g16, us_hc_pf_f16_ops_g16 * 81.0f / 1000.0f);
    std::printf("    router: old=%.2f -> fused_2l=%.2f, fused_1l=%.2f us (cold=%.2f us, 40x=%.0f us)\n",
                us_router_old, us_router_2l, us_router_1l, us_router_cold, us_router_cold * 40.0f);
    std::printf("    shexp: otf=%.2f, preq=%.2f us (cold=%.2f us, 40x=%.0f us) | rtr+shexp_1L_cold=%.2f us (40x=%.0f us)\n",
                us_shexp_otf, us_shexp_preq, us_shexp_cold, us_shexp_cold * 40.0f,
                us_rtr_shexp_1l_cold, us_rtr_shexp_1l_cold * 40.0f);
    std::printf("    gdn_rec=%.2f us | gdn_step_3k=%.2f us -> gdn_decode_1L+q8: warm=%.2f us, cold=%.2f us (30L=%.0f us)\n",
                us_gdn_rec, us_gdn_full, us_gdn_fused, us_gdn_fused_cold, us_gdn_fused_cold * 30.0f);
    std::printf("    [Phase 5C] hc_1L_cold: NT0=%.2f -> NT1=%.2f us (81x: %.0f -> %.0f us) | rtr+shexp_1L_cold: NT0=%.2f -> NT1=%.2f us (40x: %.0f -> %.0f us)\n",
                us_hc_1l_cold, us_hc_1l_cold_nt, us_hc_1l_cold * 81.0f, us_hc_1l_cold_nt * 81.0f,
                us_rtr_shexp_1l_cold, us_rtr_shexp_1l_cold_nt, us_rtr_shexp_1l_cold * 40.0f, us_rtr_shexp_1l_cold_nt * 40.0f);
    std::printf("    [Phase 5D] hc_1bar_cold (Phase-0-Free): NT0=%.2f us, NT1=%.2f us (79x: %.0f -> %.0f us, delta=%+.0f us)\n",
                us_hc_1bar_cold, us_hc_1bar_cold_nt, us_hc_1l_cold_nt * 79.0f, us_hc_1bar_cold_nt * 79.0f,
                (us_hc_1bar_cold_nt - us_hc_1l_cold_nt) * 79.0f);
    std::printf("    [Phase 5C] gdn_30L_decode: FP32_MALL=%.2f us (30L=%.0f us), FP32_cold=%.2f us (30L=%.0f us) | BF16_MALL=%.2f us (30L=%.0f us), BF16_cold=%.2f us (30L=%.0f us)\n",
                us_gdn_30l_fp32_mall, us_gdn_30l_fp32_mall * 30.0f,
                us_gdn_fused_cold, us_gdn_fused_cold * 30.0f,
                us_gdn_30l_bf16_mall, us_gdn_30l_bf16_mall * 30.0f,
                us_gdn_bf16_cold, us_gdn_bf16_cold * 30.0f);
    std::printf("    [Phase 5C] 40L Interleaved (80x HC + 40x Rtr+ShExp + 30x GDN) MALL Retention: FP32(NT0=%.0f -> NT1=%.0f us, %+.0f us) | BF16(NT0=%.0f -> NT1=%.0f us, %+.0f us)\n",
                us_40l_fp32_nt0, us_40l_fp32_nt1, us_40l_fp32_nt1 - us_40l_fp32_nt0,
                us_40l_bf16_nt0, us_40l_bf16_nt1, us_40l_bf16_nt1 - us_40l_bf16_nt0);
    std::printf("    gdn_prefill T=512 (30L):  3WMMA rec+norm=%.1f us (%.2f ms), full=%.1f us (%.2f ms) -> 1WMMA fused=%.1f us (%.2f ms), full=%.1f us (%.2f ms)\n",
                gdn_pf_512.rec_3wmma_us, gdn_pf_512.rec_3wmma_us * 30.0f / 1000.0f,
                gdn_pf_512.full_3wmma_us, gdn_pf_512.full_3wmma_us * 30.0f / 1000.0f,
                gdn_pf_512.rec_1wmma_fused_us, gdn_pf_512.rec_1wmma_fused_us * 30.0f / 1000.0f,
                gdn_pf_512.full_1wmma_fused_us, gdn_pf_512.full_1wmma_fused_us * 30.0f / 1000.0f);
    std::printf("    gdn_prefill T=2048 (30L): 3WMMA rec+norm=%.1f us (%.2f ms), full=%.1f us (%.2f ms) -> 1WMMA fused=%.1f us (%.2f ms), full=%.1f us (%.2f ms)\n",
                gdn_pf_2048.rec_3wmma_us, gdn_pf_2048.rec_3wmma_us * 30.0f / 1000.0f,
                gdn_pf_2048.full_3wmma_us, gdn_pf_2048.full_3wmma_us * 30.0f / 1000.0f,
                gdn_pf_2048.rec_1wmma_fused_us, gdn_pf_2048.rec_1wmma_fused_us * 30.0f / 1000.0f,
                gdn_pf_2048.full_1wmma_fused_us, gdn_pf_2048.full_1wmma_fused_us * 30.0f / 1000.0f);

    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
}

void test_hc_epilogue_and_1barrier() {
    std::printf("[Test B5D] Phase 5D Lock-Free HcCombineEpilogue + Single-Barrier HC (inject & output_hc, 3x replay)...\n");
    std::mt19937 rng(54321);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> h_res0(kHcHidden), h_bo(kHidden), h_bo2(kHidden), h_inj0(kHcCount), h_wn(kHcHidden);
    for (auto& v : h_res0) v = dist(rng);
    for (auto& v : h_bo)   v = dist(rng) * 0.4f;
    for (auto& v : h_bo2)  v = dist(rng) * 0.25f;
    for (int c = 0; c < kHcCount; ++c) h_inj0[c] = -0.5f + 0.35f * c;
    for (auto& v : h_wn)   v = 0.8f + 0.3f * dist(rng);

    std::vector<uint8_t> raw_down, raw_up, raw_out_down, raw_ssm;
    std::vector<float> deq_down, deq_up, deq_out_down, deq_ssm;
    make_q8_0_matrix(rng, kHcDownInjectRows, kHcHidden, 0.04f, raw_down, deq_down);
    make_q8_0_matrix(rng, kHcHidden, kHcLowRank, 0.04f, raw_up, deq_up);
    make_q8_0_matrix(rng, kHcLowRank, kHcHidden, 0.04f, raw_out_down, deq_out_down);
    make_q8_0_matrix(rng, kHidden, 4096, 0.04f, raw_ssm, deq_ssm);

    std::vector<float> h_x4096(4096);
    for (auto& v : h_x4096) v = dist(rng);

    DevBuf<uint8_t> d_down(raw_down.size()), d_up(raw_up.size()), d_out_down(raw_out_down.size()), d_ssm(raw_ssm.size());
    d_down.upload(raw_down.data()); d_up.upload(raw_up.data());
    d_out_down.upload(raw_out_down.data()); d_ssm.upload(raw_ssm.data());
    TensorRef down_ref{d_down.ptr, GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1};
    TensorRef up_ref{d_up.ptr, GgmlType::Q8_0, kHcHidden, kHcLowRank, 1};
    TensorRef out_down_ref{d_out_down.ptr, GgmlType::Q8_0, kHcLowRank, kHcHidden, 1};
    TensorRef ssm_ref{d_ssm.ptr, GgmlType::Q8_0, kHidden, 4096, 1};

    DevBuf<float> d_x4096(4096), d_bo(kHidden), d_bo2(kHidden), d_wn(kHcHidden);
    DevBuf<BlockQ8_1> d_x4096_q8(4096 / 32);
    d_x4096.upload(h_x4096.data()); d_bo2.upload(h_bo2.data()); d_wn.upload(h_wn.data());
    quant_q8_1_vec(d_x4096.ptr, d_x4096_q8.ptr, 1, 4096);

    DevBuf<float> d_res_ref(kHcHidden), d_res_epi(kHcHidden);
    DevBuf<float> d_inj_ref(kHcCount), d_inj_epi(kHcCount), d_inj_out_ref(kHcCount), d_inj_out_epi(kHcCount);
    DevBuf<float> d_mix_ref(kHidden), d_mix_epi(kHidden);
    DevBuf<BlockQ8_1> d_mq8_ref(kHidden / 32), d_mq8_epi(kHidden / 32);
    DevBuf<float> d_xn(kHcHidden), d_lo_inj(kHcDownInjectRows), d_lo_silu(kHcLowRank), d_gate(kHcHidden);
    DevBuf<BlockQ8_1> d_xn_q8(kHcHidden / 32);
    DevBuf<uint32_t> d_bar(4); d_bar.zero();
    DevBuf<float> d_rmssq(kHcPartialRmsSqSlots * kHcCount);
    DevBuf<int8_t> d_yqs(kHcHidden);
    DevBuf<float> d_yd(kHcHidden / 32);
    {
        // Fill with non-zero poison to verify lock-free epilogue overwrites all 64 slots cleanly!
        std::vector<float> poison(kHcPartialRmsSqSlots * kHcCount, 99.0f);
        d_rmssq.upload(poison.data(), poison.size());
    }
    HcMixScratch sc{d_xn.ptr, d_xn_q8.ptr, d_lo_inj.ptr, d_lo_silu.ptr, d_gate.ptr};

    // Test 1: Chain Q8_0 ssm_out [4096->2048] + Lock-Free HcCombineEpilogue -> hc_mix_from_res_rmssq (3x replay!)
    for (int rep = 0; rep < 3; ++rep) {
        const bool nt = (rep != 0);
        d_res_ref.upload(h_res0.data()); d_res_epi.upload(h_res0.data());
        d_inj_ref.upload(h_inj0.data()); d_inj_epi.upload(h_inj0.data());

        // Reference: standard GEMV -> 2-barrier hc_combine_norm_mix_decode_q8_0
        quant_gemv_decode_q8_1(ssm_ref, d_x4096_q8.ptr, d_bo.ptr, 1, nullptr, false, 0, nt);
        hc_combine_norm_mix_decode_q8_0(
            d_res_ref.ptr, d_bo.ptr, nullptr, d_inj_ref.ptr, d_wn.ptr, down_ref, up_ref,
            d_mix_ref.ptr, d_inj_out_ref.ptr, sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank,
            kRmsEps, nullptr, nullptr, GemvActMode::q8_1_dp4a, d_mq8_ref.ptr, nt);

        // Phase 5D: lock-free fused epilogue GEMV -> 1-barrier hc_mix_from_res_rmssq_decode_q8_0
        HcCombineEpilogue epi{d_res_epi.ptr, d_inj_epi.ptr, nullptr, d_wn.ptr, d_rmssq.ptr, d_yqs.ptr, d_yd.ptr};
        quant_gemv_decode_q8_1(ssm_ref, d_x4096_q8.ptr, nullptr, 1, nullptr, false, 0, nt, &epi);
        hc_mix_from_res_rmssq_decode_q8_0(
            d_res_epi.ptr, d_rmssq.ptr, d_yqs.ptr, d_yd.ptr, d_wn.ptr, down_ref, up_ref,
            d_mix_epi.ptr, d_inj_out_epi.ptr, sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank,
            kRmsEps, nullptr, nullptr, GemvActMode::q8_1_dp4a, d_mq8_epi.ptr, nt);
        hip_check(hipDeviceSynchronize(), "p5d hc chain sync");

        std::vector<float> mr(kHidden), me(kHidden), ir(kHcCount), ie(kHcCount);
        d_mix_ref.download(mr.data()); d_mix_epi.download(me.data());
        d_inj_out_ref.download(ir.data()); d_inj_out_epi.download(ie.data());

        const auto em = compare_vecs(mr, me);
        const auto ei = compare_vecs(ir, ie);
        if (em.rel_l2 > 2e-3f || ei.rel_l2 > 2e-3f) {
            throw std::runtime_error("Phase 5D HC 1-barrier chain parity exceeded tolerance");
        }
        if (rep == 2) {
            std::printf("  PASS (3x lock-free replay: mix_rel=%.2e max=%.2e, inj_rel=%.2e",
                        em.rel_l2, em.max_abs, ei.rel_l2);
        }
    }

    // Test 2: output_hc (inject_out == nullptr) with dual-residual block_out2!
    d_res_ref.upload(h_res0.data()); d_res_epi.upload(h_res0.data());
    d_inj_ref.upload(h_inj0.data()); d_inj_epi.upload(h_inj0.data());
    quant_gemv_decode_q8_1(ssm_ref, d_x4096_q8.ptr, d_bo.ptr, 1, nullptr, false, 0, true);
    hc_combine_norm_mix_decode_q8_0(
        d_res_ref.ptr, d_bo.ptr, d_bo2.ptr, d_inj_ref.ptr, d_wn.ptr, out_down_ref, up_ref,
        d_mix_ref.ptr, nullptr, sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank,
        kRmsEps, nullptr, nullptr, GemvActMode::q8_1_dp4a, d_mq8_ref.ptr, true);
    {
        HcCombineEpilogue epi{d_res_epi.ptr, d_inj_epi.ptr, d_bo2.ptr, d_wn.ptr, d_rmssq.ptr, d_yqs.ptr, d_yd.ptr};
        quant_gemv_decode_q8_1(ssm_ref, d_x4096_q8.ptr, nullptr, 1, nullptr, false, 0, true, &epi);
        hc_mix_from_res_rmssq_decode_q8_0(
            d_res_epi.ptr, d_rmssq.ptr, d_yqs.ptr, d_yd.ptr, d_wn.ptr, out_down_ref, up_ref,
            d_mix_epi.ptr, nullptr, sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank,
            kRmsEps, nullptr, nullptr, GemvActMode::q8_1_dp4a, d_mq8_epi.ptr, true);
    }
    hip_check(hipDeviceSynchronize(), "p5d output_hc sync");
    std::vector<float> omr(kHidden), ome(kHidden);
    d_mix_ref.download(omr.data()); d_mix_epi.download(ome.data());
    const auto oem = compare_vecs(omr, ome);
    if (oem.rel_l2 > 2e-3f) throw std::runtime_error("Phase 5D output_hc 1-barrier parity exceeded tolerance");
    std::printf(" | output_hc+bo2 mix_rel=%.2e)\n", oem.rel_l2);
}

void test_tree_ple_and_gdn() {
    std::printf("[Test B6] Tree PLE & GDN Verify + Winning-Path Commit (0.0e+00 bit-exact + HIP Graph)...\n");

    struct TreeCase {
        const char* name;
        std::vector<int32_t> parent;
        std::vector<int32_t> winning_path;
        bool allow_zero_scratch;
    };
    const std::vector<TreeCase> cases = {
        {"chain_N8",       {-1, 0, 1, 2, 3, 4, 5, 6},             {0, 1, 2, 3, 4},    true},
        {"two_way_1+4+3",  {-1, 0, 1, 2, 3, 0, 5, 6},             {0, 5, 6},          false},
        {"three_way_1+3+2+2", {-1, 0, 1, 2, 0, 4, 0, 6},          {0, 6, 7},          false},
        {"nested_fork_N8", {-1, 0, 1, 2, 3, 2, 1, 0},             {0, 1, 2, 5},       false},
        {"bfs_topo_N8",    {-1, 0, 0, 1, 1, 2, 2, 3},             {0, 2, 6},          false},
        {"slot_reuse_N5",  {-1, 0, 0, 2, 2},                      {0, 2, 4},          false},
        {"nested_N12",     {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 3}, {0, 1, 2, 3, 11},   false},
        {"chain_N12_deep", {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, true},
        {"root_clone_pad", {-1, 0, 1, 0, 3, -1, 5, 6},            {0, 3, 4},          false},
    };

    auto path_to_node = [](const std::vector<int32_t>& parent, int node) {
        std::vector<int32_t> path;
        for (int cur = node; cur >= 0; cur = parent[static_cast<size_t>(cur)]) {
            path.push_back(cur);
        }
        std::reverse(path.begin(), path.end());
        return path;
    };

    auto check_bit_exact_f32 = [](const std::vector<float>& ref,
                                  const std::vector<float>& got,
                                  const std::string& label) {
        if (ref.size() != got.size()) {
            throw std::runtime_error(label + ": size mismatch");
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t br = 0, bg = 0;
            std::memcpy(&br, &ref[i], sizeof(uint32_t));
            std::memcpy(&bg, &got[i], sizeof(uint32_t));
            if (br != bg) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "%s: bit mismatch at [%zu] ref=%.9g (0x%08x) got=%.9g (0x%08x) diff=%.3e",
                              label.c_str(), i, ref[i], br, got[i], bg, std::fabs(ref[i] - got[i]));
                throw std::runtime_error(buf);
            }
        }
    };

    auto check_bytes_exact = [](const void* a, const void* b, size_t nbytes, const std::string& label) {
        if (nbytes > 0 && std::memcmp(a, b, nbytes) != 0) {
            throw std::runtime_error(label + ": byte mismatch");
        }
    };

    // --- 1. Sizing helper + slot allocator sanity ---
    if (gdn_verify_tree_branch_scratch_floats(1, 3) != 3ull * 32ull * 128ull * 128ull ||
        gdn_verify_tree_branch_scratch_floats(1, 4) != 4ull * 32ull * 128ull * 128ull ||
        gdn_verify_tree_branch_scratch_floats(0, 4) != 0ull ||
        gdn_verify_tree_branch_scratch_floats(1, 0) != 0ull) {
        throw std::runtime_error("gdn_verify_tree_branch_scratch_floats mismatch");
    }
    {
        // Verify slot reuse on 0 -> {1, 2}, 2 -> {3, 4}: node 2 loads slot 0 and saves slot 0 (peak=1)!
        const int32_t p[5] = {-1, 0, 0, 2, 2};
        int32_t sv[5], ld[5];
        const int peak = compute_gdn_tree_slots(p, 5, sv, ld);
        if (peak != 1 || sv[0] != 0 || ld[2] != 0 || sv[2] != 0 || ld[4] != 0) {
            throw std::runtime_error("compute_gdn_tree_slots failed minimal reuse check");
        }
        // Verify nested binary fork N=8 DFS uses <= 3 slots.
        const int32_t p8[8] = {-1, 0, 1, 2, 3, 2, 1, 0};
        int32_t sv8[8], ld8[8];
        if (compute_gdn_tree_slots(p8, 8, sv8, ld8) != 3) {
            throw std::runtime_error("compute_gdn_tree_slots nested_fork_N8 expected peak=3");
        }
        // Verify straight chain uses 0 slots.
        const int32_t pc[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
        if (compute_gdn_tree_slots(pc, 8, sv8, ld8) != 0) {
            throw std::runtime_error("compute_gdn_tree_slots chain_N8 expected peak=0");
        }
    }

    // --- 2. Host PLE tree N-gram hashing ---
    {
        PleHashConfig cfg{};
        std::mt19937 rng(60601);
        std::uniform_int_distribution<int32_t> tok_dist(1, 240000);
        const std::vector<PleTokenHistory> hists = {
            {-1, -1},
            {-1, 42},
            {1001, 2002},
            {kPleEosTokenId, 777},
            {555, kPleEosTokenId},
            {kDefaultEosTokenId, kDefaultEosTokenId},
        };
        for (const auto& tc : cases) {
            const int N = static_cast<int>(tc.parent.size());
            std::vector<int32_t> toks(static_cast<size_t>(N));
            for (int i = 0; i < N; ++i) toks[static_cast<size_t>(i)] = tok_dist(rng);
            if (N >= 5) {
                toks[1] = kPleEosTokenId;     // must cut descendants, NOT node 1 itself
                toks[3] = kDefaultEosTokenId; // must NOT cut descendants
            }
            for (const auto& saved : hists) {
                PleTokenHistory snap = saved;
                std::vector<int32_t> tree_ids(static_cast<size_t>(N) * kPleNumHeads, -1);
                compute_ple_row_ids_tree(toks.data(), tc.parent.data(), N, snap, cfg, tree_ids.data());
                if (snap.prev1 != saved.prev1 || snap.prev2 != saved.prev2) {
                    throw std::runtime_error("compute_ple_row_ids_tree mutated saved_hist");
                }
                for (int i = 0; i < N; ++i) {
                    const auto path = path_to_node(tc.parent, i);
                    std::vector<int32_t> ptoks;
                    ptoks.reserve(path.size());
                    for (int32_t u : path) ptoks.push_back(toks[static_cast<size_t>(u)]);
                    PleTokenHistory h = saved;
                    std::vector<int32_t> ref_ids(ptoks.size() * kPleNumHeads, -2);
                    compute_ple_row_ids(ptoks.data(), static_cast<int>(ptoks.size()), h, cfg, ref_ids.data());
                    const size_t ref_off  = (ptoks.size() - 1u) * kPleNumHeads;
                    const size_t tree_off = static_cast<size_t>(i) * kPleNumHeads;
                    check_bytes_exact(ref_ids.data() + ref_off, tree_ids.data() + tree_off,
                                      kPleNumHeads * sizeof(int32_t),
                                      std::string("PLE tree hash ") + tc.name);
                }
            }
        }
        // Invalid non-topological parent must throw.
        bool threw = false;
        try {
            const int32_t bad_t[3] = {1, 2, 3};
            const int32_t bad_p[3] = {-1, 0, 2};
            int32_t out_tmp[3 * kPleNumHeads];
            compute_ple_row_ids_tree(bad_t, bad_p, 3, {-1, -1}, cfg, out_tmp);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) throw std::runtime_error("compute_ple_row_ids_tree failed to reject cyclic parent");
    }

    // --- 3. GPU PLE tree verify + commit + continue step ---
    {
        std::mt19937 rng(60602);
        std::normal_distribution<float> dist(0.0f, 0.4f);
        constexpr int C = kHcHidden;
        std::vector<uint16_t> h_w(static_cast<size_t>(C) * 4u);
        for (auto& w : h_w) w = f32_to_fp16(dist(rng) * 0.5f);
        DevBuf<uint16_t> d_w(h_w.size());
        d_w.upload(h_w.data());

        // Single-session across ALL tree cases (including N=12 crossing dilation -9 and pitched strides).
        for (const auto& tc : cases) {
            const int N = static_cast<int>(tc.parent.size());
            const int tree_stride = N + 3;   // pitched stride check
            const int accept_stride = N + 2; // pitched stride check
            std::vector<float> h_cs0(static_cast<size_t>(kPleConvHistory) * C);
            std::vector<float> h_normed(static_cast<size_t>(N) * C);
            std::vector<float> h_gated(static_cast<size_t>(N) * C);
            std::vector<float> h_res0(static_cast<size_t>(N) * C);
            std::vector<float> h_cont_n(C), h_cont_g(C), h_cont_r0(C);
            for (auto& v : h_cs0)     v = dist(rng);
            for (auto& v : h_normed)  v = dist(rng);
            for (auto& v : h_gated)   v = dist(rng);
            for (auto& v : h_res0)    v = dist(rng);
            for (auto& v : h_cont_n)  v = dist(rng);
            for (auto& v : h_cont_g)  v = dist(rng);
            for (auto& v : h_cont_r0) v = dist(rng);

            std::vector<int32_t> h_parent_pad(static_cast<size_t>(tree_stride), 99);
            std::copy(tc.parent.begin(), tc.parent.end(), h_parent_pad.begin());
            std::vector<int32_t> h_acc_pad(static_cast<size_t>(accept_stride), 77);
            std::copy(tc.winning_path.begin(), tc.winning_path.end(), h_acc_pad.begin());
            const int32_t n_acc = static_cast<int32_t>(tc.winning_path.size());

            DevBuf<float> d_cs(h_cs0.size()), d_norm(h_normed.size()), d_gate(h_gated.size()), d_res(h_res0.size());
            DevBuf<int32_t> d_par(h_parent_pad.size()), d_acc(h_acc_pad.size()), d_nacc(1);
            d_cs.upload(h_cs0.data());
            d_norm.upload(h_normed.data());
            d_gate.upload(h_gated.data());
            d_res.upload(h_res0.data());
            d_par.upload(h_parent_pad.data());
            d_acc.upload(h_acc_pad.data());
            d_nacc.upload(&n_acc);

            ple_dilated_conv1d_silu_add_verify_tree(
                d_norm.ptr, d_gate.ptr, d_w.ptr,
                d_cs.ptr, h_cs0.size(), nullptr,
                d_par.ptr, tree_stride, d_res.ptr,
                1, N, C);
            hip_check(hipDeviceSynchronize(), "ple tree verify");

            // Check conv_state untouched!
            std::vector<float> h_cs_after(h_cs0.size());
            d_cs.download(h_cs_after.data());
            check_bit_exact_f32(h_cs0, h_cs_after, std::string("PLE tree readonly state ") + tc.name);

            std::vector<float> h_res_got(h_res0.size());
            d_res.download(h_res_got.data());

            // Sequential B=1 GPU reference along EVERY root-to-node path!
            DevBuf<float> d_ref_cs(h_cs0.size()), d_ref_n(C), d_ref_g(C), d_ref_r(C);
            std::vector<float> h_ref_r(C), h_got_r(C);
            for (int i = 0; i < N; ++i) {
                const auto path = path_to_node(tc.parent, i);
                d_ref_cs.upload(h_cs0.data());
                for (int32_t u : path) {
                    const size_t off = static_cast<size_t>(u) * C;
                    d_ref_n.upload(h_normed.data() + off);
                    d_ref_g.upload(h_gated.data() + off);
                    d_ref_r.upload(h_res0.data() + off);
                    ple_dilated_conv1d_silu_add(d_ref_n.ptr, d_ref_g.ptr, d_w.ptr,
                                                d_ref_cs.ptr, d_ref_r.ptr, 1, C);
                }
                hip_check(hipDeviceSynchronize(), "ple seq ref");
                d_ref_r.download(h_ref_r.data());
                std::memcpy(h_got_r.data(), h_res_got.data() + static_cast<size_t>(i) * C, C * sizeof(float));
                check_bit_exact_f32(h_ref_r, h_got_r,
                                    std::string("PLE tree node ") + tc.name + "[" + std::to_string(i) + "]");
            }

            // Winning-path commit + continue step parity!
            ple_conv_state_commit_device_tree(
                d_norm.ptr, d_cs.ptr, h_cs0.size(), nullptr,
                d_acc.ptr, accept_stride, d_nacc.ptr, 1, N, C);
            d_ref_cs.upload(h_cs0.data());
            for (int32_t u : tc.winning_path) {
                const size_t off = static_cast<size_t>(u) * C;
                d_ref_n.upload(h_normed.data() + off);
                d_ref_g.upload(h_gated.data() + off);
                d_ref_r.upload(h_res0.data() + off);
                ple_dilated_conv1d_silu_add(d_ref_n.ptr, d_ref_g.ptr, d_w.ptr,
                                            d_ref_cs.ptr, d_ref_r.ptr, 1, C);
            }
            hip_check(hipDeviceSynchronize(), "ple commit sync");
            std::vector<float> h_cs_ref(h_cs0.size());
            d_cs.download(h_cs_after.data());
            d_ref_cs.download(h_cs_ref.data());
            check_bit_exact_f32(h_cs_ref, h_cs_after, std::string("PLE commit state ") + tc.name);

            // Continue 1 step after commit!
            DevBuf<float> d_cn(C), d_cg(C), d_cr_got(C), d_cr_ref(C);
            d_cn.upload(h_cont_n.data()); d_cg.upload(h_cont_g.data());
            d_cr_got.upload(h_cont_r0.data()); d_cr_ref.upload(h_cont_r0.data());
            ple_dilated_conv1d_silu_add(d_cn.ptr, d_cg.ptr, d_w.ptr, d_cs.ptr, d_cr_got.ptr, 1, C);
            ple_dilated_conv1d_silu_add(d_cn.ptr, d_cg.ptr, d_w.ptr, d_ref_cs.ptr, d_cr_ref.ptr, 1, C);
            hip_check(hipDeviceSynchronize(), "ple continue sync");
            d_cr_got.download(h_got_r.data()); d_cr_ref.download(h_ref_r.data());
            check_bit_exact_f32(h_ref_r, h_got_r, std::string("PLE continue out ") + tc.name);
        }

        // Multi-session n_seqs=4 with non-identity d_sess_ids + differing trees, d_n_accept, and HIP Graph replay!
        constexpr int S = 4, N = 8, kMaxSess = 5;
        const size_t sess_stride = static_cast<size_t>(kPleConvHistory) * C + 128u; // pitched session stride
        const std::vector<uint32_t> h_sids = {3u, 0u, 4u, 1u};
        std::vector<float> h_cs_pool0(static_cast<size_t>(kMaxSess) * sess_stride);
        for (auto& v : h_cs_pool0) v = dist(rng);
        std::vector<float> h_norm(static_cast<size_t>(S * N) * C), h_gate(static_cast<size_t>(S * N) * C),
                           h_res0(static_cast<size_t>(S * N) * C);
        for (auto& v : h_norm) v = dist(rng);
        for (auto& v : h_gate) v = dist(rng);
        for (auto& v : h_res0) v = dist(rng);

        DevBuf<float> d_cs_pool(h_cs_pool0.size()), d_norm(h_norm.size()), d_gate(h_gate.size()), d_res(h_res0.size());
        DevBuf<uint32_t> d_sids(S);
        DevBuf<int32_t> d_par(S * N), d_acc(S * N), d_nacc(S);
        d_sids.upload(h_sids.data());
        d_norm.upload(h_norm.data());
        d_gate.upload(h_gate.data());

        hipStream_t gst = nullptr;
        hip_check(hipStreamCreate(&gst), "ple graph stream");
        hipGraph_t graw = nullptr;
        hipGraphExec_t gexec = nullptr;
        hip_check(hipStreamBeginCapture(gst, hipStreamCaptureModeThreadLocal), "ple begin capture");
        ple_dilated_conv1d_silu_add_verify_tree(
            d_norm.ptr, d_gate.ptr, d_w.ptr,
            d_cs_pool.ptr, sess_stride, d_sids.ptr,
            d_par.ptr, N, d_res.ptr, S, N, C, gst);
        ple_conv_state_commit_device_tree(
            d_norm.ptr, d_cs_pool.ptr, sess_stride, d_sids.ptr,
            d_acc.ptr, N, d_nacc.ptr, S, N, C, gst);
        hip_check(hipStreamEndCapture(gst, &graw), "ple end capture");
        hip_check(hipGraphInstantiate(&gexec, graw, nullptr, nullptr, 0), "ple instantiate");
        (void)hipGraphDestroy(graw);

        // Replay graph twice with completely different tree shapes & accept lengths (incl. n_accept=0)!
        const int tree_sets[2][4] = {{0, 1, 2, 3}, {3, 4, 0, 1}};
        const int nacc_sets[2][4] = {{1, 3, 2, 4}, {0, 3, 5, 2}};
        DevBuf<float> d_ref_cs(static_cast<size_t>(kPleConvHistory) * C), d_ref_n(C), d_ref_g(C), d_ref_r(C);
        for (int rep = 0; rep < 2; ++rep) {
            std::vector<int32_t> hp(S * N, -1), ha(S * N, 0), hn(S, 0);
            for (int b = 0; b < S; ++b) {
                const auto& tc = cases[static_cast<size_t>(tree_sets[rep][b])];
                std::copy(tc.parent.begin(), tc.parent.end(), hp.begin() + b * N);
                hn[b] = nacc_sets[rep][b];
                for (int k = 0; k < hn[b]; ++k) {
                    ha[b * N + k] = tc.winning_path[static_cast<size_t>(k)];
                }
            }
            d_cs_pool.upload(h_cs_pool0.data());
            d_res.upload(h_res0.data());
            d_par.upload(hp.data());
            d_acc.upload(ha.data());
            d_nacc.upload(hn.data());
            hip_check(hipGraphLaunch(gexec, gst), "ple graph launch");
            hip_check(hipStreamSynchronize(gst), "ple graph sync");

            std::vector<float> h_res_got(h_res0.size()), h_pool_got(h_cs_pool0.size());
            d_res.download(h_res_got.data());
            d_cs_pool.download(h_pool_got.data());

            // Unused session slot 2 must remain bit-exact untouched!
            check_bytes_exact(h_cs_pool0.data() + 2u * sess_stride,
                              h_pool_got.data() + 2u * sess_stride,
                              static_cast<size_t>(kPleConvHistory) * C * sizeof(float),
                              "PLE unused session untouched");

            for (int b = 0; b < S; ++b) {
                const auto& tc = cases[static_cast<size_t>(tree_sets[rep][b])];
                const size_t cs_off = static_cast<size_t>(h_sids[b]) * sess_stride;
                const size_t cs_len = static_cast<size_t>(kPleConvHistory) * C;
                std::vector<float> ref_r(C), got_r(C);
                // Check all 8 verify outputs
                for (int i = 0; i < N; ++i) {
                    d_ref_cs.upload(h_cs_pool0.data() + cs_off, cs_len);
                    for (int32_t u : path_to_node(tc.parent, i)) {
                        const size_t toff = static_cast<size_t>(b * N + u) * C;
                        d_ref_n.upload(h_norm.data() + toff);
                        d_ref_g.upload(h_gate.data() + toff);
                        d_ref_r.upload(h_res0.data() + toff);
                        ple_dilated_conv1d_silu_add(d_ref_n.ptr, d_ref_g.ptr, d_w.ptr,
                                                    d_ref_cs.ptr, d_ref_r.ptr, 1, C);
                    }
                    hip_check(hipDeviceSynchronize(), "ple batch ref");
                    d_ref_r.download(ref_r.data());
                    std::memcpy(got_r.data(), h_res_got.data() + static_cast<size_t>(b * N + i) * C, C * sizeof(float));
                    check_bit_exact_f32(ref_r, got_r, "PLE graph batch verify");
                }
                // Check committed conv_state
                d_ref_cs.upload(h_cs_pool0.data() + cs_off, cs_len);
                for (int k = 0; k < hn[b]; ++k) {
                    const size_t toff = static_cast<size_t>(b * N + ha[b * N + k]) * C;
                    d_ref_n.upload(h_norm.data() + toff);
                    d_ref_g.upload(h_gate.data() + toff);
                    d_ref_r.upload(h_res0.data() + toff);
                    ple_dilated_conv1d_silu_add(d_ref_n.ptr, d_ref_g.ptr, d_w.ptr,
                                                d_ref_cs.ptr, d_ref_r.ptr, 1, C);
                }
                hip_check(hipDeviceSynchronize(), "ple batch commit ref");
                std::vector<float> cs_ref(cs_len), cs_got(cs_len);
                d_ref_cs.download(cs_ref.data());
                std::memcpy(cs_got.data(), h_pool_got.data() + cs_off, cs_len * sizeof(float));
                check_bit_exact_f32(cs_ref, cs_got, "PLE graph batch commit state");
            }
        }
        (void)hipGraphExecDestroy(gexec);
        (void)hipStreamDestroy(gst);
    }

    // --- 4. GPU GDN tree verify + winning-path commit (FP32 bit-exact + BF16 + out_q8 + HIP Graph) ---
    {
        std::mt19937 rng(60603);
        std::normal_distribution<float> dist(0.0f, 0.35f);
        constexpr size_t kConvElems = 3ull * kGdnConvChannels;
        constexpr size_t kSsmElems  = static_cast<size_t>(kGdnNumVHeads) * kGdnHeadDim * kGdnHeadDim;

        std::vector<float> h_cw(static_cast<size_t>(kGdnConvChannels) * 4u);
        std::vector<float> h_sa(kGdnNumVHeads), h_sb(kGdnNumVHeads), h_sn(kGdnHeadDim);
        for (auto& v : h_cw) v = dist(rng) * 0.4f;
        for (auto& v : h_sa) v = -0.25f - 0.15f * std::fabs(dist(rng));
        for (auto& v : h_sb) v = dist(rng) * 0.5f;
        for (auto& v : h_sn) v = 0.85f + 0.2f * dist(rng);

        DevBuf<float> d_cw(h_cw.size()), d_sa(h_sa.size()), d_sb(h_sb.size()), d_sn(h_sn.size());
        d_cw.upload(h_cw.data()); d_sa.upload(h_sa.data());
        d_sb.upload(h_sb.data()); d_sn.upload(h_sn.data());

        // Single-session FP32 1-launch fused B=1 sequential reference buffers.
        DevBuf<float> d_ref_cs(kConvElems), d_ref_ss(kSsmElems);
        DevBuf<float> d_ref_qkvz(kGdnQkvzDim), d_ref_ba(64), d_ref_out(kGdnInnerSize);
        DevBuf<float> d_ref_o(kGdnInnerSize), d_ref_hsq(kGdnNumVHeads * 8);
        DevBuf<uint32_t> d_ref_hdn(kGdnNumVHeads), d_ref_qkdn(kGdnNumKHeads);
        DevBuf<BlockQ8_1> d_ref_oq8(kGdnInnerSize / 32);
        d_ref_hsq.zero(); d_ref_hdn.zero(); d_ref_qkdn.zero();
        GdnStepScratch ref_sc{};
        ref_sc.o         = d_ref_o.ptr;
        ref_sc.head_sq   = d_ref_hsq.ptr;
        ref_sc.head_done = d_ref_hdn.ptr;
        ref_sc.out_q8    = d_ref_oq8.ptr;
        ref_sc.qk_done   = d_ref_qkdn.ptr;

        std::vector<float> h_cs0(kConvElems), h_ss0(kSsmElems);
        for (auto& v : h_cs0) v = dist(rng);
        for (auto& v : h_ss0) v = dist(rng) * 0.15f;

        constexpr int kMaxSlotsB1 = 8;
        DevBuf<float> d_bscratch_b1(gdn_verify_tree_branch_scratch_floats(1, kMaxSlotsB1));

        // 4a. Single-session FP32 across ALL tree shapes (both explicit slots AND auto-derived nullptr slots!).
        for (const auto& tc : cases) {
            const int N = static_cast<int>(tc.parent.size());
            const int tree_stride = N + 2;
            const int stash_stride = N + 4;
            std::vector<float> h_qkvz(static_cast<size_t>(N) * kGdnQkvzDim);
            std::vector<float> h_ba(static_cast<size_t>(N) * 64u);
            for (auto& v : h_qkvz) v = dist(rng);
            for (auto& v : h_ba)   v = dist(rng) * 0.5f;

            std::vector<int32_t> sv(static_cast<size_t>(N)), ld(static_cast<size_t>(N));
            const int peak = compute_gdn_tree_slots(tc.parent.data(), N, sv.data(), ld.data());
            if (peak > kMaxSlotsB1) throw std::runtime_error("unexpected peak slots > 8");

            std::vector<int32_t> hp(static_cast<size_t>(tree_stride), 99);
            std::vector<int32_t> hsv(static_cast<size_t>(tree_stride), 99);
            std::vector<int32_t> hld(static_cast<size_t>(tree_stride), 99);
            std::copy(tc.parent.begin(), tc.parent.end(), hp.begin());
            std::copy(sv.begin(), sv.end(), hsv.begin());
            std::copy(ld.begin(), ld.end(), hld.begin());

            DevBuf<float> d_qkvz(h_qkvz.size()), d_ba(h_ba.size());
            DevBuf<float> d_cs(kConvElems), d_ss(kSsmElems);
            DevBuf<float> d_stash(gdn_verify_layer_stash_floats(stash_stride));
            DevBuf<float> d_q(static_cast<size_t>(N) * kGdnNumKHeads * kGdnHeadDim);
            DevBuf<float> d_o(static_cast<size_t>(N) * kGdnInnerSize);
            DevBuf<float> d_out(static_cast<size_t>(N) * kGdnInnerSize);
            DevBuf<BlockQ8_1> d_oq8(static_cast<size_t>(N) * (kGdnInnerSize / 32));
            DevBuf<int32_t> d_par(hp.size()), d_sv(hsv.size()), d_ld(hld.size());
            d_qkvz.upload(h_qkvz.data()); d_ba.upload(h_ba.data());
            d_par.upload(hp.data()); d_sv.upload(hsv.data()); d_ld.upload(hld.data());

            // Precompute sequential B=1 fused 1-launch outputs for every node!
            std::vector<float> h_ref_all(static_cast<size_t>(N) * kGdnInnerSize);
            std::vector<BlockQ8_1> h_ref_q8_all(static_cast<size_t>(N) * (kGdnInnerSize / 32));
            for (int i = 0; i < N; ++i) {
                d_ref_cs.upload(h_cs0.data());
                d_ref_ss.upload(h_ss0.data());
                for (int32_t u : path_to_node(tc.parent, i)) {
                    d_ref_qkvz.upload(h_qkvz.data() + static_cast<size_t>(u) * kGdnQkvzDim);
                    d_ref_ba.upload(h_ba.data() + static_cast<size_t>(u) * 64u);
                    gdn_step_forward(d_ref_qkvz.ptr, d_ref_ba.ptr,
                                     d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                     d_ref_cs.ptr, d_ref_ss.ptr, d_ref_out.ptr,
                                     ref_sc, 1, 1, kRmsEps);
                }
                hip_check(hipDeviceSynchronize(), "gdn seq ref");
                d_ref_out.download(h_ref_all.data() + static_cast<size_t>(i) * kGdnInnerSize);
                d_ref_oq8.download(h_ref_q8_all.data() + static_cast<size_t>(i) * (kGdnInnerSize / 32));
            }

            // Mode 0: explicit d_save_slot/d_load_slot; Mode 1: auto-derived nullptr slots!
            for (int slot_mode = 0; slot_mode < 2; ++slot_mode) {
                d_cs.upload(h_cs0.data());
                d_ss.upload(h_ss0.data());
                d_out.zero();
                const bool zero_sc = (slot_mode == 0) && tc.allow_zero_scratch;
                gdn_verify_step_readonly_tree(
                    d_qkvz.ptr, d_ba.ptr,
                    d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                    d_cs.ptr, kConvElems,
                    d_ss.ptr, nullptr, kSsmElems,
                    nullptr,
                    d_par.ptr,
                    (slot_mode == 0) ? d_sv.ptr : nullptr,
                    (slot_mode == 0) ? d_ld.ptr : nullptr,
                    tree_stride,
                    zero_sc ? nullptr : d_bscratch_b1.ptr,
                    zero_sc ? 0 : kMaxSlotsB1,
                    d_stash.ptr, stash_stride,
                    d_q.ptr, d_o.ptr, d_out.ptr, d_oq8.ptr,
                    1, N, kRmsEps);
                hip_check(hipDeviceSynchronize(), "gdn tree verify");

                // Read-only state check
                std::vector<float> cs_chk(kConvElems), ss_chk(kSsmElems);
                d_cs.download(cs_chk.data()); d_ss.download(ss_chk.data());
                check_bit_exact_f32(h_cs0, cs_chk, std::string("GDN readonly conv ") + tc.name);
                check_bit_exact_f32(h_ss0, ss_chk, std::string("GDN readonly ssm ") + tc.name);

                // Bit-exact out & byte-exact out_q8 check vs sequential B=1 fused 1-launch!
                std::vector<float> h_out_got(h_ref_all.size());
                std::vector<BlockQ8_1> h_q8_got(h_ref_q8_all.size());
                d_out.download(h_out_got.data());
                d_oq8.download(h_q8_got.data());
                const std::string tag = std::string("GDN FP32 tree ") + tc.name +
                                        (slot_mode == 0 ? " (explicit)" : " (auto)");
                check_bit_exact_f32(h_ref_all, h_out_got, tag + " out");
                check_bytes_exact(h_ref_q8_all.data(), h_q8_got.data(),
                                  h_q8_got.size() * sizeof(BlockQ8_1), tag + " out_q8");
            }
        }

        // 4b. Multi-layer (3L) x multi-session (n_seqs=4) FP32 verify + deferred commit + continue step + HIP Graph!
        {
            constexpr int L = 3, S = 4, N = 8, kMaxSess = 5, kSlots = 4;
            const size_t conv_layer_stride = kConvElems;
            const size_t ssm_layer_stride  = kSsmElems;
            const size_t conv_sess_stride  = static_cast<size_t>(L) * conv_layer_stride + 64u;
            const size_t ssm_sess_stride   = static_cast<size_t>(L) * ssm_layer_stride + 128u;
            const int stash_stride_toks    = S * N;
            const size_t stash_layer_fl    = gdn_verify_layer_stash_floats(stash_stride_toks);
            const std::vector<uint32_t> h_sids = {2u, 0u, 4u, 1u}; // slot 3 unused

            std::vector<float> h_cs_pool0(static_cast<size_t>(kMaxSess) * conv_sess_stride);
            std::vector<float> h_ss_pool0(static_cast<size_t>(kMaxSess) * ssm_sess_stride);
            for (auto& v : h_cs_pool0) v = dist(rng);
            for (auto& v : h_ss_pool0) v = dist(rng) * 0.12f;

            std::vector<std::vector<float>> h_qkvz_l(L, std::vector<float>(static_cast<size_t>(S * N) * kGdnQkvzDim));
            std::vector<std::vector<float>> h_ba_l(L, std::vector<float>(static_cast<size_t>(S * N) * 64u));
            for (int l = 0; l < L; ++l) {
                for (auto& v : h_qkvz_l[l]) v = dist(rng);
                for (auto& v : h_ba_l[l])   v = dist(rng) * 0.5f;
            }
            std::vector<float> h_cont_qkvz(kGdnQkvzDim), h_cont_ba(64);
            for (auto& v : h_cont_qkvz) v = dist(rng);
            for (auto& v : h_cont_ba)   v = dist(rng) * 0.5f;

            DevBuf<float> d_cs_pool(h_cs_pool0.size()), d_ss_pool(h_ss_pool0.size());
            DevBuf<float> d_qkvz_all(static_cast<size_t>(L * S * N) * kGdnQkvzDim);
            DevBuf<float> d_ba_all(static_cast<size_t>(L * S * N) * 64u);
            for (int l = 0; l < L; ++l) {
                hip_check(hipMemcpy(d_qkvz_all.ptr + static_cast<size_t>(l * S * N) * kGdnQkvzDim,
                                    h_qkvz_l[l].data(), h_qkvz_l[l].size() * sizeof(float),
                                    hipMemcpyHostToDevice), "H2D qkvz_l");
                hip_check(hipMemcpy(d_ba_all.ptr + static_cast<size_t>(l * S * N) * 64u,
                                    h_ba_l[l].data(), h_ba_l[l].size() * sizeof(float),
                                    hipMemcpyHostToDevice), "H2D ba_l");
            }
            // Single-layer shared branch scratch across all L=3 layers!
            DevBuf<float> d_bscratch(gdn_verify_tree_branch_scratch_floats(S, kSlots));
            DevBuf<float> d_stash_all(static_cast<size_t>(L) * stash_layer_fl);
            DevBuf<float> d_q(static_cast<size_t>(S * N) * kGdnNumKHeads * kGdnHeadDim);
            DevBuf<float> d_o(static_cast<size_t>(S * N) * kGdnInnerSize);
            DevBuf<float> d_out_all(static_cast<size_t>(L * S * N) * kGdnInnerSize);
            DevBuf<BlockQ8_1> d_oq8(static_cast<size_t>(S * N) * (kGdnInnerSize / 32));
            DevBuf<uint32_t> d_sids(S);
            DevBuf<int32_t> d_par(S * N), d_sv(S * N), d_ld(S * N), d_acc(S * N), d_nacc(S);
            d_sids.upload(h_sids.data());

            // Capture verify (3 layers sharing 1 branch scratch) + deferred commit into HIP Graph!
            hipStream_t gst = nullptr;
            hip_check(hipStreamCreate(&gst), "gdn graph stream");
            hipGraph_t graw = nullptr;
            hipGraphExec_t gexec = nullptr;
            hip_check(hipStreamBeginCapture(gst, hipStreamCaptureModeThreadLocal), "gdn begin capture");
            for (int l = 0; l < L; ++l) {
                gdn_verify_step_readonly_tree(
                    d_qkvz_all.ptr + static_cast<size_t>(l * S * N) * kGdnQkvzDim,
                    d_ba_all.ptr + static_cast<size_t>(l * S * N) * 64u,
                    d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                    d_cs_pool.ptr + static_cast<size_t>(l) * conv_layer_stride, conv_sess_stride,
                    d_ss_pool.ptr + static_cast<size_t>(l) * ssm_layer_stride, nullptr, ssm_sess_stride,
                    d_sids.ptr, d_par.ptr, d_sv.ptr, d_ld.ptr, N,
                    d_bscratch.ptr, kSlots,
                    d_stash_all.ptr + static_cast<size_t>(l) * stash_layer_fl, stash_stride_toks,
                    d_q.ptr, d_o.ptr,
                    d_out_all.ptr + static_cast<size_t>(l * S * N) * kGdnInnerSize,
                    d_oq8.ptr, S, N, kRmsEps, gst);
            }
            gdn_commit_all_layers_device_tree(
                d_ss_pool.ptr, nullptr, ssm_layer_stride, ssm_sess_stride,
                d_cs_pool.ptr, conv_layer_stride, conv_sess_stride,
                d_sids.ptr, d_stash_all.ptr, stash_layer_fl, stash_stride_toks,
                d_acc.ptr, N, d_nacc.ptr, L, S, N, gst);
            hip_check(hipStreamEndCapture(gst, &graw), "gdn end capture");
            hip_check(hipGraphInstantiate(&gexec, graw, nullptr, nullptr, 0), "gdn instantiate");
            (void)hipGraphDestroy(graw);

            // Replay twice with different tree shapes & differing winning path lengths per session!
            const int tree_sets[2][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}};
            const int nacc_sets[2][4] = {{1, 3, 2, 4}, {4, 3, 1, 5}};
            DevBuf<float> d_cq(kGdnQkvzDim), d_cb(64), d_co_got(kGdnInnerSize), d_co_ref(kGdnInnerSize);
            d_cq.upload(h_cont_qkvz.data()); d_cb.upload(h_cont_ba.data());

            for (int rep = 0; rep < 2; ++rep) {
                std::vector<int32_t> hp(S * N), hsv(S * N), hld(S * N), ha(S * N, 0), hn(S);
                for (int b = 0; b < S; ++b) {
                    const auto& tc = cases[static_cast<size_t>(tree_sets[rep][b])];
                    std::copy(tc.parent.begin(), tc.parent.end(), hp.begin() + b * N);
                    const int pk = compute_gdn_tree_slots(tc.parent.data(), N,
                                                          hsv.data() + b * N, hld.data() + b * N);
                    if (pk > kSlots) throw std::runtime_error("unexpected peak > kSlots in DFS batch");
                    hn[b] = nacc_sets[rep][b];
                    for (int k = 0; k < hn[b]; ++k) ha[b * N + k] = tc.winning_path[static_cast<size_t>(k)];
                }
                d_cs_pool.upload(h_cs_pool0.data());
                d_ss_pool.upload(h_ss_pool0.data());
                d_par.upload(hp.data()); d_sv.upload(hsv.data()); d_ld.upload(hld.data());
                d_acc.upload(ha.data()); d_nacc.upload(hn.data());

                hip_check(hipGraphLaunch(gexec, gst), "gdn graph launch");
                hip_check(hipStreamSynchronize(gst), "gdn graph sync");

                std::vector<float> h_out_got(d_out_all.count), h_cs_got(h_cs_pool0.size()), h_ss_got(h_ss_pool0.size());
                d_out_all.download(h_out_got.data());
                d_cs_pool.download(h_cs_got.data());
                d_ss_pool.download(h_ss_got.data());

                // Unused session slot 3 untouched!
                check_bytes_exact(h_cs_pool0.data() + 3u * conv_sess_stride,
                                  h_cs_got.data() + 3u * conv_sess_stride,
                                  static_cast<size_t>(L) * conv_layer_stride * sizeof(float),
                                  "GDN unused session conv untouched");
                check_bytes_exact(h_ss_pool0.data() + 3u * ssm_sess_stride,
                                  h_ss_got.data() + 3u * ssm_sess_stride,
                                  static_cast<size_t>(L) * ssm_layer_stride * sizeof(float),
                                  "GDN unused session ssm untouched");

                std::vector<float> out_ref(kGdnInnerSize), out_got(kGdnInnerSize);
                std::vector<float> cs_ref(kConvElems), ss_ref(kSsmElems), cs_sl(kConvElems), ss_sl(kSsmElems);
                for (int l = 0; l < L; ++l) {
                    for (int b = 0; b < S; ++b) {
                        const auto& tc = cases[static_cast<size_t>(tree_sets[rep][b])];
                        const size_t sid = static_cast<size_t>(h_sids[b]);
                        const size_t cs_off = sid * conv_sess_stride + static_cast<size_t>(l) * conv_layer_stride;
                        const size_t ss_off = sid * ssm_sess_stride  + static_cast<size_t>(l) * ssm_layer_stride;

                        // Check leaf outputs along winning path + every other branch leaf
                        for (int i = 0; i < N; ++i) {
                            d_ref_cs.upload(h_cs_pool0.data() + cs_off);
                            d_ref_ss.upload(h_ss_pool0.data() + ss_off);
                            for (int32_t u : path_to_node(tc.parent, i)) {
                                const size_t row = static_cast<size_t>(b * N + u);
                                d_ref_qkvz.upload(h_qkvz_l[l].data() + row * kGdnQkvzDim);
                                d_ref_ba.upload(h_ba_l[l].data() + row * 64u);
                                gdn_step_forward(d_ref_qkvz.ptr, d_ref_ba.ptr,
                                                 d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                                 d_ref_cs.ptr, d_ref_ss.ptr, d_ref_out.ptr,
                                                 ref_sc, 1, 1, kRmsEps);
                            }
                            hip_check(hipDeviceSynchronize(), "gdn batch node ref");
                            d_ref_out.download(out_ref.data());
                            const size_t goff = static_cast<size_t>((l * S + b) * N + i) * kGdnInnerSize;
                            std::memcpy(out_got.data(), h_out_got.data() + goff, kGdnInnerSize * sizeof(float));
                            check_bit_exact_f32(out_ref, out_got, "GDN FP32 graph batch verify");
                        }

                        // Check committed conv_state & ssm_state + continue step!
                        d_ref_cs.upload(h_cs_pool0.data() + cs_off);
                        d_ref_ss.upload(h_ss_pool0.data() + ss_off);
                        for (int k = 0; k < hn[b]; ++k) {
                            const size_t row = static_cast<size_t>(b * N + ha[b * N + k]);
                            d_ref_qkvz.upload(h_qkvz_l[l].data() + row * kGdnQkvzDim);
                            d_ref_ba.upload(h_ba_l[l].data() + row * 64u);
                            gdn_step_forward(d_ref_qkvz.ptr, d_ref_ba.ptr,
                                             d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                             d_ref_cs.ptr, d_ref_ss.ptr, d_ref_out.ptr,
                                             ref_sc, 1, 1, kRmsEps);
                        }
                        hip_check(hipDeviceSynchronize(), "gdn batch commit ref");
                        d_ref_cs.download(cs_ref.data()); d_ref_ss.download(ss_ref.data());
                        std::memcpy(cs_sl.data(), h_cs_got.data() + cs_off, kConvElems * sizeof(float));
                        std::memcpy(ss_sl.data(), h_ss_got.data() + ss_off, kSsmElems * sizeof(float));
                        check_bit_exact_f32(cs_ref, cs_sl, "GDN FP32 graph batch commit conv");
                        check_bit_exact_f32(ss_ref, ss_sl, "GDN FP32 graph batch commit ssm");

                        // Continue step after commit!
                        gdn_step_forward(d_cq.ptr, d_cb.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                         d_cs_pool.ptr + cs_off, d_ss_pool.ptr + ss_off,
                                         d_co_got.ptr, ref_sc, 1, 1, kRmsEps);
                        gdn_step_forward(d_cq.ptr, d_cb.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                         d_ref_cs.ptr, d_ref_ss.ptr,
                                         d_co_ref.ptr, ref_sc, 1, 1, kRmsEps);
                        hip_check(hipDeviceSynchronize(), "gdn batch continue");
                        d_co_got.download(out_got.data()); d_co_ref.download(out_ref.data());
                        check_bit_exact_f32(out_ref, out_got, "GDN FP32 graph continue out");
                    }
                }
            }
            (void)hipGraphExecDestroy(gexec);
            (void)hipStreamDestroy(gst);
        }

        // 4c. BF16 ssm_state multi-layer (2L) x multi-session (n_seqs=4) tree verify + commit!
        // Checks 0.0e+00 bit-exact vs existing linear BF16 verify/commit along every root-to-leaf / winning path!
        {
            constexpr int L = 2, S = 4, N = 8, kSlots = 4;
            const size_t conv_layer_stride = kConvElems;
            const size_t ssm_layer_stride  = kSsmElems;
            const size_t conv_sess_stride  = static_cast<size_t>(L) * conv_layer_stride;
            const size_t ssm_sess_stride   = static_cast<size_t>(L) * ssm_layer_stride;
            const int stash_stride_toks    = S * N;
            const size_t stash_layer_fl    = gdn_verify_layer_stash_floats(stash_stride_toks);
            const std::vector<uint32_t> h_sids = {3u, 1u, 0u, 2u};

            std::vector<float> h_cs0_b(static_cast<size_t>(S) * conv_sess_stride);
            std::vector<uint16_t> h_ss0_bf16(static_cast<size_t>(S) * ssm_sess_stride);
            for (auto& v : h_cs0_b) v = dist(rng);
            for (auto& v : h_ss0_bf16) v = f32_to_bf16(dist(rng) * 0.12f);

            std::vector<float> h_qkvz(static_cast<size_t>(L * S * N) * kGdnQkvzDim);
            std::vector<float> h_ba(static_cast<size_t>(L * S * N) * 64u);
            for (auto& v : h_qkvz) v = dist(rng);
            for (auto& v : h_ba)   v = dist(rng) * 0.5f;

            const int t_idx[4] = {0, 1, 2, 3};
            const int n_acc[4] = {2, 3, 3, 4};
            std::vector<int32_t> hp(S * N), ha(S * N, 0), hn(S);
            for (int b = 0; b < S; ++b) {
                const auto& tc = cases[static_cast<size_t>(t_idx[b])];
                std::copy(tc.parent.begin(), tc.parent.end(), hp.begin() + b * N);
                hn[b] = n_acc[b];
                for (int k = 0; k < hn[b]; ++k) ha[b * N + k] = tc.winning_path[static_cast<size_t>(k)];
            }

            DevBuf<float> d_cs(h_cs0_b.size()), d_qkvz(h_qkvz.size()), d_ba(h_ba.size());
            DevBuf<uint16_t> d_ss_bf16(h_ss0_bf16.size());
            DevBuf<float> d_bscratch(gdn_verify_tree_branch_scratch_floats(S, kSlots));
            DevBuf<float> d_stash(static_cast<size_t>(L) * stash_layer_fl);
            DevBuf<float> d_q(static_cast<size_t>(S * N) * kGdnNumKHeads * kGdnHeadDim);
            DevBuf<float> d_o(static_cast<size_t>(S * N) * kGdnInnerSize);
            DevBuf<float> d_out(static_cast<size_t>(L * S * N) * kGdnInnerSize);
            DevBuf<uint32_t> d_sids(S);
            DevBuf<int32_t> d_par(S * N), d_acc(S * N), d_nacc(S);
            d_cs.upload(h_cs0_b.data()); d_ss_bf16.upload(h_ss0_bf16.data());
            d_qkvz.upload(h_qkvz.data()); d_ba.upload(h_ba.data());
            d_sids.upload(h_sids.data()); d_par.upload(hp.data());
            d_acc.upload(ha.data()); d_nacc.upload(hn.data());

            // Exercise auto-derived slots (nullptr, nullptr) with BF16 state + d_sess_ids!
            for (int l = 0; l < L; ++l) {
                gdn_verify_step_readonly_tree(
                    d_qkvz.ptr + static_cast<size_t>(l * S * N) * kGdnQkvzDim,
                    d_ba.ptr + static_cast<size_t>(l * S * N) * 64u,
                    d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                    d_cs.ptr + static_cast<size_t>(l) * conv_layer_stride, conv_sess_stride,
                    nullptr, d_ss_bf16.ptr + static_cast<size_t>(l) * ssm_layer_stride, ssm_sess_stride,
                    d_sids.ptr, d_par.ptr, nullptr, nullptr, N,
                    d_bscratch.ptr, kSlots,
                    d_stash.ptr + static_cast<size_t>(l) * stash_layer_fl, stash_stride_toks,
                    d_q.ptr, d_o.ptr,
                    d_out.ptr + static_cast<size_t>(l * S * N) * kGdnInnerSize,
                    nullptr, S, N, kRmsEps);
            }
            hip_check(hipDeviceSynchronize(), "gdn bf16 tree verify");

            // Check BF16 state untouched before commit!
            std::vector<uint16_t> bf16_chk(h_ss0_bf16.size());
            d_ss_bf16.download(bf16_chk.data());
            check_bytes_exact(h_ss0_bf16.data(), bf16_chk.data(),
                              bf16_chk.size() * sizeof(uint16_t), "GDN BF16 readonly ssm");

            gdn_commit_all_layers_device_tree(
                nullptr, d_ss_bf16.ptr, ssm_layer_stride, ssm_sess_stride,
                d_cs.ptr, conv_layer_stride, conv_sess_stride,
                d_sids.ptr, d_stash.ptr, stash_layer_fl, stash_stride_toks,
                d_acc.ptr, N, d_nacc.ptr, L, S, N);
            hip_check(hipDeviceSynchronize(), "gdn bf16 tree commit");

            std::vector<float> h_out_got(d_out.count), h_cs_got(h_cs0_b.size());
            d_out.download(h_out_got.data());
            d_cs.download(h_cs_got.data());
            d_ss_bf16.download(bf16_chk.data());

            // Compare against linear gdn_verify_step_readonly / gdn_commit_all_layers_device along winning path!
            DevBuf<float> dl_cs(kConvElems), dl_qkvz(static_cast<size_t>(N) * kGdnQkvzDim),
                          dl_ba(static_cast<size_t>(N) * 64u),
                          dl_stash(kGdnVerifyLayerStashFloats),
                          dl_q(static_cast<size_t>(N) * kGdnNumKHeads * kGdnHeadDim),
                          dl_o(static_cast<size_t>(N) * kGdnInnerSize),
                          dl_out(static_cast<size_t>(N) * kGdnInnerSize);
            DevBuf<uint16_t> dl_ss(kSsmElems);
            DevBuf<int32_t> dl_na(1);
            for (int l = 0; l < L; ++l) {
                for (int b = 0; b < S; ++b) {
                    const auto& tc = cases[static_cast<size_t>(t_idx[b])];
                    const int P = static_cast<int>(tc.winning_path.size());
                    std::vector<float> pq(static_cast<size_t>(P) * kGdnQkvzDim), pb(static_cast<size_t>(P) * 64u);
                    for (int k = 0; k < P; ++k) {
                        const size_t row = static_cast<size_t>((l * S + b) * N + tc.winning_path[static_cast<size_t>(k)]);
                        std::memcpy(pq.data() + static_cast<size_t>(k) * kGdnQkvzDim,
                                    h_qkvz.data() + row * kGdnQkvzDim, kGdnQkvzDim * sizeof(float));
                        std::memcpy(pb.data() + static_cast<size_t>(k) * 64u,
                                    h_ba.data() + row * 64u, 64u * sizeof(float));
                    }
                    const size_t sid = static_cast<size_t>(h_sids[b]);
                    const size_t cs_off = sid * conv_sess_stride + static_cast<size_t>(l) * conv_layer_stride;
                    const size_t ss_off = sid * ssm_sess_stride  + static_cast<size_t>(l) * ssm_layer_stride;
                    dl_cs.upload(h_cs0_b.data() + cs_off);
                    dl_ss.upload(h_ss0_bf16.data() + ss_off);
                    dl_qkvz.upload(pq.data(), pq.size());
                    dl_ba.upload(pb.data(), pb.size());
                    gdn_verify_step_readonly(
                        dl_qkvz.ptr, dl_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                        dl_cs.ptr, nullptr, dl_ss.ptr,
                        dl_stash.ptr, dl_q.ptr, dl_o.ptr, dl_out.ptr, nullptr, P, kRmsEps);
                    const int32_t na = hn[b];
                    dl_na.upload(&na);
                    gdn_commit_all_layers_device(
                        nullptr, dl_ss.ptr, kSsmElems, dl_cs.ptr, kConvElems,
                        dl_stash.ptr, dl_na.ptr, 1, P);
                    hip_check(hipDeviceSynchronize(), "gdn bf16 linear ref");

                    // 1. Verify 0.0e+00 bit-exact BF16 tree verify for EVERY node against sequential B=1
                    // fused 1-launch FP32 recurrence seeded from the exact dequantized BF16 initial state!
                    std::vector<float> ss0_deq(kSsmElems);
                    for (size_t e = 0; e < kSsmElems; ++e) ss0_deq[e] = bf16_to_f32(h_ss0_bf16[ss_off + e]);
                    std::vector<float> b1_ref(kGdnInnerSize);
                    for (int i = 0; i < N; ++i) {
                        d_ref_cs.upload(h_cs0_b.data() + cs_off);
                        d_ref_ss.upload(ss0_deq.data());
                        for (int32_t u : path_to_node(tc.parent, i)) {
                            const size_t row = static_cast<size_t>((l * S + b) * N + u);
                            d_ref_qkvz.upload(h_qkvz.data() + row * kGdnQkvzDim);
                            d_ref_ba.upload(h_ba.data() + row * 64u);
                            gdn_step_forward(d_ref_qkvz.ptr, d_ref_ba.ptr,
                                             d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                             d_ref_cs.ptr, d_ref_ss.ptr, d_ref_out.ptr,
                                             ref_sc, 1, 1, kRmsEps);
                        }
                        hip_check(hipDeviceSynchronize(), "gdn bf16 deq seq ref");
                        d_ref_out.download(b1_ref.data());
                        const size_t row = static_cast<size_t>((l * S + b) * N + i);
                        std::vector<float> vg(h_out_got.begin() + static_cast<ptrdiff_t>(row * kGdnInnerSize),
                                              h_out_got.begin() + static_cast<ptrdiff_t>((row + 1) * kGdnInnerSize));
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "GDN BF16 tree vs deq B=1 (l=%d b=%d i=%d)", l, b, i);
                        check_bit_exact_f32(b1_ref, vg, lbl);
                    }
                    // 2. Check closeness vs legacy gdn_verify_step_readonly (kv_part FMA order differs slightly).
                    std::vector<float> ref_po(static_cast<size_t>(P) * kGdnInnerSize);
                    dl_out.download(ref_po.data(), ref_po.size());
                    for (int k = 0; k < P; ++k) {
                        const size_t row = static_cast<size_t>((l * S + b) * N + tc.winning_path[static_cast<size_t>(k)]);
                        std::vector<float> vr(ref_po.begin() + static_cast<ptrdiff_t>(k * kGdnInnerSize),
                                              ref_po.begin() + static_cast<ptrdiff_t>((k + 1) * kGdnInnerSize));
                        std::vector<float> vg(h_out_got.begin() + static_cast<ptrdiff_t>(row * kGdnInnerSize),
                                              h_out_got.begin() + static_cast<ptrdiff_t>((row + 1) * kGdnInnerSize));
                        const auto em = compare_vecs(vr, vg);
                        if (em.max_abs > 5e-6f || em.rel_l2 > 5e-6f) {
                            char buf[160];
                            std::snprintf(buf, sizeof(buf),
                                          "GDN BF16 tree verify vs legacy linear exceeded 5e-6 (l=%d b=%d k=%d max=%.3e rel=%.3e)",
                                          l, b, k, em.max_abs, em.rel_l2);
                            throw std::runtime_error(buf);
                        }
                    }
                    // Verify 100% byte-exact BF16 committed state + conv_state vs linear commit!
                    std::vector<uint16_t> ref_bf16(kSsmElems);
                    std::vector<float> ref_cs(kConvElems);
                    dl_ss.download(ref_bf16.data());
                    dl_cs.download(ref_cs.data());
                    check_bytes_exact(ref_bf16.data(), bf16_chk.data() + ss_off,
                                      kSsmElems * sizeof(uint16_t), "GDN BF16 tree commit ssm");
                    check_bytes_exact(ref_cs.data(), h_cs_got.data() + cs_off,
                                      kConvElems * sizeof(float), "GDN BF16 tree commit conv");
                    // Continue 1 step in BF16 state mode after commit -> 0.0e+00 bit-exact!
                    d_ref_qkvz.upload(h_qkvz.data());
                    d_ref_ba.upload(h_ba.data());
                    gdn_step_forward(d_ref_qkvz.ptr, d_ref_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                     d_cs.ptr + cs_off, nullptr, d_ref_out.ptr,
                                     ref_sc, 1, 1, kRmsEps, nullptr, d_ss_bf16.ptr + ss_off);
                    hip_check(hipDeviceSynchronize(), "gdn bf16 cont got");
                    std::vector<float> cont_got(kGdnInnerSize), cont_ref(kGdnInnerSize);
                    d_ref_out.download(cont_got.data());
                    gdn_step_forward(d_ref_qkvz.ptr, d_ref_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                     dl_cs.ptr, nullptr, d_ref_out.ptr,
                                     ref_sc, 1, 1, kRmsEps, nullptr, dl_ss.ptr);
                    hip_check(hipDeviceSynchronize(), "gdn bf16 cont ref");
                    d_ref_out.download(cont_ref.data());
                    check_bit_exact_f32(cont_ref, cont_got, "GDN BF16 continue out");
                }
            }
        }
    }

    std::printf("  PASS (9 tree shapes incl. N=12 & reuse, PLE hash+conv, GDN FP32+out_q8+BF16, 4-sess HIP Graph, commit+continue: 0.0e+00 bit-exact!)\n");
}

// ============================================================================
// Test (f): D5 f16_fdot2 HC, 1-Barrier HC, SharedExp, Router+SharedExp & GDN out_f16_opt
// ============================================================================

__global__ __launch_bounds__(128)
void test_hc_f16_epilogue_producer_kernel(const float* __restrict__ block_out,
                                          float* __restrict__ res_hc,
                                          const float* __restrict__ inject,
                                          const float* __restrict__ block_out2,
                                          const float* __restrict__ w_norm,
                                          float* __restrict__ partial_rms_sq_out,
                                          __half* __restrict__ y_f16_out) {
    // 64 CTAs x 4 waves (128T): exact geometry of 64-CTA decode GEMV HcF16Epilogue!
    const int cta  = static_cast<int>(blockIdx.x); // 0..63
    const int wave = static_cast<int>(threadIdx.x) >> 5; // 0..3 -> c
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = cta * 32 + lane;
    const float val = block_out[d];
    g4::quant::detail::hc_combine_yf16_epilogue_wave(
        val, d, kHidden, /*b=*/0, cta, wave, lane,
        res_hc, inject, block_out2, w_norm, partial_rms_sq_out, y_f16_out);
}

void make_random_kquant_matrix(std::mt19937& rng,
                               GgmlType dtype,
                               int rows,
                               int cols,
                               float scale_mag,
                               std::vector<uint8_t>& raw,
                               std::vector<float>& deq_f32) {
    if (dtype == GgmlType::Q8_0) {
        make_q8_0_matrix(rng, rows, cols, scale_mag, raw, deq_f32);
        return;
    }
    if (dtype == GgmlType::BF16) {
        std::vector<uint16_t> bf;
        make_bf16_matrix(rng, rows, cols, scale_mag, bf, deq_f32);
        raw.resize(bf.size() * sizeof(uint16_t));
        std::memcpy(raw.data(), bf.data(), raw.size());
        return;
    }
    const size_t row_bytes = ggml_row_bytes(dtype, cols);
    const size_t blk_bytes = static_cast<size_t>(ggml_block_bytes(dtype));
    const int num_sb = cols / 256;
    raw.resize(static_cast<size_t>(rows) * row_bytes);
    deq_f32.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_s8(-16, 16);
    std::uniform_real_distribution<float> d_dist(scale_mag * 0.2f, scale_mag);

    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = raw.data() + static_cast<size_t>(r) * row_bytes;
        for (int sb = 0; sb < num_sb; ++sb) {
            uint8_t* bp = rp + static_cast<size_t>(sb) * blk_bytes;
            for (size_t i = 0; i < blk_bytes; ++i) bp[i] = static_cast<uint8_t>(byte_dist(rng));
            if (dtype == GgmlType::Q6_K) {
                for (int i = 0; i < 16; ++i) {
                    bp[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(sc_s8(rng)));
                }
                const uint16_t d_bits = f32_to_fp16(d_dist(rng) * 0.006f);
                std::memcpy(bp + 208, &d_bits, 2);
            } else if (dtype == GgmlType::Q5_K || dtype == GgmlType::Q4_K) {
                const float d_scale = (dtype == GgmlType::Q5_K) ? 0.004f : 0.008f;
                const uint16_t d_bits    = f32_to_fp16(d_dist(rng) * d_scale);
                const uint16_t dmin_bits = f32_to_fp16(d_dist(rng) * d_scale * 0.5f);
                std::memcpy(bp + 0, &d_bits, 2);
                std::memcpy(bp + 2, &dmin_bits, 2);
            }
        }
        dequant_ggml_row_f32(dtype, rp, deq_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(cols), cols);
    }
}

void cpu_matmul_f64_f16act(const std::vector<float>& x_f32, // [T, K]
                           const std::vector<float>& w_f32, // [M, K]
                           std::vector<float>& y_out,       // [T, M]
                           int T, int M, int K,
                           bool round_x_f16 = true) {
    y_out.assign(static_cast<size_t>(T) * static_cast<size_t>(M), 0.0f);
    std::vector<double> x_eff(static_cast<size_t>(T) * static_cast<size_t>(K));
    for (size_t i = 0; i < x_eff.size(); ++i) {
        x_eff[i] = static_cast<double>(round_x_f16 ? fp16_to_f32(f32_to_fp16(x_f32[i])) : x_f32[i]);
    }
    for (int t = 0; t < T; ++t) {
        const double* xr = x_eff.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
        for (int m = 0; m < M; ++m) {
            const float* wr = w_f32.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += xr[k] * static_cast<double>(wr[k]);
            }
            y_out[static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(m)] = static_cast<float>(acc);
        }
    }
}

void test_d5_f16_hc_shexp_gdn() {
    std::printf("[Test F] D5 f16_fdot2 HC, 1-Barrier HC, SharedExp, Router+SharedExp & GDN out_f16_opt...\n");
    std::mt19937 rng(202605);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    auto check_bit_exact_u16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, const char* lbl) {
        if (a.size() != b.size()) throw std::runtime_error(std::string(lbl) + ": size mismatch");
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) {
                char msg[192];
                std::snprintf(msg, sizeof(msg), "%s: f16 bit mismatch at [%zu] a=0x%04x (%.6g) b=0x%04x (%.6g)",
                              lbl, i, a[i], fp16_to_f32(a[i]), b[i], fp16_to_f32(b[i]));
                throw std::runtime_error(msg);
            }
        }
    };
    auto check_bit_exact_f32 = [](const std::vector<float>& a, const std::vector<float>& b, const char* lbl) {
        if (a.size() != b.size()) throw std::runtime_error(std::string(lbl) + ": size mismatch");
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &a[i], 4);
            std::memcpy(&bb, &b[i], 4);
            if (ba != bb) {
                char msg[192];
                std::snprintf(msg, sizeof(msg), "%s: f32 bit mismatch at [%zu] a=%.9g (0x%08x) b=%.9g (0x%08x) diff=%.3e",
                              lbl, i, a[i], ba, b[i], bb, std::fabs(a[i] - b[i]));
                throw std::runtime_error(msg);
            }
        }
    };
    auto check_f16_matches_f32 = [&](const std::vector<float>& f32, const DevBuf<__half>& d_f16, size_t n, const char* lbl) {
        std::vector<uint16_t> got(n), ref(n);
        hip_check(hipMemcpy(got.data(), d_f16.ptr, n * sizeof(uint16_t), hipMemcpyDeviceToHost), "D2H f16 chk");
        for (size_t i = 0; i < n; ++i) ref[i] = f32_to_fp16(f32[i]);
        check_bit_exact_u16(ref, got, lbl);
    };

    // ------------------------------------------------------------------------
    // F1. Hyper-Connections hc_combine_norm_mix_decode_f16 across all dtypes & B=1..20
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxB = 20;
        std::vector<float> h_res0(size_t(kMaxB) * kHcHidden);
        std::vector<float> h_bo1(size_t(kMaxB) * kHidden);
        std::vector<float> h_bo2(size_t(kMaxB) * kHidden);
        std::vector<float> h_inj0(size_t(kMaxB) * kHcCount);
        std::vector<float> h_wn(kHcHidden);
        for (auto& v : h_res0) v = dist(rng);
        for (auto& v : h_bo1)  v = dist(rng) * 0.4f;
        for (auto& v : h_bo2)  v = dist(rng) * 0.25f;
        for (auto& v : h_inj0) v = dist(rng) * 0.6f;
        for (auto& v : h_wn)   v = 0.8f + 0.3f * dist(rng);

        DevBuf<float> d_bo1(h_bo1.size()), d_bo2(h_bo2.size()), d_wn(h_wn.size());
        d_bo1.upload(h_bo1.data()); d_bo2.upload(h_bo2.data()); d_wn.upload(h_wn.data());
        DevBuf<float> d_xn(size_t(kMaxB) * kHcHidden);
        DevBuf<__half> d_xn_f16(size_t(kMaxB) * kHcHidden);
        DevBuf<float> d_lo_inj(size_t(kMaxB) * kHcDownInjectRows);
        DevBuf<float> d_lo_silu(size_t(kMaxB) * kHcLowRank);
        DevBuf<float> d_gate(size_t(kMaxB) * kHcHidden);
        DevBuf<uint32_t> d_bar(4); d_bar.zero();
        HcMixScratch sc{};
        sc.xn = d_xn.ptr;
        sc.lo_inject = d_lo_inj.ptr;
        sc.lo_silu = d_lo_silu.ptr;
        sc.gate = d_gate.ptr;
        sc.xn_f16 = d_xn_f16.ptr;

        struct HcCombo {
            const char* name;
            GgmlType down_t;
            bool down_soa;
            GgmlType up_t;
            bool up_soa;
        };
        const HcCombo combos[] = {
            {"Q8_0_p+Q8_0_p",   GgmlType::Q8_0, false, GgmlType::Q8_0, false},
            {"Q8_0_s+Q8_0_s",   GgmlType::Q8_0, true,  GgmlType::Q8_0, true},
            {"Q8_0_s+Q6_K_s",   GgmlType::Q8_0, true,  GgmlType::Q6_K, true}, // UD-IQ4_XS combo!
            {"Q6_K_p+Q6_K_p",   GgmlType::Q6_K, false, GgmlType::Q6_K, false},
            {"Q5_K_p+Q5_K_p",   GgmlType::Q5_K, false, GgmlType::Q5_K, false},
            {"Q4_K_p+Q4_K_p",   GgmlType::Q4_K, false, GgmlType::Q4_K, false},
            {"Q8_0_p+BF16",     GgmlType::Q8_0, false, GgmlType::BF16, false},
        };

        float worst_m_err = 0.0f, worst_i_err = 0.0f;
        for (const auto& cb : combos) {
            std::vector<uint8_t> raw_down, raw_up;
            std::vector<float> deq_down, deq_up;
            make_random_kquant_matrix(rng, cb.down_t, kHcDownInjectRows, kHcHidden, 0.03f, raw_down, deq_down);
            make_random_kquant_matrix(rng, cb.up_t,   kHcHidden, kHcLowRank, 0.05f, raw_up, deq_up);

            DevBuf<uint8_t> d_down_p(raw_down.size()), d_up_p(raw_up.size());
            d_down_p.upload(raw_down.data()); d_up_p.upload(raw_up.data());
            DevBuf<uint8_t> d_down_s(cb.down_soa ? raw_down.size() : 1u);
            DevBuf<uint8_t> d_up_s(cb.up_soa ? raw_up.size() : 1u);

            TensorRef down_ref{d_down_p.ptr, cb.down_t, kHcDownInjectRows, kHcHidden, 1, false};
            TensorRef up_ref{d_up_p.ptr, cb.up_t, kHcHidden, kHcLowRank, 1, false};
            if (cb.down_soa) {
                if (cb.down_t == GgmlType::Q8_0) repack_q8_0_to_soa(down_ref, d_down_s.ptr);
                else if (cb.down_t == GgmlType::Q6_K) repack_q6_K_to_soa(down_ref, d_down_s.ptr);
                down_ref.ptr = d_down_s.ptr;
                down_ref.is_soa = true;
            }
            if (cb.up_soa) {
                if (cb.up_t == GgmlType::Q8_0) repack_q8_0_to_soa(up_ref, d_up_s.ptr);
                else if (cb.up_t == GgmlType::Q6_K) repack_q6_K_to_soa(up_ref, d_up_s.ptr);
                up_ref.ptr = d_up_s.ptr;
                up_ref.is_soa = true;
            }
            hip_check(hipDeviceSynchronize(), "hc f16 repack");

            if (!hc_is_f16_supported(down_ref, up_ref)) {
                throw std::runtime_error(std::string("hc_is_f16_supported returned false for ") + cb.name);
            }

            // Compute FP64 CPU reference for all kMaxB tokens (dual-residual combine -> RMSNorm -> f16_fdot2 HC)!
            std::vector<float> ref_res(h_res0), ref_xn(size_t(kMaxB) * kHcHidden);
            for (int t = 0; t < kMaxB; ++t) {
                for (int c = 0; c < kHcCount; ++c) {
                    const float w = 2.0f * cpu_sigmoid(h_inj0[t * kHcCount + c]);
                    const size_t off = (size_t(t) * kHcCount + c) * kHidden;
                    for (int d = 0; d < kHidden; ++d) {
                        ref_res[off + d] += (h_bo1[t * kHidden + d] + h_bo2[t * kHidden + d]) * w;
                    }
                    cpu_rmsnorm(ref_res.data() + off, h_wn.data() + size_t(c) * kHidden,
                                ref_xn.data() + off, kHidden, kRmsEps);
                }
            }
            std::vector<float> ref_li;
            cpu_matmul_f64_f16act(ref_xn, deq_down, ref_li, kMaxB, kHcDownInjectRows, kHcHidden, /*round_x_f16=*/true);
            std::vector<float> ref_lo_silu(size_t(kMaxB) * kHcLowRank), ref_inj(size_t(kMaxB) * kHcCount);
            for (int t = 0; t < kMaxB; ++t) {
                for (int r = 0; r < kHcLowRank; ++r) ref_lo_silu[t * kHcLowRank + r] = cpu_silu(0.25f * ref_li[t * kHcDownInjectRows + r]);
                for (int c = 0; c < kHcCount; ++c)   ref_inj[t * kHcCount + c]      = 0.25f * ref_li[t * kHcDownInjectRows + kHcLowRank + c];
            }
            std::vector<float> ref_gate;
            cpu_matmul_f64_f16act(ref_lo_silu, deq_up, ref_gate, kMaxB, kHcHidden, kHcLowRank,
                                  /*round_x_f16=*/(cb.up_t != GgmlType::BF16));
            std::vector<float> ref_mixed(size_t(kMaxB) * kHidden);
            for (int t = 0; t < kMaxB; ++t) {
                for (int d = 0; d < kHidden; ++d) {
                    double s = 0.0;
                    for (int c = 0; c < kHcCount; ++c) {
                        const size_t idx = (size_t(t) * kHcCount + c) * kHidden + d;
                        s += static_cast<double>(ref_xn[idx]) * static_cast<double>(cpu_sigmoid(ref_gate[idx]));
                    }
                    ref_mixed[t * kHidden + d] = static_cast<float>(0.25 * s);
                }
            }

            // Collect exact B=1 baseline outputs for every token t in 0..kMaxB-1!
            DevBuf<float> d_res(size_t(kMaxB) * kHcHidden), d_inj_in(size_t(kMaxB) * kHcCount);
            DevBuf<float> d_mix(size_t(kMaxB) * kHidden), d_inj_out(size_t(kMaxB) * kHcCount);
            DevBuf<__half> d_mix_f16(size_t(kMaxB) * kHidden);

            std::vector<float> b1_res(size_t(kMaxB) * kHcHidden), b1_mix(size_t(kMaxB) * kHidden), b1_inj(size_t(kMaxB) * kHcCount);
            for (int t = 0; t < kMaxB; ++t) {
                d_res.upload(h_res0.data() + size_t(t) * kHcHidden, kHcHidden);
                d_inj_in.upload(h_inj0.data() + size_t(t) * kHcCount, kHcCount);
                hc_combine_norm_mix_decode_f16(
                    d_res.ptr, d_bo1.ptr + size_t(t) * kHidden, d_bo2.ptr + size_t(t) * kHidden,
                    d_inj_in.ptr, d_wn.ptr, down_ref, up_ref,
                    d_mix.ptr, d_inj_out.ptr, sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank,
                    kRmsEps, nullptr, d_mix_f16.ptr, /*non_temporal=*/true);
                hip_check(hipDeviceSynchronize(), "hc f16 b1");
                d_res.download(b1_res.data() + size_t(t) * kHcHidden, kHcHidden);
                d_mix.download(b1_mix.data() + size_t(t) * kHidden, kHidden);
                d_inj_out.download(b1_inj.data() + size_t(t) * kHcCount, kHcCount);
                if (t == 0) {
                    std::vector<float> m0(b1_mix.begin(), b1_mix.begin() + kHidden);
                    check_f16_matches_f32(m0, d_mix_f16, kHidden, "hc_f16 B=1 mixed_f16_out");
                }
            }

            // Check B=1 vs FP64 CPU ref!
            const auto er_r = compare_vecs(ref_res, b1_res);
            const auto er_m = compare_vecs(ref_mixed, b1_mix);
            const auto er_i = compare_vecs(ref_inj, b1_inj);
            worst_m_err = std::max(worst_m_err, er_m.max_abs);
            worst_i_err = std::max(worst_i_err, er_i.max_abs);
            if (er_r.max_abs > 1e-5f || er_m.max_abs > 1e-4f || er_i.max_abs > 1e-4f) {
                char msg[192];
                std::snprintf(msg, sizeof(msg), "HC f16 %s vs FP64 ref exceeded 1e-4: res=%.2e m=%.2e i=%.2e",
                              cb.name, er_r.max_abs, er_m.max_abs, er_i.max_abs);
                throw std::runtime_error(msg);
            }

            // Check B in {2, 4, 8, 12, 16, 20} for 0.0e+00 bit-exact parity vs B=1 (and NT=0 vs NT=1)!
            const int batch_list[] = {2, 4, 8, 12, 16, 20};
            for (int B : batch_list) {
                if (cb.down_t != GgmlType::Q8_0 && cb.up_t != GgmlType::Q6_K && (B == 2 || B == 12 || B == 20)) continue;
                for (bool nt : {false, true}) {
                    d_res.upload(h_res0.data(), size_t(B) * kHcHidden);
                    d_inj_in.upload(h_inj0.data(), size_t(B) * kHcCount);
                    hc_combine_norm_mix_decode_f16(
                        d_res.ptr, d_bo1.ptr, d_bo2.ptr, d_inj_in.ptr, d_wn.ptr,
                        down_ref, up_ref, d_mix.ptr, d_inj_out.ptr, sc, d_bar.ptr,
                        B, kHcCount, kHidden, kHcLowRank, kRmsEps, nullptr, d_mix_f16.ptr, nt);
                    hip_check(hipDeviceSynchronize(), "hc f16 batch");
                    std::vector<float> gr(size_t(B) * kHcHidden), gm(size_t(B) * kHidden), gi(size_t(B) * kHcCount);
                    d_res.download(gr.data(), gr.size());
                    d_mix.download(gm.data(), gm.size());
                    d_inj_out.download(gi.data(), gi.size());
                    std::vector<float> r1(b1_res.begin(), b1_res.begin() + size_t(B) * kHcHidden);
                    std::vector<float> m1(b1_mix.begin(), b1_mix.begin() + size_t(B) * kHidden);
                    std::vector<float> i1(b1_inj.begin(), b1_inj.begin() + size_t(B) * kHcCount);
                    check_bit_exact_f32(r1, gr, "HC f16 res B=1==B");
                    check_bit_exact_f32(m1, gm, "HC f16 mixed B=1==B");
                    check_bit_exact_f32(i1, gi, "HC f16 inject B=1==B");
                    check_f16_matches_f32(gm, d_mix_f16, size_t(B) * kHidden, "HC f16 mixed_f16_out batch");
                }
            }

            // Test output_hc_mix (inject_out == nullptr, down [256, 8192]) & no-combine (block_out == nullptr) & HIP-Graph 3x replay!
            if (cb.down_t == GgmlType::Q8_0 && cb.down_soa && cb.up_t == GgmlType::Q6_K) {
                TensorRef down_head_ref = down_ref;
                down_head_ref.rows = kHcLowRank;
                // output_hc_mix B=1 & B=8
                for (int B : {1, 8}) {
                    d_res.upload(h_res0.data(), size_t(B) * kHcHidden);
                    d_inj_in.upload(h_inj0.data(), size_t(B) * kHcCount);
                    hc_combine_norm_mix_decode_f16(
                        d_res.ptr, d_bo1.ptr, d_bo2.ptr, d_inj_in.ptr, d_wn.ptr,
                        down_head_ref, up_ref, d_mix.ptr, nullptr, sc, d_bar.ptr,
                        B, kHcCount, kHidden, kHcLowRank, kRmsEps, nullptr, d_mix_f16.ptr, true);
                    hip_check(hipDeviceSynchronize(), "hc f16 output_hc");
                    std::vector<float> gm(size_t(B) * kHidden);
                    d_mix.download(gm.data(), gm.size());
                    std::vector<float> m1(b1_mix.begin(), b1_mix.begin() + size_t(B) * kHidden);
                    check_bit_exact_f32(m1, gm, "HC f16 output_hc_mix B=1==B");
                }
                // HIP-Graph 3x replay for B=1 and B=4 (verifies self-resetting grid_bar!)
                hipStream_t gst = nullptr;
                hip_check(hipStreamCreate(&gst), "hc f16 graph st");
                for (int B : {1, 4}) {
                    hipGraph_t gr = nullptr;
                    hipGraphExec_t ge = nullptr;
                    hip_check(hipStreamBeginCapture(gst, hipStreamCaptureModeGlobal), "hc f16 cap beg");
                    hc_combine_norm_mix_decode_f16(
                        d_res.ptr, d_bo1.ptr, d_bo2.ptr, d_inj_in.ptr, d_wn.ptr,
                        down_ref, up_ref, d_mix.ptr, d_inj_out.ptr, sc, d_bar.ptr,
                        B, kHcCount, kHidden, kHcLowRank, kRmsEps, gst, d_mix_f16.ptr, true);
                    hip_check(hipStreamEndCapture(gst, &gr), "hc f16 cap end");
                    hip_check(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "hc f16 cap inst");
                    hip_check(hipGraphDestroy(gr), "hc f16 cap dst");
                    for (int rep = 0; rep < 3; ++rep) {
                        d_res.upload(h_res0.data(), size_t(B) * kHcHidden);
                        d_inj_in.upload(h_inj0.data(), size_t(B) * kHcCount);
                        hip_check(hipGraphLaunch(ge, gst), "hc f16 graph launch");
                        hip_check(hipStreamSynchronize(gst), "hc f16 graph sync");
                        std::vector<float> gm(size_t(B) * kHidden), gi(size_t(B) * kHcCount);
                        d_mix.download(gm.data(), gm.size());
                        d_inj_out.download(gi.data(), gi.size());
                        std::vector<float> m1(b1_mix.begin(), b1_mix.begin() + size_t(B) * kHidden);
                        std::vector<float> i1(b1_inj.begin(), b1_inj.begin() + size_t(B) * kHcCount);
                        check_bit_exact_f32(m1, gm, "HC f16 graph replay mixed");
                        check_bit_exact_f32(i1, gi, "HC f16 graph replay inject");
                    }
                    (void)hipGraphExecDestroy(ge);
                }
                (void)hipStreamDestroy(gst);
            }
        }
        std::printf("  [Test F1] hc_combine_norm_mix_decode_f16 (7 combos, B=1..20, B1==B 0.0e+00, NT0==NT1, HIP-Graph 3x): max_m=%.2e max_i=%.2e [PASS]\n",
                    worst_m_err, worst_i_err);

        // --------------------------------------------------------------------
        // F2. hc_mix_from_res_rmssq_decode_f16 (Phase-0-free 1-barrier B=1 HC)
        // --------------------------------------------------------------------
        DevBuf<float> d_rmssq(kHcPartialRmsSqSlots * kHcCount);
        DevBuf<__half> d_yf16(kHcHidden);
        DevBuf<float> d_res1(kHcHidden), d_inj1(kHcCount), d_mix1(kHidden), d_inj1_out(kHcCount);
        DevBuf<__half> d_mix1_f16(kHidden);
        float worst_1b_err = 0.0f;

        const GgmlType dt_1b[] = {GgmlType::Q8_0, GgmlType::Q6_K, GgmlType::Q5_K, GgmlType::Q4_K};
        for (GgmlType dt : dt_1b) {
            std::vector<uint8_t> raw_d, raw_u;
            std::vector<float> deq_d, deq_u;
            make_random_kquant_matrix(rng, dt, kHcDownInjectRows, kHcHidden, 0.03f, raw_d, deq_d);
            make_random_kquant_matrix(rng, dt, kHcHidden, kHcLowRank, 0.05f, raw_u, deq_u);
            DevBuf<uint8_t> dd(raw_d.size()), du(raw_u.size());
            dd.upload(raw_d.data()); du.upload(raw_u.data());
            TensorRef dref{dd.ptr, dt, kHcDownInjectRows, kHcHidden, 1, false};
            TensorRef uref{du.ptr, dt, kHcHidden, kHcLowRank, 1, false};

            // FP64 CPU reference for HcF16Epilogue -> 1-barrier HC (dual-residual!)
            std::vector<float> ref_r(kHcHidden), ref_xn(kHcHidden), ref_y_eff(kHcHidden);
            for (int c = 0; c < kHcCount; ++c) {
                const float w = 2.0f * cpu_sigmoid(h_inj0[c]);
                double sq = 0.0;
                for (int d = 0; d < kHidden; ++d) {
                    const float rv = h_res0[c * kHidden + d] + (h_bo1[d] + h_bo2[d]) * w;
                    ref_r[c * kHidden + d] = rv;
                    sq += double(rv) * double(rv);
                }
                const float inv_rms = 1.0f / std::sqrt(float(sq / double(kHidden)) + kRmsEps);
                for (int d = 0; d < kHidden; ++d) {
                    const float rv = ref_r[c * kHidden + d];
                    const float wn = h_wn[c * kHidden + d];
                    ref_xn[c * kHidden + d] = (rv * inv_rms) * wn;
                    const float y16 = fp16_to_f32(f32_to_fp16(rv * wn));
                    ref_y_eff[c * kHidden + d] = y16 * inv_rms;
                }
            }
            std::vector<float> ref_li, ref_g;
            cpu_matmul_f64_f16act(ref_y_eff, deq_d, ref_li, 1, kHcDownInjectRows, kHcHidden, /*round_x_f16=*/false);
            std::vector<float> ref_ls(kHcLowRank), ref_i(kHcCount);
            for (int r = 0; r < kHcLowRank; ++r) ref_ls[r] = cpu_silu(0.25f * ref_li[r]);
            for (int c = 0; c < kHcCount; ++c)   ref_i[c]  = 0.25f * ref_li[kHcLowRank + c];
            cpu_matmul_f64_f16act(ref_ls, deq_u, ref_g, 1, kHcHidden, kHcLowRank, /*round_x_f16=*/true);
            std::vector<float> ref_m(kHidden);
            for (int d = 0; d < kHidden; ++d) {
                double s = 0.0;
                for (int c = 0; c < kHcCount; ++c) s += double(ref_xn[c * kHidden + d]) * double(cpu_sigmoid(ref_g[c * kHidden + d]));
                ref_m[d] = static_cast<float>(0.25 * s);
            }

            // HIP-Graph 3x replay of producer epilogue -> hc_mix_from_res_rmssq_decode_f16!
            hipStream_t gst = nullptr;
            hip_check(hipStreamCreate(&gst), "hc1b st");
            hipGraph_t gr = nullptr;
            hipGraphExec_t ge = nullptr;
            hip_check(hipStreamBeginCapture(gst, hipStreamCaptureModeGlobal), "hc1b cap beg");
            hipLaunchKernelGGL(test_hc_f16_epilogue_producer_kernel, dim3(64u), dim3(128u), 0, gst,
                               d_bo1.ptr, d_res1.ptr, d_inj1.ptr, d_bo2.ptr, d_wn.ptr, d_rmssq.ptr, d_yf16.ptr);
            hc_mix_from_res_rmssq_decode_f16(
                d_res1.ptr, d_rmssq.ptr, d_yf16.ptr, d_wn.ptr, dref, uref,
                d_mix1.ptr, d_inj1_out.ptr, sc, d_bar.ptr, 1, kHcCount, kHidden, kHcLowRank,
                kRmsEps, gst, d_mix1_f16.ptr, /*non_temporal=*/true);
            hip_check(hipStreamEndCapture(gst, &gr), "hc1b cap end");
            hip_check(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "hc1b cap inst");
            hip_check(hipGraphDestroy(gr), "hc1b cap dst");

            for (int rep = 0; rep < 3; ++rep) {
                d_res1.upload(h_res0.data(), kHcHidden);
                d_inj1.upload(h_inj0.data(), kHcCount);
                hip_check(hipGraphLaunch(ge, gst), "hc1b launch");
                hip_check(hipStreamSynchronize(gst), "hc1b sync");
                std::vector<float> gm(kHidden), gi(kHcCount);
                d_mix1.download(gm.data()); d_inj1_out.download(gi.data());
                const auto em = compare_vecs(ref_m, gm);
                const auto ei = compare_vecs(ref_i, gi);
                worst_1b_err = std::max(worst_1b_err, std::max(em.max_abs, ei.max_abs));
                if (em.max_abs > 1e-4f || ei.max_abs > 1e-4f) {
                    char msg[192];
                    std::snprintf(msg, sizeof(msg), "hc_mix_from_res_rmssq_decode_f16 %s exceeded 1e-4: m=%.2e i=%.2e",
                                  ggml_type_name(dt), em.max_abs, ei.max_abs);
                    throw std::runtime_error(msg);
                }
                check_f16_matches_f32(gm, d_mix1_f16, kHidden, "hc_1bar_f16 mixed_f16_out");
            }
            (void)hipGraphExecDestroy(ge);
            (void)hipStreamDestroy(gst);

            // Also verify fallback path (grid_bar == nullptr) produces < 1e-4 vs ref!
            if (dt == GgmlType::Q8_0) {
                d_res1.upload(ref_r.data(), kHcHidden);
                hc_mix_from_res_rmssq_decode_f16(
                    d_res1.ptr, d_rmssq.ptr, d_yf16.ptr, d_wn.ptr, dref, uref,
                    d_mix1.ptr, d_inj1_out.ptr, sc, /*grid_bar=*/nullptr, 1, kHcCount, kHidden, kHcLowRank,
                    kRmsEps, nullptr, d_mix1_f16.ptr, false);
                hip_check(hipDeviceSynchronize(), "hc1b fallback sync");
                std::vector<float> gm(kHidden);
                d_mix1.download(gm.data());
                if (compare_vecs(ref_m, gm).max_abs > 1e-3f) {
                    throw std::runtime_error("hc_mix_from_res_rmssq_decode_f16 fallback exceeded tolerance");
                }
            }
        }
        std::printf("  [Test F2] hc_mix_from_res_rmssq_decode_f16 (Q8_0/Q6_K/Q5_K/Q4_K, HIP-Graph 3x, fallback): max_err=%.2e [PASS]\n",
                    worst_1b_err);
    }

    // ------------------------------------------------------------------------
    // F3. Shared Expert (shared_expert_decode_fused_f16) & Fused Router+SharedExp (moe_router_and_shexp_decode_f16)
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxB = 20;
        std::vector<float> h_x(size_t(kMaxB) * kHidden);
        std::vector<uint16_t> h_x16(size_t(kMaxB) * kHidden);
        std::vector<float> h_wginp(kHidden);
        std::vector<float> h_wrtr(size_t(kMoeNumExperts) * kHidden);
        std::vector<float> h_res0(size_t(kMaxB) * kHidden);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = dist(rng);
            h_x16[i] = f32_to_fp16(h_x[i]);
        }
        for (auto& v : h_wginp) v = dist(rng) * 0.05f;
        for (auto& v : h_wrtr)  v = dist(rng) * 0.05f;
        for (auto& v : h_res0)  v = dist(rng) * 0.3f;

        DevBuf<float> d_x(h_x.size()), d_wginp(h_wginp.size()), d_wrtr(h_wrtr.size());
        DevBuf<__half> d_x16(h_x16.size());
        d_x.upload(h_x.data()); d_wginp.upload(h_wginp.data()); d_wrtr.upload(h_wrtr.data());
        hip_check(hipMemcpy(d_x16.ptr, h_x16.data(), h_x16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "H2D x16");

        DevBuf<float> d_gsc(kMaxB), d_out(size_t(kMaxB) * kHidden), d_rlog(size_t(kMaxB) * kMoeNumExperts);
        DevBuf<__half> d_hid16(size_t(kMaxB) * kSharedIntermediate);
        DevBuf<int32_t> d_tids(size_t(kMaxB) * kMoeTopK), d_tids_ref(size_t(kMaxB) * kMoeTopK);
        DevBuf<float> d_twts(size_t(kMaxB) * kMoeTopK), d_twts_ref(size_t(kMaxB) * kMoeTopK);
        DevBuf<uint32_t> d_bar(4), d_cnt(kMaxB);
        d_bar.zero(); d_cnt.zero();

        struct ShexpCombo {
            const char* name;
            GgmlType dt_gu;
            bool soa_gu;
            GgmlType dt_dn;
            bool soa_dn;
        };
        const ShexpCombo combos[] = {
            {"Q8_0_p",       GgmlType::Q8_0, false, GgmlType::Q8_0, false},
            {"Q8_0_s",       GgmlType::Q8_0, true,  GgmlType::Q8_0, true},
            {"Q8_0_s+Q6_K_s",GgmlType::Q8_0, true,  GgmlType::Q6_K, true},
            {"Q6_K_p",       GgmlType::Q6_K, false, GgmlType::Q6_K, false},
            {"Q5_K_p",       GgmlType::Q5_K, false, GgmlType::Q5_K, false},
            {"Q4_K_p",       GgmlType::Q4_K, false, GgmlType::Q4_K, false},
        };

        float worst_se_err = 0.0f;
        for (const auto& cb : combos) {
            std::vector<uint8_t> rg, ru, rd;
            std::vector<float> dg, du, dd;
            make_random_kquant_matrix(rng, cb.dt_gu, kSharedIntermediate, kHidden, 0.04f, rg, dg);
            make_random_kquant_matrix(rng, cb.dt_gu, kSharedIntermediate, kHidden, 0.04f, ru, du);
            make_random_kquant_matrix(rng, cb.dt_dn, kHidden, kSharedIntermediate, 0.04f, rd, dd);

            DevBuf<uint8_t> d_gp(rg.size()), d_up(ru.size()), d_dp(rd.size());
            d_gp.upload(rg.data()); d_up.upload(ru.data()); d_dp.upload(rd.data());
            DevBuf<uint8_t> d_gs(cb.soa_gu ? rg.size() : 1u), d_us(cb.soa_gu ? ru.size() : 1u), d_ds(cb.soa_dn ? rd.size() : 1u);
            TensorRef wg{d_gp.ptr, cb.dt_gu, kSharedIntermediate, kHidden, 1, false};
            TensorRef wu{d_up.ptr, cb.dt_gu, kSharedIntermediate, kHidden, 1, false};
            TensorRef wd{d_dp.ptr, cb.dt_dn, kHidden, kSharedIntermediate, 1, false};
            if (cb.soa_gu) {
                if (cb.dt_gu == GgmlType::Q8_0) { repack_q8_0_to_soa(wg, d_gs.ptr); repack_q8_0_to_soa(wu, d_us.ptr); }
                else if (cb.dt_gu == GgmlType::Q6_K) { repack_q6_K_to_soa(wg, d_gs.ptr); repack_q6_K_to_soa(wu, d_us.ptr); }
                wg.ptr = d_gs.ptr; wg.is_soa = true;
                wu.ptr = d_us.ptr; wu.is_soa = true;
            }
            if (cb.soa_dn) {
                if (cb.dt_dn == GgmlType::Q8_0) repack_q8_0_to_soa(wd, d_ds.ptr);
                else if (cb.dt_dn == GgmlType::Q6_K) repack_q6_K_to_soa(wd, d_ds.ptr);
                wd.ptr = d_ds.ptr; wd.is_soa = true;
            }
            hip_check(hipDeviceSynchronize(), "shexp f16 repack");

            // FP64 CPU reference for SharedExp f16_fdot2
            std::vector<float> ref_g, ref_u, ref_h(size_t(kMaxB) * kSharedIntermediate), ref_dn, ref_out(size_t(kMaxB) * kHidden);
            cpu_matmul_f64_f16act(h_x, dg, ref_g, kMaxB, kSharedIntermediate, kHidden, true);
            cpu_matmul_f64_f16act(h_x, du, ref_u, kMaxB, kSharedIntermediate, kHidden, true);
            for (size_t i = 0; i < ref_h.size(); ++i) ref_h[i] = cpu_silu(ref_g[i]) * ref_u[i];
            cpu_matmul_f64_f16act(ref_h, dd, ref_dn, kMaxB, kHidden, kSharedIntermediate, true);
            for (int t = 0; t < kMaxB; ++t) {
                double sc = 0.0;
                for (int d = 0; d < kHidden; ++d) sc += double(h_wginp[d]) * double(h_x[t * kHidden + d]);
                const float gsc = cpu_sigmoid(static_cast<float>(sc));
                for (int d = 0; d < kHidden; ++d) ref_out[t * kHidden + d] = gsc * ref_dn[t * kHidden + d];
            }

            // Collect B=1 baseline outputs for every token t in 0..kMaxB-1!
            std::vector<float> b1_out(size_t(kMaxB) * kHidden);
            for (int t = 0; t < kMaxB; ++t) {
                shared_expert_decode_fused_f16(
                    wg, wu, wd, d_wginp.ptr,
                    d_x.ptr + size_t(t) * kHidden, d_x16.ptr + size_t(t) * kHidden,
                    d_out.ptr, d_gsc.ptr, d_hid16.ptr, 1, nullptr, /*add_residual=*/false, /*non_temporal=*/true);
                hip_check(hipDeviceSynchronize(), "shexp f16 b1");
                d_out.download(b1_out.data() + size_t(t) * kHidden, kHidden);
            }
            const auto ese = compare_vecs(ref_out, b1_out);
            worst_se_err = std::max(worst_se_err, ese.max_abs);
            if (ese.max_abs > 1e-4f) {
                char msg[192];
                std::snprintf(msg, sizeof(msg), "shared_expert_decode_fused_f16 %s vs FP64 exceeded 1e-4: max=%.2e",
                              cb.name, ese.max_abs);
                throw std::runtime_error(msg);
            }

            // Check B in {2, 4, 8, 12, 16, 20}: B=1 == B bit-exact, x_f16 == nullptr bit-exact, add_residual, NT!
            for (int B : {2, 4, 8, 12, 16, 20}) {
                if (cb.dt_gu != GgmlType::Q8_0 && (B == 2 || B == 12 || B == 20)) continue;
                for (bool use_pre_f16 : {true, false}) {
                    for (bool nt : {false, true}) {
                        shared_expert_decode_fused_f16(
                            wg, wu, wd, d_wginp.ptr, d_x.ptr, use_pre_f16 ? d_x16.ptr : nullptr,
                            d_out.ptr, d_gsc.ptr, d_hid16.ptr, B, nullptr, false, nt);
                        hip_check(hipDeviceSynchronize(), "shexp f16 batch");
                        std::vector<float> got(size_t(B) * kHidden);
                        d_out.download(got.data(), got.size());
                        std::vector<float> ref_b(b1_out.begin(), b1_out.begin() + size_t(B) * kHidden);
                        check_bit_exact_f32(ref_b, got, "shexp_f16 B=1==B");
                    }
                }
                // Check add_residual = true
                if (B == 4 || B == 16) {
                    d_out.upload(h_res0.data(), size_t(B) * kHidden);
                    shared_expert_decode_fused_f16(
                        wg, wu, wd, d_wginp.ptr, d_x.ptr, d_x16.ptr,
                        d_out.ptr, d_gsc.ptr, d_hid16.ptr, B, nullptr, /*add_residual=*/true, true);
                    hip_check(hipDeviceSynchronize(), "shexp f16 add_res");
                    std::vector<float> got(size_t(B) * kHidden), exp_add(size_t(B) * kHidden);
                    d_out.download(got.data(), got.size());
                    for (size_t i = 0; i < exp_add.size(); ++i) exp_add[i] = h_res0[i] + b1_out[i];
                    const auto eadd = compare_vecs(exp_add, got);
                    if (eadd.rel_l2 > 1e-6f || eadd.max_abs > 1e-4f) {
                        char msg[192];
                        std::snprintf(msg, sizeof(msg), "shexp_f16 add_residual mismatch (%s B=%d max=%.3e rel=%.3e)",
                                      cb.name, B, eadd.max_abs, eadd.rel_l2);
                        throw std::runtime_error(msg);
                    }
                }
            }

            // Check moe_router_and_shexp_decode_f16 across B in {1, 2, 4, 8, 12, 16} + HIP-Graph 3x replay!
            for (int B : {1, 2, 4, 8, 12, 16}) {
                if (cb.dt_gu != GgmlType::Q8_0 && (B == 2 || B == 12)) continue;
                moe_router_f32_fused_decode(d_wrtr.ptr, d_x.ptr, d_tids_ref.ptr, d_twts_ref.ptr,
                                            d_rlog.ptr, B, kMoeNumExperts, kHidden, kMoeTopK, nullptr, d_cnt.ptr, true);
                moe_router_and_shexp_decode_f16(
                    d_wrtr.ptr, wg, wu, wd, d_wginp.ptr, d_x.ptr, d_x16.ptr,
                    d_rlog.ptr, d_tids.ptr, d_twts.ptr, d_gsc.ptr, d_hid16.ptr,
                    d_out.ptr, d_bar.ptr, d_cnt.ptr, nullptr, true, B);
                hip_check(hipDeviceSynchronize(), "rtr+shexp f16");
                std::vector<float> go(size_t(B) * kHidden), gw(size_t(B) * kMoeTopK), gwr(size_t(B) * kMoeTopK);
                std::vector<int32_t> gi(size_t(B) * kMoeTopK), gir(size_t(B) * kMoeTopK);
                d_out.download(go.data(), go.size());
                d_twts.download(gw.data(), gw.size()); d_twts_ref.download(gwr.data(), gwr.size());
                d_tids.download(gi.data(), gi.size()); d_tids_ref.download(gir.data(), gir.size());
                std::vector<float> ref_b(b1_out.begin(), b1_out.begin() + size_t(B) * kHidden);
                check_bit_exact_f32(ref_b, go, "rtr+shexp_f16 shexp_out B=1==B");
                check_bit_exact_f32(gwr, gw, "rtr+shexp_f16 router top_weights exact FP32");
                if (gi != gir) throw std::runtime_error("rtr+shexp_f16 router top_ids mismatch");
            }

            if (cb.soa_gu && cb.dt_dn == GgmlType::Q6_K) {
                hipStream_t gst = nullptr;
                hip_check(hipStreamCreate(&gst), "rtr+se graph st");
                for (int B : {1, 4}) {
                    hipGraph_t gr = nullptr;
                    hipGraphExec_t ge = nullptr;
                    hip_check(hipStreamBeginCapture(gst, hipStreamCaptureModeGlobal), "rtr+se cap beg");
                    moe_router_and_shexp_decode_f16(
                        d_wrtr.ptr, wg, wu, wd, d_wginp.ptr, d_x.ptr, d_x16.ptr,
                        d_rlog.ptr, d_tids.ptr, d_twts.ptr, d_gsc.ptr, d_hid16.ptr,
                        d_out.ptr, d_bar.ptr, d_cnt.ptr, gst, true, B);
                    hip_check(hipStreamEndCapture(gst, &gr), "rtr+se cap end");
                    hip_check(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "rtr+se cap inst");
                    hip_check(hipGraphDestroy(gr), "rtr+se cap dst");
                    for (int rep = 0; rep < 3; ++rep) {
                        hip_check(hipGraphLaunch(ge, gst), "rtr+se launch");
                        hip_check(hipStreamSynchronize(gst), "rtr+se sync");
                        std::vector<float> go(size_t(B) * kHidden);
                        d_out.download(go.data(), go.size());
                        std::vector<float> ref_b(b1_out.begin(), b1_out.begin() + size_t(B) * kHidden);
                        check_bit_exact_f32(ref_b, go, "rtr+shexp_f16 graph replay");
                    }
                    (void)hipGraphExecDestroy(ge);
                }
                (void)hipStreamDestroy(gst);
            }
        }
        std::printf("  [Test F3] shared_expert_decode_fused_f16 & moe_router_and_shexp_decode_f16 (6 combos, B=1..20, B1==B 0.0e+00, HIP-Graph 3x): max_err=%.2e [PASS]\n",
                    worst_se_err);
    }

    // ------------------------------------------------------------------------
    // F4. GDN Optional __half* out_f16_opt Epilogue across ALL 5 GDN entry points
    // ------------------------------------------------------------------------
    {
        constexpr int S = 3, N = 4, kConvElems = 3 * kGdnConvChannels, kSsmElems = 32 * 128 * 128;
        std::vector<float> h_cw(kGdnConvChannels * 4), h_sa(32), h_sb(32), h_sn(128);
        for (auto& v : h_cw) v = dist(rng) * 0.35f;
        for (int h = 0; h < 32; ++h) { h_sa[h] = -std::exp(-2.0f + 0.05f * h); h_sb[h] = -0.3f + 0.03f * h; }
        for (auto& v : h_sn) v = 0.9f + 0.2f * dist(rng);

        std::vector<float> h_qkvz(size_t(S * N) * kGdnQkvzDim), h_ba(size_t(S * N) * 64);
        std::vector<float> h_cs0(size_t(4) * kConvElems), h_ss0(size_t(4) * kSsmElems);
        std::vector<uint16_t> h_ss0_bf16(size_t(4) * kSsmElems);
        for (auto& v : h_qkvz) v = dist(rng);
        for (auto& v : h_ba)   v = dist(rng) * 0.5f;
        for (auto& v : h_cs0)  v = dist(rng) * 0.25f;
        for (size_t i = 0; i < h_ss0.size(); ++i) {
            h_ss0[i] = dist(rng) * 0.1f;
            h_ss0_bf16[i] = host_f32_to_bf16_rne(h_ss0[i]);
        }

        DevBuf<float> d_cw(h_cw.size()), d_sa(32), d_sb(32), d_sn(128);
        d_cw.upload(h_cw.data()); d_sa.upload(h_sa.data()); d_sb.upload(h_sb.data()); d_sn.upload(h_sn.data());
        DevBuf<float> d_qkvz(h_qkvz.size()), d_ba(h_ba.size());
        d_qkvz.upload(h_qkvz.data()); d_ba.upload(h_ba.data());
        DevBuf<float> d_cs(h_cs0.size()), d_ss(h_ss0.size());
        DevBuf<uint16_t> d_ss_bf16(h_ss0_bf16.size());
        DevBuf<float> d_q(size_t(S * N) * 16 * 128), d_k(size_t(S * N) * 16 * 128), d_v(size_t(S * N) * 32 * 128);
        DevBuf<float> d_b(size_t(S * N) * 32), d_g(size_t(S * N) * 32), d_o(size_t(S * N) * 32 * 128);
        DevBuf<float> d_hsq(size_t(S) * 32 * 8); d_hsq.zero();
        DevBuf<uint32_t> d_hdn(size_t(S) * 32), d_qkdn(size_t(S) * 16); d_hdn.zero(); d_qkdn.zero();
        DevBuf<float> d_out(size_t(S * N) * kGdnInnerSize), d_out_ref(size_t(S * N) * kGdnInnerSize);
        DevBuf<__half> d_out_f16(size_t(S * N) * kGdnInnerSize);

        // 4a. gdn_step_forward: 1-launch, 2-kernel, 3-launch, FP32 & BF16 state, T=1 & T=4!
        for (int mode = 0; mode < 3; ++mode) {
            for (bool bf16 : {false, true}) {
                const int T_cur = (mode == 2) ? N : 1;
                const int n_seq_cur = 2;
                const size_t n_out = size_t(n_seq_cur * T_cur) * kGdnInnerSize;
                GdnStepScratch sc_g{d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_g.ptr, d_o.ptr,
                                    (mode < 2) ? d_hsq.ptr : nullptr,
                                    (mode < 2) ? d_hdn.ptr : nullptr,
                                    nullptr,
                                    (mode == 0) ? d_qkdn.ptr : nullptr};
                d_cs.upload(h_cs0.data()); d_ss.upload(h_ss0.data()); d_ss_bf16.upload(h_ss0_bf16.data());
                gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                 d_cs.ptr, bf16 ? nullptr : d_ss.ptr, d_out_ref.ptr, sc_g,
                                 n_seq_cur, T_cur, kRmsEps, nullptr, bf16 ? d_ss_bf16.ptr : nullptr, nullptr);
                d_cs.upload(h_cs0.data()); d_ss.upload(h_ss0.data()); d_ss_bf16.upload(h_ss0_bf16.data());
                d_out_f16.zero();
                gdn_step_forward(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                 d_cs.ptr, bf16 ? nullptr : d_ss.ptr, d_out.ptr, sc_g,
                                 n_seq_cur, T_cur, kRmsEps, nullptr, bf16 ? d_ss_bf16.ptr : nullptr, d_out_f16.ptr);
                hip_check(hipDeviceSynchronize(), "gdn step out_f16");
                std::vector<float> o_ref(n_out), o_got(n_out);
                d_out_ref.download(o_ref.data(), n_out); d_out.download(o_got.data(), n_out);
                check_bit_exact_f32(o_ref, o_got, "gdn_step_forward out_f32 untouched");
                check_f16_matches_f32(o_got, d_out_f16, n_out, "gdn_step_forward out_f16_opt");
            }
        }

        // 4b. gdn_step_forward_batch_sessions (FP32 & BF16 state, n_seqs=3, shuffled d_sess_ids)
        {
            const std::vector<uint32_t> h_sids = {2u, 0u, 3u};
            DevBuf<uint32_t> d_sids(S); d_sids.upload(h_sids.data());
            GdnStepScratch sc_b{d_q.ptr, d_k.ptr, d_v.ptr, d_b.ptr, d_g.ptr, d_o.ptr,
                                d_hsq.ptr, d_hdn.ptr, nullptr, d_qkdn.ptr};
            for (bool bf16 : {false, true}) {
                d_cs.upload(h_cs0.data()); d_ss.upload(h_ss0.data()); d_ss_bf16.upload(h_ss0_bf16.data());
                gdn_step_forward_batch_sessions(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                                d_cs.ptr, kConvElems, bf16 ? nullptr : d_ss.ptr,
                                                bf16 ? d_ss_bf16.ptr : nullptr, kSsmElems, d_sids.ptr,
                                                d_out_ref.ptr, sc_b, S, kRmsEps, nullptr, nullptr);
                d_cs.upload(h_cs0.data()); d_ss.upload(h_ss0.data()); d_ss_bf16.upload(h_ss0_bf16.data());
                d_out_f16.zero();
                gdn_step_forward_batch_sessions(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                                d_cs.ptr, kConvElems, bf16 ? nullptr : d_ss.ptr,
                                                bf16 ? d_ss_bf16.ptr : nullptr, kSsmElems, d_sids.ptr,
                                                d_out.ptr, sc_b, S, kRmsEps, nullptr, d_out_f16.ptr);
                hip_check(hipDeviceSynchronize(), "gdn batch_sess out_f16");
                const size_t n_out = size_t(S) * kGdnInnerSize;
                std::vector<float> o_ref(n_out), o_got(n_out);
                d_out_ref.download(o_ref.data(), n_out); d_out.download(o_got.data(), n_out);
                check_bit_exact_f32(o_ref, o_got, "gdn_step_forward_batch_sessions out_f32");
                check_f16_matches_f32(o_got, d_out_f16, n_out, "gdn_step_forward_batch_sessions out_f16_opt");
            }
        }

        // 4c. gdn_verify_step_readonly, gdn_verify_step_readonly_batch_sessions, gdn_verify_step_readonly_tree
        {
            DevBuf<float> d_stash(gdn_verify_layer_stash_floats(S * N));
            DevBuf<float> d_bscratch(gdn_verify_tree_branch_scratch_floats(S, 3));
            const std::vector<uint32_t> h_sids = {2u, 0u, 3u};
            DevBuf<uint32_t> d_sids(S); d_sids.upload(h_sids.data());
            const std::vector<int32_t> h_par = {-1, 0, 0, 1,  -1, 0, 1, 2,  -1, 0, 1, 0};
            DevBuf<int32_t> d_par(h_par.size()); d_par.upload(h_par.data());
            d_cs.upload(h_cs0.data()); d_ss.upload(h_ss0.data()); d_ss_bf16.upload(h_ss0_bf16.data());

            // Single-session verify_step_readonly
            d_out_f16.zero();
            gdn_verify_step_readonly(d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                                     d_cs.ptr, d_ss.ptr, nullptr, d_stash.ptr, d_q.ptr, d_o.ptr,
                                     d_out.ptr, nullptr, N, kRmsEps, nullptr, d_out_f16.ptr);
            hip_check(hipDeviceSynchronize(), "gdn verify_ro out_f16");
            std::vector<float> vo(size_t(N) * kGdnInnerSize);
            d_out.download(vo.data(), vo.size());
            check_f16_matches_f32(vo, d_out_f16, vo.size(), "gdn_verify_step_readonly out_f16_opt");

            // Batch-sessions verify_step_readonly_batch_sessions
            d_out_f16.zero();
            gdn_verify_step_readonly_batch_sessions(
                d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                d_cs.ptr, kConvElems, nullptr, d_ss_bf16.ptr, kSsmElems, d_sids.ptr,
                d_stash.ptr, S * N, d_q.ptr, d_o.ptr, d_out.ptr, nullptr, S, N, kRmsEps, nullptr, d_out_f16.ptr);
            hip_check(hipDeviceSynchronize(), "gdn verify_ro_batch out_f16");
            std::vector<float> vob(size_t(S * N) * kGdnInnerSize);
            d_out.download(vob.data(), vob.size());
            check_f16_matches_f32(vob, d_out_f16, vob.size(), "gdn_verify_step_readonly_batch_sessions out_f16_opt");

            // Tree verify_step_readonly_tree
            d_out_f16.zero();
            gdn_verify_step_readonly_tree(
                d_qkvz.ptr, d_ba.ptr, d_cw.ptr, d_sa.ptr, d_sb.ptr, d_sn.ptr,
                d_cs.ptr, kConvElems, d_ss.ptr, nullptr, kSsmElems, d_sids.ptr,
                d_par.ptr, nullptr, nullptr, N, d_bscratch.ptr, 3,
                d_stash.ptr, S * N, d_q.ptr, d_o.ptr, d_out.ptr, nullptr, S, N, kRmsEps, nullptr, d_out_f16.ptr);
            hip_check(hipDeviceSynchronize(), "gdn verify_ro_tree out_f16");
            d_out.download(vob.data(), vob.size());
            check_f16_matches_f32(vob, d_out_f16, vob.size(), "gdn_verify_step_readonly_tree out_f16_opt");
        }
        std::printf("  [Test F4] GDN out_f16_opt (step_forward 1L/2K/3L, batch_sessions, verify_ro, verify_ro_batch, verify_ro_tree): BIT_EXACT [PASS]\n");
    }
}

void bench_d5_f16_vs_q8_0() {
    std::printf("[Bench D5] 5-trial graphed hipEvent timing: f16_fdot2 vs q8_1_dp4a (Q8_0 SoA, B in {1,2,4,8,16})...\n");
    std::mt19937 rng(7777);
    constexpr int kMaxB = 16;
    constexpr int kColdHC = 32;   // 32 * ~4.5 MiB = ~144 MiB > 96 MiB MALL -> DRAM-cold!
    constexpr int kColdSE = 40;   // 40 * ~3.2 MiB = ~128 MiB > 96 MiB MALL -> DRAM-cold!

    std::vector<uint8_t> raw_hd, raw_hu, raw_sg, raw_su, raw_sd;
    std::vector<float> tmp;
    make_q8_0_matrix(rng, kHcDownInjectRows, kHcHidden, 0.03f, raw_hd, tmp);
    make_q8_0_matrix(rng, kHcHidden, kHcLowRank, 0.05f, raw_hu, tmp);
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, raw_sg, tmp);
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, raw_su, tmp);
    make_q8_0_matrix(rng, kHidden, kSharedIntermediate, 0.04f, raw_sd, tmp);

    DevBuf<uint8_t> d_hd_p(raw_hd.size()), d_hu_p(raw_hu.size());
    d_hd_p.upload(raw_hd.data()); d_hu_p.upload(raw_hu.data());
    DevBuf<uint8_t> d_hd_s(raw_hd.size()), d_hu_s(raw_hu.size());
    repack_q8_0_to_soa(TensorRef{d_hd_p.ptr, GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1}, d_hd_s.ptr);
    repack_q8_0_to_soa(TensorRef{d_hu_p.ptr, GgmlType::Q8_0, kHcHidden, kHcLowRank, 1}, d_hu_s.ptr);

    DevBuf<uint8_t> d_sg_p(raw_sg.size()), d_su_p(raw_su.size()), d_sd_p(raw_sd.size());
    d_sg_p.upload(raw_sg.data()); d_su_p.upload(raw_su.data()); d_sd_p.upload(raw_sd.data());
    DevBuf<uint8_t> d_sg_s(raw_sg.size()), d_su_s(raw_su.size()), d_sd_s(raw_sd.size());
    repack_q8_0_to_soa(TensorRef{d_sg_p.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1}, d_sg_s.ptr);
    repack_q8_0_to_soa(TensorRef{d_su_p.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1}, d_su_s.ptr);
    repack_q8_0_to_soa(TensorRef{d_sd_p.ptr, GgmlType::Q8_0, kHidden, kSharedIntermediate, 1}, d_sd_s.ptr);

    // Cold-DRAM rings (> 96 MiB Infinity Cache)
    DevBuf<uint8_t> d_hd_ring(raw_hd.size() * kColdHC), d_hu_ring(raw_hu.size() * kColdHC);
    DevBuf<uint8_t> d_sg_ring(raw_sg.size() * kColdSE), d_su_ring(raw_su.size() * kColdSE), d_sd_ring(raw_sd.size() * kColdSE);
    d_hd_ring.zero(); d_hu_ring.zero(); d_sg_ring.zero(); d_su_ring.zero(); d_sd_ring.zero();

    DevBuf<float> d_res(size_t(kMaxB) * kHcHidden), d_bo(size_t(kMaxB) * kHidden), d_wn(kHcHidden);
    DevBuf<float> d_inj(size_t(kMaxB) * kHcCount), d_mix(size_t(kMaxB) * kHidden);
    DevBuf<float> d_xn(size_t(kMaxB) * kHcHidden), d_li(size_t(kMaxB) * kHcDownInjectRows), d_ls(size_t(kMaxB) * kHcLowRank);
    DevBuf<BlockQ8_1> d_xn_q8(size_t(kMaxB) * (kHcHidden / 32)), d_mix_q8(size_t(kMaxB) * (kHidden / 32));
    DevBuf<__half> d_xn_f16(size_t(kMaxB) * kHcHidden), d_mix_f16(size_t(kMaxB) * kHidden);
    DevBuf<uint32_t> d_bar(4), d_cnt(kMaxB);
    d_res.zero(); d_bo.zero(); d_wn.zero(); d_inj.zero(); d_bar.zero(); d_cnt.zero();
    d_xn_q8.zero(); d_mix_q8.zero(); d_xn_f16.zero(); d_mix_f16.zero();

    HcMixScratch hc_sc{d_xn.ptr, d_xn_q8.ptr, d_li.ptr, d_ls.ptr, nullptr, d_xn_f16.ptr};

    DevBuf<float> d_x(size_t(kMaxB) * kHidden), d_wginp(kHidden), d_se_out(size_t(kMaxB) * kHidden);
    DevBuf<float> d_gsc(kMaxB), d_sh_hid(size_t(kMaxB) * kSharedIntermediate);
    DevBuf<__half> d_x16(size_t(kMaxB) * kHidden), d_sh_hid16(size_t(kMaxB) * kSharedIntermediate);
    DevBuf<BlockQ8_1> d_x_q8(size_t(kMaxB) * (kHidden / 32));
    d_x.zero(); d_wginp.zero(); d_se_out.zero(); d_x16.zero(); d_x_q8.zero();

    hipEvent_t ev0, ev1;
    hip_check(hipEventCreate(&ev0), "d5 ev0");
    hip_check(hipEventCreate(&ev1), "d5 ev1");

    auto time5 = [&](auto&& fn, int iters) -> float {
        hipStream_t st = nullptr;
        hip_check(hipStreamCreate(&st), "d5 st");
        for (int i = 0; i < 4; ++i) fn(st);
        hip_check(hipStreamSynchronize(st), "d5 warm0");
        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        hip_check(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal), "d5 cap beg");
        for (int i = 0; i < iters; ++i) fn(st);
        hip_check(hipStreamEndCapture(st, &g), "d5 cap end");
        hip_check(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0), "d5 cap inst");
        hip_check(hipGraphDestroy(g), "d5 cap dst");
        for (int w = 0; w < 3; ++w) hip_check(hipGraphLaunch(ge, st), "d5 warm g");
        hip_check(hipStreamSynchronize(st), "d5 warm g sync");
        float tr[5];
        for (int i = 0; i < 5; ++i) {
            hip_check(hipEventRecord(ev0, st), "d5 r0");
            hip_check(hipGraphLaunch(ge, st), "d5 launch");
            hip_check(hipEventRecord(ev1, st), "d5 r1");
            hip_check(hipEventSynchronize(ev1), "d5 sync");
            float ms = 0.0f;
            hip_check(hipEventElapsedTime(&ms, ev0, ev1), "d5 elapsed");
            tr[i] = (ms * 1000.0f) / static_cast<float>(iters);
        }
        std::sort(tr, tr + 5);
        (void)hipGraphExecDestroy(ge);
        (void)hipStreamDestroy(st);
        return tr[2];
    };

    TensorRef hd_warm{d_hd_s.ptr, GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
    TensorRef hu_warm{d_hu_s.ptr, GgmlType::Q8_0, kHcHidden, kHcLowRank, 1, true};
    TensorRef sg_warm{d_sg_s.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
    TensorRef su_warm{d_su_s.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
    TensorRef sd_warm{d_sd_s.ptr, GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};

    std::printf("  %-4s | %-18s | %-18s | %-18s | %-18s\n",
                "B", "HC warm q8->f16", "HC cold q8->f16", "ShExp warm q8->f16", "ShExp cold q8->f16");
    for (int B : {1, 2, 4, 8, 16}) {
        const float hc_w_q8 = time5([&](hipStream_t st) {
            hc_combine_norm_mix_decode_q8_0(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
                hd_warm, hu_warm, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                B, kHcCount, kHidden, kHcLowRank, kRmsEps, st, nullptr, GemvActMode::q8_1_dp4a, d_mix_q8.ptr, true);
        }, 40);
        const float hc_w_f16 = time5([&](hipStream_t st) {
            hc_combine_norm_mix_decode_f16(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
                hd_warm, hu_warm, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                B, kHcCount, kHidden, kHcLowRank, kRmsEps, st, d_mix_f16.ptr, true);
        }, 40);
        int hc_i0 = 0, hc_i1 = 0;
        const float hc_c_q8 = time5([&](hipStream_t st) {
            const int l = (hc_i0++) % kColdHC;
            TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
            TensorRef ur{d_hu_ring.ptr + size_t(l) * raw_hu.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1, true};
            hc_combine_norm_mix_decode_q8_0(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
                dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                B, kHcCount, kHidden, kHcLowRank, kRmsEps, st, nullptr, GemvActMode::q8_1_dp4a, d_mix_q8.ptr, true);
        }, kColdHC);
        const float hc_c_f16 = time5([&](hipStream_t st) {
            const int l = (hc_i1++) % kColdHC;
            TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
            TensorRef ur{d_hu_ring.ptr + size_t(l) * raw_hu.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1, true};
            hc_combine_norm_mix_decode_f16(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
                dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                B, kHcCount, kHidden, kHcLowRank, kRmsEps, st, d_mix_f16.ptr, true);
        }, kColdHC);

        const float se_w_q8 = time5([&](hipStream_t st) {
            shared_expert_decode_fused_q8_0(sg_warm, su_warm, sd_warm, d_wginp.ptr, d_x.ptr,
                d_x_q8.ptr, d_se_out.ptr, d_gsc.ptr, d_sh_hid.ptr, B, st, false, true);
        }, 40);
        const float se_w_f16 = time5([&](hipStream_t st) {
            shared_expert_decode_fused_f16(sg_warm, su_warm, sd_warm, d_wginp.ptr, d_x.ptr,
                d_x16.ptr, d_se_out.ptr, d_gsc.ptr, d_sh_hid16.ptr, B, st, false, true);
        }, 40);
        int se_i0 = 0, se_i1 = 0;
        const float se_c_q8 = time5([&](hipStream_t st) {
            const int l = (se_i0++) % kColdSE;
            TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
            TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
            TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
            shared_expert_decode_fused_q8_0(gr, ur, dr, d_wginp.ptr, d_x.ptr,
                d_x_q8.ptr, d_se_out.ptr, d_gsc.ptr, d_sh_hid.ptr, B, st, false, true);
        }, kColdSE);
        const float se_c_f16 = time5([&](hipStream_t st) {
            const int l = (se_i1++) % kColdSE;
            TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
            TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
            TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
            shared_expert_decode_fused_f16(gr, ur, dr, d_wginp.ptr, d_x.ptr,
                d_x16.ptr, d_se_out.ptr, d_gsc.ptr, d_sh_hid16.ptr, B, st, false, true);
        }, kColdSE);

        std::printf("  B=%-2d | %6.2f -> %6.2f us | %6.2f -> %6.2f us | %6.2f -> %6.2f us | %6.2f -> %6.2f us\n",
                    B, hc_w_q8, hc_w_f16, hc_c_q8, hc_c_f16, se_w_q8, se_w_f16, se_c_q8, se_c_f16);
    }
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
}

void bench_opt1_cold_interleaved() {
    std::printf("[Bench Opt1] 5 interleaved DRAM-cold trials (q8_1 vs f16) for HC (Q8xQ6K & Q8xQ8), 1-bar HC, PLE_GPU (BF16), SharedExp & Router+SharedExp...\n");
    std::mt19937 rng(9123);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    constexpr int kMaxB = 4;
    constexpr int kColdHC = 36;   // 36 * ~4.0 MiB = ~144 MiB > 96 MiB MALL
    constexpr int kColdSE = 40;   // 40 * ~3.2 MiB = ~128 MiB (+ router 2 MiB -> ~208 MiB)
    constexpr int kColdPLE = 4;   // 4 * 42 MiB = 168 MiB > 96 MiB MALL

    auto fill_ring = [](DevBuf<uint8_t>& ring, const DevBuf<uint8_t>& src, int copies) {
        const size_t stride = src.count;
        for (int i = 0; i < copies; ++i) {
            hip_check(hipMemcpy(ring.ptr + size_t(i) * stride, src.ptr, stride, hipMemcpyDeviceToDevice), "fill_ring");
        }
    };
    auto fill_ring_f = [](DevBuf<float>& ring, const DevBuf<float>& src, int copies) {
        const size_t stride = src.count;
        for (int i = 0; i < copies; ++i) {
            hip_check(hipMemcpy(ring.ptr + size_t(i) * stride, src.ptr, stride * sizeof(float), hipMemcpyDeviceToDevice), "fill_ring_f");
        }
    };

    // --- 1. Weights ---
    std::vector<uint8_t> raw_hd, raw_hu_q8, raw_hu_q6, raw_sg, raw_su, raw_sd;
    std::vector<float> tmp;
    make_q8_0_matrix(rng, kHcDownInjectRows, kHcHidden, 0.03f, raw_hd, tmp);
    make_q8_0_matrix(rng, kHcHidden, kHcLowRank, 0.05f, raw_hu_q8, tmp);
    make_random_kquant_matrix(rng, GgmlType::Q6_K, kHcHidden, kHcLowRank, 0.05f, raw_hu_q6, tmp);
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, raw_sg, tmp);
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, raw_su, tmp);
    make_q8_0_matrix(rng, kHidden, kSharedIntermediate, 0.04f, raw_sd, tmp);

    DevBuf<uint8_t> d_hd_p(raw_hd.size()), d_hu_q8_p(raw_hu_q8.size()), d_hu_q6_p(raw_hu_q6.size());
    d_hd_p.upload(raw_hd.data()); d_hu_q8_p.upload(raw_hu_q8.data()); d_hu_q6_p.upload(raw_hu_q6.data());
    DevBuf<uint8_t> d_hd_s(raw_hd.size()), d_hu_q8_s(raw_hu_q8.size());
    repack_q8_0_to_soa(TensorRef{d_hd_p.ptr, GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1}, d_hd_s.ptr);
    repack_q8_0_to_soa(TensorRef{d_hu_q8_p.ptr, GgmlType::Q8_0, kHcHidden, kHcLowRank, 1}, d_hu_q8_s.ptr);

    DevBuf<uint8_t> d_sg_p(raw_sg.size()), d_su_p(raw_su.size()), d_sd_p(raw_sd.size());
    d_sg_p.upload(raw_sg.data()); d_su_p.upload(raw_su.data()); d_sd_p.upload(raw_sd.data());
    DevBuf<uint8_t> d_sg_s(raw_sg.size()), d_su_s(raw_su.size()), d_sd_s(raw_sd.size());
    repack_q8_0_to_soa(TensorRef{d_sg_p.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1}, d_sg_s.ptr);
    repack_q8_0_to_soa(TensorRef{d_su_p.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1}, d_su_s.ptr);
    repack_q8_0_to_soa(TensorRef{d_sd_p.ptr, GgmlType::Q8_0, kHidden, kSharedIntermediate, 1}, d_sd_s.ptr);

    std::vector<float> h_wrtr(size_t(kMoeNumExperts) * kHidden);
    for (auto& v : h_wrtr) v = dist(rng) * 0.05f;
    DevBuf<float> d_wrtr_s(h_wrtr.size()); d_wrtr_s.upload(h_wrtr.data());

    DevBuf<uint8_t> d_hd_ring(raw_hd.size() * kColdHC);
    DevBuf<uint8_t> d_hu_q8_ring(raw_hu_q8.size() * kColdHC);
    DevBuf<uint8_t> d_hu_q6_ring(raw_hu_q6.size() * kColdHC);
    DevBuf<uint8_t> d_sg_ring(raw_sg.size() * kColdSE);
    DevBuf<uint8_t> d_su_ring(raw_su.size() * kColdSE);
    DevBuf<uint8_t> d_sd_ring(raw_sd.size() * kColdSE);
    DevBuf<float>   d_rtr_ring(h_wrtr.size() * kColdSE);
    fill_ring(d_hd_ring, d_hd_s, kColdHC);
    fill_ring(d_hu_q8_ring, d_hu_q8_s, kColdHC);
    fill_ring(d_hu_q6_ring, d_hu_q6_p, kColdHC);
    fill_ring(d_sg_ring, d_sg_s, kColdSE);
    fill_ring(d_su_ring, d_su_s, kColdSE);
    fill_ring(d_sd_ring, d_sd_s, kColdSE);
    fill_ring_f(d_rtr_ring, d_wrtr_s, kColdSE);

    // --- 2. Activations & scratch ---
    std::vector<float> h_res(size_t(kMaxB) * kHcHidden), h_bo(size_t(kMaxB) * kHidden), h_wn(kHcHidden);
    std::vector<float> h_inj(size_t(kMaxB) * kHcCount), h_x(size_t(kMaxB) * kHidden), h_wginp(kHidden);
    for (auto& v : h_res)   v = dist(rng);
    for (auto& v : h_bo)    v = dist(rng) * 0.2f;
    for (auto& v : h_wn)    v = 1.0f + dist(rng) * 0.1f;
    for (auto& v : h_inj)   v = dist(rng) * 0.3f;
    for (auto& v : h_x)     v = dist(rng);
    for (auto& v : h_wginp) v = dist(rng) * 0.05f;

    DevBuf<float> d_res(h_res.size()), d_bo(h_bo.size()), d_wn(h_wn.size()), d_inj(h_inj.size());
    DevBuf<float> d_mix(size_t(kMaxB) * kHidden), d_xn(size_t(kMaxB) * kHcHidden);
    DevBuf<float> d_li(size_t(kMaxB) * kHcDownInjectRows), d_ls(size_t(kMaxB) * kHcLowRank);
    DevBuf<BlockQ8_1> d_xn_q8(size_t(kMaxB) * (kHcHidden / 32)), d_mix_q8(size_t(kMaxB) * (kHidden / 32));
    DevBuf<__half> d_xn_f16(size_t(kMaxB) * kHcHidden), d_mix_f16(size_t(kMaxB) * kHidden);
    DevBuf<float> d_prms(64 * 4), d_yq8d(kHcHidden / 32);
    DevBuf<int8_t> d_yq8q(kHcHidden);
    DevBuf<__half> d_yf16(kHcHidden);
    DevBuf<uint32_t> d_bar(4), d_cnt(kMaxB);
    d_res.upload(h_res.data()); d_bo.upload(h_bo.data()); d_wn.upload(h_wn.data()); d_inj.upload(h_inj.data());
    d_bar.zero(); d_cnt.zero(); d_prms.zero(); d_yq8d.zero(); d_yq8q.zero(); d_yf16.zero();
    HcMixScratch hc_sc{d_xn.ptr, d_xn_q8.ptr, d_li.ptr, d_ls.ptr, nullptr, d_xn_f16.ptr};

    DevBuf<float> d_x(h_x.size()), d_wginp(h_wginp.size()), d_se_out(size_t(kMaxB) * kHidden);
    DevBuf<float> d_gsc(kMaxB), d_sh_hid(size_t(kMaxB) * kSharedIntermediate);
    DevBuf<float> d_rlog(size_t(kMaxB) * kMoeNumExperts), d_twts(size_t(kMaxB) * kMoeTopK);
    DevBuf<int32_t> d_tids(size_t(kMaxB) * kMoeTopK);
    DevBuf<__half> d_x16(size_t(kMaxB) * kHidden), d_sh_hid16(size_t(kMaxB) * kSharedIntermediate);
    DevBuf<BlockQ8_1> d_x_q8(size_t(kMaxB) * (kHidden / 32));
    d_x.upload(h_x.data()); d_wginp.upload(h_wginp.data());
    quant_q8_1_vec(d_x.ptr, d_x_q8.ptr, kMaxB, kHidden);
    quant_f32_to_f16_vec(d_x.ptr, d_x16.ptr, kMaxB, kHidden);
    hip_check(hipDeviceSynchronize(), "opt1 setup");

    hipEvent_t ev0, ev1;
    hip_check(hipEventCreate(&ev0), "o1 ev0");
    hip_check(hipEventCreate(&ev1), "o1 ev1");
    hipStream_t st = nullptr;
    hip_check(hipStreamCreate(&st), "o1 st");

    // 5 interleaved trials comparing A (q8) vs B (f16) on same graph capture!
    auto bench_ab = [&](const char* label, int iters, auto&& fn_a, auto&& fn_b, int scale_calls) {
        auto capture = [&](auto&& fn) -> hipGraphExec_t {
            for (int i = 0; i < 2; ++i) fn(st);
            hip_check(hipStreamSynchronize(st), "o1 warm0");
            hipGraph_t g = nullptr;
            hipGraphExec_t ge = nullptr;
            hip_check(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal), "o1 cap beg");
            for (int i = 0; i < iters; ++i) fn(st);
            hip_check(hipStreamEndCapture(st, &g), "o1 cap end");
            hip_check(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0), "o1 cap inst");
            hip_check(hipGraphDestroy(g), "o1 cap dst");
            return ge;
        };
        hipGraphExec_t ga = capture(fn_a);
        hipGraphExec_t gb = capture(fn_b);
        for (int w = 0; w < 2; ++w) {
            hip_check(hipGraphLaunch(ga, st), "o1 wa");
            hip_check(hipGraphLaunch(gb, st), "o1 wb");
        }
        hip_check(hipStreamSynchronize(st), "o1 wsync");
        float ta[5], tb[5];
        for (int i = 0; i < 5; ++i) {
            hip_check(hipEventRecord(ev0, st), "o1 a0");
            hip_check(hipGraphLaunch(ga, st), "o1 la");
            hip_check(hipEventRecord(ev1, st), "o1 a1");
            hip_check(hipEventSynchronize(ev1), "o1 sa");
            float msa = 0.0f; hip_check(hipEventElapsedTime(&msa, ev0, ev1), "o1 ea");
            ta[i] = (msa * 1000.0f) / float(iters);

            hip_check(hipEventRecord(ev0, st), "o1 b0");
            hip_check(hipGraphLaunch(gb, st), "o1 lb");
            hip_check(hipEventRecord(ev1, st), "o1 b1");
            hip_check(hipEventSynchronize(ev1), "o1 sb");
            float msb = 0.0f; hip_check(hipEventElapsedTime(&msb, ev0, ev1), "o1 eb");
            tb[i] = (msb * 1000.0f) / float(iters);
        }
        float sa_s[5], sb_s[5];
        std::copy(ta, ta + 5, sa_s); std::copy(tb, tb + 5, sb_s);
        std::sort(sa_s, sa_s + 5); std::sort(sb_s, sb_s + 5);
        const float ma = sa_s[2], mb = sb_s[2], d = mb - ma;
        std::printf("  %-34s | q8=%6.2f  f16=%6.2f us (d=%+6.2f us, x%d=%+6.1f us) | trials_f16=[%.2f,%.2f,%.2f,%.2f,%.2f]\n",
                    label, ma, mb, d, scale_calls, d * float(scale_calls), tb[0], tb[1], tb[2], tb[3], tb[4]);
        (void)hipGraphExecDestroy(ga);
        (void)hipGraphExecDestroy(gb);
    };

    // Boost GPU clocks cleanly before any timed trial.
    for (int w = 0; w < 24; ++w) {
        const int l = w % kColdHC;
        TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
        TensorRef ur{d_hu_q6_ring.ptr + size_t(l) * raw_hu_q6.size(), GgmlType::Q6_K, kHcHidden, kHcLowRank, 1, false};
        hc_combine_norm_mix_decode_f16(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
            dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
            4, kHcCount, kHidden, kHcLowRank, kRmsEps, st, d_mix_f16.ptr, true);
    }
    hip_check(hipStreamSynchronize(st), "opt1 clock boost");

    // --- HC combine_norm_mix (Q8_0_SoA x Q6_K_Packed = UD-IQ4_XS, and Q8_0_SoA x Q8_0_SoA = UD-IQ3_XXS) ---
    for (int B : {1, 2, 4}) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "HC Q8s*Q6Kp combine+mix B=%d", B);
        int i0 = 0, i1 = 0;
        bench_ab(lbl, kColdHC,
            [&](hipStream_t s) {
                const int l = (i0++) % kColdHC;
                TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
                TensorRef ur{d_hu_q6_ring.ptr + size_t(l) * raw_hu_q6.size(), GgmlType::Q6_K, kHcHidden, kHcLowRank, 1, false};
                hc_combine_norm_mix_decode_q8_0(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
                    dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                    B, kHcCount, kHidden, kHcLowRank, kRmsEps, s, nullptr, GemvActMode::q8_1_dp4a, d_mix_q8.ptr, true);
            },
            [&](hipStream_t s) {
                const int l = (i1++) % kColdHC;
                TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
                TensorRef ur{d_hu_q6_ring.ptr + size_t(l) * raw_hu_q6.size(), GgmlType::Q6_K, kHcHidden, kHcLowRank, 1, false};
                hc_combine_norm_mix_decode_f16(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
                    dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                    B, kHcCount, kHidden, kHcLowRank, kRmsEps, s, d_mix_f16.ptr, true);
            }, 81);
    }
    for (int B : {1, 2, 4}) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "HC Q8s*Q8s  combine+mix B=%d", B);
        int i0 = 0, i1 = 0;
        bench_ab(lbl, kColdHC,
            [&](hipStream_t s) {
                const int l = (i0++) % kColdHC;
                TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
                TensorRef ur{d_hu_q8_ring.ptr + size_t(l) * raw_hu_q8.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1, true};
                hc_combine_norm_mix_decode_q8_0(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
                    dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                    B, kHcCount, kHidden, kHcLowRank, kRmsEps, s, nullptr, GemvActMode::q8_1_dp4a, d_mix_q8.ptr, true);
            },
            [&](hipStream_t s) {
                const int l = (i1++) % kColdHC;
                TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
                TensorRef ur{d_hu_q8_ring.ptr + size_t(l) * raw_hu_q8.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1, true};
                hc_combine_norm_mix_decode_f16(d_res.ptr, d_bo.ptr, nullptr, d_inj.ptr, d_wn.ptr,
                    dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                    B, kHcCount, kHidden, kHcLowRank, kRmsEps, s, d_mix_f16.ptr, true);
            }, 81);
    }

    // --- 1-Barrier HC (hc_mix_from_res_rmssq_decode) B=1 ---
    {
        int i0 = 0, i1 = 0;
        bench_ab("HC Q8s*Q6Kp 1-bar rmssq B=1", kColdHC,
            [&](hipStream_t s) {
                const int l = (i0++) % kColdHC;
                TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
                TensorRef ur{d_hu_q6_ring.ptr + size_t(l) * raw_hu_q6.size(), GgmlType::Q6_K, kHcHidden, kHcLowRank, 1, false};
                hc_mix_from_res_rmssq_decode_q8_0(d_res.ptr, d_prms.ptr, d_yq8q.ptr, d_yq8d.ptr, d_wn.ptr,
                    dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                    1, kHcCount, kHidden, kHcLowRank, kRmsEps, s, nullptr, GemvActMode::q8_1_dp4a, d_mix_q8.ptr, true);
            },
            [&](hipStream_t s) {
                const int l = (i1++) % kColdHC;
                TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
                TensorRef ur{d_hu_q6_ring.ptr + size_t(l) * raw_hu_q6.size(), GgmlType::Q6_K, kHcHidden, kHcLowRank, 1, false};
                hc_mix_from_res_rmssq_decode_f16(d_res.ptr, d_prms.ptr, d_yf16.ptr, d_wn.ptr,
                    dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                    1, kHcCount, kHidden, kHcLowRank, kRmsEps, s, d_mix_f16.ptr, true);
            }, 81);
    }
    {
        int i0 = 0, i1 = 0;
        bench_ab("HC Q8s*Q8s  1-bar rmssq B=1", kColdHC,
            [&](hipStream_t s) {
                const int l = (i0++) % kColdHC;
                TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
                TensorRef ur{d_hu_q8_ring.ptr + size_t(l) * raw_hu_q8.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1, true};
                hc_mix_from_res_rmssq_decode_q8_0(d_res.ptr, d_prms.ptr, d_yq8q.ptr, d_yq8d.ptr, d_wn.ptr,
                    dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                    1, kHcCount, kHidden, kHcLowRank, kRmsEps, s, nullptr, GemvActMode::q8_1_dp4a, d_mix_q8.ptr, true);
            },
            [&](hipStream_t s) {
                const int l = (i1++) % kColdHC;
                TensorRef dr{d_hd_ring.ptr + size_t(l) * raw_hd.size(), GgmlType::Q8_0, kHcDownInjectRows, kHcHidden, 1, true};
                TensorRef ur{d_hu_q8_ring.ptr + size_t(l) * raw_hu_q8.size(), GgmlType::Q8_0, kHcHidden, kHcLowRank, 1, true};
                hc_mix_from_res_rmssq_decode_f16(d_res.ptr, d_prms.ptr, d_yf16.ptr, d_wn.ptr,
                    dr, ur, d_mix.ptr, d_inj.ptr, hc_sc, d_bar.ptr,
                    1, kHcCount, kHidden, kHcLowRank, kRmsEps, s, d_mix_f16.ptr, true);
            }, 81);
    }

    // --- SharedExp standalone & 1-launch Router+SharedExp (Q8_0 SoA) ---
    for (int B : {1, 2, 4}) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "SharedExp Q8s 2-launch B=%d", B);
        int i0 = 0, i1 = 0;
        bench_ab(lbl, kColdSE,
            [&](hipStream_t s) {
                const int l = (i0++) % kColdSE;
                TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
                shared_expert_decode_fused_q8_0(gr, ur, dr, d_wginp.ptr, d_x.ptr,
                    d_x_q8.ptr, d_se_out.ptr, d_gsc.ptr, d_sh_hid.ptr, B, s, false, true);
            },
            [&](hipStream_t s) {
                const int l = (i1++) % kColdSE;
                TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
                shared_expert_decode_fused_f16(gr, ur, dr, d_wginp.ptr, d_x.ptr,
                    d_x16.ptr, d_se_out.ptr, d_gsc.ptr, d_sh_hid16.ptr, B, s, false, true);
            }, 40);
    }
    for (int B : {1, 2, 4}) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "Rtr+SharedExp Q8s 1-launch B=%d", B);
        int i0 = 0, i1 = 0;
        bench_ab(lbl, kColdSE,
            [&](hipStream_t s) {
                const int l = (i0++) % kColdSE;
                const float* wr = d_rtr_ring.ptr + size_t(l) * h_wrtr.size();
                TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
                moe_router_and_shexp_decode_q8_0(wr, gr, ur, dr, d_wginp.ptr, d_x.ptr, d_x_q8.ptr,
                    d_rlog.ptr, d_tids.ptr, d_twts.ptr, d_gsc.ptr, d_sh_hid.ptr, d_se_out.ptr,
                    d_bar.ptr, d_cnt.ptr, s, true, B);
            },
            [&](hipStream_t s) {
                const int l = (i1++) % kColdSE;
                const float* wr = d_rtr_ring.ptr + size_t(l) * h_wrtr.size();
                TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
                moe_router_and_shexp_decode_f16(wr, gr, ur, dr, d_wginp.ptr, d_x.ptr, d_x16.ptr,
                    d_rlog.ptr, d_tids.ptr, d_twts.ptr, d_gsc.ptr, d_sh_hid16.ptr, d_se_out.ptr,
                    d_bar.ptr, d_cnt.ptr, s, true, B);
            }, 40);
    }

    // --- PLE_GPU (BF16 ple_key [8192,2048] + BF16 ple_value [2048,2048] + gate_and_conv_norm + dilated_conv1d) ---
    {
        const size_t pk_elems = size_t(kHcHidden) * kPleEmbDim;
        const size_t pv_elems = size_t(kHidden) * kPleEmbDim;
        DevBuf<uint16_t> d_pk_ring(pk_elems * kColdPLE), d_pv_ring(pv_elems * kColdPLE);
        d_pk_ring.zero(); d_pv_ring.zero();
        DevBuf<float> d_kp(kHcHidden), d_vp(kHidden), d_gt(kHcHidden), d_nm(kHcHidden);
        DevBuf<float> d_wnk(kHcHidden), d_wnq(kHcHidden), d_wnc(kHcHidden), d_cstate(size_t(kPleConvHistory) * kHcHidden);
        DevBuf<uint16_t> d_c1d(size_t(kHcHidden) * 4u);
        d_wnk.upload(h_wn.data()); d_wnq.upload(h_wn.data()); d_wnc.upload(h_wn.data());
        d_cstate.zero(); d_c1d.zero();
        PleForwardScratch psc{d_kp.ptr, d_vp.ptr, d_gt.ptr, d_nm.ptr};

        int i0 = 0, i1 = 0;
        bench_ab("PLE_GPU full (BF16 k+v+norm+conv)", kColdPLE,
            [&](hipStream_t s) {
                const int l = (i0++) % kColdPLE;
                TensorRef pk{d_pk_ring.ptr + size_t(l) * pk_elems, GgmlType::BF16, kHcHidden, kPleEmbDim, 1, false};
                TensorRef pv{d_pv_ring.ptr + size_t(l) * pv_elems, GgmlType::BF16, kHidden, kPleEmbDim, 1, false};
                ple_forward(d_x.ptr, pk, pv, d_wnk.ptr, d_wnq.ptr, d_wnc.ptr, d_c1d.ptr,
                            d_cstate.ptr, d_res.ptr, psc, 1, kHcCount, kHidden, kRmsEps, s, nullptr,
                            GemvActMode::q8_1_dp4a, true);
            },
            [&](hipStream_t s) {
                const int l = (i1++) % kColdPLE;
                TensorRef pk{d_pk_ring.ptr + size_t(l) * pk_elems, GgmlType::BF16, kHcHidden, kPleEmbDim, 1, false};
                TensorRef pv{d_pv_ring.ptr + size_t(l) * pv_elems, GgmlType::BF16, kHidden, kPleEmbDim, 1, false};
                quant_f32_to_f16_vec(d_x.ptr, d_x16.ptr, 1, kPleEmbDim, s);
                quant_gemv_decode_f16(pk, d_x16.ptr, psc.key_proj, 1, s, false, 0, false);
                quant_gemv_decode_f16(pv, d_x16.ptr, psc.val_proj, 1, s, false, 0, false);
                ple_gate_and_conv_norm(psc.key_proj, psc.val_proj, d_res.ptr,
                                       d_wnk.ptr, d_wnq.ptr, d_wnc.ptr,
                                       psc.gated, psc.normed, 1, kHcCount, kHidden, kRmsEps, s);
                ple_dilated_conv1d_silu_add(psc.normed, psc.gated, d_c1d.ptr,
                                            d_cstate.ptr, d_res.ptr, 1, kHcHidden, s, true);
            }, 1);

        int j0 = 0, j1 = 0;
        bench_ab("PLE_GPU BF16 key+val GEMV only", kColdPLE,
            [&](hipStream_t s) {
                const int l = (j0++) % kColdPLE;
                TensorRef pk{d_pk_ring.ptr + size_t(l) * pk_elems, GgmlType::BF16, kHcHidden, kPleEmbDim, 1, false};
                TensorRef pv{d_pv_ring.ptr + size_t(l) * pv_elems, GgmlType::BF16, kHidden, kPleEmbDim, 1, false};
                quant_gemv_decode(pk, d_x.ptr, psc.key_proj, 1, s, false, GemvActMode::q8_1_dp4a);
                quant_gemv_decode(pv, d_x.ptr, psc.val_proj, 1, s, false, GemvActMode::q8_1_dp4a);
            },
            [&](hipStream_t s) {
                const int l = (j1++) % kColdPLE;
                TensorRef pk{d_pk_ring.ptr + size_t(l) * pk_elems, GgmlType::BF16, kHcHidden, kPleEmbDim, 1, false};
                TensorRef pv{d_pv_ring.ptr + size_t(l) * pv_elems, GgmlType::BF16, kHidden, kPleEmbDim, 1, false};
                quant_f32_to_f16_vec(d_x.ptr, d_x16.ptr, 1, kPleEmbDim, s);
                quant_gemv_decode_f16(pk, d_x16.ptr, psc.key_proj, 1, s, false, 0, false);
                quant_gemv_decode_f16(pv, d_x16.ptr, psc.val_proj, 1, s, false, 0, false);
            }, 1);

        bench_ab("PLE_GPU norm+conv only (identical)", 40,
            [&](hipStream_t s) {
                ple_gate_and_conv_norm(psc.key_proj, psc.val_proj, d_res.ptr,
                                       d_wnk.ptr, d_wnq.ptr, d_wnc.ptr,
                                       psc.gated, psc.normed, 1, kHcCount, kHidden, kRmsEps, s);
                ple_dilated_conv1d_silu_add(psc.normed, psc.gated, d_c1d.ptr,
                                            d_cstate.ptr, d_res.ptr, 1, kHcHidden, s, true);
            },
            [&](hipStream_t s) {
                ple_gate_and_conv_norm(psc.key_proj, psc.val_proj, d_res.ptr,
                                       d_wnk.ptr, d_wnq.ptr, d_wnc.ptr,
                                       psc.gated, psc.normed, 1, kHcCount, kHidden, kRmsEps, s);
                ple_dilated_conv1d_silu_add(psc.normed, psc.gated, d_c1d.ptr,
                                            d_cstate.ptr, d_res.ptr, 1, kHcHidden, s, true);
            }, 1);
    }

    // --- Part B: Expert Cache §1 Route Counter Overhead (40 layers, DRAM-cold, 5 interleaved trials) ---
    std::printf("[Bench Part B] 40-layer DRAM-cold route counter overhead: uncounted vs fused (all-on, 1/8 sampled, disabled) vs standalone...\n");
    {
        DevBuf<uint32_t> d_hits(kRouteCounterTotalElems);
        DevBuf<RouteCounterCtrl> d_ctrl_on(1), d_ctrl_s8(1), d_ctrl_off(1);
        d_hits.zero();
        RouteCounterCtrl h_on{0u, 1u, 0u, 0u};
        RouteCounterCtrl h_s8{0u, 1u, 7u, 0u};
        RouteCounterCtrl h_off{0u, 0u, 0u, 0u};
        d_ctrl_on.upload(&h_on, 1);
        d_ctrl_s8.upload(&h_s8, 1);
        d_ctrl_off.upload(&h_off, 1);

        auto bench_40l_pair = [&](const char* label, auto&& fn_base, auto&& fn_cand, int reps_per_graph) {
            auto capture = [&](auto&& fn) -> hipGraphExec_t {
                fn(st);
                hip_check(hipStreamSynchronize(st), "rc warm");
                hipGraph_t g = nullptr;
                hipGraphExec_t ge = nullptr;
                hip_check(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal), "rc cap beg");
                for (int r = 0; r < reps_per_graph; ++r) fn(st);
                hip_check(hipStreamEndCapture(st, &g), "rc cap end");
                hip_check(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0), "rc cap inst");
                hip_check(hipGraphDestroy(g), "rc cap dst");
                return ge;
            };
            hipGraphExec_t ga = capture(fn_base);
            hipGraphExec_t gb = capture(fn_cand);
            for (int w = 0; w < 2; ++w) {
                hip_check(hipGraphLaunch(ga, st), "rc wa");
                hip_check(hipGraphLaunch(gb, st), "rc wb");
            }
            hip_check(hipStreamSynchronize(st), "rc wsync");
            float ta[5], tb[5];
            for (int i = 0; i < 5; ++i) {
                hip_check(hipEventRecord(ev0, st), "rc a0");
                hip_check(hipGraphLaunch(ga, st), "rc la");
                hip_check(hipEventRecord(ev1, st), "rc a1");
                hip_check(hipEventSynchronize(ev1), "rc sa");
                float msa = 0.0f; hip_check(hipEventElapsedTime(&msa, ev0, ev1), "rc ea");
                ta[i] = (msa * 1000.0f) / float(reps_per_graph);

                hip_check(hipEventRecord(ev0, st), "rc b0");
                hip_check(hipGraphLaunch(gb, st), "rc lb");
                hip_check(hipEventRecord(ev1, st), "rc b1");
                hip_check(hipEventSynchronize(ev1), "rc sb");
                float msb = 0.0f; hip_check(hipEventElapsedTime(&msb, ev0, ev1), "rc eb");
                tb[i] = (msb * 1000.0f) / float(reps_per_graph);
            }
            float sa_s[5], sb_s[5];
            std::copy(ta, ta + 5, sa_s); std::copy(tb, tb + 5, sb_s);
            std::sort(sa_s, sa_s + 5); std::sort(sb_s, sb_s + 5);
            const float ma = sa_s[2], mb = sb_s[2];
            std::printf("  %-40s | base=%6.2f  cand=%6.2f us/40L (d=%+6.2f us) | cand=[%.2f,%.2f,%.2f,%.2f,%.2f]\n",
                        label, ma, mb, mb - ma, tb[0], tb[1], tb[2], tb[3], tb[4]);
            (void)hipGraphExecDestroy(ga);
            (void)hipGraphExecDestroy(gb);
        };

        for (int B : {1, 4}) {
            auto run_40l_uncounted = [&](hipStream_t s) {
                for (int l = 0; l < 40; ++l) {
                    const float* wr = d_rtr_ring.ptr + size_t(l) * h_wrtr.size();
                    TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                    TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                    TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
                    moe_router_and_shexp_decode_f16(wr, gr, ur, dr, d_wginp.ptr, d_x.ptr, d_x16.ptr,
                        d_rlog.ptr, d_tids.ptr, d_twts.ptr, d_gsc.ptr, d_sh_hid16.ptr, d_se_out.ptr,
                        d_bar.ptr, d_cnt.ptr, s, true, B);
                }
            };
            auto run_40l_fused = [&](hipStream_t s, RouteCounterCtrl* ctrl, bool advance) {
                if (advance) moe_route_counter_advance_step(ctrl, s);
                for (int l = 0; l < 40; ++l) {
                    const float* wr = d_rtr_ring.ptr + size_t(l) * h_wrtr.size();
                    TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                    TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                    TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
                    moe_router_and_shexp_decode_f16(wr, gr, ur, dr, d_wginp.ptr, d_x.ptr, d_x16.ptr,
                        d_rlog.ptr, d_tids.ptr, d_twts.ptr, d_gsc.ptr, d_sh_hid16.ptr, d_se_out.ptr,
                        d_bar.ptr, d_cnt.ptr, s, true, B,
                        d_hits.ptr, ctrl, kRouteCounterBankElems, static_cast<uint32_t>(l * kMoeNumExperts));
                }
            };
            auto run_40l_standalone = [&](hipStream_t s) {
                for (int l = 0; l < 40; ++l) {
                    const float* wr = d_rtr_ring.ptr + size_t(l) * h_wrtr.size();
                    TensorRef gr{d_sg_ring.ptr + size_t(l) * raw_sg.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                    TensorRef ur{d_su_ring.ptr + size_t(l) * raw_su.size(), GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
                    TensorRef dr{d_sd_ring.ptr + size_t(l) * raw_sd.size(), GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};
                    moe_router_and_shexp_decode_f16(wr, gr, ur, dr, d_wginp.ptr, d_x.ptr, d_x16.ptr,
                        d_rlog.ptr, d_tids.ptr, d_twts.ptr, d_gsc.ptr, d_sh_hid16.ptr, d_se_out.ptr,
                        d_bar.ptr, d_cnt.ptr, s, true, B);
                    moe_count_logical_routes(d_tids.ptr, d_hits.ptr, nullptr, kRouteCounterBankElems,
                        static_cast<uint32_t>(l * kMoeNumExperts), B * kMoeTopK, kMoeNumExperts, s, 1u, d_ctrl_on.ptr);
                }
            };
            char l1[64], l2[64], l3[64], l4[64];
            std::snprintf(l1, sizeof(l1), "Rtr+ShExp f16 B=%d: fused all-on", B);
            std::snprintf(l2, sizeof(l2), "Rtr+ShExp f16 B=%d: fused 1/8 sampled", B);
            std::snprintf(l3, sizeof(l3), "Rtr+ShExp f16 B=%d: fused disabled", B);
            std::snprintf(l4, sizeof(l4), "Rtr+ShExp f16 B=%d: standalone 40 launches", B);
            bench_40l_pair(l1, run_40l_uncounted, [&](hipStream_t s) { run_40l_fused(s, d_ctrl_on.ptr, false); }, 1);
            bench_40l_pair(l2, run_40l_uncounted, [&](hipStream_t s) { run_40l_fused(s, d_ctrl_s8.ptr, true); }, 8);
            bench_40l_pair(l3, run_40l_uncounted, [&](hipStream_t s) { run_40l_fused(s, d_ctrl_off.ptr, false); }, 1);
            bench_40l_pair(l4, run_40l_uncounted, run_40l_standalone, 1);
        }

        // Prefill T=256 & T=1024 softmax_topk uncounted vs fused vs standalone (40 layers)
        for (int T_pf : {256, 1024}) {
            DevBuf<float> d_pf_log(size_t(T_pf) * kMoeNumExperts), d_pf_tw(size_t(T_pf) * kMoeTopK);
            DevBuf<int32_t> d_pf_ti(size_t(T_pf) * kMoeTopK);
            std::vector<float> h_pf_log(size_t(T_pf) * kMoeNumExperts);
            for (auto& v : h_pf_log) v = dist(rng);
            d_pf_log.upload(h_pf_log.data());
            char lp1[64], lp2[64];
            std::snprintf(lp1, sizeof(lp1), "Prefill softmax T=%d: fused 40L", T_pf);
            std::snprintf(lp2, sizeof(lp2), "Prefill softmax T=%d: standalone 40L", T_pf);
            bench_40l_pair(lp1,
                [&](hipStream_t s) {
                    for (int l = 0; l < 40; ++l)
                        moe_router_softmax_topk(d_pf_log.ptr, d_pf_ti.ptr, d_pf_tw.ptr, T_pf, kMoeNumExperts, kMoeTopK, s);
                },
                [&](hipStream_t s) {
                    for (int l = 0; l < 40; ++l)
                        moe_router_softmax_topk(d_pf_log.ptr, d_pf_ti.ptr, d_pf_tw.ptr, T_pf, kMoeNumExperts, kMoeTopK, s,
                                                d_hits.ptr, d_ctrl_on.ptr, kRouteCounterBankElems, static_cast<uint32_t>(l * kMoeNumExperts));
                }, 1);
            bench_40l_pair(lp2,
                [&](hipStream_t s) {
                    for (int l = 0; l < 40; ++l)
                        moe_router_softmax_topk(d_pf_log.ptr, d_pf_ti.ptr, d_pf_tw.ptr, T_pf, kMoeNumExperts, kMoeTopK, s);
                },
                [&](hipStream_t s) {
                    for (int l = 0; l < 40; ++l) {
                        moe_router_softmax_topk(d_pf_log.ptr, d_pf_ti.ptr, d_pf_tw.ptr, T_pf, kMoeNumExperts, kMoeTopK, s);
                        moe_count_logical_routes(d_pf_ti.ptr, d_hits.ptr, nullptr, kRouteCounterBankElems,
                            static_cast<uint32_t>(l * kMoeNumExperts), T_pf * kMoeTopK, kMoeNumExperts, s, 1u, d_ctrl_on.ptr);
                    }
                }, 1);
        }
    }

    (void)hipStreamDestroy(st);
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
}

void test_route_counters() {
    std::printf("[Test G] Expert Cache §1 GPU routing counter kernels (exact counts, duplicates, bank flip under HIP graph, sampling, prefill/decode isolation)...\n");
    std::mt19937 rng(424242);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    auto check_hist = [](const std::vector<uint32_t>& got_bank, uint32_t layer,
                         const std::vector<int32_t>& ids, uint32_t mult, const char* tag) {
        std::vector<uint32_t> expected(kMoeNumExperts, 0u);
        for (int32_t id : ids) {
            if (id < 0 || id >= kMoeNumExperts) throw std::runtime_error(std::string(tag) + ": bad id");
            expected[static_cast<size_t>(id)] += mult;
        }
        const size_t base = static_cast<size_t>(layer) * kMoeNumExperts;
        for (int e = 0; e < kMoeNumExperts; ++e) {
            if (got_bank[base + e] != expected[e]) {
                char msg[192];
                std::snprintf(msg, sizeof(msg), "%s: layer=%u expert=%d expected=%u got=%u",
                              tag, layer, e, expected[e], got_bank[base + e]);
                throw std::runtime_error(msg);
            }
        }
    };
    auto sum_range = [](const std::vector<uint32_t>& v, size_t lo, size_t hi) -> uint64_t {
        uint64_t s = 0;
        for (size_t i = lo; i < hi; ++i) s += v[i];
        return s;
    };

    DevBuf<uint32_t> d_banks(kRouteCounterTotalElems);
    DevBuf<RouteCounterCtrl> d_ctrl(1);
    std::vector<uint32_t> h_banks(kRouteCounterTotalElems);

    // 1. Exact single-count across duplicate batch rows + prefill chunk (moe_router_softmax_topk 256x8 & generic)
    {
        constexpr int T = 4;
        std::vector<float> h_log_row(kMoeNumExperts);
        for (auto& v : h_log_row) v = dist(rng);
        // Repeat identical row across all 4 batch rows -> each selected expert MUST have count == 4!
        std::vector<float> h_log(size_t(T) * kMoeNumExperts);
        for (int t = 0; t < T; ++t) {
            std::copy(h_log_row.begin(), h_log_row.end(), h_log.begin() + size_t(t) * kMoeNumExperts);
        }
        DevBuf<float> d_log(h_log.size()), d_tw(size_t(T) * kMoeTopK);
        DevBuf<int32_t> d_ti(size_t(T) * kMoeTopK);
        d_log.upload(h_log.data());
        d_banks.zero();
        RouteCounterCtrl c0{0u, 1u, 0u, 0u};
        d_ctrl.upload(&c0, 1);

        moe_router_softmax_topk(d_log.ptr, d_ti.ptr, d_tw.ptr, T, kMoeNumExperts, kMoeTopK, nullptr,
                                d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, 5u * kMoeNumExperts);
        hip_check(hipDeviceSynchronize(), "rc topk dup");
        std::vector<int32_t> h_ti(size_t(T) * kMoeTopK);
        d_ti.download(h_ti.data());
        d_banks.download(h_banks.data());
        std::vector<uint32_t> bank0(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        std::vector<uint32_t> bank1(h_banks.begin() + kRouteCounterBankElems, h_banks.end());
        check_hist(bank0, 5u, h_ti, 1u, "softmax_topk_256 dup4");
        if (sum_range(bank0, 0, kRouteCounterBankElems) != static_cast<uint64_t>(T * kMoeTopK) ||
            sum_range(bank1, 0, kRouteCounterBankElems) != 0ull) {
            throw std::runtime_error("softmax_topk_256 dup4: unexpected total count or bank1 spill");
        }
        // Generic fallback (E=64, K=4)
        DevBuf<float> d_log64(2 * 64), d_tw64(2 * 4);
        DevBuf<int32_t> d_ti64(2 * 4);
        d_log64.upload(h_log.data(), 2 * 64);
        d_banks.zero();
        moe_router_softmax_topk(d_log64.ptr, d_ti64.ptr, d_tw64.ptr, 2, 64, 4, nullptr,
                                d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, 12u * kMoeNumExperts);
        hip_check(hipDeviceSynchronize(), "rc topk generic");
        std::vector<int32_t> h_ti64(8);
        d_ti64.download(h_ti64.data());
        d_banks.download(h_banks.data());
        bank0.assign(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        check_hist(bank0, 12u, h_ti64, 1u, "softmax_topk_generic");
    }

    // 2. moe_router_f32_fused_decode (done_counter != nullptr AND done_counter == nullptr -> exact 1x count!)
    //    plus moe_router_and_shexp_decode_q8_0 & moe_router_and_shexp_decode_f16 (1-launch + fallback)
    std::vector<float> h_wrtr(size_t(kMoeNumExperts) * kHidden), h_x(size_t(8) * kHidden), h_wginp(kHidden);
    std::vector<uint16_t> h_x16(size_t(8) * kHidden);
    for (auto& v : h_wrtr)  v = dist(rng) * 0.05f;
    for (auto& v : h_wginp) v = dist(rng) * 0.05f;
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = dist(rng) * 0.5f;
        h_x16[i] = f32_to_fp16(h_x[i]);
    }
    DevBuf<float> d_wrtr(h_wrtr.size()), d_x(h_x.size()), d_wginp(h_wginp.size());
    DevBuf<__half> d_x16(h_x16.size());
    DevBuf<BlockQ8_1> d_xq8(size_t(8) * (kHidden / 32));
    d_wrtr.upload(h_wrtr.data()); d_x.upload(h_x.data()); d_wginp.upload(h_wginp.data());
    hip_check(hipMemcpy(d_x16.ptr, h_x16.data(), h_x16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "rc x16");
    quant_q8_1_vec(d_x.ptr, d_xq8.ptr, 8, kHidden);

    std::vector<uint8_t> rg, ru, rd;
    std::vector<float> tmp;
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, rg, tmp);
    make_q8_0_matrix(rng, kSharedIntermediate, kHidden, 0.04f, ru, tmp);
    make_q8_0_matrix(rng, kHidden, kSharedIntermediate, 0.04f, rd, tmp);
    DevBuf<uint8_t> d_gp(rg.size()), d_up(ru.size()), d_dp(rd.size());
    DevBuf<uint8_t> d_gs(rg.size()), d_us(ru.size()), d_ds(rd.size());
    d_gp.upload(rg.data()); d_up.upload(ru.data()); d_dp.upload(rd.data());
    repack_q8_0_to_soa(TensorRef{d_gp.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1}, d_gs.ptr);
    repack_q8_0_to_soa(TensorRef{d_up.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1}, d_us.ptr);
    repack_q8_0_to_soa(TensorRef{d_dp.ptr, GgmlType::Q8_0, kHidden, kSharedIntermediate, 1}, d_ds.ptr);
    TensorRef wg{d_gs.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
    TensorRef wu{d_us.ptr, GgmlType::Q8_0, kSharedIntermediate, kHidden, 1, true};
    TensorRef wd{d_ds.ptr, GgmlType::Q8_0, kHidden, kSharedIntermediate, 1, true};

    DevBuf<float> d_rlog(size_t(8) * kMoeNumExperts), d_tw(size_t(8) * kMoeTopK);
    DevBuf<int32_t> d_ti(size_t(8) * kMoeTopK);
    DevBuf<float> d_gsc(8), d_sh(size_t(8) * kSharedIntermediate), d_sout(size_t(8) * kHidden);
    DevBuf<__half> d_sh16(size_t(8) * kSharedIntermediate);
    DevBuf<uint32_t> d_bar(4), d_cnt(8);
    d_bar.zero(); d_cnt.zero();

    RouteCounterCtrl c0{0u, 1u, 0u, 0u};
    d_ctrl.upload(&c0, 1);

    for (bool use_done : {true, false}) {
        for (int B : {1, 4}) {
            d_banks.zero();
            moe_router_f32_fused_decode(d_wrtr.ptr, d_x.ptr, d_ti.ptr, d_tw.ptr, d_rlog.ptr,
                                        B, kMoeNumExperts, kHidden, kMoeTopK, nullptr,
                                        use_done ? d_cnt.ptr : nullptr, true,
                                        d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, 3u * kMoeNumExperts);
            hip_check(hipDeviceSynchronize(), "rc fused_decode");
            std::vector<int32_t> h_ti(size_t(B) * kMoeTopK);
            d_ti.download(h_ti.data(), h_ti.size());
            d_banks.download(h_banks.data());
            std::vector<uint32_t> b0(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
            check_hist(b0, 3u, h_ti, 1u, use_done ? "fused_decode 1L" : "fused_decode 2L");
            if (sum_range(b0, 0, kRouteCounterBankElems) != static_cast<uint64_t>(B * kMoeTopK)) {
                throw std::runtime_error("fused_decode: total hit count mismatch");
            }
        }
    }

    for (int B : {1, 2, 4, 8}) {
        d_banks.zero();
        moe_router_and_shexp_decode_q8_0(d_wrtr.ptr, wg, wu, wd, d_wginp.ptr, d_x.ptr, d_xq8.ptr,
            d_rlog.ptr, d_ti.ptr, d_tw.ptr, d_gsc.ptr, d_sh.ptr, d_sout.ptr,
            d_bar.ptr, d_cnt.ptr, nullptr, true, B,
            d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, 19u * kMoeNumExperts);
        hip_check(hipDeviceSynchronize(), "rc rtr+se q8");
        std::vector<int32_t> h_ti(size_t(B) * kMoeTopK);
        d_ti.download(h_ti.data(), h_ti.size());
        d_banks.download(h_banks.data());
        std::vector<uint32_t> b0(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        check_hist(b0, 19u, h_ti, 1u, "rtr+shexp_q8");

        d_banks.zero();
        moe_router_and_shexp_decode_f16(d_wrtr.ptr, wg, wu, wd, d_wginp.ptr, d_x.ptr, d_x16.ptr,
            d_rlog.ptr, d_ti.ptr, d_tw.ptr, d_gsc.ptr, d_sh16.ptr, d_sout.ptr,
            d_bar.ptr, d_cnt.ptr, nullptr, true, B,
            d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, 27u * kMoeNumExperts);
        hip_check(hipDeviceSynchronize(), "rc rtr+se f16");
        d_ti.download(h_ti.data(), h_ti.size());
        d_banks.download(h_banks.data());
        b0.assign(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        check_hist(b0, 27u, h_ti, 1u, "rtr+shexp_f16");
    }

    // 3. Bank 0 <-> 1 rotation under HIP graph replay WITHOUT recapture + zero_inactive_bank
    {
        hipStream_t st = nullptr;
        hip_check(hipStreamCreate(&st), "rc g st");
        d_banks.zero();
        RouteCounterCtrl ctrl_host{0u, 1u, 0u, 0u};
        d_ctrl.upload(&ctrl_host, 1);

        hipGraph_t gr = nullptr;
        hipGraphExec_t ge = nullptr;
        hip_check(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal), "rc g beg");
        moe_router_and_shexp_decode_f16(d_wrtr.ptr, wg, wu, wd, d_wginp.ptr, d_x.ptr, d_x16.ptr,
            d_rlog.ptr, d_ti.ptr, d_tw.ptr, d_gsc.ptr, d_sh16.ptr, d_sout.ptr,
            d_bar.ptr, d_cnt.ptr, st, true, 4,
            d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, 7u * kMoeNumExperts);
        moe_router_softmax_topk(d_rlog.ptr, d_ti.ptr, d_tw.ptr, 4, kMoeNumExperts, kMoeTopK, st,
            d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, 39u * kMoeNumExperts);
        hip_check(hipStreamEndCapture(st, &gr), "rc g end");
        hip_check(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "rc g inst");
        hip_check(hipGraphDestroy(gr), "rc g dst");

        // 3 replays into bank 0
        for (int r = 0; r < 3; ++r) hip_check(hipGraphLaunch(ge, st), "rc g b0");
        hip_check(hipStreamSynchronize(st), "rc g b0 sync");
        std::vector<int32_t> h_ti(4 * kMoeTopK);
        d_ti.download(h_ti.data(), h_ti.size());
        d_banks.download(h_banks.data());
        std::vector<uint32_t> b0(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        std::vector<uint32_t> b1(h_banks.begin() + kRouteCounterBankElems, h_banks.end());
        check_hist(b0, 7u,  h_ti, 3u, "graph bank0 L7");
        check_hist(b0, 39u, h_ti, 3u, "graph bank0 L39");
        if (sum_range(b1, 0, kRouteCounterBankElems) != 0ull) throw std::runtime_error("graph bank1 expected 0");

        // Flip active_bank -> 1 via async H2D WITHOUT recapturing graph; replay 2x
        ctrl_host.active_bank = 1u;
        hip_check(hipMemcpyAsync(d_ctrl.ptr, &ctrl_host, sizeof(ctrl_host), hipMemcpyHostToDevice, st), "rc flip1");
        for (int r = 0; r < 2; ++r) hip_check(hipGraphLaunch(ge, st), "rc g b1");
        hip_check(hipStreamSynchronize(st), "rc g b1 sync");
        d_banks.download(h_banks.data());
        b0.assign(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        b1.assign(h_banks.begin() + kRouteCounterBankElems, h_banks.end());
        check_hist(b0, 7u,  h_ti, 3u, "graph bank0 frozen");
        check_hist(b1, 7u,  h_ti, 2u, "graph bank1 L7");
        check_hist(b1, 39u, h_ti, 2u, "graph bank1 L39");

        // Zero inactive bank (bank 0) while active_bank == 1, then flip back to 0 and replay 1x
        moe_route_counter_zero_inactive_bank(d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, st);
        ctrl_host.active_bank = 0u;
        hip_check(hipMemcpyAsync(d_ctrl.ptr, &ctrl_host, sizeof(ctrl_host), hipMemcpyHostToDevice, st), "rc flip0");
        hip_check(hipGraphLaunch(ge, st), "rc g b0_2");
        hip_check(hipStreamSynchronize(st), "rc g b0_2 sync");
        d_banks.download(h_banks.data());
        b0.assign(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        b1.assign(h_banks.begin() + kRouteCounterBankElems, h_banks.end());
        check_hist(b0, 7u,  h_ti, 1u, "graph bank0 reset+1");
        check_hist(b1, 7u,  h_ti, 2u, "graph bank1 preserved");

        (void)hipGraphExecDestroy(ge);
        (void)hipStreamDestroy(st);
    }

    // 4. Bounded sampling (1/8 via sample_mask=7 + advance_step, plus enabled=0 skip) under HIP graph replay
    {
        hipStream_t st = nullptr;
        hip_check(hipStreamCreate(&st), "rc s st");
        d_banks.zero();
        RouteCounterCtrl ctrl_host{0u, 1u, 7u, 0u}; // 1/8 sampling
        d_ctrl.upload(&ctrl_host, 1);

        hipGraph_t gr = nullptr;
        hipGraphExec_t ge = nullptr;
        hip_check(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal), "rc s beg");
        moe_route_counter_advance_step(d_ctrl.ptr, st);
        for (int l = 0; l < kRouteCounterLayers; ++l) {
            moe_router_and_shexp_decode_f16(d_wrtr.ptr, wg, wu, wd, d_wginp.ptr, d_x.ptr, d_x16.ptr,
                d_rlog.ptr, d_ti.ptr, d_tw.ptr, d_gsc.ptr, d_sh16.ptr, d_sout.ptr,
                d_bar.ptr, d_cnt.ptr, st, true, 1,
                d_banks.ptr, d_ctrl.ptr, kRouteCounterBankElems, static_cast<uint32_t>(l * kMoeNumExperts));
        }
        hip_check(hipStreamEndCapture(st, &gr), "rc s end");
        hip_check(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "rc s inst");
        hip_check(hipGraphDestroy(gr), "rc s dst");

        // 16 replays -> step_ticket becomes 1..16 -> ticks 8 and 16 satisfy (ticket & 7) == 0 -> exact 2/16!
        for (int s = 0; s < 16; ++s) hip_check(hipGraphLaunch(ge, st), "rc s launch");
        hip_check(hipStreamSynchronize(st), "rc s sync");
        d_banks.download(h_banks.data());
        std::vector<uint32_t> b0(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        const uint64_t tot_s8 = sum_range(b0, 0, kRouteCounterBankElems);
        if (tot_s8 != static_cast<uint64_t>(2 * kRouteCounterLayers * kMoeTopK)) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "sampling 1/8 expected %llu got %llu",
                          static_cast<unsigned long long>(2 * kRouteCounterLayers * kMoeTopK),
                          static_cast<unsigned long long>(tot_s8));
            throw std::runtime_error(msg);
        }
        // Disable counting without recapturing graph -> 8 more replays MUST add 0 counts!
        ctrl_host.enabled = 0u;
        hip_check(hipMemcpyAsync(d_ctrl.ptr, &ctrl_host, sizeof(ctrl_host), hipMemcpyHostToDevice, st), "rc dis");
        for (int s = 0; s < 8; ++s) hip_check(hipGraphLaunch(ge, st), "rc s dis launch");
        hip_check(hipStreamSynchronize(st), "rc s dis sync");
        d_banks.download(h_banks.data());
        b0.assign(h_banks.begin(), h_banks.begin() + kRouteCounterBankElems);
        if (sum_range(b0, 0, kRouteCounterBankElems) != tot_s8) {
            throw std::runtime_error("sampling disabled=0 still incremented counters!");
        }
        (void)hipGraphExecDestroy(ge);
        (void)hipStreamDestroy(st);
    }

    // 5. Prefill-vs-Decode separation + standalone moe_count_logical_routes & bank-aware moe_offload_remap_and_count
    {
        DevBuf<uint32_t> d_pf_banks(kRouteCounterTotalElems), d_dec_banks(kRouteCounterTotalElems);
        DevBuf<RouteCounterCtrl> d_pf_ctrl(1), d_dec_ctrl(1);
        d_pf_banks.zero(); d_dec_banks.zero();
        RouteCounterCtrl c_pf{0u, 1u, 0u, 0u}, c_dec{1u, 1u, 0u, 0u};
        d_pf_ctrl.upload(&c_pf, 1); d_dec_ctrl.upload(&c_dec, 1);

        constexpr int T_pf = 64;
        std::vector<float> h_pf_log(size_t(T_pf) * kMoeNumExperts);
        for (auto& v : h_pf_log) v = dist(rng);
        DevBuf<float> d_pf_log(h_pf_log.size()), d_pf_tw(size_t(T_pf) * kMoeTopK);
        DevBuf<int32_t> d_pf_ti(size_t(T_pf) * kMoeTopK), d_remapped(size_t(T_pf) * kMoeTopK);
        d_pf_log.upload(h_pf_log.data());

        moe_router_softmax_topk(d_pf_log.ptr, d_pf_ti.ptr, d_pf_tw.ptr, T_pf, kMoeNumExperts, kMoeTopK, nullptr,
                                d_pf_banks.ptr, d_pf_ctrl.ptr, kRouteCounterBankElems, 10u * kMoeNumExperts);
        moe_router_and_shexp_decode_f16(d_wrtr.ptr, wg, wu, wd, d_wginp.ptr, d_x.ptr, d_x16.ptr,
            d_rlog.ptr, d_ti.ptr, d_tw.ptr, d_gsc.ptr, d_sh16.ptr, d_sout.ptr,
            d_bar.ptr, d_cnt.ptr, nullptr, true, 1,
            d_dec_banks.ptr, d_dec_ctrl.ptr, kRouteCounterBankElems, 10u * kMoeNumExperts);
        hip_check(hipDeviceSynchronize(), "rc pf/dec iso");

        std::vector<uint32_t> h_pf(kRouteCounterTotalElems), h_dec(kRouteCounterTotalElems);
        d_pf_banks.download(h_pf.data()); d_dec_banks.download(h_dec.data());
        if (sum_range(h_pf, 0, kRouteCounterBankElems) != static_cast<uint64_t>(T_pf * kMoeTopK) ||
            sum_range(h_pf, kRouteCounterBankElems, kRouteCounterTotalElems) != 0ull) {
            throw std::runtime_error("prefill bank mismatch");
        }
        if (sum_range(h_dec, 0, kRouteCounterBankElems) != 0ull ||
            sum_range(h_dec, kRouteCounterBankElems, kRouteCounterTotalElems) != static_cast<uint64_t>(kMoeTopK)) {
            throw std::runtime_error("decode bank mismatch");
        }

        // Verify standalone moe_count_logical_routes matches fused prefill counts bit-for-bit!
        DevBuf<uint32_t> d_ab(1);
        uint32_t b_idx = 1u;
        d_ab.upload(&b_idx, 1);
        moe_route_counter_zero_bank(d_pf_banks.ptr, 1u, kRouteCounterBankElems, nullptr);
        moe_count_logical_routes(d_pf_ti.ptr, d_pf_banks.ptr, d_ab.ptr, kRouteCounterBankElems,
                                 10u * kMoeNumExperts, T_pf * kMoeTopK, kMoeNumExperts, nullptr, 1u);
        hip_check(hipDeviceSynchronize(), "rc standalone");
        d_pf_banks.download(h_pf.data());
        for (int e = 0; e < kMoeNumExperts; ++e) {
            const uint32_t fused_v = h_pf[10u * kMoeNumExperts + e];
            const uint32_t stand_v = h_pf[kRouteCounterBankElems + 10u * kMoeNumExperts + e];
            if (fused_v != stand_v) {
                throw std::runtime_error("standalone moe_count_logical_routes mismatch vs fused");
            }
        }

        // Verify bank-aware moe_offload_remap_and_count matches too
        moe_route_counter_zero_bank(d_pf_banks.ptr, 1u, kRouteCounterBankElems, nullptr);
        c_pf.active_bank = 1u;
        d_pf_ctrl.upload(&c_pf, 1);
        moe_offload_remap_and_count(d_pf_ti.ptr, nullptr, nullptr, d_pf_banks.ptr, d_remapped.ptr,
                                    T_pf * kMoeTopK, kMoeNumExperts, nullptr,
                                    d_pf_ctrl.ptr, kRouteCounterBankElems, 10u * kMoeNumExperts);
        hip_check(hipDeviceSynchronize(), "rc offload remap bank");
        d_pf_banks.download(h_pf.data());
        for (int e = 0; e < kMoeNumExperts; ++e) {
            if (h_pf[10u * kMoeNumExperts + e] != h_pf[kRouteCounterBankElems + 10u * kMoeNumExperts + e]) {
                throw std::runtime_error("bank-aware moe_offload_remap_and_count mismatch vs fused");
            }
        }
    }

    std::printf("  [Test G] Exact 40x256 logical route counters (duplicates, 1L/2L/fallback, HIP-Graph bank 0<->1 flip, 1/8 sampling + disable, prefill/decode isolation, standalone & offload remap): [PASS]\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto info = g4::gpu_arch::query_gpu_arch();
        std::printf("=== Qwen4-35B-A3B Phase 3A HC / PLE / GDN / MoE Unit Tests ===\n");
        std::printf("Active GPU: dev=%d arch=%s wave=%d\n", info.device_id, info.gcn_arch_name, info.warp_size);

        bool tree_only = false;
        bool d5_only = false;
        bool bench_opt1 = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--tree-only") == 0)  tree_only = true;
            if (std::strcmp(argv[i], "--d5-only") == 0)    d5_only = true;
            if (std::strcmp(argv[i], "--bench-opt1") == 0) bench_opt1 = true;
        }
        if (bench_opt1) {
            bench_opt1_cold_interleaved();
            return 0;
        }
        if (tree_only) {
            test_tree_ple_and_gdn();
            std::printf("=== TREE TESTS PASSED (100%%) ===\n");
            return 0;
        }
        if (d5_only) {
            test_d5_f16_hc_shexp_gdn();
            test_route_counters();
            bench_d5_f16_vs_q8_0();
            std::printf("=== D5 F16 + ROUTE COUNTER TESTS PASSED (100%%) ===\n");
            return 0;
        }

        test_ple_hash_and_cache();
        test_ple_gpu_forward_and_dilated_conv();
        test_hyper_connections();
        test_hc_epilogue_and_1barrier();
        test_gated_deltanet();
        test_tree_ple_and_gdn();
        test_moe_router_shared_and_buckets();
        test_gdn_bf16_state_drift();
        test_d5_f16_hc_shexp_gdn();
        test_route_counters();
        bench_b1_decode_micro();
        bench_d5_f16_vs_q8_0();

        std::printf("=== ALL TESTS PASSED (100%%) ===\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TEST FAILED: %s\n", e.what());
        return 1;
    }
}
