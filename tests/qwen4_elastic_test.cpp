#include "g4/model.hpp"
#include "g4/cpu_moe_q4.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/lut_tables.hpp"
#include "qwen4_offload.hpp"
#include "qwen4_cpu_expert.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string key;
    bool had_prev = false;
    std::string prev;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* p = std::getenv(k)) {
            had_prev = true;
            prev = p;
        }
        set_env_var(k, v);
    }
    ~ScopedEnv() {
        set_env_var(key.c_str(), had_prev ? prev.c_str() : nullptr);
    }
};

uint16_t encode_f16(float f) {
    return g4::qwen4::kv_host_f32_to_fp16(f);
}

bool float_bits_equal(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    if (a == 0.0f && b == 0.0f) return true;
    return ua == ub;
}

void test_cpu_geometry() {
    const std::array<size_t, 3> grans = {4096u, 65536u, 2097152u};
    // f16: 2 heads * 256 * 64 * 2 B = 65536 B/plane/page.
    // mixed K8V4 approx: Q8_0 (2*256*64/32*34 = 34816 B) vs Q4_0 (2*256*64/32*18 = 18432 B).
    const std::array<std::pair<size_t, size_t>, 2> kv_fmts = {{{65536u, 65536u}, {34816u, 18432u}}};
    const size_t iq3_xxs_stride = 512u * g4::quant::ggml_row_bytes(g4::quant::GgmlType::IQ3_XXS, 2048);

    for (size_t gran : grans) {
        for (auto [kp, vp] : kv_fmts) {
            const auto g_small = g4::qwen4::compute_elastic_geometry(
                gran, 64u, kp, vp, 16ull << 20, iq3_xxs_stride);
            require(g_small.unit_bytes >= gran && (g_small.unit_bytes % gran) == 0u,
                    "small geometry unit_bytes must be a multiple of vmm_gran");
            require(g_small.pages_per_slab >= 1u && g_small.pages_per_slab <= 64u,
                    "small geometry pages_per_slab out of range");
            require(g_small.group_experts >= 16u && g_small.group_experts <= 256u &&
                    (g_small.group_experts & (g_small.group_experts - 1u)) == 0u,
                    "small geometry group_experts must be power of two in [16, 256]");
            require(g_small.kv_min_handles > 0u && g_small.kv_min_handles <= g_small.kv_max_handles,
                    "small geometry handle count invalid");

            const auto g_large = g4::qwen4::compute_elastic_geometry(
                gran, 12500u, kp, vp, 512ull << 20, iq3_xxs_stride);
            require(g_large.unit_bytes >= gran && (g_large.unit_bytes % gran) == 0u,
                    "large geometry unit_bytes must be a multiple of vmm_gran");
            require(g_large.group_experts >= 16u && g_large.group_experts <= 256u &&
                    (g_large.group_experts & (g_large.group_experts - 1u)) == 0u,
                    "large geometry group_experts must be power of two in [16, 256]");
        }
    }
    std::cout << "[PASS] CPU geometry unit checks (4 KiB / 64 KiB / 2 MiB, f16 & K8V4)\n";
}

void test_prefill_dma_budget() {
    using Offload = g4::qwen4::ExpertOffload;
    Offload::Strides strides{};
    for (auto& layer : strides) layer = {430080, 430080, 467968};
    const uint64_t two = Offload::prefill_dma_staging_bytes(strides, 2);
    const uint64_t four = Offload::prefill_dma_staging_bytes(strides, 4);
    require(Offload::prefill_dma_batch_for_budget(strides, two - 1) == 1, "DMA width 2 exceeded budget");
    require(Offload::prefill_dma_batch_for_budget(strides, two) == 2, "DMA width 2 did not fit its budget");
    require(Offload::prefill_dma_batch_for_budget(strides, four - 1) == 2, "DMA width 4 exceeded budget");
    require(Offload::prefill_dma_batch_for_budget(strides, four) == 4, "DMA width 4 did not fit its budget");
    std::cout << "[PASS] Prefill DMA budget boundaries\n";
}

void test_cpu_simd_bit_exact() {
    const g4::CpuMoeIsa host_isa = g4::detect_cpu_moe_isa();
    std::vector<g4::CpuMoeIsa> isas = {g4::CpuMoeIsa::scalar};
    if (host_isa == g4::CpuMoeIsa::avx2 ||
        host_isa == g4::CpuMoeIsa::avx512 ||
        host_isa == g4::CpuMoeIsa::avx512_vnni) {
        isas.push_back(g4::CpuMoeIsa::avx2);
    }
    if (host_isa == g4::CpuMoeIsa::avx512_vnni) {
        isas.push_back(g4::CpuMoeIsa::avx512_vnni);
    }

    std::mt19937 rng(20261206u);
    std::uniform_real_distribution<float> fdist(-12.0f, 12.0f);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> sdist(-0.5f, 0.5f);

    // 1. Test cpu_activation exact equality (half_scale = false and true, including ties/zero).
    std::array<float, 2048> x{};
    for (float& v : x) v = fdist(rng);
    for (int j = 0; j < 32; ++j) x[size_t(j)] = 0.0f; // all-zero block
    x[32] = 1.5f; x[33] = -1.5f; x[34] = 2.5f; x[35] = -2.5f;

    for (bool half_scale : {false, true}) {
        for (int b = 0; b < 64; ++b) {
            const auto ref = g4::qwen4::cpu_activation(x.data() + b * 32, half_scale, g4::CpuMoeIsa::scalar);
            for (g4::CpuMoeIsa isa : isas) {
                const auto got = g4::qwen4::cpu_activation(x.data() + b * 32, half_scale, isa);
                require(float_bits_equal(ref.scale, got.scale), "cpu_activation scale mismatch");
                require(float_bits_equal(ref.sum, got.sum), "cpu_activation sum mismatch");
                require(std::memcmp(ref.values, got.values, 32) == 0, "cpu_activation qs mismatch");
            }
        }
    }

    std::array<g4::qwen4::CpuActivationBlock, 64> x_blk{};
    for (int b = 0; b < 64; ++b) {
        x_blk[size_t(b)] = g4::qwen4::cpu_activation(x.data() + b * 32, false, g4::CpuMoeIsa::scalar);
    }

    // 2. Test bit-exact row dots across all 5 SIMD dtypes for both (2048, 32) and (512, 16).
    using g4::quant::GgmlType;
    const std::array<GgmlType, 5> dtypes = {
        GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::IQ4_XS, GgmlType::IQ3_XXS, GgmlType::IQ3_S
    };
    const std::array<std::pair<int, unsigned>, 2> shapes = {{{2048, 32u}, {512, 16u}}};

    for (GgmlType dt : dtypes) {
        const auto tr = g4::quant::ggml_type_traits(dt);
        for (auto [cols, lanes] : shapes) {
            const size_t nblk = size_t(cols / tr.block_elements);
            const size_t rb = g4::quant::ggml_row_bytes(dt, cols);
            std::vector<uint8_t> row(rb);
            for (int trial = 0; trial < 8; ++trial) {
                for (uint8_t& by : row) by = static_cast<uint8_t>(bdist(rng));
                // Replace leading FP16 block scales with clean finite values (avoid NaN/Inf).
                for (size_t bi = 0; bi < nblk; ++bi) {
                    uint8_t* bp = row.data() + bi * size_t(tr.block_bytes);
                    const uint16_t d = encode_f16(sdist(rng));
                    std::memcpy(bp, &d, sizeof(d));
                    if (dt == GgmlType::Q4_K || dt == GgmlType::Q5_K) {
                        const uint16_t dmin = encode_f16(sdist(rng));
                        std::memcpy(bp + 2, &dmin, sizeof(dmin));
                    }
                }
                const float ref = g4::qwen4::cpu_expert_row_dot(
                    dt, row.data(), cols, x.data(), x_blk.data(), lanes, g4::CpuMoeIsa::scalar);
                require(std::isfinite(ref), "scalar row dot nonfinite");
                for (g4::CpuMoeIsa isa : isas) {
                    const float got = g4::qwen4::cpu_expert_row_dot(
                        dt, row.data(), cols, x.data(), x_blk.data(), lanes, isa);
                    if (!float_bits_equal(ref, got)) {
                        std::cerr << "SIMD dot mismatch dtype=" << tr.name
                                  << " cols=" << cols << " isa=" << g4::cpu_moe_isa_name(isa)
                                  << " ref=" << std::setprecision(9) << ref
                                  << " got=" << got << '\n';
                        require(false, "SIMD cpu_quant_dot not bit-exact with scalar");
                    }
                }
            }
        }
    }
    std::cout << "[PASS] CPU SIMD bit-exact checks (host_isa=" << g4::cpu_moe_isa_name(host_isa)
              << ", dtypes=Q4_K/Q5_K/IQ4_XS/IQ3_XXS/IQ3_S)\n";
}

void test_gpu_vs_cpu_expert_dtypes() {
    (void)g4::quant::get_device_luts();
    using g4::quant::GgmlType;
    const std::array<std::pair<GgmlType, GgmlType>, 5> pairs = {{
        {GgmlType::IQ3_XXS, GgmlType::IQ3_S},
        {GgmlType::IQ4_XS,  GgmlType::Q4_K},
        {GgmlType::IQ3_S,   GgmlType::IQ4_XS},
        {GgmlType::Q4_K,    GgmlType::Q5_K},
        {GgmlType::Q5_K,    GgmlType::Q4_K},
    }};
    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> sdist(-0.002f, 0.002f);

    std::vector<float> h_x(2048);
    for (float& v : h_x) v = fdist(rng);

    auto make_weights = [&](GgmlType dt, int rows, int cols) {
        const auto tr = g4::quant::ggml_type_traits(dt);
        const size_t rb = g4::quant::ggml_row_bytes(dt, cols);
        const size_t nblk = size_t(cols / tr.block_elements);
        std::vector<uint8_t> buf(size_t(rows) * rb);
        for (uint8_t& by : buf) by = static_cast<uint8_t>(bdist(rng));
        for (int r = 0; r < rows; ++r) {
            for (size_t bi = 0; bi < nblk; ++bi) {
                uint8_t* bp = buf.data() + size_t(r) * rb + bi * size_t(tr.block_bytes);
                uint16_t d = encode_f16(sdist(rng));
                std::memcpy(bp, &d, 2);
                if (dt == GgmlType::Q4_K || dt == GgmlType::Q5_K) {
                    uint16_t dm = encode_f16(sdist(rng));
                    std::memcpy(bp + 2, &dm, 2);
                }
            }
        }
        return buf;
    };

    float *d_x = nullptr, *d_hid = nullptr, *d_out = nullptr, *d_wt = nullptr;
    int32_t* d_ids = nullptr;
    g4::quant::BlockQ8_1* d_xq8 = nullptr;
    require(hipMalloc(&d_x, 2048 * sizeof(float)) == hipSuccess, "malloc d_x");
    require(hipMalloc(&d_xq8, 64 * sizeof(g4::quant::BlockQ8_1)) == hipSuccess, "malloc d_xq8");
    require(hipMalloc(&d_hid, 8 * 512 * sizeof(float)) == hipSuccess, "malloc d_hid");
    require(hipMalloc(&d_out, 2048 * sizeof(float)) == hipSuccess, "malloc d_out");
    require(hipMalloc(&d_ids, 8 * sizeof(int32_t)) == hipSuccess, "malloc d_ids");
    require(hipMalloc(&d_wt, 8 * sizeof(float)) == hipSuccess, "malloc d_wt");

    std::array<int32_t, 8> h_ids = {0, -1, -1, -1, -1, -1, -1, -1};
    std::array<float, 8> h_wt = {1.0f, 0, 0, 0, 0, 0, 0, 0};
    require(hipMemcpy(d_x, h_x.data(), 2048 * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cpy x");
    require(hipMemcpy(d_ids, h_ids.data(), 8 * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "cpy ids");
    require(hipMemcpy(d_wt, h_wt.data(), 8 * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cpy wt");
    g4::quant::quant_q8_1_vec(d_x, d_xq8, 1, 2048, nullptr);
    std::vector<g4::quant::BlockQ8_1> h_xq8(64);
    require(hipMemcpy(h_xq8.data(), d_xq8, 64 * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost) == hipSuccess, "cpy xq8");

    g4::CpuMoePool pool(2);
    g4::qwen4::CpuExpertBatch cb;
    for (auto [gu_dt, dn_dt] : pairs) {
        auto h_g = make_weights(gu_dt, 512, 2048);
        auto h_u = make_weights(gu_dt, 512, 2048);
        auto h_d = make_weights(dn_dt, 2048, 512);
        void *d_g = nullptr, *d_u = nullptr, *d_dn = nullptr;
        require(hipMalloc(&d_g, h_g.size()) == hipSuccess &&
                hipMalloc(&d_u, h_u.size()) == hipSuccess &&
                hipMalloc(&d_dn, h_d.size()) == hipSuccess, "malloc w");
        require(hipMemcpy(d_g, h_g.data(), h_g.size(), hipMemcpyHostToDevice) == hipSuccess &&
                hipMemcpy(d_u, h_u.data(), h_u.size(), hipMemcpyHostToDevice) == hipSuccess &&
                hipMemcpy(d_dn, h_d.data(), h_d.size(), hipMemcpyHostToDevice) == hipSuccess, "cpy w");

        g4::quant::TensorRef rg{d_g, gu_dt, 512, 2048, 1};
        g4::quant::TensorRef ru{d_u, gu_dt, 512, 2048, 1};
        g4::quant::TensorRef rd{d_dn, dn_dt, 2048, 512, 1};
        g4::quant::quant_moe_gate_up_silu(rg, ru, d_x, d_ids, d_hid, 1, 8, nullptr, g4::quant::GemvActMode::q8_1_dp4a);
        g4::quant::quant_moe_down_weighted_sum(rd, d_hid, d_ids, d_wt, d_out, 1, 8, nullptr, false,
                                               g4::quant::GemvActMode::q8_1_dp4a, false);
        require(hipDeviceSynchronize() == hipSuccess, "sync gpu expert");

        std::vector<float> gpu_hid(512), gpu_out(2048), cpu_out(2048);
        require(hipMemcpy(gpu_hid.data(), d_hid, 512 * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "rd hid");
        require(hipMemcpy(gpu_out.data(), d_out, 2048 * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "rd out");

        cb.gate_ptrs[0] = h_g.data();
        cb.up_ptrs[0] = h_u.data();
        cb.down_ptrs[0] = h_d.data();
        cb.slots[0] = 0;
        cb.evaluate_resolved(pool, gu_dt, gu_dt, dn_dt, 1, 1, h_x.data(), h_xq8.data(),
                             cpu_out.data(), true, false, true);
        float max_h = 0.f, max_o = 0.f, peak_h = 0.f, peak_o = 0.f;
        for (int i = 0; i < 512; ++i) {
            peak_h = std::max(peak_h, std::fabs(gpu_hid[i]));
            max_h = std::max(max_h, std::fabs(gpu_hid[i] - cb.mid[i]));
        }
        for (int i = 0; i < 2048; ++i) {
            peak_o = std::max(peak_o, std::fabs(gpu_out[i]));
            max_o = std::max(max_o, std::fabs(gpu_out[i] - cpu_out[i]));
        }
        if (gu_dt == GgmlType::IQ3_XXS) {
            std::vector<float> cold_outputs(8 * 2048);
            for (size_t slot : {1u, 3u, 5u, 7u}) {
                std::copy(gpu_out.begin(), gpu_out.end(), cold_outputs.begin() + slot * 2048);
            }
            float* d_cold = nullptr;
            require(hipMalloc(&d_cold, cold_outputs.size() * sizeof(float)) == hipSuccess, "malloc cold slots");
            require(hipMemcpy(d_cold, cold_outputs.data(), cold_outputs.size() * sizeof(float),
                              hipMemcpyHostToDevice) == hipSuccess, "copy cold slots");
            const std::array<int32_t, 8> full_ids{};
            const std::array<int32_t, 8> masked_ids{0, -1, 0, -1, 0, -1, 0, -1};
            const std::array<float, 8> weights{0.4834f, 0.2416f, 0.1261f, 0.0553f, 0.0397f, 0.0324f, 0.0132f, 0.0083f};
            require(hipMemcpy(d_ids, full_ids.data(), sizeof(full_ids), hipMemcpyHostToDevice) == hipSuccess, "copy full IDs");
            require(hipMemcpy(d_wt, weights.data(), sizeof(weights), hipMemcpyHostToDevice) == hipSuccess, "copy weights");
            g4::quant::quant_moe_gate_up_silu(rg, ru, d_x, d_ids, d_hid, 1, 8, nullptr, g4::quant::GemvActMode::q8_1_dp4a);
            g4::quant::quant_moe_down_weighted_sum(rd, d_hid, d_ids, d_wt, d_out, 1, 8);
            std::vector<float> full(2048), split(2048);
            require(hipMemcpy(full.data(), d_out, full.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "read full reduction");
            require(hipMemcpy(d_ids, masked_ids.data(), sizeof(masked_ids), hipMemcpyHostToDevice) == hipSuccess, "copy masked IDs");
            g4::quant::quant_moe_down_weighted_sum(rd, d_hid, d_ids, d_wt, d_out, 1, 8, nullptr, false,
                g4::quant::GemvActMode::q8_1_dp4a, false, d_cold);
            require(hipMemcpy(split.data(), d_out, split.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "read split reduction");
            require(std::equal(full.begin(), full.end(), split.begin(), float_bits_equal),
                    "cold projections changed the native slot reduction");
            (void)hipFree(d_cold);

            const auto mixed_up = make_weights(dn_dt, 512, 2048);
            void* d_mixed_up = nullptr;
            require(hipMalloc(&d_mixed_up, mixed_up.size()) == hipSuccess, "malloc mixed expert");
            require(hipMemcpy(d_mixed_up, mixed_up.data(), mixed_up.size(), hipMemcpyHostToDevice) == hipSuccess,
                    "copy mixed expert");
            const g4::quant::TensorRef mixed_ref{d_mixed_up, dn_dt, 512, 2048, 1};
            require(hipMemset(d_hid, 0xff, 8 * 512 * sizeof(float)) == hipSuccess, "poison masked outputs");
            g4::quant::quant_moe_gate_up_silu(rg, mixed_ref, d_x, d_ids, d_hid, 1, 8);
            std::vector<float> mixed_hidden(8 * 512);
            require(hipMemcpy(mixed_hidden.data(), d_hid, mixed_hidden.size() * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess, "read mixed gate/up");
            for (size_t slot = 0; slot < masked_ids.size(); ++slot) {
                const auto begin = mixed_hidden.begin() + slot * 512;
                if (masked_ids[slot] == -1) {
                    require(std::all_of(begin, begin + 512, [](float value) { return value == 0.f; }),
                            "mixed gate/up left a cold slot uninitialized");
                } else {
                    require(std::all_of(begin, begin + 512, [](float value) { return std::isfinite(value); }),
                            "mixed gate/up produced a nonfinite hot row");
                }
            }
            (void)hipFree(d_mixed_up);
            require(hipMemcpy(d_ids, h_ids.data(), sizeof(h_ids), hipMemcpyHostToDevice) == hipSuccess, "restore IDs");
            require(hipMemcpy(d_wt, h_wt.data(), sizeof(h_wt), hipMemcpyHostToDevice) == hipSuccess, "restore weights");
        }
        std::cout << "  [GPU-vs-CPU] gu=" << g4::quant::ggml_type_name(gu_dt)
                  << " dn=" << g4::quant::ggml_type_name(dn_dt)
                  << " max_hid=" << std::setprecision(9) << max_h << " (peak=" << peak_h << ")"
                  << " max_out=" << max_o << " (peak=" << peak_o << ")\n";
        (void)hipFree(d_g); (void)hipFree(d_u); (void)hipFree(d_dn);
        require(max_h <= std::max(1e-5f, peak_h * 1e-5f) && max_o <= std::max(1e-5f, peak_o * 1e-5f),
                "GPU vs CPU single-expert relative error too large");
    }
    (void)hipFree(d_x); (void)hipFree(d_xq8); (void)hipFree(d_hid);
    (void)hipFree(d_out); (void)hipFree(d_ids); (void)hipFree(d_wt);
    std::cout << "[PASS] Synthetic GPU-vs-CPU single-expert parity (all 5 SIMD dtypes)\n";
}

struct Sample {
    std::vector<uint32_t> ids;
    std::vector<float> logits;
};

double logit_kld(std::span<const float> ref, std::span<const float> actual) {
    const double max_ref = *std::max_element(ref.begin(), ref.end());
    const double max_actual = *std::max_element(actual.begin(), actual.end());
    double ref_z = 0.0;
    double actual_z = 0.0;
    double weighted_delta = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = double(ref[i]) - max_ref;
        const double b = double(actual[i]) - max_actual;
        const double mass = std::exp(a);
        ref_z += mass;
        actual_z += std::exp(b);
        weighted_delta += mass * (a - b);
    }
    return weighted_delta / ref_z + std::log(actual_z / ref_z);
}

float compare_samples(const char* label, const std::vector<Sample>& ref, const std::vector<Sample>& actual,
                      size_t vocab, bool verbose = false) {
    constexpr float max_logit_tol = 0.01f;
    constexpr double min_cosine = 0.9999;
    constexpr double max_kld = 1e-4;
    require(actual.size() == ref.size(), "sample count mismatch");
    std::cout << std::defaultfloat << std::setprecision(9);
    float max_diff = 0.0f;
    double worst_cos = 1.0;
    double worst_mae = 0.0;
    double worst_kld = 0.0;
    size_t first_mismatch = ref.size();
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i].ids != actual[i].ids && first_mismatch == ref.size()) {
            first_mismatch = i;
            std::cerr << "[" << label << "] first_greedy_mismatch=" << i
                      << " gpu=" << ref[i].ids[0] << " offload=" << actual[i].ids[0] << '\n';
        }
        float sample_diff = 0.0f;
        double sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        require(ref[i].logits.size() == actual[i].logits.size(), "logit shape mismatch");
        for (size_t j = 0; j < ref[i].logits.size(); ++j) {
            const float a = ref[i].logits[j];
            const float b = actual[i].logits[j];
            const float d = std::fabs(a - b);
            require(std::isfinite(d), "nonfinite logits");
            sample_diff = std::max(sample_diff, d);
            sum_abs += double(d);
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
        }
        if (!ref[i].logits.empty()) {
            require(vocab != 0 && ref[i].logits.size() % vocab == 0, "invalid vocabulary stride");
            double sample_kld = 0.0;
            for (size_t offset = 0; offset < ref[i].logits.size(); offset += vocab) {
                sample_kld = std::max(sample_kld, logit_kld(std::span(ref[i].logits).subspan(offset, vocab),
                                                           std::span(actual[i].logits).subspan(offset, vocab)));
            }
            const double mae = sum_abs / double(ref[i].logits.size());
            const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
            worst_mae = std::max(worst_mae, mae);
            worst_cos = std::min(worst_cos, cos);
            worst_kld = std::max(worst_kld, sample_kld);
            if (verbose) {
                std::cout << "  [" << label << "] sample=" << i
                          << " max_abs=" << sample_diff
                          << " mae=" << mae
                          << " cos=" << cos << " kld=" << sample_kld << '\n';
            }
        }
        max_diff = std::max(max_diff, sample_diff);
    }
    if (first_mismatch != ref.size() || max_diff >= max_logit_tol || worst_cos < min_cosine || worst_kld > max_kld) {
        if (!verbose) {
            for (size_t i = 0; i < ref.size(); ++i) {
                if (ref[i].logits.empty()) continue;
                float sd = 0.0f;
                for (size_t j = 0; j < ref[i].logits.size(); ++j)
                    sd = std::max(sd, std::fabs(ref[i].logits[j] - actual[i].logits[j]));
                std::cerr << "  [" << label << "] sample=" << i << " max_abs=" << sd << '\n';
            }
        }
        std::cerr << "[FAIL] " << label << " max_logit_error=" << max_diff
                  << " worst_mae=" << worst_mae << " worst_cos=" << worst_cos << " worst_kld=" << worst_kld << '\n';
        require(false, "CPU expert logit mismatch");
    }
    std::cout << "[PASS] " << label << " max_logit_error=" << max_diff
              << " worst_mae=" << worst_mae << " worst_cos=" << worst_cos << " worst_kld=" << worst_kld << '\n';
    return max_diff;
}

std::vector<Sample> exercise_full(g4::Model& m, bool elastic, bool expect_pre_mirrored,
                                  bool check_rebalance, bool print_trials) {
    auto initial = m.elastic_stats();
    if (!elastic) {
        require(!initial.active, "non-elastic mode must report elastic.active == false");
    } else {
        require(initial.active && !initial.active_offloaded_experts,
                "expected initially resident elastic experts");
        require(initial.pre_mirrored == expect_pre_mirrored, "unexpected elastic host mirror mode");
        require(m.inspection().cpu_isa != "portable", "expected real CPU ISA label");
    }

    std::vector<Sample> result;
    std::vector<uint32_t> prompt(1216);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1200u + uint32_t(i % 49u);

    std::vector<float> first_logits(m.inspection().vocab_size);
    uint32_t a = m.prefill(0, prompt, first_logits);
    uint32_t b = m.prefill(1, std::span(prompt).first(64));
    result.push_back({{a, b}, std::move(first_logits)});

    if (elastic) {
        auto s = m.elastic_stats();
        require(s.evictions > 0u && s.active_offloaded_experts > 0u && s.mapped_kv_pages >= 20u,
                "KV growth failed to evict experts");
        std::cout << "evicted_groups=" << s.evictions
                  << " cold_experts=" << s.active_offloaded_experts
                  << " mapped_kv=" << s.mapped_kv_pages << "/" << s.max_kv_pages
                  << " pre_mirrored=" << s.pre_mirrored << '\n';
    }

    for (unsigned i = 0; i < 20; ++i) {
        std::array<g4::DecodeInput, 2> inputs{{{0, a}, {1, b}}};
        auto ids = m.step_batch(inputs);
        a = ids[0];
        b = ids[1];
        result.push_back({std::move(ids), i < 2 ? m.batch_logits() : std::vector<float>{}});
    }

    for (int i = 0; i < 5; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 8; ++k) {
            a = m.step(0, a);
            result.push_back({{a}, {}});
        }
        const double tps = 8.0 / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (print_trials) {
            std::cout << "decode_trial=" << i + 1 << " tok/s=" << tps << '\n';
        }
    }

    if (check_rebalance) {
        const auto ec_before = m.expert_cache_stats();
        const uint32_t swaps = m.rebalance_expert_cache();
        const auto ec_after = m.expert_cache_stats();
        std::cout << "rebalance_swaps=" << swaps
                  << " online_committed=" << ec_before.online_committed
                  << " total_swaps=" << ec_after.total_swaps
                  << " mirror_verified=" << ec_after.mirror_verified_swaps << '\n';
        require(swaps > 0u || ec_before.online_committed > 0u,
                "expected at least 1 W-TinyLFU or online expert swap after live decode+prefill hits");
    }

    // Post-rebalance decode while still evicted (verifies permuted GPU + CPU routing parity).
    for (int k = 0; k < 4; ++k) {
        a = m.step(0, a);
        result.push_back({{a}, k == 3 ? m.logits() : std::vector<float>{}});
    }

    if (elastic || m.inspection().offload_experts_per_layer > 0u) {
        const uint64_t calls = m.elastic_stats().cpu_expert_calls;
        require(calls > 0u, "no routed experts executed on CPU");
        if (print_trials) std::cout << "cpu_expert_calls=" << calls << '\n';
    }

    // Exercise T <= 4 prefill while experts remain evicted on session 1.
    m.reset(1);
    const uint32_t tiny_b = m.prefill(1, std::span(prompt).first(3));
    result.push_back({{tiny_b}, {}});
    m.reset(1);

    if (elastic) {
        m.reclaim_elastic_expert_slabs(true);
        require(m.elastic_stats().mapped_kv_pages >= 20u && m.elastic_stats().active_offloaded_experts > 0u,
                "reclaimed pages still owned by session zero");
    }

    m.reset(0);
    if (elastic) {
        // Cooldown guard: immediately after reset (within 2s of eviction), non-forced reclaim returns 0.
        const auto dl = m.elastic_reclaim_deadline();
        require(dl.has_value(), "expected reclaim deadline after freeing all sessions");
        if (std::chrono::steady_clock::now() < *dl) {
            require(m.reclaim_elastic_expert_slabs(false) == 0u,
                    "non-forced reclaim must respect 2s cooldown");
        }
        require(m.reclaim_elastic_expert_slabs(true) > 0u, "expected promotions after forced reset reclaim");
        auto restored = m.elastic_stats();
        require(!restored.active_offloaded_experts && restored.mapped_kv_pages == initial.mapped_kv_pages,
                "initial residency was not restored");
        require(!m.elastic_reclaim_deadline().has_value(), "deadline should clear once fully reclaimed");
    }

    // Post-reclaim prefill + decode (verifies non-identity perm_ still works at 0 cold experts!).
    const uint32_t p19 = m.prefill(0, std::span(prompt).first(19));
    result.push_back({{p19}, {}});
    a = m.step(0, p19);
    result.push_back({{a}, m.logits()});
    return result;
}

std::vector<Sample> exercise_short(g4::Model& m, bool check_evict,
                                   const std::vector<Sample>* teacher = nullptr) {
    std::vector<Sample> result;
    const uint64_t cpu_calls_before = m.elastic_stats().cpu_expert_calls;
    const auto token = [&](size_t row) {
        return (teacher ? teacher->at(result.size() - 1) : result.back()).ids.at(row);
    };
    std::vector<uint32_t> prompt(1216);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1200u + uint32_t(i % 49u);
    std::vector<float> first_logits(m.inspection().vocab_size);
    const uint32_t a = m.prefill(0, prompt, first_logits);
    const uint32_t b = m.prefill(1, std::span(prompt).first(64));
    result.push_back({{a, b}, std::move(first_logits)});
    if (check_evict) {
        auto s = m.elastic_stats();
        require(s.active && s.evictions > 0u && s.active_offloaded_experts > 0u,
                "short check expected elastic eviction");
    }
    for (unsigned i = 0; i < 8; ++i) {
        const std::array<g4::DecodeInput, 2> inputs{{{0, token(0)}, {1, token(1)}}};
        result.push_back({m.step_batch(inputs), m.batch_logits()});
    }
    for (int k = 0; k < 8; ++k) {
        result.push_back({{m.step(0, token(0))}, m.logits()});
    }
    (void)m.rebalance_expert_cache();
    result.push_back({{m.step(0, token(0))}, m.logits()});
    if (m.elastic_stats().active_offloaded_experts > 0u || m.inspection().offload_experts_per_layer > 0u) {
        require(m.elastic_stats().cpu_expert_calls > cpu_calls_before, "short test did not execute a cold CPU expert");
    }
    m.reset(1);
    m.reset(0);
    if (m.elastic_stats().active) {
        (void)m.reclaim_elastic_expert_slabs(true);
        require(m.elastic_stats().active_offloaded_experts == 0u, "short check expected full reclaim");
    }
    const uint32_t p19 = m.prefill(0, std::span(prompt).first(19));
    result.push_back({{p19}, {}});
    result.push_back({{m.step(0, token(0))}, m.logits()});
    return result;
}

void test_vision_lease_guards(g4::Model& model) {
    const ScopedEnv force_borrow("G4_VISION_DYNAMIC_FORCE_BORROW", "0");
    bool rejected = false;
    const std::array<uint32_t, 2> tokens{1200u, 1201u};
    (void)model.prefill_with_logits(0, tokens, [&](std::span<const float>) {
        if (rejected) return;
        try {
            (void)model.acquire_vision_arena(4096);
        } catch (const std::logic_error& e) {
            rejected = std::string_view(e.what()).find("during Qwen4-35B prefill") != std::string_view::npos;
        }
        require(rejected, "prefill callback accepted a vision lease");
    });
    require(rejected, "prefill did not call the logits sink");

    auto lease = model.acquire_vision_arena(4096);
    require(lease.active(), "could not acquire a vision lease after prefill");
    g4::Model moved(std::move(model));
    lease.reset();
    moved.reset(0);
    model = std::move(moved);
}

void test_staged_ple_decode(g4::Model& model) {
    const std::array<uint32_t, 2> prompt{1200u, 1201u};
    const uint32_t first = model.prefill(0, prompt);
    const Sample cold{{model.step(0, first)}, model.logits()};
    model.reset(0);
    const uint32_t warm_first = model.prefill(0, prompt);
    require(warm_first == first, "warming the PLE cache changed prefill output");
    const Sample warm{{model.step(0, warm_first)}, model.logits()};
    compare_samples("staged-ple-graph", {cold}, {warm}, model.inspection().vocab_size);
    model.reset(0);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::array<std::string_view, 7> scenarios = {"elastic-pre-mirrored", "elastic-lazy-d2h",
            "elastic-vmm-64k", "elastic-eager-pinned", "static-manual-16", "static-auto",
            "online-promo-parity"};
        if (argc == 2 && std::string_view(argv[1]) == "--list-scenarios") {
            for (const auto sc : scenarios) std::cout << sc << '\n';
            return 0;
        }
        test_cpu_geometry();
        test_prefill_dma_budget();
        test_cpu_simd_bit_exact();
        if (argc == 2 && std::string(argv[1]) == "--cpu-only") {
            std::cout << "ALL PASS: qwen4_elastic_test (--cpu-only)\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--gpu-dtype-only") {
            test_gpu_vs_cpu_expert_dtypes();
            return 0;
        }
        std::string model_path;
        std::string only;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--only") {
                if (++i >= argc) {
                    std::cerr << "missing scenario after --only\n";
                    return 2;
                }
                only = argv[i];
            } else if (model_path.empty()) {
                model_path = std::string(arg);
            } else if (only.empty()) {
                only = std::string(arg);
            } else {
                std::cerr << "usage: qwen4_elastic_test [--list-scenarios | --cpu-only | --gpu-dtype-only | <model.gguf> [--only <scenario>]]\n";
                return 2;
            }
        }
        if (model_path.empty()) {
            std::cerr << "usage: qwen4_elastic_test [--list-scenarios | --cpu-only | --gpu-dtype-only | <model.gguf> [--only <scenario>]]\n";
            return 2;
        }
        require(only.empty() || std::find(scenarios.begin(), scenarios.end(), only) != scenarios.end(),
                "unknown offload test scenario");
        auto requires_vmm = [](std::string_view sc) {
            return sc == "elastic-pre-mirrored" || sc == "elastic-lazy-d2h" ||
                   sc == "elastic-vmm-64k" || sc == "elastic-eager-pinned" ||
                   sc == "online-promo-parity";
        };
        int vmm_dev = 0;
        size_t vmm_gran = 0;
        const bool vmm_supported = g4::qwen4::query_vmm_granularity(vmm_dev, vmm_gran);
        if (!vmm_supported) {
            if (!only.empty() && requires_vmm(only)) {
                std::cout << "[SKIP] " << only
                          << ": ROCm VMM is unsupported on this device/driver (e.g. non-VMM Windows WDDM)\n";
                return 77;
            }
            if (only.empty()) {
                std::cout << "[SKIP] ROCm VMM unsupported on this device/driver; skipping elastic-* and online-promo-parity scenarios\n";
            }
        }
        test_gpu_vs_cpu_expert_dtypes();
        auto want = [&](const char* name) {
            if (!only.empty()) return only == name;
            return vmm_supported || !requires_vmm(name);
        };

        // Compare the same hipBLASLt prefill algorithm on independently loaded models.
        ScopedEnv env_det("G4_QWEN4_BLAS_DETERMINISTIC", "1");

        g4::GgufReader reader(model_path);
        g4::ModelOptions base;
        base.context = 2048;
        base.sessions = 2;
        base.diagnostic_name = "qwen4_elastic";
        base.paged_kv = true;
        base.decode_graph = true;
        base.prefill_backend = g4::PrefillBackend::wmma;
        base.prefill_chunk = 256;
        base.prefill_passes = 1;
        base.ple_cache_mib = 8;
        base.sampling.greedy = true;
        base.auto_offload = false;

        // Each f16 page has 10 full-attention layers * 2 K/V planes * 2 heads * 256 * 64 * 2 B = 1.25 MiB.
        const uint64_t page_bytes = 10ull * 2 * 2 * 256 * 64 * sizeof(uint16_t);
        auto full_plan = g4::inspect_model(reader, base);
        const uint64_t tight_budget = full_plan.total_bytes() - (full_plan.global_kv_pages - 14u) * page_bytes;

        // 1. GPU-resident reference (full + short sequences, computed only as needed).
        const bool need_full = want("elastic-pre-mirrored") || want("online-promo-parity");
        const bool need_short = want("elastic-lazy-d2h") || want("elastic-vmm-64k") ||
                                want("elastic-eager-pinned") || want("static-manual-16") ||
                                want("static-auto") || want("online-promo-parity");
        std::vector<Sample> ref_full;
        std::vector<Sample> ref_short;
        {
            std::cout << "--- Reference (100% GPU-resident) ---\n";
            std::optional<ScopedEnv> ple_coherent;
            if (want("static-auto")) ple_coherent.emplace("G4_QWEN4_PLE_COHERENT", "0");
            g4::Model m(reader, base);
            require(!m.inspection().offload_experts_per_layer, "reference must be GPU-resident");
            if (want("elastic-pre-mirrored")) {
                test_vision_lease_guards(m);
            }
            if (want("static-auto")) {
                test_staged_ple_decode(m);
            }
            if (need_full) {
                ref_full = exercise_full(m, false, false, false, true);
                m.reset(0);
                m.reset(1);
            }
            if (need_short) {
                ref_short = exercise_short(m, false);
            }
        }

        // 2. Elastic pre-mirrored (coherent mailbox + HIP graph + drained rebalance + reclaim).
        if (want("elastic-pre-mirrored")) {
            std::cout << "--- Elastic pre-mirrored (coherent mailbox + HIP graph) ---\n";
            ScopedEnv env_lazy("G4_ELASTIC_LAZY_D2H", "0");
            ScopedEnv env_mb("G4_QWEN4_OFFLOAD_MAILBOX", "1");
            ScopedEnv env_online("G4_QWEN4_ONLINE_PROMO", "0");
            g4::ModelOptions o = base;
            o.auto_offload = true;
            o.elastic_offload = true;
            o.vram_budget_bytes = tight_budget;
            g4::Model m(reader, o);
            auto actual = exercise_full(m, true, /*expect_pre_mirrored=*/true,
                                        /*check_rebalance=*/true, /*print_trials=*/true);
            require(m.expert_cache_stats().mirror_verified_swaps > 0u,
                    "expected confirmed-mirror 0-D2H swaps during drained pre-mirrored rebalance");
            compare_samples("elastic-pre-mirrored-mailbox", ref_full, actual, full_plan.vocab_size, /*verbose=*/true);
        }

        // 3. Elastic lazy-d2h mode.
        if (want("elastic-lazy-d2h")) {
            std::cout << "--- Elastic lazy-d2h ---\n";
            ScopedEnv env_lazy("G4_ELASTIC_LAZY_D2H", "1");
            g4::ModelOptions o = base;
            o.auto_offload = true;
            o.elastic_offload = true;
            o.vram_budget_bytes = tight_budget;
            g4::Model m(reader, o);
            require(m.elastic_stats().active && !m.elastic_stats().pre_mirrored,
                    "expected lazy-d2h mode");
            auto actual = exercise_short(m, true, &ref_short);
            compare_samples("elastic-lazy-d2h", ref_short, actual, full_plan.vocab_size);
        }

        // 4. Simulated 64 KiB VMM granularity (stride-unaligned across IQ3_XXS/IQ3_S/IQ4_XS/Q4_K).
        if (want("elastic-vmm-64k")) {
            std::cout << "--- Elastic 64 KiB VMM granularity ---\n";
            ScopedEnv env_gran("G4_QWEN4_VMM_MIN_GRAN", "65536");
            g4::ModelOptions o = base;
            o.auto_offload = true;
            o.elastic_offload = true;
            o.vram_budget_bytes = tight_budget;
            g4::Model m(reader, o);
            auto actual = exercise_short(m, true, &ref_short);
            compare_samples("elastic-vmm-64k", ref_short, actual, full_plan.vocab_size);
        }

        // 5. Eager pinned fallback (G4_QWEN4_OFFLOAD_MAILBOX=0).
        if (want("elastic-eager-pinned")) {
            std::cout << "--- Elastic eager pinned fallback ---\n";
            ScopedEnv env_mb("G4_QWEN4_OFFLOAD_MAILBOX", "0");
            g4::ModelOptions o = base;
            o.auto_offload = true;
            o.elastic_offload = true;
            o.vram_budget_bytes = tight_budget;
            g4::Model m(reader, o);
            auto actual = exercise_short(m, true, &ref_short);
            compare_samples("elastic-eager-pinned", ref_short, actual, full_plan.vocab_size);
        }

        // 6. Non-VMM static offload: manual offload_experts_per_layer=16.
        if (want("static-manual-16")) {
            std::cout << "--- Static non-VMM manual offload (16/layer) ---\n";
            g4::ModelOptions o = base;
            o.auto_offload = false;
            o.elastic_offload = false;
            o.offload_experts_per_layer = 16;
            g4::Model m(reader, o);
            require(!m.elastic_stats().active && m.inspection().offload_experts_per_layer == 16u,
                    "expected manual static offload");
            auto actual = exercise_short(m, false, &ref_short);
            // Prefill across all 40 offloaded layers must remain strictly bit-exact (max_abs == 0).
            float pf_diff = 0.0f;
            for (size_t j = 0; j < ref_short[0].logits.size(); ++j) {
                pf_diff = std::max(pf_diff, std::fabs(ref_short[0].logits[j] - actual[0].logits[j]));
            }
            require(pf_diff == 0.0f, "static-manual-16 prefill logits must be bit-exact (0)");
            compare_samples("static-manual-16", ref_short, actual, full_plan.vocab_size, /*verbose=*/true);
        }

        // 7. Non-VMM static offload: auto_offload=true, elastic_offload=false.
        if (want("static-auto")) {
            std::cout << "--- Static non-VMM auto offload ---\n";
            const ScopedEnv mailbox("G4_QWEN4_OFFLOAD_MAILBOX", "0");
            g4::ModelOptions o = base;
            o.auto_offload = true;
            o.elastic_offload = false;
            o.vram_budget_bytes = tight_budget;
            g4::Model m(reader, o);
            require(!m.elastic_stats().active && m.inspection().auto_offload_triggered &&
                    m.inspection().offload_experts_per_layer > 0u,
                    "expected auto static offload fallback");
            auto actual = exercise_short(m, false, &ref_short);
            compare_samples("static-auto", ref_short, actual, full_plan.vocab_size);
        }

        // 8. Expert Cache online promotion publication parity gate + mailbox overlap exactness.
        if (want("online-promo-parity")) {
            std::cout << "--- Online promotion publication parity & mailbox overlap ---\n";
            {
                ScopedEnv env_lazy("G4_ELASTIC_LAZY_D2H", "0");
                ScopedEnv env_mb("G4_QWEN4_OFFLOAD_MAILBOX", "1");
                ScopedEnv env_online("G4_QWEN4_ONLINE_PROMO", "1");
                ScopedEnv env_margin("G4_QWEN4_EC_ADMIT_MARGIN", "1");
                ScopedEnv env_snap("G4_QWEN4_EC_SNAP_STEPS", "4");
                ScopedEnv env_ov("G4_QWEN4_MAILBOX_OVERLAP", "1");
                g4::ModelOptions o = base;
                o.auto_offload = true;
                o.elastic_offload = true;
                o.vram_budget_bytes = tight_budget;
                g4::Model m(reader, o);
                auto actual = exercise_full(m, true, /*expect_pre_mirrored=*/true,
                                            /*check_rebalance=*/true, /*print_trials=*/false);
                const auto ec = m.expert_cache_stats();
                std::cout << "online_promo: committed=" << ec.online_committed
                          << " enqueued=" << ec.online_enqueued
                          << " mirror_verified=" << ec.mirror_verified_swaps
                          << " d2h_swaps=" << ec.d2h_snapshot_swaps
                          << " decode_gpu=" << ec.decode_gpu_assignments
                          << " decode_cpu=" << ec.decode_cpu_assignments
                          << " prefill_routed=" << ec.prefill_routed_assignments
                          << " staging_bytes=" << ec.online_staging_bytes << '\n';
                require(ec.active && !ec.unhealthy, "expected healthy active expert cache");
                require(ec.online_committed > 0u, "expected >= 1 online promotion committed during decode");
                require(ec.mirror_verified_swaps > 0u, "expected confirmed-mirror 0-D2H swaps in pre-mirrored mode");
                require(ec.decode_routed_assignments > 0u &&
                        ec.decode_gpu_assignments + ec.decode_cpu_assignments == ec.decode_routed_assignments,
                        "decode serving-tier assignment sum mismatch");
                require(ec.prefill_routed_assignments > 0u, "expected non-zero prefill routed assignments");
                require(ec.layer_hot_counts.size() == 40u, "expected 40 per-layer hot counts");
                compare_samples("online-promo-parity", ref_full, actual, full_plan.vocab_size, /*verbose=*/true);
            }
            {
                // Verify mailbox overlap=0 vs overlap=1 produce identical tokens & tight logit parity.
                g4::ModelOptions o = base;
                o.auto_offload = false;
                o.elastic_offload = false;
                o.offload_experts_per_layer = 16;
                ScopedEnv env_mb("G4_QWEN4_OFFLOAD_MAILBOX", "1");
                ScopedEnv env_online("G4_QWEN4_ONLINE_PROMO", "0");
                std::vector<Sample> ov0, ov1;
                {
                    ScopedEnv env_ov("G4_QWEN4_MAILBOX_OVERLAP", "0");
                    g4::Model m0(reader, o);
                    ov0 = exercise_short(m0, false, &ref_short);
                }
                {
                    ScopedEnv env_ov("G4_QWEN4_MAILBOX_OVERLAP", "1");
                    g4::Model m1(reader, o);
                    ov1 = exercise_short(m1, false, &ref_short);
                }
                const float ov_diff = compare_samples("mailbox-overlap-0-vs-1", ov0, ov1, full_plan.vocab_size);
                require(ov_diff < 1e-4f, "mailbox overlap=0 vs overlap=1 logit diff exceeded 1e-4");
                compare_samples("mailbox-overlap-1-vs-gpu", ref_short, ov1, full_plan.vocab_size);
            }
        }

        std::cout << "ALL PASS: qwen4_elastic_test\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
