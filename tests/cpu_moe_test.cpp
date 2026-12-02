#include "g4/cpu_moe_q4.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

uint16_t f32_to_fp16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = (u >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | frac);
}

void fill_random_q4_0(std::vector<unsigned char>& buf, int rows, int cols, uint32_t seed) {
    const int n_blocks = cols / 32;
    buf.resize(size_t(rows) * size_t(n_blocks) * 18u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> scale_dist(0.005f, 0.05f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < n_blocks; ++b) {
            unsigned char* p = buf.data() + (size_t(r) * size_t(n_blocks) + size_t(b)) * 18u;
            const uint16_t sb = f32_to_fp16_bits(scale_dist(rng));
            std::memcpy(p, &sb, 2);
            for (int j = 0; j < 16; ++j) p[2 + j] = static_cast<unsigned char>(byte_dist(rng));
        }
    }
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(double(a[i]) - double(b[i])));
    return m;
}

double rms_vec(const std::vector<float>& a) {
    double s = 0.0;
    for (float v : a) s += double(v) * double(v);
    return std::sqrt(s / std::max<size_t>(1, a.size()));
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

} // namespace

int main() {
    constexpr int H = 2816;
    constexpr int I = 704;
    const auto detected = g4::detect_cpu_moe_isa();
    const auto def_prec = g4::detect_cpu_moe_precision(detected);
    std::printf("[cpu_moe_test] detected ISA=%s prec=%s default_threads=%u avail_ram=%.2f GiB\n",
                g4::cpu_moe_isa_name(detected),
                g4::cpu_moe_precision_name(def_prec),
                g4::default_cpu_moe_threads(),
                double(g4::query_available_host_ram_bytes()) / (1024.0 * 1024.0 * 1024.0));

    std::vector<unsigned char> w_gu, w_dn;
    fill_random_q4_0(w_gu, 2 * I, H, 12345u);
    fill_random_q4_0(w_dn, H, I, 67890u);

    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(H);
    for (float& v : x) v = nd(rng);

    std::vector<float> y_ref(H, 0.0f);
    g4::cpu_moe_q4_expert_single({w_gu.data(), w_dn.data(), x.data(), y_ref.data()},
                                 H, I, g4::CpuMoeIsa::scalar, g4::CpuMoePrecision::fp32);
    const double ref_rms = rms_vec(y_ref);

    auto check_variant = [&](const char* label, g4::CpuMoeIsa isa, g4::CpuMoePrecision prec, double max_rel, double min_cos) {
        std::vector<float> y(H, 0.0f);
        g4::cpu_moe_q4_expert_single({w_gu.data(), w_dn.data(), x.data(), y.data()}, H, I, isa, prec);
        const double ma = max_abs_diff(y_ref, y);
        const double rel = ma / (ref_rms + 1e-12);
        const double cs = cosine_sim(y_ref, y);
        std::printf("  %-24s max_abs=%.4e rel=%.4e cos=%.9f\n", label, ma, rel, cs);
        if (rel >= max_rel || cs <= min_cos) {
            std::fprintf(stderr, "FAIL %s parity\n", label);
            std::exit(1);
        }
        // Also verify CpuMoePool single & 4-token shared-expert dedup parity!
        std::vector<float> y_pool(H, 0.0f);
        g4::CpuMoePool pool(6, isa, prec);
        g4::CpuMoeTask t1{w_gu.data(), w_dn.data(), x.data(), y_pool.data()};
        pool.run_experts({&t1, 1}, H, I);
        if (max_abs_diff(y, y_pool) > 1e-4) {
            std::fprintf(stderr, "FAIL %s pool-1 parity (diff=%.4e)\n", label, max_abs_diff(y, y_pool));
            std::exit(1);
        }
        std::vector<float> y_m0(H), y_m1(H), y_m2(H);
        g4::CpuMoeTask tm[3] = {
            {w_gu.data(), w_dn.data(), x.data(), y_m0.data()},
            {w_gu.data(), w_dn.data(), x.data(), y_m1.data()},
            {w_gu.data(), w_dn.data(), x.data(), y_m2.data()},
        };
        pool.run_experts(tm, H, I);
        if (max_abs_diff(y, y_m0) > 1e-4 || max_abs_diff(y, y_m2) > 1e-4) {
            std::fprintf(stderr, "FAIL %s multi-tok dedup parity\n", label);
            std::exit(1);
        }
    };

    check_variant("Scalar Q8_0", g4::CpuMoeIsa::scalar, g4::CpuMoePrecision::q8_act, 0.06, 0.9999);
    if (detected == g4::CpuMoeIsa::avx2 || detected == g4::CpuMoeIsa::avx512 || detected == g4::CpuMoeIsa::avx512_vnni) {
        check_variant("AVX2 FP32", g4::CpuMoeIsa::avx2, g4::CpuMoePrecision::fp32, 1e-5, 0.9999999);
        check_variant("AVX2 Q8_0 (vpmaddubsw)", g4::CpuMoeIsa::avx2, g4::CpuMoePrecision::q8_act, 0.06, 0.9999);
    }
    if (detected == g4::CpuMoeIsa::avx512 || detected == g4::CpuMoeIsa::avx512_vnni) {
        check_variant("AVX-512 FP32", g4::CpuMoeIsa::avx512, g4::CpuMoePrecision::fp32, 1e-5, 0.9999999);
    }
    if (detected == g4::CpuMoeIsa::avx512_vnni) {
        check_variant("AVX-512 VNNI Q8_0", g4::CpuMoeIsa::avx512_vnni, g4::CpuMoePrecision::q8_act, 0.06, 0.9999);
    }

    // L3-COLD DDR5 streaming benchmark: allocate 64 distinct experts (~204 MiB >> 32 MiB L3!).
    constexpr int kColdPool = 64;
    const size_t gu_bytes = w_gu.size();
    const size_t dn_bytes = w_dn.size();
    std::vector<unsigned char> big_gu(size_t(kColdPool) * gu_bytes);
    std::vector<unsigned char> big_dn(size_t(kColdPool) * dn_bytes);
    for (int e = 0; e < kColdPool; ++e) {
        std::memcpy(big_gu.data() + size_t(e) * gu_bytes, w_gu.data(), gu_bytes);
        std::memcpy(big_dn.data() + size_t(e) * dn_bytes, w_dn.data(), dn_bytes);
    }
    std::vector<float> outs(size_t(8) * H, 0.0f);

    auto bench_ddr5 = [&](const char* label, g4::CpuMoeIsa isa, g4::CpuMoePrecision prec, int batch_exps) {
        g4::CpuMoePool pool(6, isa, prec);
        std::vector<g4::CpuMoeTask> tasks(batch_exps);
        auto run_pass = [&]() {
            for (int base = 0; base < kColdPool; base += batch_exps) {
                for (int k = 0; k < batch_exps; ++k) {
                    const int idx = (base + k) % kColdPool;
                    tasks[k] = {
                        big_gu.data() + size_t(idx) * gu_bytes,
                        big_dn.data() + size_t(idx) * dn_bytes,
                        x.data(),
                        outs.data() + size_t(k) * H,
                    };
                }
                pool.run_experts(tasks, H, I);
            }
        };
        run_pass(); // warmup
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 3; ++rep) run_pass();
        const auto t1 = std::chrono::steady_clock::now();
        const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double total_exps = double(3 * kColdPool);
        const double us_per_exp = total_us / total_exps;
        const double gbps = (total_exps * double(gu_bytes + dn_bytes)) / (total_us * 1e3);
        std::printf("  [DDR5-cold %-20s B=%d] %6.1f us/expert  (%5.1f GB/s)\n",
                    label, batch_exps, us_per_exp, gbps);
    };

    std::printf("\n[DDR5-cold 204 MiB Streaming Benchmark (6 threads)]:\n");
    if (detected == g4::CpuMoeIsa::avx2 || detected == g4::CpuMoeIsa::avx512 || detected == g4::CpuMoeIsa::avx512_vnni) {
        bench_ddr5("AVX2 FP32", g4::CpuMoeIsa::avx2, g4::CpuMoePrecision::fp32, 1);
        bench_ddr5("AVX2 Q8_0", g4::CpuMoeIsa::avx2, g4::CpuMoePrecision::q8_act, 1);
        bench_ddr5("AVX2 Q8_0", g4::CpuMoeIsa::avx2, g4::CpuMoePrecision::q8_act, 8);
    }
    if (detected == g4::CpuMoeIsa::avx512 || detected == g4::CpuMoeIsa::avx512_vnni) {
        bench_ddr5("AVX-512 FP32", g4::CpuMoeIsa::avx512, g4::CpuMoePrecision::fp32, 1);
    }
    if (detected == g4::CpuMoeIsa::avx512_vnni) {
        bench_ddr5("AVX-512 VNNI Q8_0", g4::CpuMoeIsa::avx512_vnni, g4::CpuMoePrecision::q8_act, 1);
        bench_ddr5("AVX-512 VNNI Q8_0", g4::CpuMoeIsa::avx512_vnni, g4::CpuMoePrecision::q8_act, 8);
    }

    std::printf("PASS cpu_moe_test\n");
    return 0;
}
