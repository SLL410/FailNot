#include "g4/models/gemma4_26b_verify_linear.hpp"
#include "g4/gemma4_expert_prior.hpp"
#include "g4/gpu_arch.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace g4::gpu::m26b;

void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::cerr << "HIP ERROR (" << what << "): " << hipGetErrorString(e) << "\n";
        std::exit(1);
    }
}

#define CHECK_HIP(expr) check_hip((expr), #expr)

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;

    DevBuf() = default;
    explicit DevBuf(size_t count) : n(count) {
        if (count > 0) CHECK_HIP(hipMalloc(&p, count * sizeof(T)));
    }
    ~DevBuf() {
        if (p) (void)hipFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) {
        if (h.size() > n) throw std::runtime_error("DevBuf upload overflow");
        if (!h.empty()) CHECK_HIP(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> download(size_t count) const {
        std::vector<T> h(count);
        if (count > 0) CHECK_HIP(hipMemcpy(h.data(), p, count * sizeof(T), hipMemcpyDeviceToHost));
        return h;
    }
    void zero() {
        if (p && n > 0) CHECK_HIP(hipMemset(p, 0, n * sizeof(T)));
    }
};

// Host Q4_0 block packing & exact FP64 dequantization oracle.
inline uint16_t float_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline double f16_bits_to_f64(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, 2);
    return static_cast<double>(__half2float(h));
}

inline double gelu_tanh_f64(double x) {
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    constexpr double kCoeff = 0.044715;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

std::vector<uint8_t> make_random_q4(size_t rows, int cols, uint32_t seed, float scale_mag = 0.08f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sd(-scale_mag, scale_mag);
    std::uniform_int_distribution<int> qd(0, 15);
    const size_t blocks = size_t(cols / 32);
    const size_t row_bytes = blocks * 18u;
    std::vector<uint8_t> out(rows * row_bytes);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t* p = out.data() + r * row_bytes + b * 18u;
            float sc = sd(rng);
            if (std::fabs(sc) < 1e-4f) sc = 0.01f;
            const uint16_t bits = float_to_f16_bits(sc);
            p[0] = uint8_t(bits & 0xFFu);
            p[1] = uint8_t(bits >> 8);
            for (int j = 0; j < 16; ++j) {
                const int lo = qd(rng);
                const int hi = qd(rng);
                p[2 + j] = uint8_t((lo & 15) | ((hi & 15) << 4));
            }
        }
    }
    return out;
}

std::vector<float> make_random_f32(size_t n, uint32_t seed, float mag = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-mag, mag);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
    return out;
}

double q4_row_dot_f64(const uint8_t* row_ptr, const float* x, int cols) {
    const int blocks = cols / 32;
    double acc = 0.0;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row_ptr + size_t(b) * 18u;
        const uint16_t sb = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
        const double d = f16_bits_to_f64(sb);
        double s = 0.0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[2 + j];
            const int lo = int(q & 15u) - 8;
            const int hi = int(q >> 4) - 8;
            s += double(lo) * double(x[b * 32 + j]);
            s += double(hi) * double(x[b * 32 + 16 + j]);
        }
        acc += d * s;
    }
    return acc;
}

double q4_row_dot_f16x_f64(const uint8_t* row_ptr, const _Float16* x, int cols) {
    const int blocks = cols / 32;
    double acc = 0.0;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row_ptr + size_t(b) * 18u;
        const uint16_t sb = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
        const double d = f16_bits_to_f64(sb);
        double s = 0.0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[2 + j];
            const int lo = int(q & 15u) - 8;
            const int hi = int(q >> 4) - 8;
            s += double(lo) * double(float(x[b * 32 + j]));
            s += double(hi) * double(float(x[b * 32 + 16 + j]));
        }
        acc += d * s;
    }
    return acc;
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int bad_nan = 0;
};

ErrStats compare_f32_vs_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats st{};
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++st.bad_nan;
            continue;
        }
        const double ae = std::fabs(double(got[i]) - ref[i]);
        const double denom = std::max(1.0, std::fabs(ref[i]));
        st.max_abs = std::max(st.max_abs, ae);
        st.max_rel = std::max(st.max_rel, ae / denom);
    }
    return st;
}

void assert_close(const char* name, const std::vector<float>& got,
                  const std::vector<double>& ref, double tol_rel, double tol_abs) {
    const ErrStats st = compare_f32_vs_f64(got, ref);
    if (st.bad_nan > 0 || (st.max_rel > tol_rel && st.max_abs > tol_abs)) {
        std::cerr << "FAIL [" << name << "]: bad_nan=" << st.bad_nan
                  << " max_abs=" << st.max_abs << " max_rel=" << st.max_rel
                  << " (tol_rel=" << tol_rel << ", tol_abs=" << tol_abs << ")\n";
        std::exit(1);
    }
}

void require_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// ============================================================================
// Test 1: Grouped Unique-Expert FP32-Exact MoE (B=1,2,4,5,6,8,9; Contig + PtrTable;
//         Duplicate/Overlap; Invalid/Null Status + NaN; Odd TP Dims; HIP Graph)
// ============================================================================
void test_grouped_moe() {
    std::cout << "[Test 1] Grouped Unique-Expert FP32-Exact MoE...\n";
    struct Case {
        int B, experts, top_k, hidden, cols;
        bool use_ptrs;
        bool use_scales;
        bool inject_dups_same_tok;
        bool inject_invalid;
        bool inject_null_ptr;
        const char* label;
    };
    const std::vector<Case> cases = {
        {1, 16, 8, 64, 128, false, true,  false, false, false, "B=1 contig"},
        {2, 16, 8, 64, 128, false, true,  false, false, false, "B=2 contig overlap"},
        {4, 16, 8, 64, 128, true,  true,  false, false, false, "B=4 ptr-table"},
        {5, 16, 8, 64, 256, false, true,  false, false, false, "B=5 contig"},
        {6, 16, 8, 64, 256, true,  false, false, false, false, "B=6 ptr-table no-scales"},
        {8, 16, 8, 64, 256, false, true,  false, false, false, "B=8 contig heavy-overlap"},
        {8, 16, 8, 64, 128, true,  true,  true,  false, false, "B=8 duplicate-same-tok ptr-table"},
        {9, 12, 8, 32, 128, false, true,  false, false, false, "B=9 (>8 chunking)"},
        {5, 12, 8, 70, 352, false, true,  false, false, false, "B=5 TP odd hidden=70, odd blocks=11 (cols=352)"},
        {6, 12, 8, 35, 96,  true,  true,  false, false, false, "B=6 TP odd hidden=35, odd blocks=3 (cols=96)"},
        {4, 12, 8, 64, 128, false, true,  false, true,  false, "B=4 invalid IDs (-1, >=experts)"},
        {4, 12, 8, 64, 128, true,  true,  false, false, true,  "B=4 null w_ptrs[e]"},
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        const int rows_down = (c.hidden == 70) ? 137 : (c.hidden == 35 ? 69 : c.cols);
        const size_t gu_row_bytes = size_t(c.cols / 32) * 18u;
        const size_t gu_exp_bytes = size_t(2 * c.hidden) * gu_row_bytes;
        // Note: for down projection cols_down must be % 32 == 0; pick cols_down = round_up(hidden, 32)
        // when hidden % 32 != 0 we test gate_up at odd hidden and down at cols_down = 352 or 96.
        const bool down_valid_k = (c.hidden % 32 == 0);
        const int dn_cols = down_valid_k ? c.hidden : 96;
        const size_t dn_row_b = size_t(dn_cols / 32) * 18u;
        const size_t dn_exp_bytes = size_t(rows_down) * dn_row_b;

        auto h_gu = make_random_q4(size_t(c.experts) * size_t(2 * c.hidden), c.cols, 1000u + uint32_t(ci * 13));
        auto h_dn = make_random_q4(size_t(c.experts) * size_t(rows_down), dn_cols, 2000u + uint32_t(ci * 17));
        auto h_x = make_random_f32(size_t(c.B) * size_t(c.cols), 3000u + uint32_t(ci), 0.75f);
        auto h_scales = make_random_f32(size_t(c.experts), 4000u + uint32_t(ci), 1.5f);

        std::mt19937 rng(5000u + uint32_t(ci));
        std::vector<int32_t> h_ids(size_t(c.B * c.top_k));
        for (int t = 0; t < c.B; ++t) {
            if (c.inject_dups_same_tok) {
                for (int k = 0; k < c.top_k; ++k) h_ids[t * c.top_k + k] = (k < 4) ? 2 : (k % 3);
            } else {
                // Force heavy overlap across batch rows (only 6..10 active experts out of 16).
                std::vector<int> perm(c.experts);
                std::iota(perm.begin(), perm.end(), 0);
                // Bias towards low IDs so multi-token counts 1..8 all trigger!
                std::shuffle(perm.begin(), perm.begin() + std::min(c.experts, c.top_k + 3), rng);
                for (int k = 0; k < c.top_k; ++k) h_ids[t * c.top_k + k] = perm[k];
            }
        }
        if (c.inject_invalid) {
            h_ids[0 * c.top_k + 2] = -1;
            h_ids[2 * c.top_k + 5] = c.experts;
            h_ids[3 * c.top_k + 7] = c.experts + 10;
        }
        const int null_exp = 3;
        if (c.inject_null_ptr) {
            h_ids[1 * c.top_k + 1] = null_exp;
            h_ids[3 * c.top_k + 4] = null_exp;
        }

        DevBuf<uint8_t> d_gu(h_gu.size()), d_dn(h_dn.size());
        d_gu.upload(h_gu);
        d_dn.upload(h_dn);

        // Permuted non-contiguous pointer table when use_ptrs=true (simulates Elastic VMM).
        std::vector<const void*> h_gu_ptrs(c.experts), h_dn_ptrs(c.experts);
        for (int e = 0; e < c.experts; ++e) {
            if (c.inject_null_ptr && e == null_exp) {
                h_gu_ptrs[e] = nullptr;
                h_dn_ptrs[e] = nullptr;
            } else {
                const int phys = (c.experts - 1) - e;
                h_gu_ptrs[e] = d_gu.p + size_t(phys) * gu_exp_bytes;
                h_dn_ptrs[e] = d_dn.p + size_t(phys) * dn_exp_bytes;
            }
        }
        DevBuf<const void*> d_gu_ptrs(c.experts), d_dn_ptrs(c.experts);
        d_gu_ptrs.upload(h_gu_ptrs);
        d_dn_ptrs.upload(h_dn_ptrs);

        DevBuf<float> d_x(h_x.size()), d_scales(h_scales.size());
        d_x.upload(h_x);
        d_scales.upload(h_scales);
        DevBuf<int32_t> d_ids(h_ids.size());
        d_ids.upload(h_ids);

        const size_t ws_bytes = moe_verify_route_ws_bytes_26b(std::max(8, c.B));
        DevBuf<uint8_t> d_ws(ws_bytes);
        d_ws.zero();

        DevBuf<float> d_exact(size_t(c.B * c.top_k) * size_t(c.hidden));
        DevBuf<float> d_exdown(size_t(c.B * c.top_k) * size_t(rows_down));
        d_exact.zero();
        d_exdown.zero();

        moe_compact_routes_26b(d_ids.p, d_ws.p, ws_bytes, c.B, c.experts, c.top_k,
                               c.use_ptrs ? d_gu_ptrs.p : nullptr);
        verify_moe_gate_up_gelu_26b(c.use_ptrs ? nullptr : d_gu.p,
                                    c.use_ptrs ? d_gu_ptrs.p : nullptr,
                                    d_x.p, d_ws.p, d_exact.p,
                                    c.B, c.experts, c.top_k, c.hidden, c.cols);

        // Prepare exact_in for down (use d_exact directly when hidden % 32 == 0, else synthetic [B*top_k, dn_cols]).
        std::vector<float> h_dn_in;
        DevBuf<float> d_dn_in(down_valid_k ? 0 : size_t(c.B * c.top_k) * size_t(dn_cols));
        if (!down_valid_k) {
            h_dn_in = make_random_f32(size_t(c.B * c.top_k) * size_t(dn_cols), 6000u + uint32_t(ci), 0.5f);
            d_dn_in.upload(h_dn_in);
        }

        verify_moe_down_26b(c.use_ptrs ? nullptr : d_dn.p,
                            c.use_ptrs ? d_dn_ptrs.p : nullptr,
                            down_valid_k ? d_exact.p : d_dn_in.p,
                            c.use_scales ? d_scales.p : nullptr,
                            d_ws.p, d_exdown.p,
                            c.B, c.experts, c.top_k, rows_down, dn_cols);
        CHECK_HIP(hipDeviceSynchronize());

        // Verify route compaction metadata.
        MoeVerifyRoute26B h_pub{};
        CHECK_HIP(hipMemcpy(&h_pub, d_ws.p, sizeof(h_pub), hipMemcpyDeviceToHost));
        uint32_t h_uc = 0, h_stat = 0;
        CHECK_HIP(hipMemcpy(&h_uc, h_pub.unique_count, sizeof(uint32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&h_stat, h_pub.status, sizeof(uint32_t), hipMemcpyDeviceToHost));
        const bool expect_bad = c.inject_invalid || c.inject_null_ptr;
        require_true((h_stat != 0u) == expect_bad, c.label);
        if (expect_bad) require_true((h_stat & kStatusInvalid) != 0u, "status must set kStatusInvalid");

        // Verify FP64 oracle for gate_up_gelu and down.
        auto got_exact = d_exact.download(size_t(c.B * c.top_k) * size_t(c.hidden));
        auto got_exdown = d_exdown.download(size_t(c.B * c.top_k) * size_t(rows_down));

        std::vector<float> ref_exact_f32(size_t(c.B * c.top_k) * size_t(c.hidden), 0.0f);
        double max_abs_gu = 0.0, max_rel_gu = 0.0;
        double max_abs_dn = 0.0, max_rel_dn = 0.0;
        for (int t = 0; t < c.B; ++t) {
            for (int k = 0; k < c.top_k; ++k) {
                const int slot = t * c.top_k + k;
                const int e = h_ids[slot];
                const bool slot_bad = (e < 0 || e >= c.experts) || (c.inject_null_ptr && e == null_exp);
                if (slot_bad) {
                    for (int r = 0; r < c.hidden; ++r) {
                        require_true(std::isnan(got_exact[size_t(slot) * c.hidden + r]),
                                     "invalid/null MoE gate_up slot must be NaN");
                    }
                    for (int r = 0; r < rows_down; ++r) {
                        require_true(std::isnan(got_exdown[size_t(slot) * rows_down + r]),
                                     "invalid/null MoE down slot must be NaN");
                    }
                    continue;
                }
                const int phys = c.use_ptrs ? ((c.experts - 1) - e) : e;
                const uint8_t* gu_e = h_gu.data() + size_t(phys) * gu_exp_bytes;
                const uint8_t* dn_e = h_dn.data() + size_t(phys) * dn_exp_bytes;
                const float* xt = h_x.data() + size_t(t) * c.cols;
                for (int r = 0; r < c.hidden; ++r) {
                    const double gv = q4_row_dot_f64(gu_e + size_t(r) * gu_row_bytes, xt, c.cols);
                    const double uv = q4_row_dot_f64(gu_e + size_t(c.hidden + r) * gu_row_bytes, xt, c.cols);
                    const double ref = gelu_tanh_f64(gv) * uv;
                    const float got = got_exact[size_t(slot) * c.hidden + r];
                    require_true(std::isfinite(got), "valid MoE gate_up output non-finite");
                    const double ae = std::fabs(double(got) - ref);
                    max_abs_gu = std::max(max_abs_gu, ae);
                    max_rel_gu = std::max(max_rel_gu, ae / std::max(1.0, std::fabs(ref)));
                    ref_exact_f32[size_t(slot) * c.hidden + r] = float(ref);
                }
                const float* dn_src = down_valid_k ? (ref_exact_f32.data() + size_t(slot) * dn_cols)
                                                   : (h_dn_in.data() + size_t(slot) * dn_cols);
                const double sc = c.use_scales ? double(h_scales[e]) : 1.0;
                for (int r = 0; r < rows_down; ++r) {
                    const double ref = q4_row_dot_f64(dn_e + size_t(r) * dn_row_b, dn_src, dn_cols) * sc;
                    const float got = got_exdown[size_t(slot) * rows_down + r];
                    require_true(std::isfinite(got), "valid MoE down output non-finite");
                    const double ae = std::fabs(double(got) - ref);
                    max_abs_dn = std::max(max_abs_dn, ae);
                    max_rel_dn = std::max(max_rel_dn, ae / std::max(1.0, std::fabs(ref)));
                }
            }
        }
        if (max_rel_gu > 5e-5 && max_abs_gu > 5e-5) {
            std::cerr << "FAIL MoE gate_up [" << c.label << "]: max_abs=" << max_abs_gu
                      << " max_rel=" << max_rel_gu << "\n";
            std::exit(1);
        }
        if (max_rel_dn > 5e-5 && max_abs_dn > 5e-5) {
            std::cerr << "FAIL MoE down [" << c.label << "]: max_abs=" << max_abs_dn
                      << " max_rel=" << max_rel_dn << "\n";
            std::exit(1);
        }
        std::cout << "  PASS " << c.label << " (U=" << h_uc << ", gu_rel=" << max_rel_gu
                  << ", dn_rel=" << max_rel_dn << ")\n";
    }

    // HIP-Graph capture + dynamic-route replay test (0 host syncs).
    {
        const int B = 5, experts = 16, top_k = 8, hidden = 64, cols = 128;
        auto h_gu = make_random_q4(size_t(experts) * 2 * hidden, cols, 7771u);
        auto h_dn = make_random_q4(size_t(experts) * cols, hidden, 7772u);
        auto h_x = make_random_f32(size_t(B) * cols, 7773u, 0.7f);
        auto h_sc = make_random_f32(experts, 7774u, 1.2f);
        DevBuf<uint8_t> d_gu(h_gu.size()), d_dn(h_dn.size());
        d_gu.upload(h_gu); d_dn.upload(h_dn);
        DevBuf<float> d_x(h_x.size()), d_sc(h_sc.size());
        d_x.upload(h_x); d_sc.upload(h_sc);
        DevBuf<int32_t> d_ids(B * top_k);
        const size_t ws_bytes = moe_verify_route_ws_bytes_26b(8);
        DevBuf<uint8_t> d_ws(ws_bytes);
        DevBuf<float> d_exact(B * top_k * hidden), d_exdown(B * top_k * cols);

        hipStream_t st{};
        CHECK_HIP(hipStreamCreate(&st));
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        CHECK_HIP(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
        moe_compact_routes_26b(d_ids.p, d_ws.p, ws_bytes, B, experts, top_k, nullptr, st);
        verify_moe_gate_up_gelu_26b(d_gu.p, nullptr, d_x.p, d_ws.p, d_exact.p, B, experts, top_k, hidden, cols, st);
        verify_moe_down_26b(d_dn.p, nullptr, d_exact.p, d_sc.p, d_ws.p, d_exdown.p, B, experts, top_k, cols, hidden, st);
        CHECK_HIP(hipStreamEndCapture(st, &graph));
        CHECK_HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay twice with completely different expert routings (U changes dynamically inside graph!).
        for (int rep = 0; rep < 2; ++rep) {
            std::vector<int32_t> h_ids(B * top_k);
            for (int t = 0; t < B; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    h_ids[t * top_k + k] = (rep == 0) ? ((k + t) % experts) : ((k * 2 + (t & 1)) % experts);
                }
            }
            d_ids.upload(h_ids);
            CHECK_HIP(hipGraphLaunch(exec, st));
            CHECK_HIP(hipStreamSynchronize(st));
            auto got = d_exdown.download(B * top_k * cols);
            std::vector<double> ref(B * top_k * cols);
            const size_t gu_rb = size_t(cols / 32) * 18u;
            const size_t dn_rb = size_t(hidden / 32) * 18u;
            for (int t = 0; t < B; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    const int slot = t * top_k + k;
                    const int e = h_ids[slot];
                    const uint8_t* gu_e = h_gu.data() + size_t(e) * 2 * hidden * gu_rb;
                    const uint8_t* dn_e = h_dn.data() + size_t(e) * cols * dn_rb;
                    std::vector<float> act(hidden);
                    for (int r = 0; r < hidden; ++r) {
                        const double g = q4_row_dot_f64(gu_e + size_t(r) * gu_rb, h_x.data() + size_t(t) * cols, cols);
                        const double u = q4_row_dot_f64(gu_e + size_t(hidden + r) * gu_rb, h_x.data() + size_t(t) * cols, cols);
                        act[r] = float(gelu_tanh_f64(g) * u);
                    }
                    for (int r = 0; r < cols; ++r) {
                        ref[size_t(slot) * cols + r] =
                            q4_row_dot_f64(dn_e + size_t(r) * dn_rb, act.data(), hidden) * double(h_sc[e]);
                    }
                }
            }
            assert_close(rep == 0 ? "MoE Graph replay #0" : "MoE Graph replay #1", got, ref, 5e-5, 5e-5);
        }
        CHECK_HIP(hipGraphExecDestroy(exec));
        CHECK_HIP(hipGraphDestroy(graph));
        CHECK_HIP(hipStreamDestroy(st));
        std::cout << "  PASS MoE HIP-Graph capture & dynamic-U replay\n";
    }
}

// ============================================================================
// Test 2: Shared Dense Verify + MTP Linear Suite (B=1..8, two_pass & fast_fp16,
//         x_fp16 / out_fp16 chaining, QKV with/without V, odd TP shapes, status)
// ============================================================================
void test_verify_linear() {
    std::cout << "[Test 2] Shared Verify & MTP Linear Suite (GEMV, GEMM, QKV, Gate+Up+GeGLU)...\n";
    struct Shape { int M, K, B; const char* label; };
    const std::vector<Shape> gemm_shapes = {
        {1024, 1024, 1, "MTP B=1"},
        {1024, 5632, 2, "MTP pre_proj B=2"},
        {2816, 1024, 4, "MTP post_proj B=4"},
        {2816, 2112, 5, "26B dense_down B=5"},
        {2816, 2816, 6, "26B hidden B=6"},
        {4096, 2816, 8, "26B local_q B=8"},
        {8192, 2816, 8, "26B global_q B=8"},
        {137,  352,  5, "TP odd M=137, odd blocks K=352 B=5"},
        {705,  96,   8, "TP odd M=705, odd blocks K=96 B=8"},
        {64,   256,  9, "B=9 (>8 chunking)"},
    };

    for (size_t i = 0; i < gemm_shapes.size(); ++i) {
        const auto& s = gemm_shapes[i];
        auto h_w = make_random_q4(size_t(s.M), s.K, 10000u + uint32_t(i * 7), 0.06f);
        auto h_x = make_random_f32(size_t(s.B) * s.K, 11000u + uint32_t(i * 11), 0.8f);
        std::vector<_Float16> h_xh(h_x.size());
        for (size_t j = 0; j < h_x.size(); ++j) h_xh[j] = _Float16(h_x[j]);

        const size_t rb = size_t(s.K / 32) * 18u;
        std::vector<double> ref(size_t(s.B) * s.M), ref_xh(size_t(s.B) * s.M);
        for (int b = 0; b < s.B; ++b) {
            for (int r = 0; r < s.M; ++r) {
                ref[size_t(b) * s.M + r] = q4_row_dot_f64(h_w.data() + size_t(r) * rb, h_x.data() + size_t(b) * s.K, s.K);
                ref_xh[size_t(b) * s.M + r] = q4_row_dot_f16x_f64(h_w.data() + size_t(r) * rb, h_xh.data() + size_t(b) * s.K, s.K);
            }
        }

        DevBuf<uint8_t> d_w(h_w.size());
        DevBuf<float> d_x(h_x.size()), d_y(size_t(s.B) * s.M);
        DevBuf<_Float16> d_xh(h_xh.size());
        DevBuf<uint32_t> d_status(1);
        d_w.upload(h_w); d_x.upload(h_x); d_xh.upload(h_xh);

        if (s.B == 1) {
            q4_gemv_b1_26b(d_w.p, d_x.p, d_y.p, s.M, s.K);
            CHECK_HIP(hipDeviceSynchronize());
            assert_close("q4_gemv_b1_26b", d_y.download(ref.size()), ref, 5e-5, 5e-5);
        }
        if (s.B <= 4 || s.B == 6) {
            q4_gemv_bn_26b(d_w.p, d_x.p, d_y.p, s.M, s.K, s.B);
            CHECK_HIP(hipDeviceSynchronize());
            assert_close("q4_gemv_bn_26b", d_y.download(ref.size()), ref, 5e-5, 5e-5);
        }

        // two_pass
        d_status.zero();
        Verify26BOptions opts{};
        opts.precision = WmmaPrecision26B::two_pass;
        opts.status = d_status.p;
        q4_verify_gemm_26b(d_w.p, d_x.p, d_y.p, s.M, s.K, s.B, opts);
        CHECK_HIP(hipDeviceSynchronize());
        assert_close(s.label, d_y.download(ref.size()), ref, 5e-4, 5e-4);
        require_true(d_status.download(1)[0] == 0u, "two_pass status should be 0 on finite input");

        // fast_fp16 from FP32 x
        d_status.zero();
        opts.precision = WmmaPrecision26B::fast_fp16;
        opts.x_fp16 = nullptr;
        q4_verify_gemm_26b(d_w.p, d_x.p, d_y.p, s.M, s.K, s.B, opts);
        CHECK_HIP(hipDeviceSynchronize());
        assert_close("fast_fp16 FP32-x", d_y.download(ref.size()), ref, 5e-3, 5e-2);
        require_true(d_status.download(1)[0] == 0u, "fast_fp16 status should be 0 on finite input");

        // fast_fp16 from pre-packed x_fp16 (x == nullptr!)
        d_status.zero();
        opts.x_fp16 = d_xh.p;
        q4_verify_gemm_26b(d_w.p, nullptr, d_y.p, s.M, s.K, s.B, opts);
        CHECK_HIP(hipDeviceSynchronize());
        assert_close("fast_fp16 x_fp16", d_y.download(ref_xh.size()), ref_xh, 5e-3, 5e-2);
        require_true(d_status.download(1)[0] == 0u, "fast_fp16 x_fp16 status should be 0");
    }
    std::cout << "  PASS q4_gemv_b1/bn & q4_verify_gemm_26b (all 10 shapes, two_pass + fast_fp16 + x_fp16)\n";

    // QKV tests (both 3-proj local and 2-proj global with w_v == nullptr, B = 1, 2, 4, 5, 8, odd TP).
    struct QkvCase { int Mq, Mkv, K, B; bool has_v; const char* label; };
    const std::vector<QkvCase> qkv_cases = {
        {256, 128, 256, 1, true,  "QKV B=1 local"},
        {256, 128, 256, 2, false, "QK  B=2 global (w_v=null)"},
        {256, 128, 256, 4, true,  "QKV B=4 local"},
        {512, 256, 1024, 5, true, "QKV B=5 local"},
        {512, 128, 1024, 8, false,"QK  B=8 global (w_v=null)"},
        {137, 71,  352, 6, true,  "QKV B=6 odd TP"},
    };
    for (size_t i = 0; i < qkv_cases.size(); ++i) {
        const auto& c = qkv_cases[i];
        auto h_wq = make_random_q4(c.Mq, c.K, 20000u + uint32_t(i));
        auto h_wk = make_random_q4(c.Mkv, c.K, 21000u + uint32_t(i));
        auto h_wv = make_random_q4(c.Mkv, c.K, 22000u + uint32_t(i));
        auto h_x = make_random_f32(size_t(c.B) * c.K, 23000u + uint32_t(i), 0.7f);
        std::vector<_Float16> h_xh(h_x.size());
        for (size_t j = 0; j < h_x.size(); ++j) h_xh[j] = _Float16(h_x[j]);

        const size_t rb = size_t(c.K / 32) * 18u;
        std::vector<double> rq(size_t(c.B) * c.Mq), rk(size_t(c.B) * c.Mkv), rv(size_t(c.B) * c.Mkv);
        for (int b = 0; b < c.B; ++b) {
            const float* xb = h_x.data() + size_t(b) * c.K;
            for (int r = 0; r < c.Mq; ++r) rq[size_t(b) * c.Mq + r] = q4_row_dot_f64(h_wq.data() + size_t(r) * rb, xb, c.K);
            for (int r = 0; r < c.Mkv; ++r) {
                rk[size_t(b) * c.Mkv + r] = q4_row_dot_f64(h_wk.data() + size_t(r) * rb, xb, c.K);
                if (c.has_v) rv[size_t(b) * c.Mkv + r] = q4_row_dot_f64(h_wv.data() + size_t(r) * rb, xb, c.K);
            }
        }
        DevBuf<uint8_t> d_wq(h_wq.size()), d_wk(h_wk.size()), d_wv(c.has_v ? h_wv.size() : 0);
        d_wq.upload(h_wq); d_wk.upload(h_wk); if (c.has_v) d_wv.upload(h_wv);
        DevBuf<float> d_x(h_x.size()), d_q(rq.size()), d_k(rk.size()), d_v(c.has_v ? rv.size() : 0);
        d_x.upload(h_x);
        DevBuf<_Float16> d_xh(h_xh.size()); d_xh.upload(h_xh);

        for (int mode = 0; mode < 2; ++mode) {
            Verify26BOptions opts{};
            opts.precision = (mode == 0) ? WmmaPrecision26B::two_pass : WmmaPrecision26B::fast_fp16;
            opts.x_fp16 = (mode == 1) ? d_xh.p : nullptr;
            q4_verify_qkv_26b(d_wq.p, d_wk.p, c.has_v ? d_wv.p : nullptr,
                              (mode == 1) ? nullptr : d_x.p,
                              d_q.p, d_k.p, c.has_v ? d_v.p : nullptr,
                              c.Mq, c.Mkv, c.K, c.B, opts);
            CHECK_HIP(hipDeviceSynchronize());
            const double tol_r = (mode == 0) ? 5e-4 : 5e-3;
            const double tol_a = (mode == 0) ? 5e-4 : 5e-2;
            assert_close(c.label, d_q.download(rq.size()), rq, tol_r, tol_a);
            assert_close(c.label, d_k.download(rk.size()), rk, tol_r, tol_a);
            if (c.has_v) assert_close(c.label, d_v.download(rv.size()), rv, tol_r, tol_a);
        }
    }
    std::cout << "  PASS q4_verify_qkv_26b (local 3-proj & global 2-proj, two_pass & fast_fp16)\n";

    // Gate + Up + GeGLU + FP16 chaining -> Down test.
    for (int B : {1, 2, 4, 5, 6, 8}) {
        const int M = (B == 5) ? 2112 : 256;
        const int K = (B == 5) ? 2816 : 352; // K=352 tests odd blocks too!
        const int M_dn = 128;
        auto h_wg = make_random_q4(M, K, 30000u + uint32_t(B), 0.05f);
        auto h_wu = make_random_q4(M, K, 31000u + uint32_t(B), 0.05f);
        auto h_wd = make_random_q4(M_dn, M, 32000u + uint32_t(B), 0.05f);
        auto h_x = make_random_f32(size_t(B) * K, 33000u + uint32_t(B), 0.6f);

        const size_t rb = size_t(K / 32) * 18u;
        const size_t rb_d = size_t(M / 32) * 18u;
        std::vector<double> ref_gu(size_t(B) * M);
        std::vector<float> ref_gu_f32(size_t(B) * M);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < M; ++r) {
                const double g = q4_row_dot_f64(h_wg.data() + size_t(r) * rb, h_x.data() + size_t(b) * K, K);
                const double u = q4_row_dot_f64(h_wu.data() + size_t(r) * rb, h_x.data() + size_t(b) * K, K);
                ref_gu[size_t(b) * M + r] = gelu_tanh_f64(g) * u;
                ref_gu_f32[size_t(b) * M + r] = float(ref_gu[size_t(b) * M + r]);
            }
        }
        std::vector<double> ref_dn(size_t(B) * M_dn);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < M_dn; ++r) {
                ref_dn[size_t(b) * M_dn + r] = q4_row_dot_f64(h_wd.data() + size_t(r) * rb_d, ref_gu_f32.data() + size_t(b) * M, M);
            }
        }

        DevBuf<uint8_t> d_wg(h_wg.size()), d_wu(h_wu.size()), d_wd(h_wd.size());
        d_wg.upload(h_wg); d_wu.upload(h_wu); d_wd.upload(h_wd);
        DevBuf<float> d_x(h_x.size()), d_y(ref_gu.size()), d_dn(ref_dn.size());
        DevBuf<_Float16> d_y16(ref_gu.size());
        d_x.upload(h_x);

        // two_pass
        Verify26BOptions opts{};
        opts.precision = WmmaPrecision26B::two_pass;
        q4_verify_gate_up_gelu_26b(d_wg.p, d_wu.p, d_x.p, d_y.p, M, K, B, opts);
        CHECK_HIP(hipDeviceSynchronize());
        assert_close("gate_up_gelu two_pass", d_y.download(ref_gu.size()), ref_gu, 5e-4, 5e-4);

        // fast_fp16 chaining with y == nullptr, out_fp16 -> x_fp16 of down!
        opts.precision = WmmaPrecision26B::fast_fp16;
        opts.out_fp16 = d_y16.p;
        q4_verify_gate_up_gelu_26b(d_wg.p, d_wu.p, d_x.p, nullptr, M, K, B, opts);
        Verify26BOptions d_opts{};
        d_opts.precision = WmmaPrecision26B::fast_fp16;
        d_opts.x_fp16 = d_y16.p;
        q4_verify_gemm_26b(d_wd.p, nullptr, d_dn.p, M_dn, M, B, d_opts);
        CHECK_HIP(hipDeviceSynchronize());
        assert_close("gate_up_gelu->down fast_fp16 chain", d_dn.download(ref_dn.size()), ref_dn, 1.5e-2, 1e-1);
    }

    // Sticky status NaN check on WMMA.
    {
        const int M = 64, K = 128, B = 5;
        auto h_w = make_random_q4(M, K, 39000u);
        auto h_x = make_random_f32(size_t(B) * K, 39001u);
        h_x[2 * K + 17] = std::numeric_limits<float>::quiet_NaN();
        DevBuf<uint8_t> d_w(h_w.size()); d_w.upload(h_w);
        DevBuf<float> d_x(h_x.size()), d_y(size_t(B) * M); d_x.upload(h_x);
        DevBuf<uint32_t> d_st(1); d_st.zero();
        Verify26BOptions opts{};
        opts.precision = WmmaPrecision26B::two_pass;
        opts.status = d_st.p;
        q4_verify_gemm_26b(d_w.p, d_x.p, d_y.p, M, K, B, opts);
        CHECK_HIP(hipDeviceSynchronize());
        require_true((d_st.download(1)[0] & kStatusNonFinite) != 0u, "WMMA status must catch NaN");
    }
    std::cout << "  PASS q4_verify_gate_up_gelu_26b + FP16 chaining + NaN status\n";
}

// ============================================================================
// Test 3: Fused Non-Temporal LM Heads (argmax + softcap + out_probs + raw_logits
//         + tie/NaN + top2_batch {id0, id1, p0, p1, l0, l1, bad} + vocab=1)
// ============================================================================
void test_lm_heads() {
    std::cout << "[Test 3] Fused Non-Temporal LM Heads (Argmax & Top-2 Softmax)...\n";
    struct LmCase { int vocab, cols, B; float softcap; bool nt; const char* label; };
    const std::vector<LmCase> cases = {
        {1,    64,  1, 30.0f, true,  "vocab=1 B=1"},
        {517,  96,  1, 30.0f, true,  "B=1 odd blocks softcap=30"},
        {2048, 256, 2, 0.0f,  true,  "B=2 softcap=0"},
        {2048, 256, 4, 30.0f, false, "B=4 softcap=30"},
        {4097, 512, 5, 30.0f, true,  "B=5 WMMA softcap=30"},
        {4097, 512, 6, 0.0f,  true,  "B=6 WMMA softcap=0"},
        {4097, 512, 8, 30.0f, true,  "B=8 WMMA softcap=30"},
        {1025, 96,  8, 30.0f, true,  "B=8 WMMA odd blocks"},
        {513,  256, 9, 30.0f, true,  "B=9 (>8 chunking)"},
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        auto h_w = make_random_q4(c.vocab, c.cols, 40000u + uint32_t(ci * 19), 0.12f);
        auto h_x = make_random_f32(size_t(c.B) * c.cols, 41000u + uint32_t(ci * 23), 1.2f);
        const size_t rb = size_t(c.cols / 32) * 18u;

        // Compute FP64 oracle logits, argmax, max_val, max_prob.
        std::vector<double> ref_raw(size_t(c.B) * c.vocab);
        std::vector<int32_t> ref_id(c.B, -1);
        std::vector<double> ref_val(c.B, -1e300), ref_prob(c.B, 0.0);
        for (int b = 0; b < c.B; ++b) {
            std::vector<double> vals(c.vocab);
            for (int r = 0; r < c.vocab; ++r) {
                const double raw = q4_row_dot_f64(h_w.data() + size_t(r) * rb, h_x.data() + size_t(b) * c.cols, c.cols);
                ref_raw[size_t(b) * c.vocab + r] = raw;
                const double v = (c.softcap > 0.0f) ? (double(c.softcap) * std::tanh(raw / double(c.softcap))) : raw;
                vals[r] = v;
                if (ref_id[b] < 0 || v > ref_val[b]) {
                    ref_val[b] = v;
                    ref_id[b] = r;
                }
            }
            double se = 0.0;
            for (int r = 0; r < c.vocab; ++r) se += std::exp(vals[r] - ref_val[b]);
            ref_prob[b] = 1.0 / se;
        }

        DevBuf<uint8_t> d_w(h_w.size()); d_w.upload(h_w);
        DevBuf<float> d_x(h_x.size()); d_x.upload(h_x);
        DevBuf<int32_t> d_ids(c.B);
        DevBuf<float> d_vals(c.B), d_probs(c.B), d_raw(size_t(c.B) * c.vocab);
        const size_t ws_bytes = q4_verify_lm_head_ws_bytes_26b(c.vocab, std::max(8, c.B));
        DevBuf<uint8_t> d_ws(ws_bytes);

        q4_verify_lm_head_argmax_26b(d_w.p, d_x.p, c.vocab, c.cols, c.B,
                                     d_ids.p, d_vals.p, d_probs.p,
                                     d_ws.p, ws_bytes, c.softcap, c.nt, d_raw.p);
        CHECK_HIP(hipDeviceSynchronize());

        auto got_ids = d_ids.download(c.B);
        auto got_vals = d_vals.download(c.B);
        auto got_probs = d_probs.download(c.B);
        auto got_raw = d_raw.download(ref_raw.size());

        assert_close(c.label, got_raw, ref_raw, 5e-4, 5e-4);
        for (int b = 0; b < c.B; ++b) {
            require_true(got_ids[b] == ref_id[b], c.label);
            require_true(std::fabs(double(got_vals[b]) - ref_val[b]) < 2e-3, "out_vals mismatch");
            require_true(std::fabs(double(got_probs[b]) - ref_prob[b]) < 2e-3, "out_probs mismatch");
        }
    }

    // Tie-breaking (lowest ID) & NaN isolation across B = 1, 4, 8.
    for (int B : {1, 4, 8}) {
        const int vocab = 257, cols = 128;
        const size_t rb = size_t(cols / 32) * 18u;
        std::vector<uint8_t> h_w(size_t(vocab) * rb, 0u);
        // Make rows 17, 103, 255 identical positive Q4 rows -> lowest ID 17 MUST win!
        auto single_row = make_random_q4(1, cols, 55555u, 0.25f);
        // Force positive weights & x so dot product > 0.
        for (int blk = 0; blk < cols / 32; ++blk) {
            uint8_t* p = single_row.data() + size_t(blk) * 18u;
            const uint16_t sc = float_to_f16_bits(0.25f);
            p[0] = uint8_t(sc & 0xFFu); p[1] = uint8_t(sc >> 8);
            for (int j = 0; j < 16; ++j) p[2 + j] = 0xAAu; // +2 everywhere
        }
        for (int r : {17, 103, 255}) std::memcpy(h_w.data() + size_t(r) * rb, single_row.data(), rb);

        std::vector<float> h_x(size_t(B) * cols, 1.0f);
        if (B > 1) h_x[size_t(B - 1) * cols + 5] = std::numeric_limits<float>::quiet_NaN();

        DevBuf<uint8_t> d_w(h_w.size()); d_w.upload(h_w);
        DevBuf<float> d_x(h_x.size()); d_x.upload(h_x);
        DevBuf<int32_t> d_ids(B);
        DevBuf<float> d_vals(B), d_probs(B);
        const size_t ws_bytes = q4_verify_lm_head_ws_bytes_26b(vocab, 8);
        DevBuf<uint8_t> d_ws(ws_bytes);

        q4_verify_lm_head_argmax_26b(d_w.p, d_x.p, vocab, cols, B,
                                     d_ids.p, d_vals.p, d_probs.p,
                                     d_ws.p, ws_bytes, 30.0f, true, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        auto got_ids = d_ids.download(B);
        auto got_vals = d_vals.download(B);
        auto got_probs = d_probs.download(B);
        for (int b = 0; b < B; ++b) {
            if (B > 1 && b == B - 1) {
                require_true(got_ids[b] == -1, "NaN row must return id == -1");
                require_true(std::isnan(got_vals[b]) && std::isnan(got_probs[b]), "NaN row must return NaN val/prob");
            } else {
                require_true(got_ids[b] == 17, "tie-break must select lowest token ID 17");
                require_true(std::isfinite(got_vals[b]) && got_probs[b] > 0.0f && got_probs[b] <= 1.0f, "valid tie-break stats");
            }
        }
    }
    std::cout << "  PASS q4_verify_lm_head_argmax_26b (B=1..9, softcap=0/30, out_vals/probs/raw_logits, tie/NaN)\n";

    // Top-2 Softmax Batch tests (B=1, 2, 4, vocab=1, tie-break, NaN isolation).
    for (int vocab : {1, 517, 4099}) {
        for (int B : {1, 2, 4}) {
            const int cols = (vocab == 517) ? 96 : 256;
            auto h_w = make_random_q4(vocab, cols, 60000u + uint32_t(vocab + B), 0.15f);
            auto h_x = make_random_f32(size_t(B) * cols, 61000u + uint32_t(vocab + B), 1.0f);
            const bool inject_nan = (vocab > 1 && B >= 2);
            if (inject_nan) h_x[size_t(B - 1) * cols + 3] = std::numeric_limits<float>::quiet_NaN();

            DevBuf<uint8_t> d_w(h_w.size()); d_w.upload(h_w);
            DevBuf<float> d_x(h_x.size()); d_x.upload(h_x);
            DevBuf<Top2Prob26B> d_out(B);
            const size_t ws_bytes = q4_lm_head_top2_batch_ws_bytes_26b(vocab, B);
            DevBuf<uint8_t> d_ws(ws_bytes);

            q4_lm_head_top2_batch_26b(d_w.p, d_x.p, vocab, cols, B, d_out.p, d_ws.p, ws_bytes, true);
            CHECK_HIP(hipDeviceSynchronize());
            auto got = d_out.download(B);

            const size_t rb = size_t(cols / 32) * 18u;
            for (int b = 0; b < B; ++b) {
                if (inject_nan && b == B - 1) {
                    require_true(got[b].bad == 1u && got[b].id0 == -1 && got[b].id1 == -1, "top2 NaN bad/ids");
                    require_true(std::isnan(got[b].p0) && std::isnan(got[b].p1) &&
                                 std::isnan(got[b].l0) && std::isnan(got[b].l1), "top2 NaN fields");
                    continue;
                }
                int32_t i0 = -1, i1 = -1;
                double v0 = -1e300, v1 = -1e300;
                std::vector<double> logits(vocab);
                for (int r = 0; r < vocab; ++r) {
                    const double v = q4_row_dot_f64(h_w.data() + size_t(r) * rb, h_x.data() + size_t(b) * cols, cols);
                    logits[r] = v;
                    if (i0 < 0 || v > v0) {
                        v1 = v0; i1 = i0;
                        v0 = v;  i0 = r;
                    } else if (i1 < 0 || v > v1) {
                        v1 = v;  i1 = r;
                    }
                }
                double se = 0.0;
                for (int r = 0; r < vocab; ++r) se += std::exp(logits[r] - v0);
                const double p0 = 1.0 / se;
                const double p1 = (i1 >= 0) ? (std::exp(v1 - v0) / se) : 0.0;

                require_true(got[b].bad == 0u, "top2 valid row bad==0");
                require_true(got[b].id0 == i0 && got[b].id1 == i1, "top2 ids exact match");
                require_true(std::fabs(double(got[b].p0) - p0) < 1e-4, "top2 p0 match");
                require_true(std::fabs(double(got[b].p1) - p1) < 1e-4, "top2 p1 match");
                require_true(std::fabs(double(got[b].l0) - v0) < 1e-3, "top2 l0 match");
                if (i1 >= 0) {
                    require_true(std::fabs(double(got[b].l1) - v1) < 1e-3, "top2 l1 match");
                } else {
                    require_true(got[b].l1 == 0.0f && got[b].p1 == 0.0f, "top2 vocab=1 l1/p1 == 0");
                }
            }
        }
    }
    std::cout << "  PASS q4_lm_head_top2_batch_26b (B=1,2,4, vocab=1/517/4099, exact probs/logits, NaN)\n";
}

// ============================================================================
// Test 4: Audit Regressions (26B):
//   1. [P2] LM Head 1-ULP near-tie (1.000360012 vs 1.000360131 -> ID 1) across B=1,4,5,8
//   2. [P2] Fused GeGLU out_fp16 overflow (FP32=262144 -> +inf -> status != 0)
//   3. [P3] Verify GEMM / QKV / GateUpGeGLU B=1,2,3 honors explicit x_fp16
// ============================================================================
void test_audit_regressions() {
    std::cout << "[Test 4] 26B Audit Regressions (LM near-tie, GeGLU out_fp16 overflow, B=1..3 x_fp16)...\n";

    // Regression 1: 1-ULP near-tie ordering (1.000360012 vs 1.000360131) across B=1,4,5,8
    {
        const int V = 128, K = 512;
        const size_t rb = size_t(K / 32) * 18u;
        std::vector<uint8_t> h_w(size_t(V) * rb, 0u);
        const uint16_t sc1 = float_to_f16_bits(1.0f);
        auto set_row_unit = [&](int row, int blk) {
            uint8_t* p = h_w.data() + size_t(row) * rb + size_t(blk) * 18u;
            p[0] = uint8_t(sc1 & 0xFFu); p[1] = uint8_t(sc1 >> 8);
            for (int j = 0; j < 16; ++j) p[2 + j] = 0x88u;
            p[2] = 0x89u; // elem 0 = +1
        };
        set_row_unit(0, 0); // row 0 dot = x[0]  = 1.000360012f
        set_row_unit(1, 1); // row 1 dot = x[32] = 1.000360131f
        DevBuf<uint8_t> d_w(h_w.size()); d_w.upload(h_w);

        for (float cap : {0.0f, 30.0f}) {
            for (int B : {1, 4, 5, 8}) {
                std::vector<float> h_x(size_t(B) * K, 0.0f);
                for (int b = 0; b < B; ++b) {
                    h_x[size_t(b) * K + 0] = 1.000360012f;
                    h_x[size_t(b) * K + 32] = 1.000360131f;
                }
                const size_t ws_bytes = q4_verify_lm_head_ws_bytes_26b(V, B);
                DevBuf<float> d_x(h_x.size()); d_x.upload(h_x);
                DevBuf<int32_t> d_ids(B);
                DevBuf<float> d_vals(B), d_probs(B);
                DevBuf<uint8_t> d_ws(ws_bytes);
                q4_verify_lm_head_argmax_26b(d_w.p, d_x.p, V, K, B,
                                             d_ids.p, d_vals.p, d_probs.p,
                                             d_ws.p, ws_bytes, cap, true, nullptr);
                CHECK_HIP(hipDeviceSynchronize());
                auto got_ids = d_ids.download(B);
                for (int b = 0; b < B; ++b) {
                    if (got_ids[b] != 1) {
                        std::cerr << "  FAIL [AUDIT-1] 26B LM head near-tie B=" << B
                                  << " cap=" << cap << " got=" << got_ids[b] << " (expected 1)\n";
                        std::exit(1);
                    }
                }
            }
        }
        std::cout << "  PASS AUDIT-1: 26B LM head 1-ULP near-tie (1.000360012 vs 1.000360131 -> ID 1) B=1,4,5,8\n";
    }

    // Regression 2: Fused GeGLU out_fp16 overflow (FP32=262144 -> out_fp16=+inf -> status != 0)
    {
        const int M = 32, K = 512;
        const size_t rb = size_t(K / 32) * 18u;
        std::vector<uint8_t> h_wg(size_t(M) * rb, 0u), h_wu(size_t(M) * rb, 0u);
        const uint16_t sc1 = float_to_f16_bits(1.0f);
        auto fill_unit_8 = [&](std::vector<uint8_t>& buf, int row) {
            uint8_t* p = buf.data() + size_t(row) * rb;
            p[0] = uint8_t(sc1 & 0xFFu); p[1] = uint8_t(sc1 >> 8);
            for (int j = 0; j < 16; ++j) p[2 + j] = 0x88u;
            for (int j = 0; j < 8; ++j) p[2 + j] = 0x89u;
        };
        fill_unit_8(h_wg, 0);
        fill_unit_8(h_wu, 0);
        DevBuf<uint8_t> d_wg(h_wg.size()), d_wu(h_wu.size());
        d_wg.upload(h_wg); d_wu.upload(h_wu);

        for (WmmaPrecision26B prec : {WmmaPrecision26B::two_pass, WmmaPrecision26B::fast_fp16}) {
            for (int B : {1, 4, 5, 8}) {
                std::vector<float> h_x(size_t(B) * K, 0.0f);
                std::vector<_Float16> h_xh(size_t(B) * K, _Float16(0.0f));
                for (int b = 0; b < B; ++b) {
                    for (int j = 0; j < 8; ++j) {
                        h_x[size_t(b) * K + j] = 64.0f;
                        h_xh[size_t(b) * K + j] = _Float16(64.0f);
                    }
                }
                DevBuf<float> d_x(h_x.size()), d_y(size_t(B) * M);
                DevBuf<_Float16> d_xh(h_xh.size()), d_yh(size_t(B) * M);
                DevBuf<uint32_t> d_stat(1);
                d_x.upload(h_x); d_xh.upload(h_xh); d_stat.zero();

                Verify26BOptions opts{};
                opts.precision = prec;
                opts.status = d_stat.p;
                opts.x_fp16 = (prec == WmmaPrecision26B::fast_fp16) ? d_xh.p : nullptr;
                opts.out_fp16 = d_yh.p;
                q4_verify_gate_up_gelu_26b(d_wg.p, d_wu.p, d_x.p, d_y.p, M, K, B, opts);
                CHECK_HIP(hipDeviceSynchronize());

                auto gy = d_y.download(size_t(B) * M);
                auto gyh = d_yh.download(size_t(B) * M);
                auto gst = d_stat.download(1);
                bool ok = (gst[0] != 0u) && ((gst[0] & kStatusHalfOverflow) != 0u);
                for (int b = 0; b < B; ++b) {
                    const float vf = gy[size_t(b) * M];
                    const float vh = float(gyh[size_t(b) * M]);
                    ok &= (std::fabs(vf - 262144.0f) < 1.0f);
                    ok &= (std::isinf(vh) && vh > 0.0f);
                }
                if (!ok) {
                    std::cerr << "  FAIL [AUDIT-2] 26B GeGLU out_fp16 overflow prec=" << int(prec)
                              << " B=" << B << " st=0x" << std::hex << gst[0] << std::dec
                              << " y0=" << gy[0] << " yh0=" << float(gyh[0]) << "\n";
                    std::exit(1);
                }
            }
        }
        std::cout << "  PASS AUDIT-2: 26B GeGLU out_fp16 overflow (262144 -> +inf -> status != 0)\n";
    }

    // Regression 3: Verify GEMM / QKV / GateUpGeGLU at B=1,2,3 honors explicit x_fp16 (distinct from FP32 x)
    {
        const int M = 64, K = 128;
        const size_t rb = size_t(K / 32) * 18u;
        auto h_w = make_random_q4(M, K, 9201u, 0.1f);
        auto h_wk = make_random_q4(M, K, 9202u, 0.1f);
        auto h_wv = make_random_q4(M, K, 9203u, 0.1f);
        auto h_wu = make_random_q4(M, K, 9204u, 0.1f);
        DevBuf<uint8_t> d_w(h_w.size()), d_wk(h_wk.size()), d_wv(h_wv.size()), d_wu(h_wu.size());
        d_w.upload(h_w); d_wk.upload(h_wk); d_wv.upload(h_wv); d_wu.upload(h_wu);

        for (int B : {1, 2, 3}) {
            std::vector<float> h_x_f32(size_t(B) * K, 1.25f);
            std::vector<_Float16> h_x_fp16(size_t(B) * K, _Float16(-1.5f));

            std::vector<double> ref_gemm(size_t(B) * M), ref_k(size_t(B) * M), ref_v(size_t(B) * M), ref_gu(size_t(B) * M);
            for (int b = 0; b < B; ++b) {
                const _Float16* xb = h_x_fp16.data() + size_t(b) * K;
                for (int r = 0; r < M; ++r) {
                    const double g = q4_row_dot_f16x_f64(h_w.data() + size_t(r) * rb, xb, K);
                    const double u = q4_row_dot_f16x_f64(h_wu.data() + size_t(r) * rb, xb, K);
                    ref_gemm[size_t(b) * M + r] = g;
                    ref_k[size_t(b) * M + r] = q4_row_dot_f16x_f64(h_wk.data() + size_t(r) * rb, xb, K);
                    ref_v[size_t(b) * M + r] = q4_row_dot_f16x_f64(h_wv.data() + size_t(r) * rb, xb, K);
                    ref_gu[size_t(b) * M + r] = gelu_tanh_f64(g) * u;
                }
            }

            DevBuf<float> d_x(h_x_f32.size()), d_y(size_t(B) * M), d_yk(size_t(B) * M), d_yv(size_t(B) * M);
            DevBuf<_Float16> d_xh(h_x_fp16.size());
            d_x.upload(h_x_f32); d_xh.upload(h_x_fp16);

            Verify26BOptions vo{};
            vo.precision = WmmaPrecision26B::fast_fp16;
            vo.x_fp16 = d_xh.p;

            q4_verify_gemm_26b(d_w.p, d_x.p, d_y.p, M, K, B, vo);
            CHECK_HIP(hipDeviceSynchronize());
            assert_close("AUDIT-3 26B verify_gemm x_fp16", d_y.download(size_t(B) * M), ref_gemm, 2e-3, 2e-3);

            q4_verify_qkv_26b(d_w.p, d_wk.p, d_wv.p, d_x.p, d_y.p, d_yk.p, d_yv.p, M, M, K, B, vo);
            CHECK_HIP(hipDeviceSynchronize());
            assert_close("AUDIT-3 26B verify_qkv Q x_fp16", d_y.download(size_t(B) * M), ref_gemm, 2e-3, 2e-3);
            assert_close("AUDIT-3 26B verify_qkv K x_fp16", d_yk.download(size_t(B) * M), ref_k, 2e-3, 2e-3);
            assert_close("AUDIT-3 26B verify_qkv V x_fp16", d_yv.download(size_t(B) * M), ref_v, 2e-3, 2e-3);

            q4_verify_gate_up_gelu_26b(d_w.p, d_wu.p, d_x.p, d_y.p, M, K, B, vo);
            CHECK_HIP(hipDeviceSynchronize());
            assert_close("AUDIT-3 26B verify_gate_up_gelu x_fp16", d_y.download(size_t(B) * M), ref_gu, 5e-3, 5e-3);
        }
        std::cout << "  PASS AUDIT-3: 26B verify_gemm/qkv/gate_up_gelu B=1,2,3 honors explicit x_fp16\n";
    }

    // Regression 4: Wave-6B Dual-Issue 24-bit FP32 strict rel_l2 <= 5e-7 gate (B=3..8, M>1024, 16+8 tail + odd-M + NaN)
    {
        for (int B : {3, 4, 5, 6, 7, 8}) {
            const int M = 1091, K = 768; // 24 blocks = 16 + 8 tail, odd M > 1024
            const size_t rb = size_t(K / 32) * 18u;
            auto h_wg = make_random_q4(M, K, 94000u + uint32_t(B), 0.08f);
            auto h_wu = make_random_q4(M, K, 94100u + uint32_t(B), 0.08f);
            auto h_wk = make_random_q4(129, K, 94200u + uint32_t(B), 0.08f);
            auto h_wv = make_random_q4(129, K, 94300u + uint32_t(B), 0.08f);
            auto h_x = make_random_f32(size_t(B) * K, 94400u + uint32_t(B), 1.5f);

            std::vector<double> rg(size_t(B) * M), ru(size_t(B) * M), rgu(size_t(B) * M);
            std::vector<double> rk(size_t(B) * 129), rv(size_t(B) * 129);
            for (int b = 0; b < B; ++b) {
                const float* xb = h_x.data() + size_t(b) * K;
                for (int r = 0; r < M; ++r) {
                    const double g = q4_row_dot_f64(h_wg.data() + size_t(r) * rb, xb, K);
                    const double u = q4_row_dot_f64(h_wu.data() + size_t(r) * rb, xb, K);
                    rg[size_t(b) * M + r] = g;
                    ru[size_t(b) * M + r] = u;
                    rgu[size_t(b) * M + r] = gelu_tanh_f64(g) * u;
                }
                for (int r = 0; r < 129; ++r) {
                    rk[size_t(b) * 129 + r] = q4_row_dot_f64(h_wk.data() + size_t(r) * rb, xb, K);
                    rv[size_t(b) * 129 + r] = q4_row_dot_f64(h_wv.data() + size_t(r) * rb, xb, K);
                }
            }

            DevBuf<uint8_t> d_wg(h_wg.size()), d_wu(h_wu.size()), d_wk(h_wk.size()), d_wv(h_wv.size());
            d_wg.upload(h_wg); d_wu.upload(h_wu); d_wk.upload(h_wk); d_wv.upload(h_wv);
            DevBuf<float> d_x(h_x.size()), d_y(size_t(B) * M), d_yk(size_t(B) * 129), d_yv(size_t(B) * 129);
            d_x.upload(h_x);
            DevBuf<uint32_t> d_stat(1);
            d_stat.zero();

            Verify26BOptions vo{};
            vo.precision = WmmaPrecision26B::two_pass;
            vo.status = d_stat.p;

            auto check_rel_l2 = [&](const char* label, const std::vector<float>& got, const std::vector<double>& ref) {
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    require_true(std::isfinite(got[i]), "dual_f32 finite output");
                    const double d = double(got[i]) - ref[i];
                    num += d * d;
                    den += ref[i] * ref[i];
                }
                const double rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
                if (rel > 5e-7) {
                    std::cerr << "  FAIL [AUDIT-4] " << label << " B=" << B << " rel_l2=" << rel << " > 5e-7\n";
                    std::exit(1);
                }
            };

            q4_verify_gemm_26b(d_wg.p, d_x.p, d_y.p, M, K, B, vo);
            CHECK_HIP(hipDeviceSynchronize());
            check_rel_l2("26B dual_f32 verify_gemm", d_y.download(rg.size()), rg);
            require_true(d_stat.download(1)[0] == 0u, "dual_f32 gemm status==0");

            q4_verify_qkv_26b(d_wg.p, d_wk.p, d_wv.p, d_x.p, d_y.p, d_yk.p, d_yv.p, M, 129, K, B, vo);
            CHECK_HIP(hipDeviceSynchronize());
            check_rel_l2("26B dual_f32 verify_qkv Q", d_y.download(rg.size()), rg);
            check_rel_l2("26B dual_f32 verify_qkv K", d_yk.download(rk.size()), rk);
            check_rel_l2("26B dual_f32 verify_qkv V", d_yv.download(rv.size()), rv);

            q4_verify_gate_up_gelu_26b(d_wg.p, d_wu.p, d_x.p, d_y.p, M, K, B, vo);
            CHECK_HIP(hipDeviceSynchronize());
            check_rel_l2("26B dual_f32 verify_gu", d_y.download(rgu.size()), rgu);
        }
        std::cout << "  PASS AUDIT-4: 26B Dual-FP32 B=3..8 verify_gemm/qkv/gu strict rel_l2 <= 5e-7\n";
    }
}

// ============================================================================
// Cold-VRAM 5-Trial Microbenchmarks (--bench)
// ============================================================================

// Read-only 256 MiB cache-eviction sweep: evicts L2 (6 MiB) and MALL (96 MiB) cleanly
// without leaving dirty writebacks that pollute subsequent HBM read measurements.
__global__ void flush_cache_ro_kernel(const uint4* __restrict__ buf, size_t n, uint32_t* __restrict__ sink) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) *sink = acc;
}

template <typename Fn>
double bench_cold_median_ms(DevBuf<uint4>& flush_buf, Fn&& fn, int trials = 5) {
    DevBuf<uint32_t> sink(1);
    sink.zero();
    // 1 warmup
    fn();
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<double> ms_vec;
    ms_vec.reserve(trials);
    hipEvent_t e0{}, e1{};
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));

    for (int t = 0; t < trials; ++t) {
        flush_cache_ro_kernel<<<2048, 256>>>(flush_buf.p, flush_buf.n, sink.p);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(e0));
        fn();
        CHECK_HIP(hipEventRecord(e1));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        ms_vec.push_back(double(ms));
    }
    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    std::sort(ms_vec.begin(), ms_vec.end());
    return ms_vec[ms_vec.size() / 2];
}

// Sample realistic top-8 routing for B tokens using calibrated kGemma4ExpertPrior[layer] + 15% temporal locality.
std::vector<int32_t> sample_empirical_routes(int layer, int B, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> weights(128);
    for (int e = 0; e < 128; ++e) weights[e] = std::max(1.0, double(g4::kGemma4ExpertPrior[layer % 30][e]));
    std::vector<int32_t> ids(size_t(B) * 8u);
    for (int t = 0; t < B; ++t) {
        bool picked[128]{};
        int cnt = 0;
        if (t > 0) {
            // 15% temporal locality: carry ~1-2 experts from previous token.
            for (int k = 0; k < 8 && cnt < 8; ++k) {
                const int prev = ids[size_t(t - 1) * 8u + k];
                if (!picked[prev] && u01(rng) < 0.15) {
                    picked[prev] = true;
                    ids[size_t(t) * 8u + cnt++] = prev;
                }
            }
        }
        while (cnt < 8) {
            double total = 0.0;
            for (int e = 0; e < 128; ++e) if (!picked[e]) total += weights[e];
            double r = u01(rng) * total;
            int chosen = 0;
            for (int e = 0; e < 128; ++e) {
                if (picked[e]) continue;
                r -= weights[e];
                if (r <= 0.0) { chosen = e; break; }
                chosen = e;
            }
            picked[chosen] = true;
            ids[size_t(t) * 8u + cnt++] = chosen;
        }
    }
    return ids;
}

void run_benchmarks() {
    const auto arch = g4::gpu::query_gpu_arch(-1);
    std::cout << "\n=== Gemma 4 26B-A4B Verify Linear & MoE Cold-VRAM 5-Trial Benchmarks ("
              << arch.gcn_arch_name << ") ===\n";

    // 256 MiB cache-flush buffer (> 96 MiB Infinity Cache).
    DevBuf<uint4> flush_buf((256ull * 1024 * 1024) / sizeof(uint4));

    // 1. Grouped Unique-Expert MoE (128 experts, hidden=704, hidden_dim=2816 -> 428.2 MiB/layer).
    {
        std::cout << "\n[Bench 1] Grouped Unique-Expert FP32-Exact MoE (128 exp, 704x2816, empirical routing)\n";
        const int E = 128, top_k = 8, H = 2816, M_exp = 704;
        const size_t gu_bytes = size_t(E) * size_t(2 * M_exp) * size_t(H / 32) * 18u;
        const size_t dn_bytes = size_t(E) * size_t(H) * size_t(M_exp / 32) * 18u;
        DevBuf<uint8_t> d_gu(gu_bytes), d_dn(dn_bytes);
        d_gu.zero(); d_dn.zero();
        // Initialize non-zero Q4 scales/nibbles directly on device via host pattern.
        {
            auto one_gu = make_random_q4(size_t(2 * M_exp), H, 8001u, 0.04f);
            auto one_dn = make_random_q4(size_t(H), M_exp, 8002u, 0.04f);
            for (int e = 0; e < E; ++e) {
                CHECK_HIP(hipMemcpy(d_gu.p + size_t(e) * one_gu.size(), one_gu.data(), one_gu.size(), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_dn.p + size_t(e) * one_dn.size(), one_dn.data(), one_dn.size(), hipMemcpyHostToDevice));
            }
        }
        DevBuf<float> d_x(8 * H), d_scales(E), d_exact(8 * top_k * M_exp), d_exdown(8 * top_k * H);
        d_x.upload(make_random_f32(8 * H, 8003u, 0.5f));
        d_scales.upload(make_random_f32(E, 8004u, 1.0f));
        DevBuf<int32_t> d_ids(8 * top_k);
        const size_t ws_bytes = moe_verify_route_ws_bytes_26b(8);
        DevBuf<uint8_t> d_ws(ws_bytes);

        const double bytes_per_expert = double(size_t(2 * M_exp) * (H / 32) * 18u + size_t(H) * (M_exp / 32) * 18u);
        for (int B : {1, 4, 5, 6, 8}) {
            auto h_ids = sample_empirical_routes(0, B, 9000u + uint32_t(B));
            d_ids.upload(h_ids);
            moe_compact_routes_26b(d_ids.p, d_ws.p, ws_bytes, B, E, top_k, nullptr);
            CHECK_HIP(hipDeviceSynchronize());
            MoeVerifyRoute26B pub{};
            CHECK_HIP(hipMemcpy(&pub, d_ws.p, sizeof(pub), hipMemcpyDeviceToHost));
            uint32_t U = 0;
            CHECK_HIP(hipMemcpy(&U, pub.unique_count, sizeof(uint32_t), hipMemcpyDeviceToHost));

            hipStream_t st{};
            CHECK_HIP(hipStreamCreate(&st));
            hipGraph_t g{};
            hipGraphExec_t ge{};
            CHECK_HIP(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
            moe_compact_routes_26b(d_ids.p, d_ws.p, ws_bytes, B, E, top_k, nullptr, st);
            verify_moe_gate_up_gelu_26b(d_gu.p, nullptr, d_x.p, d_ws.p, d_exact.p, B, E, top_k, M_exp, H, st);
            verify_moe_down_26b(d_dn.p, nullptr, d_exact.p, d_scales.p, d_ws.p, d_exdown.p, B, E, top_k, H, M_exp, st);
            CHECK_HIP(hipStreamEndCapture(st, &g));
            CHECK_HIP(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));

            const double ms = bench_cold_median_ms(flush_buf, [&]() {
                CHECK_HIP(hipGraphLaunch(ge, nullptr));
            });
            const double ms_gu = bench_cold_median_ms(flush_buf, [&]() {
                verify_moe_gate_up_gelu_26b(d_gu.p, nullptr, d_x.p, d_ws.p, d_exact.p, B, E, top_k, M_exp, H);
            });
            const double ms_dn = bench_cold_median_ms(flush_buf, [&]() {
                verify_moe_down_26b(d_dn.p, nullptr, d_exact.p, d_scales.p, d_ws.p, d_exdown.p, B, E, top_k, H, M_exp);
            });
            CHECK_HIP(hipGraphExecDestroy(ge));
            CHECK_HIP(hipGraphDestroy(g));
            CHECK_HIP(hipStreamDestroy(st));

            const double uniq_gb = (double(U) * bytes_per_expert) / 1e9;
            const double gbps = uniq_gb / (ms * 1e-3);
            const double gu_gbps = (double(U) * double(size_t(2 * M_exp) * (H / 32) * 18u) / 1e9) / (ms_gu * 1e-3);
            const double dn_gbps = (double(U) * double(size_t(H) * (M_exp / 32) * 18u) / 1e9) / (ms_dn * 1e-3);
            std::cout << "  B=" << B << " U=" << std::setw(2) << U
                      << " | 1L_graph=" << std::fixed << std::setprecision(4) << ms << " ms"
                      << " | 30L_est=" << std::setprecision(2) << (ms * 30.0) << " ms"
                      << " | eff_BW=" << std::setprecision(1) << gbps << " GB/s"
                      << " (gu=" << gu_gbps << ", dn=" << dn_gbps << " GB/s)\n";
        }
    }

    // 2. Shared 30L 26B Verify Linear (Local QKV + Local O + Global QK + Global O + Dense GateUp + Dense Down).
    {
        std::cout << "\n[Bench 2] 26B Shared 30L Verify Linear (two_pass vs fast_fp16)\n";
        const int H = 2816, F = 2112;
        auto alloc_q4 = [](int M, int K, uint32_t seed) {
            auto h = make_random_q4(M, K, seed, 0.05f);
            auto buf = std::make_unique<DevBuf<uint8_t>>(h.size());
            buf->upload(h);
            return buf;
        };
        auto w_lq = alloc_q4(4096, H, 8101u), w_lk = alloc_q4(2048, H, 8102u), w_lv = alloc_q4(2048, H, 8103u);
        auto w_lo = alloc_q4(H, 4096, 8104u);
        auto w_gq = alloc_q4(8192, H, 8105u), w_gk = alloc_q4(1024, H, 8106u);
        auto w_go = alloc_q4(H, 8192, 8107u);
        auto w_dg = alloc_q4(F, H, 8108u), w_du = alloc_q4(F, H, 8109u), w_dd = alloc_q4(H, F, 8110u);

        DevBuf<float> d_x(8 * 8192), d_q(8 * 8192), d_k(8 * 2048), d_v(8 * 2048), d_o(8 * H), d_g(8 * F);
        DevBuf<_Float16> d_xh(8 * 8192), d_gh(8 * F);
        d_x.upload(make_random_f32(8 * 8192, 8111u, 0.5f));
        d_xh.zero(); d_gh.zero();

        for (int mode = 0; mode < 2; ++mode) {
            const char* mname = (mode == 0) ? "two_pass" : "fast_fp16";
            Verify26BOptions opts{};
            opts.precision = (mode == 0) ? WmmaPrecision26B::two_pass : WmmaPrecision26B::fast_fp16;
            for (int B : {1, 4, 5, 6, 8}) {
                const double ms_lqkv = bench_cold_median_ms(flush_buf, [&]() {
                    q4_verify_qkv_26b(w_lq->p, w_lk->p, w_lv->p, d_x.p, d_q.p, d_k.p, d_v.p, 4096, 2048, H, B, opts);
                });
                const double ms_lo = bench_cold_median_ms(flush_buf, [&]() {
                    q4_verify_gemm_26b(w_lo->p, d_x.p, d_o.p, H, 4096, B, opts);
                });
                const double ms_gqk = bench_cold_median_ms(flush_buf, [&]() {
                    q4_verify_qkv_26b(w_gq->p, w_gk->p, nullptr, d_x.p, d_q.p, d_k.p, nullptr, 8192, 1024, H, B, opts);
                });
                const double ms_go = bench_cold_median_ms(flush_buf, [&]() {
                    q4_verify_gemm_26b(w_go->p, d_x.p, d_o.p, H, 8192, B, opts);
                });
                Verify26BOptions gu_opts = opts;
                Verify26BOptions dn_opts = opts;
                if (mode == 1) { gu_opts.out_fp16 = d_gh.p; dn_opts.x_fp16 = d_gh.p; }
                const double ms_ffn = bench_cold_median_ms(flush_buf, [&]() {
                    q4_verify_gate_up_gelu_26b(w_dg->p, w_du->p, d_x.p, (mode == 1) ? nullptr : d_g.p, F, H, B, gu_opts);
                    q4_verify_gemm_26b(w_dd->p, (mode == 1) ? nullptr : d_g.p, d_o.p, H, F, B, dn_opts);
                });
                const double total_30l = 25.0 * (ms_lqkv + ms_lo) + 5.0 * (ms_gqk + ms_go) + 30.0 * ms_ffn;
                const double bw = 925.56 / total_30l; // 925.56 MB shared Q4 weights (excl router/norms)
                std::cout << "  [" << mname << "] B=" << B
                          << " | 30L_shared=" << std::fixed << std::setprecision(3) << total_30l << " ms"
                          << " (" << std::setprecision(1) << bw << " GB/s)"
                          << " [lQKV=" << std::setprecision(4) << ms_lqkv
                          << " lO=" << ms_lo << " gQK=" << ms_gqk << " gO=" << ms_go << " FFN=" << ms_ffn << "]\n";
            }
        }
    }

    // 3. 26B MTP Linear Body (B = 1, 2).
    {
        std::cout << "\n[Bench 3] 26B MTP 4-Layer Linear Body (B=1, 2)\n";
        auto alloc_q4 = [](int M, int K, uint32_t seed) {
            auto h = make_random_q4(M, K, seed, 0.05f);
            auto buf = std::make_unique<DevBuf<uint8_t>>(h.size());
            buf->upload(h);
            return buf;
        };
        auto w_pre = alloc_q4(1024, 5632, 8201u), w_post = alloc_q4(2816, 1024, 8202u);
        auto w_lq = alloc_q4(4096, 1024, 8203u), w_lo = alloc_q4(1024, 4096, 8204u);
        auto w_gq = alloc_q4(8192, 1024, 8205u), w_go = alloc_q4(1024, 8192, 8206u);
        auto w_mg = alloc_q4(8192, 1024, 8207u), w_mu = alloc_q4(8192, 1024, 8208u), w_md = alloc_q4(1024, 8192, 8209u);

        DevBuf<float> d_x(2 * 8192), d_y(2 * 8192);
        d_x.upload(make_random_f32(2 * 8192, 8210u, 0.5f));
        for (int B : {1, 2}) {
            const double ms_pre = bench_cold_median_ms(flush_buf, [&]() { q4_gemv_bn_26b(w_pre->p, d_x.p, d_y.p, 1024, 5632, B); });
            const double ms_post = bench_cold_median_ms(flush_buf, [&]() { q4_gemv_bn_26b(w_post->p, d_x.p, d_y.p, 2816, 1024, B); });
            const double ms_lq = bench_cold_median_ms(flush_buf, [&]() { q4_gemv_bn_26b(w_lq->p, d_x.p, d_y.p, 4096, 1024, B); });
            const double ms_lo = bench_cold_median_ms(flush_buf, [&]() { q4_gemv_bn_26b(w_lo->p, d_x.p, d_y.p, 1024, 4096, B); });
            const double ms_gq = bench_cold_median_ms(flush_buf, [&]() { q4_gemv_bn_26b(w_gq->p, d_x.p, d_y.p, 8192, 1024, B); });
            const double ms_go = bench_cold_median_ms(flush_buf, [&]() { q4_gemv_bn_26b(w_go->p, d_x.p, d_y.p, 1024, 8192, B); });
            const double ms_gu = bench_cold_median_ms(flush_buf, [&]() {
                q4_verify_gate_up_gelu_26b(w_mg->p, w_mu->p, d_x.p, d_y.p, 8192, 1024, B, Verify26BOptions{});
            });
            const double ms_md = bench_cold_median_ms(flush_buf, [&]() { q4_gemv_bn_26b(w_md->p, d_x.p, d_y.p, 1024, 8192, B); });
            const double total_body = ms_pre + ms_post + 3.0 * (ms_lq + ms_lo) + (ms_gq + ms_go) + 4.0 * (ms_gu + ms_md);
            std::cout << "  MTP B=" << B << " | 4L_body_cold=" << std::fixed << std::setprecision(4)
                      << total_body << " ms (85.08 MB -> " << std::setprecision(1) << (85.08 / total_body) << " GB/s)\n";
        }
    }

    // 4. Fused Non-Temporal LM Heads (Target 262144x2816 = 415.24 MB, MTP 262144x1024 = 151.00 MB).
    {
        std::cout << "\n[Bench 4] Fused Non-Temporal LM Heads (vocab=262144)\n";
        const int V = kVocab26B;
        {
            const int K = 2816;
            const size_t bytes = size_t(V) * size_t(K / 32) * 18u;
            DevBuf<uint8_t> d_w(bytes);
            d_w.zero();
            // Fill with realistic non-zero bytes (zero scale would skip arithmetic? No, Q4 still loads 100% bytes).
            auto chunk = make_random_q4(1024, K, 8301u, 0.05f);
            for (int r = 0; r < V; r += 1024) {
                CHECK_HIP(hipMemcpy(d_w.p + size_t(r) * (K / 32) * 18u, chunk.data(), chunk.size(), hipMemcpyHostToDevice));
            }
            DevBuf<float> d_x(8 * K);
            d_x.upload(make_random_f32(8 * K, 8302u, 0.5f));
            DevBuf<int32_t> d_ids(8);
            const size_t ws_bytes = q4_verify_lm_head_ws_bytes_26b(V, 8);
            DevBuf<uint8_t> d_ws(ws_bytes);

            for (int B : {1, 4, 5, 6, 8}) {
                const double ms = bench_cold_median_ms(flush_buf, [&]() {
                    q4_verify_lm_head_argmax_26b(d_w.p, d_x.p, V, K, B, d_ids.p, nullptr, nullptr,
                                                 d_ws.p, ws_bytes, 30.0f, true, nullptr);
                });
                const double bw = (double(bytes) / 1e9) / (ms * 1e-3);
                std::cout << "  Target NT argmax (262144x2816, 415.2 MB) B=" << B
                          << " | " << std::fixed << std::setprecision(4) << ms << " ms"
                          << " (" << std::setprecision(1) << bw << " GB/s)\n";
            }
        }
        {
            const int K = 1024;
            const size_t bytes = size_t(V) * size_t(K / 32) * 18u;
            DevBuf<uint8_t> d_w(bytes);
            auto chunk = make_random_q4(1024, K, 8303u, 0.05f);
            for (int r = 0; r < V; r += 1024) {
                CHECK_HIP(hipMemcpy(d_w.p + size_t(r) * (K / 32) * 18u, chunk.data(), chunk.size(), hipMemcpyHostToDevice));
            }
            DevBuf<float> d_x(2 * K);
            d_x.upload(make_random_f32(2 * K, 8304u, 0.5f));
            DevBuf<Top2Prob26B> d_top2(2);
            const size_t ws_bytes = q4_lm_head_top2_batch_ws_bytes_26b(V, 2);
            DevBuf<uint8_t> d_ws(ws_bytes);

            for (int B : {1, 2}) {
                const double ms = bench_cold_median_ms(flush_buf, [&]() {
                    q4_lm_head_top2_batch_26b(d_w.p, d_x.p, V, K, B, d_top2.p, d_ws.p, ws_bytes, true);
                });
                const double bw = (double(bytes) / 1e9) / (ms * 1e-3);
                std::cout << "  MTP NT top2_batch (262144x1024, 151.0 MB) B=" << B
                          << " | " << std::fixed << std::setprecision(4) << ms << " ms"
                          << " (" << std::setprecision(1) << bw << " GB/s)\n";
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--bench-only") == 0) { do_bench = true; bench_only = true; }
    }

    const auto arch = g4::gpu::query_gpu_arch(-1);
    std::cout << "gemma4_26b_verify_linear_test on " << arch.gcn_arch_name
              << " (warpSize=" << arch.warp_size << ", supports_wmma=" << arch.supports_wmma << ")\n";

    if (!bench_only) {
        test_grouped_moe();
        test_verify_linear();
        test_lm_heads();
        test_audit_regressions();
        std::cout << "\nALL GEMMA4 26B VERIFY LINEAR & MOE TESTS PASSED!\n";
    }
    if (do_bench) {
        run_benchmarks();
    }
    return 0;
}
