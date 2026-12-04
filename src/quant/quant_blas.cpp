// Tier 1 reusable K/M-tiled hipBLASLt FP16->FP32 GEMM across all 21 GGML types.
// Modeled directly on src/models/gemma4_31b/gemma4_31b_blas.cpp (64 MiB arena).

#include "g4/quant/quant_blas.hpp"
#include "g4/quant/dequant_fp16.hpp"

#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace g4::quant {
namespace {

constexpr size_t align256(size_t n) {
    return (n + 255ull) & ~255ull;
}

void hip_check(hipError_t s, const char* ctx) {
    if (s != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + " HIP: " + hipGetErrorString(s));
    }
}

void lt_check(hipblasStatus_t s, const char* ctx) {
    if (s != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(ctx) + " hipBLASLt status=" + std::to_string(int(s)));
    }
}

void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}

struct PrefGuard {
    hipblasLtMatmulPreference_t p = nullptr;
    ~PrefGuard() noexcept { if (p) (void)hipblasLtMatmulPreferenceDestroy(p); }
    PrefGuard() = default;
    PrefGuard(const PrefGuard&) = delete;
    PrefGuard& operator=(const PrefGuard&) = delete;
};

struct EventGuard {
    hipEvent_t e = nullptr;
    ~EventGuard() noexcept { if (e) (void)hipEventDestroy(e); }
    EventGuard() = default;
    EventGuard(const EventGuard&) = delete;
    EventGuard& operator=(const EventGuard&) = delete;
};

struct LtPlan {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace = 0;

    LtPlan() = default;
    ~LtPlan() noexcept {
        if (op) (void)hipblasLtMatmulDescDestroy(op);
        if (a)  (void)hipblasLtMatrixLayoutDestroy(a);
        if (b)  (void)hipblasLtMatrixLayoutDestroy(b);
        if (c)  (void)hipblasLtMatrixLayoutDestroy(c);
    }
    LtPlan(const LtPlan&) = delete;
    LtPlan& operator=(const LtPlan&) = delete;
};

bool algo_supports_scalars(hipblasLtHandle_t handle, const LtPlan& plan,
                           const hipblasLtMatmulAlgo_t& candidate,
                           size_t max_ws_bytes, bool need_corr,
                           size_t& req_out) {
    const float one = 1.0f, zero = 0.0f, corr = 1.0f / 256.0f;
    const std::array<std::pair<float, float>, 3> modes{{{one, zero}, {one, one}, {corr, one}}};
    const int n_modes = need_corr ? 3 : 2;
    size_t max_req = 0;
    for (int i = 0; i < n_modes; ++i) {
        auto probe = candidate;
        size_t req = 0;
        const float alpha = modes[i].first;
        const float beta = modes[i].second;
        if (hipblaslt_ext::matmulIsAlgoSupported(handle, plan.op, &alpha, plan.a, plan.b,
                                                 &beta, plan.c, plan.c, probe, req) != HIPBLAS_STATUS_SUCCESS ||
            req > max_ws_bytes) {
            return false;
        }
        max_req = std::max(max_req, req);
    }
    req_out = max_req;
    return true;
}

std::unique_ptr<LtPlan> build_gemm_plan(hipblasLtHandle_t handle,
                                        int m, int n, int k,
                                        int lda, int ldb, int ldc,
                                        size_t max_ws_bytes, bool need_corr,
                                        const char* ctx,
                                        const hipblasLtMatmulAlgo_t* preferred_algo = nullptr,
                                        const void* bench_a = nullptr,
                                        const void* bench_b = nullptr,
                                        void* bench_c = nullptr,
                                        void* bench_ws = nullptr,
                                        hipStream_t bench_stream = nullptr) {
    auto plan = std::make_unique<LtPlan>();
    const hipblasOperation_t trans_a = HIPBLAS_OP_T;
    const hipblasOperation_t trans_b = HIPBLAS_OP_N;
    lt_check(hipblasLtMatmulDescCreate(&plan->op, HIPBLAS_COMPUTE_32F, HIP_R_32F), ctx);
    lt_check(hipblasLtMatmulDescSetAttribute(plan->op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), ctx);
    lt_check(hipblasLtMatmulDescSetAttribute(plan->op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), ctx);

    // Col-major: A = W_tile(k, m)^T -> (m, k); B = X_tile(k, n) -> (k, n); C = Y(m, n), ldc = M.
    lt_check(hipblasLtMatrixLayoutCreate(&plan->a, HIP_R_16F, uint64_t(k), uint64_t(m), lda), ctx);
    lt_check(hipblasLtMatrixLayoutCreate(&plan->b, HIP_R_16F, uint64_t(k), uint64_t(n), ldb), ctx);
    lt_check(hipblasLtMatrixLayoutCreate(&plan->c, HIP_R_32F, uint64_t(m), uint64_t(n), ldc), ctx);

    if (preferred_algo) {
        size_t req = 0;
        if (algo_supports_scalars(handle, *plan, *preferred_algo, max_ws_bytes, need_corr, req)) {
            plan->algo = *preferred_algo;
            plan->workspace = req;
            return plan;
        }
    }

    PrefGuard pref;
    lt_check(hipblasLtMatmulPreferenceCreate(&pref.p), ctx);
    lt_check(hipblasLtMatmulPreferenceSetAttribute(
        pref.p, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws_bytes, sizeof(max_ws_bytes)), ctx);

    constexpr int kMaxCand = 16;
    hipblasLtMatmulHeuristicResult_t cands[kMaxCand]{};
    int count = 0;
    lt_check(hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->op, plan->a, plan->b, plan->c, plan->c,
        pref.p, kMaxCand, cands, &count), ctx);

    bool found = false;
    if (bench_a && bench_b && bench_c && count > 1) {
        EventGuard ev0, ev1;
        hip_check(hipEventCreate(&ev0.e), ctx);
        hip_check(hipEventCreate(&ev1.e), ctx);
        const float one = 1.0f, zero = 0.0f;
        float best_ms = std::numeric_limits<float>::infinity();
        for (int i = 0; i < count; ++i) {
            if (cands[i].state != HIPBLAS_STATUS_SUCCESS) continue;
            size_t req = 0;
            if (!algo_supports_scalars(handle, *plan, cands[i].algo, max_ws_bytes, need_corr, req)) continue;
            auto run_one = [&]() {
                return hipblasLtMatmul(handle, plan->op, &one,
                                       bench_a, plan->a, bench_b, plan->b,
                                       &zero, bench_c, plan->c, bench_c, plan->c,
                                       &cands[i].algo, bench_ws, req, bench_stream);
            };
            if (run_one() != HIPBLAS_STATUS_SUCCESS) continue;
            hip_check(hipEventRecord(ev0.e, bench_stream), ctx);
            bool ok = true;
            for (int t = 0; t < 2; ++t) {
                if (run_one() != HIPBLAS_STATUS_SUCCESS) { ok = false; break; }
            }
            if (!ok) {
                (void)hipStreamSynchronize(bench_stream);
                continue;
            }
            hip_check(hipEventRecord(ev1.e, bench_stream), ctx);
            hip_check(hipEventSynchronize(ev1.e), ctx);
            float ms = 0.0f;
            hip_check(hipEventElapsedTime(&ms, ev0.e, ev1.e), ctx);
            if (ms < best_ms) {
                best_ms = ms;
                plan->algo = cands[i].algo;
                plan->workspace = req;
                found = true;
            }
        }
    }
    if (!found) {
        for (int i = 0; i < count; ++i) {
            if (cands[i].state != HIPBLAS_STATUS_SUCCESS) continue;
            size_t req = 0;
            if (algo_supports_scalars(handle, *plan, cands[i].algo, max_ws_bytes, need_corr, req)) {
                plan->algo = cands[i].algo;
                plan->workspace = req;
                found = true;
                break;
            }
        }
    }
    if (!found) {
        throw std::runtime_error(std::string(ctx) + ": no supported hipBLASLt algorithm for (" +
                                 std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k) + ")");
    }
    return plan;
}

} // namespace

struct QuantBlas::Impl {
    hipblasLtHandle_t handle = nullptr;
    bool owns_handle = false;
    void* scratch = nullptr;
    bool owns_scratch = false;
    bool skip_lo = false;
    bool fast_algo_probed = false;
    bool has_fast_algo = false;
    hipblasLtMatmulAlgo_t fast_algo{};

    using GemmKey = std::tuple<int, int, int, int>; // (m_tile, n_cur, k_tile, ldc)
    std::map<GemmKey, std::unique_ptr<LtPlan>> plans;

    Impl(void* ext_ws, size_t ext_ws_bytes, void* shared_lt_handle) {
        if (shared_lt_handle) {
            handle = static_cast<hipblasLtHandle_t>(shared_lt_handle);
            owns_handle = false;
        } else {
            lt_check(hipblasLtCreate(&handle), "QuantBlas");
            owns_handle = true;
        }
        if (ext_ws) {
            if (ext_ws_bytes < QuantBlas::workspace_bytes) {
                if (owns_handle) (void)hipblasLtDestroy(handle);
                throw std::invalid_argument("QuantBlas: external workspace must be >= 64 MiB");
            }
            scratch = ext_ws;
            owns_scratch = false;
        } else {
            hipError_t e = hipMalloc(&scratch, QuantBlas::workspace_bytes);
            if (e != hipSuccess) {
                if (owns_handle) (void)hipblasLtDestroy(handle);
                hip_check(e, "QuantBlas");
            }
            owns_scratch = true;
        }
    }

    ~Impl() noexcept {
        plans.clear();
        if (owns_scratch && scratch) (void)hipFree(scratch);
        if (owns_handle && handle) (void)hipblasLtDestroy(handle);
    }

    void discover_fast_algo(hipStream_t stream) {
        if (fast_algo_probed) return;
        fast_algo_probed = true;
        // One-shot candidate timing on a representative Qwen4 TN FP16->FP32 shape inside the 64 MiB arena.
        constexpr int probe_m = 4096;
        constexpr int probe_n = 512;
        constexpr int probe_k = 2048;
        constexpr size_t a_off = 0;               // 16.0 MiB
        constexpr size_t b_off = 18ull << 20;     //  2.0 MiB
        constexpr size_t c_off = 22ull << 20;     //  8.0 MiB
        constexpr size_t clear_bytes = 32ull << 20;
        static_assert(clear_bytes <= QuantBlas::tile_bytes);
        auto* base = static_cast<unsigned char*>(scratch);
        hip_check(hipMemsetAsync(base, 0, clear_bytes, stream), "QuantBlas probe clear");
        try {
            auto probe = build_gemm_plan(handle, probe_m, probe_n, probe_k,
                                         probe_k, probe_k, probe_m,
                                         QuantBlas::blas_bytes, true, "QuantBlas probe",
                                         nullptr,
                                         base + a_off, base + b_off, base + c_off,
                                         base + QuantBlas::tile_bytes, stream);
            fast_algo = probe->algo;
            has_fast_algo = true;
        } catch (...) {
            has_fast_algo = false;
        }
    }

    LtPlan& get_plan(int m, int n, int k, int ldc) {
        const GemmKey key{m, n, k, ldc};
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;
        auto plan = build_gemm_plan(handle, m, n, k, k, k, ldc,
                                    QuantBlas::blas_bytes, true, "QuantBlas",
                                    has_fast_algo ? &fast_algo : nullptr);
        auto* raw = plan.get();
        plans.emplace(key, std::move(plan));
        return *raw;
    }

    size_t choose_k_tile(size_t K, size_t block_elems) const noexcept {
        const size_t align = std::max<size_t>(block_elems, 256u);
        const size_t target = skip_lo ? 4096u : 2048u;
        if (K <= target) return K;
        size_t step = (target / align) * align;
        if (step == 0) step = block_elems;
        return step;
    }
};

QuantBlas::QuantBlas(void* external_workspace, size_t external_workspace_bytes,
                     void* shared_lt_handle)
    : impl_(std::make_unique<Impl>(external_workspace, external_workspace_bytes, shared_lt_handle)) {}

QuantBlas::~QuantBlas() noexcept = default;

void* QuantBlas::lt_handle() const noexcept {
    return impl_->handle;
}

void QuantBlas::set_fast_mode(bool skip_lo) noexcept {
    impl_->skip_lo = skip_lo;
}

bool QuantBlas::skip_lo() const noexcept {
    return impl_->skip_lo;
}

void QuantBlas::enqueue(const TensorRef& w,
                        const float* x,
                        float* y,
                        int batch_tokens,
                        hipStream_t stream,
                        int expert_idx,
                        float beta) {
    validate_tensor_ref(w, "QuantBlas::enqueue");
    require(x && y, "QuantBlas::enqueue: null x or y pointer");
    require(batch_tokens > 0, "QuantBlas::enqueue: batch_tokens must be > 0");
    require(expert_idx >= 0 && expert_idx < w.experts, "QuantBlas::enqueue: expert_idx out of range");

    const size_t N = static_cast<size_t>(batch_tokens);
    const size_t M = static_cast<size_t>(w.rows);
    const size_t K = static_cast<size_t>(w.cols);
    const size_t blk = static_cast<size_t>(ggml_block_elements(w.dtype));

    auto* base = static_cast<unsigned char*>(impl_->scratch);
    void* blas_ws = base + tile_bytes;

    constexpr size_t kMaxN = 512;
    const size_t k_step = impl_->choose_k_tile(K, blk);
    const bool fast_1pass = impl_->skip_lo;

    if (!impl_->fast_algo_probed && N >= 64) {
        impl_->discover_fast_algo(stream);
    }

    for (size_t n0 = 0; n0 < N; n0 += kMaxN) {
        const size_t n_cur = std::min(kMaxN, N - n0);
        const float* x_chunk = x + n0 * K;
        float* y_chunk = y + n0 * M;

        for (size_t k0 = 0; k0 < K; k0 += k_step) {
            const size_t k_cur = std::min(k_step, K - k0);
            const size_t x_slice_bytes = align256(n_cur * k_cur * sizeof(__half));
            __half* x_hi = reinterpret_cast<__half*>(base);
            __half* x_lo = fast_1pass ? nullptr : reinterpret_cast<__half*>(base + x_slice_bytes);
            const size_t x_total_bytes = fast_1pass ? x_slice_bytes : (2 * x_slice_bytes);
            require(x_total_bytes < tile_bytes, "QuantBlas::enqueue: X slice exceeds tile arena");

            __half* w_tile = reinterpret_cast<__half*>(base + x_total_bytes);
            const size_t rem_bytes = tile_bytes - x_total_bytes;
            size_t max_m = rem_bytes / (k_cur * sizeof(__half));
            if (max_m > 64) max_m &= ~size_t(63);
            require(max_m >= 1, "QuantBlas::enqueue: insufficient tile arena for M tile");

            size_t m_step = M;
            if (M > max_m) {
                const size_t n_tiles = (M + max_m - 1) / max_m;
                m_step = (M + n_tiles - 1) / n_tiles;
                if (m_step > 64) {
                    const size_t aligned = (m_step + 63) & ~size_t(63);
                    m_step = (aligned <= max_m) ? aligned : max_m;
                }
            }

            if (fast_1pass) {
                cast_fp32_to_fp16_strided(
                    x_chunk, x_hi, int(n_cur), int(k_cur), int(K), int(k0), stream);
            } else {
                split_fp32_to_fp16_strided(
                    x_chunk, x_hi, x_lo, int(n_cur), int(k_cur), int(K), int(k0), stream);
            }

            const float alpha_hi = 1.0f;
            const float beta_hi = (k0 == 0) ? beta : 1.0f;
            const float alpha_lo = 1.0f / 256.0f;
            const float beta_lo = 1.0f;

            // Zero-copy shortcut when weights are already contiguous FP16 and full K fits.
            if (w.dtype == GgmlType::F16 && k0 == 0 && k_cur == K) {
                const auto* w_f16 = reinterpret_cast<const __half*>(w.expert_ptr(expert_idx));
                LtPlan& plan = impl_->get_plan(int(M), int(n_cur), int(K), int(M));
                lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha_hi,
                                         w_f16, plan.a, x_hi, plan.b,
                                         &beta_hi, y_chunk, plan.c, y_chunk, plan.c,
                                         &plan.algo, blas_ws, plan.workspace, stream),
                         "QuantBlas F16 direct hi");
                if (!fast_1pass) {
                    lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha_lo,
                                             w_f16, plan.a, x_lo, plan.b,
                                             &beta_lo, y_chunk, plan.c, y_chunk, plan.c,
                                             &plan.algo, blas_ws, plan.workspace, stream),
                             "QuantBlas F16 direct lo");
                }
                continue;
            }

            for (size_t m0 = 0; m0 < M; m0 += m_step) {
                const size_t m_cur = std::min(m_step, M - m0);
                dequant_tile_to_fp16(w, w_tile,
                                     int(m0), int(m_cur), int(k0), int(k_cur),
                                     stream, expert_idx);

                LtPlan& plan = impl_->get_plan(int(m_cur), int(n_cur), int(k_cur), int(M));
                float* y_tile = y_chunk + m0;

                lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha_hi,
                                         w_tile, plan.a, x_hi, plan.b,
                                         &beta_hi, y_tile, plan.c, y_tile, plan.c,
                                         &plan.algo, blas_ws, plan.workspace, stream),
                         "QuantBlas hi");

                if (!fast_1pass) {
                    lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha_lo,
                                             w_tile, plan.a, x_lo, plan.b,
                                             &beta_lo, y_tile, plan.c, y_tile, plan.c,
                                             &plan.algo, blas_ws, plan.workspace, stream),
                             "QuantBlas lo");
                }
            }
        }
    }
}

} // namespace g4::quant
