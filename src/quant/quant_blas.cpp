// Tier 1 reusable K/M-tiled hipBLASLt FP16->FP32 GEMM across all 21 GGML types.
// Modeled directly on src/models/gemma4_31b/gemma4_31b_blas.cpp (64 MiB arena).
// Phase 4A: dynamic large-N (up to 2048) & full-K tiling to eliminate redundant
// weight dequantization during prefill, plus per-shape O(1) plan cache with
// capture-safe one-shot algorithm timing and zero per-call descriptor churn.

#include "g4/quant/quant_blas.hpp"
#include "g4/quant/dequant_fp16.hpp"

#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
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

bool env_flag_blas(const char* name, bool def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
             std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
             std::strcmp(v, "OFF") == 0);
}

bool stream_is_capturing(hipStream_t stream) noexcept {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess) {
        return false;
    }
    return status != hipStreamCaptureStatusNone;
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

struct GemmKey {
    int m = 0;
    int n = 0;
    int k = 0;
    int ldb = 0;
    int ldc = 0;
    bool fast_1pass = false;
    bool out_f16 = false;

    bool operator==(const GemmKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k &&
               ldb == o.ldb && ldc == o.ldc &&
               fast_1pass == o.fast_1pass && out_f16 == o.out_f16;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& key) const noexcept {
        size_t h = static_cast<size_t>(key.m) * 2654435761ull;
        h ^= static_cast<size_t>(key.n) * 2246822519ull + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.k) * 3266489917ull + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.ldb) * 374761393ull + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.ldc) * 668265263ull + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>((key.fast_1pass ? 1u : 0u) | (key.out_f16 ? 2u : 0u));
        return h;
    }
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
                                        bool out_f16,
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
    const hipDataType c_type = out_f16 ? HIP_R_16F : HIP_R_32F;
    lt_check(hipblasLtMatrixLayoutCreate(&plan->a, HIP_R_16F, uint64_t(k), uint64_t(m), lda), ctx);
    lt_check(hipblasLtMatrixLayoutCreate(&plan->b, HIP_R_16F, uint64_t(k), uint64_t(n), ldb), ctx);
    lt_check(hipblasLtMatrixLayoutCreate(&plan->c, c_type,    uint64_t(m), uint64_t(n), ldc), ctx);

    const bool do_bench = (bench_a != nullptr && bench_b != nullptr && bench_c != nullptr);

    if (!do_bench && preferred_algo) {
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
    if (do_bench && count > 1) {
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
            for (int t = 0; t < 3; ++t) {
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
    if (!found && preferred_algo) {
        size_t req = 0;
        if (algo_supports_scalars(handle, *plan, *preferred_algo, max_ws_bytes, need_corr, req)) {
            plan->algo = *preferred_algo;
            plan->workspace = req;
            found = true;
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
    bool deterministic = env_flag_blas("G4_QWEN4_BLAS_DETERMINISTIC", false);
    bool fast_algo_probed[3] = {false, false, false};
    bool has_fast_algo[3] = {false, false, false};
    hipblasLtMatmulAlgo_t fast_algo[3]{};

    std::unordered_map<GemmKey, std::unique_ptr<LtPlan>, GemmKeyHash> plans;

    Impl(void* ext_ws, size_t ext_ws_bytes, void* shared_lt_handle) {
        plans.reserve(64);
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

    void discover_fast_algo(bool fast_1pass, bool out_f16, hipStream_t stream) {
        const int idx = out_f16 ? 2 : (fast_1pass ? 1 : 0);
        if (fast_algo_probed[idx]) return;
        if (stream_is_capturing(stream)) return;
        fast_algo_probed[idx] = true;
        if (deterministic) {
            has_fast_algo[idx] = false;
            return;
        }
        // One-shot fallback candidate timing on a representative TN FP16->FP32/FP16 shape inside the 64 MiB arena.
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
                                         QuantBlas::blas_bytes, !fast_1pass && !out_f16, out_f16,
                                         "QuantBlas probe",
                                         nullptr,
                                         base + a_off, base + b_off, base + c_off,
                                         base + QuantBlas::tile_bytes, stream);
            fast_algo[idx] = probe->algo;
            has_fast_algo[idx] = true;
        } catch (...) {
            has_fast_algo[idx] = false;
        }
    }

    LtPlan& get_plan(int m, int n, int k, int ldb, int ldc, bool fast_1pass, bool out_f16 = false,
                     const void* bench_a = nullptr,
                     const void* bench_b = nullptr,
                     void* bench_c = nullptr,
                     void* bench_ws = nullptr,
                     hipStream_t bench_stream = nullptr) {
        const GemmKey key{m, n, k, ldb, ldc, fast_1pass, out_f16};
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;

        const int idx = out_f16 ? 2 : (fast_1pass ? 1 : 0);
        const bool can_bench = (!deterministic &&
                                bench_a != nullptr && bench_b != nullptr && bench_c != nullptr &&
                                n >= 64 && !stream_is_capturing(bench_stream));
        auto plan = build_gemm_plan(handle, m, n, k, k, ldb, ldc,
                                    QuantBlas::blas_bytes, !fast_1pass && !out_f16, out_f16,
                                    "QuantBlas",
                                    has_fast_algo[idx] ? &fast_algo[idx] : nullptr,
                                    can_bench ? bench_a : nullptr,
                                    can_bench ? bench_b : nullptr,
                                    can_bench ? bench_c : nullptr,
                                    can_bench ? bench_ws : nullptr,
                                    bench_stream);
        auto* raw = plan.get();
        plans.emplace(key, std::move(plan));
        return *raw;
    }

    void choose_nk_tile(size_t N, size_t M, size_t K, size_t block_elems,
                        bool fast_1pass, size_t& n_step_out, size_t& k_step_out) const noexcept {
        const size_t x_passes = fast_1pass ? 1ull : 2ull;
        const size_t k_align = std::max<size_t>(block_elems, 256u);

        // Prefer large N (up to 2048) and full K whenever X + a healthy W tile fit in the 48 MiB arena.
        // This eliminates redundant weight dequantization passes across T=512..2048 prefill chunks.
        size_t n_step = std::min<size_t>(N, 2048u);
        const size_t min_m_tile = std::min<size_t>(M, 512u);
        const size_t x_full_bytes = x_passes * align256(n_step * K * sizeof(__half));
        const size_t w_min_bytes = min_m_tile * K * sizeof(__half);

        if (x_full_bytes + w_min_bytes <= QuantBlas::tile_bytes &&
            x_full_bytes <= (QuantBlas::tile_bytes * 3ull) / 4ull) {
            n_step_out = n_step;
            k_step_out = K;
            return;
        }

        // Otherwise choose a large K tile first, then fit the largest N tile within half the tile arena.
        const size_t k_target = fast_1pass ? 4096u : 2048u;
        size_t k_step = K;
        if (K > k_target) {
            k_step = (k_target / k_align) * k_align;
            if (k_step == 0) k_step = block_elems;
        }
        const size_t max_x_bytes = QuantBlas::tile_bytes / 2ull;
        const size_t max_n_for_k = max_x_bytes / (x_passes * k_step * sizeof(__half));
        if (max_n_for_k >= 64u) {
            const size_t n_cap = (max_n_for_k >= 2048u) ? 2048u : (max_n_for_k & ~size_t(63));
            n_step = std::min<size_t>(N, std::max<size_t>(64u, n_cap));
        } else {
            n_step = std::min<size_t>(N, std::max<size_t>(1u, max_n_for_k));
        }
        n_step_out = n_step;
        k_step_out = k_step;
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

void QuantBlas::set_deterministic(bool deterministic) noexcept {
    if (impl_->deterministic != deterministic) {
        impl_->deterministic = deterministic;
        impl_->plans.clear();
        for (int i = 0; i < 3; ++i) {
            impl_->fast_algo_probed[i] = false;
            impl_->has_fast_algo[i] = false;
        }
    }
}

bool QuantBlas::deterministic() const noexcept {
    return impl_->deterministic;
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

    const bool fast_1pass = impl_->skip_lo;
    size_t n_step = 512;
    size_t k_step = K;
    impl_->choose_nk_tile(N, M, K, blk, fast_1pass, n_step, k_step);

    // Fallback probe only needed when callers arrive with beta != 0 on first call.
    if (beta != 0.0f && N >= 64) {
        impl_->discover_fast_algo(fast_1pass, false, stream);
    }

    for (size_t n0 = 0; n0 < N; n0 += n_step) {
        const size_t n_cur = std::min(n_step, N - n0);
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
            const bool y_write_only = (beta_hi == 0.0f);

            // Zero-copy shortcut when weights are already contiguous FP16 and full K fits.
            if (w.dtype == GgmlType::F16 && k0 == 0 && k_cur == K) {
                const auto* w_f16 = reinterpret_cast<const __half*>(w.expert_ptr(expert_idx));
                LtPlan& plan = impl_->get_plan(
                    int(M), int(n_cur), int(K), int(K), int(M), fast_1pass, false,
                    y_write_only ? static_cast<const void*>(w_f16) : nullptr,
                    y_write_only ? static_cast<const void*>(x_hi) : nullptr,
                    y_write_only ? static_cast<void*>(y_chunk) : nullptr,
                    blas_ws, stream);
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

                float* y_tile = y_chunk + m0;
                LtPlan& plan = impl_->get_plan(
                    int(m_cur), int(n_cur), int(k_cur), int(k_cur), int(M), fast_1pass, false,
                    y_write_only ? static_cast<const void*>(w_tile) : nullptr,
                    y_write_only ? static_cast<const void*>(x_hi) : nullptr,
                    y_write_only ? static_cast<void*>(y_tile) : nullptr,
                    blas_ws, stream);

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

void QuantBlas::gemm_f16_in(const TensorRef& w,
                            const __half* x_f16,
                            float* y_f32,
                            int batch_tokens,
                            hipStream_t stream,
                            int expert_idx,
                            float beta) {
    validate_tensor_ref(w, "QuantBlas::gemm_f16_in");
    require(x_f16 && y_f32, "QuantBlas::gemm_f16_in: null x_f16 or y_f32 pointer");
    require(batch_tokens > 0, "QuantBlas::gemm_f16_in: batch_tokens must be > 0");
    require(expert_idx >= 0 && expert_idx < w.experts, "QuantBlas::gemm_f16_in: expert_idx out of range");

    const size_t N = static_cast<size_t>(batch_tokens);
    const size_t M = static_cast<size_t>(w.rows);
    const size_t K = static_cast<size_t>(w.cols);
    const size_t blk = static_cast<size_t>(ggml_block_elements(w.dtype));

    auto* base = static_cast<unsigned char*>(impl_->scratch);
    __half* w_tile = reinterpret_cast<__half*>(base);
    void* blas_ws = base + tile_bytes;

    if (beta != 0.0f && N >= 64) {
        impl_->discover_fast_algo(true, false, stream);
    }

    // Zero-copy shortcut when weights are already contiguous FP16.
    const float alpha = 1.0f;
    if (w.dtype == GgmlType::F16) {
        const auto* w_f16 = reinterpret_cast<const __half*>(w.expert_ptr(expert_idx));
        const bool y_write_only = (beta == 0.0f);
        LtPlan& plan = impl_->get_plan(
            int(M), int(N), int(K), int(K), int(M), true, false,
            y_write_only ? static_cast<const void*>(w_f16) : nullptr,
            y_write_only ? static_cast<const void*>(x_f16) : nullptr,
            y_write_only ? static_cast<void*>(y_f32) : nullptr,
            blas_ws, stream);
        lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha,
                                 w_f16, plan.a, x_f16, plan.b,
                                 &beta, y_f32, plan.c, y_f32, plan.c,
                                 &plan.algo, blas_ws, plan.workspace, stream),
                 "QuantBlas::gemm_f16_in F16 direct");
        return;
    }

    // Entire 48 MiB tile arena is available for weight dequantization (zero X copy/conversion!).
    size_t k_step = K;
    const size_t min_m_for_full_k = std::min<size_t>(M, 64u);
    if (min_m_for_full_k * K * sizeof(__half) > tile_bytes) {
        const size_t k_align = std::max<size_t>(blk, 256u);
        const size_t max_k = tile_bytes / (min_m_for_full_k * sizeof(__half));
        k_step = (max_k / k_align) * k_align;
        if (k_step == 0) k_step = blk;
    }

    for (size_t k0 = 0; k0 < K; k0 += k_step) {
        const size_t k_cur = std::min(k_step, K - k0);
        // Keep w_tile + y_tile resident inside the 96 MiB Infinity Cache (MALL) for large outputs.
        const size_t w_budget = (M * N * sizeof(float) > (48ull << 20)) ? (24ull << 20) : tile_bytes;
        size_t max_m = w_budget / (k_cur * sizeof(__half));
        if (max_m > 64) max_m &= ~size_t(63);
        if (max_m < 1) max_m = tile_bytes / (k_cur * sizeof(__half));
        require(max_m >= 1, "QuantBlas::gemm_f16_in: insufficient tile arena for M tile");

        size_t m_step = M;
        if (M > max_m) {
            const size_t n_tiles = (M + max_m - 1) / max_m;
            m_step = (M + n_tiles - 1) / n_tiles;
            if (m_step > 64) {
                const size_t aligned = (m_step + 63) & ~size_t(63);
                m_step = (aligned <= max_m) ? aligned : max_m;
            }
        }

        const __half* x_k = x_f16 + k0;
        const float beta_cur = (k0 == 0) ? beta : 1.0f;
        const bool y_write_only = (beta_cur == 0.0f);

        for (size_t m0 = 0; m0 < M; m0 += m_step) {
            const size_t m_cur = std::min(m_step, M - m0);
            dequant_tile_to_fp16(w, w_tile,
                                 int(m0), int(m_cur), int(k0), int(k_cur),
                                 stream, expert_idx);

            float* y_tile = y_f32 + m0;
            LtPlan& plan = impl_->get_plan(
                int(m_cur), int(N), int(k_cur), int(K), int(M), true, false,
                y_write_only ? static_cast<const void*>(w_tile) : nullptr,
                y_write_only ? static_cast<const void*>(x_k) : nullptr,
                y_write_only ? static_cast<void*>(y_tile) : nullptr,
                blas_ws, stream);

            lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha,
                                     w_tile, plan.a, x_k, plan.b,
                                     &beta_cur, y_tile, plan.c, y_tile, plan.c,
                                     &plan.algo, blas_ws, plan.workspace, stream),
                     "QuantBlas::gemm_f16_in");
        }
    }
}

void QuantBlas::gemm_f16_in_f16_out(const TensorRef& w,
                                    const __half* x_f16,
                                    __half* y_f16,
                                    int batch_tokens,
                                    hipStream_t stream,
                                    int expert_idx,
                                    float beta) {
    validate_tensor_ref(w, "QuantBlas::gemm_f16_in_f16_out");
    require(x_f16 && y_f16, "QuantBlas::gemm_f16_in_f16_out: null x_f16 or y_f16 pointer");
    require(batch_tokens > 0, "QuantBlas::gemm_f16_in_f16_out: batch_tokens must be > 0");
    require(expert_idx >= 0 && expert_idx < w.experts, "QuantBlas::gemm_f16_in_f16_out: expert_idx out of range");

    const size_t N = static_cast<size_t>(batch_tokens);
    const size_t M = static_cast<size_t>(w.rows);
    const size_t K = static_cast<size_t>(w.cols);
    const size_t blk = static_cast<size_t>(ggml_block_elements(w.dtype));

    auto* base = static_cast<unsigned char*>(impl_->scratch);
    __half* w_tile = reinterpret_cast<__half*>(base);
    void* blas_ws = base + tile_bytes;

    if (beta != 0.0f && N >= 64) {
        impl_->discover_fast_algo(true, true, stream);
    }

    const float alpha = 1.0f;
    if (w.dtype == GgmlType::F16) {
        const auto* w_f16 = reinterpret_cast<const __half*>(w.expert_ptr(expert_idx));
        const bool y_write_only = (beta == 0.0f);
        LtPlan& plan = impl_->get_plan(
            int(M), int(N), int(K), int(K), int(M), true, true,
            y_write_only ? static_cast<const void*>(w_f16) : nullptr,
            y_write_only ? static_cast<const void*>(x_f16) : nullptr,
            y_write_only ? static_cast<void*>(y_f16) : nullptr,
            blas_ws, stream);
        lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha,
                                 w_f16, plan.a, x_f16, plan.b,
                                 &beta, y_f16, plan.c, y_f16, plan.c,
                                 &plan.algo, blas_ws, plan.workspace, stream),
                 "QuantBlas::gemm_f16_in_f16_out F16 direct");
        return;
    }

    size_t k_step = K;
    const size_t min_m_for_full_k = std::min<size_t>(M, 64u);
    if (min_m_for_full_k * K * sizeof(__half) > tile_bytes) {
        const size_t k_align = std::max<size_t>(blk, 256u);
        const size_t max_k = tile_bytes / (min_m_for_full_k * sizeof(__half));
        k_step = (max_k / k_align) * k_align;
        if (k_step == 0) k_step = blk;
    }

    for (size_t k0 = 0; k0 < K; k0 += k_step) {
        const size_t k_cur = std::min(k_step, K - k0);
        size_t max_m = tile_bytes / (k_cur * sizeof(__half));
        if (max_m > 64) max_m &= ~size_t(63);
        require(max_m >= 1, "QuantBlas::gemm_f16_in_f16_out: insufficient tile arena for M tile");

        size_t m_step = M;
        if (M > max_m) {
            const size_t n_tiles = (M + max_m - 1) / max_m;
            m_step = (M + n_tiles - 1) / n_tiles;
            if (m_step > 64) {
                const size_t aligned = (m_step + 63) & ~size_t(63);
                m_step = (aligned <= max_m) ? aligned : max_m;
            }
        }

        const __half* x_k = x_f16 + k0;
        const float beta_cur = (k0 == 0) ? beta : 1.0f;
        const bool y_write_only = (beta_cur == 0.0f);

        for (size_t m0 = 0; m0 < M; m0 += m_step) {
            const size_t m_cur = std::min(m_step, M - m0);
            dequant_tile_to_fp16(w, w_tile,
                                 int(m0), int(m_cur), int(k0), int(k_cur),
                                 stream, expert_idx);

            __half* y_tile = y_f16 + m0;
            LtPlan& plan = impl_->get_plan(
                int(m_cur), int(N), int(k_cur), int(K), int(M), true, true,
                y_write_only ? static_cast<const void*>(w_tile) : nullptr,
                y_write_only ? static_cast<const void*>(x_k) : nullptr,
                y_write_only ? static_cast<void*>(y_tile) : nullptr,
                blas_ws, stream);

            lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha,
                                     w_tile, plan.a, x_k, plan.b,
                                     &beta_cur, y_tile, plan.c, y_tile, plan.c,
                                     &plan.algo, blas_ws, plan.workspace, stream),
                     "QuantBlas::gemm_f16_in_f16_out");
        }
    }
}

} // namespace g4::quant
