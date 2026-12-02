#include "g4/models/gemma4_31b_blas.hpp"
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

namespace g4::gpu {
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

struct EventGuard31B {
    hipEvent_t e = nullptr;
    ~EventGuard31B() noexcept { if (e) (void)hipEventDestroy(e); }
    EventGuard31B() = default;
    EventGuard31B(const EventGuard31B&) = delete;
    EventGuard31B& operator=(const EventGuard31B&) = delete;
};

struct LtPlan31B {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace = 0;

    LtPlan31B() = default;
    ~LtPlan31B() noexcept {
        if (op) (void)hipblasLtMatmulDescDestroy(op);
        if (a)  (void)hipblasLtMatrixLayoutDestroy(a);
        if (b)  (void)hipblasLtMatrixLayoutDestroy(b);
        if (c)  (void)hipblasLtMatrixLayoutDestroy(c);
    }
    LtPlan31B(const LtPlan31B&) = delete;
    LtPlan31B& operator=(const LtPlan31B&) = delete;
};

bool algo_supports_scalars(hipblasLtHandle_t handle, const LtPlan31B& plan,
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

std::unique_ptr<LtPlan31B> build_gemm_plan(hipblasLtHandle_t handle,
                                           hipblasOperation_t trans_a,
                                           hipblasOperation_t trans_b,
                                           int m, int n, int k,
                                           int lda, int ldb, int ldc,
                                           int batch,
                                           int64_t stride_a, int64_t stride_b, int64_t stride_c,
                                           size_t max_ws_bytes, bool need_corr,
                                           const char* ctx,
                                           const hipblasLtMatmulAlgo_t* preferred_algo = nullptr,
                                           const void* bench_a = nullptr,
                                           const void* bench_b = nullptr,
                                           void* bench_c = nullptr,
                                           void* bench_ws = nullptr,
                                           hipStream_t bench_stream = nullptr) {
    auto plan = std::make_unique<LtPlan31B>();
    lt_check(hipblasLtMatmulDescCreate(&plan->op, HIPBLAS_COMPUTE_32F, HIP_R_32F), ctx);
    lt_check(hipblasLtMatmulDescSetAttribute(plan->op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), ctx);
    lt_check(hipblasLtMatmulDescSetAttribute(plan->op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), ctx);

    const uint64_t a_rows = (trans_a == HIPBLAS_OP_T) ? uint64_t(k) : uint64_t(m);
    const uint64_t a_cols = (trans_a == HIPBLAS_OP_T) ? uint64_t(m) : uint64_t(k);
    const uint64_t b_rows = (trans_b == HIPBLAS_OP_T) ? uint64_t(n) : uint64_t(k);
    const uint64_t b_cols = (trans_b == HIPBLAS_OP_T) ? uint64_t(k) : uint64_t(n);

    lt_check(hipblasLtMatrixLayoutCreate(&plan->a, HIP_R_16F, a_rows, a_cols, lda), ctx);
    lt_check(hipblasLtMatrixLayoutCreate(&plan->b, HIP_R_16F, b_rows, b_cols, ldb), ctx);
    lt_check(hipblasLtMatrixLayoutCreate(&plan->c, HIP_R_32F, uint64_t(m), uint64_t(n), ldc), ctx);

    if (batch > 1) {
        const int32_t bc = batch;
        lt_check(hipblasLtMatrixLayoutSetAttribute(plan->a, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)), ctx);
        lt_check(hipblasLtMatrixLayoutSetAttribute(plan->b, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)), ctx);
        lt_check(hipblasLtMatrixLayoutSetAttribute(plan->c, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)), ctx);
        lt_check(hipblasLtMatrixLayoutSetAttribute(plan->a, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a)), ctx);
        lt_check(hipblasLtMatrixLayoutSetAttribute(plan->b, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b)), ctx);
        lt_check(hipblasLtMatrixLayoutSetAttribute(plan->c, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c)), ctx);
    }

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
        // Time top heuristic candidates once on this shape to avoid ROCm 10.2 slow rank-0 fallbacks.
        EventGuard31B ev0, ev1;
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

// ============================================================================
// Shared Tiled Prefill Attention BLAS Layout & Core
// ============================================================================

struct AttnBlasLayout31B {
    size_t q_h = 0;
    size_t k_h = 0;
    size_t v_h = 0;
    size_t scores = 0;
    size_t p_h = 0;
    size_t acc = 0;
    size_t stats = 0;
    size_t blas = 0;
    size_t total = 0;

    AttnBlasLayout31B(int kv_heads, int group_size, int head_dim,
                      int max_queries, int tile_tokens, size_t blas_ws_bytes) {
        require(max_queries >= 1 && max_queries <= 2048, "BlasAttn31B: invalid max_queries");
        require(tile_tokens >= 64 && tile_tokens <= 4096 && (tile_tokens % 64) == 0,
                "BlasAttn31B: invalid tile_tokens");
        require(blas_ws_bytes >= (1ull << 20), "BlasAttn31B: blas_ws_bytes must be >= 1 MiB");

        const size_t mq = size_t(max_queries) * size_t(group_size);
        size_t off = 0;
        q_h    = off; off = align256(off + size_t(kv_heads) * mq * size_t(head_dim) * sizeof(__half));
        k_h    = off; off = align256(off + size_t(kv_heads) * size_t(tile_tokens) * size_t(head_dim) * sizeof(__half));
        v_h    = off; off = align256(off + size_t(kv_heads) * size_t(tile_tokens) * size_t(head_dim) * sizeof(__half));
        scores = off; off = align256(off + size_t(kv_heads) * mq * size_t(tile_tokens) * sizeof(float));
        p_h    = off; off = align256(off + size_t(kv_heads) * mq * size_t(tile_tokens) * sizeof(__half));
        acc    = off; off = align256(off + size_t(kv_heads) * mq * size_t(head_dim) * sizeof(float));
        stats  = off; off = align256(off + size_t(kv_heads) * mq * 2 * sizeof(float));
        blas   = off; off = align256(off + blas_ws_bytes);
        total  = off;
    }
};

struct AttnBlasCore31B {
    int kv_heads = 0;
    int group_size = 0;
    int head_dim = 0;
    int max_queries = 512;
    int tile_tokens = 1024;
    size_t blas_ws_bytes = 8ull << 20;
    AttnBlasLayout31B layout;

    hipblasLtHandle_t handle = nullptr;
    bool owns_handle = false;
    void* workspace = nullptr;
    bool owns_workspace = false;

    // Key: (is_pv, batch, M_q, T, D)
    using PlanKey = std::tuple<int, int, int, int, int>;
    std::map<PlanKey, std::unique_ptr<LtPlan31B>> plans;
    bool has_qk_algo = false;
    bool has_pv_algo = false;
    hipblasLtMatmulAlgo_t canonical_qk_algo{};
    hipblasLtMatmulAlgo_t canonical_pv_algo{};

    AttnBlasCore31B(int kvh, int grp, int dim, int max_q, int tile_t,
                    void* ext_ws, size_t ext_ws_bytes,
                    void* shared_lt_handle, size_t blas_ws)
        : kv_heads(kvh), group_size(grp), head_dim(dim),
          max_queries(max_q), tile_tokens(tile_t), blas_ws_bytes(blas_ws),
          layout(kvh, grp, dim, max_q, tile_t, blas_ws) {
        if (shared_lt_handle) {
            handle = static_cast<hipblasLtHandle_t>(shared_lt_handle);
            owns_handle = false;
        } else {
            lt_check(hipblasLtCreate(&handle), "BlasAttn31B");
            owns_handle = true;
        }
        if (ext_ws) {
            if (ext_ws_bytes < layout.total) {
                if (owns_handle) (void)hipblasLtDestroy(handle);
                throw std::invalid_argument("BlasAttn31B: external workspace too small");
            }
            workspace = ext_ws;
            owns_workspace = false;
        } else {
            hipError_t e = hipMalloc(&workspace, layout.total);
            if (e != hipSuccess) {
                if (owns_handle) (void)hipblasLtDestroy(handle);
                hip_check(e, "BlasAttn31B");
            }
            owns_workspace = true;
        }
    }

    ~AttnBlasCore31B() noexcept {
        plans.clear();
        if (owns_workspace && workspace) (void)hipFree(workspace);
        if (owns_handle && handle) (void)hipblasLtDestroy(handle);
    }

    unsigned char* base() const noexcept { return static_cast<unsigned char*>(workspace); }
    __half* q_h() const noexcept     { return reinterpret_cast<__half*>(base() + layout.q_h); }
    __half* k_h() const noexcept     { return reinterpret_cast<__half*>(base() + layout.k_h); }
    __half* v_h() const noexcept     { return reinterpret_cast<__half*>(base() + layout.v_h); }
    float*  scores() const noexcept  { return reinterpret_cast<float*>(base() + layout.scores); }
    __half* p_h() const noexcept     { return reinterpret_cast<__half*>(base() + layout.p_h); }
    float*  acc() const noexcept     { return reinterpret_cast<float*>(base() + layout.acc); }
    float*  stats() const noexcept   { return reinterpret_cast<float*>(base() + layout.stats); }
    void*   blas_ws() const noexcept { return base() + layout.blas; }

    LtPlan31B& get_qk_plan(int batch, int mq, int T, int D, hipStream_t stream) {
        const PlanKey key{0, batch, mq, T, D};
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;
        // Col-major: A = K_h(D, T)^T -> (T, D); B = Q_h(D, mq) -> (D, mq); C = Scores(T, mq).
        // One-shot canonical algo cache: benchmark only once per AttnBlasCore31B instance!
        const bool bench = (!has_qk_algo && mq >= 64 && T >= 64);
        auto plan = build_gemm_plan(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                    T, mq, D, D, D, T, batch,
                                    int64_t(T) * D, int64_t(mq) * D, int64_t(mq) * T,
                                    blas_ws_bytes, false, "BlasAttn31B QK",
                                    has_qk_algo ? &canonical_qk_algo : nullptr,
                                    bench ? k_h() : nullptr,
                                    bench ? q_h() : nullptr,
                                    bench ? scores() : nullptr,
                                    bench ? blas_ws() : nullptr,
                                    bench ? stream : nullptr);
        if (bench) {
            canonical_qk_algo = plan->algo;
            has_qk_algo = true;
        }
        auto* raw = plan.get();
        plans.emplace(key, std::move(plan));
        return *raw;
    }

    LtPlan31B& get_pv_plan(int batch, int mq, int T, int D, bool first_tile, hipStream_t stream) {
        const PlanKey key{1, batch, mq, T, D};
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;
        // Col-major: A = V_h(D, T) -> (D, T); B = P_h(T, mq) -> (T, mq); C = Acc(D, mq).
        const bool bench = (!has_pv_algo && first_tile && mq >= 64 && T >= 64);
        auto plan = build_gemm_plan(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                    D, mq, T, D, T, D, batch,
                                    int64_t(T) * D, int64_t(mq) * T, int64_t(mq) * D,
                                    blas_ws_bytes, false, "BlasAttn31B PV",
                                    has_pv_algo ? &canonical_pv_algo : nullptr,
                                    bench ? v_h() : nullptr,
                                    bench ? p_h() : nullptr,
                                    bench ? acc() : nullptr,
                                    bench ? blas_ws() : nullptr,
                                    bench ? stream : nullptr);
        if (bench) {
            canonical_pv_algo = plan->algo;
            has_pv_algo = true;
        }
        auto* raw = plan.get();
        plans.emplace(key, std::move(plan));
        return *raw;
    }

    void run_qk(int batch, int mq, int T, hipStream_t stream) {
        LtPlan31B& plan = get_qk_plan(batch, mq, T, head_dim, stream);
        const float alpha = 1.0f, beta = 0.0f;
        lt_check(hipblasLtMatmul(handle, plan.op, &alpha,
                                 k_h(), plan.a, q_h(), plan.b,
                                 &beta, scores(), plan.c, scores(), plan.c,
                                 &plan.algo, blas_ws(), plan.workspace, stream),
                 "BlasAttn31B QK");
    }

    void run_pv(int batch, int mq, int T, bool first_tile, hipStream_t stream) {
        LtPlan31B& plan = get_pv_plan(batch, mq, T, head_dim, first_tile, stream);
        const float alpha = 1.0f;
        const float beta = first_tile ? 0.0f : 1.0f;
        lt_check(hipblasLtMatmul(handle, plan.op, &alpha,
                                 v_h(), plan.a, p_h(), plan.b,
                                 &beta, acc(), plan.c, acc(), plan.c,
                                 &plan.algo, blas_ws(), plan.workspace, stream),
                 "BlasAttn31B PV");
    }
};

} // namespace

// ============================================================================
// 1. Q4Blas31B Implementation
// ============================================================================

struct Q4Blas31B::Impl {
    hipblasLtHandle_t handle = nullptr;
    bool owns_handle = false;
    void* scratch = nullptr;
    bool owns_scratch = false;
    bool skip_lo = false;
    bool fast_algo_probed = false;
    bool has_fast_algo = false;
    hipblasLtMatmulAlgo_t fast_algo{};

    // Key: (m_tile, n_cur, k_tile, ldc)
    using GemmKey = std::tuple<int, int, int, int>;
    std::map<GemmKey, std::unique_ptr<LtPlan31B>> plans;

    void discover_fast_algo(hipStream_t stream) {
        if (fast_algo_probed) return;
        fast_algo_probed = true;
        // One-shot candidate timing on a representative 31B TN FP16->FP32 shape inside the
        // existing 64 MiB scratch arena (zero extra hipMalloc). Heuristic rank 0 can be 4-8x
        // slower than the fastest WMMA candidate on ROCm 10.2+.
        constexpr int probe_m = 4096;
        constexpr int probe_n = 512;
        constexpr int probe_k = 2688;
        constexpr size_t a_off = 0;               // 21.0 MiB
        constexpr size_t b_off = 24ull << 20;     // 2.625 MiB
        constexpr size_t c_off = 28ull << 20;     // 8.0 MiB
        constexpr size_t clear_bytes = 36ull << 20;
        static_assert(clear_bytes <= Q4Blas31B::tile_bytes);
        auto* base = static_cast<unsigned char*>(scratch);
        hip_check(hipMemsetAsync(base, 0, clear_bytes, stream), "Q4Blas31B probe clear");
        try {
            auto probe = build_gemm_plan(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                         probe_m, probe_n, probe_k,
                                         probe_k, probe_k, probe_m, 1, 0, 0, 0,
                                         Q4Blas31B::blas_bytes, true, "Q4Blas31B probe",
                                         nullptr,
                                         base + a_off, base + b_off, base + c_off,
                                         base + Q4Blas31B::tile_bytes, stream);
            fast_algo = probe->algo;
            has_fast_algo = true;
        } catch (...) {
            has_fast_algo = false;
        }
    }

    Impl(void* ext_ws, size_t ext_ws_bytes, void* shared_lt_handle, bool /*skip_warmup*/) {
        if (shared_lt_handle) {
            handle = static_cast<hipblasLtHandle_t>(shared_lt_handle);
            owns_handle = false;
        } else {
            lt_check(hipblasLtCreate(&handle), "Q4Blas31B");
            owns_handle = true;
        }
        if (ext_ws) {
            if (ext_ws_bytes < Q4Blas31B::workspace_bytes) {
                if (owns_handle) (void)hipblasLtDestroy(handle);
                throw std::invalid_argument("Q4Blas31B: external workspace must be >= 64 MiB");
            }
            scratch = ext_ws;
            owns_scratch = false;
        } else {
            hipError_t e = hipMalloc(&scratch, Q4Blas31B::workspace_bytes);
            if (e != hipSuccess) {
                if (owns_handle) (void)hipblasLtDestroy(handle);
                hip_check(e, "Q4Blas31B");
            }
            owns_scratch = true;
        }
    }

    ~Impl() noexcept {
        plans.clear();
        if (owns_scratch && scratch) (void)hipFree(scratch);
        if (owns_handle && handle) (void)hipblasLtDestroy(handle);
    }

    LtPlan31B& get_plan(int m, int n, int k, int ldc) {
        const GemmKey key{m, n, k, ldc};
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;
        // Col-major: A = W_tile(k, m)^T -> (m, k); B = X_tile(k, n) -> (k, n); C = Y(m, n), ldc = M.
        auto plan = build_gemm_plan(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                    m, n, k, k, k, ldc, 1, 0, 0, 0,
                                    Q4Blas31B::blas_bytes, true, "Q4Blas31B",
                                    has_fast_algo ? &fast_algo : nullptr);
        auto* raw = plan.get();
        plans.emplace(key, std::move(plan));
        return *raw;
    }

    size_t choose_k_tile(size_t K) const noexcept {
        if (!skip_lo) {
            // Bounded K-slice in 2-pass lossless mode limits chained WMMA RTZ drift
            // and divides all 31B/MTP K dimensions (5376, 8192, 10752, 16384, 21504) evenly!
            if (K <= 2688) return K;
            if (K % 2688 == 0) return 2688; // 5376 (2x), 10752 (4x), 21504 (8x)
            if (K % 2048 == 0) return 2048; // 8192 (4x), 16384 (8x)
            return 2048;
        }
        // Fast 1-pass mode: maximize K-tile inside 48 MiB arena.
        if (K <= 5376) return K;
        if (K % 5376 == 0 && K <= 10752) return 5376;
        if (K % 4096 == 0) return 4096;     // 8192 (2x), 16384 (4x)
        if (K % 3584 == 0) return 3584;     // 21504 (6x) -> fits all M=5376 in 1 M-tile!
        return 4096;
    }
};

Q4Blas31B::Q4Blas31B(void* external_workspace, size_t external_workspace_bytes,
                     void* shared_lt_handle, bool skip_warmup)
    : impl_(std::make_unique<Impl>(external_workspace, external_workspace_bytes,
                                   shared_lt_handle, skip_warmup)) {}

Q4Blas31B::~Q4Blas31B() noexcept = default;

void* Q4Blas31B::lt_handle() const noexcept {
    return impl_->handle;
}

void Q4Blas31B::set_fast_mode(bool skip_lo) noexcept {
    impl_->skip_lo = skip_lo;
}

bool Q4Blas31B::skip_lo() const noexcept {
    return impl_->skip_lo;
}

void Q4Blas31B::enqueue(const void* w, const float* x, float* y,
                        size_t N, size_t M, size_t K,
                        uint32_t* device_status, hipStream_t stream) {
    require(w && x && y, "Q4Blas31B::enqueue: null pointer");
    require(N > 0 && M > 0 && K > 0 && (K % 32) == 0, "Q4Blas31B::enqueue: invalid dimensions");

    auto* base = static_cast<unsigned char*>(impl_->scratch);
    void* blas_ws = base + tile_bytes;
    const auto* w_bytes = static_cast<const unsigned char*>(w);
    const size_t w_row_bytes = (K / 32) * 18;

    constexpr size_t kMaxN = 512;
    const size_t k_step = impl_->choose_k_tile(K);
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
            require(x_total_bytes < tile_bytes, "Q4Blas31B::enqueue: X slice exceeds tile arena");

            __half* w_tile = reinterpret_cast<__half*>(base + x_total_bytes);
            const size_t rem_bytes = tile_bytes - x_total_bytes;
            size_t max_m = rem_bytes / (k_cur * sizeof(__half));
            if (max_m > 64) max_m &= ~size_t(63);
            require(max_m >= 1, "Q4Blas31B::enqueue: insufficient tile arena for M tile");

            // Balance M-tile size across uniform tiles to reuse a single cached hipBLASLt plan.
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
                detail31b::cast_fp32_to_half_strided_31b(
                    x_chunk, x_hi, int(n_cur), int(k_cur), int(K), int(k0),
                    device_status, stream);
            } else {
                detail31b::split_fp32_to_half_strided_31b(
                    x_chunk, x_hi, x_lo, int(n_cur), int(k_cur), int(K), int(k0),
                    device_status, stream);
            }

            const float alpha_hi = 1.0f;
            const float beta_hi = (k0 == 0) ? 0.0f : 1.0f;
            const float alpha_lo = 1.0f / 256.0f;
            const float beta_lo = 1.0f;

            for (size_t m0 = 0; m0 < M; m0 += m_step) {
                const size_t m_cur = std::min(m_step, M - m0);
                dequant_q4_half_strided_31b(
                    w_bytes + m0 * w_row_bytes, w_tile,
                    int(m_cur), int(k_cur), int(K), int(k0),
                    device_status, stream, fast_1pass);

                LtPlan31B& plan = impl_->get_plan(int(m_cur), int(n_cur), int(k_cur), int(M));
                float* y_tile = y_chunk + m0;

                lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha_hi,
                                         w_tile, plan.a, x_hi, plan.b,
                                         &beta_hi, y_tile, plan.c, y_tile, plan.c,
                                         &plan.algo, blas_ws, plan.workspace, stream),
                         "Q4Blas31B hi");

                if (!fast_1pass) {
                    lt_check(hipblasLtMatmul(impl_->handle, plan.op, &alpha_lo,
                                             w_tile, plan.a, x_lo, plan.b,
                                             &beta_lo, y_tile, plan.c, y_tile, plan.c,
                                             &plan.algo, blas_ws, plan.workspace, stream),
                             "Q4Blas31B lo");
                }
            }
        }
    }
}

// ============================================================================
// 2. BlasLocalAttn31B Implementation (QH=32, KVH=16, D=256, G=2, W=1024)
// ============================================================================

struct BlasLocalAttn31B::Impl : AttnBlasCore31B {
    Impl(int max_q, int tile_t, void* ext_ws, size_t ext_ws_bytes,
         void* shared_lt_handle, size_t blas_ws)
        : AttnBlasCore31B(kGemma4_31B_LocalKvHeads,
                          kGemma4_31B_QueryHeads / kGemma4_31B_LocalKvHeads,
                          kGemma4_31B_LocalHeadDim,
                          max_q, tile_t, ext_ws, ext_ws_bytes, shared_lt_handle, blas_ws) {}
};

size_t BlasLocalAttn31B::workspace_bytes(int max_queries, int tile_tokens, size_t blas_ws_bytes) {
    return AttnBlasLayout31B(kGemma4_31B_LocalKvHeads,
                             kGemma4_31B_QueryHeads / kGemma4_31B_LocalKvHeads,
                             kGemma4_31B_LocalHeadDim,
                             max_queries, tile_tokens, blas_ws_bytes).total;
}

BlasLocalAttn31B::BlasLocalAttn31B(int max_queries, int tile_tokens,
                                   void* external_workspace, size_t external_workspace_bytes,
                                   void* shared_lt_handle, size_t blas_ws_bytes)
    : impl_(std::make_unique<Impl>(max_queries, tile_tokens,
                                   external_workspace, external_workspace_bytes,
                                   shared_lt_handle, blas_ws_bytes)) {}

BlasLocalAttn31B::~BlasLocalAttn31B() noexcept = default;

void BlasLocalAttn31B::enqueue(const float* q, const void* cache_k, const void* cache_v,
                               float* out, const PrefillAttn31BParams& p, hipStream_t stream) {
    require(q && cache_k && cache_v && out, "BlasLocalAttn31B::enqueue: null pointer");
    require(p.N >= 1, "BlasLocalAttn31B::enqueue: N must be >= 1");
    require(p.kv_heads > 0 && p.query_heads > 0 && (p.query_heads % p.kv_heads) == 0 &&
            p.kv_heads <= impl_->kv_heads &&
            (p.query_heads / p.kv_heads) <= impl_->group_size &&
            p.head_dim == impl_->head_dim,
            "BlasLocalAttn31B::enqueue: invalid head geometry (expected D=256, KVH<=16, G<=2)");
    require(p.capacity > 0, "BlasLocalAttn31B::enqueue: capacity must be > 0");
    require(p.kv_end >= p.start_position + uint32_t(p.N),
            "BlasLocalAttn31B::enqueue: kv_end < start_position + N");

    const int kvh = p.kv_heads;
    const int grp = p.query_heads / p.kv_heads;
    const int qh = p.query_heads;
    for (int n0 = 0; n0 < p.N; n0 += impl_->max_queries) {
        const int n_cur = std::min(impl_->max_queries, p.N - n0);
        const uint32_t cur_start = p.start_position + uint32_t(n0);
        const float* q_cur = q + size_t(n0) * size_t(qh) * size_t(impl_->head_dim);
        float* out_cur = out + size_t(n0) * size_t(qh) * size_t(impl_->head_dim);

        if (p.bidir_span_count == 0 && p.k_fmt != KvFormat::f32 && p.v_fmt != KvFormat::f32) {
            PrefillAttn31BParams sub = p;
            sub.start_position = cur_start;
            sub.N = n_cur;
            if (detail31b::fa2_prefill_local_31b(q_cur, cache_k, cache_v, out_cur,
                                                 impl_->q_h(), sub, stream)) {
                continue;
            }
        }

        uint32_t kv_lo = p.kv_begin;
        if (p.window > 0 && cur_start + 1u > p.window) {
            kv_lo = std::max(kv_lo, cur_start + 1u - p.window);
        }
        uint32_t kv_hi = (p.bidir_span_count > 0)
            ? p.kv_end
            : std::min(p.kv_end, cur_start + uint32_t(n_cur));
        if (kv_hi <= kv_lo) {
            hip_check(hipMemsetAsync(out_cur, 0,
                                     size_t(n_cur) * size_t(qh) * size_t(impl_->head_dim) * sizeof(float),
                                     stream),
                      "BlasLocalAttn31B zero");
            continue;
        }

        const int mq = n_cur * grp;
        detail31b::pack_prefill_q_half_31b(q_cur, impl_->q_h(), n_cur,
                                           kvh, grp, impl_->head_dim, stream);

        bool first_tile = true;
        for (uint32_t t0 = kv_lo; t0 < kv_hi; t0 += uint32_t(impl_->tile_tokens)) {
            const int T = int(std::min<uint32_t>(uint32_t(impl_->tile_tokens), kv_hi - t0));
            detail31b::unpack_prefill_local_kv_tile_31b(
                cache_k, cache_v, p.stage_k, p.stage_v, p.stage_begin, p.stage_count,
                impl_->k_h(), impl_->v_h(), t0, T, p.capacity, p.ring,
                p.k_fmt, p.v_fmt, kvh, impl_->head_dim, stream);

            impl_->run_qk(kvh, mq, T, stream);

            detail31b::prefill_online_softmax_rescale_31b(
                impl_->scores(), impl_->p_h(), impl_->acc(), impl_->stats(),
                n_cur, kvh, grp, impl_->head_dim,
                cur_start, t0, T, p.window, p.bidir_span_count, p.bidir_spans,
                first_tile, stream);

            impl_->run_pv(kvh, mq, T, first_tile, stream);
            first_tile = false;
        }

        detail31b::prefill_finalize_out_31b(
            impl_->acc(), impl_->stats(), out_cur, n_cur,
            kvh, grp, impl_->head_dim, stream);
    }
}

// ============================================================================
// 3. BlasGlobalAttn31B Implementation (QH=32, KVH=4, D=512, G=8, k_eq_v)
// ============================================================================

struct BlasGlobalAttn31B::Impl : AttnBlasCore31B {
    Impl(int max_q, int tile_t, void* ext_ws, size_t ext_ws_bytes,
         void* shared_lt_handle, size_t blas_ws)
        : AttnBlasCore31B(kGemma4_31B_GlobalKvHeads,
                          kGemma4_31B_QueryHeads / kGemma4_31B_GlobalKvHeads,
                          kGemma4_31B_GlobalHeadDim,
                          max_q, tile_t, ext_ws, ext_ws_bytes, shared_lt_handle, blas_ws) {}
};

size_t BlasGlobalAttn31B::workspace_bytes(int max_queries, int tile_tokens, size_t blas_ws_bytes) {
    return AttnBlasLayout31B(kGemma4_31B_GlobalKvHeads,
                             kGemma4_31B_QueryHeads / kGemma4_31B_GlobalKvHeads,
                             kGemma4_31B_GlobalHeadDim,
                             max_queries, tile_tokens, blas_ws_bytes).total;
}

BlasGlobalAttn31B::BlasGlobalAttn31B(int max_queries, int tile_tokens,
                                     void* external_workspace, size_t external_workspace_bytes,
                                     void* shared_lt_handle, size_t blas_ws_bytes)
    : impl_(std::make_unique<Impl>(max_queries, tile_tokens,
                                   external_workspace, external_workspace_bytes,
                                   shared_lt_handle, blas_ws_bytes)) {}

BlasGlobalAttn31B::~BlasGlobalAttn31B() noexcept = default;

void BlasGlobalAttn31B::enqueue(const float* q, const void* cache_s,
                                const float* w_k_norm, const float* rope_freqs,
                                float* out, const PrefillAttn31BParams& p,
                                hipStream_t stream, const void* cache_v_dual) {
    require(q && cache_s && out, "BlasGlobalAttn31B::enqueue: null pointer");
    require(p.keqv || cache_v_dual != nullptr,
            "BlasGlobalAttn31B::enqueue: dual-KV mode requires cache_v_dual");
    require(p.N >= 1, "BlasGlobalAttn31B::enqueue: N must be >= 1");
    require(p.kv_heads > 0 && p.query_heads > 0 && (p.query_heads % p.kv_heads) == 0 &&
            p.kv_heads <= impl_->kv_heads &&
            (p.query_heads / p.kv_heads) <= impl_->group_size &&
            p.head_dim == impl_->head_dim,
            "BlasGlobalAttn31B::enqueue: invalid head geometry (expected D=512, KVH<=4, G<=8)");
    require(p.page_table != nullptr || p.capacity >= p.kv_end,
            "BlasGlobalAttn31B::enqueue: linear capacity < kv_end");
    require(p.kv_end >= p.start_position + uint32_t(p.N),
            "BlasGlobalAttn31B::enqueue: kv_end < start_position + N");

    const int kvh = p.kv_heads;
    const int grp = p.query_heads / p.kv_heads;
    const int qh = p.query_heads;
    for (int n0 = 0; n0 < p.N; n0 += impl_->max_queries) {
        const int n_cur = std::min(impl_->max_queries, p.N - n0);
        const uint32_t cur_start = p.start_position + uint32_t(n0);
        const float* q_cur = q + size_t(n0) * size_t(qh) * size_t(impl_->head_dim);
        float* out_cur = out + size_t(n0) * size_t(qh) * size_t(impl_->head_dim);

        // Default to hipBLASLt + 0-pow() RoPE table + 1-shot canonical algo cache (strictly faster on RX 7900 XTX:
        // 1,548 ms F16 / 1,544 ms Q8_0 vs 2,240 ms / 1,993 ms FA2 Global across N=16..512).
        // Set G4_31B_FA2_GLOBAL=1 to opt into zero-materialization FA2 Global WMMA.
        const char* fa2_env = std::getenv("G4_31B_FA2_GLOBAL");
        const bool use_fa2_global = (fa2_env != nullptr && fa2_env[0] != '\0' && fa2_env[0] != '0');
        if (use_fa2_global && p.bidir_span_count == 0 && p.k_fmt != KvFormat::f32 && p.keqv) {
            PrefillAttn31BParams sub = p;
            sub.start_position = cur_start;
            sub.N = n_cur;
            if (detail31b::fa2_prefill_global_31b(q_cur, cache_s, cache_v_dual, w_k_norm,
                                                  rope_freqs, out_cur, impl_->q_h(), sub, stream)) {
                continue;
            }
        }

        const uint32_t kv_lo = p.kv_begin;
        const uint32_t kv_hi = std::min(p.kv_end, cur_start + uint32_t(n_cur));
        if (kv_hi <= kv_lo) {
            hip_check(hipMemsetAsync(out_cur, 0,
                                     size_t(n_cur) * size_t(qh) * size_t(impl_->head_dim) * sizeof(float),
                                     stream),
                      "BlasGlobalAttn31B zero");
            continue;
        }

        const int mq = n_cur * grp;
        detail31b::pack_prefill_q_half_31b(q_cur, impl_->q_h(), n_cur,
                                           kvh, grp, impl_->head_dim, stream);

        bool first_tile = true;
        for (uint32_t t0 = kv_lo; t0 < kv_hi; t0 += uint32_t(impl_->tile_tokens)) {
            const int T = int(std::min<uint32_t>(uint32_t(impl_->tile_tokens), kv_hi - t0));
            detail31b::unpack_prefill_global_kv_tile_31b(
                cache_s, cache_v_dual, w_k_norm, rope_freqs, p.page_table,
                impl_->k_h(), impl_->v_h(), t0, T,
                p.k_fmt, p.v_fmt, p.keqv, p.rope_base,
                kvh, impl_->head_dim, stream);

            impl_->run_qk(kvh, mq, T, stream);

            detail31b::prefill_online_softmax_rescale_31b(
                impl_->scores(), impl_->p_h(), impl_->acc(), impl_->stats(),
                n_cur, kvh, grp, impl_->head_dim,
                cur_start, t0, T, 0u, 0u, nullptr, first_tile, stream);

            impl_->run_pv(kvh, mq, T, first_tile, stream);
            first_tile = false;
        }

        detail31b::prefill_finalize_out_31b(
            impl_->acc(), impl_->stats(), out_cur, n_cur,
            kvh, grp, impl_->head_dim, stream);
    }
}

} // namespace g4::gpu
