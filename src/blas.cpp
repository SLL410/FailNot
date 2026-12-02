#include "g4/blas.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

namespace g4::gpu {
void ordered_q4_gemm(const void*,const float*,float*,int,int,int,uint32_t*,hipStream_t);
void dequant_q4_blas(const unsigned char*, float*, size_t, size_t, hipStream_t);
void dequant_q4_half(const void*,void*,size_t,uint32_t*,hipStream_t,bool allow_fp16_round=false);
void split_blas_input(const float*,void*,void*,size_t,uint32_t*,hipStream_t);
void cast_blas_input_half(const float*,void*,size_t,uint32_t*,hipStream_t);
void dequant_q4_half_pairs(const void*,void*,size_t,uint32_t*,hipStream_t,bool allow_fp16_round=false);
void dequant_q4_half_pair_group(const void*,const void*,void*,size_t,uint32_t*,hipStream_t,bool allow_fp16_round=false);
namespace {
void hip_check(hipError_t s) {
    if (s != hipSuccess) throw std::runtime_error(std::string("Q4Blas HIP: ") + hipGetErrorString(s));
}
void blas_check(rocblas_status s) {
    if (s != rocblas_status_success)
        throw std::runtime_error("Q4Blas rocBLAS status=" + std::to_string(static_cast<int>(s)));
}
size_t product(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max()/b)
        throw std::invalid_argument("Q4Blas extent overflow");
    return a*b;
}
uintptr_t end(const void* p, size_t bytes) {
    const auto start = reinterpret_cast<uintptr_t>(p);
    if (bytes > std::numeric_limits<size_t>::max()-start)
        throw std::invalid_argument("Q4Blas pointer extent overflow");
    return start+bytes;
}
bool overlaps(const void* a, size_t na, const void* b, size_t nb) {
    return reinterpret_cast<uintptr_t>(a)<end(b,nb) && reinterpret_cast<uintptr_t>(b)<end(a,na);
}
struct EventGuard {
    hipEvent_t e = nullptr;
    ~EventGuard() noexcept { if (e) (void)hipEventDestroy(e); }
    EventGuard() = default;
    EventGuard(const EventGuard&) = delete;
    EventGuard& operator=(const EventGuard&) = delete;
};
struct PrefGuard {
    hipblasLtMatmulPreference_t p = nullptr;
    ~PrefGuard() noexcept { if (p) (void)hipblasLtMatmulPreferenceDestroy(p); }
    PrefGuard() = default;
    PrefGuard(const PrefGuard&) = delete;
    PrefGuard& operator=(const PrefGuard&) = delete;
};
using LtShape = std::tuple<int,int,int,int,int>;
using LtDenseKey = std::tuple<int,int,int,int,size_t>;
struct LtPlan {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace = 0;
    LtPlan() = default;
    ~LtPlan() noexcept {
        if (op) (void)hipblasLtMatmulDescDestroy(op);
        if (a) (void)hipblasLtMatrixLayoutDestroy(a);
        if (b) (void)hipblasLtMatrixLayoutDestroy(b);
        if (c) (void)hipblasLtMatrixLayoutDestroy(c);
    }
    LtPlan(const LtPlan&) = delete;
    LtPlan& operator=(const LtPlan&) = delete;
};
struct LtSharedCache {
    std::mutex mu;
    bool dense_algo_probed = false;
    bool has_dense_algo = false;
    hipblasLtMatmulAlgo_t dense_algo{};
    std::map<LtShape, std::unique_ptr<LtPlan>> plans;
    std::map<LtDenseKey, std::unique_ptr<LtPlan>> dense_plans;
};
struct LtCacheRegistry {
    std::mutex mu;
    std::unordered_map<hipblasLtHandle_t, std::weak_ptr<LtSharedCache>> entries;
    std::shared_ptr<LtSharedCache> acquire(hipblasLtHandle_t h) {
        std::lock_guard<std::mutex> lock(mu);
        auto& weak = entries[h];
        auto sp = weak.lock();
        if (!sp) {
            sp = std::make_shared<LtSharedCache>();
            weak = sp;
        }
        return sp;
    }
    void release(hipblasLtHandle_t h, bool erase_entry) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mu);
            auto it = entries.find(h);
            if (it != entries.end() && (erase_entry || it->second.expired()))
                entries.erase(it);
        } catch (...) {
        }
    }
};
LtCacheRegistry& lt_cache_registry() {
    static LtCacheRegistry registry;
    return registry;
}
}
struct Q4Blas::LtState {
    static constexpr size_t full_tile_blas_bytes = 4ull << 20;
    static constexpr int max_heuristic_candidates = 16;
    // Bound chained WMMA FP16->FP32 RTZ accumulation drift on the high half by
    // reducing balanced 32-aligned K slices via exact FP32 epilogue beta=1.
    // Env overrides: G4_BLAS_K_SLICE (default 1408) and optional
    // G4_BLAS_K_SLICE_LARGE (for K>=4096).
    static constexpr size_t default_max_k_slice = 1408;

    hipblasLtHandle_t handle = nullptr;
    bool owns_handle = true;
    std::shared_ptr<LtSharedCache> cache_;

    // Per-instance mirrors of immutable SharedCache entries avoid mutex locks
    // on the hot execution path while sharing discovery and plans across lanes.
    bool dense_algo_known_ = false;
    bool local_has_dense_algo_ = false;
    hipblasLtMatmulAlgo_t local_dense_algo_{};
    std::map<LtShape, LtPlan*> local_plans_;
    std::map<LtDenseKey, LtPlan*> local_dense_plans_;

    size_t max_k_slice_ = default_max_k_slice;
    size_t max_k_slice_large_ = default_max_k_slice;
    bool skip_lo_ = false;
    bool fast_1024_ = false;

    static size_t parse_k_slice_env(const char* name, size_t fallback) {
        if (const char* raw = std::getenv(name); raw && *raw) {
            char* end_ptr = nullptr;
            const unsigned long val = std::strtoul(raw, &end_ptr, 10);
            if (end_ptr != raw && *end_ptr == '\0' && val >= 32) {
                const size_t clamped = std::min<size_t>(size_t(val), 8192);
                return std::max<size_t>(32, clamped & ~size_t(31));
            }
        }
        return fallback;
    }
    size_t k_slice_step(size_t K) const {
        const size_t cap = K >= 4096 ? max_k_slice_large_ : max_k_slice_;
        if (K <= cap) return K;
        const size_t slices = (K + cap - 1) / cap;
        return ((K + slices - 1) / slices + 31) & ~size_t(31);
    }

    struct PairQueue {
        hipStream_t stream = nullptr;
        hipEvent_t ready = nullptr, done = nullptr;
        ~PairQueue() noexcept {
            if (done) (void)hipEventDestroy(done);
            if (ready) (void)hipEventDestroy(ready);
            if (stream) (void)hipStreamDestroy(stream);
        }
    };
    std::unique_ptr<PairQueue> pair_queue;
    PairQueue& pair_stream() {
        if (!pair_queue) {
            auto queue = std::make_unique<PairQueue>();
            hip_check(hipStreamCreateWithFlags(&queue->stream, hipStreamNonBlocking));
            hip_check(hipEventCreateWithFlags(&queue->ready, hipEventDisableTiming));
            hip_check(hipEventCreateWithFlags(&queue->done, hipEventDisableTiming));
            pair_queue = std::move(queue);
        }
        return *pair_queue;
    }

    static void check(hipblasStatus_t s) {
        if (s != HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error("hipBLASLt status=" + std::to_string(s));
    }

    explicit LtState(hipblasLtHandle_t shared_handle = nullptr) {
        max_k_slice_ = parse_k_slice_env("G4_BLAS_K_SLICE", default_max_k_slice);
        max_k_slice_large_ = parse_k_slice_env("G4_BLAS_K_SLICE_LARGE", max_k_slice_);
        if (shared_handle) {
            handle = shared_handle;
            owns_handle = false;
        } else {
            check(hipblasLtCreate(&handle));
            owns_handle = true;
        }
        try {
            cache_ = lt_cache_registry().acquire(handle);
        } catch (...) {
            if (owns_handle && handle) (void)hipblasLtDestroy(handle);
            handle = nullptr;
            throw;
        }
        sync_dense_algo_state();
    }
    ~LtState() noexcept {
        local_dense_plans_.clear();
        local_plans_.clear();
        const auto h = handle;
        const bool own = owns_handle;
        // Release all cached descriptors before destroying an owned handle.
        cache_.reset();
        if (h) lt_cache_registry().release(h, own);
        if (own && h) (void)hipblasLtDestroy(h);
    }

    void sync_dense_algo_state() {
        if (dense_algo_known_ || !cache_) return;
        std::lock_guard<std::mutex> lock(cache_->mu);
        if (cache_->dense_algo_probed) {
            local_has_dense_algo_ = cache_->has_dense_algo;
            if (local_has_dense_algo_) local_dense_algo_ = cache_->dense_algo;
            dense_algo_known_ = true;
        }
    }
    bool dense_algo_probed() {
        sync_dense_algo_state();
        return dense_algo_known_;
    }
    bool has_dense_algo() {
        sync_dense_algo_state();
        return local_has_dense_algo_;
    }

    static std::unique_ptr<LtPlan> describe(int M, int N, int K, int ldk, int ldc) {
        auto p = std::make_unique<LtPlan>();
        check(hipblasLtMatmulDescCreate(&p->op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t trans = HIPBLAS_OP_T;
        check(hipblasLtMatmulDescSetAttribute(p->op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        check(hipblasLtMatrixLayoutCreate(&p->a, HIP_R_16F, K, M, ldk));
        check(hipblasLtMatrixLayoutCreate(&p->b, HIP_R_16F, K, N, ldk));
        check(hipblasLtMatrixLayoutCreate(&p->c, HIP_R_32F, M, N, ldc));
        return p;
    }

    bool algo_supports_modes(const LtPlan& p, const hipblasLtMatmulAlgo_t& candidate,
                             size_t bytes, size_t& required_out) const {
        const float one = 1.f, zero = 0.f, correction = 1.f / 256.f;
        const std::array<std::pair<float,float>, 3> modes{{{one, zero}, {one, one}, {correction, one}}};
        size_t max_required = 0;
        for (const auto& [alpha, beta] : modes) {
            auto probe = candidate;
            size_t required = 0;
            if (hipblaslt_ext::matmulIsAlgoSupported(handle, p.op, &alpha, p.a, p.b,
                                                     &beta, p.c, p.c, probe, required) != HIPBLAS_STATUS_SUCCESS ||
                required > bytes)
                return false;
            max_required = std::max(max_required, required);
        }
        required_out = max_required;
        return true;
    }

    // One-shot discovery of the fastest canonical TN FP16->FP32 algorithm on a
    // single representative strided-K dense shape, using the existing scratch
    // arena (zero extra hipMalloc). Heuristic rank 0 can be 4-6x slower than the
    // best candidate on ROCm 10.2+, whereas timing <=16 candidates once finds
    // the winner that generalizes across TN FP16 shapes and shares it across lanes.
    void discover_dense_algo(void* scratch, size_t scratch_bytes, hipStream_t stream) {
        if (dense_algo_probed()) return;

        constexpr int probe_m = 4096;
        constexpr int probe_n = 512;
        constexpr int probe_k = 1408;
        constexpr int probe_ldk = 2816;
        constexpr int probe_ldc = 4096;
        constexpr size_t probe_ws_bytes = full_tile_blas_bytes;
        constexpr size_t a_off = 0;
        constexpr size_t b_off = 24ull << 20;
        constexpr size_t c_off = 28ull << 20;
        constexpr size_t clear_bytes = 36ull << 20;
        static_assert(a_off + size_t(probe_m) * probe_ldk * sizeof(uint16_t) <= b_off);
        static_assert(b_off + size_t(probe_n) * probe_ldk * sizeof(uint16_t) <= c_off);
        static_assert(c_off + size_t(probe_m) * probe_n * sizeof(float) <= clear_bytes);
        static_assert(clear_bytes + probe_ws_bytes <= workspace_bytes);

        if (!scratch || scratch_bytes < workspace_bytes) {
            std::lock_guard<std::mutex> lock(cache_->mu);
            cache_->dense_algo_probed = true;
            dense_algo_known_ = true;
            local_has_dense_algo_ = cache_->has_dense_algo;
            if (local_has_dense_algo_) local_dense_algo_ = cache_->dense_algo;
            return;
        }

        auto p = describe(probe_m, probe_n, probe_k, probe_ldk, probe_ldc);
        PrefGuard pref;
        check(hipblasLtMatmulPreferenceCreate(&pref.p));
        check(hipblasLtMatmulPreferenceSetAttribute(
            pref.p, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &probe_ws_bytes, sizeof(probe_ws_bytes)));
        hipblasLtMatmulHeuristicResult_t candidates[max_heuristic_candidates]{};
        int count = 0;
        const auto status = hipblasLtMatmulAlgoGetHeuristic(
            handle, p->op, p->a, p->b, p->c, p->c, pref.p, max_heuristic_candidates, candidates, &count);
        if (status != HIPBLAS_STATUS_SUCCESS || count <= 0) {
            std::lock_guard<std::mutex> lock(cache_->mu);
            cache_->dense_algo_probed = true;
            dense_algo_known_ = true;
            local_has_dense_algo_ = cache_->has_dense_algo;
            if (local_has_dense_algo_) local_dense_algo_ = cache_->dense_algo;
            return;
        }

        auto* base = static_cast<unsigned char*>(scratch);
        const void* A = base + a_off;
        const void* B = base + b_off;
        float* C = reinterpret_cast<float*>(base + c_off);
        void* ws = base + workspace_bytes - probe_ws_bytes;
        hip_check(hipMemsetAsync(base, 0, clear_bytes, stream));

        EventGuard begin, end;
        hip_check(hipEventCreate(&begin.e));
        hip_check(hipEventCreate(&end.e));

        const float one = 1.f, zero = 0.f;
        float fastest = std::numeric_limits<float>::infinity();
        int best = -1;
        for (int i = 0; i < count; ++i) {
            if (candidates[i].state != HIPBLAS_STATUS_SUCCESS ||
                candidates[i].workspaceSize > probe_ws_bytes)
                continue;
            size_t required = candidates[i].workspaceSize;
            if (!algo_supports_modes(*p, candidates[i].algo, probe_ws_bytes, required))
                continue;
            auto run_cand = [&]() {
                return hipblasLtMatmul(handle, p->op, &one, A, p->a, B, p->b, &zero,
                                       C, p->c, C, p->c, &candidates[i].algo, ws, probe_ws_bytes, stream);
            };
            if (run_cand() != HIPBLAS_STATUS_SUCCESS) continue;
            hip_check(hipEventRecord(begin.e, stream));
            bool ok = true;
            for (int trial = 0; trial < 2; ++trial) {
                if (run_cand() != HIPBLAS_STATUS_SUCCESS) { ok = false; break; }
            }
            if (!ok) {
                (void)hipStreamSynchronize(stream);
                continue;
            }
            hip_check(hipEventRecord(end.e, stream));
            hip_check(hipEventSynchronize(end.e));
            float elapsed = 0.f;
            hip_check(hipEventElapsedTime(&elapsed, begin.e, end.e));
            if (elapsed < fastest) {
                fastest = elapsed;
                best = i;
            }
        }
        hip_check(hipStreamSynchronize(stream));

        {
            std::lock_guard<std::mutex> lock(cache_->mu);
            if (!cache_->dense_algo_probed) {
                cache_->dense_algo_probed = true;
                if (best >= 0) {
                    cache_->dense_algo = candidates[best].algo;
                    cache_->has_dense_algo = true;
                }
            }
            local_has_dense_algo_ = cache_->has_dense_algo;
            if (local_has_dense_algo_) local_dense_algo_ = cache_->dense_algo;
            dense_algo_known_ = true;
        }
#ifdef G4_DENSE_AB_HARNESS
        std::cerr << "dense_algo_probe candidates=" << count << " best=" << best
                  << " ms=" << (best >= 0 ? fastest / 2.f : -1.f) << '\n';
#endif
    }

    LtPlan* dense_plan(int M, int N, int K, int ldk, size_t bytes) {
        const auto key = LtDenseKey{M, N, K, ldk, bytes};
        if (auto it = local_dense_plans_.find(key); it != local_dense_plans_.end())
            return it->second;

        bool has_dense = false;
        hipblasLtMatmulAlgo_t canonical{};
        {
            std::lock_guard<std::mutex> lock(cache_->mu);
            if (auto found = cache_->dense_plans.find(key); found != cache_->dense_plans.end()) {
                LtPlan* ptr = found->second.get();
                local_dense_plans_.emplace(key, ptr);
                return ptr;
            }
            if (cache_->dense_algo_probed) {
                local_has_dense_algo_ = cache_->has_dense_algo;
                if (local_has_dense_algo_) local_dense_algo_ = cache_->dense_algo;
                dense_algo_known_ = true;
            }
            has_dense = cache_->has_dense_algo;
            if (has_dense) canonical = cache_->dense_algo;
        }

        auto p = describe(M, N, K, ldk, M);
        size_t required = 0;
        if (has_dense && algo_supports_modes(*p, canonical, bytes, required)) {
            p->algo = canonical;
            p->workspace = required;
        } else {
            bool matched = false;
            PrefGuard pref;
            if (hipblasLtMatmulPreferenceCreate(&pref.p) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulPreferenceSetAttribute(
                    pref.p, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)) == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulHeuristicResult_t candidates[max_heuristic_candidates]{};
                int count = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(
                        handle, p->op, p->a, p->b, p->c, p->c, pref.p,
                        max_heuristic_candidates, candidates, &count) == HIPBLAS_STATUS_SUCCESS) {
                    for (int i = 0; i < count; ++i) {
                        if (candidates[i].state != HIPBLAS_STATUS_SUCCESS ||
                            candidates[i].workspaceSize > bytes)
                            continue;
                        size_t req = candidates[i].workspaceSize;
                        if (algo_supports_modes(*p, candidates[i].algo, bytes, req)) {
                            p->algo = candidates[i].algo;
                            p->workspace = std::max(candidates[i].workspaceSize, req);
                            matched = true;
                            break;
                        }
                    }
                }
            }
            if (!matched) p.reset();
        }
#ifdef G4_DENSE_AB_HARNESS
        std::cerr << "dense_plan M=" << M << " N=" << N << " K=" << K << " ldk=" << ldk
                  << " available=" << bool(p) << " arena_blas_bytes=" << bytes
                  << " required_blas_bytes=" << (p ? p->workspace : 0) << '\n';
#endif
        LtPlan* ptr = nullptr;
        {
            std::lock_guard<std::mutex> lock(cache_->mu);
            auto [it, inserted] = cache_->dense_plans.emplace(key, std::move(p));
            ptr = it->second.get();
        }
        local_dense_plans_.emplace(key, ptr);
        return ptr;
    }

    LtPlan& get(int M, int N, int K, int ldk, int ldc, const void* A, const void* B, float* C,
                void* scratch, size_t bytes, hipStream_t stream) {
        const auto key = LtShape{M, N, K, ldk, ldc};
        if (auto it = local_plans_.find(key); it != local_plans_.end())
            return *it->second;

        bool has_dense = false;
        hipblasLtMatmulAlgo_t canonical{};
        {
            std::lock_guard<std::mutex> lock(cache_->mu);
            if (auto found = cache_->plans.find(key); found != cache_->plans.end()) {
                LtPlan* ptr = found->second.get();
                local_plans_.emplace(key, ptr);
                return *ptr;
            }
            if (cache_->dense_algo_probed) {
                local_has_dense_algo_ = cache_->has_dense_algo;
                if (local_has_dense_algo_) local_dense_algo_ = cache_->dense_algo;
                dense_algo_known_ = true;
            }
            has_dense = cache_->has_dense_algo;
            if (has_dense) canonical = cache_->dense_algo;
        }

        auto p = describe(M, N, K, ldk, ldc);
        size_t canonical_required = 0;
        if (has_dense && algo_supports_modes(*p, canonical, bytes, canonical_required)) {
            p->algo = canonical;
            p->workspace = canonical_required;
            LtPlan* ptr = nullptr;
            {
                std::lock_guard<std::mutex> lock(cache_->mu);
                auto [it, inserted] = cache_->plans.emplace(key, std::move(p));
                ptr = it->second.get();
            }
            local_plans_.emplace(key, ptr);
            return *ptr;
        }

        PrefGuard pref;
        check(hipblasLtMatmulPreferenceCreate(&pref.p));
        check(hipblasLtMatmulPreferenceSetAttribute(
            pref.p, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
        hipblasLtMatmulHeuristicResult_t candidates[max_heuristic_candidates]{};
        int count = 0;
        check(hipblasLtMatmulAlgoGetHeuristic(
            handle, p->op, p->a, p->b, p->c, p->c, pref.p, max_heuristic_candidates, candidates, &count));
        if (!count) throw std::runtime_error("hipBLASLt no candidate");

        float fastest = std::numeric_limits<float>::infinity();
        int best = -1;
        size_t best_workspace = 0;
        const float one = 1.f, zero = 0.f;
        EventGuard begin, end;
        hip_check(hipEventCreate(&begin.e));
        hip_check(hipEventCreate(&end.e));
        for (int i = 0; i < count; ++i) {
            if (candidates[i].state != HIPBLAS_STATUS_SUCCESS || candidates[i].workspaceSize > bytes)
                continue;
            size_t required = candidates[i].workspaceSize;
            if (!algo_supports_modes(*p, candidates[i].algo, bytes, required))
                continue;
            auto run_cand = [&]() {
                return hipblasLtMatmul(handle, p->op, &one, A, p->a, B, p->b, &zero,
                                       C, p->c, C, p->c, &candidates[i].algo, scratch, bytes, stream);
            };
            if (run_cand() != HIPBLAS_STATUS_SUCCESS) continue;
            hip_check(hipEventRecord(begin.e, stream));
            bool ok = true;
            for (int trial = 0; trial < 2; ++trial) {
                if (run_cand() != HIPBLAS_STATUS_SUCCESS) { ok = false; break; }
            }
            if (!ok) {
                (void)hipStreamSynchronize(stream);
                continue;
            }
            hip_check(hipEventRecord(end.e, stream));
            hip_check(hipEventSynchronize(end.e));
            float elapsed = 0.f;
            hip_check(hipEventElapsedTime(&elapsed, begin.e, end.e));
            if (elapsed < fastest) {
                fastest = elapsed;
                best = i;
                best_workspace = std::max(candidates[i].workspaceSize, required);
            }
        }
        if (best < 0) throw std::runtime_error("hipBLASLt tuning failed");
        p->algo = candidates[best].algo;
        p->workspace = best_workspace;
        std::cerr << "hipBLASLt tuned M=" << M << " N=" << N << " K=" << K << " ldk=" << ldk
                  << " candidates=" << count << " best=" << best
                  << " milliseconds=" << fastest / 2.f << '\n';
        LtPlan* ptr = nullptr;
        {
            std::lock_guard<std::mutex> lock(cache_->mu);
            auto [it, inserted] = cache_->plans.emplace(key, std::move(p));
            ptr = it->second.get();
        }
        local_plans_.emplace(key, ptr);
        return *ptr;
    }

    void prebuild_dense_shapes(size_t n) {
        auto prebuild = [&](size_t M, size_t N, size_t K, size_t lt_bytes) {
            const size_t main_k = k_slice_step(K);
            const size_t tail_k = K > main_k ? K % main_k : 0;
            (void)dense_plan(int(M), int(N), int(main_k), int(K), lt_bytes);
            if (tail_k) (void)dense_plan(int(M), int(N), int(tail_k), int(K), lt_bytes);
            if (!skip_lo_ && K > main_k) (void)dense_plan(int(M), int(N), int(K), int(K), lt_bytes);
        };
        for (size_t m : {size_t(1024), size_t(2048), size_t(2112), size_t(4096)})
            prebuild(m, n, 2816, blas_bytes);
        prebuild(8192, n, 2816, full_tile_blas_bytes);
        for (size_t m : {size_t(2048), size_t(2112)})
            prebuild(m, n, 2816, full_tile_blas_bytes);
        prebuild(2816, n, 2112, blas_bytes);
        prebuild(2816, n, 4096, blas_bytes);
        prebuild(2816, n, 8192, full_tile_blas_bytes);
    }

    void run(LtPlan& p, const void* A, const void* B, float* C, float alpha, float beta,
             void* scratch, size_t bytes, hipStream_t stream) {
        check(hipblasLtMatmul(handle, p.op, &alpha, A, p.a, B, p.b, &beta,
                              C, p.c, C, p.c, &p.algo, scratch, bytes, stream));
    }

    void run_split_k_hi_and_lo(LtPlan& main_plan, LtPlan& tail_plan, LtPlan& lo_plan,
                               const uint16_t* weights, const uint16_t* hi, const uint16_t* lo,
                               float* output, size_t K, void* scratch, size_t bytes, hipStream_t stream) {
        const float one = 1.f, zero = 0.f, correction = 1.f / 256.f;
        const size_t step = k_slice_step(K);
        for (size_t k0 = 0; k0 < K; k0 += step) {
            const size_t k_len = std::min(step, K - k0);
            LtPlan& plan = (k_len == step || K <= step) ? main_plan : tail_plan;
            run(plan, weights + k0, hi + k0, output, one, k0 ? one : zero, scratch, bytes, stream);
        }
        if (!skip_lo_) {
            // The residual low half is scaled by 1/256 (|X_lo/256| <= 2^-11 |X_hi|),
            // so full-K WMMA RTZ drift on lo contributes < 5e-9 (<< 1 FP32 ULP).
            run(lo_plan, weights, lo, output, correction, one, scratch, bytes, stream);
        }
    }

    LtPlan* cached_plan(int M, int N, int K, int ldk, int ldc) {
        const auto key = LtShape{M, N, K, ldk, ldc};
        if (auto it = local_plans_.find(key); it != local_plans_.end())
            return it->second;
        std::lock_guard<std::mutex> lock(cache_->mu);
        auto found = cache_->plans.find(key);
        if (found == cache_->plans.end()) return nullptr;
        LtPlan* ptr = found->second.get();
        local_plans_.emplace(key, ptr);
        return ptr;
    }
};

Q4Blas::Q4Blas(size_t target_tile_rows, void* external_workspace, size_t external_workspace_bytes,
               void* shared_lt_handle, bool skip_warmup)
    : owns_scratch_(external_workspace == nullptr), skip_warmup_(skip_warmup), target_rows_(target_tile_rows) {
    if (!target_rows_) throw std::invalid_argument("Q4Blas zero target rows");
    if (external_workspace) {
        if ((reinterpret_cast<uintptr_t>(external_workspace) % 256) != 0 ||
            external_workspace_bytes < workspace_bytes)
            throw std::invalid_argument("Q4Blas invalid external workspace");
    }
    hip_check(hipGetDevice(&device_));
    try {
        if (external_workspace) {
            scratch_ = external_workspace;
        } else {
            hip_check(hipMalloc(&scratch_, workspace_bytes));
        }
        lt_ = std::make_unique<LtState>(static_cast<hipblasLtHandle_t>(shared_lt_handle));
        if (target_rows_ == 4096) {
            if (!skip_warmup_ && !lt_->dense_algo_probed()) {
                lt_->discover_dense_algo(scratch_, workspace_bytes, lt_->pair_stream().stream);
            }
            if (lt_->has_dense_algo()) {
                lt_->prebuild_dense_shapes(512);
                if (!skip_warmup_) {
                    auto& queue = lt_->pair_stream();
                    if (auto* warm = lt_->dense_plan(1024, 512, int(lt_->k_slice_step(2816)), 2816, blas_bytes)) {
                        auto* base = static_cast<unsigned char*>(scratch_);
                        hip_check(hipMemsetAsync(base, 0, 12ull << 20, queue.stream));
                        auto* warm_status = reinterpret_cast<uint32_t*>(base + (11ull << 20));
                        split_blas_input(reinterpret_cast<const float*>(base), base + 1024, base + 2048, 32, warm_status, queue.stream);
                        cast_blas_input_half(reinterpret_cast<const float*>(base), base + 1024, 32, warm_status, queue.stream);
                        dequant_q4_half_pairs(base, base + 4096, 32, warm_status, queue.stream);
                        dequant_q4_half_pair_group(base, base + 64, base + 8192, 32, warm_status, queue.stream);
                        lt_->run(*warm, base, base + (6ull << 20), reinterpret_cast<float*>(base + (9ull << 20)),
                                 1.f, 0.f, base + tile_bytes, blas_bytes, queue.stream);
                        hip_check(hipStreamSynchronize(queue.stream));
                    }
                }
            }
        }
    } catch (...) {
        lt_.reset();
        if (handle_) (void)rocblas_destroy_handle(handle_);
        if (owns_scratch_ && scratch_) (void)hipFree(scratch_);
        throw;
    }
}
Q4Blas::~Q4Blas() noexcept {
    lt_.reset();
    if (handle_) (void)rocblas_destroy_handle(handle_);
    if (owns_scratch_ && scratch_) (void)hipFree(scratch_);
}
void* Q4Blas::lt_handle() const noexcept {
    return lt_ ? static_cast<void*>(lt_->handle) : nullptr;
}
void Q4Blas::ensure_dense_algo(hipStream_t stream) {
    if (!lt_ || !lt_->handle || target_rows_ != 4096 || lt_->dense_algo_probed()) return;
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone)
        return;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device != device_) return;
    if (bound_ && stream_ != stream) hip_check(hipStreamSynchronize(stream_));
    hip_check(hipStreamSynchronize(stream));
    lt_->discover_dense_algo(scratch_, workspace_bytes, lt_->pair_stream().stream);
}
void Q4Blas::ensure_rocblas() {
    if (handle_) return;
    blas_check(rocblas_create_handle(&handle_));
    try {
        blas_check(rocblas_set_workspace(handle_, static_cast<unsigned char*>(scratch_) + tile_bytes, blas_bytes));
        blas_check(rocblas_set_pointer_mode(handle_, rocblas_pointer_mode_host));
        blas_check(rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed));
        blas_check(rocblas_set_math_mode(handle_, rocblas_default_math));
        if (bound_) blas_check(rocblas_set_stream(handle_, stream_));
    } catch (...) {
        (void)rocblas_destroy_handle(handle_);
        handle_ = nullptr;
        throw;
    }
}
void Q4Blas::set_fast_mode(bool single_k, bool skip_lo) {
    if (!lt_) return;
    lt_->skip_lo_ = skip_lo;
    lt_->fast_1024_ = single_k;
    const bool has_k_env = std::getenv("G4_BLAS_K_SLICE") && *std::getenv("G4_BLAS_K_SLICE");
    const bool has_kl_env = std::getenv("G4_BLAS_K_SLICE_LARGE") && *std::getenv("G4_BLAS_K_SLICE_LARGE");
    if (single_k) {
        if (!has_k_env) lt_->max_k_slice_ = 8192;
        if (!has_kl_env) lt_->max_k_slice_large_ = lt_->max_k_slice_;
        if (target_rows_ == 4096) {
            if (!skip_warmup_ && !lt_->dense_algo_probed()) {
                lt_->discover_dense_algo(scratch_, workspace_bytes, lt_->pair_stream().stream);
            }
            if (lt_->has_dense_algo()) {
                for (size_t n : {size_t(128), size_t(512), size_t(1024)})
                    lt_->prebuild_dense_shapes(n);
                if (!skip_warmup_) {
                    if (auto* warm = lt_->dense_plan(1024, 1024, int(lt_->k_slice_step(2816)), 2816, blas_bytes)) {
                        auto& queue = lt_->pair_stream();
                        auto* base = static_cast<unsigned char*>(scratch_);
                        hip_check(hipMemsetAsync(base, 0, 12ull << 20, queue.stream));
                        lt_->run(*warm, base, base + (6ull << 20), reinterpret_cast<float*>(base + (12ull << 20)),
                                 1.f, 0.f, base + tile_bytes, blas_bytes, queue.stream);
                        hip_check(hipStreamSynchronize(queue.stream));
                    }
                }
            }
        }
    } else {
        lt_->max_k_slice_ = LtState::parse_k_slice_env("G4_BLAS_K_SLICE", LtState::default_max_k_slice);
        lt_->max_k_slice_large_ = LtState::parse_k_slice_env("G4_BLAS_K_SLICE_LARGE", lt_->max_k_slice_);
    }
}
void Q4Blas::bind_half_stream(hipStream_t stream) {
    if (bound_ && stream != stream_) throw std::invalid_argument("Q4Blas stream lifetime violation");
    int device; hip_check(hipGetDevice(&device));
    if (device != device_) throw std::invalid_argument("Q4Blas device changed");
    hipStreamCaptureStatus capture; hip_check(hipStreamIsCapturing(stream, &capture));
    if (capture != hipStreamCaptureStatusNone) throw std::invalid_argument("Q4Blas capture unsupported");
    if (handle_) blas_check(rocblas_set_stream(handle_, stream));
    stream_ = stream; bound_ = true;
}
void Q4Blas::enqueue_half(const void* w, const float* x, float* y, size_t N, size_t M, size_t K,
                          uint32_t* status, hipStream_t stream) {
    if (!w || !x || !y || !status || !N || N > 512 || !M || M > 262144 || !K || K > 8192 || K % 32)
        throw std::invalid_argument("Q4Blas half invalid dimensions");
    if (uintptr_t(x) % alignof(float) || uintptr_t(y) % alignof(float) || uintptr_t(status) % alignof(uint32_t))
        throw std::invalid_argument("Q4Blas half misaligned pointer");
    const size_t wb = product(product(M, K / 32), 18), xb = product(product(N, K), sizeof(float));
    const size_t yb = product(product(N, M), sizeof(float));
    (void)end(w, wb); (void)end(x, xb); (void)end(y, yb); (void)end(status, sizeof(uint32_t));
    if (overlaps(w, wb, x, xb) || overlaps(w, wb, y, yb) || overlaps(x, xb, y, yb) ||
        overlaps(status, 4, w, wb) || overlaps(status, 4, x, xb) || overlaps(status, 4, y, yb))
        throw std::invalid_argument("Q4Blas half overlapping buffers");
    bind_half_stream(stream);
    if (target_rows_ == 4096) ensure_dense_algo(stream);
    auto* base = static_cast<unsigned char*>(scratch_);
    constexpr size_t legacy_half_panel_bytes = 8ull << 20;
    constexpr size_t legacy_input_bytes = 2 * legacy_half_panel_bytes;
    const size_t baseline_rows = std::min({target_rows_, (tile_bytes - legacy_input_bytes) / (K * 2), M});
    const size_t main_k = lt_->k_slice_step(K);
    const size_t tail_k = K > main_k ? K % main_k : 0;
    bool dense_fast = lt_ && lt_->handle && lt_->has_dense_algo() &&
                      target_rows_ == 4096 && N >= 128 && N <= 512;
#ifdef G4_DENSE_AB_HARNESS
    if (const auto* mode = std::getenv("G4_DENSE_AB"); mode && std::string_view(mode) == "baseline")
        dense_fast = false;
#endif
    if (dense_fast) {
        // Use the discovered canonical dense algorithm directly on cold and warm
        // chunks whenever the full-width tile fits in the existing arena,
        // avoiding per-shape autotuning syncs and multi-tile weight passes.
        constexpr size_t full_tile_blas_bytes = LtState::full_tile_blas_bytes;
        const size_t input_bytes = product(product(N, K), sizeof(uint16_t));
        const size_t weight_bytes = product(product(M, K), sizeof(uint16_t));
        const size_t two_inputs = product(2, input_bytes);
        if (two_inputs <= workspace_bytes - full_tile_blas_bytes &&
            weight_bytes <= workspace_bytes - full_tile_blas_bytes - two_inputs) {
            const size_t lt_bytes = (two_inputs + weight_bytes <= workspace_bytes - blas_bytes)
                ? blas_bytes : full_tile_blas_bytes;
            auto* main_plan = lt_->dense_plan(int(M), int(N), int(main_k), int(K), lt_bytes);
            auto* tail_plan = tail_k ? lt_->dense_plan(int(M), int(N), int(tail_k), int(K), lt_bytes) : main_plan;
            auto* lo_plan = (lt_->skip_lo_ || K <= main_k) ? main_plan : lt_->dense_plan(int(M), int(N), int(K), int(K), lt_bytes);
            if (main_plan && tail_plan && lo_plan) {
                auto* lo = base + input_bytes;
                auto* tile = lo + input_bytes;
                auto* lt_scratch = base + workspace_bytes - lt_bytes;
                if (lt_->skip_lo_) cast_blas_input_half(x, base, N * K, status, stream);
                else split_blas_input(x, base, lo, N * K, status, stream);
                dequant_q4_half_pairs(w, tile, M * K, status, stream, lt_->fast_1024_);
                lt_->run_split_k_hi_and_lo(*main_plan, *tail_plan, *lo_plan,
                    reinterpret_cast<const uint16_t*>(tile),
                    reinterpret_cast<const uint16_t*>(base),
                    reinterpret_cast<const uint16_t*>(lo),
                    y, K, lt_scratch, lt_bytes, stream);
                return;
            }
        }
    }
    auto* lo = base + legacy_half_panel_bytes;
    auto* tile = base + legacy_input_bytes;
    auto* lt_scratch = base + tile_bytes;
    if (lt_->skip_lo_) cast_blas_input_half(x, base, N * K, status, stream);
    else split_blas_input(x, base, lo, N * K, status, stream);
    for (size_t first = 0; first < M; first += baseline_rows) {
        const size_t count = std::min(baseline_rows, M - first);
        if (dense_fast)
            dequant_q4_half_pairs(static_cast<const unsigned char*>(w) + first * (K / 32) * 18,
                                  tile, count * K, status, stream, lt_->fast_1024_);
        else
            dequant_q4_half(static_cast<const unsigned char*>(w) + first * (K / 32) * 18,
                            tile, count * K, status, stream, lt_->fast_1024_);
        const auto* w_half = reinterpret_cast<const uint16_t*>(tile);
        const auto* hi_half = reinterpret_cast<const uint16_t*>(base);
        const auto* lo_half = reinterpret_cast<const uint16_t*>(lo);
        // Resolve/tune all needed plans before writing to y+first so cold-cache
        // autotuning (beta=0) never overwrites partial K-slice sums.
        auto& main_plan = lt_->get(int(count), int(N), int(main_k), int(K), int(M),
                                   w_half, hi_half, y + first, lt_scratch, blas_bytes, stream);
        auto& tail_plan = tail_k
            ? lt_->get(int(count), int(N), int(tail_k), int(K), int(M),
                       w_half + (K - tail_k), hi_half + (K - tail_k), y + first, lt_scratch, blas_bytes, stream)
            : main_plan;
        auto& lo_plan = (lt_->skip_lo_ || K <= main_k)
            ? main_plan
            : lt_->get(int(count), int(N), int(K), int(K), int(M),
                       w_half, lo_half, y + first, lt_scratch, blas_bytes, stream);
        lt_->run_split_k_hi_and_lo(main_plan, tail_plan, lo_plan,
            w_half, hi_half, lo_half, y + first, K, lt_scratch, blas_bytes, stream);
    }
}
bool Q4Blas::try_enqueue_half_batch(const void* w, const float* x, float* y, size_t N, size_t M, size_t K,
                                    uint32_t* status, hipStream_t stream) {
    constexpr size_t tokens = 512;
    if (!lt_ || !lt_->handle || target_rows_ != 4096 || N < 128 || N > 1280 ||
        !M || M > 262144 || !K || K > 8192 || (K % 32) != 0)
        return false;
    ensure_dense_algo(stream);
    if (!lt_->has_dense_algo())
        return false;

    constexpr size_t full_tile_blas_bytes = LtState::full_tile_blas_bytes;
    const size_t weight_bytes = product(product(M, K), sizeof(uint16_t));
    const size_t single_hi_bytes = product(product(N, K), sizeof(uint16_t));
    const size_t single_in_bytes = lt_->skip_lo_ ? single_hi_bytes : product(2, single_hi_bytes);
    const bool single_shot = (lt_->fast_1024_ || N <= tokens) &&
        single_in_bytes <= workspace_bytes - full_tile_blas_bytes &&
        weight_bytes <= workspace_bytes - full_tile_blas_bytes - single_in_bytes;
    const size_t call_n = single_shot ? N : tokens;
    const size_t sub_hi_bytes = product(product(call_n, K), sizeof(uint16_t));
    const size_t input_bytes = single_shot
        ? single_in_bytes
        : (lt_->skip_lo_ ? sub_hi_bytes : product(2, sub_hi_bytes));
    if (input_bytes > workspace_bytes - full_tile_blas_bytes ||
        weight_bytes > workspace_bytes - full_tile_blas_bytes - input_bytes)
        return false;
    const size_t lt_bytes = (input_bytes + weight_bytes <= workspace_bytes - blas_bytes)
        ? blas_bytes : full_tile_blas_bytes;

    const size_t main_k = lt_->k_slice_step(K);
    const size_t tail_k = K > main_k ? K % main_k : 0;
    auto fetch_n = [&](size_t n_rows, size_t k_len) {
        if (auto* p = lt_->dense_plan(int(M), int(n_rows), int(k_len), int(K), lt_bytes)) return p;
        return lt_->cached_plan(int(M), int(n_rows), int(k_len), int(K), int(M));
    };
    auto* main_plan = fetch_n(call_n, main_k);
    auto* tail_plan = tail_k ? fetch_n(call_n, tail_k) : main_plan;
    auto* lo_plan = (lt_->skip_lo_ || K <= main_k) ? main_plan : fetch_n(call_n, K);
    if (!main_plan || !tail_plan || !lo_plan ||
        main_plan->workspace > lt_bytes || tail_plan->workspace > lt_bytes || lo_plan->workspace > lt_bytes)
        return false;

    const size_t rem_n = single_shot ? 0 : (N % call_n);
    auto* rem_main = main_plan;
    auto* rem_tail = tail_plan;
    auto* rem_lo = lo_plan;
    if (rem_n > 0) {
        rem_main = fetch_n(rem_n, main_k);
        rem_tail = tail_k ? fetch_n(rem_n, tail_k) : rem_main;
        rem_lo = (lt_->skip_lo_ || K <= main_k) ? rem_main : fetch_n(rem_n, K);
        if (!rem_main || !rem_tail || !rem_lo ||
            rem_main->workspace > lt_bytes || rem_tail->workspace > lt_bytes || rem_lo->workspace > lt_bytes)
            return false;
    }

    if (!w || !x || !y || !status || uintptr_t(y) % alignof(float) ||
        uintptr_t(x) % alignof(float) || uintptr_t(status) % alignof(uint32_t))
        throw std::invalid_argument("Q4Blas invalid batched pointers");
    const size_t wb = product(product(M, K / 32), 18);
    const size_t xb = product(product(N, K), sizeof(float));
    const size_t yb = product(product(N, M), sizeof(float));
    (void)end(w, wb); (void)end(x, xb); (void)end(y, yb); (void)end(status, sizeof(uint32_t));
    if (overlaps(w, wb, x, xb) || overlaps(w, wb, y, yb) || overlaps(x, xb, y, yb) ||
        overlaps(status, 4, w, wb) || overlaps(status, 4, x, xb) || overlaps(status, 4, y, yb))
        throw std::invalid_argument("Q4Blas overlapping batched buffers");

    bind_half_stream(stream);
    auto* base = static_cast<unsigned char*>(scratch_);
    auto* lo = base + (single_shot ? single_hi_bytes : sub_hi_bytes);
    auto* weights = base + input_bytes;
    auto* lt_scratch = base + workspace_bytes - lt_bytes;
    dequant_q4_half_pairs(w, weights, M * K, status, stream, lt_->fast_1024_);
    for (size_t t = 0; t < N; t += call_n) {
        const size_t cur_n = std::min(call_n, N - t);
        const bool is_rem = (cur_n != call_n);
        auto* out = y + t * M;
        if (lt_->skip_lo_) cast_blas_input_half(x + t * K, base, cur_n * K, status, stream);
        else split_blas_input(x + t * K, base, lo, cur_n * K, status, stream);
        lt_->run_split_k_hi_and_lo(
            is_rem ? *rem_main : *main_plan,
            is_rem ? *rem_tail : *tail_plan,
            is_rem ? *rem_lo : *lo_plan,
            reinterpret_cast<const uint16_t*>(weights),
            reinterpret_cast<const uint16_t*>(base),
            reinterpret_cast<const uint16_t*>(lo),
            out, K, lt_scratch, lt_bytes, stream);
    }
    return true;
}
bool Q4Blas::try_enqueue_half_1024(const void* w, const float* x, float* y, size_t M, size_t K,
                                   uint32_t* status, hipStream_t stream) {
    return try_enqueue_half_batch(w, x, y, 1024, M, K, status, stream);
}
bool Q4Blas::try_enqueue_half_pair(const void* first, const void* second, const float* x, float* y,
                                   size_t output_stride, size_t N, size_t M, size_t K,
                                   uint32_t* status, hipStream_t stream) {
    constexpr size_t tokens = 512;
    if (!lt_ || !lt_->handle || target_rows_ != 4096 || N < 128 ||
        (lt_->fast_1024_ ? (N > 1280) : (N > tokens && N != 2 * tokens)) ||
        !M || M > 262144 || !K || K > 8192 || (K % 32) != 0)
        return false;
    ensure_dense_algo(stream);
    if (!lt_->has_dense_algo())
        return false;

    constexpr size_t library_bytes = LtState::full_tile_blas_bytes;
    const size_t hi_bytes = product(product(N, K), sizeof(uint16_t));
    const size_t input_bytes = lt_->skip_lo_ ? hi_bytes : product(2, hi_bytes);
    const size_t weights_bytes = product(product(2, M), product(K, sizeof(uint16_t)));
    if (input_bytes > workspace_bytes - 2 * library_bytes ||
        weights_bytes > workspace_bytes - 2 * library_bytes - input_bytes)
        return false;

    const size_t chunk_n = (lt_->fast_1024_ || N <= tokens) ? N : tokens;
    const size_t main_k = lt_->k_slice_step(K);
    const size_t tail_k = K > main_k ? K % main_k : 0;
    auto fetch = [&](size_t k_len) {
        if (auto* p = lt_->dense_plan(int(M), int(chunk_n), int(k_len), int(K), library_bytes)) return p;
        return lt_->cached_plan(int(M), int(chunk_n), int(k_len), int(K), int(M));
    };
    auto* main_plan = fetch(main_k);
    auto* tail_plan = tail_k ? fetch(tail_k) : main_plan;
    auto* lo_plan = (lt_->skip_lo_ || K <= main_k) ? main_plan : fetch(K);
    if (!main_plan || !tail_plan || !lo_plan ||
        main_plan->workspace > library_bytes || tail_plan->workspace > library_bytes ||
        lo_plan->workspace > library_bytes)
        return false;

    if (!first || !second || !x || !y || !status || uintptr_t(y) % alignof(float) ||
        uintptr_t(x) % alignof(float) || uintptr_t(status) % alignof(uint32_t))
        throw std::invalid_argument("Q4Blas invalid pair pointers");
    if (output_stride < N * M || output_stride > 1280 * M)
        throw std::invalid_argument("Q4Blas invalid pair output stride");
    const size_t wb = product(product(M, K / 32), 18);
    const size_t xb = product(product(N, K), sizeof(float));
    const size_t yb = product(output_stride + product(N, M), sizeof(float));
    (void)end(first, wb); (void)end(second, wb); (void)end(x, xb); (void)end(y, yb); (void)end(status, sizeof(uint32_t));
    if (overlaps(y, yb, first, wb) || overlaps(y, yb, second, wb) || overlaps(y, yb, x, xb) ||
        overlaps(status, 4, y, yb) || overlaps(status, 4, x, xb) ||
        overlaps(status, 4, first, wb) || overlaps(status, 4, second, wb))
        throw std::invalid_argument("Q4Blas overlapping pair buffers");

    // The two GEMM chains share inputs and write disjoint output planes.
    // Keep their workspaces disjoint without growing the device arena.
    bind_half_stream(stream);
    auto& queue = lt_->pair_stream();
    auto* hi = static_cast<uint16_t*>(scratch_);
    auto* lo = lt_->skip_lo_ ? hi : hi + N * K;
    auto* w0 = lt_->skip_lo_ ? hi + N * K : lo + N * K;
    auto* w1 = w0 + M * K;
    auto* compute_scratch = static_cast<unsigned char*>(scratch_) + workspace_bytes - library_bytes;
    auto* auxiliary_scratch = compute_scratch - library_bytes;
    if (lt_->skip_lo_) cast_blas_input_half(x, hi, N * K, status, stream);
    else split_blas_input(x, hi, lo, N * K, status, stream);
    dequant_q4_half_pair_group(first, second, w0, M * K, status, stream, lt_->fast_1024_);
    try {
        hip_check(hipEventRecord(queue.ready, stream));
        hip_check(hipStreamWaitEvent(queue.stream, queue.ready, 0));
        for (size_t t = 0; t < N; t += chunk_n) {
            auto* y0 = y + t * M;
            auto* y1 = y0 + output_stride;
            for (size_t k0 = 0; k0 < K; k0 += main_k) {
                const size_t k_len = std::min(main_k, K - k0);
                auto& plan = (k_len == main_k || K <= main_k) ? *main_plan : *tail_plan;
                const float beta = k0 ? 1.f : 0.f;
                lt_->run(plan, w0 + k0, hi + t * K + k0, y0, 1.f, beta, compute_scratch, library_bytes, stream);
                lt_->run(plan, w1 + k0, hi + t * K + k0, y1, 1.f, beta, auxiliary_scratch, library_bytes, queue.stream);
            }
            if (!lt_->skip_lo_) {
                lt_->run(*lo_plan, w0, lo + t * K, y0, 1.f / 256.f, 1.f, compute_scratch, library_bytes, stream);
                lt_->run(*lo_plan, w1, lo + t * K, y1, 1.f / 256.f, 1.f, auxiliary_scratch, library_bytes, queue.stream);
            }
        }
        hip_check(hipEventRecord(queue.done, queue.stream));
        hip_check(hipStreamWaitEvent(stream, queue.done, 0));
    } catch (...) {
        (void)hipStreamSynchronize(queue.stream);
        throw;
    }
    return true;
}
void Q4Blas::enqueue_ordered(const void* w, const float* x, float* y,
                             int tokens, int rows, int cols, hipStream_t stream,
                             uint32_t* device_status) {
    if (!w || !x || !y || tokens < 1 || tokens > 1024 || rows <= 0 || cols <= 0 || cols % 32)
        throw std::invalid_argument("Invalid ordered FP32 prefill dimensions");
    const size_t wb = size_t(rows) * (cols / 32) * 18;
    const size_t xb = size_t(tokens) * cols * sizeof(float), yb = size_t(tokens) * rows * sizeof(float);
    if (uintptr_t(x) % alignof(float) || uintptr_t(y) % alignof(float) ||
        (device_status && uintptr_t(device_status) % alignof(uint32_t)) ||
        overlaps(w, wb, x, xb) || overlaps(w, wb, y, yb) || overlaps(x, xb, y, yb) ||
        (device_status && (overlaps(device_status, 4, w, wb) || overlaps(device_status, 4, x, xb) || overlaps(device_status, 4, y, yb))))
        throw std::invalid_argument("Invalid ordered FP32 prefill buffers");
    bind_half_stream(stream);
    // Native ordered_q4_gemm preserves exact 0-bit cyclic panel accumulation
    // order across all ROCm versions without solution-index or revision locks.
    ordered_q4_gemm(w, x, y, tokens, rows, cols, device_status, stream);
}
void Q4Blas::enqueue(const void* w, const float* x, float* y,
                     size_t N, size_t M, size_t K, hipStream_t stream) {
    constexpr size_t limit = std::numeric_limits<rocblas_int>::max();
    if (!w || !x || !y || !N || !M || !K || K % 32 || N > limit || M > limit || K > limit)
        throw std::invalid_argument("Q4Blas invalid pointers/dimensions or incomplete Q4 block");
    if (reinterpret_cast<uintptr_t>(x) % alignof(float) || reinterpret_cast<uintptr_t>(y) % alignof(float))
        throw std::invalid_argument("Q4Blas misaligned FP32 pointer");
    const size_t wb = product(product(M, K / 32), 18), xb = product(product(N, K), sizeof(float));
    const size_t yb = product(product(N, M), sizeof(float)), row_bytes = product(K, sizeof(float));
    (void)end(w, wb); (void)end(x, xb); (void)end(y, yb);
    if (overlaps(w, wb, x, xb) || overlaps(w, wb, y, yb) || overlaps(x, xb, y, yb))
        throw std::invalid_argument("Q4Blas overlapping buffers");
    const size_t rows = std::min({target_rows_, tile_bytes / row_bytes, M});
    if (!rows) throw std::invalid_argument("Q4Blas K exceeds tile capacity");
    if (bound_ && stream != stream_) throw std::invalid_argument("Q4Blas stream lifetime violation");
    int device; hip_check(hipGetDevice(&device));
    if (device != device_) throw std::invalid_argument("Q4Blas device changed");
    hipStreamCaptureStatus capture;
    hip_check(hipStreamIsCapturing(stream, &capture));
    if (capture != hipStreamCaptureStatusNone) throw std::invalid_argument("Q4Blas capture unsupported");
    ensure_rocblas();
    blas_check(rocblas_set_stream(handle_, stream));
    stream_ = stream; bound_ = true;
    const float alpha = 1.0f, beta = 0.0f;
    for (size_t first = 0; first < M;) {
        const size_t count = std::min(rows, M - first);
        dequant_q4_blas(static_cast<const unsigned char*>(w) + first * (K / 32) * 18,
                        static_cast<float*>(scratch_), count, K, stream);
        // Row-major Y = X W^T is column-major Y^T = W X^T.
        blas_check(rocblas_sgemm(handle_, rocblas_operation_transpose, rocblas_operation_none,
            static_cast<rocblas_int>(count), static_cast<rocblas_int>(N), static_cast<rocblas_int>(K),
            &alpha, static_cast<float*>(scratch_), static_cast<rocblas_int>(K), x,
            static_cast<rocblas_int>(K), &beta, y + first, static_cast<rocblas_int>(M)));
        first += count;
    }
}
}
