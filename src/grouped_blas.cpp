#include "g4/grouped_blas.hpp"
#include <rocblas/rocblas.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#ifdef G4_GROUPED_BLAS_LT
#include <hipblaslt/hipblaslt-ext.hpp>
#include <iostream>
#include <map>
#include <tuple>
#endif

namespace g4::gpu {
namespace {
void hip_check(hipError_t s) {
    if (s != hipSuccess)
        throw std::runtime_error(std::string("Q4GroupedBlas HIP: ") + hipGetErrorString(s));
}
void blas_check(rocblas_status s) {
    if (s != rocblas_status_success)
        throw std::runtime_error("Q4GroupedBlas rocBLAS status=" + std::to_string(int(s)));
}
size_t mul(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::invalid_argument("Q4GroupedBlas extent overflow");
    return a * b;
}
size_t add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b)
        throw std::invalid_argument("Q4GroupedBlas extent overflow");
    return a + b;
}
size_t aligned(size_t n) { return add(n, 255) & ~size_t(255); }
void validate(const Q4GroupedBlasConfig& c) {
    if (c.max_tokens < 1 || c.max_tokens > 512 || c.experts < 1 || c.experts > 256 ||
        c.top_k < 1 || c.top_k > 8 || (c.tile_tokens != 32 && c.tile_tokens != 64) ||
        c.max_rows < 1 || c.max_rows > 262144 || c.max_cols < 32 || c.max_cols > 8192 ||
        c.max_cols % 32 || !c.max_weight_values || !c.blas_workspace_bytes)
        throw std::invalid_argument("Q4GroupedBlas invalid capacity");
}
uintptr_t end(const void* p, size_t n) {
    const auto start = reinterpret_cast<uintptr_t>(p);
    if (n > std::numeric_limits<uintptr_t>::max() - start)
        throw std::invalid_argument("Q4GroupedBlas pointer extent overflow");
    return start + n;
}
bool overlap(const void* a, size_t na, const void* b, size_t nb) {
    return reinterpret_cast<uintptr_t>(a) < end(b, nb) &&
           reinterpret_cast<uintptr_t>(b) < end(a, na);
}
struct Layout {
    size_t total = 0;
    size_t status, counts, cursors, offsets, task_offsets, assignments;
    size_t task_expert, task_first, weights, hi, lo, output, a, b_hi, b_lo, c, blas;
    size_t reserve(size_t bytes) {
        const size_t offset = total;
        total = add(total, aligned(bytes));
        return offset;
    }
    explicit Layout(const Q4GroupedBlasConfig& cfg) {
        validate(cfg);
        const size_t tasks = Q4GroupedBlas::max_tasks(cfg.max_tokens, cfg.experts,
                                                    cfg.top_k, cfg.tile_tokens);
        const size_t slots = mul(tasks, cfg.tile_tokens);
        status = reserve(sizeof(uint32_t));
        counts = reserve(mul(cfg.experts, sizeof(int32_t)));
        cursors = reserve(mul(cfg.experts, sizeof(int32_t)));
        offsets = reserve(mul(cfg.experts + 1, sizeof(int32_t)));
        task_offsets = reserve(mul(cfg.experts + 1, sizeof(int32_t)));
        assignments = reserve(mul(mul(cfg.max_tokens, cfg.top_k), sizeof(int32_t)));
        task_expert = reserve(mul(tasks, sizeof(int32_t)));
        task_first = reserve(mul(tasks, sizeof(int32_t)));
        a = reserve(mul(tasks, sizeof(void*)));
        b_hi = reserve(mul(tasks, sizeof(void*)));
        b_lo = reserve(mul(tasks, sizeof(void*)));
        c = reserve(mul(tasks, sizeof(void*)));
        weights = reserve(mul(cfg.max_weight_values, size_t(2)));
        hi = reserve(mul(mul(slots, cfg.max_cols), size_t(2)));
        lo = reserve(mul(mul(slots, cfg.max_cols), size_t(2)));
        output = reserve(mul(mul(slots, cfg.max_rows), sizeof(float)));
        blas = reserve(cfg.blas_workspace_bytes);
    }
    detail::GroupedBlasDeviceView view(void* memory) const {
        auto* p = static_cast<unsigned char*>(memory);
        return {reinterpret_cast<uint32_t*>(p + status),
                reinterpret_cast<int32_t*>(p + counts), reinterpret_cast<int32_t*>(p + cursors),
                reinterpret_cast<int32_t*>(p + offsets), reinterpret_cast<int32_t*>(p + task_offsets),
                reinterpret_cast<int32_t*>(p + assignments), reinterpret_cast<int32_t*>(p + task_expert),
                reinterpret_cast<int32_t*>(p + task_first), p + weights, p + hi, p + lo,
                reinterpret_cast<float*>(p + output), reinterpret_cast<const void**>(p + a),
                reinterpret_cast<const void**>(p + b_hi), reinterpret_cast<const void**>(p + b_lo),
                reinterpret_cast<void**>(p + c)};
    }
};
} // namespace

#ifdef G4_GROUPED_BLAS_LT
namespace {
void lt_check(hipblasStatus_t s) {
    if (s != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Q4GroupedBlas Lt status=" + std::to_string(int(s)));
}
struct LtPlan {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    struct Candidate { int index; hipblasLtMatmulAlgo_t hi, lo; size_t bytes; };
    std::vector<Candidate> candidates;
    int selected = -1;
    ~LtPlan() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }
};
struct LtState {
    hipblasLtHandle_t handle = nullptr;
    std::map<std::tuple<int,int,int>, std::unique_ptr<LtPlan>> plans;
    LtState() { lt_check(hipblasLtCreate(&handle)); }
    ~LtState() { plans.clear(); if (handle) hipblasLtDestroy(handle); }
    LtPlan& plan(int rows, int cols, int tile, int tasks, size_t cap) {
        const auto key = std::make_tuple(rows, cols, tasks);
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;
        auto p = std::make_unique<LtPlan>();
        lt_check(hipblasLtMatmulDescCreate(&p->op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t trans = HIPBLAS_OP_T;
        lt_check(hipblasLtMatmulDescSetAttribute(p->op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                                &trans, sizeof(trans)));
        lt_check(hipblasLtMatrixLayoutCreate(&p->a, HIP_R_16F, cols, rows, cols));
        lt_check(hipblasLtMatrixLayoutCreate(&p->b, HIP_R_16F, cols, tile, cols));
        lt_check(hipblasLtMatrixLayoutCreate(&p->c, HIP_R_32F, rows, tile, rows));
        const int32_t batches = tasks;
        const hipblasLtBatchMode_t mode = HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
        for (auto layout : {p->a, p->b, p->c}) {
            lt_check(hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                       &batches, sizeof(batches)));
            lt_check(hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE,
                                                       &mode, sizeof(mode)));
        }
        std::vector<hipblasLtMatmulHeuristicResult_t> all;
        const auto query = hipblaslt_ext::getAllAlgos(handle,
            hipblaslt_ext::GemmType::HIPBLASLT_GEMM, HIPBLAS_OP_T, HIPBLAS_OP_N,
            HIP_R_16F, HIP_R_16F, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F, all);
        std::cout << "lt_query rows=" << rows << " cols=" << cols << " tile=" << tile
                  << " tasks=" << tasks << " status=" << int(query) << " enumerated=" << all.size() << '\n';
        lt_check(query);
        const float one = 1.f, zero = 0.f, low = 1.f / 256.f;
        for (auto& result : all) {
            auto hi = result.algo, lo = result.algo;
            size_t wh = 0, wl = 0;
            const auto sh = hipblaslt_ext::matmulIsAlgoSupported(handle, p->op, &one,
                p->a, p->b, &zero, p->c, p->c, hi, wh);
            const auto sl = hipblaslt_ext::matmulIsAlgoSupported(handle, p->op, &low,
                p->a, p->b, &one, p->c, p->c, lo, wl);
            const int index = hipblaslt_ext::getIndexFromAlgo(result.algo);
            std::cout << "lt_support index=" << index << " hi=" << int(sh) << " lo=" << int(sl)
                      << " workspace_hi=" << wh << " workspace_lo=" << wl << '\n';
            if (sh == HIPBLAS_STATUS_SUCCESS && sl == HIPBLAS_STATUS_SUCCESS && std::max(wh, wl) <= cap)
                p->candidates.push_back({index, hi, lo, std::max(wh, wl)});
        }
        return *plans.emplace(key, std::move(p)).first->second;
    }
};
}
#endif

struct Q4GroupedBlas::Impl {
    Q4GroupedBlasConfig config;
    Layout layout;
    rocblas_handle handle = nullptr;
    void* scratch = nullptr;
    detail::GroupedBlasDeviceView view{};
    hipStream_t stream = nullptr;
    int device = -1;
    int tokens = 0;
    bool bound = false;
#ifdef G4_GROUPED_BLAS_LT
    std::unique_ptr<LtState> lt;
#endif
    explicit Impl(const Q4GroupedBlasConfig& c) : config(c), layout(c) {}
    ~Impl() noexcept {
        if (handle) (void)rocblas_destroy_handle(handle);
        if (scratch) (void)hipFree(scratch);
    }
    void bind(hipStream_t s) {
        if (bound && stream != s)
            throw std::invalid_argument("Q4GroupedBlas stream lifetime violation");
        int current;
        hip_check(hipGetDevice(&current));
        if (current != device) throw std::invalid_argument("Q4GroupedBlas device changed");
        hipStreamCaptureStatus capture;
        hip_check(hipStreamIsCapturing(s, &capture));
        if (capture != hipStreamCaptureStatusNone)
            throw std::invalid_argument("Q4GroupedBlas capture unsupported");
        if (!bound) {
            blas_check(rocblas_set_stream(handle, s));
            stream = s;
            bound = true;
        }
    }
};

int Q4GroupedBlas::max_tasks(int tokens, int experts, int top_k, int tile_tokens) {
    if (tokens < 1 || tokens > 512 || experts < 1 || experts > 256 ||
        top_k < 1 || top_k > 8 || (tile_tokens != 32 && tile_tokens != 64))
        throw std::invalid_argument("Q4GroupedBlas invalid route shape");
    const int assignments = tokens * top_k;
    return std::min(assignments, (assignments + tile_tokens - 1) / tile_tokens + experts - 1);
}
size_t Q4GroupedBlas::workspace_bytes(const Q4GroupedBlasConfig& config) {
    return Layout(config).total;
}
Q4GroupedBlas::Q4GroupedBlas(const Q4GroupedBlasConfig& config) {
    auto p = std::make_unique<Impl>(config);
    hip_check(hipGetDevice(&p->device));
    blas_check(rocblas_create_handle(&p->handle));
    hip_check(hipMalloc(&p->scratch, p->layout.total));
    p->view = p->layout.view(p->scratch);
    blas_check(rocblas_set_workspace(p->handle,
        static_cast<unsigned char*>(p->scratch) + p->layout.blas, config.blas_workspace_bytes));
    blas_check(rocblas_set_pointer_mode(p->handle, rocblas_pointer_mode_host));
    blas_check(rocblas_set_atomics_mode(p->handle, rocblas_atomics_not_allowed));
    blas_check(rocblas_set_math_mode(p->handle, rocblas_default_math));
    hip_check(hipMemset(p->view.status, 0, sizeof(uint32_t)));
#ifdef G4_GROUPED_BLAS_LT
    p->lt = std::make_unique<LtState>();
#endif
    impl_ = p.release();
}
Q4GroupedBlas::~Q4GroupedBlas() noexcept { delete impl_; }
uint32_t* Q4GroupedBlas::status() const noexcept { return impl_->view.status; }
size_t Q4GroupedBlas::allocated_bytes() const noexcept { return impl_->layout.total; }
#ifdef G4_GROUPED_BLAS_LT
std::vector<int> Q4GroupedBlas::lt_algorithms(int rows, int cols, int tokens) {
    auto& p = *impl_;
    const auto& c = p.config;
    if (tokens < 1 || tokens > c.max_tokens || rows < 1 || rows > c.max_rows ||
        cols < 32 || cols > c.max_cols || cols % 32 ||
        mul(mul(c.experts, rows), cols) > c.max_weight_values)
        throw std::invalid_argument("Q4GroupedBlas Lt shape exceeds capacity");
    auto& plan = p.lt->plan(rows, cols, c.tile_tokens,
        max_tasks(tokens, c.experts, c.top_k, c.tile_tokens), c.blas_workspace_bytes);
    std::vector<int> result;
    for (const auto& candidate : plan.candidates) result.push_back(candidate.index);
    return result;
}
void Q4GroupedBlas::select_lt_algorithm(int rows, int cols, int tokens, int index) {
    (void)lt_algorithms(rows, cols, tokens);
    auto& p = *impl_;
    auto& plan = *p.lt->plans.at({rows, cols,
        max_tasks(tokens, p.config.experts, p.config.top_k, p.config.tile_tokens)});
    for (size_t i = 0; i < plan.candidates.size(); ++i) {
        if (plan.candidates[i].index == index) { plan.selected = int(i); return; }
    }
    throw std::invalid_argument("Q4GroupedBlas unsupported Lt algorithm");
}
#endif
void Q4GroupedBlas::clear_status(hipStream_t stream) {
    impl_->bind(stream);
    hip_check(hipMemsetAsync(impl_->view.status, 0, sizeof(uint32_t), stream));
}
void Q4GroupedBlas::build_routes(const int32_t* ids, int tokens, hipStream_t stream) {
    auto& p = *impl_;
    const auto& c = p.config;
    if (!ids || reinterpret_cast<uintptr_t>(ids) % alignof(int32_t) ||
        tokens < 1 || tokens > c.max_tokens)
        throw std::invalid_argument("Q4GroupedBlas invalid routes");
    if (overlap(ids, mul(mul(tokens, c.top_k), sizeof(int32_t)), p.scratch, p.layout.total))
        throw std::invalid_argument("Q4GroupedBlas routes overlap workspace");
    p.bind(stream);
    p.tokens = 0;
    detail::grouped_blas_build(ids, p.view, tokens, c.experts, c.top_k, c.tile_tokens,
                              max_tasks(tokens, c.experts, c.top_k, c.tile_tokens), stream);
    p.tokens = tokens;
}
void Q4GroupedBlas::enqueue(const void* w, const float* x, float* y, int rows, int cols,
                           bool routed_input, hipStream_t stream) {
    auto& p = *impl_;
    const auto& c = p.config;
    if (!w || !x || !y || !p.tokens || rows < 1 || rows > c.max_rows ||
        cols < 1 || cols > c.max_cols || cols % 32 ||
        reinterpret_cast<uintptr_t>(x) % alignof(float) ||
        reinterpret_cast<uintptr_t>(y) % alignof(float))
        throw std::invalid_argument("Q4GroupedBlas invalid GEMM");
    const size_t values = mul(mul(c.experts, rows), cols);
    if (values > c.max_weight_values)
        throw std::invalid_argument("Q4GroupedBlas weight capacity exceeded");
    const size_t wb = mul(values / 32, size_t(18));
    const size_t xb = mul(mul(mul(p.tokens, routed_input ? c.top_k : 1), cols), sizeof(float));
    const size_t yb = mul(mul(mul(p.tokens, c.top_k), rows), sizeof(float));
    if (overlap(w, wb, x, xb) || overlap(w, wb, y, yb) || overlap(x, xb, y, yb) ||
        overlap(w, wb, p.scratch, p.layout.total) || overlap(x, xb, p.scratch, p.layout.total) ||
        overlap(y, yb, p.scratch, p.layout.total))
        throw std::invalid_argument("Q4GroupedBlas overlapping buffers");
    p.bind(stream);
    const int tasks = max_tasks(p.tokens, c.experts, c.top_k, c.tile_tokens);
#ifdef G4_GROUPED_BLAS_LT
    auto it = p.lt->plans.find({rows, cols, tasks});
    if (it == p.lt->plans.end() || it->second->selected < 0)
        throw std::invalid_argument("Q4GroupedBlas Lt algorithm was not selected before enqueue");
#endif
    detail::grouped_blas_prepare(w, x, p.view, c.experts, c.top_k, c.tile_tokens,
                                tasks, rows, cols, routed_input, stream);
    const float one = 1.f, zero = 0.f, correction = 1.f / 256.f;
    // Row-major Y=X*W^T is column-major Y^T=W*X^T. Each GPU pointer
    // addresses one expert's W and one tile's contiguous X and FP32 output.
#ifdef G4_GROUPED_BLAS_LT
    auto& plan = *it->second;
    auto& candidate = plan.candidates[plan.selected];
    void* workspace = static_cast<unsigned char*>(p.scratch) + p.layout.blas;
    lt_check(hipblasLtMatmul(p.lt->handle, plan.op, &one, p.view.a, plan.a,
        p.view.b_hi, plan.b, &zero, p.view.c, plan.c, p.view.c, plan.c,
        &candidate.hi, workspace, c.blas_workspace_bytes, stream));
    lt_check(hipblasLtMatmul(p.lt->handle, plan.op, &correction, p.view.a, plan.a,
        p.view.b_lo, plan.b, &one, p.view.c, plan.c, p.view.c, plan.c,
        &candidate.lo, workspace, c.blas_workspace_bytes, stream));
#else
    blas_check(rocblas_gemm_batched_ex(p.handle, rocblas_operation_transpose,
        rocblas_operation_none, rows, c.tile_tokens, cols, &one,
        p.view.a, rocblas_datatype_f16_r, cols, p.view.b_hi, rocblas_datatype_f16_r, cols,
        &zero, p.view.c, rocblas_datatype_f32_r, rows, p.view.c, rocblas_datatype_f32_r,
        rows, tasks, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    blas_check(rocblas_gemm_batched_ex(p.handle, rocblas_operation_transpose,
        rocblas_operation_none, rows, c.tile_tokens, cols, &correction,
        p.view.a, rocblas_datatype_f16_r, cols, p.view.b_lo, rocblas_datatype_f16_r, cols,
        &one, p.view.c, rocblas_datatype_f32_r, rows, p.view.c, rocblas_datatype_f32_r,
        rows, tasks, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
#endif
    detail::grouped_blas_scatter(y, p.view, tasks, c.tile_tokens, rows, stream);
}
} // namespace g4::gpu
