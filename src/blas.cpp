#include "g4/blas.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <tuple>
#include <iostream>
#include <string_view>
#include <utility>
#include <vector>

namespace g4::gpu {
void pack_ordered_blas_weights(const unsigned char*,float*,int,int,int,bool,hipStream_t);
void pack_ordered_blas_inputs(const float*,float*,int,int,int,int,bool,hipStream_t);
void ordered_q4_gemm(const void*,const float*,float*,int,int,int,uint32_t*,hipStream_t);
void dequant_q4_f32_fast(const unsigned char*,float*,size_t,size_t,uint32_t*,hipStream_t);
void dequant_q4_blas(const unsigned char*, float*, size_t, size_t, hipStream_t);
void dequant_q4_half(const void*,void*,size_t,uint32_t*,hipStream_t,bool allow_fp16_round=false);
void split_blas_input(const float*,void*,void*,size_t,uint32_t*,hipStream_t);
void cast_blas_input_half(const float*,void*,size_t,uint32_t*,hipStream_t);
void dequant_q4_half_pairs(const void*,void*,size_t,uint32_t*,hipStream_t,bool allow_fp16_round=false);
void dequant_q4_half_pair_group(const void*,const void*,void*,size_t,uint32_t*,hipStream_t,bool allow_fp16_round=false);
void merge_blas_residual(const float*,float*,size_t,size_t,hipStream_t);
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
    if (bytes > std::numeric_limits<uintptr_t>::max()-start)
        throw std::invalid_argument("Q4Blas pointer extent overflow");
    return start+bytes;
}
bool overlaps(const void* a, size_t na, const void* b, size_t nb) {
    return reinterpret_cast<uintptr_t>(a)<end(b,nb) && reinterpret_cast<uintptr_t>(b)<end(a,na);
}
}
struct Q4Blas::LtState {
    hipblasLtHandle_t handle=nullptr;
    bool owns_handle=true;
    struct Plan {
        hipblasLtMatmulDesc_t op=nullptr;
        hipblasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
        hipblasLtMatmulAlgo_t algo{};
        size_t workspace=0;
        bool matches_dense_reference=false;
        ~Plan(){if(op)hipblasLtMatmulDescDestroy(op);if(a)hipblasLtMatrixLayoutDestroy(a);if(b)hipblasLtMatrixLayoutDestroy(b);if(c)hipblasLtMatrixLayoutDestroy(c);}
    };
    static constexpr int dense_solution_index=1982;
    // Validated gfx1100 FP32 TN solution matching reference_fp16::projection's
    // cyclic 16 * ((row / 64) % 32) panel order bitwise with 0 workspace bytes.
    static constexpr int ordered_f32_solution_index=2073;
    // Bound chained gfx1100 v_wmma_f32_16x16x16_f16 RTZ accumulation drift on
    // the high half by reducing balanced 32-aligned K slices via exact FP32
    // epilogue beta=1. Env overrides: G4_BLAS_K_SLICE (default 1408) and
    // optional G4_BLAS_K_SLICE_LARGE (for K>=4096).
    static constexpr size_t default_max_k_slice=1408;
    size_t max_k_slice_=default_max_k_slice;
    size_t max_k_slice_large_=default_max_k_slice;
    bool skip_lo_=false;
    bool fast_1024_=false;
    static size_t parse_k_slice_env(const char* name,size_t fallback) {
        if(const char* raw=std::getenv(name); raw && *raw) {
            char* end_ptr=nullptr;
            const unsigned long val=std::strtoul(raw,&end_ptr,10);
            if(end_ptr!=raw && *end_ptr=='\0' && val>=32) {
                const size_t clamped=std::min<size_t>(size_t(val),8192);
                return std::max<size_t>(32,clamped & ~size_t(31));
            }
        }
        return fallback;
    }
    size_t k_slice_step(size_t K) const {
        const size_t cap=K>=4096 ? max_k_slice_large_ : max_k_slice_;
        if(K<=cap)return K;
        const size_t slices=(K+cap-1)/cap;
        return ((K+slices-1)/slices + 31) & ~size_t(31);
    }
    using Shape = std::tuple<int,int,int,int,int>;
    std::map<Shape,std::unique_ptr<Plan>> plans;
    std::map<std::tuple<int,int,int,int,size_t>,std::unique_ptr<Plan>> dense_plans;
    std::map<std::tuple<int,int,int,int>,std::unique_ptr<Plan>> ordered_f32_plans;
    bool dense_512_supported = false;
    hipblasLtMatmulAlgo_t dense_algo_{};
    bool has_dense_algo_ = false;
    hipblasLtMatmulAlgo_t ordered_f32_algo_{};
    bool has_ordered_f32_algo_ = false;
    struct PairQueue {
        hipStream_t stream=nullptr;
        hipEvent_t ready=nullptr,done=nullptr;
        ~PairQueue() noexcept {
            if(done)(void)hipEventDestroy(done);
            if(ready)(void)hipEventDestroy(ready);
            if(stream)(void)hipStreamDestroy(stream);
        }
    };
    std::unique_ptr<PairQueue> pair_queue;
    PairQueue& pair_stream() {
        if(!pair_queue) {
            auto queue=std::make_unique<PairQueue>();
            hip_check(hipStreamCreateWithFlags(&queue->stream,hipStreamNonBlocking));
            hip_check(hipEventCreateWithFlags(&queue->ready,hipEventDisableTiming));
            hip_check(hipEventCreateWithFlags(&queue->done,hipEventDisableTiming));
            pair_queue=std::move(queue);
        }
        return *pair_queue;
    }
    static void check(hipblasStatus_t s){if(s!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("hipBLASLt status="+std::to_string(s));}
    explicit LtState(int device, hipblasLtHandle_t shared_handle = nullptr) {
        max_k_slice_=parse_k_slice_env("G4_BLAS_K_SLICE",default_max_k_slice);
        max_k_slice_large_=parse_k_slice_env("G4_BLAS_K_SLICE_LARGE",max_k_slice_);
        if (shared_handle) {
            handle = shared_handle;
            owns_handle = false;
        } else {
            check(hipblasLtCreate(&handle));
            owns_handle = true;
        }
        // The selected solution's accumulation order and performance were
        // validated on this architecture and hipBLASLt build.
        hipDeviceProp_t properties{};
        int version = 0;
        char revision[128]{};
        dense_512_supported =
            hipGetDeviceProperties(&properties,device) == hipSuccess &&
            std::strncmp(properties.gcnArchName, "gfx1100", 7) == 0 &&
            (properties.gcnArchName[7] == '\0' || properties.gcnArchName[7] == ':') &&
            hipblasLtGetVersion(handle,&version) == HIPBLAS_STATUS_SUCCESS &&
            version == 100500 &&
            hipblasLtGetGitRevision(handle,revision) == HIPBLAS_STATUS_SUCCESS &&
            std::string_view(revision) == "d8756483";
        if(dense_512_supported) {
            std::vector<int> indices{dense_solution_index};
            std::vector<hipblasLtMatmulHeuristicResult_t> solutions;
            if(hipblaslt_ext::getAlgosFromIndex(handle,indices,solutions)==HIPBLAS_STATUS_SUCCESS &&
               !solutions.empty()) {
                dense_algo_=solutions.front().algo;
                has_dense_algo_=true;
            }
            std::vector<int> f32_indices{ordered_f32_solution_index};
            std::vector<hipblasLtMatmulHeuristicResult_t> f32_solutions;
            if(hipblaslt_ext::getAlgosFromIndex(handle,f32_indices,f32_solutions)==HIPBLAS_STATUS_SUCCESS &&
               !f32_solutions.empty()) {
                ordered_f32_algo_=f32_solutions.front().algo;
                has_ordered_f32_algo_=true;
            }
        }
    }
    ~LtState(){ordered_f32_plans.clear();dense_plans.clear();plans.clear();if(owns_handle && handle)hipblasLtDestroy(handle);}
    static std::unique_ptr<Plan> describe_f32(int M,int N,int K,int ldc) {
        auto p=std::make_unique<Plan>();
        check(hipblasLtMatmulDescCreate(&p->op,HIPBLAS_COMPUTE_32F,HIP_R_32F));
        hipblasOperation_t trans=HIPBLAS_OP_T;
        check(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        check(hipblasLtMatrixLayoutCreate(&p->a,HIP_R_32F,K,M,K));
        check(hipblasLtMatrixLayoutCreate(&p->b,HIP_R_32F,K,N,K));
        check(hipblasLtMatrixLayoutCreate(&p->c,HIP_R_32F,M,N,ldc));
        return p;
    }
    Plan* ordered_f32_plan(int M,int N,int K,int ldc) {
        const auto key=std::make_tuple(M,N,K,ldc);
        auto found=ordered_f32_plans.find(key);
        if(found!=ordered_f32_plans.end())return found->second.get();
        if(!has_ordered_f32_algo_)
            return ordered_f32_plans.emplace(key,nullptr).first->second.get();
        auto p=describe_f32(M,N,K,ldc);
        p->algo=ordered_f32_algo_;
        const float one=1.f,zero=0.f;
        size_t req=0;
        if(hipblaslt_ext::matmulIsAlgoSupported(handle,p->op,&one,p->a,p->b,&zero,p->c,p->c,p->algo,req)!=HIPBLAS_STATUS_SUCCESS || req!=0)
            p.reset();
        else
            p->workspace=0;
        return ordered_f32_plans.emplace(key,std::move(p)).first->second.get();
    }
    static std::unique_ptr<Plan> describe(int M,int N,int K,int ldk,int ldc) {
        auto p=std::make_unique<Plan>();
        check(hipblasLtMatmulDescCreate(&p->op,HIPBLAS_COMPUTE_32F,HIP_R_32F));
        hipblasOperation_t trans=HIPBLAS_OP_T;
        check(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        check(hipblasLtMatrixLayoutCreate(&p->a,HIP_R_16F,K,M,ldk));
        check(hipblasLtMatrixLayoutCreate(&p->b,HIP_R_16F,K,N,ldk));
        check(hipblasLtMatrixLayoutCreate(&p->c,HIP_R_32F,M,N,ldc));
        return p;
    }
    bool algo_supports_modes(const Plan& p,const hipblasLtMatmulAlgo_t& candidate,
                             size_t bytes,size_t& required_out) const {
        const float one=1.f,zero=0.f,correction=1.f/256.f;
        const std::array<std::pair<float,float>,3> modes{{{one,zero},{one,one},{correction,one}}};
        size_t max_required=0;
        for(const auto& [alpha,beta]:modes) {
            auto probe=candidate;
            size_t required=0;
            if(hipblaslt_ext::matmulIsAlgoSupported(handle,p.op,&alpha,p.a,p.b,
                                                    &beta,p.c,p.c,probe,required)!=HIPBLAS_STATUS_SUCCESS ||
               required>bytes)
                return false;
            max_required=std::max(max_required,required);
        }
        required_out=max_required;
        return true;
    }
    bool compatible_reference(int M,int N,int K,int rows) const {
        // Establish the reference once through the existing autotuner across
        // every K slice and the full-K residual shape.
        const int main_k=int(k_slice_step(size_t(K)));
        const int tail_k=K>main_k ? K%main_k : 0;
        const auto matches_shape=[&](int count,int k_len) {
            const auto it=plans.find(Shape(count,N,k_len,K,M));
            return it!=plans.end() && it->second->matches_dense_reference;
        };
        const auto matches=[&](int count) {
            return matches_shape(count,main_k) &&
                   (!tail_k || matches_shape(count,tail_k)) &&
                   matches_shape(count,K);
        };
        const int tail=M%rows;
        return matches(rows) && (!tail || matches(tail));
    }
    Plan* dense_plan(int M,int N,int K,int ldk,size_t bytes) {
        const auto key=std::make_tuple(M,N,K,ldk,bytes);
        auto found=dense_plans.find(key);
        if(found!=dense_plans.end())return found->second.get();
        if(!has_dense_algo_)
            return dense_plans.emplace(key,nullptr).first->second.get();

        auto p=describe(M,N,K,ldk,M);
        p->algo=dense_algo_;
        size_t required=0;
        if(!algo_supports_modes(*p,p->algo,bytes,required))
            p.reset();
        else
            p->workspace=required;
#ifdef G4_DENSE_AB_HARNESS
        std::cerr<<"dense_plan M="<<M<<" N="<<N<<" K="<<K<<" ldk="<<ldk
                 <<" available="<<bool(p)<<" arena_blas_bytes="<<bytes
                 <<" required_blas_bytes="<<(p?p->workspace:0)<<'\n';
#endif
        return dense_plans.emplace(key,std::move(p)).first->second.get();
    }
    Plan& get(int M,int N,int K,int ldk,int ldc,const void* A,const void* B,float* C,void* scratch,size_t bytes,hipStream_t stream){
        const auto key=Shape{M,N,K,ldk,ldc};auto found=plans.find(key);if(found!=plans.end())return *found->second;
        auto p=describe(M,N,K,ldk,ldc);
        hipblasLtMatmulPreference_t pref=nullptr;check(hipblasLtMatmulPreferenceCreate(&pref));
        check(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
        hipblasLtMatmulHeuristicResult_t candidates[32]{};int count=0;
        const auto status=hipblasLtMatmulAlgoGetHeuristic(handle,p->op,p->a,p->b,p->c,p->c,pref,32,candidates,&count);
        hipblasLtMatmulPreferenceDestroy(pref);check(status);if(!count)throw std::runtime_error("hipBLASLt no candidate");
        float fastest=std::numeric_limits<float>::infinity();int best=-1;size_t best_workspace=0;const float one=1.f,zero=0.f;
        hipEvent_t begin=nullptr,end=nullptr;hip_check(hipEventCreate(&begin));hip_check(hipEventCreate(&end));
        for(int i=0;i<count;++i){
            if(candidates[i].state!=HIPBLAS_STATUS_SUCCESS || candidates[i].workspaceSize>bytes)continue;
            size_t required=candidates[i].workspaceSize;
            if(!algo_supports_modes(*p,candidates[i].algo,bytes,required))continue;
            auto run=[&](){return hipblasLtMatmul(handle,p->op,&one,A,p->a,B,p->b,&zero,C,p->c,C,p->c,
                &candidates[i].algo,scratch,bytes,stream);};
            if(run()!=HIPBLAS_STATUS_SUCCESS)continue;
            hip_check(hipEventRecord(begin,stream));for(int trial=0;trial<3;++trial)check(run());
            hip_check(hipEventRecord(end,stream));hip_check(hipEventSynchronize(end));float elapsed=0;hip_check(hipEventElapsedTime(&elapsed,begin,end));
            if(elapsed<fastest){fastest=elapsed;best=i;best_workspace=std::max(candidates[i].workspaceSize,required);}
        }
        (void)hipEventDestroy(begin);(void)hipEventDestroy(end);if(best<0)throw std::runtime_error("hipBLASLt tuning failed");
        p->algo=candidates[best].algo;p->workspace=best_workspace;
        if(dense_512_supported && N==512)
            p->matches_dense_reference=hipblaslt_ext::getIndexFromAlgo(p->algo)==dense_solution_index;
        std::cerr<<"hipBLASLt tuned M="<<M<<" N="<<N<<" K="<<K<<" ldk="<<ldk<<" candidates="<<count<<" best="<<best
                 <<" milliseconds="<<fastest/3<<'\n';
#ifdef G4_DENSE_AB_HARNESS
        if(N==512)std::cerr<<"dense_reference M="<<M<<" K="<<K<<" ldk="<<ldk<<" ldc="<<ldc
                            <<" algo="<<hipblaslt_ext::getIndexFromAlgo(p->algo)<<'\n';
#endif
        return *plans.emplace(key,std::move(p)).first->second;
    }
    void run(Plan& p,const void* A,const void* B,float* C,float alpha,float beta,void* scratch,size_t bytes,hipStream_t stream){
        check(hipblasLtMatmul(handle,p.op,&alpha,A,p.a,B,p.b,&beta,C,p.c,C,p.c,&p.algo,scratch,bytes,stream));
    }
    void run_split_k_hi_and_lo(Plan& main_plan,Plan& tail_plan,Plan& lo_plan,
                               const uint16_t* weights,const uint16_t* hi,const uint16_t* lo,
                               float* output,size_t K,void* scratch,size_t bytes,hipStream_t stream) {
        const float one=1.f,zero=0.f,correction=1.f/256.f;
        const size_t step=k_slice_step(K);
        for(size_t k0=0;k0<K;k0+=step) {
            const size_t k_len=std::min(step,K-k0);
            Plan& plan=(k_len==step || K<=step)?main_plan:tail_plan;
            run(plan,weights+k0,hi+k0,output,one,k0?one:zero,scratch,bytes,stream);
        }
        if(!skip_lo_) {
            // The residual low half is scaled by 1/256 (|X_lo/256| <= 2^-11 |X_hi|),
            // so full-K WMMA RTZ drift on lo contributes < 5e-9 (<< 1 FP32 ULP).
            run(lo_plan,weights,lo,output,correction,one,scratch,bytes,stream);
        }
    }
    Plan* cached_plan(int M,int N,int K,int ldk,int ldc) const {
        const auto found=plans.find(Shape{M,N,K,ldk,ldc});
        return found==plans.end()?nullptr:found->second.get();
    }
    Plan* cached_dense_plan(int M,int N,int K,int ldk,size_t bytes) const {
        const auto found=dense_plans.find(std::make_tuple(M,N,K,ldk,bytes));
        return found==dense_plans.end()?nullptr:found->second.get();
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
        lt_=std::make_unique<LtState>(device_, static_cast<hipblasLtHandle_t>(shared_lt_handle));
        if(lt_->dense_512_supported && lt_->has_dense_algo_ && target_rows_==4096) {
            constexpr size_t full_tile_blas_bytes=4ull<<20;
            auto prebuild=[&](size_t M,size_t N,size_t K,size_t lt_bytes) {
                const size_t main_k=lt_->k_slice_step(K);
                const size_t tail_k=K>main_k ? K%main_k : 0;
                (void)lt_->dense_plan(M,N,main_k,K,lt_bytes);
                if(tail_k)(void)lt_->dense_plan(M,N,tail_k,K,lt_bytes);
                if(K>main_k)(void)lt_->dense_plan(M,N,K,K,lt_bytes);
            };
            // Pre-populate validated gfx1100 Gemma 4 N=512 plans and warm the
            // hipBLASLt solution 1982 + dequant code objects at init time.
            for(size_t m:{size_t(1024),size_t(2048),size_t(2112),size_t(4096)})
                prebuild(m,512,2816,blas_bytes);
            prebuild(8192,512,2816,full_tile_blas_bytes);
            for(size_t m:{size_t(2048),size_t(2112)})
                prebuild(m,512,2816,full_tile_blas_bytes);
            prebuild(2816,512,2112,blas_bytes);
            prebuild(2816,512,4096,blas_bytes);
            prebuild(2816,512,8192,full_tile_blas_bytes);
            if(lt_->has_ordered_f32_algo_) {
                for(int n:{512,1024}) {
                    (void)lt_->ordered_f32_plan(2048,n,2816,2048);
                    (void)lt_->ordered_f32_plan(2112,n,2816,2112);
                    (void)lt_->ordered_f32_plan(2816,n,2112,2816);
                    (void)lt_->ordered_f32_plan(2816,n,4096,2816);
                    (void)lt_->ordered_f32_plan(4096,n,2816,4096);
                    (void)lt_->ordered_f32_plan(4096,n,2816,8192);
                    (void)lt_->ordered_f32_plan(2048,n,8192,2816);
                    (void)lt_->ordered_f32_plan(768,n,8192,2816);
                }
            }
            if(!skip_warmup_) {
                auto& queue=lt_->pair_stream();
                if(auto* warm=lt_->dense_plan(1024,512,lt_->k_slice_step(2816),2816,blas_bytes)) {
                    auto* base=static_cast<unsigned char*>(scratch_);
                    hip_check(hipMemsetAsync(base,0,12ull<<20,queue.stream));
                    auto* warm_status=reinterpret_cast<uint32_t*>(base+(11ull<<20));
                    split_blas_input(reinterpret_cast<const float*>(base),base+1024,base+2048,32,warm_status,queue.stream);
                    dequant_q4_half_pairs(base,base+4096,32,warm_status,queue.stream);
                    dequant_q4_half_pair_group(base,base+64,base+8192,32,warm_status,queue.stream);
                    lt_->run(*warm,base,base+(6ull<<20),reinterpret_cast<float*>(base+(9ull<<20)),
                             1.f,0.f,base+tile_bytes,blas_bytes,queue.stream);
                    if(lt_->has_ordered_f32_algo_) {
                        if(auto* warm_f32=lt_->ordered_f32_plan(2048,512,2816,2048)) {
                            dequant_q4_f32_fast(base,reinterpret_cast<float*>(base+(1ull<<20)),64,64,warm_status,queue.stream);
                            lt_->run(*warm_f32,base,base+(24ull<<20),reinterpret_cast<float*>(base+(32ull<<20)),
                                     1.f,0.f,nullptr,0,queue.stream);
                        }
                    }
                    hip_check(hipStreamSynchronize(queue.stream));
                }
            }
        }
    } catch (...) {
        if (handle_) (void)rocblas_destroy_handle(handle_);
        if (owns_scratch_ && scratch_) (void)hipFree(scratch_);
        throw;
    }
}
Q4Blas::~Q4Blas() noexcept {
    if (handle_) (void)rocblas_destroy_handle(handle_);
    if (owns_scratch_ && scratch_) (void)hipFree(scratch_);
}
void* Q4Blas::lt_handle() const noexcept {
    return lt_ ? static_cast<void*>(lt_->handle) : nullptr;
}
void Q4Blas::ensure_rocblas() {
    if (handle_) return;
    blas_check(rocblas_create_handle(&handle_));
    try {
        blas_check(rocblas_set_workspace(handle_, static_cast<unsigned char*>(scratch_)+tile_bytes, blas_bytes));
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
    if (single_k) {
        const bool has_k_env = std::getenv("G4_BLAS_K_SLICE") && *std::getenv("G4_BLAS_K_SLICE");
        const bool has_kl_env = std::getenv("G4_BLAS_K_SLICE_LARGE") && *std::getenv("G4_BLAS_K_SLICE_LARGE");
        if (!has_k_env) lt_->max_k_slice_ = 8192;
        if (!has_kl_env) lt_->max_k_slice_large_ = lt_->max_k_slice_;
        if (lt_->dense_512_supported && lt_->has_dense_algo_ && target_rows_ == 4096) {
            constexpr size_t full_tile_blas_bytes = 4ull << 20;
            auto prebuild = [&](size_t M, size_t N, size_t K, size_t lt_bytes) {
                const size_t main_k = lt_->k_slice_step(K);
                const size_t tail_k = K > main_k ? K % main_k : 0;
                (void)lt_->dense_plan(M, N, main_k, K, lt_bytes);
                if (tail_k) (void)lt_->dense_plan(M, N, tail_k, K, lt_bytes);
                if (K > main_k) (void)lt_->dense_plan(M, N, K, K, lt_bytes);
            };
            for (size_t n : {size_t(128), size_t(512), size_t(1024)}) {
                for (size_t m : {size_t(1024), size_t(2048), size_t(2112), size_t(4096)})
                    prebuild(m, n, 2816, blas_bytes);
                prebuild(8192, n, 2816, full_tile_blas_bytes);
                for (size_t m : {size_t(2048), size_t(2112)})
                    prebuild(m, n, 2816, full_tile_blas_bytes);
                prebuild(2816, n, 2112, blas_bytes);
                prebuild(2816, n, 4096, blas_bytes);
                prebuild(2816, n, 8192, full_tile_blas_bytes);
            }
            if (!skip_warmup_) {
                if (auto* warm = lt_->dense_plan(1024, 1024, lt_->k_slice_step(2816), 2816, blas_bytes)) {
                    auto& queue = lt_->pair_stream();
                    auto* base = static_cast<unsigned char*>(scratch_);
                    lt_->run(*warm, base, base + (6ull << 20), reinterpret_cast<float*>(base + (12ull << 20)),
                             1.f, 0.f, base + tile_bytes, blas_bytes, queue.stream);
                    hip_check(hipStreamSynchronize(queue.stream));
                }
            }
        }
    }
}
void Q4Blas::bind_half_stream(hipStream_t stream) {
    if(bound_ && stream!=stream_)throw std::invalid_argument("Q4Blas stream lifetime violation");
    int device;hip_check(hipGetDevice(&device));
    if(device!=device_)throw std::invalid_argument("Q4Blas device changed");
    hipStreamCaptureStatus capture;hip_check(hipStreamIsCapturing(stream,&capture));
    if(capture!=hipStreamCaptureStatusNone)throw std::invalid_argument("Q4Blas capture unsupported");
    if(handle_)blas_check(rocblas_set_stream(handle_,stream));
    stream_=stream;bound_=true;
}
void Q4Blas::enqueue_half(const void* w,const float* x,float* y,size_t N,size_t M,size_t K,
                          uint32_t* status,hipStream_t stream){
    if(!w || !x || !y || !status || !N || N>512 || !M || M>262144 || !K || K>8192 || K%32)
        throw std::invalid_argument("Q4Blas half invalid dimensions");
    if(uintptr_t(x)%alignof(float) || uintptr_t(y)%alignof(float) || uintptr_t(status)%alignof(uint32_t))
        throw std::invalid_argument("Q4Blas half misaligned pointer");
    const size_t wb=product(product(M,K/32),18),xb=product(product(N,K),sizeof(float));
    const size_t yb=product(product(N,M),sizeof(float));
    (void)end(w,wb);(void)end(x,xb);(void)end(y,yb);(void)end(status,sizeof(uint32_t));
    if(overlaps(w,wb,x,xb) || overlaps(w,wb,y,yb) || overlaps(x,xb,y,yb) ||
       overlaps(status,4,w,wb) || overlaps(status,4,x,xb) || overlaps(status,4,y,yb))
        throw std::invalid_argument("Q4Blas half overlapping buffers");
    bind_half_stream(stream);
    auto* base=static_cast<unsigned char*>(scratch_);
    constexpr size_t legacy_half_panel_bytes=8ull<<20;
    constexpr size_t legacy_input_bytes=2*legacy_half_panel_bytes;
    const size_t baseline_rows=std::min({target_rows_,(tile_bytes-legacy_input_bytes)/(K*2),M});
    const size_t main_k=lt_->k_slice_step(K);
    const size_t tail_k=K>main_k ? K%main_k : 0;
    bool dense_fast=lt_->dense_512_supported && target_rows_==4096 && N>=128 && N<=512;
#ifdef G4_DENSE_AB_HARNESS
    if(const auto* mode=std::getenv("G4_DENSE_AB");mode && std::string_view(mode)=="baseline")
        dense_fast=false;
#endif
    if(dense_fast) {
        // Use the validated gfx1100 96x96x32 solution directly on cold and warm
        // chunks whenever the full-width tile fits in the existing arena,
        // avoiding cold-start autotuning syncs and multi-tile weight passes.
        constexpr size_t full_tile_blas_bytes=4ull<<20;
        const size_t input_bytes=N*K*sizeof(uint16_t);
        const size_t weight_bytes=M*K*sizeof(uint16_t);
        const size_t lt_bytes=2*input_bytes+weight_bytes<=workspace_bytes-blas_bytes
            ? blas_bytes : full_tile_blas_bytes;
        if(2*input_bytes+weight_bytes<=workspace_bytes-lt_bytes) {
            auto* main_plan=lt_->dense_plan(M,N,main_k,K,lt_bytes);
            auto* tail_plan=tail_k ? lt_->dense_plan(M,N,tail_k,K,lt_bytes) : main_plan;
            auto* lo_plan=K<=main_k ? main_plan : lt_->dense_plan(M,N,K,K,lt_bytes);
            if(main_plan && tail_plan && lo_plan) {
                auto* lo=base+input_bytes;
                auto* tile=lo+input_bytes;
                auto* lt_scratch=base+workspace_bytes-lt_bytes;
                if(lt_->skip_lo_) cast_blas_input_half(x,base,N*K,status,stream);
                else split_blas_input(x,base,lo,N*K,status,stream);
                dequant_q4_half_pairs(w,tile,M*K,status,stream,lt_->fast_1024_);
                lt_->run_split_k_hi_and_lo(*main_plan,*tail_plan,*lo_plan,
                    reinterpret_cast<const uint16_t*>(tile),
                    reinterpret_cast<const uint16_t*>(base),
                    reinterpret_cast<const uint16_t*>(lo),
                    y,K,lt_scratch,lt_bytes,stream);
                return;
            }
        }
    }
    auto* lo=base+legacy_half_panel_bytes;
    auto* tile=base+legacy_input_bytes;
    auto* lt_scratch=base+tile_bytes;
    if(lt_->skip_lo_) cast_blas_input_half(x,base,N*K,status,stream);
    else split_blas_input(x,base,lo,N*K,status,stream);
    for(size_t first=0;first<M;first+=baseline_rows){
        const size_t count=std::min(baseline_rows,M-first);
        if(dense_fast)
            dequant_q4_half_pairs(static_cast<const unsigned char*>(w)+first*(K/32)*18,tile,count*K,status,stream,lt_->fast_1024_);
        else
            dequant_q4_half(static_cast<const unsigned char*>(w)+first*(K/32)*18,tile,count*K,status,stream,lt_->fast_1024_);
        const auto* w_half=reinterpret_cast<const uint16_t*>(tile);
        const auto* hi_half=reinterpret_cast<const uint16_t*>(base);
        const auto* lo_half=reinterpret_cast<const uint16_t*>(lo);
        // Resolve/tune all needed plans before writing to y+first so cold-cache
        // autotuning (beta=0) never overwrites partial K-slice sums.
        auto& main_plan=lt_->get(count,N,main_k,K,M,w_half,hi_half,y+first,lt_scratch,blas_bytes,stream);
        auto& tail_plan=tail_k
            ? lt_->get(count,N,tail_k,K,M,w_half+(K-tail_k),hi_half+(K-tail_k),y+first,lt_scratch,blas_bytes,stream)
            : main_plan;
        auto& lo_plan=K<=main_k
            ? main_plan
            : lt_->get(count,N,K,K,M,w_half,lo_half,y+first,lt_scratch,blas_bytes,stream);
        lt_->run_split_k_hi_and_lo(main_plan,tail_plan,lo_plan,
            w_half,hi_half,lo_half,y+first,K,lt_scratch,blas_bytes,stream);
    }
}
bool Q4Blas::try_enqueue_half_1024(const void* w,const float* x,float* y,size_t M,size_t K,
                                      uint32_t* status,hipStream_t stream) {
    constexpr size_t tokens=512;
    if(!lt_->dense_512_supported || target_rows_!=4096 ||
       !((K==2816 && (M==1024 || M==2048 || M==2112 || M==4096 || M==8192)) ||
         (M==2816 && (K==2112 || K==4096 || K==8192))))
        return false;

    if(!w || !x || !y || !status || uintptr_t(y)%alignof(float) ||
       uintptr_t(x)%alignof(float) || uintptr_t(status)%alignof(uint32_t))
        throw std::invalid_argument("Q4Blas invalid 1024-token pointers");
    const size_t wb=M*(K/32)*18,xb=2*tokens*K*sizeof(float),yb=2*tokens*M*sizeof(float);
    if(overlaps(w,wb,x,xb) || overlaps(w,wb,y,yb) || overlaps(x,xb,y,yb) ||
       overlaps(status,4,w,wb) || overlaps(status,4,x,xb) || overlaps(status,4,y,yb))
        throw std::invalid_argument("Q4Blas overlapping 1024-token buffers");

    const bool full_tile=(M==8192 && K==2816) || (M==2816 && K==8192);
    // Preserve the validated 512-token solution and bounded-K accumulation order.
    constexpr size_t full_tile_blas_bytes=4ull<<20;
    const size_t lt_bytes=full_tile ? full_tile_blas_bytes : blas_bytes;
    const size_t weight_bytes=M*K*sizeof(uint16_t);
    const size_t single_hi_bytes=2*tokens*K*sizeof(uint16_t);
    const size_t single_in_bytes=lt_->skip_lo_ ? single_hi_bytes : 2*single_hi_bytes;
    const bool single_shot=lt_->fast_1024_ && (single_in_bytes+weight_bytes<=workspace_bytes-lt_bytes);
    const size_t call_n=single_shot ? 2*tokens : tokens;
    const size_t input_bytes=single_shot ? single_in_bytes : 2*tokens*K*sizeof(uint16_t);
    if(input_bytes+weight_bytes>workspace_bytes-lt_bytes)
        return false;
    const size_t main_k=lt_->k_slice_step(K);
    const size_t tail_k=K>main_k ? K%main_k : 0;
    auto fetch=[&](size_t k_len) {
        if(auto* p=lt_->dense_plan(M,call_n,k_len,K,lt_bytes)) return p;
        return lt_->cached_plan(M,call_n,k_len,K,M);
    };
    auto* main_plan=fetch(main_k);
    auto* tail_plan=tail_k ? fetch(tail_k) : main_plan;
    auto* lo_plan=K<=main_k ? main_plan : fetch(K);
    if(!main_plan || !tail_plan || !lo_plan ||
       main_plan->workspace>lt_bytes || tail_plan->workspace>lt_bytes || lo_plan->workspace>lt_bytes)
        return false;
    bind_half_stream(stream);
    auto* base=static_cast<unsigned char*>(scratch_);
    auto* lo=base+(single_shot ? single_hi_bytes : input_bytes/2);
    auto* weights=base+input_bytes;
    auto* lt_scratch=base+workspace_bytes-lt_bytes;
    dequant_q4_half_pairs(w,weights,M*K,status,stream,lt_->fast_1024_);
    for(size_t t=0;t<2*tokens;t+=call_n) {
        auto* out=y+t*M;
        if(lt_->skip_lo_) cast_blas_input_half(x+t*K,base,call_n*K,status,stream);
        else split_blas_input(x+t*K,base,lo,call_n*K,status,stream);
        lt_->run_split_k_hi_and_lo(*main_plan,*tail_plan,*lo_plan,
            reinterpret_cast<const uint16_t*>(weights),
            reinterpret_cast<const uint16_t*>(base),
            reinterpret_cast<const uint16_t*>(lo),
            out,K,lt_scratch,lt_bytes,stream);
    }
    return true;
}
bool Q4Blas::try_enqueue_half_pair(const void* first,const void* second,const float* x,float* y,
                                      size_t output_stride,size_t N,size_t M,size_t K,
                                      uint32_t* status,hipStream_t stream) {
    constexpr size_t tokens=512;
    if(!lt_->dense_512_supported || target_rows_!=4096 || N<128 || (N>tokens && N!=2*tokens) ||
       K!=2816 || (M!=2048 && M!=2112))
        return false;
    constexpr size_t library_bytes=4ull<<20;
    const size_t chunk_n=(lt_->fast_1024_ || N<=tokens) ? N : tokens;
    const size_t main_k=lt_->k_slice_step(K);
    const size_t tail_k=K>main_k ? K%main_k : 0;
    auto fetch=[&](size_t k_len) {
        if(auto* p=lt_->dense_plan(M,chunk_n,k_len,K,library_bytes)) return p;
        return lt_->cached_plan(M,chunk_n,k_len,K,M);
    };
    auto* main_plan=fetch(main_k);
    auto* tail_plan=tail_k ? fetch(tail_k) : main_plan;
    auto* lo_plan=K<=main_k ? main_plan : fetch(K);
    if(!main_plan || !tail_plan || !lo_plan ||
       main_plan->workspace>library_bytes || tail_plan->workspace>library_bytes ||
       lo_plan->workspace>library_bytes)
        return false;

    if(!first || !second || !x || !y || !status || uintptr_t(y)%alignof(float) ||
       uintptr_t(x)%alignof(float) || uintptr_t(status)%alignof(uint32_t))
        throw std::invalid_argument("Q4Blas invalid pair pointers");
    if(output_stride<N*M || output_stride>2*tokens*M)
        throw std::invalid_argument("Q4Blas invalid pair output stride");
    const size_t wb=M*(K/32)*18,xb=N*K*sizeof(float),yb=(output_stride+N*M)*sizeof(float);
    if(overlaps(y,yb,first,wb) || overlaps(y,yb,second,wb) || overlaps(y,yb,x,xb) ||
       overlaps(status,4,y,yb) || overlaps(status,4,x,xb) ||
       overlaps(status,4,first,wb) || overlaps(status,4,second,wb))
        throw std::invalid_argument("Q4Blas overlapping pair buffers");

    // The two GEMM chains share inputs and write disjoint output planes.
    // Keep their workspaces disjoint without growing the device arena.
    static_assert(workspace_bytes>=2*1024*2816*sizeof(uint16_t)+
                  2*2112*2816*sizeof(uint16_t)+2*library_bytes);
    bind_half_stream(stream);
    auto& queue=lt_->pair_stream();
    auto* hi=static_cast<uint16_t*>(scratch_);
    auto* lo=hi+N*K;
    auto* w0=lo+N*K;
    auto* w1=w0+M*K;
    auto* compute_scratch=static_cast<unsigned char*>(scratch_)+workspace_bytes-library_bytes;
    auto* auxiliary_scratch=compute_scratch-library_bytes;
    if(lt_->skip_lo_) cast_blas_input_half(x,hi,N*K,status,stream);
    else split_blas_input(x,hi,lo,N*K,status,stream);
    dequant_q4_half_pair_group(first,second,w0,M*K,status,stream,lt_->fast_1024_);
    try {
        hip_check(hipEventRecord(queue.ready,stream));
        hip_check(hipStreamWaitEvent(queue.stream,queue.ready,0));
        for(size_t t=0;t<N;t+=chunk_n) {
            auto* y0=y+t*M;
            auto* y1=y0+output_stride;
            for(size_t k0=0;k0<K;k0+=main_k) {
                const size_t k_len=std::min(main_k,K-k0);
                auto& plan=(k_len==main_k || K<=main_k)?*main_plan:*tail_plan;
                const float beta=k0?1.f:0.f;
                lt_->run(plan,w0+k0,hi+t*K+k0,y0,1.f,beta,compute_scratch,library_bytes,stream);
                lt_->run(plan,w1+k0,hi+t*K+k0,y1,1.f,beta,auxiliary_scratch,library_bytes,queue.stream);
            }
            if(!lt_->skip_lo_) {
                lt_->run(*lo_plan,w0,lo+t*K,y0,1.f/256.f,1.f,compute_scratch,library_bytes,stream);
                lt_->run(*lo_plan,w1,lo+t*K,y1,1.f/256.f,1.f,auxiliary_scratch,library_bytes,queue.stream);
            }
        }
        hip_check(hipEventRecord(queue.done,queue.stream));
        hip_check(hipStreamWaitEvent(stream,queue.done,0));
    }catch(...){
        (void)hipStreamSynchronize(queue.stream);
        throw;
    }
    return true;
}
void Q4Blas::enqueue_ordered(const void* w,const float* x,float* y,
                             int tokens,int rows,int cols,hipStream_t stream,
                             uint32_t* device_status) {
    if(!w || !x || !y || tokens<1 || tokens>1024 || rows<=0 || cols<=0 || cols%32)
        throw std::invalid_argument("Invalid ordered FP32 prefill dimensions");
    const size_t wb=size_t(rows)*(cols/32)*18;
    const size_t xb=size_t(tokens)*cols*sizeof(float), yb=size_t(tokens)*rows*sizeof(float);
    if(uintptr_t(x)%alignof(float) || uintptr_t(y)%alignof(float) ||
       (device_status && uintptr_t(device_status)%alignof(uint32_t)) ||
       overlaps(w,wb,x,xb) || overlaps(w,wb,y,yb) || overlaps(x,xb,y,yb) ||
       (device_status && (overlaps(device_status,4,w,wb) || overlaps(device_status,4,x,xb) || overlaps(device_status,4,y,yb))))
        throw std::invalid_argument("Invalid ordered FP32 prefill buffers");
    bind_half_stream(stream);
    // Route wide FP16-KV dense projections (tokens>512, rows>1024, rows%64==0)
    // through coalesced Q4->FP32 dequant + validated gfx1100 hipBLASLt FP32
    // solution 2073 (0 workspace bytes, exact 16*((row/64)%32) cyclic order).
    // At tokens<=512, fused ordered_q4_gemm bk32 avoids FP32 weight writeback.
    if(lt_ && lt_->has_ordered_f32_algo_ && tokens>512 && rows>1024 && (rows%64)==0) {
        const size_t max_tile_rows=(workspace_bytes/(size_t(cols)*sizeof(float))) & ~size_t(2047);
        if(max_tile_rows>=2048) {
            const int tile_m=int(std::min<size_t>(max_tile_rows,size_t(rows)));
            const int tail_m=rows%tile_m;
            auto* main_plan=lt_->ordered_f32_plan(tile_m,tokens,cols,rows);
            auto* tail_plan=tail_m ? lt_->ordered_f32_plan(tail_m,tokens,cols,rows) : main_plan;
            if(main_plan && tail_plan) {
                auto* wf=static_cast<float*>(scratch_);
                const auto* wbytes=static_cast<const unsigned char*>(w);
                for(int r0=0;r0<rows;r0+=tile_m) {
                    const int count=std::min(tile_m,rows-r0);
                    auto& plan=(count==tile_m)?*main_plan:*tail_plan;
                    dequant_q4_f32_fast(wbytes+size_t(r0)*(cols/32)*18,wf,size_t(count),size_t(cols),device_status,stream);
                    lt_->run(plan,wf,x,y+r0,1.f,0.f,nullptr,0,stream);
                }
                return;
            }
        }
    }
    ordered_q4_gemm(w,x,y,tokens,rows,cols,device_status,stream);
}
void Q4Blas::enqueue(const void* w, const float* x, float* y,
                     size_t N, size_t M, size_t K, hipStream_t stream) {
    constexpr size_t limit = std::numeric_limits<rocblas_int>::max();
    if (!w || !x || !y || !N || !M || !K || K%32 || N>limit || M>limit || K>limit)
        throw std::invalid_argument("Q4Blas invalid pointers/dimensions or incomplete Q4 block");
    if (reinterpret_cast<uintptr_t>(x)%alignof(float) || reinterpret_cast<uintptr_t>(y)%alignof(float))
        throw std::invalid_argument("Q4Blas misaligned FP32 pointer");
    const size_t wb=product(product(M,K/32),18), xb=product(product(N,K),sizeof(float));
    const size_t yb=product(product(N,M),sizeof(float)), row_bytes=product(K,sizeof(float));
    (void)end(w,wb); (void)end(x,xb); (void)end(y,yb);
    if (overlaps(w,wb,x,xb) || overlaps(w,wb,y,yb) || overlaps(x,xb,y,yb))
        throw std::invalid_argument("Q4Blas overlapping buffers");
    const size_t rows=std::min({target_rows_,tile_bytes/row_bytes,M});
    if (!rows) throw std::invalid_argument("Q4Blas K exceeds tile capacity");
    if (bound_ && stream!=stream_) throw std::invalid_argument("Q4Blas stream lifetime violation");
    int device; hip_check(hipGetDevice(&device));
    if (device!=device_) throw std::invalid_argument("Q4Blas device changed");
    hipStreamCaptureStatus capture;
    hip_check(hipStreamIsCapturing(stream,&capture));
    if (capture!=hipStreamCaptureStatusNone) throw std::invalid_argument("Q4Blas capture unsupported");
    ensure_rocblas();
    blas_check(rocblas_set_stream(handle_,stream));
    stream_=stream; bound_=true;
    const float alpha=1.0f, beta=0.0f;
    for (size_t first=0; first<M;) {
        const size_t count=std::min(rows,M-first);
        dequant_q4_blas(static_cast<const unsigned char*>(w)+first*(K/32)*18,
                        static_cast<float*>(scratch_),count,K,stream);
        // Row-major Y = X W^T is column-major Y^T = W X^T.
        blas_check(rocblas_sgemm(handle_,rocblas_operation_transpose,rocblas_operation_none,
            static_cast<rocblas_int>(count),static_cast<rocblas_int>(N),static_cast<rocblas_int>(K),
            &alpha,static_cast<float*>(scratch_),static_cast<rocblas_int>(K),x,
            static_cast<rocblas_int>(K),&beta,y+first,static_cast<rocblas_int>(M)));
        first+=count;
    }
}
}
