#include "g4/blas.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <hipblaslt/hipblaslt.h>
#include <map>
#include <tuple>
#include <iostream>

namespace g4::gpu {
void dequant_q4_blas(const unsigned char*, float*, size_t, size_t, hipStream_t);
void dequant_q4_half(const void*,void*,size_t,uint32_t*,hipStream_t);
void split_blas_input(const float*,void*,void*,size_t,uint32_t*,hipStream_t);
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
    struct Plan {
        hipblasLtMatmulDesc_t op=nullptr;
        hipblasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
        hipblasLtMatmulAlgo_t algo{};
        size_t workspace=0;
        ~Plan(){if(op)hipblasLtMatmulDescDestroy(op);if(a)hipblasLtMatrixLayoutDestroy(a);if(b)hipblasLtMatrixLayoutDestroy(b);if(c)hipblasLtMatrixLayoutDestroy(c);}
    };
    std::map<std::tuple<int,int,int,int>,std::unique_ptr<Plan>> plans;
    static void check(hipblasStatus_t s){if(s!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("hipBLASLt status="+std::to_string(s));}
    LtState(){check(hipblasLtCreate(&handle));}
    ~LtState(){plans.clear();if(handle)hipblasLtDestroy(handle);}
    Plan& get(int M,int N,int K,int ldc,const void* A,const void* B,float* C,void* scratch,size_t bytes,hipStream_t stream){
        const auto key=std::make_tuple(M,N,K,ldc);auto found=plans.find(key);if(found!=plans.end())return *found->second;
        auto p=std::make_unique<Plan>();
        check(hipblasLtMatmulDescCreate(&p->op,HIPBLAS_COMPUTE_32F,HIP_R_32F));
        hipblasOperation_t trans=HIPBLAS_OP_T;check(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        check(hipblasLtMatrixLayoutCreate(&p->a,HIP_R_16F,K,M,K));
        check(hipblasLtMatrixLayoutCreate(&p->b,HIP_R_16F,K,N,K));
        check(hipblasLtMatrixLayoutCreate(&p->c,HIP_R_32F,M,N,ldc));
        hipblasLtMatmulPreference_t pref=nullptr;check(hipblasLtMatmulPreferenceCreate(&pref));
        check(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
        hipblasLtMatmulHeuristicResult_t candidates[32]{};int count=0;
        const auto status=hipblasLtMatmulAlgoGetHeuristic(handle,p->op,p->a,p->b,p->c,p->c,pref,32,candidates,&count);
        hipblasLtMatmulPreferenceDestroy(pref);check(status);if(!count)throw std::runtime_error("hipBLASLt no candidate");
        float fastest=std::numeric_limits<float>::infinity();int best=-1;const float one=1.f,zero=0.f;
        hipEvent_t begin=nullptr,end=nullptr;hip_check(hipEventCreate(&begin));hip_check(hipEventCreate(&end));
        for(int i=0;i<count;++i){
            if(candidates[i].state!=HIPBLAS_STATUS_SUCCESS || candidates[i].workspaceSize>bytes)continue;
            auto run=[&](){return hipblasLtMatmul(handle,p->op,&one,A,p->a,B,p->b,&zero,C,p->c,C,p->c,
                &candidates[i].algo,scratch,bytes,stream);};
            if(run()!=HIPBLAS_STATUS_SUCCESS)continue;
            hip_check(hipEventRecord(begin,stream));for(int trial=0;trial<3;++trial)check(run());
            hip_check(hipEventRecord(end,stream));hip_check(hipEventSynchronize(end));float elapsed=0;hip_check(hipEventElapsedTime(&elapsed,begin,end));
            if(elapsed<fastest){fastest=elapsed;best=i;}
        }
        hipEventDestroy(begin);hipEventDestroy(end);if(best<0)throw std::runtime_error("hipBLASLt tuning failed");
        p->algo=candidates[best].algo;p->workspace=candidates[best].workspaceSize;
        std::cerr<<"hipBLASLt tuned M="<<M<<" N="<<N<<" K="<<K<<" candidates="<<count<<" best="<<best<<" milliseconds="<<fastest/3<<'\n';
        return *plans.emplace(key,std::move(p)).first->second;
    }
    void run(Plan& p,const void* A,const void* B,float* C,float alpha,float beta,void* scratch,size_t bytes,hipStream_t stream){
        check(hipblasLtMatmul(handle,p.op,&alpha,A,p.a,B,p.b,&beta,C,p.c,C,p.c,&p.algo,scratch,bytes,stream));
    }
};
Q4Blas::Q4Blas(size_t target_tile_rows) : target_rows_(target_tile_rows) {
    if (!target_rows_) throw std::invalid_argument("Q4Blas zero target rows");
    hip_check(hipGetDevice(&device_));
    try {
        blas_check(rocblas_create_handle(&handle_));
        hip_check(hipMalloc(&scratch_, workspace_bytes));
        blas_check(rocblas_set_workspace(handle_, static_cast<unsigned char*>(scratch_)+tile_bytes, blas_bytes));
        blas_check(rocblas_set_pointer_mode(handle_, rocblas_pointer_mode_host));
        blas_check(rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed));
        blas_check(rocblas_set_math_mode(handle_, rocblas_default_math));
        lt_=std::make_unique<LtState>();
    } catch (...) {
        if (handle_) (void)rocblas_destroy_handle(handle_);
        if (scratch_) (void)hipFree(scratch_);
        throw;
    }
}
Q4Blas::~Q4Blas() noexcept {
    if (handle_) (void)rocblas_destroy_handle(handle_);
    if (scratch_) (void)hipFree(scratch_);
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
    if(bound_ && stream!=stream_)throw std::invalid_argument("Q4Blas stream lifetime violation");
    int device;hip_check(hipGetDevice(&device));
    if(device!=device_)throw std::invalid_argument("Q4Blas device changed");
    hipStreamCaptureStatus capture;hip_check(hipStreamIsCapturing(stream,&capture));
    if(capture!=hipStreamCaptureStatusNone)throw std::invalid_argument("Q4Blas capture unsupported");
    blas_check(rocblas_set_stream(handle_,stream));stream_=stream;bound_=true;
    auto* base=static_cast<unsigned char*>(scratch_);
    void* hi=base;void* lo=base+(8ull<<20);void* tile=base+(16ull<<20);
    split_blas_input(x,hi,lo,N*K,status,stream);
    const size_t rows=std::min<size_t>({target_rows_,(tile_bytes-(16ull<<20))/(K*2),M});
    const float one=1.f,zero=0.f,correction=1.f/256.f;
    for(size_t first=0;first<M;first+=rows){
        const size_t count=std::min(rows,M-first);
        dequant_q4_half(static_cast<const unsigned char*>(w)+first*(K/32)*18,tile,count*K,status,stream);
        void* lt_scratch=base+tile_bytes;
        auto& plan=lt_->get(count,N,K,M,tile,hi,y+first,lt_scratch,blas_bytes,stream);
        lt_->run(plan,tile,hi,y+first,one,zero,lt_scratch,blas_bytes,stream);
        lt_->run(plan,tile,lo,y+first,correction,one,lt_scratch,blas_bytes,stream);
    }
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
