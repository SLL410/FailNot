#include "g4/ggml_prefill.hpp"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-backend-impl.h"
#include <map>
#include <stdexcept>
#include <cmath>

namespace g4::gpu {
namespace {
void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
struct Arena final:ggml_cuda_pool {
    unsigned char* base=nullptr;size_t capacity=128ull<<20,used=0,live=0;
    Arena(){check(hipMalloc(&base,capacity));}
    ~Arena(){if(base)(void)hipFree(base);}
    void* alloc(size_t n,size_t* actual) override {
        n=(n+255)/256*256;
        if(n>capacity-used)throw std::runtime_error("ggml prefill pool capacity exceeded");
        auto* p=base+used;used+=n;++live;*actual=n;return p;
    }
    void free(void*,size_t) override {if(!live)std::terminate();if(!--live)used=0;}
};
ggml_tensor tensor(ggml_type type,void* data,int64_t n0,int64_t n1,int64_t n2=1){
    ggml_tensor t{};t.type=type;t.data=data;
    t.ne[0]=n0;t.ne[1]=n1;t.ne[2]=n2;t.ne[3]=1;
    t.nb[0]=ggml_type_size(type);t.nb[1]=t.nb[0]*n0/ggml_blck_size(type);
    t.nb[2]=t.nb[1]*n1;t.nb[3]=t.nb[2]*n2;return t;
}
// Reproduce the pinned gfx1100 Q4_0 MMQ activation representation, whose
// signed WMMA dot consumes half(d) and int8 q, not the stored correction sum.
// Residual passes remain explicit experiments and require independent gates.
__global__ void residual_q8(const float* x,float* residual,size_t count,uint32_t* status){
    #pragma clang fp contract(off)
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const float v=x[i];float a=fabsf(v);
    for(int d=16;d;d>>=1)a=fmaxf(a,__shfl_xor(a,d,32));
    if(!isfinite(v))atomicOr(status,4u);
    if(a==0.f){residual[i]=0.f;return;}
    const float inv=127.f/a,d=__half2float(__float2half_rn(1.f/inv));
    const float q=roundf(v*inv);
    residual[i]=(v-d*q)*256.f;
}
__global__ void add_correction(float* out,const float* correction,size_t count,float factor){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count)out[i]+=correction[i]*factor;
}
}
struct GgmlPrefill::Impl {
    std::unique_ptr<ggml_backend_cuda_context> ctx;
    ggml_backend_buffer marker{};
    float* scratch=nullptr;
    hipStream_t bound=nullptr;bool bound_set=false;
    Impl(){int device=0;check(hipGetDevice(&device));(void)ggml_cuda_info();
        ctx=std::make_unique<ggml_backend_cuda_context>(device);
        ctx->pools[device][0]=std::make_unique<Arena>();
        marker.usage=GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        check(hipMalloc(&scratch,128ull<<20));}
    ~Impl(){if(bound_set)(void)hipStreamSynchronize(bound);if(scratch)(void)hipFree(scratch);
        if(ctx)ctx->streams[ctx->device][0]=nullptr;}
};
GgmlPrefill::GgmlPrefill():impl_(std::make_unique<Impl>()){}
GgmlPrefill::~GgmlPrefill()=default;
void GgmlPrefill::project(const void* w,const float* x,float* y,int n,int m,int k,
                         const int32_t* ids,int experts,bool per_input,int passes,
                         uint32_t* status,hipStream_t stream){
    if(!w||!x||!y||!status||n<1||n>512||m<1||m>8192||k<1||k>8192||k%32||
       experts<1||experts>128||passes<1||passes>3)
        throw std::invalid_argument("ggml prefill shape or pointers");
    auto& a=*impl_;
    if(a.bound_set&&a.bound!=stream)throw std::invalid_argument("ggml prefill stream changed");
    a.bound=stream;a.bound_set=true;a.ctx->streams[a.ctx->device][0]=stream;
    auto wt=tensor(GGML_TYPE_Q4_0,const_cast<void*>(w),k,m,experts);wt.buffer=&a.marker;
    auto xt=ids?tensor(GGML_TYPE_F32,const_cast<float*>(x),k,per_input?8:1,n):
        tensor(GGML_TYPE_F32,const_cast<float*>(x),k,n);
    auto yt=ids?tensor(GGML_TYPE_F32,y,m,8,n):tensor(GGML_TYPE_F32,y,m,n);
    auto it=tensor(GGML_TYPE_I32,const_cast<int32_t*>(ids),8,n);
    yt.op=ids?GGML_OP_MUL_MAT_ID:GGML_OP_MUL_MAT;
    const size_t input_count=size_t(n)*k*(ids&&per_input?8:1),output_count=size_t(n)*m*(ids?8:1);
    const size_t residual_limit=(64ull<<20)/4;
    if(input_count>residual_limit || output_count>residual_limit)throw std::invalid_argument("ggml prefill scratch extent");
    ggml_cuda_mul_mat_q(*a.ctx,&wt,&xt,ids?&it:nullptr,&yt,nullptr);
    float factor=1.f;
    for(int pass=1;pass<passes;++pass){
        residual_q8<<<(input_count+255)/256,256,0,stream>>>(static_cast<const float*>(xt.data),a.scratch,input_count,status);
        xt.data=a.scratch;yt.data=a.scratch+residual_limit;
        ggml_cuda_mul_mat_q(*a.ctx,&wt,&xt,ids?&it:nullptr,&yt,nullptr);
        factor/=256.f;
        add_correction<<<(output_count+255)/256,256,0,stream>>>(y,static_cast<const float*>(yt.data),output_count,factor);
    }
    check(hipGetLastError());
}
}
