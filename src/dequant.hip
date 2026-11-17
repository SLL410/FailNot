#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace g4::gpu {
namespace {
__global__ void q4_blas_dequant(const unsigned char* w, float* out, size_t values) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=values) return;
    const auto* b=w+(i/32)*18;
    // Byte loads support odd-address row slices without unaligned half access.
    const unsigned short bits=static_cast<unsigned short>(b[0]) | (static_cast<unsigned short>(b[1])<<8);
    const float scale=__half2float(__ushort_as_half(bits));
    const unsigned lane=i%32;
    const unsigned packed=b[2+lane%16];
    const int quant=static_cast<int>(lane<16 ? packed&15 : packed>>4)-8;
    out[i]=scale*static_cast<float>(quant);
}
__global__ void q4_blas_half(const unsigned char* w,__half* out,size_t values,uint32_t* status){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=values)return;
    const auto* b=w+(i/32)*18;
    const float scale=__half2float(__ushort_as_half(unsigned(b[0])|(unsigned(b[1])<<8)));
    const unsigned lane=i%32,packed=b[2+lane%16];
    const float exact=scale*float(int(lane<16?packed&15:packed>>4)-8);
    const __half value=__float2half_rn(exact);
    if(!isfinite(exact) || __half2float(value)!=exact)atomicOr(status,8u);
    out[i]=value;
}
__global__ void split_input(const float* x,__half* hi,__half* lo,size_t values,uint32_t* status){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=values)return;
    const float v=x[i];const __half h=__float2half_rn(v);
    if(!isfinite(v) || fabsf(v)>65504.f)atomicOr(status,4u);
    hi[i]=h;lo[i]=__float2half_rn((v-__half2float(h))*256.f);
}
}
void dequant_q4_blas(const unsigned char* w, float* out, size_t rows, size_t cols, hipStream_t stream) {
    const size_t n=rows*cols;
    hipLaunchKernelGGL(q4_blas_dequant,dim3((n+255)/256),dim3(256),0,stream,w,out,n);
    const auto status=hipGetLastError();
    if (status!=hipSuccess) throw std::runtime_error(std::string("Q4Blas dequant: ")+hipGetErrorString(status));
}
void dequant_q4_half(const void* w,void* out,size_t values,uint32_t* status,hipStream_t stream){
    q4_blas_half<<<(values+255)/256,256,0,stream>>>((const unsigned char*)w,(__half*)out,values,status);
    const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
void split_blas_input(const float* x,void* hi,void* lo,size_t values,uint32_t* status,hipStream_t stream){
    split_input<<<(values+255)/256,256,0,stream>>>(x,(__half*)hi,(__half*)lo,values,status);
    const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
}
