#include "g4/q4_i8x3.hpp"
#include <hip/hip_fp16.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace g4::gpu {
namespace {
// RDNA3 packed-dot intrinsic follows ggml common.cuh at llama.cpp
// 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT). The residual expansion,
// FP32 scales, signed nibble mapping and fused three-term loop are original.
struct alignas(16) Block {float scale[4];int8_t values[3][32];};
static_assert(sizeof(Block)==112);
void require(bool v){if(!v)throw std::invalid_argument("Q4 i8x3 shape, pointer or workspace");}
void checked(){const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
__global__ __launch_bounds__(128) void prepare(const float* input,Block* out,
        int blocks,int vectors,size_t stride,uint32_t* status){
    const int lane=threadIdx.x&31,block=blockIdx.x*4+threadIdx.x/32;
    if(block>=blocks*vectors)return;
    float value=input[size_t(block/blocks)*stride+(block%blocks)*32+lane];
    auto& dst=out[block];
    if(__ballot(!isfinite(value))){
        for(int p=0;p<3;++p){dst.values[p][lane]=0;if(!lane)dst.scale[p]=NAN;}
        if(!lane)atomicOr(status,1u);return;
    }
    float factor=1.f;
    #pragma unroll
    for(int p=0;p<3;++p){
        float maximum=fabsf(value);
        for(int d=16;d;d>>=1)maximum=fmaxf(maximum,__shfl_xor(maximum,d,32));
        const float scale=maximum/127.f,inverse=maximum?127.f/maximum:0.f;
        if(maximum && (!isfinite(maximum) || !isfinite(scale) || !isfinite(inverse) || scale==0.f || scale*factor==0.f)){
            for(int j=p;j<3;++j){dst.values[j][lane]=0;if(!lane)dst.scale[j]=NAN;}
            if(!lane)atomicOr(status,2u);return;
        }
        const int code=maximum?max(-127,min(127,__float2int_rn(value*inverse))):0;
        dst.values[p][lane]=int8_t(code);if(!lane)dst.scale[p]=scale*factor;
        value=__builtin_fmaf(-float(code),scale,value)*256.f;factor*=1.f/256.f;
    }
}
__device__ __forceinline__ uint32_t load32(const void* p){uint32_t v;__builtin_memcpy(&v,__builtin_assume_aligned(p,2),4);return v;}
__device__ __forceinline__ int dot4(uint32_t a,uint32_t b,int sum){
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    return __builtin_amdgcn_sudot4(true,a,true,b,sum,false);
#else
    for(int i=0;i<4;++i)sum+=int(int8_t(a>>(i*8)))*int(int8_t(b>>(i*8)));
    return sum;
#endif
}
template<int Rows,int Pair>
__global__ __launch_bounds__(128) void gemv(const unsigned char* weights,
        const Block* input,float* output,int rows,int blocks,const int32_t* ids,
        int experts,int group){
    const int lane=threadIdx.x&31,b=blockIdx.y*Pair;
    const size_t first=size_t(blockIdx.x)*4*Rows+(threadIdx.x/32)*Rows;
    if(first>=size_t(rows))return;
    const int expert=ids?ids[b]:0;
    if(expert<0 || expert>=experts){
        if(!lane)for(int r=0;r<Rows;++r)if(first+r<size_t(rows))output[size_t(b)*rows+first+r]=NAN;
        return;
    }
    float acc[Pair][Rows][3]{};
    for(int qb=lane>>2;qb<blocks;qb+=8){
        const int offset=(lane&3)*4;
        #pragma unroll
        for(int r=0;r<Rows;++r)if(first+r<size_t(rows)){
            const auto* w=weights+((size_t(expert)*rows+first+r)*blocks+qb)*18;
            uint16_t bits;__builtin_memcpy(&bits,w,2);const float scale=__half2float(__ushort_as_half(bits));
            const uint32_t packed=load32(w+2+offset);
            const uint32_t lo=((packed&0x0f0f0f0fu)+0x78787878u)^0x80808080u;
            const uint32_t hi=(((packed>>4)&0x0f0f0f0fu)+0x78787878u)^0x80808080u;
            #pragma unroll
            for(int b2=0;b2<Pair;++b2){
                const auto& x=input[size_t((b+b2)/group)*blocks+qb];
                #pragma unroll
                for(int p=0;p<3;++p){
                    const int sum=dot4(hi,load32(x.values[p]+offset+16),dot4(lo,load32(x.values[p]+offset),0));
                    acc[b2][r][p]=__builtin_fmaf(scale*x.scale[p],float(sum),acc[b2][r][p]);
                }
            }
        }
    }
    #pragma unroll
    for(int b2=0;b2<Pair;++b2){
        #pragma unroll
        for(int r=0;r<Rows;++r){
            float result[3];
            #pragma unroll
            for(int p=0;p<3;++p){
                float v=acc[b2][r][p];for(int d=16;d;d>>=1)v+=__shfl_down(v,d,32);result[p]=v;
            }
            if(!lane && first+r<size_t(rows))output[size_t(b+b2)*rows+first+r]=(result[0]+result[1])+result[2];
        }
    }
}
}
size_t q4_i8x3_workspace_bytes(int cols,int vectors){
    require(cols>0 && cols%32==0 && vectors>0 && vectors<=65535);
    require(size_t(cols/32)<=std::numeric_limits<size_t>::max()/sizeof(Block)/size_t(vectors));
    require(uint64_t(cols/32)*vectors<=INT32_MAX);
    return size_t(cols/32)*vectors*sizeof(Block);
}
void q4_i8x3_prepare(const float* x,void* workspace,size_t bytes,int cols,
        int vectors,size_t stride,uint32_t* status,hipStream_t stream){
    const auto needed=q4_i8x3_workspace_bytes(cols,vectors);
    require(x && workspace && status && bytes>=needed && uintptr_t(x)%4==0 &&
        uintptr_t(workspace)%16==0 && uintptr_t(status)%4==0 && (vectors==1 || stride>=size_t(cols)));
    require(vectors==1 || stride<=(SIZE_MAX/4-size_t(cols))/size_t(vectors-1));
    prepare<<<(uint64_t(cols/32)*vectors+3)/4,128,0,stream>>>(x,static_cast<Block*>(workspace),cols/32,vectors,stride,status);checked();
}
void q4_i8x3_matvec(const void* w,const void* workspace,size_t bytes,float* out,
        int rows,int cols,int batch,const int32_t* ids,int experts,int group,
        int tile,hipStream_t stream){
    require(w && workspace && out && rows>0 && batch>0 && batch<=65535 && experts>0 && group>0 &&
        uintptr_t(w)%2==0 && uintptr_t(workspace)%16==0 && uintptr_t(out)%4==0 &&
        (!ids || uintptr_t(ids)%4==0) && (tile==1 || tile==4));
    const int vectors=int((int64_t(batch)+group-1)/group);
    require(bytes>=q4_i8x3_workspace_bytes(cols,vectors));
    require(size_t(rows)<=SIZE_MAX/size_t(cols/32)/18/size_t(experts));
    require(size_t(rows)<=SIZE_MAX/4/size_t(batch));
    const auto* weights=static_cast<const unsigned char*>(w);const auto* input=static_cast<const Block*>(workspace);
    if(!ids && batch==2 && group==1 && tile==1)
        gemv<1,2><<<(uint64_t(rows)+3)/4,128,0,stream>>>(weights,input,out,rows,cols/32,ids,experts,group);
    else if(tile==4)gemv<4,1><<<dim3((uint64_t(rows)+15)/16,batch),128,0,stream>>>(weights,input,out,rows,cols/32,ids,experts,group);
    else gemv<1,1><<<dim3((uint64_t(rows)+3)/4,batch),128,0,stream>>>(weights,input,out,rows,cols/32,ids,experts,group);
    checked();
}
}
