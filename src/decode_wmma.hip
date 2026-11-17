#include "g4/decode_wmma.hpp"
#include "g4/q4_exact_unpack.hpp"
#include <hip/hip_fp16.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

// Original epilogue implementation, 2026-11-17. Packed-Q4 row arithmetic is
// adapted from this repository's src/fast_linear.hip packed_gemv, revision
// 1d4122ed925faa52979a4656b66b43d31c16968f068151530a5dc7c05aee1085 (SHA256).
// Exact GELU equation: src/kernels.hip elt, 0.7978845608028654 and 0.044715.
// No external engine code. Gate and up keep separate FP32 dot reductions.
namespace g4::gpu {
namespace {
constexpr int Threads=128;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
using Half16=_Float16 __attribute__((ext_vector_type(16)));
using Float8=float __attribute__((ext_vector_type(8)));
#endif
__global__ __launch_bounds__(Threads) void wmma_vector(const unsigned char* w,const float* x,
             float* y,int rows,int cols,const int32_t* ids,int experts,size_t stride,uint32_t* status) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    const int lane=threadIdx.x&31,wave=threadIdx.x/32,b=blockIdx.y;
    const int row=int(blockIdx.x)*64+wave*16+lane%16;
    const int expert=ids?ids[b]:0;
    if (expert<0 || expert>=experts) {
        if (lane%16==0) {
            atomicOr(status,1u);
            for (int g=0;g<8;++g) {
                const int r=int(blockIdx.x)*64+wave*16+2*g+lane/16;
                if(r<rows)y[size_t(b)*rows+r]=NAN;
            }
        }
        return;
    }
    const auto* input=x+size_t(b)*stride;
    Float8 accum{};
    for (int k0=0;k0<cols;k0+=32) {
        Half16 a0{},a1{},b0,b1,l0,l1;
        bool inexact=false;
        if (row<rows) {
            const auto* p=w+((size_t(expert)*rows+row)*(cols/32)+k0/32)*18;
            const float d=__half2float(__ushort_as_half(uint16_t(p[0])|(uint16_t(p[1])<<8)));
            #pragma unroll
            for (int k=0;k<16;++k) {
                const int packed=p[2+k];const float v0=d*float((packed&15)-8),v1=d*float((packed>>4)-8);
                a0[k]=_Float16(v0);a1[k]=_Float16(v1);
                inexact|=float(a0[k])!=v0 || float(a1[k])!=v1;
            }
        }
        uint32_t bits=inexact?8u:0u;
        #pragma unroll
        for (int k=0;k<16;++k) {
            const float v0=input[k0+k],v1=input[k0+k+16];
            bits|=(!__builtin_isfinite(v0) || !__builtin_isfinite(v1))?2u:0u;
            bits|=(__builtin_fabsf(v0)>65504.f || __builtin_fabsf(v1)>65504.f)?4u:0u;
            b0[k]=_Float16(v0);b1[k]=_Float16(v1);
            l0[k]=_Float16((v0-float(b0[k]))*256.f);
            l1[k]=_Float16((v1-float(b1[k]))*256.f);
        }
        if (bits)atomicOr(status,bits);
        Float8 partial{},correction{};
        partial=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b0,partial);
        partial=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b1,partial);
        correction=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,l0,correction);
        correction=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,l1,correction);
        accum+=partial+correction*(1.f/256.f);
    }
    // Only column zero is useful for a vector. Both lane groups write distinct
    // interleaved rows; unused matrix columns are never read or stored.
    if (lane%16==0) {
        #pragma unroll
        for (int g=0;g<8;++g) {
            const int r=int(blockIdx.x)*64+wave*16+2*g+lane/16;
            if (r<rows) {
                const float value=accum[g];
                if(!__builtin_isfinite(value))atomicOr(status,2u);
                y[size_t(b)*rows+r]=value;
            }
        }
    }
#else
    (void)w;(void)x;(void)y;(void)rows;(void)cols;(void)ids;(void)experts;(void)stride;(void)status;
#endif
}
__device__ __forceinline__ uint32_t packed4(const unsigned char* p) {
    uint32_t q;__builtin_memcpy(&q,__builtin_assume_aligned(p,2),4);return q;
}
__device__ __forceinline__ float scale(const unsigned char* p) {
    __half_raw h;__builtin_memcpy(&h.x,__builtin_assume_aligned(p,2),2);
    const __half v=h;return __half2float(v);
}
__device__ __forceinline__ float4 input4(const float* p) {
    float4 v;__builtin_memcpy(&v,p,16);return v;
}
__device__ __forceinline__ void accumulate(const unsigned char* p,int offset,float4 lo,float4 hi,float* a) {
    const float d=scale(p);const uint32_t q=packed4(p+2+offset);
    a[0]=__builtin_fmaf(d*float(int(q&15)-8),lo.x,a[0]);
    a[1]=__builtin_fmaf(d*float(int((q>>8)&15)-8),lo.y,a[1]);
    a[2]=__builtin_fmaf(d*float(int((q>>16)&15)-8),lo.z,a[2]);
    a[3]=__builtin_fmaf(d*float(int((q>>24)&15)-8),lo.w,a[3]);
    a[0]=__builtin_fmaf(d*float(int((q>>4)&15)-8),hi.x,a[0]);
    a[1]=__builtin_fmaf(d*float(int((q>>12)&15)-8),hi.y,a[1]);
    a[2]=__builtin_fmaf(d*float(int((q>>20)&15)-8),hi.z,a[2]);
    a[3]=__builtin_fmaf(d*float(int((q>>28)&15)-8),hi.w,a[3]);
}
__device__ __forceinline__ float reduce(const float* a) {
    float v=(a[0]+a[1])+(a[2]+a[3]);
    #pragma unroll
    for (int delta=16;delta;delta/=2) v+=__shfl_down(v,delta,32);
    return v;
}
template<bool PairReuse=false>
__global__ __launch_bounds__(Threads) void gate_up(const unsigned char* __restrict__ w,
          const float* __restrict__ x,const int32_t* __restrict__ ids,float* __restrict__ y,
          int experts,int hidden,int cols) {
    const int lane=threadIdx.x&31,row=int(blockIdx.x)*4+threadIdx.x/32;
    const size_t b=size_t(blockIdx.z)*gridDim.y+blockIdx.y;
    if (row>=hidden) return;
    const int e=ids[b];
    if (e<0 || e>=experts) {if (!lane) y[size_t(b)*hidden+row]=NAN;return;}
    int peer=-1;
    if constexpr(PairReuse){
        const int count=gridDim.y,selected=blockIdx.y;
        if(blockIdx.z==1){
            for(int i=0;i<count;++i)if(ids[i]==e)return;
        }else{
            bool owner=true;
            for(int i=0;i<selected;++i)if(ids[i]==e)owner=false;
            if(owner)for(int i=0;i<count;++i)if(ids[count+i]==e){peer=i;break;}
        }
    }
    const int blocks=cols/32;
    const size_t row_bytes=size_t(blocks)*18;
    const auto* gate=w+(size_t(e)*2*hidden+row)*row_bytes;
    const auto* up=gate+size_t(hidden)*row_bytes;
    const auto* xx=x+size_t(blockIdx.z)*cols;
    float a[4]{},c[4]{},pa[4]{},pc[4]{};
    for (int qb=lane>>2;qb<blocks;qb+=8) {
        const int offset=(lane&3)*4;
        const float4 lo=input4(xx+qb*32+offset),hi=input4(xx+qb*32+offset+16);
        accumulate(gate+size_t(qb)*18,offset,lo,hi,a);
        accumulate(up+size_t(qb)*18,offset,lo,hi,c);
        if constexpr(PairReuse)if(peer>=0){
            const float4 pl=input4(x+cols+qb*32+offset),ph=input4(x+cols+qb*32+offset+16);
            accumulate(gate+size_t(qb)*18,offset,pl,ph,pa);
            accumulate(up+size_t(qb)*18,offset,pl,ph,pc);
        }
    }
    const float g=reduce(a),u=reduce(c);
    if (!lane) y[size_t(b)*hidden+row]=0.5f*g*(1+tanhf(0.7978845608028654f*
        (g+0.044715f*g*g*g)))*u;
    if constexpr(PairReuse)if(peer>=0){
        const float pg=reduce(pa),pu=reduce(pc);
        if(!lane){
            const float value=0.5f*pg*(1+tanhf(0.7978845608028654f*(pg+0.044715f*pg*pg*pg)))*pu;
            for(unsigned i=0;i<gridDim.y;++i)if(ids[gridDim.y+i]==e)
                y[(size_t(gridDim.y)+i)*hidden+row]=value;
        }
    }
}
__global__ __launch_bounds__(Threads) void down_scaled(const unsigned char* __restrict__ w,
          const float* __restrict__ x,const int32_t* __restrict__ ids,const float* __restrict__ scales,
          float* __restrict__ y,int experts,int rows,int cols) {
    constexpr int Rows=4;
    const int lane=threadIdx.x&31,b=blockIdx.y;
    const size_t first=size_t(blockIdx.x)*16+(threadIdx.x/32)*Rows;
    if (first>=size_t(rows)) return;
    const int e=ids[b];
    if (e<0 || e>=experts) {
        if (!lane) for (int r=0;r<Rows;++r) if(first+r<size_t(rows)) y[size_t(b)*rows+first+r]=NAN;
        return;
    }
    const int blocks=cols/32;const size_t row_bytes=size_t(blocks)*18;
    const auto* ww=w+(size_t(e)*rows+first)*row_bytes;
    const auto* xx=x+size_t(b)*cols;
    float acc[Rows][4]{};
    for (int qb=lane>>2;qb<blocks;qb+=8) {
        const int offset=(lane&3)*4;
        const float4 lo=input4(xx+qb*32+offset),hi=input4(xx+qb*32+offset+16);
        #pragma unroll
        for (int r=0;r<Rows;++r)
            if (first+r<size_t(rows)) accumulate(ww+size_t(r)*row_bytes+size_t(qb)*18,offset,lo,hi,acc[r]);
    }
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        const float v=reduce(acc[r]);
        if (!lane && first+r<size_t(rows)) y[size_t(b)*rows+first+r]=v*scales[e];
    }
}
// Ordered epilogue reference: fast_misc.hip scale_reduce_experts, SHA256
// 62df00529ed858aabb5bcfa856de5edd784899e0f93bd017dfd03cfb1503e945.
template<int Rows>
__global__ __launch_bounds__(256) void down_reduce(const unsigned char* __restrict__ w,
          const float* __restrict__ x,const int32_t* __restrict__ ids,
          const float* __restrict__ scales,const float* __restrict__ route,
          float* __restrict__ y,int experts,int rows,int cols) {
    #pragma clang fp contract(off)
    __shared__ float results[8][Rows];
    const int lane=threadIdx.x&31,selected=threadIdx.x/32;
    const size_t first=size_t(blockIdx.x)*Rows;
    const size_t token=blockIdx.y;
    const auto* token_ids=ids+token*8;
    const auto* token_route=route+token*8;
    const int expert=token_ids[selected];
    const bool valid=expert>=0 && expert<experts;
    float acc[Rows][4]{};
    if (valid) {
        const int blocks=cols/32;
        const size_t row_bytes=size_t(blocks)*18;
        const auto* ww=w+(size_t(expert)*rows+first)*row_bytes;
        const auto* xx=x+(token*8+selected)*cols;
        for (int qb=lane>>2;qb<blocks;qb+=8) {
            const int offset=(lane&3)*4;
            const float4 lo=input4(xx+qb*32+offset),hi=input4(xx+qb*32+offset+16);
            #pragma unroll
            for (int r=0;r<Rows;++r)
                if (first+r<size_t(rows))
                    accumulate(ww+size_t(r)*row_bytes+size_t(qb)*18,offset,lo,hi,acc[r]);
        }
    }
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        const float v=reduce(acc[r]);
        if (!lane) results[selected][r]=valid?v:NAN;
    }
    __syncthreads();
    if (threadIdx.x<Rows && first+threadIdx.x<size_t(rows)) {
        float sum=0.f;
        #pragma unroll
        for (int e=0;e<8;++e) {
            const int id=token_ids[e];
            const float scaled=id>=0 && id<experts?results[e][threadIdx.x]*scales[id]:NAN;
            sum=__builtin_fmaf(token_route[e],scaled,sum);
        }
        y[token*rows+first+threadIdx.x]=sum;
    }
}
void validate(const void* w,const float* x,const int32_t* ids,const float* y,
              int experts,int selected,int rows,int cols) {
    if (!w || !x || !ids || !y || experts<1 || selected<1 || selected>65535 || rows<1 ||
        cols<1 || cols%32 || uintptr_t(w)%2 || uintptr_t(x)%4 || uintptr_t(ids)%4 || uintptr_t(y)%4)
        throw std::invalid_argument("decode Q4 epilogue invalid arguments");
    const size_t max=std::numeric_limits<size_t>::max();
    if (size_t(rows)>max/size_t(cols/32)/18/size_t(experts) ||
        size_t(rows)>max/4/size_t(selected)) throw std::invalid_argument("decode Q4 extent overflow");
}
void validate_batch(int batch,int input_vectors,int output_vectors,int rows,int cols) {
    if (batch<1 || batch>4) throw std::invalid_argument("decode Q4 batch must be 1..4");
    const size_t max=std::numeric_limits<size_t>::max();
    if (size_t(cols)>max/sizeof(float)/size_t(batch)/size_t(input_vectors) ||
        size_t(rows)>max/sizeof(float)/size_t(batch)/size_t(output_vectors))
        throw std::invalid_argument("decode Q4 batch extent overflow");
}
void checked() {
    const auto e=hipGetLastError();if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
} // namespace
void decode_q4_wmma_vector(const void* w,const float* x,float* out,int rows,int cols,
        int batch,const int32_t* ids,int experts,size_t stride,uint32_t* status,hipStream_t stream) {
    if (!w || !x || !out || !status || rows<1 || rows>INT32_MAX-63 || cols<1 || cols%32 ||
        batch<1 || batch>65535 || experts<1 || (stride && stride<size_t(cols)) ||
        uintptr_t(w)%2 || uintptr_t(x)%4 || uintptr_t(out)%4 || uintptr_t(status)%4 ||
        (ids && uintptr_t(ids)%4)) throw std::invalid_argument("decode WMMA vector invalid arguments");
    const size_t max=std::numeric_limits<size_t>::max();
    if (size_t(rows)>max/size_t(cols/32)/18/size_t(experts) ||
        size_t(rows)>max/4/size_t(batch) ||
        (batch>1 && stride>(max/4-size_t(cols))/size_t(batch-1)))
        throw std::invalid_argument("decode WMMA extent overflow");
    wmma_vector<<<dim3((uint64_t(rows)+63)/64,batch),Threads,0,stream>>>(
        static_cast<const unsigned char*>(w),x,out,rows,cols,ids,experts,stride,status);checked();
}
void decode_q4_expert_gate_up(const void* w,const float* x,const int32_t* ids,float* out,
                             int experts,int selected,int hidden,int cols,hipStream_t stream) {
    decode_q4_expert_gate_up_batch(w,x,ids,out,experts,selected,hidden,cols,1,stream);
}
void decode_q4_expert_gate_up_batch(const void* w,const float* x,const int32_t* ids,float* out,
        int experts,int selected,int hidden,int cols,int batch,hipStream_t stream) {
    if (hidden<1 || hidden>INT32_MAX/2) throw std::invalid_argument("decode Q4 hidden extent");
    validate(w,x,ids,out,experts,selected,2*hidden,cols);
    validate_batch(batch,1,selected,hidden,cols);
    const dim3 grid((uint64_t(hidden)+3)/4,selected,batch);
    if(batch==2)gate_up<true><<<grid,Threads,0,stream>>>(
        static_cast<const unsigned char*>(w),x,ids,out,experts,hidden,cols);
    else gate_up<false><<<grid,Threads,0,stream>>>(
        static_cast<const unsigned char*>(w),x,ids,out,experts,hidden,cols);
    checked();
}
void decode_q4_expert_down_scaled(const void* w,const float* x,const int32_t* ids,
        const float* scales,float* out,int experts,int selected,int rows,int cols,hipStream_t stream) {
    validate(w,x,ids,out,experts,selected,rows,cols);
    if (!scales || uintptr_t(scales)%4) throw std::invalid_argument("decode Q4 scales");
    down_scaled<<<dim3((uint64_t(rows)+15)/16,selected),Threads,0,stream>>>(
        static_cast<const unsigned char*>(w),x,ids,scales,out,experts,rows,cols);checked();
}
void decode_q4_expert_down_reduce(const void* w,const float* x,const int32_t* ids,
        const float* scales,const float* route,float* out,int experts,int rows,int cols,
        int rows_per_cta,hipStream_t stream) {
    decode_q4_expert_down_reduce_batch(w,x,ids,scales,route,out,experts,rows,cols,rows_per_cta,1,stream);
}
void decode_q4_expert_down_reduce_batch(const void* w,const float* x,const int32_t* ids,
        const float* scales,const float* route,float* out,int experts,int rows,int cols,
        int rows_per_cta,int batch,hipStream_t stream) {
    validate(w,x,ids,out,experts,8,rows,cols);
    validate_batch(batch,8,1,rows,cols);
    if (!scales || !route || uintptr_t(scales)%4 || uintptr_t(route)%4 ||
        (rows_per_cta!=2 && rows_per_cta!=4 && rows_per_cta!=8))
        throw std::invalid_argument("decode Q4 down reduction invalid scales/route/tile");
    const auto* packed=static_cast<const unsigned char*>(w);
    const dim3 grid((uint64_t(rows)+rows_per_cta-1)/rows_per_cta,batch);
    if (rows_per_cta==2)
        down_reduce<2><<<grid,256,0,stream>>>(packed,x,ids,scales,route,out,experts,rows,cols);
    else if (rows_per_cta==4)
        down_reduce<4><<<grid,256,0,stream>>>(packed,x,ids,scales,route,out,experts,rows,cols);
    else down_reduce<8><<<grid,256,0,stream>>>(packed,x,ids,scales,route,out,experts,rows,cols);
    checked();
}
} // namespace g4::gpu
