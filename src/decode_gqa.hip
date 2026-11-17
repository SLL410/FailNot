#include "g4/decode_gqa.hpp"
#include <cmath>
#include <stdexcept>

namespace g4::gpu {
namespace {
// Project-owned adaptation of src/fast_attention.hip tiled_attention and
// merge_body. Only K/V staging and query-head assignment differ.
// Source SHA256: ead5448a1476b3ad42b9195274f05063d7a0592c83a6140f7e2d6d780dab72a2.
__device__ __forceinline__ float sum32(float x) {
    #pragma unroll
    for(int d=16;d;d>>=1)x+=__shfl_down(x,d,32);
    return __shfl(x,0,32);
}
__device__ __forceinline__ float max32(float x) {
    #pragma unroll
    for(int d=16;d;d>>=1)x=fmaxf(x,__shfl_down(x,d,32));
    return __shfl(x,0,32);
}
__global__ __launch_bounds__(256) void gqa_partial(
        const float* __restrict__ q,const __half* __restrict__ k,
        const __half* __restrict__ v,const uint32_t* __restrict__ positions,
        float* __restrict__ scratch,FastAttention a) {
    const int tid=threadIdx.x,lane=tid&31,wave=tid/32;
    const int kh=blockIdx.x,split=blockIdx.y,row=blockIdx.z;
    const int head=kh*8+wave,row_head=row*16+head;
    float* record=scratch+(size_t(row_head)*a.splits+split)*514;
    const uint32_t position=positions[row];
    const uint32_t limit=a.position_upper_bound?a.position_upper_bound:a.capacity;
    const bool valid=position<limit && position<a.capacity;
    const uint32_t end=valid?position+1:0,begin=valid?min(a.kv_begin,end):0;
    const uint32_t length=(end-begin+a.splits-1)/a.splits;
    const uint32_t first=min(end,begin+uint32_t(split)*length),last=min(end,first+length);
    if(!valid || first==last) {
        if(!lane){record[0]=-INFINITY;record[1]=0.f;}
        for(int d=lane;d<512;d+=32)record[2+d]=valid?0.f:NAN;
        return;
    }
    const uint64_t offset=a.separate_caches?a.cache_row_offsets[row]:0;
    k+=offset;v+=offset;
    __shared__ __half panel[16*512];
    __shared__ float scores[8][64],probabilities[8][64];
    float qr[16],acc[16]{};
    #pragma unroll
    for(int d=0;d<16;++d)qr[d]=q[size_t(row_head)*512+lane+d*32];
    float m=-INFINITY,den=0;
    for(uint32_t p=first;p<last;p+=64) {
        for(int base=0;base<64;base+=16) {
            for(int i=tid;i<16*512;i+=256) {
                const uint32_t key=p+base+i/512;
                panel[i]=key<last?k[(size_t(key)*2+kh)*512+i%512]:__float2half(0.f);
            }
            __syncthreads();
            for(int j=0;j<16;++j) {
                float dot=0;
                if(p+base+j<last) {
                    #pragma unroll
                    for(int d=0;d<16;++d)
                        dot=fmaf(qr[d],__half2float(panel[j*512+lane+d*32]),dot);
                }
                dot=sum32(dot);
                if(!lane)scores[wave][base+j]=p+base+j<last?dot:-INFINITY;
            }
            __syncthreads();
        }
        const float x=scores[wave][lane],y=scores[wave][lane+32];
        const float nm=fmaxf(m,max32(fmaxf(x,y)));
        const float alpha=m==-INFINITY?0.f:expf(m-nm);
        const float px=x==-INFINITY?0.f:expf(x-nm);
        const float py=y==-INFINITY?0.f:expf(y-nm);
        probabilities[wave][lane]=px;probabilities[wave][lane+32]=py;
        den=den*alpha+sum32(px+py);m=nm;
        #pragma unroll
        for(int d=0;d<16;++d)acc[d]*=alpha;
        __syncthreads();
        for(int base=0;base<64;base+=16) {
            for(int i=tid;i<16*512;i+=256) {
                const uint32_t key=p+base+i/512;
                panel[i]=key<last?v[(size_t(key)*2+kh)*512+i%512]:__float2half(0.f);
            }
            __syncthreads();
            for(int j=0;j<16;++j)if(p+base+j<last) {
                const float prob=probabilities[wave][base+j];
                #pragma unroll
                for(int d=0;d<16;++d)
                    acc[d]=fmaf(prob,__half2float(panel[j*512+lane+d*32]),acc[d]);
            }
            __syncthreads();
        }
    }
    if(!lane){record[0]=m;record[1]=den;}
    #pragma unroll
    for(int d=0;d<16;++d)record[2+lane+d*32]=acc[d];
}
// Exact 128-thread native merge order, including the four-wave denominator.
__global__ __launch_bounds__(128) void gqa_merge(
        const float* __restrict__ scratch,float* __restrict__ out,int splits) {
    __shared__ float weights[128],partial[4],common_max,common_den;
    const int tid=threadIdx.x,lane=tid&31,wave=tid/32,head=blockIdx.x;
    const float* records=scratch+size_t(head)*splits*514;
    float m=-INFINITY;
    for(int s=tid;s<splits;s+=128)m=fmaxf(m,records[s*514]);
    m=max32(m);
    if(lane==0)partial[wave]=m;
    __syncthreads();
    if(tid==0)common_max=fmaxf(fmaxf(partial[0],partial[1]),fmaxf(partial[2],partial[3]));
    __syncthreads();
    float den=0;
    for(int s=tid;s<splits;s+=128) {
        const float sm=records[s*514],sd=records[s*514+1];
        const float w=sd>0?expf(sm-common_max):0.f;
        weights[s]=w;den=fmaf(w,sd,den);
    }
    den=sum32(den);
    if(lane==0)partial[wave]=den;
    __syncthreads();
    if(tid==0)common_den=(partial[0]+partial[1])+(partial[2]+partial[3]);
    __syncthreads();
    float acc[4]{};
    for(int s=0;s<splits;++s) {
        const float w=weights[s];
        #pragma unroll
        for(int d=0;d<4;++d)acc[d]=fmaf(w,records[s*514+2+tid+d*128],acc[d]);
    }
    #pragma unroll
    for(int d=0;d<4;++d)out[size_t(head)*512+tid+d*128]=common_den?acc[d]/common_den:acc[d];
}
void checked() {
    const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
} // namespace
void fast_attention_gqa(const float* q,const __half* k,const __half* v,
        const uint32_t* positions,float* out,void* scratch,size_t bytes,
        const FastAttention& a,hipStream_t stream) {
    if(a.key_dim!=512 || a.value_dim!=512 || a.query_heads!=16 || a.kv_heads!=2 ||
       a.queries<1 || a.queries>4 || a.window!=0 || a.ring || (a.splits!=32 && a.splits!=64))
        throw std::invalid_argument("GQA attention requires full D512 QH16 KVH2 B1..4 and splits 32/64");
    const size_t need=fast_attention_workspace_bytes(a);
    if(!q || !k || !v || !positions || !out || !scratch || bytes<need ||
       uintptr_t(q)%4 || uintptr_t(k)%2 || uintptr_t(v)%2 || uintptr_t(positions)%4 ||
       uintptr_t(out)%4 || uintptr_t(scratch)%4)
        throw std::invalid_argument("GQA attention invalid buffers or scratch");
    gqa_partial<<<dim3(2,a.splits,a.queries),256,0,stream>>>(q,k,v,positions,static_cast<float*>(scratch),a);
    checked();
    gqa_merge<<<a.queries*16,128,0,stream>>>(static_cast<const float*>(scratch),out,a.splits);
    checked();
}
} // namespace g4::gpu
