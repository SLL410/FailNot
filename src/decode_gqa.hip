#include "g4/decode_gqa.hpp"
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace g4::gpu {
namespace {
// Project-owned low-LDS register-only RDNA3/wave32 global GQA decode kernels
// (D=512, QH=16, KVH=2). Avoids high-LDS panel staging barriers that starve
// wave streaming on gfx1100.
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

union Pack4Half {
    uint2 u;
    __half2 h[2];
    __half s[4];
};

union Pack8Half {
    uint4 u;
    __half2 h[4];
};

template<bool Aligned8,bool Aligned4>
__device__ __forceinline__ Pack4Half load_4half(const __half* __restrict__ ptr) {
    Pack4Half p;
    if constexpr(Aligned8) {
        p.u=*reinterpret_cast<const uint2*>(ptr);
    } else if constexpr(Aligned4) {
        const __half2* hp=reinterpret_cast<const __half2*>(ptr);
        p.h[0]=hp[0];
        p.h[1]=hp[1];
    } else {
        p.s[0]=ptr[0]; p.s[1]=ptr[1]; p.s[2]=ptr[2]; p.s[3]=ptr[3];
    }
    return p;
}

// Bitwise-exact register-group partial kernel (H=2 heads/CTA, 128 threads,
// ~1.1 KB LDS, 16 waves/SIMD). Preserves native lane+32*d QK order and
// ascending-key FP32 V order while adding parallel 2-wave softmax and 4-key
// coalesced uint2 V prefetching.
template<bool Aligned8,bool Aligned4>
__global__ __launch_bounds__(128) void packed_partial(
        const float* __restrict__ q,const __half* __restrict__ k,
        const __half* __restrict__ v,const uint32_t* __restrict__ positions,
        float* __restrict__ scratch,FastAttention a) {
    constexpr int H=2;
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const int group=blockIdx.x,split=blockIdx.y,row=blockIdx.z;
    const int head=group*H,kh=head>>3;
    const uint32_t position=positions[row];
    const uint32_t limit=a.position_upper_bound?a.position_upper_bound:a.capacity;
    const bool valid=position<limit && position<a.capacity;
    const uint32_t end=valid?position+1:0,begin=valid?min(a.kv_begin,end):0;
    const uint32_t length=(end-begin+a.splits-1)/a.splits;
    const uint32_t first=min(end,begin+uint32_t(split)*length),last=min(end,first+length);
    if(!valid || first==last) {
        #pragma unroll
        for(int h=0;h<H;++h) {
            float* r=scratch+(size_t(row*16+head+h)*a.splits+split)*514;
            if(!tid){r[0]=-INFINITY;r[1]=0.f;}
            const float fill=valid?0.f:NAN;
            for(int d=tid;d<512;d+=128)r[2+d]=fill;
        }
        return;
    }
    const int32_t* __restrict__ pt = a.page_table
        ? (a.page_table + size_t(a.page_sessions[row]) * a.page_table_stride)
        : nullptr;
    auto map_pos = [&](uint32_t pos) -> uint32_t {
        return pt ? ((uint32_t(pt[pos >> 6]) << 6) | (pos & 63u)) : pos;
    };
    const uint64_t offset=(!pt && a.separate_caches)?a.cache_row_offsets[row]:0;
    const __half* __restrict__ k_base=k+offset;
    const __half* __restrict__ v_base=v+offset;
    __shared__ float scores[H][64],probabilities[H][64],alpha[H],maxima[H],denoms[H];
    float qr[H][16],acc[H][4]{};
    float mw=-INFINITY,denw=0.f;
    #pragma unroll
    for(int h=0;h<H;++h) {
        const float* __restrict__ qrow=q+size_t(row*16+head+h)*512+lane;
        #pragma unroll
        for(int d=0;d<8;++d) {
            qr[h][2*d]=qrow[d*64];
            qr[h][2*d+1]=qrow[d*64+32];
        }
    }
    for(uint32_t p=first;p<last;p+=64) {
        const int count=int(min(64u,last-p));
        for(int j=wave;j<64;j+=4) {
            float dot[H]{};
            if(j<count) {
                const uint32_t phys=map_pos(p+uint32_t(j));
                const __half* __restrict__ krow=k_base+(size_t(phys)*2+kh)*512+lane;
                #pragma unroll
                for(int d=0;d<8;++d) {
                    const float x=__half2float(krow[d*64]);
                    const float y=__half2float(krow[d*64+32]);
                    #pragma unroll
                    for(int h=0;h<H;++h) {
                        dot[h]=fmaf(qr[h][2*d],x,dot[h]);
                        dot[h]=fmaf(qr[h][2*d+1],y,dot[h]);
                    }
                }
            }
            #pragma unroll
            for(int h=0;h<H;++h) {
                dot[h]=sum32(dot[h]);
                if(!lane)scores[h][j]=j<count?dot[h]:-INFINITY;
            }
        }
        __syncthreads();
        // Parallel 2-wave softmax (wave 0 handles head 0, wave 1 handles head 1).
        if(wave<H) {
            const float x=scores[wave][lane],y=scores[wave][lane+32];
            const float nm=fmaxf(mw,max32(fmaxf(x,y)));
            const float scale=mw==-INFINITY?0.f:expf(mw-nm);
            const float px=x==-INFINITY?0.f:expf(x-nm),py=y==-INFINITY?0.f:expf(y-nm);
            probabilities[wave][lane]=px;
            probabilities[wave][lane+32]=py;
            denw=denw*scale+sum32(px+py);
            mw=nm;
            if(!lane){alpha[wave]=scale;maxima[wave]=nm;denoms[wave]=denw;}
        }
        __syncthreads();
        #pragma unroll
        for(int h=0;h<H;++h) {
            const float sc=alpha[h];
            #pragma unroll
            for(int d=0;d<4;++d)acc[h][d]*=sc;
        }
        // 4-key coalesced uint2 V prefetch (4*tid..4*tid+3), ascending FMA order.
        const int col4=tid*4;
        int j=0;
        for(;j+3<count;j+=4) {
            Pack4Half vr[4];
            float pr[H][4];
            #pragma unroll
            for(int u=0;u<4;++u) {
                const uint32_t phys=map_pos(p+uint32_t(j+u));
                vr[u]=load_4half<Aligned8,Aligned4>(v_base+(size_t(phys)*2+kh)*512+col4);
                #pragma unroll
                for(int h=0;h<H;++h)pr[h][u]=probabilities[h][j+u];
            }
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
            #pragma unroll
            for(int u=0;u<4;++u) {
                const float2 lo=__half22float2(vr[u].h[0]);
                const float2 hi=__half22float2(vr[u].h[1]);
                #pragma unroll
                for(int h=0;h<H;++h) {
                    const float prob=pr[h][u];
                    acc[h][0]=fmaf(prob,lo.x,acc[h][0]);
                    acc[h][1]=fmaf(prob,lo.y,acc[h][1]);
                    acc[h][2]=fmaf(prob,hi.x,acc[h][2]);
                    acc[h][3]=fmaf(prob,hi.y,acc[h][3]);
                }
            }
        }
        for(;j<count;++j) {
            const uint32_t phys=map_pos(p+uint32_t(j));
            const Pack4Half vr=load_4half<Aligned8,Aligned4>(v_base+(size_t(phys)*2+kh)*512+col4);
            const float2 lo=__half22float2(vr.h[0]);
            const float2 hi=__half22float2(vr.h[1]);
            #pragma unroll
            for(int h=0;h<H;++h) {
                const float prob=probabilities[h][j];
                acc[h][0]=fmaf(prob,lo.x,acc[h][0]);
                acc[h][1]=fmaf(prob,lo.y,acc[h][1]);
                acc[h][2]=fmaf(prob,hi.x,acc[h][2]);
                acc[h][3]=fmaf(prob,hi.y,acc[h][3]);
            }
        }
        __syncthreads();
    }
    const int col4=tid*4;
    #pragma unroll
    for(int h=0;h<H;++h) {
        float* __restrict__ r=scratch+(size_t(row*16+head+h)*a.splits+split)*514;
        if(!tid){r[0]=maxima[h];r[1]=denoms[h];}
        r[2+col4]=acc[h][0];
        r[2+col4+1]=acc[h][1];
        r[2+col4+2]=acc[h][2];
        r[2+col4+3]=acc[h][3];
    }
}

// Single-launch register-only GQA decode (H=2 for B=1, H=4 for B=2..4).
// Uses two 128-bit uint4 K loads per key (8x fewer K load instructions),
// 4-key prefetched uint2 V loads, 1.1-2.1 KB LDS (zero panel barriers),
// and lock-free agent-scope last-block merge across splits.
// Identical per-head FP32 math across H=2 and H=4 preserves B=1==B=4 equality.
template<int H,bool Aligned16>
__global__ __launch_bounds__(128) void gqa_single_partial(
        const float* __restrict__ q,const __half* __restrict__ k,
        const __half* __restrict__ v,const uint32_t* __restrict__ positions,
        float* __restrict__ out,float* __restrict__ scratch,
        FastAttention a,uint32_t* __restrict__ counters) {
    static_assert(H==2 || H==4,"H must be 2 or 4");
    constexpr int Groups=16/H;
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const int group=blockIdx.x,split=blockIdx.y,row=blockIdx.z;
    const int head0=group*H,kh=head0>>3;
    const int splits=a.splits;
    const int col4=tid*4;

    __shared__ union {
        struct {
            float scores[H][64],probs[H][64],alpha[H],maxima[H],denoms[H];
        } p;
        struct {
            float weights[H][128],partial[4],common_max[H],common_den[H];
        } m;
    } smem;
    __shared__ bool is_last;

    auto finish_last_block=[&]() {
        if(splits==1)return;
        const int counter_idx=row*Groups+group;
        __threadfence();
        __syncthreads();
        if(tid==0) {
            const uint32_t prev=__hip_atomic_fetch_add(
                counters+counter_idx,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
            is_last=(prev==uint32_t(splits-1));
        }
        __syncthreads();
        if(!is_last)return;
        (void)__hip_atomic_load(counters+counter_idx,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
        if(splits<=32) {
            if(wave<H) {
                volatile const float* recs=scratch+size_t(row*16+head0+wave)*splits*514;
                const float sm=lane<splits?recs[size_t(lane)*514]:-INFINITY;
                const float sd=lane<splits?recs[size_t(lane)*514+1]:0.f;
                const float cm=max32(sm);
                const float w=(lane<splits && sd>0.f)?expf(sm-cm):0.f;
                if(lane<splits)smem.m.weights[wave][lane]=w;
                const float cd=sum32(fmaf(w,sd,0.f));
                if(!lane){smem.m.common_max[wave]=cm;smem.m.common_den[wave]=cd;}
            }
            __syncthreads();
        } else {
            #pragma unroll
            for(int h=0;h<H;++h) {
                volatile const float* recs=scratch+size_t(row*16+head0+h)*splits*514;
                float mx=-INFINITY;
                for(int s=tid;s<splits;s+=128)mx=fmaxf(mx,recs[size_t(s)*514]);
                mx=max32(mx);
                if(!lane)smem.m.partial[wave]=mx;
                __syncthreads();
                if(!tid)smem.m.common_max[h]=fmaxf(fmaxf(smem.m.partial[0],smem.m.partial[1]),
                                                   fmaxf(smem.m.partial[2],smem.m.partial[3]));
                __syncthreads();
                float dn=0.f;
                for(int s=tid;s<splits;s+=128) {
                    const float sm=recs[size_t(s)*514],sd=recs[size_t(s)*514+1];
                    const float w=sd>0.f?expf(sm-smem.m.common_max[h]):0.f;
                    smem.m.weights[h][s]=w;
                    dn=fmaf(w,sd,dn);
                }
                dn=sum32(dn);
                if(!lane)smem.m.partial[wave]=dn;
                __syncthreads();
                if(!tid)smem.m.common_den[h]=(smem.m.partial[0]+smem.m.partial[1])+
                                             (smem.m.partial[2]+smem.m.partial[3]);
                __syncthreads();
            }
        }
        #pragma unroll
        for(int h=0;h<H;++h) {
            volatile const float* recs=scratch+size_t(row*16+head0+h)*splits*514;
            float macc[4]{};
            int s=0;
            for(;s+3<splits;s+=4) {
                const float w0=smem.m.weights[h][s],w1=smem.m.weights[h][s+1],
                            w2=smem.m.weights[h][s+2],w3=smem.m.weights[h][s+3];
                volatile const float* r0=recs+size_t(s)*514+2+col4;
                volatile const float* r1=r0+514;
                volatile const float* r2=r1+514;
                volatile const float* r3=r2+514;
                #pragma unroll
                for(int d=0;d<4;++d) {
                    macc[d]=fmaf(w3,r3[d],fmaf(w2,r2[d],fmaf(w1,r1[d],fmaf(w0,r0[d],macc[d]))));
                }
            }
            for(;s<splits;++s) {
                const float w=smem.m.weights[h][s];
                volatile const float* r=recs+size_t(s)*514+2+col4;
                #pragma unroll
                for(int d=0;d<4;++d)macc[d]=fmaf(w,r[d],macc[d]);
            }
            const float cd=smem.m.common_den[h];
            float* __restrict__ dst=out+size_t(row*16+head0+h)*512+col4;
            #pragma unroll
            for(int d=0;d<4;++d)dst[d]=cd?macc[d]/cd:macc[d];
        }
        __syncthreads();
        if(tid==0)
            __hip_atomic_store(counters+counter_idx,0u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
    };

    const uint32_t position=positions[row];
    const uint32_t limit=a.position_upper_bound?a.position_upper_bound:a.capacity;
    const bool valid=position<limit && position<a.capacity;
    const uint32_t end=valid?position+1:0,begin=valid?min(a.kv_begin,end):0;
    const uint32_t length=(end-begin+splits-1)/splits;
    const uint32_t first=min(end,begin+uint32_t(split)*length),last=min(end,first+length);
    if(!valid || first==last) {
        const float fill=valid?0.f:NAN;
        #pragma unroll
        for(int h=0;h<H;++h) {
            if(splits>1) {
                volatile float* r=scratch+(size_t(row*16+head0+h)*splits+split)*514;
                if(!tid){r[0]=-INFINITY;r[1]=0.f;}
                #pragma unroll
                for(int d=0;d<4;++d)r[2+col4+d]=fill;
            } else {
                float* __restrict__ dst=out+size_t(row*16+head0+h)*512+col4;
                #pragma unroll
                for(int d=0;d<4;++d)dst[d]=fill;
            }
        }
        finish_last_block();
        return;
    }

    const int32_t* __restrict__ pt = a.page_table
        ? (a.page_table + size_t(a.page_sessions[row]) * a.page_table_stride)
        : nullptr;
    auto map_pos = [&](uint32_t pos) -> uint32_t {
        return pt ? ((uint32_t(pt[pos >> 6]) << 6) | (pos & 63u)) : pos;
    };
    const uint64_t offset=(!pt && a.separate_caches)?a.cache_row_offsets[row]:0;
    const __half* __restrict__ k_base=k+offset;
    const __half* __restrict__ v_base=v+offset;

    float qr[H][16],acc[H][4]{};
    float mw=-INFINITY,denw=0.f;
    #pragma unroll
    for(int h=0;h<H;++h) {
        const float* __restrict__ qrow=q+size_t(row*16+head0+h)*512;
        #pragma unroll
        for(int d=0;d<8;++d) {
            qr[h][d]=qrow[lane*8+d];
            qr[h][8+d]=qrow[256+lane*8+d];
        }
    }

    for(uint32_t p=first;p<last;p+=64) {
        const int count=int(min(64u,last-p));
        for(int j=wave;j<64;j+=4) {
            float dot[H]{};
            if(j<count) {
                const uint32_t phys=map_pos(p+uint32_t(j));
                const __half* __restrict__ krow=k_base+(size_t(phys)*2+kh)*512;
                Pack8Half k_lo,k_hi;
                if constexpr(Aligned16) {
                    k_lo.u=reinterpret_cast<const uint4*>(krow)[lane];
                    k_hi.u=reinterpret_cast<const uint4*>(krow+256)[lane];
                } else {
                    #pragma unroll
                    for(int c=0;c<4;++c) {
                        k_lo.h[c]=__halves2half2(krow[lane*8+c*2],krow[lane*8+c*2+1]);
                        k_hi.h[c]=__halves2half2(krow[256+lane*8+c*2],krow[256+lane*8+c*2+1]);
                    }
                }
                #pragma unroll
                for(int c=0;c<4;++c) {
                    const float2 f0=__half22float2(k_lo.h[c]);
                    #pragma unroll
                    for(int h=0;h<H;++h) {
                        dot[h]=fmaf(qr[h][c*2],f0.x,dot[h]);
                        dot[h]=fmaf(qr[h][c*2+1],f0.y,dot[h]);
                    }
                }
                #pragma unroll
                for(int c=0;c<4;++c) {
                    const float2 f1=__half22float2(k_hi.h[c]);
                    #pragma unroll
                    for(int h=0;h<H;++h) {
                        dot[h]=fmaf(qr[h][8+c*2],f1.x,dot[h]);
                        dot[h]=fmaf(qr[h][8+c*2+1],f1.y,dot[h]);
                    }
                }
            }
            #pragma unroll
            for(int h=0;h<H;++h) {
                dot[h]=sum32(dot[h]);
                if(!lane)smem.p.scores[h][j]=j<count?dot[h]:-INFINITY;
            }
        }
        __syncthreads();
        if(wave<H) {
            const float x=smem.p.scores[wave][lane],y=smem.p.scores[wave][lane+32];
            const float nm=fmaxf(mw,max32(fmaxf(x,y)));
            const float scale=mw==-INFINITY?0.f:expf(mw-nm);
            const float px=x==-INFINITY?0.f:expf(x-nm),py=y==-INFINITY?0.f:expf(y-nm);
            smem.p.probs[wave][lane]=px;
            smem.p.probs[wave][lane+32]=py;
            denw=denw*scale+sum32(px+py);
            mw=nm;
            if(!lane){smem.p.alpha[wave]=scale;smem.p.maxima[wave]=nm;smem.p.denoms[wave]=denw;}
        }
        __syncthreads();
        #pragma unroll
        for(int h=0;h<H;++h) {
            const float sc=smem.p.alpha[h];
            #pragma unroll
            for(int d=0;d<4;++d)acc[h][d]*=sc;
        }
        int j=0;
        for(;j+3<count;j+=4) {
            Pack4Half vr[4];
            #pragma unroll
            for(int u=0;u<4;++u) {
                const uint32_t phys=map_pos(p+uint32_t(j+u));
                vr[u]=load_4half<Aligned16,Aligned16>(v_base+(size_t(phys)*2+kh)*512+col4);
            }
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
            #pragma unroll
            for(int u=0;u<4;++u) {
                const float2 lo=__half22float2(vr[u].h[0]);
                const float2 hi=__half22float2(vr[u].h[1]);
                #pragma unroll
                for(int h=0;h<H;++h) {
                    const float prob=smem.p.probs[h][j+u];
                    acc[h][0]=fmaf(prob,lo.x,acc[h][0]);
                    acc[h][1]=fmaf(prob,lo.y,acc[h][1]);
                    acc[h][2]=fmaf(prob,hi.x,acc[h][2]);
                    acc[h][3]=fmaf(prob,hi.y,acc[h][3]);
                }
            }
        }
        for(;j<count;++j) {
            const uint32_t phys=map_pos(p+uint32_t(j));
            const Pack4Half vr=load_4half<Aligned16,Aligned16>(v_base+(size_t(phys)*2+kh)*512+col4);
            const float2 lo=__half22float2(vr.h[0]);
            const float2 hi=__half22float2(vr.h[1]);
            #pragma unroll
            for(int h=0;h<H;++h) {
                const float prob=smem.p.probs[h][j];
                acc[h][0]=fmaf(prob,lo.x,acc[h][0]);
                acc[h][1]=fmaf(prob,lo.y,acc[h][1]);
                acc[h][2]=fmaf(prob,hi.x,acc[h][2]);
                acc[h][3]=fmaf(prob,hi.y,acc[h][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for(int h=0;h<H;++h) {
        if(splits>1) {
            volatile float* r=scratch+(size_t(row*16+head0+h)*splits+split)*514;
            if(!tid){r[0]=smem.p.maxima[h];r[1]=smem.p.denoms[h];}
            #pragma unroll
            for(int d=0;d<4;++d)r[2+col4+d]=acc[h][d];
        } else {
            const float dn=smem.p.denoms[h];
            float* __restrict__ dst=out+size_t(row*16+head0+h)*512+col4;
            #pragma unroll
            for(int d=0;d<4;++d)dst[d]=dn?acc[h][d]/dn:acc[h][d];
        }
    }
    finish_last_block();
}

// Zero-LDS, zero-barrier multi-wave GQA decode partial (D=512, QH=16, KVH=2).
// Waves=8 (256 threads) puts all 8 Q heads sharing 1 KV head on the same CU
// so K/V cache lines hit L0/L1 at 1.0x DRAM traffic without LDS or barriers.
// Waves=4 (128 threads) splits each KV head into 2 CTAs (selectable for A/B).
// Each wave owns 1 Q head in registers (qr[16] + acc[16]), processes 4 keys
// per iteration with 128-bit uint4 K/V loads and dual-issue FP32 FMAs.
template<int Waves,bool Aligned16>
__global__ __launch_bounds__(Waves*32) void gqa_wave_partial(
        const float* __restrict__ q,const __half* __restrict__ k,
        const __half* __restrict__ v,const uint32_t* __restrict__ positions,
        float* __restrict__ out,float* __restrict__ scratch,FastAttention a) {
    static_assert(Waves==4 || Waves==8,"Waves must be 4 or 8");
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const int group=blockIdx.x,split=blockIdx.y,row=blockIdx.z;
    const int head=group*Waves+wave;
    const int kh=head>>3;
    const int splits=a.splits;

    const uint32_t position=positions[row];
    const uint32_t limit=a.position_upper_bound?a.position_upper_bound:a.capacity;
    const bool valid=position<limit && position<a.capacity;
    const uint32_t end=valid?position+1:0,begin=valid?min(a.kv_begin,end):0;
    const uint32_t length=(end-begin+uint32_t(splits)-1u)/uint32_t(splits);
    const uint32_t first=min(end,begin+uint32_t(split)*length);
    const uint32_t last=min(end,first+length);
    if(!valid || first==last) {
        const float fill=valid?0.f:NAN;
        if(splits>1) {
            float* __restrict__ r=scratch+(size_t(row*16+head)*splits+split)*514;
            if(!lane){r[0]=-INFINITY;r[1]=0.f;}
            float* __restrict__ d0=r+2+lane*8;
            float* __restrict__ d1=d0+256;
            #pragma unroll
            for(int c=0;c<8;++c){d0[c]=fill;d1[c]=fill;}
        } else {
            float* __restrict__ d0=out+size_t(row*16+head)*512+lane*8;
            float* __restrict__ d1=d0+256;
            #pragma unroll
            for(int c=0;c<8;++c){d0[c]=fill;d1[c]=fill;}
        }
        return;
    }

    const int32_t* __restrict__ pt = a.page_table
        ? (a.page_table + size_t(a.page_sessions[row]) * a.page_table_stride)
        : nullptr;
    const uint64_t offset=(!pt && a.separate_caches)?a.cache_row_offsets[row]:0;
    const __half* __restrict__ k_base=k+offset;
    const __half* __restrict__ v_base=v+offset;

    float qr[16],acc[16]{};
    const float* __restrict__ qrow=q+size_t(row*16+head)*512;
    #pragma unroll
    for(int c=0;c<8;++c) {
        qr[c]=qrow[lane*8+c];
        qr[8+c]=qrow[256+lane*8+c];
    }

    auto load_8half=[&](const __half* __restrict__ base) -> Pack8Half {
        Pack8Half pk;
        if constexpr(Aligned16) {
            pk.u=reinterpret_cast<const uint4*>(base)[lane];
        } else {
            const __half* p=base+lane*8;
            #pragma unroll
            for(int c=0;c<4;++c)pk.h[c]=__halves2half2(p[c*2],p[c*2+1]);
        }
        return pk;
    };

    auto dot_key=[&](const Pack8Half& lo,const Pack8Half& hi) -> float {
        float d0=0.f,d1=0.f;
        #pragma unroll
        for(int c=0;c<4;++c) {
            const float2 f0=__half22float2(lo.h[c]);
            d0=fmaf(qr[c*2],f0.x,d0);
            d1=fmaf(qr[c*2+1],f0.y,d1);
        }
        #pragma unroll
        for(int c=0;c<4;++c) {
            const float2 f1=__half22float2(hi.h[c]);
            d0=fmaf(qr[8+c*2],f1.x,d0);
            d1=fmaf(qr[8+c*2+1],f1.y,d1);
        }
        return sum32(d0+d1);
    };

    auto fma_val=[&](float prob,const Pack8Half& lo,const Pack8Half& hi) {
        #pragma unroll
        for(int c=0;c<4;++c) {
            const float2 f0=__half22float2(lo.h[c]);
            acc[c*2]=fmaf(prob,f0.x,acc[c*2]);
            acc[c*2+1]=fmaf(prob,f0.y,acc[c*2+1]);
        }
        #pragma unroll
        for(int c=0;c<4;++c) {
            const float2 f1=__half22float2(hi.h[c]);
            acc[8+c*2]=fmaf(prob,f1.x,acc[8+c*2]);
            acc[8+c*2+1]=fmaf(prob,f1.y,acc[8+c*2+1]);
        }
    };

    float m=-INFINITY,den=0.f;
    uint32_t p=first;
    // Outer page-chunk loop: when non-paged (pt==nullptr) executes once over
    // [first, last); when paged (64-token pages) resolves 1 page ID per 64 tokens
    // so the inner software-pipelined 4-key loop runs at full contiguous speed!
    while(p<last) {
        const uint32_t chunk_end = pt ? min(last, (p & ~63u) + 64u) : last;
        const uint32_t phys_start = pt ? ((uint32_t(pt[p >> 6]) << 6) | (p & 63u)) : p;
        const __half* __restrict__ k_ptr=k_base+(size_t(phys_start)*2+kh)*512;
        const __half* __restrict__ v_ptr=v_base+(size_t(phys_start)*2+kh)*512;
        // Software-pipelined 4-key loop: hides k2/k3 behind s1, hides v0/v1 behind
        // expf()+rescale softmax (~70 cycles), and hides v2/v3 behind v0/v1 FMAs,
        // staying <= 96 VGPRs (16 waves/SIMD, 0 spills, 0 B LDS, 0 barriers).
        for(;p+3<chunk_end;p+=4) {
            const Pack8Half k0_lo=load_8half(k_ptr),k0_hi=load_8half(k_ptr+256);
            const Pack8Half k1_lo=load_8half(k_ptr+1024),k1_hi=load_8half(k_ptr+1280);
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
            const float s0=dot_key(k0_lo,k0_hi);
            const Pack8Half k2_lo=load_8half(k_ptr+2048),k2_hi=load_8half(k_ptr+2304);
            const float s1=dot_key(k1_lo,k1_hi);
            const Pack8Half k3_lo=load_8half(k_ptr+3072),k3_hi=load_8half(k_ptr+3328);
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
            const float s2=dot_key(k2_lo,k2_hi);
            // Issue v0/v1 loads right before softmax+rescale to hide V latency.
            const Pack8Half v0_lo=load_8half(v_ptr),v0_hi=load_8half(v_ptr+256);
            const float s3=dot_key(k3_lo,k3_hi);
            const Pack8Half v1_lo=load_8half(v_ptr+1024),v1_hi=load_8half(v_ptr+1280);

            const float nm=fmaxf(m,fmaxf(fmaxf(s0,s1),fmaxf(s2,s3)));
            const float alpha=(m==-INFINITY)?0.f:expf(m-nm);
            const float p0=(s0==-INFINITY)?0.f:expf(s0-nm);
            const float p1=(s1==-INFINITY)?0.f:expf(s1-nm);
            const float p2=(s2==-INFINITY)?0.f:expf(s2-nm);
            const float p3=(s3==-INFINITY)?0.f:expf(s3-nm);
            den=den*alpha+((p0+p1)+(p2+p3));
            m=nm;
            #pragma unroll
            for(int c=0;c<16;++c)acc[c]*=alpha;

            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
            fma_val(p0,v0_lo,v0_hi);
            const Pack8Half v2_lo=load_8half(v_ptr+2048),v2_hi=load_8half(v_ptr+2304);
            fma_val(p1,v1_lo,v1_hi);
            const Pack8Half v3_lo=load_8half(v_ptr+3072),v3_hi=load_8half(v_ptr+3328);
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
            fma_val(p2,v2_lo,v2_hi);
            fma_val(p3,v3_lo,v3_hi);
            k_ptr+=4096;
            v_ptr+=4096;
        }
        for(;p<chunk_end;++p) {
            const Pack8Half k_lo=load_8half(k_ptr),k_hi=load_8half(k_ptr+256);
            const float s=dot_key(k_lo,k_hi);
            const Pack8Half v_lo=load_8half(v_ptr),v_hi=load_8half(v_ptr+256);
            const float nm=fmaxf(m,s);
            const float alpha=(m==-INFINITY)?0.f:expf(m-nm);
            const float prob=(s==-INFINITY)?0.f:expf(s-nm);
            den=den*alpha+prob;
            m=nm;
            #pragma unroll
            for(int c=0;c<16;++c)acc[c]*=alpha;
            fma_val(prob,v_lo,v_hi);
            k_ptr+=1024;
            v_ptr+=1024;
        }
    }

    if(splits>1) {
        float* __restrict__ r=scratch+(size_t(row*16+head)*splits+split)*514;
        if(!lane){r[0]=m;r[1]=den;}
        float* __restrict__ d0=r+2+lane*8;
        float* __restrict__ d1=d0+256;
        #pragma unroll
        for(int c=0;c<8;++c){d0[c]=acc[c];d1[c]=acc[8+c];}
    } else {
        float* __restrict__ d0=out+size_t(row*16+head)*512+lane*8;
        float* __restrict__ d1=d0+256;
        #pragma unroll
        for(int c=0;c<8;++c) {
            d0[c]=den?acc[c]/den:acc[c];
            d1[c]=den?acc[8+c]/den:acc[8+c];
        }
    }
}

// High-CU 4-CTAs-per-head D=512 merge for fast_attention_gqa_wave (splits 1..128).
// Launches 64/128/256 CTAs (vs 16/32/64) with 64 threads (2 waves), coalesced
// float2 scratch loads/stores, 2-barrier max/den reduction, and 4-split unroll.
template<bool Aligned8>
__global__ __launch_bounds__(64) void gqa_wave_merge(
        const float* __restrict__ scratch,float* __restrict__ out,int splits) {
    __shared__ float weights[128],wmax[2],wden[2];
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const int chunk=blockIdx.x,head=blockIdx.y;
    const float* __restrict__ records=scratch+size_t(head)*splits*514;
    // Load up to 2 splits per thread (covers splits <= 128 in 1 pass).
    const int s0=tid,s1=tid+64;
    const float sm0=s0<splits?records[size_t(s0)*514]:-INFINITY;
    const float sd0=s0<splits?records[size_t(s0)*514+1]:0.f;
    const float sm1=s1<splits?records[size_t(s1)*514]:-INFINITY;
    const float sd1=s1<splits?records[size_t(s1)*514+1]:0.f;
    float mx=max32(fmaxf(sm0,sm1));
    if(!lane)wmax[wave]=mx;
    __syncthreads();
    const float cm=fmaxf(wmax[0],wmax[1]);
    const float w0=(s0<splits && sd0>0.f)?expf(sm0-cm):0.f;
    const float w1=(s1<splits && sd1>0.f)?expf(sm1-cm):0.f;
    if(s0<splits)weights[s0]=w0;
    if(s1<splits)weights[s1]=w1;
    const float dn=sum32(fmaf(w0,sd0,0.f)+fmaf(w1,sd1,0.f));
    if(!lane)wden[wave]=dn;
    __syncthreads();
    const float cd=wden[0]+wden[1];

    const int col2=chunk*128+tid*2;
    float a0=0.f,a1=0.f;
    int s=0;
    for(;s+3<splits;s+=4) {
        const float wt0=weights[s],wt1=weights[s+1],wt2=weights[s+2],wt3=weights[s+3];
        const float* __restrict__ r0=records+size_t(s)*514+2+col2;
        const float* __restrict__ r1=r0+514;
        const float* __restrict__ r2=r1+514;
        const float* __restrict__ r3=r2+514;
        float2 v0,v1,v2,v3;
        if constexpr(Aligned8) {
            v0=*reinterpret_cast<const float2*>(r0);
            v1=*reinterpret_cast<const float2*>(r1);
            v2=*reinterpret_cast<const float2*>(r2);
            v3=*reinterpret_cast<const float2*>(r3);
        } else {
            v0=make_float2(r0[0],r0[1]);
            v1=make_float2(r1[0],r1[1]);
            v2=make_float2(r2[0],r2[1]);
            v3=make_float2(r3[0],r3[1]);
        }
        a0=fmaf(wt0,v0.x,a0);a1=fmaf(wt0,v0.y,a1);
        a0=fmaf(wt1,v1.x,a0);a1=fmaf(wt1,v1.y,a1);
        a0=fmaf(wt2,v2.x,a0);a1=fmaf(wt2,v2.y,a1);
        a0=fmaf(wt3,v3.x,a0);a1=fmaf(wt3,v3.y,a1);
    }
    for(;s<splits;++s) {
        const float wt=weights[s];
        const float* __restrict__ r=records+size_t(s)*514+2+col2;
        float2 v;
        if constexpr(Aligned8)v=*reinterpret_cast<const float2*>(r);
        else v=make_float2(r[0],r[1]);
        a0=fmaf(wt,v.x,a0);
        a1=fmaf(wt,v.y,a1);
    }
    float* __restrict__ dst=out+size_t(head)*512+col2;
    const float o0=cd?a0/cd:a0;
    const float o1=cd?a1/cd:a1;
    if constexpr(Aligned8) {
        *reinterpret_cast<float2*>(dst)=make_float2(o0,o1);
    } else {
        dst[0]=o0;dst[1]=o1;
    }
}

// Exact 128-thread native merge order, including the four-wave denominator.
// Optimized: single barrier for splits<=32 and 4-deep split prefetching.
__global__ __launch_bounds__(128) void gqa_merge(
        const float* __restrict__ scratch,float* __restrict__ out,int splits) {
    __shared__ float weights[128],partial[4],common_max,common_den;
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5,head=blockIdx.x;
    const float* __restrict__ records=scratch+size_t(head)*splits*514;
    if(splits<=32) {
        if(!wave) {
            const float sm=lane<splits?records[size_t(lane)*514]:-INFINITY;
            const float sd=lane<splits?records[size_t(lane)*514+1]:0.f;
            const float cm=max32(sm);
            const float w=(lane<splits && sd>0.f)?expf(sm-cm):0.f;
            if(lane<splits)weights[lane]=w;
            const float cd=sum32(fmaf(w,sd,0.f));
            if(!lane){common_max=cm;common_den=cd;}
        }
        __syncthreads();
    } else {
        float m=-INFINITY;
        for(int s=tid;s<splits;s+=128)m=fmaxf(m,records[size_t(s)*514]);
        m=max32(m);
        if(lane==0)partial[wave]=m;
        __syncthreads();
        if(tid==0)common_max=fmaxf(fmaxf(partial[0],partial[1]),fmaxf(partial[2],partial[3]));
        __syncthreads();
        float den=0;
        for(int s=tid;s<splits;s+=128) {
            const float sm=records[size_t(s)*514],sd=records[size_t(s)*514+1];
            const float w=sd>0?expf(sm-common_max):0.f;
            weights[s]=w;den=fmaf(w,sd,den);
        }
        den=sum32(den);
        if(lane==0)partial[wave]=den;
        __syncthreads();
        if(tid==0)common_den=(partial[0]+partial[1])+(partial[2]+partial[3]);
        __syncthreads();
    }
    float acc[4]{};
    int s=0;
    for(;s+3<splits;s+=4) {
        const float w0=weights[s],w1=weights[s+1],w2=weights[s+2],w3=weights[s+3];
        float v0[4],v1[4],v2[4],v3[4];
        const float* r0=records+size_t(s)*514+2+tid;
        const float* r1=r0+514;
        const float* r2=r1+514;
        const float* r3=r2+514;
        #pragma unroll
        for(int d=0;d<4;++d){v0[d]=r0[d*128];v1[d]=r1[d*128];v2[d]=r2[d*128];v3[d]=r3[d*128];}
        #pragma unroll
        for(int d=0;d<4;++d) {
            acc[d]=fmaf(w0,v0[d],acc[d]);
            acc[d]=fmaf(w1,v1[d],acc[d]);
            acc[d]=fmaf(w2,v2[d],acc[d]);
            acc[d]=fmaf(w3,v3[d],acc[d]);
        }
    }
    for(;s<splits;++s) {
        const float w=weights[s];
        const float* r=records+size_t(s)*514+2+tid;
        #pragma unroll
        for(int d=0;d<4;++d)acc[d]=fmaf(w,r[d*128],acc[d]);
    }
    const float cd=common_den;
    float* __restrict__ dst=out+size_t(head)*512+tid;
    #pragma unroll
    for(int d=0;d<4;++d)dst[d*128]=cd?acc[d]/cd:acc[d];
}

void checked() {
    const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}

void launch_packed_partial(const float* q,const __half* k,const __half* v,
                           const uint32_t* positions,float* scratch,
                           const FastAttention& a,hipStream_t stream) {
    bool a4=uintptr_t(v)%4==0;
    bool a8=uintptr_t(v)%8==0;
    if(a.separate_caches)for(int r=0;r<a.queries;++r) {
        a4=a4 && a.cache_row_offsets[r]%2==0;
        a8=a8 && a.cache_row_offsets[r]%4==0;
    }
    const dim3 grid(8,a.splits,a.queries);
    if(a8) packed_partial<true,true><<<grid,128,0,stream>>>(q,k,v,positions,scratch,a);
    else if(a4) packed_partial<false,true><<<grid,128,0,stream>>>(q,k,v,positions,scratch,a);
    else packed_partial<false,false><<<grid,128,0,stream>>>(q,k,v,positions,scratch,a);
    checked();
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
    launch_packed_partial(q,k,v,positions,static_cast<float*>(scratch),a,stream);
    gqa_merge<<<a.queries*16,128,0,stream>>>(static_cast<const float*>(scratch),out,a.splits);
    checked();
}

void fast_attention_gqa_packed(const float* q,const __half* k,const __half* v,
        const uint32_t* positions,float* out,void* scratch,size_t bytes,
        const FastAttention& a,hipStream_t stream) {
    if(a.key_dim!=512 || a.value_dim!=512 || a.query_heads!=16 || a.kv_heads!=2 ||
       a.queries<1 || a.queries>4 || a.window || a.ring || (a.splits!=32 && a.splits!=64))
        throw std::invalid_argument("packed GQA requires full D512 QH16 KVH2 C1..4 S32/64");
    const size_t need=fast_attention_workspace_bytes(a);
    if(!q || !k || !v || !positions || !out || !scratch || bytes<need ||
       uintptr_t(q)%4 || uintptr_t(k)%4 || uintptr_t(v)%4 || uintptr_t(positions)%4 ||
       uintptr_t(out)%4 || uintptr_t(scratch)%4)
        throw std::invalid_argument("packed GQA invalid buffers or scratch");
    if(a.separate_caches)for(int r=0;r<a.queries;++r)if(a.cache_row_offsets[r]%2)
        throw std::invalid_argument("packed GQA requires half2 aligned session offsets");
    launch_packed_partial(q,k,v,positions,static_cast<float*>(scratch),a,stream);
    gqa_merge<<<a.queries*16,128,0,stream>>>(static_cast<const float*>(scratch),out,a.splits);
    checked();
}

void fast_attention_gqa_single(const float* q,const __half* k,const __half* v,
        const uint32_t* positions,float* out,void* scratch,size_t bytes,
        const FastAttention& a,uint32_t* counters,hipStream_t stream) {
    if(a.key_dim!=512 || a.value_dim!=512 || a.query_heads!=16 || a.kv_heads!=2 ||
       a.queries<1 || a.queries>4 || a.window || a.ring || a.splits<1 || a.splits>128)
        throw std::invalid_argument("single-pass GQA requires full D512 QH16 KVH2 B1..4 S1..128");
    const size_t need=fast_attention_workspace_bytes(a);
    if(!q || !k || !v || !positions || !out ||
       (need && (!scratch || bytes<need || uintptr_t(scratch)%4)) ||
       (a.splits>1 && (!counters || uintptr_t(counters)%4)) ||
       uintptr_t(q)%4 || uintptr_t(k)%2 || uintptr_t(v)%2 ||
       uintptr_t(positions)%4 || uintptr_t(out)%4)
        throw std::invalid_argument("single-pass GQA invalid buffers, scratch, or counters");
    bool a16=uintptr_t(k)%16==0 && uintptr_t(v)%16==0;
    if(a.separate_caches)for(int r=0;r<a.queries;++r)a16=a16 && a.cache_row_offsets[r]%8==0;
    // B=1 uses H=2 (256 CTAs at S=32); B=2..4 uses H=4 (256/512 CTAs at S=32, 2x less KV traffic).
    if(a.queries==1) {
        const dim3 grid(8,a.splits,1);
        if(a16) gqa_single_partial<2,true><<<grid,128,0,stream>>>(q,k,v,positions,out,static_cast<float*>(scratch),a,counters);
        else gqa_single_partial<2,false><<<grid,128,0,stream>>>(q,k,v,positions,out,static_cast<float*>(scratch),a,counters);
    } else {
        const dim3 grid(4,a.splits,a.queries);
        if(a16) gqa_single_partial<4,true><<<grid,128,0,stream>>>(q,k,v,positions,out,static_cast<float*>(scratch),a,counters);
        else gqa_single_partial<4,false><<<grid,128,0,stream>>>(q,k,v,positions,out,static_cast<float*>(scratch),a,counters);
    }
    checked();
}

void fast_attention_gqa_wave(const float* q,const __half* k,const __half* v,
        const uint32_t* positions,float* out,void* scratch,size_t bytes,
        const FastAttention& a,int waves_per_cta,hipStream_t stream) {
    if(a.key_dim!=512 || a.value_dim!=512 || a.query_heads!=16 || a.kv_heads!=2 ||
       a.queries<1 || a.queries>4 || a.window || a.ring || a.splits<1 || a.splits>128 ||
       (waves_per_cta!=4 && waves_per_cta!=8))
        throw std::invalid_argument("wave GQA requires full D512 QH16 KVH2 B1..4 S1..128 W4/8");
    const size_t need=fast_attention_workspace_bytes(a);
    if(!q || !k || !v || !positions || !out ||
       (need && (!scratch || bytes<need || uintptr_t(scratch)%4)) ||
       uintptr_t(q)%4 || uintptr_t(k)%2 || uintptr_t(v)%2 ||
       uintptr_t(positions)%4 || uintptr_t(out)%4)
        throw std::invalid_argument("wave GQA invalid buffers or scratch");
    bool a16=uintptr_t(k)%16==0 && uintptr_t(v)%16==0;
    if(a.separate_caches)for(int r=0;r<a.queries;++r)a16=a16 && a.cache_row_offsets[r]%8==0;
    if(waves_per_cta==8) {
        const dim3 grid(2,a.splits,a.queries);
        if(a16) gqa_wave_partial<8,true><<<grid,256,0,stream>>>(q,k,v,positions,out,static_cast<float*>(scratch),a);
        else gqa_wave_partial<8,false><<<grid,256,0,stream>>>(q,k,v,positions,out,static_cast<float*>(scratch),a);
    } else {
        const dim3 grid(4,a.splits,a.queries);
        if(a16) gqa_wave_partial<4,true><<<grid,128,0,stream>>>(q,k,v,positions,out,static_cast<float*>(scratch),a);
        else gqa_wave_partial<4,false><<<grid,128,0,stream>>>(q,k,v,positions,out,static_cast<float*>(scratch),a);
    }
    checked();
    if(a.splits>1) {
        const bool a8=(uintptr_t(scratch)%8==0) && (uintptr_t(out)%8==0);
        if(a8) gqa_wave_merge<true><<<dim3(4,a.queries*16),64,0,stream>>>(static_cast<const float*>(scratch),out,a.splits);
        else gqa_wave_merge<false><<<dim3(4,a.queries*16),64,0,stream>>>(static_cast<const float*>(scratch),out,a.splits);
        checked();
    }
}
} // namespace g4::gpu
