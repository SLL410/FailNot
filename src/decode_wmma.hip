#include "g4/decode_wmma.hpp"
#include "g4/gpu_arch.hpp"
#include "g4/q4_exact_unpack.hpp"
#include "arch/gfx12/decode_wmma_gfx12.hpp"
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
__device__ __forceinline__ uint16_t scale_raw(const unsigned char* p) {
    uint16_t bits;__builtin_memcpy(&bits,__builtin_assume_aligned(p,2),2);return bits;
}
__device__ __forceinline__ float scale_from_raw(uint16_t bits) {
    __half_raw h;h.x=bits;const __half v=h;return __half2float(v);
}
__device__ __forceinline__ float scale(const unsigned char* p) {
    return scale_from_raw(scale_raw(p));
}
__device__ __forceinline__ float4 input4(const float* p) {
    float4 v;__builtin_memcpy(&v,p,16);return v;
}
// Bitwise-exact Q4_0 nibble dequantization: flipping bit 3 of every nibble
// turns biased unsigned 0..15 into two's-complement -8..+7, lowering to
// v_xor_b32 + 8x v_bfe_i32 + v_cvt_f32_i32 + v_fma_mix_f32 (0 v_add_nc_u32).
__device__ __forceinline__ void dequant8(float d,uint32_t q,float w[8]) {
    const uint32_t qs=q^0x88888888u;
    w[0]=d*float(int32_t(qs<<28)>>28);
    w[1]=d*float(int32_t(qs<<20)>>28);
    w[2]=d*float(int32_t(qs<<12)>>28);
    w[3]=d*float(int32_t(qs<<4)>>28);
    w[4]=d*float(int32_t(qs<<24)>>28);
    w[5]=d*float(int32_t(qs<<16)>>28);
    w[6]=d*float(int32_t(qs<<8)>>28);
    w[7]=d*float(int32_t(qs)>>28);
}
__device__ __forceinline__ void fma8(const float w[8],float4 lo,float4 hi,float* a) {
    a[0]=__builtin_fmaf(w[0],lo.x,a[0]);
    a[1]=__builtin_fmaf(w[1],lo.y,a[1]);
    a[2]=__builtin_fmaf(w[2],lo.z,a[2]);
    a[3]=__builtin_fmaf(w[3],lo.w,a[3]);
    a[0]=__builtin_fmaf(w[4],hi.x,a[0]);
    a[1]=__builtin_fmaf(w[5],hi.y,a[1]);
    a[2]=__builtin_fmaf(w[6],hi.z,a[2]);
    a[3]=__builtin_fmaf(w[7],hi.w,a[3]);
}
__device__ __forceinline__ void accumulate(const unsigned char* p,int offset,float4 lo,float4 hi,float* a) {
    float w[8];
    dequant8(scale(p),packed4(p+2+offset),w);
    fma8(w,lo,hi,a);
}
__device__ __forceinline__ float reduce(const float* a) {
    float v=(a[0]+a[1])+(a[2]+a[3]);
    #pragma unroll
    for (int delta=16;delta;delta/=2) v+=__shfl_down(v,delta,32);
    return v;
}
__device__ __forceinline__ float gelu_mul(float g,float u) {
    return 0.5f*g*(1+tanhf(0.7978845608028654f*(g+0.044715f*g*g*g)))*u;
}
// Single-pass gate+up for B=1/B=2 (reuses x across gate/up and reuses loaded
// Q4 weights across both matched tokens in B=2 without double-loading).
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
    const int blocks=cols/32,offset=(lane&3)*4;
    const size_t row_bytes=size_t(blocks)*18;
    const auto* gate=w+(size_t(e)*2*hidden+row)*row_bytes;
    const auto* up=gate+size_t(hidden)*row_bytes;
    const auto* xx=x+size_t(blockIdx.z)*cols;
    if constexpr(PairReuse) {
        if (peer>=0) {
            const auto* px=x+cols;
            float a[4]{},c[4]{},pa[4]{},pc[4]{};
            for (int qb=lane>>2;qb<blocks;qb+=8) {
                const int col=qb*32+offset;
                const auto* gp=gate+size_t(qb)*18;
                const auto* up_p=up+size_t(qb)*18;
                const float dg=scale(gp); const uint32_t qg=packed4(gp+2+offset);
                const float du=scale(up_p); const uint32_t qu=packed4(up_p+2+offset);
                const float4 lo=input4(xx+col),hi=input4(xx+col+16);
                const float4 pl=input4(px+col),ph=input4(px+col+16);
                float wg[8],wu[8];
                dequant8(dg,qg,wg);
                fma8(wg,lo,hi,a);
                fma8(wg,pl,ph,pa);
                dequant8(du,qu,wu);
                fma8(wu,lo,hi,c);
                fma8(wu,pl,ph,pc);
            }
            const float g=reduce(a),u=reduce(c),pg=reduce(pa),pu=reduce(pc);
            if (!lane) {
                y[size_t(b)*hidden+row]=gelu_mul(g,u);
                const float value=gelu_mul(pg,pu);
                for (unsigned i=0;i<gridDim.y;++i)if(ids[gridDim.y+i]==e)
                    y[(size_t(gridDim.y)+i)*hidden+row]=value;
            }
            return;
        }
    }
    float a[4]{},c[4]{};
    #pragma unroll 2
    for (int qb=lane>>2;qb<blocks;qb+=8) {
        const int col=qb*32+offset;
        const auto* gp=gate+size_t(qb)*18;
        const auto* up_p=up+size_t(qb)*18;
        const float dg=scale(gp); const uint32_t qg=packed4(gp+2+offset);
        const float du=scale(up_p); const uint32_t qu=packed4(up_p+2+offset);
        const float4 lo=input4(xx+col),hi=input4(xx+col+16);
        float wg[8],wu[8];
        dequant8(dg,qg,wg); fma8(wg,lo,hi,a);
        dequant8(du,qu,wu); fma8(wu,lo,hi,c);
    }
    const float g=reduce(a),u=reduce(c);
    if (!lane) y[size_t(b)*hidden+row]=gelu_mul(g,u);
}
// Full 4-way batch deduplication for B=4, selected==8: each unique expert is
// loaded and dequantized once across all 1..4 matching tokens.
__global__ __launch_bounds__(Threads) void gate_up_quad(const unsigned char* __restrict__ w,
          const float* __restrict__ x,const int32_t* __restrict__ ids,float* __restrict__ y,
          int experts,int hidden,int cols) {
    const int lane=threadIdx.x&31,row=int(blockIdx.x)*4+threadIdx.x/32;
    const size_t b=size_t(blockIdx.z)*8+blockIdx.y;
    if (row>=hidden) return;
    const int e=ids[b];
    if (e<0 || e>=experts) {if (!lane) y[b*hidden+row]=NAN;return;}
    // Exactly 32 selections across 4 sessions fit one wave32 ballot.
    const unsigned matches=unsigned(__ballot(ids[lane]==e));
    const int my_bit=int(b);
    if (matches & ((1u<<my_bit)-1u)) return;
    int peers[4]{};
    int n_peers=0;
    #pragma unroll
    for (int t=0;t<4;++t)
        if ((matches>>(t*8))&255u) peers[n_peers++]=t;
    const int blocks=cols/32,offset=(lane&3)*4;
    const size_t row_bytes=size_t(blocks)*18;
    const auto* gate=w+(size_t(e)*2*hidden+row)*row_bytes;
    const auto* up=gate+size_t(hidden)*row_bytes;
    if (n_peers==1) {
        const auto* x0=x+size_t(peers[0])*cols;
        float a[4]{},c[4]{};
        #pragma unroll 2
        for (int qb=lane>>2;qb<blocks;qb+=8) {
            const int col=qb*32+offset;
            const auto* gp=gate+size_t(qb)*18;
            const auto* up_p=up+size_t(qb)*18;
            const float dg=scale(gp); const uint32_t qg=packed4(gp+2+offset);
            const float du=scale(up_p); const uint32_t qu=packed4(up_p+2+offset);
            const float4 lo=input4(x0+col),hi=input4(x0+col+16);
            float wg[8],wu[8];
            dequant8(dg,qg,wg); fma8(wg,lo,hi,a);
            dequant8(du,qu,wu); fma8(wu,lo,hi,c);
        }
        const float g=reduce(a),u=reduce(c);
        if (!lane) {
            const float value=gelu_mul(g,u);
            unsigned slots=(matches>>(peers[0]*8))&255u;
            while (slots) {
                const int i=__ffs(slots)-1; slots&=slots-1;
                y[(size_t(peers[0])*8+i)*hidden+row]=value;
            }
        }
        return;
    }
    auto run_plane=[&](const unsigned char* plane,float out_val[4]) {
        if (n_peers==2) {
            const auto* x0=x+size_t(peers[0])*cols;
            const auto* x1=x+size_t(peers[1])*cols;
            float a0[4]{},a1[4]{};
            for (int qb=lane>>2;qb<blocks;qb+=8) {
                const auto* p=plane+size_t(qb)*18;
                float wv[8]; dequant8(scale(p),packed4(p+2+offset),wv);
                const int col=qb*32+offset;
                fma8(wv,input4(x0+col),input4(x0+col+16),a0);
                fma8(wv,input4(x1+col),input4(x1+col+16),a1);
            }
            out_val[0]=reduce(a0); out_val[1]=reduce(a1);
        } else if (n_peers==3) {
            const auto* x0=x+size_t(peers[0])*cols;
            const auto* x1=x+size_t(peers[1])*cols;
            const auto* x2=x+size_t(peers[2])*cols;
            float a0[4]{},a1[4]{},a2[4]{};
            for (int qb=lane>>2;qb<blocks;qb+=8) {
                const auto* p=plane+size_t(qb)*18;
                float wv[8]; dequant8(scale(p),packed4(p+2+offset),wv);
                const int col=qb*32+offset;
                fma8(wv,input4(x0+col),input4(x0+col+16),a0);
                fma8(wv,input4(x1+col),input4(x1+col+16),a1);
                fma8(wv,input4(x2+col),input4(x2+col+16),a2);
            }
            out_val[0]=reduce(a0); out_val[1]=reduce(a1); out_val[2]=reduce(a2);
        } else {
            const auto* x0=x+size_t(peers[0])*cols;
            const auto* x1=x+size_t(peers[1])*cols;
            const auto* x2=x+size_t(peers[2])*cols;
            const auto* x3=x+size_t(peers[3])*cols;
            float a0[4]{},a1[4]{},a2[4]{},a3[4]{};
            for (int qb=lane>>2;qb<blocks;qb+=8) {
                const auto* p=plane+size_t(qb)*18;
                float wv[8]; dequant8(scale(p),packed4(p+2+offset),wv);
                const int col=qb*32+offset;
                fma8(wv,input4(x0+col),input4(x0+col+16),a0);
                fma8(wv,input4(x1+col),input4(x1+col+16),a1);
                fma8(wv,input4(x2+col),input4(x2+col+16),a2);
                fma8(wv,input4(x3+col),input4(x3+col+16),a3);
            }
            out_val[0]=reduce(a0); out_val[1]=reduce(a1);
            out_val[2]=reduce(a2); out_val[3]=reduce(a3);
        }
    };
    float g[4]{},u[4]{};
    run_plane(gate,g);
    run_plane(up,u);
    if (!lane) {
        for (int p=0;p<n_peers;++p) {
            const int t=peers[p];
            const float value=gelu_mul(g[p],u[p]);
            unsigned slots=(matches>>(t*8))&255u;
            while (slots) {
                const int i=__ffs(slots)-1; slots&=slots-1;
                y[(size_t(t)*8+i)*hidden+row]=value;
            }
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
// Grid layout dim3(batch, row_tiles) co-schedules all batch tokens for the same
// row tile simultaneously so shared experts hit hot L2 lines without CTA stalls.
template<int Rows>
__device__ __forceinline__ void down_reduce_step_full(
        const unsigned char* ww,size_t row_bytes,const float* xx,
        int qb,int offset,float acc[Rows][4]) {
    const int col=qb*32+offset;
    const float4 lo=input4(xx+col),hi=input4(xx+col+16);
    float d[Rows]; uint32_t q[Rows];
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        const auto* p=ww+size_t(r)*row_bytes+size_t(qb)*18;
        d[r]=scale(p);
        q[r]=packed4(p+2+offset);
    }
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        float wv[8];
        dequant8(d[r],q[r],wv);
        fma8(wv,lo,hi,acc[r]);
    }
}

// Row-major 3-block helpers for K=704 (22 Q4_0 blocks = 396 B/row):
// - Row22Weights (1-row lookahead): optimal at B=1 (0.423 ms, avoids DRAM queue bloat).
// - Row22Raw (all-rows burst): optimal at B>=2 (-0.099 ms at B=4 via s_clause 0xf + 0x7).
struct Row22Weights {
    float d0, d1, d2;
    uint32_t q0, q1, q2;
};
__device__ __forceinline__ Row22Weights load_row22(const unsigned char* row_p,
        int qb0, int offset, bool has2) {
    Row22Weights rw{};
    const auto* p0=row_p+size_t(qb0)*18;
    const auto* p1=row_p+size_t(qb0+8)*18;
    rw.d0=scale(p0); rw.q0=packed4(p0+2+offset);
    rw.d1=scale(p1); rw.q1=packed4(p1+2+offset);
    if (has2) {
        const auto* p2=row_p+size_t(qb0+16)*18;
        rw.d2=scale(p2); rw.q2=packed4(p2+2+offset);
    }
    return rw;
}
__device__ __forceinline__ float eval_row22(const Row22Weights& rw,
        float4 lo0, float4 hi0, float4 lo1, float4 hi1,
        float4 lo2, float4 hi2, bool has2) {
    float acc[4]{};
    float wv[8];
    dequant8(rw.d0,rw.q0,wv); fma8(wv,lo0,hi0,acc);
    dequant8(rw.d1,rw.q1,wv); fma8(wv,lo1,hi1,acc);
    if (has2) {
        dequant8(rw.d2,rw.q2,wv); fma8(wv,lo2,hi2,acc);
    }
    return reduce(acc);
}

struct Row22Raw {
    uint16_t s0, s1, s2;
    uint32_t q0, q1, q2;
};
template<int Burst>
__device__ __forceinline__ void load_row22_burst(const unsigned char* base_p,
        int qb0, int offset, bool has2, Row22Raw out[Burst]) {
    constexpr size_t row_bytes=22*18;
    const auto* p0=base_p+size_t(qb0)*18;
    #pragma unroll
    for (int r=0;r<Burst;++r) {
        const auto* pr=p0+size_t(r)*row_bytes;
        out[r].s0=scale_raw(pr);
        out[r].q0=packed4(pr+2+offset);
        out[r].s1=scale_raw(pr+144);
        out[r].q1=packed4(pr+146+offset);
        out[r].s2=0;
        out[r].q2=0;
    }
    if (has2) {
        #pragma unroll
        for (int r=0;r<Burst;++r) {
            const auto* pr=p0+size_t(r)*row_bytes;
            out[r].s2=scale_raw(pr+288);
            out[r].q2=packed4(pr+290+offset);
        }
    }
}
__device__ __forceinline__ float eval_row22_raw(const Row22Raw& rw,
        float4 lo0, float4 hi0, float4 lo1, float4 hi1,
        float4 lo2, float4 hi2, bool has2) {
    float acc[4]{};
    float wv[8];
    dequant8(scale_from_raw(rw.s0),rw.q0,wv); fma8(wv,lo0,hi0,acc);
    dequant8(scale_from_raw(rw.s1),rw.q1,wv); fma8(wv,lo1,hi1,acc);
    if (has2) {
        dequant8(scale_from_raw(rw.s2),rw.q2,wv); fma8(wv,lo2,hi2,acc);
    }
    return reduce(acc);
}

template<int Rows,bool FusedFinish=false,bool Burst4=false>
__global__ __launch_bounds__(256) void down_reduce(const unsigned char* __restrict__ w,
          const float* __restrict__ x,const int32_t* __restrict__ ids,
          const float* __restrict__ scales,const float* __restrict__ route,
          float* y,int experts,int rows,int cols,
          const float* dense_raw=nullptr,const float* residual=nullptr,
          const float* __restrict__ dense_weight=nullptr,
          const float* __restrict__ moe_weight=nullptr,
          const float* __restrict__ final_weight=nullptr,
          const float* __restrict__ layer_scale=nullptr,
          const float* __restrict__ next_weight=nullptr,
          float* out=nullptr,float* __restrict__ next_norm=nullptr,
          uint32_t* sync_counters=nullptr,float eps=1e-6f) {
    #pragma clang fp contract(off)
    __shared__ union {
        float results[8][Rows];
        struct {
            float dp[FusedFinish ? 256 : 1];
            float mp[FusedFinish ? 256 : 1];
            int is_last;
        } f;
    } smem;
    const int tid=threadIdx.x,lane=tid&31,selected=tid>>5;
    const size_t token=blockIdx.x;
    const size_t first=size_t(blockIdx.y)*Rows;
    const auto* token_ids=ids+token*8;
    const auto* token_route=route+token*8;
    const int expert=token_ids[selected];
    const bool valid=expert>=0 && expert<experts;
    const int blocks=cols/32,offset=(lane&3)*4;
    if (valid && blocks==22 && first+Rows<=size_t(rows)) {
        // Fast path for Gemma 4 K=704: preload x once into registers and issue
        // raw uint16/uint32 weight loads for all rows in one uninterrupted burst.
        const size_t row_bytes=22*18;
        const auto* ww=w+(size_t(expert)*rows+first)*row_bytes;
        const auto* xx=x+(token*8+selected)*704;
        const int qb0=lane>>2;
        const bool has2=(qb0+16)<22;
        const int col0=qb0*32+offset, col1=(qb0+8)*32+offset, col2=(qb0+16)*32+offset;
        const float4 lo0=input4(xx+col0), hi0=input4(xx+col0+16);
        const float4 lo1=input4(xx+col1), hi1=input4(xx+col1+16);
        float4 lo2{}, hi2{};
        if (has2) {
            lo2=input4(xx+col2);
            hi2=input4(xx+col2+16);
        }
        if constexpr (Burst4 && Rows<=4) {
            Row22Raw rw[Rows];
            load_row22_burst<Rows>(ww,qb0,offset,has2,rw);
            #pragma unroll
            for (int r=0;r<Rows;++r) {
                const float v=eval_row22_raw(rw[r],lo0,hi0,lo1,hi1,lo2,hi2,has2);
                if (!lane) smem.results[selected][r]=v;
            }
        } else {
            Row22Weights cur=load_row22(ww,qb0,offset,has2);
            #pragma unroll
            for (int r=0;r<Rows;++r) {
                Row22Weights nxt{};
                if (r+1<Rows) nxt=load_row22(ww+size_t(r+1)*row_bytes,qb0,offset,has2);
                const float v=eval_row22(cur,lo0,hi0,lo1,hi1,lo2,hi2,has2);
                if (!lane) smem.results[selected][r]=v;
                if (r+1<Rows) cur=nxt;
            }
        }
    } else if (valid) {
        const size_t row_bytes=size_t(blocks)*18;
        const auto* ww=w+(size_t(expert)*rows+first)*row_bytes;
        const auto* xx=x+(token*8+selected)*cols;
        float acc[Rows][4]{};
        for (int qb=lane>>2;qb<blocks;qb+=8) {
            const int col=qb*32+offset;
            const float4 lo=input4(xx+col),hi=input4(xx+col+16);
            #pragma unroll
            for (int r=0;r<Rows;++r)
                if (first+r<size_t(rows))
                    accumulate(ww+size_t(r)*row_bytes+size_t(qb)*18,offset,lo,hi,acc[r]);
        }
        #pragma unroll
        for (int r=0;r<Rows;++r) {
            const float v=reduce(acc[r]);
            if (!lane) smem.results[selected][r]=v;
        }
    } else {
        if (!lane) {
            #pragma unroll
            for (int r=0;r<Rows;++r) smem.results[selected][r]=NAN;
        }
    }
    __syncthreads();
    if (tid<Rows && first+tid<size_t(rows)) {
        float sum=0.f;
        #pragma unroll
        for (int e=0;e<8;++e) {
            const int id=token_ids[e];
            const float scaled=id>=0 && id<experts?smem.results[e][tid]*scales[id]:NAN;
            sum=__builtin_fmaf(token_route[e],scaled,sum);
        }
        y[token*rows+first+tid]=sum;
    }
    if constexpr (!FusedFinish) return;
    // Publish token's moe_raw writes to L2 before incrementing token counter.
    __threadfence();
    __syncthreads();
    if (tid==0) {
        const uint32_t done=__hip_atomic_fetch_add(
            sync_counters+token,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
        smem.f.is_last=(done==uint32_t(gridDim.y-1))?1:0;
    }
    __syncthreads();
    if (!smem.f.is_last) return;
    // Invalidate per-WGP L0 caches on all waves before reading moe_raw.
    (void)__hip_atomic_load(sync_counters+token,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
    volatile const float* moe_vol=y;
    const size_t base=token*size_t(rows);
    float dv[11],mv[11],ds=0.f,ms=0.f;
    #pragma unroll
    for (int j=0;j<11;++j) {
        const int col=j*256+tid;
        dv[j]=dense_raw[base+col];
        mv[j]=moe_vol[base+col];
        ds=fmaf(dv[j],dv[j],ds);
        ms=fmaf(mv[j],mv[j],ms);
    }
    smem.f.dp[tid]=ds;
    smem.f.mp[tid]=ms;
    __syncthreads();
    auto ordered_root=[&](const float* p) {
        const float a=p[tid]+p[tid+128];
        const float b=p[tid+64]+p[tid+192];
        const float c=p[tid+32]+p[tid+160];
        const float d=p[tid+96]+p[tid+224];
        float s=(a+b)+(c+d);
        #pragma unroll
        for (int delta=16;delta;delta/=2) s+=__shfl_down(s,delta,32);
        return s;
    };
    if (tid<32) {
        const float dsum=ordered_root(smem.f.dp);
        const float msum=ordered_root(smem.f.mp);
        if (!tid) {
            smem.f.dp[0]=rsqrtf(dsum/rows+eps);
            smem.f.mp[0]=rsqrtf(msum/rows+eps);
        }
    }
    __syncthreads();
    const float di=smem.f.dp[0],mi=smem.f.mp[0];
    float sum=0.f;
    #pragma unroll
    for (int j=0;j<11;++j) {
        const int col=j*256+tid;
        const float dn=dv[j]*di;
        const float dw=dn*dense_weight[col];
        const float mn=mv[j]*mi;
        const float mw=mn*moe_weight[col];
        dv[j]=dw+mw;
        sum=fmaf(dv[j],dv[j],sum);
    }
    __syncthreads();
    smem.f.dp[tid]=sum;
    __syncthreads();
    if (tid<32) {
        const float s=ordered_root(smem.f.dp);
        if (!tid) smem.f.dp[0]=rsqrtf(s/rows+eps);
    }
    __syncthreads();
    float inv=smem.f.dp[0];
    sum=0.f;
    const float lscale=layer_scale[0];
    #pragma unroll
    for (int j=0;j<11;++j) {
        const int col=j*256+tid;
        const float n=dv[j]*inv;
        const float weighted=n*final_weight[col];
        const float added=residual[base+col]+weighted;
        const float scaled=added*lscale;
        out[base+col]=scaled;
        dv[j]=scaled;
        sum=fmaf(scaled,scaled,sum);
    }
    __syncthreads();
    smem.f.dp[tid]=sum;
    __syncthreads();
    if (tid<32) {
        const float s=ordered_root(smem.f.dp);
        if (!tid) smem.f.dp[0]=rsqrtf(s/rows+eps);
    }
    __syncthreads();
    inv=smem.f.dp[0];
    #pragma unroll
    for (int j=0;j<11;++j) {
        const int col=j*256+tid;
        const float n=dv[j]*inv;
        next_norm[base+col]=n*next_weight[col];
    }
    __syncthreads();
    if (tid==0)
        __hip_atomic_store(sync_counters+token,0u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
}

// Wave 4b resident-CTA persistent FFN mega-kernel helpers:
// exact bitonic wave32 top-8 sort + RDNA3-coherent monotonic-epoch grid barrier.
__device__ __forceinline__ void pffn_route_compare(float& value, int& id, float other, int oid,
                                                   bool keep_best) {
    const bool other_better = other > value || (other == value && oid < id);
    if (other_better == keep_best) { value = other; id = oid; }
}
__device__ __forceinline__ void pffn_route_wave_sort(float& value, int& id, int lane) {
    #pragma unroll
    for (int width=2;width<=32;width*=2) {
        #pragma unroll
        for (int stride=width/2;stride;stride/=2) {
            const float other=__shfl_xor(value,stride,32);
            const int oid=__shfl_xor(id,stride,32);
            const bool keep_best=((lane&stride)==0)==((lane&width)==0);
            pffn_route_compare(value,id,other,oid,keep_best);
        }
    }
}
__device__ __forceinline__ float pffn_ordered_root(const float* p, int tid) {
    const float a=p[tid]+p[tid+128];
    const float b=p[tid+64]+p[tid+192];
    const float c=p[tid+32]+p[tid+160];
    const float d=p[tid+96]+p[tid+224];
    float s=(a+b)+(c+d);
    #pragma unroll
    for (int delta=16;delta;delta/=2) s+=__shfl_down(s,delta,32);
    return s;
}
__device__ __forceinline__ void pffn_grid_barrier(uint32_t* sync, uint32_t& epoch, int tid) {
    __threadfence();
    __syncthreads();
    const uint32_t target=epoch+1u;
    if (tid==0) {
        const uint32_t arrived=__hip_atomic_fetch_add(
            sync,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
        if (arrived==gridDim.x-1u) {
            (void)__hip_atomic_exchange(sync,0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
            (void)__hip_atomic_exchange(sync+1,target,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(sync+1,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)!=target) {
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(1);
#endif
            }
        }
    }
    __syncthreads();
    // One agent-acquire load on all 8 waves after release invalidates L0/L1 once.
    (void)__hip_atomic_load(sync+1,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
    asm volatile("" ::: "memory");
    epoch=target;
}

template<int Vectors>
__global__ __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(12, 12)))
void persistent_ffn_layer_kernel(PersistentFfnParams p) {
    // Lean <=2.6 KB LDS (no 11 KB vals[2816] buffer) so 4 CTAs/CU (384 resident
    // CTAs = 100% of RX 7900 XTX's 3,072 wave slots) co-reside at 16 waves/SIMD.
    __shared__ union {
        struct {
            float partial[256];
            float mp[256];
            float sort_vals[32];
            int sort_idx[32];
            int route_ids[32];
            int invalid[4];
            int unique_slots[32];
            uint32_t unique_matches[32];
            int num_unique;
            uint32_t start_epoch;
        } n;
        float results[8][4];
    } smem;
    const int tid=threadIdx.x, lane=tid&31, wave=tid>>5, offset=(lane&3)*4;
    const uint32_t bid=blockIdx.x, G=gridDim.x;
    if (tid==0)
        smem.n.start_epoch=__hip_atomic_load(p.grid_sync+1,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    uint32_t epoch=smem.n.start_epoch;

    // ------------------------------------------------------------------
    // Stage 1: post_attention_norm_three (1 CTA per token b in 0..Vectors-1)
    // Register-resident dv[11] matches fast_post_attention_norm_three bitwise.
    // ------------------------------------------------------------------
    if (bid<uint32_t(Vectors)) {
        const size_t base=size_t(bid)*2816u;
        const int cols_norm=2816;
        float dv[11];
        float total=0.f;
        #pragma unroll
        for (int j=0;j<11;++j) {
            const int col=j*256+tid;
            dv[j]=p.att_raw[base+col];
            total=fmaf(dv[j],dv[j],total);
        }
        smem.n.partial[tid]=total;
        __syncthreads();
        if (tid<32) {
            total=pffn_ordered_root(smem.n.partial,tid);
            if (!tid) smem.n.partial[0]=rsqrtf(total/cols_norm+p.eps);
        }
        __syncthreads();
        float inv=smem.n.partial[0];
        total=0.f;
        #pragma unroll
        for (int j=0;j<11;++j) {
            #pragma clang fp contract(off)
            const int col=j*256+tid;
            const float normalized=dv[j]*inv;
            const float weighted=normalized*p.post_attn_norm_w[col];
            dv[j]=p.residual[base+col]+weighted;
            p.residual_out[base+col]=dv[j];
            total=fmaf(dv[j],dv[j],total);
        }
        __syncthreads();
        smem.n.partial[tid]=total;
        __syncthreads();
        if (tid<32) {
            total=pffn_ordered_root(smem.n.partial,tid);
            if (!tid) smem.n.partial[0]=rsqrtf(total/cols_norm+p.eps);
        }
        __syncthreads();
        inv=smem.n.partial[0];
        #pragma unroll
        for (int j=0;j<11;++j) {
            #pragma clang fp contract(off)
            const int col=j*256+tid;
            const float normalized=dv[j]*inv;
            p.dense_in[base+col]=normalized*p.ffn_norm_w[col];
            p.moe_in[base+col]=normalized*p.pre_ffw_norm_2_w[col];
            const float scaled=normalized*p.router_scalar;
            p.router_in[base+col]=scaled*p.router_scale_w[col];
        }
    }
    pffn_grid_barrier(p.grid_sync,epoch,tid);

    // ------------------------------------------------------------------
    // Stage 2: Router F32 (32 4-row tiles) || Dense gate_up Q4 (132 16-row tiles)
    // Total 164 tiles <= 192 resident CTAs (2 CTAs/CU) -> 1.0 single wave!
    // ------------------------------------------------------------------
    {
        const auto* dg_w=static_cast<const unsigned char*>(p.dense_gate_w);
        const auto* du_w=static_cast<const unsigned char*>(p.dense_up_w);
        for (uint32_t task=bid;task<32u+132u;task+=G) {
            if (task<32u) {
                const int row_base=int(task)*4;
                #pragma unroll 1
                for (int rr=0;rr<4;++rr) {
                    const int row=row_base+rr;
                    const float* rw=p.router_w+size_t(row)*2816u;
                    float v[Vectors]{};
                    if constexpr (Vectors<=2) {
                        auto step4=[&](int base_j) {
                            const float w0=rw[base_j],w1=rw[base_j+256],
                                        w2=rw[base_j+512],w3=rw[base_j+768];
                            #pragma unroll
                            for (int b=0;b<Vectors;++b) {
                                const float* rx=p.router_in+size_t(b)*2816u;
                                v[b]+=rx[base_j]*w0;
                                v[b]+=rx[base_j+256]*w1;
                                v[b]+=rx[base_j+512]*w2;
                                v[b]+=rx[base_j+768]*w3;
                            }
                        };
                        step4(tid);
                        step4(tid+1024);
                        {
                            const int base_j=tid+2048;
                            const float w0=rw[base_j],w1=rw[base_j+256],w2=rw[base_j+512];
                            #pragma unroll
                            for (int b=0;b<Vectors;++b) {
                                const float* rx=p.router_in+size_t(b)*2816u;
                                v[b]+=rx[base_j]*w0;
                                v[b]+=rx[base_j+256]*w1;
                                v[b]+=rx[base_j+512]*w2;
                            }
                        }
                    } else {
                        #pragma unroll 1
                        for (int j=tid;j<2816;j+=256) {
                            const float w0=rw[j];
                            #pragma unroll
                            for (int b=0;b<Vectors;++b)
                                v[b]+=p.router_in[size_t(b)*2816u+j]*w0;
                        }
                    }
                    #pragma unroll
                    for (int b=0;b<Vectors;++b) {
                        if (rr>0 || b>0) __syncthreads();
                        smem.n.partial[tid]=v[b];
                        __syncthreads();
                        if (tid<32) {
                            const float total=pffn_ordered_root(smem.n.partial,tid);
                            if (!tid) p.router_logits[size_t(b)*128u+row]=total;
                        }
                    }
                }
            } else {
                const size_t row_base=size_t(task-32u)*16u+size_t(wave)*2u;
                constexpr size_t row_bytes=88u*18u;
                if constexpr (Vectors==1) {
                    const auto* gp0=dg_w+row_base*row_bytes;
                    const auto* gp1=gp0+row_bytes;
                    const auto* up0=du_w+row_base*row_bytes;
                    const auto* up1=up0+row_bytes;
                    float ag0[4]{},au0[4]{},ag1[4]{},au1[4]{};
                    #pragma unroll 2
                    for (int qb=lane>>2;qb<88;qb+=8) {
                        const int col=qb*32+offset;
                        const float4 lo=input4(p.dense_in+col),hi=input4(p.dense_in+col+16);
                        float wv[8];
                        const auto* g0=gp0+size_t(qb)*18u;
                        const auto* u0=up0+size_t(qb)*18u;
                        dequant8(scale(g0),packed4(g0+2+offset),wv); fma8(wv,lo,hi,ag0);
                        dequant8(scale(u0),packed4(u0+2+offset),wv); fma8(wv,lo,hi,au0);
                        const auto* g1=gp1+size_t(qb)*18u;
                        const auto* u1=up1+size_t(qb)*18u;
                        dequant8(scale(g1),packed4(g1+2+offset),wv); fma8(wv,lo,hi,ag1);
                        dequant8(scale(u1),packed4(u1+2+offset),wv); fma8(wv,lo,hi,au1);
                    }
                    const float g0v=reduce(ag0),u0v=reduce(au0);
                    const float g1v=reduce(ag1),u1v=reduce(au1);
                    if (!lane) {
                        p.dense_gate[row_base]=gelu_mul(g0v,u0v);
                        p.dense_gate[row_base+1u]=gelu_mul(g1v,u1v);
                    }
                } else {
                    #pragma unroll 1
                    for (size_t rr=0;rr<2u;++rr) {
                        const size_t row=row_base+rr;
                        const auto* gp0=dg_w+row*row_bytes;
                        const auto* up0=du_w+row*row_bytes;
                        if constexpr (Vectors==2) {
                            float ag[2][4]{},au[2][4]{};
                            #pragma unroll 2
                            for (int qb=lane>>2;qb<88;qb+=8) {
                                const auto* gp=gp0+size_t(qb)*18u;
                                const auto* up_p=up0+size_t(qb)*18u;
                                const float dg=scale(gp),du=scale(up_p);
                                const uint32_t qg=packed4(gp+2+offset),qu=packed4(up_p+2+offset);
                                const int col=qb*32+offset;
                                const float4 lo0=input4(p.dense_in+col),hi0=input4(p.dense_in+col+16);
                                const float4 lo1=input4(p.dense_in+2816u+col),hi1=input4(p.dense_in+2816u+col+16);
                                float wv[8];
                                dequant8(dg,qg,wv); fma8(wv,lo0,hi0,ag[0]); fma8(wv,lo1,hi1,ag[1]);
                                dequant8(du,qu,wv); fma8(wv,lo0,hi0,au[0]); fma8(wv,lo1,hi1,au[1]);
                            }
                            #pragma unroll
                            for (int b=0;b<2;++b) {
                                const float g=reduce(ag[b]),u=reduce(au[b]);
                                if (!lane) p.dense_gate[size_t(b)*2112u+row]=gelu_mul(g,u);
                            }
                        } else {
                            // Single-pass gate+up for B=3,4 matching Wave 4a gate_up<4>.
                            float ag[Vectors][4]{},au[Vectors][4]{};
                            #pragma unroll 1
                            for (int qb=lane>>2;qb<88;qb+=8) {
                                const auto* gp=gp0+size_t(qb)*18u;
                                const auto* up_p=up0+size_t(qb)*18u;
                                const float dg=scale(gp),du=scale(up_p);
                                const uint32_t qg=packed4(gp+2+offset),qu=packed4(up_p+2+offset);
                                float wg[8],wu[8];
                                dequant8(dg,qg,wg);
                                dequant8(du,qu,wu);
                                const int col=qb*32+offset;
                                #pragma unroll
                                for (int b=0;b<Vectors;++b) {
                                    const float* xx=p.dense_in+size_t(b)*2816u;
                                    const float4 lo=input4(xx+col),hi=input4(xx+col+16);
                                    fma8(wg,lo,hi,ag[b]);
                                    fma8(wu,lo,hi,au[b]);
                                }
                            }
                            #pragma unroll
                            for (int b=0;b<Vectors;++b) {
                                const float g=reduce(ag[b]),u=reduce(au[b]);
                                if (!lane) p.dense_gate[size_t(b)*2112u+row]=gelu_mul(g,u);
                            }
                        }
                    }
                }
            }
        }
    }
    pffn_grid_barrier(p.grid_sync,epoch,tid);

    // ------------------------------------------------------------------
    // Stage 3a + 3b: Local Top-8 Sort (eliminates Grid Barrier 3!) followed
    // directly by Compact unique MoE gate_up (U*88 tiles) || Dense down.
    // Every CTA sorts the tiny L2-hot 128*B router_logits into smem.n.route_ids;
    // bid==0 publishes p.router_ids & p.router_weights before Grid Barrier 4.
    // ------------------------------------------------------------------
    {
        #pragma unroll 1
        for (int b=0;b<Vectors;++b) {
            if (b>0) __syncthreads();
            float value=0.f;
            int id=tid;
            if (tid<128) {
                value=p.router_logits[size_t(b)*128u+tid];
                const int bad=__any(!isfinite(value));
                if (!lane) smem.n.invalid[wave]=bad;
            }
            __syncthreads();
            const bool is_bad=smem.n.invalid[0]||smem.n.invalid[1]||smem.n.invalid[2]||smem.n.invalid[3];
            if (!is_bad && tid<128) {
                pffn_route_wave_sort(value,id,lane);
                if (lane<8) {
                    smem.n.sort_vals[wave*8+lane]=value;
                    smem.n.sort_idx[wave*8+lane]=id;
                }
            }
            __syncthreads();
            if (wave==0) {
                if (is_bad) {
                    if (lane<8) {
                        smem.n.route_ids[b*8+lane]=-1;
                        if (bid==0) {
                            p.router_ids[size_t(b)*8u+lane]=-1;
                            p.router_weights[size_t(b)*8u+lane]=NAN;
                        }
                    }
                } else {
                    value=smem.n.sort_vals[lane];
                    id=smem.n.sort_idx[lane];
                    pffn_route_wave_sort(value,id,lane);
                    const float maximum=__shfl(value,0,32);
                    const float exponential=lane<8?expf(value-maximum):0.f;
                    float denominator=0.f;
                    #pragma unroll
                    for (int k=0;k<8;++k) {
                        const float term=__shfl(exponential,k,32);
                        if (!lane) denominator+=term;
                    }
                    denominator=__shfl(denominator,0,32);
                    if (lane<8) {
                        smem.n.route_ids[b*8+lane]=id;
                        if (bid==0) {
                            p.router_ids[size_t(b)*8u+lane]=id;
                            p.router_weights[size_t(b)*8u+lane]=denominator?exponential/denominator:NAN;
                        }
                    }
                }
            }
        }
        __syncthreads();
        constexpr int total_slots=8*Vectors;
        if (wave==0) {
            const int my_id=lane<total_slots?smem.n.route_ids[lane]:-2;
            uint32_t match_mask=0u;
            bool is_first=false;
            if (lane<total_slots) {
                if (my_id<0 || my_id>=128) {
                    is_first=true;
                    match_mask=1u<<lane;
                } else {
                    #pragma unroll
                    for (int i=0;i<total_slots;++i)
                        if (smem.n.route_ids[i]==my_id) match_mask|=(1u<<i);
                    is_first=((match_mask & ((1u<<lane)-1u))==0u);
                }
            }
            const uint32_t uniq_mask=uint32_t(__ballot(is_first));
            // Longest-Processing-Time-First (LPT) ordering: schedule shared
            // multi-token experts (n_peers >= 2) first so heavy tiles run in
            // Pass 1 while all CTAs are active, never stranding the tail.
            int peer_cnt=0;
            if (is_first) {
                #pragma unroll
                for (int t=0;t<Vectors;++t)
                    if ((match_mask>>(t*8))&255u) ++peer_cnt;
            }
            const uint32_t heavy_mask=uint32_t(__ballot(is_first && peer_cnt>=2));
            const uint32_t light_mask=uniq_mask & ~heavy_mask;
            const int n_heavy=__popc(heavy_mask);
            if (is_first) {
                const uint32_t earlier=(1u<<lane)-1u;
                const int rank=(peer_cnt>=2)
                    ? __popc(heavy_mask & earlier)
                    : (n_heavy + __popc(light_mask & earlier));
                smem.n.unique_slots[rank]=lane;
                smem.n.unique_matches[rank]=match_mask;
            }
            if (lane==0) smem.n.num_unique=__popc(uniq_mask);
        }
        __syncthreads();
        const uint32_t mgu_tiles=uint32_t(smem.n.num_unique)*88u;
        constexpr uint32_t dd_rows_per_wave=(Vectors<=2)?2u:1u;
        constexpr uint32_t dd_tiles=2816u/(8u*dd_rows_per_wave);
        const auto* dd_w=static_cast<const unsigned char*>(p.dense_down_w);
        const auto* mgu_w=static_cast<const unsigned char*>(p.moe_gate_up_w);
        for (uint32_t task=bid;task<mgu_tiles+dd_tiles;task+=G) {
            if (task<mgu_tiles) {
                const uint32_t u=task/88u;
                const uint32_t rtile=task%88u;
                const size_t row=size_t(rtile)*8u+size_t(wave);
                const int slot=smem.n.unique_slots[u];
                const uint32_t matches=smem.n.unique_matches[u];
                const int e=smem.n.route_ids[slot];
                if (e<0 || e>=128) {
                    if (!lane) p.moe_act[size_t(slot)*704u+row]=NAN;
                    continue;
                }
                constexpr size_t row_bytes=88u*18u;
                const auto* gate=mgu_w+(size_t(e)*1408u+row)*row_bytes;
                const auto* up=gate+704u*row_bytes;
                if constexpr (Vectors==1) {
                    const float* xx=p.moe_in;
                    float ag[4]{},au[4]{};
                    #pragma unroll 2
                    for (int qb=lane>>2;qb<88;qb+=8) {
                        const int col=qb*32+offset;
                        const auto* gp=gate+size_t(qb)*18u;
                        const auto* up_p=up+size_t(qb)*18u;
                        const float dg=scale(gp),du=scale(up_p);
                        const uint32_t qg=packed4(gp+2+offset),qu=packed4(up_p+2+offset);
                        const float4 lo=input4(xx+col),hi=input4(xx+col+16);
                        float wg[8],wu[8];
                        dequant8(dg,qg,wg); fma8(wg,lo,hi,ag);
                        dequant8(du,qu,wu); fma8(wu,lo,hi,au);
                    }
                    const float g=reduce(ag),uval=reduce(au);
                    if (!lane) {
                        const float val=gelu_mul(g,uval);
                        uint32_t sm=matches;
                        while (sm) {
                            const int i=__ffs(sm)-1; sm&=sm-1u;
                            p.moe_act[size_t(i)*704u+row]=val;
                        }
                    }
                } else if constexpr (Vectors==2) {
                    const uint32_t s0=matches & 255u;
                    const uint32_t s1=(matches>>8) & 255u;
                    if (s0 && s1) {
                        const float* x0=p.moe_in;
                        const float* x1=p.moe_in+2816u;
                        float ag[4]{},au[4]{},pag[4]{},pau[4]{};
                        for (int qb=lane>>2;qb<88;qb+=8) {
                            const int col=qb*32+offset;
                            const auto* gp=gate+size_t(qb)*18u;
                            const auto* up_p=up+size_t(qb)*18u;
                            const float dg=scale(gp),du=scale(up_p);
                            const uint32_t qg=packed4(gp+2+offset),qu=packed4(up_p+2+offset);
                            const float4 lo=input4(x0+col),hi=input4(x0+col+16);
                            const float4 pl=input4(x1+col),ph=input4(x1+col+16);
                            float wg[8],wu[8];
                            dequant8(dg,qg,wg); fma8(wg,lo,hi,ag); fma8(wg,pl,ph,pag);
                            dequant8(du,qu,wu); fma8(wu,lo,hi,au); fma8(wu,pl,ph,pau);
                        }
                        const float g0=reduce(ag),u0=reduce(au),g1=reduce(pag),u1=reduce(pau);
                        if (!lane) {
                            const float v0=gelu_mul(g0,u0),v1=gelu_mul(g1,u1);
                            uint32_t m0=s0;
                            while (m0) { const int i=__ffs(m0)-1; m0&=m0-1u; p.moe_act[size_t(i)*704u+row]=v0; }
                            uint32_t m1=s1;
                            while (m1) { const int i=__ffs(m1)-1; m1&=m1-1u; p.moe_act[size_t(8+i)*704u+row]=v1; }
                        }
                    } else {
                        const int t0=s0?0:1;
                        const float* xx=p.moe_in+size_t(t0)*2816u;
                        float ag[4]{},au[4]{};
                        #pragma unroll 2
                        for (int qb=lane>>2;qb<88;qb+=8) {
                            const int col=qb*32+offset;
                            const auto* gp=gate+size_t(qb)*18u;
                            const auto* up_p=up+size_t(qb)*18u;
                            const float dg=scale(gp),du=scale(up_p);
                            const uint32_t qg=packed4(gp+2+offset),qu=packed4(up_p+2+offset);
                            const float4 lo=input4(xx+col),hi=input4(xx+col+16);
                            float wg[8],wu[8];
                            dequant8(dg,qg,wg); fma8(wg,lo,hi,ag);
                            dequant8(du,qu,wu); fma8(wu,lo,hi,au);
                        }
                        const float g=reduce(ag),uval=reduce(au);
                        if (!lane) {
                            const float val=gelu_mul(g,uval);
                            uint32_t m=s0?s0:s1;
                            while (m) {
                                const int i=__ffs(m)-1; m&=m-1u;
                                p.moe_act[(size_t(t0)*8u+i)*704u+row]=val;
                            }
                        }
                    }
                } else {
                    // Exact Wave 4a gate_up_quad structure: separate n_peers=1/2/3/4 loops.
                    unsigned tmask=0u;
                    #pragma unroll
                    for (int t=0;t<Vectors;++t)
                        if ((matches>>(t*8))&255u) tmask|=(1u<<t);
                    const int n_peers=__popc(tmask);
                    if (n_peers==0) continue;
                    unsigned tm=tmask;
                    const int p0=__ffs(tm)-1; tm&=tm-1u;
                    const int p1=tm?(__ffs(tm)-1):0; tm&=tm-1u;
                    const int p2=tm?(__ffs(tm)-1):0; tm&=tm-1u;
                    const int p3=tm?(__ffs(tm)-1):0;
                    if (n_peers==1) {
                        const float* x0=p.moe_in+size_t(p0)*2816u;
                        float ag[4]{},au[4]{};
                        #pragma unroll 2
                        for (int qb=lane>>2;qb<88;qb+=8) {
                            const int col=qb*32+offset;
                            const auto* gp=gate+size_t(qb)*18u;
                            const auto* up_p=up+size_t(qb)*18u;
                            const float dg=scale(gp),du=scale(up_p);
                            const uint32_t qg=packed4(gp+2+offset),qu=packed4(up_p+2+offset);
                            const float4 lo=input4(x0+col),hi=input4(x0+col+16);
                            float wg[8],wu[8];
                            dequant8(dg,qg,wg); fma8(wg,lo,hi,ag);
                            dequant8(du,qu,wu); fma8(wu,lo,hi,au);
                        }
                        const float g=reduce(ag),uval=reduce(au);
                        if (!lane) {
                            const float val=gelu_mul(g,uval);
                            unsigned slots=(matches>>(p0*8))&255u;
                            for (int s_it=0;s_it<8 && slots;++s_it) {
                                const int i=__ffs(slots)-1; slots&=slots-1u;
                                p.moe_act[(size_t(p0)*8u+i)*704u+row]=val;
                            }
                        }
                    } else {
                        // Single 2-pass loop (pass=0 gate, pass=1 up) with split lo/hi
                        // x loads on n_peers>=3 keeps B=3/4 persistent kernel <=96 VGPRs
                        // (16 waves/SIMD = 384 resident CTAs = 100% GPU occupancy).
                        float g0=0.f,g1=0.f,g2=0.f,g3=0.f,u0=0.f,u1=0.f,u2=0.f,u3=0.f;
                        #pragma unroll 1
                        for (int pass=0;pass<2;++pass) {
                            const unsigned char* plane=pass?up:gate;
                            const float* x0=p.moe_in+size_t(p0)*2816u;
                            const float* x1=p.moe_in+size_t(p1)*2816u;
                            float r0=0.f,r1=0.f,r2=0.f,r3=0.f;
                            if (n_peers==2) {
                                float a0[4]{},a1[4]{};
                                for (int qb=lane>>2;qb<88;qb+=8) {
                                    const auto* wp=plane+size_t(qb)*18u;
                                    float wv[8]; dequant8(scale(wp),packed4(wp+2+offset),wv);
                                    const int col=qb*32+offset;
                                    fma8(wv,input4(x0+col),input4(x0+col+16),a0);
                                    fma8(wv,input4(x1+col),input4(x1+col+16),a1);
                                }
                                r0=reduce(a0); r1=reduce(a1);
                            } else if (n_peers==3) {
                                const float* x2=p.moe_in+size_t(p2)*2816u;
                                float a0[4]{},a1[4]{},a2[4]{};
                                for (int qb=lane>>2;qb<88;qb+=8) {
                                    const auto* wp=plane+size_t(qb)*18u;
                                    const float d=scale(wp);
                                    const uint32_t qs=packed4(wp+2+offset)^0x88888888u;
                                    const int col=qb*32+offset;
                                    const float w0=d*float(int32_t(qs<<28)>>28),
                                                w1=d*float(int32_t(qs<<20)>>28),
                                                w2=d*float(int32_t(qs<<12)>>28),
                                                w3=d*float(int32_t(qs<<4)>>28);
                                    auto acc4=[&](float4 xv,float* a) {
                                        a[0]=__builtin_fmaf(w0,xv.x,a[0]); a[1]=__builtin_fmaf(w1,xv.y,a[1]);
                                        a[2]=__builtin_fmaf(w2,xv.z,a[2]); a[3]=__builtin_fmaf(w3,xv.w,a[3]);
                                    };
                                    acc4(input4(x0+col),a0); acc4(input4(x1+col),a1); acc4(input4(x2+col),a2);
                                    const float w4=d*float(int32_t(qs<<24)>>28),
                                                w5=d*float(int32_t(qs<<16)>>28),
                                                w6=d*float(int32_t(qs<<8)>>28),
                                                w7=d*float(int32_t(qs)>>28);
                                    auto acc4h=[&](float4 xv,float* a) {
                                        a[0]=__builtin_fmaf(w4,xv.x,a[0]); a[1]=__builtin_fmaf(w5,xv.y,a[1]);
                                        a[2]=__builtin_fmaf(w6,xv.z,a[2]); a[3]=__builtin_fmaf(w7,xv.w,a[3]);
                                    };
                                    acc4h(input4(x0+col+16),a0); acc4h(input4(x1+col+16),a1); acc4h(input4(x2+col+16),a2);
                                }
                                r0=reduce(a0); r1=reduce(a1); r2=reduce(a2);
                            } else {
                                const float* x2=p.moe_in+size_t(p2)*2816u;
                                const float* x3=p.moe_in+size_t(p3)*2816u;
                                float a0[4]{},a1[4]{},a2[4]{},a3[4]{};
                                for (int qb=lane>>2;qb<88;qb+=8) {
                                    const auto* wp=plane+size_t(qb)*18u;
                                    const float d=scale(wp);
                                    const uint32_t qs=packed4(wp+2+offset)^0x88888888u;
                                    const int col=qb*32+offset;
                                    const float w0=d*float(int32_t(qs<<28)>>28),
                                                w1=d*float(int32_t(qs<<20)>>28),
                                                w2=d*float(int32_t(qs<<12)>>28),
                                                w3=d*float(int32_t(qs<<4)>>28);
                                    auto acc4=[&](float4 xv,float* a) {
                                        a[0]=__builtin_fmaf(w0,xv.x,a[0]); a[1]=__builtin_fmaf(w1,xv.y,a[1]);
                                        a[2]=__builtin_fmaf(w2,xv.z,a[2]); a[3]=__builtin_fmaf(w3,xv.w,a[3]);
                                    };
                                    acc4(input4(x0+col),a0); acc4(input4(x1+col),a1);
                                    acc4(input4(x2+col),a2); acc4(input4(x3+col),a3);
                                    const float w4=d*float(int32_t(qs<<24)>>28),
                                                w5=d*float(int32_t(qs<<16)>>28),
                                                w6=d*float(int32_t(qs<<8)>>28),
                                                w7=d*float(int32_t(qs)>>28);
                                    auto acc4h=[&](float4 xv,float* a) {
                                        a[0]=__builtin_fmaf(w4,xv.x,a[0]); a[1]=__builtin_fmaf(w5,xv.y,a[1]);
                                        a[2]=__builtin_fmaf(w6,xv.z,a[2]); a[3]=__builtin_fmaf(w7,xv.w,a[3]);
                                    };
                                    acc4h(input4(x0+col+16),a0); acc4h(input4(x1+col+16),a1);
                                    acc4h(input4(x2+col+16),a2); acc4h(input4(x3+col+16),a3);
                                }
                                r0=reduce(a0); r1=reduce(a1); r2=reduce(a2); r3=reduce(a3);
                            }
                            if (pass==0) { g0=r0; g1=r1; g2=r2; g3=r3; }
                            else { u0=r0; u1=r1; u2=r2; u3=r3; }
                        }
                        auto store_peer=[&](int t,float gval,float uval) {
                            if (!lane) {
                                const float val=gelu_mul(gval,uval);
                                unsigned slots=(matches>>(t*8))&255u;
                                for (int s_it=0;s_it<8 && slots;++s_it) {
                                    const int i=__ffs(slots)-1; slots&=slots-1u;
                                    p.moe_act[(size_t(t)*8u+i)*704u+row]=val;
                                }
                            }
                        };
                        store_peer(p0,g0,u0);
                        store_peer(p1,g1,u1);
                        if (n_peers>=3) store_peer(p2,g2,u2);
                        if (n_peers>=4) store_peer(p3,g3,u3);
                    }
                }
            } else {
                const uint32_t dt=task-mgu_tiles;
                const size_t first_row=size_t(dt)*(8u*dd_rows_per_wave)+size_t(wave)*dd_rows_per_wave;
                constexpr size_t row_bytes=66u*18u;
                const auto* ww=dd_w+first_row*row_bytes;
                float acc[dd_rows_per_wave][Vectors][4]{};
                if constexpr (dd_rows_per_wave==1) {
                    auto dd_step=[&](int qb) {
                        const auto* wp=ww+size_t(qb)*18u;
                        float a[8]; dequant8(scale(wp),packed4(wp+2+offset),a);
                        const int col=qb*32+offset;
                        #pragma unroll
                        for (int b=0;b<Vectors;++b) {
                            const float* xx=p.dense_gate+size_t(b)*2112u;
                            fma8(a,input4(xx+col),input4(xx+col+16),acc[0][b]);
                        }
                    };
                    if constexpr (Vectors<=2) {
                        #pragma unroll 2
                        for (int qb=lane>>2;qb<66;qb+=8) dd_step(qb);
                    } else {
                        for (int qb=lane>>2;qb<66;qb+=8) dd_step(qb);
                    }
                } else {
                    for (int qb=lane>>2;qb<66;qb+=8) {
                        const auto* wp0=ww+size_t(qb)*18u;
                        const auto* wp1=wp0+row_bytes;
                        float a0[8],a1[8];
                        dequant8(scale(wp0),packed4(wp0+2+offset),a0);
                        dequant8(scale(wp1),packed4(wp1+2+offset),a1);
                        const int col=qb*32+offset;
                        #pragma unroll
                        for (int b=0;b<Vectors;++b) {
                            const float* xx=p.dense_gate+size_t(b)*2112u;
                            const float4 lo=input4(xx+col),hi=input4(xx+col+16);
                            fma8(a0,lo,hi,acc[0][b]);
                            fma8(a1,lo,hi,acc[1][b]);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t r=0;r<dd_rows_per_wave;++r) {
                    #pragma unroll
                    for (int b=0;b<Vectors;++b) {
                        const float v=reduce(acc[r][b]);
                        if (!lane) p.dense_out[size_t(b)*2816u+first_row+r]=v;
                    }
                }
            }
        }
    }
    pffn_grid_barrier(p.grid_sync,epoch,tid);

    // ------------------------------------------------------------------
    // Stage 4: MoE down_reduce (704*B tiles, token-inner L2 co-scheduling)
    // B=1 uses Row22Weights (0.423 ms); B>=2 uses Row22Raw burst (-0.099 ms B=4).
    // ------------------------------------------------------------------
    {
        #pragma clang fp contract(off)
        const auto* md_w=static_cast<const unsigned char*>(p.moe_down_w);
        constexpr size_t row_bytes=22u*18u;
        const int qb0=lane>>2;
        const bool has2=(qb0+16)<22;
        const int col0=qb0*32+offset, col1=(qb0+8)*32+offset, col2=(qb0+16)*32+offset;
        const uint32_t total_tiles=704u*uint32_t(Vectors);
        for (uint32_t task=bid;task<total_tiles;task+=G) {
            const size_t token=size_t(task%uint32_t(Vectors));
            const size_t first=size_t(task/uint32_t(Vectors))*4u;
            const auto* token_ids=p.router_ids+token*8u;
            const auto* token_route=p.router_weights+token*8u;
            const int expert=token_ids[wave];
            if (expert>=0 && expert<128) {
                const auto* ww=md_w+(size_t(expert)*2816u+first)*row_bytes;
                const auto* xx=p.moe_act+(token*8u+wave)*704u;
                const float4 lo0=input4(xx+col0), hi0=input4(xx+col0+16);
                const float4 lo1=input4(xx+col1), hi1=input4(xx+col1+16);
                float4 lo2{}, hi2{};
                if (has2) {
                    lo2=input4(xx+col2);
                    hi2=input4(xx+col2+16);
                }
                if constexpr (Vectors>=2) {
                    Row22Raw rw[4];
                    load_row22_burst<4>(ww,qb0,offset,has2,rw);
                    #pragma unroll
                    for (int r=0;r<4;++r) {
                        const float v=eval_row22_raw(rw[r],lo0,hi0,lo1,hi1,lo2,hi2,has2);
                        if (!lane) smem.results[wave][r]=v;
                    }
                } else {
                    Row22Weights cur=load_row22(ww,qb0,offset,has2);
                    #pragma unroll
                    for (int r=0;r<4;++r) {
                        Row22Weights nxt{};
                        if (r+1<4) nxt=load_row22(ww+size_t(r+1)*row_bytes,qb0,offset,has2);
                        const float v=eval_row22(cur,lo0,hi0,lo1,hi1,lo2,hi2,has2);
                        if (!lane) smem.results[wave][r]=v;
                        if (r+1<4) cur=nxt;
                    }
                }
            } else if (!lane) {
                #pragma unroll
                for (int r=0;r<4;++r) smem.results[wave][r]=NAN;
            }
            __syncthreads();
            if (tid<4) {
                float sum=0.f;
                #pragma unroll
                for (int e=0;e<8;++e) {
                    const int id=token_ids[e];
                    const float scaled=id>=0 && id<128?smem.results[e][tid]*p.moe_down_scale_w[id]:NAN;
                    sum=__builtin_fmaf(token_route[e],scaled,sum);
                }
                p.moe_raw[token*2816u+first+tid]=sum;
            }
            __syncthreads();
        }
    }
    pffn_grid_barrier(p.grid_sync,epoch,tid);

    // ------------------------------------------------------------------
    // Stage 5: ffn_finish_next_norm (1 CTA per token b in 0..Vectors-1)
    // Register-resident dv[11], mv[11] match fast_ffn_finish_next_norm bitwise.
    // ------------------------------------------------------------------
    if (bid<uint32_t(Vectors)) {
        const size_t base=size_t(bid)*2816u;
        const int cols_norm=2816;
        float dv[11], mv[11];
        float ds=0.f,ms=0.f;
        #pragma unroll
        for (int j=0;j<11;++j) {
            const int col=j*256+tid;
            dv[j]=p.dense_out[base+col];
            mv[j]=p.moe_raw[base+col];
            ds=fmaf(dv[j],dv[j],ds);
            ms=fmaf(mv[j],mv[j],ms);
        }
        smem.n.partial[tid]=ds;
        smem.n.mp[tid]=ms;
        __syncthreads();
        if (tid<32) {
            const float dsum=pffn_ordered_root(smem.n.partial,tid);
            const float msum=pffn_ordered_root(smem.n.mp,tid);
            if (!tid) {
                smem.n.partial[0]=rsqrtf(dsum/cols_norm+p.eps);
                smem.n.mp[0]=rsqrtf(msum/cols_norm+p.eps);
            }
        }
        __syncthreads();
        const float di=smem.n.partial[0],mi=smem.n.mp[0];
        float sum=0.f;
        #pragma unroll
        for (int j=0;j<11;++j) {
            #pragma clang fp contract(off)
            const int col=j*256+tid;
            const float dn=dv[j]*di;
            const float dw=dn*p.post_ffw_norm_1_w[col];
            const float mn=mv[j]*mi;
            const float mw=mn*p.post_ffw_norm_2_w[col];
            dv[j]=dw+mw;
            sum=fmaf(dv[j],dv[j],sum);
        }
        __syncthreads();
        smem.n.partial[tid]=sum;
        __syncthreads();
        if (tid<32) {
            const float s=pffn_ordered_root(smem.n.partial,tid);
            if (!tid) smem.n.partial[0]=rsqrtf(s/cols_norm+p.eps);
        }
        __syncthreads();
        float inv=smem.n.partial[0];
        sum=0.f;
        const float lscale=p.layer_scale_w[0];
        const bool do_next=(p.next_norm_w!=nullptr && p.next_norm!=nullptr);
        #pragma unroll
        for (int j=0;j<11;++j) {
            #pragma clang fp contract(off)
            const int col=j*256+tid;
            const float n=dv[j]*inv;
            const float weighted=n*p.post_ffw_norm_w[col];
            const float added=p.residual_out[base+col]+weighted;
            const float scaled=added*lscale;
            p.out[base+col]=scaled;
            if (do_next) {
                dv[j]=scaled;
                sum=fmaf(scaled,scaled,sum);
            }
        }
        if (do_next) {
            __syncthreads();
            smem.n.partial[tid]=sum;
            __syncthreads();
            if (tid<32) {
                const float s=pffn_ordered_root(smem.n.partial,tid);
                if (!tid) smem.n.partial[0]=rsqrtf(s/cols_norm+p.eps);
            }
            __syncthreads();
            inv=smem.n.partial[0];
            #pragma unroll
            for (int j=0;j<11;++j) {
                #pragma clang fp contract(off)
                const int col=j*256+tid;
                const float n=dv[j]*inv;
                p.next_norm[base+col]=n*p.next_norm_w[col];
            }
        }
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
    const dim3 grid((uint64_t(rows)+63)/64,batch);
    if (g4::gpu_arch::current_device_is_rdna4()) {
        arch_gfx12::wmma_vector_gfx12<<<grid,Threads,0,stream>>>(
            static_cast<const unsigned char*>(w),x,out,rows,cols,ids,experts,stride,status);
    } else {
        wmma_vector<<<grid,Threads,0,stream>>>(
            static_cast<const unsigned char*>(w),x,out,rows,cols,ids,experts,stride,status);
    }
    checked();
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
    const auto* packed=static_cast<const unsigned char*>(w);
    if (batch==2)
        gate_up<true><<<grid,Threads,0,stream>>>(packed,x,ids,out,experts,hidden,cols);
    else if (batch==4 && selected==8)
        gate_up_quad<<<grid,Threads,0,stream>>>(packed,x,ids,out,experts,hidden,cols);
    else
        gate_up<false><<<grid,Threads,0,stream>>>(packed,x,ids,out,experts,hidden,cols);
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
template<int Rows>
static void dispatch_down_reduce(const unsigned char* packed,const float* x,const int32_t* ids,
        const float* scales,const float* route,float* out,int experts,int rows,int cols,
        int batch,hipStream_t stream) {
    const uint32_t row_tiles=uint32_t((uint64_t(rows)+Rows-1)/Rows);
    if (batch>=2)
        down_reduce<Rows,false,true><<<dim3(uint32_t(batch),row_tiles),256,0,stream>>>(
            packed,x,ids,scales,route,out,experts,rows,cols);
    else
        down_reduce<Rows,false,false><<<dim3(uint32_t(batch),row_tiles),256,0,stream>>>(
            packed,x,ids,scales,route,out,experts,rows,cols);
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
    if (rows_per_cta==2)
        dispatch_down_reduce<2>(packed,x,ids,scales,route,out,experts,rows,cols,batch,stream);
    else if (rows_per_cta==4)
        dispatch_down_reduce<4>(packed,x,ids,scales,route,out,experts,rows,cols,batch,stream);
    else
        dispatch_down_reduce<8>(packed,x,ids,scales,route,out,experts,rows,cols,batch,stream);
    checked();
}
template<int Rows>
static void dispatch_down_reduce_finish(const unsigned char* packed,const float* x,
        const int32_t* ids,const float* scales,const float* route,float* moe_raw,
        const float* dense_raw,const float* residual,const float* dense_weight,
        const float* moe_weight,const float* final_weight,const float* layer_scale,
        const float* next_weight,float* out,float* next_norm,uint32_t* sync_counters,
        int experts,int rows,int cols,int batch,float eps,hipStream_t stream) {
    const uint32_t row_tiles=uint32_t((uint64_t(rows)+Rows-1)/Rows);
    if (batch>=2)
        down_reduce<Rows,true,true><<<dim3(uint32_t(batch),row_tiles),256,0,stream>>>(
            packed,x,ids,scales,route,moe_raw,experts,rows,cols,
            dense_raw,residual,dense_weight,moe_weight,final_weight,layer_scale,
            next_weight,out,next_norm,sync_counters,eps);
    else
        down_reduce<Rows,true,false><<<dim3(uint32_t(batch),row_tiles),256,0,stream>>>(
            packed,x,ids,scales,route,moe_raw,experts,rows,cols,
            dense_raw,residual,dense_weight,moe_weight,final_weight,layer_scale,
            next_weight,out,next_norm,sync_counters,eps);
}
void decode_q4_expert_down_reduce_finish(
        const void* w,const float* x,const int32_t* ids,
        const float* scales,const float* route,float* moe_raw,
        const float* dense_raw,const float* residual,
        const float* dense_weight,const float* moe_weight,
        const float* final_weight,const float* layer_scale,
        const float* next_weight,float* out,float* next_norm,
        uint32_t* sync_counters,int experts,int rows,int cols,
        int rows_per_cta,int batch,float eps,hipStream_t stream) {
    validate(w,x,ids,moe_raw,experts,8,rows,cols);
    validate_batch(batch,8,1,rows,cols);
    if (rows!=2816 || !scales || !route || !dense_raw || !residual || !dense_weight ||
        !moe_weight || !final_weight || !layer_scale || !next_weight || !out || !next_norm ||
        !sync_counters || !std::isfinite(eps) || eps<=0.f ||
        uintptr_t(scales)%4 || uintptr_t(route)%4 || uintptr_t(dense_raw)%4 ||
        uintptr_t(residual)%4 || uintptr_t(dense_weight)%4 || uintptr_t(moe_weight)%4 ||
        uintptr_t(final_weight)%4 || uintptr_t(layer_scale)%4 || uintptr_t(next_weight)%4 ||
        uintptr_t(out)%4 || uintptr_t(next_norm)%4 || uintptr_t(sync_counters)%4 ||
        (rows_per_cta!=2 && rows_per_cta!=4 && rows_per_cta!=8))
        throw std::invalid_argument("decode Q4 down reduce finish invalid arguments");
    const auto* packed=static_cast<const unsigned char*>(w);
    if (rows_per_cta==2)
        dispatch_down_reduce_finish<2>(packed,x,ids,scales,route,moe_raw,dense_raw,residual,
            dense_weight,moe_weight,final_weight,layer_scale,next_weight,out,next_norm,
            sync_counters,experts,rows,cols,batch,eps,stream);
    else if (rows_per_cta==4)
        dispatch_down_reduce_finish<4>(packed,x,ids,scales,route,moe_raw,dense_raw,residual,
            dense_weight,moe_weight,final_weight,layer_scale,next_weight,out,next_norm,
            sync_counters,experts,rows,cols,batch,eps,stream);
    else
        dispatch_down_reduce_finish<8>(packed,x,ids,scales,route,moe_raw,dense_raw,residual,
            dense_weight,moe_weight,final_weight,layer_scale,next_weight,out,next_norm,
            sync_counters,experts,rows,cols,batch,eps,stream);
    checked();
}

template<int Vectors>
static uint32_t persistent_ffn_resident_ctas() {
    static uint32_t cached = 0;
    if (cached) return cached;
    int dev=0, cu_count=0, max_blocks=0;
    if (hipGetDevice(&dev)!=hipSuccess ||
        hipDeviceGetAttribute(&cu_count,hipDeviceAttributeMultiprocessorCount,dev)!=hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks,persistent_ffn_layer_kernel<Vectors>,256,0)!=hipSuccess ||
        cu_count<1 || max_blocks<1)
        throw std::runtime_error("decode_persistent_ffn_layer occupancy query failed");
    // Cap to <=2 CTAs/CU (192 resident CTAs on 96-CU 7900 XTX, leaving >=1-2 full
    // spare CTA slots on EVERY CU) so 30-layer HIP Graph replay on a desktop GPU
    // can never deadlock the grid barrier under WGP/SE skew or compositor waves.
    // Stage 2 (32 4-row router + 132 16-row dense gate_up = 164 tiles) fits in 1.0 wave!
    const int safe_blocks=max_blocks>=3?2:1;
    uint32_t ctas=uint32_t(cu_count*safe_blocks);
    if (const char* env=std::getenv("G4_PERSISTENT_CTAS"); env && *env) {
        const int req=std::atoi(env);
        if (req>=1 && req<=cu_count*max_blocks) ctas=uint32_t(req);
    }
    cached=ctas;
    return cached;
}

void decode_persistent_ffn_layer(const PersistentFfnParams& p, hipStream_t stream) {
    if (p.batch<1 || p.batch>4 || !p.att_raw || !p.residual || !p.residual_out ||
        !p.dense_in || !p.moe_in || !p.router_in || !p.dense_gate || !p.dense_out ||
        !p.router_logits || !p.router_ids || !p.router_weights || !p.moe_act ||
        !p.moe_raw || !p.out || !p.post_attn_norm_w || !p.ffn_norm_w ||
        !p.pre_ffw_norm_2_w || !p.router_scale_w || !p.dense_gate_w || !p.dense_up_w ||
        !p.dense_down_w || !p.router_w || !p.moe_gate_up_w || !p.moe_down_w ||
        !p.moe_down_scale_w || !p.post_ffw_norm_1_w || !p.post_ffw_norm_2_w ||
        !p.post_ffw_norm_w || !p.layer_scale_w || !p.grid_sync ||
        !std::isfinite(p.eps) || p.eps<=0.f || !std::isfinite(p.router_scalar) ||
        uintptr_t(p.dense_gate_w)%2 || uintptr_t(p.dense_up_w)%2 ||
        uintptr_t(p.dense_down_w)%2 || uintptr_t(p.moe_gate_up_w)%2 ||
        uintptr_t(p.moe_down_w)%2 || uintptr_t(p.grid_sync)%4)
        throw std::invalid_argument("decode_persistent_ffn_layer invalid arguments");
    if (p.batch==4)
        persistent_ffn_layer_kernel<4><<<persistent_ffn_resident_ctas<4>(),256,0,stream>>>(p);
    else if (p.batch==3)
        persistent_ffn_layer_kernel<3><<<persistent_ffn_resident_ctas<3>(),256,0,stream>>>(p);
    else if (p.batch==2)
        persistent_ffn_layer_kernel<2><<<persistent_ffn_resident_ctas<2>(),256,0,stream>>>(p);
    else
        persistent_ffn_layer_kernel<1><<<persistent_ffn_resident_ctas<1>(),256,0,stream>>>(p);
    checked();
}

namespace {

__global__ void offload_increment_step_kernel(uint32_t* __restrict__ d_step_seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_step_seq = (*d_step_seq) + 1u;
    }
}

__global__ __launch_bounds__(256)
void offload_mailbox_dispatch_kernel(const int32_t* __restrict__ ids,
                                     const float* __restrict__ tmp_in,
                                     const void* const* __restrict__ d_gu_ptrs,
                                     uint32_t* __restrict__ d_expert_hits,
                                     uint32_t* __restrict__ d_has_cold,
                                     const uint32_t* __restrict__ d_step_seq,
                                     OffloadMailboxLayer* __restrict__ mb,
                                     int batch, int hidden_dim,
                                     const uint32_t* __restrict__ d_timeout_flag) {
    __shared__ uint32_t s_cold_count;
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        if (d_timeout_flag && __hip_atomic_load(d_timeout_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
            s_cold_count = 0u;
            *d_has_cold = 0u;
        } else {
            const int total_slots = batch * 8;
            uint32_t cold = 0;
            for (int i = 0; i < total_slots; ++i) {
                const int32_t eid = ids[i];
                if (eid < 0 || eid >= 128) continue;
                if (d_expert_hits) atomicAdd(d_expert_hits + eid, 1u);
                if (d_gu_ptrs[eid] == nullptr) {
                    mb->cold_tok[cold] = i >> 3;
                    mb->cold_eid[cold] = eid;
                    mb->cold_slot[cold] = i;
                    ++cold;
                }
            }
            s_cold_count = cold;
            *d_has_cold = cold > 0 ? 1u : 0u;
        }
    }
    __syncthreads();
    const uint32_t cold = s_cold_count;
    if (cold == 0u) return;

    // Coalesced float4 copy of tmp_in[0 .. batch*hidden_dim - 1] into coherent host mailbox.
    const int total_f4 = (batch * hidden_dim) >> 2;
    const auto* src4 = reinterpret_cast<const float4*>(tmp_in);
    auto* dst4 = reinterpret_cast<float4*>(mb->input_buf);
    for (int i = tid; i < total_f4; i += 256) {
        dst4[i] = src4[i];
    }
    __syncthreads();
    if (tid == 0) {
        mb->batch_size = uint32_t(batch);
        mb->cold_count = cold;
        const uint32_t seq = *d_step_seq;
        __hip_atomic_store(&mb->req_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(32)
void offload_mailbox_wait_kernel(const uint32_t* __restrict__ d_has_cold,
                                 const uint32_t* __restrict__ d_step_seq,
                                 const OffloadMailboxLayer* __restrict__ mb,
                                 uint32_t* __restrict__ d_timeout_flag,
                                 uint64_t max_spins) {
    if (threadIdx.x != 0) return;
    if (*d_has_cold == 0u) return;
    if (d_timeout_flag && __hip_atomic_load(d_timeout_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
        return;
    }
    const uint32_t seq = *d_step_seq;
    for (uint64_t s = 0; s < max_spins; ++s) {
        const uint32_t done = __hip_atomic_load(&mb->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (done == seq) return;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_s_sleep(2);
#endif
    }
    if (d_timeout_flag) {
        __hip_atomic_store(d_timeout_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template<bool PairReuse=false>
__global__ __launch_bounds__(Threads)
void gate_up_ptr(const void* const* __restrict__ gu_ptrs,
                 const float* __restrict__ x, const int32_t* __restrict__ ids,
                 float* __restrict__ y, int experts, int hidden, int cols) {
    const int lane = threadIdx.x & 31, row = int(blockIdx.x) * 4 + threadIdx.x / 32;
    const size_t b = size_t(blockIdx.z) * gridDim.y + blockIdx.y;
    if (row >= hidden) return;
    const int e = ids[b];
    if (e < 0 || e >= experts) { if (!lane) y[size_t(b) * hidden + row] = NAN; return; }
    const auto* exp_w = static_cast<const unsigned char*>(gu_ptrs[e]);
    if (!exp_w) return; // Cold expert handled by CPU.
    int peer = -1;
    if constexpr (PairReuse) {
        const int count = gridDim.y, selected = blockIdx.y;
        if (blockIdx.z == 1) {
            for (int i = 0; i < count; ++i) if (ids[i] == e) return;
        } else {
            bool owner = true;
            for (int i = 0; i < selected; ++i) if (ids[i] == e) owner = false;
            if (owner) for (int i = 0; i < count; ++i) if (ids[count + i] == e) { peer = i; break; }
        }
    }
    const int blocks = cols / 32, offset = (lane & 3) * 4;
    const size_t row_bytes = size_t(blocks) * 18;
    const auto* gate = exp_w + size_t(row) * row_bytes;
    const auto* up = gate + size_t(hidden) * row_bytes;
    const auto* xx = x + size_t(blockIdx.z) * cols;
    if constexpr (PairReuse) {
        if (peer >= 0) {
            const auto* px = x + cols;
            float a[4]{}, c[4]{}, pa[4]{}, pc[4]{};
            for (int qb = lane >> 2; qb < blocks; qb += 8) {
                const int col = qb * 32 + offset;
                const auto* gp = gate + size_t(qb) * 18;
                const auto* up_p = up + size_t(qb) * 18;
                const float dg = scale(gp); const uint32_t qg = packed4(gp + 2 + offset);
                const float du = scale(up_p); const uint32_t qu = packed4(up_p + 2 + offset);
                const float4 lo = input4(xx + col), hi = input4(xx + col + 16);
                const float4 pl = input4(px + col), ph = input4(px + col + 16);
                float wg[8], wu[8];
                dequant8(dg, qg, wg); fma8(wg, lo, hi, a); fma8(wg, pl, ph, pa);
                dequant8(du, qu, wu); fma8(wu, lo, hi, c); fma8(wu, pl, ph, pc);
            }
            const float g = reduce(a), u = reduce(c), pg = reduce(pa), pu = reduce(pc);
            if (!lane) {
                y[size_t(b) * hidden + row] = gelu_mul(g, u);
                const float value = gelu_mul(pg, pu);
                for (unsigned i = 0; i < gridDim.y; ++i)
                    if (ids[gridDim.y + i] == e) y[(size_t(gridDim.y) + i) * hidden + row] = value;
            }
            return;
        }
    }
    float a[4]{}, c[4]{};
    #pragma unroll 2
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const int col = qb * 32 + offset;
        const auto* gp = gate + size_t(qb) * 18;
        const auto* up_p = up + size_t(qb) * 18;
        const float dg = scale(gp); const uint32_t qg = packed4(gp + 2 + offset);
        const float du = scale(up_p); const uint32_t qu = packed4(up_p + 2 + offset);
        const float4 lo = input4(xx + col), hi = input4(xx + col + 16);
        float wg[8], wu[8];
        dequant8(dg, qg, wg); fma8(wg, lo, hi, a);
        dequant8(du, qu, wu); fma8(wu, lo, hi, c);
    }
    const float g = reduce(a), u = reduce(c);
    if (!lane) y[size_t(b) * hidden + row] = gelu_mul(g, u);
}

__global__ __launch_bounds__(Threads)
void gate_up_ptr_quad(const void* const* __restrict__ gu_ptrs,
                      const float* __restrict__ x, const int32_t* __restrict__ ids,
                      float* __restrict__ y, int experts, int hidden, int cols) {
    const int lane = threadIdx.x & 31, row = int(blockIdx.x) * 4 + threadIdx.x / 32;
    const size_t b = size_t(blockIdx.z) * 8 + blockIdx.y;
    if (row >= hidden) return;
    const int e = ids[b];
    if (e < 0 || e >= experts) { if (!lane) y[b * hidden + row] = NAN; return; }
    const auto* exp_w = static_cast<const unsigned char*>(gu_ptrs[e]);
    if (!exp_w) return;
    const unsigned matches = unsigned(__ballot(ids[lane] == e));
    const int my_bit = int(b);
    if (matches & ((1u << my_bit) - 1u)) return;
    int peers[4]{};
    int n_peers = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        if ((matches >> (t * 8)) & 255u) peers[n_peers++] = t;
    const int blocks = cols / 32, offset = (lane & 3) * 4;
    const size_t row_bytes = size_t(blocks) * 18;
    const auto* gate = exp_w + size_t(row) * row_bytes;
    const auto* up = gate + size_t(hidden) * row_bytes;
    if (n_peers == 1) {
        const auto* x0 = x + size_t(peers[0]) * cols;
        float a[4]{}, c[4]{};
        #pragma unroll 2
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int col = qb * 32 + offset;
            const auto* gp = gate + size_t(qb) * 18;
            const auto* up_p = up + size_t(qb) * 18;
            const float dg = scale(gp); const uint32_t qg = packed4(gp + 2 + offset);
            const float du = scale(up_p); const uint32_t qu = packed4(up_p + 2 + offset);
            const float4 lo = input4(x0 + col), hi = input4(x0 + col + 16);
            float wg[8], wu[8];
            dequant8(dg, qg, wg); fma8(wg, lo, hi, a);
            dequant8(du, qu, wu); fma8(wu, lo, hi, c);
        }
        const float g = reduce(a), u = reduce(c);
        if (!lane) {
            const float value = gelu_mul(g, u);
            unsigned slots = (matches >> (peers[0] * 8)) & 255u;
            while (slots) {
                const int i = __ffs(slots) - 1; slots &= slots - 1;
                y[(size_t(peers[0]) * 8 + i) * hidden + row] = value;
            }
        }
        return;
    }
    auto run_plane = [&](const unsigned char* plane, float out_val[4]) {
        if (n_peers == 2) {
            const auto* x0 = x + size_t(peers[0]) * cols;
            const auto* x1 = x + size_t(peers[1]) * cols;
            float a0[4]{}, a1[4]{};
            for (int qb = lane >> 2; qb < blocks; qb += 8) {
                const auto* p = plane + size_t(qb) * 18;
                float wv[8]; dequant8(scale(p), packed4(p + 2 + offset), wv);
                const int col = qb * 32 + offset;
                fma8(wv, input4(x0 + col), input4(x0 + col + 16), a0);
                fma8(wv, input4(x1 + col), input4(x1 + col + 16), a1);
            }
            out_val[0] = reduce(a0); out_val[1] = reduce(a1);
        } else if (n_peers == 3) {
            const auto* x0 = x + size_t(peers[0]) * cols;
            const auto* x1 = x + size_t(peers[1]) * cols;
            const auto* x2 = x + size_t(peers[2]) * cols;
            float a0[4]{}, a1[4]{}, a2[4]{};
            for (int qb = lane >> 2; qb < blocks; qb += 8) {
                const auto* p = plane + size_t(qb) * 18;
                float wv[8]; dequant8(scale(p), packed4(p + 2 + offset), wv);
                const int col = qb * 32 + offset;
                fma8(wv, input4(x0 + col), input4(x0 + col + 16), a0);
                fma8(wv, input4(x1 + col), input4(x1 + col + 16), a1);
                fma8(wv, input4(x2 + col), input4(x2 + col + 16), a2);
            }
            out_val[0] = reduce(a0); out_val[1] = reduce(a1); out_val[2] = reduce(a2);
        } else {
            const auto* x0 = x + size_t(peers[0]) * cols;
            const auto* x1 = x + size_t(peers[1]) * cols;
            const auto* x2 = x + size_t(peers[2]) * cols;
            const auto* x3 = x + size_t(peers[3]) * cols;
            float a0[4]{}, a1[4]{}, a2[4]{}, a3[4]{};
            for (int qb = lane >> 2; qb < blocks; qb += 8) {
                const auto* p = plane + size_t(qb) * 18;
                float wv[8]; dequant8(scale(p), packed4(p + 2 + offset), wv);
                const int col = qb * 32 + offset;
                fma8(wv, input4(x0 + col), input4(x0 + col + 16), a0);
                fma8(wv, input4(x1 + col), input4(x1 + col + 16), a1);
                fma8(wv, input4(x2 + col), input4(x2 + col + 16), a2);
                fma8(wv, input4(x3 + col), input4(x3 + col + 16), a3);
            }
            out_val[0] = reduce(a0); out_val[1] = reduce(a1);
            out_val[2] = reduce(a2); out_val[3] = reduce(a3);
        }
    };
    float g[4]{}, u[4]{};
    run_plane(gate, g);
    run_plane(up, u);
    if (!lane) {
        for (int p = 0; p < n_peers; ++p) {
            const int t = peers[p];
            const float value = gelu_mul(g[p], u[p]);
            unsigned slots = (matches >> (t * 8)) & 255u;
            while (slots) {
                const int i = __ffs(slots) - 1; slots &= slots - 1;
                y[(size_t(t) * 8 + i) * hidden + row] = value;
            }
        }
    }
}

template<int Rows, bool Burst4=false>
__global__ __launch_bounds__(256)
void down_reduce_ptr(const void* const* __restrict__ dn_ptrs,
                     const float* __restrict__ x, const int32_t* __restrict__ ids,
                     const float* __restrict__ scales, const float* __restrict__ route,
                     const float* __restrict__ cold_out_slots,
                     float* y, int experts, int rows, int cols) {
    #pragma clang fp contract(off)
    __shared__ float results[8][Rows];
    const int tid = threadIdx.x, lane = tid & 31, selected = tid >> 5;
    const size_t token = blockIdx.x;
    const size_t first = size_t(blockIdx.y) * Rows;
    const auto* token_ids = ids + token * 8;
    const auto* token_route = route + token * 8;
    const int expert = token_ids[selected];
    const bool valid = expert >= 0 && expert < experts;
    const auto* exp_w = valid ? static_cast<const unsigned char*>(dn_ptrs[expert]) : nullptr;
    const int blocks = cols / 32, offset = (lane & 3) * 4;
    if (valid && exp_w != nullptr && blocks == 22 && first + Rows <= size_t(rows)) {
        const size_t row_bytes = 22 * 18;
        const auto* ww = exp_w + first * row_bytes;
        const auto* xx = x + (token * 8 + selected) * 704;
        const int qb0 = lane >> 2;
        const bool has2 = (qb0 + 16) < 22;
        const int col0 = qb0 * 32 + offset, col1 = (qb0 + 8) * 32 + offset, col2 = (qb0 + 16) * 32 + offset;
        const float4 lo0 = input4(xx + col0), hi0 = input4(xx + col0 + 16);
        const float4 lo1 = input4(xx + col1), hi1 = input4(xx + col1 + 16);
        float4 lo2{}, hi2{};
        if (has2) { lo2 = input4(xx + col2); hi2 = input4(xx + col2 + 16); }
        if constexpr (Burst4 && Rows <= 4) {
            Row22Raw rw[Rows];
            load_row22_burst<Rows>(ww, qb0, offset, has2, rw);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float v = eval_row22_raw(rw[r], lo0, hi0, lo1, hi1, lo2, hi2, has2);
                if (!lane) results[selected][r] = v;
            }
        } else {
            Row22Weights cur = load_row22(ww, qb0, offset, has2);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                Row22Weights nxt{};
                if (r + 1 < Rows) nxt = load_row22(ww + size_t(r + 1) * row_bytes, qb0, offset, has2);
                const float v = eval_row22(cur, lo0, hi0, lo1, hi1, lo2, hi2, has2);
                if (!lane) results[selected][r] = v;
                if (r + 1 < Rows) cur = nxt;
            }
        }
    } else if (valid && exp_w != nullptr) {
        const size_t row_bytes = size_t(blocks) * 18;
        const auto* ww = exp_w + first * row_bytes;
        const auto* xx = x + (token * 8 + selected) * cols;
        float acc[Rows][4]{};
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int col = qb * 32 + offset;
            const float4 lo = input4(xx + col), hi = input4(xx + col + 16);
            #pragma unroll
            for (int r = 0; r < Rows; ++r)
                if (first + r < size_t(rows))
                    accumulate(ww + size_t(r) * row_bytes + size_t(qb) * 18, offset, lo, hi, acc[r]);
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float v = reduce(acc[r]);
            if (!lane) results[selected][r] = v;
        }
    } else if (valid && exp_w == nullptr) {
        // Cold expert: read raw unscaled output directly from coherent CPU mailbox slot!
        if (!lane) {
            const volatile float* csrc = cold_out_slots
                ? (cold_out_slots + (token * 8 + size_t(selected)) * size_t(rows) + first)
                : nullptr;
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                results[selected][r] = (csrc && first + r < size_t(rows)) ? csrc[r] : NAN;
            }
        }
    } else {
        if (!lane) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) results[selected][r] = NAN;
        }
    }
    __syncthreads();
    if (tid < Rows && first + tid < size_t(rows)) {
        float sum = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int id = token_ids[e];
            const float scaled = (id >= 0 && id < experts) ? results[e][tid] * scales[id] : NAN;
            sum = __builtin_fmaf(token_route[e], scaled, sum);
        }
        y[token * rows + first + tid] = sum;
    }
}

} // namespace

void decode_offload_increment_step(uint32_t* d_step_seq, hipStream_t stream) {
    if (!d_step_seq) throw std::invalid_argument("decode_offload_increment_step: null d_step_seq");
    offload_increment_step_kernel<<<1, 1, 0, stream>>>(d_step_seq);
    checked();
}

void decode_offload_mailbox_dispatch(const int32_t* ids, const float* tmp_in,
                                     const void* const* d_gu_ptrs,
                                     uint32_t* d_expert_hits,
                                     uint32_t* d_has_cold,
                                     const uint32_t* d_step_seq,
                                     OffloadMailboxLayer* mailbox_dev,
                                     int batch, int hidden_dim,
                                     hipStream_t stream,
                                     const uint32_t* d_timeout_flag) {
    if (!ids || !tmp_in || !d_gu_ptrs || !d_has_cold || !d_step_seq || !mailbox_dev ||
        batch < 1 || batch > 4 || hidden_dim <= 0 || (hidden_dim % 4) != 0) {
        throw std::invalid_argument("decode_offload_mailbox_dispatch: invalid args");
    }
    offload_mailbox_dispatch_kernel<<<1, 256, 0, stream>>>(
        ids, tmp_in, d_gu_ptrs, d_expert_hits, d_has_cold, d_step_seq, mailbox_dev, batch, hidden_dim, d_timeout_flag);
    checked();
}

void decode_offload_mailbox_wait(const uint32_t* d_has_cold,
                                 const uint32_t* d_step_seq,
                                 const OffloadMailboxLayer* mailbox_dev,
                                 uint32_t* d_timeout_flag,
                                 hipStream_t stream) {
    if (!d_has_cold || !d_step_seq || !mailbox_dev) {
        throw std::invalid_argument("decode_offload_mailbox_wait: invalid args");
    }
    // ~500M spins with s_sleep(2) corresponds to several seconds timeout ceiling (never trips in normal runs).
    offload_mailbox_wait_kernel<<<1, 32, 0, stream>>>(
        d_has_cold, d_step_seq, mailbox_dev, d_timeout_flag, 500000000ull);
    checked();
}

void decode_q4_expert_gate_up_ptr_batch(const void* const* d_gu_ptrs,
                                         const float* x, const int32_t* ids,
                                         float* out, int experts, int selected,
                                         int hidden, int cols, int batch,
                                         hipStream_t stream) {
    if (!d_gu_ptrs || !x || !ids || !out || experts < 1 || selected < 1 || hidden < 1 ||
        cols < 1 || cols % 32 || batch < 1 || batch > 4) {
        throw std::invalid_argument("decode_q4_expert_gate_up_ptr_batch: invalid args");
    }
    const dim3 grid((uint64_t(hidden) + 3) / 4, selected, batch);
    if (batch == 2)
        gate_up_ptr<true><<<grid, Threads, 0, stream>>>(d_gu_ptrs, x, ids, out, experts, hidden, cols);
    else if (batch == 4 && selected == 8)
        gate_up_ptr_quad<<<grid, Threads, 0, stream>>>(d_gu_ptrs, x, ids, out, experts, hidden, cols);
    else
        gate_up_ptr<false><<<grid, Threads, 0, stream>>>(d_gu_ptrs, x, ids, out, experts, hidden, cols);
    checked();
}

void decode_q4_expert_down_reduce_ptr_batch(const void* const* d_dn_ptrs,
                                            const float* x, const int32_t* ids,
                                            const float* scales, const float* route,
                                            const float* cold_out_slots,
                                            float* out, int experts, int rows, int cols,
                                            int rows_per_cta, int batch,
                                            hipStream_t stream) {
    if (!d_dn_ptrs || !x || !ids || !scales || !route || !out ||
        experts < 1 || rows < 1 || cols < 1 || cols % 32 || batch < 1 || batch > 4 ||
        (rows_per_cta != 2 && rows_per_cta != 4 && rows_per_cta != 8)) {
        throw std::invalid_argument("decode_q4_expert_down_reduce_ptr_batch: invalid args");
    }
    auto launch = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        const uint32_t row_tiles = uint32_t((uint64_t(rows) + R - 1) / R);
        if (batch >= 2)
            down_reduce_ptr<R, true><<<dim3(uint32_t(batch), row_tiles), 256, 0, stream>>>(
                d_dn_ptrs, x, ids, scales, route, cold_out_slots, out, experts, rows, cols);
        else
            down_reduce_ptr<R, false><<<dim3(uint32_t(batch), row_tiles), 256, 0, stream>>>(
                d_dn_ptrs, x, ids, scales, route, cold_out_slots, out, experts, rows, cols);
    };
    if (rows_per_cta == 2) launch(std::integral_constant<int, 2>{});
    else if (rows_per_cta == 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
    checked();
}
} // namespace g4::gpu
