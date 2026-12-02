#include "g4/prefill_wmma.hpp"
#include "g4/gpu_arch.hpp"
#include "arch/gfx12/prefill_wmma_gfx12.hpp"
#include <hip/hip_fp16.h>
#include <limits>
#include <stdexcept>
#include <string>

// Original implementation, 2026-11-17. Instruction interface/lane mapping:
// AMD GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA",
// revision 2024-02-06, https://gpuopen.com/learn/wmma_on_rdna3/ ; FP32 layout:
// https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/
// compiler-builtins/rdna/rdna3-dense-wmma-builtins.html (accessed 2026-11-17).
// No external kernel source copied. Q4 layout matches tools/reference_check.py
// (GGML format provenance revision 9214bdb554544c35e4a9e2c2e8b75d8cfee330ab).
namespace g4::gpu {
namespace {
constexpr int tile = 32, threads = 128;
[[maybe_unused]] constexpr int lds_stride = 34;
using Routes = detail::Q4WmmaRoutes;
size_t mul(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max()/b)
        throw std::invalid_argument("Q4 WMMA extent overflow");
    return a*b;
}
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("Q4 WMMA: ")+hipGetErrorString(e));
}
void shape_check(Q4WmmaRouteShape s, int max_tokens=512) {
    if (s.tokens<1 || s.tokens>max_tokens || s.experts<1 || s.experts>256 || s.top_k<1 || s.top_k>8)
        throw std::invalid_argument("Q4 WMMA invalid route shape");
}
void matrix_check(int rows, int cols, Q4WmmaOptions o) {
    if (rows<1 || cols<1 || cols%32 || rows>0x7fffffe0 ||
        (o.precision!=Q4WmmaPrecision::fp16 && o.precision!=Q4WmmaPrecision::dual_half &&
         o.precision!=Q4WmmaPrecision::exact_weight_half))
        throw std::invalid_argument("Q4 WMMA invalid matrix shape/precision");
    if (o.tile!=Q4WmmaExpertTile::validated32 && o.tile!=Q4WmmaExpertTile::rows64_k128 &&
        o.tile!=Q4WmmaExpertTile::square64_k64 && o.tile!=Q4WmmaExpertTile::register64_k32)
        throw std::invalid_argument("Q4 WMMA invalid tile");
    if (o.tile!=Q4WmmaExpertTile::validated32 && o.precision!=Q4WmmaPrecision::exact_weight_half)
        throw std::invalid_argument("Q4 WMMA tuned tiles require exact_weight_half");
}
struct Region { const void* p; size_t bytes; size_t alignment; };
void buffers(const Region* r, int n) {
    for (int i=0;i<n;++i) {
        const uintptr_t a=reinterpret_cast<uintptr_t>(r[i].p);
        if (!a || a%r[i].alignment || r[i].bytes>UINTPTR_MAX-a)
            throw std::invalid_argument("Q4 WMMA null/misaligned/overflowing buffer");
        for (int j=0;j<i;++j) {
            const uintptr_t b=reinterpret_cast<uintptr_t>(r[j].p);
            if (a<b+r[j].bytes && b<a+r[i].bytes)
                throw std::invalid_argument("Q4 WMMA overlapping buffers");
        }
    }
}
size_t route_bytes(Q4WmmaRouteShape s) {
    return (size_t(4*s.experts+3+s.tokens*s.top_k)*4+255)&~size_t(255);
}
size_t fragment_offset(Q4WmmaRouteShape s) {
    return route_bytes(s)+((size_t(s.tokens*s.top_k)*sizeof(int32_t)+31)&~size_t(31));
}
Routes routes(void* workspace, Q4WmmaRouteShape s) {
    auto* p=static_cast<int*>(workspace);
    Routes r{}; r.status=reinterpret_cast<uint32_t*>(p++);
    r.counts=p; p+=s.experts;
    r.offsets=p; p+=s.experts+1;
    r.tiles=p; p+=s.experts+1;
    r.cursors=p; p+=s.experts;
    r.assignments=p; return r;
}
void workspace_check(void* w, size_t bytes, Q4WmmaRouteShape s) {
    if (!w || reinterpret_cast<uintptr_t>(w)%256 || bytes<q4_wmma_route_workspace_bytes(s))
        throw std::invalid_argument("Q4 WMMA insufficient/misaligned route workspace");
}
__global__ void histogram(const int32_t* ids, Routes r, int assignments, int experts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=assignments) return;
    const int expert=ids[i];
    if (expert<0 || expert>=experts) atomicOr(r.status,uint32_t(q4_wmma_invalid_id));
    else atomicAdd(r.counts+expert,1);
}
__global__ void fragment_histogram(const int32_t* ids, Routes r, int32_t* valid,
                                   int assignments, int experts, bool ignore_negative,
                                   const void* const* weight_ptrs = nullptr) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=assignments) return;
    const int32_t eid=ids[i];
    if (ignore_negative && eid<0) { valid[i]=0; return; }
    const unsigned expert=unsigned(eid);
    const bool in_range=expert<unsigned(experts);
    if (in_range && weight_ptrs && weight_ptrs[expert]==nullptr) {
        if (ignore_negative) { valid[i]=0; return; }
        valid[i]=0;
        atomicOr(r.status,uint32_t(q4_wmma_invalid_id));
        return;
    }
    valid[i]=in_range;
    if (in_range) atomicAdd(r.counts+expert,1);
    else atomicOr(r.status,uint32_t(q4_wmma_invalid_id));
}
__global__ void prefix(Routes r, int experts) {
    if (threadIdx.x) return;
    int n=0,t=0;
    for (int e=0;e<experts;++e) {
        r.offsets[e]=n; r.tiles[e]=t;
        n+=r.counts[e]; t+=(r.counts[e]+tile-1)/tile;
        r.cursors[e]=0;
    }
    r.offsets[experts]=n; r.tiles[experts]=t;
}
__global__ void scatter(const int32_t* ids, Routes r, int assignments, int experts,
                        const void* const* weight_ptrs = nullptr) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=assignments) return;
    const int e=ids[i];
    if (e>=0 && e<experts && (!weight_ptrs || weight_ptrs[e]!=nullptr))
        r.assignments[r.offsets[e]+atomicAdd(r.cursors+e,1)]=i;
}
#if G4_DEVICE_WMMA_ANY
__device__ void flag(uint32_t bits,uint32_t* a,uint32_t* b) {
    if (a) atomicOr(a,bits);
    if (b && b!=a) atomicOr(b,bits);
}
#endif
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
__device__ float dequant(const unsigned char* w, size_t row, int k, int cols) {
    const auto* b=w+(row*size_t(cols/32)+k/32)*18;
    const uint16_t bits=uint16_t(b[0])|(uint16_t(b[1])<<8);
    const float d=__half2float(__ushort_as_half(bits));
    const int q=b[2+(k&15)];
    return d*float(((k&16)?(q>>4):(q&15))-8);
}
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
template<bool Dual>
__device__ void split(float v, _Float16& hi, _Float16& lo, uint32_t* status, uint32_t* extra) {
    if (!__builtin_isfinite(v)) flag(q4_wmma_nonfinite,status,extra);
    else if (__builtin_fabsf(v)>65504.f) flag(q4_wmma_half_overflow,status,extra);
    hi=_Float16(v);
    if constexpr(Dual) lo=_Float16((v-float(hi))*256.f);
}
#endif
// One wave loads each packed weight fragment once and shares it across selected input rows.
template<bool Short>
__global__ __launch_bounds__(128) void subgroup_gemm(const unsigned char* w,const float* x,
    float* y,int rows,int cols,int experts,int top,Routes route,uint32_t* extra) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    constexpr int BK=32, Stride=BK+2;
    __shared__ _Float16 xh[32*Stride],xl[32*Stride];
    __shared__ int assignment[32];
    __shared__ const float* input[32];
    const int tid=threadIdx.x,lane=tid&31,wave=tid/32,task=blockIdx.y;
    auto* status=route.status;
    if (!tid && !blockIdx.x && !task && extra && extra!=status) {
        const uint32_t bits=atomicOr(status,0u);if(bits) atomicOr(extra,bits);
    }
    if (task>=route.tiles[experts]) return;
    int lo=0,hi=experts;
    while(lo+1<hi) {const int mid=(lo+hi)/2;if(route.tiles[mid]<=task)lo=mid;else hi=mid;}
    const int expert=lo,first=(task-route.tiles[lo])*32,count=route.counts[lo];
    // Avoid staging and multiplying the second 16-route panel for short tails.
    const int panels=Short && count-first<=16?1:2;
    if(tid<panels*16) {
        const int a=first+tid<count?route.assignments[route.offsets[expert]+first+tid]:-1;
        assignment[tid]=a;
        input[tid]=a>=0?x+size_t(a/top)*cols:nullptr;
    }
    __syncthreads();
    const int wr=int(blockIdx.x)*64+wave*16+lane%16;
    Float8 accum[2]{};
    for(int k0=0;k0<cols;k0+=BK) {
        for(int i=tid;i<panels*16*BK;i+=128) {
            const int n=i/BK,k=i%BK;
            const auto* p=input[n];
            const float v=p && k0+k<cols?p[k0+k]:0.f;
            _Float16 low=0;split<true>(v,xh[n*Stride+k],low,status,extra);
            xl[n*Stride+k]=low;
        }
        __syncthreads();
        #pragma unroll
        for(int block=0;block<BK;block+=32) {
            // Lanes r and r+16 each load eight unique payload bytes. Exchange
            // four dwords to supply the replicated RDNA3 operand fragments.
            uint32_t q0=0,q1=0;float scale=0;uint16_t sb=0;
            if(wr<rows && k0+block<cols) {
                const auto* p=w+((size_t(expert)*rows+wr)*(cols/32)+(k0+block)/32)*18;
                __builtin_memcpy(&sb,p,2);
                scale=__half2float(__ushort_as_half(sb));
                __builtin_memcpy(&q0,p+2+(lane/16)*8,4);
                __builtin_memcpy(&q1,p+6+(lane/16)*8,4);
            }
            const uint32_t qa=__shfl(q0,lane%16,32),qb=__shfl(q1,lane%16,32);
            const uint32_t qc=__shfl(q0,lane%16+16,32),qd=__shfl(q1,lane%16+16,32);
            Half16 a0{},a1{};bool mismatch=false;
            // For this subset of scales every signed nibble product is exactly
            // representable in half. Other scales retain the checked FP32 path.
            const unsigned exponent=(sb>>10)&31;
            if(exponent>0 && exponent<=27 && (sb&7)==0) {
                using Pair=_Float16 __attribute__((ext_vector_type(2)));
                using Words=uint32_t __attribute__((ext_vector_type(8)));
                const Pair d={_Float16(scale),_Float16(scale)};
                Words lo_words{},hi_words{};
                #pragma unroll
                for(int word=0;word<4;++word) {
                    const uint32_t q=word==0?qa:word==1?qb:word==2?qc:qd;
                    #pragma unroll
                    for(int pair=0;pair<2;++pair) {
                        const uint32_t q2=q>>(pair*16);
                        const uint32_t lb=0x64006400u|(q2&15u)|(((q2>>8)&15u)<<16);
                        const uint32_t hb=0x64006400u|((q2>>4)&15u)|(((q2>>12)&15u)<<16);
                        const Pair l=(__builtin_bit_cast(Pair,lb)-Pair{1032,1032})*d;
                        const Pair h=(__builtin_bit_cast(Pair,hb)-Pair{1032,1032})*d;
                        lo_words[word*2+pair]=__builtin_bit_cast(uint32_t,l);
                        hi_words[word*2+pair]=__builtin_bit_cast(uint32_t,h);
                    }
                }
                a0=__builtin_bit_cast(Half16,lo_words);a1=__builtin_bit_cast(Half16,hi_words);
            } else {
            #pragma unroll
            for(int j=0;j<16;++j) {
                const uint32_t q=j<4?qa:j<8?qb:j<12?qc:qd;
                const int packed=(q>>((j%4)*8))&255;
                const float v0=scale*float((packed&15)-8),v1=scale*float((packed>>4)-8);
                a0[j]=_Float16(v0);a1[j]=_Float16(v1);
                mismatch|=float(a0[j])!=v0 || float(a1[j])!=v1;
            }
            }
            if(!__builtin_isfinite(scale)) flag(q4_wmma_nonfinite,status,extra);
            if(mismatch) flag(q4_wmma_weight_reconstruction,status,extra);
            #pragma unroll
            for(int n=0;n<2;++n) {
                if(n>=panels) break;
                Half16 b0,b1,l0,l1;
                #pragma unroll
                for(int k=0;k<16;++k) {
                    const int i=(n*16+lane%16)*Stride+block+k;
                    b0[k]=xh[i];b1[k]=xh[i+16];l0[k]=xl[i];l1[k]=xl[i+16];
                }
                Float8 partial{},correction{};
                partial=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b0,partial);
                partial=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b1,partial);
                correction=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,l0,correction);
                correction=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,l1,correction);
                // Preserve the retained 32-K partial and ordinary FP32 sum.
                accum[n]+=partial+correction*(1.f/256.f);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int n=0;n<2;++n) {
        if(n>=panels) break;
        const int index=assignment[n*16+lane%16];
        #pragma unroll
        for(int g=0;g<8;++g) {
            const int row=int(blockIdx.x)*64+wave*16+2*g+lane/16;
            if(index>=0 && row<rows) {
                const float v=accum[n][g];
                if(!__builtin_isfinite(v)) flag(q4_wmma_nonfinite,status,extra);
                y[size_t(index)*rows+row]=v;
            }
        }
    }
#else
    (void)w;(void)x;(void)y;(void)rows;(void)cols;(void)experts;(void)top;(void)route;(void)extra;
#endif
}
template<bool Grouped, bool RoutedInput, bool Dual, bool ExactWeight=false, bool CachedRoutes=false>
__global__ __launch_bounds__(threads) void gemm(const unsigned char* w,const float* x,float* y,
                 int tokens,int rows,int cols,int experts,int top_k,Routes route,uint32_t* extra) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    // Four waves compute one 32x32 tile. Weights and activations are decoded
    // once into LDS and reused by two waves. No full weight expansion exists.
    // An odd dword row stride avoids bank aliasing when lanes load different rows.
    __shared__ _Float16 wh[tile*lds_stride], xh[tile*lds_stride];
    __shared__ _Float16 wl[ExactWeight?1:tile*lds_stride], xl[Dual?tile*lds_stride:1];
    __shared__ int assignment[tile];
    __shared__ const float* input_row[CachedRoutes?tile:1];
    const int tid=threadIdx.x, lane=tid&31, wave=tid/32;
    const int row0=int(blockIdx.x)*tile;
    int expert=0, first=int(blockIdx.y)*tile, count=tokens;
    uint32_t* status=nullptr;
    if constexpr(Grouped) {
        status=route.status;
        // Route status is rebuilt for every layer. Preserve validation errors
        // in the caller's sticky status even if every route is invalid and all
        // GEMM blocks return without producing an output tile.
        if (tid==0 && blockIdx.x==0 && blockIdx.y==0 && extra && extra!=status) {
            const uint32_t bits=atomicOr(status,0u);
            if (bits) atomicOr(extra,bits);
        }
        const int task=blockIdx.y;
        if (task>=route.tiles[experts]) return;
        int lo=0,hi=experts;
        while (lo+1<hi) {const int mid=(lo+hi)/2;if (route.tiles[mid]<=task)lo=mid;else hi=mid;}
        expert=lo; first=(task-route.tiles[expert])*tile; count=route.counts[expert];
    }
    if (tid<tile) {
        int a=-1;
        if (first+tid<count) {
            if constexpr(Grouped) a=route.assignments[route.offsets[expert]+first+tid];
            else a=first+tid;
        }
        assignment[tid]=a;
        if constexpr(CachedRoutes) {
            // Resolve activation addresses once per tile, outside the K loop.
            // In particular, avoid repeated dynamic top_k division for gate/up.
            const int source=a/top_k;
            input_row[tid]=a>=0?x+size_t(source)*cols:nullptr;
        }
    }
    __syncthreads();
    static_assert(!CachedRoutes || (Grouped && !RoutedInput && ExactWeight && Dual));
    Float8 acc{};
    for (int k0=0;k0<cols;k0+=tile) {
        for (int i=tid;i<tile*tile;i+=threads) {
            const int r=i/tile, k=i%tile;
            float exact_weight=0.f,b=0.f;
            if (row0+r<rows) exact_weight=dequant(w,size_t(expert)*rows+row0+r,k0+k,cols);
            const float a=ExactWeight?exact_weight:exact_weight*.125f;
            if constexpr(CachedRoutes) {
                const float* input=input_row[r];
                if (input) b=input[k0+k];
            } else {
                const int index=assignment[r];
                if (index>=0) {
                    const int input=Grouped&&!RoutedInput?index/top_k:index;
                    b=x[size_t(input)*cols+k0+k];
                }
            }
            _Float16 al=0,bl=0;
            const int lds=r*lds_stride+k;
            // Q4 values have at most 14 significant bits. Scaling the residual
            // up by 256 preserves every finite half-scale*nibble product,
            // including subnormal scales, while the leading half stays bounded.
            split<false>(a,wh[lds],al,status,extra);
            if constexpr(!ExactWeight) al=_Float16((a-float(wh[lds]))*256.f);
            split<Dual>(b,xh[lds],bl,status,extra);
            if constexpr(!ExactWeight) wl[lds]=al;
            const float reconstructed=ExactWeight?float(wh[lds]):
                (float(wh[lds])+float(al)*(1.f/256.f))*8.f;
            if (reconstructed!=exact_weight)
                flag(q4_wmma_weight_reconstruction,status,extra);
            if constexpr(Dual) xl[lds]=bl;
        }
        __syncthreads();
        // Bound chained WMMA accumulation. Accumulate each Q4 block's partial
        // with ordinary FP32 additions rather than chaining across all K.
        Float8 partial{}, partial_weight{}, partial_input{}, partial_low{};
        #pragma unroll
        for (int kk=0;kk<tile;kk+=16) {
            Half16 a,b,al,bl;
            #pragma unroll
            for (int k=0;k<16;++k) {
                const int ai=((wave/2)*16+(lane%16))*lds_stride+kk+k;
                const int bi=((wave%2)*16+(lane%16))*lds_stride+kk+k;
                a[k]=wh[ai]; b[k]=xh[bi];
                if constexpr(!ExactWeight) al[k]=wl[ai];
                if constexpr(Dual) bl[k]=xl[bi];
            }
            partial=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,b,partial);
            if constexpr(!ExactWeight)
                partial_weight=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al,b,partial_weight);
            if constexpr(Dual) {
                partial_input=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,bl,partial_input);
                if constexpr(!ExactWeight)
                    partial_low=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al,bl,partial_low);
            }
        }
        if constexpr(ExactWeight) acc+=partial+partial_input*(1.f/256.f);
        else if constexpr(Dual)
            acc+=partial+(partial_weight+partial_input+partial_low*(1.f/256.f))*(1.f/256.f);
        else acc+=partial+partial_weight*(1.f/256.f);
        __syncthreads();
    }
    // FP32 WMMA: accumulator g is row 2*g+lane/16, column lane%16.
    const int index=assignment[(wave%2)*16+lane%16];
    #pragma unroll
    for (int g=0;g<8;++g) {
        const int row=row0+(wave/2)*16+2*g+lane/16;
        if (index>=0 && row<rows) {
            const float result=ExactWeight?acc[g]:acc[g]*8.f;
            if (!__builtin_isfinite(result)) flag(q4_wmma_nonfinite,status,extra);
            y[size_t(index)*rows+row]=result;
        }
    }
#else
    // Host validation below rejects unsupported devices before this is launched.
    (void)w;(void)x;(void)y;(void)tokens;(void)rows;(void)cols;
    (void)experts;(void)top_k;(void)route;(void)extra;
#endif
}
// No cached global device/stream state. Attribute lookup does not launch work.
template<bool HalfWeights>
__global__ void unpack_half(const unsigned char* w,_Float16* out,size_t pairs,uint32_t* status) {
#if G4_DEVICE_WMMA_ANY
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=pairs) return;
    const size_t block=i/16;const int k=i%16;
    const auto* p=w+block*18;
    const float d=__half2float(__ushort_as_half(uint16_t(p[0])|(uint16_t(p[1])<<8)));
    const int packed=p[2+k];
    const float a=d*float((packed&15)-8),b=d*float((packed>>4)-8);
    const _Float16 ah=_Float16(a),bh=_Float16(b);
    if (!__builtin_isfinite(a) || !__builtin_isfinite(b)) flag(q4_wmma_nonfinite,status,nullptr);
    if (float(ah)!=a || float(bh)!=b) flag(q4_wmma_weight_reconstruction,status,nullptr);
    out[block*32+k]=ah;out[block*32+k+16]=bh;
#else
    (void)w;(void)out;(void)pairs;(void)status;
#endif
}
template<bool Routed,bool HalfWeights,int BN,int BK,int Threads,bool Grouped=true>
__global__ __launch_bounds__(Threads) void gemm_exact_tiled(const unsigned char* w,const float* x,
            float* y,int tokens,int rows,int cols,int experts,int top,Routes route,uint32_t* extra) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    constexpr int BM=64,Stride=BK+2, NFrags=BN/16;
    constexpr int MStep=(Threads/32/NFrags)*16, Reps=BM/MStep;
    __shared__ _Float16 wh[BM*Stride],xh[BN*Stride],xl[BN*Stride];
    __shared__ int assignment[BN];
    const int tid=threadIdx.x,lane=tid&31,wave=tid/32,task=blockIdx.y;
    uint32_t* status=Grouped?route.status:nullptr;
    int expert=0,first=task*BN,count=tokens;
    if constexpr(Grouped) {
        if (tid==0 && blockIdx.x==0 && task==0 && extra && extra!=status) {
            const uint32_t bits=atomicOr(status,0u);if (bits) atomicOr(extra,bits);
        }
        if (task>=route.tiles[experts]) return;
        int lo=0,hi=experts;
        while (lo+1<hi) {const int mid=(lo+hi)/2;if (route.tiles[mid]<=task)lo=mid;else hi=mid;}
        expert=lo;const int local=task-route.tiles[expert];
        // Plans use 32-column units. A 64-column block consumes two such units.
        if constexpr(BN==64) {if (local&1) return;}
        first=local*32;count=route.counts[expert];
    }
    const int row0=int(blockIdx.x)*BM;
    if (tid<BN) {
        int a=-1;
        if (first+tid<count) {
            if constexpr(Grouped) a=route.assignments[route.offsets[expert]+first+tid];
            else a=first+tid;
        }
        assignment[tid]=a;
    }
    __syncthreads();
    Float8 accum[Reps]{};
    for (int k0=0;k0<cols;k0+=BK) {
        for (int i=tid;i<BM*BK;i+=Threads) {
            const int r=i/BK,k=i%BK;float value=0;
            if (row0+r<rows && k0+k<cols) {
                const size_t wr=size_t(expert)*rows+row0+r;
                if constexpr(HalfWeights) value=float(reinterpret_cast<const _Float16*>(w)[wr*cols+k0+k]);
                else value=dequant(w,wr,k0+k,cols);
            }
            const _Float16 h=_Float16(value);
            if (!__builtin_isfinite(value)) flag(q4_wmma_nonfinite,status,extra);
            if constexpr(!HalfWeights) {
                if (float(h)!=value) flag(q4_wmma_weight_reconstruction,status,extra);
            }
            wh[r*Stride+k]=h;
        }
        for (int i=tid;i<BN*BK;i+=Threads) {
            const int n=i/BK,k=i%BK,index=assignment[n];float value=0;
            if (index>=0 && k0+k<cols) value=x[size_t(Routed?index:index/top)*cols+k0+k];
            _Float16 low=0;
            split<true>(value,xh[n*Stride+k],low,status,extra);
            xl[n*Stride+k]=low;
        }
        __syncthreads();
        #pragma unroll
        for (int block=0;block<BK;block+=32) {
            Float8 partial[Reps]{},correction[Reps]{};
            #pragma unroll
            for (int kk=0;kk<32;kk+=16) {
                Half16 b,bl;
                #pragma unroll
                for (int k=0;k<16;++k) {
                    const int at=((wave%NFrags)*16+lane%16)*Stride+block+kk+k;
                    b[k]=xh[at];bl[k]=xl[at];
                }
                #pragma unroll
                for (int rep=0;rep<Reps;++rep) {
                    Half16 a;
                    #pragma unroll
                    for (int k=0;k<16;++k) {
                        const int r=(wave/NFrags)*16+rep*MStep+lane%16;
                        a[k]=wh[r*Stride+block+kk+k];
                    }
                    partial[rep]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,b,partial[rep]);
                    correction[rep]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,bl,correction[rep]);
                }
            }
            #pragma unroll
            for (int rep=0;rep<Reps;++rep) accum[rep]+=partial[rep]+correction[rep]*(1.f/256.f);
        }
        __syncthreads();
    }
    const int index=assignment[(wave%NFrags)*16+lane%16];
    #pragma unroll
    for (int rep=0;rep<Reps;++rep) {
        #pragma unroll
        for (int g=0;g<8;++g) {
            const int row=row0+(wave/NFrags)*16+rep*MStep+2*g+lane/16;
            if (index>=0 && row<rows) {
                const float value=accum[rep][g];
                if (!__builtin_isfinite(value)) flag(q4_wmma_nonfinite,status,extra);
                y[size_t(index)*rows+row]=value;
            }
        }
    }
#else
    (void)w;(void)x;(void)y;(void)tokens;(void)rows;(void)cols;(void)experts;(void)top;(void)route;(void)extra;
#endif
}

template<bool Routed,bool HalfWeights,bool Grouped=true>
__global__ __launch_bounds__(128) void gemm_exact_register(const unsigned char* w,const float* x,
            float* y,int tokens,int rows,int cols,int experts,int top,Routes route,uint32_t* extra) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    // Four waves cover 64 output rows x 32 assignments. Keep weight operands
    // in registers and share only activation halves through LDS. Each packed
    // Q4 byte and scale is loaded once for its low/high nibble pair.
    constexpr int Stride=34;
    __shared__ _Float16 xh[32*Stride],xl[32*Stride];
    __shared__ int assignment[32];
    const int tid=threadIdx.x,lane=tid&31,wave=tid/32,task=blockIdx.y;
    uint32_t* status=Grouped?route.status:nullptr;
    int expert=0,first=task*32,count=tokens;
    if constexpr(Grouped) {
        if (!tid && !blockIdx.x && !task && extra && extra!=status) {
            const uint32_t bits=atomicOr(status,0u);if (bits) atomicOr(extra,bits);
        }
        if (task>=route.tiles[experts]) return;
        int lo=0,hi=experts;
        while (lo+1<hi) {const int mid=(lo+hi)/2;if (route.tiles[mid]<=task)lo=mid;else hi=mid;}
        expert=lo;first=(task-route.tiles[expert])*32;count=route.counts[expert];
    }
    if (tid<32) {
        int a=-1;
        if (first+tid<count) {
            if constexpr(Grouped) a=route.assignments[route.offsets[expert]+first+tid];
            else a=first+tid;
        }
        assignment[tid]=a;
    }
    __syncthreads();
    const int wr=int(blockIdx.x)*64+wave*16+lane%16;
    Float8 accum[2]{};
    for (int k0=0;k0<cols;k0+=32) {
        for (int i=tid;i<32*32;i+=128) {
            const int n=i/32,k=i%32,index=assignment[n];
            const float value=index>=0?x[size_t(Routed?index:index/top)*cols+k0+k]:0.f;
            _Float16 low=0;split<true>(value,xh[n*Stride+k],low,status,extra);xl[n*Stride+k]=low;
        }
        Half16 a0{},a1{};
        if (wr<rows) {
            const size_t row=size_t(expert)*rows+wr;
            if constexpr(HalfWeights) {
                #pragma unroll
                for (int k=0;k<16;++k) {
                    a0[k]=reinterpret_cast<const _Float16*>(w)[row*cols+k0+k];
                    a1[k]=reinterpret_cast<const _Float16*>(w)[row*cols+k0+k+16];
                }
            } else {
                const auto* p=w+(row*(cols/32)+k0/32)*18;
                const float d=__half2float(__ushort_as_half(uint16_t(p[0])|(uint16_t(p[1])<<8)));
                bool mismatch=false;
                #pragma unroll
                for (int k=0;k<16;++k) {
                    const int packed=p[2+k];
                    const float v0=d*float((packed&15)-8),v1=d*float((packed>>4)-8);
                    a0[k]=_Float16(v0);a1[k]=_Float16(v1);
                    mismatch|=float(a0[k])!=v0 || float(a1[k])!=v1;
                }
                if (!__builtin_isfinite(d)) flag(q4_wmma_nonfinite,status,extra);
                if (mismatch) flag(q4_wmma_weight_reconstruction,status,extra);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int n=0;n<2;++n) {
            Half16 b0,b1,l0,l1;
            #pragma unroll
            for (int k=0;k<16;++k) {
                const int i=(n*16+lane%16)*Stride+k;
                b0[k]=xh[i];b1[k]=xh[i+16];l0[k]=xl[i];l1[k]=xl[i+16];
            }
            Float8 partial{},correction{};
            partial=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b0,partial);
            partial=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b1,partial);
            correction=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,l0,correction);
            correction=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,l1,correction);
            accum[n]+=partial+correction*(1.f/256.f);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n=0;n<2;++n) {
        const int index=assignment[n*16+lane%16];
        #pragma unroll
        for (int g=0;g<8;++g) {
            const int row=int(blockIdx.x)*64+wave*16+2*g+lane/16;
            if (index>=0 && row<rows) {
                const float value=accum[n][g];
                if (!__builtin_isfinite(value)) flag(q4_wmma_nonfinite,status,extra);
                y[size_t(index)*rows+row]=value;
            }
        }
    }
#else
    (void)w;(void)x;(void)y;(void)tokens;(void)rows;(void)cols;(void)experts;(void)top;(void)route;(void)extra;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
using FragmentWords = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ HalfPair q4_pair(uint32_t bytes, unsigned shift) {
    // At 1024, one half ULP is 1. Insert two unsigned nibbles and subtract 1032.
    const uint32_t nibbles = ((bytes >> shift) & 15u) | (((bytes >> (shift+8)) & 15u) << 16);
    return __builtin_bit_cast(HalfPair, 0x64006400u | nibbles) - HalfPair{1032, 1032};
}

__device__ __forceinline__ void routed_weight_from_words(uint16_t scale, const uint32_t words[4],
        Half16& low, Half16& high, uint32_t& err_bits, bool allow_fp16_round) {
    const unsigned exponent=(scale>>10)&31u;
    // For exponent in [1,27], HalfPair(q)*HalfPair(scale) equals RN_fp16(scale*q)
    // with no overflow/subnormal rounding; exact without rounding when (scale&7)==0.
    if (__builtin_expect((exponent>0 && exponent<=27 && (allow_fp16_round || (scale&7u)==0)) || (scale&0x7fffu)==0, 1)) {
        const auto factors=__builtin_bit_cast(HalfPair,uint32_t(scale)*0x10001u);
        FragmentWords lo,hi;
        #pragma unroll
        for (int j=0;j<4;++j) {
            lo[j*2]=__builtin_bit_cast(uint32_t,q4_pair(words[j],0)*factors);
            lo[j*2+1]=__builtin_bit_cast(uint32_t,q4_pair(words[j],16)*factors);
            hi[j*2]=__builtin_bit_cast(uint32_t,q4_pair(words[j],4)*factors);
            hi[j*2+1]=__builtin_bit_cast(uint32_t,q4_pair(words[j],20)*factors);
        }
        low=__builtin_bit_cast(Half16,lo);
        high=__builtin_bit_cast(Half16,hi);
        return;
    }
    const float d=__half2float(__ushort_as_half(scale));
    bool mismatch=false;
    bool overflow=false;
    #pragma unroll
    for (int j=0;j<16;++j) {
        const unsigned q=(words[j/4]>>(j%4*8))&255u;
        const float a=d*float(int(q&15u)-8),b=d*float(int(q>>4)-8);
        low[j]=_Float16(a);
        high[j]=_Float16(b);
        overflow|=__builtin_fabsf(a)>65504.f || __builtin_fabsf(b)>65504.f;
        mismatch|=float(low[j])!=a || float(high[j])!=b;
    }
    if (!__builtin_isfinite(d)) err_bits|=q4_wmma_nonfinite;
    else if (overflow) err_bits|=q4_wmma_half_overflow;
    if (!allow_fp16_round && mismatch) err_bits|=q4_wmma_weight_reconstruction;
}

template<bool Aligned>
__device__ __forceinline__ void routed_weight(const unsigned char* p, int lane, Half16& low,
                                               Half16& high, uint32_t& err_bits, bool allow_fp16_round) {
    uint32_t q0=0, q1=0;
    uint16_t scale=0;
    if (p) {
        if constexpr(Aligned) p=static_cast<const unsigned char*>(__builtin_assume_aligned(p,2));
        __builtin_memcpy(&scale,p,2);
        __builtin_memcpy(&q0,p+2+(lane/16)*8,4);
        __builtin_memcpy(&q1,p+6+(lane/16)*8,4);
    }
    const int row=lane%16;
    const uint32_t words[4]={__shfl(q0,row,32),__shfl(q1,row,32),
                             __shfl(q0,row+16,32),__shfl(q1,row+16,32)};
    routed_weight_from_words(scale,words,low,high,err_bits,allow_fp16_round);
}

// 4-byte-aligned 36-byte (2 Q4_0 blocks) vector loader: lane r loads bytes 0..19
// and lane r+16 loads bytes 20..35. Splits unpack of block 0 and block 1 so
// only one Half16 pair (16 VGPRs) is live at a time during WMMA execution.
__device__ __forceinline__ void routed_weight_load_pair_aligned4(const unsigned char* p, int lane,
        uint4& v0, uint32_t& v4, uint4& v1) {
    v0={0,0,0,0}; v4=0; v1={0,0,0,0};
    if (p) {
        const auto* dw=reinterpret_cast<const uint32_t*>(__builtin_assume_aligned(p,4));
        if (lane<16) {
            __builtin_memcpy(&v0,dw,16);
            v4=dw[4];
        } else {
            __builtin_memcpy(&v1,dw+5,16);
        }
    }
}
__device__ __forceinline__ uint16_t routed_weight_unpack_even(uint4 v0, uint32_t v4, int lane,
        Half16& low0, Half16& high0, uint32_t& err_bits, bool allow_fp16_round) {
    const int row=lane&15;
    const uint32_t d0=__shfl(v0.x,row,32);
    const uint32_t d1=__shfl(v0.y,row,32);
    const uint32_t d2=__shfl(v0.z,row,32);
    const uint32_t d3=__shfl(v0.w,row,32);
    const uint32_t d4=__shfl(v4,row,32);
    const uint32_t words0[4]={(d0>>16)|(d1<<16),(d1>>16)|(d2<<16),
                              (d2>>16)|(d3<<16),(d3>>16)|(d4<<16)};
    routed_weight_from_words(uint16_t(d0),words0,low0,high0,err_bits,allow_fp16_round);
    return uint16_t(d4>>16);
}
__device__ __forceinline__ void routed_weight_unpack_odd(uint16_t scale1, uint4 v1, int lane,
        Half16& low1, Half16& high1, uint32_t& err_bits, bool allow_fp16_round) {
    const int row=lane&15;
    const uint32_t words1[4]={__shfl(v1.x,row+16,32),__shfl(v1.y,row+16,32),
                              __shfl(v1.z,row+16,32),__shfl(v1.w,row+16,32)};
    routed_weight_from_words(scale1,words1,low1,high1,err_bits,allow_fp16_round);
}

__device__ __forceinline__ Half16 load_lds_half16_swz(const uint4* row_base, int tok_mod8, int u4_base) {
    struct alignas(16) PairU4 { uint4 a, b; };
    PairU4 v{row_base[(u4_base+tok_mod8)&7], row_base[(u4_base+1+tok_mod8)&7]};
    return __builtin_bit_cast(Half16, v);
}

__device__ __forceinline__ void routed_partial_lds_swz(Float8& acc, const uint4* row_base,
        int tok_mod8, Half16 w0, Half16 w1) {
    Float8 lo{};
    Half16 x0=load_lds_half16_swz(row_base,tok_mod8,0);
    Half16 x1=load_lds_half16_swz(row_base,tok_mod8,2);
    acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0,w0,acc);
    acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1,w1,acc);
    x0=load_lds_half16_swz(row_base,tok_mod8,4);
    x1=load_lds_half16_swz(row_base,tok_mod8,6);
    lo=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0,w0,lo);
    lo=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1,w1,lo);
    acc+=lo*(1.f/256.f);
}

__device__ __forceinline__ Half16 load_lds_half16_hi(const uint4* row_base, int swz_shift, int u4_base) {
    struct alignas(16) PairU4 { uint4 a, b; };
    PairU4 v{row_base[(u4_base+swz_shift)&3], row_base[(u4_base+1+swz_shift)&3]};
    return __builtin_bit_cast(Half16, v);
}

__device__ __forceinline__ void routed_partial_lds_hi(Float8& acc, const uint4* row_base,
        int swz_shift, Half16 w0, Half16 w1) {
    Half16 x0=load_lds_half16_hi(row_base,swz_shift,0);
    Half16 x1=load_lds_half16_hi(row_base,swz_shift,2);
    acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0,w0,acc);
    acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1,w1,acc);
}
#endif

__global__ void split_routed_fragments_hi(const float* x, _Float16* split_x, const int32_t* valid,
        int cols, int input_rows, int top, bool routed, Routes route, uint32_t* extra) {
#if G4_DEVICE_WMMA_ANY
    const int row=blockIdx.x;
    if (row==input_rows) {
        if (threadIdx.x==0 && extra && extra!=route.status) {
            const uint32_t bits=atomicOr(route.status,0u);
            if (bits) atomicOr(extra,bits);
        }
        return;
    }
    bool active=false;
    for (int j=0;j<(routed?1:top);++j)
        active|=valid[(routed?row:row*top)+j]!=0;
    if (!active) return;
    uint32_t bits=0;
    const float* row_x=x+size_t(row)*cols;
    _Float16* row_out=split_x+size_t(row)*cols;
    for (int k=threadIdx.x*4;k<cols;k+=blockDim.x*4) {
        float4 vf;
        __builtin_memcpy(&vf,row_x+k,sizeof(vf));
        const float vals[4]={vf.x,vf.y,vf.z,vf.w};
        _Float16 hi4[4];
        #pragma unroll
        for (int j=0;j<4;++j) {
            const float v=vals[j];
            if (!__builtin_isfinite(v)) bits|=q4_wmma_nonfinite;
            else if (__builtin_fabsf(v)>65504.f) bits|=q4_wmma_half_overflow;
            hi4[j]=_Float16(v);
        }
        uint2 hi_bits;
        __builtin_memcpy(&hi_bits,hi4,sizeof(hi_bits));
        __builtin_memcpy(row_out+k,&hi_bits,sizeof(hi_bits));
    }
    for (int d=16;d;d>>=1) bits|=__shfl_down(bits,d,32);
    if ((threadIdx.x&31)==0 && bits) flag(bits,route.status,extra);
#else
    (void)x;(void)split_x;(void)valid;(void)cols;(void)input_rows;
    (void)top;(void)routed;(void)route;(void)extra;
#endif
}

template<bool SkipLo>
__global__ void split_routed_fragments_gelu(const float* __restrict__ exgu, _Float16* __restrict__ split_x,
        const int32_t* __restrict__ valid, int cols, int input_rows, Routes route, uint32_t* extra) {
#if G4_DEVICE_WMMA_ANY
    const int row=blockIdx.x;
    if (row==input_rows) {
        if (threadIdx.x==0 && extra && extra!=route.status) {
            const uint32_t bits=atomicOr(route.status,0u);
            if (bits) atomicOr(extra,bits);
        }
        return;
    }
    if (valid[row]==0) return;
    uint32_t bits=0;
    const float* gate_p=exgu+size_t(row)*2*cols;
    const float* up_p=gate_p+cols;
    _Float16* row_out=split_x+size_t(row)*cols*(SkipLo?1:2);
    for (int k=threadIdx.x*4;k<cols;k+=blockDim.x*4) {
        float4 vg, vu;
        __builtin_memcpy(&vg,gate_p+k,sizeof(vg));
        __builtin_memcpy(&vu,up_p+k,sizeof(vu));
        const float gs[4]={vg.x,vg.y,vg.z,vg.w};
        const float us[4]={vu.x,vu.y,vu.z,vu.w};
        _Float16 hi4[4], lo4[4];
        #pragma unroll
        for (int j=0;j<4;++j) {
            const float a=gs[j];
            const float v=0.5f*a*(1.f+tanhf(0.7978845608028654f*(a+0.044715f*a*a*a)))*us[j];
            if (!__builtin_isfinite(v)) bits|=q4_wmma_nonfinite;
            else if (__builtin_fabsf(v)>65504.f) bits|=q4_wmma_half_overflow;
            const _Float16 hi=_Float16(v);
            hi4[j]=hi;
            if constexpr (!SkipLo) lo4[j]=_Float16((v-float(hi))*256.f);
        }
        uint2 hi_bits;
        __builtin_memcpy(&hi_bits,hi4,sizeof(hi_bits));
        if constexpr (SkipLo) {
            __builtin_memcpy(row_out+k,&hi_bits,sizeof(hi_bits));
        } else {
            const size_t i=size_t(k/32)*64+(k&31);
            uint2 lo_bits;
            __builtin_memcpy(&lo_bits,lo4,sizeof(lo_bits));
            __builtin_memcpy(row_out+i,&hi_bits,sizeof(hi_bits));
            __builtin_memcpy(row_out+i+32,&lo_bits,sizeof(lo_bits));
        }
    }
    for (int d=16;d;d>>=1) bits|=__shfl_down(bits,d,32);
    if ((threadIdx.x&31)==0 && bits) flag(bits,route.status,extra);
#else
    (void)exgu;(void)split_x;(void)valid;(void)cols;(void)input_rows;(void)route;(void)extra;
#endif
}

template<bool Routed, bool Aligned, bool Aligned4>
__global__ __launch_bounds__(128) void routed_fragments_gemm_hi(const unsigned char* __restrict__ w,
        const void* __restrict__ split_x, float* __restrict__ y, int rows, int cols, int experts,
        int top, Routes route, uint32_t* extra, bool allow_fp16_round,
        const void* const* __restrict__ weight_ptrs = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    // BN=64 (4 panels x 16 tokens) doubles Q4_0 weight reuse in 8 KB LDS (8 CTAs/CU).
    constexpr int KBlocks=Aligned4?2:1;
    __shared__ uint4 s_x[KBlocks][64*4];
    const int task=blockIdx.y;
    if (task>=route.tiles[experts]) return;
    int expert=0,limit=experts;
    while (expert+1<limit) {
        const int mid=(expert+limit)/2;
        if (route.tiles[mid]<=task) expert=mid;
        else limit=mid;
    }
    const int local=task-route.tiles[expert];
    if (local&1) return;
    const int first=local*32;
    const int count=route.counts[expert]-first;
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const int blocks=cols/32;
    const auto* __restrict__ ids=route.assignments+route.offsets[expert]+first;
    const auto* __restrict__ frag_u4=static_cast<const uint4*>(split_x);
    const int tok0=tid>>2, u4=tid&3;
    const int swz0=tok0*4+((u4+(tok0>>1))&3);
    const size_t row_u4_stride=size_t(blocks)*4;
    const int a0=tok0<count?ids[tok0]:-1;
    const int a1=(tok0+32)<count?ids[tok0+32]:-1;
    const uint4* __restrict__ src0=a0<0?nullptr:frag_u4+size_t(Routed?a0:a0/top)*row_u4_stride+u4;
    const uint4* __restrict__ src1=a1<0?nullptr:frag_u4+size_t(Routed?a1:a1/top)*row_u4_stride+u4;
    const int wr=int(blockIdx.x)*64+wave*16+(lane&15);
    const unsigned char* exp_base=weight_ptrs
        ? static_cast<const unsigned char*>(weight_ptrs[expert])
        : (w+size_t(expert)*size_t(rows)*size_t(blocks)*18);
    const unsigned char* __restrict__ wr_p=(wr>=rows || !exp_base)?nullptr:exp_base+size_t(wr)*size_t(blocks)*18;
    const int lds_row0=(lane&15)*4;
    const int swz_shift=((lane&15)>>1)&3;
    Float8 acc0{},acc1{},acc2{},acc3{};
    uint32_t err_bits=0;
    for (int block=0;block<blocks;block+=KBlocks) {
        if constexpr (Aligned4) {
            uint4 x0_0{0,0,0,0},x0_1{0,0,0,0};
            if (src0) { x0_0=src0[0]; x0_1=src0[4]; src0+=8; }
            s_x[0][swz0]=x0_0;
            s_x[1][swz0]=x0_1;
            if (count>32) {
                uint4 x1_0{0,0,0,0},x1_1{0,0,0,0};
                if (src1) { x1_0=src1[0]; x1_1=src1[4]; src1+=8; }
                s_x[0][swz0+128]=x1_0;
                s_x[1][swz0+128]=x1_1;
            }
        } else {
            uint4 x0_0{0,0,0,0};
            if (src0) { x0_0=src0[0]; src0+=4; }
            s_x[0][swz0]=x0_0;
            if (count>32) {
                uint4 x1_0{0,0,0,0};
                if (src1) { x1_0=src1[0]; src1+=4; }
                s_x[0][swz0+128]=x1_0;
            }
        }
        __syncthreads();
        if constexpr (Aligned4) {
            uint4 v0,v1; uint32_t v4;
            routed_weight_load_pair_aligned4(wr_p,lane,v0,v4,v1);
            if (wr_p) wr_p+=36;
            Half16 w0,w1;
            const uint16_t scale1=routed_weight_unpack_even(v0,v4,lane,w0,w1,err_bits,allow_fp16_round);
            routed_partial_lds_hi(acc0,&s_x[0][lds_row0],swz_shift,w0,w1);
            if (count>16) routed_partial_lds_hi(acc1,&s_x[0][lds_row0+64],swz_shift,w0,w1);
            if (count>32) routed_partial_lds_hi(acc2,&s_x[0][lds_row0+128],swz_shift,w0,w1);
            if (count>48) routed_partial_lds_hi(acc3,&s_x[0][lds_row0+192],swz_shift,w0,w1);
            routed_weight_unpack_odd(scale1,v1,lane,w0,w1,err_bits,allow_fp16_round);
            routed_partial_lds_hi(acc0,&s_x[1][lds_row0],swz_shift,w0,w1);
            if (count>16) routed_partial_lds_hi(acc1,&s_x[1][lds_row0+64],swz_shift,w0,w1);
            if (count>32) routed_partial_lds_hi(acc2,&s_x[1][lds_row0+128],swz_shift,w0,w1);
            if (count>48) routed_partial_lds_hi(acc3,&s_x[1][lds_row0+192],swz_shift,w0,w1);
        } else {
            Half16 w0,w1;
            routed_weight<Aligned>(wr_p,lane,w0,w1,err_bits,allow_fp16_round);
            if (wr_p) wr_p+=18;
            routed_partial_lds_hi(acc0,&s_x[0][lds_row0],swz_shift,w0,w1);
            if (count>16) routed_partial_lds_hi(acc1,&s_x[0][lds_row0+64],swz_shift,w0,w1);
            if (count>32) routed_partial_lds_hi(acc2,&s_x[0][lds_row0+128],swz_shift,w0,w1);
            if (count>48) routed_partial_lds_hi(acc3,&s_x[0][lds_row0+192],swz_shift,w0,w1);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g=0;g<8;++g) {
        const int n=2*g+(lane>>4);
        if (wr<rows && n<count) {
            const float v=acc0[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n])*rows+wr]=v;
        }
        if (wr<rows && n+16<count) {
            const float v=acc1[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n+16])*rows+wr]=v;
        }
        if (wr<rows && n+32<count) {
            const float v=acc2[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n+32])*rows+wr]=v;
        }
        if (wr<rows && n+48<count) {
            const float v=acc3[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n+48])*rows+wr]=v;
        }
    }
    if (__builtin_expect(err_bits!=0u, 0)) flag(err_bits,route.status,extra);
#else
    (void)w;(void)split_x;(void)y;(void)rows;(void)cols;(void)experts;(void)top;(void)route;(void)extra;
#endif
}

// 2-pass (hi + lo/256) BN=64 grouped MoE kernel: doubles Q4_0 weight reuse
// in 16 KB LDS (4 CTAs/CU) while preserving exact 2-pass activation precision.
template<bool Routed, bool Aligned, bool Aligned4>
__global__ __launch_bounds__(128) void routed_fragments_gemm_bn64(const unsigned char* __restrict__ w,
        const void* __restrict__ split_x, float* __restrict__ y, int rows, int cols, int experts,
        int top, Routes route, uint32_t* extra, bool allow_fp16_round,
        const void* const* __restrict__ weight_ptrs = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    constexpr int KBlocks=Aligned4?2:1;
    __shared__ uint4 s_x[KBlocks][64*8];
    const int task=blockIdx.y;
    if (task>=route.tiles[experts]) return;
    int expert=0,limit=experts;
    while (expert+1<limit) {
        const int mid=(expert+limit)/2;
        if (route.tiles[mid]<=task) expert=mid;
        else limit=mid;
    }
    const int local=task-route.tiles[expert];
    if (local&1) return;
    const int first=local*32;
    const int count=route.counts[expert]-first;
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const int blocks=cols/32;
    const auto* __restrict__ ids=route.assignments+route.offsets[expert]+first;
    const auto* __restrict__ frag_u4=static_cast<const uint4*>(split_x);
    const int tok0=tid>>3, u4=tid&7;
    const int swz0=tok0*8+((u4+tok0)&7);
    const size_t row_u4_stride=size_t(blocks)*8;
    const int a0=tok0<count?ids[tok0]:-1;
    const int a1=(tok0+16)<count?ids[tok0+16]:-1;
    const int a2=(tok0+32)<count?ids[tok0+32]:-1;
    const int a3=(tok0+48)<count?ids[tok0+48]:-1;
    const uint4* __restrict__ src0=a0<0?nullptr:frag_u4+size_t(Routed?a0:a0/top)*row_u4_stride+u4;
    const uint4* __restrict__ src1=a1<0?nullptr:frag_u4+size_t(Routed?a1:a1/top)*row_u4_stride+u4;
    const uint4* __restrict__ src2=a2<0?nullptr:frag_u4+size_t(Routed?a2:a2/top)*row_u4_stride+u4;
    const uint4* __restrict__ src3=a3<0?nullptr:frag_u4+size_t(Routed?a3:a3/top)*row_u4_stride+u4;
    const int wr=int(blockIdx.x)*64+wave*16+(lane&15);
    const unsigned char* exp_base=weight_ptrs
        ? static_cast<const unsigned char*>(weight_ptrs[expert])
        : (w+size_t(expert)*size_t(rows)*size_t(blocks)*18);
    const unsigned char* __restrict__ wr_p=(wr>=rows || !exp_base)?nullptr:exp_base+size_t(wr)*size_t(blocks)*18;
    const int lds_row0=(lane&15)*8;
    const int tok_mod8=lane&7;
    Float8 acc0{},acc1{},acc2{},acc3{};
    uint32_t err_bits=0;
    for (int block=0;block<blocks;block+=KBlocks) {
        if constexpr (Aligned4) {
            uint4 x0_0{0,0,0,0},x0_1{0,0,0,0};
            if (src0) { x0_0=src0[0]; x0_1=src0[8]; src0+=16; }
            s_x[0][swz0]=x0_0; s_x[1][swz0]=x0_1;
            if (count>16) {
                uint4 x1_0{0,0,0,0},x1_1{0,0,0,0};
                if (src1) { x1_0=src1[0]; x1_1=src1[8]; src1+=16; }
                s_x[0][swz0+128]=x1_0; s_x[1][swz0+128]=x1_1;
            }
            if (count>32) {
                uint4 x2_0{0,0,0,0},x2_1{0,0,0,0};
                if (src2) { x2_0=src2[0]; x2_1=src2[8]; src2+=16; }
                s_x[0][swz0+256]=x2_0; s_x[1][swz0+256]=x2_1;
            }
            if (count>48) {
                uint4 x3_0{0,0,0,0},x3_1{0,0,0,0};
                if (src3) { x3_0=src3[0]; x3_1=src3[8]; src3+=16; }
                s_x[0][swz0+384]=x3_0; s_x[1][swz0+384]=x3_1;
            }
        } else {
            uint4 x0_0{0,0,0,0};
            if (src0) { x0_0=src0[0]; src0+=8; }
            s_x[0][swz0]=x0_0;
            if (count>16) { uint4 v{0,0,0,0}; if (src1) { v=src1[0]; src1+=8; } s_x[0][swz0+128]=v; }
            if (count>32) { uint4 v{0,0,0,0}; if (src2) { v=src2[0]; src2+=8; } s_x[0][swz0+256]=v; }
            if (count>48) { uint4 v{0,0,0,0}; if (src3) { v=src3[0]; src3+=8; } s_x[0][swz0+384]=v; }
        }
        __syncthreads();
        if constexpr (Aligned4) {
            uint4 v0,v1; uint32_t v4;
            routed_weight_load_pair_aligned4(wr_p,lane,v0,v4,v1);
            if (wr_p) wr_p+=36;
            Half16 w0,w1;
            const uint16_t scale1=routed_weight_unpack_even(v0,v4,lane,w0,w1,err_bits,allow_fp16_round);
            routed_partial_lds_swz(acc0,&s_x[0][lds_row0],tok_mod8,w0,w1);
            if (count>16) routed_partial_lds_swz(acc1,&s_x[0][lds_row0+128],tok_mod8,w0,w1);
            if (count>32) routed_partial_lds_swz(acc2,&s_x[0][lds_row0+256],tok_mod8,w0,w1);
            if (count>48) routed_partial_lds_swz(acc3,&s_x[0][lds_row0+384],tok_mod8,w0,w1);
            routed_weight_unpack_odd(scale1,v1,lane,w0,w1,err_bits,allow_fp16_round);
            routed_partial_lds_swz(acc0,&s_x[1][lds_row0],tok_mod8,w0,w1);
            if (count>16) routed_partial_lds_swz(acc1,&s_x[1][lds_row0+128],tok_mod8,w0,w1);
            if (count>32) routed_partial_lds_swz(acc2,&s_x[1][lds_row0+256],tok_mod8,w0,w1);
            if (count>48) routed_partial_lds_swz(acc3,&s_x[1][lds_row0+384],tok_mod8,w0,w1);
        } else {
            Half16 w0,w1;
            routed_weight<Aligned>(wr_p,lane,w0,w1,err_bits,allow_fp16_round);
            if (wr_p) wr_p+=18;
            routed_partial_lds_swz(acc0,&s_x[0][lds_row0],tok_mod8,w0,w1);
            if (count>16) routed_partial_lds_swz(acc1,&s_x[0][lds_row0+128],tok_mod8,w0,w1);
            if (count>32) routed_partial_lds_swz(acc2,&s_x[0][lds_row0+256],tok_mod8,w0,w1);
            if (count>48) routed_partial_lds_swz(acc3,&s_x[0][lds_row0+384],tok_mod8,w0,w1);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g=0;g<8;++g) {
        const int n=2*g+(lane>>4);
        if (wr<rows && n<count) {
            const float v=acc0[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n])*rows+wr]=v;
        }
        if (wr<rows && n+16<count) {
            const float v=acc1[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n+16])*rows+wr]=v;
        }
        if (wr<rows && n+32<count) {
            const float v=acc2[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n+32])*rows+wr]=v;
        }
        if (wr<rows && n+48<count) {
            const float v=acc3[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n+48])*rows+wr]=v;
        }
    }
    if (__builtin_expect(err_bits!=0u, 0)) flag(err_bits,route.status,extra);
#else
    (void)w;(void)split_x;(void)y;(void)rows;(void)cols;(void)experts;(void)top;(void)route;(void)extra;
#endif
}

__global__ void split_routed_fragments(const float* x, _Float16* split_x, const int32_t* valid,
        int cols, int input_rows, int top, bool routed, Routes route, uint32_t* extra) {
#if G4_DEVICE_WMMA_ANY
    const int row=blockIdx.x;
    if (row==input_rows) {
        if (threadIdx.x==0 && extra && extra!=route.status) {
            const uint32_t bits=atomicOr(route.status,0u);
            if (bits) atomicOr(extra,bits);
        }
        return;
    }
    bool active=false;
    for (int j=0;j<(routed?1:top);++j)
        active|=valid[(routed?row:row*top)+j]!=0;
    if (!active) return;
    uint32_t bits=0;
    const float* row_x=x+size_t(row)*cols;
    _Float16* row_out=split_x+size_t(row)*cols*2;
    for (int k=threadIdx.x*4;k<cols;k+=blockDim.x*4) {
        float4 vf;
        __builtin_memcpy(&vf,row_x+k,sizeof(vf));
        const float vals[4]={vf.x,vf.y,vf.z,vf.w};
        _Float16 hi4[4], lo4[4];
        #pragma unroll
        for (int j=0;j<4;++j) {
            const float v=vals[j];
            if (!__builtin_isfinite(v)) bits|=q4_wmma_nonfinite;
            else if (__builtin_fabsf(v)>65504.f) bits|=q4_wmma_half_overflow;
            const _Float16 hi=_Float16(v);
            hi4[j]=hi;
            lo4[j]=_Float16((v-float(hi))*256.f);
        }
        const size_t i=size_t(k/32)*64+(k&31);
        uint2 hi_bits, lo_bits;
        __builtin_memcpy(&hi_bits,hi4,sizeof(hi_bits));
        __builtin_memcpy(&lo_bits,lo4,sizeof(lo_bits));
        __builtin_memcpy(row_out+i,&hi_bits,sizeof(hi_bits));
        __builtin_memcpy(row_out+i+32,&lo_bits,sizeof(lo_bits));
    }
    for (int d=16;d;d>>=1) bits|=__shfl_down(bits,d,32);
    if ((threadIdx.x&31)==0 && bits) flag(bits,route.status,extra);
#else
    (void)x;(void)split_x;(void)valid;(void)cols;(void)input_rows;
    (void)top;(void)routed;(void)route;(void)extra;
#endif
}

template<bool Routed, bool Aligned, bool Aligned4>
__global__ __launch_bounds__(128) void routed_fragments_gemm(const unsigned char* __restrict__ w,
        const void* __restrict__ split_x, float* __restrict__ y, int rows, int cols, int experts,
        int top, Routes route, uint32_t* extra, bool allow_fp16_round,
        const void* const* __restrict__ weight_ptrs = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    constexpr int KBlocks=Aligned4?2:1;
    // Swizzled 8-uint4 layout fits in <=8 KB LDS (8 CTAs/CU = 16 waves/SIMD)
    // with zero extra bank conflicts and zero pointer/assignment LDS overhead.
    __shared__ uint4 s_x[KBlocks][32*8];
    const int task=blockIdx.y;
    if (task>=route.tiles[experts]) return;
    int expert=0,limit=experts;
    while (expert+1<limit) {
        const int mid=(expert+limit)/2;
        if (route.tiles[mid]<=task) expert=mid;
        else limit=mid;
    }
    const int first=(task-route.tiles[expert])*32;
    const int count=route.counts[expert]-first;
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const int blocks=cols/32;
    const auto* __restrict__ ids=route.assignments+route.offsets[expert]+first;
    const auto* __restrict__ frag_u4=static_cast<const uint4*>(split_x);
    const int tok0=tid>>3, u4=tid&7;
    const int swz0=tok0*8+((u4+tok0)&7);
    const size_t row_u4_stride=size_t(blocks)*8;
    const int a0=tok0<count?ids[tok0]:-1;
    const int a1=(tok0+16)<count?ids[tok0+16]:-1;
    const uint4* __restrict__ src0=a0<0?nullptr:frag_u4+size_t(Routed?a0:a0/top)*row_u4_stride+u4;
    const uint4* __restrict__ src1=a1<0?nullptr:frag_u4+size_t(Routed?a1:a1/top)*row_u4_stride+u4;
    const int wr=int(blockIdx.x)*64+wave*16+(lane&15);
    const unsigned char* exp_base=weight_ptrs
        ? static_cast<const unsigned char*>(weight_ptrs[expert])
        : (w+size_t(expert)*size_t(rows)*size_t(blocks)*18);
    const unsigned char* __restrict__ wr_p=(wr>=rows || !exp_base)?nullptr:exp_base+size_t(wr)*size_t(blocks)*18;
    const int lds_row0=(lane&15)*8;
    const int tok_mod8=lane&7;
    Float8 acc0{},acc1{};
    uint32_t err_bits=0;
    for (int block=0;block<blocks;block+=KBlocks) {
        if constexpr (Aligned4) {
            uint4 x0_0{0,0,0,0},x0_1{0,0,0,0},x1_0{0,0,0,0},x1_1{0,0,0,0};
            if (src0) {
                x0_0=src0[0];
                x0_1=src0[8];
                src0+=16;
            }
            if (src1) {
                x1_0=src1[0];
                x1_1=src1[8];
                src1+=16;
            }
            s_x[0][swz0]=x0_0;
            s_x[1][swz0]=x0_1;
            if (count>16) {
                s_x[0][swz0+128]=x1_0;
                s_x[1][swz0+128]=x1_1;
            }
        } else {
            uint4 x0_0{0,0,0,0},x1_0{0,0,0,0};
            if (src0) { x0_0=src0[0]; src0+=8; }
            if (src1) { x1_0=src1[0]; src1+=8; }
            s_x[0][swz0]=x0_0;
            if (count>16) s_x[0][swz0+128]=x1_0;
        }
        __syncthreads();
        if constexpr (Aligned4) {
            uint4 v0,v1; uint32_t v4;
            routed_weight_load_pair_aligned4(wr_p,lane,v0,v4,v1);
            if (wr_p) wr_p+=36;
            Half16 w0,w1;
            const uint16_t scale1=routed_weight_unpack_even(v0,v4,lane,w0,w1,err_bits,allow_fp16_round);
            routed_partial_lds_swz(acc0,&s_x[0][lds_row0],tok_mod8,w0,w1);
            if (count>16) routed_partial_lds_swz(acc1,&s_x[0][lds_row0+128],tok_mod8,w0,w1);
            routed_weight_unpack_odd(scale1,v1,lane,w0,w1,err_bits,allow_fp16_round);
            routed_partial_lds_swz(acc0,&s_x[1][lds_row0],tok_mod8,w0,w1);
            if (count>16) routed_partial_lds_swz(acc1,&s_x[1][lds_row0+128],tok_mod8,w0,w1);
        } else {
            Half16 w0,w1;
            routed_weight<Aligned>(wr_p,lane,w0,w1,err_bits,allow_fp16_round);
            if (wr_p) wr_p+=18;
            routed_partial_lds_swz(acc0,&s_x[0][lds_row0],tok_mod8,w0,w1);
            if (count>16) routed_partial_lds_swz(acc1,&s_x[0][lds_row0+128],tok_mod8,w0,w1);
        }
        __syncthreads();
    }
    // The activation is operand A so adjacent lanes write adjacent output channels.
    #pragma unroll
    for (int g=0;g<8;++g) {
        const int n=2*g+(lane>>4);
        if (wr<rows && n<count) {
            const float v=acc0[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n])*rows+wr]=v;
        }
        if (wr<rows && n+16<count) {
            const float v=acc1[g];
            if (!__builtin_isfinite(v)) err_bits|=q4_wmma_nonfinite;
            y[size_t(ids[n+16])*rows+wr]=v;
        }
    }
    if (__builtin_expect(err_bits!=0u, 0)) flag(err_bits,route.status,extra);
#else
    (void)w;(void)split_x;(void)y;(void)rows;(void)cols;(void)experts;(void)top;(void)route;(void)extra;
#endif
}

bool device_check() {
    int device=0; check(hipGetDevice(&device));
    hipDeviceProp_t p{};check(hipGetDeviceProperties(&p,device));
    if (!g4::gpu_arch::is_supported_wmma_arch(p.gcnArchName))
        throw std::invalid_argument("Q4 WMMA requires RDNA3 (gfx11*) or RDNA4 (gfx12*)");
    if (p.warpSize!=32) throw std::invalid_argument("Q4 WMMA requires wave32");
    return g4::gpu_arch::is_rdna4(p.gcnArchName);
}
template<bool Routed,bool HalfWeights,bool Grouped=true>
void launch_tiled(const void* w,const float* x,float* y,int rows,int cols,Q4WmmaRouteShape s,
                  Routes r,Q4WmmaExpertTile choice,uint32_t* status,hipStream_t stream,bool is_rdna4) {
    const int BN=choice==Q4WmmaExpertTile::square64_k64?64:32;
    const int tasks=Grouped?(s.tokens*s.top_k+31)/32+s.experts-1:(s.tokens+BN-1)/BN;
    const dim3 grid((uint64_t(rows)+63)/64,tasks);
    if (is_rdna4) {
        if (choice==Q4WmmaExpertTile::register64_k32)
            hipLaunchKernelGGL((arch_gfx12::gemm_exact_register_gfx12<Routed,HalfWeights,Grouped>),grid,dim3(128),0,stream,
                static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
        else if (choice==Q4WmmaExpertTile::rows64_k128)
            hipLaunchKernelGGL((arch_gfx12::gemm_exact_tiled_gfx12<Routed,HalfWeights,32,128,128,Grouped>),grid,dim3(128),0,stream,
                static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
        else hipLaunchKernelGGL((arch_gfx12::gemm_exact_tiled_gfx12<Routed,HalfWeights,64,64,256,Grouped>),grid,dim3(256),0,stream,
                static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
    } else if (choice==Q4WmmaExpertTile::register64_k32)
        hipLaunchKernelGGL((gemm_exact_register<Routed,HalfWeights,Grouped>),grid,dim3(128),0,stream,
            static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
    else if (choice==Q4WmmaExpertTile::rows64_k128)
        hipLaunchKernelGGL((gemm_exact_tiled<Routed,HalfWeights,32,128,128,Grouped>),grid,dim3(128),0,stream,
            static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
    else hipLaunchKernelGGL((gemm_exact_tiled<Routed,HalfWeights,64,64,256,Grouped>),grid,dim3(256),0,stream,
            static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
    check(hipGetLastError());
}
template<bool Grouped,bool Routed,bool CachedRoutes=false>
void launch(const void* w,const float* x,float* y,int tokens,int rows,int cols,
            Q4WmmaRouteShape s,Routes r,Q4WmmaOptions o,hipStream_t stream,bool is_rdna4) {
    const int tasks=Grouped?(tokens*s.top_k+tile-1)/tile+s.experts-1:(tokens+tile-1)/tile;
    const dim3 grid((rows+tile-1)/tile,tasks);
    if (is_rdna4) {
        if constexpr(CachedRoutes)
            hipLaunchKernelGGL((arch_gfx12::gemm_gfx12<Grouped,Routed,true,true,true>),grid,dim3(threads),0,stream,
                static_cast<const unsigned char*>(w),x,y,tokens,rows,cols,s.experts,s.top_k,r,o.status);
        else if (o.precision==Q4WmmaPrecision::exact_weight_half)
            hipLaunchKernelGGL((arch_gfx12::gemm_gfx12<Grouped,Routed,true,true>),grid,dim3(threads),0,stream,
                static_cast<const unsigned char*>(w),x,y,tokens,rows,cols,s.experts,s.top_k,r,o.status);
        else if (o.precision==Q4WmmaPrecision::dual_half)
            hipLaunchKernelGGL((arch_gfx12::gemm_gfx12<Grouped,Routed,true>),grid,dim3(threads),0,stream,
                static_cast<const unsigned char*>(w),x,y,tokens,rows,cols,s.experts,s.top_k,r,o.status);
        else hipLaunchKernelGGL((arch_gfx12::gemm_gfx12<Grouped,Routed,false>),grid,dim3(threads),0,stream,
                static_cast<const unsigned char*>(w),x,y,tokens,rows,cols,s.experts,s.top_k,r,o.status);
    } else if constexpr(CachedRoutes)
        hipLaunchKernelGGL((gemm<Grouped,Routed,true,true,true>),grid,dim3(threads),0,stream,
            static_cast<const unsigned char*>(w),x,y,tokens,rows,cols,s.experts,s.top_k,r,o.status);
    else if (o.precision==Q4WmmaPrecision::exact_weight_half)
        hipLaunchKernelGGL((gemm<Grouped,Routed,true,true>),grid,dim3(threads),0,stream,
            static_cast<const unsigned char*>(w),x,y,tokens,rows,cols,s.experts,s.top_k,r,o.status);
    else if (o.precision==Q4WmmaPrecision::dual_half)
        hipLaunchKernelGGL((gemm<Grouped,Routed,true>),grid,dim3(threads),0,stream,
            static_cast<const unsigned char*>(w),x,y,tokens,rows,cols,s.experts,s.top_k,r,o.status);
    else hipLaunchKernelGGL((gemm<Grouped,Routed,false>),grid,dim3(threads),0,stream,
            static_cast<const unsigned char*>(w),x,y,tokens,rows,cols,s.experts,s.top_k,r,o.status);
    check(hipGetLastError());
}
} // namespace
size_t q4_wmma_route_workspace_bytes(Q4WmmaRouteShape s) {
    shape_check(s);
    return route_bytes(s);
}
uint32_t* q4_wmma_route_status(void* w) {
    if (!w || reinterpret_cast<uintptr_t>(w)%256)
        throw std::invalid_argument("Q4 WMMA misaligned route workspace");
    return static_cast<uint32_t*>(w);
}
void q4_wmma_build_routes(const int32_t* ids,void* w,size_t bytes,Q4WmmaRouteShape s,hipStream_t stream) {
    shape_check(s);workspace_check(w,bytes,s);
    const Region b[]={{ids,size_t(s.tokens*s.top_k)*4,4},{w,q4_wmma_route_workspace_bytes(s),256}};
    buffers(b,2);device_check();
    Routes r=routes(w,s);
    check(hipMemsetAsync(w,0,size_t(s.experts+1)*4,stream));
    const int n=s.tokens*s.top_k;
    hipLaunchKernelGGL(histogram,dim3((n+255)/256),dim3(256),0,stream,ids,r,n,s.experts);
    check(hipGetLastError());
    hipLaunchKernelGGL(prefix,dim3(1),dim3(32),0,stream,r,s.experts);
    check(hipGetLastError());
    hipLaunchKernelGGL(scatter,dim3((n+255)/256),dim3(256),0,stream,ids,r,n,s.experts);
    check(hipGetLastError());
}
void q4_wmma_dense(const void* w,const float* x,float* y,int n,int rows,int cols,
                    Q4WmmaOptions o,hipStream_t stream) {
    matrix_check(rows,cols,o);
    if (n<1 || n>512) throw std::invalid_argument("Q4 WMMA tokens must be 1..512");
    const Region b[]={{w,mul(mul(rows,cols/32),18),1},{x,mul(mul(n,cols),4),4},
                      {y,mul(mul(n,rows),4),4},{o.status,4,4}};
    buffers(b,o.status?4:3);const bool is_rdna4=device_check();
    if (o.tile!=Q4WmmaExpertTile::validated32)
        launch_tiled<false,false,false>(w,x,y,rows,cols,{n,1,1},{},o.tile,o.status,stream,is_rdna4);
    else launch<false,false>(w,x,y,n,rows,cols,{n,1,1},{},o,stream,is_rdna4);
}
void q4_wmma_grouped(const void* w,const float* x,float* y,int rows,int cols,bool routed,
                     void* workspace,size_t bytes,Q4WmmaRouteShape s,Q4WmmaOptions o,hipStream_t stream) {
    shape_check(s);matrix_check(rows,cols,o);workspace_check(workspace,bytes,s);
    if (o.tile!=Q4WmmaExpertTile::validated32) {
        q4_wmma_grouped_exact_tiled(w,x,y,rows,cols,routed,false,workspace,bytes,s,o.tile,o.status,stream);
        return;
    }
    const Region b[]={{w,mul(mul(mul(s.experts,rows),cols/32),18),1},
        {x,mul(mul(mul(s.tokens,routed?s.top_k:1),cols),4),4},
        {y,mul(mul(mul(s.tokens,s.top_k),rows),4),4},
        {workspace,q4_wmma_route_workspace_bytes(s),256},{o.status,4,4}};
    // Pointing options.status at the embedded route status is supported.
    buffers(b,o.status && o.status!=workspace?5:4);const bool is_rdna4=device_check();
    const auto r=routes(workspace,s);
    if (routed) launch<true,true>(w,x,y,s.tokens,rows,cols,s,r,o,stream,is_rdna4);
    else launch<true,false>(w,x,y,s.tokens,rows,cols,s,r,o,stream,is_rdna4);
}
void q4_wmma_grouped_exact_cached_routes(const void* w,const float* x,float* y,int rows,int cols,
                bool routed,void* workspace,size_t bytes,Q4WmmaRouteShape s,
                uint32_t* status,hipStream_t stream) {
    shape_check(s);matrix_check(rows,cols,{});workspace_check(workspace,bytes,s);
    const Region b[]={{w,mul(mul(mul(s.experts,rows),cols/32),18),1},
        {x,mul(mul(mul(s.tokens,routed?s.top_k:1),cols),4),4},
        {y,mul(mul(mul(s.tokens,s.top_k),rows),4),4},
        {workspace,q4_wmma_route_workspace_bytes(s),256},{status,4,4}};
    buffers(b,status && status!=workspace?5:4);const bool is_rdna4=device_check();
    const auto r=routes(workspace,s);
    const bool short_tile=s.tokens>=33 && s.tokens<=256;
    if (!routed && rows==1408 && cols==2816 && (short_tile || s.tokens==512)) {
        const dim3 grid((rows+63)/64,(s.tokens*s.top_k+31)/32+s.experts-1);
        const auto* packed=static_cast<const unsigned char*>(w);
        if (is_rdna4) {
            if (short_tile)
                arch_gfx12::subgroup_gemm_gfx12<true><<<grid,128,0,stream>>>(packed,x,y,rows,cols,s.experts,s.top_k,r,status);
            else
                arch_gfx12::subgroup_gemm_gfx12<false><<<grid,128,0,stream>>>(packed,x,y,rows,cols,s.experts,s.top_k,r,status);
        } else if (short_tile)
            subgroup_gemm<true><<<grid,128,0,stream>>>(packed,x,y,rows,cols,s.experts,s.top_k,r,status);
        else
            subgroup_gemm<false><<<grid,128,0,stream>>>(packed,x,y,rows,cols,s.experts,s.top_k,r,status);
        check(hipGetLastError());
        return;
    }
    const Q4WmmaOptions options{Q4WmmaPrecision::exact_weight_half,status};
    // Address hoisting improved shared-input gate/up only. Retain the original
    // arithmetic and staging kernel for routed-input down projections.
    if (routed) launch<true,true>(w,x,y,s.tokens,rows,cols,s,r,options,stream,is_rdna4);
    else launch<true,false,true>(w,x,y,s.tokens,rows,cols,s,r,options,stream,is_rdna4);
}
size_t q4_wmma_f16_weight_bytes(int experts,int rows,int cols) {
    matrix_check(rows,cols,{});
    if (experts<1 || experts>256) throw std::invalid_argument("Q4 WMMA invalid expert count");
    return mul(mul(mul(experts,rows),cols),2);
}
void q4_wmma_unpack_exact_f16(const void* w,void* half,int experts,int rows,int cols,
                             uint32_t* status,hipStream_t stream) {
    const size_t bytes=q4_wmma_f16_weight_bytes(experts,rows,cols);
    const Region b[]={{w,mul(mul(mul(experts,rows),cols/32),18),1},{half,bytes,2},{status,4,4}};
    buffers(b,3);(void)device_check();
    const size_t pairs=bytes/4;
    hipLaunchKernelGGL((unpack_half<true>),dim3((pairs+255)/256),dim3(256),0,stream,
        static_cast<const unsigned char*>(w),static_cast<_Float16*>(half),pairs,status);
    check(hipGetLastError());
}
void q4_wmma_grouped_exact_tiled(const void* w,const float* x,float* y,int rows,int cols,
                bool routed,bool half,void* workspace,size_t bytes,Q4WmmaRouteShape s,
                Q4WmmaExpertTile choice,uint32_t* status,hipStream_t stream) {
    shape_check(s);matrix_check(rows,cols,{});workspace_check(workspace,bytes,s);
    if (choice!=Q4WmmaExpertTile::rows64_k128 && choice!=Q4WmmaExpertTile::square64_k64 &&
        choice!=Q4WmmaExpertTile::register64_k32)
        throw std::invalid_argument("Q4 WMMA invalid expert tile");
    const size_t weight_bytes=half?q4_wmma_f16_weight_bytes(s.experts,rows,cols):
        mul(mul(mul(s.experts,rows),cols/32),18);
    const Region b[]={{w,weight_bytes,half?2u:1u},
        {x,mul(mul(mul(s.tokens,routed?s.top_k:1),cols),4),4},
        {y,mul(mul(mul(s.tokens,s.top_k),rows),4),4},
        {workspace,q4_wmma_route_workspace_bytes(s),256},{status,4,4}};
    buffers(b,status && status!=workspace?5:4);const bool is_rdna4=device_check();
    const auto r=routes(workspace,s);
    if (routed) {
        if (half) launch_tiled<true,true>(w,x,y,rows,cols,s,r,choice,status,stream,is_rdna4);
        else launch_tiled<true,false>(w,x,y,rows,cols,s,r,choice,status,stream,is_rdna4);
    } else {
        if (half) launch_tiled<false,true>(w,x,y,rows,cols,s,r,choice,status,stream,is_rdna4);
        else launch_tiled<false,false>(w,x,y,rows,cols,s,r,choice,status,stream,is_rdna4);
    }
}
namespace {
size_t routed_fragment_bytes_impl(int cols, bool routed, Q4WmmaRouteShape s, int max_tokens) {
    shape_check(s, max_tokens);
    if (cols<32 || cols%32)
        throw std::invalid_argument("Q4 WMMA invalid activation width");
    const size_t xb=mul(mul(size_t(s.tokens)*(routed?s.top_k:1),cols),4);
    const size_t offset=fragment_offset(s);
    if (xb>std::numeric_limits<size_t>::max()-offset)
        throw std::invalid_argument("Q4 WMMA fragment workspace overflow");
    return offset+xb;
}
void grouped_fragments_impl(const void* w,const float* x,float* y,int rows,int cols,bool routed,
        const int32_t* ids,void* workspace,size_t bytes,Q4WmmaRouteShape s,
        uint32_t* status,hipStream_t stream,bool skip_lo,bool fused_gelu_input,
        bool allow_fp16_round,int max_tokens,bool ignore_negative_ids,
        const void* const* weight_ptrs) {
    matrix_check(rows,cols,{});
    if (fused_gelu_input && !routed)
        throw std::invalid_argument("Q4 WMMA fused_gelu_input requires routed=true");
    const size_t need=routed_fragment_bytes_impl(cols,routed,s,max_tokens);
    if (bytes<need) throw std::invalid_argument("Q4 WMMA insufficient fragment workspace");
    const size_t offset=fragment_offset(s);
    const int assignments=s.tokens*s.top_k;
    const size_t x_bytes=(need-offset)*(fused_gelu_input?2:1);
    Region b[7]{};
    int count=0;
    if (weight_ptrs) b[count++]={weight_ptrs,mul(s.experts,sizeof(void*)),alignof(void*)};
    else b[count++]={w,mul(mul(mul(s.experts,rows),cols/32),18),1};
    b[count++]={x,x_bytes,4};
    b[count++]={y,mul(mul(assignments,rows),4),4};
    b[count++]={workspace,need,256};
    if (ids) b[count++]={ids,mul(assignments,4),4};
    if (status && status!=workspace) b[count++]={status,4,4};
    buffers(b,count);
    const bool is_rdna4=device_check();
    const auto r=routes(workspace,s);
    auto* base=static_cast<unsigned char*>(workspace);
    auto* valid=reinterpret_cast<int32_t*>(base+route_bytes(s));
    auto* fragments=base+offset;
    if (ids) {
        check(hipMemsetAsync(workspace,0,size_t(s.experts+1)*4,stream));
        const dim3 grid((assignments+255)/256);
        fragment_histogram<<<grid,256,0,stream>>>(ids,r,valid,assignments,s.experts,ignore_negative_ids,weight_ptrs);
        check(hipGetLastError());
        prefix<<<1,32,0,stream>>>(r,s.experts);
        check(hipGetLastError());
        scatter<<<grid,256,0,stream>>>(ids,r,assignments,s.experts,weight_ptrs);
        check(hipGetLastError());
    }
    const int n=s.tokens*(routed?s.top_k:1);
    const dim3 grid((uint64_t(rows)+63)/64,(assignments+31)/32+s.experts-1);
    const auto* packed=static_cast<const unsigned char*>(w);
    const bool aligned=weight_ptrs ? true : ((uintptr_t(w)%2)==0);
    const bool aligned4=(weight_ptrs ? true : ((uintptr_t(w)%4)==0)) && ((cols/32)%2)==0;
    if (skip_lo) {
        if (fused_gelu_input)
            split_routed_fragments_gelu<true><<<n+1,256,0,stream>>>(x,reinterpret_cast<_Float16*>(fragments),valid,
                cols,n,r,status);
        else
            split_routed_fragments_hi<<<n+1,256,0,stream>>>(x,reinterpret_cast<_Float16*>(fragments),valid,
                cols,n,s.top_k,routed,r,status);
        check(hipGetLastError());
        if (is_rdna4) {
            if (routed) {
                if (aligned4) arch_gfx12::routed_fragments_gemm_hi_gfx12<true,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
                else if (aligned) arch_gfx12::routed_fragments_gemm_hi_gfx12<true,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
                else arch_gfx12::routed_fragments_gemm_hi_gfx12<true,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            } else {
                if (aligned4) arch_gfx12::routed_fragments_gemm_hi_gfx12<false,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
                else if (aligned) arch_gfx12::routed_fragments_gemm_hi_gfx12<false,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
                else arch_gfx12::routed_fragments_gemm_hi_gfx12<false,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            }
        } else if (routed) {
            if (aligned4) routed_fragments_gemm_hi<true,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else if (aligned) routed_fragments_gemm_hi<true,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else routed_fragments_gemm_hi<true,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        } else {
            if (aligned4) routed_fragments_gemm_hi<false,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else if (aligned) routed_fragments_gemm_hi<false,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else routed_fragments_gemm_hi<false,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        }
        check(hipGetLastError());
        return;
    }
    if (fused_gelu_input)
        split_routed_fragments_gelu<false><<<n+1,256,0,stream>>>(x,reinterpret_cast<_Float16*>(fragments),valid,
            cols,n,r,status);
    else
        split_routed_fragments<<<n+1,256,0,stream>>>(x,reinterpret_cast<_Float16*>(fragments),valid,
            cols,n,s.top_k,routed,r,status);
    check(hipGetLastError());
    const bool use_bn64=(s.tokens>=512);
    if (is_rdna4) {
        if (use_bn64) {
            if (routed) {
                if (aligned4) arch_gfx12::routed_fragments_gemm_bn64_gfx12<true,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
                else if (aligned) arch_gfx12::routed_fragments_gemm_bn64_gfx12<true,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
                else arch_gfx12::routed_fragments_gemm_bn64_gfx12<true,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            } else {
                if (aligned4) arch_gfx12::routed_fragments_gemm_bn64_gfx12<false,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
                else if (aligned) arch_gfx12::routed_fragments_gemm_bn64_gfx12<false,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
                else arch_gfx12::routed_fragments_gemm_bn64_gfx12<false,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            }
        } else if (routed) {
            if (aligned4) arch_gfx12::routed_fragments_gemm_gfx12<true,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else if (aligned) arch_gfx12::routed_fragments_gemm_gfx12<true,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else arch_gfx12::routed_fragments_gemm_gfx12<true,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        } else {
            if (aligned4) arch_gfx12::routed_fragments_gemm_gfx12<false,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else if (aligned) arch_gfx12::routed_fragments_gemm_gfx12<false,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else arch_gfx12::routed_fragments_gemm_gfx12<false,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        }
    } else if (use_bn64) {
        if (routed) {
            if (aligned4) routed_fragments_gemm_bn64<true,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else if (aligned) routed_fragments_gemm_bn64<true,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else routed_fragments_gemm_bn64<true,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        } else {
            if (aligned4) routed_fragments_gemm_bn64<false,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else if (aligned) routed_fragments_gemm_bn64<false,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
            else routed_fragments_gemm_bn64<false,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        }
    } else if (routed) {
        if (aligned4) routed_fragments_gemm<true,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        else if (aligned) routed_fragments_gemm<true,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        else routed_fragments_gemm<true,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
    } else {
        if (aligned4) routed_fragments_gemm<false,true,true><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        else if (aligned) routed_fragments_gemm<false,true,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
        else routed_fragments_gemm<false,false,false><<<grid,128,0,stream>>>(packed,fragments,y,rows,cols,s.experts,s.top_k,r,status,allow_fp16_round,weight_ptrs);
    }
    check(hipGetLastError());
}
} // namespace
size_t q4_wmma_routed_fragment_bytes(int cols,bool routed,Q4WmmaRouteShape s) {
    return routed_fragment_bytes_impl(cols,routed,s,1024);
}
void q4_wmma_grouped_fragments(const void* w,const float* x,float* y,int rows,int cols,bool routed,
        const int32_t* ids,void* workspace,size_t bytes,Q4WmmaRouteShape s,
        uint32_t* status,hipStream_t stream,bool skip_lo,bool fused_gelu_input,
        bool allow_fp16_round,bool ignore_negative_ids,const void* const* weight_ptrs) {
    grouped_fragments_impl(w,x,y,rows,cols,routed,ids,workspace,bytes,s,status,stream,skip_lo,fused_gelu_input,allow_fp16_round,1024,ignore_negative_ids,weight_ptrs);
}
size_t q4_wmma_routed_fragment_bytes_large(int cols,bool routed,Q4WmmaRouteShape s) {
    return routed_fragment_bytes_impl(cols,routed,s,1280);
}
void q4_wmma_grouped_fragments_large(const void* w,const float* x,float* y,int rows,int cols,bool routed,
        const int32_t* ids,void* workspace,size_t bytes,Q4WmmaRouteShape s,
        uint32_t* status,hipStream_t stream,bool skip_lo,bool fused_gelu_input,
        bool allow_fp16_round,bool ignore_negative_ids,const void* const* weight_ptrs) {
    grouped_fragments_impl(w,x,y,rows,cols,routed,ids,workspace,bytes,s,status,stream,skip_lo,fused_gelu_input,allow_fp16_round,1280,ignore_negative_ids,weight_ptrs);
}

namespace {
template<bool Routed, bool Short>
__global__ __launch_bounds__(128) void subgroup_gemm_3slice(
    const unsigned char* w, const float* x, float* y,
    int rows, int cols, int experts, int top, Routes route, uint32_t* extra) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    constexpr int BK = 32, Stride = BK + 2;
    __shared__ _Float16 x0[32 * Stride], x1[32 * Stride], x2[32 * Stride];
    __shared__ int assignment[32];
    __shared__ const float* input[32];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32, task = blockIdx.y;
    auto* status = route.status;
    if (!tid && !blockIdx.x && !task && extra && extra != status) {
        const uint32_t bits = atomicOr(status, 0u);
        if (bits) atomicOr(extra, bits);
    }
    if (task >= route.tiles[experts]) return;
    int lo = 0, hi = experts;
    while (lo + 1 < hi) { const int mid = (lo + hi) / 2; if (route.tiles[mid] <= task) lo = mid; else hi = mid; }
    const int expert = lo, first = (task - route.tiles[lo]) * 32, count = route.counts[lo];
    const int panels = Short && count - first <= 16 ? 1 : 2;
    if (tid < panels * 16) {
        const int a = first + tid < count ? route.assignments[route.offsets[expert] + first + tid] : -1;
        assignment[tid] = a;
        input[tid] = a >= 0 ? x + size_t(Routed ? a : (a / top)) * cols : nullptr;
    }
    __syncthreads();
    const int wr = int(blockIdx.x) * 64 + wave * 16 + lane % 16;
    Float8 accum[2]{};
    for (int k0 = 0; k0 < cols; k0 += BK) {
        for (int i = tid; i < panels * 16 * BK; i += 128) {
            const int n = i / BK, k = i % BK;
            const auto* p = input[n];
            const float v = p && k0 + k < cols ? p[k0 + k] : 0.f;
            if (!__builtin_isfinite(v)) flag(q4_wmma_nonfinite, status, extra);
            else if (__builtin_fabsf(v) > 65504.f) flag(q4_wmma_half_overflow, status, extra);
            const _Float16 h0 = _Float16(v);
            const float r1 = (v - float(h0)) * 256.f;
            const _Float16 h1 = _Float16(r1);
            const _Float16 h2 = _Float16((r1 - float(h1)) * 256.f);
            x0[n * Stride + k] = h0;
            x1[n * Stride + k] = h1;
            x2[n * Stride + k] = h2;
        }
        __syncthreads();
        uint32_t q0 = 0, q1 = 0; float scale = 0; uint16_t sb = 0;
        if (wr < rows) {
            const auto* p = w + ((size_t(expert) * rows + wr) * (cols / 32) + k0 / 32) * 18;
            __builtin_memcpy(&sb, p, 2);
            scale = __half2float(__ushort_as_half(sb));
            __builtin_memcpy(&q0, p + 2 + (lane / 16) * 8, 4);
            __builtin_memcpy(&q1, p + 6 + (lane / 16) * 8, 4);
        }
        const uint32_t qa = __shfl(q0, lane % 16, 32), qb = __shfl(q1, lane % 16, 32);
        const uint32_t qc = __shfl(q0, lane % 16 + 16, 32), qd = __shfl(q1, lane % 16 + 16, 32);
        Half16 a0{}, a1{}; bool mismatch = false;
        const unsigned exponent = (sb >> 10) & 31;
        if (exponent > 0 && exponent <= 27 && (sb & 7) == 0) {
            using Pair = _Float16 __attribute__((ext_vector_type(2)));
            using Words = uint32_t __attribute__((ext_vector_type(8)));
            const Pair d = {_Float16(scale), _Float16(scale)};
            Words lo_words{}, hi_words{};
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                const uint32_t q = word == 0 ? qa : word == 1 ? qb : word == 2 ? qc : qd;
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const uint32_t q2 = q >> (pair * 16);
                    const uint32_t lb = 0x64006400u | (q2 & 15u) | (((q2 >> 8) & 15u) << 16);
                    const uint32_t hb = 0x64006400u | ((q2 >> 4) & 15u) | (((q2 >> 12) & 15u) << 16);
                    const Pair l = (__builtin_bit_cast(Pair, lb) - Pair{1032, 1032}) * d;
                    const Pair h = (__builtin_bit_cast(Pair, hb) - Pair{1032, 1032}) * d;
                    lo_words[word * 2 + pair] = __builtin_bit_cast(uint32_t, l);
                    hi_words[word * 2 + pair] = __builtin_bit_cast(uint32_t, h);
                }
            }
            a0 = __builtin_bit_cast(Half16, lo_words); a1 = __builtin_bit_cast(Half16, hi_words);
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t q = j < 4 ? qa : j < 8 ? qb : j < 12 ? qc : qd;
                const int packed = (q >> ((j % 4) * 8)) & 255;
                const float v0 = scale * float((packed & 15) - 8), v1 = scale * float((packed >> 4) - 8);
                a0[j] = _Float16(v0); a1[j] = _Float16(v1);
                mismatch |= float(a0[j]) != v0 || float(a1[j]) != v1;
            }
        }
        if (!__builtin_isfinite(scale)) flag(q4_wmma_nonfinite, status, extra);
        if (mismatch) flag(q4_wmma_weight_reconstruction, status, extra);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            if (n >= panels) break;
            Half16 b0, b1, m0, m1, t0, t1;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int i = (n * 16 + lane % 16) * Stride + k;
                b0[k] = x0[i]; b1[k] = x0[i + 16];
                m0[k] = x1[i]; m1[k] = x1[i + 16];
                t0[k] = x2[i]; t1[k] = x2[i + 16];
            }
            Float8 p0{}, p1{}, p2{}, r0{}, r1{}, r2{};
            p0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, p0);
            p1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, m0, p1);
            p2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, t0, p2);
            accum[n] += p0 + p1 * (1.f / 256.f) + p2 * (1.f / 65536.f);
            r0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, r0);
            r1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, m1, r1);
            r2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, t1, r2);
            accum[n] += r0 + r1 * (1.f / 256.f) + r2 * (1.f / 65536.f);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        if (n >= panels) break;
        const int index = assignment[n * 16 + lane % 16];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int row = int(blockIdx.x) * 64 + wave * 16 + 2 * g + lane / 16;
            if (index >= 0 && row < rows) {
                const float v = accum[n][g];
                if (!__builtin_isfinite(v)) flag(q4_wmma_nonfinite, status, extra);
                y[size_t(index) * rows + row] = v;
            }
        }
    }
#else
    (void)w;(void)x;(void)y;(void)rows;(void)cols;(void)experts;(void)top;(void)route;(void)extra;
#endif
}
} // namespace

void q4_wmma_grouped_3slice(const void* w, const float* x, float* y, int rows, int cols, bool routed,
                            const int32_t* ids, void* workspace, size_t bytes, Q4WmmaRouteShape s,
                            uint32_t* status, hipStream_t stream) {
    shape_check(s, 1024); matrix_check(rows, cols, {});
    if (!workspace || reinterpret_cast<uintptr_t>(workspace) % 256 || bytes < route_bytes(s))
        throw std::invalid_argument("Q4 WMMA 3slice insufficient/misaligned route workspace");
    const int assignments = s.tokens * s.top_k;
    const auto r = routes(workspace, s);
    const bool is_rdna4 = device_check();
    if (ids) {
        check(hipMemsetAsync(workspace, 0, size_t(s.experts + 1) * 4, stream));
        const dim3 rgrid((assignments + 255) / 256);
        histogram<<<rgrid, 256, 0, stream>>>(ids, r, assignments, s.experts);
        check(hipGetLastError());
        prefix<<<1, 32, 0, stream>>>(r, s.experts);
        check(hipGetLastError());
        scatter<<<rgrid, 256, 0, stream>>>(ids, r, assignments, s.experts);
        check(hipGetLastError());
    }
    const dim3 grid((uint64_t(rows) + 63) / 64, (assignments + 31) / 32 + s.experts - 1);
    const auto* packed = static_cast<const unsigned char*>(w);
    const bool short_tile = s.tokens <= 256;
    if (is_rdna4) {
        if (routed) {
            if (short_tile) arch_gfx12::subgroup_gemm_3slice_gfx12<true, true><<<grid, 128, 0, stream>>>(packed, x, y, rows, cols, s.experts, s.top_k, r, status);
            else arch_gfx12::subgroup_gemm_3slice_gfx12<true, false><<<grid, 128, 0, stream>>>(packed, x, y, rows, cols, s.experts, s.top_k, r, status);
        } else {
            if (short_tile) arch_gfx12::subgroup_gemm_3slice_gfx12<false, true><<<grid, 128, 0, stream>>>(packed, x, y, rows, cols, s.experts, s.top_k, r, status);
            else arch_gfx12::subgroup_gemm_3slice_gfx12<false, false><<<grid, 128, 0, stream>>>(packed, x, y, rows, cols, s.experts, s.top_k, r, status);
        }
    } else if (routed) {
        if (short_tile) subgroup_gemm_3slice<true, true><<<grid, 128, 0, stream>>>(packed, x, y, rows, cols, s.experts, s.top_k, r, status);
        else subgroup_gemm_3slice<true, false><<<grid, 128, 0, stream>>>(packed, x, y, rows, cols, s.experts, s.top_k, r, status);
    } else {
        if (short_tile) subgroup_gemm_3slice<false, true><<<grid, 128, 0, stream>>>(packed, x, y, rows, cols, s.experts, s.top_k, r, status);
        else subgroup_gemm_3slice<false, false><<<grid, 128, 0, stream>>>(packed, x, y, rows, cols, s.experts, s.top_k, r, status);
    }
    check(hipGetLastError());
}
} // namespace g4::gpu
