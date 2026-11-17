#include "g4/prefill_wmma.hpp"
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
struct Routes {
    uint32_t* status;
    int *counts, *offsets, *tiles, *cursors, *assignments;
};
size_t mul(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max()/b)
        throw std::invalid_argument("Q4 WMMA extent overflow");
    return a*b;
}
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("Q4 WMMA: ")+hipGetErrorString(e));
}
void shape_check(Q4WmmaRouteShape s) {
    if (s.tokens<1 || s.tokens>512 || s.experts<1 || s.experts>256 || s.top_k<1 || s.top_k>8)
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
__global__ void scatter(const int32_t* ids, Routes r, int assignments, int experts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=assignments) return;
    const int e=ids[i];
    if (e>=0 && e<experts) r.assignments[r.offsets[e]+atomicAdd(r.cursors+e,1)]=i;
}
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
__device__ void flag(uint32_t bits,uint32_t* a,uint32_t* b) {
    if (a) atomicOr(a,bits);
    if (b && b!=a) atomicOr(b,bits);
}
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
template<bool Grouped, bool RoutedInput, bool Dual, bool ExactWeight=false>
__global__ __launch_bounds__(threads) void gemm(const unsigned char* w,const float* x,float* y,
                 int tokens,int rows,int cols,int experts,int top_k,Routes route,uint32_t* extra) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    // Four waves compute one 32x32 tile. Weights and activations are decoded
    // once into LDS and reused by two waves. No full weight expansion exists.
    // An odd dword row stride avoids bank aliasing when lanes load different rows.
    __shared__ _Float16 wh[tile*lds_stride], xh[tile*lds_stride];
    __shared__ _Float16 wl[ExactWeight?1:tile*lds_stride], xl[Dual?tile*lds_stride:1];
    __shared__ int assignment[tile];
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
    }
    __syncthreads();
    Float8 acc{};
    for (int k0=0;k0<cols;k0+=tile) {
        for (int i=tid;i<tile*tile;i+=threads) {
            const int r=i/tile, k=i%tile;
            float exact_weight=0.f,b=0.f;
            if (row0+r<rows) exact_weight=dequant(w,size_t(expert)*rows+row0+r,k0+k,cols);
            const float a=ExactWeight?exact_weight:exact_weight*.125f;
            const int index=assignment[r];
            if (index>=0) {
                const int input=Grouped&&!RoutedInput?index/top_k:index;
                b=x[size_t(input)*cols+k0+k];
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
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

void device_check() {
    int device=0; check(hipGetDevice(&device));
    hipDeviceProp_t p{};check(hipGetDeviceProperties(&p,device));
    const std::string arch=p.gcnArchName;
    if (arch!="gfx1100" && arch.rfind("gfx1100:",0)!=0)
        throw std::invalid_argument("Q4 WMMA requires gfx1100");
    if (p.warpSize!=32) throw std::invalid_argument("Q4 WMMA requires wave32");
}
template<bool Routed,bool HalfWeights,bool Grouped=true>
void launch_tiled(const void* w,const float* x,float* y,int rows,int cols,Q4WmmaRouteShape s,
                  Routes r,Q4WmmaExpertTile choice,uint32_t* status,hipStream_t stream) {
    const int BN=choice==Q4WmmaExpertTile::square64_k64?64:32;
    const int tasks=Grouped?(s.tokens*s.top_k+31)/32+s.experts-1:(s.tokens+BN-1)/BN;
    const dim3 grid((uint64_t(rows)+63)/64,tasks);
    if (choice==Q4WmmaExpertTile::register64_k32)
        hipLaunchKernelGGL((gemm_exact_register<Routed,HalfWeights,Grouped>),grid,dim3(128),0,stream,
            static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
    else if (choice==Q4WmmaExpertTile::rows64_k128)
        hipLaunchKernelGGL((gemm_exact_tiled<Routed,HalfWeights,32,128,128,Grouped>),grid,dim3(128),0,stream,
            static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
    else hipLaunchKernelGGL((gemm_exact_tiled<Routed,HalfWeights,64,64,256,Grouped>),grid,dim3(256),0,stream,
            static_cast<const unsigned char*>(w),x,y,s.tokens,rows,cols,s.experts,s.top_k,r,status);
    check(hipGetLastError());
}
template<bool Grouped,bool Routed>
void launch(const void* w,const float* x,float* y,int tokens,int rows,int cols,
            Q4WmmaRouteShape s,Routes r,Q4WmmaOptions o,hipStream_t stream) {
    const int tasks=Grouped?(tokens*s.top_k+tile-1)/tile+s.experts-1:(tokens+tile-1)/tile;
    const dim3 grid((rows+tile-1)/tile,tasks);
    if (o.precision==Q4WmmaPrecision::exact_weight_half)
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
    return (size_t(4*s.experts+3+s.tokens*s.top_k)*4+255)/256*256;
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
    buffers(b,o.status?4:3);device_check();
    if (o.tile!=Q4WmmaExpertTile::validated32)
        launch_tiled<false,false,false>(w,x,y,rows,cols,{n,1,1},{},o.tile,o.status,stream);
    else launch<false,false>(w,x,y,n,rows,cols,{n,1,1},{},o,stream);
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
    buffers(b,o.status && o.status!=workspace?5:4);device_check();
    const auto r=routes(workspace,s);
    if (routed) launch<true,true>(w,x,y,s.tokens,rows,cols,s,r,o,stream);
    else launch<true,false>(w,x,y,s.tokens,rows,cols,s,r,o,stream);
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
    buffers(b,3);device_check();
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
    buffers(b,status && status!=workspace?5:4);device_check();
    const auto r=routes(workspace,s);
    if (routed) {
        if (half) launch_tiled<true,true>(w,x,y,rows,cols,s,r,choice,status,stream);
        else launch_tiled<true,false>(w,x,y,rows,cols,s,r,choice,status,stream);
    } else {
        if (half) launch_tiled<false,true>(w,x,y,rows,cols,s,r,choice,status,stream);
        else launch_tiled<false,false>(w,x,y,rows,cols,s,r,choice,status,stream);
    }
}
} // namespace g4::gpu
