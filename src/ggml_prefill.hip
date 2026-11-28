#include "g4/ggml_prefill.hpp"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-backend-impl.h"
#include <map>
#include <algorithm>
#include <array>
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
__global__ void split_residuals(const float* x,float* first,float* second,size_t count,
                                const int32_t* ids,int32_t* doubled_ids,size_t id_count,
                                uint32_t* status){
    #pragma clang fp contract(off)
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<id_count){doubled_ids[i]=ids[i];doubled_ids[i+id_count]=ids[i];}
    if(i>=count)return;
    float v=x[i];
    for(int pass=0;pass<2;++pass){
        float a=fabsf(v);
        for(int d=16;d;d>>=1)a=fmaxf(a,__shfl_xor(a,d,32));
        if(!isfinite(v))atomicOr(status,4u);
        float r=0.f;
        if(a!=0.f){
            const float inv=127.f/a,d=__half2float(__float2half_rn(1.f/inv));
            const float q=roundf(v*inv);
            r=(v-d*q)*256.f;
        }
        (pass?second:first)[i]=r;v=r;
    }
}
__global__ void add_corrections(float* out,const float* first,const float* second,size_t count){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count){
        float v=out[i];v+=first[i]*(1.f/256.f);v+=second[i]*(1.f/65536.f);out[i]=v;
    }
}

// Finish both residual levels before scaling each expert. Each lane owns one
// output column and matches reference_fp16::combine's rounded product + separate
// add (FP contraction disabled on the reduction) bitwise.
__global__ void correct_reduce_down(const float* primary,const float* first,const float* second,
                                    const int32_t* ids,const float* scales,const float* routes,
                                    float* output) {
    constexpr int width=2816;
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    const size_t row=blockIdx.y;
    float sum=0.f;
    #pragma unroll
    for(int slot=0;slot<8;++slot){
        const size_t assignment=row*8+slot;
        const size_t i=assignment*width+col;
        float value=primary[i];
        value+=first[i]*(1.f/256.f);
        value+=second[i]*(1.f/65536.f);
        const int id=ids[assignment];
        const float scaled=(id>=0 && id<128)?__fmul_rn(value,scales[id]):NAN;
        sum=__fadd_rn(sum,__fmul_rn(scaled,routes[assignment]));
    }
    output[row*width+col]=sum;
}

// Ordered single-pass scale + combine matching scale_expert_outputs + reference_fp16::reduce.
__global__ void ordered_scale_reduce_down(const float* primary,const int32_t* ids,
                                          const float* scales,const float* routes,
                                          float* output) {
    constexpr int width=2816;
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    const size_t row=blockIdx.y;
    float sum=0.f;
    #pragma unroll
    for(int slot=0;slot<8;++slot){
        const size_t assignment=row*8+slot;
        const int id=ids[assignment];
        const float scaled=(id>=0 && id<128)?__fmul_rn(primary[assignment*width+col],scales[id]):NAN;
        sum=__fadd_rn(sum,__fmul_rn(scaled,routes[assignment]));
    }
    output[row*width+col]=sum;
}

// Fast shared-memory tiled Q4_0 FP32 kernels (dense + grouped experts) matching
// reference_fp16::projection bitwise on the GGML-bound stream without Q8 input
// quantization or additional VRAM allocation.
template<int BN, int Threads, bool AlignedX>
__global__ __launch_bounds__(Threads)
void ggml_ordered_q4_dense(const unsigned char* __restrict__ w,
                           const float* __restrict__ x,
                           float* __restrict__ out,
                           int tokens, int rows, int cols, uint32_t* status) {
    static_assert(BN * 4 == Threads);
    constexpr int BM = 64;
    constexpr int w_chunks = 256 / Threads;
    __shared__ alignas(16) float s_w[16][BM];
    __shared__ alignas(16) float s_x[16][BN + 4];
    const int tid = threadIdx.x;
    const int r_tid = tid & 15;
    const int n_tid = tid >> 4;
    const int row_base = int(blockIdx.x) * BM;
    const int tok_base = int(blockIdx.y) * BN;
    int panels = 32;
    while (panels * 16 > cols) panels >>= 1;
    const int first = rows <= 1024 ? 0 : (int(blockIdx.x) % panels) * 16;
    const int num_panels = cols >> 4;
    const int start_panel = first >> 4;
    const int blocks_per_row = cols >> 5;
    const int row_local = tid & 63;
    const int g_row = row_base + row_local;
    const unsigned char* row_w = g_row < rows ? (w + size_t(g_row) * blocks_per_row * 18) : nullptr;
    const int n_local = tid >> 2;
    const int j4 = tid & 3;
    const int g_tok_load = tok_base + n_local;
    const float* tok_x = g_tok_load < tokens ? (x + size_t(g_tok_load) * cols) : nullptr;

    float acc[4][4]{};
    for (int step = 0; step < num_panels; ++step) {
        int p = start_panel + step;
        if (p >= num_panels) p -= num_panels;
        const int col = p << 4;
        const int blk = p >> 1;
        const int shift = (p & 1) ? 4 : 0;

        if (row_w) {
            const unsigned char* block = row_w + size_t(blk) * 18;
            uint16_t sb = 0;
            __builtin_memcpy(&sb, block, 2);
            const float scale = __half2float(__ushort_as_half(sb));
            #pragma unroll
            for (int ci = 0; ci < w_chunks; ++ci) {
                const int chunk4 = (tid >> 6) * w_chunks + ci;
                uint32_t q = 0;
                __builtin_memcpy(&q, block + 2 + chunk4 * 4, 4);
                s_w[chunk4 * 4 + 0][row_local] = scale * float(int((q >> (0 + shift)) & 15u) - 8);
                s_w[chunk4 * 4 + 1][row_local] = scale * float(int((q >> (8 + shift)) & 15u) - 8);
                s_w[chunk4 * 4 + 2][row_local] = scale * float(int((q >> (16 + shift)) & 15u) - 8);
                s_w[chunk4 * 4 + 3][row_local] = scale * float(int((q >> (24 + shift)) & 15u) - 8);
            }
        } else {
            #pragma unroll
            for (int ci = 0; ci < w_chunks; ++ci) {
                const int chunk4 = (tid >> 6) * w_chunks + ci;
                s_w[chunk4 * 4 + 0][row_local] = 0.f;
                s_w[chunk4 * 4 + 1][row_local] = 0.f;
                s_w[chunk4 * 4 + 2][row_local] = 0.f;
                s_w[chunk4 * 4 + 3][row_local] = 0.f;
            }
        }

        float4 xv_load = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok_x) {
            const float* xp = tok_x + col + j4 * 4;
            if constexpr (AlignedX) xv_load = *reinterpret_cast<const float4*>(xp);
            else { xv_load.x = xp[0]; xv_load.y = xp[1]; xv_load.z = xp[2]; xv_load.w = xp[3]; }
        }
        s_x[j4 * 4 + 0][n_local] = xv_load.x;
        s_x[j4 * 4 + 1][n_local] = xv_load.y;
        s_x[j4 * 4 + 2][n_local] = xv_load.z;
        s_x[j4 * 4 + 3][n_local] = xv_load.w;

        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float4 wv = *reinterpret_cast<const float4*>(&s_w[j][r_tid * 4]);
            const float4 xv = *reinterpret_cast<const float4*>(&s_x[j][n_tid * 4]);
            acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.y, wv.x, acc[0][1]);
            acc[0][2] = fmaf(xv.z, wv.x, acc[0][2]); acc[0][3] = fmaf(xv.w, wv.x, acc[0][3]);
            acc[1][0] = fmaf(xv.x, wv.y, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
            acc[1][2] = fmaf(xv.z, wv.y, acc[1][2]); acc[1][3] = fmaf(xv.w, wv.y, acc[1][3]);
            acc[2][0] = fmaf(xv.x, wv.z, acc[2][0]); acc[2][1] = fmaf(xv.y, wv.z, acc[2][1]);
            acc[2][2] = fmaf(xv.z, wv.z, acc[2][2]); acc[2][3] = fmaf(xv.w, wv.z, acc[2][3]);
            acc[3][0] = fmaf(xv.x, wv.w, acc[3][0]); acc[3][1] = fmaf(xv.y, wv.w, acc[3][1]);
            acc[3][2] = fmaf(xv.z, wv.w, acc[3][2]); acc[3][3] = fmaf(xv.w, wv.w, acc[3][3]);
        }
        __syncthreads();
    }

    bool bad = false;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int g_tok = tok_base + n_tid * 4 + c;
        if (g_tok < tokens) {
            float* dst = out + size_t(g_tok) * rows + row_base + r_tid * 4;
            const float v0 = acc[0][c], v1 = acc[1][c], v2 = acc[2][c], v3 = acc[3][c];
            if (row_base + r_tid * 4 + 3 < rows) {
                if (status) bad |= !isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3);
                if ((uintptr_t(dst) & 15) == 0)
                    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                else { dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3; }
            } else {
                const float vals[4] = {v0, v1, v2, v3};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (row_base + r_tid * 4 + r < rows) {
                        if (status) bad |= !isfinite(vals[r]);
                        dst[r] = vals[r];
                    }
                }
            }
        }
    }
    if (status && __any(bad) && (tid & 31) == 0) atomicOr(status, 2u);
}

template<int BN, int TN, bool AlignedX>
__global__ __launch_bounds__(128)
void ggml_ordered_q4_bk32(const unsigned char* __restrict__ w,
                          const float* __restrict__ x,
                          float* __restrict__ out,
                          int tokens, int rows, int cols, uint32_t* status) {
    static_assert((BN == 128 && TN == 8) || (BN == 64 && TN == 4));
    constexpr int BM = 64;
    __shared__ alignas(16) float s_w[32][BM];
    __shared__ alignas(16) float s_x[32][BN];

    const int tid = threadIdx.x;
    const int r_tid = tid & 7;
    const int n_tid = tid >> 3;
    const int row_base = int(blockIdx.x) * BM;
    const int tok_base = int(blockIdx.y) * BN;

    int panels = 32;
    while (panels * 16 > cols) panels >>= 1;
    const int first = rows <= 1024 ? 0 : (int(blockIdx.x) % panels) * 16;
    const int start_panel = first >> 4;
    const int blocks_per_row = cols >> 5;

    const int row_local = tid & 63;
    const int half = tid >> 6;
    const int g_row = row_base + row_local;
    const unsigned char* row_w = g_row < rows ? (w + size_t(g_row) * blocks_per_row * 18) : nullptr;
    const int x_n0 = tid >> 3;
    const int x_j4 = tid & 7;

    float acc[8][TN]{};

    auto run_half_panel = [&](int panel) {
        const int col = panel << 4;
        const int blk = panel >> 1;
        const int shift = (panel & 1) ? 4 : 0;
        if (row_w) {
            const unsigned char* block = row_w + size_t(blk) * 18;
            uint16_t sb = 0;
            __builtin_memcpy(&sb, block, 2);
            const float scale = __half2float(__ushort_as_half(sb));
            uint32_t q0 = 0, q1 = 0;
            __builtin_memcpy(&q0, block + 2 + half * 8, 4);
            __builtin_memcpy(&q1, block + 6 + half * 8, 4);
            const int j0 = half * 8;
            s_w[j0 + 0][row_local] = scale * float(int((q0 >> (0 + shift)) & 15u) - 8);
            s_w[j0 + 1][row_local] = scale * float(int((q0 >> (8 + shift)) & 15u) - 8);
            s_w[j0 + 2][row_local] = scale * float(int((q0 >> (16 + shift)) & 15u) - 8);
            s_w[j0 + 3][row_local] = scale * float(int((q0 >> (24 + shift)) & 15u) - 8);
            s_w[j0 + 4][row_local] = scale * float(int((q1 >> (0 + shift)) & 15u) - 8);
            s_w[j0 + 5][row_local] = scale * float(int((q1 >> (8 + shift)) & 15u) - 8);
            s_w[j0 + 6][row_local] = scale * float(int((q1 >> (16 + shift)) & 15u) - 8);
            s_w[j0 + 7][row_local] = scale * float(int((q1 >> (24 + shift)) & 15u) - 8);
        } else {
            const int j0 = half * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_w[j0 + k][row_local] = 0.f;
        }
        const int hx_n0 = tid >> 2;
        const int hx_j4 = tid & 3;
        #pragma unroll
        for (int ni = 0; ni < BN / 32; ++ni) {
            const int n_local = hx_n0 + ni * 32;
            const int n_swz = n_local ^ (hx_j4 << 2);
            const int g_tok = tok_base + n_local;
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (g_tok < tokens) {
                const float* xp = x + size_t(g_tok) * cols + col + hx_j4 * 4;
                if constexpr (AlignedX) xv = *reinterpret_cast<const float4*>(xp);
                else { xv.x = xp[0]; xv.y = xp[1]; xv.z = xp[2]; xv.w = xp[3]; }
            }
            s_x[hx_j4 * 4 + 0][n_swz] = xv.x;
            s_x[hx_j4 * 4 + 1][n_swz] = xv.y;
            s_x[hx_j4 * 4 + 2][n_swz] = xv.z;
            s_x[hx_j4 * 4 + 3][n_swz] = xv.w;
        }
        __syncthreads();
        #pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            const int j_swz = (j >> 2) << 2;
            const float4 w0 = *reinterpret_cast<const float4*>(&s_w[j][r_tid * 8]);
            const float4 w1 = *reinterpret_cast<const float4*>(&s_w[j][r_tid * 8 + 4]);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float4 x0 = *reinterpret_cast<const float4*>(&s_x[j][(n_tid * TN) ^ j_swz]);
            if constexpr (TN == 8) {
                const float4 x1 = *reinterpret_cast<const float4*>(&s_x[j][(n_tid * 8 + 4) ^ j_swz]);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc[r][c] = fmaf(xv[c], wv[r], acc[r][c]);
                }
            } else {
                const float xv[4] = {x0.x, x0.y, x0.z, x0.w};
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(xv[c], wv[r], acc[r][c]);
                }
            }
        }
        __syncthreads();
    };

    const bool odd_start = (start_panel & 1) != 0;
    if (odd_start) run_half_panel(start_panel);

    const int full_blocks = odd_start ? (blocks_per_row - 1) : blocks_per_row;
    int first_blk = (start_panel >> 1) + (odd_start ? 1 : 0);
    if (first_blk >= blocks_per_row) first_blk -= blocks_per_row;

    for (int s = 0; s < full_blocks; ++s) {
        int blk = first_blk + s;
        if (blk >= blocks_per_row) blk -= blocks_per_row;
        const int col = blk << 5;

        if (row_w) {
            const unsigned char* block = row_w + size_t(blk) * 18;
            uint16_t sb = 0;
            __builtin_memcpy(&sb, block, 2);
            const float scale = __half2float(__ushort_as_half(sb));
            uint32_t q0 = 0, q1 = 0;
            __builtin_memcpy(&q0, block + 2 + half * 8, 4);
            __builtin_memcpy(&q1, block + 6 + half * 8, 4);
            const int j0 = half * 8;
            s_w[j0 + 0][row_local] = scale * float(int((q0 >> 0) & 15u) - 8);
            s_w[j0 + 1][row_local] = scale * float(int((q0 >> 8) & 15u) - 8);
            s_w[j0 + 2][row_local] = scale * float(int((q0 >> 16) & 15u) - 8);
            s_w[j0 + 3][row_local] = scale * float(int((q0 >> 24) & 15u) - 8);
            s_w[j0 + 4][row_local] = scale * float(int((q1 >> 0) & 15u) - 8);
            s_w[j0 + 5][row_local] = scale * float(int((q1 >> 8) & 15u) - 8);
            s_w[j0 + 6][row_local] = scale * float(int((q1 >> 16) & 15u) - 8);
            s_w[j0 + 7][row_local] = scale * float(int((q1 >> 24) & 15u) - 8);
            s_w[16 + j0 + 0][row_local] = scale * float(int((q0 >> 4) & 15u) - 8);
            s_w[16 + j0 + 1][row_local] = scale * float(int((q0 >> 12) & 15u) - 8);
            s_w[16 + j0 + 2][row_local] = scale * float(int((q0 >> 20) & 15u) - 8);
            s_w[16 + j0 + 3][row_local] = scale * float(int((q0 >> 28) & 15u) - 8);
            s_w[16 + j0 + 4][row_local] = scale * float(int((q1 >> 4) & 15u) - 8);
            s_w[16 + j0 + 5][row_local] = scale * float(int((q1 >> 12) & 15u) - 8);
            s_w[16 + j0 + 6][row_local] = scale * float(int((q1 >> 20) & 15u) - 8);
            s_w[16 + j0 + 7][row_local] = scale * float(int((q1 >> 28) & 15u) - 8);
        } else {
            const int j0 = half * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_w[j0 + k][row_local] = 0.f;
                s_w[16 + j0 + k][row_local] = 0.f;
            }
        }

        #pragma unroll
        for (int ni = 0; ni < BN / 16; ++ni) {
            const int n_local = x_n0 + ni * 16;
            const int n_swz = n_local ^ (x_j4 << 2);
            const int g_tok = tok_base + n_local;
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (g_tok < tokens) {
                const float* xp = x + size_t(g_tok) * cols + col + x_j4 * 4;
                if constexpr (AlignedX) xv = *reinterpret_cast<const float4*>(xp);
                else { xv.x = xp[0]; xv.y = xp[1]; xv.z = xp[2]; xv.w = xp[3]; }
            }
            s_x[x_j4 * 4 + 0][n_swz] = xv.x;
            s_x[x_j4 * 4 + 1][n_swz] = xv.y;
            s_x[x_j4 * 4 + 2][n_swz] = xv.z;
            s_x[x_j4 * 4 + 3][n_swz] = xv.w;
        }

        __syncthreads();
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const int j_swz = (j >> 2) << 2;
            const float4 w0 = *reinterpret_cast<const float4*>(&s_w[j][r_tid * 8]);
            const float4 w1 = *reinterpret_cast<const float4*>(&s_w[j][r_tid * 8 + 4]);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float4 x0 = *reinterpret_cast<const float4*>(&s_x[j][(n_tid * TN) ^ j_swz]);
            if constexpr (TN == 8) {
                const float4 x1 = *reinterpret_cast<const float4*>(&s_x[j][(n_tid * 8 + 4) ^ j_swz]);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc[r][c] = fmaf(xv[c], wv[r], acc[r][c]);
                }
            } else {
                const float xv[4] = {x0.x, x0.y, x0.z, x0.w};
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(xv[c], wv[r], acc[r][c]);
                }
            }
        }
        __syncthreads();
    }

    if (odd_start) run_half_panel(start_panel - 1);

    bool bad = false;
    #pragma unroll
    for (int c = 0; c < TN; ++c) {
        const int g_tok = tok_base + n_tid * TN + c;
        if (g_tok < tokens) {
            float* dst = out + size_t(g_tok) * rows + row_base + r_tid * 8;
            if (row_base + r_tid * 8 + 7 < rows) {
                if (status) {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) bad |= !isfinite(acc[r][c]);
                }
                if ((uintptr_t(dst) & 15) == 0) {
                    *reinterpret_cast<float4*>(dst) = make_float4(acc[0][c], acc[1][c], acc[2][c], acc[3][c]);
                    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4][c], acc[5][c], acc[6][c], acc[7][c]);
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) dst[r] = acc[r][c];
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (row_base + r_tid * 8 + r < rows) {
                        if (status) bad |= !isfinite(acc[r][c]);
                        dst[r] = acc[r][c];
                    }
                }
            }
        }
    }
    if (status && __any(bad) && (tid & 31) == 0) atomicOr(status, 2u);
}

__global__ __launch_bounds__(64)
void ggml_ordered_q4_single(const unsigned char* __restrict__ w,
                            const float* __restrict__ x,
                            float* __restrict__ out,
                            int rows, int cols, uint32_t* status) {
    const int row = int(blockIdx.x) * 64 + int(threadIdx.x);
    if (row >= rows) return;
    int panels = 32;
    while (panels * 16 > cols) panels >>= 1;
    const int first = rows <= 1024 ? 0 : (int(blockIdx.x) % panels) * 16;
    const int blocks_per_row = cols >> 5;
    const unsigned char* row_w = w + size_t(row) * blocks_per_row * 18;
    float sum = 0.f;
    for (int pass = 0; pass < 2; ++pass) {
        const int begin = pass ? 0 : first;
        const int end = pass ? first : cols;
        for (int col = begin; col < end; col += 16) {
            const unsigned char* block = row_w + size_t(col >> 5) * 18;
            uint16_t sb = 0;
            __builtin_memcpy(&sb, block, 2);
            const float scale = __half2float(__ushort_as_half(sb));
            const int shift = (col & 16) ? 4 : 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int nibble = (block[2 + j] >> shift) & 15;
                sum = fmaf(x[col + j], scale * float(nibble - 8), sum);
            }
        }
    }
    if (status && !isfinite(sum)) atomicOr(status, 2u);
    out[row] = sum;
}

struct GgmlOrderedRoutes {
    uint32_t* status;
    int *counts, *offsets, *tiles, *cursors, *assignments;
};

GgmlOrderedRoutes ggml_ordered_routes(void* workspace, int experts) {
    auto* p = static_cast<int*>(workspace);
    GgmlOrderedRoutes r{};
    r.status = reinterpret_cast<uint32_t*>(p++);
    r.counts = p; p += experts + 1;
    r.offsets = p; p += experts + 2;
    r.tiles = p; p += experts + 2;
    r.cursors = p; p += experts + 1;
    r.assignments = p;
    return r;
}

__global__ void ggml_ordered_hist(const int32_t* ids, GgmlOrderedRoutes r,
                                  int assignments, int experts, uint32_t* extra) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= assignments) return;
    const int e = ids[i];
    if (e < 0 || e >= experts) {
        atomicOr(r.status, 1u);
        if (extra && extra != r.status) atomicOr(extra, 1u);
        atomicAdd(r.counts + experts, 1);
    } else {
        atomicAdd(r.counts + e, 1);
    }
}

__global__ void ggml_ordered_prefix(GgmlOrderedRoutes r, int experts) {
    if (threadIdx.x) return;
    int n = 0, t = 0;
    for (int e = 0; e <= experts; ++e) {
        r.offsets[e] = n;
        r.tiles[e] = t;
        n += r.counts[e];
        t += (r.counts[e] + 31) / 32;
        r.cursors[e] = 0;
    }
    r.offsets[experts + 1] = n;
    r.tiles[experts + 1] = t;
}

__global__ void ggml_ordered_scatter(const int32_t* ids, GgmlOrderedRoutes r,
                                     int assignments, int experts) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= assignments) return;
    const int e = ids[i];
    const int bucket = (e >= 0 && e < experts) ? e : experts;
    r.assignments[r.offsets[bucket] + atomicAdd(r.cursors + bucket, 1)] = i;
}

template<bool PerSlot, bool AlignedX>
__global__ __launch_bounds__(128, 4)
void ggml_ordered_q4_grouped(const unsigned char* __restrict__ w,
                             const float* __restrict__ x,
                             float* __restrict__ out,
                             int rows, int cols, int experts,
                             GgmlOrderedRoutes route, uint32_t* status) {
    constexpr int BM = 64, BN = 32, Stride = 20;
    __shared__ alignas(16) float s_w[2][BM][Stride];
    __shared__ alignas(16) float s_x[2][BN][Stride];
    __shared__ int s_assign[BN];
    __shared__ const float* s_in[BN];

    const int task = int(blockIdx.y);
    if (task >= route.tiles[experts + 1]) return;
    int lo = 0, hi = experts + 1;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (route.tiles[mid] <= task) lo = mid;
        else hi = mid;
    }
    const int expert = lo;
    const int first_a = (task - route.tiles[expert]) * BN;
    const int count = route.counts[expert];
    const int active = count - first_a < BN ? (count - first_a) : BN;
    const int tid = threadIdx.x;
    const int row_base = int(blockIdx.x) * BM;
    const int r_tid = tid & 15;
    const int n_tid = tid >> 4;

    if (tid < BN) {
        const int a = (tid < active) ? route.assignments[route.offsets[expert] + first_a + tid] : -1;
        s_assign[tid] = a;
        s_in[tid] = (a >= 0 && expert < experts) ? (x + size_t(PerSlot ? a : (a >> 3)) * cols) : nullptr;
    }
    __syncthreads();

    if (expert == experts) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int a = s_assign[n_tid * 4 + c];
            if (a >= 0) {
                float* row_out = out + size_t(a) * rows + row_base;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (row_base + r_tid + r * 16 < rows) row_out[r_tid + r * 16] = NAN;
            }
        }
        return;
    }

    int panels = 32;
    while (panels * 16 > cols) panels >>= 1;
    const int first = rows <= 1024 ? 0 : (int(blockIdx.x) % panels) * 16;
    const int num_panels = cols >> 4;
    const int start_panel = first >> 4;
    const int blocks_per_row = cols >> 5;

    const int w_row_local = tid & 63;
    const int w_half = tid >> 6;
    const int g_row = row_base + w_row_local;
    const unsigned char* row_w = g_row < rows
        ? (w + (size_t(expert) * rows + g_row) * blocks_per_row * 18) : nullptr;

    const int x_n0 = tid >> 2;
    const int x_j4 = tid & 3;
    const float* tok_x = s_in[x_n0] ? (s_in[x_n0] + x_j4 * 4) : nullptr;
    const bool wave_active = (n_tid * 4 < active);

    int cached_blk = -1;
    float cached_scale = 0.f;
    uint32_t cached_q0 = 0, cached_q1 = 0;

    auto fetch_w = [&](int blk) {
        if (blk != cached_blk) {
            cached_blk = blk;
            if (row_w) {
                const unsigned char* block = row_w + size_t(blk) * 18;
                uint16_t sb = 0;
                __builtin_memcpy(&sb, block, 2);
                cached_scale = __half2float(__ushort_as_half(sb));
                __builtin_memcpy(&cached_q0, block + 2 + w_half * 8, 4);
                __builtin_memcpy(&cached_q1, block + 6 + w_half * 8, 4);
            } else {
                cached_scale = 0.f; cached_q0 = 0; cached_q1 = 0;
            }
        }
    };
    auto unpack_w_to_lds = [&](int buf, int shift) {
        if (row_w) {
            const float sc = cached_scale;
            const uint32_t q0 = cached_q0, q1 = cached_q1;
            const float4 v0 = make_float4(
                sc * float(int((q0 >> (0 + shift)) & 15u) - 8),
                sc * float(int((q0 >> (8 + shift)) & 15u) - 8),
                sc * float(int((q0 >> (16 + shift)) & 15u) - 8),
                sc * float(int((q0 >> (24 + shift)) & 15u) - 8));
            const float4 v1 = make_float4(
                sc * float(int((q1 >> (0 + shift)) & 15u) - 8),
                sc * float(int((q1 >> (8 + shift)) & 15u) - 8),
                sc * float(int((q1 >> (16 + shift)) & 15u) - 8),
                sc * float(int((q1 >> (24 + shift)) & 15u) - 8));
            *reinterpret_cast<float4*>(&s_w[buf][w_row_local][w_half * 8]) = v0;
            *reinterpret_cast<float4*>(&s_w[buf][w_row_local][w_half * 8 + 4]) = v1;
        } else {
            const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(&s_w[buf][w_row_local][w_half * 8]) = z;
            *reinterpret_cast<float4*>(&s_w[buf][w_row_local][w_half * 8 + 4]) = z;
        }
    };
    auto load_x_reg = [&](int col) -> float4 {
        if (!tok_x) return make_float4(0.f, 0.f, 0.f, 0.f);
        const float* p = tok_x + col;
        if constexpr (AlignedX) return *reinterpret_cast<const float4*>(p);
        return make_float4(p[0], p[1], p[2], p[3]);
    };

    {
        const int p0 = start_panel;
        fetch_w(p0 >> 1);
        const float4 xv = load_x_reg(p0 << 4);
        unpack_w_to_lds(0, (p0 & 1) ? 4 : 0);
        *reinterpret_cast<float4*>(&s_x[0][x_n0][x_j4 * 4]) = xv;
    }
    __syncthreads();

    float acc[4][4]{};

    for (int step = 0; step < num_panels; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        float4 pref_x{};
        int nxt_shift = 0;
        const bool has_next = (step + 1 < num_panels);
        if (has_next) {
            int p_nxt = start_panel + step + 1;
            if (p_nxt >= num_panels) p_nxt -= num_panels;
            fetch_w(p_nxt >> 1);
            pref_x = load_x_reg(p_nxt << 4);
            nxt_shift = (p_nxt & 1) ? 4 : 0;
        }

        if (wave_active) {
            #pragma unroll
            for (int j0 = 0; j0 < 16; j0 += 4) {
                const float4 w0 = *reinterpret_cast<const float4*>(&s_w[cur][r_tid][j0]);
                const float4 w1 = *reinterpret_cast<const float4*>(&s_w[cur][r_tid + 16][j0]);
                const float4 w2 = *reinterpret_cast<const float4*>(&s_w[cur][r_tid + 32][j0]);
                const float4 w3 = *reinterpret_cast<const float4*>(&s_w[cur][r_tid + 48][j0]);
                const float4 x0 = *reinterpret_cast<const float4*>(&s_x[cur][n_tid * 4 + 0][j0]);
                const float4 x1 = *reinterpret_cast<const float4*>(&s_x[cur][n_tid * 4 + 1][j0]);
                const float4 x2 = *reinterpret_cast<const float4*>(&s_x[cur][n_tid * 4 + 2][j0]);
                const float4 x3 = *reinterpret_cast<const float4*>(&s_x[cur][n_tid * 4 + 3][j0]);

                acc[0][0] = fmaf(x0.x, w0.x, acc[0][0]); acc[0][1] = fmaf(x1.x, w0.x, acc[0][1]);
                acc[0][2] = fmaf(x2.x, w0.x, acc[0][2]); acc[0][3] = fmaf(x3.x, w0.x, acc[0][3]);
                acc[1][0] = fmaf(x0.x, w1.x, acc[1][0]); acc[1][1] = fmaf(x1.x, w1.x, acc[1][1]);
                acc[1][2] = fmaf(x2.x, w1.x, acc[1][2]); acc[1][3] = fmaf(x3.x, w1.x, acc[1][3]);
                acc[2][0] = fmaf(x0.x, w2.x, acc[2][0]); acc[2][1] = fmaf(x1.x, w2.x, acc[2][1]);
                acc[2][2] = fmaf(x2.x, w2.x, acc[2][2]); acc[2][3] = fmaf(x3.x, w2.x, acc[2][3]);
                acc[3][0] = fmaf(x0.x, w3.x, acc[3][0]); acc[3][1] = fmaf(x1.x, w3.x, acc[3][1]);
                acc[3][2] = fmaf(x2.x, w3.x, acc[3][2]); acc[3][3] = fmaf(x3.x, w3.x, acc[3][3]);

                acc[0][0] = fmaf(x0.y, w0.y, acc[0][0]); acc[0][1] = fmaf(x1.y, w0.y, acc[0][1]);
                acc[0][2] = fmaf(x2.y, w0.y, acc[0][2]); acc[0][3] = fmaf(x3.y, w0.y, acc[0][3]);
                acc[1][0] = fmaf(x0.y, w1.y, acc[1][0]); acc[1][1] = fmaf(x1.y, w1.y, acc[1][1]);
                acc[1][2] = fmaf(x2.y, w1.y, acc[1][2]); acc[1][3] = fmaf(x3.y, w1.y, acc[1][3]);
                acc[2][0] = fmaf(x0.y, w2.y, acc[2][0]); acc[2][1] = fmaf(x1.y, w2.y, acc[2][1]);
                acc[2][2] = fmaf(x2.y, w2.y, acc[2][2]); acc[2][3] = fmaf(x3.y, w2.y, acc[2][3]);
                acc[3][0] = fmaf(x0.y, w3.y, acc[3][0]); acc[3][1] = fmaf(x1.y, w3.y, acc[3][1]);
                acc[3][2] = fmaf(x2.y, w3.y, acc[3][2]); acc[3][3] = fmaf(x3.y, w3.y, acc[3][3]);

                acc[0][0] = fmaf(x0.z, w0.z, acc[0][0]); acc[0][1] = fmaf(x1.z, w0.z, acc[0][1]);
                acc[0][2] = fmaf(x2.z, w0.z, acc[0][2]); acc[0][3] = fmaf(x3.z, w0.z, acc[0][3]);
                acc[1][0] = fmaf(x0.z, w1.z, acc[1][0]); acc[1][1] = fmaf(x1.z, w1.z, acc[1][1]);
                acc[1][2] = fmaf(x2.z, w1.z, acc[1][2]); acc[1][3] = fmaf(x3.z, w1.z, acc[1][3]);
                acc[2][0] = fmaf(x0.z, w2.z, acc[2][0]); acc[2][1] = fmaf(x1.z, w2.z, acc[2][1]);
                acc[2][2] = fmaf(x2.z, w2.z, acc[2][2]); acc[2][3] = fmaf(x3.z, w2.z, acc[2][3]);
                acc[3][0] = fmaf(x0.z, w3.z, acc[3][0]); acc[3][1] = fmaf(x1.z, w3.z, acc[3][1]);
                acc[3][2] = fmaf(x2.z, w3.z, acc[3][2]); acc[3][3] = fmaf(x3.z, w3.z, acc[3][3]);

                acc[0][0] = fmaf(x0.w, w0.w, acc[0][0]); acc[0][1] = fmaf(x1.w, w0.w, acc[0][1]);
                acc[0][2] = fmaf(x2.w, w0.w, acc[0][2]); acc[0][3] = fmaf(x3.w, w0.w, acc[0][3]);
                acc[1][0] = fmaf(x0.w, w1.w, acc[1][0]); acc[1][1] = fmaf(x1.w, w1.w, acc[1][1]);
                acc[1][2] = fmaf(x2.w, w1.w, acc[1][2]); acc[1][3] = fmaf(x3.w, w1.w, acc[1][3]);
                acc[2][0] = fmaf(x0.w, w2.w, acc[2][0]); acc[2][1] = fmaf(x1.w, w2.w, acc[2][1]);
                acc[2][2] = fmaf(x2.w, w2.w, acc[2][2]); acc[2][3] = fmaf(x3.w, w2.w, acc[2][3]);
                acc[3][0] = fmaf(x0.w, w3.w, acc[3][0]); acc[3][1] = fmaf(x1.w, w3.w, acc[3][1]);
                acc[3][2] = fmaf(x2.w, w3.w, acc[3][2]); acc[3][3] = fmaf(x3.w, w3.w, acc[3][3]);
            }
        }

        if (has_next) {
            unpack_w_to_lds(nxt, nxt_shift);
            *reinterpret_cast<float4*>(&s_x[nxt][x_n0][x_j4 * 4]) = pref_x;
            __syncthreads();
        }
    }

    bool bad = false;
    if (wave_active) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int a = s_assign[n_tid * 4 + c];
            if (a >= 0) {
                float* row_out = out + size_t(a) * rows + row_base;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rr = r_tid + r * 16;
                    if (row_base + rr < rows) {
                        const float val = acc[r][c];
                        if (status) bad |= !isfinite(val);
                        row_out[rr] = val;
                    }
                }
            }
        }
    }
    if (status && __any(bad) && (tid & 31) == 0) atomicOr(status, 2u);
}

void launch_ggml_ordered_dense(const void* w, const float* x, float* y,
                               int n, int m, int k, uint32_t* status, hipStream_t stream) {
    const auto* wb = static_cast<const unsigned char*>(w);
    const int row_blocks = (m + 63) / 64;
    if (n == 1) {
        ggml_ordered_q4_single<<<row_blocks, 64, 0, stream>>>(wb, x, y, m, k, status);
    } else {
        const bool aligned_x = (uintptr_t(x) & 15) == 0;
        if (n >= 96 && m >= 2048) {
            const dim3 grid(row_blocks, (n + 127) / 128);
            if (aligned_x) ggml_ordered_q4_bk32<128, 8, true><<<grid, 128, 0, stream>>>(wb, x, y, n, m, k, status);
            else ggml_ordered_q4_bk32<128, 8, false><<<grid, 128, 0, stream>>>(wb, x, y, n, m, k, status);
        } else if (n >= 48) {
            const dim3 grid(row_blocks, (n + 63) / 64);
            if (aligned_x) ggml_ordered_q4_bk32<64, 4, true><<<grid, 128, 0, stream>>>(wb, x, y, n, m, k, status);
            else ggml_ordered_q4_bk32<64, 4, false><<<grid, 128, 0, stream>>>(wb, x, y, n, m, k, status);
        } else if (n >= 17) {
            const dim3 grid(row_blocks, (n + 31) / 32);
            if (aligned_x) ggml_ordered_q4_dense<32, 128, true><<<grid, 128, 0, stream>>>(wb, x, y, n, m, k, status);
            else ggml_ordered_q4_dense<32, 128, false><<<grid, 128, 0, stream>>>(wb, x, y, n, m, k, status);
        } else {
            const dim3 grid(row_blocks, (n + 15) / 16);
            if (aligned_x) ggml_ordered_q4_dense<16, 64, true><<<grid, 64, 0, stream>>>(wb, x, y, n, m, k, status);
            else ggml_ordered_q4_dense<16, 64, false><<<grid, 64, 0, stream>>>(wb, x, y, n, m, k, status);
        }
    }
    check(hipGetLastError());
}

struct DenseMmqPlan {
    int width=0;
    size_t padding=0;
};

// Adapted from ggml-cuda/mmq.cu at llama.cpp 054a1babf3f57074b0f63f415fc34bdf13435a64
// (MIT, third_party/ggml/LICENSE). Keep the per-projection accumulation order.
DenseMmqPlan dense_mmq_plan(int tokens,int rows,int cc,size_t shared_bytes){
    const bool fallback=ggml_cuda_mmq_needs_fallback(rows);
    DenseMmqPlan plan;
    int best=INT_MAX;
    for(int width=8;width<=128&&best>1;width+=8){
        const auto config=ggml_cuda_mmq_get_config(GGML_TYPE_Q4_0,width,fallback,cc,GGML_PREC_Q8);
        if(config.type==GGML_TYPE_COUNT||mmq_get_nbytes_shared(config,cc)>shared_bytes)continue;
        const int tiles=(tokens+config.J-1)/config.J;
        if(tiles<best){
            best=tiles;
            plan={width,GGML_PAD(width*sizeof(block_q8_1_mmq),config.nthreads*sizeof(int))};
        }
    }
    if(!plan.width)throw std::runtime_error("ggml prefill has no dense MMQ plan");
    return plan;
}

struct SharedDenseMmq {
    ggml_backend_cuda_context& ctx;
    hipStream_t stream;
    std::array<DenseMmqPlan,3> plans{};
    ggml_cuda_pool_alloc<char> quantized;
    int tokens,cols,padded_cols;
    size_t quantized_bytes;

    SharedDenseMmq(ggml_backend_cuda_context& context,const GgmlDenseProjection* projections,
                   int count,int n,int k):ctx(context),stream(ctx.stream()),quantized(ctx.pool()),
                   tokens(n),cols(k),padded_cols(GGML_PAD(k,MATRIX_ROW_PADDING)),
                   quantized_bytes(size_t(n)*padded_cols*sizeof(block_q8_1_mmq)/QK8_1_MMQ){
        const auto& device=ggml_cuda_info().devices[ggml_cuda_get_device()];
        size_t padding=0;
        for(int p=0;p<count;++p){
            if(p&&projections[p].rows==projections[0].rows)plans[p]=plans[0];
            else plans[p]=dense_mmq_plan(n,projections[p].rows,device.cc,device.smpbo);
            padding=std::max(padding,plans[p].padding);
        }
        quantized.alloc(quantized_bytes+padding);
    }
    void prepare(const float* input){
        quantize_mmq_q8_1_cuda(input,nullptr,quantized.ptr,GGML_TYPE_Q4_0,cols,cols,
                               int64_t(tokens)*cols,int64_t(tokens)*cols,padded_cols,tokens,1,1,stream);
        check(hipGetLastError());
    }
    void project(int index,const GgmlDenseProjection& p,float* output){
        const int64_t stride_x=cols/QK4_0;
        const int64_t stride_y=quantized_bytes/sizeof(int);
        const int64_t stride_dst=int64_t(tokens)*p.rows;
        const int width=plans[index].width;
        const mmq_args args={
            static_cast<const char*>(p.weights),GGML_TYPE_Q4_0,
            reinterpret_cast<const int*>(quantized.ptr),nullptr,nullptr,output,nullptr,
            cols,p.rows,tokens,stride_x,tokens,p.rows,
            1,1,stride_x*p.rows,stride_y,stride_dst,
            1,1,stride_x*p.rows,stride_y,stride_dst,
            (tokens+width-1)/width,width};
        mul_mat_q_case<GGML_TYPE_Q4_0,GGML_PREC_Q8>(ctx,args,stream);
    }
};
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
    hipStream_t bind(hipStream_t stream){
        // ggml reserves nullptr to request a new stream.
        if(!stream){
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
            stream=hipStreamPerThread;
#else
            stream=hipStreamLegacy;
#endif
        }
        if(bound_set&&bound!=stream)throw std::invalid_argument("ggml prefill stream changed");
        bound=stream;bound_set=true;ctx->streams[ctx->device][0]=stream;
        return stream;
    }
};
GgmlPrefill::GgmlPrefill():impl_(std::make_unique<Impl>()){}
GgmlPrefill::~GgmlPrefill()=default;
void GgmlPrefill::project(const void* w,const float* x,float* y,int n,int m,int k,
                         const int32_t* ids,int experts,bool per_input,int passes,
                         uint32_t* status,hipStream_t stream){
    project_impl(w,x,y,n,m,k,ids,experts,per_input,passes,status,stream,nullptr);
}
void GgmlPrefill::project_down_reduced(const void* w,const float* x,float* primary,int n,
        const int32_t* ids,const float* scales,const float* routes,float* output,
        uint32_t* status,hipStream_t stream){
    if(!ids||!scales||!routes||!output)throw std::invalid_argument("ggml reduced projection pointers");
    const Reduction reduction{scales,routes,output};
    project_impl(w,x,primary,n,2816,704,ids,128,true,3,status,stream,&reduction);
}
void GgmlPrefill::project_impl(const void* w,const float* x,float* y,int n,int m,int k,
        const int32_t* ids,int experts,bool per_input,int passes,
        uint32_t* status,hipStream_t stream,const Reduction* reduction){
    if(!w||!x||!y||!status||n<1||n>1024||m<1||m>8192||k<1||k>8192||k%32||
       experts<1||experts>128||passes<1||passes>3)
        throw std::invalid_argument("ggml prefill shape or pointers");
    // Dense MMQ has one input channel and cannot broadcast multiple weight experts.
    if(!ids&&experts!=1)throw std::invalid_argument("ggml prefill dense expert count");
    auto& a=*impl_;
    stream=a.bind(stream);
    auto wt=tensor(GGML_TYPE_Q4_0,const_cast<void*>(w),k,m,experts);wt.buffer=&a.marker;
    auto xt=ids?tensor(GGML_TYPE_F32,const_cast<float*>(x),k,per_input?8:1,n):
        tensor(GGML_TYPE_F32,const_cast<float*>(x),k,n);
    auto yt=ids?tensor(GGML_TYPE_F32,y,m,8,n):tensor(GGML_TYPE_F32,y,m,n);
    auto it=tensor(GGML_TYPE_I32,const_cast<int32_t*>(ids),8,n);
    yt.op=ids?GGML_OP_MUL_MAT_ID:GGML_OP_MUL_MAT;
    const size_t input_count=size_t(n)*k*(ids&&per_input?8:1),output_count=size_t(n)*m*(ids?8:1);
    auto finish_corrections=[&](float* primary,const float* first,const float* second,int begin,int count){
        if(reduction){
            const auto offset=size_t(begin)*8;
            correct_reduce_down<<<dim3(2816/256,count),256,0,stream>>>(
                primary,first,second,ids+offset,reduction->scales,reduction->routes+offset,
                reduction->output+size_t(begin)*2816);
        }else{
            const size_t size=size_t(count)*m*(ids?8:1);
            add_corrections<<<(size+255)/256,256,0,stream>>>(primary,first,second,size);
        }
    };
    const size_t residual_limit=(64ull<<20)/4;
    if(n>512){
        // Keep the primary projection aggregated and tile corrections in the
        // existing scratch arena, preserving both residual and addition order.
        const size_t in_stride=size_t(k)*(ids&&per_input?8:1);
        const size_t out_stride=size_t(m)*(ids?8:1);
        const size_t bytes_per_token=2*(in_stride+out_stride)*sizeof(float)+(ids?16*sizeof(int32_t):0);
        int tile=1;
        while(tile<1024 && size_t(2*tile)*bytes_per_token<=(128ull<<20))tile*=2;
        if(size_t(tile)*bytes_per_token>(128ull<<20))throw std::invalid_argument("ggml prefill correction extent");
        ggml_cuda_mul_mat_q(*a.ctx,&wt,&xt,ids?&it:nullptr,&yt,nullptr);
        if(passes==1){check(hipGetLastError());return;}
        for(int begin=0;begin<n;begin+=tile){
            const int count=std::min(tile,n-begin);
            const size_t ni=size_t(count)*in_stride,no=size_t(count)*out_stride;
            const float* xi=x+size_t(begin)*in_stride;
            float* yi=y+size_t(begin)*out_stride;
            float* r1=a.scratch;float* r2=r1+ni;
            float* c1=r2+ni;float* c2=c1+no;
            auto* ti=reinterpret_cast<int32_t*>(c2+no);
            if(passes==3){
                split_residuals<<<(ni+255)/256,256,0,stream>>>(xi,r1,r2,ni,ids?ids+size_t(begin)*8:nullptr,ti,ids?size_t(count)*8:0,status);
                xt=ids?tensor(GGML_TYPE_F32,r1,k,per_input?8:1,2*count):tensor(GGML_TYPE_F32,r1,k,2*count);
                yt=ids?tensor(GGML_TYPE_F32,c1,m,8,2*count):tensor(GGML_TYPE_F32,c1,m,2*count);
                yt.op=ids?GGML_OP_MUL_MAT_ID:GGML_OP_MUL_MAT;
                it=tensor(GGML_TYPE_I32,ti,8,2*count);
                ggml_cuda_mul_mat_q(*a.ctx,&wt,&xt,ids?&it:nullptr,&yt,nullptr);
                finish_corrections(yi,c1,c2,begin,count);
            }else{
                residual_q8<<<(ni+255)/256,256,0,stream>>>(xi,r1,ni,status);
                xt=ids?tensor(GGML_TYPE_F32,r1,k,per_input?8:1,count):tensor(GGML_TYPE_F32,r1,k,count);
                yt=ids?tensor(GGML_TYPE_F32,c1,m,8,count):tensor(GGML_TYPE_F32,c1,m,count);
                yt.op=ids?GGML_OP_MUL_MAT_ID:GGML_OP_MUL_MAT;
                it=tensor(GGML_TYPE_I32,const_cast<int32_t*>(ids?ids+size_t(begin)*8:nullptr),8,count);
                ggml_cuda_mul_mat_q(*a.ctx,&wt,&xt,ids?&it:nullptr,&yt,nullptr);
                add_correction<<<(no+255)/256,256,0,stream>>>(yi,c1,no,1.f/256.f);
            }
        }
        check(hipGetLastError());return;
    }
    if(input_count>residual_limit || output_count>residual_limit)throw std::invalid_argument("ggml prefill scratch extent");
    ggml_cuda_mul_mat_q(*a.ctx,&wt,&xt,ids?&it:nullptr,&yt,nullptr);
    // Batch the two correction levels without changing the residual or addition order.
    const size_t id_count=size_t(n)*8;
    if(ids&&passes==3&&2*(input_count+output_count)+2*id_count<=2*residual_limit){
        float* r1=a.scratch;float* r2=r1+input_count;
        float* c1=r2+input_count;float* c2=c1+output_count;
        auto* doubled_ids=reinterpret_cast<int32_t*>(c2+output_count);
        split_residuals<<<(input_count+255)/256,256,0,stream>>>(x,r1,r2,input_count,ids,doubled_ids,id_count,status);
        xt=tensor(GGML_TYPE_F32,r1,k,per_input?8:1,2*n);
        yt=tensor(GGML_TYPE_F32,c1,m,8,2*n);
        yt.op=GGML_OP_MUL_MAT_ID;
        it=tensor(GGML_TYPE_I32,doubled_ids,8,2*n);
        ggml_cuda_mul_mat_q(*a.ctx,&wt,&xt,&it,&yt,nullptr);
        finish_corrections(y,c1,c2,0,n);
        check(hipGetLastError());return;
    }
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

void GgmlPrefill::project_shared(const GgmlDenseProjection* projections,int count,const float* x,
                                int n,int k,int passes,uint32_t* status,hipStream_t stream){
    if(!projections||count<2||count>3||!x||!status||n<1||n>1024||k<1||k>8192||k%32||
       passes<1||passes>3)throw std::invalid_argument("ggml shared dense shape or pointers");
    for(int p=0;p<count;++p){
        const auto& projection=projections[p];
        if(!projection.weights||!projection.output||projection.rows<1||projection.rows>8192)
            throw std::invalid_argument("ggml shared dense projection");
    }

    auto& a=*impl_;
    stream=a.bind(stream);
    {
        SharedDenseMmq primary(*a.ctx,projections,count,n,k);
        primary.prepare(x);
        for(int p=0;p<count;++p)primary.project(p,projections[p],projections[p].output);
    }
    if(passes==1){check(hipGetLastError());return;}

    const size_t ni=size_t(n)*k;
    float* residual=a.scratch;
    if(n>512&&passes==3){
        // Every supported dense shape fits the full correction batch in the arena.
        // The original operator stacks the two levels in this size range.
        float* correction=residual+2*ni;
        split_residuals<<<(ni+255)/256,256,0,stream>>>(x,residual,residual+ni,ni,nullptr,nullptr,0,status);
        SharedDenseMmq mmq(*a.ctx,projections,count,2*n,k);
        mmq.prepare(residual);
        for(int p=0;p<count;++p){
            const auto& projection=projections[p];
            const size_t no=size_t(n)*projection.rows;
            mmq.project(p,projection,correction);
            add_corrections<<<(no+255)/256,256,0,stream>>>(projection.output,correction,correction+no,no);
        }
    }else{
        float* correction=residual+ni;
        const float* input=x;
        float factor=1.f;
        SharedDenseMmq mmq(*a.ctx,projections,count,n,k);
        for(int pass=1;pass<passes;++pass){
            residual_q8<<<(ni+255)/256,256,0,stream>>>(input,residual,ni,status);
            input=residual;
            factor/=256.f;
            mmq.prepare(residual);
            for(int p=0;p<count;++p){
                const auto& projection=projections[p];
                const size_t no=size_t(n)*projection.rows;
                mmq.project(p,projection,correction);
                add_correction<<<(no+255)/256,256,0,stream>>>(projection.output,correction,no,factor);
            }
        }
    }
    check(hipGetLastError());
}

void GgmlPrefill::project_ordered(const void* w,const float* x,float* y,int n,int m,int k,
                                  const int32_t* ids,int experts,bool per_input,
                                  uint32_t* status,hipStream_t stream){
    if(!w||!x||!y||!status||n<1||n>1024||m<1||m>8192||k<1||k>8192||k%32||
       experts<1||experts>128)
        throw std::invalid_argument("ggml ordered prefill shape or pointers");
    if(!ids&&experts!=1)throw std::invalid_argument("ggml ordered dense expert count");
    auto& a=*impl_;
    stream=a.bind(stream);
    if(!ids){
        launch_ggml_ordered_dense(w,x,y,n,m,k,status,stream);
        return;
    }
    const int assignments=n*8;
    const auto r=ggml_ordered_routes(a.scratch,experts);
    check(hipMemsetAsync(a.scratch,0,size_t(experts+2)*sizeof(int),stream));
    ggml_ordered_hist<<<(assignments+255)/256,256,0,stream>>>(ids,r,assignments,experts,status);
    ggml_ordered_prefix<<<1,1,0,stream>>>(r,experts);
    ggml_ordered_scatter<<<(assignments+255)/256,256,0,stream>>>(ids,r,assignments,experts);
    const int max_tiles=(assignments+31)/32+experts+1;
    const dim3 grid((m+63)/64,max_tiles);
    const auto* wb=static_cast<const unsigned char*>(w);
    const bool aligned_x=(uintptr_t(x)&15)==0;
    if(per_input){
        if(aligned_x)ggml_ordered_q4_grouped<true,true><<<grid,128,0,stream>>>(wb,x,y,m,k,experts,r,status);
        else ggml_ordered_q4_grouped<true,false><<<grid,128,0,stream>>>(wb,x,y,m,k,experts,r,status);
    }else{
        if(aligned_x)ggml_ordered_q4_grouped<false,true><<<grid,128,0,stream>>>(wb,x,y,m,k,experts,r,status);
        else ggml_ordered_q4_grouped<false,false><<<grid,128,0,stream>>>(wb,x,y,m,k,experts,r,status);
    }
    check(hipGetLastError());
}

void GgmlPrefill::project_shared_ordered(const GgmlDenseProjection* projections,int count,
                                         const float* x,int n,int k,
                                         uint32_t* status,hipStream_t stream){
    if(!projections||count<2||count>3||!x||!status||n<1||n>1024||k<1||k>8192||k%32)
        throw std::invalid_argument("ggml ordered shared dense shape or pointers");
    for(int p=0;p<count;++p){
        if(!projections[p].weights||!projections[p].output||
           projections[p].rows<1||projections[p].rows>8192)
            throw std::invalid_argument("ggml ordered shared dense projection");
    }
    auto& a=*impl_;
    stream=a.bind(stream);
    for(int p=0;p<count;++p)
        launch_ggml_ordered_dense(projections[p].weights,x,projections[p].output,
                                  n,projections[p].rows,k,status,stream);
}

void GgmlPrefill::project_down_reduced_ordered(const void* w,const float* x,float* primary,int n,
                                               const int32_t* ids,const float* scales,
                                               const float* routes,float* output,
                                               uint32_t* status,hipStream_t stream){
    if(!w||!x||!primary||!ids||!scales||!routes||!output||!status||n<1||n>1024)
        throw std::invalid_argument("ggml ordered reduced projection arguments");
    auto& a=*impl_;
    stream=a.bind(stream);
    project_ordered(w,x,primary,n,2816,704,ids,128,true,status,stream);
    ordered_scale_reduce_down<<<dim3(2816/256,n),256,0,stream>>>(primary,ids,scales,routes,output);
    check(hipGetLastError());
}
}
