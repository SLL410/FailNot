#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace g4::gpu {
namespace {
using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
__device__ inline uint32_t half2_to_u32(__half2 h) {
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &h, 4);
    return bits;
}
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
template<bool AllowFp16Round>
__global__ void q4_blas_half(const unsigned char* w,__half* out,size_t values,uint32_t* status){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=values)return;
    const auto* b=w+(i/32)*18;
    const float scale=__half2float(__ushort_as_half(unsigned(b[0])|(unsigned(b[1])<<8)));
    const unsigned lane=i%32,packed=b[2+lane%16];
    const float exact=scale*float(int(lane<16?packed&15:packed>>4)-8);
    const __half value=__float2half_rn(exact);
    if(!isfinite(exact) || (!AllowFp16Round && __half2float(value)!=exact) ||
       (AllowFp16Round && fabsf(exact)>65504.f))atomicOr(status,AllowFp16Round?4u:8u);
    out[i]=value;
}
__device__ inline uint32_t pair_from_nibbles(uint32_t bits,Half2Vec scale_v){
    const Half2Vec p=(__builtin_bit_cast(Half2Vec,bits)-Half2Vec{1032,1032})*scale_v;
    return __builtin_bit_cast(uint32_t,p);
}
template<bool AllowFp16Round>
__device__ inline bool unpack_half8_words(uint16_t sb,uint32_t q0,uint32_t q1,
                                          uint4* __restrict__ out,
                                          size_t blk,unsigned half_sel) {
    uint4 lo_out{},hi_out{};
    bool bad=false;
    const unsigned exponent=(sb>>10)&31u;
    if(exponent>0 && exponent<=27 && (AllowFp16Round || (sb&7u)==0)) {
        // For exponent in [1,27], Half2Vec(q)*Half2Vec(scale) equals RN_fp16(scale*q)
        // with no overflow or subnormal rounding; exact without rounding when (sb&7)==0.
        const uint32_t sb2=uint32_t(sb)|(uint32_t(sb)<<16);
        const Half2Vec d=__builtin_bit_cast(Half2Vec,sb2);
        const uint32_t q0_hi=q0>>16,q1_hi=q1>>16;
        lo_out.x=pair_from_nibbles(0x64006400u|(q0&0x000fu)|((q0&0x0f00u)<<8),d);
        lo_out.y=pair_from_nibbles(0x64006400u|(q0_hi&0x000fu)|((q0_hi&0x0f00u)<<8),d);
        lo_out.z=pair_from_nibbles(0x64006400u|(q1&0x000fu)|((q1&0x0f00u)<<8),d);
        lo_out.w=pair_from_nibbles(0x64006400u|(q1_hi&0x000fu)|((q1_hi&0x0f00u)<<8),d);
        hi_out.x=pair_from_nibbles(0x64006400u|((q0>>4)&0x000fu)|((q0&0xf000u)<<4),d);
        hi_out.y=pair_from_nibbles(0x64006400u|((q0_hi>>4)&0x000fu)|((q0_hi&0xf000u)<<4),d);
        hi_out.z=pair_from_nibbles(0x64006400u|((q1>>4)&0x000fu)|((q1&0xf000u)<<4),d);
        hi_out.w=pair_from_nibbles(0x64006400u|((q1_hi>>4)&0x000fu)|((q1_hi&0xf000u)<<4),d);
    } else {
        const float scale=__half2float(__ushort_as_half(sb));
        bad=!isfinite(scale);
        auto unpack2=[&](uint32_t b0,uint32_t b1,uint32_t& lo_w,uint32_t& hi_w) {
            const float l0=scale*float(int(b0&15u)-8),l1=scale*float(int(b1&15u)-8);
            const float h0=scale*float(int(b0>>4)-8),h1=scale*float(int(b1>>4)-8);
            const __half2 lo=__floats2half2_rn(l0,l1);
            const __half2 hi=__floats2half2_rn(h0,h1);
            if constexpr(AllowFp16Round) {
                bad|=(!isfinite(l0) || !isfinite(l1) || !isfinite(h0) || !isfinite(h1) ||
                      fabsf(l0)>65504.f || fabsf(l1)>65504.f || fabsf(h0)>65504.f || fabsf(h1)>65504.f);
            } else {
                bad|=(__low2float(lo)!=l0 || __high2float(lo)!=l1 ||
                      __low2float(hi)!=h0 || __high2float(hi)!=h1);
            }
            lo_w=half2_to_u32(lo);
            hi_w=half2_to_u32(hi);
        };
        unpack2(q0&255u,(q0>>8)&255u,lo_out.x,hi_out.x);
        unpack2((q0>>16)&255u,(q0>>24)&255u,lo_out.y,hi_out.y);
        unpack2(q1&255u,(q1>>8)&255u,lo_out.z,hi_out.z);
        unpack2((q1>>16)&255u,(q1>>24)&255u,lo_out.w,hi_out.w);
    }
    const size_t base_vec=blk*4+half_sel;
    out[base_vec]=lo_out;
    out[base_vec+2]=hi_out;
    return bad;
}
template<bool AllowFp16Round>
__device__ inline bool unpack_half8_block(const unsigned char* __restrict__ w,
                                          uint4* __restrict__ out,
                                          size_t idx) {
    // Two threads cooperate per 32-element Q4_0 block (18 B in -> 64 B out):
    // half_sel=0 unpacks bytes 2..9 into out[blk*4+0] (low) & out[blk*4+2] (high);
    // half_sel=1 unpacks bytes 10..17 into out[blk*4+1] (low) & out[blk*4+3] (high).
    const size_t blk=idx>>1;
    const unsigned half_sel=idx&1u;
    const unsigned char* block=w+blk*18;
    uint16_t sb=0;
    uint32_t q0=0,q1=0;
    __builtin_memcpy(&sb,block,2);
    __builtin_memcpy(&q0,block+2+half_sel*8,4);
    __builtin_memcpy(&q1,block+6+half_sel*8,4);
    return unpack_half8_words<AllowFp16Round>(sb,q0,q1,out,blk,half_sel);
}
// Coalesced 128-bit uint4 Q4_0 load via 2,304 B LDS for full 128-block CTAs:
// replaces 10 byte loads/thread + duplicate scale reads with 144 coalesced uint4 loads.
template<bool AllowFp16Round>
__device__ inline bool unpack_cta_coalesced(const unsigned char* __restrict__ w,
                                            uint4* __restrict__ out,
                                            size_t blk0,
                                            uint32_t* s_raw) {
    const unsigned t=threadIdx.x;
    if(t<144u) {
        reinterpret_cast<uint4*>(s_raw)[t]=reinterpret_cast<const uint4*>(w+blk0*18)[t];
    }
    __syncthreads();
    const unsigned local_blk=t>>1;
    const unsigned half_sel=t&1u;
    const uint16_t* bp=reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const unsigned char*>(s_raw)+local_blk*18);
    const uint16_t sb=bp[0];
    const uint16_t* qp=bp+1+half_sel*4;
    const uint32_t q0=uint32_t(qp[0])|(uint32_t(qp[1])<<16);
    const uint32_t q1=uint32_t(qp[2])|(uint32_t(qp[3])<<16);
    return unpack_half8_words<AllowFp16Round>(sb,q0,q1,out,blk0+local_blk,half_sel);
}
template<bool AllowFp16Round>
__global__ __launch_bounds__(256) void q4_blas_half_pairs_vec8(const unsigned char* __restrict__ w,
                                                               uint4* __restrict__ out,
                                                               size_t half_blocks,
                                                               uint32_t* status) {
    alignas(16) __shared__ uint32_t s_raw[576];
    const size_t cta_start=size_t(blockIdx.x)*256;
    bool bad=false;
    if(cta_start+256<=half_blocks && (uintptr_t(w+(cta_start>>1)*18)&15)==0) {
        bad=unpack_cta_coalesced<AllowFp16Round>(w,out,cta_start>>1,s_raw);
    } else {
        const size_t i=cta_start+threadIdx.x;
        bad=(i<half_blocks) && unpack_half8_block<AllowFp16Round>(w,out,i);
    }
    if(__any(bad) && (threadIdx.x&31)==0)atomicOr(status,AllowFp16Round?4u:8u);
}
template<bool AllowFp16Round>
__global__ __launch_bounds__(256) void q4_blas_half_pair_group_vec8(const unsigned char* __restrict__ first,
                                                                    const unsigned char* __restrict__ second,
                                                                    uint4* __restrict__ output,
                                                                    size_t half_blocks,
                                                                    uint32_t* status) {
    alignas(16) __shared__ uint32_t s_raw[576];
    const size_t cta_start=size_t(blockIdx.x)*256;
    bool bad=false;
    if(cta_start+256<=half_blocks && (uintptr_t(first+(cta_start>>1)*18)&15)==0) {
        bad=unpack_cta_coalesced<AllowFp16Round>(first,output,cta_start>>1,s_raw);
    } else if(cta_start>=half_blocks && cta_start+256<=2*half_blocks &&
              ((cta_start-half_blocks)&1)==0 &&
              (uintptr_t(second+((cta_start-half_blocks)>>1)*18)&15)==0) {
        bad=unpack_cta_coalesced<AllowFp16Round>(second,output+2*half_blocks,(cta_start-half_blocks)>>1,s_raw);
    } else {
        const size_t i=cta_start+threadIdx.x;
        if(i<half_blocks)bad=unpack_half8_block<AllowFp16Round>(first,output,i);
        else if(i<2*half_blocks)bad=unpack_half8_block<AllowFp16Round>(second,output+2*half_blocks,i-half_blocks);
    }
    if(__any(bad) && (threadIdx.x&31)==0)atomicOr(status,AllowFp16Round?4u:8u);
}
__global__ void merge_residual(const float* partial,float* output,size_t values){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<values)output[i]=fmaf(partial[values+i],1.f/256.f,partial[i]);
}
__global__ void split_input(const float* x,__half* hi,__half* lo,size_t values,uint32_t* status){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=values)return;
    const float v=x[i];const __half h=__float2half_rn(v);
    if(!isfinite(v) || fabsf(v)>65504.f)atomicOr(status,4u);
    hi[i]=h;lo[i]=__float2half_rn((v-__half2float(h))*256.f);
}
__global__ __launch_bounds__(256) void split_input_vec8(const float4* __restrict__ x,
                                                        uint4* __restrict__ hi,
                                                        uint4* __restrict__ lo,
                                                        size_t octets,
                                                        uint32_t* status) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    bool bad=false;
    if(i<octets) {
        const float4 a=x[i*2],b=x[i*2+1];
        const __half2 h0=__floats2half2_rn(a.x,a.y),h1=__floats2half2_rn(a.z,a.w);
        const __half2 h2=__floats2half2_rn(b.x,b.y),h3=__floats2half2_rn(b.z,b.w);
        bad=(!isfinite(a.x) || fabsf(a.x)>65504.f) || (!isfinite(a.y) || fabsf(a.y)>65504.f) ||
            (!isfinite(a.z) || fabsf(a.z)>65504.f) || (!isfinite(a.w) || fabsf(a.w)>65504.f) ||
            (!isfinite(b.x) || fabsf(b.x)>65504.f) || (!isfinite(b.y) || fabsf(b.y)>65504.f) ||
            (!isfinite(b.z) || fabsf(b.z)>65504.f) || (!isfinite(b.w) || fabsf(b.w)>65504.f);
        const float2 f0=__half22float2(h0),f1=__half22float2(h1);
        const float2 f2=__half22float2(h2),f3=__half22float2(h3);
        const __half2 l0=__floats2half2_rn((a.x-f0.x)*256.f,(a.y-f0.y)*256.f);
        const __half2 l1=__floats2half2_rn((a.z-f1.x)*256.f,(a.w-f1.y)*256.f);
        const __half2 l2=__floats2half2_rn((b.x-f2.x)*256.f,(b.y-f2.y)*256.f);
        const __half2 l3=__floats2half2_rn((b.z-f3.x)*256.f,(b.w-f3.y)*256.f);
        hi[i]=make_uint4(half2_to_u32(h0),half2_to_u32(h1),half2_to_u32(h2),half2_to_u32(h3));
        lo[i]=make_uint4(half2_to_u32(l0),half2_to_u32(l1),half2_to_u32(l2),half2_to_u32(l3));
    }
    if(__any(bad) && (threadIdx.x&31)==0)atomicOr(status,4u);
}
__global__ void split_input_vec4(const float4* __restrict__ x,
                                 uint2* __restrict__ hi,
                                 uint2* __restrict__ lo,
                                 size_t quads,
                                 uint32_t* status) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    bool bad=false;
    if(i<quads) {
        const float4 v=x[i];
        const __half2 h0=__floats2half2_rn(v.x,v.y);
        const __half2 h1=__floats2half2_rn(v.z,v.w);
        bad=(!isfinite(v.x) || fabsf(v.x)>65504.f) ||
            (!isfinite(v.y) || fabsf(v.y)>65504.f) ||
            (!isfinite(v.z) || fabsf(v.z)>65504.f) ||
            (!isfinite(v.w) || fabsf(v.w)>65504.f);
        const float2 f0=__half22float2(h0);
        const float2 f1=__half22float2(h1);
        const __half2 l0=__floats2half2_rn((v.x-f0.x)*256.f,(v.y-f0.y)*256.f);
        const __half2 l1=__floats2half2_rn((v.z-f1.x)*256.f,(v.w-f1.y)*256.f);
        hi[i]=make_uint2(half2_to_u32(h0),half2_to_u32(h1));
        lo[i]=make_uint2(half2_to_u32(l0),half2_to_u32(l1));
    }
    if(__any(bad) && (threadIdx.x&31)==0)atomicOr(status,4u);
}
__global__ void cast_input_half_scalar(const float* x,__half* hi,size_t values,uint32_t* status){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=values)return;
    const float v=x[i];
    if(!isfinite(v) || fabsf(v)>65504.f)atomicOr(status,4u);
    hi[i]=__float2half_rn(v);
}
__global__ __launch_bounds__(256) void cast_input_half_vec8(const float4* __restrict__ x,
                                                            uint4* __restrict__ hi,
                                                            size_t octets,
                                                            uint32_t* status) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    bool bad=false;
    if(i<octets) {
        const float4 a=x[i*2],b=x[i*2+1];
        const __half2 h0=__floats2half2_rn(a.x,a.y),h1=__floats2half2_rn(a.z,a.w);
        const __half2 h2=__floats2half2_rn(b.x,b.y),h3=__floats2half2_rn(b.z,b.w);
        bad=(!isfinite(a.x) || fabsf(a.x)>65504.f) || (!isfinite(a.y) || fabsf(a.y)>65504.f) ||
            (!isfinite(a.z) || fabsf(a.z)>65504.f) || (!isfinite(a.w) || fabsf(a.w)>65504.f) ||
            (!isfinite(b.x) || fabsf(b.x)>65504.f) || (!isfinite(b.y) || fabsf(b.y)>65504.f) ||
            (!isfinite(b.z) || fabsf(b.z)>65504.f) || (!isfinite(b.w) || fabsf(b.w)>65504.f);
        hi[i]=make_uint4(half2_to_u32(h0),half2_to_u32(h1),half2_to_u32(h2),half2_to_u32(h3));
    }
    if(__any(bad) && (threadIdx.x&31)==0)atomicOr(status,4u);
}
}
// The independent FP32 GEMM starts each wide 64-row group at a different
// 16-column panel. Rotate both operands to keep SGEMM's dot products ordered.
__global__ void pack_ordered_weights(const unsigned char* w,float* dst,int cols,
                                     int first_group,bool wide) {
    const int row=blockIdx.y;
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=cols)return;
    const int shift=wide?((first_group+row/64)%32)*16:0;
    const int k=(col+shift)%cols;
    const auto* block=w+(size_t(row)*(cols/32)+k/32)*18;
    const float scale=__half2float(__ushort_as_half(block[0]|(unsigned(block[1])<<8)));
    const int code=(block[2+k%16]>>((k&16)?4:0))&15;
    dst[size_t(row)*cols+col]=scale*float(code-8);
}
__global__ void pack_ordered_inputs(const float* x,float* dst,int cols,int tokens,int first_group,bool wide) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=cols)return;
    const int group=blockIdx.y/tokens, token=blockIdx.y%tokens;
    const int shift=wide?((first_group+group)%32)*16:0;
    dst[size_t(blockIdx.y)*cols+col]=x[size_t(token)*cols+(col+shift)%cols];
}
void pack_ordered_blas_weights(const unsigned char* w,float* dst,int groups,int cols,int first,bool wide,hipStream_t s){
    pack_ordered_weights<<<dim3((cols+255)/256,groups*64),256,0,s>>>(w,dst,cols,first,wide);
    const auto err=hipGetLastError();
    if(err!=hipSuccess)throw std::runtime_error(hipGetErrorString(err));
}
void pack_ordered_blas_inputs(const float* x,float* dst,int groups,int cols,int tokens,int first,bool wide,hipStream_t s){
    pack_ordered_inputs<<<dim3((cols+255)/256,groups*tokens),256,0,s>>>(x,dst,cols,tokens,first,wide);
    const auto err=hipGetLastError();
    if(err!=hipSuccess)throw std::runtime_error(hipGetErrorString(err));
}

// Fast shared-memory tiled Q4_0 FP32 GEMM preserving the exact 16-column cyclic
// panel order (first = rows<=1024 ? 0 : (row/64 % panels)*16) and sequential
// FP32 fmaf(x, scale * float(nibble - 8), sum) accumulation of reference_fp16.
// Zero extra global workspace; works for any rows>=1, cols%32==0, tokens>=1.
namespace {
template<int BN, int Threads, bool AlignedX>
__global__ __launch_bounds__(Threads)
void ordered_q4_gemm_tiled(const unsigned char* __restrict__ w,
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
                if ((uintptr_t(dst) & 15) == 0) {
                    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                } else {
                    dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                }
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

// High-throughput BK=32 tiled ordered Q4_0 FP32 dense GEMM:
// - BM=64, BN=128, Threads=128 (TM=8, TN=8 = 64 accumulators/thread, 16 FMAs/LDS read)
// - BM=64, BN=64,  Threads=128 (TM=8, TN=4 = 32 accumulators/thread)
// - Zero-bank-conflict XOR-swizzled s_x[32][BN] (n_swz = n ^ ((j>>2)<<2), 16-byte aligned).
// - #pragma unroll 4 on inner j loop avoids VGPR spilling & L1 I-cache thrash.
// - Loads each 18-byte Q4_0 block ONCE for all 32 cols (peeling odd start panels).
// - Preserves exact reference_fp16::projection cyclic 16-col panel & FP32 fmaf order bitwise.
template<int BN, int TN, bool AlignedX>
__global__ __launch_bounds__(128)
void ordered_q4_gemm_bk32(const unsigned char* __restrict__ w,
                          const float* __restrict__ x,
                          float* __restrict__ out,
                          int tokens, int rows, int cols, uint32_t* status) {
    static_assert((BN == 128 && TN == 8) || (BN == 64 && TN == 4));
    constexpr int BM = 64;
    __shared__ alignas(16) float s_w[32][BM];
    __shared__ alignas(16) float s_x[32][BN];

    const int tid = threadIdx.x;
    const int r_tid = tid & 7;   // 0..7 -> 8 rows: r_tid*8 + 0..7
    const int n_tid = tid >> 3;  // 0..15 -> TN tokens: n_tid*TN + 0..TN-1
    const int row_base = int(blockIdx.x) * BM;
    const int tok_base = int(blockIdx.y) * BN;

    int panels = 32;
    while (panels * 16 > cols) panels >>= 1;
    const int first = rows <= 1024 ? 0 : (int(blockIdx.x) % panels) * 16;
    const int start_panel = first >> 4;
    const int blocks_per_row = cols >> 5;

    const int row_local = tid & 63;
    const int half = tid >> 6; // 0 or 1 (8 bytes = 8 low + 8 high nibbles)
    const int g_row = row_base + row_local;
    const unsigned char* row_w = g_row < rows ? (w + size_t(g_row) * blocks_per_row * 18) : nullptr;

    const int x_n0 = tid >> 3; // 0..15
    const int x_j4 = tid & 7;  // 0..7 (32 cols in float4s)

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
        const int hx_n0 = tid >> 2; // 0..31
        const int hx_j4 = tid & 3;  // 0..3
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
void ordered_q4_gemm_single(const unsigned char* __restrict__ w,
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

struct OrderedRouteTable {
    uint32_t* status;
    int *counts, *offsets, *tiles, *cursors, *assignments;
};

OrderedRouteTable ordered_routes(void* workspace, int experts) {
    auto* p = static_cast<int*>(workspace);
    OrderedRouteTable r{};
    r.status = reinterpret_cast<uint32_t*>(p++);
    r.counts = p; p += experts + 1;
    r.offsets = p; p += experts + 2;
    r.tiles = p; p += experts + 2;
    r.cursors = p; p += experts + 1;
    r.assignments = p;
    return r;
}

__global__ void ordered_route_histogram(const int32_t* ids, OrderedRouteTable r,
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

__global__ void ordered_route_prefix(OrderedRouteTable r, int experts) {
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

__global__ void ordered_route_scatter(const int32_t* ids, OrderedRouteTable r,
                                      int assignments, int experts) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= assignments) return;
    const int e = ids[i];
    const int bucket = (e >= 0 && e < experts) ? e : experts;
    r.assignments[r.offsets[bucket] + atomicAdd(r.cursors + bucket, 1)] = i;
}

template<bool PerSlot, bool AlignedX>
__global__ __launch_bounds__(128, 4)
void ordered_q4_grouped_gemm_tiled(const unsigned char* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ out,
                                   int rows, int cols, int experts, int top_k,
                                   OrderedRouteTable route, uint32_t* status) {
    // Double-buffered VOPD-clean transposed-LDS grouped ordered Q4_0 FP32 GEMM:
    // BM=64, BN=32, BK=16, Threads=128 (TM=4, TN=4 = 16 accumulators -> 68 VGPRs, 9 waves/SIMD!).
    // Transposed [K][BM] & [K][BN] LDS ensures float4 loads span all 4 VGPR banks so RDNA3 pairs
    // FMAs into v_dual_fmac_f32; wave-uniform x_j4 gives 0-conflict LDS stores and reads.
    // Preserves exact 16 * ((row / 64) % panels) cyclic panel & sequential fmaf order bitwise.
    constexpr int BM = 64, BN = 32;
    __shared__ alignas(16) float s_w[2][16][BM];
    __shared__ alignas(16) float s_x[2][16][BN];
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
    const int r_tid = tid & 15;  // 0..15 -> 4 contiguous rows: r_tid*4 + 0..3
    const int n_tid = tid >> 4;  // 0..7  -> 4 contiguous assignments: n_tid*4 + 0..3

    if (tid < BN) {
        const int a = (tid < active) ? route.assignments[route.offsets[expert] + first_a + tid] : -1;
        s_assign[tid] = a;
        s_in[tid] = (a >= 0 && expert < experts) ? (x + size_t(PerSlot ? a : (a / top_k)) * cols) : nullptr;
    }
    __syncthreads();

    if (expert == experts) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int a = s_assign[n_tid * 4 + c];
            if (a >= 0) {
                float* row_out = out + size_t(a) * rows + row_base + r_tid * 4;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (row_base + r_tid * 4 + r < rows) row_out[r] = NAN;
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

    // Wave-uniform x_j4 (tid>>5) with contiguous x_n0 (tid&31) eliminates LDS store conflicts.
    const int x_n0 = tid & 31;
    const int x_j4 = tid >> 5; // 0..3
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
                cached_scale = 0.f;
                cached_q0 = 0;
                cached_q1 = 0;
            }
        }
    };
    auto unpack_w_to_lds = [&](int buf, int shift) {
        const int j0 = w_half * 8;
        if (row_w) {
            const float sc = cached_scale;
            const uint32_t q0 = cached_q0, q1 = cached_q1;
            s_w[buf][j0 + 0][w_row_local] = sc * float(int((q0 >> (0 + shift)) & 15u) - 8);
            s_w[buf][j0 + 1][w_row_local] = sc * float(int((q0 >> (8 + shift)) & 15u) - 8);
            s_w[buf][j0 + 2][w_row_local] = sc * float(int((q0 >> (16 + shift)) & 15u) - 8);
            s_w[buf][j0 + 3][w_row_local] = sc * float(int((q0 >> (24 + shift)) & 15u) - 8);
            s_w[buf][j0 + 4][w_row_local] = sc * float(int((q1 >> (0 + shift)) & 15u) - 8);
            s_w[buf][j0 + 5][w_row_local] = sc * float(int((q1 >> (8 + shift)) & 15u) - 8);
            s_w[buf][j0 + 6][w_row_local] = sc * float(int((q1 >> (16 + shift)) & 15u) - 8);
            s_w[buf][j0 + 7][w_row_local] = sc * float(int((q1 >> (24 + shift)) & 15u) - 8);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_w[buf][j0 + k][w_row_local] = 0.f;
        }
    };
    auto load_x_reg = [&](int col) -> float4 {
        if (!tok_x) return make_float4(0.f, 0.f, 0.f, 0.f);
        const float* p = tok_x + col;
        if constexpr (AlignedX) return *reinterpret_cast<const float4*>(p);
        return make_float4(p[0], p[1], p[2], p[3]);
    };

    // Prologue: stage panel 0 into buffer 0.
    {
        const int p0 = start_panel;
        fetch_w(p0 >> 1);
        const float4 xv = load_x_reg(p0 << 4);
        unpack_w_to_lds(0, (p0 & 1) ? 4 : 0);
        s_x[0][x_j4 * 4 + 0][x_n0] = xv.x;
        s_x[0][x_j4 * 4 + 1][x_n0] = xv.y;
        s_x[0][x_j4 * 4 + 2][x_n0] = xv.z;
        s_x[0][x_j4 * 4 + 3][x_n0] = xv.w;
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
            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                const float4 wv = *reinterpret_cast<const float4*>(&s_w[cur][j][r_tid * 4]);
                const float4 xv = *reinterpret_cast<const float4*>(&s_x[cur][j][n_tid * 4]);
                acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.y, wv.x, acc[0][1]);
                acc[0][2] = fmaf(xv.z, wv.x, acc[0][2]); acc[0][3] = fmaf(xv.w, wv.x, acc[0][3]);
                acc[1][0] = fmaf(xv.x, wv.y, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
                acc[1][2] = fmaf(xv.z, wv.y, acc[1][2]); acc[1][3] = fmaf(xv.w, wv.y, acc[1][3]);
                acc[2][0] = fmaf(xv.x, wv.z, acc[2][0]); acc[2][1] = fmaf(xv.y, wv.z, acc[2][1]);
                acc[2][2] = fmaf(xv.z, wv.z, acc[2][2]); acc[2][3] = fmaf(xv.w, wv.z, acc[2][3]);
                acc[3][0] = fmaf(xv.x, wv.w, acc[3][0]); acc[3][1] = fmaf(xv.y, wv.w, acc[3][1]);
                acc[3][2] = fmaf(xv.z, wv.w, acc[3][2]); acc[3][3] = fmaf(xv.w, wv.w, acc[3][3]);
            }
        }

        if (has_next) {
            unpack_w_to_lds(nxt, nxt_shift);
            s_x[nxt][x_j4 * 4 + 0][x_n0] = pref_x.x;
            s_x[nxt][x_j4 * 4 + 1][x_n0] = pref_x.y;
            s_x[nxt][x_j4 * 4 + 2][x_n0] = pref_x.z;
            s_x[nxt][x_j4 * 4 + 3][x_n0] = pref_x.w;
            __syncthreads();
        }
    }

    bool bad = false;
    if (wave_active) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int a = s_assign[n_tid * 4 + c];
            if (a >= 0) {
                float* dst = out + size_t(a) * rows + row_base + r_tid * 4;
                if (row_base + r_tid * 4 + 3 < rows) {
                    const float v0 = acc[0][c], v1 = acc[1][c], v2 = acc[2][c], v3 = acc[3][c];
                    if (status) bad |= !isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3);
                    if ((uintptr_t(dst) & 15) == 0) {
                        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                    } else {
                        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (row_base + r_tid * 4 + r < rows) {
                            const float val = acc[r][c];
                            if (status) bad |= !isfinite(val);
                            dst[r] = val;
                        }
                    }
                }
            }
        }
    }
    if (status && __any(bad) && (tid & 31) == 0) atomicOr(status, 2u);
}

__global__ __launch_bounds__(256)
void q4_blas_f32_vec8(const unsigned char* __restrict__ w,
                      float4* __restrict__ out,
                      size_t half_blocks,
                      uint32_t* status) {
    alignas(16) __shared__ uint32_t s_raw[576];
    const size_t cta_start = size_t(blockIdx.x) * 256;
    const unsigned t = threadIdx.x;
    uint16_t sb = 0;
    uint32_t q0 = 0, q1 = 0;
    size_t blk = 0;
    unsigned half_sel = 0;
    bool valid = false;
    if (cta_start + 256 <= half_blocks && (uintptr_t(w + (cta_start >> 1) * 18) & 15) == 0) {
        if (t < 144u) {
            reinterpret_cast<uint4*>(s_raw)[t] =
                reinterpret_cast<const uint4*>(w + (cta_start >> 1) * 18)[t];
        }
        __syncthreads();
        const unsigned local_blk = t >> 1;
        half_sel = t & 1u;
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(
            reinterpret_cast<const unsigned char*>(s_raw) + local_blk * 18);
        sb = bp[0];
        const uint16_t* qp = bp + 1 + half_sel * 4;
        q0 = uint32_t(qp[0]) | (uint32_t(qp[1]) << 16);
        q1 = uint32_t(qp[2]) | (uint32_t(qp[3]) << 16);
        blk = (cta_start >> 1) + local_blk;
        valid = true;
    } else {
        const size_t i = cta_start + t;
        if (i < half_blocks) {
            blk = i >> 1;
            half_sel = i & 1u;
            const unsigned char* b = w + blk * 18;
            __builtin_memcpy(&sb, b, 2);
            __builtin_memcpy(&q0, b + 2 + half_sel * 8, 4);
            __builtin_memcpy(&q1, b + 6 + half_sel * 8, 4);
            valid = true;
        }
    }
    bool bad = false;
    if (valid) {
        const float sc = __half2float(__ushort_as_half(sb));
        if (status) bad = !isfinite(sc);
        const size_t base = blk * 8 + half_sel * 2;
        out[base + 0] = make_float4(
            sc * float(int((q0 >> 0) & 15u) - 8), sc * float(int((q0 >> 8) & 15u) - 8),
            sc * float(int((q0 >> 16) & 15u) - 8), sc * float(int((q0 >> 24) & 15u) - 8));
        out[base + 1] = make_float4(
            sc * float(int((q1 >> 0) & 15u) - 8), sc * float(int((q1 >> 8) & 15u) - 8),
            sc * float(int((q1 >> 16) & 15u) - 8), sc * float(int((q1 >> 24) & 15u) - 8));
        out[base + 4] = make_float4(
            sc * float(int((q0 >> 4) & 15u) - 8), sc * float(int((q0 >> 12) & 15u) - 8),
            sc * float(int((q0 >> 20) & 15u) - 8), sc * float(int((q0 >> 28) & 15u) - 8));
        out[base + 5] = make_float4(
            sc * float(int((q1 >> 4) & 15u) - 8), sc * float(int((q1 >> 12) & 15u) - 8),
            sc * float(int((q1 >> 20) & 15u) - 8), sc * float(int((q1 >> 28) & 15u) - 8));
    }
    if (status && __any(bad) && (t & 31) == 0) atomicOr(status, 2u);
}
} // namespace

size_t ordered_q4_route_workspace_bytes(int tokens, int experts, int top_k) {
    return ((size_t(4 * (experts + 1) + 3 + tokens * top_k) * sizeof(int)) + 255) & ~size_t(255);
}

void dequant_q4_f32_fast(const unsigned char* w, float* out, size_t rows, size_t cols,
                         uint32_t* status, hipStream_t stream) {
    const size_t values = rows * cols;
    if ((values & 31) == 0 && (uintptr_t(out) & 15) == 0) {
        const size_t half_blocks = values / 16;
        q4_blas_f32_vec8<<<(half_blocks + 255) / 256, 256, 0, stream>>>(
            w, reinterpret_cast<float4*>(out), half_blocks, status);
    } else {
        q4_blas_dequant<<<(values + 255) / 256, 256, 0, stream>>>(w, out, values);
    }
    const auto err = hipGetLastError();
    if (err != hipSuccess) throw std::runtime_error(std::string("Q4Blas dequant f32 fast: ") + hipGetErrorString(err));
}

void ordered_q4_gemm(const void* w, const float* x, float* y,
                     int tokens, int rows, int cols, uint32_t* status, hipStream_t s) {
    const auto* wb = static_cast<const unsigned char*>(w);
    const int row_blocks = (rows + 63) / 64;
    if (tokens == 1) {
        ordered_q4_gemm_single<<<row_blocks, 64, 0, s>>>(wb, x, y, rows, cols, status);
    } else {
        const bool aligned_x = (uintptr_t(x) & 15) == 0;
        if (tokens >= 96 && rows >= 1024) {
            const dim3 grid(row_blocks, (tokens + 127) / 128);
            if (aligned_x) ordered_q4_gemm_bk32<128, 8, true><<<grid, 128, 0, s>>>(wb, x, y, tokens, rows, cols, status);
            else ordered_q4_gemm_bk32<128, 8, false><<<grid, 128, 0, s>>>(wb, x, y, tokens, rows, cols, status);
        } else if (tokens >= 48) {
            const dim3 grid(row_blocks, (tokens + 63) / 64);
            if (aligned_x) ordered_q4_gemm_bk32<64, 4, true><<<grid, 128, 0, s>>>(wb, x, y, tokens, rows, cols, status);
            else ordered_q4_gemm_bk32<64, 4, false><<<grid, 128, 0, s>>>(wb, x, y, tokens, rows, cols, status);
        } else if (tokens >= 17) {
            const dim3 grid(row_blocks, (tokens + 31) / 32);
            if (aligned_x) ordered_q4_gemm_tiled<32, 128, true><<<grid, 128, 0, s>>>(wb, x, y, tokens, rows, cols, status);
            else ordered_q4_gemm_tiled<32, 128, false><<<grid, 128, 0, s>>>(wb, x, y, tokens, rows, cols, status);
        } else {
            const dim3 grid(row_blocks, (tokens + 15) / 16);
            if (aligned_x) ordered_q4_gemm_tiled<16, 64, true><<<grid, 64, 0, s>>>(wb, x, y, tokens, rows, cols, status);
            else ordered_q4_gemm_tiled<16, 64, false><<<grid, 64, 0, s>>>(wb, x, y, tokens, rows, cols, status);
        }
    }
    const auto err = hipGetLastError();
    if (err != hipSuccess) throw std::runtime_error(std::string("ordered_q4_gemm: ") + hipGetErrorString(err));
}

void ordered_q4_build_routes(const int32_t* ids, void* workspace, size_t bytes,
                             int tokens, int experts, int top_k, uint32_t* status, hipStream_t s) {
    if (!ids || !workspace || (uintptr_t(workspace) & 255) ||
        bytes < ordered_q4_route_workspace_bytes(tokens, experts, top_k))
        throw std::invalid_argument("ordered_q4_build_routes invalid workspace");
    const int assignments = tokens * top_k;
    const auto r = ordered_routes(workspace, experts);
    const auto err0 = hipMemsetAsync(workspace, 0, size_t(experts + 2) * sizeof(int), s);
    if (err0 != hipSuccess) throw std::runtime_error(hipGetErrorString(err0));
    ordered_route_histogram<<<(assignments + 255) / 256, 256, 0, s>>>(ids, r, assignments, experts, status);
    ordered_route_prefix<<<1, 1, 0, s>>>(r, experts);
    ordered_route_scatter<<<(assignments + 255) / 256, 256, 0, s>>>(ids, r, assignments, experts);
    const auto err = hipGetLastError();
    if (err != hipSuccess) throw std::runtime_error(std::string("ordered_q4_build_routes: ") + hipGetErrorString(err));
}

void ordered_q4_grouped_gemm(const void* w, const float* x, float* y,
                             int tokens, int rows, int cols, int experts, int top_k,
                             bool per_slot, void* workspace, size_t bytes,
                             uint32_t* status, hipStream_t s) {
    if (!w || !x || !y || !workspace || (uintptr_t(workspace) & 255) ||
        bytes < ordered_q4_route_workspace_bytes(tokens, experts, top_k))
        throw std::invalid_argument("ordered_q4_grouped_gemm invalid arguments");
    const int assignments = tokens * top_k;
    const int max_tiles = (assignments + 31) / 32 + experts + 1;
    const dim3 grid((rows + 63) / 64, max_tiles);
    const auto r = ordered_routes(workspace, experts);
    const auto* wb = static_cast<const unsigned char*>(w);
    const bool aligned_x = (uintptr_t(x) & 15) == 0;
    if (per_slot) {
        if (aligned_x) ordered_q4_grouped_gemm_tiled<true, true><<<grid, 128, 0, s>>>(wb, x, y, rows, cols, experts, top_k, r, status);
        else ordered_q4_grouped_gemm_tiled<true, false><<<grid, 128, 0, s>>>(wb, x, y, rows, cols, experts, top_k, r, status);
    } else {
        if (aligned_x) ordered_q4_grouped_gemm_tiled<false, true><<<grid, 128, 0, s>>>(wb, x, y, rows, cols, experts, top_k, r, status);
        else ordered_q4_grouped_gemm_tiled<false, false><<<grid, 128, 0, s>>>(wb, x, y, rows, cols, experts, top_k, r, status);
    }
    const auto err = hipGetLastError();
    if (err != hipSuccess) throw std::runtime_error(std::string("ordered_q4_grouped_gemm: ") + hipGetErrorString(err));
}
void dequant_q4_blas(const unsigned char* w, float* out, size_t rows, size_t cols, hipStream_t stream) {
    const size_t n=rows*cols;
    hipLaunchKernelGGL(q4_blas_dequant,dim3((n+255)/256),dim3(256),0,stream,w,out,n);
    const auto status=hipGetLastError();
    if (status!=hipSuccess) throw std::runtime_error(std::string("Q4Blas dequant: ")+hipGetErrorString(status));
}
void dequant_q4_half(const void* w,void* out,size_t values,uint32_t* status,hipStream_t stream,bool allow_fp16_round){
    if((values&31)==0 && (uintptr_t(out)&15)==0) {
        const size_t half_blocks=values/16;
        if(allow_fp16_round)
            q4_blas_half_pairs_vec8<true><<<(half_blocks+255)/256,256,0,stream>>>(
                static_cast<const unsigned char*>(w),static_cast<uint4*>(out),half_blocks,status);
        else
            q4_blas_half_pairs_vec8<false><<<(half_blocks+255)/256,256,0,stream>>>(
                static_cast<const unsigned char*>(w),static_cast<uint4*>(out),half_blocks,status);
    } else {
        if(allow_fp16_round)
            q4_blas_half<true><<<(values+255)/256,256,0,stream>>>((const unsigned char*)w,(__half*)out,values,status);
        else
            q4_blas_half<false><<<(values+255)/256,256,0,stream>>>((const unsigned char*)w,(__half*)out,values,status);
    }
    const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
void dequant_q4_half_pairs(const void* w,void* out,size_t values,uint32_t* status,hipStream_t stream,bool allow_fp16_round){
    const size_t half_blocks=values/16;
    if(allow_fp16_round)
        q4_blas_half_pairs_vec8<true><<<(half_blocks+255)/256,256,0,stream>>>(
            static_cast<const unsigned char*>(w),static_cast<uint4*>(out),half_blocks,status);
    else
        q4_blas_half_pairs_vec8<false><<<(half_blocks+255)/256,256,0,stream>>>(
            static_cast<const unsigned char*>(w),static_cast<uint4*>(out),half_blocks,status);
    const auto e=hipGetLastError();
    if(e!=hipSuccess)throw std::runtime_error(std::string("Q4Blas pair unpack: ")+hipGetErrorString(e));
}
void dequant_q4_half_pair_group(const void* first,const void* second,void* output,size_t values,
                                uint32_t* status,hipStream_t stream,bool allow_fp16_round){
    const size_t half_blocks=values/16;
    if(allow_fp16_round)
        q4_blas_half_pair_group_vec8<true><<<(2*half_blocks+255)/256,256,0,stream>>>(
            static_cast<const unsigned char*>(first),static_cast<const unsigned char*>(second),
            static_cast<uint4*>(output),half_blocks,status);
    else
        q4_blas_half_pair_group_vec8<false><<<(2*half_blocks+255)/256,256,0,stream>>>(
            static_cast<const unsigned char*>(first),static_cast<const unsigned char*>(second),
            static_cast<uint4*>(output),half_blocks,status);
    const auto e=hipGetLastError();
    if(e!=hipSuccess)throw std::runtime_error(std::string("Q4Blas pair assembly: ")+hipGetErrorString(e));
}
void merge_blas_residual(const float* partial,float* output,size_t n,size_t m,hipStream_t stream){
    const size_t values=n*m;
    merge_residual<<<(values+255)/256,256,0,stream>>>(partial,output,values);
    const auto e=hipGetLastError();
    if(e!=hipSuccess)throw std::runtime_error(std::string("Q4Blas residual merge: ")+hipGetErrorString(e));
}
void split_blas_input(const float* x,void* hi,void* lo,size_t values,uint32_t* status,hipStream_t stream){
    if((values&7)==0 && (uintptr_t(x)&15)==0 && (uintptr_t(hi)&15)==0 && (uintptr_t(lo)&15)==0) {
        const size_t octets=values/8;
        split_input_vec8<<<(octets+255)/256,256,0,stream>>>(
            reinterpret_cast<const float4*>(x),static_cast<uint4*>(hi),static_cast<uint4*>(lo),octets,status);
    } else if((values&3)==0 && (uintptr_t(x)&15)==0 && (uintptr_t(hi)&7)==0 && (uintptr_t(lo)&7)==0) {
        const size_t quads=values/4;
        split_input_vec4<<<(quads+255)/256,256,0,stream>>>(
            reinterpret_cast<const float4*>(x),static_cast<uint2*>(hi),static_cast<uint2*>(lo),quads,status);
    } else {
        split_input<<<(values+255)/256,256,0,stream>>>(x,(__half*)hi,(__half*)lo,values,status);
    }
    const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
void cast_blas_input_half(const float* x,void* hi,size_t values,uint32_t* status,hipStream_t stream){
    if((values&7)==0 && (uintptr_t(x)&15)==0 && (uintptr_t(hi)&15)==0) {
        const size_t octets=values/8;
        cast_input_half_vec8<<<(octets+255)/256,256,0,stream>>>(
            reinterpret_cast<const float4*>(x),static_cast<uint4*>(hi),octets,status);
    } else {
        cast_input_half_scalar<<<(values+255)/256,256,0,stream>>>(x,(__half*)hi,values,status);
    }
    const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
}
