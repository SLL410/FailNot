#pragma once
#include <hip/hip_fp16.h>
#include <cstdint>

namespace g4::gpu::detail {
using Q4HalfPair = _Float16 __attribute__((ext_vector_type(2)));
struct Q4Values { float lo[4],hi[4]; };

template<int Shift>
__device__ __forceinline__ Q4HalfPair q4_integer_pair(uint32_t q) {
    const uint32_t bits=0x64006400u|((q>>Shift)&15u)|(((q>>(Shift+8))&15u)<<16);
    return __builtin_bit_cast(Q4HalfPair,bits)-Q4HalfPair{1032,1032};
}

// Only normal scales with three zero mantissa bits and sufficient exponent
// headroom use packed-half reconstruction. All sixteen integer products are
// then exactly representable. Other scales retain the FP32 implementation.
// Activations and accumulation remain FP32, including their operation order.
__device__ __forceinline__ Q4Values q4_exact_unpack(uint16_t scale,uint32_t q) {
    #pragma clang fp contract(off)
    Q4Values r;
    const unsigned exponent=(scale>>10)&31;
    if(exponent>0 && exponent<=27 && (scale&7)==0){
        const uint32_t both=uint32_t(scale)|(uint32_t(scale)<<16);
        const auto d=__builtin_bit_cast(Q4HalfPair,both);
        const auto a=q4_integer_pair<0>(q)*d,b=q4_integer_pair<16>(q)*d;
        const auto c=q4_integer_pair<4>(q)*d,e=q4_integer_pair<20>(q)*d;
        r={{float(a[0]),float(a[1]),float(b[0]),float(b[1])},
           {float(c[0]),float(c[1]),float(e[0]),float(e[1])}};
    }else{
        const float d=__half2float(__ushort_as_half(scale));
        #pragma unroll
        for(int i=0;i<4;++i){r.lo[i]=d*float(int((q>>(i*8))&15)-8);r.hi[i]=d*float(int((q>>(i*8+4))&15)-8);}
    }
    return r;
}
}
