#include "g4/q4_exact_unpack.hpp"
#include <hip/hip_runtime.h>
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

__global__ void unpack_all(float* output){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=65536*16)return;
    const unsigned n=i&15,byte=n|((15-n)<<4);
    const auto r=g4::gpu::detail::q4_exact_unpack(i>>4,byte*0x01010101u);
    for(int k=0;k<4;++k){output[size_t(i)*8+k]=r.lo[k];output[size_t(i)*8+4+k]=r.hi[k];}
}
int main(){try{
    constexpr size_t count=65536*16*8;
    float* device=nullptr;
    if(hipMalloc(&device,count*4)!=hipSuccess)throw std::runtime_error("allocation");
    unpack_all<<<(65536*16)/256,256>>>(device);
    std::vector<float> out(count);
    if(hipMemcpy(out.data(),device,count*4,hipMemcpyDeviceToHost)!=hipSuccess)throw std::runtime_error("kernel/copy");
    (void)hipFree(device);
    for(unsigned s=0;s<65536;++s)for(unsigned n=0;n<16;++n)for(unsigned k=0;k<8;++k){
        __half_raw raw;raw.x=s;const __half half=raw;
        const float expected=__half2float(half)*float(int(k<4?n:15-n)-8);
        const float got=out[(size_t(s)*16+n)*8+k];
        if(std::isnan(expected)?!std::isnan(got):std::bit_cast<uint32_t>(expected)!=std::bit_cast<uint32_t>(got))
            throw std::runtime_error("unpack mismatch scale="+std::to_string(s)+" nibble="+std::to_string(n));
    }
    std::cout<<"PASS all 65536 scale encodings x 16 nibbles, exact FP32 values and signed zero; NaN classification\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
