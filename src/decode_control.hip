#include "g4/decode_control.hpp"
#include <stdexcept>
namespace g4::gpu {
__global__ void advance(const int32_t* next,uint32_t* token,uint32_t* position,
                        uint32_t* output,uint32_t output_index){
    output[output_index]=uint32_t(*next);*token=uint32_t(*next);++*position;
}
void advance_decode(const int32_t* next,uint32_t* token,uint32_t* position,
                    uint32_t* output,uint32_t output_index,hipStream_t stream){
    advance<<<1,1,0,stream>>>(next,token,position,output,output_index);
    const auto e=hipGetLastError();if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
}
