#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
namespace g4::gpu {
void advance_decode(const int32_t* next,uint32_t* token,uint32_t* position,
                    uint32_t* output,uint32_t output_index,hipStream_t stream);
}
