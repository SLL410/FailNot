#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace g4::gpu {
// Experimental transient three-term activation expansion. Original Q4_0
// weights and FP32 public inputs/outputs are unchanged. Numerical validation
// is mandatory; this is not an exact representation for arbitrary FP32 values.
// Buffers must be disjoint. The caller owns 16-byte-aligned scratch and a
// sticky device status word, cleared before a sequence and read afterwards.
// Status 1: nonfinite input; 2: unsupported finite exponent range.
size_t q4_i8x3_workspace_bytes(int cols,int vectors);
void q4_i8x3_prepare(const float* input,void* workspace,size_t bytes,int cols,
                    int vectors,size_t input_stride,uint32_t* status,
                    hipStream_t stream=nullptr);
void q4_i8x3_matvec(const void* weights,const void* workspace,size_t bytes,
                   float* output,int rows,int cols,int batch,
                   const int32_t* ids=nullptr,int experts=1,int group_size=1,
                   int rows_per_wave=1,hipStream_t stream=nullptr);
}
