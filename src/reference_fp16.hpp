#pragma once
#include "g4/kernels.hpp"

// Internal operations for the native FP16-KV reference path. The model supplies
// checked Gemma shapes, disjoint projection buffers and validated session positions.
namespace g4::gpu::reference_fp16 {
void project(const void* weights, const float* x, float* y, int rows, int cols,
             int tokens, hipStream_t stream);
void experts(const void* weights, const float* x, const int32_t* ids, float* y,
             int rows, int cols, int tokens, bool per_slot, hipStream_t stream);
size_t experts_route_workspace_bytes(int tokens, int experts = 128, int top_k = 8);
void experts_build_routes(const int32_t* ids, void* workspace, size_t bytes,
                          int tokens, uint32_t* status, hipStream_t stream);
void experts_grouped(const void* weights, const float* x, float* y,
                     int rows, int cols, int tokens, bool per_slot,
                     void* workspace, size_t bytes, uint32_t* status,
                     hipStream_t stream);
void router(const float* weights, const float* x, float* logits, int32_t* ids,
            float* probabilities, int tokens, hipStream_t stream);
void rms(const float* x, const float* weights, float* out, int tokens, int heads,
         int width, hipStream_t stream);
void rope(float* x, int heads, int width, int tokens, uint32_t host_position,
          const uint32_t* positions, const float* factors, hipStream_t stream);
void activation(const float* gate, const float* up, float* out, int rows,
                int width, int stride, hipStream_t stream);
void reduce(const float* scaled, const float* probabilities, float* out,
            int tokens, int width, hipStream_t stream);
void scale_reduce(const float* raw, const int32_t* ids, const float* scales,
                  const float* probabilities, float* out,
                  int tokens, int width, hipStream_t stream);
void scale_mul_rows(float* x, float scalar, const float* row_scale,
                    int tokens, int width, hipStream_t stream);
void attention(const float* q, const __half* k, const __half* v, float* out,
               const Attention& a, float* scratch, size_t bytes, hipStream_t stream);
}
