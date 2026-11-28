#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>

namespace g4::gpu {
struct GgmlDenseProjection {
    const void* weights;
    float* output;
    int rows;
};

// Pinned ggml HIP matrix operators only; the project retains all model/KV control.
class GgmlPrefill {
public:
    static constexpr uint64_t workspace_bytes=256ull<<20;
    GgmlPrefill();
    ~GgmlPrefill();
    GgmlPrefill(const GgmlPrefill&)=delete;
    // Dense calls require experts == 1. Routed calls select eight distinct,
    // in-range expert IDs per token; input/output follow token-major slot order.
    // Residual passes preserve status and OR 4u when an input is nonfinite.
    void project(const void* weights,const float* input,float* output,
                 int tokens,int rows,int cols,const int32_t* ids,int experts,
                 bool per_expert_input,int passes,uint32_t* status,hipStream_t stream);
    // Two or three dense projections with separate outputs. Inputs, weights and
    // outputs must remain live and outputs must not overlap until stream completion.
    void project_shared(const GgmlDenseProjection* projections,int count,const float* input,
                        int tokens,int cols,int passes,uint32_t* status,hipStream_t stream);
    // Three-pass Gemma4 routed down projection and ordered top-eight reduction.
    // primary holds tokens*8*2816 floats. reduced holds tokens*2816 floats.
    void project_down_reduced(const void* weights,const float* input,float* primary,int tokens,
                              const int32_t* ids,const float* scales,const float* routes,
                              float* reduced,uint32_t* status,hipStream_t stream);
    // FP16-KV precision-exact ordered Q4_0 projections on the GGML-bound stream
    // (bypasses Q8 activation quantization; uses the existing scratch arena for
    // grouped expert routes and preserves reference_fp16 FMA/reduction order).
    void project_ordered(const void* weights,const float* input,float* output,
                         int tokens,int rows,int cols,const int32_t* ids,int experts,
                         bool per_expert_input,uint32_t* status,hipStream_t stream);
    void project_shared_ordered(const GgmlDenseProjection* projections,int count,
                                const float* input,int tokens,int cols,
                                uint32_t* status,hipStream_t stream);
    void project_down_reduced_ordered(const void* weights,const float* input,float* primary,
                                      int tokens,const int32_t* ids,const float* scales,
                                      const float* routes,float* reduced,
                                      uint32_t* status,hipStream_t stream);
private:
    struct Reduction { const float* scales; const float* routes; float* output; };
    void project_impl(const void* weights,const float* input,float* output,int tokens,int rows,
                      int cols,const int32_t* ids,int experts,bool per_expert_input,int passes,
                      uint32_t* status,hipStream_t stream,const Reduction* reduction);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
