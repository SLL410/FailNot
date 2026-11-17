#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>

namespace g4::gpu {
// Pinned ggml HIP matrix operators only; the project retains all model/KV control.
class GgmlPrefill {
public:
    static constexpr uint64_t workspace_bytes=256ull<<20;
    GgmlPrefill();
    ~GgmlPrefill();
    GgmlPrefill(const GgmlPrefill&)=delete;
    void project(const void* weights,const float* input,float* output,
                 int tokens,int rows,int cols,const int32_t* ids,int experts,
                 bool per_expert_input,int passes,uint32_t* status,hipStream_t stream);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
