#pragma once

#include "g4/gpu_arch.hpp"
#include <hip/hip_runtime.h>
#ifdef G4_HAS_GFX1100_LOCAL_PV
#include "local_pv_image.hpp"
#include "local_qk_image.hpp"
#endif
#include <stdexcept>
#include <string>

namespace g4::gpu::detail {
class LocalPvModule {
public:
    LocalPvModule() = default;
    ~LocalPvModule() {
        if (qk_module_) (void)hipModuleUnload(qk_module_);
        if (module_) (void)hipModuleUnload(module_);
    }
    LocalPvModule(const LocalPvModule&) = delete;
    LocalPvModule& operator=(const LocalPvModule&) = delete;

    void load_supported(bool pv = true, bool qk = true) {
#ifdef G4_HAS_GFX1100_LOCAL_PV
        // Embedded g4_local_d256_pv / g4_local_d256_qk are self-contained gfx1100 HSACOs.
        // Never load or execute them on RDNA4 (gfx12*) or other architectures.
        int device = -1;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&device) != hipSuccess ||
            hipGetDeviceProperties(&prop, device) != hipSuccess ||
            !g4::gpu_arch::is_gfx1100(prop.gcnArchName))
            return;
        if (pv) {
            check(hipModuleLoadData(&module_, local_pv_image));
            check(hipModuleGetFunction(&function_, module_, "g4_local_d256_pv"));
        }
        if (qk) {
            check(hipModuleLoadData(&qk_module_, local_qk_image));
            check(hipModuleGetFunction(&qk_function_, qk_module_, "g4_local_d256_qk"));
        }
#else
        (void)pv;
        (void)qk;
#endif
    }

    hipFunction_t function() const { return function_; }
    hipFunction_t qk() const { return qk_function_; }

private:
    static void check(hipError_t status) {
        if (status != hipSuccess)
            throw std::runtime_error(std::string("BlasLocalAttention module: ") + hipGetErrorString(status));
    }

    hipModule_t module_ = nullptr;
    hipFunction_t function_ = nullptr;
    hipModule_t qk_module_ = nullptr;
    hipFunction_t qk_function_ = nullptr;
};
} // namespace g4::gpu::detail
