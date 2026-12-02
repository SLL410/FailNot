#pragma once

#include <hip/hip_runtime.h>
#include <string_view>

// Compile-time device architecture guards for wave32 RDNA3 (gfx11) and RDNA4 (gfx12).
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && \
    (!defined(__AMDGCN_WAVEFRONT_SIZE) || (__AMDGCN_WAVEFRONT_SIZE == 32))
#define G4_DEVICE_WMMA_GFX11 1
#else
#define G4_DEVICE_WMMA_GFX11 0
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__) && \
    (!defined(__AMDGCN_WAVEFRONT_SIZE) || (__AMDGCN_WAVEFRONT_SIZE == 32))
#define G4_DEVICE_WMMA_GFX12 1
#else
#define G4_DEVICE_WMMA_GFX12 0
#endif

#define G4_DEVICE_WMMA_ANY (G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12)

namespace g4::gpu_arch {

enum class WmmaArch : int {
    unsupported = 0,
    rdna3 = 1,
    rdna4 = 2,
};

inline std::string_view strip_target_features(std::string_view gcn_arch_name) noexcept {
    const size_t colon = gcn_arch_name.find(':');
    return (colon == std::string_view::npos) ? gcn_arch_name : gcn_arch_name.substr(0, colon);
}

inline bool is_gfx1100(std::string_view gcn_arch_name) noexcept {
    return strip_target_features(gcn_arch_name) == "gfx1100";
}

inline bool is_rdna3(std::string_view gcn_arch_name) noexcept {
    const std::string_view base = strip_target_features(gcn_arch_name);
    return base.size() >= 5 && base.substr(0, 5) == "gfx11";
}

inline bool is_rdna4(std::string_view gcn_arch_name) noexcept {
    const std::string_view base = strip_target_features(gcn_arch_name);
    return base.size() >= 5 && base.substr(0, 5) == "gfx12";
}

inline bool is_supported_wmma_arch(std::string_view gcn_arch_name) noexcept {
    return is_rdna3(gcn_arch_name) || is_rdna4(gcn_arch_name);
}

inline const char* arch_family_name(std::string_view gcn_arch_name) noexcept {
    const std::string_view base = strip_target_features(gcn_arch_name);
    if (base.size() >= 5 && base.substr(0, 5) == "gfx12") return "rdna4";
    if (base.size() >= 5 && base.substr(0, 5) == "gfx11") return "rdna3";
    if (base.size() >= 6 && base.substr(0, 6) == "gfx103") return "rdna2";
    if (base.size() >= 4 && base.substr(0, 4) == "gfx9") return "cdna";
    return "unknown";
}

// Thread-local cached lookup of the active HIP device's WMMA architecture.
// Safe across multi-device host threads; avoids repeated hipGetDeviceProperties calls on hot dispatch.
inline WmmaArch current_device_wmma_arch() noexcept {
    static thread_local int cached_dev = -1;
    static thread_local WmmaArch cached_arch = WmmaArch::unsupported;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) return WmmaArch::unsupported;
    if (dev != cached_dev) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return WmmaArch::unsupported;
        WmmaArch resolved = WmmaArch::unsupported;
        if (prop.warpSize == 32) {
            if (is_rdna4(prop.gcnArchName)) resolved = WmmaArch::rdna4;
            else if (is_rdna3(prop.gcnArchName)) resolved = WmmaArch::rdna3;
        }
        cached_dev = dev;
        cached_arch = resolved;
    }
    return cached_arch;
}

inline bool current_device_is_rdna4() noexcept {
    return current_device_wmma_arch() == WmmaArch::rdna4;
}

inline bool current_device_is_rdna3() noexcept {
    return current_device_wmma_arch() == WmmaArch::rdna3;
}

} // namespace g4::gpu_arch
