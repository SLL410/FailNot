#pragma once

#include <hip/hip_runtime.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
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

constexpr int kMaxCachedDevices = 16;

enum class WmmaArch : int {
    unsupported = 0,
    rdna3 = 1,
    rdna4 = 2,
};

enum class GpuArchFamily : uint8_t {
    unknown = 0,
    rdna2 = 1,
    rdna3 = 2,
    rdna4 = 3,
    cdna = 4,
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

inline bool is_gfx11(std::string_view gcn_arch_name) noexcept {
    return is_rdna3(gcn_arch_name);
}

inline bool is_rdna4(std::string_view gcn_arch_name) noexcept {
    const std::string_view base = strip_target_features(gcn_arch_name);
    return base.size() >= 5 && base.substr(0, 5) == "gfx12";
}

inline bool is_gfx12(std::string_view gcn_arch_name) noexcept {
    return is_rdna4(gcn_arch_name);
}

inline bool is_supported_wmma_arch(std::string_view gcn_arch_name) noexcept {
    return is_rdna3(gcn_arch_name) || is_rdna4(gcn_arch_name);
}

inline GpuArchFamily classify_arch_family(std::string_view gcn_arch_name) noexcept {
    const std::string_view base = strip_target_features(gcn_arch_name);
    if (base.size() >= 5 && base.substr(0, 5) == "gfx12") return GpuArchFamily::rdna4;
    if (base.size() >= 5 && base.substr(0, 5) == "gfx11") return GpuArchFamily::rdna3;
    if (base.size() >= 6 && base.substr(0, 6) == "gfx103") return GpuArchFamily::rdna2;
    if (base.size() >= 4 && base.substr(0, 4) == "gfx9") return GpuArchFamily::cdna;
    return GpuArchFamily::unknown;
}

inline const char* arch_family_name(GpuArchFamily family) noexcept {
    switch (family) {
        case GpuArchFamily::rdna4: return "rdna4";
        case GpuArchFamily::rdna3: return "rdna3";
        case GpuArchFamily::rdna2: return "rdna2";
        case GpuArchFamily::cdna:  return "cdna";
        case GpuArchFamily::unknown:
        default:                   return "unknown";
    }
}

inline const char* arch_family_name(std::string_view gcn_arch_name) noexcept {
    return arch_family_name(classify_arch_family(gcn_arch_name));
}

struct GpuArchInfo {
    int device_id = -1;
    int warp_size = 0;
    WmmaArch wmma_arch = WmmaArch::unsupported;
    GpuArchFamily family = GpuArchFamily::unknown;
    bool valid = false;
    bool is_gfx1100 = false;
    bool is_rdna3 = false;
    bool is_rdna4 = false;
    bool supports_wmma = false;
    char gcn_arch_name[64] = {};
    char base_arch[32] = {};
};

namespace detail {

struct DeviceCacheSlot {
    std::atomic<uint8_t> state{0}; // 0 = empty, 1 = populating, 2 = ready
    GpuArchInfo info{};
};

inline std::array<DeviceCacheSlot, kMaxCachedDevices>& device_cache() noexcept {
    static std::array<DeviceCacheSlot, kMaxCachedDevices> table{};
    return table;
}

inline GpuArchInfo populate_device_info(int dev) noexcept {
    GpuArchInfo out{};
    out.device_id = dev;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return out;
    out.valid = true;
    out.warp_size = prop.warpSize;
    size_t n = 0;
    while (n + 1 < sizeof(out.gcn_arch_name) && prop.gcnArchName[n] != '\0') {
        out.gcn_arch_name[n] = prop.gcnArchName[n];
        ++n;
    }
    out.gcn_arch_name[n] = '\0';
    const std::string_view full(out.gcn_arch_name, n);
    const std::string_view base = strip_target_features(full);
    const size_t bn = base.size() < (sizeof(out.base_arch) - 1) ? base.size() : (sizeof(out.base_arch) - 1);
    for (size_t i = 0; i < bn; ++i) out.base_arch[i] = base[i];
    out.base_arch[bn] = '\0';
    out.family = classify_arch_family(full);
    out.is_gfx1100 = is_gfx1100(full);
    out.is_rdna3 = is_rdna3(full);
    out.is_rdna4 = is_rdna4(full);
    if (prop.warpSize == 32) {
        if (out.is_rdna4) out.wmma_arch = WmmaArch::rdna4;
        else if (out.is_rdna3) out.wmma_arch = WmmaArch::rdna3;
    }
    out.supports_wmma = (out.wmma_arch != WmmaArch::unsupported);
    return out;
}

} // namespace detail

// Thread-safe per-device cached GPU architecture query (up to kMaxCachedDevices = 16).
// When device_id < 0, resolves the calling thread's active device via hipGetDevice(&dev)
// and reads slot [dev], allowing heterogeneous multi-GPU hosts (e.g., RDNA3 gfx1100 +
// RDNA4 gfx1201 in the same process) to dispatch accurately per device without lock overhead.
inline GpuArchInfo query_gpu_arch(int device_id = -1) noexcept {
    int dev = device_id;
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) return GpuArchInfo{};
    }
    if (dev >= kMaxCachedDevices) {
        return detail::populate_device_info(dev);
    }
    auto& slot = detail::device_cache()[static_cast<size_t>(dev)];
    uint8_t state = slot.state.load(std::memory_order_acquire);
    if (state == 2u) {
        return slot.info;
    }
    uint8_t expected = 0u;
    if (slot.state.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
        GpuArchInfo info = detail::populate_device_info(dev);
        if (info.valid) {
            slot.info = info;
            slot.state.store(2u, std::memory_order_release);
        } else {
            slot.state.store(0u, std::memory_order_release);
        }
        return info;
    }
    while ((state = slot.state.load(std::memory_order_acquire)) == 1u) {
        // Wait for concurrent first-time hipGetDeviceProperties population on this device ID.
    }
    if (state == 2u) {
        return slot.info;
    }
    return detail::populate_device_info(dev);
}

inline WmmaArch device_wmma_arch(int device_id = -1) noexcept {
    return query_gpu_arch(device_id).wmma_arch;
}

inline GpuArchFamily device_arch_family(int device_id = -1) noexcept {
    return query_gpu_arch(device_id).family;
}

inline bool is_gfx1100(int device_id = -1) noexcept {
    return query_gpu_arch(device_id).is_gfx1100;
}

inline bool is_gfx11(int device_id = -1) noexcept {
    return query_gpu_arch(device_id).is_rdna3;
}

inline bool is_gfx12(int device_id = -1) noexcept {
    return query_gpu_arch(device_id).is_rdna4;
}

inline bool is_rdna3(int device_id = -1) noexcept {
    return query_gpu_arch(device_id).is_rdna3;
}

inline bool is_rdna4(int device_id = -1) noexcept {
    return query_gpu_arch(device_id).is_rdna4;
}

inline bool is_supported_wmma_arch(int device_id = -1) noexcept {
    return query_gpu_arch(device_id).supports_wmma;
}

inline WmmaArch current_device_wmma_arch() noexcept {
    return query_gpu_arch(-1).wmma_arch;
}

inline bool current_device_is_rdna4() noexcept {
    return query_gpu_arch(-1).is_rdna4;
}

inline bool current_device_is_rdna3() noexcept {
    return query_gpu_arch(-1).is_rdna3;
}

} // namespace g4::gpu_arch

namespace g4 {
using gpu_arch::GpuArchFamily;
using gpu_arch::GpuArchInfo;
} // namespace g4

namespace g4::gpu {
using gpu_arch::GpuArchFamily;
using gpu_arch::GpuArchInfo;
using gpu_arch::WmmaArch;
using gpu_arch::query_gpu_arch;
using gpu_arch::device_wmma_arch;
using gpu_arch::device_arch_family;
using gpu_arch::is_gfx1100;
using gpu_arch::is_gfx11;
using gpu_arch::is_gfx12;
using gpu_arch::is_rdna3;
using gpu_arch::is_rdna4;
using gpu_arch::is_supported_wmma_arch;
using gpu_arch::current_device_wmma_arch;
using gpu_arch::current_device_is_rdna3;
using gpu_arch::current_device_is_rdna4;
} // namespace g4::gpu
