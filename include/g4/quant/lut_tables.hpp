#pragma once

// Standard GGML IQ/MXFP4 lookup tables (17.16 KiB total) and cooperative
// CTA-prologue LDS preload helpers.
// Vendored from vendor/llama.cpp/ggml/src/ggml-common.h at commit
// 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License).

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#endif

namespace g4::quant {

constexpr int kIq2xxsGridSize  = 256;
constexpr int kIq2xsGridSize   = 512;
constexpr int kIq2sGridSize    = 1024;
constexpr int kIq3xxsGridSize  = 256;
constexpr int kIq3sGridSize    = 512;
constexpr int kSignsIq2xsSize  = 128;
constexpr int kMaskIq2xsSize   = 8;
constexpr int kValuesIq4nlSize = 16;
constexpr int kValuesMxfp4Size = 16;

// Total vendored LUT footprint: 17,576 bytes (17.16 KiB).
constexpr size_t kTotalLutBytes =
    kIq2xxsGridSize * sizeof(uint64_t) +
    kIq2xsGridSize  * sizeof(uint64_t) +
    kIq2sGridSize   * sizeof(uint64_t) +
    kIq3xxsGridSize * sizeof(uint32_t) +
    kIq3sGridSize   * sizeof(uint32_t) +
    kSignsIq2xsSize * sizeof(uint8_t)  +
    kMaskIq2xsSize  * sizeof(uint8_t)  +
    kValuesIq4nlSize * sizeof(int8_t)  +
    kValuesMxfp4Size * sizeof(int8_t);

static_assert(kTotalLutBytes == 17576, "Unexpected vendored LUT table total size");

// Compile-time packed 4x32-bit constants for zero-LDS v_perm_b32 lookup on RDNA3/RDNA4.
// kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
constexpr uint32_t kIq4nlPerm0 = 0xBFAD9881u; // [-127, -104, -83, -65]
constexpr uint32_t kIq4nlPerm1 = 0xF6EADDCFu; // [ -49,  -35, -22, -10]
constexpr uint32_t kIq4nlPerm2 = 0x26190D01u; // [   1,   13,  25,  38]
constexpr uint32_t kIq4nlPerm3 = 0x71594535u; // [  53,   69,  89, 113]

// kvalues_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
constexpr uint32_t kMxfp4Perm0 = 0x03020100u; // [ 0,  1,  2,   3]
constexpr uint32_t kMxfp4Perm1 = 0x0C080604u; // [ 4,  6,  8,  12]
constexpr uint32_t kMxfp4Perm2 = 0xFDFEFF00u; // [ 0, -1, -2,  -3]
constexpr uint32_t kMxfp4Perm3 = 0xF4F8FAFCu; // [-4, -6, -8, -12]

// Device-resident LUT pointers for the active HIP device (non-RDC friendly).
struct DeviceLutTable {
    const uint64_t* iq2xxs_grid  = nullptr;
    const uint64_t* iq2xs_grid   = nullptr;
    const uint64_t* iq2s_grid    = nullptr;
    const uint32_t* iq3xxs_grid  = nullptr;
    const uint32_t* iq3s_grid    = nullptr;
    const uint8_t*  ksigns_iq2xs = nullptr;
    const uint8_t*  kmask_iq2xs  = nullptr;
    const int8_t*   kvalues_iq4nl = nullptr;
    const int8_t*   kvalues_mxfp4 = nullptr;
};

// Returns cached device pointers for the calling thread's current HIP device.
// Safe across multi-GPU hosts (per-device cached via hipGetSymbolAddress).
const DeviceLutTable& get_device_luts();

// Host-side read-only LUT pointers (for CPU reference parity tests).
const uint64_t* host_iq2xxs_grid() noexcept;
const uint64_t* host_iq2xs_grid() noexcept;
const uint64_t* host_iq2s_grid() noexcept;
const uint32_t* host_iq3xxs_grid() noexcept;
const uint32_t* host_iq3s_grid() noexcept;
const uint8_t*  host_ksigns_iq2xs() noexcept;
const uint8_t*  host_kmask_iq2xs() noexcept;
const int8_t*   host_kvalues_iq4nl() noexcept;
const int8_t*   host_kvalues_mxfp4() noexcept;

#if defined(__HIPCC__)

// Cooperative CTA-prologue LUT loader into LDS (__shared__).
// Uses 128-bit vectorized loads (uint4) when byte size is a multiple of 16.
template <typename T, int N>
__device__ __forceinline__ void load_lut_to_lds(T* __restrict__ lds,
                                                const T* __restrict__ src) {
    constexpr int kBytes = N * static_cast<int>(sizeof(T));
    if constexpr ((kBytes % 16) == 0 && alignof(T) >= 4) {
        constexpr int kVecCount = kBytes / 16;
        uint4* dst4 = reinterpret_cast<uint4*>(lds);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int i = static_cast<int>(threadIdx.x); i < kVecCount; i += static_cast<int>(blockDim.x)) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < N; i += static_cast<int>(blockDim.x)) {
            lds[i] = src[i];
        }
    }
    __syncthreads();
}

#endif // __HIPCC__

} // namespace g4::quant
