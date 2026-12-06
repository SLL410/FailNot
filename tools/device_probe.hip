#include "g4/gpu_arch.hpp"
#include "g4/json.hpp"
#include <hip/hip_runtime.h>
#include <iostream>
#include <stdexcept>
#include <string_view>

static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "usage: g4_device_probe\n";
        return 0;
    }
    try {
        int count = 0, driver = 0, runtime = 0;
        check(hipGetDeviceCount(&count));
        check(hipDriverGetVersion(&driver));
        check(hipRuntimeGetVersion(&runtime));
        std::cout << "{\"hip_driver_version\":" << driver << ",\"hip_runtime_version\":" << runtime << ",\"devices\":[";
        for (int i = 0; i < count; ++i) {
            check(hipSetDevice(i));
            hipDeviceProp_t p{};
            check(hipGetDeviceProperties(&p, i));
            std::size_t free = 0, total = 0;
            check(hipMemGetInfo(&free, &total));
            char pci[64]{};
            check(hipDeviceGetPCIBusId(pci, sizeof(pci), i));
            const char* family = g4::gpu_arch::arch_family_name(p.gcnArchName);
            const bool wmma_ok = g4::gpu_arch::is_supported_wmma_arch(p.gcnArchName) && (p.warpSize == 32);
            if (i) std::cout << ',';
            std::cout << "{\"index\":" << i << ",\"name\":";
            g4::json_string(std::cout, p.name);
            std::cout << ",\"gfx_target\":"; g4::json_string(std::cout, p.gcnArchName);
            std::cout << ",\"arch_family\":"; g4::json_string(std::cout, family);
            std::cout << ",\"wmma_supported\":" << (wmma_ok ? "true" : "false");
            std::cout << ",\"pci\":"; g4::json_string(std::cout, pci);
            std::cout << ",\"total_bytes\":" << total << ",\"free_bytes\":" << free
                      << ",\"compute_units\":" << p.multiProcessorCount
                      << ",\"warp_size\":" << p.warpSize << '}';
        }
        std::cout << "]}\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
