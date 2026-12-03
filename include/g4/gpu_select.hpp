#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace g4 {

inline constexpr const char* kDefaultKfdNodesRoot = "/sys/class/kfd/kfd/topology/nodes";
inline constexpr const char* kDefaultDrmRoot = "/sys/class/drm";

// Decodes Linux KFD `gfx_target_version` (major * 10000 + minor * 100 + stepping)
// into a ROCm target name (e.g. 110000 -> "gfx1100", 120001 -> "gfx1201",
// 100305 -> "gfx1035", 100306 -> "gfx1036", 90010 -> "gfx90a").
std::string decode_kfd_gfx_target(uint32_t gfx_target_version);

// Returns true for supported discrete GPU architectures (gfx1100, gfx1200, gfx1201).
bool is_supported_dgpu_arch(std::string_view gfx_target) noexcept;

// Returns true for known integrated APU GPU architectures (e.g. gfx1035, gfx1036, gfx1103, gfx1150/1151).
bool is_known_apu_igpu_arch(std::string_view gfx_target) noexcept;

// Classifies a gfx target string into a family label ("rdna4", "rdna3", "rdna2", "cdna", "unknown").
const char* gpu_arch_family_label(std::string_view gfx_target) noexcept;

struct SysfsGpuInfo {
    int kfd_gpu_index = -1;       // 0-based KFD GPU ordinal matching ROCR_VISIBLE_DEVICES order.
    uint32_t kfd_node_id = 0;     // Numeric KFD topology directory ID.
    uint32_t gfx_target_version = 0;
    std::string gfx_target;       // e.g. "gfx1100", "gfx1201", "gfx1035", "gfx1036".
    std::string arch_family;      // "rdna3", "rdna4", "rdna2", "cdna", "unknown".
    std::string name;             // KFD node `name` file (trimmed), if present.
    uint32_t simd_count = 0;
    uint32_t cpu_cores_count = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t location_id = 0;
    uint32_t domain = 0;
    uint32_t drm_render_minor = 0;
    uint64_t kfd_vram_bytes = 0;  // Sum of KFD mem_banks with heap_type == 1 or 2.
    uint64_t drm_vram_bytes = 0;  // Optional /sys/class/drm/renderD*/device/mem_info_vram_total.
    uint64_t vram_bytes = 0;      // Effective VRAM bytes (kfd_vram_bytes if > 0, else drm_vram_bytes).
    bool is_apu_igpu = false;     // Known APU arch, combined CPU+GPU node, or 0 VRAM.
    bool is_supported_dgpu = false; // Supported dGPU arch && !is_apu_igpu && vram_bytes > 0.
};

struct GpuTopology {
    bool sysfs_available = false;
    bool hip_runtime_enumerated = false; // True on Windows when populated via hipGetDeviceProperties().
    std::vector<SysfsGpuInfo> gpus; // Sorted in ascending numeric KFD node ID order (or HIP ordinal on Windows).
    uint32_t supported_dgpu_count = 0;
    uint32_t unsupported_gpu_count = 0;
    bool multi_gpu = false;         // supported_dgpu_count >= 2.
    bool heterogeneous = false;     // >= 2 distinct supported gfx targets (e.g. gfx1100 + gfx1201).
    std::vector<std::string> distinct_supported_arches;
    std::vector<std::string> distinct_all_arches;

    // Returns index into `gpus` for the largest-VRAM supported dGPU (tie-break: lowest index),
    // or std::nullopt if no supported dGPU is present.
    std::optional<int> best_supported_dgpu_index() const noexcept;
};

enum class GpuSelectionSource : uint8_t {
    cli_gpu = 0,
    cli_devices = 1,
    env_visible = 2,
    auto_sysfs = 3,
    passthrough_default = 4,
};

const char* gpu_selection_source_name(GpuSelectionSource source) noexcept;

struct GpuSelectOptions {
    std::string cli_gpu;     // Value from --gpu ("", "auto", or non-negative integer).
    std::string cli_devices; // Value from --devices ("", or comma-separated non-negative integers).
    // Optional environment overrides for deterministic unit tests. When unset (nullopt),
    // select_gpus() reads HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES from the process env.
    std::optional<std::string> env_hip_visible_devices;
    std::optional<std::string> env_rocr_visible_devices;
    // Configurable sysfs roots for deterministic unit testing.
    // When kfd_nodes_root != kDefaultKfdNodesRoot and drm_root is empty, host /sys/class/drm
    // is NOT consulted so synthetic tests remain hermetic.
    std::string kfd_nodes_root = kDefaultKfdNodesRoot;
    std::string drm_root;
};

struct GpuSelectionResult {
    GpuTopology topology{};
    GpuSelectionSource source = GpuSelectionSource::passthrough_default;
    bool env_already_set = false;
    std::string inherited_rocr_visible_devices;
    std::string inherited_hip_visible_devices;

    // Physical KFD GPU ordinals selected when resolvable from sysfs (empty if unknown/UUID).
    std::vector<int> selected_kfd_indices;
    // Device IDs to populate in ParallelConfig::device_ids (after any ROCR/HIP env filtering).
    std::vector<int> parallel_device_ids;

    // Pre-HIP environment values to apply ONLY when env_already_set == false and single GPU selected.
    bool should_set_env = false;
    bool env_applied = false;
    std::string env_rocr_visible_devices;
    std::string env_hip_visible_devices;

    // True when selected devices span >= 2 distinct GPU architectures (e.g. gfx1100 + gfx1201).
    bool selected_heterogeneous = false;

    bool requires_multi_gpu() const noexcept { return parallel_device_ids.size() > 1u; }
};

// Scans Linux KFD sysfs topology without invoking any HIP/HSA/ROCm API.
GpuTopology discover_gpus(const std::string& kfd_nodes_root = kDefaultKfdNodesRoot,
                          const std::string& drm_root = "");

// Resolves GPU selection under strict explicit-first precedence:
//   1. CLI explicit (--gpu <N> or --devices <0,1,...>; rejects conflicting --gpu + --devices).
//   2. Process environment explicit (HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES; never overwritten).
//   3. Automatic KFD sysfs selection (filters out unsupported APU iGPUs; picks largest-VRAM supported dGPU).
// Purely reads sysfs/env and never initializes HIP/HSA.
GpuSelectionResult select_gpus(const GpuSelectOptions& opts = {});

// Runs select_gpus(opts) and applies ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES via
// setenv(..., 0) ONLY when neither env var is already set and a single GPU is selected.
// Must be invoked at the very start of main() BEFORE any HIP/ROCm runtime call.
GpuSelectionResult apply_pre_hip_gpu_selection(const GpuSelectOptions& opts = {});

// Formats human-readable GPU inventory for `--list-gpus` (pure sysfs, zero HSA/HIP calls).
void format_gpu_list(std::ostream& out, const GpuTopology& topology);

// Formats the immediate single-line `[startup] detected GPUs ... -> selected GPU ...` progress log.
std::string format_startup_gpu_summary(const GpuSelectionResult& sel);

// Formats the actionable fail-closed error message when > 1 GPU is requested via `--devices`.
std::string format_multi_gpu_unsupported_error(const GpuSelectionResult& sel);

} // namespace g4
