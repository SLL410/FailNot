#include "g4/gpu_select.hpp"

#if defined(_WIN32) && defined(G4_HAS_HIP)
#include <hip/hip_runtime_api.h>
#endif

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace g4 {
namespace {

std::string trim_ascii(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(b, e - b));
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string_view strip_target_features(std::string_view arch) noexcept {
    const size_t colon = arch.find(':');
    return (colon == std::string_view::npos) ? arch : arch.substr(0, colon);
}

bool parse_strict_u64(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

bool parse_strict_u32(std::string_view sv, uint32_t& out) noexcept {
    uint64_t v = 0;
    if (!parse_strict_u64(sv, v) || v > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_strict_nonneg_int(std::string_view sv, int& out) noexcept {
    uint64_t v = 0;
    if (!parse_strict_u64(sv, v) || v > static_cast<uint64_t>(std::numeric_limits<int>::max())) return false;
    out = static_cast<int>(v);
    return true;
}

std::string read_first_line(const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in) return {};
    std::string line;
    std::getline(in, line);
    return trim_ascii(line);
}

uint64_t read_u64_file(const std::filesystem::path& p) {
    const std::string text = read_first_line(p);
    uint64_t v = 0;
    return parse_strict_u64(text, v) ? v : 0u;
}

std::string get_env_string(const char* name, const std::optional<std::string>& override_val) {
    if (override_val.has_value()) return *override_val;
    if (const char* cur = std::getenv(name); cur && *cur) return std::string(cur);
    return {};
}

void set_env_if_unset(const char* name, const std::string& val) {
    if (val.empty()) return;
    if (const char* cur = std::getenv(name); cur && *cur) return;
#ifdef _WIN32
    _putenv_s(name, val.c_str());
#else
    if (const char* cur = std::getenv(name); cur && !*cur) {
        ::unsetenv(name);
    }
    ::setenv(name, val.c_str(), 0);
#endif
}

// Parses a comma-separated list of non-negative GPU indices (strict, rejects duplicates/empty tokens).
std::vector<int> parse_device_list(std::string_view raw, const char* flag_name) {
    if (raw.empty()) {
        throw std::invalid_argument(std::string(flag_name) + " requires at least one GPU index (e.g. 0 or 0,1)");
    }
    std::vector<int> out;
    std::set<int> seen;
    size_t pos = 0;
    while (pos <= raw.size()) {
        const size_t comma = raw.find(',', pos);
        const std::string_view tok = (comma == std::string_view::npos)
            ? raw.substr(pos)
            : raw.substr(pos, comma - pos);
        int id = -1;
        if (tok.empty() || !parse_strict_nonneg_int(tok, id)) {
            throw std::invalid_argument(std::string("invalid GPU index in ") + flag_name + ": '" + std::string(raw) + "'");
        }
        if (!seen.insert(id).second) {
            throw std::invalid_argument(std::string("duplicate GPU index in ") + flag_name + ": " + std::to_string(id));
        }
        out.push_back(id);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

// Best-effort parser for numeric comma-separated env vars like ROCR_VISIBLE_DEVICES="1,2".
// Returns nullopt if empty or if any token is non-numeric (e.g. GPU UUID strings).
std::optional<std::vector<int>> try_parse_env_visible_indices(std::string_view raw) {
    if (raw.empty()) return std::nullopt;
    std::vector<int> out;
    size_t pos = 0;
    while (pos <= raw.size()) {
        const size_t comma = raw.find(',', pos);
        const std::string tok = trim_ascii((comma == std::string_view::npos)
            ? raw.substr(pos)
            : raw.substr(pos, comma - pos));
        int id = -1;
        if (tok.empty() || !parse_strict_nonneg_int(tok, id)) return std::nullopt;
        out.push_back(id);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

bool compute_selected_heterogeneous(const GpuTopology& topo, const std::vector<int>& kfd_indices) {
    std::set<std::string> distinct_arches;
    for (int idx : kfd_indices) {
        if (idx >= 0 && static_cast<size_t>(idx) < topo.gpus.size()) {
            const auto& arch = topo.gpus[static_cast<size_t>(idx)].gfx_target;
            if (!arch.empty()) distinct_arches.insert(arch);
        }
    }
    return distinct_arches.size() >= 2u;
}

uint64_t bytes_to_mib(uint64_t bytes) noexcept {
    return bytes >> 20;
}

const char* gpu_status_tag(const SysfsGpuInfo& g) noexcept {
    if (g.is_supported_dgpu) return "supported";
    if (g.is_apu_igpu) return "igpu";
    return "unsupported";
}

const char* gpu_status_long(const SysfsGpuInfo& g) noexcept {
    if (g.is_supported_dgpu) return "supported-dgpu";
    if (g.is_apu_igpu) return "unsupported-igpu";
    return "unsupported-gpu";
}

} // namespace

std::string decode_kfd_gfx_target(uint32_t gfx_target_version) {
    if (gfx_target_version == 0u) return {};
    const uint32_t major = gfx_target_version / 10000u;
    const uint32_t minor = (gfx_target_version / 100u) % 100u;
    const uint32_t stepping = gfx_target_version % 100u;
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "gfx%u%x%x", major, minor, stepping);
    return std::string(buf);
}

bool is_supported_dgpu_arch(std::string_view gfx_target) noexcept {
    const std::string_view base = strip_target_features(gfx_target);
    return base == "gfx1100" || base == "gfx1200" || base == "gfx1201";
}

bool is_known_apu_igpu_arch(std::string_view gfx_target) noexcept {
    const std::string_view base = strip_target_features(gfx_target);
    return base == "gfx1033" || base == "gfx1035" || base == "gfx1036" ||
           base == "gfx1103" || base == "gfx1150" || base == "gfx1151" ||
           base == "gfx1152" || base == "gfx1153" || base == "gfx902" ||
           base == "gfx909" || base == "gfx90c";
}

const char* gpu_arch_family_label(std::string_view gfx_target) noexcept {
    const std::string_view base = strip_target_features(gfx_target);
    if (base.size() >= 5 && base.substr(0, 5) == "gfx12") return "rdna4";
    if (base.size() >= 5 && base.substr(0, 5) == "gfx11") return "rdna3";
    if (base.size() >= 6 && base.substr(0, 6) == "gfx103") return "rdna2";
    if (base.size() >= 4 && base.substr(0, 4) == "gfx9") return "cdna";
    return "unknown";
}

std::optional<int> GpuTopology::best_supported_dgpu_index() const noexcept {
    int best_idx = -1;
    uint64_t best_vram = 0;
    for (const auto& gpu : gpus) {
        if (!gpu.is_supported_dgpu) continue;
        if (best_idx < 0 || gpu.vram_bytes > best_vram ||
            (gpu.vram_bytes == best_vram && gpu.kfd_gpu_index < best_idx)) {
            best_idx = gpu.kfd_gpu_index;
            best_vram = gpu.vram_bytes;
        }
    }
    if (best_idx < 0) return std::nullopt;
    return best_idx;
}

const char* gpu_selection_source_name(GpuSelectionSource source) noexcept {
    switch (source) {
        case GpuSelectionSource::cli_gpu:             return "cli_gpu";
        case GpuSelectionSource::cli_devices:         return "cli_devices";
        case GpuSelectionSource::env_visible:         return "env";
        case GpuSelectionSource::auto_sysfs:          return "auto";
        case GpuSelectionSource::passthrough_default: return "default";
        default:                                      return "unknown";
    }
}

GpuTopology discover_gpus(const std::string& kfd_nodes_root, const std::string& drm_root) {
    GpuTopology topo{};
    std::error_code ec;
    const std::filesystem::path root_path(kfd_nodes_root);
    if (kfd_nodes_root.empty() || !std::filesystem::exists(root_path, ec) ||
        !std::filesystem::is_directory(root_path, ec)) {
#if defined(_WIN32) && defined(G4_HAS_HIP)
        if (kfd_nodes_root == kDefaultKfdNodesRoot) {
            int count = 0;
            if (hipGetDeviceCount(&count) == hipSuccess && count > 0) {
                topo.sysfs_available = true;
                topo.hip_runtime_enumerated = true;
                std::set<std::string> supported_arches;
                std::set<std::string> all_arches;
                for (int i = 0; i < count; ++i) {
                    hipDeviceProp_t prop{};
                    if (hipGetDeviceProperties(&prop, i) != hipSuccess) continue;
                    SysfsGpuInfo info{};
                    info.kfd_gpu_index = i;
                    info.kfd_node_id = static_cast<uint32_t>(i);
                    info.gfx_target = std::string(strip_target_features(prop.gcnArchName));
                    info.arch_family = gpu_arch_family_label(info.gfx_target);
                    info.name = trim_ascii(prop.name);
                    info.simd_count = static_cast<uint32_t>(std::max(0, prop.multiProcessorCount));
                    info.domain = static_cast<uint32_t>(std::max(0, prop.pciDomainID));
                    info.location_id = static_cast<uint32_t>((std::max(0, prop.pciBusID) << 8) |
                                                             (std::max(0, prop.pciDeviceID) & 0xFF));
                    info.kfd_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
                    info.vram_bytes = info.kfd_vram_bytes;
                    info.is_apu_igpu = (prop.integrated != 0) ||
                                       is_known_apu_igpu_arch(info.gfx_target) ||
                                       (info.vram_bytes == 0u);
                    info.is_supported_dgpu = is_supported_dgpu_arch(info.gfx_target) &&
                                             !info.is_apu_igpu &&
                                             (info.vram_bytes > 0u);
                    if (!info.gfx_target.empty()) {
                        all_arches.insert(info.gfx_target);
                        if (info.is_supported_dgpu) supported_arches.insert(info.gfx_target);
                    }
                    if (info.is_supported_dgpu) ++topo.supported_dgpu_count;
                    else ++topo.unsupported_gpu_count;
                    topo.gpus.push_back(std::move(info));
                }
                topo.multi_gpu = (topo.supported_dgpu_count >= 2u);
                topo.distinct_supported_arches.assign(supported_arches.begin(), supported_arches.end());
                topo.distinct_all_arches.assign(all_arches.begin(), all_arches.end());
                topo.heterogeneous = (topo.distinct_supported_arches.size() >= 2u);
            }
        }
#endif
        return topo;
    }

    const std::string effective_drm_root =
        !drm_root.empty() ? drm_root
                          : (kfd_nodes_root == kDefaultKfdNodesRoot ? std::string(kDefaultDrmRoot) : std::string{});

    struct NodeEntry {
        uint32_t id = 0;
        std::filesystem::path dir;
    };
    std::vector<NodeEntry> nodes;
    for (const auto& entry : std::filesystem::directory_iterator(root_path, ec)) {
        if (ec) break;
        if (!entry.is_directory(ec)) continue;
        uint32_t node_id = 0;
        if (!parse_strict_u32(entry.path().filename().string(), node_id)) continue;
        nodes.push_back(NodeEntry{node_id, entry.path()});
    }
    if (ec) return topo;

    topo.sysfs_available = true;
    std::sort(nodes.begin(), nodes.end(), [](const NodeEntry& a, const NodeEntry& b) {
        return a.id < b.id;
    });

    std::set<std::string> supported_arches;
    std::set<std::string> all_arches;
    int next_gpu_ordinal = 0;

    for (const auto& node : nodes) {
        const auto props_path = node.dir / "properties";
        std::ifstream in(props_path);
        if (!in) continue;

        SysfsGpuInfo info{};
        info.kfd_node_id = node.id;

        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string key;
            uint64_t val = 0;
            if (!(ls >> key >> val)) continue;
            if (key == "simd_count") info.simd_count = static_cast<uint32_t>(val);
            else if (key == "cpu_cores_count") info.cpu_cores_count = static_cast<uint32_t>(val);
            else if (key == "gfx_target_version") info.gfx_target_version = static_cast<uint32_t>(val);
            else if (key == "vendor_id") info.vendor_id = static_cast<uint32_t>(val);
            else if (key == "device_id") info.device_id = static_cast<uint32_t>(val);
            else if (key == "location_id") info.location_id = static_cast<uint32_t>(val);
            else if (key == "domain") info.domain = static_cast<uint32_t>(val);
            else if (key == "drm_render_minor") info.drm_render_minor = static_cast<uint32_t>(val);
        }

        // Skip CPU-only KFD nodes.
        if (info.simd_count == 0u || info.gfx_target_version == 0u) continue;

        info.kfd_gpu_index = next_gpu_ordinal++;
        info.gfx_target = decode_kfd_gfx_target(info.gfx_target_version);
        info.arch_family = gpu_arch_family_label(info.gfx_target);
        info.name = read_first_line(node.dir / "name");

        // Sum KFD VRAM banks (heap_type == 1 FB_PUBLIC or 2 FB_PRIVATE).
        const auto mem_banks_dir = node.dir / "mem_banks";
        std::error_code mb_ec;
        if (std::filesystem::exists(mem_banks_dir, mb_ec) && std::filesystem::is_directory(mem_banks_dir, mb_ec)) {
            for (const auto& mb : std::filesystem::directory_iterator(mem_banks_dir, mb_ec)) {
                if (mb_ec) break;
                if (!mb.is_directory(mb_ec)) continue;
                std::ifstream mbin(mb.path() / "properties");
                if (!mbin) continue;
                uint64_t heap_type = 0;
                uint64_t size_in_bytes = 0;
                bool has_heap = false;
                bool has_size = false;
                std::string mline;
                while (std::getline(mbin, mline)) {
                    std::istringstream mls(mline);
                    std::string mkey;
                    uint64_t mval = 0;
                    if (!(mls >> mkey >> mval)) continue;
                    if (mkey == "heap_type") { heap_type = mval; has_heap = true; }
                    else if (mkey == "size_in_bytes") { size_in_bytes = mval; has_size = true; }
                }
                if (has_heap && has_size && (heap_type == 1u || heap_type == 2u)) {
                    if (size_in_bytes > std::numeric_limits<uint64_t>::max() - info.kfd_vram_bytes) {
                        info.kfd_vram_bytes = std::numeric_limits<uint64_t>::max();
                    } else {
                        info.kfd_vram_bytes += size_in_bytes;
                    }
                }
            }
        }

        // Optional DRM VRAM readout (used as fallback when KFD VRAM sum is 0, and recorded for diagnostics).
        if (!effective_drm_root.empty() && info.drm_render_minor > 0u) {
            const auto drm_vram_path = std::filesystem::path(effective_drm_root) /
                                       ("renderD" + std::to_string(info.drm_render_minor)) /
                                       "device" / "mem_info_vram_total";
            info.drm_vram_bytes = read_u64_file(drm_vram_path);
        }

        info.vram_bytes = (info.kfd_vram_bytes > 0u) ? info.kfd_vram_bytes : info.drm_vram_bytes;
        info.is_apu_igpu = is_known_apu_igpu_arch(info.gfx_target) ||
                           (info.cpu_cores_count > 0u) ||
                           (info.vram_bytes == 0u);
        info.is_supported_dgpu = is_supported_dgpu_arch(info.gfx_target) &&
                                 !info.is_apu_igpu &&
                                 (info.vram_bytes > 0u);

        if (!info.gfx_target.empty()) {
            all_arches.insert(info.gfx_target);
            if (info.is_supported_dgpu) {
                supported_arches.insert(info.gfx_target);
            }
        }
        if (info.is_supported_dgpu) {
            ++topo.supported_dgpu_count;
        } else {
            ++topo.unsupported_gpu_count;
        }
        topo.gpus.push_back(std::move(info));
    }

    topo.multi_gpu = (topo.supported_dgpu_count >= 2u);
    topo.distinct_supported_arches.assign(supported_arches.begin(), supported_arches.end());
    topo.distinct_all_arches.assign(all_arches.begin(), all_arches.end());
    topo.heterogeneous = (topo.distinct_supported_arches.size() >= 2u);
    return topo;
}

GpuSelectionResult select_gpus(const GpuSelectOptions& opts) {
    const std::string cli_gpu_trim = trim_ascii(opts.cli_gpu);
    const std::string cli_dev_trim = trim_ascii(opts.cli_devices);

    if (!cli_gpu_trim.empty() && !cli_dev_trim.empty()) {
        throw std::invalid_argument(
            "conflicting GPU selection options: specify either --gpu or --devices, not both");
    }

    GpuSelectionResult res{};
    res.topology = discover_gpus(opts.kfd_nodes_root, opts.drm_root);
    res.inherited_rocr_visible_devices = get_env_string("ROCR_VISIBLE_DEVICES", opts.env_rocr_visible_devices);
    res.inherited_hip_visible_devices = get_env_string("HIP_VISIBLE_DEVICES", opts.env_hip_visible_devices);
    res.env_already_set = !res.inherited_rocr_visible_devices.empty() || !res.inherited_hip_visible_devices.empty();

    const std::optional<std::vector<int>> env_rocr_list =
        try_parse_env_visible_indices(res.inherited_rocr_visible_devices);
    const std::optional<std::vector<int>> env_hip_list =
        try_parse_env_visible_indices(res.inherited_hip_visible_devices);

    // Helper: maps a logical visible device index to physical KFD GPU index when env is already set.
    auto resolve_visible_to_kfd = [&](int vis_idx, const char* flag_name) -> std::optional<int> {
        // If HIP_VISIBLE_DEVICES is numeric, check bounds against it first.
        int rocr_slot = vis_idx;
        if (env_hip_list.has_value()) {
            if (vis_idx < 0 || static_cast<size_t>(vis_idx) >= env_hip_list->size()) {
                throw std::invalid_argument(
                    std::string(flag_name) + " index " + std::to_string(vis_idx) +
                    " is out of range for HIP_VISIBLE_DEVICES=" + res.inherited_hip_visible_devices +
                    " (valid visible range: 0.." + std::to_string(env_hip_list->size() - 1) + ")");
            }
            rocr_slot = (*env_hip_list)[static_cast<size_t>(vis_idx)];
        }
        if (env_rocr_list.has_value()) {
            if (rocr_slot < 0 || static_cast<size_t>(rocr_slot) >= env_rocr_list->size()) {
                throw std::invalid_argument(
                    std::string(flag_name) + " index " + std::to_string(vis_idx) +
                    " is out of range for ROCR_VISIBLE_DEVICES=" + res.inherited_rocr_visible_devices +
                    " (valid visible range: 0.." + std::to_string(env_rocr_list->size() - 1) + ")");
            }
            const int kfd_idx = (*env_rocr_list)[static_cast<size_t>(rocr_slot)];
            if (res.topology.sysfs_available && !res.topology.gpus.empty() &&
                (kfd_idx < 0 || static_cast<size_t>(kfd_idx) >= res.topology.gpus.size())) {
                return std::nullopt;
            }
            return kfd_idx;
        }
        if (env_hip_list.has_value() && res.topology.sysfs_available && !res.topology.gpus.empty() &&
            rocr_slot >= 0 && static_cast<size_t>(rocr_slot) < res.topology.gpus.size()) {
            return rocr_slot;
        }
        return std::nullopt;
    };

    const bool cli_gpu_is_auto = (!cli_gpu_trim.empty() && to_lower_ascii(cli_gpu_trim) == "auto");

    // 1st priority: CLI explicit --gpu <N>
    if (!cli_gpu_trim.empty() && !cli_gpu_is_auto) {
        int id = -1;
        if (!parse_strict_nonneg_int(cli_gpu_trim, id)) {
            throw std::invalid_argument(
                "invalid --gpu value '" + cli_gpu_trim + "' (expected 'auto' or non-negative GPU index; run --list-gpus)");
        }
        res.source = GpuSelectionSource::cli_gpu;
        if (!res.env_already_set) {
            if (res.topology.sysfs_available) {
                if (res.topology.gpus.empty()) {
                    throw std::invalid_argument(
                        "requested --gpu " + std::to_string(id) + " but no AMD KFD GPUs were detected in sysfs");
                }
                if (static_cast<size_t>(id) >= res.topology.gpus.size()) {
                    throw std::invalid_argument(
                        "--gpu " + std::to_string(id) + " is out of range (detected " +
                        std::to_string(res.topology.gpus.size()) + " GPU(s), valid range: 0.." +
                        std::to_string(res.topology.gpus.size() - 1) + "; run --list-gpus)");
                }
                res.selected_kfd_indices = {id};
                if (res.topology.hip_runtime_enumerated) {
                    res.should_set_env = true;
                    res.env_hip_visible_devices = std::to_string(id);
                    res.parallel_device_ids = {id};
                } else {
                    res.should_set_env = true;
                    res.env_rocr_visible_devices = std::to_string(id);
                    res.env_hip_visible_devices = "0";
                    res.parallel_device_ids = {0};
                }
            } else {
                res.parallel_device_ids = {id};
            }
        } else {
            // User already set ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES: NEVER overwrite them.
            if (auto kfd_idx = resolve_visible_to_kfd(id, "--gpu")) {
                res.selected_kfd_indices = {*kfd_idx};
            }
            res.parallel_device_ids = {id};
        }
        res.selected_heterogeneous = compute_selected_heterogeneous(res.topology, res.selected_kfd_indices);
        return res;
    }

    // 1st priority: CLI explicit --devices <0,1,...>
    if (!cli_dev_trim.empty()) {
        const std::vector<int> ids = parse_device_list(cli_dev_trim, "--devices");
        res.source = GpuSelectionSource::cli_devices;
        if (!res.env_already_set) {
            if (res.topology.sysfs_available) {
                if (res.topology.gpus.empty()) {
                    throw std::invalid_argument(
                        "requested --devices " + cli_dev_trim + " but no AMD KFD GPUs were detected in sysfs");
                }
                for (int id : ids) {
                    if (static_cast<size_t>(id) >= res.topology.gpus.size()) {
                        throw std::invalid_argument(
                            "--devices index " + std::to_string(id) + " is out of range (detected " +
                            std::to_string(res.topology.gpus.size()) + " GPU(s), valid range: 0.." +
                            std::to_string(res.topology.gpus.size() - 1) + "; run --list-gpus)");
                    }
                }
                res.selected_kfd_indices = ids;
                if (ids.size() == 1u) {
                    if (res.topology.hip_runtime_enumerated) {
                        res.should_set_env = true;
                        res.env_hip_visible_devices = std::to_string(ids[0]);
                        res.parallel_device_ids = {ids[0]};
                    } else {
                        res.should_set_env = true;
                        res.env_rocr_visible_devices = std::to_string(ids[0]);
                        res.env_hip_visible_devices = "0";
                        res.parallel_device_ids = {0};
                    }
                } else {
                    res.parallel_device_ids = ids;
                }
            } else {
                res.parallel_device_ids = ids;
            }
        } else {
            // User already set ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES: NEVER overwrite them.
            for (int id : ids) {
                if (auto kfd_idx = resolve_visible_to_kfd(id, "--devices")) {
                    res.selected_kfd_indices.push_back(*kfd_idx);
                }
            }
            res.parallel_device_ids = ids;
        }
        res.selected_heterogeneous = compute_selected_heterogeneous(res.topology, res.selected_kfd_indices);
        return res;
    }

    // 2nd priority: Environment explicit (HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES).
    if (res.env_already_set) {
        res.source = GpuSelectionSource::env_visible;
        res.should_set_env = false;
        // Record KFD indices for informative logging when determinable.
        if (env_rocr_list.has_value()) {
            if (env_hip_list.has_value()) {
                for (int h : *env_hip_list) {
                    if (h >= 0 && static_cast<size_t>(h) < env_rocr_list->size()) {
                        const int k = (*env_rocr_list)[static_cast<size_t>(h)];
                        if (k >= 0 && static_cast<size_t>(k) < res.topology.gpus.size()) {
                            res.selected_kfd_indices.push_back(k);
                        }
                    }
                }
            } else {
                for (int k : *env_rocr_list) {
                    if (k >= 0 && static_cast<size_t>(k) < res.topology.gpus.size()) {
                        res.selected_kfd_indices.push_back(k);
                    }
                }
            }
        } else if (env_hip_list.has_value()) {
            for (int k : *env_hip_list) {
                if (k >= 0 && static_cast<size_t>(k) < res.topology.gpus.size()) {
                    res.selected_kfd_indices.push_back(k);
                }
            }
        }
        res.selected_heterogeneous = compute_selected_heterogeneous(res.topology, res.selected_kfd_indices);
        return res;
    }

    // 3rd priority: Automatic KFD sysfs selection (only when neither CLI nor env is set).
    if (!res.topology.sysfs_available || res.topology.gpus.empty()) {
        res.source = GpuSelectionSource::passthrough_default;
        return res;
    }

    const auto best = res.topology.best_supported_dgpu_index();
    if (!best.has_value()) {
        std::ostringstream oss;
        oss << "no supported discrete AMD GPU (gfx1100/gfx1200/gfx1201) detected in KFD sysfs; found "
            << res.topology.gpus.size() << " unsupported GPU(s): [";
        for (size_t i = 0; i < res.topology.gpus.size(); ++i) {
            const auto& g = res.topology.gpus[i];
            if (i > 0) oss << ", ";
            oss << g.kfd_gpu_index << ":" << g.gfx_target << "/" << bytes_to_mib(g.vram_bytes)
                << "MiB/" << gpu_status_tag(g);
        }
        oss << "]. Run --list-gpus to inspect, or pass --gpu <N> / ROCR_VISIBLE_DEVICES=<N> to force a specific device.";
        throw std::runtime_error(oss.str());
    }

    res.source = GpuSelectionSource::auto_sysfs;
    res.selected_kfd_indices = {*best};
    if (res.topology.hip_runtime_enumerated) {
        res.should_set_env = true;
        res.env_hip_visible_devices = std::to_string(*best);
        res.parallel_device_ids = {*best};
    } else {
        res.should_set_env = true;
        res.env_rocr_visible_devices = std::to_string(*best);
        res.env_hip_visible_devices = "0";
        res.parallel_device_ids = {0};
    }
    res.selected_heterogeneous = false;
    return res;
}

GpuSelectionResult apply_pre_hip_gpu_selection(const GpuSelectOptions& opts) {
    GpuSelectionResult res = select_gpus(opts);
    if (res.should_set_env && !res.env_already_set && !res.requires_multi_gpu()) {
        if (!res.env_rocr_visible_devices.empty()) {
            set_env_if_unset("ROCR_VISIBLE_DEVICES", res.env_rocr_visible_devices);
        }
        if (!res.env_hip_visible_devices.empty()) {
            set_env_if_unset("HIP_VISIBLE_DEVICES", res.env_hip_visible_devices);
        }
        res.env_applied = true;
    }
#if defined(_WIN32) && defined(G4_HAS_HIP)
    if (res.topology.hip_runtime_enumerated && res.parallel_device_ids.size() == 1u) {
        (void)hipSetDevice(res.parallel_device_ids[0]);
    }
#endif
    return res;
}

void format_gpu_list(std::ostream& out, const GpuTopology& topology) {
    if (!topology.sysfs_available) {
#ifdef _WIN32
        out << "AMD HIP GPU enumeration unavailable; cannot list GPUs.\n";
#else
        out << "KFD sysfs topology unavailable (" << kDefaultKfdNodesRoot
            << " not readable); cannot enumerate AMD GPUs via sysfs.\n";
#endif
        return;
    }
    out << (topology.hip_runtime_enumerated ? "Detected AMD HIP GPUs (" : "Detected AMD KFD GPUs (")
        << topology.gpus.size() << " total, "
        << topology.supported_dgpu_count << " supported dGPU"
        << (topology.supported_dgpu_count == 1u ? "" : "s")
        << ", multi_gpu=" << (topology.multi_gpu ? "true" : "false")
        << ", heterogeneous=" << (topology.heterogeneous ? "true" : "false") << "):\n";

    if (topology.gpus.empty()) {
        out << (topology.hip_runtime_enumerated ? "  (no AMD HIP GPU devices found)\n" : "  (no AMD KFD GPU nodes found)\n");
        return;
    }

    for (const auto& g : topology.gpus) {
        out << "  [" << g.kfd_gpu_index << "] "
            << (g.gfx_target.empty() ? "unknown" : g.gfx_target)
            << " (" << g.arch_family << ")";
        if (topology.hip_runtime_enumerated && !g.name.empty()) {
            out << "  " << g.name;
        }
        out << "  VRAM=" << bytes_to_mib(g.vram_bytes) << " MiB";
        if (g.drm_vram_bytes > 0u && g.kfd_vram_bytes > 0u && g.drm_vram_bytes != g.kfd_vram_bytes) {
            out << " (drm_vram=" << bytes_to_mib(g.drm_vram_bytes) << " MiB)";
        }
        out << "  status=" << gpu_status_long(g);
        if (topology.hip_runtime_enumerated) {
            out << "  (hip_dev=" << g.kfd_gpu_index << ", cus=" << g.simd_count << ")\n";
        } else {
            out << "  (kfd_node=" << g.kfd_node_id;
            if (g.drm_render_minor > 0u) out << ", renderD" << g.drm_render_minor;
            out << ", simd=" << g.simd_count << ")\n";
        }
    }

    if (const auto best = topology.best_supported_dgpu_index()) {
        const auto& g = topology.gpus[static_cast<size_t>(*best)];
        out << "Auto-selection default: GPU " << g.kfd_gpu_index
            << " (" << g.gfx_target << ", " << bytes_to_mib(g.vram_bytes) << " MiB)\n";
    } else {
        out << "Auto-selection default: none (no supported discrete gfx1100/gfx1200/gfx1201 GPU found)\n";
    }
}

std::string format_startup_gpu_summary(const GpuSelectionResult& sel) {
    std::ostringstream oss;
    oss << "[startup] detected GPUs (";
    if (!sel.topology.sysfs_available) {
        oss << "sysfs=unavailable";
    } else {
        oss << sel.topology.gpus.size() << " total, "
            << sel.topology.supported_dgpu_count << " supported dGPU"
            << (sel.topology.supported_dgpu_count == 1u ? "" : "s")
            << ", multi_gpu=" << (sel.topology.multi_gpu ? "true" : "false")
            << ", topology_heterogeneous=" << (sel.topology.heterogeneous ? "true" : "false");
        if (!sel.topology.gpus.empty()) {
            oss << ": [";
            for (size_t i = 0; i < sel.topology.gpus.size(); ++i) {
                const auto& g = sel.topology.gpus[i];
                if (i > 0) oss << ", ";
                oss << g.kfd_gpu_index << ":" << g.gfx_target << "/" << bytes_to_mib(g.vram_bytes)
                    << "MiB/" << gpu_status_tag(g);
            }
            oss << "]";
        }
    }
    oss << ") -> selected ";

    if (sel.selected_kfd_indices.size() > 1u) {
        oss << "GPUs [";
        for (size_t i = 0; i < sel.selected_kfd_indices.size(); ++i) {
            const int idx = sel.selected_kfd_indices[i];
            if (i > 0) oss << ", ";
            if (idx >= 0 && static_cast<size_t>(idx) < sel.topology.gpus.size()) {
                const auto& g = sel.topology.gpus[static_cast<size_t>(idx)];
                oss << g.kfd_gpu_index << ":" << g.gfx_target << "/" << bytes_to_mib(g.vram_bytes) << "MiB";
            } else {
                oss << idx;
            }
        }
        oss << "]";
    } else if (sel.selected_kfd_indices.size() == 1u) {
        const int idx = sel.selected_kfd_indices[0];
        if (idx >= 0 && static_cast<size_t>(idx) < sel.topology.gpus.size()) {
            const auto& g = sel.topology.gpus[static_cast<size_t>(idx)];
            oss << "GPU " << g.kfd_gpu_index << " (" << g.gfx_target
                << ", " << bytes_to_mib(g.vram_bytes) << " MiB)";
        } else {
            oss << "GPU " << idx;
        }
    } else if (!sel.parallel_device_ids.empty()) {
        if (sel.parallel_device_ids.size() == 1u) {
            oss << "visible GPU " << sel.parallel_device_ids[0];
        } else {
            oss << "visible GPUs [";
            for (size_t i = 0; i < sel.parallel_device_ids.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << sel.parallel_device_ids[i];
            }
            oss << "]";
        }
    } else {
        oss << "default runtime GPU";
    }

    oss << " (source=" << gpu_selection_source_name(sel.source);
    if (sel.env_applied) {
        if (!sel.env_rocr_visible_devices.empty()) {
            oss << ", ROCR_VISIBLE_DEVICES=" << sel.env_rocr_visible_devices;
        }
        if (!sel.env_hip_visible_devices.empty()) {
            oss << ", HIP_VISIBLE_DEVICES=" << sel.env_hip_visible_devices;
        }
    } else if (sel.env_already_set) {
        if (!sel.inherited_rocr_visible_devices.empty()) {
            oss << ", inherited ROCR_VISIBLE_DEVICES=" << sel.inherited_rocr_visible_devices;
        }
        if (!sel.inherited_hip_visible_devices.empty()) {
            oss << ", inherited HIP_VISIBLE_DEVICES=" << sel.inherited_hip_visible_devices;
        }
    }
    const bool report_hetero = sel.requires_multi_gpu() ? sel.selected_heterogeneous : sel.topology.heterogeneous;
    oss << ", heterogeneous=" << (report_hetero ? "true" : "false") << ")";
    return oss.str();
}

std::string format_multi_gpu_unsupported_error(const GpuSelectionResult& sel) {
    std::ostringstream oss;
    oss << "multi-GPU execution across " << sel.parallel_device_ids.size()
        << " GPUs (selected=";
    for (size_t i = 0; i < sel.selected_kfd_indices.size(); ++i) {
        const int idx = sel.selected_kfd_indices[i];
        if (i > 0) oss << ",";
        if (idx >= 0 && static_cast<size_t>(idx) < sel.topology.gpus.size()) {
            const auto& g = sel.topology.gpus[static_cast<size_t>(idx)];
            oss << idx << ":" << g.gfx_target << "/" << bytes_to_mib(g.vram_bytes) << "MiB";
        } else {
            oss << idx;
        }
    }
    if (sel.selected_kfd_indices.empty()) {
        for (size_t i = 0; i < sel.parallel_device_ids.size(); ++i) {
            if (i > 0) oss << ",";
            oss << sel.parallel_device_ids[i];
        }
    }
    oss << ", heterogeneous=" << (sel.selected_heterogeneous ? "true" : "false")
        << ") is not yet enabled: multi-GPU tensor/pipeline parallelism is planned but only single-GPU execution is currently supported. "
        << "Pass --gpu ";
    if (const auto best = sel.topology.best_supported_dgpu_index()) {
        oss << *best;
    } else if (!sel.selected_kfd_indices.empty()) {
        oss << sel.selected_kfd_indices[0];
    } else if (!sel.parallel_device_ids.empty()) {
        oss << sel.parallel_device_ids[0];
    } else {
        oss << "0";
    }
    oss << " to run on a single GPU (or --list-gpus to inspect available devices).";
    return oss.str();
}

} // namespace g4
