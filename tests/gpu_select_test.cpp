#include "g4/gpu_select.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <atomic>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("gpu_select_test requirement failed: " + msg);
}

struct TempDir {
    std::filesystem::path path;

    TempDir() {
#ifdef _WIN32
        static std::atomic<uint64_t> seq{0};
        path = std::filesystem::temp_directory_path() /
               ("g4-gpu-select-test-" + std::to_string(_getpid()) + "-" + std::to_string(seq.fetch_add(1)));
        std::filesystem::create_directories(path);
#else
        std::string tmpl = (std::filesystem::temp_directory_path() / "g4-gpu-select-test-XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* created = ::mkdtemp(buf.data());
        if (!created) throw std::runtime_error("mkdtemp failed");
        path = created;
#endif
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    void write_text(const std::filesystem::path& rel, const std::string& content) const {
        const auto full = path / rel;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream out(full, std::ios::binary | std::ios::trunc);
        out << content;
        if (!out) throw std::runtime_error("failed writing file: " + full.string());
    }
};

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(std::string k, const char* val) : key(std::move(k)) {
        if (const char* cur = std::getenv(key.c_str())) {
            had_old = true;
            old_val = cur;
        }
        set(val);
    }

    ~ScopedEnv() {
        if (had_old) set(old_val.c_str());
        else set(nullptr);
    }

    void set(const char* val) const {
#ifdef _WIN32
        _putenv_s(key.c_str(), val ? val : "");
#else
        if (val) ::setenv(key.c_str(), val, 1);
        else ::unsetenv(key.c_str());
#endif
    }
};

struct SyntheticBank {
    uint32_t heap_type = 1;
    uint64_t size_bytes = 0;
};

struct SyntheticNode {
    uint32_t node_id = 0;
    uint32_t cpu_cores_count = 0;
    uint32_t simd_count = 0;
    uint32_t gfx_target_version = 0;
    uint32_t location_id = 0;
    uint32_t drm_render_minor = 0;
    std::string name;
    std::vector<SyntheticBank> banks;
};

void write_kfd_node(const TempDir& root, const SyntheticNode& n) {
    const std::filesystem::path node_dir = std::filesystem::path("nodes") / std::to_string(n.node_id);
    std::ostringstream props;
    props << "cpu_cores_count " << n.cpu_cores_count << "\n"
          << "simd_count " << n.simd_count << "\n"
          << "gfx_target_version " << n.gfx_target_version << "\n"
          << "vendor_id 4098\n"
          << "device_id 1234\n"
          << "location_id " << n.location_id << "\n"
          << "domain 0\n"
          << "drm_render_minor " << n.drm_render_minor << "\n";
    root.write_text(node_dir / "properties", props.str());
    if (!n.name.empty()) {
        root.write_text(node_dir / "name", n.name + "\n");
    }
    for (size_t i = 0; i < n.banks.size(); ++i) {
        std::ostringstream mb;
        mb << "heap_type " << n.banks[i].heap_type << "\n"
           << "size_in_bytes " << n.banks[i].size_bytes << "\n";
        root.write_text(node_dir / "mem_banks" / std::to_string(i) / "properties", mb.str());
    }
}

template <typename Fn>
std::string expect_invalid_arg(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    throw std::runtime_error(std::string("expected std::invalid_argument for: ") + label);
}

template <typename Fn>
std::string expect_runtime_error(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    throw std::runtime_error(std::string("expected std::runtime_error for: ") + label);
}

void test_decode_gfx_target() {
    require(g4::decode_kfd_gfx_target(0) == "", "decode 0");
    require(g4::decode_kfd_gfx_target(110000) == "gfx1100", "decode 110000");
    require(g4::decode_kfd_gfx_target(120000) == "gfx1200", "decode 120000");
    require(g4::decode_kfd_gfx_target(120001) == "gfx1201", "decode 120001");
    require(g4::decode_kfd_gfx_target(100305) == "gfx1035", "decode 100305");
    require(g4::decode_kfd_gfx_target(100306) == "gfx1036", "decode 100306");
    require(g4::decode_kfd_gfx_target(110003) == "gfx1103", "decode 110003");
    require(g4::decode_kfd_gfx_target(90010) == "gfx90a", "decode 90010 -> gfx90a");

    require(g4::is_supported_dgpu_arch("gfx1100"), "gfx1100 supported");
    require(g4::is_supported_dgpu_arch("gfx1200"), "gfx1200 supported");
    require(g4::is_supported_dgpu_arch("gfx1201"), "gfx1201 supported");
    require(g4::is_supported_dgpu_arch("gfx1100:xnack-"), "gfx1100 with target feature supported");
    require(!g4::is_supported_dgpu_arch("gfx1035"), "gfx1035 unsupported");
    require(!g4::is_supported_dgpu_arch("gfx1036"), "gfx1036 unsupported");
    require(!g4::is_supported_dgpu_arch("gfx1103"), "gfx1103 unsupported");
    require(g4::is_known_apu_igpu_arch("gfx1035"), "gfx1035 is known APU");
    require(g4::is_known_apu_igpu_arch("gfx1036"), "gfx1036 is known APU");
    require(g4::is_known_apu_igpu_arch("gfx1103"), "gfx1103 is known APU");
}

// Scenario 1 (Real User Report): Ryzen 5 6650H (gfx1035 iGPU GPU 0) + RX 7900 XT (gfx1100 20GB GPU 1).
void test_6650h_plus_7900xt() {
    TempDir tmp;
    // CPU node 0
    write_kfd_node(tmp, SyntheticNode{0, 12, 0, 0, 0, 0, "", {{0, 32 * kGiB}}});
    // GPU ordinal 0: Ryzen 5 6650H Radeon 660M iGPU (gfx1035, heap_type 0 system RAM only)
    write_kfd_node(tmp, SyntheticNode{1, 0, 6, 100305, 0x0400, 128, "Radeon 660M", {{0, 16 * kGiB}}});
    // GPU ordinal 1: RX 7900 XT (gfx1100, 20 GB VRAM split across public+private banks)
    write_kfd_node(tmp, SyntheticNode{2, 0, 168, 110000, 0x0300, 129, "RX 7900 XT",
                                      {{1, 16 * kGiB}, {2, 4 * kGiB}}});

    ScopedEnv clear_rocr("ROCR_VISIBLE_DEVICES", nullptr);
    ScopedEnv clear_hip("HIP_VISIBLE_DEVICES", nullptr);

    g4::GpuSelectOptions opts;
    opts.kfd_nodes_root = (tmp.path / "nodes").string();

    const auto sel = g4::apply_pre_hip_gpu_selection(opts);
    require(sel.topology.sysfs_available, "sysfs available");
    require(sel.topology.gpus.size() == 2u, "2 GPUs detected");
    require(sel.topology.gpus[0].gfx_target == "gfx1035", "GPU 0 is gfx1035");
    require(sel.topology.gpus[0].is_apu_igpu && !sel.topology.gpus[0].is_supported_dgpu, "GPU 0 is iGPU");
    require(sel.topology.gpus[1].gfx_target == "gfx1100", "GPU 1 is gfx1100");
    require(sel.topology.gpus[1].vram_bytes == 20 * kGiB, "GPU 1 VRAM sum is 20 GiB");
    require(sel.topology.gpus[1].is_supported_dgpu && !sel.topology.gpus[1].is_apu_igpu, "GPU 1 is supported dGPU");
    require(sel.topology.supported_dgpu_count == 1u, "1 supported dGPU");
    require(!sel.topology.multi_gpu && !sel.topology.heterogeneous, "not multi-gpu/heterogeneous");

    require(sel.source == g4::GpuSelectionSource::auto_sysfs, "auto_sysfs selected");
    require(sel.selected_kfd_indices == std::vector<int>{1}, "auto selects GPU 1 (7900 XT)");
    require(sel.should_set_env && sel.env_applied, "env applied before HIP");
    require(sel.env_rocr_visible_devices == "1", "ROCR_VISIBLE_DEVICES=1");
    require(sel.env_hip_visible_devices == "0", "HIP_VISIBLE_DEVICES=0");
    require(sel.parallel_device_ids == std::vector<int>{0}, "parallel device_ids={0}");

    const char* rocr_env = std::getenv("ROCR_VISIBLE_DEVICES");
    const char* hip_env = std::getenv("HIP_VISIBLE_DEVICES");
    require(rocr_env && std::string(rocr_env) == "1", "process ROCR_VISIBLE_DEVICES=1");
    require(hip_env && std::string(hip_env) == "0", "process HIP_VISIBLE_DEVICES=0");

    const std::string summary = g4::format_startup_gpu_summary(sel);
    require(summary.find("[startup] detected GPUs") != std::string::npos, "startup log prefix");
    require(summary.find("gfx1035") != std::string::npos && summary.find("gfx1100") != std::string::npos, "summary lists both arches");
    require(summary.find("ROCR_VISIBLE_DEVICES=1") != std::string::npos, "summary reports ROCR_VISIBLE_DEVICES=1");
}

// Scenario 2: 9600X (gfx1036 iGPU node 0) + RX 7900 XTX (gfx1100 24GB node 1) + R9700 (gfx1201 32GB node 2).
void test_multi_gpu_heterogeneous_rdna3_rdna4() {
    TempDir tmp;
    write_kfd_node(tmp, SyntheticNode{0, 12, 0, 0, 0, 0, "", {{0, 32 * kGiB}}});
    // GPU 0: 9600X iGPU (even if KFD reports shared GTT heap_type 1 like real Linux 6.x!)
    write_kfd_node(tmp, SyntheticNode{1, 0, 4, 100306, 0x0f00, 128, "9600X iGPU", {{1, 16 * kGiB}}});
    // GPU 1: RX 7900 XTX (gfx1100, 24 GB)
    write_kfd_node(tmp, SyntheticNode{2, 0, 192, 110000, 0x0300, 129, "RX 7900 XTX", {{1, 24 * kGiB}}});
    // GPU 2: Radeon AI PRO R9700 (gfx1201, 32 GB) — deliberately use KFD node ID 10 to also test numeric sorting!
    write_kfd_node(tmp, SyntheticNode{10, 0, 128, 120001, 0x0700, 130, "R9700", {{1, 32 * kGiB}}});

    const std::string nodes_root = (tmp.path / "nodes").string();
    ScopedEnv clear_rocr("ROCR_VISIBLE_DEVICES", nullptr);
    ScopedEnv clear_hip("HIP_VISIBLE_DEVICES", nullptr);

    // 2a. Auto selection: detects multi-GPU (2 supported) + heterogeneous (true), picks GPU 2 (32 GB R9700).
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        const auto sel = g4::select_gpus(opts);
        require(sel.topology.gpus.size() == 3u, "3 GPUs in numeric KFD order");
        require(sel.topology.gpus[2].kfd_node_id == 10u && sel.topology.gpus[2].kfd_gpu_index == 2,
                "KFD node 10 sorted after node 2");
        require(sel.topology.supported_dgpu_count == 2u, "2 supported dGPUs");
        require(sel.topology.multi_gpu, "multi_gpu=true");
        require(sel.topology.heterogeneous, "heterogeneous=true (gfx1100 + gfx1201)");
        require(sel.source == g4::GpuSelectionSource::auto_sysfs, "auto_sysfs");
        require(sel.selected_kfd_indices == std::vector<int>{2}, "auto picks GPU 2 (32GB R9700)");
        require(sel.env_rocr_visible_devices == "2" && sel.env_hip_visible_devices == "0", "auto sets ROCR=2 HIP=0");
        require(sel.parallel_device_ids == std::vector<int>{0}, "parallel device_ids={0}");
    }

    // 2b. Explicit --gpu 1 picks RX 7900 XTX (gfx1100, 24GB).
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_gpu = "1";
        const auto sel = g4::select_gpus(opts);
        require(sel.source == g4::GpuSelectionSource::cli_gpu, "cli_gpu");
        require(sel.selected_kfd_indices == std::vector<int>{1}, "--gpu 1 picks 7900 XTX");
        require(sel.should_set_env && sel.env_rocr_visible_devices == "1" && sel.env_hip_visible_devices == "0",
                "--gpu 1 sets ROCR=1 HIP=0 when env unset");
        require(sel.parallel_device_ids == std::vector<int>{0}, "parallel device_ids={0} after ROCR filter");
        require(!sel.requires_multi_gpu(), "single GPU");
    }

    // 2c. Explicit --devices 1,2 selects [1, 2] with selected_heterogeneous=true & requires_multi_gpu=true.
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_devices = "1,2";
        const auto sel = g4::select_gpus(opts);
        require(sel.source == g4::GpuSelectionSource::cli_devices, "cli_devices");
        require(sel.selected_kfd_indices == (std::vector<int>{1, 2}), "--devices 1,2 kfd indices");
        require(sel.parallel_device_ids == (std::vector<int>{1, 2}), "parallel device_ids={1,2}");
        require(sel.selected_heterogeneous, "selected_heterogeneous=true");
        require(sel.requires_multi_gpu(), "requires_multi_gpu=true");
        require(!sel.should_set_env, "do not set env when failing closed for multi-GPU");

        const std::string err = g4::format_multi_gpu_unsupported_error(sel);
        require(err.find("heterogeneous=true") != std::string::npos, "error mentions heterogeneous=true");
        require(err.find("--gpu 2") != std::string::npos, "error suggests best single GPU (--gpu 2)");
    }

    // 2d. Explicit --devices 1 (single device) behaves cleanly as single GPU.
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_devices = "1";
        const auto sel = g4::select_gpus(opts);
        require(!sel.requires_multi_gpu(), "--devices 1 is single GPU");
        require(sel.selected_kfd_indices == std::vector<int>{1}, "--devices 1 kfd index");
        require(sel.should_set_env && sel.env_rocr_visible_devices == "1" && sel.env_hip_visible_devices == "0",
                "--devices 1 sets ROCR=1 HIP=0");
        require(sel.parallel_device_ids == std::vector<int>{0}, "parallel device_ids={0}");
    }

    // 2e. --list-gpus formatting check.
    {
        std::ostringstream oss;
        g4::format_gpu_list(oss, g4::discover_gpus(nodes_root));
        const std::string text = oss.str();
        require(text.find("multi_gpu=true") != std::string::npos, "list shows multi_gpu=true");
        require(text.find("heterogeneous=true") != std::string::npos, "list shows heterogeneous=true");
        require(text.find("Auto-selection default: GPU 2 (gfx1201") != std::string::npos, "list shows GPU 2 default");
    }
}

void test_env_precedence_and_non_overwrite() {
    TempDir tmp;
    write_kfd_node(tmp, SyntheticNode{1, 0, 4, 100306, 0x0f00, 128, "iGPU", {{0, 16 * kGiB}}});
    write_kfd_node(tmp, SyntheticNode{2, 0, 192, 110000, 0x0300, 129, "7900XTX", {{1, 24 * kGiB}}});
    write_kfd_node(tmp, SyntheticNode{3, 0, 128, 120001, 0x0700, 130, "R9700", {{1, 32 * kGiB}}});
    const std::string nodes_root = (tmp.path / "nodes").string();

    // 3a. ROCR_VISIBLE_DEVICES already set -> respected untouched!
    {
        ScopedEnv set_rocr("ROCR_VISIBLE_DEVICES", "1");
        ScopedEnv clear_hip("HIP_VISIBLE_DEVICES", nullptr);

        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        const auto sel = g4::apply_pre_hip_gpu_selection(opts);
        require(sel.source == g4::GpuSelectionSource::env_visible, "env_visible source");
        require(sel.env_already_set && !sel.should_set_env && !sel.env_applied, "env never overwritten");
        require(sel.parallel_device_ids.empty(), "empty parallel_device_ids uses active HIP device");
        require(sel.selected_kfd_indices == std::vector<int>{1}, "logged kfd index from ROCR env");
        require(std::string(std::getenv("ROCR_VISIBLE_DEVICES")) == "1", "ROCR_VISIBLE_DEVICES unchanged");
        require(std::getenv("HIP_VISIBLE_DEVICES") == nullptr, "HIP_VISIBLE_DEVICES still unset");
    }

    // 3b. HIP_VISIBLE_DEVICES already set -> respected untouched!
    {
        ScopedEnv clear_rocr("ROCR_VISIBLE_DEVICES", nullptr);
        ScopedEnv set_hip("HIP_VISIBLE_DEVICES", "2");

        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_gpu = "auto"; // --gpu auto still respects existing env!
        const auto sel = g4::apply_pre_hip_gpu_selection(opts);
        require(sel.source == g4::GpuSelectionSource::env_visible, "--gpu auto respects HIP_VISIBLE_DEVICES");
        require(!sel.should_set_env && !sel.env_applied, "env not modified");
        require(std::string(std::getenv("HIP_VISIBLE_DEVICES")) == "2", "HIP_VISIBLE_DEVICES unchanged");
        require(std::getenv("ROCR_VISIBLE_DEVICES") == nullptr, "ROCR_VISIBLE_DEVICES still unset");
    }

    // 3c. Explicit --gpu 1 when ROCR_VISIBLE_DEVICES=1,2 is ALREADY set -> keep env untouched, set parallel_device_ids={1}!
    {
        ScopedEnv set_rocr("ROCR_VISIBLE_DEVICES", "1,2");
        ScopedEnv clear_hip("HIP_VISIBLE_DEVICES", nullptr);

        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_gpu = "1";
        const auto sel = g4::apply_pre_hip_gpu_selection(opts);
        require(sel.source == g4::GpuSelectionSource::cli_gpu, "cli_gpu");
        require(sel.env_already_set && !sel.should_set_env && !sel.env_applied, "env never overwritten with --gpu");
        require(sel.parallel_device_ids == std::vector<int>{1}, "parallel_device_ids={1} on visible devices");
        require(sel.selected_kfd_indices == std::vector<int>{2}, "visible index 1 maps to KFD GPU 2");
        require(std::string(std::getenv("ROCR_VISIBLE_DEVICES")) == "1,2", "ROCR_VISIBLE_DEVICES untouched");
    }
}

void test_validation_errors_and_edge_cases() {
    TempDir tmp;
    write_kfd_node(tmp, SyntheticNode{1, 0, 6, 100305, 0x0400, 128, "iGPU", {{0, 16 * kGiB}}});
    write_kfd_node(tmp, SyntheticNode{2, 0, 192, 110000, 0x0300, 129, "7900XTX-A", {{1, 24 * kGiB}}});
    write_kfd_node(tmp, SyntheticNode{3, 0, 192, 110000, 0x0500, 130, "7900XTX-B", {{1, 24 * kGiB}}});
    const std::string nodes_root = (tmp.path / "nodes").string();

    ScopedEnv clear_rocr("ROCR_VISIBLE_DEVICES", nullptr);
    ScopedEnv clear_hip("HIP_VISIBLE_DEVICES", nullptr);

    // Equal-VRAM tie-break picks lowest KFD GPU index (GPU 1 over GPU 2), homogeneous multi-GPU.
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        const auto sel = g4::select_gpus(opts);
        require(sel.topology.multi_gpu && !sel.topology.heterogeneous, "homogeneous 2x gfx1100");
        require(sel.selected_kfd_indices == std::vector<int>{1}, "tie-break selects lowest index 1");
    }

    // Conflict: --gpu + --devices rejected.
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_gpu = "1";
        opts.cli_devices = "1,2";
        const std::string msg = expect_invalid_arg([&]() { (void)g4::select_gpus(opts); }, "--gpu + --devices");
        require(msg.find("conflicting") != std::string::npos, "conflict message");
    }

    // Conflict: --gpu auto + --devices rejected too.
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_gpu = "auto";
        opts.cli_devices = "1";
        (void)expect_invalid_arg([&]() { (void)g4::select_gpus(opts); }, "--gpu auto + --devices");
    }

    // Out-of-range --gpu rejected.
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_gpu = "5";
        const std::string msg = expect_invalid_arg([&]() { (void)g4::select_gpus(opts); }, "--gpu 5 out of range");
        require(msg.find("out of range") != std::string::npos, "out of range message");
    }

    // Negative / invalid --gpu rejected.
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_gpu = "-1";
        (void)expect_invalid_arg([&]() { (void)g4::select_gpus(opts); }, "--gpu -1");
    }

    // Out-of-range / duplicate / malformed --devices rejected.
    {
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = nodes_root;
        opts.cli_devices = "1,9";
        (void)expect_invalid_arg([&]() { (void)g4::select_gpus(opts); }, "--devices 1,9");
        opts.cli_devices = "1,1";
        (void)expect_invalid_arg([&]() { (void)g4::select_gpus(opts); }, "--devices 1,1 duplicate");
        opts.cli_devices = "1,";
        (void)expect_invalid_arg([&]() { (void)g4::select_gpus(opts); }, "--devices trailing comma");
    }

    // DRM fallback when KFD mem_banks has no FB_PUBLIC/FB_PRIVATE bank.
    {
        TempDir drm_tmp;
        write_kfd_node(drm_tmp, SyntheticNode{1, 0, 128, 120000, 0x0300, 128, "RX 9060", {}});
        drm_tmp.write_text("drm/renderD128/device/mem_info_vram_total", std::to_string(16 * kGiB) + "\n");
        const auto topo = g4::discover_gpus((drm_tmp.path / "nodes").string(), (drm_tmp.path / "drm").string());
        require(topo.gpus.size() == 1u, "1 GPU with DRM fallback");
        require(topo.gpus[0].kfd_vram_bytes == 0u && topo.gpus[0].drm_vram_bytes == 16 * kGiB, "DRM fallback read");
        require(topo.gpus[0].vram_bytes == 16 * kGiB && topo.gpus[0].is_supported_dgpu, "DRM fallback makes dGPU supported");
    }

    // Unsupported-only host: auto fails closed cleanly, explicit --gpu 0 overrides.
    {
        TempDir igpu_only;
        write_kfd_node(igpu_only, SyntheticNode{1, 0, 6, 100305, 0x0400, 128, "Radeon 660M", {{0, 16 * kGiB}}});
        g4::GpuSelectOptions opts;
        opts.kfd_nodes_root = (igpu_only.path / "nodes").string();
        const std::string msg = expect_runtime_error([&]() { (void)g4::select_gpus(opts); }, "unsupported-only auto");
        require(msg.find("no supported discrete AMD GPU") != std::string::npos, "clear unsupported-only error");

        opts.cli_gpu = "0";
        const auto forced = g4::select_gpus(opts);
        require(forced.source == g4::GpuSelectionSource::cli_gpu && forced.selected_kfd_indices == std::vector<int>{0},
                "explicit --gpu 0 can force unsupported GPU");
    }
}

void test_real_host_kfd_smoke() {
    const auto topo = g4::discover_gpus();
    if (!topo.sysfs_available || topo.gpus.empty()) {
        std::cout << "[gpu_select_test] host KFD sysfs not present; skipping real-host smoke check\n";
        return;
    }

    std::ostringstream oss;
    g4::format_gpu_list(oss, topo);
    std::cout << oss.str();

    // If this host has both RX 7900 XTX (gfx1100) and Ryzen 9600X iGPU (gfx1036), verify
    // automatic selection picks gfx1100 and skips gfx1036 without touching any HIP/HSA API.
    bool has_gfx1100 = false;
    bool has_gfx1036 = false;
    int gfx1100_idx = -1;
    for (const auto& g : topo.gpus) {
        if (g.gfx_target == "gfx1100" && g.is_supported_dgpu) {
            has_gfx1100 = true;
            if (gfx1100_idx < 0) gfx1100_idx = g.kfd_gpu_index;
        }
        if (g.gfx_target == "gfx1036") {
            has_gfx1036 = true;
            require(g.is_apu_igpu && !g.is_supported_dgpu, "host gfx1036 classified as unsupported iGPU");
        }
    }
    if (has_gfx1100 && has_gfx1036) {
        g4::GpuSelectOptions opts;
        opts.env_hip_visible_devices = "";
        opts.env_rocr_visible_devices = "";
        const auto sel = g4::select_gpus(opts);
        require(sel.source == g4::GpuSelectionSource::auto_sysfs, "host auto_sysfs");
        require(sel.selected_kfd_indices.size() == 1u, "host selects 1 GPU");
        const auto& chosen = sel.topology.gpus[static_cast<size_t>(sel.selected_kfd_indices[0])];
        require(chosen.is_supported_dgpu && chosen.gfx_target != "gfx1036",
                "host auto skips gfx1036 iGPU and selects supported dGPU");
        if (topo.supported_dgpu_count == 1u) {
            require(sel.selected_kfd_indices[0] == gfx1100_idx, "host selects RX 7900 XTX over 9600X iGPU");
        }
    }
}

} // namespace

int main() {
    try {
        test_decode_gfx_target();
        test_6650h_plus_7900xt();
        test_multi_gpu_heterogeneous_rdna3_rdna4();
        test_env_precedence_and_non_overwrite();
        test_validation_errors_and_edge_cases();
        test_real_host_kfd_smoke();
        std::cout << "gpu_select_test PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "gpu_select_test FAIL: " << e.what() << "\n";
        return 1;
    }
}
