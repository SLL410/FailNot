#include "g4/model_registry.hpp"

#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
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

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(std::string("test requirement failed: ") + msg);
}

struct TempDir {
    std::filesystem::path path;

    TempDir() {
#ifdef _WIN32
        static std::atomic<uint64_t> seq{0};
        path = std::filesystem::temp_directory_path() /
               ("g4-model-registry-test-" + std::to_string(_getpid()) + "-" + std::to_string(seq.fetch_add(1)));
        std::filesystem::create_directories(path);
#else
        std::string tmpl = (std::filesystem::temp_directory_path() / "g4-model-registry-test-XXXXXX").string();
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

    std::filesystem::path write_file(const std::filesystem::path& rel, size_t bytes) const {
        const auto full = path / rel;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream out(full, std::ios::binary | std::ios::trunc);
        std::string payload(bytes, 'x');
        out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        if (!out) throw std::runtime_error("failed writing temp file: " + full.string());
        return full;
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

template <typename Fn>
std::string expect_invalid_arg(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    throw std::runtime_error(std::string("expected std::invalid_argument for: ") + label);
}

void test_directory_precedence() {
    TempDir root;
    const auto cwd = root.path / "cwd";
    const auto exe = root.path / "exe";
    const auto env_models = root.path / "env_models";
    const auto env_mmprojs = root.path / "env_mmprojs";
    const auto cli_models = root.path / "cli_models";
    const auto cli_mmprojs = root.path / "cli_mmprojs";

    std::filesystem::create_directories(cwd);
    std::filesystem::create_directories(exe / "model");
    std::filesystem::create_directories(exe / "mmproj");
    std::filesystem::create_directories(env_models);
    std::filesystem::create_directories(env_mmprojs);
    std::filesystem::create_directories(cli_models);
    std::filesystem::create_directories(cli_mmprojs);

    ScopedEnv clear_m("G4_MODEL_DIR", nullptr);
    ScopedEnv clear_v("G4_MMPROJ_DIR", nullptr);

    // 1. CWD lacks model/ and mmproj/ -> falls back to exe_dir/model and exe_dir/mmproj.
    {
        g4::ModelRegistryConfig cfg;
        cfg.cwd = cwd;
        cfg.exe_dir = exe;
        g4::ModelRegistry reg(cfg);
        require(reg.model_dir() == (exe / "model").lexically_normal(), "fallback to exe_dir/model");
        require(reg.mmproj_dir() == (exe / "mmproj").lexically_normal(), "fallback to exe_dir/mmproj");
    }

    // 2. CWD has model/ and mmproj/ -> takes precedence over exe_dir.
    std::filesystem::create_directories(cwd / "model");
    std::filesystem::create_directories(cwd / "mmproj");
    {
        g4::ModelRegistryConfig cfg;
        cfg.cwd = cwd;
        cfg.exe_dir = exe;
        g4::ModelRegistry reg(cfg);
        require(reg.model_dir() == (cwd / "model").lexically_normal(), "cwd/model takes precedence");
        require(reg.mmproj_dir() == (cwd / "mmproj").lexically_normal(), "cwd/mmproj takes precedence");
    }

    // 3. Environment variables override CWD and exe_dir defaults.
    {
        const std::string env_models_s = env_models.string();
        const std::string env_mmprojs_s = env_mmprojs.string();
        ScopedEnv env_m("G4_MODEL_DIR", env_models_s.c_str());
        ScopedEnv env_v("G4_MMPROJ_DIR", env_mmprojs_s.c_str());
        g4::ModelRegistryConfig cfg;
        cfg.cwd = cwd;
        cfg.exe_dir = exe;
        g4::ModelRegistry reg(cfg);
        require(reg.model_dir() == env_models.lexically_normal(), "G4_MODEL_DIR overrides default");
        require(reg.mmproj_dir() == env_mmprojs.lexically_normal(), "G4_MMPROJ_DIR overrides default");

        // 4. Explicit CLI --model-dir / --mmproj-dir override env vars.
        cfg.model_dir = cli_models;
        cfg.mmproj_dir = cli_mmprojs;
        g4::ModelRegistry reg_cli(cfg);
        require(reg_cli.model_dir() == cli_models.lexically_normal(), "CLI --model-dir overrides env");
        require(reg_cli.mmproj_dir() == cli_mmprojs.lexically_normal(), "CLI --mmproj-dir overrides env");
    }
}

void test_exact_paths_and_auto_single() {
    TempDir root;
    const auto cwd = root.path / "work";
    const auto outside_model = root.write_file("external/custom_checkpoint.bin", 256);
    const auto rel_model = root.write_file("work/local_ckpt.gguf", 512);
    const auto dir_model = root.write_file("work/model/Gemma-4-26B-A4B-it-Q4_0.gguf", 2048);
    root.write_file("work/model/README.md", 64); // Must be ignored.
    std::filesystem::create_directories(cwd / "model" / "nested.gguf"); // Directory, not regular file.

    g4::ModelRegistryConfig cfg;
    cfg.cwd = cwd;
    cfg.exe_dir = root.path / "bin";
    cfg.allow_env = false;
    g4::ModelRegistry reg(cfg);

    const auto listed = reg.list_models();
    require(listed.size() == 1, "only regular .gguf file is discovered");
    require(listed[0].name == "Gemma-4-26B-A4B-it-Q4_0.gguf", "discovered filename");
    require(listed[0].stem == "Gemma-4-26B-A4B-it-Q4_0", "discovered stem");
    require(listed[0].size_bytes == 2048, "discovered byte size");

    // Exact absolute and relative paths remain 100% backward-compatible.
    require(reg.resolve_model(outside_model.string()) == outside_model, "exact absolute path");
    require(reg.resolve_model("local_ckpt.gguf") == rel_model.lexically_normal(), "exact relative path");

    // Omitted and "auto" auto-select unique .gguf in model/.
    require(reg.resolve_model("") == dir_model.lexically_normal(), "omitted --model auto-selects single file");
    require(reg.resolve_model("auto") == dir_model.lexically_normal(), "--model auto selects single file");
    require(reg.resolve_model("AUTO") == dir_model.lexically_normal(), "--model AUTO case-insensitive");

    // Direct name, without extension, case-insensitive stem, and shorthand stem.
    require(reg.resolve_model("Gemma-4-26B-A4B-it-Q4_0.gguf") == dir_model.lexically_normal(), "exact basename");
    require(reg.resolve_model("Gemma-4-26B-A4B-it-Q4_0") == dir_model.lexically_normal(), "exact stem");
    require(reg.resolve_model("gemma-4-26b-a4b-it-q4_0") == dir_model.lexically_normal(), "case-insensitive stem");
    require(reg.resolve_model("gemma-4-26b-a4b-it-q4_0.GGUF") == dir_model.lexically_normal(), "case-insensitive basename");
    require(reg.resolve_model("26b-a4b-it-q4_0") == dir_model.lexically_normal(), "unique shorthand stem");

    // Nonexistent explicit path with slash must not match shorthand stem.
    const std::string err = expect_invalid_arg(
        [&]() { (void)reg.resolve_model("/does/not/exist/q4_0.gguf"); },
        "missing explicit path with separator");
    require(err.find("Gemma-4-26B-A4B-it-Q4_0.gguf") != std::string::npos, "missing error lists available models");
}

void test_shorthand_and_ambiguity() {
    TempDir root;
    const auto cwd = root.path / "work";
    const auto q4 = root.write_file("work/model/Gemma-4-26B-A4B-Q4_0.gguf", 4096);
    const auto q8 = root.write_file("work/model/Gemma-4-26B-A4B-Q8_0.gguf", 8192);

    g4::ModelRegistryConfig cfg;
    cfg.cwd = cwd;
    cfg.exe_dir = root.path / "bin";
    cfg.allow_env = false;
    g4::ModelRegistry reg(cfg);

    // Multiple files: omitted and auto must throw listing both candidates.
    const std::string err_empty = expect_invalid_arg(
        [&]() { (void)reg.resolve_model(""); }, "omitted --model with multiple files");
    require(err_empty.find("Gemma-4-26B-A4B-Q4_0.gguf") != std::string::npos, "lists q4 candidate");
    require(err_empty.find("Gemma-4-26B-A4B-Q8_0.gguf") != std::string::npos, "lists q8 candidate");

    const std::string err_auto = expect_invalid_arg(
        [&]() { (void)reg.resolve_model("auto"); }, "--model auto with multiple files");
    require(err_auto.find("Gemma-4-26B-A4B-Q4_0.gguf") != std::string::npos, "auto lists q4");
    require(err_auto.find("Gemma-4-26B-A4B-Q8_0.gguf") != std::string::npos, "auto lists q8");

    // Unique shorthand stems resolve cleanly.
    require(reg.resolve_model("q4_0") == q4.lexically_normal(), "unique shorthand q4_0");
    require(reg.resolve_model("Q8_0") == q8.lexically_normal(), "unique shorthand Q8_0");

    // Explicit .gguf filename must NOT substring-match a longer filename.
    (void)expect_invalid_arg(
        [&]() { (void)reg.resolve_model("q4_0.gguf"); },
        "explicit .gguf filename does not substring-match");
    require(reg.resolve_model("gemma-4-26b-a4b-q4_0.GGUF") == q4.lexically_normal(),
            "exact CI basename with .GGUF still resolves");

    // Exact CI stem takes precedence over substring match.
    {
        TempDir prec_root;
        const auto exact_m = prec_root.write_file("model/Gemma-4.gguf", 100);
        prec_root.write_file("model/Gemma-4-26B.gguf", 200);
        g4::ModelRegistryConfig prec_cfg;
        prec_cfg.cwd = prec_root.path;
        prec_cfg.exe_dir = prec_root.path / "bin";
        prec_cfg.allow_env = false;
        g4::ModelRegistry prec_reg(prec_cfg);
        require(prec_reg.resolve_model("GEMMA-4") == exact_m.lexically_normal(),
                "exact CI stem takes precedence over substring");
    }

    // Missing absolute path /tmp/.../foo must NOT silently append .gguf and resolve /tmp/.../foo.gguf.
    {
        const auto abs_gguf = root.write_file("external/foo.gguf", 128);
        const std::string abs_without_ext = (root.path / "external" / "foo").string();
        (void)expect_invalid_arg(
            [&]() { (void)reg.resolve_model(abs_without_ext); },
            "missing absolute path must not resolve <abs>.gguf");
        // Exact absolute path with .gguf still resolves via Step (a).
        require(reg.resolve_model(abs_gguf.string()) == abs_gguf, "exact absolute .gguf resolves");
    }

    // Ambiguous shorthand throws error listing candidates.
    const std::string err_amb = expect_invalid_arg(
        [&]() { (void)reg.resolve_model("gemma-4-26b"); }, "ambiguous shorthand stem");
    require(err_amb.find("ambiguous") != std::string::npos, "ambiguous error wording");
    require(err_amb.find("Gemma-4-26B-A4B-Q4_0.gguf") != std::string::npos, "ambiguous lists q4");
    require(err_amb.find("Gemma-4-26B-A4B-Q8_0.gguf") != std::string::npos, "ambiguous lists q8");

    // Ambiguous case-insensitive exact basename (Linux case-sensitive FS).
    TempDir case_root;
    case_root.write_file("model/Alpha.gguf", 100);
    case_root.write_file("model/alpha.gguf", 200);
    g4::ModelRegistryConfig case_cfg;
    case_cfg.cwd = case_root.path;
    case_cfg.exe_dir = case_root.path / "bin";
    case_cfg.allow_env = false;
    g4::ModelRegistry case_reg(case_cfg);
    if (case_reg.list_models().size() == 2) {
        const std::string err_ci = expect_invalid_arg(
            [&]() { (void)case_reg.resolve_model("ALPHA"); }, "ambiguous case-insensitive exact stem");
        require(err_ci.find("Alpha.gguf") != std::string::npos &&
                err_ci.find("alpha.gguf") != std::string::npos,
                "case-insensitive ambiguity lists both files");
    }

    // Empty model directory error.
    TempDir empty_root;
    std::filesystem::create_directories(empty_root.path / "model");
    g4::ModelRegistryConfig empty_cfg;
    empty_cfg.cwd = empty_root.path;
    empty_cfg.exe_dir = empty_root.path / "bin";
    empty_cfg.allow_env = false;
    g4::ModelRegistry empty_reg(empty_cfg);
    const std::string err_none = expect_invalid_arg(
        [&]() { (void)empty_reg.resolve_model(""); }, "empty model_dir");
    require(err_none.find("no .gguf model found") != std::string::npos, "empty model dir message");
}

void test_mmproj_omitted_vs_auto() {
    TempDir root;
    const auto cwd = root.path / "work";
    const auto p1 = root.write_file("work/mmproj/mmproj-gemma4-f16.gguf", 1024 * 1024);

    g4::ModelRegistryConfig cfg;
    cfg.cwd = cwd;
    cfg.exe_dir = root.path / "bin";
    cfg.allow_env = false;
    g4::ModelRegistry reg(cfg);

    // Omitted --mmproj MUST remain std::nullopt (text-only, +0 B VRAM) even when a unique projector exists!
    require(!reg.resolve_mmproj("").has_value(), "omitted --mmproj stays text-only with 1 file present");

    // Explicit --mmproj auto selects the unique projector.
    const auto auto_p = reg.resolve_mmproj("auto");
    require(auto_p.has_value() && *auto_p == p1.lexically_normal(), "--mmproj auto selects unique projector");

    // Exact path, name without .gguf, and shorthand stem work.
    require(reg.resolve_mmproj(p1.string()) == p1, "--mmproj exact path");
    require(reg.resolve_mmproj("mmproj-gemma4-f16") == p1.lexically_normal(), "--mmproj stem");
    require(reg.resolve_mmproj("f16") == p1.lexically_normal(), "--mmproj shorthand");

    // Add a second projector: omitted STILL returns nullopt, while "auto" throws listing both.
    const auto p2 = root.write_file("work/mmproj/mmproj-gemma4-bf16.gguf", 2 * 1024 * 1024);
    require(!reg.resolve_mmproj("").has_value(), "omitted --mmproj stays text-only with multiple files");
    const std::string err_auto = expect_invalid_arg(
        [&]() { (void)reg.resolve_mmproj("auto"); }, "--mmproj auto with 2 projectors");
    require(err_auto.find("mmproj-gemma4-f16.gguf") != std::string::npos, "mmproj auto lists f16");
    require(err_auto.find("mmproj-gemma4-bf16.gguf") != std::string::npos, "mmproj auto lists bf16");
    require(reg.resolve_mmproj("bf16") == p2.lexically_normal(), "--mmproj shorthand resolves bf16");

    // Empty mmproj directory: omitted still returns nullopt, auto throws.
    TempDir empty_root;
    std::filesystem::create_directories(empty_root.path / "mmproj");
    g4::ModelRegistryConfig empty_cfg;
    empty_cfg.cwd = empty_root.path;
    empty_cfg.exe_dir = empty_root.path / "bin";
    empty_cfg.allow_env = false;
    g4::ModelRegistry empty_reg(empty_cfg);
    require(!empty_reg.resolve_mmproj("").has_value(), "omitted --mmproj in empty dir stays text-only");
    const std::string err_empty = expect_invalid_arg(
        [&]() { (void)empty_reg.resolve_mmproj("auto"); }, "--mmproj auto in empty dir");
    require(err_empty.find("no .gguf mmproj found") != std::string::npos, "empty mmproj dir message");
}

void test_symlink_and_inventory_format() {
    TempDir root;
    const auto target = root.write_file("external/real-model.gguf", 1536);
    std::filesystem::create_directories(root.path / "work" / "model");
    std::filesystem::create_directories(root.path / "work" / "mmproj");
#ifndef _WIN32
    std::filesystem::create_symlink(target, root.path / "work" / "model" / "linked-model.gguf");
    std::filesystem::create_symlink(root.path / "external" / "does-not-exist.gguf",
                                    root.path / "work" / "model" / "broken-link.gguf");
#else
    root.write_file("work/model/linked-model.gguf", 1536);
#endif
    root.write_file("work/model/.gguf", 64); // Hidden ".gguf" file must be ignored & rejected.
    root.write_file("work/mmproj/vision-proj.gguf", 4096);

    g4::ModelRegistryConfig cfg;
    cfg.cwd = root.path / "work";
    cfg.exe_dir = root.path / "bin";
    cfg.allow_env = false;
    g4::ModelRegistry reg(cfg);

    const auto models = reg.list_models();
    require(models.size() == 1 && models[0].name == "linked-model.gguf" && models[0].size_bytes == 1536,
            "symlinked .gguf discovered with target size; broken symlink and .gguf ignored");
    require(reg.resolve_model("linked-model") == (root.path / "work" / "model" / "linked-model.gguf").lexically_normal(),
            "symlinked .gguf resolves by stem");
    (void)expect_invalid_arg(
        [&]() { (void)reg.resolve_model(".gguf"); },
        "hidden .gguf file rejected in Step (b)");
    (void)expect_invalid_arg(
        [&]() { (void)reg.resolve_model("broken-link.gguf"); },
        "broken symlink rejected");

    require(g4::format_byte_size(512) == "512 B", "format_byte_size bytes");
    require(g4::format_byte_size(1536) == "1.50 KiB", "format_byte_size KiB");
    require(g4::format_byte_size(2ull << 20) == "2.00 MiB", "format_byte_size MiB");
    require(g4::format_byte_size(3ull << 30) == "3.00 GiB", "format_byte_size GiB");

    const std::string inv = g4::format_discovered_inventory(reg);
    require(inv.find("linked-model.gguf (1.50 KiB)") != std::string::npos, "inventory lists model with size");
    require(inv.find("vision-proj.gguf (4.00 KiB)") != std::string::npos, "inventory lists mmproj with size");
}

void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_gguf_string(std::vector<uint8_t>& buf, std::string_view s) {
    append_u64_le(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

std::filesystem::path write_minimal_gguf(
    const TempDir& root,
    const std::filesystem::path& rel,
    std::string_view arch,
    std::optional<uint32_t> embedding_length_out,
    bool include_arrays = true) {
    std::vector<uint8_t> buf;
    // GGUF v3 header: magic, version=3, n_tensors=0, n_kv=...
    append_u32_le(buf, 0x46554747u);
    append_u32_le(buf, 3u);
    append_u64_le(buf, 0u);
    const uint64_t n_kv = 1u + (include_arrays ? 2u : 0u) + (embedding_length_out.has_value() ? 1u : 0u);
    append_u64_le(buf, n_kv);

    // KV 1: general.architecture (STRING = 8)
    append_gguf_string(buf, "general.architecture");
    append_u32_le(buf, 8u);
    append_gguf_string(buf, arch);

    if (include_arrays) {
        // KV 2: uint32 array (ARRAY = 9, elem = UINT32 = 4) to exercise scalar-array skip
        append_gguf_string(buf, "gemma4-assistant.attention.head_count_kv");
        append_u32_le(buf, 9u);
        append_u32_le(buf, 4u);
        append_u64_le(buf, 4u);
        append_u32_le(buf, 8u);
        append_u32_le(buf, 8u);
        append_u32_le(buf, 8u);
        append_u32_le(buf, 2u);

        // KV 3: string array (ARRAY = 9, elem = STRING = 8) to exercise string-array skip
        append_gguf_string(buf, "dummy.tags");
        append_u32_le(buf, 9u);
        append_u32_le(buf, 8u);
        append_u64_le(buf, 2u);
        append_gguf_string(buf, "alpha");
        append_gguf_string(buf, "beta");
    }

    if (embedding_length_out.has_value()) {
        append_gguf_string(buf, "gemma4-assistant.embedding_length_out");
        append_u32_le(buf, 4u); // UINT32
        append_u32_le(buf, *embedding_length_out);
    }

    const auto full = root.path / rel;
    std::filesystem::create_directories(full.parent_path());
    std::ofstream out(full, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!out) throw std::runtime_error("failed writing minimal GGUF: " + full.string());
    return full;
}

void test_resolve_mtp_disambiguation() {
    TempDir root;
    const auto cwd = root.path / "work";

    // Populate model/ with base 26B & 31B checkpoints, BOTH 26B & 31B MTP checkpoints, and a dummy non-GGUF.
    write_minimal_gguf(root, "work/model/gemma-4-26B-A4B-it-Q4_0.gguf", "gemma4", std::nullopt);
    write_minimal_gguf(root, "work/model/gemma-4-31B-it-Q4_0.gguf", "gemma4", std::nullopt);
    const auto mtp_26b = write_minimal_gguf(
        root, "work/model/mtp-gemma-4-26B-A4B-it-Q4_0.gguf", "gemma4-assistant", 2816u);
    const auto mtp_31b = write_minimal_gguf(
        root, "work/model/mtp-gemma-4-31B-it-Q4_0.gguf", "gemma4-assistant", 5376u);
    root.write_file("work/model/not-a-real-gguf.gguf", 128);
    const auto ext_mtp = write_minimal_gguf(
        root, "external/custom-mtp.gguf", "gemma4-assistant", 2816u, false);

    g4::ModelRegistryConfig cfg;
    cfg.cwd = cwd;
    cfg.exe_dir = root.path / "bin";
    cfg.allow_env = false;
    g4::ModelRegistry reg(cfg);

    // Empty arg MUST remain std::nullopt (MTP detached, +0 B VRAM).
    require(!reg.resolve_mtp("", 2816u).has_value(), "empty --mtp-model returns nullopt (26B)");
    require(!reg.resolve_mtp("", 5376u).has_value(), "empty --mtp-model returns nullopt (31B)");
    require(!reg.resolve_mtp("", 0u).has_value(), "empty --mtp-model returns nullopt (0)");

    // "auto" disambiguates 26B (2816) vs 31B (5376) cleanly via GGUF header metadata!
    require(reg.resolve_mtp("auto", 2816u) == mtp_26b.lexically_normal(),
            "--mtp-model auto selects 26B MTP for hidden_dim=2816");
    require(reg.resolve_mtp("AUTO", 5376u) == mtp_31b.lexically_normal(),
            "--mtp-model AUTO selects 31B MTP for hidden_dim=5376");

    // "auto" with target_hidden_dim=0 sees both MTP checkpoints and throws ambiguous (excluding base models).
    const std::string err_auto_0 = expect_invalid_arg(
        [&]() { (void)reg.resolve_mtp("auto", 0u); }, "--mtp-model auto with hidden_dim=0 and 2 MTPs");
    require(err_auto_0.find("mtp-gemma-4-26B-A4B-it-Q4_0.gguf") != std::string::npos, "auto(0) lists 26B MTP");
    require(err_auto_0.find("mtp-gemma-4-31B-it-Q4_0.gguf") != std::string::npos, "auto(0) lists 31B MTP");
    require(err_auto_0.find("gemma-4-26B-A4B-it-Q4_0.gguf") == std::string::npos ||
            err_auto_0.find("mtp-gemma-4-26B-A4B-it-Q4_0.gguf") != std::string::npos,
            "auto(0) reports MTP candidates");

    // "auto" with mismatched hidden_dim throws clearly.
    const std::string err_auto_miss = expect_invalid_arg(
        [&]() { (void)reg.resolve_mtp("auto", 4096u); }, "--mtp-model auto with unmatched hidden_dim");
    require(err_auto_miss.find("embedding_length_out=4096") != std::string::npos,
            "unmatched auto error mentions requested embedding_length_out");
    require(err_auto_miss.find("embedding_length_out=2816") != std::string::npos,
            "unmatched auto error lists discovered 2816 MTP");

    // Shorthand disambiguation ("mtp", "q4_0", "26b", "31b"):
    require(reg.resolve_mtp("mtp", 2816u) == mtp_26b.lexically_normal(),
            "shorthand 'mtp' disambiguates to 26B MTP");
    require(reg.resolve_mtp("mtp", 5376u) == mtp_31b.lexically_normal(),
            "shorthand 'mtp' disambiguates to 31B MTP");
    require(reg.resolve_mtp("q4_0", 2816u) == mtp_26b.lexically_normal(),
            "shorthand 'q4_0' ignores base models & 31B MTP");
    require(reg.resolve_mtp("26b", 2816u) == mtp_26b.lexically_normal(),
            "shorthand '26b' ignores base 26B model");
    require(reg.resolve_mtp("31b", 5376u) == mtp_31b.lexically_normal(),
            "shorthand '31b' ignores base 31B model");

    // Shorthand matching only wrong-hidden-dim MTP fails cleanly!
    const std::string err_mismatch = expect_invalid_arg(
        [&]() { (void)reg.resolve_mtp("31b", 2816u); }, "shorthand 31b with target_hidden_dim=2816");
    require(err_mismatch.find("embedding_length_out=2816") != std::string::npos,
            "mismatched shorthand mentions expected embedding_length_out");

    // Shorthand with target_hidden_dim=0 and 2 MTPs throws ambiguous.
    (void)expect_invalid_arg(
        [&]() { (void)reg.resolve_mtp("mtp", 0u); }, "shorthand 'mtp' ambiguous when hidden_dim=0");

    // Exact path (outside model_dir_), direct lookup in model_dir_, and exact CI stem:
    require(reg.resolve_mtp(ext_mtp.string(), 2816u) == ext_mtp,
            "exact absolute path returned as-is");
    require(reg.resolve_mtp("mtp-gemma-4-26B-A4B-it-Q4_0.gguf", 2816u) == mtp_26b.lexically_normal(),
            "direct basename lookup in model_dir_");
    require(reg.resolve_mtp("mtp-gemma-4-26B-A4B-it-Q4_0", 2816u) == mtp_26b.lexically_normal(),
            "direct stem lookup in model_dir_");
    require(reg.resolve_mtp("MTP-GEMMA-4-31B-IT-Q4_0", 5376u) == mtp_31b.lexically_normal(),
            "case-insensitive exact stem match");

    // Nonexistent explicit path with slash must not match shorthand.
    (void)expect_invalid_arg(
        [&]() { (void)reg.resolve_mtp("/no/such/mtp.gguf", 2816u); },
        "missing explicit path with separator");

    // Single MTP file in directory works with target_hidden_dim=0 and matching dim, rejects wrong dim.
    {
        TempDir single_root;
        write_minimal_gguf(single_root, "model/gemma-4-26B-A4B-it-Q4_0.gguf", "gemma4", std::nullopt);
        const auto only_mtp = write_minimal_gguf(
            single_root, "model/mtp-gemma-4-26B-A4B-it-Q4_0.gguf", "gemma4-assistant", 2816u);
        g4::ModelRegistryConfig scfg;
        scfg.cwd = single_root.path;
        scfg.exe_dir = single_root.path / "bin";
        scfg.allow_env = false;
        g4::ModelRegistry sreg(scfg);
        require(sreg.resolve_mtp("auto", 0u) == only_mtp.lexically_normal(),
                "single MTP resolves with auto and hidden_dim=0");
        require(sreg.resolve_mtp("auto", 2816u) == only_mtp.lexically_normal(),
                "single MTP resolves with auto and hidden_dim=2816");
        (void)expect_invalid_arg(
            [&]() { (void)sreg.resolve_mtp("auto", 5376u); },
            "single 26B MTP rejected when target_hidden_dim=5376");
    }

    // Truncated / corrupt GGUF files after general.architecture="gemma4-assistant" MUST be ignored!
    {
        TempDir corrupt_root;
        auto write_raw = [&](const std::filesystem::path& rel, const std::vector<uint8_t>& bytes) {
            const auto full = corrupt_root.path / rel;
            std::filesystem::create_directories(full.parent_path());
            std::ofstream out(full, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            if (!out) throw std::runtime_error("failed writing corrupt GGUF");
        };

        // Case A: KV #0 general.architecture="gemma4-assistant", KV #1 string whose length exceeds EOF.
        {
            std::vector<uint8_t> buf;
            append_u32_le(buf, 0x46554747u);
            append_u32_le(buf, 3u);
            append_u64_le(buf, 0u);
            append_u64_le(buf, 2u);
            append_gguf_string(buf, "general.architecture");
            append_u32_le(buf, 8u);
            append_gguf_string(buf, "gemma4-assistant");
            append_gguf_string(buf, "general.name");
            append_u32_le(buf, 8u);
            append_u64_le(buf, 99999u); // Truncated past EOF!
            buf.push_back('x');
            write_raw("model/trunc-string-mtp.gguf", buf);
        }

        // Case B: KV #0 general.architecture="gemma4-assistant", KV #1 array whose byte size exceeds EOF.
        {
            std::vector<uint8_t> buf;
            append_u32_le(buf, 0x46554747u);
            append_u32_le(buf, 3u);
            append_u64_le(buf, 0u);
            append_u64_le(buf, 2u);
            append_gguf_string(buf, "general.architecture");
            append_u32_le(buf, 8u);
            append_gguf_string(buf, "gemma4-assistant");
            append_gguf_string(buf, "dummy.arr");
            append_u32_le(buf, 9u);
            append_u32_le(buf, 4u);     // UINT32 elements
            append_u64_le(buf, 10000u); // 40000 bytes past EOF!
            write_raw("model/trunc-array-mtp.gguf", buf);
        }

        // Case C: KV #0 general.architecture="gemma4-assistant", KV #1 embedding_length_out wrong type (STRING).
        {
            std::vector<uint8_t> buf;
            append_u32_le(buf, 0x46554747u);
            append_u32_le(buf, 3u);
            append_u64_le(buf, 0u);
            append_u64_le(buf, 2u);
            append_gguf_string(buf, "general.architecture");
            append_u32_le(buf, 8u);
            append_gguf_string(buf, "gemma4-assistant");
            append_gguf_string(buf, "gemma4-assistant.embedding_length_out");
            append_u32_le(buf, 8u); // STRING instead of integer
            append_gguf_string(buf, "bad");
            write_raw("model/bad-type-mtp.gguf", buf);
        }

        g4::ModelRegistryConfig ccfg;
        ccfg.cwd = corrupt_root.path;
        ccfg.exe_dir = corrupt_root.path / "bin";
        ccfg.allow_env = false;
        g4::ModelRegistry creg(ccfg);

        // None of the corrupt/truncated files may match "auto" (with hidden_dim=0 or 2816) or shorthand!
        (void)expect_invalid_arg(
            [&]() { (void)creg.resolve_mtp("auto", 0u); },
            "corrupt/truncated GGUFs rejected for auto(0)");
        (void)expect_invalid_arg(
            [&]() { (void)creg.resolve_mtp("auto", 2816u); },
            "corrupt/truncated GGUFs rejected for auto(2816)");
        (void)expect_invalid_arg(
            [&]() { (void)creg.resolve_mtp("mtp", 0u); },
            "corrupt/truncated GGUFs rejected for shorthand(0)");

        // Adding one valid 26B MTP alongside the corrupt ones selects ONLY the valid one cleanly!
        const auto valid_mtp = write_minimal_gguf(
            corrupt_root, "model/valid-26b-mtp.gguf", "gemma4-assistant", 2816u);
        require(creg.resolve_mtp("auto", 0u) == valid_mtp.lexically_normal(),
                "auto(0) ignores corrupt GGUFs and selects the single valid MTP");
        require(creg.resolve_mtp("auto", 2816u) == valid_mtp.lexically_normal(),
                "auto(2816) ignores corrupt GGUFs and selects the single valid MTP");
        require(creg.resolve_mtp("mtp", 0u) == valid_mtp.lexically_normal(),
                "shorthand(0) ignores corrupt GGUFs and selects the single valid MTP");
    }

    // Regression: truncated KVs or tensor headers AFTER both general.architecture and
    // embedding_length_out have already been seen MUST still be rejected!
    {
        TempDir trunc_root;
        auto write_raw = [&](const std::filesystem::path& rel, const std::vector<uint8_t>& bytes) {
            const auto full = trunc_root.path / rel;
            std::filesystem::create_directories(full.parent_path());
            std::ofstream out(full, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            if (!out) throw std::runtime_error("failed writing truncated regression GGUF");
            return full;
        };

        // Case D: First 2 KVs are valid (arch="gemma4-assistant" + embedding_length_out=5376),
        //         followed by a truncated 3rd KV entry!
        {
            std::vector<uint8_t> buf;
            append_u32_le(buf, 0x46554747u);
            append_u32_le(buf, 3u);
            append_u64_le(buf, 0u); // n_tensors = 0
            append_u64_le(buf, 3u); // n_kv = 3
            append_gguf_string(buf, "general.architecture");
            append_u32_le(buf, 8u);
            append_gguf_string(buf, "gemma4-assistant");
            append_gguf_string(buf, "gemma4-assistant.embedding_length_out");
            append_u32_le(buf, 4u);
            append_u32_le(buf, 5376u);
            // KV #3 truncated mid-string value past EOF
            append_gguf_string(buf, "general.description");
            append_u32_le(buf, 8u);
            append_u64_le(buf, 4096u);
            buf.push_back('a');
            write_raw("model/trunc-after-2kvs-31b-mtp.gguf", buf);
        }

        // Case E: All KVs valid (arch + embedding_length_out=5376), n_tensors=1,
        //         truncated inside tensor info header (missing dtype + offset)!
        {
            std::vector<uint8_t> buf;
            append_u32_le(buf, 0x46554747u);
            append_u32_le(buf, 3u);
            append_u64_le(buf, 1u); // n_tensors = 1
            append_u64_le(buf, 2u); // n_kv = 2
            append_gguf_string(buf, "general.architecture");
            append_u32_le(buf, 8u);
            append_gguf_string(buf, "gemma4-assistant");
            append_gguf_string(buf, "gemma4-assistant.embedding_length_out");
            append_u32_le(buf, 4u);
            append_u32_le(buf, 5376u);
            // Tensor #0 header truncated after dim0 (missing dtype + offset!)
            append_gguf_string(buf, "output_norm.weight");
            append_u32_le(buf, 1u);   // n_dims = 1
            append_u64_le(buf, 1024u); // dim0 = 1024
            write_raw("model/trunc-tensor-hdr-31b-mtp.gguf", buf);
        }

        // Case F: All KVs & tensor info header valid (n_tensors=1, F32[16] = 64 B),
        //         but truncated before aligned data section / tensor payload ends!
        {
            std::vector<uint8_t> buf;
            append_u32_le(buf, 0x46554747u);
            append_u32_le(buf, 3u);
            append_u64_le(buf, 1u); // n_tensors = 1
            append_u64_le(buf, 2u); // n_kv = 2
            append_gguf_string(buf, "general.architecture");
            append_u32_le(buf, 8u);
            append_gguf_string(buf, "gemma4-assistant");
            append_gguf_string(buf, "gemma4-assistant.embedding_length_out");
            append_u32_le(buf, 4u);
            append_u32_le(buf, 5376u);
            append_gguf_string(buf, "output_norm.weight");
            append_u32_le(buf, 1u);  // n_dims = 1
            append_u64_le(buf, 16u); // dim0 = 16
            append_u32_le(buf, 0u);  // F32 (64 bytes)
            append_u64_le(buf, 0u);  // offset = 0
            // Pad to 32-byte alignment, then write only 16 of 64 payload bytes!
            while ((buf.size() & 31u) != 0u) buf.push_back(0u);
            buf.insert(buf.end(), 16u, 0u);
            write_raw("model/trunc-tensor-payload-31b-mtp.gguf", buf);
        }

        // Valid 31B assistant WITH a complete tensor header, alignment padding, and payload.
        std::filesystem::path valid_31b_mtp;
        {
            std::vector<uint8_t> buf;
            append_u32_le(buf, 0x46554747u);
            append_u32_le(buf, 3u);
            append_u64_le(buf, 1u); // n_tensors = 1
            append_u64_le(buf, 2u); // n_kv = 2
            append_gguf_string(buf, "general.architecture");
            append_u32_le(buf, 8u);
            append_gguf_string(buf, "gemma4-assistant");
            append_gguf_string(buf, "gemma4-assistant.embedding_length_out");
            append_u32_le(buf, 4u);
            append_u32_le(buf, 5376u);
            append_gguf_string(buf, "output_norm.weight");
            append_u32_le(buf, 1u);  // n_dims = 1
            append_u64_le(buf, 16u); // dim0 = 16
            append_u32_le(buf, 0u);  // F32 (64 bytes)
            append_u64_le(buf, 0u);  // offset = 0
            while ((buf.size() & 31u) != 0u) buf.push_back(0u);
            buf.insert(buf.end(), 64u, 0u);
            valid_31b_mtp = write_raw("model/valid-31b-mtp.gguf", buf);
        }

        g4::ModelRegistryConfig tcfg;
        tcfg.cwd = trunc_root.path;
        tcfg.exe_dir = trunc_root.path / "bin";
        tcfg.allow_env = false;
        g4::ModelRegistry treg(tcfg);

        require(treg.resolve_mtp("auto", 5376u) == valid_31b_mtp.lexically_normal(),
                "auto(5376) rejects post-KV/tensor-header/payload-truncated GGUFs and selects valid 31B MTP");
        require(treg.resolve_mtp("auto", 0u) == valid_31b_mtp.lexically_normal(),
                "auto(0) rejects post-KV/tensor-header/payload-truncated GGUFs and selects valid 31B MTP");
        require(treg.resolve_mtp("mtp", 5376u) == valid_31b_mtp.lexically_normal(),
                "shorthand 'mtp'(5376) rejects truncated GGUFs and selects valid 31B MTP");
    }
}

} // namespace

int main() {
    try {
        test_directory_precedence();
        test_exact_paths_and_auto_single();
        test_shorthand_and_ambiguity();
        test_mmproj_omitted_vs_auto();
        test_symlink_and_inventory_format();
        test_resolve_mtp_disambiguation();
        std::cout << "Model registry tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
