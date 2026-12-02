#include "g4/model_registry.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef _WIN32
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
        path = std::filesystem::temp_directory_path() / "g4-model-registry-test";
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
        ScopedEnv env_m("G4_MODEL_DIR", env_models.c_str());
        ScopedEnv env_v("G4_MMPROJ_DIR", env_mmprojs.c_str());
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

} // namespace

int main() {
    try {
        test_directory_precedence();
        test_exact_paths_and_auto_single();
        test_shorthand_and_ambiguity();
        test_mmproj_omitted_vs_auto();
        test_symlink_and_inventory_format();
        std::cout << "Model registry tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
