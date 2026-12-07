#include "g4/gguf.hpp"
#include "g4/model_registry.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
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

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(std::string("test requirement failed: ") + msg);
}

using Bytes = std::vector<unsigned char>;

void put_u(Bytes& b, std::uint64_t v, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
        b.push_back(static_cast<unsigned char>((v >> (8u * i)) & 0xFFu));
    }
}

void put_str(Bytes& b, std::string_view s) {
    put_u(b, s.size(), 8);
    b.insert(b.end(), s.begin(), s.end());
}

void put_kv_str(Bytes& b, std::string_view k, std::string_view v) {
    put_str(b, k);
    put_u(b, 8u, 4); // string
    put_str(b, v);
}

void put_kv_u16(Bytes& b, std::string_view k, std::uint16_t v) {
    put_str(b, k);
    put_u(b, 2u, 4); // uint16
    put_u(b, v, 2);
}

void put_kv_u32(Bytes& b, std::string_view k, std::uint32_t v) {
    put_str(b, k);
    put_u(b, 4u, 4); // uint32
    put_u(b, v, 4);
}

void put_kv_i32(Bytes& b, std::string_view k, std::int32_t v) {
    put_str(b, k);
    put_u(b, 5u, 4); // int32
    put_u(b, static_cast<std::uint32_t>(v), 4);
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t dtype = 0;
    unsigned char fill = 0;
};

struct ShardBuildOpts {
    std::uint32_t alignment = 32;
    bool write_alignment_kv = false;
    std::optional<std::uint16_t> split_no;
    std::optional<std::uint16_t> split_count;
    std::optional<std::int32_t> split_tensors_count;
    std::optional<std::string> arch;
    std::optional<std::uint32_t> mtp_dim;
    std::size_t trailing_unaligned_pad = 0;
    std::vector<TensorSpec> tensors;
};

Bytes build_gguf_bytes(const ShardBuildOpts& opts) {
    Bytes kv;
    std::uint64_t n_kv = 0;
    if (opts.arch.has_value()) {
        put_kv_str(kv, "general.architecture", *opts.arch);
        ++n_kv;
    }
    if (opts.mtp_dim.has_value()) {
        put_kv_u32(kv, "gemma4-assistant.embedding_length_out", *opts.mtp_dim);
        ++n_kv;
    }
    if (opts.write_alignment_kv) {
        put_kv_u32(kv, "general.alignment", opts.alignment);
        ++n_kv;
    }
    if (opts.split_no.has_value()) {
        put_kv_u16(kv, "split.no", *opts.split_no);
        ++n_kv;
    }
    if (opts.split_count.has_value()) {
        put_kv_u16(kv, "split.count", *opts.split_count);
        ++n_kv;
    }
    if (opts.split_tensors_count.has_value()) {
        put_kv_i32(kv, "split.tensors.count", *opts.split_tensors_count);
        ++n_kv;
    }

    const std::uint32_t eff_align = (opts.alignment > 0 && (opts.alignment & (opts.alignment - 1u)) == 0u)
                                        ? opts.alignment
                                        : 32u;

    Bytes out;
    put_u(out, 0x46554747u, 4);
    put_u(out, 3u, 4);
    put_u(out, opts.tensors.size(), 8);
    put_u(out, n_kv, 8);
    out.insert(out.end(), kv.begin(), kv.end());

    std::vector<std::uint64_t> rel_offsets;
    std::vector<std::uint64_t> byte_sizes;
    std::uint64_t cur_off = 0;
    for (const auto& ts : opts.tensors) {
        auto layout = g4::ggml_type_layout(ts.dtype);
        std::uint64_t elems = 1;
        for (auto d : ts.dims) elems *= d;
        const std::uint64_t bsz = (elems / layout.block_elements) * layout.block_bytes;
        rel_offsets.push_back(cur_off);
        byte_sizes.push_back(bsz);
        cur_off = (cur_off + bsz + eff_align - 1u) & ~std::uint64_t(eff_align - 1u);

        put_str(out, ts.name);
        put_u(out, ts.dims.size(), 4);
        for (auto d : ts.dims) put_u(out, d, 8);
        put_u(out, ts.dtype, 4);
        put_u(out, rel_offsets.back(), 8);
    }

    while ((out.size() % eff_align) != 0u) out.push_back(0u);
    const std::size_t data_start = out.size();
    for (std::size_t i = 0; i < opts.tensors.size(); ++i) {
        const std::size_t target_begin = data_start + static_cast<std::size_t>(rel_offsets[i]);
        if (out.size() < target_begin) out.resize(target_begin, 0u);
        for (std::uint64_t j = 0; j < byte_sizes[i]; ++j) {
            out.push_back(static_cast<unsigned char>((opts.tensors[i].fill + j) & 0xFFu));
        }
    }
    if (opts.trailing_unaligned_pad > 0) {
        out.resize(out.size() + opts.trailing_unaligned_pad, 0xEEu);
    }
    return out;
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
#ifdef _WIN32
        static std::atomic<std::uint64_t> seq{0};
        path = std::filesystem::temp_directory_path() /
               ("g4-gguf-split-test-" + std::to_string(_getpid()) + "-" + std::to_string(seq.fetch_add(1)));
        std::filesystem::create_directories(path);
#else
        std::string tmpl = (std::filesystem::temp_directory_path() / "g4-gguf-split-test-XXXXXX").string();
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
    std::filesystem::path write(const std::filesystem::path& rel, const Bytes& bytes) const {
        const auto full = path / rel;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream out(full, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!out) throw std::runtime_error("failed writing file: " + full.string());
        return full;
    }
};

template <typename Fn>
void expect_runtime_error(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, label);
}

template <typename Fn>
void expect_invalid_argument(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, label);
}

void test_all_23_ggml_type_layouts() {
    struct Expected {
        std::uint32_t id;
        const char* name;
        std::uint64_t block_elems;
        std::uint64_t block_bytes;
    };
    const std::array<Expected, 23> kExpected = {{
        {0,  "F32",     1,   4},
        {1,  "F16",     1,   2},
        {2,  "Q4_0",    32,  18},
        {3,  "Q4_1",    32,  20},
        {6,  "Q5_0",    32,  22},
        {7,  "Q5_1",    32,  24},
        {8,  "Q8_0",    32,  34},
        {10, "Q2_K",    256, 84},
        {11, "Q3_K",    256, 110},
        {12, "Q4_K",    256, 144},
        {13, "Q5_K",    256, 176},
        {14, "Q6_K",    256, 210},
        {16, "IQ2_XXS", 256, 66},
        {17, "IQ2_XS",  256, 74},
        {18, "IQ3_XXS", 256, 98},
        {19, "IQ1_S",   256, 50},
        {20, "IQ4_NL",  32,  18},
        {21, "IQ3_S",   256, 110},
        {22, "IQ2_S",   256, 82},
        {23, "IQ4_XS",  256, 136},
        {29, "IQ1_M",   256, 56},
        {30, "BF16",    1,   2},
        {39, "MXFP4",   32,  17},
    }};
    for (const auto& e : kExpected) {
        const auto got = g4::ggml_type_layout(e.id);
        require(got.name == e.name, "layout name mismatch");
        require(got.block_elements == e.block_elems, "layout block_elements mismatch");
        require(got.block_bytes == e.block_bytes, "layout block_bytes mismatch");
    }
    for (std::uint32_t bad : {4u, 5u, 31u, 32u, 33u, 36u, 37u, 38u, 999u}) {
        expect_runtime_error([&]() { (void)g4::ggml_type_layout(bad); }, "unsupported GGML type must throw");
    }
}

void test_synthetic_split_gguf() {
    TempDir dir;

    ShardBuildOpts s0;
    s0.alignment = 64;
    s0.write_alignment_kv = true;
    s0.split_no = 0;
    s0.split_count = 2;
    s0.split_tensors_count = 4;
    s0.arch = "qwen4exp";
    s0.trailing_unaligned_pad = 13; // Creates a real virtual alignment gap before shard 1!
    s0.tensors = {
        {"blk.0.attn_q.weight", {256, 2}, 14u, 0x10}, // Q6_K: 2 * 210 = 420 B
        {"blk.0.ffn_gate_exps.weight", {256, 1}, 18u, 0x40}, // IQ3_XXS: 98 B
    };

    ShardBuildOpts s1;
    s1.alignment = 32;
    s1.write_alignment_kv = false; // Default alignment 32 on shard 1 (like real Qwen4 shard 2)
    s1.split_no = 1;
    s1.split_count = 2;
    s1.split_tensors_count = 4;
    s1.tensors = {
        {"per_layer_token_embd.weight", {128, 4}, 20u, 0x70}, // IQ4_NL: 4 * 72 = 288 B
        {"extra.mxfp4.weight", {64, 2}, 39u, 0xA0}, // MXFP4: 4 * 17 = 68 B
    };

    const Bytes b0 = build_gguf_bytes(s0);
    const Bytes b1 = build_gguf_bytes(s1);
    const auto p0 = dir.write("TestModel-00001-of-00002.gguf", b0);
    const auto p1 = dir.write("TestModel-00002-of-00002.gguf", b1);

    auto verify_reader = [&](const g4::GgufReader& r) {
        require(r.shard_count() == 2, "shard_count == 2");
        require(r.shard_paths().size() == 2, "shard_paths size == 2");
        require(r.shard_paths()[0] == std::filesystem::absolute(p0), "shard_paths[0]");
        require(r.shard_paths()[1] == std::filesystem::absolute(p1), "shard_paths[1]");
        require(r.source_path() == std::filesystem::absolute(p0), "source_path == shard 0");
        require(r.alignment() == 64, "alignment from shard 0");
        require(r.file_byte_size() == b0.size() + b1.size(), "file_byte_size sums both shards");
        require(r.tensor_byte_size() == 420u + 98u + 288u + 68u, "tensor_byte_size sums all tensors");
        require(r.get_string("general.architecture") == "qwen4exp", "metadata from shard 0");
        require(r.tensors().size() == 4, "4 merged tensors");

        for (const auto& t : r.tensors()) {
            const std::uint64_t compat_off = r.data_offset() + t.offset;
            require(compat_off == r.tensor_file_offset(t.name), "data_offset() + t.offset == tensor_file_offset");
            if (t.shard_index == 0) {
                require(t.offset == t.shard_offset, "shard 0 offset == shard_offset");
            }
            const auto mapped = r.tensor_data(t.name);
            require(mapped.size() == t.byte_size, "tensor_data size");

            std::vector<std::byte> via_read_at(t.byte_size);
            r.read_at(compat_off, via_read_at.data(), via_read_at.size());
            require(std::equal(via_read_at.begin(), via_read_at.end(), mapped.begin(), mapped.end()),
                    "read_at(data_offset() + t.offset) matches tensor_data");

            std::vector<std::byte> via_tensor_at(t.byte_size);
            r.read_tensor_at(t, 0, via_tensor_at.data(), via_tensor_at.size());
            require(via_tensor_at == via_read_at, "read_tensor_at matches read_at");

            // Sub-range sparse read & cache drop.
            const std::uint64_t sub_off = 17;
            const std::size_t sub_len = 31;
            std::vector<std::byte> sub(sub_len);
            r.read_tensor_at(t, sub_off, sub.data(), sub.size());
            require(std::equal(sub.begin(), sub.end(), mapped.begin() + sub_off), "sub-range read_tensor_at");
            r.drop_cache(compat_off, t.byte_size);
            r.drop_tensor_cache(t, sub_off, sub_len);
            r.drop_tensor_cache(t);
        }

        const auto* ple = r.find_tensor("per_layer_token_embd.weight");
        require(ple != nullptr && ple->shard_index == 1 && ple->byte_size == 288, "ple on shard 1");

        // Zero-length read_tensor_at at exact end succeeds; past end fails.
        std::byte dummy{};
        r.read_tensor_at(*ple, ple->byte_size, &dummy, 0);
        expect_runtime_error([&]() { r.read_tensor_at(*ple, ple->byte_size + 1, &dummy, 0); },
                             "read_tensor_at offset > byte_size must fail");
        expect_runtime_error([&]() { r.read_tensor_at(*ple, ple->byte_size - 4, &dummy, 5); },
                             "read_tensor_at range > byte_size must fail");

        // Bounds checks in virtual address space: gap between shard 0 and shard 1, straddle, past end.
        std::vector<std::byte> buf(64);
        expect_runtime_error([&]() { r.read_at(b0.size(), buf.data(), 1); },
                             "read_at in virtual alignment gap must fail");
        expect_runtime_error([&]() { r.read_at(b0.size() - 4, buf.data(), 8); },
                             "read_at straddling past shard 0 end must fail");
        const std::uint64_t shard1_virt_base = (b0.size() + 63u) & ~std::uint64_t(63u);
        expect_runtime_error([&]() { r.read_at(shard1_virt_base + b1.size(), buf.data(), 1); },
                             "read_at past shard 1 end must fail");
    };

    // Open by shard 1 and by shard 2 — both must succeed identically!
    {
        g4::GgufReader r1(p0);
        verify_reader(r1);
        g4::GgufReader moved = std::move(r1);
        verify_reader(moved);
    }
    {
        g4::GgufReader r2(p1);
        verify_reader(r2);
    }

    // Error case 1: missing shard 2 when opening shard 1.
    {
        TempDir d;
        const auto m0 = d.write("Missing-00001-of-00002.gguf", b0);
        expect_runtime_error([&]() { g4::GgufReader r(m0); }, "missing shard 2 must throw");
    }

    // Error case 2: missing shard 1 when opening shard 2.
    {
        TempDir d;
        const auto m1 = d.write("Missing-00002-of-00002.gguf", b1);
        expect_runtime_error([&]() { g4::GgufReader r(m1); }, "missing shard 1 must throw");
    }

    // Error case 3: duplicate tensor name across shard 0 and shard 1.
    {
        TempDir d;
        ShardBuildOpts dup_s1 = s1;
        dup_s1.tensors[0].name = s0.tensors[0].name;
        const auto dp0 = d.write("Dup-00001-of-00002.gguf", b0);
        d.write("Dup-00002-of-00002.gguf", build_gguf_bytes(dup_s1));
        expect_runtime_error([&]() { g4::GgufReader r(dp0); }, "duplicate tensor across shards must throw");
    }

    // Error case 4: wrong split.no on shard 1.
    {
        TempDir d;
        ShardBuildOpts bad_s1 = s1;
        bad_s1.split_no = 0;
        const auto bp0 = d.write("BadNo-00001-of-00002.gguf", b0);
        d.write("BadNo-00002-of-00002.gguf", build_gguf_bytes(bad_s1));
        expect_runtime_error([&]() { g4::GgufReader r(bp0); }, "wrong split.no on shard 1 must throw");
    }

    // Error case 5: wrong split.count on shard 1.
    {
        TempDir d;
        ShardBuildOpts bad_s1 = s1;
        bad_s1.split_count = 3;
        const auto bp0 = d.write("BadCnt-00001-of-00002.gguf", b0);
        d.write("BadCnt-00002-of-00002.gguf", build_gguf_bytes(bad_s1));
        expect_runtime_error([&]() { g4::GgufReader r(bp0); }, "wrong split.count on shard 1 must throw");
    }

    // Error case 6: wrong split.tensors.count.
    {
        TempDir d;
        ShardBuildOpts bad_s0 = s0;
        ShardBuildOpts bad_s1 = s1;
        bad_s0.split_tensors_count = 99;
        bad_s1.split_tensors_count = 99;
        const auto bp0 = d.write("BadTCnt-00001-of-00002.gguf", build_gguf_bytes(bad_s0));
        d.write("BadTCnt-00002-of-00002.gguf", build_gguf_bytes(bad_s1));
        expect_runtime_error([&]() { g4::GgufReader r(bp0); }, "wrong split.tensors.count must throw");
    }

    // Error case 7: non-power-of-two general.alignment on shard 1.
    {
        TempDir d;
        ShardBuildOpts bad_s1 = s1;
        bad_s1.alignment = 48;
        bad_s1.write_alignment_kv = true;
        const auto bp0 = d.write("BadAlign-00001-of-00002.gguf", b0);
        d.write("BadAlign-00002-of-00002.gguf", build_gguf_bytes(bad_s1));
        expect_runtime_error([&]() { g4::GgufReader r(bp0); }, "non-pow2 alignment on shard 1 must throw");
    }

    // Error case 8: non-split filename carrying split.count = 2 metadata.
    {
        TempDir d;
        const auto bad_single = d.write("renamed_single.gguf", b0);
        expect_runtime_error([&]() { g4::GgufReader r(bad_single); }, "split metadata without split filename must throw");
    }
}

void test_model_registry_split_grouping_and_types() {
    TempDir root;
    const auto s1 = root.write("model/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", Bytes(1000, 0x11));
    const auto s2 = root.write("model/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", Bytes(2500, 0x22));
    (void)s2;

    g4::ModelRegistryConfig cfg;
    cfg.cwd = root.path;
    cfg.exe_dir = root.path / "bin";
    cfg.allow_env = false;
    g4::ModelRegistry reg(cfg);

    const auto models = reg.list_models();
    require(models.size() == 1, "2-shard split model collapsed to 1 candidate");
    require(models[0].name == "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "collapsed under shard 00001");
    require(models[0].path == s1.lexically_normal(), "collapsed path is shard 00001");
    require(models[0].size_bytes == 3500u, "collapsed size_bytes sums all shards");

    require(reg.resolve_model("auto") == s1.lexically_normal(), "--model auto resolves unique split model");
    require(reg.resolve_model("") == s1.lexically_normal(), "empty --model resolves unique split model");
    require(reg.resolve_model("qwen4") == s1.lexically_normal(), "shorthand 'qwen4' resolves split model");
    require(reg.resolve_model("Qwen4-35B-A3B-UD-IQ3_XXS") == s1.lexically_normal(),
            "prefix shorthand resolves split model");

    // Adding a single-file Gemma4 model produces 2 candidates (not 3!).
    const auto gemma = root.write("model/gemma-4-26B-Q4_0.gguf", Bytes(500, 0x33));
    const auto both = reg.list_models();
    require(both.size() == 2, "split group + single model = 2 candidates");
    expect_invalid_argument([&]() { (void)reg.resolve_model("auto"); },
                            "auto ambiguous with 2 distinct models");
    require(reg.resolve_model("qwen4") == s1.lexically_normal(), "shorthand qwen4 still unambiguous");
    require(reg.resolve_model("gemma") == gemma.lexically_normal(), "shorthand gemma unambiguous");

    // Verify ModelRegistry MTP header peek handles new GGML dtypes (e.g. IQ4_NL / MXFP4) via ggml_type_layout().
    {
        TempDir mtp_root;
        ShardBuildOpts mtp_opts;
        mtp_opts.arch = "gemma4-assistant";
        mtp_opts.mtp_dim = 2048u;
        mtp_opts.tensors = {
            {"output_norm.weight", {128}, 20u, 0x55}, // IQ4_NL: 72 B
            {"proj.weight", {64}, 39u, 0x66},         // MXFP4: 34 B
        };
        const Bytes valid_mtp = build_gguf_bytes(mtp_opts);
        // Truncated copy (missing last 10 bytes of MXFP4 payload) must be rejected!
        Bytes trunc_mtp(valid_mtp.begin(), valid_mtp.end() - 10);
        mtp_root.write("model/trunc-mxfp4-mtp.gguf", trunc_mtp);
        const auto good_mtp = mtp_root.write("model/valid-mxfp4-mtp.gguf", valid_mtp);

        g4::ModelRegistryConfig mcfg;
        mcfg.cwd = mtp_root.path;
        mcfg.exe_dir = mtp_root.path / "bin";
        mcfg.allow_env = false;
        g4::ModelRegistry mreg(mcfg);
        require(mreg.resolve_mtp("auto", 2048u) == good_mtp.lexically_normal(),
                "MTP header peek validates IQ4_NL/MXFP4 payload bounds via ggml_type_layout");
    }
}

#ifndef _WIN32
std::optional<std::uint64_t> read_vm_rss_kib() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            std::uint64_t kib = 0;
            if (iss >> kib) return kib;
        }
    }
    return std::nullopt;
}
#endif

void test_real_qwen4_split(const std::filesystem::path& shard1_path) {
    if (!std::filesystem::exists(shard1_path)) {
        std::cout << "[SKIP] Real Qwen4 split GGUF not found at " << shard1_path << "\n";
        return;
    }

    // 1. Open via shard 1 and verify topology, metadata, sparse PLE reads, and tiny RSS.
    {
        g4::GgufReader r(shard1_path);
        require(r.shard_count() == 2, "real Qwen4 shard_count == 2");
        require(r.tensors().size() == 912, "real Qwen4 tensors().size() == 912");
        require(r.get_string("general.architecture") == "qwen4exp", "real Qwen4 architecture == qwen4exp");
        require(r.file_byte_size() == 17214963808ULL + 11520258240ULL, "real Qwen4 total file bytes");

        const auto* ple = r.find_tensor("per_layer_token_embd.weight");
        require(ple != nullptr, "per_layer_token_embd.weight found");
        require(ple->shard_index == 1, "PLE is on shard 1");
        require(ple->dimensions.size() == 2 && ple->dimensions[0] == 128 && ple->dimensions[1] == 160003584,
                "PLE shape == [128, 160003584]");
        require(ple->dtype == 20u, "PLE dtype == IQ4_NL (20)");
        const std::uint64_t row_bytes = (128u / 32u) * 18u; // 72 B/row
        require(row_bytes == 72u, "IQ4_NL row_bytes == 72");
        require(ple->byte_size == 160003584ULL * row_bytes, "PLE byte_size exact");
        require(r.data_offset() + ple->offset == r.tensor_file_offset("per_layer_token_embd.weight"),
                "PLE virtual offset compatibility");

        // Explicit boundary row reads on Shard 2's per_layer_token_embd.weight:
        //   - very first row (row 0, byte offset 0)
        //   - very last row (row 160,003,583, byte offset byte_size - 72)
        //   - 1-byte read past end of Shard 2 must throw via both read_tensor_at() and read_at().
        std::array<std::byte, 72> row0_tensor{};
        std::array<std::byte, 72> row0_compat{};
        r.read_tensor_at(*ple, 0ULL, row0_tensor.data(), row_bytes);
        r.read_at(r.data_offset() + ple->offset, row0_compat.data(), row_bytes);
        r.drop_tensor_cache(*ple, 0ULL, row_bytes);
        require(row0_tensor == row0_compat, "Shard 2 very first row (row 0) matches between read_tensor_at and read_at");

        const std::uint64_t last_row_idx = 160003583ULL;
        const std::uint64_t last_off = last_row_idx * row_bytes;
        require(last_off + row_bytes == ple->byte_size, "row 160,003,583 ends at exact tensor byte_size");
        std::array<std::byte, 72> last_row_tensor{};
        std::array<std::byte, 72> last_row_compat{};
        r.read_tensor_at(*ple, last_off, last_row_tensor.data(), row_bytes);
        r.read_at(r.data_offset() + ple->offset + last_off, last_row_compat.data(), row_bytes);
        r.drop_tensor_cache(*ple, last_off, row_bytes);
        require(last_row_tensor == last_row_compat,
                "Shard 2 very last row (row 160,003,583) matches between read_tensor_at and read_at");

        std::byte oob_byte{};
        expect_runtime_error(
            [&]() { r.read_tensor_at(*ple, ple->byte_size, &oob_byte, 1); },
            "1-byte read_tensor_at past end of Shard 2 PLE must throw");
        expect_runtime_error(
            [&]() { r.read_tensor_at(*ple, ple->byte_size - 1, row0_tensor.data(), 2); },
            "straddling read_tensor_at past end of Shard 2 PLE must throw");
        expect_runtime_error(
            [&]() { r.read_at(r.data_offset() + ple->offset + ple->byte_size, &oob_byte, 1); },
            "1-byte read_at past end of Shard 2 PLE must throw");

        // Sparse read 16 rows (1,152 B) across the full 160M-row table via pure pread (read_tensor_at).
        const std::array<std::uint64_t, 16> sample_rows = {
            0ULL, 1ULL, 10000019ULL, 20000098ULL,
            30000201ULL, 40000322ULL, 50000461ULL, 60000602ULL,
            70000771ULL, 80000960ULL, 90001183ULL, 100001412ULL,
            110001659ULL, 120001912ULL, 140002444ULL, 160003583ULL
        };
        std::array<std::byte, 16 * 72> ple_buf{};
        std::size_t non_zero_bytes = 0;
        for (std::size_t i = 0; i < sample_rows.size(); ++i) {
            const std::uint64_t off = sample_rows[i] * row_bytes;
            r.read_tensor_at(*ple, off, ple_buf.data() + i * row_bytes, row_bytes);
            r.drop_tensor_cache(*ple, off, row_bytes);
            for (std::size_t b = 0; b < row_bytes; ++b) {
                if (ple_buf[i * row_bytes + b] != std::byte{0}) ++non_zero_bytes;
            }
        }
        require(non_zero_bytes > 0, "sparse PLE rows contain non-zero quantized data");
        require(std::memcmp(row0_tensor.data(), ple_buf.data(), row_bytes) == 0,
                "row 0 matches first sparse sample");
        require(std::memcmp(last_row_tensor.data(), ple_buf.data() + 15 * row_bytes, row_bytes) == 0,
                "row 160,003,583 matches last sparse sample");

#ifndef _WIN32
        const auto rss_kib = read_vm_rss_kib();
        require(rss_kib.has_value(), "read /proc/self/status VmRSS");
        const double rss_mib = static_cast<double>(*rss_kib) / 1024.0;
        std::cout << "[REAL Qwen4] shard_count=" << r.shard_count()
                  << " tensors=" << r.tensors().size()
                  << " file_bytes=" << r.file_byte_size()
                  << " row0=ok row160003583=ok oob_throw=ok"
                  << " PLE_non_zero=" << non_zero_bytes << "/1152"
                  << " VmRSS=" << rss_mib << " MiB\n";
        require(rss_mib < 100.0, "VmRSS stays < 100 MiB after opening 27 GiB split GGUF + 16 sparse PLE reads");
#endif
    }

    // 2. Open via shard 2 path directly -> must auto-discover shard 1 + shard 2 identically.
    const auto shard2_path = shard1_path.parent_path() / "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf";
    if (std::filesystem::exists(shard2_path)) {
        g4::GgufReader r2(shard2_path);
        require(r2.shard_count() == 2 && r2.tensors().size() == 912, "opening via shard 2 opens full split set");
        require(r2.source_path() == std::filesystem::absolute(shard1_path), "shard 2 load normalizes source_path to shard 1");
    }

    // 3. ModelRegistry discovery on the real qwen4 directory.
    {
        g4::ModelRegistryConfig rcfg;
        rcfg.model_dir = shard1_path.parent_path();
        rcfg.allow_env = false;
        g4::ModelRegistry reg(rcfg);
        const auto entries = reg.list_models();
        require(entries.size() == 1, "real qwen4 dir collapses 2 shards into 1 entry");
        require(entries[0].size_bytes == 17214963808ULL + 11520258240ULL, "real qwen4 collapsed size_bytes");
        require(reg.resolve_model("auto") == shard1_path.lexically_normal(), "real qwen4 dir --model auto resolves shard 1");
    }
}

void test_real_gemma4_single(const std::filesystem::path& gemma4_path) {
    if (!std::filesystem::exists(gemma4_path)) {
        std::cout << "[SKIP] Real Gemma4 single GGUF not found at " << gemma4_path << "\n";
        return;
    }
    g4::GgufReader r(gemma4_path);
    require(r.shard_count() == 1, "Gemma4 single GGUF shard_count == 1");
    require(r.shard_paths().size() == 1 && r.shard_paths()[0] == std::filesystem::absolute(gemma4_path),
            "Gemma4 shard_paths[0]");
    require(!r.tensors().empty(), "Gemma4 tensors non-empty");
    for (const auto& t : r.tensors()) {
        require(t.shard_index == 0 && t.offset == t.shard_offset, "Gemma4 single-shard offset invariant");
    }
    const auto& first = r.tensors()[0];
    const std::size_t probe_n = static_cast<std::size_t>(std::min<std::uint64_t>(first.byte_size, 256u));
    std::vector<std::byte> a(probe_n), b(probe_n);
    r.read_at(r.data_offset() + first.offset, a.data(), probe_n);
    r.read_tensor_at(first, 0, b.data(), probe_n);
    require(a == b, "Gemma4 read_at matches read_tensor_at");
    std::cout << "[REAL Gemma4] shard_count=1 tensors=" << r.tensors().size()
              << " file_bytes=" << r.file_byte_size()
              << " arch=" << r.get_string("general.architecture").value_or("?") << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_all_23_ggml_type_layouts();
        test_synthetic_split_gguf();
        test_model_registry_split_grouping_and_types();

        const std::filesystem::path qwen4_path =
            (argc > 1) ? std::filesystem::path(argv[1])
#ifdef _WIN32
                       : std::filesystem::path{};
#else
                       : std::filesystem::path("/home/user/바탕화면/gemma4-optimize/qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
#endif
        const std::filesystem::path gemma4_path =
            (argc > 2) ? std::filesystem::path(argv[2])
#ifdef _WIN32
                       : std::filesystem::path{};
#else
                       : std::filesystem::path("/home/user/바탕화면/gemma4-optimize/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf");
#endif

        test_real_qwen4_split(qwen4_path);
        test_real_gemma4_single(gemma4_path);

        std::cout << "GGUF split tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
