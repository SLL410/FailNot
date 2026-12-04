#include "g4/gguf.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace g4 {
namespace {
[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("GGUF: " + message);
}
std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > UINT64_MAX - a) fail("integer addition overflow");
    return a + b;
}
std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > UINT64_MAX / a) fail("integer multiplication overflow");
    return a * b;
}
std::uint64_t align_up(std::uint64_t value, std::uint32_t alignment) {
    const std::uint64_t mask = static_cast<std::uint64_t>(alignment) - 1u;
    return add(value, mask) & ~mask;
}
bool equals_ascii_ci(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}
bool parse_5digits(std::string_view s, std::uint32_t& out) {
    if (s.size() != 5) return false;
    std::uint32_t val = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        val = val * 10u + static_cast<std::uint32_t>(ch - '0');
    }
    out = val;
    return true;
}
std::string format_5digits(std::uint32_t v) {
    std::string s(5, '0');
    for (int i = 4; i >= 0; --i) {
        s[static_cast<std::size_t>(i)] = static_cast<char>('0' + (v % 10u));
        v /= 10u;
    }
    return s;
}
struct SplitFilename {
    std::string prefix;
    std::uint32_t shard_no_1based = 0;
    std::uint32_t shard_count = 0;
    std::string ext;
};
// Matches "<prefix>-XXXXX-of-YYYYY.gguf" (1-based 5-digit indices, case-insensitive ".gguf").
std::optional<SplitFilename> parse_split_filename(std::string_view filename) {
    constexpr std::size_t kSuffixLen = 20; // "-XXXXX-of-YYYYY.gguf"
    if (filename.size() <= kSuffixLen) return std::nullopt;
    const std::string_view ext = filename.substr(filename.size() - 5);
    if (!equals_ascii_ci(ext, ".gguf")) return std::nullopt;
    const std::size_t base_pos = filename.size() - kSuffixLen;
    if (filename[base_pos] != '-') return std::nullopt;
    if (filename.substr(base_pos + 6, 4) != "-of-") return std::nullopt;
    std::uint32_t no = 0;
    std::uint32_t count = 0;
    if (!parse_5digits(filename.substr(base_pos + 1, 5), no)) return std::nullopt;
    if (!parse_5digits(filename.substr(base_pos + 10, 5), count)) return std::nullopt;
    if (count == 0 || no == 0 || no > count) return std::nullopt;
    SplitFilename res;
    res.prefix = std::string(filename.substr(0, base_pos));
    res.shard_no_1based = no;
    res.shard_count = count;
    res.ext = std::string(ext);
    return res;
}
struct Cursor {
    std::span<const std::byte> bytes;
    std::size_t pos = 0;
    std::size_t remaining() const { return bytes.size() - pos; }
    void need(std::uint64_t n) const {
        if (n > remaining()) fail("truncated input at byte " + std::to_string(pos));
    }
    template<class T> T read() {
        need(sizeof(T));
        // GGUF little-endian data is decoded without unaligned typed accesses.
        if constexpr (std::is_floating_point_v<T>) {
            using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
            return std::bit_cast<T>(read<U>());
        } else {
            using U = std::make_unsigned_t<T>;
            U result = 0;
            for (std::size_t i = 0; i < sizeof(T); ++i)
                result |= U(std::to_integer<unsigned char>(bytes[pos++])) << (8 * i);
            return std::bit_cast<T>(result);
        }
    }
    std::string_view string() {
        auto n = read<std::uint64_t>();
        need(n);
        auto result = std::string_view(reinterpret_cast<const char*>(bytes.data() + pos),
                                       static_cast<std::size_t>(n));
        pos += static_cast<std::size_t>(n);
        return result;
    }
    MetadataType type() {
        auto t = read<std::uint32_t>();
        if (t > 12) fail("unknown metadata type " + std::to_string(t));
        return static_cast<MetadataType>(t);
    }
    MetadataScalar scalar(MetadataType t) {
        switch (t) {
        case MetadataType::uint8: return read<std::uint8_t>();
        case MetadataType::int8: return read<std::int8_t>();
        case MetadataType::uint16: return read<std::uint16_t>();
        case MetadataType::int16: return read<std::int16_t>();
        case MetadataType::uint32: return read<std::uint32_t>();
        case MetadataType::int32: return read<std::int32_t>();
        case MetadataType::float32: return read<float>();
        case MetadataType::boolean: {
            auto b = read<std::uint8_t>();
            if (b > 1) fail("invalid boolean");
            return b != 0;
        }
        case MetadataType::string: return string();
        case MetadataType::uint64: return read<std::uint64_t>();
        case MetadataType::int64: return read<std::int64_t>();
        case MetadataType::float64: return read<double>();
        default: fail("nested metadata arrays are unsupported by GGUF");
        }
    }
    MetadataEntry entry() {
        auto t = type();
        if (t != MetadataType::array) return {t, scalar(t)};
        auto et = type();
        if (et == MetadataType::array) fail("nested metadata array");
        auto n = read<std::uint64_t>();
        constexpr std::uint64_t widths[] = {1,1,2,2,4,4,4,1,8,0,8,8,8};
        need(mul(n, widths[static_cast<unsigned>(et)]));
        MetadataArray a{et, {}};
        if (n > a.values.max_size()) fail("metadata array too large");
        a.values.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t i = 0; i < n; ++i) a.values.push_back(scalar(et));
        return {t, std::move(a)};
    }
};
const MetadataScalar& as_scalar(const MetadataEntry& e) {
    auto p = std::get_if<MetadataScalar>(&e.value);
    if (!p) fail("expected scalar metadata");
    return *p;
}
std::uint64_t uint_value(const MetadataEntry& e) {
    return std::visit([](auto v) -> std::uint64_t {
        using T = decltype(v);
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            if constexpr (std::is_signed_v<T>) if (v < 0) fail("negative unsigned metadata");
            return static_cast<std::uint64_t>(v);
        } else fail("expected integer metadata");
    }, as_scalar(e));
}
std::optional<std::uint64_t> find_meta_uint(const Metadata& meta, std::string_view key) {
    auto it = meta.find(key);
    if (it == meta.end()) return std::nullopt;
    return uint_value(it->second);
}

struct Shard {
    std::filesystem::path path;
#ifdef _WIN32
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    HANDLE map_handle = nullptr;
    void* mapping = nullptr;
#else
    void* mapping = MAP_FAILED;
    int fd = -1; // Kept open after load() for pread-based streaming reads.
#endif
    std::size_t size = 0;
    std::uint64_t data_start = 0;
    std::uint64_t virt_base = 0;
    std::uint32_t align = 32;

    Shard() = default;
    Shard(const Shard&) = delete;
    Shard& operator=(const Shard&) = delete;
    Shard(Shard&& other) noexcept { *this = std::move(other); }
    Shard& operator=(Shard&& other) noexcept {
        if (this == &other) return *this;
        close_handles();
        path = std::move(other.path);
#ifdef _WIN32
        file_handle = std::exchange(other.file_handle, INVALID_HANDLE_VALUE);
        map_handle = std::exchange(other.map_handle, nullptr);
        mapping = std::exchange(other.mapping, nullptr);
#else
        mapping = std::exchange(other.mapping, MAP_FAILED);
        fd = std::exchange(other.fd, -1);
#endif
        size = std::exchange(other.size, 0);
        data_start = std::exchange(other.data_start, 0);
        virt_base = std::exchange(other.virt_base, 0);
        align = std::exchange(other.align, 32);
        return *this;
    }
    ~Shard() { close_handles(); }

    void close_handles() noexcept {
#ifdef _WIN32
        if (mapping) {
            ::UnmapViewOfFile(mapping);
            mapping = nullptr;
        }
        if (map_handle) {
            ::CloseHandle(map_handle);
            map_handle = nullptr;
        }
        if (file_handle != INVALID_HANDLE_VALUE) {
            ::CloseHandle(file_handle);
            file_handle = INVALID_HANDLE_VALUE;
        }
#else
        if (mapping != MAP_FAILED) {
            ::munmap(mapping, size);
            mapping = MAP_FAILED;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        size = 0;
    }

    void open_and_map(const std::filesystem::path& p) {
        close_handles();
        path = std::filesystem::absolute(p);
#ifdef _WIN32
        file_handle = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file_handle == INVALID_HANDLE_VALUE)
            fail("CreateFileW " + path.string() + ": win32 error " + std::to_string(::GetLastError()));
        LARGE_INTEGER file_size{};
        if (!::GetFileSizeEx(file_handle, &file_size))
            fail("GetFileSizeEx: win32 error " + std::to_string(::GetLastError()));
        if (file_size.QuadPart < 24 ||
            static_cast<std::uintmax_t>(file_size.QuadPart) > std::numeric_limits<std::size_t>::max() ||
            static_cast<std::uintmax_t>(file_size.QuadPart) > static_cast<std::uintmax_t>(PTRDIFF_MAX))
            fail("invalid file size");
        size = static_cast<std::size_t>(file_size.QuadPart);
        map_handle = ::CreateFileMappingW(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!map_handle)
            fail("CreateFileMappingW: win32 error " + std::to_string(::GetLastError()));
        mapping = ::MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0);
        if (!mapping)
            fail("MapViewOfFile: win32 error " + std::to_string(::GetLastError()));
#else
        int opened_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (opened_fd < 0) fail("open " + path.string() + ": " + std::strerror(errno));
        fd = opened_fd; // Owned immediately for RAII cleanup and read_at()/drop_cache().
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            fail("fstat: " + std::string(std::strerror(errno)));
        }
        if (!S_ISREG(st.st_mode) || st.st_size < 24 ||
            static_cast<std::uintmax_t>(st.st_size) > std::numeric_limits<std::size_t>::max() ||
            static_cast<std::uintmax_t>(st.st_size) > static_cast<std::uintmax_t>(PTRDIFF_MAX)) {
            fail("invalid file size or file kind");
        }
        size = static_cast<std::size_t>(st.st_size);
        mapping = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapping == MAP_FAILED) {
            fail("mmap: " + std::string(std::strerror(errno)));
        }
        (void)::madvise(mapping, size, MADV_RANDOM);
#endif
    }
};

void read_shard_at(const Shard& s, std::uint64_t local_offset, void* dst, std::size_t n) {
    if (n == 0) return;
    if (!dst) fail("read_at: null destination buffer");
#ifdef _WIN32
    if (s.file_handle == INVALID_HANDLE_VALUE) fail("read_at: file handle not open");
    if (local_offset > s.size || n > s.size - local_offset) {
        fail("read_at out of bounds at " + std::to_string(local_offset) + " (" + std::to_string(n) + " bytes)");
    }
    auto* out = static_cast<std::byte*>(dst);
    constexpr std::size_t kMaxChunk = 1ull << 30; // ReadFile takes DWORD count.
    while (n > 0) {
        const DWORD want = static_cast<DWORD>(std::min<std::size_t>(n, kMaxChunk));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(local_offset & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(local_offset >> 32);
        DWORD got = 0;
        if (!::ReadFile(s.file_handle, out, want, &got, &ov)) {
            fail("ReadFile at " + std::to_string(local_offset) + ": win32 error " + std::to_string(::GetLastError()));
        }
        if (got == 0) fail("unexpected EOF at " + std::to_string(local_offset));
        local_offset += static_cast<std::uint64_t>(got);
        out += got;
        n -= static_cast<std::size_t>(got);
    }
#else
    if (s.fd < 0) fail("read_at: file descriptor not open");
    if (local_offset > s.size || n > s.size - local_offset) {
        fail("read_at out of bounds at " + std::to_string(local_offset) + " (" + std::to_string(n) + " bytes)");
    }
    auto* out = static_cast<std::byte*>(dst);
    while (n > 0) {
        const ssize_t got = ::pread(s.fd, out, n, static_cast<off_t>(local_offset));
        if (got < 0) {
            if (errno == EINTR) continue;
            fail("pread at " + std::to_string(local_offset) + ": " + std::strerror(errno));
        }
        if (got == 0) fail("unexpected EOF at " + std::to_string(local_offset));
        local_offset += static_cast<std::uint64_t>(got);
        out += got;
        n -= static_cast<std::size_t>(got);
    }
#endif
}

void drop_shard_cache(const Shard& s, std::uint64_t local_offset, std::size_t n) noexcept {
#ifdef _WIN32
    (void)s;
    (void)local_offset;
    (void)n;
#else
    if (n == 0 || s.fd < 0) return;
    if (local_offset >= s.size) return;
    const std::size_t clamped = std::min<std::size_t>(n, s.size - static_cast<std::size_t>(local_offset));
    // Best-effort: keep multi-GiB tensor payloads from evicting working pages on low-RAM hosts.
    (void)::posix_fadvise(s.fd, static_cast<off_t>(local_offset), static_cast<off_t>(clamped),
                          POSIX_FADV_DONTNEED);
#endif
}
} // namespace

TypeLayout ggml_type_layout(std::uint32_t t) {
    // Layout facts verified against ggml-org/llama.cpp commit
    // 054a1babf3f57074b0f63f415fc34bdf13435a64, ggml/include/ggml.h,
    // ggml/src/ggml.c, and ggml/src/ggml-common.h. No upstream engine code is linked.
    switch (t) {
    case 0:  return {"F32",     1,   4};
    case 1:  return {"F16",     1,   2};
    case 2:  return {"Q4_0",    32,  18};
    case 3:  return {"Q4_1",    32,  20};
    case 6:  return {"Q5_0",    32,  22};
    case 7:  return {"Q5_1",    32,  24};
    case 8:  return {"Q8_0",    32,  34};
    case 10: return {"Q2_K",    256, 84};
    case 11: return {"Q3_K",    256, 110};
    case 12: return {"Q4_K",    256, 144};
    case 13: return {"Q5_K",    256, 176};
    case 14: return {"Q6_K",    256, 210};
    case 16: return {"IQ2_XXS", 256, 66};
    case 17: return {"IQ2_XS",  256, 74};
    case 18: return {"IQ3_XXS", 256, 98};
    case 19: return {"IQ1_S",   256, 50};
    case 20: return {"IQ4_NL",  32,  18};
    case 21: return {"IQ3_S",   256, 110};
    case 22: return {"IQ2_S",   256, 82};
    case 23: return {"IQ4_XS",  256, 136};
    case 29: return {"IQ1_M",   256, 56};
    case 30: return {"BF16",    1,   2};
    case 39: return {"MXFP4",   32,  17};
    default: fail("unsupported GGML tensor layout " + std::to_string(t));
    }
}

struct GgufReader::Impl {
    // Declare shards before meta/tensors/tensor_index so mappings outlive string_views.
    std::vector<Shard> shards;
    std::filesystem::path path;
    std::vector<std::filesystem::path> shard_paths;
    std::uint64_t total_file_bytes = 0;
    Metadata meta;
    std::vector<TensorInfo> tensors;
    std::map<std::string_view, std::size_t, std::less<>> tensor_index;
    std::uint64_t data_start = 0, payload_bytes = 0;
    std::uint32_t align = 32;

    const Shard& shard_for_virt_offset(std::uint64_t virt_off) const {
        if (shards.empty()) fail("read_at: no shards loaded");
        auto it = std::upper_bound(
            shards.begin(), shards.end(), virt_off,
            [](std::uint64_t off, const Shard& s) { return off < s.virt_base; });
        if (it == shards.begin()) fail("read_at: virtual offset before shard 0");
        return *(it - 1);
    }

    void parse_shard(Shard& shard, std::uint32_t shard_idx, Metadata& out_meta) {
        Cursor c{{static_cast<const std::byte*>(shard.mapping), shard.size}};
        if (c.read<std::uint32_t>() != 0x46554747) fail("invalid magic (only little-endian GGUF supported)");
        if (c.read<std::uint32_t>() != 3) fail("only GGUF v3 supported");
        auto nt = c.read<std::uint64_t>(), nm = c.read<std::uint64_t>();
        c.need(add(mul(nt, 32), mul(nm, 13)));
        for (std::uint64_t i = 0; i < nm; ++i) {
            auto key = c.string();
            if (key.empty()) fail("empty metadata key");
            auto entry = c.entry();
            if (!out_meta.emplace(key, std::move(entry)).second) fail("duplicate metadata key");
        }
        shard.align = 32;
        if (auto it = out_meta.find("general.alignment"); it != out_meta.end()) {
            if (it->second.type != MetadataType::uint32) fail("alignment must be uint32");
            auto n = uint_value(it->second);
            if (n == 0 || n > UINT32_MAX || (n & (n - 1))) fail("alignment must be a nonzero power of two");
            shard.align = static_cast<std::uint32_t>(n);
        }
        if (shard_idx == 0) {
            align = shard.align;
            shard.virt_base = 0;
        } else {
            const auto& prev = shards[shard_idx - 1];
            const std::uint32_t virt_align = std::max(align, shard.align);
            shard.virt_base = align_up(add(prev.virt_base, prev.size), virt_align);
        }
        c.need(mul(nt, 32));
        if (nt > tensors.max_size() - tensors.size()) fail("too many tensors");
        const std::size_t first_tensor_idx = tensors.size();
        tensors.reserve(first_tensor_idx + static_cast<std::size_t>(nt));
        for (std::uint64_t i = 0; i < nt; ++i) {
            TensorInfo t{};
            t.name = c.string();
            if (t.name.empty()) fail("empty tensor name");
            auto nd = c.read<std::uint32_t>();
            if (nd == 0 || nd > 4) fail("tensor dimension count must be 1..4");
            t.element_count = 1;
            for (std::uint32_t d = 0; d < nd; ++d) {
                auto n = c.read<std::uint64_t>();
                if (!n || n > INT64_MAX) fail("invalid tensor dimension");
                t.element_count = mul(t.element_count, n);
                t.dimensions.push_back(n);
            }
            t.dtype = c.read<std::uint32_t>();
            t.shard_index = shard_idx;
            t.shard_offset = c.read<std::uint64_t>();
            auto layout = ggml_type_layout(t.dtype);
            if (t.dimensions[0] % layout.block_elements) fail("tensor row is not block divisible");
            t.byte_size = mul(t.element_count / layout.block_elements, layout.block_bytes);
            if (t.shard_offset % shard.align) fail("unaligned tensor offset");
            payload_bytes = add(payload_bytes, t.byte_size);
            if (!tensor_index.emplace(t.name, tensors.size()).second) {
                fail("duplicate tensor name: " + std::string(t.name));
            }
            tensors.push_back(std::move(t));
        }
        shard.data_start = align_up(c.pos, shard.align);
        if (shard.data_start > shard.size) fail("truncated alignment padding");
        if (shard_idx == 0) {
            data_start = shard.data_start;
        }
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        ranges.reserve(tensors.size() - first_tensor_idx);
        for (std::size_t i = first_tensor_idx; i < tensors.size(); ++i) {
            auto& t = tensors[i];
            const auto begin = add(shard.data_start, t.shard_offset);
            const auto end = add(begin, t.byte_size);
            if (end > shard.size) fail("tensor payload exceeds file: " + std::string(t.name));
            ranges.emplace_back(begin, end);
            if (shard_idx == 0) {
                t.offset = t.shard_offset;
            } else {
                const auto virt_off = add(shard.virt_base, begin);
                t.offset = virt_off - data_start;
            }
        }
        std::sort(ranges.begin(), ranges.end());
        for (std::size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first < ranges[i - 1].second) fail("overlapping tensor payloads");
        }
    }

    void load(const std::filesystem::path& p) {
        const auto abs_input = std::filesystem::absolute(p);
        const auto split_fn = parse_split_filename(abs_input.filename().string());

        std::vector<std::filesystem::path> candidate_paths;
        if (split_fn && split_fn->shard_count > 1) {
            candidate_paths.reserve(split_fn->shard_count);
            const auto parent = abs_input.parent_path();
            const std::string count_str = format_5digits(split_fn->shard_count);
            for (std::uint32_t idx = 1; idx <= split_fn->shard_count; ++idx) {
                const std::string fname = split_fn->prefix + "-" + format_5digits(idx) +
                                          "-of-" + count_str + split_fn->ext;
                candidate_paths.push_back(parent / fname);
            }
        } else {
            candidate_paths.push_back(abs_input);
        }

        const std::size_t n_shards = candidate_paths.size();
        shards.reserve(n_shards);
        shard_paths.reserve(n_shards);

        // Open and parse shard 0 first (authoritative metadata source).
        shards.emplace_back();
        shards[0].open_and_map(candidate_paths[0]);
        parse_shard(shards[0], 0u, meta);
        path = shards[0].path;
        shard_paths.push_back(shards[0].path);
        total_file_bytes = shards[0].size;

        const auto meta_split_count = find_meta_uint(meta, "split.count");
        const auto meta_split_no = find_meta_uint(meta, "split.no");
        auto expected_split_tensors = find_meta_uint(meta, "split.tensors.count");

        if (n_shards > 1) {
            if (!meta_split_count.has_value() || *meta_split_count != n_shards) {
                fail("split.count metadata missing or does not match shard count " + std::to_string(n_shards));
            }
            if (!meta_split_no.has_value() || *meta_split_no != 0u) {
                fail("split.no metadata missing or non-zero on shard 0");
            }
        } else {
            if (meta_split_count.has_value()) {
                if (*meta_split_count == 0u) fail("invalid split.count 0");
                if (*meta_split_count > 1u) {
                    fail("split GGUF metadata (split.count=" + std::to_string(*meta_split_count) +
                         ") requires standard -XXXXX-of-YYYYY.gguf shard naming");
                }
                if (meta_split_no.has_value() && *meta_split_no != 0u) {
                    fail("invalid split.no for single-shard GGUF");
                }
            } else if (meta_split_no.has_value() && *meta_split_no != 0u) {
                fail("non-zero split.no without split.count");
            }
        }

        // Open and validate shards 1..N-1.
        for (std::size_t i = 1; i < n_shards; ++i) {
            shards.emplace_back();
            shards[i].open_and_map(candidate_paths[i]);
            Metadata shard_meta;
            parse_shard(shards[i], static_cast<std::uint32_t>(i), shard_meta);

            const auto s_no = find_meta_uint(shard_meta, "split.no");
            const auto s_count = find_meta_uint(shard_meta, "split.count");
            const auto s_tensors = find_meta_uint(shard_meta, "split.tensors.count");
            if (!s_no.has_value() || *s_no != i) {
                fail("split.no metadata mismatch on shard " + std::to_string(i));
            }
            if (!s_count.has_value() || *s_count != n_shards) {
                fail("split.count metadata mismatch on shard " + std::to_string(i));
            }
            if (s_tensors.has_value()) {
                if (expected_split_tensors.has_value()) {
                    if (*s_tensors != *expected_split_tensors) {
                        fail("split.tensors.count mismatch on shard " + std::to_string(i));
                    }
                } else {
                    expected_split_tensors = *s_tensors;
                }
            }

            shard_paths.push_back(shards[i].path);
            total_file_bytes = add(total_file_bytes, shards[i].size);
        }

        if (expected_split_tensors.has_value() && tensors.size() != *expected_split_tensors) {
            fail("split.tensors.count mismatch: metadata declares " +
                 std::to_string(*expected_split_tensors) + ", loaded " +
                 std::to_string(tensors.size()));
        }
    }
};

GgufReader::GgufReader(const std::filesystem::path& p) : impl_(std::make_unique<Impl>()) { impl_->load(p); }
GgufReader::~GgufReader() = default;
GgufReader::GgufReader(GgufReader&&) noexcept = default;
GgufReader& GgufReader::operator=(GgufReader&&) noexcept = default;
const std::filesystem::path& GgufReader::source_path() const { return impl_->path; }
std::size_t GgufReader::shard_count() const { return impl_->shards.size(); }
const std::vector<std::filesystem::path>& GgufReader::shard_paths() const { return impl_->shard_paths; }
std::uint64_t GgufReader::file_byte_size() const { return impl_->total_file_bytes; }
std::uint64_t GgufReader::tensor_byte_size() const { return impl_->payload_bytes; }
std::uint64_t GgufReader::data_offset() const { return impl_->data_start; }
std::uint32_t GgufReader::alignment() const { return impl_->align; }
const Metadata& GgufReader::metadata() const { return impl_->meta; }
std::span<const TensorInfo> GgufReader::tensors() const { return impl_->tensors; }
const TensorInfo* GgufReader::find_tensor(std::string_view name) const {
    auto it = impl_->tensor_index.find(name);
    return it == impl_->tensor_index.end() ? nullptr : &impl_->tensors[it->second];
}
std::span<const std::byte> GgufReader::tensor_data(std::string_view name) const {
    auto t = find_tensor(name);
    if (!t) throw std::out_of_range("GGUF: tensor not found: " + std::string(name));
    const auto& s = impl_->shards[t->shard_index];
    return {static_cast<const std::byte*>(s.mapping) + s.data_start + t->shard_offset,
            static_cast<std::size_t>(t->byte_size)};
}
std::uint64_t GgufReader::tensor_file_offset(std::string_view name) const {
    auto t = find_tensor(name);
    if (!t) throw std::out_of_range("GGUF: tensor not found: " + std::string(name));
    return add(impl_->data_start, t->offset);
}
void GgufReader::read_at(std::uint64_t file_offset, void* dst, std::size_t n) const {
    if (n == 0) return;
    if (!dst) fail("read_at: null destination buffer");
    const auto& s = impl_->shard_for_virt_offset(file_offset);
    const std::uint64_t local_off = file_offset - s.virt_base;
    read_shard_at(s, local_off, dst, n);
}
void GgufReader::drop_cache(std::uint64_t file_offset, std::size_t n) const {
    if (n == 0 || impl_->shards.empty()) return;
    const auto& s = impl_->shard_for_virt_offset(file_offset);
    const std::uint64_t local_off = file_offset - s.virt_base;
    drop_shard_cache(s, local_off, n);
}
void GgufReader::read_tensor_at(const TensorInfo& t, std::uint64_t byte_offset, void* dst, std::size_t n) const {
    if (t.shard_index >= impl_->shards.size()) {
        fail("read_tensor_at: invalid shard index " + std::to_string(t.shard_index));
    }
    if (byte_offset > t.byte_size || n > t.byte_size - byte_offset) {
        fail("read_tensor_at out of bounds for " + std::string(t.name) + " at " +
             std::to_string(byte_offset) + " (" + std::to_string(n) + " bytes, tensor size " +
             std::to_string(t.byte_size) + ")");
    }
    if (n == 0) return;
    if (!dst) fail("read_tensor_at: null destination buffer");
    const auto& s = impl_->shards[t.shard_index];
    const std::uint64_t local_off = add(add(s.data_start, t.shard_offset), byte_offset);
    read_shard_at(s, local_off, dst, n);
}
void GgufReader::drop_tensor_cache(const TensorInfo& t, std::uint64_t byte_offset, std::size_t n) const {
    if (n == 0 || t.shard_index >= impl_->shards.size() || byte_offset >= t.byte_size) return;
    const std::uint64_t remaining = t.byte_size - byte_offset;
    const std::uint64_t clamped_u64 = std::min<std::uint64_t>(n, remaining);
    const std::size_t clamped = static_cast<std::size_t>(
        std::min<std::uint64_t>(clamped_u64, std::numeric_limits<std::size_t>::max()));
    const auto& s = impl_->shards[t.shard_index];
    const std::uint64_t local_off = add(add(s.data_start, t.shard_offset), byte_offset);
    drop_shard_cache(s, local_off, clamped);
}
std::optional<std::uint64_t> GgufReader::get_uint(std::string_view key) const {
    auto it = impl_->meta.find(key);
    if (it == impl_->meta.end()) return std::nullopt;
    return uint_value(it->second);
}
std::optional<double> GgufReader::get_float(std::string_view key) const {
    auto it = impl_->meta.find(key);
    if (it == impl_->meta.end()) return std::nullopt;
    return std::visit([](auto v) -> double {
        if constexpr (std::is_floating_point_v<decltype(v)>) return v;
        else fail("expected floating-point metadata");
    }, as_scalar(it->second));
}
std::optional<std::string_view> GgufReader::get_string(std::string_view key) const {
    auto it = impl_->meta.find(key);
    if (it == impl_->meta.end()) return std::nullopt;
    auto p = std::get_if<std::string_view>(&as_scalar(it->second));
    if (!p) fail("expected string metadata");
    return *p;
}
} // namespace g4
