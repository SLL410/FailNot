#include "g4/gguf.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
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
}

TypeLayout ggml_type_layout(std::uint32_t t) {
    // Layout facts verified against ggml-org/llama.cpp commit
    // 9214bdb554544c35e4a9e2c2e8b75d8cfee330ab, ggml/src/ggml.c
    // and ggml/src/ggml-common.h. No upstream engine code is linked.
    // https://github.com/ggml-org/llama.cpp/tree/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab/ggml/src
    switch (t) {
    case 0: return {"F32", 1, 4};
    case 1: return {"F16", 1, 2};
    case 2: return {"Q4_0", 32, 18};
    case 8: return {"Q8_0", 32, 34};
    case 30: return {"BF16", 1, 2};
    default: fail("unsupported GGML tensor layout " + std::to_string(t));
    }
}

struct GgufReader::Impl {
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
    Metadata meta;
    std::vector<TensorInfo> tensors;
    std::map<std::string_view, std::size_t, std::less<>> tensor_index;
    std::uint64_t data_start = 0, payload_bytes = 0;
    std::uint32_t align = 32;
    ~Impl() {
#ifdef _WIN32
        if (mapping) ::UnmapViewOfFile(mapping);
        if (map_handle) ::CloseHandle(map_handle);
        if (file_handle != INVALID_HANDLE_VALUE) ::CloseHandle(file_handle);
#else
        if (mapping != MAP_FAILED) ::munmap(mapping, size);
        if (fd >= 0) ::close(fd);
#endif
    }
    void load(const std::filesystem::path& p) {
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
        struct stat st{};
        if (::fstat(opened_fd, &st) != 0) {
            auto error = std::string(std::strerror(errno)); ::close(opened_fd); fail("fstat: " + error);
        }
        if (!S_ISREG(st.st_mode) || st.st_size < 24 ||
            static_cast<std::uintmax_t>(st.st_size) > std::numeric_limits<std::size_t>::max() ||
            static_cast<std::uintmax_t>(st.st_size) > static_cast<std::uintmax_t>(PTRDIFF_MAX)) {
            ::close(opened_fd); fail("invalid file size or file kind");
        }
        size = static_cast<std::size_t>(st.st_size);
        mapping = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, opened_fd, 0);
        int error = errno;
        if (mapping == MAP_FAILED) {
            ::close(opened_fd);
            fail("mmap: " + std::string(std::strerror(error)));
        }
        fd = opened_fd; // Retained for read_at()/drop_cache().
        (void)::madvise(mapping, size, MADV_RANDOM);
#endif
        Cursor c{{static_cast<const std::byte*>(mapping), size}};
        if (c.read<std::uint32_t>() != 0x46554747) fail("invalid magic (only little-endian GGUF supported)");
        if (c.read<std::uint32_t>() != 3) fail("only GGUF v3 supported");
        auto nt = c.read<std::uint64_t>(), nm = c.read<std::uint64_t>();
        c.need(add(mul(nt, 32), mul(nm, 13)));
        for (std::uint64_t i = 0; i < nm; ++i) {
            auto key = c.string();
            if (key.empty()) fail("empty metadata key");
            auto entry = c.entry();
            if (!meta.emplace(key, std::move(entry)).second) fail("duplicate metadata key");
        }
        if (auto it = meta.find("general.alignment"); it != meta.end()) {
            if (it->second.type != MetadataType::uint32) fail("alignment must be uint32");
            auto n = uint_value(it->second);
            if (n == 0 || n > UINT32_MAX || (n & (n - 1))) fail("alignment must be a nonzero power of two");
            align = static_cast<std::uint32_t>(n);
        }
        c.need(mul(nt, 32));
        if (nt > tensors.max_size()) fail("too many tensors");
        tensors.reserve(static_cast<std::size_t>(nt));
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
            t.offset = c.read<std::uint64_t>();
            auto layout = ggml_type_layout(t.dtype);
            if (t.dimensions[0] % layout.block_elements) fail("tensor row is not block divisible");
            t.byte_size = mul(t.element_count / layout.block_elements, layout.block_bytes);
            if (t.offset % align) fail("unaligned tensor offset");
            payload_bytes = add(payload_bytes, t.byte_size);
            if (!tensor_index.emplace(t.name, tensors.size()).second) fail("duplicate tensor name");
            tensors.push_back(std::move(t));
        }
        data_start = add(c.pos, align - 1) & ~std::uint64_t(align - 1);
        if (data_start > size) fail("truncated alignment padding");
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        ranges.reserve(tensors.size());
        for (const auto& t : tensors) {
            auto begin = add(data_start, t.offset), end = add(begin, t.byte_size);
            if (end > size) fail("tensor payload exceeds file: " + std::string(t.name));
            ranges.emplace_back(begin, end);
        }
        std::sort(ranges.begin(), ranges.end());
        for (std::size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i].first < ranges[i-1].second) fail("overlapping tensor payloads");
    }
};
GgufReader::GgufReader(const std::filesystem::path& p) : impl_(std::make_unique<Impl>()) { impl_->load(p); }
GgufReader::~GgufReader() = default;
GgufReader::GgufReader(GgufReader&&) noexcept = default;
GgufReader& GgufReader::operator=(GgufReader&&) noexcept = default;
const std::filesystem::path& GgufReader::source_path() const { return impl_->path; }
std::uint64_t GgufReader::file_byte_size() const { return impl_->size; }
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
    return {static_cast<const std::byte*>(impl_->mapping) + impl_->data_start + t->offset,
            static_cast<std::size_t>(t->byte_size)};
}
std::uint64_t GgufReader::tensor_file_offset(std::string_view name) const {
    auto t = find_tensor(name);
    if (!t) throw std::out_of_range("GGUF: tensor not found: " + std::string(name));
    return impl_->data_start + t->offset;
}
void GgufReader::read_at(std::uint64_t file_offset, void* dst, std::size_t n) const {
    if (n == 0) return;
    if (!dst) fail("read_at: null destination buffer");
#ifdef _WIN32
    if (impl_->file_handle == INVALID_HANDLE_VALUE) fail("read_at: file handle not open");
    if (file_offset > impl_->size || n > impl_->size - file_offset) {
        fail("read_at out of bounds at " + std::to_string(file_offset) + " (" + std::to_string(n) + " bytes)");
    }
    auto* out = static_cast<std::byte*>(dst);
    constexpr std::size_t kMaxChunk = 1ull << 30; // ReadFile takes DWORD count.
    while (n > 0) {
        const DWORD want = static_cast<DWORD>(std::min<std::size_t>(n, kMaxChunk));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(file_offset & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(file_offset >> 32);
        DWORD got = 0;
        if (!::ReadFile(impl_->file_handle, out, want, &got, &ov)) {
            fail("ReadFile at " + std::to_string(file_offset) + ": win32 error " + std::to_string(::GetLastError()));
        }
        if (got == 0) fail("unexpected EOF at " + std::to_string(file_offset));
        file_offset += static_cast<std::uint64_t>(got);
        out += got;
        n -= static_cast<std::size_t>(got);
    }
#else
    if (impl_->fd < 0) fail("read_at: file descriptor not open");
    if (file_offset > impl_->size || n > impl_->size - file_offset) {
        fail("read_at out of bounds at " + std::to_string(file_offset) + " (" + std::to_string(n) + " bytes)");
    }
    auto* out = static_cast<std::byte*>(dst);
    while (n > 0) {
        const ssize_t got = ::pread(impl_->fd, out, n, static_cast<off_t>(file_offset));
        if (got < 0) {
            if (errno == EINTR) continue;
            fail("pread at " + std::to_string(file_offset) + ": " + std::strerror(errno));
        }
        if (got == 0) fail("unexpected EOF at " + std::to_string(file_offset));
        file_offset += static_cast<std::uint64_t>(got);
        out += got;
        n -= static_cast<std::size_t>(got);
    }
#endif
}
void GgufReader::drop_cache(std::uint64_t file_offset, std::size_t n) const {
#ifdef _WIN32
    (void)file_offset;
    (void)n;
#else
    if (n == 0 || impl_->fd < 0) return;
    if (file_offset >= impl_->size) return;
    const std::size_t clamped = std::min<std::size_t>(n, impl_->size - static_cast<std::size_t>(file_offset));
    // Best-effort: keep multi-GiB tensor payloads from evicting working pages on low-RAM hosts.
    (void)::posix_fadvise(impl_->fd, static_cast<off_t>(file_offset), static_cast<off_t>(clamped),
                          POSIX_FADV_DONTNEED);
#endif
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
