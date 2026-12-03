#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace g4 {
enum class MetadataType : std::uint32_t {
    uint8, int8, uint16, int16, uint32, int32, float32, boolean,
    string, array, uint64, int64, float64
};
using MetadataScalar = std::variant<std::uint8_t, std::int8_t, std::uint16_t,
    std::int16_t, std::uint32_t, std::int32_t, float, bool, std::string_view,
    std::uint64_t, std::int64_t, double>;
struct MetadataArray {
    MetadataType element_type;
    std::vector<MetadataScalar> values;
};
using MetadataValue = std::variant<MetadataScalar, MetadataArray>;
struct MetadataEntry {
    MetadataType type;
    MetadataValue value;
};
using Metadata = std::map<std::string_view, MetadataEntry, std::less<>>;
struct TensorInfo {
    std::string_view name;
    // GGML order: dimensions[0] is contiguous and must contain whole blocks.
    std::vector<std::uint64_t> dimensions;
    std::uint32_t dtype;
    std::uint64_t offset; // Relative to the aligned tensor data section.
    std::uint64_t byte_size;
    std::uint64_t element_count;
};
struct TypeLayout {
    std::string_view name;
    std::uint64_t block_elements;
    std::uint64_t block_bytes;
};
// Throws std::runtime_error for unsupported layouts, including removed types.
TypeLayout ggml_type_layout(std::uint32_t dtype);

// Linux/POSIX read-only mapping. The source file must remain unchanged while open.
// All returned views expire with the reader (or its move-assignment/destruction).
// Only descriptor tables and decoded metadata scalars are allocated on the heap.
class GgufReader {
public:
    explicit GgufReader(const std::filesystem::path& path);
    ~GgufReader();
    GgufReader(GgufReader&&) noexcept;
    GgufReader& operator=(GgufReader&&) noexcept;
    GgufReader(const GgufReader&) = delete;
    GgufReader& operator=(const GgufReader&) = delete;

    const std::filesystem::path& source_path() const;
    std::uint64_t file_byte_size() const;
    std::uint64_t tensor_byte_size() const; // Sum of payloads, excluding padding.
    std::uint64_t data_offset() const;
    std::uint32_t alignment() const;
    const Metadata& metadata() const;
    std::span<const TensorInfo> tensors() const;
    const TensorInfo* find_tensor(std::string_view name) const;
    std::span<const std::byte> tensor_data(std::string_view name) const;
    // Streamed access for low-RAM hosts: pread into a caller-owned buffer without
    // faulting tensor payloads through the mapping (mmap stays for header/metadata).
    std::uint64_t tensor_file_offset(std::string_view name) const;
    void read_at(std::uint64_t file_offset, void* dst, std::size_t n) const;
    // Best-effort hint for the OS to drop page cache for a payload range we will not re-read.
    void drop_cache(std::uint64_t file_offset, std::size_t n) const;
    // Missing keys return nullopt; present keys of incompatible type throw.
    // get_uint also accepts nonnegative signed integers; get_float accepts f32/f64.
    std::optional<std::uint64_t> get_uint(std::string_view key) const;
    std::optional<double> get_float(std::string_view key) const;
    std::optional<std::string_view> get_string(std::string_view key) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace g4
