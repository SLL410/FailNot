#include "g4/model_registry.hpp"
#include "g4/gguf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace g4 {
namespace {

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t offset = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        char a = s[offset + i];
        char b = suffix[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

bool has_path_separator(std::string_view s) {
    return s.find('/') != std::string_view::npos || s.find('\\') != std::string_view::npos;
}

bool is_gguf_filename(std::string_view filename) {
    return filename.size() > 5 && ends_with_ci(filename, ".gguf");
}

std::string strip_gguf_extension(std::string_view filename) {
    if (is_gguf_filename(filename)) {
        return std::string(filename.substr(0, filename.size() - 5));
    }
    return std::string(filename);
}

bool is_regular_file_noexcept(const std::filesystem::path& p) {
    std::error_code ec;
    const auto st = std::filesystem::status(p, ec);
    return !ec && std::filesystem::is_regular_file(st);
}

bool is_directory_noexcept(const std::filesystem::path& p) {
    std::error_code ec;
    const auto st = std::filesystem::status(p, ec);
    return !ec && std::filesystem::is_directory(st);
}

std::string read_env_nonempty(const char* name) {
    const char* val = std::getenv(name);
    if (!val || *val == '\0') return {};
    return std::string(val);
}

std::filesystem::path normalize_configured_dir(
    const std::filesystem::path& dir,
    const std::filesystem::path& cwd,
    bool custom_cwd) {
    if (dir.is_absolute() || !custom_cwd) {
        return dir.lexically_normal();
    }
    return (cwd / dir).lexically_normal();
}

std::filesystem::path resolve_default_dir(
    const std::filesystem::path& cli_override,
    const char* env_var,
    std::string_view default_subdir,
    const std::filesystem::path& cwd,
    bool custom_cwd,
    const std::filesystem::path& exe_dir,
    bool allow_env) {
    if (!cli_override.empty()) {
        return normalize_configured_dir(cli_override, cwd, custom_cwd);
    }
    if (allow_env) {
        const std::string env_val = read_env_nonempty(env_var);
        if (!env_val.empty()) {
            return normalize_configured_dir(std::filesystem::path(env_val), cwd, custom_cwd);
        }
    }
    const std::filesystem::path cwd_candidate = (cwd / default_subdir).lexically_normal();
    if (is_directory_noexcept(cwd_candidate)) {
        return cwd_candidate;
    }
    if (!exe_dir.empty()) {
        const std::filesystem::path exe_candidate = (exe_dir / default_subdir).lexically_normal();
        if (is_directory_noexcept(exe_candidate)) {
            return exe_candidate;
        }
    }
    return cwd_candidate;
}

struct SplitShardFilename {
    std::string prefix;
    uint32_t shard_no = 0;    // 1-based XXXXX
    uint32_t shard_count = 0; // YYYYY (>= 2)
};

bool parse_5digits_ascii(std::string_view s, uint32_t& out) {
    if (s.size() != 5u) return false;
    uint32_t v = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10u + static_cast<uint32_t>(ch - '0');
    }
    out = v;
    return true;
}

std::optional<SplitShardFilename> parse_split_shard_filename(std::string_view filename) {
    constexpr size_t kSuffixLen = 20u; // "-XXXXX-of-YYYYY.gguf"
    if (filename.size() <= kSuffixLen || !ends_with_ci(filename, ".gguf")) return std::nullopt;
    const size_t base = filename.size() - kSuffixLen;
    if (filename[base] != '-') return std::nullopt;
    if (filename.substr(base + 6u, 4u) != "-of-") return std::nullopt;
    uint32_t no = 0;
    uint32_t count = 0;
    if (!parse_5digits_ascii(filename.substr(base + 1u, 5u), no)) return std::nullopt;
    if (!parse_5digits_ascii(filename.substr(base + 10u, 5u), count)) return std::nullopt;
    if (count < 2u || no == 0u || no > count) return std::nullopt;
    SplitShardFilename res;
    res.prefix = std::string(filename.substr(0u, base));
    res.shard_no = no;
    res.shard_count = count;
    return res;
}

std::vector<ModelEntry> discover_gguf_entries(const std::filesystem::path& dir) {
    std::vector<ModelEntry> raw_entries;
    if (dir.empty() || !is_directory_noexcept(dir)) {
        return raw_entries;
    }
    std::error_code ec;
    std::filesystem::directory_iterator it(dir, ec);
    if (ec) return raw_entries;
    for (const std::filesystem::directory_iterator end; it != end; it.increment(ec)) {
        if (ec) break;
        const std::filesystem::path p = it->path();
        const std::string filename = p.filename().string();
        if (!is_gguf_filename(filename)) continue;
        if (!is_regular_file_noexcept(p)) continue;
        std::error_code sz_ec;
        const uint64_t sz = std::filesystem::file_size(p, sz_ec);
        ModelEntry entry;
        entry.name = filename;
        entry.stem = strip_gguf_extension(filename);
        entry.path = p.lexically_normal();
        entry.size_bytes = sz_ec ? 0u : sz;
        raw_entries.push_back(std::move(entry));
    }
    std::sort(raw_entries.begin(), raw_entries.end(), [](const ModelEntry& a, const ModelEntry& b) {
        const std::string la = to_lower_ascii(a.name);
        const std::string lb = to_lower_ascii(b.name);
        if (la != lb) return la < lb;
        return a.name < b.name;
    });

    // Collapse split GGUF shard groups (*-XXXXX-of-YYYYY.gguf) under shard 00001
    // (or lowest present shard if 00001 is missing), summing size_bytes across all
    // present shards and hiding shards 00002..YYYYY from candidate ambiguity.
    struct SplitGroup {
        ModelEntry primary;
        uint32_t primary_shard_no = std::numeric_limits<uint32_t>::max();
        uint64_t total_size_bytes = 0;
    };
    using GroupKey = std::pair<std::string, uint32_t>;
    std::map<GroupKey, SplitGroup> split_groups;
    std::vector<ModelEntry> entries;
    entries.reserve(raw_entries.size());

    for (auto& entry : raw_entries) {
        const auto split = parse_split_shard_filename(entry.name);
        if (!split.has_value()) {
            entries.push_back(std::move(entry));
            continue;
        }
#ifdef _WIN32
        const std::string prefix_key = to_lower_ascii(split->prefix);
#else
        const std::string prefix_key = split->prefix;
#endif
        auto& group = split_groups[GroupKey{prefix_key, split->shard_count}];
        if (entry.size_bytes > std::numeric_limits<uint64_t>::max() - group.total_size_bytes) {
            group.total_size_bytes = std::numeric_limits<uint64_t>::max();
        } else {
            group.total_size_bytes += entry.size_bytes;
        }
        if (split->shard_no < group.primary_shard_no) {
            group.primary_shard_no = split->shard_no;
            group.primary = std::move(entry);
        }
    }

    for (auto& [key, group] : split_groups) {
        (void)key;
        group.primary.size_bytes = group.total_size_bytes;
        entries.push_back(std::move(group.primary));
    }

    std::sort(entries.begin(), entries.end(), [](const ModelEntry& a, const ModelEntry& b) {
        const std::string la = to_lower_ascii(a.name);
        const std::string lb = to_lower_ascii(b.name);
        if (la != lb) return la < lb;
        return a.name < b.name;
    });
    return entries;
}

std::string format_candidate_list(const std::vector<ModelEntry>& entries) {
    if (entries.empty()) return "  (none)";
    std::ostringstream oss;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) oss << '\n';
        oss << "  - " << entries[i].name << " (" << format_byte_size(entries[i].size_bytes) << ")";
    }
    return oss.str();
}

struct GgufMtpHeaderInfo {
    bool valid_gguf = false;
    bool is_mtp_assistant = false;
    bool has_embedding_length_out = false;
    uint32_t embedding_length_out = 0;
};

constexpr uint32_t kGgufTypeUint8 = 0;
constexpr uint32_t kGgufTypeInt8 = 1;
constexpr uint32_t kGgufTypeUint16 = 2;
constexpr uint32_t kGgufTypeInt16 = 3;
constexpr uint32_t kGgufTypeUint32 = 4;
constexpr uint32_t kGgufTypeInt32 = 5;
constexpr uint32_t kGgufTypeFloat32 = 6;
constexpr uint32_t kGgufTypeBool = 7;
constexpr uint32_t kGgufTypeString = 8;
constexpr uint32_t kGgufTypeArray = 9;
constexpr uint32_t kGgufTypeUint64 = 10;
constexpr uint32_t kGgufTypeInt64 = 11;
constexpr uint32_t kGgufTypeFloat64 = 12;

template <typename UnsignedT>
bool read_le_uint(std::ifstream& in, UnsignedT& out) {
    unsigned char buf[sizeof(UnsignedT)]{};
    in.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(sizeof(UnsignedT)));
    if (!in) return false;
    UnsignedT val = 0;
    for (size_t i = 0; i < sizeof(UnsignedT); ++i) {
        val |= static_cast<UnsignedT>(buf[i]) << (8u * i);
    }
    out = val;
    return true;
}

bool skip_bytes(std::ifstream& in, uint64_t n, uint64_t file_size) {
    if (n == 0) return true;
    const std::streampos cur_pos = in.tellg();
    if (!in || cur_pos < 0) return false;
    const uint64_t cur = static_cast<uint64_t>(cur_pos);
    if (cur > file_size || n > file_size - cur) return false;
    const uint64_t max_step = static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
    uint64_t rem = n;
    while (rem > 0) {
        const uint64_t step = std::min(rem, max_step);
        in.seekg(static_cast<std::streamoff>(step), std::ios::cur);
        if (!in) return false;
        rem -= step;
    }
    return true;
}

uint64_t gguf_scalar_byte_width(uint32_t vtype) noexcept {
    switch (vtype) {
        case kGgufTypeUint8:
        case kGgufTypeInt8:
        case kGgufTypeBool:
            return 1u;
        case kGgufTypeUint16:
        case kGgufTypeInt16:
            return 2u;
        case kGgufTypeUint32:
        case kGgufTypeInt32:
        case kGgufTypeFloat32:
            return 4u;
        case kGgufTypeUint64:
        case kGgufTypeInt64:
        case kGgufTypeFloat64:
            return 8u;
        default:
            return 0u;
    }
}

bool skip_gguf_string(std::ifstream& in, uint64_t file_size) {
    uint64_t len = 0;
    if (!read_le_uint(in, len)) return false;
    return skip_bytes(in, len, file_size);
}

bool read_gguf_string_bounded(std::ifstream& in, std::string& out, uint64_t max_len) {
    uint64_t len = 0;
    if (!read_le_uint(in, len)) return false;
    if (len > max_len) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0) {
        in.read(out.data(), static_cast<std::streamsize>(len));
        if (!in) return false;
    }
    return true;
}

bool read_gguf_nonneg_uint32(std::ifstream& in, uint32_t vtype, uint32_t& out) {
    switch (vtype) {
        case kGgufTypeUint8: {
            uint8_t v = 0;
            if (!read_le_uint(in, v)) return false;
            out = v;
            return true;
        }
        case kGgufTypeInt8: {
            uint8_t raw = 0;
            if (!read_le_uint(in, raw)) return false;
            const auto v = static_cast<int8_t>(raw);
            if (v < 0) return false;
            out = static_cast<uint32_t>(v);
            return true;
        }
        case kGgufTypeUint16: {
            uint16_t v = 0;
            if (!read_le_uint(in, v)) return false;
            out = v;
            return true;
        }
        case kGgufTypeInt16: {
            uint16_t raw = 0;
            if (!read_le_uint(in, raw)) return false;
            const auto v = static_cast<int16_t>(raw);
            if (v < 0) return false;
            out = static_cast<uint32_t>(v);
            return true;
        }
        case kGgufTypeUint32: {
            uint32_t v = 0;
            if (!read_le_uint(in, v)) return false;
            out = v;
            return true;
        }
        case kGgufTypeInt32: {
            uint32_t raw = 0;
            if (!read_le_uint(in, raw)) return false;
            const auto v = static_cast<int32_t>(raw);
            if (v < 0) return false;
            out = static_cast<uint32_t>(v);
            return true;
        }
        case kGgufTypeUint64: {
            uint64_t v = 0;
            if (!read_le_uint(in, v) || v > std::numeric_limits<uint32_t>::max()) return false;
            out = static_cast<uint32_t>(v);
            return true;
        }
        case kGgufTypeInt64: {
            uint64_t raw = 0;
            if (!read_le_uint(in, raw)) return false;
            const auto v = static_cast<int64_t>(raw);
            if (v < 0 || static_cast<uint64_t>(v) > std::numeric_limits<uint32_t>::max()) return false;
            out = static_cast<uint32_t>(v);
            return true;
        }
        default:
            return false;
    }
}

bool read_gguf_bool(std::ifstream& in, uint32_t vtype, bool& out) {
    if (vtype == kGgufTypeBool) {
        uint8_t raw = 0;
        if (!read_le_uint(in, raw) || raw > 1u) return false;
        out = (raw != 0u);
        return true;
    }
    uint32_t v = 0;
    if (read_gguf_nonneg_uint32(in, vtype, v)) {
        out = (v != 0u);
        return true;
    }
    return false;
}

bool skip_gguf_value(std::ifstream& in, uint32_t vtype, uint64_t file_size) {
    if (vtype == kGgufTypeString) {
        return skip_gguf_string(in, file_size);
    }
    if (vtype == kGgufTypeArray) {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!read_le_uint(in, elem_type) || !read_le_uint(in, count)) return false;
        if (elem_type == kGgufTypeArray) return false;
        if (elem_type == kGgufTypeString) {
            const std::streampos cur_pos = in.tellg();
            if (!in || cur_pos < 0) return false;
            const uint64_t cur = static_cast<uint64_t>(cur_pos);
            if (cur > file_size || count > (file_size - cur) / 8u) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_string(in, file_size)) return false;
            }
            return true;
        }
        const uint64_t w = gguf_scalar_byte_width(elem_type);
        if (w == 0) return false;
        if (count > std::numeric_limits<uint64_t>::max() / w) return false;
        return skip_bytes(in, count * w, file_size);
    }
    const uint64_t w = gguf_scalar_byte_width(vtype);
    if (w == 0) return false;
    return skip_bytes(in, w, file_size);
}

bool gguf_tensor_byte_size_if_known(uint32_t dtype, uint64_t dim0, uint64_t elem_count,
                                    uint64_t& byte_size, bool& known_dtype) noexcept {
    TypeLayout layout{};
    try {
        layout = ggml_type_layout(dtype);
    } catch (...) {
        known_dtype = false;
        return true;
    }
    known_dtype = true;
    if (layout.block_elements == 0u || (dim0 % layout.block_elements) != 0u) return false;
    const uint64_t n_blocks = elem_count / layout.block_elements;
    if (n_blocks > std::numeric_limits<uint64_t>::max() / layout.block_bytes) return false;
    byte_size = n_blocks * layout.block_bytes;
    return true;
}

bool validate_gguf_tensor_table(
    std::ifstream& in,
    uint64_t n_tensors,
    uint32_t alignment,
    uint64_t file_size) {
    if (n_tensors == 0u) return true;
    uint64_t max_tensor_end_rel = 0u;
    for (uint64_t t = 0; t < n_tensors; ++t) {
        uint64_t name_len = 0;
        if (!read_le_uint(in, name_len) || name_len == 0u || name_len > 4096u) {
            return false;
        }
        if (!skip_bytes(in, name_len, file_size)) {
            return false;
        }
        uint32_t n_dims = 0;
        if (!read_le_uint(in, n_dims) || n_dims == 0u || n_dims > 4u) {
            return false;
        }
        uint64_t elem_count = 1u;
        uint64_t dim0 = 0u;
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!read_le_uint(in, dim) || dim == 0u ||
                dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            if (d == 0u) dim0 = dim;
            if (elem_count > std::numeric_limits<uint64_t>::max() / dim) {
                return false;
            }
            elem_count *= dim;
        }
        uint32_t dtype = 0;
        uint64_t offset = 0;
        if (!read_le_uint(in, dtype) || !read_le_uint(in, offset)) {
            return false;
        }
        if ((offset % alignment) != 0u) {
            return false;
        }
        uint64_t tensor_bytes = 0u;
        bool known_dtype = false;
        if (!gguf_tensor_byte_size_if_known(dtype, dim0, elem_count, tensor_bytes, known_dtype)) {
            return false;
        }
        uint64_t end_rel = offset;
        if (known_dtype) {
            if (tensor_bytes > std::numeric_limits<uint64_t>::max() - offset) {
                return false;
            }
            end_rel = offset + tensor_bytes;
        }
        if (end_rel > max_tensor_end_rel) {
            max_tensor_end_rel = end_rel;
        }
    }
    const std::streampos hdr_end_pos = in.tellg();
    if (!in || hdr_end_pos < 0) return false;
    const uint64_t hdr_end = static_cast<uint64_t>(hdr_end_pos);
    const uint64_t align_mask = static_cast<uint64_t>(alignment) - 1u;
    if (hdr_end > std::numeric_limits<uint64_t>::max() - align_mask) {
        return false;
    }
    const uint64_t data_start = (hdr_end + align_mask) & ~align_mask;
    if (data_start > file_size || max_tensor_end_rel > file_size - data_start) {
        return false;
    }
    return true;
}

// Header-only GGUF metadata & tensor-table validator (no mmap, no tensor payload reads).
// Exits immediately once general.architecture is non-MTP, but for MTP assistant candidates
// validates ALL kv_count entries, ALL tensor_count tensor info headers, and aligned data bounds
// so truncated files are rejected consistently with GgufReader.
GgufMtpHeaderInfo peek_gguf_mtp_header(const std::filesystem::path& path) {
    GgufMtpHeaderInfo info{};
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return info;

    const std::streampos end_pos = in.tellg();
    if (!in || end_pos < 24) return info;
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    in.seekg(0, std::ios::beg);
    if (!in) return info;

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!read_le_uint(in, magic) || magic != 0x46554747u) return info;
    if (!read_le_uint(in, version) || (version != 2u && version != 3u)) return info;
    if (!read_le_uint(in, n_tensors) || !read_le_uint(in, n_kv)) return info;
    if (n_kv > 1000000ull || n_tensors > 1000000ull) return info;
    const uint64_t body_bytes = file_size - 24u;
    if (n_kv > body_bytes / 13u) return info;
    if (n_tensors > (body_bytes - n_kv * 13u) / 32u) return info;

    info.valid_gguf = true;
    uint32_t alignment = 32u;
    std::string key;
    std::string str_val;

    for (uint64_t i = 0; i < n_kv; ++i) {
        if (!read_gguf_string_bounded(in, key, 4096u) || key.empty()) {
            return GgufMtpHeaderInfo{};
        }
        uint32_t vtype = 0;
        if (!read_le_uint(in, vtype) || vtype > kGgufTypeFloat64) {
            return GgufMtpHeaderInfo{};
        }

        if (key == "general.architecture") {
            if (vtype != kGgufTypeString || !read_gguf_string_bounded(in, str_val, 256u)) {
                return GgufMtpHeaderInfo{};
            }
            info.is_mtp_assistant = (str_val == "gemma4-assistant");
            if (!info.is_mtp_assistant) {
                return info;
            }
        } else if (key == "gemma4-assistant.embedding_length_out") {
            uint32_t dim = 0;
            if (read_gguf_nonneg_uint32(in, vtype, dim)) {
                info.has_embedding_length_out = true;
                info.embedding_length_out = dim;
            } else {
                return GgufMtpHeaderInfo{};
            }
        } else if (key == "general.alignment") {
            uint32_t align_val = 0;
            if (vtype != kGgufTypeUint32 || !read_le_uint(in, align_val) ||
                align_val == 0u || (align_val & (align_val - 1u)) != 0u) {
                return GgufMtpHeaderInfo{};
            }
            alignment = align_val;
        } else {
            if (!skip_gguf_value(in, vtype, file_size)) {
                return GgufMtpHeaderInfo{};
            }
        }
    }

    if (!info.is_mtp_assistant) {
        return info;
    }

    if (!validate_gguf_tensor_table(in, n_tensors, alignment, file_size)) {
        return GgufMtpHeaderInfo{};
    }

    return info;
}

bool matches_mtp_header(const GgufMtpHeaderInfo& hdr, uint32_t target_hidden_dim) noexcept {
    if (!hdr.valid_gguf || !hdr.is_mtp_assistant) return false;
    if (target_hidden_dim != 0u) {
        return hdr.has_embedding_length_out && hdr.embedding_length_out == target_hidden_dim;
    }
    return true;
}

std::string format_mtp_candidate_list(
    const std::vector<std::pair<ModelEntry, GgufMtpHeaderInfo>>& entries) {
    if (entries.empty()) return "  (none)";
    std::ostringstream oss;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) oss << '\n';
        oss << "  - " << entries[i].first.name
            << " (" << format_byte_size(entries[i].first.size_bytes);
        if (entries[i].second.is_mtp_assistant && entries[i].second.has_embedding_length_out) {
            oss << ", embedding_length_out=" << entries[i].second.embedding_length_out;
        }
        oss << ")";
    }
    return oss.str();
}

struct MmprojCandidate {
    ModelEntry entry;
    std::optional<MmprojCapabilities> caps;
};

std::string format_mmproj_capability_tag(const std::optional<MmprojCapabilities>& caps) {
    if (!caps.has_value() || !caps->is_clip_mmproj) {
        return {};
    }
    std::ostringstream oss;
    if (caps->has_vision && caps->has_audio) {
        oss << "[vision+audio";
        if (caps->vision_projection_dim != 0u && caps->audio_projection_dim != 0u) {
            if (caps->vision_projection_dim == caps->audio_projection_dim) {
                oss << " dim=" << caps->vision_projection_dim;
            } else {
                oss << " vision_dim=" << caps->vision_projection_dim
                    << " audio_dim=" << caps->audio_projection_dim;
            }
        } else if (caps->vision_projection_dim != 0u) {
            oss << " vision_dim=" << caps->vision_projection_dim;
        } else if (caps->audio_projection_dim != 0u) {
            oss << " audio_dim=" << caps->audio_projection_dim;
        }
        if (!caps->projector_type.empty()) {
            oss << ' ' << caps->projector_type;
        }
        if (!caps->audio_projector_type.empty() &&
            caps->audio_projector_type != caps->projector_type) {
            oss << ' ' << caps->audio_projector_type;
        }
        oss << ']';
    } else if (caps->has_vision) {
        oss << "[vision";
        if (caps->vision_projection_dim != 0u) {
            oss << " dim=" << caps->vision_projection_dim;
        }
        if (!caps->projector_type.empty()) {
            oss << ' ' << caps->projector_type;
        }
        oss << ']';
    } else if (caps->has_audio) {
        oss << "[audio";
        if (caps->audio_projection_dim != 0u) {
            oss << " dim=" << caps->audio_projection_dim;
        }
        if (!caps->audio_projector_type.empty()) {
            oss << ' ' << caps->audio_projector_type;
        } else if (!caps->projector_type.empty()) {
            oss << ' ' << caps->projector_type;
        }
        oss << ']';
    } else {
        oss << "[mmproj";
        if (!caps->projector_type.empty()) {
            oss << ' ' << caps->projector_type;
        }
        oss << ']';
    }
    return oss.str();
}

std::string format_mmproj_candidate_list(const std::vector<MmprojCandidate>& candidates) {
    if (candidates.empty()) return "  (none)";
    std::ostringstream oss;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (i > 0) oss << '\n';
        oss << "  - " << candidates[i].entry.name
            << " (" << format_byte_size(candidates[i].entry.size_bytes) << ")";
        const std::string tag = format_mmproj_capability_tag(candidates[i].caps);
        if (!tag.empty()) {
            oss << ' ' << tag;
        }
    }
    return oss.str();
}

std::vector<MmprojCandidate> inspect_mmproj_entries(const std::vector<ModelEntry>& entries) {
    std::vector<MmprojCandidate> out;
    out.reserve(entries.size());
    for (const auto& entry : entries) {
        out.push_back(MmprojCandidate{entry, peek_mmproj_capabilities(entry.path)});
    }
    return out;
}

std::string format_mmproj_candidate_list(const std::vector<ModelEntry>& entries) {
    if (entries.empty()) return "  (none)";
    return format_mmproj_candidate_list(inspect_mmproj_entries(entries));
}

bool matches_mmproj_capability(
    const std::optional<MmprojCapabilities>& caps,
    uint32_t target_hidden_dim,
    bool audio_mode) noexcept {
    if (!caps.has_value() || !caps->is_clip_mmproj) {
        return false;
    }
    if (audio_mode) {
        if (!caps->has_audio) return false;
        return target_hidden_dim == 0u || caps->audio_projection_dim == target_hidden_dim;
    }
    if (!caps->has_vision) return false;
    return target_hidden_dim == 0u || caps->vision_projection_dim == target_hidden_dim;
}

} // namespace

std::optional<MmprojCapabilities> peek_mmproj_capabilities(const std::filesystem::path& path) {
    try {
        if (path.empty() || !is_regular_file_noexcept(path)) {
            return std::nullopt;
        }
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) return std::nullopt;

        const std::streampos end_pos = in.tellg();
        if (!in || end_pos < 24) return std::nullopt;
        const uint64_t file_size = static_cast<uint64_t>(end_pos);
        in.seekg(0, std::ios::beg);
        if (!in) return std::nullopt;

        uint32_t magic = 0;
        uint32_t version = 0;
        uint64_t n_tensors = 0;
        uint64_t n_kv = 0;
        if (!read_le_uint(in, magic) || magic != 0x46554747u) return std::nullopt;
        if (!read_le_uint(in, version) || (version != 2u && version != 3u)) return std::nullopt;
        if (!read_le_uint(in, n_tensors) || !read_le_uint(in, n_kv)) return std::nullopt;
        if (n_kv > 1000000ull || n_tensors > 1000000ull) return std::nullopt;
        const uint64_t body_bytes = file_size - 24u;
        if (n_kv > body_bytes / 13u) return std::nullopt;
        if (n_tensors > (body_bytes - n_kv * 13u) / 32u) return std::nullopt;

        MmprojCapabilities caps{};
        uint32_t alignment = 32u;
        bool has_clip_projector_type = false;
        std::string vision_projector_type;
        std::string key;
        std::string str_val;

        for (uint64_t i = 0; i < n_kv; ++i) {
            if (!read_gguf_string_bounded(in, key, 4096u) || key.empty()) {
                return std::nullopt;
            }
            uint32_t vtype = 0;
            if (!read_le_uint(in, vtype) || vtype > kGgufTypeFloat64) {
                return std::nullopt;
            }

            if (key == "general.architecture") {
                if (vtype != kGgufTypeString || !read_gguf_string_bounded(in, str_val, 256u)) {
                    return std::nullopt;
                }
                if (str_val == "clip") {
                    caps.is_clip_mmproj = true;
                }
            } else if (key == "general.type") {
                if (vtype != kGgufTypeString || !read_gguf_string_bounded(in, str_val, 256u)) {
                    return std::nullopt;
                }
                if (str_val == "mmproj") {
                    caps.is_clip_mmproj = true;
                }
            } else if (key == "general.name") {
                if (vtype != kGgufTypeString || !read_gguf_string_bounded(in, str_val, 4096u)) {
                    return std::nullopt;
                }
                caps.model_name = str_val;
            } else if (key == "general.alignment") {
                uint32_t align_val = 0;
                if (vtype != kGgufTypeUint32 || !read_le_uint(in, align_val) ||
                    align_val == 0u || (align_val & (align_val - 1u)) != 0u) {
                    return std::nullopt;
                }
                alignment = align_val;
            } else if (key == "clip.has_vision_encoder") {
                if (!read_gguf_bool(in, vtype, caps.has_vision)) {
                    return std::nullopt;
                }
            } else if (key == "clip.has_audio_encoder") {
                if (!read_gguf_bool(in, vtype, caps.has_audio)) {
                    return std::nullopt;
                }
            } else if (key == "clip.vision.projection_dim") {
                if (!read_gguf_nonneg_uint32(in, vtype, caps.vision_projection_dim)) {
                    return std::nullopt;
                }
            } else if (key == "clip.audio.projection_dim") {
                if (!read_gguf_nonneg_uint32(in, vtype, caps.audio_projection_dim)) {
                    return std::nullopt;
                }
            } else if (key == "clip.vision.image_size") {
                if (!read_gguf_nonneg_uint32(in, vtype, caps.image_size)) {
                    return std::nullopt;
                }
            } else if (key == "clip.projector_type") {
                if (vtype != kGgufTypeString || !read_gguf_string_bounded(in, str_val, 256u)) {
                    return std::nullopt;
                }
                caps.projector_type = str_val;
                has_clip_projector_type = true;
            } else if (key == "clip.vision.projector_type") {
                if (vtype != kGgufTypeString || !read_gguf_string_bounded(in, str_val, 256u)) {
                    return std::nullopt;
                }
                vision_projector_type = str_val;
            } else if (key == "clip.audio.projector_type") {
                if (vtype != kGgufTypeString || !read_gguf_string_bounded(in, str_val, 256u)) {
                    return std::nullopt;
                }
                caps.audio_projector_type = str_val;
            } else {
                if (!skip_gguf_value(in, vtype, file_size)) {
                    return std::nullopt;
                }
            }
        }

        if (!has_clip_projector_type && !vision_projector_type.empty()) {
            caps.projector_type = std::move(vision_projector_type);
        }

        if (caps.is_clip_mmproj && !validate_gguf_tensor_table(in, n_tensors, alignment, file_size)) {
            return std::nullopt;
        }

        return caps;
    } catch (...) {
        return std::nullopt;
    }
}

std::filesystem::path detect_executable_dir(const char* argv0) {
#ifdef _WIN32
    std::wstring buf(MAX_PATH, L'\0');
    while (true) {
        const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (len == 0) break;
        if (len < buf.size()) {
            buf.resize(len);
            return std::filesystem::path(buf).parent_path();
        }
        buf.resize(buf.size() * 2);
    }
#else
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !self.empty()) {
        return self.parent_path();
    }
#endif
    if (argv0 && *argv0 != '\0') {
        std::error_code ec;
        std::filesystem::path p(argv0);
        if (p.has_parent_path()) {
            const auto canon = std::filesystem::weakly_canonical(p, ec);
            if (!ec && !canon.empty()) return canon.parent_path();
            return p.parent_path();
        }
    }
    return {};
}

std::string format_byte_size(uint64_t bytes) {
    static constexpr const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    if (bytes < 1024u) {
        return std::to_string(bytes) + " B";
    }
    double val = static_cast<double>(bytes);
    size_t unit = 0;
    while (val >= 1024.0 && unit + 1 < std::size(kUnits)) {
        val /= 1024.0;
        ++unit;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << val << ' ' << kUnits[unit];
    return oss.str();
}

ModelRegistry::ModelRegistry(const ModelRegistryConfig& config) {
    if (!config.cwd.empty()) {
        cwd_ = config.cwd.lexically_normal();
        custom_cwd_ = true;
    } else {
        std::error_code ec;
        cwd_ = std::filesystem::current_path(ec);
        if (ec) cwd_ = ".";
        custom_cwd_ = false;
    }
    const std::filesystem::path exe_dir =
        config.exe_dir.empty() ? detect_executable_dir() : config.exe_dir.lexically_normal();
    model_dir_ = resolve_default_dir(
        config.model_dir, "G4_MODEL_DIR", "model", cwd_, custom_cwd_, exe_dir, config.allow_env);
    mmproj_dir_ = resolve_default_dir(
        config.mmproj_dir, "G4_MMPROJ_DIR", "mmproj", cwd_, custom_cwd_, exe_dir, config.allow_env);
}

std::vector<ModelEntry> ModelRegistry::list_models() const {
    return discover_gguf_entries(model_dir_);
}

std::vector<ModelEntry> ModelRegistry::list_mmprojs() const {
    return discover_gguf_entries(mmproj_dir_);
}

std::filesystem::path ModelRegistry::resolve_exact_path(std::string_view arg) const {
    const std::filesystem::path p(arg);
    if (p.is_absolute() || !custom_cwd_) {
        return p;
    }
    return (cwd_ / p).lexically_normal();
}

std::filesystem::path ModelRegistry::resolve_required_in_dir(
    std::string_view arg,
    const std::filesystem::path& dir,
    std::string_view kind_label,
    std::string_view flag_name,
    std::string_view dir_flag,
    std::string_view env_var,
    bool annotate_mmproj) const {
    const auto format_entries = [annotate_mmproj](const std::vector<ModelEntry>& list) {
        return annotate_mmproj ? format_mmproj_candidate_list(list) : format_candidate_list(list);
    };
    const std::string lower_arg = to_lower_ascii(arg);

    // Omitted or "auto": auto-select when <dir> contains exactly one .gguf file.
    if (arg.empty() || lower_arg == "auto") {
        const auto entries = discover_gguf_entries(dir);
        if (entries.size() == 1) {
            return entries[0].path;
        }
        std::ostringstream oss;
        if (entries.empty()) {
            oss << "no .gguf " << kind_label << " found in \"" << dir.string()
                << "\". Place a .gguf file in \"" << dir.string()
                << "\", pass " << flag_name << " <path|name>, or configure "
                << dir_flag << " / " << env_var << ".";
        } else {
            oss << "multiple " << kind_label << " files found in \"" << dir.string()
                << "\"; select one explicitly with " << flag_name << " <name|path>:\n"
                << format_entries(entries);
        }
        throw std::invalid_argument(oss.str());
    }

    // (a) Exact file path (100% backward-compatible with explicit file paths).
    const std::filesystem::path exact = resolve_exact_path(arg);
    if (is_regular_file_noexcept(exact)) {
        return exact;
    }

    // (b) Direct lookup inside <dir>: <dir>/<arg> and <dir>/<arg>.gguf.
    // Only apply to bare names (no path separators) and reject hidden ".gguf" / "." / "..".
    // On case-insensitive filesystems (Windows), match through discovered GGUF entries first so
    // canonical on-disk casing is preserved and case-insensitive ambiguity checks still apply.
    const auto entries = discover_gguf_entries(dir);
    if (!dir.empty() && !has_path_separator(arg) &&
        arg != "." && arg != ".." && lower_arg != ".gguf") {
#ifndef _WIN32
        const std::filesystem::path direct = (dir / std::filesystem::path(arg)).lexically_normal();
        if (is_regular_file_noexcept(direct)) {
            return direct;
        }
        if (!ends_with_ci(arg, ".gguf")) {
            const std::filesystem::path with_ext =
                (dir / std::filesystem::path(std::string(arg) + ".gguf")).lexically_normal();
            if (is_regular_file_noexcept(with_ext)) {
                return with_ext;
            }
        }
#else
        for (const auto& entry : entries) {
            if (entry.name == arg || (!ends_with_ci(arg, ".gguf") && entry.stem == arg)) {
                return entry.path;
            }
        }
#endif
    }

    // (c) Case-insensitive basename / stem match in <dir>.
    const std::string query_stem =
        ends_with_ci(lower_arg, ".gguf") ? lower_arg.substr(0, lower_arg.size() - 5) : lower_arg;

    std::vector<ModelEntry> exact_ci_matches;
    for (const auto& entry : entries) {
        const std::string name_l = to_lower_ascii(entry.name);
        const std::string stem_l = to_lower_ascii(entry.stem);
        if (name_l == lower_arg || stem_l == lower_arg || stem_l == query_stem) {
            exact_ci_matches.push_back(entry);
        }
    }
    if (exact_ci_matches.size() == 1) {
        return exact_ci_matches[0].path;
    }
    if (exact_ci_matches.size() > 1) {
        std::ostringstream oss;
        oss << "ambiguous " << kind_label << " \"" << arg << "\" in \"" << dir.string()
            << "\"; matching candidates:\n"
            << format_entries(exact_ci_matches);
        throw std::invalid_argument(oss.str());
    }

    // Shorthand stem substring match (only for bare stems without path separators or explicit ".gguf").
    if (!has_path_separator(arg) && !ends_with_ci(arg, ".gguf") && !query_stem.empty()) {
        std::vector<ModelEntry> shorthand_matches;
        for (const auto& entry : entries) {
            const std::string stem_l = to_lower_ascii(entry.stem);
            if (stem_l.find(query_stem) != std::string::npos) {
                shorthand_matches.push_back(entry);
            }
        }
        if (shorthand_matches.size() == 1) {
            return shorthand_matches[0].path;
        }
        if (shorthand_matches.size() > 1) {
            std::ostringstream oss;
            oss << "ambiguous " << kind_label << " \"" << arg << "\" in \"" << dir.string()
                << "\"; matching candidates:\n"
                << format_entries(shorthand_matches);
            throw std::invalid_argument(oss.str());
        }
    }

    std::ostringstream oss;
    oss << kind_label << " \"" << arg << "\" not found (checked exact path and \""
        << dir.string() << "\"). Available " << kind_label << " files in \""
        << dir.string() << "\":\n"
        << format_entries(entries);
    throw std::invalid_argument(oss.str());
}

std::optional<std::filesystem::path> ModelRegistry::resolve_mmproj_impl(
    std::string_view arg,
    uint32_t target_hidden_dim,
    bool audio_mode) const {
    if (arg.empty()) {
        return std::nullopt;
    }

    // Preserve exact legacy behavior for vision --mmproj when target_hidden_dim == 0.
    if (!audio_mode && target_hidden_dim == 0u) {
        return resolve_required_in_dir(
            arg, mmproj_dir_, "mmproj", "--mmproj", "--mmproj-dir", "G4_MMPROJ_DIR",
            /*annotate_mmproj=*/true);
    }

    const std::string_view kind_label = audio_mode ? "audio mmproj" : "vision mmproj";
    const std::string_view flag_name = audio_mode ? "--audio-mmproj" : "--mmproj";
    const std::string_view dim_label = audio_mode ? "audio_projection_dim" : "vision_projection_dim";
    const std::string lower_arg = to_lower_ascii(arg);

    // "auto": inspect GGUF metadata in mmproj_dir_ and select the unique matching projector.
    if (lower_arg == "auto") {
        const auto entries = discover_gguf_entries(mmproj_dir_);
        const auto inspected = inspect_mmproj_entries(entries);
        std::vector<MmprojCandidate> matched;
        for (const auto& item : inspected) {
            if (matches_mmproj_capability(item.caps, target_hidden_dim, audio_mode)) {
                matched.push_back(item);
            }
        }
        if (matched.size() == 1) {
            return matched[0].entry.path;
        }
        std::ostringstream oss;
        if (matched.empty()) {
            if (entries.empty()) {
                oss << "no .gguf " << kind_label << " found in \"" << mmproj_dir_.string()
                    << "\". Place a .gguf file in \"" << mmproj_dir_.string()
                    << "\", pass " << flag_name << " <path|name>, or configure --mmproj-dir / G4_MMPROJ_DIR.";
            } else {
                oss << "no compatible " << kind_label;
                if (target_hidden_dim != 0u) {
                    oss << " (" << dim_label << "=" << target_hidden_dim << ")";
                }
                oss << " found in \"" << mmproj_dir_.string() << "\". Discovered mmproj files:\n"
                    << format_mmproj_candidate_list(inspected);
            }
        } else {
            oss << "multiple compatible " << kind_label << " files";
            if (target_hidden_dim != 0u) {
                oss << " (" << dim_label << "=" << target_hidden_dim << ")";
            }
            oss << " found in \"" << mmproj_dir_.string()
                << "\"; select one explicitly with " << flag_name << " <name|path>:\n"
                << format_mmproj_candidate_list(matched);
        }
        throw std::invalid_argument(oss.str());
    }

    // (a) Exact file path (returned as-is; caller validates projection_dim).
    const std::filesystem::path exact = resolve_exact_path(arg);
    if (is_regular_file_noexcept(exact)) {
        return exact;
    }

    // (b) Direct lookup inside mmproj_dir_: <mmproj-dir>/<arg> and <mmproj-dir>/<arg>.gguf.
    const auto entries = discover_gguf_entries(mmproj_dir_);
    if (!mmproj_dir_.empty() && !has_path_separator(arg) &&
        arg != "." && arg != ".." && lower_arg != ".gguf") {
#ifndef _WIN32
        const std::filesystem::path direct = (mmproj_dir_ / std::filesystem::path(arg)).lexically_normal();
        if (is_regular_file_noexcept(direct)) {
            return direct;
        }
        if (!ends_with_ci(arg, ".gguf")) {
            const std::filesystem::path with_ext =
                (mmproj_dir_ / std::filesystem::path(std::string(arg) + ".gguf")).lexically_normal();
            if (is_regular_file_noexcept(with_ext)) {
                return with_ext;
            }
        }
#else
        for (const auto& entry : entries) {
            if (entry.name == arg || (!ends_with_ci(arg, ".gguf") && entry.stem == arg)) {
                return entry.path;
            }
        }
#endif
    }

    // (c) Case-insensitive exact basename / stem match in mmproj_dir_.
    const std::string query_stem =
        ends_with_ci(lower_arg, ".gguf") ? lower_arg.substr(0, lower_arg.size() - 5) : lower_arg;

    std::vector<ModelEntry> exact_ci_matches;
    for (const auto& entry : entries) {
        const std::string name_l = to_lower_ascii(entry.name);
        const std::string stem_l = to_lower_ascii(entry.stem);
        if (name_l == lower_arg || stem_l == lower_arg || stem_l == query_stem) {
            exact_ci_matches.push_back(entry);
        }
    }
    if (exact_ci_matches.size() == 1) {
        return exact_ci_matches[0].path;
    }
    if (exact_ci_matches.size() > 1) {
        const auto inspected_ci = inspect_mmproj_entries(exact_ci_matches);
        std::vector<MmprojCandidate> filtered;
        for (const auto& item : inspected_ci) {
            if (matches_mmproj_capability(item.caps, target_hidden_dim, audio_mode)) {
                filtered.push_back(item);
            }
        }
        if (filtered.size() == 1) {
            return filtered[0].entry.path;
        }
        std::ostringstream oss;
        oss << "ambiguous " << kind_label << " \"" << arg << "\" in \"" << mmproj_dir_.string()
            << "\"; matching candidates:\n"
            << format_mmproj_candidate_list(filtered.size() > 1 ? filtered : inspected_ci);
        throw std::invalid_argument(oss.str());
    }

    // (d) Fuzzy case-insensitive stem substring match, filtered by GGUF mmproj capability metadata.
    if (!has_path_separator(arg) && !ends_with_ci(arg, ".gguf") && !query_stem.empty()) {
        std::vector<MmprojCandidate> stem_candidates;
        std::vector<MmprojCandidate> compat_matches;
        for (const auto& entry : entries) {
            const std::string stem_l = to_lower_ascii(entry.stem);
            if (stem_l.find(query_stem) != std::string::npos) {
                MmprojCandidate item{entry, peek_mmproj_capabilities(entry.path)};
                const bool ok = matches_mmproj_capability(item.caps, target_hidden_dim, audio_mode);
                stem_candidates.push_back(item);
                if (ok) {
                    compat_matches.push_back(std::move(item));
                }
            }
        }
        if (compat_matches.size() == 1) {
            return compat_matches[0].entry.path;
        }
        if (compat_matches.size() > 1) {
            std::ostringstream oss;
            oss << "ambiguous " << kind_label << " \"" << arg << "\" in \"" << mmproj_dir_.string()
                << "\"; matching candidates:\n"
                << format_mmproj_candidate_list(compat_matches);
            throw std::invalid_argument(oss.str());
        }
        if (!stem_candidates.empty()) {
            std::ostringstream oss;
            oss << "no compatible " << kind_label << " matching \"" << arg << "\"";
            if (target_hidden_dim != 0u) {
                oss << " for " << dim_label << "=" << target_hidden_dim;
            }
            oss << " in \"" << mmproj_dir_.string() << "\"; inspected candidates:\n"
                << format_mmproj_candidate_list(stem_candidates);
            throw std::invalid_argument(oss.str());
        }
    }

    std::ostringstream oss;
    oss << kind_label << " \"" << arg << "\" not found (checked exact path and \""
        << mmproj_dir_.string() << "\"). Available mmproj files in \""
        << mmproj_dir_.string() << "\":\n"
        << format_mmproj_candidate_list(entries);
    throw std::invalid_argument(oss.str());
}

std::filesystem::path ModelRegistry::resolve_model(std::string_view arg) const {
    return resolve_required_in_dir(
        arg, model_dir_, "model", "--model", "--model-dir", "G4_MODEL_DIR");
}

std::optional<std::filesystem::path> ModelRegistry::resolve_mmproj(
    std::string_view arg,
    uint32_t target_hidden_dim) const {
    return resolve_mmproj_impl(arg, target_hidden_dim, /*audio_mode=*/false);
}

std::optional<std::filesystem::path> ModelRegistry::resolve_audio_mmproj(
    std::string_view arg,
    uint32_t target_hidden_dim) const {
    return resolve_mmproj_impl(arg, target_hidden_dim, /*audio_mode=*/true);
}

std::optional<std::filesystem::path> ModelRegistry::resolve_mtp(
    std::string_view arg,
    uint32_t target_hidden_dim) const {
    if (arg.empty()) {
        return std::nullopt;
    }

    const std::string lower_arg = to_lower_ascii(arg);

    // "auto": inspect GGUF headers in model_dir_ and select the unique matching gemma4-assistant.
    if (lower_arg == "auto") {
        const auto entries = discover_gguf_entries(model_dir_);
        std::vector<std::pair<ModelEntry, GgufMtpHeaderInfo>> matched;
        std::vector<std::pair<ModelEntry, GgufMtpHeaderInfo>> all_mtp;
        for (const auto& entry : entries) {
            const GgufMtpHeaderInfo hdr = peek_gguf_mtp_header(entry.path);
            if (hdr.valid_gguf && hdr.is_mtp_assistant) {
                all_mtp.emplace_back(entry, hdr);
                if (matches_mtp_header(hdr, target_hidden_dim)) {
                    matched.emplace_back(entry, hdr);
                }
            }
        }
        if (matched.size() == 1) {
            return matched[0].first.path;
        }
        std::ostringstream oss;
        if (matched.empty()) {
            oss << "no compatible MTP assistant .gguf (general.architecture=\"gemma4-assistant\"";
            if (target_hidden_dim != 0u) {
                oss << ", embedding_length_out=" << target_hidden_dim;
            }
            oss << ") found in \"" << model_dir_.string() << "\".";
            if (!all_mtp.empty()) {
                oss << " Discovered MTP assistant files:\n" << format_mtp_candidate_list(all_mtp);
            } else {
                oss << " Available .gguf files in \"" << model_dir_.string() << "\":\n"
                    << format_candidate_list(entries);
            }
        } else {
            oss << "multiple compatible MTP assistant files found in \"" << model_dir_.string()
                << "\"; select one explicitly with --mtp-model <name|path>:\n"
                << format_mtp_candidate_list(matched);
        }
        throw std::invalid_argument(oss.str());
    }

    // (a) Exact file path (returned as-is; caller validates compatibility).
    const std::filesystem::path exact = resolve_exact_path(arg);
    if (is_regular_file_noexcept(exact)) {
        return exact;
    }

    // (b) Direct lookup inside model_dir_: <model-dir>/<arg> and <model-dir>/<arg>.gguf.
    const auto entries = discover_gguf_entries(model_dir_);
    if (!model_dir_.empty() && !has_path_separator(arg) &&
        arg != "." && arg != ".." && lower_arg != ".gguf") {
#ifndef _WIN32
        const std::filesystem::path direct = (model_dir_ / std::filesystem::path(arg)).lexically_normal();
        if (is_regular_file_noexcept(direct)) {
            return direct;
        }
        if (!ends_with_ci(arg, ".gguf")) {
            const std::filesystem::path with_ext =
                (model_dir_ / std::filesystem::path(std::string(arg) + ".gguf")).lexically_normal();
            if (is_regular_file_noexcept(with_ext)) {
                return with_ext;
            }
        }
#else
        for (const auto& entry : entries) {
            if (entry.name == arg || (!ends_with_ci(arg, ".gguf") && entry.stem == arg)) {
                return entry.path;
            }
        }
#endif
    }

    // (c) Case-insensitive basename / stem match & MTP-filtered shorthand match in model_dir_.
    const std::string query_stem =
        ends_with_ci(lower_arg, ".gguf") ? lower_arg.substr(0, lower_arg.size() - 5) : lower_arg;

    std::vector<ModelEntry> exact_ci_matches;
    for (const auto& entry : entries) {
        const std::string name_l = to_lower_ascii(entry.name);
        const std::string stem_l = to_lower_ascii(entry.stem);
        if (name_l == lower_arg || stem_l == lower_arg || stem_l == query_stem) {
            exact_ci_matches.push_back(entry);
        }
    }
    if (exact_ci_matches.size() == 1) {
        return exact_ci_matches[0].path;
    }
    if (exact_ci_matches.size() > 1) {
        std::vector<std::pair<ModelEntry, GgufMtpHeaderInfo>> filtered;
        for (const auto& entry : exact_ci_matches) {
            const GgufMtpHeaderInfo hdr = peek_gguf_mtp_header(entry.path);
            if (matches_mtp_header(hdr, target_hidden_dim)) {
                filtered.emplace_back(entry, hdr);
            }
        }
        if (filtered.size() == 1) {
            return filtered[0].first.path;
        }
        std::ostringstream oss;
        oss << "ambiguous MTP assistant \"" << arg << "\" in \"" << model_dir_.string()
            << "\"; matching candidates:\n"
            << (filtered.size() > 1 ? format_mtp_candidate_list(filtered)
                                    : format_candidate_list(exact_ci_matches));
        throw std::invalid_argument(oss.str());
    }

    // Shorthand stem substring match (bare stems without path separators or explicit ".gguf"),
    // filtered by lightweight GGUF header metadata (gemma4-assistant + target_hidden_dim).
    if (!has_path_separator(arg) && !ends_with_ci(arg, ".gguf") && !query_stem.empty()) {
        std::vector<std::pair<ModelEntry, GgufMtpHeaderInfo>> stem_candidates;
        std::vector<std::pair<ModelEntry, GgufMtpHeaderInfo>> compat_matches;
        for (const auto& entry : entries) {
            const std::string stem_l = to_lower_ascii(entry.stem);
            if (stem_l.find(query_stem) != std::string::npos) {
                const GgufMtpHeaderInfo hdr = peek_gguf_mtp_header(entry.path);
                stem_candidates.emplace_back(entry, hdr);
                if (matches_mtp_header(hdr, target_hidden_dim)) {
                    compat_matches.emplace_back(entry, hdr);
                }
            }
        }
        if (compat_matches.size() == 1) {
            return compat_matches[0].first.path;
        }
        if (compat_matches.size() > 1) {
            std::ostringstream oss;
            oss << "ambiguous MTP assistant \"" << arg << "\" in \"" << model_dir_.string()
                << "\"; matching candidates:\n"
                << format_mtp_candidate_list(compat_matches);
            throw std::invalid_argument(oss.str());
        }
        if (!stem_candidates.empty()) {
            std::ostringstream oss;
            oss << "no compatible MTP assistant matching \"" << arg << "\"";
            if (target_hidden_dim != 0u) {
                oss << " for embedding_length_out=" << target_hidden_dim;
            }
            oss << " in \"" << model_dir_.string() << "\"; inspected candidates:\n"
                << format_mtp_candidate_list(stem_candidates);
            throw std::invalid_argument(oss.str());
        }
    }

    std::vector<std::pair<ModelEntry, GgufMtpHeaderInfo>> all_mtp;
    for (const auto& entry : entries) {
        const GgufMtpHeaderInfo hdr = peek_gguf_mtp_header(entry.path);
        if (hdr.valid_gguf && hdr.is_mtp_assistant) {
            all_mtp.emplace_back(entry, hdr);
        }
    }
    std::ostringstream oss;
    oss << "MTP assistant \"" << arg << "\" not found (checked exact path and \""
        << model_dir_.string() << "\").";
    if (!all_mtp.empty()) {
        oss << " Discovered MTP assistant files:\n" << format_mtp_candidate_list(all_mtp);
    } else {
        oss << " Available .gguf files in \"" << model_dir_.string() << "\":\n"
            << format_candidate_list(entries);
    }
    throw std::invalid_argument(oss.str());
}

std::string format_discovered_inventory(const ModelRegistry& registry) {
    const auto models = registry.list_models();
    const auto mmprojs = registry.list_mmprojs();
    std::ostringstream oss;
    oss << "Models directory: " << registry.model_dir().string()
        << " (" << models.size() << (models.size() == 1 ? " file" : " files") << ")\n"
        << format_candidate_list(models) << "\n\n"
        << "MMProj directory: " << registry.mmproj_dir().string()
        << " (" << mmprojs.size() << (mmprojs.size() == 1 ? " file" : " files") << ")\n"
        << format_mmproj_candidate_list(mmprojs) << "\n";
    return oss.str();
}

void print_discovered_inventory(std::ostream& out, const ModelRegistry& registry) {
    out << format_discovered_inventory(registry);
}

} // namespace g4
