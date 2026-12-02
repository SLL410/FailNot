#include "g4/model_registry.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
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

std::vector<ModelEntry> discover_gguf_entries(const std::filesystem::path& dir) {
    std::vector<ModelEntry> entries;
    if (dir.empty() || !is_directory_noexcept(dir)) {
        return entries;
    }
    std::error_code ec;
    std::filesystem::directory_iterator it(dir, ec);
    if (ec) return entries;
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
        entries.push_back(std::move(entry));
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

} // namespace

std::filesystem::path detect_executable_dir(const char* argv0) {
#ifdef _WIN32
    std::string buf(MAX_PATH, '\0');
    while (true) {
        const DWORD len = GetModuleFileNameA(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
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
    std::string_view env_var) const {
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
                << format_candidate_list(entries);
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
    if (!dir.empty() && !has_path_separator(arg) &&
        arg != "." && arg != ".." && lower_arg != ".gguf") {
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
    }

    // (c) Case-insensitive basename / stem match in <dir>.
    const auto entries = discover_gguf_entries(dir);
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
            << format_candidate_list(exact_ci_matches);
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
                << format_candidate_list(shorthand_matches);
            throw std::invalid_argument(oss.str());
        }
    }

    std::ostringstream oss;
    oss << kind_label << " \"" << arg << "\" not found (checked exact path and \""
        << dir.string() << "\"). Available " << kind_label << " files in \""
        << dir.string() << "\":\n"
        << format_candidate_list(entries);
    throw std::invalid_argument(oss.str());
}

std::filesystem::path ModelRegistry::resolve_model(std::string_view arg) const {
    return resolve_required_in_dir(
        arg, model_dir_, "model", "--model", "--model-dir", "G4_MODEL_DIR");
}

std::optional<std::filesystem::path> ModelRegistry::resolve_mmproj(std::string_view arg) const {
    if (arg.empty()) {
        return std::nullopt;
    }
    return resolve_required_in_dir(
        arg, mmproj_dir_, "mmproj", "--mmproj", "--mmproj-dir", "G4_MMPROJ_DIR");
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
        << format_candidate_list(mmprojs) << "\n";
    return oss.str();
}

void print_discovered_inventory(std::ostream& out, const ModelRegistry& registry) {
    out << format_discovered_inventory(registry);
}

} // namespace g4
