#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace g4 {

struct ModelEntry {
    std::string name;             // Filename including extension (e.g., "gemma-4-26b-q4_0.gguf").
    std::string stem;             // Filename without trailing ".gguf".
    std::filesystem::path path;   // Resolved filesystem path.
    uint64_t size_bytes = 0;      // Regular file byte size.
};

struct ModelRegistryConfig {
    std::filesystem::path model_dir;   // Explicit --model-dir override (empty = unset).
    std::filesystem::path mmproj_dir;  // Explicit --mmproj-dir override (empty = unset).
    std::filesystem::path cwd;         // Optional working directory override (empty = current_path()).
    std::filesystem::path exe_dir;     // Optional executable directory (empty = auto-detected).
    bool allow_env = true;             // Consult G4_MODEL_DIR / G4_MMPROJ_DIR when overrides are empty.
};

struct MmprojCapabilities {
    bool is_clip_mmproj = false;          // general.architecture == "clip" (or general.type == "mmproj")
    bool has_vision = false;              // clip.has_vision_encoder == true
    bool has_audio = false;               // clip.has_audio_encoder == true
    uint32_t vision_projection_dim = 0;   // clip.vision.projection_dim
    uint32_t audio_projection_dim = 0;    // clip.audio.projection_dim
    uint32_t image_size = 0;              // clip.vision.image_size
    std::string projector_type;           // clip.projector_type (or clip.vision.projector_type fallback)
    std::string audio_projector_type;     // clip.audio.projector_type (if present)
    std::string model_name;               // general.name
};

// Lightweight header-only GGUF metadata peek for multimodal projectors (no mmap, no tensor payload reads).
// Returns std::nullopt gracefully on unreadable, non-GGUF, or truncated/corrupt files without throwing.
std::optional<MmprojCapabilities> peek_mmproj_capabilities(const std::filesystem::path& path);

// Detects the directory containing the running executable (best effort).
std::filesystem::path detect_executable_dir(const char* argv0 = nullptr);

// Formats a byte count using human-readable binary units (B, KiB, MiB, GiB, TiB).
std::string format_byte_size(uint64_t bytes);

class ModelRegistry {
public:
    explicit ModelRegistry(const ModelRegistryConfig& config = {});

    const std::filesystem::path& model_dir() const noexcept { return model_dir_; }
    const std::filesystem::path& mmproj_dir() const noexcept { return mmproj_dir_; }

    // Lists regular .gguf files (including symlinks to regular files) sorted by name.
    std::vector<ModelEntry> list_models() const;
    std::vector<ModelEntry> list_mmprojs() const;

    // Resolves --model <arg>.
    //   - Empty or "auto": auto-selects when model_dir() contains a unique .gguf file.
    //   - Otherwise: (a) exact file path, (b) <model-dir>/<arg> or <model-dir>/<arg>.gguf,
    //     (c) unique case-insensitive basename/stem match in <model-dir>.
    // Throws std::invalid_argument with discovered candidates when missing or ambiguous.
    std::filesystem::path resolve_model(std::string_view arg) const;

    // Resolves --mmproj <arg> (vision multimodal projector).
    //   - Empty: returns std::nullopt (keeps execution strictly text-only, +0 B VRAM).
    //   - Exact file path or direct <mmproj-dir>/<arg>[.gguf]: returns as-is (caller validates projection_dim).
    //   - "auto" or fuzzy case-insensitive stem match:
    //     * When target_hidden_dim != 0: filters discovered .gguf files via header-only GGUF peek on
    //       cap.is_clip_mmproj && cap.has_vision && cap.vision_projection_dim == target_hidden_dim.
    //     * When target_hidden_dim == 0: preserves exact legacy behavior (unique .gguf / name match).
    // Throws std::invalid_argument with discovered candidates and capability tags when missing or ambiguous.
    std::optional<std::filesystem::path> resolve_mmproj(
        std::string_view arg,
        uint32_t target_hidden_dim = 0) const;

    // Resolves an audio multimodal projector (future audio adapter support).
    //   - Empty: returns std::nullopt (keeps audio detached, +0 B VRAM).
    //   - Exact file path or direct <mmproj-dir>/<arg>[.gguf]: returns as-is (caller validates projection_dim).
    //   - "auto" or fuzzy case-insensitive stem match: filters discovered .gguf files via header-only
    //     GGUF peek on cap.is_clip_mmproj && cap.has_audio &&
    //     (target_hidden_dim == 0 || cap.audio_projection_dim == target_hidden_dim).
    // Throws std::invalid_argument with discovered candidates and capability tags when missing or ambiguous.
    std::optional<std::filesystem::path> resolve_audio_mmproj(
        std::string_view arg,
        uint32_t target_hidden_dim = 0) const;

    // Resolves --mtp-model <arg> (model-aware speculative assistant checkpoint).
    //   - Empty: returns std::nullopt (keeps MTP detached, +0 B VRAM).
    //   - Exact file path: returns as-is (caller validates architecture/hidden dim).
    //   - Direct lookup inside model_dir_: <model-dir>/<arg> or <model-dir>/<arg>.gguf.
    //   - "auto" or case-insensitive basename/stem/shorthand match inside model_dir_:
    //     filters discovered .gguf files via a lightweight header-only GGUF metadata peek
    //     checking general.architecture == "gemma4-assistant" and (when target_hidden_dim != 0)
    //     gemma4-assistant.embedding_length_out == target_hidden_dim.
    // Throws std::invalid_argument with discovered candidates when missing or ambiguous.
    std::optional<std::filesystem::path> resolve_mtp(
        std::string_view arg,
        uint32_t target_hidden_dim = 0) const;

private:
    std::filesystem::path cwd_;
    bool custom_cwd_ = false;
    std::filesystem::path model_dir_;
    std::filesystem::path mmproj_dir_;

    std::filesystem::path resolve_exact_path(std::string_view arg) const;
    std::filesystem::path resolve_required_in_dir(
        std::string_view arg,
        const std::filesystem::path& dir,
        std::string_view kind_label,
        std::string_view flag_name,
        std::string_view dir_flag,
        std::string_view env_var,
        bool annotate_mmproj = false) const;

    std::optional<std::filesystem::path> resolve_mmproj_impl(
        std::string_view arg,
        uint32_t target_hidden_dim,
        bool audio_mode) const;
};

// Formats discovered model/ and mmproj/ inventories with human-readable sizes and mmproj capability tags.
std::string format_discovered_inventory(const ModelRegistry& registry);
void print_discovered_inventory(std::ostream& out, const ModelRegistry& registry);

} // namespace g4
