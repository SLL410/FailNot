#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace g4 {

// Modality discriminant shared by ImageEmbeddingSpan/MediaEmbeddingSpan and CachedImageSpan/CachedMediaSpan.
enum class MediaKind : uint8_t {
    image = 0,
    audio = 1,
    video = 2,
};

// 128-bit cryptographic content digest (SHA-256 truncated to 128 bits) used to
// isolate identical-resolution images in the server prefix cache.
struct ImageHash {
    uint64_t hi = 0;
    uint64_t lo = 0;

    bool operator==(const ImageHash&) const noexcept = default;
    bool operator!=(const ImageHash&) const noexcept = default;
    bool is_zero() const noexcept { return hi == 0 && lo == 0; }
    std::string to_hex() const;
};

struct ImageLimits {
    uint32_t max_images_per_request = 16;                // Supports up to 16 images per request (covers 10+ image workflows)
    size_t max_encoded_bytes = 20ull * 1024ull * 1024ull; // 20 MiB per encoded image
    uint32_t max_dimension = 16384;                      // Max width or height in pixels
    uint64_t max_pixels = 64000000ull;                   // 64 MP cap checked before pixel decode
};

struct ImageInfo {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    ImageHash content_hash{};
};

struct ImageGeometry {
    uint32_t orig_width = 0;
    uint32_t orig_height = 0;
    uint32_t resized_width = 0;  // Divisible by patch_size * pooling_kernel (48)
    uint32_t resized_height = 0; // Divisible by patch_size * pooling_kernel (48)
    uint32_t grid_w = 0;         // resized_width / patch_size (divisible by pooling_kernel)
    uint32_t grid_h = 0;         // resized_height / patch_size (divisible by pooling_kernel)
    uint32_t patch_count = 0;    // grid_w * grid_h == soft_token_count * pooling_kernel^2
    uint32_t soft_token_count = 0; // (grid_w / pooling_kernel) * (grid_h / pooling_kernel)
};

struct ImagePreprocessOptions {
    uint32_t max_soft_tokens = 280; // Official Gemma 4 tiers: 70, 140, 280, 560, 1120
    uint32_t patch_size = 16;
    uint32_t pooling_kernel = 3;
    float rescale_factor = 1.0f / 255.0f;
    std::array<float, 3> mean = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> std_dev = {1.0f, 1.0f, 1.0f};
    bool bicubic = true; // Gemma 4 uses bicubic antialias-compatible resizing
    uint32_t max_threads = 0; // 0 = auto (capped at 8); 1 = single-threaded
};

// Patchified image ready for VisionEncoder::encode_image().
// Raw decoded uint8 pixel buffers are freed before this struct is returned.
struct PreprocessedImage {
    ImageGeometry geometry{};
    ImageHash content_hash{};
    uint32_t patch_size = 16;
    // Patch data laid out as [patch_count, 3, patch_size, patch_size] (CHW per patch:
    // R plane [0..255], G plane [256..511], B plane [512..767] for P=16), normalized to [-1, 1]
    // to match GGUF v.patch_embd.weight [16, 16, 3, 1152] directly as X_patch[S, 768] @ W_patch^T.
    std::vector<float> patches;
    // 2D integer patch coordinates (x in [0, grid_w), y in [0, grid_h)) for 2D axial RoPE & pos embed.
    std::vector<int32_t> pos_x;
    std::vector<int32_t> pos_y;
};

// Reusable host buffers for preprocess_gemma4_image() / preprocess_gemma4_rgb().
// Holding 1-2 instances on a scheduler worker thread reuses temporary resize and ~30 MiB
// patch buffer capacities across requests, eliminating glibc RSS fragmentation.
struct ImagePreprocessScratch {
    // Reusable intermediate resize buffers (horizontal pass temp + final resized RGB + filter taps).
    std::vector<uint8_t> resize_tmp;
    std::vector<uint8_t> resized_rgb;
    std::vector<int> tap_bounds;
    std::vector<int32_t> tap_weights;

    // Reusable patchified output buffers populated in-place; valid until the next preprocess call
    // on this scratch instance.
    ImageGeometry geometry{};
    ImageHash content_hash{};
    uint32_t patch_size = 16;
    std::vector<float> patches;
    std::vector<int32_t> pos_x;
    std::vector<int32_t> pos_y;

    void release() noexcept {
        std::vector<uint8_t>().swap(resize_tmp);
        std::vector<uint8_t>().swap(resized_rgb);
        std::vector<int>().swap(tap_bounds);
        std::vector<int32_t>().swap(tap_weights);
        std::vector<float>().swap(patches);
        std::vector<int32_t>().swap(pos_x);
        std::vector<int32_t>().swap(pos_y);
        geometry = {};
        content_hash = {};
        patch_size = 16;
    }
};

// Reusable packed multi-image patch staging buffer. All images in a batch are stored contiguously
// in `patches`, `pos_x`, `pos_y` so VisionEncoder::encode_images() can coalesce H2D into one async
// copy. Caller must keep this buffer alive until the consuming GPU stream finishes H2D / encode.
struct PackedImageBatch {
    std::vector<ImageGeometry> geometries;
    std::vector<ImageHash> hashes;
    std::vector<uint32_t> patch_offsets;
    std::vector<float> patches;
    std::vector<int32_t> pos_x;
    std::vector<int32_t> pos_y;
    uint32_t patch_size = 16;
    uint64_t peak_inflight_rgb_bytes = 0;

    void release() noexcept {
        std::vector<ImageGeometry>().swap(geometries);
        std::vector<ImageHash>().swap(hashes);
        std::vector<uint32_t>().swap(patch_offsets);
        std::vector<float>().swap(patches);
        std::vector<int32_t>().swap(pos_x);
        std::vector<int32_t>().swap(pos_y);
        patch_size = 16;
        peak_inflight_rgb_bytes = 0;
    }
};

// Returns true iff n is one of the supported Gemma 4 vision token budgets: 70, 140, 280, 560, 1120.
bool is_valid_vision_max_tokens(uint32_t n) noexcept;

// Returns true iff n is within the supported Qwen4 vision soft-token budget range [16, 4096].
inline constexpr bool is_valid_qwen4_vision_max_tokens(uint32_t n) noexcept {
    return n >= 16u && n <= 4096u;
}

// Returns default ImagePreprocessOptions configured for Qwen4-VL (smart_resize factor=32,
// mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5], bicubic, default max_soft_tokens=576 matching 768x768).
inline constexpr ImagePreprocessOptions make_qwen4_preprocess_options(
    uint32_t max_soft_tokens = 576,
    uint32_t patch_size = 16,
    uint32_t spatial_merge = 2) noexcept {
    ImagePreprocessOptions opts{};
    opts.max_soft_tokens = max_soft_tokens;
    opts.patch_size = patch_size;
    opts.pooling_kernel = spatial_merge;
    opts.rescale_factor = 1.0f / 255.0f;
    opts.mean = {0.5f, 0.5f, 0.5f};
    opts.std_dev = {0.5f, 0.5f, 0.5f};
    opts.bicubic = true;
    opts.max_threads = 0;
    return opts;
}

// Computes a deterministic 128-bit content hash (first 128 bits of SHA-256).
ImageHash compute_image_hash(std::span<const uint8_t> bytes) noexcept;

// Decodes a base64 data URL ("data:image/png;base64,...", jpeg, jpg, bmp) into raw encoded bytes.
// Rejects remote HTTP/HTTPS URLs, non-image MIME types, invalid base64, and oversized payloads.
std::vector<uint8_t> decode_data_url_image(std::string_view url, const ImageLimits& limits = {});

// Reads a local image file into raw encoded bytes with strict size cap (used by CLI --image).
std::vector<uint8_t> load_image_file_bytes(const std::string& path, const ImageLimits& limits = {});

// Probes PNG/JPEG/BMP header dimensions without decoding pixels, enforces caps, and computes hash.
ImageInfo probe_image_bytes(std::span<const uint8_t> encoded_bytes, const ImageLimits& limits = {});

// Computes Gemma 4 aspect-ratio-preserving resized dimensions divisible by (patch_size * pooling_kernel).
ImageGeometry compute_gemma4_image_geometry(uint32_t width, uint32_t height,
                                            uint32_t max_soft_tokens = 280,
                                            uint32_t patch_size = 16,
                                            uint32_t pooling_kernel = 3);

// Full preprocessing pipeline: header validation -> PNG/JPEG/BMP decode -> Gemma 4 resize ->
// immediate raw pixel buffer release -> normalization & patchify.
PreprocessedImage preprocess_gemma4_image(std::span<const uint8_t> encoded_bytes,
                                          const ImagePreprocessOptions& opts = {},
                                          const ImageLimits& limits = {});

// Reusable-buffer overload: performs the identical pipeline while reusing temporary resize
// and output patch capacities inside `scratch` (must be non-null).
void preprocess_gemma4_image(std::span<const uint8_t> encoded_bytes,
                             const ImagePreprocessOptions& opts,
                             const ImageLimits& limits,
                             ImagePreprocessScratch* scratch);

// Convenience helper for synthetic RGB uint8 buffers (e.g., unit tests without PNG/JPEG encoding).
PreprocessedImage preprocess_gemma4_rgb(std::span<const uint8_t> rgb_pixels,
                                        uint32_t width, uint32_t height,
                                        const ImagePreprocessOptions& opts = {},
                                        const ImageLimits& limits = {});

// Reusable-buffer overload for synthetic RGB uint8 buffers.
void preprocess_gemma4_rgb(std::span<const uint8_t> rgb_pixels,
                           uint32_t width, uint32_t height,
                           const ImagePreprocessOptions& opts,
                           const ImageLimits& limits,
                           ImagePreprocessScratch* scratch);

// Parallel batch preprocessing: decodes and resizes multiple images concurrently up to
// opts.max_threads while bounding in-flight decoded RGB memory to max_in_flight_decode_bytes
// (preventing multi-GB spikes on 64 MP images), writing packed contiguous patches into `out`.
void preprocess_gemma4_images_parallel(std::span<const std::span<const uint8_t>> encoded_images,
                                       const ImagePreprocessOptions& opts,
                                       const ImageLimits& limits,
                                       PackedImageBatch& out,
                                       size_t max_in_flight_decode_bytes = 256ull << 20);

// Computes Qwen4-VL smart_resize geometry divisible by (patch_size * spatial_merge = 32),
// enforcing extreme aspect-ratio rejection (> 200:1) and post-clamp soft-token cap (nx * ny <= max_soft_tokens).
ImageGeometry compute_qwen4_image_geometry(uint32_t width, uint32_t height,
                                           uint32_t max_soft_tokens = 576,
                                           uint32_t patch_size = 16,
                                           uint32_t spatial_merge = 2,
                                           uint32_t min_soft_tokens = 4);

// Full Qwen4 preprocessing pipeline: header validation -> PNG/JPEG/BMP decode -> smart_resize ->
// immediate raw pixel buffer release -> (px/255 - mean)/std normalization -> 2x2 spatial-merge
// block order (ty, tx, dy, dx) patchification.
PreprocessedImage preprocess_qwen4_image(std::span<const uint8_t> encoded_bytes,
                                         const ImagePreprocessOptions& opts = make_qwen4_preprocess_options(),
                                         const ImageLimits& limits = {});

// Reusable-buffer overload for Qwen4 image preprocessing.
void preprocess_qwen4_image(std::span<const uint8_t> encoded_bytes,
                            const ImagePreprocessOptions& opts,
                            const ImageLimits& limits,
                            ImagePreprocessScratch* scratch);

// Convenience helper for synthetic RGB uint8 buffers using Qwen4 smart_resize & 2x2 patch order.
PreprocessedImage preprocess_qwen4_rgb(std::span<const uint8_t> rgb_pixels,
                                       uint32_t width, uint32_t height,
                                       const ImagePreprocessOptions& opts = make_qwen4_preprocess_options(),
                                       const ImageLimits& limits = {});

// Reusable-buffer overload for synthetic RGB uint8 buffers (Qwen4).
void preprocess_qwen4_rgb(std::span<const uint8_t> rgb_pixels,
                          uint32_t width, uint32_t height,
                          const ImagePreprocessOptions& opts,
                          const ImageLimits& limits,
                          ImagePreprocessScratch* scratch);

// Parallel batch Qwen4 preprocessing with bounded in-flight RGB memory (256 MiB default).
void preprocess_qwen4_images_parallel(std::span<const std::span<const uint8_t>> encoded_images,
                                      const ImagePreprocessOptions& opts,
                                      const ImageLimits& limits,
                                      PackedImageBatch& out,
                                      size_t max_in_flight_decode_bytes = 256ull << 20);

} // namespace g4
