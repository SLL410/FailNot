#pragma once

#include "g4/gguf.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <hip/hip_runtime.h>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace g4 {

// Returns true iff max_soft_tokens is one of the official Gemma 4 vision token budgets:
// 70, 140, 280, 560, or 1120.
inline constexpr bool is_valid_vision_tier(uint32_t max_soft_tokens) noexcept {
    return max_soft_tokens == 70 || max_soft_tokens == 140 || max_soft_tokens == 280 ||
           max_soft_tokens == 560 || max_soft_tokens == 1120;
}

// Returns true iff max_soft_tokens is within the supported Qwen4 vision token budget [16, 4096].
inline constexpr bool is_valid_qwen4_vision_tier(uint32_t max_soft_tokens) noexcept {
    return max_soft_tokens >= 16u && max_soft_tokens <= 4096u;
}

enum class VisionArch : uint8_t {
    gemma4v = 0,
    qwen3vl_merger = 1,
};

enum class VisionMode : uint8_t {
    resident = 0, // Keep weight + scratch arenas permanently allocated on GPU (default).
    dynamic = 1,  // Keep weights in pinned host RAM (0 B persistent GPU arena); mount on demand per request.
};

// Maximum MoE expert cache VRAM borrowed on demand for --vision dynamic (~1.55 GiB, 2 MiB aligned).
inline constexpr uint64_t kMaxDynamicVisionBorrowBytes = 1588ull << 20;

struct VisionOptions {
    uint32_t max_soft_tokens = 280; // Supported per-image tiers: 70, 140, 280, 560, 1120.
    // Batch GPU scratch arena capacity in soft tokens (0 = match max_soft_tokens;
    // when > max_soft_tokens, decouples multi-image packing capacity from per-image resize tier).
    uint32_t max_batch_soft_tokens = 0;
    // Internal test hook: allows non-standard max_soft_tokens when testing small synthetic models.
    bool allow_custom_tier = false;
    // Memory residency policy (default: resident).
    VisionMode mode = VisionMode::resident;
};

struct VisionConfig {
    uint32_t hidden_size = 1152;
    uint32_t intermediate_size = 4304;
    uint32_t num_layers = 27;
    uint32_t num_heads = 16;
    uint32_t head_dim = 72;
    uint32_t patch_size = 16;
    uint32_t pooling_kernel_size = 3;
    uint32_t projection_dim = 2816;
    uint32_t position_embedding_size = 10240;
    float norm_eps = 1e-6f;
    float rope_theta = 100.0f;
    std::array<float, 3> image_mean = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> image_std = {1.0f, 1.0f, 1.0f};
    bool has_std_bias_scale = false;
    VisionArch arch = VisionArch::gemma4v;
};

struct VisionInspection {
    uint64_t weight_bytes = 0;  // Single static GPU weight arena (all mmproj tensors).
    uint64_t scratch_bytes = 0; // Single static GPU scratch arena sized for max_batch_soft_tokens.
    uint64_t total_bytes() const noexcept { return weight_bytes + scratch_bytes; }
    uint64_t dynamic_arena_bytes() const noexcept {
        const uint64_t w = (weight_bytes + 255ull) & ~255ull;
        const uint64_t s = (scratch_bytes + 255ull) & ~255ull;
        return w + s;
    }
    uint32_t max_soft_tokens = 0;
    uint32_t max_batch_soft_tokens = 0;
    uint32_t max_patches = 0;
    uint32_t projection_dim = 0;
    VisionConfig config{};
};

// Patchified image input for VisionEncoder::encode_image().
// Host pointers must remain valid until encode_image() returns (or stream synchronizes
// when out_is_device == true).
struct PatchInput {
    // Host FP32 [patch_count, 3 * patch_size * patch_size] in CHW-per-patch order
    // (R plane 0..255, G plane 256..511, B plane 512..767 for patch_size=16),
    // normalized to [-1, 1] matching GGUF v.patch_embd.weight [16, 16, 3, 1152].
    const float* patches = nullptr;
    // Optional integer 2D coordinates [patch_count] in [0, position_embedding_size).
    // If null, computed as row-major pos_x[i] = i % grid_w, pos_y[i] = i / grid_w.
    const int32_t* pos_x = nullptr;
    const int32_t* pos_y = nullptr;
    uint32_t grid_w = 0;      // Patch columns (must be positive and divisible by pooling_kernel_size).
    uint32_t grid_h = 0;      // Patch rows (must be positive and divisible by pooling_kernel_size).
    uint32_t patch_count = 0; // Must equal grid_w * grid_h and <= max_patches.
};

// Inspects a Gemma 4 mmproj GGUF without allocating any GPU memory.
VisionInspection inspect_vision(const GgufReader& gguf, const VisionOptions& options = {});
VisionInspection inspect_vision(const std::filesystem::path& mmproj_path,
                                const VisionOptions& options = {});

// Native HIP Gemma 4 vision encoder (27-layer ViT + 3x3 spatial pooling + projector).
// Allocates all weights and a single static scratch arena at construction; ZERO hipMalloc/hipFree
// occur during encode_image(). Construction uploads all required tensors to GPU and retains
// zero pointers into GgufReader (the path constructor opens GgufReader locally and immediately
// unmaps it before returning).
// Callers must serialize encode_image() calls on a shared VisionEncoder instance.
class VisionEncoder {
public:
    explicit VisionEncoder(const GgufReader& gguf, VisionOptions options = {});
    explicit VisionEncoder(const std::filesystem::path& mmproj_path, VisionOptions options = {});
    ~VisionEncoder();
    VisionEncoder(VisionEncoder&&) noexcept;
    VisionEncoder& operator=(VisionEncoder&&) noexcept;
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    const VisionInspection& inspection() const noexcept;
    const VisionConfig& config() const noexcept;

    // Encodes one patchified image into [N_soft, projection_dim] FP32 embeddings, where
    // N_soft = (grid_w / pooling_kernel_size) * (grid_h / pooling_kernel_size).
    // If out_is_device == false, writes to host buffer out_embeddings and synchronizes stream.
    // If out_is_device == true, writes asynchronously to device buffer out_embeddings on stream.
    // Returns N_soft.
    uint32_t encode_image(const PatchInput& input,
                          hipStream_t stream,
                          float* out_embeddings,
                          bool out_is_device = false);

    // Convenience overload returning host FP32 embeddings [N_soft * projection_dim].
    std::vector<float> encode_image_host(const PatchInput& input, hipStream_t stream = nullptr);

    // Zero-copy device output helper: encodes one patchified image asynchronously into the
    // encoder's pre-allocated static scratch buffer (proj_out_fp32_off, +0 B extra VRAM) with
    // ZERO D2H copy and ZERO host synchronization. Sets out_soft_tokens = N_soft and returns a
    // device pointer to [N_soft, projection_dim] FP32 embeddings valid on stream until the next
    // encode_image*() call or VisionEncoder destruction.
    const float* encode_image_device(const PatchInput& input,
                                     hipStream_t stream,
                                     uint32_t& out_soft_tokens);

    // Varlen packed multi-image batch encoding: encodes B patchified images in one packed
    // forward pass where sum(patch_count) <= max_patches and sum(soft_tokens) <= max_batch_soft_tokens.
    // All linear phases (patch embed, QKV, O, MLP, projector) run on the packed sequence;
    // Phase 1b self-attention and Phase 3 3x3 spatial pooling run isolated per image (cu_seqlens).
    // Returns total soft tokens across the batch and populates per-image offsets/counts if non-null.
    uint32_t encode_images(std::span<const PatchInput> inputs,
                           hipStream_t stream,
                           float* out_embeddings,
                           bool out_is_device = false,
                           std::vector<uint32_t>* out_soft_offsets = nullptr,
                           std::vector<uint32_t>* out_soft_counts = nullptr);

    // Host convenience overload for packed multi-image batch encoding (synchronizes stream).
    std::vector<float> encode_images_host(std::span<const PatchInput> inputs,
                                          hipStream_t stream = nullptr,
                                          std::vector<uint32_t>* out_soft_offsets = nullptr,
                                          std::vector<uint32_t>* out_soft_counts = nullptr);

    // Zero-copy device output helper for packed multi-image batches: writes [sum(N_soft), projection_dim]
    // FP32 embeddings asynchronously into static proj_out_fp32_off (+0 B extra VRAM, 0 D2H, 0 host sync).
    // Returned pointer and per-image offsets remain valid on stream until the next encode_image*() call
    // or VisionEncoder destruction. Caller must keep all input patch buffers alive until stream completes.
    const float* encode_images_device(std::span<const PatchInput> inputs,
                                      hipStream_t stream,
                                      std::vector<uint32_t>& out_soft_offsets,
                                      std::vector<uint32_t>& out_soft_counts);

    // Diagnostic counter of device allocations performed inside encode_image() (always 0).
    uint64_t encode_alloc_count() const noexcept;

    // Dynamic residency (--vision dynamic): weights live in pinned host RAM (0 B persistent GPU
    // weight/scratch arenas) and are streamed into a temporary/borrowed contiguous device arena
    // only while encoding an image request.
    struct DynamicStats {
        bool dynamic = false;
        bool host_pinned = false;
        bool gpu_mounted = false;
        uint64_t host_weight_bytes = 0;
        uint64_t arena_bytes = 0;
        uint64_t mounts = 0;
        double last_upload_ms = 0.0;
        double total_upload_ms = 0.0;
    };

    VisionMode mode() const noexcept;
    bool is_dynamic() const noexcept { return mode() == VisionMode::dynamic; }
    bool is_gpu_mounted() const noexcept;
    size_t dynamic_arena_bytes() const noexcept;
    DynamicStats dynamic_stats() const noexcept;

    // Mounts a dynamic VisionEncoder onto GPU memory and streams pinned host weights on `stream`.
    // All encode calls during the mount must use the same stream.
    // When `external_arena != nullptr`, binds that 256B-aligned contiguous device buffer without
    // calling hipMalloc (caller retains ownership until after unmount_gpu()).
    // When `external_arena == nullptr`, temporarily hipMallocs dynamic_arena_bytes().
    // No-op when mode() == VisionMode::resident.
    void mount_gpu(void* external_arena = nullptr, size_t external_bytes = 0, hipStream_t stream = nullptr);

    // Drains the mount stream and `stream` before releasing the temporary GPU arena.
    // A null `stream` synchronizes the device.
    // No-op when mode() == VisionMode::resident or already unmounted.
    void unmount_gpu(hipStream_t stream = nullptr) noexcept;

private:
    friend class ScopedVisionMount;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// Move-only RAII guard mounting a dynamic VisionEncoder for one request and unconditionally
// unmounting (with stream sync) before the borrowed GPU arena is released/restored.
class ScopedVisionMount {
public:
    ScopedVisionMount() noexcept = default;
    ScopedVisionMount(VisionEncoder& enc,
                      void* external_arena = nullptr,
                      size_t external_bytes = 0,
                      hipStream_t stream = nullptr);
    ~ScopedVisionMount() noexcept { reset(); }
    ScopedVisionMount(ScopedVisionMount&& o) noexcept
        : impl_(std::move(o.impl_)), stream_(std::exchange(o.stream_, nullptr)) {}
    ScopedVisionMount& operator=(ScopedVisionMount&& o) noexcept {
        if (this != &o) {
            reset();
            impl_ = std::move(o.impl_);
            stream_ = std::exchange(o.stream_, nullptr);
        }
        return *this;
    }
    ScopedVisionMount(const ScopedVisionMount&) = delete;
    ScopedVisionMount& operator=(const ScopedVisionMount&) = delete;

    void reset() noexcept;

private:
    std::shared_ptr<VisionEncoder::Impl> impl_;
    hipStream_t stream_ = nullptr;
};

// Low-level native HIP vision kernels (gfx1100 wave32, zero dynamic allocation).
// Exposed for VisionEncoder orchestration and direct CPU-vs-GPU numerical parity testing.
namespace vision_gpu {

void add_pos_embed_2d(float* x,
                      const float* tbl_x,
                      const float* tbl_y,
                      const int32_t* pos_x,
                      const int32_t* pos_y,
                      uint32_t num_patches,
                      uint32_t hidden_size,
                      uint32_t pos_size,
                      hipStream_t stream);

void add_bias_rows(float* x,
                   const float* bias,
                   uint32_t rows,
                   uint32_t cols,
                   hipStream_t stream);

// Direct-weight RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (weight ? weight : 1).
void rms_norm_fp32(const float* x,
                   const float* weight,
                   float* out,
                   uint32_t rows,
                   uint32_t cols,
                   float eps,
                   hipStream_t stream);

void rms_norm_fp32_to_bf16(const float* x,
                           const float* weight,
                           uint16_t* out,
                           uint32_t rows,
                           uint32_t cols,
                           float eps,
                           hipStream_t stream);

// Fused per-head Q/K RMSNorm (direct weight) + 2D Axial NeoX RoPE -> RNE BF16.
// First half [0, D/2) rotates with pos_x on pairs (j, j + D/4);
// Second half [D/2, D) rotates with pos_y on pairs (D/2 + j, D/2 + j + D/4).
void qk_norm_rope2d_to_bf16(const float* src,
                            const float* norm_w,
                            const int32_t* pos_x,
                            const int32_t* pos_y,
                            uint16_t* dst,
                            uint32_t num_patches,
                            uint32_t num_heads,
                            uint32_t head_dim,
                            float eps,
                            float rope_theta,
                            hipStream_t stream);

// Fused interleaved QKV per-head Q/K RMSNorm + 2D Axial NeoX RoPE + V scale-free RMSNorm -> RNE BF16.
// Reads contiguous row-major qkv [num_patches, 3 * num_heads * head_dim] and writes disjoint dst_q/k/v.
void qkv_norm_rope2d_to_bf16(const float* qkv,
                             const float* q_norm_w,
                             const float* k_norm_w,
                             const int32_t* pos_x,
                             const int32_t* pos_y,
                             uint16_t* dst_q,
                             uint16_t* dst_k,
                             uint16_t* dst_v,
                             uint32_t num_patches,
                             uint32_t num_heads,
                             uint32_t head_dim,
                             float eps,
                             float rope_theta,
                             hipStream_t stream);
// Per-head scale-free RMSNorm (with_scale=False) for V -> RNE BF16.
void v_norm_noscale_to_bf16(const float* src,
                            uint16_t* dst,
                            uint32_t num_patches,
                            uint32_t num_heads,
                            uint32_t head_dim,
                            float eps,
                            hipStream_t stream);

// Tiled online bidirectional ViT self-attention (O(S) VRAM, zero [H, S, S] materialization).
// Reads BF16 Q/K/V [S, H, D], accumulates FP32 online softmax + V (using RDNA3 BF16 WMMA on
// gfx1100 for head_dim=72), writes out_bf16 and/or out_fp32.
void vit_tiled_attention_bf16(const uint16_t* q,
                              const uint16_t* k,
                              const uint16_t* v,
                              uint16_t* out_bf16,
                              float* out_fp32,
                              uint32_t num_patches,
                              uint32_t num_heads,
                              uint32_t head_dim,
                              float scale,
                              hipStream_t stream);

// Exact scalar FP32 reference oracle for tiled online bidirectional ViT self-attention.
void vit_tiled_attention_bf16_scalar(const uint16_t* q,
                                     const uint16_t* k,
                                     const uint16_t* v,
                                     uint16_t* out_bf16,
                                     float* out_fp32,
                                     uint32_t num_patches,
                                     uint32_t num_heads,
                                     uint32_t head_dim,
                                     float scale,
                                     hipStream_t stream);

// Test/validation hook: when true, vit_tiled_attention_bf16 dispatches the exact scalar FP32 path.
void set_force_scalar_attention(bool force) noexcept;
bool get_force_scalar_attention() noexcept;

// Diagnostic counter of vit_tiled_attention_bf16 launches that dispatched the RDNA3/RDNA4 WMMA kernel.
uint64_t get_wmma_attention_launch_count() noexcept;
void reset_wmma_attention_launch_count() noexcept;

enum class GeluMode : uint8_t {
    tanh_approx = 0, // 0.5 * v * (1 + tanh(sqrt(2/pi) * v * (1 + 0.044715 * v^2)))
    exact_erf = 1,   // 0.5 * v * (1 + erf(v / sqrt(2)))
};

// Adds optional patch_bias [hidden_size] and 2D bilinear-interpolated (align_corners=true)
// positional embedding from pos_tbl [tbl_side * tbl_side, hidden_size] into x [num_patches, hidden_size].
// Uses direct lookup when grid_w == tbl_side && grid_h == tbl_side.
void add_bias_and_bilinear_pos_embed_2d(float* x,
                                        const float* patch_bias,
                                        const float* pos_tbl,
                                        const int32_t* pos_x,
                                        const int32_t* pos_y,
                                        uint32_t num_patches,
                                        uint32_t grid_w,
                                        uint32_t grid_h,
                                        uint32_t hidden_size,
                                        uint32_t tbl_side,
                                        hipStream_t stream);

// Standard two-pass FP32 LayerNorm: y = (x - mean) * rsqrt(var + eps) * w + b.
void layer_norm_fp32(const float* x,
                     const float* weight,
                     const float* bias,
                     float* out,
                     uint32_t rows,
                     uint32_t cols,
                     float eps,
                     hipStream_t stream);

void layer_norm_fp32_to_bf16(const float* x,
                             const float* weight,
                             const float* bias,
                             uint16_t* out_bf16,
                             uint32_t rows,
                             uint32_t cols,
                             float eps,
                             hipStream_t stream);

// Fused QKV bias + Vision 2D RoPE (GGML_ROPE_TYPE_VISION: y first on [0, D/4), x second on [D/4, D/2),
// rotating half-split pairs (j, j + D/2)) -> disjoint RNE BF16 Q, K, V [S, H, D].
// V receives bias only (no norm, no RoPE).
void qkv_bias_rope_vision2d_to_bf16(const float* qkv,
                                    const float* qkv_bias,
                                    const int32_t* pos_x,
                                    const int32_t* pos_y,
                                    uint16_t* dst_q,
                                    uint16_t* dst_k,
                                    uint16_t* dst_v,
                                    uint32_t num_patches,
                                    uint32_t num_heads,
                                    uint32_t head_dim,
                                    float rope_theta,
                                    hipStream_t stream);

// Fused optional row bias + GELU (tanh_approx or exact_erf) -> FP32 or RNE BF16.
void bias_gelu_fp32(const float* x,
                    const float* bias,
                    float* out_fp32,
                    uint32_t rows,
                    uint32_t cols,
                    GeluMode mode,
                    hipStream_t stream);

void bias_gelu_fp32_to_bf16(const float* x,
                            const float* bias,
                            uint16_t* out_bf16,
                            uint32_t rows,
                            uint32_t cols,
                            GeluMode mode,
                            hipStream_t stream);

void bias_gelu_tanh_fp32_to_bf16(const float* x,
                                 const float* bias,
                                 uint16_t* out_bf16,
                                 uint32_t rows,
                                 uint32_t cols,
                                 hipStream_t stream);

void bias_gelu_erf_fp32_to_bf16(const float* x,
                                const float* bias,
                                uint16_t* out_bf16,
                                uint32_t rows,
                                uint32_t cols,
                                hipStream_t stream);

// Fused bias + residual addition in FP32: residual[r, c] += x[r, c] + (bias ? bias[c] : 0).
void bias_residual_add_fp32(const float* x,
                            const float* bias,
                            float* residual,
                            uint32_t rows,
                            uint32_t cols,
                            hipStream_t stream);

// Fused post-RMSNorm + FP32 residual addition: residual += rmsnorm(x_proj, norm_w, eps).
void post_rmsnorm_residual_add(const float* x_proj,
                               const float* norm_w,
                               float* residual,
                               uint32_t rows,
                               uint32_t cols,
                               float eps,
                               hipStream_t stream);

// In-place FP32 GeGLU: gate[i] = gelu_pytorch_tanh(gate[i]) * up[i].
void geglu_inplace_fp32(float* gate, const float* up, size_t n, hipStream_t stream);

// Fused FP32 GeGLU -> RNE BF16: out_bf16[i] = bf16(gelu_pytorch_tanh(gate[i]) * up[i]).
void geglu_fp32_to_bf16(const float* gate,
                        const float* up,
                        uint16_t* out_bf16,
                        size_t n,
                        hipStream_t stream);

// Fused interleaved Gate+Up FP32 GeGLU -> RNE BF16:
// Reads gate_up [rows, 2 * intermediate_size] (gate [0..I), up [I..2I)) and writes out_bf16 [rows, I].
void geglu_interleaved_fp32_to_bf16(const float* gate_up,
                                    uint16_t* out_bf16,
                                    uint32_t rows,
                                    uint32_t intermediate_size,
                                    hipStream_t stream);

// Non-overlapping k x k spatial average pooling + sqrt(hidden_size) scaling +
// optional (val - std_bias) * std_scale in FP32.
void spatial_pool_and_std(const float* x,
                          const float* std_bias,
                          const float* std_scale,
                          float* out_fp32,
                          uint32_t grid_h,
                          uint32_t grid_w,
                          uint32_t hidden_size,
                          uint32_t pool_k,
                          hipStream_t stream);

void dequant_q8_0_to_fp32(const void* src, float* dst, size_t num_elements, hipStream_t stream);
void cast_f16_to_fp32(const uint16_t* src, float* dst, size_t n, hipStream_t stream);
void cast_bf16_to_fp32(const uint16_t* src, float* dst, size_t n, hipStream_t stream);
void cast_fp32_to_bf16(const float* src, uint16_t* dst, size_t n, hipStream_t stream);

} // namespace vision_gpu
} // namespace g4
