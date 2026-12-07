#include "g4/vision.hpp"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <malloc.h>
#endif
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

// Native HIP Gemma 4 vision encoder & mmproj GGUF loader.
// Architecture & math verified against Gemma 4 26B-A4B mmproj specification (#186):
//   - Single static GPU weight arena + single static GPU scratch arena sized by max_soft_tokens
//   - ZERO hipMalloc/hipFree per image request (including pre-bound rocBLAS workspace)
//   - Supports F32 (0), F16 (1), Q8_0 (8), BF16 (30) mmproj linear weights
//   - Residual stream, RMSNorms, 2D RoPE, tiled online attention softmax/V, 3x3 pooling,
//     std_bias/std_scale, and output embeddings all keep full FP32 dynamic range
namespace g4 {
namespace {

constexpr uint32_t kGgmlF32 = 0;
constexpr uint32_t kGgmlF16 = 1;
constexpr uint32_t kGgmlQ8_0 = 8;
constexpr uint32_t kGgmlBF16 = 30;

constexpr size_t kAlign = 256;
constexpr size_t kRocblasWsBytes = 4ull << 20;      // 4 MiB fixed rocBLAS workspace inside arena
constexpr uint32_t kMaxQkvChunk = 2560;             // Larger QKV chunk reduces GEMM launches within L3
constexpr uint32_t kMaxMlpChunk = 1536;             // Keeps 2*I FP32 + I BF16 MLP chunk inside 96 MiB L3
constexpr uint32_t kQwen4MaxQkvChunk = 2048;        // Bounds [C_qkv, 3*H] FP32 scratch for Qwen4
constexpr uint32_t kQwen4MaxMlpChunk = 1024;        // Bounds [C_mlp, I] FP32+BF16 MLP scratch inside L3
constexpr uint32_t kQwen4MaxMergerChunk = 1024;     // Bounds [C_mm, 4*H] FP32+BF16 merger scratch
constexpr size_t kDequantFp32Elems = 2479104;       // ~9.46 MiB (allocated only if F16/Q8_0 weights exist)

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("Vision: " + msg);
}

void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        fail(std::string(what) + ": " + hipGetErrorString(err));
    }
}

void blas_check(rocblas_status st, const char* what) {
    if (st != rocblas_status_success) {
        fail(std::string(what) + ": rocBLAS status=" + std::to_string(static_cast<int>(st)));
    }
}

size_t align_up(size_t v, size_t a = kAlign) {
    if (v > std::numeric_limits<size_t>::max() - (a - 1)) fail("size alignment overflow");
    return (v + (a - 1)) & ~(a - 1);
}

size_t mul_checked(size_t a, size_t b) {
    if (a && b > std::numeric_limits<size_t>::max() / a) fail("size multiplication overflow");
    return a * b;
}

bool is_supported_linear_dtype(uint32_t dtype) noexcept {
    return dtype == kGgmlF32 || dtype == kGgmlF16 || dtype == kGgmlQ8_0 || dtype == kGgmlBF16;
}

bool is_supported_float_dtype(uint32_t dtype) noexcept {
    return dtype == kGgmlF32 || dtype == kGgmlF16 || dtype == kGgmlBF16;
}

float fp16_to_fp32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            // Subnormal FP16 -> normal FP32
            uint32_t f = frac;
            int32_t e = -14;
            while ((f & 0x0400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return std::bit_cast<float>(bits);
}

float bf16_to_fp32_host(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

std::optional<bool> get_bool_meta(const GgufReader& gguf, std::string_view key) {
    const auto& meta = gguf.metadata();
    auto it = meta.find(key);
    if (it == meta.end()) return std::nullopt;
    const auto* scalar = std::get_if<MetadataScalar>(&it->second.value);
    if (!scalar) fail("expected scalar boolean metadata for " + std::string(key));
    const auto* b = std::get_if<bool>(scalar);
    if (!b) fail("expected boolean metadata for " + std::string(key));
    return *b;
}

std::optional<std::array<float, 3>> get_float3_meta(const GgufReader& gguf, std::string_view key) {
    const auto& meta = gguf.metadata();
    auto it = meta.find(key);
    if (it == meta.end()) return std::nullopt;
    const auto* arr = std::get_if<MetadataArray>(&it->second.value);
    if (!arr || arr->values.size() != 3) {
        fail("expected length-3 float array metadata for " + std::string(key));
    }
    std::array<float, 3> out{};
    for (size_t i = 0; i < 3; ++i) {
        out[i] = std::visit([&](auto v) -> float {
            using T = decltype(v);
            if constexpr (std::is_floating_point_v<T>) return static_cast<float>(v);
            else fail("expected floating-point array element for " + std::string(key));
        }, arr->values[i]);
    }
    return out;
}

struct WeightSlot {
    size_t offset = 0;
    size_t bytes = 0;
    uint32_t dtype = kGgmlF32;
    uint32_t rows = 0; // M (GGUF dims[1] or product of outer dims)
    uint32_t cols = 0; // K (GGUF dims[0] or product of inner dims)
    bool present = false;
};

struct LayerPlan {
    WeightSlot ln1, ln1_b, attn_q_norm, attn_k_norm, attn_post_norm, ln2, ln2_b, ffn_post_norm;
    WeightSlot attn_q, attn_k, attn_v, attn_qkv, attn_out;
    WeightSlot ffn_gate, ffn_up, ffn_down;
    WeightSlot attn_q_b, attn_k_b, attn_v_b, attn_qkv_b, attn_out_b;
    WeightSlot ffn_gate_b, ffn_up_b, ffn_down_b;
    bool can_fuse_qkv = false;
    bool can_fuse_gate_up = false;
};

struct ScratchLayout {
    size_t total_bytes = 0;
    // Persistent across all 27 layers
    size_t x_fp32_off = 0;
    size_t pos_x_off = 0;
    size_t pos_y_off = 0;
    size_t rocblas_ws_off = 0;
    size_t dequant_fp32_off = 0;
    size_t dequant_fp32_elems = 0;

    // Shared scratch union base
    size_t union_base = 0;
    // Phase 0: Patch embedding input
    size_t patch_in_fp32_off = 0;
    // Phase 1: Tiled online ViT attention (zero [H, S, S] materialization)
    // Layout guarantees 100% disjointness across all 3 sub-phases (QKV, Attention, OutProj):
    //   [union_base .. qkv_base): holds (h_chunk, tmp_chunk) during QKV proj; holds attn_ctx_bf16 during Attn & OutProj.
    //   [qkv_base .. phase1_end): holds (Q, K, V) during QKV proj & Attn; holds (out_h_chunk, out_tmp_chunk) during OutProj.
    size_t attn_ctx_bf16_off = 0;
    size_t qkv_h_chunk_off = 0;
    size_t qkv_tmp_chunk_off = 0;
    size_t q_bf16_off = 0;
    size_t k_bf16_off = 0;
    size_t v_bf16_off = 0;
    size_t out_h_chunk_off = 0;
    size_t out_tmp_chunk_off = 0;
    // Phase 2: Chunked Gated MLP (C <= 1024)
    size_t mlp_norm_off = 0;
    size_t mlp_gate_fp32_off = 0;
    size_t mlp_up_fp32_off = 0;
    size_t mlp_mid_bf16_off = 0;
    // Phase 3: 3x3 pooling + standardization + projector (Gemma 4) OR 2x2 merger (Qwen4)
    size_t pooled_fp32_off = 0;
    size_t pooled_bf16_off = 0;
    size_t proj_out_fp32_off = 0;
    size_t merger_in_off = 0;
    size_t merger_mid_fp32_off = 0;
    size_t merger_mid_bf16_off = 0;

    uint32_t max_patches = 0;
    uint32_t qkv_chunk_size = 0;
    uint32_t mlp_chunk_size = 0;
    uint32_t merger_chunk_size = 0;
};

struct VisionPlan {
    VisionConfig cfg{};
    VisionInspection inspection{};
    WeightSlot patch_embd;
    WeightSlot patch_embd_bias;
    WeightSlot pos_embd;
    WeightSlot std_bias;
    WeightSlot std_scale;
    WeightSlot mm_proj;
    WeightSlot mm_proj_bias;
    // Qwen4 qwen3vl_merger global tensors
    WeightSlot post_ln;
    WeightSlot post_ln_b;
    WeightSlot mm_0;
    WeightSlot mm_0_b;
    WeightSlot mm_2;
    WeightSlot mm_2_b;
    bool has_patch_embd_1 = false;
    bool has_non_bf16_qkv = false;
    bool has_non_bf16_mm0 = false;
    std::vector<LayerPlan> layers;
    bool has_dequant_weights = false;
    ScratchLayout scratch{};
};

const TensorInfo& require_tensor(const GgufReader& gguf, std::string_view name) {
    const TensorInfo* t = gguf.find_tensor(name);
    if (!t) fail("missing required mmproj tensor: " + std::string(name));
    return *t;
}

ScratchLayout compute_scratch_layout(const VisionConfig& cfg,
                                     uint32_t max_soft_tokens,
                                     bool has_dequant_weights) {
    ScratchLayout s{};
    const size_t pool_area = mul_checked(cfg.pooling_kernel_size, cfg.pooling_kernel_size);
    const size_t max_patches_sz = mul_checked(max_soft_tokens, pool_area);
    if (max_patches_sz == 0 || max_patches_sz > std::numeric_limits<uint32_t>::max()) {
        fail("invalid max_patches");
    }
    const uint32_t S = static_cast<uint32_t>(max_patches_sz);
    const uint32_t C_qkv = std::min<uint32_t>(S, kMaxQkvChunk);
    const uint32_t C_mlp = std::min<uint32_t>(S, kMaxMlpChunk);
    const size_t H = cfg.hidden_size;
    const size_t I = cfg.intermediate_size;
    const size_t P = mul_checked(3, mul_checked(cfg.patch_size, cfg.patch_size));
    const size_t N = max_soft_tokens;
    const size_t D_proj = cfg.projection_dim;

    s.max_patches = S;
    s.qkv_chunk_size = C_qkv;
    s.mlp_chunk_size = C_mlp;

    size_t cursor = 0;
    s.x_fp32_off = cursor;
    cursor = align_up(cursor + mul_checked(mul_checked(S, H), sizeof(float)));

    s.pos_x_off = cursor;
    cursor = align_up(cursor + mul_checked(S, sizeof(int32_t)));

    s.pos_y_off = cursor;
    cursor = align_up(cursor + mul_checked(S, sizeof(int32_t)));

    s.rocblas_ws_off = cursor;
    cursor = align_up(cursor + kRocblasWsBytes);

    if (has_dequant_weights) {
        s.dequant_fp32_off = cursor;
        s.dequant_fp32_elems = kDequantFp32Elems;
        cursor = align_up(cursor + mul_checked(kDequantFp32Elems, sizeof(float)));
    }

    s.union_base = cursor;

    // Phase 0: patch_in_fp32 [S, P]
    s.patch_in_fp32_off = s.union_base;
    const size_t phase0_bytes = align_up(mul_checked(mul_checked(S, P), sizeof(float)));

    // Phase 1: Tiled online attention
    const size_t sh_bf16_bytes = align_up(mul_checked(mul_checked(S, H), sizeof(uint16_t)));
    const size_t qkv_ch_fp32_bytes = align_up(mul_checked(mul_checked(C_qkv, H), sizeof(float)));
    const size_t qkv_ch_bf16_bytes = align_up(mul_checked(mul_checked(C_qkv, H), sizeof(uint16_t)));
    // Front buffer holds:
    //   - Fused BF16 QKV: qkv_h_chunk [C_qkv, H] BF16 + qkv_tmp_chunk [C_qkv, 3*H] FP32 (placed after qkv_ch_fp32_bytes?
    //     No: place qkv_tmp_chunk at +qkv_ch_bf16_bytes for fused BF16, or +qkv_ch_fp32_bytes for unfused!
    //     Unfused uses [C_qkv, H] FP32 + [C_qkv, H] FP32 = 2 * qkv_ch_fp32_bytes <= qkv_ch_bf16_bytes + 3 * qkv_ch_fp32_bytes).
    //   - Attention & OutProj: attn_ctx_bf16 [S, H] BF16.
    // To keep a single qkv_tmp_chunk_off safe for both fused BF16 (h=BF16, tmp=3*H FP32) and
    // unfused F32/F16/Q8_0 (h=FP32, tmp=H FP32), place tmp at qkv_ch_fp32_bytes for unfused or
    // compute exact requirement: max(sh_bf16, qkv_ch_bf16 + 3*qkv_ch_fp32, 2*qkv_ch_fp32).
    const size_t qkv_front_need = std::max(
        qkv_ch_bf16_bytes + mul_checked(3, qkv_ch_fp32_bytes),
        mul_checked(2, qkv_ch_fp32_bytes));
    const size_t front_bytes = std::max(sh_bf16_bytes, qkv_front_need);

    s.attn_ctx_bf16_off = s.union_base;
    s.qkv_h_chunk_off = s.union_base;
    // Note: fused BF16 uses qkv_h_chunk as BF16 (qkv_ch_bf16_bytes) and writes 3*H FP32 starting at
    // qkv_tmp_chunk_off = union_base + qkv_ch_bf16_bytes. Unfused uses qkv_h_chunk as FP32 and writes
    // 1*H FP32 at union_base + qkv_ch_fp32_bytes (handled via helper offset below).
    s.qkv_tmp_chunk_off = s.union_base + qkv_ch_bf16_bytes;

    const size_t qkv_base = s.union_base + front_bytes;
    s.q_bf16_off = qkv_base;
    s.k_bf16_off = qkv_base + sh_bf16_bytes;
    s.v_bf16_off = qkv_base + mul_checked(2, sh_bf16_bytes);
    const size_t mlp_ch_fp32_bytes = align_up(mul_checked(mul_checked(C_mlp, H), sizeof(float)));
    s.out_h_chunk_off = qkv_base;
    s.out_tmp_chunk_off = qkv_base + mlp_ch_fp32_bytes;

    const size_t back_bytes = std::max(mul_checked(3, sh_bf16_bytes), mul_checked(2, mlp_ch_fp32_bytes));
    const size_t phase1_bytes = front_bytes + back_bytes;

    // Phase 2: Chunked Gated MLP (C_mlp <= 1024 to stay inside 96 MiB L3)
    const size_t ci_fp32_bytes = align_up(mul_checked(mul_checked(C_mlp, I), sizeof(float)));
    const size_t ci_bf16_bytes = align_up(mul_checked(mul_checked(C_mlp, I), sizeof(uint16_t)));
    s.mlp_norm_off = s.union_base;
    s.mlp_gate_fp32_off = s.union_base + mlp_ch_fp32_bytes;
    s.mlp_up_fp32_off = s.mlp_gate_fp32_off + ci_fp32_bytes;
    s.mlp_mid_bf16_off = s.mlp_up_fp32_off + ci_fp32_bytes;
    const size_t phase2_bytes = mlp_ch_fp32_bytes + mul_checked(2, ci_fp32_bytes) + ci_bf16_bytes;

    // Phase 3: 3x3 pooling + standardization + projector
    const size_t nh_fp32_bytes = align_up(mul_checked(mul_checked(N, H), sizeof(float)));
    const size_t nh_bf16_bytes = align_up(mul_checked(mul_checked(N, H), sizeof(uint16_t)));
    const size_t nd_fp32_bytes = align_up(mul_checked(mul_checked(N, D_proj), sizeof(float)));
    s.pooled_fp32_off = s.union_base;
    s.pooled_bf16_off = s.pooled_fp32_off + nh_fp32_bytes;
    s.proj_out_fp32_off = s.pooled_bf16_off + nh_bf16_bytes;
    const size_t phase3_bytes = nh_fp32_bytes + nh_bf16_bytes + nd_fp32_bytes;

    const size_t max_phase = std::max({phase0_bytes, phase1_bytes, phase2_bytes, phase3_bytes});
    s.total_bytes = align_up(s.union_base + max_phase);
    return s;
}

ScratchLayout compute_qwen4_scratch_layout(const VisionConfig& cfg,
                                           uint32_t max_soft_tokens,
                                           bool has_dequant_weights,
                                           bool has_non_bf16_qkv,
                                           bool has_non_bf16_mm0) {
    ScratchLayout s{};
    const size_t pool_area = mul_checked(cfg.pooling_kernel_size, cfg.pooling_kernel_size);
    const size_t max_patches_sz = mul_checked(max_soft_tokens, pool_area);
    if (max_patches_sz == 0 || max_patches_sz > std::numeric_limits<uint32_t>::max()) {
        fail("invalid Qwen4 max_patches");
    }
    const uint32_t S = static_cast<uint32_t>(max_patches_sz);
    const uint32_t N = max_soft_tokens;
    const uint32_t C_qkv = std::min<uint32_t>(S, kQwen4MaxQkvChunk);
    const uint32_t C_mlp = std::min<uint32_t>(S, kQwen4MaxMlpChunk);
    const uint32_t C_mm = std::min<uint32_t>(N, kQwen4MaxMergerChunk);
    const size_t H = cfg.hidden_size;
    const size_t H4 = mul_checked(4, H);
    const size_t I = cfg.intermediate_size;
    const size_t P = mul_checked(3, mul_checked(cfg.patch_size, cfg.patch_size));
    const size_t D_proj = cfg.projection_dim;

    s.max_patches = S;
    s.qkv_chunk_size = C_qkv;
    s.mlp_chunk_size = C_mlp;
    s.merger_chunk_size = C_mm;

    size_t cursor = 0;
    s.x_fp32_off = cursor;
    cursor = align_up(cursor + mul_checked(mul_checked(S, H), sizeof(float)));

    s.pos_x_off = cursor;
    cursor = align_up(cursor + mul_checked(S, sizeof(int32_t)));

    s.pos_y_off = cursor;
    cursor = align_up(cursor + mul_checked(S, sizeof(int32_t)));

    s.rocblas_ws_off = cursor;
    cursor = align_up(cursor + kRocblasWsBytes);

    if (has_dequant_weights) {
        s.dequant_fp32_off = cursor;
        s.dequant_fp32_elems = kDequantFp32Elems;
        cursor = align_up(cursor + mul_checked(kDequantFp32Elems, sizeof(float)));
    }

    s.union_base = cursor;

    // Phase 0: patch_in_fp32 [S, P]
    s.patch_in_fp32_off = s.union_base;
    const size_t phase0_bytes = align_up(mul_checked(mul_checked(S, P), sizeof(float)));

    // Phase 1: Tiled online attention + chunked QKV
    const size_t sh_bf16_bytes = align_up(mul_checked(mul_checked(S, H), sizeof(uint16_t)));
    const size_t qkv_h_bytes = has_non_bf16_qkv
        ? align_up(mul_checked(mul_checked(C_qkv, H), sizeof(float)))
        : align_up(mul_checked(mul_checked(C_qkv, H), sizeof(uint16_t)));
    const size_t qkv_tmp_bytes = align_up(mul_checked(mul_checked(C_qkv, mul_checked(3, H)), sizeof(float)));
    const size_t front_bytes = std::max(sh_bf16_bytes, qkv_h_bytes + qkv_tmp_bytes);

    s.attn_ctx_bf16_off = s.union_base;
    s.qkv_h_chunk_off = s.union_base;
    s.qkv_tmp_chunk_off = s.union_base + qkv_h_bytes;

    const size_t qkv_base = s.union_base + front_bytes;
    s.q_bf16_off = qkv_base;
    s.k_bf16_off = qkv_base + sh_bf16_bytes;
    s.v_bf16_off = qkv_base + mul_checked(2, sh_bf16_bytes);
    const size_t mlp_ch_fp32_bytes = align_up(mul_checked(mul_checked(C_mlp, H), sizeof(float)));
    s.out_h_chunk_off = qkv_base;
    s.out_tmp_chunk_off = qkv_base + mlp_ch_fp32_bytes;

    const size_t back_bytes = std::max(mul_checked(3, sh_bf16_bytes), mul_checked(2, mlp_ch_fp32_bytes));
    const size_t phase1_bytes = front_bytes + back_bytes;

    // Phase 2: Chunked plain GELU MLP (C_mlp <= 1024)
    const size_t ci_fp32_bytes = align_up(mul_checked(mul_checked(C_mlp, I), sizeof(float)));
    const size_t ci_bf16_bytes = align_up(mul_checked(mul_checked(C_mlp, I), sizeof(uint16_t)));
    s.mlp_norm_off = s.union_base;
    s.mlp_up_fp32_off = s.mlp_norm_off + mlp_ch_fp32_bytes;
    s.mlp_mid_bf16_off = s.mlp_up_fp32_off + ci_fp32_bytes;
    const size_t phase2_bytes = mlp_ch_fp32_bytes + ci_fp32_bytes + ci_bf16_bytes;

    // Phase 3: Chunked qwen3vl_merger (post_ln -> mm.0 -> gelu_erf -> mm.2 + bias)
    // proj_out_fp32_off sits at union_base (strictly disjoint from chunked merger scratch & x_fp32).
    const size_t nd_fp32_bytes = align_up(mul_checked(mul_checked(N, D_proj), sizeof(float)));
    const size_t cmm_4h_in_bytes = has_non_bf16_mm0
        ? align_up(mul_checked(mul_checked(C_mm, H4), sizeof(float)))
        : align_up(mul_checked(mul_checked(C_mm, H4), sizeof(uint16_t)));
    const size_t cmm_4h_fp32_bytes = align_up(mul_checked(mul_checked(C_mm, H4), sizeof(float)));
    const size_t cmm_4h_bf16_bytes = align_up(mul_checked(mul_checked(C_mm, H4), sizeof(uint16_t)));
    s.proj_out_fp32_off = s.union_base;
    s.merger_in_off = s.proj_out_fp32_off + nd_fp32_bytes;
    s.merger_mid_fp32_off = s.merger_in_off + cmm_4h_in_bytes;
    s.merger_mid_bf16_off = s.merger_mid_fp32_off + cmm_4h_fp32_bytes;
    const size_t phase3_bytes = nd_fp32_bytes + cmm_4h_in_bytes + cmm_4h_fp32_bytes + cmm_4h_bf16_bytes;

    const size_t max_phase = std::max({phase0_bytes, phase1_bytes, phase2_bytes, phase3_bytes});
    s.total_bytes = align_up(s.union_base + max_phase);
    return s;
}

void assert_no_deepstack(const GgufReader& gguf) {
    const auto& meta = gguf.metadata();
    if (auto it = meta.find("clip.vision.is_deepstack_layers"); it != meta.end()) {
        const auto* arr = std::get_if<MetadataArray>(&it->second.value);
        if (!arr) {
            fail("expected array metadata for clip.vision.is_deepstack_layers");
        }
        for (size_t i = 0; i < arr->values.size(); ++i) {
            const bool is_ds = std::visit([&](auto v) -> bool {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, bool>) return v;
                else if constexpr (std::is_integral_v<T>) return v != 0;
                else fail("invalid element type in clip.vision.is_deepstack_layers");
            }, arr->values[i]);
            if (is_ds) {
                fail("DeepStack layers are not supported (clip.vision.is_deepstack_layers[" +
                     std::to_string(i) + "]=true)");
            }
        }
    }
    for (const auto& t : gguf.tensors()) {
        if (t.name.find("deepstack") != std::string_view::npos) {
            fail("DeepStack tensors are not supported: " + std::string(t.name));
        }
    }
}

VisionPlan build_plan_qwen4(const GgufReader& gguf, const VisionOptions& options) {
    if (!options.allow_custom_tier && !is_valid_qwen4_vision_tier(options.max_soft_tokens)) {
        fail("unsupported Qwen4 max_soft_tokens " + std::to_string(options.max_soft_tokens) +
             " (expected range [16, 4096])");
    }
    auto has_v = get_bool_meta(gguf, "clip.has_vision_encoder");
    if (!has_v || !*has_v) {
        fail("qwen3vl_merger GGUF requires clip.has_vision_encoder=true");
    }
    assert_no_deepstack(gguf);

    VisionPlan plan{};
    VisionConfig& cfg = plan.cfg;
    cfg.arch = VisionArch::qwen3vl_merger;
    cfg.hidden_size = static_cast<uint32_t>(gguf.get_uint("clip.vision.embedding_length").value_or(1152));
    cfg.intermediate_size = static_cast<uint32_t>(gguf.get_uint("clip.vision.feed_forward_length").value_or(4304));
    cfg.num_layers = static_cast<uint32_t>(gguf.get_uint("clip.vision.block_count").value_or(27));
    cfg.num_heads = static_cast<uint32_t>(gguf.get_uint("clip.vision.attention.head_count").value_or(16));
    if (cfg.hidden_size == 0 || cfg.intermediate_size == 0 || cfg.num_layers == 0 || cfg.num_heads == 0) {
        fail("invalid zero dimension in qwen3vl_merger metadata");
    }
    if ((cfg.hidden_size % cfg.num_heads) != 0) {
        fail("hidden_size must be divisible by num_heads");
    }
    cfg.head_dim = static_cast<uint32_t>(
        gguf.get_uint("clip.vision.attention.head_dim").value_or(cfg.hidden_size / cfg.num_heads));
    if (cfg.head_dim != 72u || cfg.head_dim * cfg.num_heads != cfg.hidden_size) {
        fail("qwen3vl_merger requires head_dim=72 and head_dim * num_heads == hidden_size");
    }
    cfg.patch_size = static_cast<uint32_t>(gguf.get_uint("clip.vision.patch_size").value_or(16));
    if (cfg.patch_size != 16u) {
        fail("qwen3vl_merger requires patch_size=16");
    }
    cfg.pooling_kernel_size = static_cast<uint32_t>(
        gguf.get_uint("clip.vision.spatial_merge_size").value_or(2));
    if (cfg.pooling_kernel_size != 2u) {
        fail("qwen3vl_merger requires spatial_merge_size=2");
    }
    cfg.projection_dim = static_cast<uint32_t>(gguf.get_uint("clip.vision.projection_dim").value_or(2048));
    if (cfg.projection_dim == 0) {
        fail("invalid zero projection_dim in qwen3vl_merger metadata");
    }
    cfg.norm_eps = static_cast<float>(
        gguf.get_float("clip.vision.attention.layer_norm_epsilon").value_or(1e-6));
    cfg.rope_theta = static_cast<float>(
        gguf.get_float("clip.vision.rope.freq_base").value_or(10000.0));
    if (!(cfg.norm_eps > 0.0f) || !(cfg.rope_theta > 0.0f)) {
        fail("invalid norm_eps or rope_theta in qwen3vl_merger metadata");
    }
    cfg.image_mean = {0.5f, 0.5f, 0.5f};
    cfg.image_std = {0.5f, 0.5f, 0.5f};
    if (auto mean = get_float3_meta(gguf, "clip.vision.image_mean")) cfg.image_mean = *mean;
    if (auto stdd = get_float3_meta(gguf, "clip.vision.image_std")) cfg.image_std = *stdd;

    size_t weight_cursor = 0;

    auto plan_linear = [&](const TensorInfo& t, uint32_t expected_rows, uint32_t expected_cols) -> WeightSlot {
        if (!is_supported_linear_dtype(t.dtype)) {
            fail("unsupported linear tensor dtype " + std::to_string(t.dtype) + " for " + std::string(t.name));
        }
        if (t.dtype == kGgmlQ8_0 && (expected_cols % 32u) != 0u) {
            fail("Q8_0 linear tensor requires cols divisible by 32 for " + std::string(t.name));
        }
        if (t.element_count != uint64_t(expected_rows) * expected_cols) {
            fail("unexpected element count for " + std::string(t.name));
        }
        if (t.dtype == kGgmlF16 || t.dtype == kGgmlQ8_0) {
            plan.has_dequant_weights = true;
        }
        WeightSlot slot{};
        slot.offset = weight_cursor;
        slot.bytes = static_cast<size_t>(t.byte_size);
        slot.dtype = t.dtype;
        slot.rows = expected_rows;
        slot.cols = expected_cols;
        slot.present = true;
        weight_cursor = align_up(weight_cursor + slot.bytes);
        return slot;
    };

    auto plan_fp32_vec = [&](const TensorInfo& t, uint64_t expected_elems) -> WeightSlot {
        if (!is_supported_float_dtype(t.dtype)) {
            fail("unsupported float tensor dtype " + std::to_string(t.dtype) + " for " + std::string(t.name));
        }
        if (t.element_count != expected_elems) {
            fail("unexpected element count for " + std::string(t.name));
        }
        WeightSlot slot{};
        slot.offset = weight_cursor;
        slot.bytes = mul_checked(static_cast<size_t>(expected_elems), sizeof(float));
        slot.dtype = kGgmlF32;
        slot.rows = 1;
        slot.cols = static_cast<uint32_t>(std::min<uint64_t>(expected_elems, UINT32_MAX));
        slot.present = true;
        weight_cursor = align_up(weight_cursor + slot.bytes);
        return slot;
    };

    auto plan_opt_bias = [&](const std::string& name, uint32_t expected_len) -> WeightSlot {
        const TensorInfo* t = gguf.find_tensor(name);
        if (!t) return WeightSlot{};
        return plan_fp32_vec(*t, expected_len);
    };

    // Global patch embedding: pre-sum W_still = W0 + W1 into a single FP32 [C, 768] weight slot.
    const uint32_t patch_dim = 3u * cfg.patch_size * cfg.patch_size;
    auto check_patch_tensor = [&](const TensorInfo& t) {
        if (!is_supported_linear_dtype(t.dtype)) {
            fail("unsupported dtype for " + std::string(t.name));
        }
        if (t.dimensions.size() == 4) {
            if (t.dimensions[0] != cfg.patch_size || t.dimensions[1] != cfg.patch_size ||
                t.dimensions[2] != 3 || t.dimensions[3] != cfg.hidden_size) {
                fail(std::string(t.name) + " 4D shape mismatch");
            }
        } else if (t.dimensions.size() == 2) {
            if (t.dimensions[0] != patch_dim || t.dimensions[1] != cfg.hidden_size) {
                fail(std::string(t.name) + " 2D shape mismatch");
            }
        } else {
            fail(std::string(t.name) + " must be 2D or 4D");
        }
        if (t.element_count != uint64_t(cfg.hidden_size) * patch_dim) {
            fail(std::string(t.name) + " element count mismatch");
        }
    };
    {
        const auto& t0 = require_tensor(gguf, "v.patch_embd.weight");
        check_patch_tensor(t0);
        if (const TensorInfo* t1 = gguf.find_tensor("v.patch_embd.weight.1")) {
            check_patch_tensor(*t1);
            plan.has_patch_embd_1 = true;
        }
        WeightSlot slot{};
        slot.offset = weight_cursor;
        slot.bytes = mul_checked(mul_checked(cfg.hidden_size, patch_dim), sizeof(float));
        slot.dtype = kGgmlF32;
        slot.rows = cfg.hidden_size;
        slot.cols = patch_dim;
        slot.present = true;
        weight_cursor = align_up(weight_cursor + slot.bytes);
        plan.patch_embd = slot;
    }
    plan.patch_embd_bias = plan_opt_bias("v.patch_embd.bias", cfg.hidden_size);

    // 2D learned positional embedding table: [hidden_size, side * side]
    {
        const auto& t = require_tensor(gguf, "v.position_embd.weight");
        if (t.dimensions.size() != 2 || t.dimensions[0] != cfg.hidden_size || t.dimensions[1] == 0) {
            fail("qwen3vl_merger v.position_embd.weight must have GGUF shape [hidden_size, side*side]");
        }
        const uint64_t num_pos = t.dimensions[1];
        const uint32_t side = static_cast<uint32_t>(std::llround(std::sqrt(static_cast<double>(num_pos))));
        if (side == 0 || uint64_t(side) * uint64_t(side) != num_pos) {
            fail("qwen3vl_merger v.position_embd.weight second dimension must be a perfect square");
        }
        cfg.position_embedding_size = side;
        plan.pos_embd = plan_fp32_vec(t, num_pos * cfg.hidden_size);
    }

    // Post-LayerNorm + 2-layer Patch Merger (mm.0 -> gelu_erf -> mm.2)
    {
        const auto& t = require_tensor(gguf, "v.post_ln.weight");
        if (t.dimensions.size() != 1 || t.dimensions[0] != cfg.hidden_size) {
            fail("v.post_ln.weight shape mismatch");
        }
        plan.post_ln = plan_fp32_vec(t, cfg.hidden_size);
        plan.post_ln_b = plan_opt_bias("v.post_ln.bias", cfg.hidden_size);
    }
    const uint32_t merged_dim = 4u * cfg.hidden_size;
    {
        const auto& t0 = require_tensor(gguf, "mm.0.weight");
        if (t0.dimensions.size() != 2 || t0.dimensions[0] != merged_dim || t0.dimensions[1] != merged_dim) {
            fail("mm.0.weight shape mismatch");
        }
        plan.mm_0 = plan_linear(t0, merged_dim, merged_dim);
        plan.mm_0_b = plan_opt_bias("mm.0.bias", merged_dim);
        plan.has_non_bf16_mm0 = (plan.mm_0.dtype != kGgmlBF16);

        const auto& t2 = require_tensor(gguf, "mm.2.weight");
        if (t2.dimensions.size() != 2 || t2.dimensions[0] != merged_dim || t2.dimensions[1] != cfg.projection_dim) {
            fail("mm.2.weight shape mismatch");
        }
        plan.mm_2 = plan_linear(t2, cfg.projection_dim, merged_dim);
        plan.mm_2_b = plan_opt_bias("mm.2.bias", cfg.projection_dim);
    }

    // Per-layer tensors
    plan.layers.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string pfx = "v.blk." + std::to_string(l) + ".";
        auto& lp = plan.layers[l];

        auto req_2d = [&](const char* suffix, uint32_t M, uint32_t K) -> WeightSlot {
            const auto& t = require_tensor(gguf, pfx + suffix);
            if (t.dimensions.size() != 2 || t.dimensions[0] != K || t.dimensions[1] != M) {
                fail("tensor shape mismatch: " + pfx + suffix);
            }
            return plan_linear(t, M, K);
        };
        auto req_1d = [&](const char* suffix, uint32_t len) -> WeightSlot {
            const auto& t = require_tensor(gguf, pfx + suffix);
            if (t.dimensions.size() != 1 || t.dimensions[0] != len) {
                fail("norm shape mismatch: " + pfx + suffix);
            }
            return plan_fp32_vec(t, len);
        };

        lp.ln1 = req_1d("ln1.weight", cfg.hidden_size);
        lp.ln1_b = plan_opt_bias(pfx + "ln1.bias", cfg.hidden_size);
        lp.attn_qkv = req_2d("attn_qkv.weight", 3u * cfg.hidden_size, cfg.hidden_size);
        lp.attn_qkv_b = plan_opt_bias(pfx + "attn_qkv.bias", 3u * cfg.hidden_size);
        lp.attn_out = req_2d("attn_out.weight", cfg.hidden_size, cfg.hidden_size);
        lp.attn_out_b = plan_opt_bias(pfx + "attn_out.bias", cfg.hidden_size);
        lp.ln2 = req_1d("ln2.weight", cfg.hidden_size);
        lp.ln2_b = plan_opt_bias(pfx + "ln2.bias", cfg.hidden_size);
        lp.ffn_up = req_2d("ffn_up.weight", cfg.intermediate_size, cfg.hidden_size);
        lp.ffn_up_b = plan_opt_bias(pfx + "ffn_up.bias", cfg.intermediate_size);
        lp.ffn_down = req_2d("ffn_down.weight", cfg.hidden_size, cfg.intermediate_size);
        lp.ffn_down_b = plan_opt_bias(pfx + "ffn_down.bias", cfg.hidden_size);

        if (lp.attn_qkv.dtype != kGgmlBF16) {
            plan.has_non_bf16_qkv = true;
        }
    }

    const uint32_t batch_soft = (options.max_batch_soft_tokens > 0)
        ? options.max_batch_soft_tokens
        : options.max_soft_tokens;
    if (batch_soft < options.max_soft_tokens || batch_soft > 4096u) {
        fail("max_batch_soft_tokens must be in [max_soft_tokens, 4096]");
    }
    plan.scratch = compute_qwen4_scratch_layout(
        cfg, batch_soft, plan.has_dequant_weights, plan.has_non_bf16_qkv, plan.has_non_bf16_mm0);
    plan.inspection.weight_bytes = weight_cursor;
    plan.inspection.scratch_bytes = plan.scratch.total_bytes;
    plan.inspection.max_soft_tokens = options.max_soft_tokens;
    plan.inspection.max_batch_soft_tokens = batch_soft;
    plan.inspection.max_patches = plan.scratch.max_patches;
    plan.inspection.projection_dim = cfg.projection_dim;
    plan.inspection.config = cfg;
    return plan;
}

VisionPlan build_plan(const GgufReader& gguf, const VisionOptions& options) {
    if (options.max_soft_tokens == 0) {
        fail("max_soft_tokens must be positive");
    }

    if (auto arch = gguf.get_string("general.architecture"); arch && *arch != "clip") {
        fail("expected general.architecture=\"clip\", got \"" + std::string(*arch) + "\"");
    }
    if (auto has_v = get_bool_meta(gguf, "clip.has_vision_encoder"); has_v && !*has_v) {
        fail("mmproj GGUF reports clip.has_vision_encoder=false");
    }
    auto proj_type = gguf.get_string("clip.vision.projector_type");
    if (!proj_type) proj_type = gguf.get_string("clip.projector_type");
    if (proj_type && *proj_type == "qwen3vl_merger") {
        return build_plan_qwen4(gguf, options);
    }
    if (!proj_type || *proj_type != "gemma4v") {
        fail("expected vision projector_type \"gemma4v\" or \"qwen3vl_merger\", got \"" +
             (proj_type ? std::string(*proj_type) : std::string("<missing>")) + "\"");
    }
    if (!options.allow_custom_tier && !is_valid_vision_tier(options.max_soft_tokens)) {
        fail("unsupported max_soft_tokens tier " + std::to_string(options.max_soft_tokens) +
             " (expected one of 70, 140, 280, 560, 1120)");
    }

    VisionPlan plan{};
    VisionConfig& cfg = plan.cfg;
    cfg.hidden_size = static_cast<uint32_t>(gguf.get_uint("clip.vision.embedding_length").value_or(1152));
    cfg.intermediate_size = static_cast<uint32_t>(gguf.get_uint("clip.vision.feed_forward_length").value_or(4304));
    cfg.num_layers = static_cast<uint32_t>(gguf.get_uint("clip.vision.block_count").value_or(27));
    cfg.num_heads = static_cast<uint32_t>(gguf.get_uint("clip.vision.attention.head_count").value_or(16));
    if (cfg.hidden_size == 0 || cfg.intermediate_size == 0 || cfg.num_layers == 0 || cfg.num_heads == 0) {
        fail("invalid zero dimension in mmproj metadata");
    }
    if ((cfg.hidden_size % cfg.num_heads) != 0) {
        fail("hidden_size must be divisible by num_heads");
    }
    cfg.head_dim = static_cast<uint32_t>(
        gguf.get_uint("clip.vision.attention.head_dim").value_or(cfg.hidden_size / cfg.num_heads));
    if (cfg.head_dim * cfg.num_heads != cfg.hidden_size || (cfg.head_dim % 4) != 0 || cfg.head_dim > 256) {
        fail("invalid head_dim in mmproj metadata");
    }
    cfg.patch_size = static_cast<uint32_t>(gguf.get_uint("clip.vision.patch_size").value_or(16));
    cfg.pooling_kernel_size = static_cast<uint32_t>(
        gguf.get_uint("clip.vision.projector.scale_factor").value_or(3));
    cfg.projection_dim = static_cast<uint32_t>(gguf.get_uint("clip.vision.projection_dim").value_or(2816));
    if (cfg.patch_size == 0 || cfg.pooling_kernel_size == 0 || cfg.projection_dim == 0) {
        fail("invalid patch_size / pooling_kernel_size / projection_dim");
    }
    cfg.norm_eps = static_cast<float>(
        gguf.get_float("clip.vision.attention.layer_norm_epsilon").value_or(1e-6));
    cfg.rope_theta = static_cast<float>(
        gguf.get_float("clip.vision.rope.freq_base").value_or(100.0));
    if (!(cfg.norm_eps > 0.0f) || !(cfg.rope_theta > 0.0f)) {
        fail("invalid norm_eps or rope_theta");
    }
    if (auto mean = get_float3_meta(gguf, "clip.vision.image_mean")) cfg.image_mean = *mean;
    if (auto stdd = get_float3_meta(gguf, "clip.vision.image_std")) cfg.image_std = *stdd;

    size_t weight_cursor = 0;

    auto plan_linear = [&](const TensorInfo& t, uint32_t expected_rows, uint32_t expected_cols) -> WeightSlot {
        if (!is_supported_linear_dtype(t.dtype)) {
            fail("unsupported linear tensor dtype " + std::to_string(t.dtype) + " for " + std::string(t.name));
        }
        if (t.element_count != uint64_t(expected_rows) * expected_cols) {
            fail("unexpected element count for " + std::string(t.name));
        }
        if (t.dtype == kGgmlF16 || t.dtype == kGgmlQ8_0) {
            plan.has_dequant_weights = true;
        }
        WeightSlot slot{};
        slot.offset = weight_cursor;
        slot.bytes = static_cast<size_t>(t.byte_size);
        slot.dtype = t.dtype;
        slot.rows = expected_rows;
        slot.cols = expected_cols;
        slot.present = true;
        weight_cursor = align_up(weight_cursor + slot.bytes);
        return slot;
    };

    auto plan_fp32_vec = [&](const TensorInfo& t, uint64_t expected_elems) -> WeightSlot {
        if (!is_supported_float_dtype(t.dtype)) {
            fail("unsupported float tensor dtype " + std::to_string(t.dtype) + " for " + std::string(t.name));
        }
        if (t.element_count != expected_elems) {
            fail("unexpected element count for " + std::string(t.name));
        }
        WeightSlot slot{};
        slot.offset = weight_cursor;
        slot.bytes = mul_checked(static_cast<size_t>(expected_elems), sizeof(float));
        slot.dtype = kGgmlF32; // Uploaded as FP32 for full precision in norms/pos/std
        slot.rows = 1;
        slot.cols = static_cast<uint32_t>(std::min<uint64_t>(expected_elems, UINT32_MAX));
        slot.present = true;
        weight_cursor = align_up(weight_cursor + slot.bytes);
        return slot;
    };

    auto plan_opt_bias = [&](const std::string& name, uint32_t expected_len) -> WeightSlot {
        const TensorInfo* t = gguf.find_tensor(name);
        if (!t) return WeightSlot{};
        return plan_fp32_vec(*t, expected_len);
    };

    // Global tensors
    const uint32_t patch_dim = 3u * cfg.patch_size * cfg.patch_size;
    {
        const auto& t = require_tensor(gguf, "v.patch_embd.weight");
        if (t.dimensions.size() == 4) {
            if (t.dimensions[0] != cfg.patch_size || t.dimensions[1] != cfg.patch_size ||
                t.dimensions[2] != 3 || t.dimensions[3] != cfg.hidden_size) {
                fail("v.patch_embd.weight 4D shape mismatch");
            }
        } else if (t.dimensions.size() == 2) {
            if (t.dimensions[0] != patch_dim || t.dimensions[1] != cfg.hidden_size) {
                fail("v.patch_embd.weight 2D shape mismatch");
            }
        } else {
            fail("v.patch_embd.weight must be 2D or 4D");
        }
        plan.patch_embd = plan_linear(t, cfg.hidden_size, patch_dim);
        if (plan.patch_embd.dtype == kGgmlBF16) {
            plan.has_dequant_weights = true;
        }
    }
    plan.patch_embd_bias = plan_opt_bias("v.patch_embd.bias", cfg.hidden_size);

    {
        const auto& t = require_tensor(gguf, "v.position_embd.weight");
        if (t.dimensions.size() != 3 || t.dimensions[0] != cfg.hidden_size ||
            t.dimensions[1] == 0 || t.dimensions[2] != 2) {
            fail("v.position_embd.weight must have GGUF shape [hidden_size, pos_size, 2]");
        }
        cfg.position_embedding_size = static_cast<uint32_t>(t.dimensions[1]);
        plan.pos_embd = plan_fp32_vec(t, uint64_t(2) * cfg.position_embedding_size * cfg.hidden_size);
    }

    const TensorInfo* t_std_bias = gguf.find_tensor("v.std_bias");
    const TensorInfo* t_std_scale = gguf.find_tensor("v.std_scale");
    if ((t_std_bias != nullptr) != (t_std_scale != nullptr)) {
        fail("v.std_bias and v.std_scale must either both exist or both be absent");
    }
    if (t_std_bias && t_std_scale) {
        cfg.has_std_bias_scale = true;
        plan.std_bias = plan_fp32_vec(*t_std_bias, cfg.hidden_size);
        plan.std_scale = plan_fp32_vec(*t_std_scale, cfg.hidden_size);
    }

    {
        const auto& t = require_tensor(gguf, "mm.input_projection.weight");
        if (t.dimensions.size() != 2 || t.dimensions[0] != cfg.hidden_size ||
            t.dimensions[1] != cfg.projection_dim) {
            fail("mm.input_projection.weight shape mismatch");
        }
        plan.mm_proj = plan_linear(t, cfg.projection_dim, cfg.hidden_size);
    }
    plan.mm_proj_bias = plan_opt_bias("mm.input_projection.bias", cfg.projection_dim);

    // Per-layer tensors
    plan.layers.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string pfx = "v.blk." + std::to_string(l) + ".";
        auto& lp = plan.layers[l];

        auto req_2d = [&](const char* suffix, uint32_t M, uint32_t K) -> WeightSlot {
            const auto& t = require_tensor(gguf, pfx + suffix);
            if (t.dimensions.size() != 2 || t.dimensions[0] != K || t.dimensions[1] != M) {
                fail("tensor shape mismatch: " + pfx + suffix);
            }
            return plan_linear(t, M, K);
        };
        auto req_1d = [&](const char* suffix, uint32_t len) -> WeightSlot {
            const auto& t = require_tensor(gguf, pfx + suffix);
            if (t.dimensions.size() != 1 || t.dimensions[0] != len) {
                fail("norm shape mismatch: " + pfx + suffix);
            }
            return plan_fp32_vec(t, len);
        };

        lp.ln1 = req_1d("ln1.weight", cfg.hidden_size);
        lp.attn_q_norm = req_1d("attn_q_norm.weight", cfg.head_dim);
        lp.attn_k_norm = req_1d("attn_k_norm.weight", cfg.head_dim);
        lp.attn_post_norm = req_1d("attn_post_norm.weight", cfg.hidden_size);
        lp.ln2 = req_1d("ln2.weight", cfg.hidden_size);
        lp.ffn_post_norm = req_1d("ffn_post_norm.weight", cfg.hidden_size);

        lp.attn_q = req_2d("attn_q.weight", cfg.hidden_size, cfg.hidden_size);
        lp.attn_k = req_2d("attn_k.weight", cfg.hidden_size, cfg.hidden_size);
        lp.attn_v = req_2d("attn_v.weight", cfg.hidden_size, cfg.hidden_size);
        lp.attn_out = req_2d("attn_out.weight", cfg.hidden_size, cfg.hidden_size);
        lp.ffn_gate = req_2d("ffn_gate.weight", cfg.intermediate_size, cfg.hidden_size);
        lp.ffn_up = req_2d("ffn_up.weight", cfg.intermediate_size, cfg.hidden_size);
        lp.ffn_down = req_2d("ffn_down.weight", cfg.hidden_size, cfg.intermediate_size);

        lp.attn_q_b = plan_opt_bias(pfx + "attn_q.bias", cfg.hidden_size);
        lp.attn_k_b = plan_opt_bias(pfx + "attn_k.bias", cfg.hidden_size);
        lp.attn_v_b = plan_opt_bias(pfx + "attn_v.bias", cfg.hidden_size);
        lp.attn_out_b = plan_opt_bias(pfx + "attn_out.bias", cfg.hidden_size);
        lp.ffn_gate_b = plan_opt_bias(pfx + "ffn_gate.bias", cfg.intermediate_size);
        lp.ffn_up_b = plan_opt_bias(pfx + "ffn_up.bias", cfg.intermediate_size);
        lp.ffn_down_b = plan_opt_bias(pfx + "ffn_down.bias", cfg.hidden_size);

        lp.can_fuse_qkv = (lp.attn_q.dtype == kGgmlBF16 && lp.attn_k.dtype == kGgmlBF16 &&
                           lp.attn_v.dtype == kGgmlBF16 &&
                           !lp.attn_q_b.present && !lp.attn_k_b.present && !lp.attn_v_b.present &&
                           lp.attn_k.offset == lp.attn_q.offset + lp.attn_q.bytes &&
                           lp.attn_v.offset == lp.attn_k.offset + lp.attn_k.bytes);
        lp.can_fuse_gate_up = (lp.ffn_gate.dtype == kGgmlBF16 && lp.ffn_up.dtype == kGgmlBF16 &&
                               !lp.ffn_gate_b.present && !lp.ffn_up_b.present &&
                               lp.ffn_up.offset == lp.ffn_gate.offset + lp.ffn_gate.bytes);
    }

    const uint32_t batch_soft = (options.max_batch_soft_tokens > 0)
        ? options.max_batch_soft_tokens
        : options.max_soft_tokens;
    if (batch_soft < options.max_soft_tokens || batch_soft > 4096u) {
        fail("max_batch_soft_tokens must be in [max_soft_tokens, 4096]");
    }
    plan.scratch = compute_scratch_layout(cfg, batch_soft, plan.has_dequant_weights);
    plan.inspection.weight_bytes = weight_cursor;
    plan.inspection.scratch_bytes = plan.scratch.total_bytes;
    plan.inspection.max_soft_tokens = options.max_soft_tokens;
    plan.inspection.max_batch_soft_tokens = batch_soft;
    plan.inspection.max_patches = plan.scratch.max_patches;
    plan.inspection.projection_dim = cfg.projection_dim;
    plan.inspection.config = cfg;
    return plan;
}

} // namespace

VisionInspection inspect_vision(const GgufReader& gguf, const VisionOptions& options) {
    return build_plan(gguf, options).inspection;
}

VisionInspection inspect_vision(const std::filesystem::path& mmproj_path,
                                const VisionOptions& options) {
    GgufReader gguf(mmproj_path);
    return inspect_vision(gguf, options);
}

struct VisionEncoder::Impl {
    struct LtPlan {
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t a = nullptr;
        hipblasLtMatrixLayout_t b = nullptr;
        hipblasLtMatrixLayout_t c = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        size_t workspace = 0;
        bool valid = false;

        LtPlan() = default;
        ~LtPlan() noexcept {
            if (op) (void)hipblasLtMatmulDescDestroy(op);
            if (a) (void)hipblasLtMatrixLayoutDestroy(a);
            if (b) (void)hipblasLtMatrixLayoutDestroy(b);
            if (c) (void)hipblasLtMatrixLayoutDestroy(c);
        }
        LtPlan(const LtPlan&) = delete;
        LtPlan& operator=(const LtPlan&) = delete;
    };

    int device_ = -1;
    VisionMode mode_ = VisionMode::resident;
    VisionPlan plan_{};
    unsigned char* weight_arena_ = nullptr;
    unsigned char* scratch_arena_ = nullptr;
    bool owns_gpu_arena_ = false;
    bool combined_gpu_arena_ = false;
    unsigned char* host_weight_buf_ = nullptr;
    bool host_weight_pinned_ = false;
    size_t weight_arena_aligned_ = 0;
    size_t dynamic_arena_bytes_ = 0;
    hipStream_t mounted_stream_ = nullptr;
    hipEvent_t upload_ev0_ = nullptr;
    hipEvent_t upload_ev1_ = nullptr;
    bool upload_ev_recorded_ = false;
    mutable std::mutex dyn_mu_;
    std::atomic<bool> gpu_mounted_{false};
    uint64_t dynamic_mounts_ = 0;
    double last_upload_ms_ = 0.0;
    double total_upload_ms_ = 0.0;
    rocblas_handle blas_ = nullptr;
    hipblasLtHandle_t blaslt_ = nullptr;
    std::map<std::tuple<int, int, int>, std::unique_ptr<LtPlan>> lt_plans_;
    std::vector<int32_t> host_pos_x_;
    std::vector<int32_t> host_pos_y_;
    uint64_t encode_alloc_count_ = 0;
    bool profile_enabled_ = false;
    std::vector<hipEvent_t> prof_events_;

    void alloc_host_weight_buffer(size_t bytes) {
        if (bytes == 0) return;
        void* p = nullptr;
        if (hipHostMalloc(&p, bytes, hipHostMallocDefault) == hipSuccess && p) {
            host_weight_buf_ = static_cast<unsigned char*>(p);
            host_weight_pinned_ = true;
            return;
        }
        (void)hipGetLastError();
        const size_t aligned_bytes = (bytes + 63u) & ~size_t(63u);
#ifdef _WIN32
        p = _aligned_malloc(aligned_bytes, 64u);
#else
        p = std::aligned_alloc(64u, aligned_bytes);
#endif
        if (!p) {
            fail("failed to allocate host RAM for dynamic vision weights (" +
                 std::to_string(bytes >> 20) + " MiB)");
        }
        host_weight_buf_ = static_cast<unsigned char*>(p);
        host_weight_pinned_ = false;
    }

    void free_host_weight_buffer() noexcept {
        if (!host_weight_buf_) return;
        if (host_weight_pinned_) {
            (void)hipHostFree(host_weight_buf_);
        } else {
#ifdef _WIN32
            _aligned_free(host_weight_buf_);
#else
            std::free(host_weight_buf_);
#endif
        }
        host_weight_buf_ = nullptr;
        host_weight_pinned_ = false;
    }

    void store_weight_bytes(size_t offset, const void* src, size_t bytes, const char* ctx) {
        if (bytes == 0) return;
        if (mode_ == VisionMode::dynamic) {
            std::memcpy(host_weight_buf_ + offset, src, bytes);
        } else {
            hip_check(hipMemcpy(weight_arena_ + offset, src, bytes, hipMemcpyHostToDevice), ctx);
        }
    }

    explicit Impl(const GgufReader& gguf, VisionOptions options) : mode_(options.mode) {
        plan_ = build_plan(gguf, options);
        weight_arena_aligned_ = align_up(plan_.inspection.weight_bytes);
        dynamic_arena_bytes_ = weight_arena_aligned_ + align_up(plan_.inspection.scratch_bytes);
        hip_check(hipGetDevice(&device_), "hipGetDevice");

        try {
            blas_check(rocblas_create_handle(&blas_), "rocblas_create_handle");
            blas_check(rocblas_set_pointer_mode(blas_, rocblas_pointer_mode_host),
                       "rocblas_set_pointer_mode");
            blas_check(rocblas_set_atomics_mode(blas_, rocblas_atomics_not_allowed),
                       "rocblas_set_atomics_mode");
            blas_check(rocblas_set_math_mode(blas_, rocblas_default_math),
                       "rocblas_set_math_mode");

            if (hipblasLtCreate(&blaslt_) != HIPBLAS_STATUS_SUCCESS) {
                (void)hipGetLastError();
                blaslt_ = nullptr;
            }

            host_pos_x_.resize(plan_.scratch.max_patches);
            host_pos_y_.resize(plan_.scratch.max_patches);

            if (const char* env = std::getenv("G4_VISION_PROFILE"); env && env[0] == '1' && env[1] == '\0') {
                profile_enabled_ = true;
                // Events: start, after_p0, per-layer (after_1a, after_1b, after_1c, after_2), after_p3, after_d2h
                const size_t n_ev = 4 + size_t(plan_.cfg.num_layers) * 4;
                prof_events_.resize(n_ev, nullptr);
                for (size_t i = 0; i < n_ev; ++i) {
                    hip_check(hipEventCreate(&prof_events_[i]), "hipEventCreate profile");
                }
            }

            if (mode_ == VisionMode::dynamic) {
                alloc_host_weight_buffer(plan_.inspection.weight_bytes);
                upload_all_weights(gguf);
                if (hipEventCreate(&upload_ev0_) != hipSuccess || hipEventCreate(&upload_ev1_) != hipSuccess) {
                    (void)hipGetLastError();
                    if (upload_ev0_) { (void)hipEventDestroy(upload_ev0_); upload_ev0_ = nullptr; }
                    if (upload_ev1_) { (void)hipEventDestroy(upload_ev1_); upload_ev1_ = nullptr; }
                }
                // One-time hipBLASLt pre-tuning while GPU is idle at startup (if headroom allows),
                // then immediately free temporary GPU buffer so persistent weight/scratch VRAM is 0 B.
                size_t free_b = 0, total_b = 0;
                if (blaslt_ && hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                    free_b >= dynamic_arena_bytes_ + (64ull << 20)) {
                    unsigned char* tmp = nullptr;
                    if (hipMalloc(&tmp, dynamic_arena_bytes_) == hipSuccess && tmp) {
                        weight_arena_ = tmp;
                        scratch_arena_ = tmp + weight_arena_aligned_;
                        owns_gpu_arena_ = true;
                        combined_gpu_arena_ = true;
                        try {
                            hip_check(hipMemset(weight_arena_, 0, plan_.inspection.weight_bytes),
                                      "hipMemset pretune dynamic");
                            blas_check(rocblas_set_workspace(blas_, scratch_arena_ + plan_.scratch.rocblas_ws_off,
                                                             kRocblasWsBytes), "rocblas_set_workspace pretune");
                            pretune_bf16_shapes();
                        } catch (...) {
                            (void)rocblas_set_workspace(blas_, nullptr, 0);
                            (void)hipFree(tmp);
                            weight_arena_ = nullptr;
                            scratch_arena_ = nullptr;
                            owns_gpu_arena_ = false;
                            combined_gpu_arena_ = false;
                            throw;
                        }
                        (void)rocblas_set_workspace(blas_, nullptr, 0);
                        (void)hipFree(tmp);
                        weight_arena_ = nullptr;
                        scratch_arena_ = nullptr;
                        owns_gpu_arena_ = false;
                        combined_gpu_arena_ = false;
                    } else {
                        (void)hipGetLastError();
                    }
                }
                gpu_mounted_.store(false, std::memory_order_release);
            } else {
                // Mark ownership BEFORE hipMalloc so cleanup() frees weight_arena_ if scratch allocation throws OOM.
                owns_gpu_arena_ = true;
                combined_gpu_arena_ = false;
                hip_check(hipMalloc(&weight_arena_, plan_.inspection.weight_bytes), "hipMalloc weights");
                hip_check(hipMalloc(&scratch_arena_, plan_.inspection.scratch_bytes), "hipMalloc scratch");

                blas_check(rocblas_set_workspace(blas_, scratch_arena_ + plan_.scratch.rocblas_ws_off,
                                                 kRocblasWsBytes), "rocblas_set_workspace");
                upload_all_weights(gguf);
                // Pre-tune all canonical BF16 linear shapes once using the static scratch arena (+0 B VRAM).
                pretune_bf16_shapes();
                gpu_mounted_.store(true, std::memory_order_release);
            }
        } catch (...) {
            (void)hipGetLastError();
            cleanup();
            throw;
        }
    }

    ~Impl() noexcept { cleanup(); }

    void mount_gpu(void* external_arena, size_t external_bytes, hipStream_t stream) {
        if (mode_ != VisionMode::dynamic) return;
        if (weight_arena_ || scratch_arena_) {
            fail("VisionEncoder (dynamic) is already mounted on GPU");
        }
        int cur_dev = -1;
        hip_check(hipGetDevice(&cur_dev), "hipGetDevice (mount_gpu)");
        if (cur_dev != device_) {
            fail("HIP device changed since VisionEncoder construction");
        }
        unsigned char* base = nullptr;
        bool owned = false;
        if (external_arena != nullptr) {
            if ((reinterpret_cast<uintptr_t>(external_arena) & 255u) != 0u) {
                fail("VisionEncoder::mount_gpu external_arena must be 256-byte aligned");
            }
            if (external_bytes < dynamic_arena_bytes_) {
                fail("VisionEncoder::mount_gpu external_arena too small (" +
                     std::to_string(external_bytes) + " < " + std::to_string(dynamic_arena_bytes_) + ")");
            }
            base = static_cast<unsigned char*>(external_arena);
            owned = false;
        } else {
            hip_check(hipMalloc(&base, dynamic_arena_bytes_), "hipMalloc dynamic vision arena");
            owned = true;
        }

        weight_arena_ = base;
        scratch_arena_ = base + weight_arena_aligned_;
        owns_gpu_arena_ = owned;
        combined_gpu_arena_ = true;
        upload_ev_recorded_ = false;

        try {
            blas_check(rocblas_set_workspace(blas_, scratch_arena_ + plan_.scratch.rocblas_ws_off,
                                             kRocblasWsBytes), "rocblas_set_workspace (mount_gpu)");
            if (upload_ev0_ && upload_ev1_) {
                (void)hipEventRecord(upload_ev0_, stream);
            }
            hip_check(hipMemcpyAsync(weight_arena_, host_weight_buf_, plan_.inspection.weight_bytes,
                                     hipMemcpyHostToDevice, stream),
                      "hipMemcpyAsync dynamic vision weights H2D");
            if (upload_ev0_ && upload_ev1_) {
                if (hipEventRecord(upload_ev1_, stream) == hipSuccess) {
                    upload_ev_recorded_ = true;
                } else {
                    (void)hipGetLastError();
                }
            }
        } catch (...) {
            (void)hipGetLastError();
            if (blas_) (void)rocblas_set_workspace(blas_, nullptr, 0);
            if (owned && base) (void)hipFree(base);
            weight_arena_ = nullptr;
            scratch_arena_ = nullptr;
            owns_gpu_arena_ = false;
            combined_gpu_arena_ = false;
            upload_ev_recorded_ = false;
            gpu_mounted_.store(false, std::memory_order_release);
            throw;
        }

        {
            std::lock_guard<std::mutex> lk(dyn_mu_);
            ++dynamic_mounts_;
        }
        mounted_stream_ = stream;
        gpu_mounted_.store(true, std::memory_order_release);
    }

    void unmount_gpu(hipStream_t stream) noexcept {
        if (mode_ != VisionMode::dynamic) return;
        if (!weight_arena_ && !scratch_arena_) return;
        if (stream) {
            if (stream != mounted_stream_) {
                (void)hipStreamSynchronize(mounted_stream_);
            }
            (void)hipStreamSynchronize(stream);
        } else {
            (void)hipDeviceSynchronize();
        }
        if (upload_ev_recorded_ && upload_ev0_ && upload_ev1_) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, upload_ev0_, upload_ev1_) == hipSuccess && std::isfinite(ms)) {
                std::lock_guard<std::mutex> lk(dyn_mu_);
                last_upload_ms_ = static_cast<double>(ms);
                total_upload_ms_ += static_cast<double>(ms);
            } else {
                (void)hipGetLastError();
            }
        }
        upload_ev_recorded_ = false;
        if (blas_) {
            (void)rocblas_set_workspace(blas_, nullptr, 0);
        }
        if (owns_gpu_arena_ && weight_arena_) {
            (void)hipFree(weight_arena_);
        }
        weight_arena_ = nullptr;
        scratch_arena_ = nullptr;
        mounted_stream_ = nullptr;
        owns_gpu_arena_ = false;
        combined_gpu_arena_ = false;
        gpu_mounted_.store(false, std::memory_order_release);
    }

    void cleanup() noexcept {
        if (mode_ == VisionMode::dynamic) {
            unmount_gpu(nullptr);
        }
        if (upload_ev0_) { (void)hipEventDestroy(upload_ev0_); upload_ev0_ = nullptr; }
        if (upload_ev1_) { (void)hipEventDestroy(upload_ev1_); upload_ev1_ = nullptr; }
        for (hipEvent_t ev : prof_events_) {
            if (ev) (void)hipEventDestroy(ev);
        }
        prof_events_.clear();
        lt_plans_.clear();
        if (blaslt_) {
            (void)hipblasLtDestroy(blaslt_);
            blaslt_ = nullptr;
        }
        if (blas_) {
            (void)rocblas_destroy_handle(blas_);
            blas_ = nullptr;
        }
        if (owns_gpu_arena_) {
            if (combined_gpu_arena_) {
                if (weight_arena_) (void)hipFree(weight_arena_);
            } else {
                if (scratch_arena_) (void)hipFree(scratch_arena_);
                if (weight_arena_) (void)hipFree(weight_arena_);
            }
        }
        scratch_arena_ = nullptr;
        weight_arena_ = nullptr;
        owns_gpu_arena_ = false;
        combined_gpu_arena_ = false;
        gpu_mounted_.store(false, std::memory_order_release);
        free_host_weight_buffer();
    }

    // Builds and times up to 16 hipBLASLt heuristic candidates for TN BF16 x BF16 -> FP32
    // (HIPBLAS_COMPUTE_32F), selecting the fastest valid algorithm within kRocblasWsBytes.
    // On ROCm 10.2 / gfx1100, heuristic rank 0 can be 4-6x slower than the fastest candidate.
    LtPlan* get_or_tune_lt_plan(int M, int N, int K,
                                const uint16_t* a_sample,
                                const uint16_t* b_sample,
                                float* c_sample,
                                hipStream_t stream,
                                bool allow_timing) {
        if (!blaslt_) return nullptr;
        const auto key = std::make_tuple(M, N, K);
        if (auto it = lt_plans_.find(key); it != lt_plans_.end()) {
            return it->second->valid ? it->second.get() : nullptr;
        }

        auto plan = std::make_unique<LtPlan>();
        hipblasLtMatmulPreference_t pref = nullptr;
        auto cleanup_pref = [&]() noexcept {
            if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            pref = nullptr;
        };

        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        const size_t max_ws = kRocblasWsBytes;
        constexpr int kMaxCand = 32;
        hipblasLtMatmulHeuristicResult_t cands[kMaxCand]{};
        int count = 0;

        bool ok = (hipblasLtMatmulDescCreate(&plan->op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS) &&
                  (hipblasLtMatmulDescSetAttribute(plan->op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                                   &trans_a, sizeof(trans_a)) == HIPBLAS_STATUS_SUCCESS) &&
                  (hipblasLtMatmulDescSetAttribute(plan->op, HIPBLASLT_MATMUL_DESC_TRANSB,
                                                   &trans_b, sizeof(trans_b)) == HIPBLAS_STATUS_SUCCESS) &&
                  (hipblasLtMatrixLayoutCreate(&plan->a, HIP_R_16BF, K, M, K) == HIPBLAS_STATUS_SUCCESS) &&
                  (hipblasLtMatrixLayoutCreate(&plan->b, HIP_R_16BF, K, N, K) == HIPBLAS_STATUS_SUCCESS) &&
                  (hipblasLtMatrixLayoutCreate(&plan->c, HIP_R_32F, M, N, M) == HIPBLAS_STATUS_SUCCESS) &&
                  (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) &&
                  (hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &max_ws, sizeof(max_ws)) == HIPBLAS_STATUS_SUCCESS) &&
                  (hipblasLtMatmulAlgoGetHeuristic(blaslt_, plan->op, plan->a, plan->b, plan->c, plan->c,
                                                   pref, kMaxCand, cands, &count) == HIPBLAS_STATUS_SUCCESS) &&
                  (count > 0);
        cleanup_pref();

        if (!ok) {
            (void)hipGetLastError();
            auto* raw = plan.get();
            lt_plans_.emplace(key, std::move(plan));
            return raw->valid ? raw : nullptr;
        }

        const float alpha = 1.0f, beta = 0.0f;
        void* ws = scratch_arena_ + plan_.scratch.rocblas_ws_off;
        int best_idx = -1;

        if (allow_timing && a_sample && b_sample && c_sample) {
            hipEvent_t ev0 = nullptr, ev1 = nullptr;
            const bool have_ev = (hipEventCreate(&ev0) == hipSuccess) &&
                                 (hipEventCreate(&ev1) == hipSuccess);
            if (!have_ev) {
                (void)hipGetLastError();
            }
            float best_ms = std::numeric_limits<float>::infinity();
            for (int i = 0; i < count; ++i) {
                if (cands[i].state != HIPBLAS_STATUS_SUCCESS || cands[i].workspaceSize > max_ws) continue;
                auto run_once = [&]() {
                    return hipblasLtMatmul(blaslt_, plan->op, &alpha,
                                           a_sample, plan->a, b_sample, plan->b,
                                           &beta, c_sample, plan->c, c_sample, plan->c,
                                           &cands[i].algo, ws, max_ws, stream);
                };
                if (run_once() != HIPBLAS_STATUS_SUCCESS) {
                    (void)hipGetLastError();
                    continue;
                }
                if (!have_ev) {
                    best_idx = i;
                    break;
                }
                if (hipEventRecord(ev0, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    continue;
                }
                if (run_once() != HIPBLAS_STATUS_SUCCESS || run_once() != HIPBLAS_STATUS_SUCCESS) {
                    (void)hipStreamSynchronize(stream);
                    (void)hipGetLastError();
                    continue;
                }
                if (hipEventRecord(ev1, stream) != hipSuccess ||
                    hipEventSynchronize(ev1) != hipSuccess) {
                    (void)hipGetLastError();
                    continue;
                }
                float ms = 0.0f;
                if (hipEventElapsedTime(&ms, ev0, ev1) == hipSuccess) {
                    if (ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                    }
                } else {
                    (void)hipGetLastError();
                }
            }
            if (ev0) (void)hipEventDestroy(ev0);
            if (ev1) (void)hipEventDestroy(ev1);
        } else {
            // Reuse the closest-N pre-tuned algorithm for matching (M, K) without syncing or timing.
            std::vector<std::pair<int, const LtPlan*>> matching;
            for (const auto& [k2, p2] : lt_plans_) {
                if (p2->valid && std::get<0>(k2) == M && std::get<2>(k2) == K) {
                    matching.emplace_back(std::abs(std::get<1>(k2) - N), p2.get());
                }
            }
            std::sort(matching.begin(), matching.end(),
                      [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
            for (const auto& [dist, p2] : matching) {
                (void)dist;
                auto probe = p2->algo;
                size_t req = 0;
                if (hipblaslt_ext::matmulIsAlgoSupported(
                        blaslt_, plan->op, &alpha, plan->a, plan->b,
                        &beta, plan->c, plan->c, probe, req) == HIPBLAS_STATUS_SUCCESS &&
                    req <= max_ws) {
                    plan->algo = probe;
                    plan->workspace = req;
                    plan->valid = true;
                    auto* raw = plan.get();
                    lt_plans_.emplace(key, std::move(plan));
                    return raw;
                }
                (void)hipGetLastError();
            }
            for (int i = 0; i < count; ++i) {
                if (cands[i].state == HIPBLAS_STATUS_SUCCESS && cands[i].workspaceSize <= max_ws) {
                    best_idx = i;
                    break;
                }
            }
        }

        if (best_idx >= 0) {
            plan->algo = cands[best_idx].algo;
            plan->workspace = cands[best_idx].workspaceSize;
            plan->valid = true;
        }
        auto* raw = plan.get();
        lt_plans_.emplace(key, std::move(plan));
        return raw->valid ? raw : nullptr;
    }

    void pretune_bf16_shapes() {
        if (!blaslt_ || plan_.layers.empty()) return;
        const auto& lp = plan_.layers[0];
        const auto& cfg = plan_.cfg;
        const auto& sc = plan_.scratch;
        const int H = static_cast<int>(cfg.hidden_size);
        const int I = static_cast<int>(cfg.intermediate_size);
        const int C_qkv = static_cast<int>(sc.qkv_chunk_size);
        const int C_mlp = static_cast<int>(sc.mlp_chunk_size);
        const int S_max = static_cast<int>(sc.max_patches);
        const int N_soft_max = static_cast<int>(plan_.inspection.max_batch_soft_tokens);
        const int D_proj = static_cast<int>(cfg.projection_dim);

        hip_check(hipMemset(scratch_arena_ + sc.union_base, 0,
                            sc.total_bytes - sc.union_base), "hipMemset pretune");

        if (cfg.arch == VisionArch::qwen3vl_merger) {
            const int H4 = 4 * H;
            const int C_mm = static_cast<int>(sc.merger_chunk_size);
            if (lp.attn_qkv.dtype == kGgmlBF16) {
                (void)get_or_tune_lt_plan(
                    3 * H, C_qkv, H,
                    weight_ptr<uint16_t>(lp.attn_qkv),
                    scratch_ptr<uint16_t>(sc.qkv_h_chunk_off),
                    scratch_ptr<float>(sc.qkv_tmp_chunk_off),
                    nullptr, true);
            }
            if (lp.attn_out.dtype == kGgmlBF16) {
                (void)get_or_tune_lt_plan(
                    H, S_max, H,
                    weight_ptr<uint16_t>(lp.attn_out),
                    scratch_ptr<uint16_t>(sc.attn_ctx_bf16_off),
                    scratch_ptr<float>(sc.out_h_chunk_off),
                    nullptr, true);
            }
            if (lp.ffn_up.dtype == kGgmlBF16) {
                (void)get_or_tune_lt_plan(
                    I, C_mlp, H,
                    weight_ptr<uint16_t>(lp.ffn_up),
                    scratch_ptr<uint16_t>(sc.mlp_norm_off),
                    scratch_ptr<float>(sc.mlp_up_fp32_off),
                    nullptr, true);
            }
            if (lp.ffn_down.dtype == kGgmlBF16) {
                (void)get_or_tune_lt_plan(
                    H, C_mlp, I,
                    weight_ptr<uint16_t>(lp.ffn_down),
                    scratch_ptr<uint16_t>(sc.mlp_mid_bf16_off),
                    scratch_ptr<float>(sc.mlp_norm_off),
                    nullptr, true);
            }
            if (plan_.mm_0.dtype == kGgmlBF16) {
                (void)get_or_tune_lt_plan(
                    H4, C_mm, H4,
                    weight_ptr<uint16_t>(plan_.mm_0),
                    scratch_ptr<uint16_t>(sc.merger_in_off),
                    scratch_ptr<float>(sc.merger_mid_fp32_off),
                    nullptr, true);
            }
            if (plan_.mm_2.dtype == kGgmlBF16) {
                (void)get_or_tune_lt_plan(
                    D_proj, C_mm, H4,
                    weight_ptr<uint16_t>(plan_.mm_2),
                    scratch_ptr<uint16_t>(sc.merger_mid_bf16_off),
                    scratch_ptr<float>(sc.proj_out_fp32_off),
                    nullptr, true);
            }
            hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize pretune qwen4");
            return;
        }

        if (lp.can_fuse_qkv) {
            (void)get_or_tune_lt_plan(
                3 * H, C_qkv, H,
                weight_ptr<uint16_t>(lp.attn_q),
                scratch_ptr<uint16_t>(sc.qkv_h_chunk_off),
                scratch_ptr<float>(sc.qkv_tmp_chunk_off),
                nullptr, true);
        } else {
            const WeightSlot* bf_qkv =
                (lp.attn_q.dtype == kGgmlBF16) ? &lp.attn_q :
                (lp.attn_k.dtype == kGgmlBF16) ? &lp.attn_k :
                (lp.attn_v.dtype == kGgmlBF16) ? &lp.attn_v : nullptr;
            if (bf_qkv) {
                const size_t unfused_tmp_off =
                    sc.union_base + align_up(mul_checked(mul_checked(sc.qkv_chunk_size, cfg.hidden_size), sizeof(float)));
                (void)get_or_tune_lt_plan(
                    H, C_qkv, H,
                    weight_ptr<uint16_t>(*bf_qkv),
                    scratch_ptr<uint16_t>(sc.qkv_h_chunk_off),
                    scratch_ptr<float>(unfused_tmp_off),
                    nullptr, true);
            }
        }
        if (lp.attn_out.dtype == kGgmlBF16) {
            // Phase 1c runs full-S attn_out into [qkv_base .. phase1_end) (size >= 3*S_max*H*2 >= S_max*H*4).
            (void)get_or_tune_lt_plan(
                H, S_max, H,
                weight_ptr<uint16_t>(lp.attn_out),
                scratch_ptr<uint16_t>(sc.attn_ctx_bf16_off),
                scratch_ptr<float>(sc.out_h_chunk_off),
                nullptr, true);
        }
        if (lp.can_fuse_gate_up) {
            (void)get_or_tune_lt_plan(
                2 * I, C_mlp, H,
                weight_ptr<uint16_t>(lp.ffn_gate),
                scratch_ptr<uint16_t>(sc.mlp_norm_off),
                scratch_ptr<float>(sc.mlp_gate_fp32_off),
                nullptr, true);
        } else {
            const WeightSlot* bf_gu =
                (lp.ffn_gate.dtype == kGgmlBF16) ? &lp.ffn_gate :
                (lp.ffn_up.dtype == kGgmlBF16) ? &lp.ffn_up : nullptr;
            if (bf_gu) {
                (void)get_or_tune_lt_plan(
                    I, C_mlp, H,
                    weight_ptr<uint16_t>(*bf_gu),
                    scratch_ptr<uint16_t>(sc.mlp_norm_off),
                    scratch_ptr<float>(sc.mlp_gate_fp32_off),
                    nullptr, true);
            }
        }
        if (lp.ffn_down.dtype == kGgmlBF16) {
            (void)get_or_tune_lt_plan(
                H, C_mlp, I,
                weight_ptr<uint16_t>(lp.ffn_down),
                scratch_ptr<uint16_t>(sc.mlp_mid_bf16_off),
                scratch_ptr<float>(sc.mlp_norm_off),
                nullptr, true);
        }
        if (plan_.mm_proj.dtype == kGgmlBF16) {
            (void)get_or_tune_lt_plan(
                D_proj, N_soft_max, H,
                weight_ptr<uint16_t>(plan_.mm_proj),
                scratch_ptr<uint16_t>(sc.pooled_bf16_off),
                scratch_ptr<float>(sc.proj_out_fp32_off),
                nullptr, true);
        }
        hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize pretune");
    }

    template <typename T>
    T* weight_ptr(const WeightSlot& slot) const noexcept {
        return slot.present ? reinterpret_cast<T*>(weight_arena_ + slot.offset) : nullptr;
    }

    template <typename T>
    T* scratch_ptr(size_t offset) const noexcept {
        return reinterpret_cast<T*>(scratch_arena_ + offset);
    }

    void upload_raw(const GgufReader& gguf, std::string_view name, const WeightSlot& slot) {
        if (!slot.present) return;
        const TensorInfo* info = gguf.find_tensor(name);
        if (!info) fail("missing tensor during upload: " + std::string(name));
        if (static_cast<size_t>(info->byte_size) != slot.bytes) {
            fail("weight upload size mismatch for " + std::string(name));
        }
        const uint64_t foff = gguf.data_offset() + info->offset;
        constexpr size_t kStageMax = 32ull << 20;
        if (mode_ == VisionMode::dynamic) {
            for (size_t done = 0; done < slot.bytes;) {
                const size_t c = std::min(slot.bytes - done, kStageMax);
                gguf.read_at(foff + done, host_weight_buf_ + slot.offset + done, c);
                gguf.drop_cache(foff + done, c);
                done += c;
            }
            return;
        }
        const size_t stage_bytes = std::min(slot.bytes, kStageMax);
        void* stage = nullptr;
        hip_check(hipHostMalloc(&stage, stage_bytes), "hipHostMalloc vision stage");
        struct Guard {
            void* p;
            ~Guard() { if (p) (void)hipHostFree(p); }
        } guard{stage};
        for (size_t done = 0; done < slot.bytes;) {
            const size_t c = std::min(slot.bytes - done, stage_bytes);
            gguf.read_at(foff + done, stage, c);
            hip_check(hipMemcpy(weight_arena_ + slot.offset + done, stage, c,
                                hipMemcpyHostToDevice), "hipMemcpy weight");
            gguf.drop_cache(foff + done, c);
            done += c;
        }
    }

    void upload_fp32(const GgufReader& gguf, std::string_view name, const WeightSlot& slot) {
        if (!slot.present) return;
        const TensorInfo* info = gguf.find_tensor(name);
        if (!info) fail("missing tensor during upload: " + std::string(name));
        const auto bytes = gguf.tensor_data(name);
        if (info->dtype == kGgmlF32) {
            if (bytes.size() != slot.bytes) fail("F32 upload size mismatch for " + std::string(name));
            store_weight_bytes(slot.offset, bytes.data(), slot.bytes, "hipMemcpy F32 weight");
            return;
        }
        // Convert F16/BF16 metadata/norm/pos tensors to FP32 on host in bounded chunks.
        const size_t n = static_cast<size_t>(info->element_count);
        constexpr size_t kHostChunk = 65536;
        std::vector<float> tmp(std::min(n, kHostChunk));
        const auto* src16 = reinterpret_cast<const uint16_t*>(bytes.data());
        for (size_t i = 0; i < n; i += tmp.size()) {
            const size_t cnt = std::min(tmp.size(), n - i);
            if (info->dtype == kGgmlF16) {
                for (size_t j = 0; j < cnt; ++j) tmp[j] = fp16_to_fp32_host(src16[i + j]);
            } else if (info->dtype == kGgmlBF16) {
                for (size_t j = 0; j < cnt; ++j) tmp[j] = bf16_to_fp32_host(src16[i + j]);
            } else {
                fail("unsupported float conversion dtype for " + std::string(name));
            }
            store_weight_bytes(slot.offset + i * sizeof(float),
                               tmp.data(), cnt * sizeof(float),
                               "hipMemcpy converted F32 weight");
        }
    }

    void decode_tensor_to_fp32_host(const GgufReader& gguf, std::string_view name, std::vector<float>& out) {
        const TensorInfo* info = gguf.find_tensor(name);
        if (!info) fail("missing tensor during host FP32 decode: " + std::string(name));
        const size_t n = static_cast<size_t>(info->element_count);
        out.resize(n);
        const auto bytes = gguf.tensor_data(name);
        if (info->dtype == kGgmlF32) {
            if (bytes.size() != n * sizeof(float)) fail("F32 decode size mismatch for " + std::string(name));
            std::memcpy(out.data(), bytes.data(), bytes.size());
        } else if (info->dtype == kGgmlF16) {
            const auto* src16 = reinterpret_cast<const uint16_t*>(bytes.data());
            for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32_host(src16[i]);
        } else if (info->dtype == kGgmlBF16) {
            const auto* src16 = reinterpret_cast<const uint16_t*>(bytes.data());
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32_host(src16[i]);
        } else if (info->dtype == kGgmlQ8_0) {
            if ((n % 32) != 0) fail("Q8_0 decode element count must be divisible by 32");
            const size_t blocks = n / 32;
            const auto* raw = reinterpret_cast<const unsigned char*>(bytes.data());
            for (size_t b = 0; b < blocks; ++b) {
                const unsigned char* blk = raw + b * 34;
                const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                const float scale = fp16_to_fp32_host(d_bits);
                for (size_t j = 0; j < 32; ++j) {
                    out[b * 32 + j] = scale * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
                }
            }
        } else {
            fail("unsupported dtype in decode_tensor_to_fp32_host for " + std::string(name));
        }
    }

    void upload_all_weights(const GgufReader& gguf) {
        if (plan_.cfg.arch == VisionArch::qwen3vl_merger) {
            // Pre-sum W_still = W0 + W1 in FP32 at load time (saves 3.38 MiB VRAM + 1 SGEMM).
            std::vector<float> w_still;
            decode_tensor_to_fp32_host(gguf, "v.patch_embd.weight", w_still);
            if (plan_.has_patch_embd_1) {
                std::vector<float> w1;
                decode_tensor_to_fp32_host(gguf, "v.patch_embd.weight.1", w1);
                if (w1.size() != w_still.size()) fail("v.patch_embd.weight.1 size mismatch");
                for (size_t i = 0; i < w_still.size(); ++i) {
                    w_still[i] += w1[i];
                }
            }
            if (w_still.size() * sizeof(float) != plan_.patch_embd.bytes) {
                fail("v.patch_embd still weight byte size mismatch");
            }
            store_weight_bytes(plan_.patch_embd.offset, w_still.data(),
                               plan_.patch_embd.bytes,
                               "hipMemcpy qwen4 patch_embd W_still");

            upload_fp32(gguf, "v.patch_embd.bias", plan_.patch_embd_bias);
            upload_fp32(gguf, "v.position_embd.weight", plan_.pos_embd);
            upload_fp32(gguf, "v.post_ln.weight", plan_.post_ln);
            upload_fp32(gguf, "v.post_ln.bias", plan_.post_ln_b);
            upload_raw(gguf, "mm.0.weight", plan_.mm_0);
            upload_fp32(gguf, "mm.0.bias", plan_.mm_0_b);
            upload_raw(gguf, "mm.2.weight", plan_.mm_2);
            upload_fp32(gguf, "mm.2.bias", plan_.mm_2_b);

            for (uint32_t l = 0; l < plan_.cfg.num_layers; ++l) {
                const std::string pfx = "v.blk." + std::to_string(l) + ".";
                const auto& lp = plan_.layers[l];
                upload_fp32(gguf, pfx + "ln1.weight", lp.ln1);
                upload_fp32(gguf, pfx + "ln1.bias", lp.ln1_b);
                upload_raw(gguf, pfx + "attn_qkv.weight", lp.attn_qkv);
                upload_fp32(gguf, pfx + "attn_qkv.bias", lp.attn_qkv_b);
                upload_raw(gguf, pfx + "attn_out.weight", lp.attn_out);
                upload_fp32(gguf, pfx + "attn_out.bias", lp.attn_out_b);
                upload_fp32(gguf, pfx + "ln2.weight", lp.ln2);
                upload_fp32(gguf, pfx + "ln2.bias", lp.ln2_b);
                upload_raw(gguf, pfx + "ffn_up.weight", lp.ffn_up);
                upload_fp32(gguf, pfx + "ffn_up.bias", lp.ffn_up_b);
                upload_raw(gguf, pfx + "ffn_down.weight", lp.ffn_down);
                upload_fp32(gguf, pfx + "ffn_down.bias", lp.ffn_down_b);
            }
            return;
        }

        upload_raw(gguf, "v.patch_embd.weight", plan_.patch_embd);
        upload_fp32(gguf, "v.patch_embd.bias", plan_.patch_embd_bias);
        upload_fp32(gguf, "v.position_embd.weight", plan_.pos_embd);
        upload_fp32(gguf, "v.std_bias", plan_.std_bias);
        upload_fp32(gguf, "v.std_scale", plan_.std_scale);
        upload_raw(gguf, "mm.input_projection.weight", plan_.mm_proj);
        upload_fp32(gguf, "mm.input_projection.bias", plan_.mm_proj_bias);

        for (uint32_t l = 0; l < plan_.cfg.num_layers; ++l) {
            const std::string pfx = "v.blk." + std::to_string(l) + ".";
            const auto& lp = plan_.layers[l];
            upload_fp32(gguf, pfx + "ln1.weight", lp.ln1);
            upload_fp32(gguf, pfx + "attn_q_norm.weight", lp.attn_q_norm);
            upload_fp32(gguf, pfx + "attn_k_norm.weight", lp.attn_k_norm);
            upload_fp32(gguf, pfx + "attn_post_norm.weight", lp.attn_post_norm);
            upload_fp32(gguf, pfx + "ln2.weight", lp.ln2);
            upload_fp32(gguf, pfx + "ffn_post_norm.weight", lp.ffn_post_norm);

            upload_raw(gguf, pfx + "attn_q.weight", lp.attn_q);
            upload_raw(gguf, pfx + "attn_k.weight", lp.attn_k);
            upload_raw(gguf, pfx + "attn_v.weight", lp.attn_v);
            upload_raw(gguf, pfx + "attn_out.weight", lp.attn_out);
            upload_raw(gguf, pfx + "ffn_gate.weight", lp.ffn_gate);
            upload_raw(gguf, pfx + "ffn_up.weight", lp.ffn_up);
            upload_raw(gguf, pfx + "ffn_down.weight", lp.ffn_down);

            upload_fp32(gguf, pfx + "attn_q.bias", lp.attn_q_b);
            upload_fp32(gguf, pfx + "attn_k.bias", lp.attn_k_b);
            upload_fp32(gguf, pfx + "attn_v.bias", lp.attn_v_b);
            upload_fp32(gguf, pfx + "attn_out.bias", lp.attn_out_b);
            upload_fp32(gguf, pfx + "ffn_gate.bias", lp.ffn_gate_b);
            upload_fp32(gguf, pfx + "ffn_up.bias", lp.ffn_up_b);
            upload_fp32(gguf, pfx + "ffn_down.bias", lp.ffn_down_b);
        }
    }

    // Executes row-major Y_fp32[N, M] = X_bf16[N, K] @ W_bf16[M, K]^T via tuned hipBLASLt (or rocBLAS fallback).
    void run_bf16_gemm(const uint16_t* w_bf16,
                       const uint16_t* x_bf16,
                       float* y_fp32,
                       uint32_t M,
                       uint32_t N,
                       uint32_t K,
                       bool allow_timing,
                       hipStream_t stream) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        // Runtime GEMMs strictly reuse constructor pre-tuned algorithms without live timing or sync.
        (void)allow_timing;
        LtPlan* lt = get_or_tune_lt_plan(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                                         nullptr, nullptr, nullptr, stream, /*allow_timing=*/false);
        if (lt) {
            void* ws = scratch_arena_ + plan_.scratch.rocblas_ws_off;
            const hipblasStatus_t st = hipblasLtMatmul(
                blaslt_, lt->op, &alpha,
                w_bf16, lt->a, x_bf16, lt->b,
                &beta, y_fp32, lt->c, y_fp32, lt->c,
                &lt->algo, ws, kRocblasWsBytes, stream);
            if (st != HIPBLAS_STATUS_SUCCESS) {
                fail("hipblasLtMatmul(BF16) failed with status=" + std::to_string(static_cast<int>(st)));
            }
        } else {
            blas_check(rocblas_gemm_ex(
                blas_,
                rocblas_operation_transpose, rocblas_operation_none,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                &alpha,
                w_bf16, rocblas_datatype_bf16_r, static_cast<int>(K),
                x_bf16, rocblas_datatype_bf16_r, static_cast<int>(K),
                &beta,
                y_fp32, rocblas_datatype_f32_r, static_cast<int>(M),
                y_fp32, rocblas_datatype_f32_r, static_cast<int>(M),
                rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0), "rocblas_gemm_ex(BF16)");
        }
    }

    // Executes row-major Y_fp32[N, M] = X[N, K] @ W[M, K]^T (+ optional bias).
    // Supports native BF16 (via BF16->FP32 WMMA), F32 (via SGEMM), and tiled dequant for F16/Q8_0.
    // x_is_bf16 specifies whether x_ptr points to BF16 (uint16_t) or FP32 (float).
    // If x_is_bf16 and W is not BF16, caller passes FP32 x_ptr; if !x_is_bf16 and W is BF16,
    // caller provides a disjoint bf16_scratch buffer (or uses x_is_bf16=true directly).
    void run_linear(const WeightSlot& w,
                    const WeightSlot& bias,
                    const void* x_ptr,
                    bool x_is_bf16,
                    float* y_fp32,
                    uint32_t N,
                    uint16_t* bf16_conv_buf,
                    bool allow_timing,
                    hipStream_t stream) {
        const uint32_t M = w.rows;
        const uint32_t K = w.cols;
        const float alpha = 1.0f;
        const float beta = 0.0f;

        if (w.dtype == kGgmlBF16) {
            const uint16_t* x_bf16 = nullptr;
            if (x_is_bf16) {
                x_bf16 = static_cast<const uint16_t*>(x_ptr);
            } else {
                if (!bf16_conv_buf) fail("missing BF16 conversion buffer for BF16 linear");
                vision_gpu::cast_fp32_to_bf16(static_cast<const float*>(x_ptr), bf16_conv_buf,
                                              size_t(N) * K, stream);
                x_bf16 = bf16_conv_buf;
            }
            run_bf16_gemm(weight_ptr<uint16_t>(w), x_bf16, y_fp32, M, N, K, allow_timing, stream);
        } else if (w.dtype == kGgmlF32) {
            if (x_is_bf16) fail("internal error: F32 linear requires FP32 input");
            blas_check(rocblas_sgemm(
                blas_,
                rocblas_operation_transpose, rocblas_operation_none,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                &alpha,
                weight_ptr<float>(w), static_cast<int>(K),
                static_cast<const float*>(x_ptr), static_cast<int>(K),
                &beta,
                y_fp32, static_cast<int>(M)), "rocblas_sgemm(F32)");
        } else if (w.dtype == kGgmlF16 || w.dtype == kGgmlQ8_0) {
            if (x_is_bf16) fail("internal error: F16/Q8_0 linear requires FP32 input");
            float* deq = scratch_ptr<float>(plan_.scratch.dequant_fp32_off);
            const size_t max_rows = plan_.scratch.dequant_fp32_elems / K;
            if (max_rows == 0) fail("dequant buffer too small for K=" + std::to_string(K));
            const auto* w_bytes = weight_ptr<unsigned char>(w);
            for (uint32_t m0 = 0; m0 < M; m0 += static_cast<uint32_t>(max_rows)) {
                const uint32_t m_len = static_cast<uint32_t>(
                    std::min<size_t>(max_rows, M - m0));
                if (w.dtype == kGgmlF16) {
                    const auto* src16 = reinterpret_cast<const uint16_t*>(w_bytes) + size_t(m0) * K;
                    vision_gpu::cast_f16_to_fp32(src16, deq, size_t(m_len) * K, stream);
                } else {
                    const size_t row_bytes = (size_t(K) / 32) * 34;
                    vision_gpu::dequant_q8_0_to_fp32(w_bytes + size_t(m0) * row_bytes, deq,
                                                     size_t(m_len) * K, stream);
                }
                blas_check(rocblas_sgemm(
                    blas_,
                    rocblas_operation_transpose, rocblas_operation_none,
                    static_cast<int>(m_len), static_cast<int>(N), static_cast<int>(K),
                    &alpha,
                    deq, static_cast<int>(K),
                    static_cast<const float*>(x_ptr), static_cast<int>(K),
                    &beta,
                    y_fp32 + m0, static_cast<int>(M)), "rocblas_sgemm(dequant)");
            }
        } else {
            fail("unsupported weight dtype in run_linear");
        }

        if (bias.present) {
            vision_gpu::add_bias_rows(y_fp32, weight_ptr<float>(bias), N, M, stream);
        }
    }

    uint32_t encode_images_qwen4(std::span<const PatchInput> inputs,
                                 hipStream_t stream,
                                 float* out_embeddings,
                                 bool out_is_device,
                                 std::vector<uint32_t>* out_soft_offsets,
                                 std::vector<uint32_t>* out_soft_counts) {
        const auto& cfg = plan_.cfg;
        const auto& sc = plan_.scratch;

        if (inputs.empty() || !out_embeddings) {
            fail("empty inputs or null out_embeddings");
        }
        const size_t B = inputs.size();
        std::vector<uint32_t> patch_offsets(B);
        std::vector<uint32_t> soft_offsets(B);
        std::vector<uint32_t> soft_counts(B);
        uint32_t total_patches = 0;
        uint32_t total_soft = 0;
        for (size_t b = 0; b < B; ++b) {
            const auto& input = inputs[b];
            if (!input.patches) {
                fail("null input.patches in batch");
            }
            if (input.grid_w == 0 || input.grid_h == 0) {
                fail("grid_w and grid_h must be positive");
            }
            if ((input.grid_w % cfg.pooling_kernel_size) != 0 ||
                (input.grid_h % cfg.pooling_kernel_size) != 0) {
                fail("grid_w and grid_h must be divisible by spatial_merge_size");
            }
            const uint64_t expected_patches = uint64_t(input.grid_w) * input.grid_h;
            if (expected_patches != input.patch_count || input.patch_count == 0) {
                fail("patch_count must equal grid_w * grid_h");
            }
            if ((input.pos_x == nullptr) != (input.pos_y == nullptr)) {
                fail("pos_x and pos_y must either both be provided or both be null");
            }
            const uint32_t n_soft_b = (input.grid_w / cfg.pooling_kernel_size) *
                                      (input.grid_h / cfg.pooling_kernel_size);
            if (uint64_t(total_patches) + input.patch_count > sc.max_patches) {
                fail("batch patch_count " + std::to_string(uint64_t(total_patches) + input.patch_count) +
                     " exceeds static arena max_patches " + std::to_string(sc.max_patches));
            }
            if (uint64_t(total_soft) + n_soft_b > plan_.inspection.max_batch_soft_tokens) {
                fail("batch soft_tokens " + std::to_string(uint64_t(total_soft) + n_soft_b) +
                     " exceeds static arena max_batch_soft_tokens " +
                     std::to_string(plan_.inspection.max_batch_soft_tokens));
            }
            patch_offsets[b] = total_patches;
            soft_offsets[b] = total_soft;
            soft_counts[b] = n_soft_b;
            total_patches += input.patch_count;
            total_soft += n_soft_b;
        }

        constexpr bool allow_timing = false;
        const uint32_t S = total_patches;
        const uint32_t P = 3u * cfg.patch_size * cfg.patch_size;

        bool patches_contiguous = true;
        bool pos_contiguous = (inputs[0].pos_x != nullptr);
        for (size_t b = 0; b < B; ++b) {
            const auto& input = inputs[b];
            const uint32_t off = patch_offsets[b];
            if (b > 0) {
                if (input.patches != inputs[0].patches + size_t(off) * P) {
                    patches_contiguous = false;
                }
                if (pos_contiguous) {
                    if (!input.pos_x ||
                        input.pos_x != inputs[0].pos_x + off ||
                        input.pos_y != inputs[0].pos_y + off) {
                        pos_contiguous = false;
                    }
                }
            }
            if (input.pos_x) {
                for (uint32_t i = 0; i < input.patch_count; ++i) {
                    if (input.pos_x[i] < 0 || input.pos_y[i] < 0 ||
                        uint32_t(input.pos_x[i]) >= input.grid_w ||
                        uint32_t(input.pos_y[i]) >= input.grid_h) {
                        fail("Qwen4 patch coordinate out of image grid bounds");
                    }
                }
            } else {
                // Default 2x2 spatial-merge block order (ty, tx, dy, dx).
                const uint32_t sm = cfg.pooling_kernel_size;
                const uint32_t nx = input.grid_w / sm;
                const uint32_t ny = input.grid_h / sm;
                for (uint32_t ty = 0; ty < ny; ++ty) {
                    for (uint32_t tx = 0; tx < nx; ++tx) {
                        for (uint32_t dy = 0; dy < sm; ++dy) {
                            for (uint32_t dx = 0; dx < sm; ++dx) {
                                const uint32_t idx = off + ((ty * nx + tx) * sm + dy) * sm + dx;
                                host_pos_x_[idx] = static_cast<int32_t>(tx * sm + dx);
                                host_pos_y_[idx] = static_cast<int32_t>(ty * sm + dy);
                            }
                        }
                    }
                }
            }
        }

        int cur_dev = -1;
        hip_check(hipGetDevice(&cur_dev), "hipGetDevice");
        if (cur_dev != device_) fail("HIP device changed since VisionEncoder construction");

        blas_check(rocblas_set_stream(blas_, stream), "rocblas_set_stream");

        const uint32_t H = cfg.hidden_size;
        const uint32_t H4 = 4u * H;
        const uint32_t I = cfg.intermediate_size;
        const uint32_t D_proj = cfg.projection_dim;
        const uint32_t C_qkv = sc.qkv_chunk_size;
        const uint32_t C_mlp = sc.mlp_chunk_size;
        const uint32_t C_mm = sc.merger_chunk_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        float* x_fp32 = scratch_ptr<float>(sc.x_fp32_off);
        int32_t* d_pos_x = scratch_ptr<int32_t>(sc.pos_x_off);
        int32_t* d_pos_y = scratch_ptr<int32_t>(sc.pos_y_off);

        size_t ev_idx = 0;
        auto mark_ev = [&]() {
            if (profile_enabled_) {
                hip_check(hipEventRecord(prof_events_[ev_idx++], stream), "hipEventRecord profile");
            }
        };
        mark_ev(); // 0: start

        // Phase 0: Upload patches & 2D coordinates, pre-summed W_still SGEMM, bias + bilinear pos embed.
        float* patch_in = scratch_ptr<float>(sc.patch_in_fp32_off);
        if (patches_contiguous) {
            hip_check(hipMemcpyAsync(patch_in, inputs[0].patches, size_t(S) * P * sizeof(float),
                                     hipMemcpyHostToDevice, stream), "hipMemcpyAsync patches");
        } else {
            for (size_t b = 0; b < B; ++b) {
                hip_check(hipMemcpyAsync(patch_in + size_t(patch_offsets[b]) * P,
                                         inputs[b].patches,
                                         size_t(inputs[b].patch_count) * P * sizeof(float),
                                         hipMemcpyHostToDevice, stream), "hipMemcpyAsync patches[b]");
            }
        }
        if (pos_contiguous) {
            hip_check(hipMemcpyAsync(d_pos_x, inputs[0].pos_x, size_t(S) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream), "hipMemcpyAsync pos_x");
            hip_check(hipMemcpyAsync(d_pos_y, inputs[0].pos_y, size_t(S) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream), "hipMemcpyAsync pos_y");
        } else {
            for (size_t b = 0; b < B; ++b) {
                const uint32_t off = patch_offsets[b];
                const int32_t* px = inputs[b].pos_x ? inputs[b].pos_x : (host_pos_x_.data() + off);
                const int32_t* py = inputs[b].pos_y ? inputs[b].pos_y : (host_pos_y_.data() + off);
                hip_check(hipMemcpyAsync(d_pos_x + off, px, size_t(inputs[b].patch_count) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream), "hipMemcpyAsync pos_x[b]");
                hip_check(hipMemcpyAsync(d_pos_y + off, py, size_t(inputs[b].patch_count) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream), "hipMemcpyAsync pos_y[b]");
            }
        }

        // Per-image FP32 SGEMM with pre-summed W_still = W0 + W1 so every image uses the exact
        // standalone GEMM shape (batch-composition and batch-order bit-exact invariance, while
        // keeping W_still hot in L2/L3 across the batch).
        for (size_t b = 0; b < B; ++b) {
            const uint32_t off = patch_offsets[b];
            const uint32_t nb = inputs[b].patch_count;
            run_linear(plan_.patch_embd, WeightSlot{},
                       patch_in + size_t(off) * P, false,
                       x_fp32 + size_t(off) * H, nb,
                       nullptr, allow_timing, stream);
            vision_gpu::add_bias_and_bilinear_pos_embed_2d(
                x_fp32 + size_t(off) * H,
                weight_ptr<float>(plan_.patch_embd_bias),
                weight_ptr<float>(plan_.pos_embd),
                d_pos_x + off,
                d_pos_y + off,
                nb,
                inputs[b].grid_w,
                inputs[b].grid_h,
                H,
                cfg.position_embedding_size,
                stream);
        }
        mark_ev(); // 1: after Phase 0

        // Phase 1 & 2: 27 Pre-LN ViT Transformer layers
        uint16_t* q_bf16 = scratch_ptr<uint16_t>(sc.q_bf16_off);
        uint16_t* k_bf16 = scratch_ptr<uint16_t>(sc.k_bf16_off);
        uint16_t* v_bf16 = scratch_ptr<uint16_t>(sc.v_bf16_off);
        uint16_t* attn_ctx_bf16 = scratch_ptr<uint16_t>(sc.attn_ctx_bf16_off);
        void* qkv_h_chunk = scratch_ptr<void>(sc.qkv_h_chunk_off);
        float* qkv_tmp_chunk = scratch_ptr<float>(sc.qkv_tmp_chunk_off);
        float* out_h_chunk = scratch_ptr<float>(sc.out_h_chunk_off);
        float* out_tmp_chunk = scratch_ptr<float>(sc.out_tmp_chunk_off);

        void* mlp_norm = scratch_ptr<void>(sc.mlp_norm_off);
        float* mlp_up_fp32 = scratch_ptr<float>(sc.mlp_up_fp32_off);
        uint16_t* mlp_mid_bf16 = scratch_ptr<uint16_t>(sc.mlp_mid_bf16_off);

        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const auto& lp = plan_.layers[l];
            const float* w_ln1 = weight_ptr<float>(lp.ln1);
            const float* b_ln1 = weight_ptr<float>(lp.ln1_b);
            const float* b_qkv = weight_ptr<float>(lp.attn_qkv_b);
            const float* b_out = weight_ptr<float>(lp.attn_out_b);
            const float* w_ln2 = weight_ptr<float>(lp.ln2);
            const float* b_ln2 = weight_ptr<float>(lp.ln2_b);
            const float* b_up = weight_ptr<float>(lp.ffn_up_b);
            const float* b_down = weight_ptr<float>(lp.ffn_down_b);

            // --- Phase 1a: Per-image chunked Pre-LN + QKV + Bias/Vision-2D-RoPE -> BF16 ---
            // Execute per-image with standalone chunk lengths (keeping attn_qkv hot in L3 across B)
            // so hipBLASLt/rocBLAS split-K/tile selection never depends on partner images or order.
            const bool qkv_bf = (lp.attn_qkv.dtype == kGgmlBF16);
            for (size_t b = 0; b < B; ++b) {
                const uint32_t off = patch_offsets[b];
                const uint32_t nb = inputs[b].patch_count;
                for (uint32_t s0 = 0; s0 < nb; s0 += C_qkv) {
                    const uint32_t len = std::min<uint32_t>(C_qkv, nb - s0);
                    const uint32_t gs = off + s0;
                    const float* x_chunk = x_fp32 + size_t(gs) * H;
                    if (qkv_bf) {
                        vision_gpu::layer_norm_fp32_to_bf16(
                            x_chunk, w_ln1, b_ln1, static_cast<uint16_t*>(qkv_h_chunk),
                            len, H, cfg.norm_eps, stream);
                    } else {
                        vision_gpu::layer_norm_fp32(
                            x_chunk, w_ln1, b_ln1, static_cast<float*>(qkv_h_chunk),
                            len, H, cfg.norm_eps, stream);
                    }
                    run_linear(lp.attn_qkv, WeightSlot{}, qkv_h_chunk, qkv_bf, qkv_tmp_chunk, len,
                               nullptr, allow_timing, stream);
                    vision_gpu::qkv_bias_rope_vision2d_to_bf16(
                        qkv_tmp_chunk, b_qkv, d_pos_x + gs, d_pos_y + gs,
                        q_bf16 + size_t(gs) * H, k_bf16 + size_t(gs) * H, v_bf16 + size_t(gs) * H,
                        len, cfg.num_heads, cfg.head_dim, cfg.rope_theta, stream);
                }
            }
            mark_ev(); // after Phase 1a

            // --- Phase 1b: Per-image Bidirectional Self-Attention (D=72 WMMA with scale=1/sqrt(72)) ---
            for (size_t b = 0; b < B; ++b) {
                const size_t off_el = size_t(patch_offsets[b]) * H;
                vision_gpu::vit_tiled_attention_bf16(
                    q_bf16 + off_el, k_bf16 + off_el, v_bf16 + off_el, attn_ctx_bf16 + off_el, nullptr,
                    inputs[b].patch_count, cfg.num_heads, cfg.head_dim, attn_scale, stream);
            }
            mark_ev(); // after Phase 1b

            // --- Phase 1c: Per-image Attention Output Projection + Bias + FP32 Residual ---
            for (size_t b = 0; b < B; ++b) {
                const uint32_t off = patch_offsets[b];
                const uint32_t nb = inputs[b].patch_count;
                if (lp.attn_out.dtype == kGgmlBF16) {
                    run_linear(lp.attn_out, WeightSlot{},
                               attn_ctx_bf16 + size_t(off) * H, true, out_h_chunk, nb,
                               nullptr, allow_timing, stream);
                    vision_gpu::bias_residual_add_fp32(
                        out_h_chunk, b_out, x_fp32 + size_t(off) * H, nb, H, stream);
                } else {
                    for (uint32_t s0 = 0; s0 < nb; s0 += C_mlp) {
                        const uint32_t len = std::min<uint32_t>(C_mlp, nb - s0);
                        const uint32_t gs = off + s0;
                        const uint16_t* ctx_chunk = attn_ctx_bf16 + size_t(gs) * H;
                        vision_gpu::cast_bf16_to_fp32(ctx_chunk, out_h_chunk, size_t(len) * H, stream);
                        run_linear(lp.attn_out, WeightSlot{}, out_h_chunk, false, out_tmp_chunk, len,
                                   nullptr, allow_timing, stream);
                        vision_gpu::bias_residual_add_fp32(
                            out_tmp_chunk, b_out, x_fp32 + size_t(gs) * H, len, H, stream);
                    }
                }
            }
            mark_ev(); // after Phase 1c

            // --- Phase 2: Per-image chunked Pre-LN + Plain GELU-Tanh MLP + Bias + FP32 Residual ---
            const bool up_bf = (lp.ffn_up.dtype == kGgmlBF16);
            const bool down_bf = (lp.ffn_down.dtype == kGgmlBF16);
            for (size_t b = 0; b < B; ++b) {
                const uint32_t off = patch_offsets[b];
                const uint32_t nb = inputs[b].patch_count;
                for (uint32_t s0 = 0; s0 < nb; s0 += C_mlp) {
                    const uint32_t len = std::min<uint32_t>(C_mlp, nb - s0);
                    float* x_chunk = x_fp32 + size_t(off + s0) * H;
                    if (up_bf) {
                        vision_gpu::layer_norm_fp32_to_bf16(
                            x_chunk, w_ln2, b_ln2, static_cast<uint16_t*>(mlp_norm),
                            len, H, cfg.norm_eps, stream);
                    } else {
                        vision_gpu::layer_norm_fp32(
                            x_chunk, w_ln2, b_ln2, static_cast<float*>(mlp_norm),
                            len, H, cfg.norm_eps, stream);
                    }
                    run_linear(lp.ffn_up, WeightSlot{}, mlp_norm, up_bf, mlp_up_fp32, len,
                               nullptr, allow_timing, stream);

                    float* down_fp32 = static_cast<float*>(mlp_norm);
                    if (down_bf) {
                        vision_gpu::bias_gelu_fp32_to_bf16(
                            mlp_up_fp32, b_up, mlp_mid_bf16, len, I,
                            vision_gpu::GeluMode::tanh_approx, stream);
                        run_linear(lp.ffn_down, WeightSlot{}, mlp_mid_bf16, true, down_fp32, len,
                                   nullptr, allow_timing, stream);
                    } else {
                        vision_gpu::bias_gelu_fp32(
                            mlp_up_fp32, b_up, mlp_up_fp32, len, I,
                            vision_gpu::GeluMode::tanh_approx, stream);
                        run_linear(lp.ffn_down, WeightSlot{}, mlp_up_fp32, false, down_fp32, len,
                                   nullptr, allow_timing, stream);
                    }
                    vision_gpu::bias_residual_add_fp32(down_fp32, b_down, x_chunk, len, H, stream);
                }
            }
            mark_ev(); // after Phase 2
        }

        // Phase 3: Chunked qwen3vl_merger (post_ln -> 2x2 zero-copy view -> mm.0 -> exact erf GELU -> mm.2 + bias)
        const uint32_t n_soft = total_soft;
        float* proj_dst = out_is_device ? out_embeddings : scratch_ptr<float>(sc.proj_out_fp32_off);
        void* merger_in = scratch_ptr<void>(sc.merger_in_off);
        float* merger_mid_fp32 = scratch_ptr<float>(sc.merger_mid_fp32_off);
        uint16_t* merger_mid_bf16 = scratch_ptr<uint16_t>(sc.merger_mid_bf16_off);
        const float* w_post_ln = weight_ptr<float>(plan_.post_ln);
        const float* b_post_ln = weight_ptr<float>(plan_.post_ln_b);
        const float* b_mm0 = weight_ptr<float>(plan_.mm_0_b);
        const bool mm0_bf = (plan_.mm_0.dtype == kGgmlBF16);
        const bool mm2_bf = (plan_.mm_2.dtype == kGgmlBF16);

        for (size_t b = 0; b < B; ++b) {
            const uint32_t soff = soft_offsets[b];
            const uint32_t nb_soft = soft_counts[b];
            for (uint32_t c0 = 0; c0 < nb_soft; c0 += C_mm) {
                const uint32_t len = std::min<uint32_t>(C_mm, nb_soft - c0);
                const uint32_t gc = soff + c0;
                const float* x_chunk = x_fp32 + size_t(gc) * H4;
                if (mm0_bf) {
                    vision_gpu::layer_norm_fp32_to_bf16(
                        x_chunk, w_post_ln, b_post_ln, static_cast<uint16_t*>(merger_in),
                        len * 4u, H, cfg.norm_eps, stream);
                } else {
                    vision_gpu::layer_norm_fp32(
                        x_chunk, w_post_ln, b_post_ln, static_cast<float*>(merger_in),
                        len * 4u, H, cfg.norm_eps, stream);
                }
                run_linear(plan_.mm_0, WeightSlot{}, merger_in, mm0_bf, merger_mid_fp32, len,
                           nullptr, allow_timing, stream);
                // Spec Fix #1: Qwen4 patch merger uses exact erf GELU (nn.GELU()), not tanh approx!
                float* out_chunk = proj_dst + size_t(gc) * D_proj;
                if (mm2_bf) {
                    vision_gpu::bias_gelu_fp32_to_bf16(
                        merger_mid_fp32, b_mm0, merger_mid_bf16, len, H4,
                        vision_gpu::GeluMode::exact_erf, stream);
                    run_linear(plan_.mm_2, plan_.mm_2_b, merger_mid_bf16, true, out_chunk, len,
                               nullptr, allow_timing, stream);
                } else {
                    vision_gpu::bias_gelu_fp32(
                        merger_mid_fp32, b_mm0, merger_mid_fp32, len, H4,
                        vision_gpu::GeluMode::exact_erf, stream);
                    run_linear(plan_.mm_2, plan_.mm_2_b, merger_mid_fp32, false, out_chunk, len,
                               nullptr, allow_timing, stream);
                }
            }
        }
        mark_ev(); // after Phase 3

        if (!out_is_device) {
            hip_check(hipMemcpyAsync(out_embeddings, proj_dst,
                                     size_t(n_soft) * D_proj * sizeof(float),
                                     hipMemcpyDeviceToHost, stream),
                      "hipMemcpyAsync vision output");
            mark_ev(); // after D2H
            hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize vision output");
        } else if (profile_enabled_) {
            mark_ev(); // dummy D2H
            hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize vision profile");
        }

        if (profile_enabled_) {
            auto dt = [&](size_t a, size_t b) {
                float ms = 0.0f;
                hip_check(hipEventElapsedTime(&ms, prof_events_[a], prof_events_[b]), "hipEventElapsedTime");
                return double(ms);
            };
            const double p0 = dt(0, 1);
            double p1a = 0.0, p1b = 0.0, p1c = 0.0, p2 = 0.0;
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const size_t base = 1 + size_t(l) * 4;
                p1a += dt(base, base + 1);
                p1b += dt(base + 1, base + 2);
                p1c += dt(base + 2, base + 3);
                p2 += dt(base + 3, base + 4);
            }
            const size_t p3_start = 1 + size_t(cfg.num_layers) * 4;
            const double p3 = dt(p3_start, p3_start + 1);
            const double d2h = dt(p3_start + 1, p3_start + 2);
            const double total = dt(0, p3_start + 2);
            std::cerr << "[qwen4-vision-profile] S=" << S << " N_soft=" << n_soft
                      << std::fixed << std::setprecision(3)
                      << " total=" << total << "ms"
                      << " p0=" << p0 << "ms"
                      << " p1a_qkv=" << p1a << "ms"
                      << " p1b_attn=" << p1b << "ms"
                      << " p1c_out=" << p1c << "ms"
                      << " p2_mlp=" << p2 << "ms"
                      << " p3_merger=" << p3 << "ms"
                      << " d2h=" << d2h << "ms\n";
        }
        if (out_soft_offsets) *out_soft_offsets = std::move(soft_offsets);
        if (out_soft_counts) *out_soft_counts = std::move(soft_counts);
        return n_soft;
    }

    uint32_t encode_images(std::span<const PatchInput> inputs,
                           hipStream_t stream,
                           float* out_embeddings,
                           bool out_is_device,
                           std::vector<uint32_t>* out_soft_offsets,
                           std::vector<uint32_t>* out_soft_counts) {
        if (!weight_arena_ || !scratch_arena_) {
            fail("VisionEncoder (dynamic) GPU arena is not mounted; call mount_gpu() first");
        }
        if (mode_ == VisionMode::dynamic && stream != mounted_stream_) {
            fail("VisionEncoder (dynamic) encode must use the mount stream");
        }
        if (plan_.cfg.arch == VisionArch::qwen3vl_merger) {
            return encode_images_qwen4(inputs, stream, out_embeddings, out_is_device,
                                       out_soft_offsets, out_soft_counts);
        }
        const auto& cfg = plan_.cfg;
        const auto& sc = plan_.scratch;

        if (inputs.empty() || !out_embeddings) {
            fail("empty inputs or null out_embeddings");
        }
        const size_t B = inputs.size();
        std::vector<uint32_t> patch_offsets(B);
        std::vector<uint32_t> soft_offsets(B);
        std::vector<uint32_t> soft_counts(B);
        uint32_t total_patches = 0;
        uint32_t total_soft = 0;
        for (size_t b = 0; b < B; ++b) {
            const auto& input = inputs[b];
            if (!input.patches) {
                fail("null input.patches in batch");
            }
            if (input.grid_w == 0 || input.grid_h == 0) {
                fail("grid_w and grid_h must be positive");
            }
            if ((input.grid_w % cfg.pooling_kernel_size) != 0 ||
                (input.grid_h % cfg.pooling_kernel_size) != 0) {
                fail("grid_w and grid_h must be divisible by pooling_kernel_size");
            }
            const uint64_t expected_patches = uint64_t(input.grid_w) * input.grid_h;
            if (expected_patches != input.patch_count || input.patch_count == 0) {
                fail("patch_count must equal grid_w * grid_h");
            }
            if ((input.pos_x == nullptr) != (input.pos_y == nullptr)) {
                fail("pos_x and pos_y must either both be provided or both be null");
            }
            const uint32_t n_soft_b = (input.grid_w / cfg.pooling_kernel_size) *
                                      (input.grid_h / cfg.pooling_kernel_size);
            if (uint64_t(total_patches) + input.patch_count > sc.max_patches) {
                fail("batch patch_count " + std::to_string(uint64_t(total_patches) + input.patch_count) +
                     " exceeds static arena max_patches " + std::to_string(sc.max_patches));
            }
            if (uint64_t(total_soft) + n_soft_b > plan_.inspection.max_batch_soft_tokens) {
                fail("batch soft_tokens " + std::to_string(uint64_t(total_soft) + n_soft_b) +
                     " exceeds static arena max_batch_soft_tokens " +
                     std::to_string(plan_.inspection.max_batch_soft_tokens));
            }
            patch_offsets[b] = total_patches;
            soft_offsets[b] = total_soft;
            soft_counts[b] = n_soft_b;
            total_patches += input.patch_count;
            total_soft += n_soft_b;
        }

        // All canonical BF16 GEMM shapes are pre-tuned in the constructor; never time or sync
        // inside encode_images() (neither for out_is_device=true nor out_is_device=false).
        constexpr bool allow_timing = false;
        const uint32_t S = total_patches;
        const uint32_t P = 3u * cfg.patch_size * cfg.patch_size;

        bool patches_contiguous = true;
        bool pos_contiguous = (inputs[0].pos_x != nullptr);
        for (size_t b = 0; b < B; ++b) {
            const auto& input = inputs[b];
            const uint32_t off = patch_offsets[b];
            if (b > 0) {
                if (input.patches != inputs[0].patches + size_t(off) * P) {
                    patches_contiguous = false;
                }
                if (pos_contiguous) {
                    if (!input.pos_x ||
                        input.pos_x != inputs[0].pos_x + off ||
                        input.pos_y != inputs[0].pos_y + off) {
                        pos_contiguous = false;
                    }
                }
            }
            if (input.pos_x) {
                for (uint32_t i = 0; i < input.patch_count; ++i) {
                    if (input.pos_x[i] < 0 || input.pos_y[i] < 0 ||
                        uint32_t(input.pos_x[i]) >= cfg.position_embedding_size ||
                        uint32_t(input.pos_y[i]) >= cfg.position_embedding_size) {
                        fail("patch coordinate out of position embedding range");
                    }
                }
            } else {
                if (input.grid_w > cfg.position_embedding_size ||
                    input.grid_h > cfg.position_embedding_size) {
                    fail("grid dimensions exceed position_embedding_size");
                }
                for (uint32_t r = 0; r < input.grid_h; ++r) {
                    for (uint32_t c = 0; c < input.grid_w; ++c) {
                        const uint32_t idx = off + r * input.grid_w + c;
                        host_pos_x_[idx] = static_cast<int32_t>(c);
                        host_pos_y_[idx] = static_cast<int32_t>(r);
                    }
                }
            }
        }

        int cur_dev = -1;
        hip_check(hipGetDevice(&cur_dev), "hipGetDevice");
        if (cur_dev != device_) fail("HIP device changed since VisionEncoder construction");

        blas_check(rocblas_set_stream(blas_, stream), "rocblas_set_stream");

        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.intermediate_size;
        const uint32_t C_qkv = sc.qkv_chunk_size;
        const uint32_t C_mlp = sc.mlp_chunk_size;

        float* x_fp32 = scratch_ptr<float>(sc.x_fp32_off);
        int32_t* d_pos_x = scratch_ptr<int32_t>(sc.pos_x_off);
        int32_t* d_pos_y = scratch_ptr<int32_t>(sc.pos_y_off);

        // Phase 0: Upload patches & 2D coordinates, patch projection, add 2D positional embeddings.
        size_t ev_idx = 0;
        auto mark_ev = [&]() {
            if (profile_enabled_) {
                hip_check(hipEventRecord(prof_events_[ev_idx++], stream), "hipEventRecord profile");
            }
        };
        mark_ev(); // 0: start

        float* patch_in = scratch_ptr<float>(sc.patch_in_fp32_off);
        if (patches_contiguous) {
            hip_check(hipMemcpyAsync(patch_in, inputs[0].patches, size_t(S) * P * sizeof(float),
                                     hipMemcpyHostToDevice, stream), "hipMemcpyAsync patches");
        } else {
            for (size_t b = 0; b < B; ++b) {
                hip_check(hipMemcpyAsync(patch_in + size_t(patch_offsets[b]) * P,
                                         inputs[b].patches,
                                         size_t(inputs[b].patch_count) * P * sizeof(float),
                                         hipMemcpyHostToDevice, stream), "hipMemcpyAsync patches[b]");
            }
        }
        if (pos_contiguous) {
            hip_check(hipMemcpyAsync(d_pos_x, inputs[0].pos_x, size_t(S) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream), "hipMemcpyAsync pos_x");
            hip_check(hipMemcpyAsync(d_pos_y, inputs[0].pos_y, size_t(S) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream), "hipMemcpyAsync pos_y");
        } else {
            for (size_t b = 0; b < B; ++b) {
                const uint32_t off = patch_offsets[b];
                const int32_t* px = inputs[b].pos_x ? inputs[b].pos_x : (host_pos_x_.data() + off);
                const int32_t* py = inputs[b].pos_y ? inputs[b].pos_y : (host_pos_y_.data() + off);
                hip_check(hipMemcpyAsync(d_pos_x + off, px, size_t(inputs[b].patch_count) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream), "hipMemcpyAsync pos_x[b]");
                hip_check(hipMemcpyAsync(d_pos_y + off, py, size_t(inputs[b].patch_count) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream), "hipMemcpyAsync pos_y[b]");
            }
        }

        // Patch embedding: if BF16 weight, convert patch_in in chunks into unused tail or use FP32.
        if (plan_.patch_embd.dtype == kGgmlBF16) {
            // Convert in-place via chunked scratch? Easier: convert chunk-by-chunk using x_fp32? No,
            // x_fp32 is output! We can cast patch_in[s0..s0+len] into x_fp32? No, x_fp32 is written.
            // Use qkv_h_chunk_off? That aliases patch_in! So cast into pos_embd? No!
            // Instead, run patch_embd per chunk into x_fp32 by converting to BF16 inside x_fp32's
            // tail? Even simpler: patch_in is at union_base; when patch_embd is BF16, dequant
            // W_patch (only 1152*768*4 = 3.38 MiB) OR cast patch_in? Wait: for small S, union size
            // is >= patch_in. Let's handle BF16 patch_embd cleanly via chunked BF16 cast into
            // x_fp32? No, x_fp32[s0..] is being written! Wait: during Phase 0, x_fp32[s0..S] is
            // dead BEFORE it is written, OR better: cast patch_in[s0..s0+len] to BF16 right inside
            // patch_in_bf16? No, don't alias read/write across blocks. Instead cast patch_in[s0]
            // (len <= C) into the SECOND half of x_fp32 when S > 1, or for any S: we can simply
            // check if patch_embd is BF16 and run a tiny loop using rocblas_gemm_ex? Wait: if we
            // just add BF16 patch_embd to has_dequant_weights? Let's check: 1152*768 = 884,736 <
            // kDequantFp32Elems (2,479,104) -> dequant BF16 W_patch to FP32 in dequant_fp32_off!
            // Even cleaner: cast BF16 patch_embd to FP32 at upload? Wait: let's check if
            // patch_embd is BF16 in build_plan: if patch_embd.dtype == kGgmlBF16, we can convert
            // patch_embd to FP32 into dequant buffer OR mark has_dequant_weights = true!
            // Here we handle it cleanly via BF16->FP32 cast into dequant buffer if available, or
            // fail-safe. (Note: we mark plan.has_dequant_weights = true if patch_embd is BF16 too!)
            float* deq = scratch_ptr<float>(sc.dequant_fp32_off);
            const size_t max_rows = sc.dequant_fp32_elems / P;
            const uint16_t* w16 = weight_ptr<uint16_t>(plan_.patch_embd);
            const float alpha = 1.0f, beta = 0.0f;
            for (uint32_t m0 = 0; m0 < H; m0 += static_cast<uint32_t>(max_rows)) {
                const uint32_t m_len = static_cast<uint32_t>(std::min<size_t>(max_rows, H - m0));
                vision_gpu::cast_bf16_to_fp32(w16 + size_t(m0) * P, deq, size_t(m_len) * P, stream);
                blas_check(rocblas_sgemm(
                    blas_, rocblas_operation_transpose, rocblas_operation_none,
                    static_cast<int>(m_len), static_cast<int>(S), static_cast<int>(P),
                    &alpha, deq, static_cast<int>(P), patch_in, static_cast<int>(P),
                    &beta, x_fp32 + m0, static_cast<int>(H)), "rocblas_sgemm(patch_bf16)");
            }
            if (plan_.patch_embd_bias.present) {
                vision_gpu::add_bias_rows(x_fp32, weight_ptr<float>(plan_.patch_embd_bias), S, H, stream);
            }
        } else {
            run_linear(plan_.patch_embd, plan_.patch_embd_bias, patch_in, false, x_fp32, S,
                       nullptr, allow_timing, stream);
        }

        const float* tbl_x = weight_ptr<float>(plan_.pos_embd);
        const float* tbl_y = tbl_x + size_t(cfg.position_embedding_size) * H;
        vision_gpu::add_pos_embed_2d(x_fp32, tbl_x, tbl_y, d_pos_x, d_pos_y,
                                     S, H, cfg.position_embedding_size, stream);
        mark_ev(); // 1: after Phase 0

        // Phase 1 & 2: 27 ViT Transformer layers
        uint16_t* q_bf16 = scratch_ptr<uint16_t>(sc.q_bf16_off);
        uint16_t* k_bf16 = scratch_ptr<uint16_t>(sc.k_bf16_off);
        uint16_t* v_bf16 = scratch_ptr<uint16_t>(sc.v_bf16_off);
        uint16_t* attn_ctx_bf16 = scratch_ptr<uint16_t>(sc.attn_ctx_bf16_off);
        void* qkv_h_chunk = scratch_ptr<void>(sc.qkv_h_chunk_off);
        float* qkv_tmp_chunk = scratch_ptr<float>(sc.qkv_tmp_chunk_off);
        float* qkv_unfused_tmp_chunk = scratch_ptr<float>(
            sc.union_base + align_up(mul_checked(mul_checked(C_qkv, H), sizeof(float))));
        float* out_h_chunk = scratch_ptr<float>(sc.out_h_chunk_off);
        float* out_tmp_chunk = scratch_ptr<float>(sc.out_tmp_chunk_off);

        void* mlp_norm = scratch_ptr<void>(sc.mlp_norm_off);
        float* mlp_gate_fp32 = scratch_ptr<float>(sc.mlp_gate_fp32_off);
        float* mlp_up_fp32 = scratch_ptr<float>(sc.mlp_up_fp32_off);
        uint16_t* mlp_mid_bf16 = scratch_ptr<uint16_t>(sc.mlp_mid_bf16_off);

        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const auto& lp = plan_.layers[l];
            const float* w_ln1 = weight_ptr<float>(lp.ln1);
            const float* w_qn = weight_ptr<float>(lp.attn_q_norm);
            const float* w_kn = weight_ptr<float>(lp.attn_k_norm);
            const float* w_attn_post = weight_ptr<float>(lp.attn_post_norm);
            const float* w_ln2 = weight_ptr<float>(lp.ln2);
            const float* w_ffn_post = weight_ptr<float>(lp.ffn_post_norm);

            // --- Phase 1a: Chunked Pre-Attn RMSNorm + Q/K/V projections + QK-Norm/2D-RoPE + V-Norm ---
            if (lp.can_fuse_qkv) {
                const uint16_t* w_qkv = weight_ptr<uint16_t>(lp.attn_q);
                for (uint32_t s0 = 0; s0 < S; s0 += C_qkv) {
                    const uint32_t len = std::min<uint32_t>(C_qkv, S - s0);
                    const float* x_chunk = x_fp32 + size_t(s0) * H;
                    uint16_t* h_bf16 = static_cast<uint16_t*>(qkv_h_chunk);
                    vision_gpu::rms_norm_fp32_to_bf16(x_chunk, w_ln1, h_bf16, len, H, cfg.norm_eps, stream);
                    run_bf16_gemm(w_qkv, h_bf16, qkv_tmp_chunk, 3u * H, len, H, allow_timing, stream);
                    vision_gpu::qkv_norm_rope2d_to_bf16(
                        qkv_tmp_chunk, w_qn, w_kn, d_pos_x + s0, d_pos_y + s0,
                        q_bf16 + size_t(s0) * H, k_bf16 + size_t(s0) * H, v_bf16 + size_t(s0) * H,
                        len, cfg.num_heads, cfg.head_dim, cfg.norm_eps, cfg.rope_theta, stream);
                }
            } else {
                const bool q_bf = (lp.attn_q.dtype == kGgmlBF16);
                const bool k_bf = (lp.attn_k.dtype == kGgmlBF16);
                const bool v_bf = (lp.attn_v.dtype == kGgmlBF16);
                const bool qkv_same = (q_bf == k_bf) && (k_bf == v_bf);
                for (uint32_t s0 = 0; s0 < S; s0 += C_qkv) {
                    const uint32_t len = std::min<uint32_t>(C_qkv, S - s0);
                    const float* x_chunk = x_fp32 + size_t(s0) * H;
                    auto prep_ln1 = [&](bool want_bf16) {
                        if (want_bf16) {
                            vision_gpu::rms_norm_fp32_to_bf16(
                                x_chunk, w_ln1, static_cast<uint16_t*>(qkv_h_chunk),
                                len, H, cfg.norm_eps, stream);
                        } else {
                            vision_gpu::rms_norm_fp32(
                                x_chunk, w_ln1, static_cast<float*>(qkv_h_chunk),
                                len, H, cfg.norm_eps, stream);
                        }
                    };

                    if (qkv_same) prep_ln1(q_bf);

                    if (!qkv_same) prep_ln1(q_bf);
                    run_linear(lp.attn_q, lp.attn_q_b, qkv_h_chunk, q_bf, qkv_unfused_tmp_chunk, len,
                               nullptr, allow_timing, stream);
                    vision_gpu::qk_norm_rope2d_to_bf16(
                        qkv_unfused_tmp_chunk, w_qn, d_pos_x + s0, d_pos_y + s0, q_bf16 + size_t(s0) * H,
                        len, cfg.num_heads, cfg.head_dim, cfg.norm_eps, cfg.rope_theta, stream);

                    if (!qkv_same) prep_ln1(k_bf);
                    run_linear(lp.attn_k, lp.attn_k_b, qkv_h_chunk, k_bf, qkv_unfused_tmp_chunk, len,
                               nullptr, allow_timing, stream);
                    vision_gpu::qk_norm_rope2d_to_bf16(
                        qkv_unfused_tmp_chunk, w_kn, d_pos_x + s0, d_pos_y + s0, k_bf16 + size_t(s0) * H,
                        len, cfg.num_heads, cfg.head_dim, cfg.norm_eps, cfg.rope_theta, stream);

                    if (!qkv_same) prep_ln1(v_bf);
                    run_linear(lp.attn_v, lp.attn_v_b, qkv_h_chunk, v_bf, qkv_unfused_tmp_chunk, len,
                               nullptr, allow_timing, stream);
                    vision_gpu::v_norm_noscale_to_bf16(
                        qkv_unfused_tmp_chunk, v_bf16 + size_t(s0) * H,
                        len, cfg.num_heads, cfg.head_dim, cfg.norm_eps, stream);
                }
            }
            mark_ev(); // after Phase 1a

            // --- Phase 1b: Tiled Online Bidirectional Self-Attention (per-image cu_seqlens isolation, scale = 1.0f) ---
            for (size_t b = 0; b < B; ++b) {
                const size_t off_el = size_t(patch_offsets[b]) * H;
                vision_gpu::vit_tiled_attention_bf16(
                    q_bf16 + off_el, k_bf16 + off_el, v_bf16 + off_el, attn_ctx_bf16 + off_el, nullptr,
                    inputs[b].patch_count, cfg.num_heads, cfg.head_dim, 1.0f, stream);
            }
            mark_ev(); // after Phase 1b

            // --- Phase 1c: Attention Output Projection + Post-RMSNorm + FP32 Residual ---
            // For BF16 attn_out, [qkv_base .. phase1_end) holds 3*S*H*2 = 6*S*H free bytes (Q/K/V are dead),
            // which strictly exceeds the full [S, H] FP32 output (4*S*H bytes) -> run full-S in one GEMM!
            if (lp.attn_out.dtype == kGgmlBF16) {
                float* out_full_fp32 = out_h_chunk; // starts at qkv_base, size >= 3 * S * H * 2 >= S * H * 4
                run_linear(lp.attn_out, lp.attn_out_b, attn_ctx_bf16, true, out_full_fp32, S,
                           nullptr, allow_timing, stream);
                vision_gpu::post_rmsnorm_residual_add(
                    out_full_fp32, w_attn_post, x_fp32, S, H, cfg.norm_eps, stream);
            } else {
                for (uint32_t s0 = 0; s0 < S; s0 += C_mlp) {
                    const uint32_t len = std::min<uint32_t>(C_mlp, S - s0);
                    const uint16_t* ctx_chunk = attn_ctx_bf16 + size_t(s0) * H;
                    vision_gpu::cast_bf16_to_fp32(ctx_chunk, out_h_chunk, size_t(len) * H, stream);
                    run_linear(lp.attn_out, lp.attn_out_b, out_h_chunk, false, out_tmp_chunk, len,
                               nullptr, allow_timing, stream);
                    vision_gpu::post_rmsnorm_residual_add(
                        out_tmp_chunk, w_attn_post, x_fp32 + size_t(s0) * H,
                        len, H, cfg.norm_eps, stream);
                }
            }
            mark_ev(); // after Phase 1c

            // --- Phase 2: Chunked Gated MLP (C_mlp <= 1024) + Post-RMSNorm + FP32 Residual ---
            if (lp.can_fuse_gate_up && lp.ffn_down.dtype == kGgmlBF16) {
                const uint16_t* w_gu = weight_ptr<uint16_t>(lp.ffn_gate);
                for (uint32_t s0 = 0; s0 < S; s0 += C_mlp) {
                    const uint32_t len = std::min<uint32_t>(C_mlp, S - s0);
                    float* x_chunk = x_fp32 + size_t(s0) * H;
                    uint16_t* norm_bf16 = static_cast<uint16_t*>(mlp_norm);
                    vision_gpu::rms_norm_fp32_to_bf16(x_chunk, w_ln2, norm_bf16, len, H, cfg.norm_eps, stream);
                    run_bf16_gemm(w_gu, norm_bf16, mlp_gate_fp32, 2u * I, len, H, allow_timing, stream);
                    vision_gpu::geglu_interleaved_fp32_to_bf16(mlp_gate_fp32, mlp_mid_bf16, len, I, stream);
                    float* down_fp32 = static_cast<float*>(mlp_norm);
                    run_linear(lp.ffn_down, lp.ffn_down_b, mlp_mid_bf16, true, down_fp32, len,
                               nullptr, allow_timing, stream);
                    vision_gpu::post_rmsnorm_residual_add(
                        down_fp32, w_ffn_post, x_chunk, len, H, cfg.norm_eps, stream);
                }
            } else {
                const bool gate_bf = (lp.ffn_gate.dtype == kGgmlBF16);
                const bool up_bf = (lp.ffn_up.dtype == kGgmlBF16);
                const bool gate_up_same = (gate_bf == up_bf);
                for (uint32_t s0 = 0; s0 < S; s0 += C_mlp) {
                    const uint32_t len = std::min<uint32_t>(C_mlp, S - s0);
                    float* x_chunk = x_fp32 + size_t(s0) * H;
                    auto prep_ln2 = [&](bool want_bf16) {
                        if (want_bf16) {
                            vision_gpu::rms_norm_fp32_to_bf16(
                                x_chunk, w_ln2, static_cast<uint16_t*>(mlp_norm),
                                len, H, cfg.norm_eps, stream);
                        } else {
                            vision_gpu::rms_norm_fp32(
                                x_chunk, w_ln2, static_cast<float*>(mlp_norm),
                                len, H, cfg.norm_eps, stream);
                        }
                    };

                    if (gate_up_same) prep_ln2(gate_bf);

                    // Gate & Up projections -> full FP32 before gelu_pytorch_tanh * up
                    if (!gate_up_same) prep_ln2(gate_bf);
                    run_linear(lp.ffn_gate, lp.ffn_gate_b, mlp_norm, gate_bf, mlp_gate_fp32, len,
                               nullptr, allow_timing, stream);
                    if (!gate_up_same) prep_ln2(up_bf);
                    run_linear(lp.ffn_up, lp.ffn_up_b, mlp_norm, up_bf, mlp_up_fp32, len,
                               nullptr, allow_timing, stream);

                    // Down projection: mlp_norm is dead; write FP32 down projection into mlp_norm (sized C * H * 4).
                    float* down_fp32 = static_cast<float*>(mlp_norm);
                    if (lp.ffn_down.dtype == kGgmlBF16) {
                        // Fused FP32 GeGLU -> BF16 directly into disjoint mlp_mid_bf16 (eliminates extra cast pass).
                        vision_gpu::geglu_fp32_to_bf16(mlp_gate_fp32, mlp_up_fp32, mlp_mid_bf16,
                                                       size_t(len) * I, stream);
                        run_linear(lp.ffn_down, lp.ffn_down_b, mlp_mid_bf16, true, down_fp32, len,
                                   nullptr, allow_timing, stream);
                    } else {
                        vision_gpu::geglu_inplace_fp32(mlp_gate_fp32, mlp_up_fp32, size_t(len) * I, stream);
                        run_linear(lp.ffn_down, lp.ffn_down_b, mlp_gate_fp32, false, down_fp32, len,
                                   nullptr, allow_timing, stream);
                    }
                    vision_gpu::post_rmsnorm_residual_add(
                        down_fp32, w_ffn_post, x_chunk, len, H, cfg.norm_eps, stream);
                }
            }
            mark_ev(); // after Phase 2
        }

        // Phase 3: Per-image 3x3 Spatial Pooling -> * sqrt(H) -> optional (h - std_bias) * std_scale
        //          -> scale-free RMSNorm -> Packed Multimodal Projector [total_soft, projection_dim] FP32
        const uint32_t n_soft = total_soft;

        float* pooled_fp32 = scratch_ptr<float>(sc.pooled_fp32_off);
        uint16_t* pooled_bf16 = scratch_ptr<uint16_t>(sc.pooled_bf16_off);
        float* proj_dst = out_is_device ? out_embeddings : scratch_ptr<float>(sc.proj_out_fp32_off);

        for (size_t b = 0; b < B; ++b) {
            vision_gpu::spatial_pool_and_std(
                x_fp32 + size_t(patch_offsets[b]) * H,
                weight_ptr<float>(plan_.std_bias),
                weight_ptr<float>(plan_.std_scale),
                pooled_fp32 + size_t(soft_offsets[b]) * H,
                inputs[b].grid_h, inputs[b].grid_w, H, cfg.pooling_kernel_size, stream);
        }

        if (plan_.mm_proj.dtype == kGgmlBF16) {
            vision_gpu::rms_norm_fp32_to_bf16(
                pooled_fp32, nullptr, pooled_bf16, n_soft, H, cfg.norm_eps, stream);
            run_linear(plan_.mm_proj, plan_.mm_proj_bias, pooled_bf16, true, proj_dst, n_soft,
                       nullptr, allow_timing, stream);
        } else {
            vision_gpu::rms_norm_fp32(
                pooled_fp32, nullptr, pooled_fp32, n_soft, H, cfg.norm_eps, stream);
            run_linear(plan_.mm_proj, plan_.mm_proj_bias, pooled_fp32, false, proj_dst, n_soft,
                       nullptr, allow_timing, stream);
        }
        mark_ev(); // after Phase 3

        if (!out_is_device) {
            hip_check(hipMemcpyAsync(out_embeddings, proj_dst,
                                     size_t(n_soft) * cfg.projection_dim * sizeof(float),
                                     hipMemcpyDeviceToHost, stream),
                      "hipMemcpyAsync vision output");
            mark_ev(); // after D2H
            hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize vision output");
        } else if (profile_enabled_) {
            mark_ev(); // dummy D2H
            hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize vision profile");
        }

        if (profile_enabled_) {
            auto dt = [&](size_t a, size_t b) {
                float ms = 0.0f;
                hip_check(hipEventElapsedTime(&ms, prof_events_[a], prof_events_[b]), "hipEventElapsedTime");
                return double(ms);
            };
            const double p0 = dt(0, 1);
            double p1a = 0.0, p1b = 0.0, p1c = 0.0, p2 = 0.0;
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const size_t base = 1 + size_t(l) * 4;
                p1a += dt(base, base + 1);
                p1b += dt(base + 1, base + 2);
                p1c += dt(base + 2, base + 3);
                p2 += dt(base + 3, base + 4);
            }
            const size_t p3_start = 1 + size_t(cfg.num_layers) * 4;
            const double p3 = dt(p3_start, p3_start + 1);
            const double d2h = dt(p3_start + 1, p3_start + 2);
            const double total = dt(0, p3_start + 2);
            std::cerr << "[vision-profile] S=" << S << " N_soft=" << n_soft
                      << std::fixed << std::setprecision(3)
                      << " total=" << total << "ms"
                      << " p0=" << p0 << "ms"
                      << " p1a_qkv=" << p1a << "ms"
                      << " p1b_attn=" << p1b << "ms"
                      << " p1c_out=" << p1c << "ms"
                      << " p2_mlp=" << p2 << "ms"
                      << " p3_proj=" << p3 << "ms"
                      << " d2h=" << d2h << "ms\n";
        }
        if (out_soft_offsets) *out_soft_offsets = std::move(soft_offsets);
        if (out_soft_counts) *out_soft_counts = std::move(soft_counts);
        return n_soft;
    }
};

VisionEncoder::VisionEncoder(const GgufReader& gguf, VisionOptions options)
    : impl_(std::make_shared<Impl>(gguf, options)) {}

VisionEncoder::VisionEncoder(const std::filesystem::path& mmproj_path, VisionOptions options) {
    // Open GgufReader in a tight scope so the file mmap is immediately unmapped once
    // weights are uploaded to GPU.
    GgufReader gguf(mmproj_path);
    impl_ = std::make_shared<Impl>(gguf, options);
}

VisionEncoder::~VisionEncoder() = default;
VisionEncoder::VisionEncoder(VisionEncoder&&) noexcept = default;
VisionEncoder& VisionEncoder::operator=(VisionEncoder&&) noexcept = default;

const VisionInspection& VisionEncoder::inspection() const noexcept {
    return impl_->plan_.inspection;
}

const VisionConfig& VisionEncoder::config() const noexcept {
    return impl_->plan_.cfg;
}

uint32_t VisionEncoder::encode_image(const PatchInput& input,
                                     hipStream_t stream,
                                     float* out_embeddings,
                                     bool out_is_device) {
    return impl_->encode_images(std::span<const PatchInput>(&input, 1), stream, out_embeddings,
                                out_is_device, nullptr, nullptr);
}

std::vector<float> VisionEncoder::encode_image_host(const PatchInput& input, hipStream_t stream) {
    return encode_images_host(std::span<const PatchInput>(&input, 1), stream, nullptr, nullptr);
}

const float* VisionEncoder::encode_image_device(const PatchInput& input,
                                                hipStream_t stream,
                                                uint32_t& out_soft_tokens) {
    if (!impl_->weight_arena_ || !impl_->scratch_arena_) {
        fail("VisionEncoder (dynamic) GPU arena is not mounted; call mount_gpu() first");
    }
    float* dst = impl_->scratch_ptr<float>(impl_->plan_.scratch.proj_out_fp32_off);
    out_soft_tokens = impl_->encode_images(std::span<const PatchInput>(&input, 1), stream, dst,
                                           /*out_is_device=*/true, nullptr, nullptr);
    return dst;
}

uint32_t VisionEncoder::encode_images(std::span<const PatchInput> inputs,
                                      hipStream_t stream,
                                      float* out_embeddings,
                                      bool out_is_device,
                                      std::vector<uint32_t>* out_soft_offsets,
                                      std::vector<uint32_t>* out_soft_counts) {
    return impl_->encode_images(inputs, stream, out_embeddings, out_is_device,
                                out_soft_offsets, out_soft_counts);
}

std::vector<float> VisionEncoder::encode_images_host(std::span<const PatchInput> inputs,
                                                     hipStream_t stream,
                                                     std::vector<uint32_t>* out_soft_offsets,
                                                     std::vector<uint32_t>* out_soft_counts) {
    const auto& cfg = impl_->plan_.cfg;
    if (inputs.empty()) fail("empty inputs in encode_images_host");
    uint64_t total_soft = 0;
    for (const auto& input : inputs) {
        if (input.grid_w == 0 || input.grid_h == 0 ||
            (input.grid_w % cfg.pooling_kernel_size) != 0 ||
            (input.grid_h % cfg.pooling_kernel_size) != 0) {
            fail("invalid grid dimensions in encode_images_host");
        }
        total_soft += uint64_t(input.grid_w / cfg.pooling_kernel_size) *
                      uint64_t(input.grid_h / cfg.pooling_kernel_size);
    }
    std::vector<float> out(size_t(total_soft) * cfg.projection_dim);
    (void)impl_->encode_images(inputs, stream, out.data(), /*out_is_device=*/false,
                               out_soft_offsets, out_soft_counts);
    return out;
}

const float* VisionEncoder::encode_images_device(std::span<const PatchInput> inputs,
                                                 hipStream_t stream,
                                                 std::vector<uint32_t>& out_soft_offsets,
                                                 std::vector<uint32_t>& out_soft_counts) {
    if (!impl_->weight_arena_ || !impl_->scratch_arena_) {
        fail("VisionEncoder (dynamic) GPU arena is not mounted; call mount_gpu() first");
    }
    float* dst = impl_->scratch_ptr<float>(impl_->plan_.scratch.proj_out_fp32_off);
    (void)impl_->encode_images(inputs, stream, dst, /*out_is_device=*/true,
                               &out_soft_offsets, &out_soft_counts);
    return dst;
}

uint64_t VisionEncoder::encode_alloc_count() const noexcept {
    return impl_->encode_alloc_count_;
}

VisionMode VisionEncoder::mode() const noexcept {
    return impl_->mode_;
}

bool VisionEncoder::is_gpu_mounted() const noexcept {
    return impl_->gpu_mounted_.load(std::memory_order_acquire);
}

size_t VisionEncoder::dynamic_arena_bytes() const noexcept {
    return impl_->dynamic_arena_bytes_;
}

VisionEncoder::DynamicStats VisionEncoder::dynamic_stats() const noexcept {
    DynamicStats s{};
    s.dynamic = (impl_->mode_ == VisionMode::dynamic);
    s.host_pinned = impl_->host_weight_pinned_;
    s.gpu_mounted = impl_->gpu_mounted_.load(std::memory_order_acquire);
    s.host_weight_bytes = s.dynamic ? impl_->plan_.inspection.weight_bytes : 0u;
    s.arena_bytes = impl_->dynamic_arena_bytes_;
    std::lock_guard<std::mutex> lk(impl_->dyn_mu_);
    s.mounts = impl_->dynamic_mounts_;
    s.last_upload_ms = impl_->last_upload_ms_;
    s.total_upload_ms = impl_->total_upload_ms_;
    return s;
}

void VisionEncoder::mount_gpu(void* external_arena, size_t external_bytes, hipStream_t stream) {
    impl_->mount_gpu(external_arena, external_bytes, stream);
}

void VisionEncoder::unmount_gpu(hipStream_t stream) noexcept {
    impl_->unmount_gpu(stream);
}

ScopedVisionMount::ScopedVisionMount(VisionEncoder& enc, void* external_arena,
                                     size_t external_bytes, hipStream_t stream)
    : impl_(enc.is_dynamic() ? enc.impl_ : nullptr), stream_(stream) {
    if (impl_) {
        impl_->mount_gpu(external_arena, external_bytes, stream_);
    }
}

void ScopedVisionMount::reset() noexcept {
    if (impl_) {
        impl_->unmount_gpu(stream_);
    }
    impl_.reset();
    stream_ = nullptr;
}

} // namespace g4
