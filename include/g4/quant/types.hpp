#pragma once

// Shared multi-quantization type descriptors, GGML block layouts, and TensorRef.
// Block layouts and enum IDs verified against vendor/llama.cpp
// (ggml/include/ggml.h, ggml/src/ggml-common.h) at commit
// 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License).

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace g4::quant {

// Standard GGML tensor data type IDs for all 21 supported formats.
enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    BF16    = 30,
    MXFP4   = 39,
};

constexpr int kSupportedGgmlTypeCount = 21;

constexpr std::array<GgmlType, kSupportedGgmlTypeCount> kSupportedGgmlTypes = {{
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Q2_K,
    GgmlType::Q3_K,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ4_NL,
    GgmlType::IQ4_XS,
    GgmlType::MXFP4,
}};

struct GgmlTypeTraits {
    GgmlType dtype;
    const char* name;
    int block_elements;
    int block_bytes;
    bool is_k_quant;
    bool is_iq_quant;
};

constexpr bool is_supported_ggml_type(uint32_t raw) noexcept {
    switch (raw) {
        case 0: case 1: case 2: case 3: case 6: case 7: case 8:
        case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 20: case 21: case 22: case 23:
        case 30: case 39:
            return true;
        default:
            return false;
    }
}

constexpr GgmlTypeTraits ggml_type_traits(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:     return {t, "F32",      1,   4, false, false};
        case GgmlType::F16:     return {t, "F16",      1,   2, false, false};
        case GgmlType::BF16:    return {t, "BF16",     1,   2, false, false};
        case GgmlType::Q4_0:    return {t, "Q4_0",    32,  18, false, false};
        case GgmlType::Q4_1:    return {t, "Q4_1",    32,  20, false, false};
        case GgmlType::Q5_0:    return {t, "Q5_0",    32,  22, false, false};
        case GgmlType::Q5_1:    return {t, "Q5_1",    32,  24, false, false};
        case GgmlType::Q8_0:    return {t, "Q8_0",    32,  34, false, false};
        case GgmlType::Q2_K:    return {t, "Q2_K",   256,  84, true,  false};
        case GgmlType::Q3_K:    return {t, "Q3_K",   256, 110, true,  false};
        case GgmlType::Q4_K:    return {t, "Q4_K",   256, 144, true,  false};
        case GgmlType::Q5_K:    return {t, "Q5_K",   256, 176, true,  false};
        case GgmlType::Q6_K:    return {t, "Q6_K",   256, 210, true,  false};
        case GgmlType::IQ2_XXS: return {t, "IQ2_XXS",256,  66, false, true};
        case GgmlType::IQ2_XS:  return {t, "IQ2_XS", 256,  74, false, true};
        case GgmlType::IQ2_S:   return {t, "IQ2_S",  256,  82, false, true};
        case GgmlType::IQ3_XXS: return {t, "IQ3_XXS",256,  98, false, true};
        case GgmlType::IQ3_S:   return {t, "IQ3_S",  256, 110, false, true};
        case GgmlType::IQ4_NL:  return {t, "IQ4_NL",  32,  18, false, true};
        case GgmlType::IQ4_XS:  return {t, "IQ4_XS", 256, 136, false, true};
        case GgmlType::MXFP4:   return {t, "MXFP4",   32,  17, false, false};
        default:                return {t, "UNKNOWN",  0,   0, false, false};
    }
}

inline GgmlType ggml_type_from_u32(uint32_t raw) {
    if (!is_supported_ggml_type(raw)) {
        throw std::invalid_argument("g4::quant: unsupported GGML dtype id " + std::to_string(raw));
    }
    return static_cast<GgmlType>(raw);
}

constexpr const char* ggml_type_name(GgmlType t) noexcept {
    return ggml_type_traits(t).name;
}

constexpr int ggml_block_elements(GgmlType t) noexcept {
    return ggml_type_traits(t).block_elements;
}

constexpr int ggml_block_bytes(GgmlType t) noexcept {
    return ggml_type_traits(t).block_bytes;
}

constexpr size_t ggml_row_bytes(GgmlType t, int cols) noexcept {
    const auto tr = ggml_type_traits(t);
    if (tr.block_elements <= 0 || cols <= 0) return 0;
    return static_cast<size_t>(cols / tr.block_elements) * static_cast<size_t>(tr.block_bytes);
}

constexpr size_t ggml_expert_bytes(GgmlType t, int rows, int cols) noexcept {
    if (rows <= 0) return 0;
    return static_cast<size_t>(rows) * ggml_row_bytes(t, cols);
}

// Lightweight device/host view of a 2D weight matrix [rows, cols] or
// 3D stacked MoE expert weight tensor [experts, rows, cols].
// In GGML layout, cols (ne[0]) is the contiguous innermost dimension.
struct TensorRef {
    const void* ptr = nullptr;
    GgmlType dtype  = GgmlType::F32;
    int rows        = 0;
    int cols        = 0;
    int experts     = 1;
    bool is_soa     = false;

    constexpr size_t row_stride_bytes() const noexcept {
        return ggml_row_bytes(dtype, cols);
    }

    constexpr size_t expert_stride_bytes() const noexcept {
        return ggml_expert_bytes(dtype, rows, cols);
    }

    constexpr size_t total_bytes() const noexcept {
        return (experts > 0) ? static_cast<size_t>(experts) * expert_stride_bytes() : 0;
    }

    const uint8_t* expert_ptr(int expert_idx = 0) const noexcept {
        return static_cast<const uint8_t*>(ptr) +
               static_cast<size_t>(expert_idx) * expert_stride_bytes();
    }

    const uint8_t* row_ptr(int row_idx, int expert_idx = 0) const noexcept {
        return expert_ptr(expert_idx) + static_cast<size_t>(row_idx) * row_stride_bytes();
    }
};

inline void validate_tensor_ref(const TensorRef& t, const char* ctx) {
    if (!t.ptr) {
        throw std::invalid_argument(std::string(ctx) + ": null tensor pointer");
    }
    const auto tr = ggml_type_traits(t.dtype);
    if (tr.block_elements <= 0 || tr.block_bytes <= 0) {
        throw std::invalid_argument(std::string(ctx) + ": unsupported dtype");
    }
    if (t.rows <= 0 || t.cols <= 0 || t.experts <= 0) {
        throw std::invalid_argument(std::string(ctx) + ": non-positive tensor dimensions");
    }
    if ((t.cols % tr.block_elements) != 0) {
        throw std::invalid_argument(std::string(ctx) + ": cols (" + std::to_string(t.cols) +
                                    ") not divisible by block size (" +
                                    std::to_string(tr.block_elements) + ") for " + tr.name);
    }
}

// ============================================================================
// Exact GGML Block Structures (verified against ggml-common.h rev 054a1bab)
// Half fields use uint16_t raw IEEE-754 binary16 bits for C++/HIP ABI parity.
// ============================================================================

constexpr int kQk32 = 32;
constexpr int kQkK  = 256;
constexpr int kScaleSizeK = 12;

struct BlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size mismatch");

struct BlockQ4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ4_1) == 20, "BlockQ4_1 size mismatch");

struct BlockQ5_0 {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 size mismatch");

struct BlockQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24, "BlockQ5_1 size mismatch");

struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size mismatch");

// Activation quantization block for dp4a / sudot4 dot products.
struct BlockQ8_1 {
    uint16_t d; // delta (FP16)
    uint16_t s; // d * sum(qs[i]) (FP16)
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 size mismatch");

// High-precision LDS-resident activation block (avoids FP16 scale clamping/casts).
struct alignas(4) LdsQ8_1 {
    float  d;
    float  s;
    int8_t qs[32];
};
static_assert(sizeof(LdsQ8_1) == 40, "LdsQ8_1 size mismatch");

struct BlockMXFP4 {
    uint8_t e;      // E8M0 exponent
    uint8_t qs[16]; // packed E2M1 nibbles
};
static_assert(sizeof(BlockMXFP4) == 17, "BlockMXFP4 size mismatch");

struct BlockQ2_K {
    uint8_t  scales[16]; // 4-bit scale (lo) and 4-bit min (hi)
    uint8_t  qs[64];     // 2-bit quants
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(BlockQ2_K) == 84, "BlockQ2_K size mismatch");

struct BlockQ3_K {
    uint8_t  hmask[32]; // high bit
    uint8_t  qs[64];    // low 2 bits
    uint8_t  scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3_K) == 110, "BlockQ3_K size mismatch");

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size mismatch");

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K size mismatch");

struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size mismatch");

struct BlockIQ2_XXS {
    uint16_t d;
    uint16_t qs[32];
};
static_assert(sizeof(BlockIQ2_XXS) == 66, "BlockIQ2_XXS size mismatch");

struct BlockIQ2_XS {
    uint16_t d;
    uint16_t qs[32];
    uint8_t  scales[8];
};
static_assert(sizeof(BlockIQ2_XS) == 74, "BlockIQ2_XS size mismatch");

struct BlockIQ2_S {
    uint16_t d;
    uint8_t  qs[64]; // [0..31]: grid lo8, [32..63]: signs
    uint8_t  qh[8];
    uint8_t  scales[8];
};
static_assert(sizeof(BlockIQ2_S) == 82, "BlockIQ2_S size mismatch");

struct BlockIQ3_XXS {
    uint16_t d;
    uint8_t  qs[96]; // [0..63]: grid idx, [64..95]: scales + signs
};
static_assert(sizeof(BlockIQ3_XXS) == 98, "BlockIQ3_XXS size mismatch");

struct BlockIQ3_S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};
static_assert(sizeof(BlockIQ3_S) == 110, "BlockIQ3_S size mismatch");

struct BlockIQ4_NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL size mismatch");

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS size mismatch");

} // namespace g4::quant
