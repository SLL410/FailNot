#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace g4 {

enum class KvFormat : uint8_t {
    f16 = 0,
    f32 = 1,
    q8_0 = 2,
    q4_0 = 3,
};

// Shared device paged global KV cache geometry (64 tokens per physical page).
// Aligns with WMMA BN=64 tiles and keeps the device page table <= 64 KiB for
// 4 sessions x 262,144 tokens (4,096 pages/session).
constexpr uint32_t kKvPageTokens = 64;
constexpr uint32_t kKvPageShift = 6;
constexpr uint32_t kKvPageMask = kKvPageTokens - 1;

constexpr uint32_t kv_pages_for_tokens(uint32_t tokens) {
    return (tokens + kKvPageMask) >> kKvPageShift;
}

// Bytes per single (token, kv_head) vector of length `dim` (256 or 512).
// Both q8_0 and q4_0 store contiguous quantized elements followed by dim/32 FP16
// block scales, keeping every (token, kv_head) row 16-byte aligned:
//   q8_0: dim=256 -> 272 B (17*16), dim=512 -> 544 B (34*16)
//   q4_0: dim=256 -> 144 B ( 9*16), dim=512 -> 288 B (18*16)
constexpr size_t kv_head_row_bytes(KvFormat fmt, uint32_t dim) {
    switch (fmt) {
        case KvFormat::f32:  return size_t(dim) * 4;
        case KvFormat::f16:  return size_t(dim) * 2;
        case KvFormat::q8_0: return size_t(dim) + (size_t(dim) / 32) * 2;
        case KvFormat::q4_0: return (size_t(dim) / 2) + (size_t(dim) / 32) * 2;
    }
    return size_t(dim) * 2;
}

constexpr size_t kv_token_bytes(KvFormat fmt, uint32_t heads, uint32_t dim) {
    return size_t(heads) * kv_head_row_bytes(fmt, dim);
}

constexpr bool kv_is_quantized(KvFormat fmt) {
    return fmt == KvFormat::q8_0 || fmt == KvFormat::q4_0;
}

inline const char* kv_format_name(KvFormat fmt) {
    switch (fmt) {
        case KvFormat::f16:  return "f16";
        case KvFormat::f32:  return "f32";
        case KvFormat::q8_0: return "q8_0";
        case KvFormat::q4_0: return "q4_0";
    }
    return "f16";
}

inline bool parse_kv_format(std::string_view s, KvFormat& out) {
    if (s == "f16") { out = KvFormat::f16; return true; }
    if (s == "f32") { out = KvFormat::f32; return true; }
    if (s == "q8_0" || s == "q8") { out = KvFormat::q8_0; return true; }
    if (s == "q4_0" || s == "q4") { out = KvFormat::q4_0; return true; }
    return false;
}

} // namespace g4
