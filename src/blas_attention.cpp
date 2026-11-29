#include "g4/blas_attention.hpp"
#include "g4/blas_local_attention.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace g4::gpu {
namespace {
void config_valid(const BlasAttentionConfig& c) {
    if (c.max_queries < 1 || c.max_queries > 512 || c.tile_tokens < 256 ||
        c.tile_tokens > 8192 || c.tile_tokens % 256 || !c.blas_workspace_bytes ||
        c.blas_workspace_bytes % 256)
        throw std::invalid_argument("BlasAttention invalid configuration");
}
bool global_wmma_env_enabled() {
    const char* env = std::getenv("G4_GLOBAL_ATTN_WMMA");
    return !(env && env[0] == '0' && env[1] == '\0');
}
}
detail::BlasAttentionLayout::BlasAttentionLayout(const BlasAttentionConfig& c) {
    config_valid(c);
    total = 0;
    auto align256 = [](size_t bytes) {
        if (bytes > std::numeric_limits<size_t>::max() - 255)
            throw std::invalid_argument("BlasAttention workspace overflow");
        return (bytes + 255) & ~size_t(255);
    };
    auto reserve = [&](size_t bytes) {
        bytes = align256(bytes);
        if (bytes > std::numeric_limits<size_t>::max() - total)
            throw std::invalid_argument("BlasAttention workspace overflow");
        const size_t offset = total;
        total += bytes;
        return offset;
    };
    const size_t rows = size_t(c.max_queries) * 16, tile = size_t(c.tile_tokens);
    compact_wmma = c.online_softmax && c.max_queries >= 64 && c.tile_tokens <= 2048 &&
                   global_wmma_env_enabled() &&
                   (!c.include_local || detail::local_wmma_layout_enabled());
    if (compact_wmma) {
        q = reserve(rows * 512 * sizeof(uint16_t));
        acc = reserve(rows * 512 * sizeof(float));
        k = reserve(2 * tile * 512 * sizeof(uint16_t));
        v = reserve(2 * tile * 512 * sizeof(uint16_t));
        scores = reserve(rows * tile * sizeof(float));
        stats = reserve(rows * 2 * sizeof(float));
        if (c.include_local) {
            BlasLocalAttentionConfig local{c.enabled, c.max_queries, c.blas_workspace_bytes, true, true, true};
            total = std::max(total, detail::BlasLocalAttentionLayout(local).blas);
        }
        // Guarantee room for N<64 FP32 fallback + 8 MiB rocBLAS scratch inside total.
        const size_t small_rows = 63ull * 16;
        const size_t small_fp32 =
            align256(small_rows * 512 * sizeof(float)) +
            align256(small_rows * 512 * sizeof(float)) +
            align256(2 * tile * 512 * sizeof(float)) +
            align256(2 * tile * 512 * sizeof(float)) +
            align256(small_rows * tile * sizeof(float)) +
            align256(small_rows * 2 * sizeof(float)) +
            (8ull << 20);
        total = std::max(total, small_fp32);
        blas = reserve(c.blas_workspace_bytes);
        return;
    }
    q = reserve(rows * 512 * sizeof(float));
    acc = reserve(rows * 512 * sizeof(float));
    k = reserve(2 * tile * 512 * sizeof(float));
    v = reserve(2 * tile * 512 * sizeof(float));
    scores = reserve(rows * tile * sizeof(float));
    stats = reserve(rows * 2 * sizeof(float));
    if(c.include_local){
        BlasLocalAttentionConfig local{c.enabled,c.max_queries,c.blas_workspace_bytes};
        total=std::max(total,detail::BlasLocalAttentionLayout(local).blas);
    }
    blas = reserve(c.blas_workspace_bytes);
}
size_t BlasAttention::workspace_bytes(const BlasAttentionConfig& c) {
    return detail::BlasAttentionLayout(c).total;
}
void BlasAttention::validate(const PrefillAttention& a, const BlasAttentionConfig& c) {
    if(c.include_local && a.window){
        BlasLocalAttention::validate(a,{c.enabled,c.max_queries,c.blas_workspace_bytes,true,true,c.online_softmax});
        return;
    }
    (void)workspace_bytes(c);
    if (a.query_heads != 16 || a.kv_heads != 2 || a.key_dim != 512 ||
        a.value_dim != 512 || a.N < 1 || a.N > c.max_queries || a.kv_begin != 0 ||
        a.window != 0 || a.ring || uint64_t(a.start_position) + uint64_t(a.N) > UINT32_MAX ||
        uint64_t(a.start_position) + uint64_t(a.N) != a.kv_end || a.capacity < a.kv_end ||
        uint64_t(a.capacity) > std::numeric_limits<size_t>::max() / (2 * 512 * sizeof(float)))
        throw std::invalid_argument("BlasAttention requires full resident global 16/2/512 prefill");
}
} // namespace g4::gpu
