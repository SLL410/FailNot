#pragma once
#include "g4/gguf.hpp"
#include <cstdint>
#include <vector>

namespace g4 {
struct LayerMemory {
    std::uint64_t index, kv_heads, key_dim, value_dim;
    bool sliding;
    std::uint64_t resident_tokens_per_session, bytes;
};
struct MemoryBudget {
    std::uint64_t sessions, context, page_size, kv_element_bytes;
    std::uint64_t weights, kv, runtime_reserve, total, device_total;
    std::vector<LayerMemory> layers;
    bool fits() const { return total <= device_total; }
};
// The reserve is an explicit planning allowance, not measured peak usage.
// Independent K and V, native windows only; no sharing, offload or requantization.
MemoryBudget memory_budget(const GgufReader&, std::uint64_t sessions,
                           std::uint64_t context, std::uint64_t kv_element_bytes,
                           std::uint64_t page_size, std::uint64_t runtime_reserve,
                           std::uint64_t device_total);
} // namespace g4
