#include "g4/memory.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace g4 {
namespace {
std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a)
        throw std::overflow_error("memory sum overflow");
    return a + b;
}
std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (b && a > std::numeric_limits<std::uint64_t>::max() / b)
        throw std::overflow_error("memory product overflow");
    return a * b;
}
std::uint64_t required(const GgufReader& reader, const std::string& key) {
    auto v = reader.get_uint(key);
    if (!v) throw std::runtime_error("missing metadata: " + key);
    return *v;
}
std::uint64_t layer_value(const GgufReader& reader, const std::string& key,
                          std::uint64_t layer, std::uint64_t layers) {
    const auto it = reader.metadata().find(key);
    if (it == reader.metadata().end()) throw std::runtime_error("missing metadata: " + key);
    if (auto a = std::get_if<MetadataArray>(&it->second.value)) {
        if (a->values.size() != layers) throw std::runtime_error("layer metadata length mismatch: " + key);
        return std::visit([](const auto& value) -> std::uint64_t {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_integral_v<T>) {
                if constexpr (std::is_signed_v<T>)
                    if (value < 0) throw std::runtime_error("negative layer metadata");
                return static_cast<std::uint64_t>(value);
            }
            throw std::runtime_error("noninteger layer metadata");
        }, a->values.at(layer));
    }
    return required(reader, key);
}
}
MemoryBudget memory_budget(const GgufReader& r, std::uint64_t sessions,
                          std::uint64_t context, std::uint64_t element_bytes,
                          std::uint64_t page_size, std::uint64_t reserve,
                          std::uint64_t device_total) {
    if (!sessions || sessions > 4 || !context || !page_size ||
        (element_bytes != 2 && element_bytes != 4))
        throw std::invalid_argument("sessions=1..4, positive context/page size, KV bytes=2 or 4 required");
    if (r.get_string("general.architecture") != "gemma4")
        throw std::runtime_error("only Gemma4 memory planning is implemented");
    if (context > required(r, "gemma4.context_length"))
        throw std::invalid_argument("context exceeds checkpoint native limit");
    if (required(r, "gemma4.attention.shared_kv_layers") != 0)
        throw std::runtime_error("cross-layer KV sharing is not implemented");
    auto count = required(r, "gemma4.block_count");
    if (!count || count > 1024) throw std::runtime_error("invalid layer count");
    const auto window = required(r, "gemma4.attention.sliding_window");
    MemoryBudget out{sessions, context, page_size, element_bytes,
                     r.tensor_byte_size(), 0, reserve, 0, device_total, {}};
    for (std::uint64_t l = 0; l < count; ++l) {
        const auto pattern = layer_value(r, "gemma4.attention.sliding_window_pattern", l, count);
        if (pattern > 1) throw std::runtime_error("invalid sliding window pattern");
        const bool local = pattern == 1;
        if (local && !window) throw std::runtime_error("zero native sliding window");
        const std::string suffix = local ? "_swa" : "";
        const auto k = required(r, "gemma4.attention.key_length" + suffix);
        const auto v = required(r, "gemma4.attention.value_length" + suffix);
        const auto heads = layer_value(r, "gemma4.attention.head_count_kv", l, count);
        if (!k || !v || !heads) throw std::runtime_error("zero KV shape");
        const auto logical = local ? std::min(context, window) : context;
        const auto resident = mul(add(logical, page_size - 1) / page_size, page_size);
        const auto bytes = mul(mul(mul(mul(resident, heads), add(k, v)), element_bytes), sessions);
        out.layers.push_back({l, heads, k, v, local, resident, bytes});
        out.kv = add(out.kv, bytes);
    }
    out.total = add(add(out.weights, out.kv), reserve);
    return out;
}
} // namespace g4
