#include "g4/lora.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace g4 {
namespace {

using quant::GgmlType;

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument("LoRA: " + message);
}

std::optional<double> number(const Metadata& metadata, std::string_view key) {
    const auto it = metadata.find(key);
    if (it == metadata.end()) return std::nullopt;
    if (const auto* scalar = std::get_if<MetadataScalar>(&it->second.value)) {
        const auto value = std::visit([](auto x) -> std::optional<double> {
            using T = decltype(x);
            if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>)
                return static_cast<double>(x);
            return std::nullopt;
        }, *scalar);
        if (value && std::isfinite(*value)) return value;
    }
    fail(std::string(key) + " must be a finite number");
}

GgmlType validate_tensor(const TensorInfo& tensor) {
    constexpr auto max_dim = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (tensor.dimensions.size() != 2 || tensor.dimensions[0] == 0 ||
        tensor.dimensions[1] == 0 || tensor.dimensions[0] > max_dim ||
        tensor.dimensions[1] > max_dim)
        fail(std::string(tensor.name) + " must be a nonempty two-dimensional matrix");
    const auto dtype = static_cast<GgmlType>(tensor.dtype);
    if (dtype != GgmlType::F16 && dtype != GgmlType::BF16 && dtype != GgmlType::F32)
        fail(std::string(tensor.name) + " must have F16, BF16, or F32 weights");
    return dtype;
}

std::size_t byte_count(std::uint64_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max())
        fail("buffer exceeds addressable size");
    return static_cast<std::size_t>(bytes);
}

} // namespace

LoraFile::LoraFile(const std::filesystem::path& path, float user_scale,
                   std::string_view expected_architecture) {
    if (!std::isfinite(user_scale)) fail("user scale must be finite");
    if (path.empty()) return;
    auto& reader = reader_.emplace(path);
    if (reader.get_string("general.type") != "adapter" ||
        reader.get_string("adapter.type") != "lora")
        fail("GGUF must declare general.type=adapter and adapter.type=lora");
    if (const auto architecture = reader.get_string("general.architecture");
        architecture && (architecture->empty() ||
                         (!expected_architecture.empty() && *architecture != expected_architecture)))
        fail("unexpected adapter architecture " + std::string(*architecture));

    const auto global_alpha = number(reader.metadata(), "adapter.lora.alpha");
    if (!global_alpha) fail("missing adapter.lora.alpha");

    struct TensorPair {
        const TensorInfo* a = nullptr;
        const TensorInfo* b = nullptr;
    };
    constexpr std::string_view a_suffix = ".lora_a";
    constexpr std::string_view b_suffix = ".lora_b";
    std::map<std::string_view, TensorPair> tensors;
    for (const auto& tensor : reader.tensors()) {
        if (tensor.name.ends_with(a_suffix) && tensor.name.size() > a_suffix.size()) {
            tensors[tensor.name.substr(0, tensor.name.size() - a_suffix.size())].a = &tensor;
        } else if (tensor.name.ends_with(b_suffix) && tensor.name.size() > b_suffix.size()) {
            tensors[tensor.name.substr(0, tensor.name.size() - b_suffix.size())].b = &tensor;
        } else {
            fail("unexpected tensor " + std::string(tensor.name));
        }
    }
    if (tensors.empty()) fail("adapter contains no tensor pairs");

    pairs_.reserve(tensors.size());
    for (const auto& [name, tensors_ab] : tensors) {
        const auto* a = tensors_ab.a;
        const auto* b = tensors_ab.b;
        if (!a || !b) fail("unpaired tensor " + std::string(name));

        LoraPair pair;
        pair.name_ = name;
        pair.a_dtype_ = validate_tensor(*a);
        pair.b_dtype_ = validate_tensor(*b);
        if (a->dimensions[1] != b->dimensions[0])
            fail("rank mismatch for " + pair.name_);
        if (a->dimensions[1] > static_cast<std::uint64_t>(std::numeric_limits<int>::max() - 7))
            fail("rank too large for " + pair.name_);
        pair.cols_ = static_cast<int>(a->dimensions[0]);
        pair.rows_ = static_cast<int>(b->dimensions[1]);
        pair.rank_ = static_cast<int>(a->dimensions[1]);
        pair.rank_pad_ = (pair.rank_ + 7) & ~7;
        pair.alpha_ = number(reader.metadata(), pair.name_ + ".alpha").value_or(*global_alpha);
        const long double effective = (static_cast<long double>(pair.alpha_) / pair.rank_) * user_scale;
        if (std::abs(effective) > std::numeric_limits<float>::max())
            fail("effective scale exceeds FP32 range for " + pair.name_);
        pair.effective_scale_ = static_cast<float>(effective);
        pair.a_data_ = reader.tensor_data(a->name);
        pair.b_data_ = reader.tensor_data(b->name);
        // Validate the padded device layout even when this pair is disabled by scale.
        (void)pair.weight_bytes();
        pairs_.push_back(std::move(pair));
    }
}

const LoraPair* LoraFile::find_pair(std::string_view name) const noexcept {
    auto it = std::ranges::lower_bound(pairs_, name, {}, &LoraPair::name);
    return it != pairs_.end() && it->name() == name ? &*it : nullptr;
}

void LoraFile::validate_supported_tensors(std::initializer_list<std::string_view> supported) const {
    for (const auto& pair : pairs_)
        if (std::ranges::find(supported, pair.name()) == supported.end())
            fail("unsupported target tensor " + std::string(pair.name()));
}

void LoraPair::validate_base_shape(std::uint64_t cols, std::uint64_t rows) const {
    if (cols != static_cast<std::uint64_t>(cols_) || rows != static_cast<std::uint64_t>(rows_))
        fail("base shape mismatch for " + name_ + ": adapter requires [" +
             std::to_string(cols_) + ", " + std::to_string(rows_) + "]");
}

std::size_t LoraPair::b_offset() const {
    if (a_data_.size() > std::numeric_limits<std::size_t>::max() - 15)
        fail("A alignment exceeds addressable size");
    return (a_data_.size() + 15) & ~std::size_t{15};
}

std::size_t LoraPair::weight_bytes() const {
    const auto b_bytes = byte_count(static_cast<std::uint64_t>(rows_) * rank_pad_ *
                                    quant::ggml_type_traits(b_dtype_).block_bytes);
    const auto offset = b_offset();
    if (b_bytes > std::numeric_limits<std::size_t>::max() - offset)
        fail("device weights exceed addressable size");
    return offset + b_bytes;
}

std::size_t LoraPair::device_bytes() const {
    return active() ? weight_bytes() : 0;
}

std::size_t LoraPair::z_bytes(int max_batch) const {
    if (max_batch < 1 || max_batch > 2048) fail("batch must be in 1..2048");
    if (!active()) return 0;
    return byte_count(static_cast<std::uint64_t>(max_batch) * rank_pad_ * sizeof(float));
}

} // namespace g4
