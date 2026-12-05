#pragma once

#include "g4/gguf.hpp"
#include "g4/quant/types.hpp"

#include <initializer_list>
#include <string>

struct ihipStream_t;

namespace g4 {
namespace quant {
struct LoraOutputEpilogue;
}

class LoraPair {
public:
    std::string_view name() const noexcept { return name_; }
    int cols() const noexcept { return cols_; }
    int rows() const noexcept { return rows_; }
    int rank() const noexcept { return rank_; }
    int rank_pad() const noexcept { return rank_pad_; }
    double alpha() const noexcept { return alpha_; }
    float effective_scale() const noexcept { return effective_scale_; }
    bool active() const noexcept { return effective_scale_ != 0.0f; }
    quant::GgmlType a_dtype() const noexcept { return a_dtype_; }
    quant::GgmlType b_dtype() const noexcept { return b_dtype_; }
    std::span<const std::byte> a_data() const noexcept { return a_data_; }
    std::span<const std::byte> b_data() const noexcept { return b_data_; }

    void validate_base_shape(std::uint64_t cols, std::uint64_t rows) const;
    std::size_t device_bytes() const;
    std::size_t z_bytes(int max_batch) const;

private:
    friend class LoraFile;
    friend class LoraDevicePair;

    LoraPair() = default;
    std::size_t b_offset() const;
    std::size_t weight_bytes() const;

    std::string name_;
    int cols_ = 0, rows_ = 0, rank_ = 0, rank_pad_ = 0;
    double alpha_ = 0.0;
    float effective_scale_ = 0.0f;
    quant::GgmlType a_dtype_ = quant::GgmlType::F16;
    quant::GgmlType b_dtype_ = quant::GgmlType::F16;
    std::span<const std::byte> a_data_;
    std::span<const std::byte> b_data_;
};

// CPU-only descriptor parsing. Pair payload views borrow the mapped adapter file.
class LoraFile {
public:
    explicit LoraFile(const std::filesystem::path& path, float user_scale = 1.0f,
                      std::string_view expected_architecture = {});
    std::span<const LoraPair> pairs() const noexcept { return pairs_; }
    const LoraPair* find_pair(std::string_view name) const noexcept;
    void validate_supported_tensors(std::initializer_list<std::string_view> supported) const;

private:
    std::optional<GgufReader> reader_;
    std::vector<LoraPair> pairs_;
};

// Owns device weights on the selected HIP device. Construction copies the payloads
// synchronously. Z is caller-owned, contiguous [batch, rank_pad] FP32 scratch.
class LoraDevicePair {
public:
    LoraDevicePair() = default;
    explicit LoraDevicePair(const LoraPair& pair);
    ~LoraDevicePair();
    LoraDevicePair(LoraDevicePair&& other) noexcept;
    LoraDevicePair& operator=(LoraDevicePair&& other) noexcept;
    LoraDevicePair(const LoraDevicePair&) = delete;
    LoraDevicePair& operator=(const LoraDevicePair&) = delete;

    bool active() const noexcept { return a_ != nullptr; }
    quant::LoraOutputEpilogue epilogue(const float* z) const;

private:
    friend void lora_project_a(const LoraDevicePair&, const float*, float*, int, ihipStream_t*);
    friend void lora_add_b(const LoraDevicePair&, const float*, float*, int, ihipStream_t*);

    void* a_ = nullptr;
    void* b_ = nullptr;
    int cols_ = 0, rows_ = 0, rank_ = 0, rank_pad_ = 0;
    float scale_ = 0.0f;
    quant::GgmlType a_dtype_ = quant::GgmlType::F16;
    quant::GgmlType b_dtype_ = quant::GgmlType::F16;
};

// For active pairs, project from FP32 hidden states and fold the effective scale into Z.
// Apply B after the base LM head writes materialized logits. Both calls are graph-safe.
void lora_project_a(const LoraDevicePair& pair, const float* x_f32, float* z, int batch,
                    ihipStream_t* stream = nullptr);
void lora_add_b(const LoraDevicePair& pair, const float* z, float* y, int batch,
                ihipStream_t* stream = nullptr);

} // namespace g4
