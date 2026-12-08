#include "g4/lora.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/gemv_f16.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace g4;
using namespace g4::quant;

namespace {

constexpr std::string_view kOutput = "output.weight";
constexpr std::string_view kArch = "qwen4exp";

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

template <typename Fn>
void expect_invalid(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid LoRA input was accepted");
}

template <typename T>
struct DeviceBuffer {
    explicit DeviceBuffer(size_t count) : count(count) { check(hipMalloc(&ptr, count * sizeof(T))); }
    ~DeviceBuffer() { (void)hipFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void put(std::span<const T> data) const {
        require(data.size() <= count, "test upload overflow");
        check(hipMemcpy(ptr, data.data(), data.size_bytes(), hipMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        require(n <= count, "test download overflow");
        std::vector<T> result(n);
        check(hipMemcpy(result.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
        return result;
    }

    T* ptr = nullptr;
    size_t count;
};

struct TestDirectory {
    TestDirectory() {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("g4-lora-test-" + std::to_string(nonce));
        require(std::filesystem::create_directory(path), "cannot create test directory");
    }
    ~TestDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
    std::filesystem::path path;
};

struct GgufTensor {
    std::string name;
    GgmlType type;
    uint64_t cols, rows;
    std::vector<std::byte> data;
};

template <typename T>
void append(std::vector<std::byte>& bytes, T value) {
    const auto raw = std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
    bytes.insert(bytes.end(), raw.begin(), raw.end());
}

void append_string(std::vector<std::byte>& bytes, std::string_view value) {
    append(bytes, uint64_t{value.size()});
    const auto raw = std::as_bytes(std::span(value.data(), value.size()));
    bytes.insert(bytes.end(), raw.begin(), raw.end());
}

template <typename Alpha>
void write_gguf(const std::filesystem::path& path, const std::vector<GgufTensor>& tensors,
                MetadataType alpha_type, Alpha alpha, bool local_alpha = false,
                std::string_view arch = kArch, std::string_view type = "lora") {
    std::vector<std::byte> header;
    append(header, uint32_t{0x46554747});
    append(header, uint32_t{3});
    append(header, uint64_t{tensors.size()});
    append(header, uint64_t{3} + (local_alpha ? 1u : 0u) + (!arch.empty() ? 1u : 0u));
    auto string_metadata = [&](std::string_view name, std::string_view value) {
        append_string(header, name);
        append(header, MetadataType::string);
        append_string(header, value);
    };
    if (!arch.empty()) string_metadata("general.architecture", arch);
    string_metadata("general.type", "adapter");
    string_metadata("adapter.type", type);
    append_string(header, "adapter.lora.alpha");
    append(header, alpha_type);
    append(header, alpha);
    if (local_alpha) {
        append_string(header, "output.weight.alpha");
        append(header, MetadataType::float64);
        append(header, 3.0);
    }

    std::vector<std::byte> payload;
    for (const auto& t : tensors) {
        append_string(header, t.name);
        append(header, uint32_t{2});
        append(header, t.cols);
        append(header, t.rows);
        append(header, t.type);
        append(header, uint64_t{payload.size()});
        payload.insert(payload.end(), t.data.begin(), t.data.end());
        payload.resize((payload.size() + 31) & ~size_t{31});
    }
    header.resize((header.size() + 31) & ~size_t{31});
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(header.data()), header.size());
    out.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    require(out.good(), "cannot write adapter fixture");
}

std::vector<float> random_values(size_t n, float max_abs, uint32_t seed = 53) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-max_abs, max_abs);
    std::vector<float> result(n);
    for (float& f : result) f = dist(rng);
    return result;
}

uint16_t fp16_bits(float value) {
    return static_cast<__half_raw>(__float2half_rn(value)).x;
}

GgufTensor matrix(std::string name, GgmlType type, int cols, int rows, uint32_t seed) {
    GgufTensor t{std::move(name), type, static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), {}};
    for (float x : random_values(static_cast<size_t>(cols) * rows, 0.25f, seed)) {
        if (type == GgmlType::F32) {
            append(t.data, x);
        } else if (type == GgmlType::F16) {
            append(t.data, fp16_bits(x));
        } else {
            const uint32_t bits = std::bit_cast<uint32_t>(x);
            append(t.data, static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16));
        }
    }
    return t;
}

std::vector<GgufTensor> matrices(int cols, int rows, int rank, GgmlType a, GgmlType b) {
    return {matrix("output.weight.lora_a", a, cols, rank, 71),
            matrix("output.weight.lora_b", b, rank, rows, 83)};
}

float read_weight(std::span<const std::byte> data, size_t index, GgmlType type) {
    if (type == GgmlType::F32) {
        float value;
        std::memcpy(&value, data.data() + index * sizeof(value), sizeof(value));
        return value;
    }
    uint16_t bits;
    std::memcpy(&bits, data.data() + index * sizeof(bits), sizeof(bits));
    if (type == GgmlType::BF16) return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
}

const LoraPair& output_pair(const LoraFile& file) {
    file.validate_supported_tensors({kOutput});
    const auto* p = file.find_pair(kOutput);
    require(p != nullptr, "missing output.weight adapter");
    return *p;
}

void test_loader(const std::filesystem::path& root) {
    constexpr auto f16 = GgmlType::F16;
    constexpr auto f32 = GgmlType::F32;
    const auto path = root / "header.gguf";
    auto ab = matrices(17, 23, 5, f16, f32);
    write_gguf(path, ab, MetadataType::int32, int32_t{5}, true, "");
    {
        const LoraFile file(path, -2.0f, kArch);
        const auto& pair = output_pair(file);
        pair.validate_base_shape(17, 23);
        require(pair.rank() == 5 && pair.rank_pad() == 8 && pair.alpha() == 3.0 &&
                pair.effective_scale() == -1.2f && pair.a_dtype() == f16 && pair.b_dtype() == f32,
                "wrong adapter header");
        require(pair.device_bytes() == 176 + 23 * 8 * 4 && pair.z_bytes(4) == 128,
                "wrong device memory plan");
        expect_invalid([&] { pair.validate_base_shape(23, 17); });
        expect_invalid([&] { file.validate_supported_tensors({"wrong.weight"}); });
    }
    {
        const LoraFile zero(path, 0.0f, kArch);
        const auto& pair = output_pair(zero);
        require(!pair.active() && pair.device_bytes() == 0 && pair.z_bytes(1) == 0,
                "zero scale requires device storage");
        const LoraFile empty({}, 1.0f, kArch);
        require(empty.pairs().empty(), "empty path has adapter pairs");
    }
    auto extra = matrices(17, 23, 5, f32, f16);
    extra[0].name = "other.weight.lora_a";
    extra[1].name = "other.weight.lora_b";
    ab.insert(ab.end(), extra.begin(), extra.end());
    write_gguf(path, ab, MetadataType::uint64, uint64_t{5});
    {
        const LoraFile multi(path);
        require(multi.pairs().size() == 2 && multi.find_pair("other.weight") != nullptr,
                "adapter tensor pairs were dropped");
        expect_invalid([&] { multi.validate_supported_tensors({kOutput}); });
    }
    ab.resize(2);
    expect_invalid([&] { LoraFile file(path, std::numeric_limits<float>::infinity()); });
    expect_invalid([&] { LoraFile file(path, 1.0f, "gemma4"); });
    write_gguf(path, ab, MetadataType::float64, std::numeric_limits<double>::quiet_NaN());
    expect_invalid([&] { LoraFile file(path, 0.0f); });
    write_gguf(path, ab, MetadataType::float64, std::numeric_limits<double>::max());
    expect_invalid([&] { LoraFile file(path); });
    write_gguf(path, ab, MetadataType::float32, 5.0f, false, kArch, "invalid");
    expect_invalid([&] { LoraFile file(path); });
    ab[1] = matrix("output.weight.lora_b", f16, 6, 23, 83);
    write_gguf(path, ab, MetadataType::float32, 5.0f);
    expect_invalid([&] { LoraFile file(path, 0.0f); });
    ab.pop_back();
    write_gguf(path, ab, MetadataType::float32, 5.0f);
    expect_invalid([&] { LoraFile file(path); });
    std::puts("GGUF header validation and CPU memory inspection PASS");
}

double test_projection(const LoraPair& pair, int batch, bool replay = false) {
    const int cols = pair.cols(), rows = pair.rows(), rank = pair.rank(), rank_pad = pair.rank_pad();
    const auto h_x = random_values(static_cast<size_t>(batch) * cols, 0.125f);
    const auto initial_y = random_values(static_cast<size_t>(batch) * rows, 0.125f, 107);
    DeviceBuffer<float> x(h_x.size()), z(static_cast<size_t>(batch) * rank_pad), y(initial_y.size());
    x.put(h_x);
    y.put(initial_y);
    LoraDevicePair w(pair);

    // Use a separate stream to exercise both ordinary enqueue and capture/replay.
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (replay) check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    lora_project_a(w, x.ptr, z.ptr, batch, stream);
    lora_add_b(w, z.ptr, y.ptr, batch, stream);
    if (replay) {
        hipGraph_t graph;
        hipGraphExec_t exec;
        check(hipStreamEndCapture(stream, &graph));
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(hipGraphLaunch(exec, stream));
        check(hipStreamSynchronize(stream));
        y.put(initial_y);
        check(hipMemset(z.ptr, 0xff, z.count * sizeof(float)));
        check(hipDeviceSynchronize());
        check(hipGraphLaunch(exec, stream));
        check(hipStreamSynchronize(stream));
        check(hipGraphExecDestroy(exec));
        check(hipGraphDestroy(graph));
    }
    check(hipStreamSynchronize(stream));
    check(hipStreamDestroy(stream));
    const auto h_z = z.get(z.count);
    const auto h_y = y.get(y.count);
    std::vector<double> ref_z(rank);
    double max_error = 0.0;
    for (int token = 0; token < batch; ++token) {
        for (int r = 0; r < rank; ++r) {
            double sum = 0.0;
            for (int k = 0; k < cols; ++k)
                sum += double(h_x[static_cast<size_t>(token) * cols + k]) *
                    read_weight(pair.a_data(), static_cast<size_t>(r) * cols + k, pair.a_dtype());
            ref_z[r] = sum * pair.effective_scale();
            const float actual = h_z[static_cast<size_t>(token) * rank_pad + r];
            require(std::isfinite(actual), "nonfinite projected value");
            require(std::abs(actual - ref_z[r]) < 2e-5 + std::abs(ref_z[r]) * 1e-6,
                    "A projection exceeds FP64 reference tolerance");
        }
        for (int r = rank; r < rank_pad; ++r)
            require(std::bit_cast<uint32_t>(h_z[static_cast<size_t>(token) * rank_pad + r]) == 0,
                    "Z rank padding was not zero-filled");
        for (int i = 0; i < rows; ++i) {
            const auto at = static_cast<size_t>(token) * rows + i;
            double expected = initial_y[at];
            for (int r = 0; r < rank; ++r)
                expected += ref_z[r] * read_weight(pair.b_data(), static_cast<size_t>(i) * rank + r, pair.b_dtype());
            require(std::isfinite(h_y[at]), "nonfinite updated logit");
            const auto error = std::abs(h_y[at] - expected);
            require(error < 5e-5 + std::abs(expected) * 2e-6, "B accumulation exceeds FP64 reference tolerance");
            max_error = std::max(max_error, error);
        }
    }
    return max_error;
}

void test_projection_cases(const std::filesystem::path& root) {
    constexpr GgmlType types[] = {GgmlType::F16, GgmlType::BF16, GgmlType::F32};
    double max_error = 0.0;
    for (GgmlType type : types) {
        for (int rank : {1, 8, 29, 64}) {
            const auto path = root / "projection.gguf";
            write_gguf(path, matrices(257, 133, rank, type, type), MetadataType::float32, float(rank));
            const LoraFile file(path, 0.875f);
            for (int batch : {1, 2, 4, 7, 8, 16, 32, 64})
                max_error = std::max(max_error, test_projection(output_pair(file), batch, rank == 29 && batch == 7));
        }
    }
    const auto path = root / "bounds.gguf";
    write_gguf(path, matrices(11, 17, 263, GgmlType::F16, GgmlType::F32), MetadataType::float32, 263.0f);
    max_error = std::max(max_error, test_projection(output_pair(LoraFile(path)), 33));
    write_gguf(path, matrices(11, 17, 9, GgmlType::BF16, GgmlType::F16), MetadataType::float32, 9.0f);
    max_error = std::max(max_error, test_projection(output_pair(LoraFile(path)), 2048));
    std::printf("Synthetic FP64 parity and HIP graph replay PASS (max logit error %.3g)\n", max_error);
}

std::vector<std::byte> quant_weights(GgmlType type, int rows, int cols) {
    const size_t stride = ggml_type_traits(type).block_bytes;
    std::vector<std::byte> weights(ggml_expert_bytes(type, rows, cols));
    std::mt19937 rng(103);
    // Generate usable encoded blocks and keep their dequantized ranges moderate.
    std::vector<std::byte> pattern(2048 * stride);
    for (size_t i = 0; i < 2048; ++i) {
        auto* encoded = pattern.data() + i * stride;
        for (size_t j = 0; j < stride; ++j) encoded[j] = static_cast<std::byte>(rng() & 255u);
        const auto d = fp16_bits(type == GgmlType::Q8_0 ? 0.001f : 0.00005f);
        const size_t d_offset = type == GgmlType::Q6_K ? offsetof(BlockQ6_K, d) : 0;
        std::memcpy(encoded + d_offset, &d, sizeof(d));
        if (type == GgmlType::Q4_K || type == GgmlType::Q5_K) {
            const auto dmin = fp16_bits(0.00004f);
            std::memcpy(encoded + sizeof(d), &dmin, sizeof(dmin));
        }
    }
    const size_t pattern_bytes = pattern.size();
    for (size_t i = 0; i < weights.size(); i += pattern_bytes)
        std::memcpy(weights.data() + i, pattern.data(), std::min(pattern_bytes, weights.size() - i));
    return weights;
}

void repack(const TensorRef& src, void* dst) {
    if (src.dtype == GgmlType::Q6_K) repack_q6_K_to_soa(src, dst, nullptr);
    else repack_q8_0_to_soa(src, dst, nullptr);
    check(hipDeviceSynchronize());
}

void test_fused(const std::filesystem::path& root) {
    struct Layout {
        GgmlType type;
        bool soa;
        int cols;
        int rows = 767;
    };
    constexpr Layout layouts[] = {
        {GgmlType::Q6_K, false, 512, 719}, {GgmlType::Q6_K, true, 512}, {GgmlType::Q6_K, true, 2048},
        {GgmlType::Q8_0, false, 512}, {GgmlType::Q8_0, true, 512}, {GgmlType::Q8_0, true, 96},
        {GgmlType::Q5_K, false, 512}, {GgmlType::Q4_K, false, 512},
    };
    constexpr int max_batch = 32;
    constexpr float scale = 0.73f;
    constexpr GgmlType types[] = {GgmlType::F16, GgmlType::BF16, GgmlType::F32};
    float max_error = 0.0f;
    bool saw_adapter_effect = false;
    for (const auto& [type, soa, cols, rows] : layouts) {
        const auto weights = quant_weights(type, rows, cols);
        DeviceBuffer<std::byte> packed(weights.size()), repacked(soa ? weights.size() : 1);
        packed.put(weights);
        TensorRef w{packed.ptr, type, rows, cols};
        if (soa) {
            repack(w, repacked.ptr);
            w.ptr = repacked.ptr;
            w.is_soa = true;
        }
        DeviceBuffer<float> x(static_cast<size_t>(max_batch) * cols), y(max_batch * rows);
        DeviceBuffer<__half> xf16(static_cast<size_t>(max_batch) * cols);
        DeviceBuffer<int32_t> argmax(max_batch), top(max_batch * 16);
        DeviceBuffer<float> values(max_batch * 16);
        DeviceBuffer<std::byte> temp(max_batch * 192 * 16 * (sizeof(float) + sizeof(int32_t)));
        x.put(random_values(x.count, 0.125f, 17));
        quant_f32_to_f16_vec(x.ptr, xf16.ptr, max_batch, cols);

        for (GgmlType dtype : types) {
            // Check FP32 B at both the common padded rank and the fused rank limit.
            const int rank = dtype == GgmlType::F32 && cols != 2048 ? 256 : 29;
            const auto path = root / "fused.gguf";
            write_gguf(path, matrices(cols, rows, rank, GgmlType::F16, dtype),
                       MetadataType::float32, float(rank));
            const LoraFile file(path);
            const auto& pair = output_pair(file);
            LoraDevicePair adapter(pair);
            DeviceBuffer<float> z(pair.z_bytes(max_batch) / sizeof(float));
            const auto epi = adapter.epilogue(z.ptr);
            for (int batch : {1, 2, 4, 7, 8, 16, 32}) {
                const bool replay = soa && type == GgmlType::Q6_K && cols == 512 &&
                                    dtype == GgmlType::BF16 && batch == 7;
                const bool non_temporal = batch == 16;
                auto launch_fused = [&](hipStream_t stream) {
                    lora_project_a(adapter, x.ptr, z.ptr, batch, stream);
                    quant_gemv_decode_lm_head_f16_argmax(w, xf16.ptr, argmax.ptr, temp.ptr,
                                                         batch, stream, non_temporal, &epi);
                    quant_gemv_decode_lm_head_f16_topk16(w, xf16.ptr, top.ptr, values.ptr,
                                                         temp.ptr, batch, scale, stream, non_temporal, &epi);
                };
                if (replay) {
                    hipStream_t stream;
                    hipGraph_t graph;
                    hipGraphExec_t exec;
                    check(hipDeviceSynchronize());
                    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
                    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                    launch_fused(stream);
                    check(hipStreamEndCapture(stream, &graph));
                    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    check(hipGraphLaunch(exec, stream));
                    check(hipGraphLaunch(exec, stream));
                    check(hipStreamSynchronize(stream));
                    check(hipGraphExecDestroy(exec));
                    check(hipGraphDestroy(graph));
                    check(hipStreamDestroy(stream));
                } else {
                    launch_fused(nullptr);
                }
                const auto ids = argmax.get(batch);
                const auto top_ids = top.get(batch * 16);
                const auto top_vals = values.get(batch * 16);

                quant_gemv_decode_f16(w, xf16.ptr, y.ptr, batch, nullptr, false, 0, non_temporal);
                if (batch == 1 && dtype == GgmlType::F16) {
                    const auto baseline = y.get(rows);
                    const LoraFile zero_file(path, -0.0f);
                    const LoraDevicePair zero(output_pair(zero_file));
                    require(!zero.active() && zero.epilogue(z.ptr).lora_b == nullptr,
                            "zero scale enabled fused LoRA");
                    lora_project_a(zero, x.ptr, z.ptr, batch);
                    lora_add_b(zero, z.ptr, y.ptr, batch);
                    const auto actual = y.get(rows);
                    require(std::memcmp(baseline.data(), actual.data(), rows * sizeof(float)) == 0,
                            "zero scale changed materialized logits");
                    quant_gemv_decode_lm_head_f16_argmax(w, xf16.ptr, argmax.ptr, temp.ptr, batch);
                    const int32_t off = argmax.get(1)[0];
                    quant_gemv_decode_lm_head_f16_argmax(w, xf16.ptr, argmax.ptr, temp.ptr, batch,
                                                         nullptr, false, zero.active() ? &epi : nullptr);
                    require(off == argmax.get(1)[0], "zero scale changed fused argmax");
                    const int base_argmax = static_cast<int>(
                        std::max_element(baseline.begin(), baseline.end()) - baseline.begin());
                    if (rows == 767) require(off == base_argmax, "unexpected base argmax");
                    saw_adapter_effect |= base_argmax != ids[0];
                }
                lora_add_b(adapter, z.ptr, y.ptr, batch);
                const auto logits = y.get(static_cast<size_t>(batch) * rows);
                std::vector<int> order(rows);
                for (int token = 0; token < batch; ++token) {
                    const auto* row = logits.data() + static_cast<size_t>(token) * rows;
                    std::iota(order.begin(), order.end(), 0);
                    std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](int a, int b) {
                        return row[a] == row[b] ? a < b : row[a] > row[b];
                    });
                    if (ids[token] != order.front()) {
                        std::fprintf(stderr, "%s SoA=%d K=%d adapter=%s rank=%d B=%d token=%d "
                                     "argmax=%d expected=%d top1=%d actual_ref=%g max_ref=%g top1_fused=%g\n",
                                     ggml_type_name(type), soa, cols, ggml_type_name(dtype), rank,
                                     batch, token, ids[token], order.front(), top_ids[token * 16],
                                     ids[token] >= 0 ? row[ids[token]] : 0.0f, row[order.front()],
                                     top_vals[token * 16]);
                        throw std::runtime_error("fused argmax ID mismatch");
                    }
                    for (int k = 0; k < 16; ++k) {
                        const auto at = token * 16 + k;
                        require(top_ids[at] == order[k], "fused top-16 ID mismatch");
                        require(std::isfinite(top_vals[at]), "nonfinite fused top-16 value");
                        max_error = std::max(max_error, std::abs(top_vals[at] - scale * row[order[k]]));
                    }
                }
            }
        }
    }
    require(saw_adapter_effect, "adapter never changed a greedy token in test fixtures");
    require(max_error < 1e-4f, "fused top-16 logit error exceeds tolerance");
    std::printf("Fused argmax/top-16 PASS (0 ID mismatches, max logit error %.3g, scale-zero bit-exact)\n",
                static_cast<double>(max_error));
}

template <typename Fn>
float measure_us(Fn fn) {
    constexpr int warmup = 5;
    constexpr int repeats = 30;
    hipEvent_t first, last;
    check(hipEventCreate(&first));
    check(hipEventCreate(&last));
    for (int i = 0; i < warmup; ++i) fn();
    check(hipEventRecord(first, nullptr));
    for (int i = 0; i < repeats; ++i) fn();
    check(hipEventRecord(last, nullptr));
    check(hipEventSynchronize(last));
    float ms;
    check(hipEventElapsedTime(&ms, first, last));
    check(hipEventDestroy(first));
    check(hipEventDestroy(last));
    return ms * (1000.0f / repeats);
}

void benchmark(const LoraPair& p) {
    constexpr int max_batch = 8;
    const int rows = p.rows(), cols = p.cols();
    const auto weights = quant_weights(GgmlType::Q6_K, rows, cols);
    DeviceBuffer<std::byte> packed(weights.size()), soa(weights.size());
    packed.put(weights);
    TensorRef w{packed.ptr, GgmlType::Q6_K, rows, cols};
    repack(w, soa.ptr);
    w.ptr = soa.ptr;
    w.is_soa = true;

    DeviceBuffer<float> x(static_cast<size_t>(max_batch) * cols);
    DeviceBuffer<float> y(static_cast<size_t>(max_batch) * rows);
    DeviceBuffer<float> z(p.z_bytes(max_batch) / sizeof(float));
    DeviceBuffer<__half> xf16(static_cast<size_t>(max_batch) * cols);
    DeviceBuffer<int32_t> output(max_batch);
    DeviceBuffer<std::byte> temp(max_batch * 192 * (sizeof(float) + sizeof(int32_t)));
    x.put(random_values(x.count, 0.125f));
    LoraDevicePair w_lora(p);
    const auto epi = w_lora.epilogue(z.ptr);
    quant_f32_to_f16_vec(x.ptr, xf16.ptr, max_batch, cols);

    std::puts("Standalone RX 7900 XTX GPU events with synthetic Q6_K SoA base, real LoRA weights");
    std::puts("B trial     head OFF us   head + LoRA us   project A + add B us");
    for (int b : {1, 2, 4, 7, 8}) {
        for (int trial = 1; trial <= 5; ++trial) {
            const auto off = measure_us([&] {
                quant_gemv_decode_lm_head_f16_argmax(w, xf16.ptr, output.ptr, temp.ptr, b);
            });
            const auto on = measure_us([&] {
                lora_project_a(w_lora, x.ptr, z.ptr, b);
                quant_gemv_decode_lm_head_f16_argmax(w, xf16.ptr, output.ptr, temp.ptr, b, nullptr, false, &epi);
            });
            check(hipMemset(y.ptr, 0, y.count * sizeof(float)));
            const auto standalone = measure_us([&] {
                lora_project_a(w_lora, x.ptr, z.ptr, b);
                lora_add_b(w_lora, z.ptr, y.ptr, b);
            });
            std::printf("%-2d %-9d %11.2f %16.2f %22.2f\n", b, trial, static_cast<double>(off),
                        static_cast<double>(on), static_cast<double>(standalone));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && (std::string_view(argv[1]) == "--real" ||
                          std::string_view(argv[1]) == "--bench")) {
            const std::filesystem::path path = argv[2];
            if (!std::filesystem::exists(path)) {
                std::puts("Real Qwen4 GGUF adapter unavailable");
                return 77;
            }
            const LoraFile file(path, 1.0f, kArch);
            const auto& pair = output_pair(file);
            pair.validate_base_shape(2048, 248320);
            require(pair.rank() == 29 && pair.rank_pad() == 32 && pair.alpha() == 29.0 &&
                    pair.effective_scale() == 1.0f && pair.a_dtype() == GgmlType::F16 &&
                    pair.b_dtype() == GgmlType::F16 && pair.device_bytes() == 16011264,
                    "unexpected Qwen4 multilingual fix adapter metadata");
            std::printf("Real GGUF header and memory plan PASS (%zu weight bytes, %zu Z bytes at B=32)\n",
                        pair.device_bytes(), pair.z_bytes(32));
            if (std::string_view(argv[1]) == "--bench") benchmark(pair);
            else std::printf("Real adapter FP64 parity PASS (max logit error %.3g)\n", test_projection(pair, 2));
            return 0;
        }
        const bool cpu_only = argc == 2 && std::string_view(argv[1]) == "--cpu-only";
        require(argc == 1 || cpu_only, "usage: qwen4_lora_test [--cpu-only | --real PATH | --bench PATH]");
        const TestDirectory scratch;
        test_loader(scratch.path);
        if (!cpu_only) {
            test_projection_cases(scratch.path);
            test_fused(scratch.path);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
