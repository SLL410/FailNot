#include "g4/lora.hpp"
#include "g4/quant/gemv_decode.hpp"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace g4 {
namespace {

using quant::GgmlType;
using quant::detail::lora_16_to_float;
using quant::detail::lora_dot_b8;
using quant::detail::lora_load_b8;

void check(hipError_t result, const char* operation) {
    if (result != hipSuccess)
        throw std::runtime_error(std::string("LoRA ") + operation + ": " + hipGetErrorString(result));
}

__device__ __forceinline__ float load_scalar(const void* weights, size_t at, GgmlType dtype) {
    if (dtype == GgmlType::F32) return static_cast<const float*>(weights)[at];
    return lora_16_to_float(static_cast<const uint16_t*>(weights)[at], dtype);
}

template <GgmlType Dtype>
__global__ __launch_bounds__(128)
void k_lora_project_a(const void* a, const float* x, float* z, int cols, int rank, float scale) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t z_at = static_cast<size_t>(blockIdx.y) * gridDim.x + r;
    if (r >= rank) {
        if (tid == 0) z[z_at] = 0.0f;
        return;
    }

    const size_t a_base = static_cast<size_t>(r) * cols;
    x += static_cast<size_t>(blockIdx.y) * cols;
    float sum = 0.0f;
    for (size_t k = tid; k < static_cast<size_t>(cols); k += 128)
        sum = __builtin_fmaf(x[k], load_scalar(a, a_base + k, Dtype), sum);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor(sum, offset, 32);

    __shared__ float partial[4];
    if ((tid & 31) == 0) partial[tid / 32] = sum;
    __syncthreads();
    if (tid == 0) z[z_at] = scale * ((partial[0] + partial[2]) + (partial[1] + partial[3]));
}

// Each lane loads eight coefficients once for all batch rows in its tile.
template <int Group>
__global__ __launch_bounds__(256)
void k_lora_add_b(const void* b, const float* z, float* y,
                  int rows, int rank_pad, int batch, GgmlType dtype) {
    constexpr int rows_per_block = 256 / Group;
    const unsigned row = blockIdx.x * rows_per_block + threadIdx.x / Group;
    if (row >= static_cast<unsigned>(rows)) return;
    const int lane = threadIdx.x & (Group - 1);
    const int r = 8 * lane;
    const bool valid = r < rank_pad;
    quant::detail::LoraBVector weight{};
    if (valid) weight = lora_load_b8(b, static_cast<size_t>(row) * rank_pad + r, dtype);
    const int end = min(batch, static_cast<int>((blockIdx.y + 1) * 32));
    for (int token = static_cast<int>(blockIdx.y * 32); token < end; ++token) {
        float sum = valid ? lora_dot_b8(weight, z + static_cast<size_t>(token) * rank_pad + r) : 0.0f;
#pragma unroll
        for (int offset = Group / 2; offset > 0; offset >>= 1)
            sum += __shfl_xor(sum, offset, 32);
        if (lane == 0) y[static_cast<size_t>(token) * rows + row] += sum;
    }
}

// Wide ranks stream rank tiles through LDS and share each B row across 32 tokens.
__global__ __launch_bounds__(128)
void k_lora_add_b_wide(const void* b, const float* z, float* y,
                       int rows, int rank_pad, int batch, GgmlType dtype) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x & 31;
    const unsigned token = blockIdx.y * 32 + lane;
    const bool valid_row = row < static_cast<unsigned>(rows);
    const bool valid = valid_row && token < static_cast<unsigned>(batch);
    const size_t b_base = static_cast<size_t>(row) * rank_pad;
    const size_t z_base = static_cast<size_t>(token) * rank_pad;
    __shared__ float weights[4][32];
    float* tile = weights[threadIdx.x / 32];
    float sum = 0.0f;
    for (size_t first = 0; first < static_cast<size_t>(rank_pad); first += 32) {
        const unsigned count = min(32u, static_cast<unsigned>(rank_pad - first));
        if (valid_row && lane < count) tile[lane] = load_scalar(b, b_base + first + lane, dtype);
        __syncthreads();
        if (valid) {
            for (unsigned r = 0; r < count; ++r)
                sum = __builtin_fmaf(tile[r], z[z_base + first + r], sum);
        }
        __syncthreads();
    }
    if (valid) y[static_cast<size_t>(token) * rows + row] += sum;
}

} // namespace

LoraDevicePair::LoraDevicePair(const LoraPair& pair) : LoraDevicePair() {
    if (!pair.active()) return;
    cols_ = pair.cols();
    rows_ = pair.rows();
    rank_ = pair.rank();
    rank_pad_ = pair.rank_pad();
    scale_ = pair.effective_scale();
    a_dtype_ = pair.a_dtype();
    b_dtype_ = pair.b_dtype();

    const auto bytes = pair.device_bytes();
    const auto b_offset = pair.b_offset();
    check(hipMalloc(&a_, bytes), "allocation");
    b_ = static_cast<std::byte*>(a_) + b_offset;
    check(hipMemcpy(a_, pair.a_data().data(), pair.a_data().size(), hipMemcpyHostToDevice), "A upload");
    auto b_data = pair.b_data();
    std::vector<std::byte> padded;
    if (rank_ != rank_pad_) {
        padded.resize(bytes - b_offset);
        const size_t row_bytes = b_data.size() / rows_;
        const size_t row_stride = padded.size() / rows_;
        for (int row = 0; row < rows_; ++row)
            std::memcpy(padded.data() + row * row_stride, b_data.data() + row * row_bytes, row_bytes);
        b_data = padded;
    }
    check(hipMemcpy(b_, b_data.data(), b_data.size(), hipMemcpyHostToDevice), "B upload");
}

LoraDevicePair::~LoraDevicePair() {
    if (a_) (void)hipFree(a_);
}

LoraDevicePair::LoraDevicePair(LoraDevicePair&& other) noexcept {
    *this = std::move(other);
}

LoraDevicePair& LoraDevicePair::operator=(LoraDevicePair&& other) noexcept {
    if (this == &other) return *this;
    if (a_) (void)hipFree(a_);
    a_ = std::exchange(other.a_, nullptr);
    b_ = other.b_;
    cols_ = other.cols_;
    rows_ = other.rows_;
    rank_ = other.rank_;
    rank_pad_ = other.rank_pad_;
    scale_ = other.scale_;
    a_dtype_ = other.a_dtype_;
    b_dtype_ = other.b_dtype_;
    return *this;
}

quant::LoraOutputEpilogue LoraDevicePair::epilogue(const float* z) const {
    if (!active()) return {};
    return {b_, z, rank_pad_, b_dtype_};
}

void lora_project_a(const LoraDevicePair& pair, const float* x, float* z, int batch, hipStream_t stream) {
    if (!pair.active()) return;
    if (batch < 1 || batch > 2048 || !x || !z)
        throw std::invalid_argument("LoRA A projection requires valid buffers and batch in 1..2048");
    const dim3 grid(pair.rank_pad_, batch);
    auto launch = [&]<GgmlType Dtype>() {
        hipLaunchKernelGGL(k_lora_project_a<Dtype>, grid, dim3(128), 0, stream,
                           pair.a_, x, z, pair.cols_, pair.rank_, pair.scale_);
    };
    switch (pair.a_dtype_) {
        case GgmlType::F16:  launch.template operator()<GgmlType::F16>(); break;
        case GgmlType::BF16: launch.template operator()<GgmlType::BF16>(); break;
        case GgmlType::F32:  launch.template operator()<GgmlType::F32>(); break;
        default: throw std::logic_error("invalid LoRA A type");
    }
    check(hipGetLastError(), "A projection");
}

void lora_add_b(const LoraDevicePair& pair, const float* z, float* y, int batch, hipStream_t stream) {
    if (!pair.active()) return;
    if (batch < 1 || batch > 2048 || !z || !y)
        throw std::invalid_argument("LoRA B accumulation requires valid buffers and batch in 1..2048");
    const unsigned tiles = (batch + 31) / 32;
    auto launch = [&]<int Group>() {
        constexpr int rows_per_block = 256 / Group;
        hipLaunchKernelGGL(k_lora_add_b<Group>, dim3(1 + (pair.rows_ - 1) / rows_per_block, tiles),
                           dim3(256), 0, stream, pair.b_, z, y, pair.rows_, pair.rank_pad_, batch, pair.b_dtype_);
    };
    if (pair.rank_pad_ <= 32) {
        launch.template operator()<4>();
    } else if (pair.rank_pad_ <= 64) {
        launch.template operator()<8>();
    } else if (pair.rank_pad_ <= 128) {
        launch.template operator()<16>();
    } else if (pair.rank_pad_ <= quant::kLoraFusedMaxRankPad) {
        launch.template operator()<32>();
    } else {
        hipLaunchKernelGGL(k_lora_add_b_wide, dim3(1 + (pair.rows_ - 1) / 4, tiles), dim3(128), 0, stream,
                           pair.b_, z, y, pair.rows_, pair.rank_pad_, batch, pair.b_dtype_);
    }
    check(hipGetLastError(), "B accumulation");
}

} // namespace g4
