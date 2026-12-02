#pragma once

#include "g4/gpu_arch.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace g4 {

// Execution parallelism topology for single-GPU and future multi-GPU (TP/PP) runs.
enum class ParallelMode : uint8_t {
    single = 0,
    tensor_parallel = 1,
    pipeline_parallel = 2,
};

inline constexpr const char* parallel_mode_name(ParallelMode mode) noexcept {
    switch (mode) {
        case ParallelMode::single:            return "single";
        case ParallelMode::tensor_parallel:   return "tensor_parallel";
        case ParallelMode::pipeline_parallel: return "pipeline_parallel";
        default:                              return "unknown";
    }
}

// Half-open transformer block range [begin, end) assigned to a pipeline stage or shard.
struct LayerRange {
    uint32_t begin = 0;
    uint32_t end = 0;

    constexpr uint32_t count() const noexcept { return end > begin ? (end - begin) : 0u; }
    constexpr bool empty() const noexcept { return begin >= end; }
    constexpr bool contains(uint32_t layer) const noexcept { return layer >= begin && layer < end; }

    static constexpr LayerRange full(uint32_t total_layers) noexcept {
        return LayerRange{0u, total_layers};
    }

    // Evenly partitions [0, total_layers) across `pp_size` pipeline stages.
    static constexpr LayerRange partition(uint32_t total_layers, uint32_t stage, uint32_t pp_size) noexcept {
        if (pp_size <= 1u || stage >= pp_size) return full(total_layers);
        const uint32_t base = total_layers / pp_size;
        const uint32_t rem = total_layers % pp_size;
        const uint32_t b = stage * base + (stage < rem ? stage : rem);
        const uint32_t e = b + base + (stage < rem ? 1u : 0u);
        return LayerRange{b, e};
    }
};

// Per-device placement descriptor supporting homogeneous and heterogeneous multi-GPU hosts
// (e.g. 24 GB RDNA3 gfx1100 + 32 GB RDNA4 gfx1201 in the same process).
struct DeviceShard {
    int device_id = 0;
    GpuArchFamily arch = GpuArchFamily::unknown;
    uint64_t vram_budget_bytes = 0;
    LayerRange layers{};
};

// Returns true iff at least two shards declare distinct known GPU architecture families.
inline bool is_heterogeneous_topology(const std::vector<DeviceShard>& shards) noexcept {
    GpuArchFamily first_known = GpuArchFamily::unknown;
    for (const auto& shard : shards) {
        if (shard.arch == GpuArchFamily::unknown) continue;
        if (first_known == GpuArchFamily::unknown) {
            first_known = shard.arch;
        } else if (shard.arch != first_known) {
            return true;
        }
    }
    return false;
}

// Multi-GPU configuration seam carried by ModelOptions.
// Default state (mode = single, empty device_ids, tp_size = 1, pp_size = 1) incurs zero overhead.
struct ParallelConfig {
    ParallelMode mode = ParallelMode::single;
    std::vector<int> device_ids;        // Empty = active HIP device; 1 entry = explicit single GPU.
    uint32_t tp_size = 1;
    uint32_t pp_size = 1;
    std::vector<uint32_t> layer_splits; // Optional per-stage layer counts for asymmetric PP splits.
    bool allow_heterogeneous_arch = true;

    bool is_single_gpu() const noexcept {
        return mode == ParallelMode::single &&
               tp_size <= 1u &&
               pp_size <= 1u &&
               device_ids.size() <= 1u;
    }

    uint32_t world_size() const noexcept {
        if (mode == ParallelMode::single) return 1u;
        const uint32_t tp = tp_size > 0u ? tp_size : 1u;
        const uint32_t pp = pp_size > 0u ? pp_size : 1u;
        return tp * pp;
    }
};

// Zero-overhead collective communication seam for future Tensor/Pipeline Parallelism.
// Single-GPU execution binds SingleGpuComm, whose collectives are compile-time no-ops.
class ICollectiveComm {
public:
    virtual ~ICollectiveComm() = default;

    virtual uint32_t rank() const noexcept = 0;
    virtual uint32_t world_size() const noexcept = 0;
    virtual bool is_single() const noexcept { return world_size() <= 1u; }

    // In-place sum all-reduce of `count` FP32 elements on `stream`.
    virtual void all_reduce_sum_f32(float* device_buf, size_t count, hipStream_t stream) = 0;
    // Point-to-point activation handoff hooks for Pipeline Parallelism.
    virtual void send_f32(const float* device_buf, size_t count, uint32_t dst_rank, hipStream_t stream) = 0;
    virtual void recv_f32(float* device_buf, size_t count, uint32_t src_rank, hipStream_t stream) = 0;
    // Stream barrier across participating ranks.
    virtual void barrier(hipStream_t stream) = 0;
};

// Default single-GPU communicator: every collective is a zero-cost no-op.
class SingleGpuComm final : public ICollectiveComm {
public:
    uint32_t rank() const noexcept override { return 0u; }
    uint32_t world_size() const noexcept override { return 1u; }
    bool is_single() const noexcept override { return true; }

    void all_reduce_sum_f32(float*, size_t, hipStream_t) noexcept override {}
    void send_f32(const float*, size_t, uint32_t, hipStream_t) noexcept override {}
    void recv_f32(float*, size_t, uint32_t, hipStream_t) noexcept override {}
    void barrier(hipStream_t) noexcept override {}
};

} // namespace g4
