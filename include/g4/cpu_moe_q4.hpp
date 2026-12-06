#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace g4 {

enum class CpuMoeIsa {
    scalar,
    avx2,        // AVX2 + FMA + F16C (AMD Zen 3+, Intel 10th-14th gen+)
    avx512,      // AVX-512F + BW + VL + F16C + FMA (Zen 4/5, Intel 11th+/Xeon)
    avx512_vnni, // AVX-512F + BW + VL + VNNI + F16C + FMA (Zen 4/5, Intel 11th+/Xeon)
};

enum class CpuMoePrecision {
    fp32,   // Exact FP32 Q4_0 dequant + FMA reference
    q8_act, // Q8_0 per-32-element activation quantization + integer dot (AVX2 vpmaddubsw / AVX-512 vpdpbusd)
};

// Runtime CPUID detection (with optional G4_CPU_ISA=scalar|avx2|avx512|avx512_vnni override).
CpuMoeIsa detect_cpu_moe_isa() noexcept;
const char* cpu_moe_isa_name(CpuMoeIsa isa) noexcept;

// Default precision (defaults to exact fp32; checks G4_CPU_Q8_ACT=1|true|on|q8 for opt-in Q8_0).
CpuMoePrecision detect_cpu_moe_precision(CpuMoeIsa isa) noexcept;
const char* cpu_moe_precision_name(CpuMoePrecision prec) noexcept;

// Recommended default CPU thread budget for MoE offload & parallel vision decode.
uint32_t default_cpu_moe_threads() noexcept;

// Available system RAM in bytes (Linux /proc/meminfo MemAvailable, Windows GlobalMemoryStatusEx; 0 if unknown).
uint64_t query_available_host_ram_bytes() noexcept;

// Single cold expert FFN task:
//   gate_up_q4: [2 * intermediate_dim, hidden_dim] Q4_0 (rows 0..I-1 gate, I..2I-1 up)
//   down_q4:    [hidden_dim, intermediate_dim]     Q4_0
//   input:      [hidden_dim] FP32 (post pre_ffw_norm_2)
//   output:     [hidden_dim] FP32 (raw unscaled expert down output; caller applies
//               ffn_down_exps_scale and route_weight in exact top-8 order)
struct CpuMoeTask {
    const void* gate_up_q4 = nullptr;
    const void* down_q4 = nullptr;
    const float* input = nullptr;
    float* output = nullptr;
};

// Single-threaded execution of one Gemma 4 MoE expert (used for unit tests & parity).
void cpu_moe_q4_expert_single(const CpuMoeTask& task,
                              int hidden_dim,
                              int intermediate_dim,
                              CpuMoeIsa isa,
                              CpuMoePrecision precision = CpuMoePrecision::fp32);

// Persistent lock-free adaptive-spin thread pool bounded to `--cpu-threads`.
// Supports single-barrier fused execution for multi-expert batches and multi-token
// weight reuse when multiple tasks share the same expert weights (B=2..4 decode).
class CpuMoePool {
public:
    explicit CpuMoePool(uint32_t num_threads = 0,
                        CpuMoeIsa isa = detect_cpu_moe_isa(),
                        CpuMoePrecision precision = CpuMoePrecision::fp32);
    ~CpuMoePool();

    CpuMoePool(const CpuMoePool&) = delete;
    CpuMoePool& operator=(const CpuMoePool&) = delete;

    uint32_t num_threads() const noexcept;
    CpuMoeIsa isa() const noexcept;
    CpuMoePrecision precision() const noexcept;

    // Execute disjoint row ranges on this pool and join before returning.
    using RowFunction = void (*)(void*, size_t, size_t) noexcept;
    void run_rows(size_t rows, RowFunction fn, void* context);

    // Execute a batch of cold expert tasks in parallel using up to num_threads() threads.
    // All pointers must remain valid until run_experts returns.
    void run_experts(std::span<const CpuMoeTask> tasks,
                     int hidden_dim = 2816,
                     int intermediate_dim = 704);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace g4
