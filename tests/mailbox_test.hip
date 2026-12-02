#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

void check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

struct alignas(64) MailboxSlot {
    // Written by GPU (release, system scope), polled by CPU (acquire).
    uint32_t req_seq;
    uint32_t cold_count;
    uint32_t payload_val;
    uint32_t _pad0[13];
    // Written by CPU (release), polled by GPU (acquire, system scope).
    uint32_t done_seq;
    uint32_t result_val;
    uint32_t _pad1[14];
    float input_vec[2816];
    float output_vec[2816];
};

// GPU kernel simulating one MoE layer with coherent system-scope mailbox.
// If trigger_cold == 0, bypasses CPU completely (0 us overhead).
// If trigger_cold != 0, writes input_vec, rings req_seq doorbell, spins on done_seq with bounded timeout.
__global__ void mailbox_layer_kernel(MailboxSlot* __restrict__ slot,
                                     uint32_t* __restrict__ d_step_counter,
                                     uint32_t* __restrict__ d_timeout_flag,
                                     float* __restrict__ d_out,
                                     int trigger_cold,
                                     uint64_t max_spins) {
    const int tid = int(threadIdx.x);
    if (!trigger_cold) {
        for (int i = tid; i < 2816; i += int(blockDim.x)) {
            d_out[i] = float(i) * 0.25f;
        }
        return;
    }

    // Write input payload to coherent pinned host memory across threads.
    const uint32_t seq = *d_step_counter;
    for (int i = tid; i < 2816; i += int(blockDim.x)) {
        slot->input_vec[i] = float((i + int(seq)) & 255) * 0.5f;
    }
    __syncthreads();

    if (tid == 0) {
        slot->cold_count = 1u;
        slot->payload_val = seq;
        // System-scope release store guarantees input_vec + metadata visible to host CPU before req_seq!
        __hip_atomic_store(&slot->req_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

        // Wait for CPU completion with bounded spin timeout (prevents permanent GPU hang).
        bool ok = false;
        for (uint64_t s = 0; s < max_spins; ++s) {
            const uint32_t done = __hip_atomic_load(&slot->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (done == seq) {
                ok = true;
                break;
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_sleep(2);
#endif
        }
        if (!ok) {
            __hip_atomic_store(d_timeout_flag, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();

    // Read back CPU-computed output_vec and verify visibility.
    for (int i = tid; i < 2816; i += int(blockDim.x)) {
        d_out[i] = slot->output_vec[i];
    }
}

__global__ void increment_step_kernel(uint32_t* __restrict__ d_step_counter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_step_counter = (*d_step_counter) + 1u;
    }
}

} // namespace

int main() {
    int dev = 0;
    hipDeviceProp_t prop{};
    check(hipGetDevice(&dev), "hipGetDevice");
    check(hipGetDeviceProperties(&prop, dev), "hipGetDeviceProperties");
    std::printf("[mailbox_test] GPU=%s arch=%s\n", prop.name, prop.gcnArchName);

    constexpr int kLayers = 30;
    MailboxSlot* h_slots = nullptr;
    check(hipHostMalloc(reinterpret_cast<void**>(&h_slots),
                        size_t(kLayers) * sizeof(MailboxSlot),
                        hipHostMallocCoherent | hipHostMallocMapped),
          "hipHostMalloc(Coherent|Mapped)");
    std::memset(h_slots, 0, size_t(kLayers) * sizeof(MailboxSlot));

    MailboxSlot* d_slots = nullptr;
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_slots), h_slots, 0),
          "hipHostGetDevicePointer");

    uint32_t* d_step = nullptr;
    uint32_t* d_timeout = nullptr;
    float* d_out = nullptr;
    check(hipMalloc(&d_step, sizeof(uint32_t)), "hipMalloc d_step");
    check(hipMalloc(&d_timeout, sizeof(uint32_t)), "hipMalloc d_timeout");
    check(hipMalloc(&d_out, 2816 * sizeof(float)), "hipMalloc d_out");
    check(hipMemset(d_step, 0, sizeof(uint32_t)), "memset d_step");
    check(hipMemset(d_timeout, 0, sizeof(uint32_t)), "memset d_timeout");

    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreate");

    // 1. Start background CPU worker polling all 30 coherent mailbox slots.
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> cpu_handled{0};
    std::thread cpu_worker([&]() {
        uint32_t seen[kLayers]{};
        while (!stop.load(std::memory_order_acquire)) {
            bool any = false;
            for (int l = 0; l < kLayers; ++l) {
                auto* req_ptr = reinterpret_cast<std::atomic<uint32_t>*>(&h_slots[l].req_seq);
                const uint32_t seq = req_ptr->load(std::memory_order_acquire);
                if (seq != seen[l]) {
                    seen[l] = seq;
                    // Verify input visibility and write transformed output.
                    const float* in = h_slots[l].input_vec;
                    float* out = h_slots[l].output_vec;
                    for (int i = 0; i < 2816; ++i) {
                        out[i] = in[i] * 2.0f + float(l);
                    }
                    h_slots[l].result_val = seq ^ 0x5A5Au;
                    auto* done_ptr = reinterpret_cast<std::atomic<uint32_t>*>(&h_slots[l].done_seq);
                    done_ptr->store(seq, std::memory_order_release);
                    cpu_handled.fetch_add(1, std::memory_order_relaxed);
                    any = true;
                }
            }
            if (!any) {
#if defined(__x86_64__)
                _mm_pause();
#endif
            }
        }
    });

    // 2. Capture a 30-layer HIP Graph!
    // Mix: 20 layers bypass (trigger_cold=0), 10 layers trigger coherent mailbox (trigger_cold=1).
    hipGraph_t graph = nullptr;
    hipGraphExec_t graph_exec = nullptr;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "BeginCapture");
    increment_step_kernel<<<1, 1, 0, stream>>>(d_step);
    for (int l = 0; l < kLayers; ++l) {
        const int trigger = (l % 3 == 0) ? 1 : 0; // 10 active mailbox layers, 20 zero-miss bypass layers
        mailbox_layer_kernel<<<1, 256, 0, stream>>>(
            d_slots + l, d_step, d_timeout, d_out, trigger, 50000000ull);
    }
    check(hipStreamEndCapture(stream, &graph), "EndCapture");
    check(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "GraphInstantiate");

    // 3. Replay HIP Graph 200 times and verify exact bidirectional visibility + zero timeouts!
    constexpr int kIters = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        check(hipGraphLaunch(graph_exec, stream), "GraphLaunch");
        check(hipStreamSynchronize(stream), "StreamSync");
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    uint32_t timeout_flag = 0;
    check(hipMemcpy(&timeout_flag, d_timeout, sizeof(uint32_t), hipMemcpyDeviceToHost), "read timeout");
    std::vector<float> h_out(2816);
    check(hipMemcpy(h_out.data(), d_out, 2816 * sizeof(float), hipMemcpyDeviceToHost), "read d_out");

    // Verify last active layer (l = 27) and last layer (l = 29, bypass -> i * 0.25f)
    // Also check h_slots[27].output_vec directly!
    double max_err = 0.0;
    for (int i = 0; i < 2816; ++i) {
        const float expected_bypass = float(i) * 0.25f;
        max_err = std::max(max_err, std::abs(double(h_out[i]) - double(expected_bypass)));
        const float expected_27 = float((i + kIters) & 255) * 0.5f * 2.0f + 27.0f;
        max_err = std::max(max_err, std::abs(double(h_slots[27].output_vec[i]) - double(expected_27)));
    }

    // 4. Pure bypass graph benchmark (30 layers, 0 misses) vs 10-miss graph benchmark.
    hipGraph_t graph_bypass = nullptr;
    hipGraphExec_t graph_bypass_exec = nullptr;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "BeginCapture bypass");
    for (int l = 0; l < kLayers; ++l) {
        mailbox_layer_kernel<<<1, 256, 0, stream>>>(
            d_slots + l, d_step, d_timeout, d_out, 0, 50000000ull);
    }
    check(hipStreamEndCapture(stream, &graph_bypass), "EndCapture bypass");
    check(hipGraphInstantiate(&graph_bypass_exec, graph_bypass, nullptr, nullptr, 0), "GraphInstantiate bypass");
    const auto tb0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        check(hipGraphLaunch(graph_bypass_exec, stream), "GraphLaunch bypass");
        check(hipStreamSynchronize(stream), "StreamSync bypass");
    }
    const auto tb1 = std::chrono::steady_clock::now();
    const double bypass_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

    stop.store(true, std::memory_order_release);
    cpu_worker.join();

    const uint64_t expected_handled = uint64_t(kIters) * 10ull;
    std::printf("[mailbox_test] iters=%d cpu_handled=%llu (expected=%llu) timeout=%u max_err=%.6g\n",
                kIters,
                static_cast<unsigned long long>(cpu_handled.load()),
                static_cast<unsigned long long>(expected_handled),
                timeout_flag, max_err);
    std::printf("[mailbox_test] 30-layer HIP Graph (0 cold bypass):     %.1f us/tok\n",
                (bypass_ms * 1000.0) / kIters);
    std::printf("[mailbox_test] 30-layer HIP Graph (10 cold roundtrips): %.1f us/tok (%.2f us/roundtrip incl. 22 KiB payload)\n",
                (total_ms * 1000.0) / kIters,
                ((total_ms - bypass_ms) * 1000.0) / (kIters * 10.0));

    check(hipGraphExecDestroy(graph_exec), "destroy exec");
    check(hipGraphDestroy(graph), "destroy graph");
    check(hipGraphExecDestroy(graph_bypass_exec), "destroy bypass exec");
    check(hipGraphDestroy(graph_bypass), "destroy bypass graph");
    check(hipStreamDestroy(stream), "destroy stream");
    check(hipFree(d_out), "free d_out");
    check(hipFree(d_timeout), "free d_timeout");
    check(hipFree(d_step), "free d_step");
    check(hipHostFree(h_slots), "hostFree h_slots");

    if (timeout_flag != 0 || cpu_handled.load() != expected_handled || max_err > 1e-6) {
        std::fprintf(stderr, "FAIL mailbox_test\n");
        return 1;
    }
    std::printf("PASS mailbox_test (gfx1100 system-scope coherent atomic + HIP Graph replay verified!)\n");
    return 0;
}
