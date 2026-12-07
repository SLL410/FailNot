#pragma once

#include "g4/cpu_moe_q4.hpp"
#include "g4/gguf.hpp"
#include "g4/model.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace g4::qwen4 {

inline void offload_check(hipError_t error, const char* operation) {
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("Qwen4 offload ") + operation + ": " + hipGetErrorString(error));
    }
}

inline bool offload_env_flag(const char* name, bool fallback) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

inline size_t offload_env_size(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(v, &end, 10);
    if (!end || *end != '\0') return 0;
    return static_cast<size_t>(val);
}

inline double offload_env_double(const char* name, double fallback) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const double val = std::strtod(v, &end);
    if (!end || *end != '\0' || !std::isfinite(val)) return fallback;
    return val;
}

enum class VmmInitPolicy : uint8_t {
    reverse = 0,
    spread_tail = 1,
};

inline VmmInitPolicy parse_vmm_init_policy() noexcept {
    const char* v = std::getenv("G4_QWEN4_VMM_INIT_POLICY");
    if (v && std::strcmp(v, "spread_tail") == 0) {
        return VmmInitPolicy::spread_tail;
    }
    return VmmInitPolicy::reverse;
}

// Plain POD telemetry for Expert Cache placement, swaps, online promotion, VMM remaps, and memory budgets.
// Prompt content must never be recorded here.
struct ExpertCacheTelemetry {
    uint64_t placement_gen = 1;
    uint64_t total_swaps = 0;
    uint64_t mirror_verified_swaps = 0;
    uint64_t d2h_snapshot_swaps = 0;
    uint64_t online_enqueued = 0;
    uint64_t online_committed = 0;
    uint64_t online_cancelled = 0;
    uint64_t online_skipped_busy = 0;
    uint64_t online_failed_restored = 0;
    uint64_t online_failed_corrupt = 0;

    uint64_t prefill_routed_assignments = 0;
    uint64_t decode_routed_assignments = 0;
    uint64_t decode_gpu_assignments = 0;
    uint64_t decode_cpu_assignments = 0;
    uint64_t prefill_dma_assignments = 0;
    uint64_t decode_token_layers_total = 0;
    uint64_t decode_token_layers_with_cpu = 0;

    uint64_t h2d_bytes_swap = 0;
    uint64_t d2h_bytes_swap = 0;
    uint64_t h2d_bytes_online = 0;
    uint64_t d2d_bytes_online = 0;
    uint64_t vmm_evict_d2h_bytes = 0;
    uint64_t vmm_promote_h2d_bytes = 0;

    uint64_t online_staging_bytes = 0;
    uint64_t pinned_mirror_bytes = 0;
    uint64_t fixed_expert_bytes = 0;
    uint64_t mapped_kv_bytes = 0;
    uint64_t available_handles = 0;

    uint64_t vmm_cross_layer_swaps = 0;
    uint64_t mailbox_wait_us = 0;
    uint64_t online_commit_us = 0;
    uint64_t rebalance_us = 0;
    bool unhealthy = false;
};

enum class PromotionSource : uint8_t {
    decode = 0,
    prefill = 1,
};

struct PromotionCandidate {
    unsigned layer = 0;
    unsigned promote_logical = 0;
    unsigned victim_logical = 0;
    unsigned phys_cold = 0;
    unsigned phys_hot = 0;
    uint64_t promote_hits = 0;
    uint64_t victim_hits = 0;
    double score = 0.0;
    PromotionSource source = PromotionSource::decode;
};

struct PromotionPolicyConfig {
    uint64_t admit_margin = 2;
    double admit_ratio = 1.0;
    bool probation = false;
    bool cost_aware = false;
};

enum class OnlinePollStatus : uint8_t {
    none = 0,
    h2d_pending = 1,
    ready_to_commit = 2,
    stale_cancelled = 3,
};

struct PendingPromotion {
    bool active = false;
    unsigned layer = 0;
    unsigned promote_logical = 0;
    unsigned victim_logical = 0;
    unsigned phys_cold = 0;
    unsigned phys_hot = 0;
    uint64_t expected_gen = 0;
    std::array<size_t, 3> plane_bytes{};
    std::array<const uint8_t*, 3> pinned_src{};
    bool victim_mirror_verified = false;
    bool h2d_event_recorded = false;
    bool commit_event_recorded = false;
    PromotionSource source = PromotionSource::decode;
};

// Default HIP copy/event operations for drained swaps and bounded online promotion.
// Synthetic tests may supply a mock CopyOps implementing the same methods for deterministic fault injection.
struct DefaultCopyOps {
    hipError_t h2d(void* dst, const void* src, size_t bytes) const noexcept {
        return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
    }
    hipError_t d2h(void* dst, const void* src, size_t bytes) const noexcept {
        return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
    }
    hipError_t h2d_async(void* dst, const void* src, size_t bytes, hipStream_t stream) const noexcept {
        return hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream);
    }
    hipError_t d2d_async(void* dst, const void* src, size_t bytes, hipStream_t stream) const noexcept {
        return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
    }
    hipError_t d2h_async(void* dst, const void* src, size_t bytes, hipStream_t stream) const noexcept {
        return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream);
    }
    hipError_t event_record(hipEvent_t ev, hipStream_t stream) const noexcept {
        return hipEventRecord(ev, stream);
    }
    hipError_t event_query(hipEvent_t ev) const noexcept {
        return hipEventQuery(ev);
    }
    hipError_t event_synchronize(hipEvent_t ev) const noexcept {
        return hipEventSynchronize(ev);
    }
    hipError_t stream_synchronize(hipStream_t stream) const noexcept {
        return hipStreamSynchronize(stream);
    }
};

// Pinned host buffer with 64-byte aligned pageable fallback (matches Gemma 4 PinnedHostBuf).
struct PinnedHostBuf {
    void* p = nullptr;
    size_t bytes = 0;
    bool hip_pinned = false;

    PinnedHostBuf() = default;
    explicit PinnedHostBuf(size_t n) : bytes(n) {
        if (!n) return;
        if (hipHostMalloc(&p, n, hipHostMallocDefault) == hipSuccess) {
            hip_pinned = true;
            return;
        }
        (void)hipGetLastError();
        const size_t aligned_n = (n + 63u) & ~size_t(63u);
#ifdef _WIN32
        p = _aligned_malloc(aligned_n, 64);
#else
        p = std::aligned_alloc(64, aligned_n);
#endif
        if (!p) {
            bytes = 0;
            throw std::bad_alloc();
        }
        hip_pinned = false;
    }
    ~PinnedHostBuf() { reset(); }
    PinnedHostBuf(const PinnedHostBuf&) = delete;
    PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;
    PinnedHostBuf(PinnedHostBuf&& o) noexcept : p(o.p), bytes(o.bytes), hip_pinned(o.hip_pinned) {
        o.p = nullptr;
        o.bytes = 0;
        o.hip_pinned = false;
    }
    PinnedHostBuf& operator=(PinnedHostBuf&& o) noexcept {
        if (this != &o) {
            reset();
            p = o.p;
            bytes = o.bytes;
            hip_pinned = o.hip_pinned;
            o.p = nullptr;
            o.bytes = 0;
            o.hip_pinned = false;
        }
        return *this;
    }
    uint8_t* data() const noexcept { return static_cast<uint8_t*>(p); }
    void reset() noexcept {
        if (!p) return;
        if (hip_pinned) (void)hipHostFree(p);
#ifdef _WIN32
        else _aligned_free(p);
#else
        else std::free(p);
#endif
        p = nullptr;
        bytes = 0;
        hip_pinned = false;
    }
};

// Queries device-only HIP Virtual Memory Management support and minimum allocation granularity.
// Optional G4_QWEN4_VMM_MIN_GRAN (bytes, power of two) raises the effective granularity for testing
// 64 KiB / 2 MiB driver geometries on finer-grained ROCm systems.
inline bool query_vmm_granularity(int& dev_out, size_t& gran_out) noexcept {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    int supported = 0;
    if (hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess ||
        !supported) {
        return false;
    }
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    size_t gran = 0;
    if (hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0) {
        return false;
    }
    if (const size_t min_g = offload_env_size("G4_QWEN4_VMM_MIN_GRAN"); min_g > gran) {
        gran = ((min_g + gran - 1u) / gran) * gran;
    }
    dev_out = dev;
    gran_out = gran;
    return true;
}

inline bool query_coherent_mailbox_supported() noexcept {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    int supported = 0;
    if (hipDeviceGetAttribute(&supported, hipDeviceAttributeHostNativeAtomicSupported, dev) != hipSuccess ||
        !supported) {
        return false;
    }
    return true;
}

class ReservedAddress {
public:
    ReservedAddress() noexcept = default;
    ReservedAddress(size_t bytes, size_t granularity) : size_(bytes) {
        if (size_) {
            offload_check(hipMemAddressReserve(&address_, size_, granularity, nullptr, 0), "reserve VA");
        }
    }
    ~ReservedAddress() {
        if (address_) (void)hipMemAddressFree(address_, size_);
    }
    ReservedAddress(const ReservedAddress&) = delete;
    ReservedAddress& operator=(const ReservedAddress&) = delete;
    ReservedAddress(ReservedAddress&& o) noexcept : size_(o.size_), address_(o.address_) {
        o.size_ = 0;
        o.address_ = nullptr;
    }
    ReservedAddress& operator=(ReservedAddress&& o) noexcept {
        if (this != &o) {
            if (address_) (void)hipMemAddressFree(address_, size_);
            size_ = o.size_;
            address_ = o.address_;
            o.size_ = 0;
            o.address_ = nullptr;
        }
        return *this;
    }
    uint8_t* data() const noexcept { return static_cast<uint8_t*>(address_); }
    size_t size() const noexcept { return size_; }

private:
    size_t size_ = 0;
    void* address_ = nullptr;
};

struct ElasticGeometry {
    size_t vmm_gran = 0;
    size_t unit_bytes = 0;
    uint32_t pages_per_slab = 0;
    uint32_t group_experts = 16;
    size_t kv_max_blocks_k = 0;
    size_t kv_max_blocks_v = 0;
    size_t kv_max_handles = 0;
    size_t kv_min_handles = 0;
};

struct ElasticLayoutPreview {
    ElasticGeometry geometry{};
    VmmInitPolicy policy = VmmInitPolicy::reverse;
    std::array<uint32_t, 40> fixed_hot{};
    std::array<uint32_t, 40> initial_hot{};
    std::array<uint32_t, 40> elastic_group_count{};
    size_t total_elastic_groups = 0;
    size_t total_pool_handles = 0;
    uint64_t fixed_prefix_bytes = 0;
    uint64_t committed_vram_bytes = 0;
    uint32_t max_slabs = 0;
    uint32_t initial_mapped_slabs = 0;
    uint32_t initial_cold_experts = 0;
    uint32_t initial_evicted_groups = 0;
};

inline size_t div_ceil_sz(size_t a, size_t b) noexcept {
    return b ? ((a + b - 1u) / b) : 0u;
}

// Pure geometry computation supporting arbitrary VMM granularities (4 KiB, 64 KiB, 2 MiB, ...)
// and all KV formats (f16, f32, q8_0, q4_0, mixed K8V4) without LCM blowup or stride padding.
inline ElasticGeometry compute_elastic_geometry(size_t vmm_gran, uint32_t total_pages,
                                                size_t k_page, size_t v_page,
                                                uint64_t initial_headroom_bytes,
                                                size_t min_expert_plane_stride,
                                                unsigned attention_layers = 10u,
                                                unsigned experts = 256u) noexcept {
    ElasticGeometry g{};
    if (!vmm_gran || !total_pages || !k_page || !v_page) return g;
    g.vmm_gran = vmm_gran;

    const size_t total_planes = size_t(attention_layers) * 2u;
    const uint64_t max_kv_raw = uint64_t(attention_layers) * uint64_t(total_pages) * uint64_t(k_page + v_page);

    // Choose unit_bytes as a power-of-two multiple of vmm_gran keeping pool handles bounded (<= 2048)
    // while allowing 1 initial KV slab to fit inside initial_headroom_bytes when headroom permits.
    constexpr size_t kMaxHandles = 2048u;
    constexpr size_t kMaxUnit = 8ull << 20;
    size_t unit = vmm_gran;
    while (unit < kMaxUnit && (max_kv_raw / unit) > kMaxHandles) {
        unit <<= 1u;
    }
    // Raise small granularities (e.g. 4 KiB) up to an efficient slab unit (512 KiB..2 MiB)
    // without exceeding what fits 1 block per KV plane in initial_headroom_bytes.
    const size_t target_max_unit = (max_kv_raw >= (256ull << 20)) ? (2ull << 20) : (512ull << 10);
    while (unit < target_max_unit) {
        const size_t next = unit << 1u;
        if (initial_headroom_bytes > 0 && uint64_t(next) * total_planes > initial_headroom_bytes) {
            break;
        }
        unit = next;
    }
    g.unit_bytes = unit;

    // Pick pages_per_slab targeting 16..40 MiB per slab (or 1 unit per max KV plane for smaller budgets).
    const size_t max_plane_page = std::max(k_page, v_page);
    const uint32_t min_pages = static_cast<uint32_t>(std::max<size_t>(1u, unit / max_plane_page));
    const size_t per_page_all = size_t(attention_layers) * (k_page + v_page);
    const size_t target_slab_bytes = (initial_headroom_bytes > 0 && initial_headroom_bytes < (32ull << 20))
        ? size_t(initial_headroom_bytes)
        : size_t(32ull << 20);
    uint32_t pps = static_cast<uint32_t>(std::max<size_t>(min_pages, (target_slab_bytes / per_page_all / min_pages) * min_pages));
    pps = std::min(pps, total_pages);
    if (pps == 0) pps = 1u;
    g.pages_per_slab = pps;

    // Pick group_experts (power-of-two divisor of 256, >= 16) so every evicted group releases >= 1 unit handle
    // even on coarse 2 MiB / 4 MiB granularities.
    uint32_t grp = 16u;
    if (min_expert_plane_stride > 0) {
        while (grp < experts && size_t(grp) * min_expert_plane_stride < unit) {
            grp <<= 1u;
        }
    }
    g.group_experts = std::min(grp, experts);

    g.kv_max_blocks_k = div_ceil_sz(size_t(total_pages) * k_page, unit);
    g.kv_max_blocks_v = div_ceil_sz(size_t(total_pages) * v_page, unit);
    g.kv_max_handles = size_t(attention_layers) * (g.kv_max_blocks_k + g.kv_max_blocks_v);

    const size_t min_p = std::min<size_t>(pps, total_pages);
    g.kv_min_handles = size_t(attention_layers) *
                       (div_ceil_sz(min_p * k_page, unit) + div_ceil_sz(min_p * v_page, unit));
    return g;
}

// Device-only VMM Elastic KV <-> Expert shared pool PLUS non-VMM static offload fallback.
// - Pre-allocates uniform device physical handles (hipMemLocationTypeDevice only; zero runtime
//   hipMemCreate/hipMemRelease churn and zero hipMemLocationTypeHost dependency).
// - Supports arbitrary VMM granularities (4 KiB, 64 KiB, 2 MiB, ...) and all 21 GGML dtypes by
//   unmapping only full tail unit_bytes blocks beyond hot_count_[l] * stride[l][p].
// - Supports both pre-mirrored (0-copy eviction) and lazy-d2h (G4_ELASTIC_LAZY_D2H=1) modes.
// - Maintains logical <-> physical expert permutation tables (perm_, inv_perm_) and live routing
//   hit counters for Gemma 4-style W-TinyLFU rebalance_expert_cache() without altering any quantized
//   HIP kernel.
class ExpertOffload {
public:
    static constexpr unsigned layers = 40;
    static constexpr unsigned experts = 256;
    static constexpr unsigned planes = 3;
    static constexpr unsigned attention_layers = 10;
    static constexpr auto kReclaimCooldown = std::chrono::seconds(2);
    using Strides = std::array<std::array<size_t, planes>, layers>;
    using Clock = std::chrono::steady_clock;

    static constexpr uint32_t kDefaultDmaBatch = 8u;
    static constexpr uint64_t kDefaultDecodeAgeRoutes = uint64_t(layers) * 8ull * 256ull; // ~256 decode token-steps
    static constexpr size_t kDefaultPromoQueueCap = 8u;

    static size_t align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

    static uint64_t online_staging_required_bytes(const Strides& stride) noexcept {
        std::array<size_t, planes> max_s{};
        for (const auto& l : stride) {
            for (unsigned p = 0; p < planes; ++p) max_s[p] = std::max(max_s[p], l[p]);
        }
        uint64_t total = 0;
        for (unsigned p = 0; p < planes; ++p) total += align256(max_s[p]);
        return total;
    }

    static uint64_t offload_meta_device_bytes() noexcept {
        // d_perm_[40][256] (40 KiB) + d_expert_hits_[40][256] (40 KiB) +
        // d_hot_count_[40] + d_has_cold_[40] + d_perm_ids_[32] + d_step_seq_[1] + d_timeout_[1]
        uint64_t b = 0;
        b += align256(size_t(layers) * experts * sizeof(int32_t));
        b += align256(size_t(layers) * experts * sizeof(uint32_t));
        b += align256(size_t(layers) * sizeof(uint32_t));
        b += align256(size_t(layers) * sizeof(uint32_t));
        b += align256(32u * sizeof(int32_t));
        b += align256(64u * sizeof(uint32_t));
        b += align256(4u * 8u * 2048u * sizeof(float)); // Cold down projections indexed by routing slot.
        return b;
    }

    static uint64_t prefill_dma_staging_bytes(const Strides& stride, uint32_t dma_batch) noexcept {
        if (!dma_batch) return 0;
        std::array<size_t, planes> max_s{};
        for (const auto& l : stride) {
            for (unsigned p = 0; p < planes; ++p) max_s[p] = std::max(max_s[p], l[p]);
        }
        uint64_t one = 0;
        for (unsigned p = 0; p < planes; ++p) one += align256(size_t(dma_batch) * max_s[p]);
        return 2ull * one; // Double-buffered async DMA staging.
    }

    static uint32_t prefill_dma_batch_for_budget(const Strides& stride, uint64_t budget) noexcept {
        for (uint32_t batch = kDefaultDmaBatch; batch > 1u; batch /= 2u) {
            if (prefill_dma_staging_bytes(stride, batch) <= budget) return batch;
        }
        return 1u;
    }

    ExpertOffload(ModelInspection& plan, const Strides& stride, uint64_t available,
                  uint32_t manual, bool want_elastic, bool automatic, bool need_prefill_dma,
                  size_t k_page, size_t v_page, uint64_t vision_borrow_split_bytes = 0)
        : stride_(stride), pages_(plan.global_kv_pages), k_page_(k_page), v_page_(v_page),
          vision_borrow_split_bytes_(vision_borrow_split_bytes) {
        if (manual > experts) {
            throw std::invalid_argument("Qwen4 offload_experts_per_layer must be in 0..256");
        }
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned p = 0; p < planes; ++p) {
                if (!stride_[l][p]) {
                    throw std::runtime_error("Qwen4 offload: missing routed expert tensor stride");
                }
                max_plane_stride_[p] = std::max(max_plane_stride_[p], stride_[l][p]);
            }
            std::iota(perm_[l].begin(), perm_[l].end(), 0);
            std::iota(inv_perm_[l].begin(), inv_perm_[l].end(), 0);
            hot_count_[l] = experts;
            fixed_hot_[l] = experts;
            expert_hits_[l].fill(0u);
            prefill_hits_[l].fill(0u);
            probation_mark_[l].fill(0u);
            slot_mirror_valid_[l].fill(false);
            slot_plane_mirror_mask_[l].fill(0u);
            layer_permuted_[l] = false;
        }
        init_policy_from_env();

        const uint64_t full_req = plan.total_bytes();
        // Sum exact routed expert bytes (and aligned256 accounting matching inspect_qwen4_35b).
        uint64_t routed_exact = 0;
        uint64_t routed_plan_gpu = 0;
        uint64_t routed_plan_host = 0;
        size_t min_plane_stride = std::numeric_limits<size_t>::max();
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned p = 0; p < planes; ++p) {
                const size_t s = stride_[l][p];
                min_plane_stride = std::min(min_plane_stride, s);
                routed_exact += uint64_t(experts) * s;
                if (manual > 0) {
                    const uint64_t gb = uint64_t(experts - manual) * s;
                    if (gb > 0) routed_plan_gpu += align256(gb);
                    routed_plan_host += uint64_t(manual) * s;
                } else {
                    routed_plan_gpu += align256(uint64_t(experts) * s);
                }
            }
        }
        if (plan.weight_bytes < routed_plan_gpu || plan.offload_host_bytes < routed_plan_host) {
            throw std::runtime_error("Qwen4 offload: inconsistent weight inspection totals");
        }
        const uint64_t non_routed_weights = plan.weight_bytes - routed_plan_gpu;
        const uint64_t meta_bytes = offload_meta_device_bytes();

        // Choose prefill double-buffered DMA batch size: prefer 8 experts (~27 MiB on IQ3_XXS),
        // gracefully shrinking to 4/2/1 when tight test/user VRAM budgets leave smaller headroom.
        uint64_t virtual_kv = 0;
        if (pages_ > 0 && k_page_ > 0 && v_page_ > 0) {
            virtual_kv = uint64_t(attention_layers) *
                         (align256(size_t(pages_) * k_page_) + align256(size_t(pages_) * v_page_));
        }
        const uint64_t base_fixed_with_kv =
            non_routed_weights + plan.kv_bytes + plan.workspace_bytes + plan.reserve_bytes + meta_bytes;
        const auto set_dma_budget = [&](uint64_t fixed) {
            if (!need_prefill_dma) return;
            dma_batch_ = prefill_dma_batch_for_budget(stride_, available - std::min(available, fixed));
            staging_bytes_ = prefill_dma_staging_bytes(stride_, dma_batch_);
        };

        // Try ROCm device-only VMM Elastic KV <-> Expert shared pool first when requested.
        size_t vmm_gran = 0;
        if (want_elastic && manual == 0 && pages_ > 0 && query_vmm_granularity(device_, vmm_gran)) {
            try {
                if (try_init_elastic(plan, available, non_routed_weights, virtual_kv, meta_bytes,
                                     routed_exact, min_plane_stride, vmm_gran, automatic, full_req, need_prefill_dma)) {
                    return;
                }
            } catch (...) {
                teardown();
                throw;
            }
        }

        // Non-VMM static CPU-GPU offload fallback (works on all drivers/WDDM, --no-elastic-offload, and manual offload).
        set_dma_budget(base_fixed_with_kv + (manual ? routed_plan_gpu : 0u));
        init_static(plan, available, non_routed_weights, meta_bytes, manual, automatic, full_req);
    }

    ~ExpertOffload() { teardown(); }
    ExpertOffload(const ExpertOffload&) = delete;
    ExpertOffload& operator=(const ExpertOffload&) = delete;

    bool elastic() const noexcept { return elastic_; }
    bool pre_mirrored() const noexcept { return pre_mirrored_; }
    uint32_t dma_batch() const noexcept { return dma_batch_; }
    uint64_t staging_bytes() const noexcept { return staging_bytes_; }
    uint64_t meta_bytes() const noexcept { return offload_meta_device_bytes(); }
    size_t unit_bytes() const noexcept { return geom_.unit_bytes; }
    size_t vmm_gran() const noexcept { return geom_.vmm_gran; }
    uint32_t pages_per_slab() const noexcept { return geom_.pages_per_slab; }

    size_t plane_stride(unsigned layer, unsigned plane) const noexcept { return stride_[layer][plane]; }
    size_t max_plane_stride(unsigned plane) const noexcept { return max_plane_stride_[plane]; }
    size_t expert_bytes(unsigned layer) const noexcept {
        return (layer < layers) ? (stride_[layer][0] + stride_[layer][1] + stride_[layer][2]) : 0u;
    }

    struct ExternalFixedChunk {
        uint8_t* va = nullptr;
        size_t bytes = 0;
        hipMemGenericAllocationHandle_t handle{};
    };
    // Exports pinned VMM expert handles in reverse allocation order (tail layers first) for
    // transient --vision dynamic borrowing. ExpertOffload retains handle ownership; caller
    // must remap every borrowed handle back to its exact `va` before any LLM execution or teardown.
    std::vector<ExternalFixedChunk> export_fixed_handles_for_vision() const {
        std::vector<ExternalFixedChunk> out;
        if (!elastic_) return out;
        out.reserve(fixed_handles_.size());
        for (size_t i = fixed_handles_.size(); i > 0; --i) {
            const auto& fh = fixed_handles_[i - 1u];
            if (fh.mapped && fh.va && fh.bytes > 0u) {
                out.push_back(ExternalFixedChunk{fh.va, fh.bytes, fh.handle});
            }
        }
        return out;
    }

    size_t vmm_granularity() const noexcept { return geom_.vmm_gran; }

    // Placement generation, health, and telemetry accounting.
    uint64_t placement_gen() const noexcept { return placement_gen_; }
    bool unhealthy() const noexcept { return unhealthy_.load(std::memory_order_acquire); }
    void mark_unhealthy() noexcept {
        unhealthy_.store(true, std::memory_order_release);
        telemetry_.unhealthy = true;
    }
    const ExpertCacheTelemetry& telemetry() const noexcept { return telemetry_; }
    ExpertCacheTelemetry telemetry_snapshot() const noexcept {
        ExpertCacheTelemetry snap = telemetry_;
        snap.placement_gen = placement_gen_;
        snap.unhealthy = unhealthy();
        return snap;
    }
    void reset_telemetry_counters() noexcept {
        const uint64_t gen = placement_gen_;
        const bool bad = unhealthy();
        telemetry_ = ExpertCacheTelemetry{};
        telemetry_.placement_gen = gen;
        telemetry_.unhealthy = bad;
        refresh_memory_telemetry();
    }
    void record_prefill_routing(uint64_t routed_assignments, uint64_t dma_assignments = 0u) noexcept {
        __atomic_fetch_add(&telemetry_.prefill_routed_assignments, routed_assignments, __ATOMIC_RELAXED);
        if (dma_assignments > 0u) {
            __atomic_fetch_add(&telemetry_.prefill_dma_assignments, dma_assignments, __ATOMIC_RELAXED);
        }
    }
    void record_decode_routing(uint64_t gpu_assignments, uint64_t cpu_assignments,
                               uint64_t token_layers_total = 0u,
                               uint64_t token_layers_with_cpu = 0u) noexcept {
        __atomic_fetch_add(&telemetry_.decode_routed_assignments, gpu_assignments + cpu_assignments, __ATOMIC_RELAXED);
        if (gpu_assignments > 0u) {
            __atomic_fetch_add(&telemetry_.decode_gpu_assignments, gpu_assignments, __ATOMIC_RELAXED);
        }
        if (cpu_assignments > 0u) {
            __atomic_fetch_add(&telemetry_.decode_cpu_assignments, cpu_assignments, __ATOMIC_RELAXED);
        }
        if (token_layers_total > 0u) {
            __atomic_fetch_add(&telemetry_.decode_token_layers_total, token_layers_total, __ATOMIC_RELAXED);
        }
        if (token_layers_with_cpu > 0u) {
            __atomic_fetch_add(&telemetry_.decode_token_layers_with_cpu, token_layers_with_cpu, __ATOMIC_RELAXED);
        }
    }
    void add_mailbox_wait_us(uint64_t us) noexcept {
        if (us > 0u) {
            __atomic_fetch_add(&telemetry_.mailbox_wait_us, us, __ATOMIC_RELAXED);
        }
    }

    // For static non-VMM mode, caller allocates hot_count(l) * stride[l][p] in weight_arena_ and registers it.
    size_t static_gpu_plane_bytes(unsigned layer, unsigned plane) const noexcept {
        return elastic_ ? 0u : size_t(hot_count_[layer]) * stride_[layer][plane];
    }
    void set_static_gpu_plane(unsigned layer, unsigned plane, uint8_t* ptr) noexcept {
        weight_va_[layer][plane] = ptr;
    }

    uint8_t* weight(unsigned layer, unsigned plane) const noexcept { return weight_va_[layer][plane]; }
    uint8_t* kv(unsigned layer, unsigned plane) const noexcept { return kv_va_[layer][plane]; }

    unsigned hot_count(unsigned layer) const noexcept { return hot_count_[layer]; }
    unsigned cold_count(unsigned layer) const noexcept { return experts - hot_count_[layer]; }
    unsigned cold_experts() const noexcept {
        unsigned total = 0;
        for (unsigned l = 0; l < layers; ++l) total += (experts - hot_count_[l]);
        return total;
    }
    bool layer_permuted(unsigned layer) const noexcept { return layer_permuted_[layer]; }
    bool any_permuted() const noexcept { return any_permuted_; }

    const std::array<int32_t, experts>& perm(unsigned layer) const noexcept { return perm_[layer]; }
    const std::array<int32_t, experts>& inv_perm(unsigned layer) const noexcept { return inv_perm_[layer]; }
    const std::array<uint32_t, layers>& hot_counts() const noexcept { return hot_count_; }

    void add_hit(unsigned layer, unsigned logical_expert, uint64_t delta = 1u) noexcept {
        if (layer < layers && logical_expert < experts) {
            expert_hits_[layer][logical_expert] += delta;
        }
    }

    void add_prefill_hit(unsigned layer, unsigned logical_expert, uint64_t delta = 1u) noexcept {
        if (layer < layers && logical_expert < experts) {
            prefill_hits_[layer][logical_expert] += delta;
        }
    }

    uint64_t fold_decode_gpu_hits(const uint32_t* gpu_hits_40x256) noexcept {
        if (!gpu_hits_40x256) return 0u;
        uint64_t added = 0u;
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned e = 0; e < experts; ++e) {
                const uint32_t v = gpu_hits_40x256[size_t(l) * experts + e];
                expert_hits_[l][e] += v;
                added += v;
            }
        }
        return added;
    }

    uint64_t fold_prefill_gpu_hits(const uint32_t* gpu_hits_40x256) noexcept {
        if (!gpu_hits_40x256) return 0u;
        uint64_t added = 0u;
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned e = 0; e < experts; ++e) {
                const uint32_t v = gpu_hits_40x256[size_t(l) * experts + e];
                prefill_hits_[l][e] += v;
                added += v;
            }
        }
        return added;
    }

    void fold_gpu_hits(const uint32_t* gpu_hits_40x256) noexcept {
        (void)fold_decode_gpu_hits(gpu_hits_40x256);
    }

    const std::array<uint64_t, experts>& decode_hits(unsigned layer) const noexcept { return expert_hits_[layer]; }
    const std::array<uint64_t, experts>& prefill_hits(unsigned layer) const noexcept { return prefill_hits_[layer]; }
    uint64_t decode_hit(unsigned layer, unsigned logical) const noexcept {
        return (layer < layers && logical < experts) ? expert_hits_[layer][logical] : 0u;
    }
    uint64_t prefill_hit(unsigned layer, unsigned logical) const noexcept {
        return (layer < layers && logical < experts) ? prefill_hits_[layer][logical] : 0u;
    }

    uint64_t decode_age_window_routes() const noexcept { return decode_age_window_routes_; }
    uint64_t decode_routes_since_age() const noexcept { return decode_routes_since_age_; }
    void set_decode_age_window_routes(uint64_t routes) noexcept {
        decode_age_window_routes_ = (routes > 0u) ? routes : kDefaultDecodeAgeRoutes;
    }

    // Route/step-window exponential aging: halves decode hit counts once per configured route window
    // so long requests and short requests age comparable evidence volumes.
    uint32_t maybe_age_decode_hits(uint64_t newly_counted_routes) noexcept {
        decode_routes_since_age_ += newly_counted_routes;
        if (decode_age_window_routes_ == 0u || decode_routes_since_age_ < decode_age_window_routes_) {
            return 0u;
        }
        uint32_t halvings = 0u;
        while (decode_routes_since_age_ >= decode_age_window_routes_) {
            decode_routes_since_age_ -= decode_age_window_routes_;
            for (unsigned l = 0; l < layers; ++l) {
                for (unsigned e = 0; e < experts; ++e) {
                    expert_hits_[l][e] >>= 1u;
                    probation_mark_[l][e] >>= 1u;
                }
            }
            ++halvings;
        }
        return halvings;
    }

    void clear_prefill_hits() noexcept {
        for (unsigned l = 0; l < layers; ++l) prefill_hits_[l].fill(0u);
    }

    void decay_prefill_hits() noexcept {
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned e = 0; e < experts; ++e) {
                prefill_hits_[l][e] >>= 1u;
            }
        }
    }

    void clear_decode_hits() noexcept {
        for (unsigned l = 0; l < layers; ++l) {
            expert_hits_[l].fill(0u);
            probation_mark_[l].fill(0u);
        }
        decode_routes_since_age_ = 0u;
    }

    const PromotionPolicyConfig& promotion_policy() const noexcept { return promo_policy_; }
    void set_promotion_policy(const PromotionPolicyConfig& cfg) noexcept { promo_policy_ = cfg; }
    size_t promotion_queue_cap() const noexcept { return promo_queue_cap_; }
    void set_promotion_queue_cap(size_t cap) noexcept {
        promo_queue_cap_ = std::max<size_t>(1u, cap);
        while (promo_queue_.size() > promo_queue_cap_) promo_queue_.pop_back();
    }
    size_t pending_queue_size() const noexcept { return promo_queue_.size(); }
    void clear_promotion_queue() noexcept { promo_queue_.clear(); }

    bool is_candidate_queued_or_inflight(unsigned layer, unsigned promote_logical) const noexcept {
        if (pending_promo_.active && pending_promo_.layer == layer &&
            (pending_promo_.promote_logical == promote_logical ||
             pending_promo_.victim_logical == promote_logical)) {
            return true;
        }
        for (const auto& q : promo_queue_) {
            if (q.layer == layer &&
                (q.promote_logical == promote_logical || q.victim_logical == promote_logical)) {
                return true;
            }
        }
        return false;
    }

    bool enqueue_promotion_candidate(const PromotionCandidate& cand) {
        if (unhealthy() || cand.layer >= layers || cand.promote_logical >= experts ||
            cand.victim_logical >= experts || cand.promote_logical == cand.victim_logical) {
            return false;
        }
        const unsigned hot = hot_count_[cand.layer];
        if (hot == 0u || hot >= experts) return false;
        const unsigned phys_cold = unsigned(perm_[cand.layer][cand.promote_logical]);
        const unsigned phys_hot = unsigned(perm_[cand.layer][cand.victim_logical]);
        if (phys_cold < hot || phys_hot >= hot) return false;
        if (is_candidate_queued_or_inflight(cand.layer, cand.promote_logical)) return false;
        if (is_candidate_queued_or_inflight(cand.layer, cand.victim_logical)) return false;
        if (promo_queue_.size() >= promo_queue_cap_) return false;
        PromotionCandidate copy = cand;
        copy.phys_cold = phys_cold;
        copy.phys_hot = phys_hot;
        promo_queue_.push_back(copy);
        return true;
    }

    std::optional<PromotionCandidate> pop_promotion_candidate() noexcept {
        while (!promo_queue_.empty()) {
            PromotionCandidate cand = promo_queue_.front();
            promo_queue_.pop_front();
            if (cand.layer >= layers || cand.promote_logical >= experts || cand.victim_logical >= experts) {
                continue;
            }
            const unsigned hot = hot_count_[cand.layer];
            if (hot == 0u || hot >= experts) continue;
            const unsigned phys_cold = unsigned(perm_[cand.layer][cand.promote_logical]);
            const unsigned phys_hot = unsigned(perm_[cand.layer][cand.victim_logical]);
            if (phys_cold < hot || phys_hot >= hot) continue;
            cand.phys_cold = phys_cold;
            cand.phys_hot = phys_hot;
            return cand;
        }
        return std::nullopt;
    }

    // Selects the highest-scoring cold -> resident same-layer promotion candidate using exact aged decode counts,
    // configurable admission margin/ratio, optional 1-miss probation window, optional size/cost-aware scoring,
    // and deduplication against resident, queued, and in-flight experts.
    std::optional<PromotionCandidate> select_promotion_candidate(
        std::optional<PromotionPolicyConfig> override_policy = std::nullopt) {
        if (unhealthy() || cold_experts() == 0u) return std::nullopt;
        const PromotionPolicyConfig policy = override_policy.value_or(promo_policy_);
        std::optional<PromotionCandidate> best;

        for (unsigned l = 0; l < layers; ++l) {
            const unsigned hot = hot_count_[l];
            if (hot == 0u || hot >= experts) continue;

            // Find lowest-demand eligible resident victim on layer l.
            int victim_logical = -1;
            uint64_t victim_hits = std::numeric_limits<uint64_t>::max();
            bool victim_verified = false;
            unsigned victim_phys = 0u;
            for (unsigned phys = 0; phys < hot; ++phys) {
                const unsigned e = unsigned(inv_perm_[l][phys]);
                if (is_candidate_queued_or_inflight(l, e)) continue;
                const uint64_t h = expert_hits_[l][e];
                const bool ver = has_verified_mirror(l, phys);
                if (victim_logical < 0 ||
                    h < victim_hits ||
                    (h == victim_hits && ver && !victim_verified) ||
                    (h == victim_hits && ver == victim_verified && phys > victim_phys)) {
                    victim_logical = int(e);
                    victim_hits = h;
                    victim_verified = ver;
                    victim_phys = phys;
                }
            }
            if (victim_logical < 0) continue;

            const double exp_bytes = double(std::max<size_t>(1u, expert_bytes(l)));
            const double exposed_cpu_weight = 0.5 + 0.5 * (double(hot) / double(experts));

            for (unsigned phys = hot; phys < experts; ++phys) {
                const unsigned e = unsigned(inv_perm_[l][phys]);
                if (is_candidate_queued_or_inflight(l, e)) continue;
                const uint64_t ch = expert_hits_[l][e];
                if (ch < victim_hits + policy.admit_margin) continue;
                if (policy.admit_ratio > 1.0 &&
                    double(ch) < double(victim_hits) * policy.admit_ratio) {
                    continue;
                }
                if (policy.probation) {
                    if (probation_mark_[l][e] == 0u) {
                        probation_mark_[l][e] = ch;
                        continue;
                    }
                    if (ch <= probation_mark_[l][e]) {
                        continue;
                    }
                }
                const double delta = double(ch - victim_hits);
                const double score = policy.cost_aware
                    ? ((delta * exposed_cpu_weight * 1.0e6) / exp_bytes)
                    : delta;

                if (!best || score > best->score ||
                    (score == best->score && ch > best->promote_hits) ||
                    (score == best->score && ch == best->promote_hits && l < best->layer)) {
                    PromotionCandidate c{};
                    c.layer = l;
                    c.promote_logical = e;
                    c.victim_logical = unsigned(victim_logical);
                    c.phys_cold = phys;
                    c.phys_hot = victim_phys;
                    c.promote_hits = ch;
                    c.victim_hits = victim_hits;
                    c.score = score;
                    c.source = PromotionSource::decode;
                    best = c;
                }
            }
        }
        return best;
    }

    // Builds bounded warm promotion candidates strictly from prefill_hits_ (never mutating decode_hits_),
    // deduplicating against resident, queued, and in-flight experts.
    uint32_t enqueue_prefill_warm_candidates(uint32_t max_candidates = kDefaultPromoQueueCap,
                                             bool decay_after = true) {
        if (unhealthy() || max_candidates == 0u || cold_experts() == 0u ||
            promo_queue_.size() >= promo_queue_cap_) {
            if (decay_after) decay_prefill_hits();
            return 0u;
        }
        const PromotionPolicyConfig policy = promo_policy_;
        std::vector<PromotionCandidate> ranked;
        ranked.reserve(layers * 4u);

        for (unsigned l = 0; l < layers; ++l) {
            const unsigned hot = hot_count_[l];
            if (hot == 0u || hot >= experts) continue;

            std::vector<unsigned> hot_list;
            hot_list.reserve(hot);
            for (unsigned phys = 0; phys < hot; ++phys) {
                const unsigned e = unsigned(inv_perm_[l][phys]);
                if (!is_candidate_queued_or_inflight(l, e)) hot_list.push_back(e);
            }
            if (hot_list.empty()) continue;

            std::stable_sort(hot_list.begin(), hot_list.end(), [&](unsigned a, unsigned b) {
                if (prefill_hits_[l][a] != prefill_hits_[l][b]) return prefill_hits_[l][a] < prefill_hits_[l][b];
                if (expert_hits_[l][a] != expert_hits_[l][b]) return expert_hits_[l][a] < expert_hits_[l][b];
                const unsigned pa = unsigned(perm_[l][a]);
                const unsigned pb = unsigned(perm_[l][b]);
                const bool va = has_verified_mirror(l, pa);
                const bool vb = has_verified_mirror(l, pb);
                if (va != vb) return va;
                return pa > pb;
            });

            std::vector<unsigned> cold_list;
            for (unsigned phys = hot; phys < experts; ++phys) {
                const unsigned e = unsigned(inv_perm_[l][phys]);
                if (prefill_hits_[l][e] == 0u) continue;
                if (is_candidate_queued_or_inflight(l, e)) continue;
                cold_list.push_back(e);
            }
            if (cold_list.empty()) continue;

            std::stable_sort(cold_list.begin(), cold_list.end(), [&](unsigned a, unsigned b) {
                if (prefill_hits_[l][a] != prefill_hits_[l][b]) return prefill_hits_[l][a] > prefill_hits_[l][b];
                return a < b;
            });

            const double exp_bytes = double(std::max<size_t>(1u, expert_bytes(l)));
            const double exposed_cpu_weight = 0.5 + 0.5 * (double(hot) / double(experts));
            const size_t n_pairs = std::min(cold_list.size(), hot_list.size());
            for (size_t i = 0; i < n_pairs; ++i) {
                const unsigned e_cold = cold_list[i];
                const unsigned e_vic = hot_list[i];
                const uint64_t ch = prefill_hits_[l][e_cold];
                const uint64_t vh = prefill_hits_[l][e_vic];
                if (ch < vh + policy.admit_margin) break;
                if (policy.admit_ratio > 1.0 && double(ch) < double(vh) * policy.admit_ratio) break;
                const double delta = double(ch - vh);
                const double score = policy.cost_aware
                    ? ((delta * exposed_cpu_weight * 1.0e6) / exp_bytes)
                    : delta;
                PromotionCandidate c{};
                c.layer = l;
                c.promote_logical = e_cold;
                c.victim_logical = e_vic;
                c.phys_cold = unsigned(perm_[l][e_cold]);
                c.phys_hot = unsigned(perm_[l][e_vic]);
                c.promote_hits = ch;
                c.victim_hits = vh;
                c.score = score;
                c.source = PromotionSource::prefill;
                ranked.push_back(c);
            }
        }

        std::stable_sort(ranked.begin(), ranked.end(), [](const PromotionCandidate& a, const PromotionCandidate& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.promote_hits != b.promote_hits) return a.promote_hits > b.promote_hits;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.promote_logical < b.promote_logical;
        });

        uint32_t added = 0u;
        const size_t budget = std::min<size_t>(max_candidates, promo_queue_cap_ - promo_queue_.size());
        for (const auto& c : ranked) {
            if (added >= budget) break;
            if (enqueue_promotion_candidate(c)) {
                ++added;
            }
        }
        if (decay_after) decay_prefill_hits();
        return added;
    }

    // True ONLY when all 3 planes have allocated host mirror storage holding the exact current bytes
    // of inv_perm_[layer][phys_slot] in physical slot phys_slot.
    bool has_verified_mirror(unsigned layer, unsigned phys_slot) const noexcept {
        if (layer >= layers || phys_slot >= experts) return false;
        if (!slot_mirror_valid_[layer][phys_slot]) return false;
        if ((slot_plane_mirror_mask_[layer][phys_slot] & 0x7u) != 0x7u) return false;
        for (unsigned p = 0; p < planes; ++p) {
            if (!host_expert_ptr(layer, phys_slot, p)) return false;
        }
        return true;
    }

    uint8_t* host_expert_ptr(unsigned layer, unsigned phys_slot, unsigned plane) noexcept {
        const int gi = slot_to_group_[layer][phys_slot];
        if (gi < 0) return nullptr;
        auto& g = groups_[size_t(gi)];
        if (!g.host_valid || !g.host_buf[plane].p) return nullptr;
        return g.host_buf[plane].data() + size_t(phys_slot - g.first) * stride_[layer][plane];
    }

    const uint8_t* host_expert_ptr(unsigned layer, unsigned phys_slot, unsigned plane) const noexcept {
        const int gi = slot_to_group_[layer][phys_slot];
        if (gi < 0) return nullptr;
        const auto& g = groups_[size_t(gi)];
        if (!g.host_valid || !g.host_buf[plane].p) return nullptr;
        return g.host_buf[plane].data() + size_t(phys_slot - g.first) * stride_[layer][plane];
    }

    // Streams a routed expert tensor from GGUF once into GPU (resident prefix [0..hot_count))
    // AND host mirror (all groups with host_valid == true: pre-mirrored, initially evicted, or static cold).
    void upload_expert_tensor(unsigned layer, unsigned plane, const GgufReader& r, const TensorInfo& t,
                              void* staging_host, size_t staging_cap, hipStream_t stream) {
        const size_t s = stride_[layer][plane];
        const unsigned hot = hot_count_[layer];
        const unsigned max_chunk_exp = static_cast<unsigned>(std::max<size_t>(1u, staging_cap / s));
        auto* h_tmp = static_cast<uint8_t*>(staging_host);
        uint8_t* gpu_base = weight_va_[layer][plane];

        for (unsigned e0 = 0; e0 < experts; e0 += max_chunk_exp) {
            const unsigned cnt = std::min(max_chunk_exp, experts - e0);
            const uint64_t byte_off = uint64_t(e0) * s;
            const size_t chunk_bytes = size_t(cnt) * s;
            r.read_tensor_at(t, byte_off, h_tmp, chunk_bytes);

            // Copy overlapping resident experts to GPU.
            if (e0 < hot && gpu_base) {
                const unsigned res_cnt = std::min(cnt, hot - e0);
                offload_check(hipMemcpyAsync(gpu_base + byte_off, h_tmp, size_t(res_cnt) * s,
                                             hipMemcpyHostToDevice, stream),
                              "upload resident experts");
            }
            // Copy overlapping mirrored/cold experts into their PinnedHostBuf.
            for (unsigned k = 0; k < cnt; ++k) {
                const unsigned phys = e0 + k;
                if (uint8_t* h_dst = host_expert_ptr(layer, phys, plane)) {
                    std::memcpy(h_dst, h_tmp + size_t(k) * s, s);
                    slot_plane_mirror_mask_[layer][phys] |= static_cast<uint8_t>(1u << plane);
                    slot_mirror_valid_[layer][phys] = ((slot_plane_mirror_mask_[layer][phys] & 0x7u) == 0x7u);
                }
            }
            if (e0 < hot && gpu_base) {
                offload_check(hipStreamSynchronize(stream), "upload resident experts sync");
            }
            r.drop_tensor_cache(t, byte_off, chunk_bytes);
        }
    }

    uint32_t mapped_pages() const noexcept {
        if (!elastic_) return pages_;
        return static_cast<uint32_t>(std::min<size_t>(pages_, size_t(mapped_slabs_) * geom_.pages_per_slab));
    }

    uint32_t max_kv_slabs() const noexcept { return max_kv_slabs_; }
    uint32_t mapped_kv_slabs() const noexcept { return mapped_slabs_; }

    void ensure_pages(uint32_t end) {
        if (!elastic_ || end <= mapped_pages()) return;
        const uint32_t target = static_cast<uint32_t>(div_ceil_sz(end, geom_.pages_per_slab));
        grow(std::min(target, max_kv_slabs_));
    }

    // Matches Gemma 4 hysteresis: when sessions hold live pages, require >= 2 slabs of free mapped KV
    // before scheduling non-forced tail slab reclamation, plus a 2-second cooldown after eviction.
    std::optional<Clock::time_point> deadline(uint32_t used_page_end, uint32_t used_pages) const noexcept {
        if (!elastic_ || evicted_groups_ == 0u || mapped_slabs_ <= floor_mapped_) return std::nullopt;
        const uint32_t prev_end = (mapped_slabs_ - 1u) * geom_.pages_per_slab;
        if (used_page_end > prev_end) return std::nullopt;
        if (used_pages > 0u) {
            const uint32_t mp = mapped_pages();
            const uint32_t mapped_free = (mp > used_pages) ? (mp - used_pages) : 0u;
            if (mapped_free < 2u * geom_.pages_per_slab) return std::nullopt;
        }
        return (evictions_ > 0u) ? (last_evict_ + kReclaimCooldown) : Clock::time_point::min();
    }

    // Reclaims unused tail KV slabs back into hottest evicted expert groups.
    // Returns number of expert groups promoted back to GPU.
    uint32_t reclaim(uint32_t used_page_end, uint32_t used_pages, bool force) {
        if (!elastic_ || unhealthy() || evicted_groups_ == 0u || mapped_slabs_ <= floor_mapped_) return 0u;
        if (!force && evictions_ > 0u && Clock::now() < last_evict_ + kReclaimCooldown) {
            return 0u;
        }
        auto can_shrink_kv = [&]() -> bool {
            if (mapped_slabs_ <= floor_mapped_) return false;
            const uint32_t prev_end = (mapped_slabs_ - 1u) * geom_.pages_per_slab;
            if (used_page_end > prev_end) return false;
            if (!force && used_pages > 0u) {
                const uint32_t mp = mapped_pages();
                const uint32_t mapped_free = (mp > used_pages) ? (mp - used_pages) : 0u;
                if (mapped_free < 2u * geom_.pages_per_slab) return false;
            }
            return true;
        };
        if (!can_shrink_kv()) return 0u;

        cancel_pending_promotion(true);
        while (can_shrink_kv() && mapped_slabs_ > floor_mapped_) {
            shrink_kv_one_slab();
        }
        // Even if floor_mapped_ was higher than min_kv_slabs_ only due to leftover slack,
        // promote as many evicted groups as fit in free_handles_ (stopping automatically at max residency).
        uint32_t promoted = 0u;
        while (evicted_groups_ > 0u) {
            const int best_gi = pick_promote_candidate();
            if (best_gi < 0) break;
            promote_group(static_cast<size_t>(best_gi));
            ++promoted;
        }
        if (promoted > 0u) {
            std::cerr << "[FailNot Elastic Qwen4] Reclaimed " << promoted
                      << " expert group(s) back to GPU (mapped_kv=" << mapped_pages()
                      << "/" << pages_ << " pages, active_offloaded=" << cold_experts()
                      << "/" << (layers * experts) << " experts)\n";
        }
        return promoted;
    }

    // Performs one drained (cold <-> hot) expert swap on layer l with confirmed-mirror fast path
    // and verified rollback on any plane write failure.
    template <class CopyOps = DefaultCopyOps>
    hipError_t swap_slot_drained(unsigned l, unsigned e_hot, unsigned e_cold,
                                 CopyOps&& ops = DefaultCopyOps{}) {
        if (unhealthy() || l >= layers || e_hot >= experts || e_cold >= experts || e_hot == e_cold) {
            return hipErrorInvalidValue;
        }
        const unsigned hot = hot_count_[l];
        if (hot == 0u || hot >= experts) return hipErrorInvalidValue;
        const unsigned phys_cold = unsigned(perm_[l][e_hot]);
        const unsigned phys_hot = unsigned(perm_[l][e_cold]);
        if (phys_cold < hot || phys_hot >= hot) return hipErrorInvalidValue;

        std::array<uint8_t*, planes> dst_gpu{};
        std::array<uint8_t*, planes> cold_host{};
        std::array<uint8_t*, planes> hot_mirror{};
        for (unsigned p = 0; p < planes; ++p) {
            dst_gpu[p] = weight_va_[l][p] ? (weight_va_[l][p] + size_t(phys_hot) * stride_[l][p]) : nullptr;
            cold_host[p] = host_expert_ptr(l, phys_cold, p);
            hot_mirror[p] = host_expert_ptr(l, phys_hot, p);
            if (!dst_gpu[p] || !cold_host[p]) return hipErrorInvalidValue;
        }

        ensure_swap_bounce();
        const bool verified = has_verified_mirror(l, phys_hot);
        std::array<const uint8_t*, planes> rollback_src{};

        // Stage 1: Prepare rollback source without mutating GPU or any host mirror.
        if (verified) {
            for (unsigned p = 0; p < planes; ++p) rollback_src[p] = hot_mirror[p];
        } else {
            for (unsigned p = 0; p < planes; ++p) {
                const hipError_t derr = ops.d2h(swap_bounce_[p].data(), dst_gpu[p], stride_[l][p]);
                if (derr != hipSuccess) return derr;
            }
            telemetry_.d2h_bytes_swap += expert_bytes(l);
            for (unsigned p = 0; p < planes; ++p) rollback_src[p] = swap_bounce_[p].data();
        }

        // Stage 2: Write promoted e_hot into GPU slot phys_hot with verified rollback on any failure.
        for (unsigned p = 0; p < planes; ++p) {
            const hipError_t err = ops.h2d(dst_gpu[p], cold_host[p], stride_[l][p]);
            if (err != hipSuccess) {
                bool all_restored = true;
                for (unsigned rb = 0; rb <= p; ++rb) {
                    if (ops.h2d(dst_gpu[rb], rollback_src[rb], stride_[l][rb]) != hipSuccess) {
                        all_restored = false;
                    }
                }
                if (all_restored) {
                    ++telemetry_.online_failed_restored;
                } else {
                    mark_unhealthy();
                    ++telemetry_.online_failed_corrupt;
                }
                return err;
            }
        }
        telemetry_.h2d_bytes_swap += expert_bytes(l);

        // Stage 3: All 3 GPU writes succeeded; swap host mirrors cleanly without aliasing loss.
        if (verified) {
            for (unsigned p = 0; p < planes; ++p) {
                const size_t s = stride_[l][p];
                std::memcpy(swap_bounce_[p].data(), cold_host[p], s);
                std::memcpy(cold_host[p], hot_mirror[p], s);
                std::memcpy(hot_mirror[p], swap_bounce_[p].data(), s);
            }
            slot_plane_mirror_mask_[l][phys_hot] = 0x7u;
            slot_mirror_valid_[l][phys_hot] = true;
        } else {
            bool all_hot_mirrors = true;
            for (unsigned p = 0; p < planes; ++p) {
                const size_t s = stride_[l][p];
                if (hot_mirror[p]) {
                    std::memcpy(hot_mirror[p], cold_host[p], s);
                } else {
                    all_hot_mirrors = false;
                }
                std::memcpy(cold_host[p], swap_bounce_[p].data(), s);
            }
            if (all_hot_mirrors) {
                slot_plane_mirror_mask_[l][phys_hot] = 0x7u;
                slot_mirror_valid_[l][phys_hot] = true;
            } else {
                slot_mirror_valid_[l][phys_hot] = false;
            }
        }
        slot_plane_mirror_mask_[l][phys_cold] = 0x7u;
        slot_mirror_valid_[l][phys_cold] = true;

        // Stage 4: Commit permutation tables, generation, and telemetry (noexcept).
        perm_[l][e_hot] = int32_t(phys_hot);
        perm_[l][e_cold] = int32_t(phys_cold);
        inv_perm_[l][phys_hot] = int32_t(e_hot);
        inv_perm_[l][phys_cold] = int32_t(e_cold);
        probation_mark_[l][e_hot] = 0u;
        probation_mark_[l][e_cold] = 0u;
        recompute_layer_permuted(l);
        bump_placement_gen();
        ++telemetry_.total_swaps;
        if (verified) ++telemetry_.mirror_verified_swaps;
        else ++telemetry_.d2h_snapshot_swaps;
        return hipSuccess;
    }

    // Safe quiescent-point W-TinyLFU expert cache rebalance (caller must synchronize all GPU streams
    // and drain any coherent mailbox thread before invoking).
    // Returns number of (cold <-> hot) expert swaps performed; always applies hits >>= 1 aging.
    template <class CopyOps>
    uint32_t rebalance_with_ops(CopyOps&& ops) {
        if (unhealthy()) return 0u;
        const auto t0 = Clock::now();
        cancel_pending_promotion_with_ops(true, ops);
        uint32_t swaps = 0u;
        if (cold_experts() > 0u) {
            std::array<int, experts> order{};

            for (unsigned l = 0; l < layers; ++l) {
                const unsigned hot = hot_count_[l];
                if (hot == 0u || hot >= experts) continue;
                std::iota(order.begin(), order.end(), 0);
                const auto& hits = expert_hits_[l];
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    if (hits[size_t(a)] != hits[size_t(b)]) return hits[size_t(a)] > hits[size_t(b)];
                    // Tie-break: preserve current GPU placement first to avoid gratuitous churn.
                    const bool a_hot = unsigned(perm_[l][size_t(a)]) < hot;
                    const bool b_hot = unsigned(perm_[l][size_t(b)]) < hot;
                    if (a_hot != b_hot) return a_hot;
                    return a < b;
                });

                std::array<bool, experts> want_gpu{};
                for (unsigned i = 0; i < hot; ++i) want_gpu[size_t(order[i])] = true;

                std::vector<int> promote_logical, demote_logical;
                for (unsigned e = 0; e < experts; ++e) {
                    const bool on_gpu = unsigned(perm_[l][e]) < hot;
                    if (want_gpu[e] && !on_gpu) promote_logical.push_back(int(e));
                    else if (!want_gpu[e] && on_gpu) demote_logical.push_back(int(e));
                }
                const size_t n_sw = std::min(promote_logical.size(), demote_logical.size());
                for (size_t i = 0; i < n_sw; ++i) {
                    const unsigned e_hot = unsigned(promote_logical[i]);
                    const unsigned e_cold = unsigned(demote_logical[i]);
                    const unsigned phys_cold = unsigned(perm_[l][e_hot]);

                    bool ok_ptrs = true;
                    for (unsigned p = 0; p < planes; ++p) {
                        if (!weight_va_[l][p] || !host_expert_ptr(l, phys_cold, p)) ok_ptrs = false;
                    }
                    if (!ok_ptrs) continue;

                    const hipError_t err = swap_slot_drained(l, e_hot, e_cold, ops);
                    if (err != hipSuccess) {
                        telemetry_.rebalance_us += static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
                        offload_check(err, "rebalance swap");
                    }
                    ++swaps;
                }
            }
        }
        // W-TinyLFU exponential aging: halve all counters after each rebalance epoch.
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned e = 0; e < experts; ++e) {
                expert_hits_[l][e] >>= 1u;
                probation_mark_[l][e] >>= 1u;
            }
        }
        decode_routes_since_age_ = 0u;
        telemetry_.rebalance_us += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
        return swaps;
    }

    uint32_t rebalance() {
        return rebalance_with_ops(DefaultCopyOps{});
    }

    // ---- §3: Bounded Online Promotion State Machine (1 in-flight, same-layer victim) ----

    uint64_t online_staging_required_bytes() const noexcept {
        uint64_t total = 0;
        for (unsigned p = 0; p < planes; ++p) total += align256(max_plane_stride_[p]);
        return total;
    }

    bool online_staging_ready() const noexcept {
        return online_staging_plane_[0] != nullptr &&
               online_staging_plane_[1] != nullptr &&
               online_staging_plane_[2] != nullptr;
    }

    bool reserve_online_staging() {
        if (online_staging_ready()) return true;
        const uint64_t total = online_staging_required_bytes();
        if (total == 0u) return false;
        void* dev_p = nullptr;
        if (hipMalloc(&dev_p, total) != hipSuccess || !dev_p) {
            (void)hipGetLastError();
            return false;
        }
        hipEvent_t h2d_ev = nullptr;
        hipEvent_t commit_ev = nullptr;
        if (hipEventCreateWithFlags(&h2d_ev, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&commit_ev, hipEventDisableTiming) != hipSuccess) {
            (void)hipGetLastError();
            if (h2d_ev) (void)hipEventDestroy(h2d_ev);
            if (commit_ev) (void)hipEventDestroy(commit_ev);
            (void)hipFree(dev_p);
            return false;
        }
        online_staging_dev_ = dev_p;
        online_staging_owned_ = true;
        online_events_owned_ = true;
        online_h2d_event_ = h2d_ev;
        online_commit_event_ = commit_ev;
        online_staging_bytes_ = total;
        auto* base = static_cast<uint8_t*>(dev_p);
        size_t off = 0;
        for (unsigned p = 0; p < planes; ++p) {
            online_staging_plane_[p] = base + off;
            off += align256(max_plane_stride_[p]);
        }
        refresh_memory_telemetry();
        return true;
    }

    void release_online_staging() noexcept {
        if (online_events_owned_) {
            cancel_pending_promotion(true);
            if (online_h2d_event_) (void)hipEventDestroy(online_h2d_event_);
            if (online_commit_event_) (void)hipEventDestroy(online_commit_event_);
        } else {
            pending_promo_ = {};
        }
        online_h2d_event_ = nullptr;
        online_commit_event_ = nullptr;
        online_events_owned_ = false;
        if (online_staging_owned_ && online_staging_dev_) {
            (void)hipFree(online_staging_dev_);
        }
        online_staging_dev_ = nullptr;
        online_staging_owned_ = false;
        online_staging_plane_.fill(nullptr);
        online_staging_bytes_ = 0u;
        online_h2d_retiring_ = false;
        online_commit_in_flight_ = false;
        for (unsigned p = 0; p < planes; ++p) online_rollback_buf_[p].reset();
        refresh_memory_telemetry();
    }

    const PendingPromotion& pending_promotion() const noexcept { return pending_promo_; }
    bool has_pending_promotion() const noexcept { return pending_promo_.active; }
    bool online_staging_busy() const noexcept {
        return pending_promo_.active || online_h2d_retiring_ || online_commit_in_flight_;
    }

    template <class CopyOps>
    bool try_begin_online_promotion_with_ops(const PromotionCandidate& cand, hipStream_t dma_stream,
                                             CopyOps&& ops) {
        if (unhealthy()) return false;
        if (pending_promo_.active) {
            ++telemetry_.online_skipped_busy;
            return false;
        }
        if (!online_staging_ready() || !online_h2d_event_) return false;

        // Retire any prior cancelled H2D or prior commit D2D before reusing staging.
        if (online_h2d_retiring_) {
            const hipError_t q = ops.event_query(online_h2d_event_);
            if (q == hipErrorNotReady) {
                ++telemetry_.online_skipped_busy;
                return false;
            }
            if (q != hipSuccess) return false;
            online_h2d_retiring_ = false;
        }
        if (online_commit_in_flight_) {
            if (online_commit_event_) {
                const hipError_t q = ops.event_query(online_commit_event_);
                if (q == hipErrorNotReady) {
                    ++telemetry_.online_skipped_busy;
                    return false;
                }
                if (q != hipSuccess) return false;
            }
            online_commit_in_flight_ = false;
        }

        if (cand.layer >= layers || cand.promote_logical >= experts ||
            cand.victim_logical >= experts || cand.promote_logical == cand.victim_logical) {
            return false;
        }
        const unsigned l = cand.layer;
        const unsigned hot = hot_count_[l];
        if (hot == 0u || hot >= experts) return false;

        const unsigned phys_cold = unsigned(perm_[l][cand.promote_logical]);
        const unsigned phys_hot = unsigned(perm_[l][cand.victim_logical]);
        if (phys_cold < hot || phys_hot >= hot) return false;
        if (cand.phys_cold != phys_cold || cand.phys_hot != phys_hot) return false;
        if (inv_perm_[l][phys_cold] != int32_t(cand.promote_logical) ||
            inv_perm_[l][phys_hot] != int32_t(cand.victim_logical)) {
            return false;
        }
        if (!slot_gpu_mapped(l, phys_hot)) return false;

        std::array<const uint8_t*, planes> src_host{};
        for (unsigned p = 0; p < planes; ++p) {
            if (!weight_va_[l][p]) return false;
            src_host[p] = host_expert_ptr(l, phys_cold, p);
            if (!src_host[p]) return false;
        }

        PendingPromotion next{};
        next.active = false;
        next.layer = l;
        next.promote_logical = cand.promote_logical;
        next.victim_logical = cand.victim_logical;
        next.phys_cold = phys_cold;
        next.phys_hot = phys_hot;
        next.expected_gen = placement_gen_;
        next.victim_mirror_verified = has_verified_mirror(l, phys_hot);
        next.h2d_event_recorded = false;
        next.commit_event_recorded = false;
        next.source = cand.source;
        for (unsigned p = 0; p < planes; ++p) {
            next.plane_bytes[p] = stride_[l][p];
            next.pinned_src[p] = src_host[p];
        }

        // Enqueue 3-plane H2D into disjoint device staging; leave resident weights & host mirrors untouched.
        for (unsigned p = 0; p < planes; ++p) {
            const hipError_t err = ops.h2d_async(
                online_staging_plane_[p], src_host[p], stride_[l][p], dma_stream);
            if (err != hipSuccess) {
                (void)ops.stream_synchronize(dma_stream);
                return false;
            }
        }
        // Pair event with explicit recorded flag; never treat an unrecorded HIP event as complete.
        const hipError_t rec_err = ops.event_record(online_h2d_event_, dma_stream);
        if (rec_err != hipSuccess) {
            (void)ops.stream_synchronize(dma_stream);
            return false;
        }
        next.h2d_event_recorded = true;
        next.active = true;
        pending_promo_ = next;
        ++telemetry_.online_enqueued;
        telemetry_.h2d_bytes_online += expert_bytes(l);
        return true;
    }

    bool try_begin_online_promotion(const PromotionCandidate& cand, hipStream_t dma_stream) {
        return try_begin_online_promotion_with_ops(cand, dma_stream, DefaultCopyOps{});
    }

    template <class CopyOps>
    OnlinePollStatus poll_online_promotion_with_ops(CopyOps&& ops) {
        if (!pending_promo_.active) return OnlinePollStatus::none;
        if (unhealthy() || pending_promo_.expected_gen != placement_gen_) {
            cancel_pending_promotion_with_ops(false, ops);
            return OnlinePollStatus::stale_cancelled;
        }
        if (!pending_promo_.h2d_event_recorded || !online_h2d_event_) {
            return OnlinePollStatus::h2d_pending;
        }
        const hipError_t q = ops.event_query(online_h2d_event_);
        if (q == hipSuccess) return OnlinePollStatus::ready_to_commit;
        if (q == hipErrorNotReady) return OnlinePollStatus::h2d_pending;
        cancel_pending_promotion_with_ops(false, ops);
        return OnlinePollStatus::stale_cancelled;
    }

    OnlinePollStatus poll_online_promotion() {
        return poll_online_promotion_with_ops(DefaultCopyOps{});
    }

    // Commits a completed online promotion at a model-owned execution boundary AFTER old GPU readers
    // (compute/aux/prefill) and CPU mailbox host reads are drained.
    template <class CopyOps>
    bool commit_online_promotion_with_ops(
        hipStream_t compute_stream,
        const std::function<void(unsigned layer, const int32_t* perm, uint32_t hot)>& sync_dev_table_fn,
        CopyOps&& ops) {
        if (unhealthy() || !pending_promo_.active) return false;
        if (pending_promo_.expected_gen != placement_gen_) {
            cancel_pending_promotion_with_ops(false, ops);
            return false;
        }
        if (!pending_promo_.h2d_event_recorded || !online_h2d_event_) {
            ++telemetry_.online_skipped_busy;
            return false;
        }
        const hipError_t h2d_q = ops.event_query(online_h2d_event_);
        if (h2d_q == hipErrorNotReady) {
            ++telemetry_.online_skipped_busy;
            return false;
        }
        if (h2d_q != hipSuccess) {
            cancel_pending_promotion_with_ops(false, ops);
            return false;
        }

        const unsigned l = pending_promo_.layer;
        const unsigned e_hot = pending_promo_.promote_logical;
        const unsigned e_cold = pending_promo_.victim_logical;
        const unsigned phys_cold = pending_promo_.phys_cold;
        const unsigned phys_hot = pending_promo_.phys_hot;
        if (l >= layers || e_hot >= experts || e_cold >= experts ||
            hot_count_[l] == 0u || hot_count_[l] >= experts ||
            unsigned(perm_[l][e_hot]) != phys_cold || phys_cold < hot_count_[l] ||
            unsigned(perm_[l][e_cold]) != phys_hot || phys_hot >= hot_count_[l] ||
            inv_perm_[l][phys_cold] != int32_t(e_hot) ||
            inv_perm_[l][phys_hot] != int32_t(e_cold) ||
            !slot_gpu_mapped(l, phys_hot) ||
            !online_staging_ready()) {
            cancel_pending_promotion_with_ops(false, ops);
            return false;
        }

        std::array<uint8_t*, planes> dst_gpu{};
        std::array<uint8_t*, planes> cold_host{};
        std::array<uint8_t*, planes> hot_mirror{};
        for (unsigned p = 0; p < planes; ++p) {
            dst_gpu[p] = weight_va_[l][p] ? (weight_va_[l][p] + size_t(phys_hot) * stride_[l][p]) : nullptr;
            cold_host[p] = host_expert_ptr(l, phys_cold, p);
            hot_mirror[p] = host_expert_ptr(l, phys_hot, p);
            if (!dst_gpu[p] || !cold_host[p]) {
                cancel_pending_promotion_with_ops(false, ops);
                return false;
            }
        }

        const auto t0 = Clock::now();
        const bool verified = has_verified_mirror(l, phys_hot);
        std::array<const uint8_t*, planes> rollback_src{};

        // Stage 1: Prepare rollback bytes and host swap scratch BEFORE mutating GPU weights,
        // so post-publication host mirror updates and table commits are strictly noexcept.
        ensure_swap_bounce();
        if (verified) {
            for (unsigned p = 0; p < planes; ++p) rollback_src[p] = hot_mirror[p];
        } else {
            ensure_online_rollback_buf();
            for (unsigned p = 0; p < planes; ++p) {
                const hipError_t derr = ops.d2h(online_rollback_buf_[p].data(), dst_gpu[p], stride_[l][p]);
                if (derr != hipSuccess) {
                    cancel_pending_promotion_with_ops(false, ops);
                    return false;
                }
            }
            telemetry_.d2h_bytes_swap += expert_bytes(l);
            for (unsigned p = 0; p < planes; ++p) rollback_src[p] = online_rollback_buf_[p].data();
        }

        // Stage 2: D2D install all 3 planes from disjoint staging into resident slot phys_hot.
        auto restore_gpu_planes = [&](unsigned last_p) noexcept -> bool {
            const bool synced = (ops.stream_synchronize(compute_stream) == hipSuccess);
            if (synced) {
                online_commit_in_flight_ = false;
            }
            bool all_restored = synced;
            for (unsigned rb = 0; rb <= last_p; ++rb) {
                if (ops.h2d(dst_gpu[rb], rollback_src[rb], stride_[l][rb]) != hipSuccess) {
                    all_restored = false;
                }
            }
            return all_restored;
        };
        auto rollback_gpu_planes = [&](unsigned last_p) noexcept {
            if (restore_gpu_planes(last_p)) {
                ++telemetry_.online_failed_restored;
            } else {
                mark_unhealthy();
                ++telemetry_.online_failed_corrupt;
            }
            pending_promo_ = {};
        };

        for (unsigned p = 0; p < planes; ++p) {
            const hipError_t err = ops.d2d_async(
                dst_gpu[p], online_staging_plane_[p], stride_[l][p], compute_stream);
            if (err != hipSuccess) {
                rollback_gpu_planes(p);
                return false;
            }
        }

        // Record staging retirement event so staging is never reused before D2D finishes on GPU.
        if (online_commit_event_) {
            const hipError_t rec_err = ops.event_record(online_commit_event_, compute_stream);
            if (rec_err != hipSuccess) {
                if (ops.stream_synchronize(compute_stream) != hipSuccess) {
                    rollback_gpu_planes(planes - 1u);
                    return false;
                }
                online_commit_in_flight_ = false;
            } else {
                online_commit_in_flight_ = true;
                pending_promo_.commit_event_recorded = true;
            }
        } else {
            if (ops.stream_synchronize(compute_stream) != hipSuccess) {
                rollback_gpu_planes(planes - 1u);
                return false;
            }
            online_commit_in_flight_ = false;
        }

        // Stage 3: Publish the candidate device permutation table BEFORE mutating host mirrors,
        // perm_/inv_perm_, placement_gen_, or commit telemetry. On any failure, roll back all
        // 3 GPU weight planes and restore the original device permutation table, marking the
        // cache unhealthy if full restoration cannot be confirmed.
        std::array<int32_t, experts> next_perm = perm_[l];
        next_perm[e_hot] = int32_t(phys_hot);
        next_perm[e_cold] = int32_t(phys_cold);
        if (sync_dev_table_fn) {
            try {
                sync_dev_table_fn(l, next_perm.data(), hot_count_[l]);
                // Wait for both weight D2D writes and the published device permutation H2D copy
                // to finish without asynchronous GPU error before committing host state or freeing
                // next_perm / staging buffers.
                const hipError_t pub_sync = ops.stream_synchronize(compute_stream);
                if (pub_sync != hipSuccess) {
                    throw std::runtime_error(
                        "Qwen4 online promotion: compute stream sync failed after device mapping publication (hipError=" +
                        std::to_string(static_cast<int>(pub_sync)) + ")");
                }
                online_commit_in_flight_ = false;
            } catch (...) {
                const bool weights_restored = restore_gpu_planes(planes - 1u);
                bool table_restored = false;
                if (weights_restored) {
                    try {
                        sync_dev_table_fn(l, perm_[l].data(), hot_count_[l]);
                        table_restored = (ops.stream_synchronize(compute_stream) == hipSuccess);
                    } catch (...) {
                        table_restored = false;
                    }
                }
                pending_promo_ = {};
                if (weights_restored && table_restored) {
                    ++telemetry_.online_failed_restored;
                } else {
                    mark_unhealthy();
                    ++telemetry_.online_failed_corrupt;
                }
                throw;
            }
        }

        // Stage 4: Update host mirrors cleanly (noexcept; D2D reads from staging, never host mirrors).
        if (verified) {
            for (unsigned p = 0; p < planes; ++p) {
                const size_t s = stride_[l][p];
                std::memcpy(swap_bounce_[p].data(), cold_host[p], s);
                std::memcpy(cold_host[p], hot_mirror[p], s);
                std::memcpy(hot_mirror[p], swap_bounce_[p].data(), s);
            }
            slot_plane_mirror_mask_[l][phys_hot] = 0x7u;
            slot_mirror_valid_[l][phys_hot] = true;
        } else {
            bool all_hot_mirrors = true;
            for (unsigned p = 0; p < planes; ++p) {
                const size_t s = stride_[l][p];
                if (hot_mirror[p]) {
                    std::memcpy(hot_mirror[p], cold_host[p], s);
                } else {
                    all_hot_mirrors = false;
                }
                std::memcpy(cold_host[p], online_rollback_buf_[p].data(), s);
            }
            if (all_hot_mirrors) {
                slot_plane_mirror_mask_[l][phys_hot] = 0x7u;
                slot_mirror_valid_[l][phys_hot] = true;
            } else {
                slot_mirror_valid_[l][phys_hot] = false;
            }
        }
        slot_plane_mirror_mask_[l][phys_cold] = 0x7u;
        slot_mirror_valid_[l][phys_cold] = true;

        // Stage 5: Commit host permutation tables, generation, and telemetry (noexcept).
        perm_[l] = next_perm;
        inv_perm_[l][phys_hot] = int32_t(e_hot);
        inv_perm_[l][phys_cold] = int32_t(e_cold);
        probation_mark_[l][e_hot] = 0u;
        probation_mark_[l][e_cold] = 0u;
        recompute_layer_permuted(l);
        bump_placement_gen();
        pending_promo_ = {};

        ++telemetry_.online_committed;
        ++telemetry_.total_swaps;
        if (verified) ++telemetry_.mirror_verified_swaps;
        else ++telemetry_.d2h_snapshot_swaps;
        telemetry_.d2d_bytes_online += expert_bytes(l);
        telemetry_.online_commit_us += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
        return true;
    }

    bool commit_online_promotion(
        hipStream_t compute_stream,
        const std::function<void(unsigned layer, const int32_t* perm, uint32_t hot)>& sync_dev_table_fn = {}) {
        return commit_online_promotion_with_ops(compute_stream, sync_dev_table_fn, DefaultCopyOps{});
    }

    template <class CopyOps>
    void cancel_pending_promotion_with_ops(bool wait_gpu_retire, CopyOps&& ops) noexcept {
        if (pending_promo_.active) {
            const bool recorded = pending_promo_.h2d_event_recorded;
            pending_promo_ = {};
            ++telemetry_.online_cancelled;
            if (recorded && online_h2d_event_) {
                if (wait_gpu_retire) {
                    (void)ops.event_synchronize(online_h2d_event_);
                    online_h2d_retiring_ = false;
                } else {
                    online_h2d_retiring_ = (ops.event_query(online_h2d_event_) != hipSuccess);
                }
            }
        }
        if (wait_gpu_retire) {
            if (online_h2d_retiring_ && online_h2d_event_) {
                (void)ops.event_synchronize(online_h2d_event_);
                online_h2d_retiring_ = false;
            }
            if (online_commit_in_flight_ && online_commit_event_) {
                (void)ops.event_synchronize(online_commit_event_);
                online_commit_in_flight_ = false;
            }
        }
    }

    void cancel_pending_promotion(bool wait_gpu_retire) noexcept {
        cancel_pending_promotion_with_ops(wait_gpu_retire, DefaultCopyOps{});
    }

    // ---- §4: Cross-layer VMM Placement & Spread-tail Startup ----

    VmmInitPolicy vmm_init_policy() const noexcept { return vmm_init_policy_; }
    void set_vmm_cost_scoring(bool enable) noexcept { vmm_cost_score_ = enable; }
    void set_cross_layer_policy(uint64_t margin, double ratio) noexcept {
        vmm_cross_margin_ = margin;
        vmm_cross_ratio_ = (ratio >= 1.0 && std::isfinite(ratio)) ? ratio : 1.0;
    }

    size_t available_handles() const noexcept { return elastic_ ? free_handles_.size() : 0u; }
    size_t total_pool_handles() const noexcept { return elastic_ ? pool_handles_.size() : 0u; }
    size_t kv_min_handles() const noexcept { return elastic_ ? geom_.kv_min_handles : 0u; }
    size_t kv_mapped_handles_count() const noexcept {
        if (!elastic_) return 0u;
        size_t sum = 0;
        for (unsigned fa = 0; fa < attention_layers; ++fa) {
            sum += kv_mapped_handles_[fa][0].size() + kv_mapped_handles_[fa][1].size();
        }
        return sum;
    }

    size_t handles_freed_on_evict_layer(unsigned layer) const noexcept {
        if (!elastic_ || layer >= layers) return 0u;
        const int gi = top_resident_group(layer);
        return (gi >= 0) ? handles_freed_on_evict(groups_[size_t(gi)]) : 0u;
    }

    size_t handles_needed_to_promote_layer(unsigned layer) const noexcept {
        if (!elastic_ || layer >= layers) return 0u;
        const int gi = top_evicted_group(layer);
        return (gi >= 0) ? handles_needed_to_promote(groups_[size_t(gi)]) : 0u;
    }

    double cpu_cost_per_handle_layer(unsigned layer) const noexcept {
        if (!elastic_ || layer >= layers) return std::numeric_limits<double>::infinity();
        const int gi = top_resident_group(layer);
        return (gi >= 0) ? cpu_cost_per_handle(groups_[size_t(gi)]) : std::numeric_limits<double>::infinity();
    }

    // Pure CPU preview of startup elastic layout for reverse vs spread_tail comparison and testing.
    static std::optional<ElasticLayoutPreview> plan_elastic_layout_preview(
        const Strides& stride, uint32_t pages, size_t k_page, size_t v_page,
        uint64_t pool_and_weights, size_t vmm_gran, VmmInitPolicy policy) {
        uint64_t routed_exact = 0;
        size_t min_plane_stride = std::numeric_limits<size_t>::max();
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned p = 0; p < planes; ++p) {
                if (!stride[l][p]) return std::nullopt;
                min_plane_stride = std::min(min_plane_stride, stride[l][p]);
                routed_exact += uint64_t(experts) * stride[l][p];
            }
        }
        auto layout = plan_elastic_layout_impl(
            stride, pages, k_page, v_page, pool_and_weights, routed_exact, min_plane_stride, vmm_gran, policy);
        if (!layout) return std::nullopt;

        ElasticLayoutPreview out{};
        out.geometry = layout->geometry;
        out.policy = policy;
        out.fixed_hot = layout->fixed_hot;
        out.initial_hot = layout->fixed_hot;
        out.total_elastic_groups = layout->groups.size();
        out.total_pool_handles = layout->total_pool_handles;
        out.fixed_prefix_bytes = layout->fixed_prefix_bytes;
        out.committed_vram_bytes =
            layout->fixed_prefix_bytes + uint64_t(layout->total_pool_handles) * layout->geometry.unit_bytes;
        out.max_slabs = layout->max_slabs;
        out.initial_cold_experts = layout->initial_cold_experts;

        // Compute initial mapped KV slabs with leftover free handles (exact match to try_init_elastic).
        size_t used_exp_handles = 0;
        std::array<std::array<size_t, planes>, layers> cur_blk = layout->fixed_blocks;
        for (const auto& g : layout->groups) {
            ++out.elastic_group_count[g.layer];
            if (!g.resident) {
                ++out.initial_evicted_groups;
                continue;
            }
            for (unsigned p = 0; p < planes; ++p) {
                const size_t target = div_ceil_sz(size_t(g.first + g.count) * stride[g.layer][p], layout->geometry.unit_bytes);
                used_exp_handles += (target - cur_blk[g.layer][p]);
                cur_blk[g.layer][p] = target;
            }
            out.initial_hot[g.layer] = g.first + g.count;
        }
        size_t kv_handles = layout->geometry.kv_min_handles;
        size_t free_h = (layout->total_pool_handles > used_exp_handles + kv_handles)
            ? (layout->total_pool_handles - used_exp_handles - kv_handles)
            : 0u;
        uint32_t slabs = 1u;
        while (slabs < layout->max_slabs) {
            const uint32_t next_s = slabs + 1u;
            const size_t p_cur = std::min<size_t>(pages, size_t(slabs) * layout->geometry.pages_per_slab);
            const size_t p_next = std::min<size_t>(pages, size_t(next_s) * layout->geometry.pages_per_slab);
            const size_t cur_k = div_ceil_sz(p_cur * k_page, layout->geometry.unit_bytes);
            const size_t cur_v = div_ceil_sz(p_cur * v_page, layout->geometry.unit_bytes);
            const size_t nxt_k = div_ceil_sz(p_next * k_page, layout->geometry.unit_bytes);
            const size_t nxt_v = div_ceil_sz(p_next * v_page, layout->geometry.unit_bytes);
            const size_t need = size_t(attention_layers) * ((nxt_k - cur_k) + (nxt_v - cur_v));
            if (need > free_h) break;
            free_h -= need;
            slabs = next_s;
        }
        out.initial_mapped_slabs = slabs;
        return out;
    }

    // Bounded cross-layer handle-priced VMM rebalance (drained boundary only; independent of per-expert online swaps).
    // Compares outermost resident groups against innermost evicted groups across layers, pricing actual rounded
    // handles freed and needed across all 3 planes while preserving contiguous per-layer resident prefixes,
    // used_page_end <= mapped_pages(), mapped KV floor, and cooldown/hysteresis.
    uint32_t rebalance_vmm_cross_layer(uint32_t used_page_end, uint32_t max_moves = 2u,
                                       bool ignore_cooldown = false) {
        if (!elastic_ || unhealthy() || max_moves == 0u || evicted_groups_ == 0u) return 0u;
        if (used_page_end > mapped_pages()) return 0u;
        if (mapped_slabs_ < floor_mapped_ || kv_mapped_handles_count() < geom_.kv_min_handles) return 0u;
        if (!ignore_cooldown && evictions_ > 0u && Clock::now() < last_evict_ + kReclaimCooldown) {
            return 0u;
        }

        cancel_pending_promotion(true);
        uint32_t moves = 0u;
        for (uint32_t step = 0u; step < max_moves; ++step) {
            int best_promo = -1;
            int best_evict = -1;
            double best_gain = 0.0;
            uint64_t best_promo_hits = 0u;
            uint64_t best_evict_hits = std::numeric_limits<uint64_t>::max();
            unsigned best_dst_layer = layers;
            bool best_needs_evict = true;

            for (unsigned l_dst = 0; l_dst < layers; ++l_dst) {
                const int p_gi = top_evicted_group(l_dst);
                if (p_gi < 0) continue;
                const auto& pg = groups_[size_t(p_gi)];
                const size_t needed = handles_needed_to_promote(pg);
                const uint64_t p_hits = group_hits(pg);
                if (p_hits < vmm_cross_margin_) continue;
                const double p_rate = double(p_hits) / double(std::max<size_t>(1u, needed));

                if (free_handles_.size() >= needed) {
                    const double gain = p_rate;
                    if (best_promo < 0 || gain > best_gain ||
                        (gain == best_gain && p_hits > best_promo_hits) ||
                        (gain == best_gain && p_hits == best_promo_hits && l_dst < best_dst_layer)) {
                        best_promo = p_gi;
                        best_evict = -1;
                        best_gain = gain;
                        best_promo_hits = p_hits;
                        best_evict_hits = 0u;
                        best_dst_layer = l_dst;
                        best_needs_evict = false;
                    }
                    continue;
                }

                for (unsigned l_src = 0; l_src < layers; ++l_src) {
                    if (l_src == l_dst) continue;
                    const int e_gi = top_resident_group(l_src);
                    if (e_gi < 0) continue;
                    const auto& eg = groups_[size_t(e_gi)];
                    const size_t freed = handles_freed_on_evict(eg);
                    if (free_handles_.size() + freed < needed) continue;

                    const uint64_t e_hits = group_hits(eg);
                    if (p_hits < e_hits + vmm_cross_margin_) continue;
                    const double e_rate = double(e_hits) / double(std::max<size_t>(1u, freed));
                    if (e_hits > 0u && p_rate <= e_rate * vmm_cross_ratio_) continue;
                    const double gain = p_rate - e_rate;
                    if (gain <= 0.0) continue;

                    if (best_promo < 0 || gain > best_gain ||
                        (gain == best_gain && p_hits > best_promo_hits) ||
                        (gain == best_gain && p_hits == best_promo_hits && e_hits < best_evict_hits) ||
                        (gain == best_gain && p_hits == best_promo_hits && e_hits == best_evict_hits && l_dst < best_dst_layer)) {
                        best_promo = p_gi;
                        best_evict = e_gi;
                        best_gain = gain;
                        best_promo_hits = p_hits;
                        best_evict_hits = e_hits;
                        best_dst_layer = l_dst;
                        best_needs_evict = true;
                    }
                }
            }

            if (best_promo < 0) break;
            if (best_needs_evict) {
                if (best_evict < 0) break;
                evict_group(static_cast<size_t>(best_evict));
            }
            promote_group(static_cast<size_t>(best_promo));
            ++moves;
            ++telemetry_.vmm_cross_layer_swaps;
        }
        return moves;
    }

    // Verifies all internal VMM & permutation invariants (for diagnostics and unit tests).
    bool check_vmm_invariants() const noexcept {
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned e = 0; e < experts; ++e) {
                const int32_t p = perm_[l][e];
                if (p < 0 || unsigned(p) >= experts) return false;
                if (inv_perm_[l][unsigned(p)] != int32_t(e)) return false;
            }
        }
        if (!elastic_) return true;
        size_t mapped_exp = 0;
        for (unsigned l = 0; l < layers; ++l) {
            bool seen_evicted = false;
            unsigned expected_hot = fixed_hot_[l];
            for (size_t gi : layer_groups_[l]) {
                const auto& g = groups_[gi];
                if (g.layer != l) return false;
                if (g.resident) {
                    if (seen_evicted) return false; // Non-contiguous resident prefix!
                    if (g.first != expected_hot) return false;
                    expected_hot = g.first + g.count;
                } else {
                    seen_evicted = true;
                }
            }
            if (hot_count_[l] != expected_hot) return false;
            for (unsigned p = 0; p < planes; ++p) {
                mapped_exp += exp_mapped_handles_[l][p].size();
                const size_t req_tot = div_ceil_sz(size_t(hot_count_[l]) * stride_[l][p], geom_.unit_bytes);
                const size_t req_el = (req_tot > fixed_blocks_[l][p]) ? (req_tot - fixed_blocks_[l][p]) : 0u;
                if (exp_mapped_handles_[l][p].size() != req_el) return false;
            }
        }
        const size_t mapped_kv = kv_mapped_handles_count();
        if (mapped_kv < geom_.kv_min_handles) return false;
        if (mapped_exp + mapped_kv + free_handles_.size() != pool_handles_.size()) return false;
        return true;
    }

    // ---- Synthetic Unit Test Hooks (no effect on production paths) ----
    void set_online_staging_for_test(std::array<uint8_t*, planes> planes_ptr, uint64_t total_bytes,
                                     hipEvent_t h2d_ev = nullptr, hipEvent_t commit_ev = nullptr) noexcept {
        release_online_staging();
        online_staging_plane_ = planes_ptr;
        online_staging_bytes_ = total_bytes;
        online_staging_owned_ = false;
        online_events_owned_ = false;
        online_h2d_event_ = h2d_ev;
        online_commit_event_ = commit_ev;
        refresh_memory_telemetry();
    }

    // Attaches host mirror backing for a resident slot range (e.g., in static-mode CPU unit tests).
    void attach_resident_mirror_for_test(unsigned layer, unsigned first, unsigned count, bool mark_valid = true) {
        if (layer >= layers || first >= experts || first + count > experts || count == 0u) return;
        Group g{};
        g.layer = layer;
        g.first = first;
        g.count = count;
        g.resident = (first + count <= hot_count_[layer]);
        g.host_valid = true;
        for (unsigned p = 0; p < planes; ++p) {
            const size_t nb = size_t(count) * stride_[layer][p];
            g.host_buf[p] = PinnedHostBuf(nb);
            g.bytes += nb;
        }
        const size_t gi = groups_.size();
        groups_.push_back(std::move(g));
        layer_groups_[layer].push_back(gi);
        for (unsigned s = first; s < first + count; ++s) {
            slot_to_group_[layer][s] = int(gi);
            slot_plane_mirror_mask_[layer][s] = mark_valid ? 0x7u : 0u;
            slot_mirror_valid_[layer][s] = mark_valid;
        }
        refresh_memory_telemetry();
    }

    void set_slot_mirror_valid_for_test(unsigned layer, unsigned phys_slot, bool valid) noexcept {
        if (layer >= layers || phys_slot >= experts) return;
        slot_plane_mirror_mask_[layer][phys_slot] = valid ? 0x7u : 0u;
        slot_mirror_valid_[layer][phys_slot] = valid;
    }

    void bump_placement_gen_for_test() noexcept { bump_placement_gen(); }

    void set_pending_h2d_recorded_for_test(bool recorded) noexcept {
        if (pending_promo_.active) pending_promo_.h2d_event_recorded = recorded;
    }

    Model::ElasticStats stats() const noexcept {
        Model::ElasticStats s{};
        if (!elastic_) return s;
        s.active = true;
        s.pre_mirrored = pre_mirrored_;
        s.total_slabs = max_kv_slabs_;
        s.expert_slabs = static_cast<uint32_t>(groups_.size());
        s.evicted_slabs = evicted_groups_;
        s.active_offloaded_experts = cold_experts();
        s.mapped_kv_pages = mapped_pages();
        s.max_kv_pages = pages_;
        s.evictions = evictions_;
        s.promotions = promotions_;
        return s;
    }

private:
    struct Group {
        unsigned layer = 0;
        unsigned first = 0;
        unsigned count = 0;
        uint64_t bytes = 0;
        bool resident = true;
        bool host_valid = false;
        std::array<PinnedHostBuf, planes> host_buf;
    };

    void map_handle(uint8_t* va, size_t bytes, hipMemGenericAllocationHandle_t h) const {
        offload_check(hipMemMap(va, bytes, 0, h, 0), "map device handle");
        hipMemAccessDesc access{};
        access.location.type = hipMemLocationTypeDevice;
        access.location.id = device_;
        access.flags = hipMemAccessFlagsProtReadWrite;
        const hipError_t err = hipMemSetAccess(va, bytes, &access, 1);
        if (err != hipSuccess) {
            (void)hipMemUnmap(va, bytes);
            offload_check(err, "set GPU access");
        }
    }

    hipMemGenericAllocationHandle_t create_device_handle(size_t bytes) const {
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = device_;
        hipMemGenericAllocationHandle_t h{};
        offload_check(hipMemCreate(&h, bytes, &prop, 0), "create device handle");
        return h;
    }

    uint64_t group_hits(const Group& g) const noexcept {
        uint64_t sum = 0;
        for (unsigned s = g.first; s < g.first + g.count; ++s) {
            sum += expert_hits_[g.layer][size_t(inv_perm_[g.layer][s])];
        }
        return sum;
    }

    // Outermost resident elastic group on layer l (keeps [0..hot_count_[l]) contiguous).
    int top_resident_group(unsigned l) const noexcept {
        const auto& lg = layer_groups_[l];
        for (auto it = lg.rbegin(); it != lg.rend(); ++it) {
            if (groups_[*it].resident) return int(*it);
        }
        return -1;
    }

    // Innermost evicted elastic group on layer l (keeps [0..hot_count_[l]) contiguous).
    int top_evicted_group(unsigned l) const noexcept {
        for (size_t gi : layer_groups_[l]) {
            if (!groups_[gi].resident) return int(gi);
        }
        return -1;
    }

    void init_policy_from_env() noexcept {
        if (const size_t w = offload_env_size("G4_QWEN4_EC_AGE_ROUTES"); w > 0u) {
            decode_age_window_routes_ = w;
        } else {
            decode_age_window_routes_ = kDefaultDecodeAgeRoutes;
        }
        if (const char* v = std::getenv("G4_QWEN4_EC_ADMIT_MARGIN"); v && *v) {
            promo_policy_.admit_margin = offload_env_size("G4_QWEN4_EC_ADMIT_MARGIN");
        } else {
            promo_policy_.admit_margin = 2u;
        }
        promo_policy_.admit_ratio = std::max(1.0, offload_env_double("G4_QWEN4_EC_ADMIT_RATIO", 1.0));
        promo_policy_.probation = offload_env_flag("G4_QWEN4_EC_PROBATION", false);
        promo_policy_.cost_aware = offload_env_flag("G4_QWEN4_EC_COST_AWARE", false);
        if (const size_t qcap = offload_env_size("G4_QWEN4_EC_QUEUE_CAP"); qcap > 0u) {
            promo_queue_cap_ = qcap;
        } else {
            promo_queue_cap_ = kDefaultPromoQueueCap;
        }
        vmm_init_policy_ = parse_vmm_init_policy();
        vmm_cost_score_ = offload_env_flag("G4_QWEN4_VMM_COST_SCORE", false);
        if (const char* v = std::getenv("G4_QWEN4_VMM_CROSS_MARGIN"); v && *v) {
            vmm_cross_margin_ = offload_env_size("G4_QWEN4_VMM_CROSS_MARGIN");
        } else {
            vmm_cross_margin_ = 4u;
        }
        vmm_cross_ratio_ = std::max(1.0, offload_env_double("G4_QWEN4_VMM_CROSS_RATIO", 1.25));
        telemetry_.placement_gen = placement_gen_;
    }

    void bump_placement_gen() noexcept {
        ++placement_gen_;
        telemetry_.placement_gen = placement_gen_;
    }

    void recompute_layer_permuted(unsigned l) noexcept {
        bool is_perm = false;
        for (unsigned e = 0; e < experts; ++e) {
            if (perm_[l][e] != int32_t(e)) {
                is_perm = true;
                break;
            }
        }
        layer_permuted_[l] = is_perm;
        any_permuted_ = std::any_of(layer_permuted_.begin(), layer_permuted_.end(), [](bool v) { return v; });
    }

    void ensure_swap_bounce() {
        for (unsigned p = 0; p < planes; ++p) {
            if (swap_bounce_[p].size() < max_plane_stride_[p]) {
                swap_bounce_[p].resize(max_plane_stride_[p]);
            }
        }
    }

    void ensure_online_rollback_buf() {
        for (unsigned p = 0; p < planes; ++p) {
            if (online_rollback_buf_[p].bytes < max_plane_stride_[p]) {
                online_rollback_buf_[p] = PinnedHostBuf(max_plane_stride_[p]);
            }
        }
    }

    bool slot_gpu_mapped(unsigned l, unsigned phys_slot) const noexcept {
        if (l >= layers || phys_slot >= hot_count_[l]) return false;
        if (!elastic_) return true;
        for (unsigned p = 0; p < planes; ++p) {
            const size_t req_tot = div_ceil_sz(size_t(phys_slot + 1u) * stride_[l][p], geom_.unit_bytes);
            const size_t mapped_tot = fixed_blocks_[l][p] + exp_mapped_handles_[l][p].size();
            if (req_tot > mapped_tot) return false;
        }
        return true;
    }

    void refresh_memory_telemetry() noexcept {
        uint64_t mirror_bytes = 0;
        for (const auto& g : groups_) {
            if (!g.host_valid) continue;
            for (unsigned p = 0; p < planes; ++p) mirror_bytes += g.host_buf[p].bytes;
        }
        uint64_t kv_bytes = 0;
        if (elastic_) {
            for (unsigned fa = 0; fa < attention_layers; ++fa) {
                kv_bytes += uint64_t(kv_mapped_handles_[fa][0].size() + kv_mapped_handles_[fa][1].size()) *
                            geom_.unit_bytes;
            }
        } else {
            kv_bytes = uint64_t(attention_layers) * uint64_t(pages_) * uint64_t(k_page_ + v_page_);
        }
        telemetry_.online_staging_bytes = online_staging_bytes_;
        telemetry_.pinned_mirror_bytes = mirror_bytes;
        telemetry_.fixed_expert_bytes = fixed_expert_bytes_;
        telemetry_.mapped_kv_bytes = kv_bytes;
        telemetry_.available_handles = elastic_ ? free_handles_.size() : 0u;
    }

    size_t handles_freed_on_evict(const Group& g) const noexcept {
        if (!g.resident) return 0u;
        size_t freed = 0;
        for (unsigned p = 0; p < planes; ++p) {
            const size_t keep_total = div_ceil_sz(size_t(g.first) * stride_[g.layer][p], geom_.unit_bytes);
            const size_t keep_el = (keep_total > fixed_blocks_[g.layer][p]) ? (keep_total - fixed_blocks_[g.layer][p]) : 0u;
            const size_t cur_el = exp_mapped_handles_[g.layer][p].size();
            if (cur_el > keep_el) freed += (cur_el - keep_el);
        }
        return freed;
    }

    double cpu_cost_per_handle(const Group& g) const noexcept {
        const size_t freed = handles_freed_on_evict(g);
        if (freed == 0u) return std::numeric_limits<double>::infinity();
        const double demand = std::max(1.0, double(group_hits(g)));
        double transition_weight = 1.0;
        if (hot_count_[g.layer] == experts) {
            // Breaking an all-resident layer loses zero-cold GPU-only fast path and exposes CPU sync latency.
            transition_weight = 2.0;
        } else if (g.first == 0u) {
            // Emptying a layer completely eliminates its remaining GPU residency.
            transition_weight = 0.75;
        }
        return (demand * transition_weight) / double(freed);
    }

    size_t handles_needed_to_promote(const Group& g) const noexcept {
        size_t need = 0;
        for (unsigned p = 0; p < planes; ++p) {
            const size_t target = div_ceil_sz(size_t(g.first + g.count) * stride_[g.layer][p], geom_.unit_bytes);
            const size_t cur = exp_mapped_handles_[g.layer][p].size() + fixed_blocks_[g.layer][p];
            if (target > cur) need += (target - cur);
        }
        return need;
    }

    int pick_evict_victim() const noexcept {
        int victim = -1;
        uint64_t best_hits = std::numeric_limits<uint64_t>::max();
        double best_cost = std::numeric_limits<double>::infinity();
        // Scan from layer 39 down to 0 so ties keep layer 0 (overlapping PLE fetch) resident longest.
        for (unsigned l = layers; l-- > 0;) {
            const int gi = top_resident_group(l);
            if (gi < 0) continue;
            const auto& g = groups_[size_t(gi)];
            if (vmm_cost_score_) {
                const double c = cpu_cost_per_handle(g);
                if (victim < 0 || c < best_cost) {
                    best_cost = c;
                    victim = gi;
                }
            } else {
                const uint64_t h = group_hits(g);
                if (victim < 0 || h < best_hits) {
                    best_hits = h;
                    victim = gi;
                }
            }
        }
        return victim;
    }

    int pick_promote_candidate() const noexcept {
        int best = -1;
        uint64_t best_hits = 0;
        // Scan from layer 0 up to 39 so ties promote earlier layers first.
        for (unsigned l = 0; l < layers; ++l) {
            const int gi = top_evicted_group(l);
            if (gi < 0) continue;
            const auto& g = groups_[size_t(gi)];
            if (handles_needed_to_promote(g) > free_handles_.size()) continue;
            const uint64_t h = group_hits(g);
            if (best < 0 || h > best_hits) {
                best_hits = h;
                best = gi;
            }
        }
        return best;
    }

    void evict_group(size_t gi) {
        cancel_pending_promotion(true);
        auto& g = groups_[gi];
        const unsigned l = g.layer;
        // Step 1: Ensure host copy exists BEFORE unmapping any GPU handle (transactional safety).
        if (!g.host_valid) {
            std::array<PinnedHostBuf, planes> tmp;
            uint64_t copied = 0;
            for (unsigned p = 0; p < planes; ++p) {
                const size_t nbytes = size_t(g.count) * stride_[l][p];
                tmp[p] = PinnedHostBuf(nbytes);
                offload_check(hipMemcpy(tmp[p].p, weight_va_[l][p] + size_t(g.first) * stride_[l][p],
                                        nbytes, hipMemcpyDeviceToHost),
                              "lazy evict D2H");
                copied += nbytes;
            }
            g.host_buf = std::move(tmp);
            g.host_valid = true;
            telemetry_.vmm_evict_d2h_bytes += copied;
            for (unsigned s = g.first; s < g.first + g.count; ++s) {
                slot_plane_mirror_mask_[l][s] = 0x7u;
                slot_mirror_valid_[l][s] = true;
            }
        }
        // Step 2: Unmap only full tail unit_bytes blocks strictly beyond g.first * stride[l][p].
        for (unsigned p = 0; p < planes; ++p) {
            const size_t keep_total = div_ceil_sz(size_t(g.first) * stride_[l][p], geom_.unit_bytes);
            const size_t keep_el = (keep_total > fixed_blocks_[l][p]) ? (keep_total - fixed_blocks_[l][p]) : 0u;
            auto& mapped = exp_mapped_handles_[l][p];
            while (mapped.size() > keep_el) {
                const size_t block_idx = fixed_blocks_[l][p] + mapped.size() - 1u;
                uint8_t* va = weight_va_[l][p] + block_idx * geom_.unit_bytes;
                offload_check(hipMemUnmap(va, geom_.unit_bytes), "evict unmap expert block");
                free_handles_.push_back(mapped.back());
                mapped.pop_back();
            }
        }
        g.resident = false;
        hot_count_[l] = g.first;
        ++evicted_groups_;
        ++evictions_;
        last_evict_ = Clock::now();
        bump_placement_gen();
        refresh_memory_telemetry();
    }

    void promote_group(size_t gi) {
        cancel_pending_promotion(true);
        auto& g = groups_[gi];
        const unsigned l = g.layer;
        struct MappedRec { unsigned p; size_t block_idx; uint32_t handle_idx; };
        std::vector<MappedRec> added;
        added.reserve(handles_needed_to_promote(g));
        uint64_t copied = 0;
        try {
            for (unsigned p = 0; p < planes; ++p) {
                const size_t target_total = div_ceil_sz(size_t(g.first + g.count) * stride_[l][p], geom_.unit_bytes);
                const size_t target_el = (target_total > fixed_blocks_[l][p]) ? (target_total - fixed_blocks_[l][p]) : 0u;
                auto& mapped = exp_mapped_handles_[l][p];
                mapped.reserve(target_el);
                while (mapped.size() < target_el) {
                    if (free_handles_.empty()) {
                        throw std::runtime_error("Qwen4 elastic: unexpected handle shortage on promote");
                    }
                    const uint32_t h_idx = free_handles_.back();
                    const size_t block_idx = fixed_blocks_[l][p] + mapped.size();
                    uint8_t* va = weight_va_[l][p] + block_idx * geom_.unit_bytes;
                    map_handle(va, geom_.unit_bytes, pool_handles_[h_idx]);
                    free_handles_.pop_back();
                    mapped.push_back(h_idx);
                    added.push_back({p, block_idx, h_idx});
                }
            }
            for (unsigned p = 0; p < planes; ++p) {
                const size_t nbytes = size_t(g.count) * stride_[l][p];
                offload_check(hipMemcpy(weight_va_[l][p] + size_t(g.first) * stride_[l][p],
                                        g.host_buf[p].p, nbytes, hipMemcpyHostToDevice),
                              "promote expert H2D");
                copied += nbytes;
            }
        } catch (...) {
            // Roll back any newly mapped blocks so pool accounting stays consistent.
            for (auto it = added.rbegin(); it != added.rend(); ++it) {
                uint8_t* va = weight_va_[l][it->p] + it->block_idx * geom_.unit_bytes;
                (void)hipMemUnmap(va, geom_.unit_bytes);
                auto& mapped = exp_mapped_handles_[l][it->p];
                if (!mapped.empty() && mapped.back() == it->handle_idx) mapped.pop_back();
                free_handles_.push_back(it->handle_idx);
            }
            refresh_memory_telemetry();
            throw;
        }
        g.resident = true;
        hot_count_[l] = g.first + g.count;
        --evicted_groups_;
        ++promotions_;
        telemetry_.vmm_promote_h2d_bytes += copied;
        if (!pre_mirrored_) {
            for (unsigned p = 0; p < planes; ++p) g.host_buf[p].reset();
            g.host_valid = false;
            for (unsigned s = g.first; s < g.first + g.count; ++s) {
                slot_plane_mirror_mask_[l][s] = 0u;
                slot_mirror_valid_[l][s] = false;
            }
        } else {
            for (unsigned s = g.first; s < g.first + g.count; ++s) {
                slot_plane_mirror_mask_[l][s] = 0x7u;
                slot_mirror_valid_[l][s] = true;
            }
        }
        bump_placement_gen();
        refresh_memory_telemetry();
    }

    size_t kv_handles_needed_for_slabs(uint32_t slabs) const noexcept {
        const size_t p_end = std::min<size_t>(pages_, size_t(slabs) * geom_.pages_per_slab);
        const size_t need_k = div_ceil_sz(p_end * k_page_, geom_.unit_bytes);
        const size_t need_v = div_ceil_sz(p_end * v_page_, geom_.unit_bytes);
        size_t need = 0;
        for (unsigned fa = 0; fa < attention_layers; ++fa) {
            if (need_k > kv_mapped_handles_[fa][0].size()) need += need_k - kv_mapped_handles_[fa][0].size();
            if (need_v > kv_mapped_handles_[fa][1].size()) need += need_v - kv_mapped_handles_[fa][1].size();
        }
        return need;
    }

    void map_kv_to_slabs(uint32_t target_slabs) {
        const size_t p_end = std::min<size_t>(pages_, size_t(target_slabs) * geom_.pages_per_slab);
        const std::array<size_t, 2> target_blk = {
            div_ceil_sz(p_end * k_page_, geom_.unit_bytes),
            div_ceil_sz(p_end * v_page_, geom_.unit_bytes),
        };
        struct KvRec { unsigned fa; unsigned p; size_t blk; uint32_t h_idx; };
        std::vector<KvRec> added;
        added.reserve(kv_handles_needed_for_slabs(target_slabs));
        try {
            for (unsigned fa = 0; fa < attention_layers; ++fa) {
                for (unsigned p = 0; p < 2u; ++p) {
                    auto& mapped = kv_mapped_handles_[fa][p];
                    mapped.reserve(target_blk[p]);
                    while (mapped.size() < target_blk[p]) {
                        if (free_handles_.empty()) {
                            throw std::runtime_error("Qwen4 elastic: unexpected handle shortage on KV grow");
                        }
                        const uint32_t h_idx = free_handles_.back();
                        const size_t blk = mapped.size();
                        map_handle(kv_va_[fa][p] + blk * geom_.unit_bytes, geom_.unit_bytes, pool_handles_[h_idx]);
                        free_handles_.pop_back();
                        mapped.push_back(h_idx);
                        added.push_back({fa, p, blk, h_idx});
                    }
                }
            }
        } catch (...) {
            for (auto it = added.rbegin(); it != added.rend(); ++it) {
                (void)hipMemUnmap(kv_va_[it->fa][it->p] + it->blk * geom_.unit_bytes, geom_.unit_bytes);
                auto& mapped = kv_mapped_handles_[it->fa][it->p];
                if (!mapped.empty() && mapped.back() == it->h_idx) mapped.pop_back();
                free_handles_.push_back(it->h_idx);
            }
            throw;
        }
        mapped_slabs_ = target_slabs;
        refresh_memory_telemetry();
    }

    void shrink_kv_one_slab() {
        const uint32_t next_slabs = mapped_slabs_ - 1u;
        const size_t p_end = std::min<size_t>(pages_, size_t(next_slabs) * geom_.pages_per_slab);
        const std::array<size_t, 2> keep_blk = {
            div_ceil_sz(p_end * k_page_, geom_.unit_bytes),
            div_ceil_sz(p_end * v_page_, geom_.unit_bytes),
        };
        for (unsigned fa = 0; fa < attention_layers; ++fa) {
            for (unsigned p = 0; p < 2u; ++p) {
                auto& mapped = kv_mapped_handles_[fa][p];
                while (mapped.size() > keep_blk[p]) {
                    const size_t blk = mapped.size() - 1u;
                    offload_check(hipMemUnmap(kv_va_[fa][p] + blk * geom_.unit_bytes, geom_.unit_bytes),
                                  "reclaim unmap KV block");
                    free_handles_.push_back(mapped.back());
                    mapped.pop_back();
                }
            }
        }
        mapped_slabs_ = next_slabs;
        refresh_memory_telemetry();
    }

    void grow(uint32_t target_slabs) {
        if (mapped_slabs_ < target_slabs) {
            cancel_pending_promotion(true);
        }
        while (mapped_slabs_ < target_slabs) {
            const uint32_t next_slabs = mapped_slabs_ + 1u;
            const size_t need = kv_handles_needed_for_slabs(next_slabs);
            uint32_t evicted_now = 0u;
            while (free_handles_.size() < need) {
                const int victim = pick_evict_victim();
                if (victim < 0) {
                    throw std::runtime_error("Qwen4 elastic: exhausted evictable expert groups during KV growth");
                }
                evict_group(static_cast<size_t>(victim));
                ++evicted_now;
            }
            map_kv_to_slabs(next_slabs);
            if (evicted_now > 0u) {
                std::cerr << "[FailNot Elastic Qwen4] Evicted " << evicted_now
                          << " expert group(s) -> CPU (" << (pre_mirrored_ ? "0-copy pre-mirrored" : "lazy-d2h")
                          << ") -> mapped_kv=" << mapped_pages() << "/" << pages_
                          << " pages, active_offloaded=" << cold_experts()
                          << "/" << (layers * experts) << " experts\n";
            }
        }
    }

    struct ElasticLayout {
        ElasticGeometry geometry{};
        std::array<std::array<size_t, planes>, layers> full_blocks{};
        std::array<std::array<size_t, planes>, layers> fixed_blocks{};
        std::array<uint32_t, layers> fixed_hot{};
        std::vector<Group> groups;
        size_t total_pool_handles = 0;
        uint64_t fixed_prefix_bytes = 0;
        uint32_t max_slabs = 0;
        uint32_t initial_cold_experts = 0;
    };

    static std::optional<ElasticLayout> plan_elastic_layout_impl(
        const Strides& stride, uint32_t pages, size_t k_page, size_t v_page,
        uint64_t pool_and_weights, uint64_t routed_exact,
        size_t min_plane_stride, size_t vmm_gran, VmmInitPolicy policy) {
        const uint64_t initial_headroom =
            (pool_and_weights > routed_exact) ? (pool_and_weights - routed_exact) : 0ull;

        ElasticLayout layout;
        layout.geometry = compute_elastic_geometry(
            vmm_gran, pages, k_page, v_page, initial_headroom, min_plane_stride, attention_layers, experts);
        const auto& geom = layout.geometry;
        if (!geom.unit_bytes || !geom.pages_per_slab) return std::nullopt;

        const uint64_t max_kv_vmm_bytes = uint64_t(geom.kv_max_handles) * geom.unit_bytes;
        layout.max_slabs = static_cast<uint32_t>(div_ceil_sz(pages, geom.pages_per_slab));
        if (layout.max_slabs < 2u || max_kv_vmm_bytes > pool_and_weights) return std::nullopt;

        // Compute full rounded block counts per (layer, plane) and carve elastic tail groups
        // so fixed_prefix_vmm + max_kv_vmm <= pool_and_weights.
        auto& full_blk = layout.full_blocks;
        auto& fix_blk = layout.fixed_blocks;
        auto& fixed_prefix_bytes = layout.fixed_prefix_bytes;
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned p = 0; p < planes; ++p) {
                full_blk[l][p] = div_ceil_sz(size_t(experts) * stride[l][p], geom.unit_bytes);
                fix_blk[l][p] = full_blk[l][p];
                fixed_prefix_bytes += uint64_t(fix_blk[l][p]) * geom.unit_bytes;
            }
        }

        auto& planned_groups = layout.groups;
        auto carve_one_group = [&](unsigned l, unsigned& end) {
            const unsigned cnt = std::min(geom.group_experts, end);
            const unsigned first = end - cnt;
            uint64_t g_bytes = 0;
            for (unsigned p = 0; p < planes; ++p) {
                const size_t new_fb = div_ceil_sz(size_t(first) * stride[l][p], geom.unit_bytes);
                fixed_prefix_bytes -= uint64_t(fix_blk[l][p] - new_fb) * geom.unit_bytes;
                fix_blk[l][p] = new_fb;
                g_bytes += uint64_t(cnt) * stride[l][p];
            }
            Group g{};
            g.layer = l;
            g.first = first;
            g.count = cnt;
            g.bytes = g_bytes;
            planned_groups.push_back(std::move(g));
            end = first;
        };

        if (policy == VmmInitPolicy::spread_tail) {
            std::array<unsigned, layers> layer_end{};
            layer_end.fill(experts);
            while (fixed_prefix_bytes + max_kv_vmm_bytes > pool_and_weights) {
                bool carved_any = false;
                for (unsigned l = layers; l-- > 0 && fixed_prefix_bytes + max_kv_vmm_bytes > pool_and_weights;) {
                    if (layer_end[l] == 0u) continue;
                    carve_one_group(l, layer_end[l]);
                    carved_any = true;
                }
                if (!carved_any) break;
            }
            for (unsigned l = 0; l < layers; ++l) layout.fixed_hot[l] = layer_end[l];
        } else {
            // Default 'reverse' policy: carve elastic groups from layer 39 down to layer 0.
            for (unsigned l = layers; l-- > 0;) {
                unsigned end = experts;
                while (end > 0u && fixed_prefix_bytes + max_kv_vmm_bytes > pool_and_weights) {
                    carve_one_group(l, end);
                }
                layout.fixed_hot[l] = end;
            }
        }

        if (fixed_prefix_bytes + max_kv_vmm_bytes > pool_and_weights || planned_groups.empty()) {
            return std::nullopt;
        }

        layout.total_pool_handles = static_cast<size_t>((pool_and_weights - fixed_prefix_bytes) / geom.unit_bytes);
        if (layout.total_pool_handles < geom.kv_max_handles) return std::nullopt;

        // Reserve the first KV slab, then reverse so within every layer groups are in strictly ascending
        // g.first order (innermost first -> outermost last), and lower layers populate first.
        std::reverse(planned_groups.begin(), planned_groups.end());
        auto resident_blocks = fix_blk;
        std::array<bool, layers> layer_stopped{};
        size_t free_handles = layout.total_pool_handles - geom.kv_min_handles;
        for (auto& g : planned_groups) {
            auto& blocks = resident_blocks[g.layer];
            std::array<size_t, planes> target{};
            size_t needed = 0;
            for (unsigned p = 0; p < planes; ++p) {
                target[p] = div_ceil_sz(size_t(g.first + g.count) * stride[g.layer][p], geom.unit_bytes);
                needed += target[p] - blocks[p];
            }
            g.resident = !layer_stopped[g.layer] && (needed <= free_handles);
            if (g.resident) {
                free_handles -= needed;
                blocks = target;
            } else {
                layer_stopped[g.layer] = true;
                layout.initial_cold_experts += g.count;
            }
        }
        return layout;
    }

    std::optional<ElasticLayout> plan_elastic_layout(uint64_t pool_and_weights, uint64_t routed_exact,
                                                     size_t min_plane_stride, size_t vmm_gran) const {
        return plan_elastic_layout_impl(
            stride_, pages_, k_page_, v_page_, pool_and_weights, routed_exact,
            min_plane_stride, vmm_gran, vmm_init_policy_);
    }

    bool try_init_elastic(ModelInspection& plan, uint64_t available,
                          uint64_t non_routed_weights, uint64_t virtual_kv,
                          uint64_t meta_bytes, uint64_t routed_exact,
                          size_t min_plane_stride, size_t vmm_gran,
                          bool automatic, uint64_t full_req, bool need_prefill_dma) {
        const uint64_t fixed_non_weight = non_routed_weights + (plan.kv_bytes - virtual_kv)
            + plan.workspace_bytes + plan.reserve_bytes + meta_bytes;
        if (fixed_non_weight >= available) return false;
        const uint64_t elastic_budget = available - fixed_non_weight;
        const auto layout_for_batch = [&](uint32_t batch) -> std::optional<ElasticLayout> {
            const uint64_t staging = prefill_dma_staging_bytes(stride_, batch);
            if (staging >= elastic_budget) return std::nullopt;
            return plan_elastic_layout(elastic_budget - staging, routed_exact, min_plane_stride, vmm_gran);
        };
        // Preserve the initial KV headroom policy when all experts already start on the GPU.
        const uint64_t resident_and_kv = routed_exact + (10ull << 20);
        const uint64_t resident_dma_budget = elastic_budget - std::min(elastic_budget, resident_and_kv);
        dma_batch_ = need_prefill_dma ? prefill_dma_batch_for_budget(stride_, resident_dma_budget) : 0u;
        auto selected = layout_for_batch(dma_batch_);
        if (need_prefill_dma && (!selected || selected->initial_cold_experts > 0u)) {
            for (uint32_t batch = kDefaultDmaBatch; batch > 0u; batch /= 2u) {
                if (batch == dma_batch_) continue;
                auto layout = layout_for_batch(batch);
                if (layout && (!selected || layout->initial_cold_experts < selected->initial_cold_experts ||
                    (layout->initial_cold_experts == selected->initial_cold_experts && batch > dma_batch_))) {
                    dma_batch_ = batch;
                    selected = std::move(layout);
                    if (selected->initial_cold_experts == 0u) break;
                }
            }
        }
        if (!selected) return false;
        staging_bytes_ = prefill_dma_staging_bytes(stride_, dma_batch_);

        // Commit only the selected layout before acquiring HIP resources.
        const auto& full_blk = selected->full_blocks;
        const auto total_pool_handles = selected->total_pool_handles;
        const auto fixed_prefix_bytes = selected->fixed_prefix_bytes;
        geom_ = selected->geometry;
        elastic_ = true;
        max_kv_slabs_ = selected->max_slabs;
        min_kv_slabs_ = 1u;
        fixed_blocks_ = selected->fixed_blocks;
        fixed_hot_ = selected->fixed_hot;
        hot_count_ = fixed_hot_;
        groups_ = std::move(selected->groups);
        for (auto& row : slot_to_group_) row.fill(-1);
        for (auto& lg : layer_groups_) lg.clear();
        for (size_t gi = 0; gi < groups_.size(); ++gi) {
            const auto& g = groups_[gi];
            layer_groups_[g.layer].push_back(gi);
            for (unsigned s = g.first; s < g.first + g.count; ++s) {
                slot_to_group_[g.layer][s] = int(gi);
            }
        }

        // Pre-allocate shared pool of uniform device-only handles.
        try {
            fixed_handles_.reserve(layers * planes);
            pool_handles_.reserve(total_pool_handles);
            free_handles_.reserve(total_pool_handles);
            for (size_t i = 0; i < total_pool_handles; ++i) {
                pool_handles_.push_back(create_device_handle(geom_.unit_bytes));
                free_handles_.push_back(static_cast<uint32_t>(i));
            }

            // Reserve weight VAs & allocate device handles for each fixed prefix.
            // When --vision dynamic requests borrowable capacity, split tail-layer fixed prefixes
            // into <=16 MiB unit-aligned chunks so only the exact deficit is unmapped & restored.
            const size_t split_target = static_cast<size_t>(vision_borrow_split_bytes_);
            const size_t split_chunk = (geom_.unit_bytes > 0u)
                ? std::max<size_t>(geom_.unit_bytes,
                                   ((size_t(16) << 20) / geom_.unit_bytes) * geom_.unit_bytes)
                : (size_t(16) << 20);
            uint64_t total_fixed_all = 0;
            if (split_target > 0u) {
                for (unsigned l = 0; l < layers; ++l)
                    for (unsigned p = 0; p < planes; ++p)
                        total_fixed_all += uint64_t(fixed_blocks_[l][p]) * geom_.unit_bytes;
            }
            const uint64_t split_start_byte = (split_target > 0u && total_fixed_all > split_target)
                ? (total_fixed_all - split_target) : 0ull;
            uint64_t fixed_cursor = 0;
            for (unsigned l = 0; l < layers; ++l) {
                for (unsigned p = 0; p < planes; ++p) {
                    const size_t va_bytes = full_blk[l][p] * geom_.unit_bytes;
                    addresses_.emplace_back(va_bytes, geom_.vmm_gran);
                    weight_va_[l][p] = addresses_.back().data();
                    if (fixed_blocks_[l][p] > 0u) {
                        const size_t fbytes = fixed_blocks_[l][p] * geom_.unit_bytes;
                        const uint64_t f_end = fixed_cursor + fbytes;
                        if (split_target > 0u && f_end > split_start_byte) {
                            size_t off = 0;
                            if (fixed_cursor < split_start_byte) {
                                const size_t prefix = static_cast<size_t>(
                                    ((split_start_byte - fixed_cursor) / geom_.unit_bytes) * geom_.unit_bytes);
                                if (prefix > 0u) {
                                    const auto fh = create_device_handle(prefix);
                                    fixed_handles_.push_back({weight_va_[l][p], prefix, fh, false});
                                    map_handle(weight_va_[l][p], prefix, fh);
                                    fixed_handles_.back().mapped = true;
                                    off = prefix;
                                }
                            }
                            while (off < fbytes) {
                                const size_t sz = std::min(split_chunk, fbytes - off);
                                const auto fh = create_device_handle(sz);
                                fixed_handles_.push_back({weight_va_[l][p] + off, sz, fh, false});
                                map_handle(weight_va_[l][p] + off, sz, fh);
                                fixed_handles_.back().mapped = true;
                                off += sz;
                            }
                        } else {
                            const auto fh = create_device_handle(fbytes);
                            fixed_handles_.push_back({weight_va_[l][p], fbytes, fh, false});
                            map_handle(weight_va_[l][p], fbytes, fh);
                            fixed_handles_.back().mapped = true;
                        }
                        fixed_cursor = f_end;
                    }
                }
            }

            // Reserve KV plane VAs (0 B physical until mapped from pool_handles_).
            for (unsigned fa = 0; fa < attention_layers; ++fa) {
                const std::array<size_t, 2> kv_blk = {geom_.kv_max_blocks_k, geom_.kv_max_blocks_v};
                for (unsigned p = 0; p < 2u; ++p) {
                    addresses_.emplace_back(kv_blk[p] * geom_.unit_bytes, geom_.vmm_gran);
                    kv_va_[fa][p] = addresses_.back().data();
                }
            }

            // Map minimum 1 KV slab first, then map as many elastic expert groups as fit
            // (layer 0 -> layer 39 so earlier layers stay resident initially), then expand KV
            // with any remaining free handles.
            map_kv_to_slabs(min_kv_slabs_);
            for (const auto& g : groups_) {
                if (!g.resident) {
                    ++evicted_groups_;
                    continue;
                }
                const unsigned l = g.layer;
                for (unsigned p = 0; p < planes; ++p) {
                    const size_t target_total = div_ceil_sz(size_t(g.first + g.count) * stride_[l][p], geom_.unit_bytes);
                    const size_t target_el = target_total - fixed_blocks_[l][p];
                    auto& mapped = exp_mapped_handles_[l][p];
                    mapped.reserve(target_el);
                    while (mapped.size() < target_el) {
                        const uint32_t h_idx = free_handles_.back();
                        const size_t blk = fixed_blocks_[l][p] + mapped.size();
                        map_handle(weight_va_[l][p] + blk * geom_.unit_bytes, geom_.unit_bytes, pool_handles_[h_idx]);
                        free_handles_.pop_back();
                        mapped.push_back(h_idx);
                    }
                }
                hot_count_[l] = g.first + g.count;
            }
            while (mapped_slabs_ < max_kv_slabs_ && kv_handles_needed_for_slabs(mapped_slabs_ + 1u) <= free_handles_.size()) {
                map_kv_to_slabs(mapped_slabs_ + 1u);
            }
            floor_mapped_ = mapped_slabs_;
        } catch (...) {
            teardown();
            return false;
        }

        // Pre-mirrored vs lazy-d2h host RAM policy (matches Gemma 4 model.cpp:1576-1580).
        uint64_t total_el_bytes = 0;
        uint32_t total_el_experts = 0;
        for (const auto& g : groups_) {
            total_el_bytes += g.bytes;
            total_el_experts += g.count;
        }
        const uint64_t avail_host = query_available_host_ram_bytes();
        const bool force_lazy = offload_env_flag("G4_ELASTIC_LAZY_D2H", false);
        pre_mirrored_ = !force_lazy && (avail_host >= total_el_bytes + (2ull << 30));

        uint64_t allocated_host = 0;
        for (auto& g : groups_) {
            if (pre_mirrored_ || !g.resident) {
                for (unsigned p = 0; p < planes; ++p) {
                    const size_t nb = size_t(g.count) * stride_[g.layer][p];
                    g.host_buf[p] = PinnedHostBuf(nb);
                    allocated_host += nb;
                }
                g.host_valid = true;
            }
        }

        fixed_expert_bytes_ = fixed_prefix_bytes;
        refresh_memory_telemetry();

        // Update inspection plan to reflect actual committed VRAM (fixed prefix + shared pool + meta/staging).
        plan.auto_offload_triggered = automatic;
        plan.weight_bytes = non_routed_weights + fixed_prefix_bytes;
        plan.kv_bytes = (plan.kv_bytes - virtual_kv) + uint64_t(total_pool_handles) * geom_.unit_bytes;
        plan.workspace_bytes += meta_bytes + staging_bytes_;
        plan.offload_host_bytes = allocated_host;
        plan.elastic_active = true;
        plan.elastic_expert_slabs = static_cast<uint32_t>(groups_.size());
        plan.elastic_total_slabs = max_kv_slabs_;
        plan.elastic_initial_evicted_slabs = evicted_groups_;
        plan.elastic_initial_kv_pages = mapped_pages();
        plan.elastic_pages_per_slab = geom_.pages_per_slab;
        plan.elastic_experts_per_slab = geom_.group_experts;
        plan.elastic_host_mirror_mode = pre_mirrored_ ? "pre-mirrored" : "lazy-d2h";
        plan.offload_experts_per_layer = (evicted_groups_ == 0u) ? 0u : ((cold_experts() + layers - 1u) / layers);

        std::cerr
            << "WARNING: [FailNot] Worst-case Qwen4 VRAM requirement (" << (full_req >> 20)
            << " MiB) exceeds available VRAM (" << (available >> 20) << " MiB).\n"
            << "WARNING: [FailNot] Automatically enabling ROCm VMM Elastic KV<->Expert VRAM Pool:\n"
            << "WARNING: [FailNot]   shared_handles=" << total_pool_handles
            << " (" << (geom_.unit_bytes >> 10) << " KiB/unit, vmm_gran=" << (geom_.vmm_gran >> 10)
            << " KiB, " << geom_.pages_per_slab << " KV pages/slab, " << geom_.group_experts
            << " experts/group), pinned_experts=" << (layers * experts - total_el_experts)
            << "/" << (layers * experts) << ", elastic_experts=" << total_el_experts
            << "/" << (layers * experts) << "\n"
            << "WARNING: [FailNot]   initial_state: " << evicted_groups_ << "/" << groups_.size()
            << " expert groups evicted (offload=" << plan.offload_experts_per_layer
            << "/" << experts << "), initial_kv=" << (uint64_t(mapped_pages()) * kKvPageTokens)
            << " tokens before first eviction, max_kv=" << (uint64_t(pages_) * kKvPageTokens) << " tokens\n"
            << "WARNING: [FailNot]   host_mirror=" << plan.elastic_host_mirror_mode
            << " (host_ram=" << (allocated_host >> 20) << " MiB, avail_host="
            << (avail_host >> 20) << " MiB, prefill_dma_batch=" << dma_batch_ << ").\n";
        return true;
    }

    void init_static(ModelInspection& plan, uint64_t available, uint64_t non_routed_weights,
                     uint64_t meta_bytes, uint32_t manual, bool automatic, uint64_t full_req) {
        elastic_ = false;
        pre_mirrored_ = false;
        for (auto& row : slot_to_group_) row.fill(-1);
        for (auto& lg : layer_groups_) lg.clear();

        const uint64_t fixed = non_routed_weights + plan.kv_bytes + plan.workspace_bytes +
                               plan.reserve_bytes + meta_bytes + staging_bytes_;
        if (fixed > available) {
            throw std::runtime_error("Qwen4 offload: fixed state and requested KV exceed the VRAM budget");
        }
        const uint64_t weight_budget = available - fixed;

        uint64_t gpu_routed = 0;
        for (unsigned l = 0; l < layers; ++l) {
            hot_count_[l] = manual ? (experts - manual) : experts;
            fixed_hot_[l] = hot_count_[l];
            for (unsigned p = 0; p < planes; ++p) {
                const uint64_t gb = uint64_t(hot_count_[l]) * stride_[l][p];
                if (gb > 0) gpu_routed += align256(gb);
            }
        }
        if (!manual) {
            // Evict from layer 39 down to layer 0 so layer 0 (overlapping CPU n-gram fetch) stays hot on GPU.
            for (unsigned l = layers; l-- > 0 && gpu_routed > weight_budget;) {
                while (hot_count_[l] > 0u && gpu_routed > weight_budget) {
                    const unsigned prev = hot_count_[l];
                    const unsigned next = (prev >= 16u) ? (prev - 16u) : 0u;
                    for (unsigned p = 0; p < planes; ++p) {
                        gpu_routed -= align256(uint64_t(prev) * stride_[l][p]);
                        if (next > 0u) gpu_routed += align256(uint64_t(next) * stride_[l][p]);
                    }
                    hot_count_[l] = next;
                    fixed_hot_[l] = next;
                }
            }
        }
        if (gpu_routed > weight_budget) {
            throw std::runtime_error("Qwen4 offload: selected experts cannot satisfy the VRAM budget");
        }

        uint64_t host_bytes = 0;
        for (unsigned l = 0; l < layers; ++l) {
            const unsigned cold = experts - hot_count_[l];
            if (!cold) continue;
            Group g{};
            g.layer = l;
            g.first = hot_count_[l];
            g.count = cold;
            g.resident = false;
            g.host_valid = true;
            for (unsigned p = 0; p < planes; ++p) {
                const size_t nb = size_t(cold) * stride_[l][p];
                g.host_buf[p] = PinnedHostBuf(nb);
                g.bytes += nb;
                host_bytes += nb;
            }
            const size_t gi = groups_.size();
            groups_.push_back(std::move(g));
            layer_groups_[l].push_back(gi);
            for (unsigned s = hot_count_[l]; s < experts; ++s) slot_to_group_[l][s] = int(gi);
        }

        fixed_expert_bytes_ = gpu_routed;
        refresh_memory_telemetry();

        plan.auto_offload_triggered = automatic;
        plan.weight_bytes = non_routed_weights + gpu_routed;
        plan.workspace_bytes += meta_bytes + staging_bytes_;
        plan.offload_host_bytes = host_bytes;
        plan.elastic_active = false;
        plan.elastic_host_mirror_mode = "static-host";
        plan.offload_experts_per_layer = manual ? manual : ((cold_experts() + layers - 1u) / layers);

        if (automatic) {
            std::cerr << "WARNING: [FailNot] Qwen4 VRAM requirement (" << (full_req >> 20)
                      << " MiB) exceeds available (" << (available >> 20)
                      << " MiB); enabled non-VMM static CPU-GPU offload (" << cold_experts()
                      << "/" << (layers * experts) << " experts, host_ram=" << (host_bytes >> 20)
                      << " MiB, prefill_dma_batch=" << dma_batch_ << ").\n";
        }
    }

    void teardown() noexcept {
        release_online_staging();
        for (unsigned fa = 0; fa < attention_layers; ++fa) {
            for (unsigned p = 0; p < 2u; ++p) {
                auto& mapped = kv_mapped_handles_[fa][p];
                for (size_t blk = 0; blk < mapped.size(); ++blk) {
                    if (kv_va_[fa][p]) (void)hipMemUnmap(kv_va_[fa][p] + blk * geom_.unit_bytes, geom_.unit_bytes);
                }
                mapped.clear();
                kv_va_[fa][p] = nullptr;
            }
        }
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned p = 0; p < planes; ++p) {
                auto& mapped = exp_mapped_handles_[l][p];
                for (size_t i = 0; i < mapped.size(); ++i) {
                    const size_t blk = fixed_blocks_[l][p] + i;
                    if (weight_va_[l][p]) (void)hipMemUnmap(weight_va_[l][p] + blk * geom_.unit_bytes, geom_.unit_bytes);
                }
                mapped.clear();
                weight_va_[l][p] = nullptr;
            }
            slot_mirror_valid_[l].fill(false);
            slot_plane_mirror_mask_[l].fill(0u);
        }
        for (auto& fh : fixed_handles_) {
            if (fh.mapped && fh.va) (void)hipMemUnmap(fh.va, fh.bytes);
            if (fh.handle) (void)hipMemRelease(fh.handle);
        }
        fixed_handles_.clear();
        for (auto& h : pool_handles_) {
            if (h) (void)hipMemRelease(h);
        }
        pool_handles_.clear();
        free_handles_.clear();
        groups_.clear();
        for (auto& lg : layer_groups_) lg.clear();
        for (auto& row : slot_to_group_) row.fill(-1);
        promo_queue_.clear();
        addresses_.clear();
        elastic_ = false;
        evicted_groups_ = 0u;
        mapped_slabs_ = 0u;
        fixed_expert_bytes_ = 0u;
        bump_placement_gen();
        refresh_memory_telemetry();
    }

    struct FixedHandle {
        uint8_t* va = nullptr;
        size_t bytes = 0;
        hipMemGenericAllocationHandle_t handle{};
        bool mapped = false;
    };

    Strides stride_{};
    std::array<size_t, planes> max_plane_stride_{};
    uint32_t pages_ = 0;
    size_t k_page_ = 0;
    size_t v_page_ = 0;
    int device_ = 0;

    bool elastic_ = false;
    bool pre_mirrored_ = false;
    ElasticGeometry geom_{};
    uint32_t max_kv_slabs_ = 0;
    uint32_t min_kv_slabs_ = 1;
    uint32_t mapped_slabs_ = 0;
    uint32_t floor_mapped_ = 0;
    uint32_t evicted_groups_ = 0;
    uint64_t evictions_ = 0;
    uint64_t promotions_ = 0;
    Clock::time_point last_evict_{};

    uint32_t dma_batch_ = 0;
    uint64_t staging_bytes_ = 0;

    std::array<uint32_t, layers> hot_count_{};
    std::array<uint32_t, layers> fixed_hot_{};
    std::array<std::array<size_t, planes>, layers> fixed_blocks_{};
    std::array<std::array<uint8_t*, planes>, layers> weight_va_{};
    std::array<std::array<uint8_t*, 2>, attention_layers> kv_va_{};

    std::array<std::array<int32_t, experts>, layers> perm_{};
    std::array<std::array<int32_t, experts>, layers> inv_perm_{};
    std::array<std::array<uint64_t, experts>, layers> expert_hits_{};
    std::array<std::array<uint64_t, experts>, layers> prefill_hits_{};
    std::array<std::array<uint64_t, experts>, layers> probation_mark_{};
    std::array<std::array<bool, experts>, layers> slot_mirror_valid_{};
    std::array<std::array<uint8_t, experts>, layers> slot_plane_mirror_mask_{};
    std::array<bool, layers> layer_permuted_{};
    bool any_permuted_ = false;

    uint64_t placement_gen_ = 1;
    std::atomic<bool> unhealthy_{false};
    ExpertCacheTelemetry telemetry_{};
    uint64_t fixed_expert_bytes_ = 0;
    uint64_t decode_age_window_routes_ = kDefaultDecodeAgeRoutes;
    uint64_t decode_routes_since_age_ = 0;
    PromotionPolicyConfig promo_policy_{};
    size_t promo_queue_cap_ = kDefaultPromoQueueCap;
    std::deque<PromotionCandidate> promo_queue_;
    VmmInitPolicy vmm_init_policy_ = VmmInitPolicy::reverse;
    bool vmm_cost_score_ = false;
    uint64_t vmm_cross_margin_ = 4;
    double vmm_cross_ratio_ = 1.25;

    // Bounded online promotion staging, events, and state machine.
    PendingPromotion pending_promo_{};
    void* online_staging_dev_ = nullptr;
    bool online_staging_owned_ = false;
    bool online_events_owned_ = false;
    std::array<uint8_t*, planes> online_staging_plane_{};
    uint64_t online_staging_bytes_ = 0;
    hipEvent_t online_h2d_event_ = nullptr;
    hipEvent_t online_commit_event_ = nullptr;
    bool online_h2d_retiring_ = false;
    bool online_commit_in_flight_ = false;
    std::array<PinnedHostBuf, planes> online_rollback_buf_;
    std::array<std::vector<uint8_t>, planes> swap_bounce_;

    std::array<std::array<int, experts>, layers> slot_to_group_{};
    std::array<std::vector<size_t>, layers> layer_groups_;
    std::vector<Group> groups_;

    std::vector<ReservedAddress> addresses_;
    std::vector<FixedHandle> fixed_handles_;
    std::vector<hipMemGenericAllocationHandle_t> pool_handles_;
    std::vector<uint32_t> free_handles_;
    std::array<std::array<std::vector<uint32_t>, planes>, layers> exp_mapped_handles_;
    std::array<std::array<std::vector<uint32_t>, 2>, attention_layers> kv_mapped_handles_;
    uint64_t vision_borrow_split_bytes_ = 0;
};

// Dynamic --vision VRAM lender for Qwen4-35B-A3B.
// Keeps routed expert tensors 100% GPU-resident at their original virtual addresses during text
// decode (0% decode overhead, no HIP-Graph invalidation). On an image request whose dynamic vision
// arena does not fit in free VRAM, temporarily unmaps up to `kMaxBorrowBytes` (~1.55 GiB) of tail
// VMM-backed routed expert physical handles, remaps them into one contiguous `vision_va_`, and
// restores both VAs and exact bytes immediately upon release (with lazy-retained pinned host
// snapshots invalidated automatically whenever offload `placement_gen` advances).
class VisionExpertLender {
public:
    static constexpr uint64_t kMaxBorrowBytes = 1588ull << 20; // ~1.5508 GiB (2 MiB aligned)
    static constexpr size_t kDefaultChunkBytes = 16ull << 20;  // 16 MiB handles

    VisionExpertLender() = default;
    ~VisionExpertLender() noexcept { teardown(); }
    VisionExpertLender(const VisionExpertLender&) = delete;
    VisionExpertLender& operator=(const VisionExpertLender&) = delete;

    bool init(int device) noexcept {
        device_ = device;
        size_t gran = 0;
        if (!query_vmm_granularity(device_, gran) || gran == 0u) {
            vmm_ready_ = false;
            vmm_gran_ = 0u;
            return false;
        }
        vmm_gran_ = gran;
        chunk_bytes_ = (kDefaultChunkBytes >= gran)
            ? ((kDefaultChunkBytes / gran) * gran)
            : gran;
        vmm_ready_ = true;
        return true;
    }

    bool vmm_ready() const noexcept { return vmm_ready_; }
    bool unhealthy() const noexcept { return unhealthy_.load(std::memory_order_acquire); }
    size_t vmm_granularity() const noexcept { return vmm_gran_; }
    uint64_t capacity_bytes() const noexcept { return capacity_bytes_; }
    bool lease_active() const noexcept { return lease_active_.load(std::memory_order_acquire); }

    // Allocates one routed expert tensor plane via owned <=16 MiB VMM physical handles so its
    // GPU pointer can be used verbatim by LLM kernels and lent chunk-by-chunk during image encode.
    // Trims the boundary chunk crossing kMaxBorrowBytes so borrowable capacity never exceeds 1588 MiB.
    uint8_t* alloc_expert_plane(size_t tensor_bytes) {
        if (!vmm_ready_ || tensor_bytes == 0u) {
            throw std::runtime_error("VisionExpertLender::alloc_expert_plane requires initialized VMM");
        }
        const size_t va_bytes = align_up_gran(tensor_bytes);
        ReservedAddress va(va_bytes, vmm_gran_);
        uint8_t* base = va.data();
        const size_t first_chunk_idx = chunks_.size();
        try {
            for (size_t off = 0; off < va_bytes; ) {
                size_t sz = std::min(chunk_bytes_, va_bytes - off);
                if (capacity_bytes_ < kMaxBorrowBytes && capacity_bytes_ + sz > kMaxBorrowBytes) {
                    const size_t rem = ((static_cast<size_t>(kMaxBorrowBytes - capacity_bytes_)) / vmm_gran_) * vmm_gran_;
                    if (rem >= vmm_gran_ && rem < sz) {
                        sz = rem;
                    }
                }
                hipMemGenericAllocationHandle_t h = create_handle(sz);
                try {
                    map_rw(base + off, sz, h);
                } catch (...) {
                    (void)hipMemRelease(h);
                    throw;
                }
                Chunk c{};
                c.expert_va = base + off;
                c.bytes = sz;
                c.handle = h;
                c.owned = true;
                c.borrowable = (capacity_bytes_ + sz <= kMaxBorrowBytes);
                c.mapped_expert = true;
                if (c.borrowable) {
                    capacity_bytes_ += sz;
                }
                chunks_.push_back(std::move(c));
                off += sz;
            }
            owned_vas_.push_back(std::move(va));
        } catch (...) {
            while (chunks_.size() > first_chunk_idx) {
                auto& c = chunks_.back();
                if (c.mapped_expert) (void)hipMemUnmap(c.expert_va, c.bytes);
                if (c.owned) (void)hipMemRelease(c.handle);
                if (c.borrowable) capacity_bytes_ -= c.bytes;
                chunks_.pop_back();
            }
            throw;
        }
        return base;
    }

    // Registers an externally owned VMM expert handle (e.g. ExpertOffload::fixed_handles_) for
    // transient borrowing. Strictly respects the kMaxBorrowBytes (1588 MiB) hard cap.
    void register_external_chunk(uint8_t* expert_va, size_t bytes, hipMemGenericAllocationHandle_t h) {
        if (!vmm_ready_ || !expert_va || bytes == 0u || (bytes % vmm_gran_) != 0u) return;
        if (capacity_bytes_ + bytes > kMaxBorrowBytes) return;
        Chunk c{};
        c.expert_va = expert_va;
        c.bytes = bytes;
        c.handle = h;
        c.owned = false;
        c.borrowable = true;
        c.mapped_expert = true;
        chunks_.push_back(std::move(c));
        capacity_bytes_ += bytes;
    }

    Model::VisionArenaLease acquire(size_t need_bytes,
                                    uint64_t current_gen,
                                    hipStream_t stream,
                                    bool force_borrow = false) {
        if (unhealthy()) {
            throw std::runtime_error("VisionExpertLender is unhealthy after prior restore failure");
        }
        if (need_bytes == 0u) {
            throw std::invalid_argument("VisionExpertLender::acquire requires bytes > 0");
        }
        if (lease_active_.load(std::memory_order_acquire)) {
            throw std::logic_error("VisionExpertLender already holds an active vision arena lease");
        }
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();

        size_t free_b = 0, total_b = 0;
        const bool have_mem = (hipMemGetInfo(&free_b, &total_b) == hipSuccess);
        constexpr size_t kFreeHeadroom = 32ull << 20;
        if (!force_borrow && have_mem && free_b >= need_bytes + kFreeHeadroom) {
            void* raw = nullptr;
            if (hipMalloc(&raw, need_bytes) == hipSuccess && raw) {
                lease_active_.store(true, std::memory_order_release);
                used_hip_malloc_ = true;
                hip_malloc_ptr_ = raw;
                last_lease_bytes_ = need_bytes;
                {
                    std::lock_guard<std::mutex> lk(stats_mu_);
                    ++stats_.total_leases;
                    stats_.last_borrowed_bytes = 0u;
                    stats_.last_evict_ms = 0.0;
                }
                return Model::VisionArenaLease{raw, need_bytes, 0u, true};
            }
            (void)hipGetLastError();
        }

        if (!vmm_ready_ || capacity_bytes_ == 0u) {
            throw std::runtime_error(
                "insufficient free VRAM for --vision dynamic (need " +
                std::to_string((need_bytes + (1ull << 20) - 1ull) >> 20) + " MiB, free " +
                std::to_string(free_b >> 20) + " MiB; " +
                (vmm_ready_
                    ? "no VMM borrowable expert planes available)"
                    : "HIP virtual memory management is unavailable on this GPU driver/WDDM; "
                      "free more VRAM or pass --offload-experts-per-layer)"));
        }

        const size_t aligned_need = align_up_gran(need_bytes);
        temp_free_handles_.clear();
        size_t temp_free_bytes = 0;

        // Claim available free VRAM first (zero D2H/H2D restore cost!) unless force_borrow is set.
        constexpr size_t kVmmFreeReserve = 64ull << 20;
        if (!force_borrow && have_mem && free_b > kVmmFreeReserve) {
            size_t want_free = std::min(aligned_need, ((free_b - kVmmFreeReserve) / vmm_gran_) * vmm_gran_);
            while (want_free >= vmm_gran_ && temp_free_bytes < aligned_need) {
                const size_t step = std::min({chunk_bytes_, want_free, aligned_need - temp_free_bytes});
                const size_t sz = (step / vmm_gran_) * vmm_gran_;
                if (sz == 0u) break;
                hipMemGenericAllocationHandle_t h{};
                hipMemAllocationProp prop{};
                prop.type = hipMemAllocationTypePinned;
                prop.location.type = hipMemLocationTypeDevice;
                prop.location.id = device_;
                if (hipMemCreate(&h, sz, &prop, 0) != hipSuccess) {
                    (void)hipGetLastError();
                    break;
                }
                temp_free_handles_.push_back({h, sz});
                temp_free_bytes += sz;
                want_free -= sz;
            }
        }

        const size_t deficit = (aligned_need > temp_free_bytes) ? (aligned_need - temp_free_bytes) : 0u;
        const size_t borrow_limit = static_cast<size_t>(kMaxBorrowBytes);
        if (deficit > borrow_limit) {
            release_temp_free_handles();
            throw std::runtime_error(
                "--vision dynamic borrow deficit (" +
                std::to_string((deficit + (1ull << 20) - 1ull) >> 20) +
                " MiB) exceeds max MoE expert cache borrow limit (" +
                std::to_string(borrow_limit >> 20) + " MiB / ~1.55 GiB)");
        }

        borrowed_indices_.clear();
        size_t borrowed_bytes = 0;
        bool skipped_over_limit = false;
        for (size_t i = 0; i < chunks_.size() && borrowed_bytes < deficit; ++i) {
            if (!chunks_[i].borrowable) continue;
            const size_t csz = chunks_[i].bytes;
            if (borrowed_bytes + csz > borrow_limit) {
                skipped_over_limit = true;
                continue;
            }
            borrowed_indices_.push_back(i);
            borrowed_bytes += csz;
        }
        if (temp_free_bytes + borrowed_bytes < aligned_need) {
            borrowed_indices_.clear();
            release_temp_free_handles();
            if (skipped_over_limit) {
                throw std::runtime_error(
                    "--vision dynamic borrow deficit (" +
                    std::to_string((deficit + (1ull << 20) - 1ull) >> 20) +
                    " MiB) cannot be satisfied without exceeding max MoE expert cache borrow limit (" +
                    std::to_string(borrow_limit >> 20) + " MiB / ~1.55 GiB; packable=" +
                    std::to_string(borrowed_bytes >> 20) + " MiB)");
            }
            throw std::runtime_error(
                "insufficient borrowable MoE expert cache for --vision dynamic (need " +
                std::to_string((aligned_need + (1ull << 20) - 1ull) >> 20) + " MiB, free_vmm=" +
                std::to_string(temp_free_bytes >> 20) + " MiB, expert_cap=" +
                std::to_string(capacity_bytes_ >> 20) + " MiB)");
        }

        // Snapshot live GPU bytes for any borrowed chunk whose host backup is absent or stale
        // (placement_gen advanced due to rebalance or online promotion).
        bool any_d2h = false;
        try {
            for (size_t idx : borrowed_indices_) {
                auto& c = chunks_[idx];
                if (!c.backup_valid || c.backup_gen != current_gen || c.backup.bytes != c.bytes) {
                    if (c.backup.bytes != c.bytes) {
                        c.backup = PinnedHostBuf(c.bytes);
                    }
                    offload_check(
                        hipMemcpyAsync(c.backup.data(), c.expert_va, c.bytes,
                                       hipMemcpyDeviceToHost, stream),
                        "vision borrow D2H backup");
                    any_d2h = true;
                }
            }
            if (any_d2h) {
                offload_check(hipStreamSynchronize(stream), "vision borrow D2H sync");
                for (size_t idx : borrowed_indices_) {
                    auto& c = chunks_[idx];
                    c.backup_valid = true;
                    c.backup_gen = current_gen;
                }
            }

            const size_t total_mapped = temp_free_bytes + borrowed_bytes;
            vision_va_ = ReservedAddress(total_mapped, vmm_gran_);
            uint8_t* vbase = vision_va_.data();
            mapped_vision_ranges_.clear();
            mapped_vision_ranges_.reserve(temp_free_handles_.size() + borrowed_indices_.size());
            size_t voff = 0;

            for (const auto& tf : temp_free_handles_) {
                offload_check(hipMemMap(vbase + voff, tf.bytes, 0, tf.handle, 0),
                              "vision borrow map free handle");
                mapped_vision_ranges_.emplace_back(vbase + voff, tf.bytes);
                voff += tf.bytes;
            }
            for (size_t idx : borrowed_indices_) {
                auto& c = chunks_[idx];
                offload_check(hipMemUnmap(c.expert_va, c.bytes), "vision borrow unmap expert");
                c.mapped_expert = false;
                c.borrowed = true;
                offload_check(hipMemMap(vbase + voff, c.bytes, 0, c.handle, 0),
                              "vision borrow map expert handle");
                mapped_vision_ranges_.emplace_back(vbase + voff, c.bytes);
                voff += c.bytes;
            }
            hipMemAccessDesc access{};
            access.location.type = hipMemLocationTypeDevice;
            access.location.id = device_;
            access.flags = hipMemAccessFlagsProtReadWrite;
            for (const auto& [ptr, sz] : mapped_vision_ranges_) {
                offload_check(hipMemSetAccess(ptr, sz, &access, 1),
                              "vision borrow set access");
            }

            lease_active_.store(true, std::memory_order_release);
            used_hip_malloc_ = false;
            last_lease_bytes_ = total_mapped;
            const double evict_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lk(stats_mu_);
                ++stats_.total_leases;
                if (borrowed_bytes > 0u) ++stats_.expert_borrow_leases;
                stats_.last_borrowed_bytes = borrowed_bytes;
                stats_.last_evict_ms = evict_ms;
            }
            return Model::VisionArenaLease{vbase, total_mapped, borrowed_bytes, true};
        } catch (...) {
            if (!restore_vmm_chunks_noexcept(stream, /*need_h2d_restore=*/false)) {
                unhealthy_.store(true, std::memory_order_release);
            }
            throw;
        }
    }

    // Returns true iff every borrowed expert plane was cleanly remapped and restored.
    bool release(hipStream_t stream) noexcept {
        if (!lease_active_.load(std::memory_order_acquire)) return true;
        if (stream) (void)hipStreamSynchronize(stream);
        else (void)hipDeviceSynchronize();
        if (used_hip_malloc_) {
            if (hip_malloc_ptr_) {
                (void)hipFree(hip_malloc_ptr_);
                hip_malloc_ptr_ = nullptr;
            }
            used_hip_malloc_ = false;
            lease_active_.store(false, std::memory_order_release);
            last_lease_bytes_ = 0u;
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.last_restore_ms = 0.0;
            return true;
        }
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        const bool ok = restore_vmm_chunks_noexcept(stream, /*need_h2d_restore=*/true);
        const double restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        lease_active_.store(false, std::memory_order_release);
        last_lease_bytes_ = 0u;
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.last_restore_ms = restore_ms;
        }
        if (!ok) {
            unhealthy_.store(true, std::memory_order_release);
        }
        return ok;
    }

    Model::VisionArenaStats stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        Model::VisionArenaStats out = stats_;
        out.vmm_lender_ready = vmm_ready_ && capacity_bytes_ > 0u;
        out.lender_capacity_bytes = capacity_bytes_;
        return out;
    }

    void teardown() noexcept {
        if (lease_active_.load(std::memory_order_acquire)) {
            (void)release(nullptr);
        }
        for (auto& c : chunks_) {
            if (c.owned) {
                if (c.mapped_expert && c.expert_va) {
                    (void)hipMemUnmap(c.expert_va, c.bytes);
                    c.mapped_expert = false;
                }
                (void)hipMemRelease(c.handle);
            }
            c.backup.reset();
        }
        chunks_.clear();
        owned_vas_.clear();
        capacity_bytes_ = 0u;
        vmm_ready_ = false;
    }

private:
    struct Chunk {
        uint8_t* expert_va = nullptr;
        size_t bytes = 0;
        hipMemGenericAllocationHandle_t handle{};
        bool owned = false;
        bool borrowable = true;
        bool mapped_expert = false;
        bool borrowed = false;
        PinnedHostBuf backup;
        bool backup_valid = false;
        uint64_t backup_gen = 0;
    };
    struct TempHandle {
        hipMemGenericAllocationHandle_t handle{};
        size_t bytes = 0;
    };

    size_t align_up_gran(size_t n) const noexcept {
        return ((n + vmm_gran_ - 1u) / vmm_gran_) * vmm_gran_;
    }

    hipMemGenericAllocationHandle_t create_handle(size_t bytes) const {
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = device_;
        hipMemGenericAllocationHandle_t h{};
        offload_check(hipMemCreate(&h, bytes, &prop, 0), "vision lender hipMemCreate");
        return h;
    }

    void map_rw(uint8_t* va, size_t bytes, hipMemGenericAllocationHandle_t h) const {
        offload_check(hipMemMap(va, bytes, 0, h, 0), "vision lender hipMemMap");
        hipMemAccessDesc access{};
        access.location.type = hipMemLocationTypeDevice;
        access.location.id = device_;
        access.flags = hipMemAccessFlagsProtReadWrite;
        const hipError_t err = hipMemSetAccess(va, bytes, &access, 1);
        if (err != hipSuccess) {
            (void)hipMemUnmap(va, bytes);
            offload_check(err, "vision lender hipMemSetAccess");
        }
    }

    void release_temp_free_handles() noexcept {
        for (auto& tf : temp_free_handles_) {
            (void)hipMemRelease(tf.handle);
        }
        temp_free_handles_.clear();
    }

    bool restore_vmm_chunks_noexcept(hipStream_t stream, bool need_h2d_restore) noexcept {
        bool ok = true;
        for (const auto& [ptr, sz] : mapped_vision_ranges_) {
            if (ptr && sz > 0u && hipMemUnmap(ptr, sz) != hipSuccess) {
                ok = false;
            }
        }
        mapped_vision_ranges_.clear();
        vision_va_ = ReservedAddress{};
        release_temp_free_handles();

        hipMemAccessDesc access{};
        access.location.type = hipMemLocationTypeDevice;
        access.location.id = device_;
        access.flags = hipMemAccessFlagsProtReadWrite;

        bool queued_h2d = false;
        for (size_t idx : borrowed_indices_) {
            auto& c = chunks_[idx];
            if (!c.borrowed) continue;
            if (hipMemMap(c.expert_va, c.bytes, 0, c.handle, 0) != hipSuccess) {
                ok = false;
                continue;
            }
            if (hipMemSetAccess(c.expert_va, c.bytes, &access, 1) != hipSuccess) {
                (void)hipMemUnmap(c.expert_va, c.bytes);
                ok = false;
                continue;
            }
            c.mapped_expert = true;
            c.borrowed = false;
            if (need_h2d_restore) {
                if (!c.backup_valid || !c.backup.data() || c.backup.bytes != c.bytes) {
                    ok = false;
                } else if (hipMemcpyAsync(c.expert_va, c.backup.data(), c.bytes,
                                          hipMemcpyHostToDevice, stream) != hipSuccess) {
                    ok = false;
                } else {
                    queued_h2d = true;
                }
            }
        }
        if (queued_h2d) {
            const hipError_t serr = stream ? hipStreamSynchronize(stream) : hipDeviceSynchronize();
            if (serr != hipSuccess) ok = false;
        }
        // Under tight host RAM (< 2 GiB free), drop cached backups after successful restore.
        if (ok && query_available_host_ram_bytes() < (2ull << 30)) {
            for (size_t idx : borrowed_indices_) {
                chunks_[idx].backup.reset();
                chunks_[idx].backup_valid = false;
            }
        }
        borrowed_indices_.clear();
        if (!ok) {
            unhealthy_.store(true, std::memory_order_release);
        }
        return ok;
    }

    int device_ = 0;
    size_t vmm_gran_ = 0;
    size_t chunk_bytes_ = kDefaultChunkBytes;
    bool vmm_ready_ = false;
    uint64_t capacity_bytes_ = 0;

    std::vector<ReservedAddress> owned_vas_;
    std::vector<Chunk> chunks_;

    std::atomic<bool> lease_active_{false};
    bool used_hip_malloc_ = false;
    void* hip_malloc_ptr_ = nullptr;
    size_t last_lease_bytes_ = 0;
    ReservedAddress vision_va_;
    std::vector<std::pair<uint8_t*, size_t>> mapped_vision_ranges_;
    std::vector<TempHandle> temp_free_handles_;
    std::vector<size_t> borrowed_indices_;
    std::atomic<bool> unhealthy_{false};

    mutable std::mutex stats_mu_;
    Model::VisionArenaStats stats_{};
};

} // namespace g4::qwen4
