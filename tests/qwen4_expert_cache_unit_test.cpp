#include "g4/model.hpp"
#include "qwen4_offload.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using g4::qwen4::ExpertCacheTelemetry;
using g4::qwen4::ExpertOffload;
using g4::qwen4::OnlinePollStatus;
using g4::qwen4::PromotionCandidate;
using g4::qwen4::PromotionPolicyConfig;
using g4::qwen4::PromotionSource;
using g4::qwen4::VmmInitPolicy;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("FAIL: ") + msg);
    }
}

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string key;
    bool had_prev = false;
    std::string prev;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* p = std::getenv(k)) {
            had_prev = true;
            prev = p;
        }
        set_env_var(k, v);
    }
    ~ScopedEnv() {
        set_env_var(key.c_str(), had_prev ? prev.c_str() : nullptr);
    }
};

// Deterministic byte pattern uniquely identifying (layer, logical_expert, plane, byte_offset).
void fill_expert_pattern(uint8_t* dst, size_t n, unsigned layer, unsigned logical, unsigned plane) {
    const uint32_t seed = (layer * 1009u) ^ (logical * 65537u) ^ (plane * 257u) ^ 0x5Au;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<uint8_t>((seed + i * 31u + (i >> 3)) & 0xFFu);
    }
}

bool check_expert_pattern(const uint8_t* src, size_t n, unsigned layer, unsigned logical, unsigned plane) {
    const uint32_t seed = (layer * 1009u) ^ (logical * 65537u) ^ (plane * 257u) ^ 0x5Au;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t want = static_cast<uint8_t>((seed + i * 31u + (i >> 3)) & 0xFFu);
        if (src[i] != want) return false;
    }
    return true;
}

ExpertOffload::Strides make_uniform_strides(size_t s0 = 512u, size_t s1 = 512u, size_t s2 = 768u) {
    ExpertOffload::Strides st{};
    for (unsigned l = 0; l < ExpertOffload::layers; ++l) {
        st[l] = {s0, s1, s2};
    }
    return st;
}

// Realistic 3-tier Qwen4 per-expert byte proportions (scaled down for fast synthetic tests).
ExpertOffload::Strides make_tiered_strides(size_t scale_div = 1024u) {
    ExpertOffload::Strides st{};
    for (unsigned l = 0; l < ExpertOffload::layers; ++l) {
        if (l < 24u) {
            st[l] = {409600u / scale_div, 409600u / scale_div, 434176u / scale_div}; // ~1.20 MiB
        } else if (l < 32u) {
            st[l] = {475136u / scale_div, 475136u / scale_div, 507904u / scale_div}; // ~1.45 MiB
        } else {
            st[l] = {557056u / scale_div, 557056u / scale_div, 589824u / scale_div}; // ~1.63 MiB
        }
        for (unsigned p = 0; p < 3u; ++p) st[l][p] = std::max<size_t>(64u, st[l][p]);
    }
    return st;
}

g4::ModelInspection make_synthetic_plan(const ExpertOffload::Strides& st, uint32_t manual,
                                        uint32_t pages = 64u, size_t k_page = 4096u, size_t v_page = 4096u) {
    g4::ModelInspection plan{};
    plan.global_kv_pages = pages;
    uint64_t gpu_routed = 0;
    uint64_t host_routed = 0;
    for (unsigned l = 0; l < ExpertOffload::layers; ++l) {
        for (unsigned p = 0; p < ExpertOffload::planes; ++p) {
            if (manual > 0u) {
                const uint64_t gb = uint64_t(ExpertOffload::experts - manual) * st[l][p];
                if (gb > 0u) gpu_routed += ExpertOffload::align256(gb);
                host_routed += uint64_t(manual) * st[l][p];
            } else {
                gpu_routed += ExpertOffload::align256(uint64_t(ExpertOffload::experts) * st[l][p]);
            }
        }
    }
    plan.weight_bytes = (4ull << 20) + gpu_routed;
    plan.offload_host_bytes = host_routed;
    plan.kv_bytes = uint64_t(ExpertOffload::attention_layers) *
                    (ExpertOffload::align256(size_t(pages) * k_page) +
                     ExpertOffload::align256(size_t(pages) * v_page));
    plan.workspace_bytes = 2ull << 20;
    plan.reserve_bytes = 2ull << 20;
    return plan;
}

// Deterministic CPU-backed CopyOps for fault injection and event-ordering verification.
struct MockCopyOps {
    hipEvent_t h2d_ev_id = reinterpret_cast<hipEvent_t>(uintptr_t(0x1001u));
    hipEvent_t commit_ev_id = reinterpret_cast<hipEvent_t>(uintptr_t(0x2002u));

    uint64_t h2d_calls = 0;
    uint64_t d2h_calls = 0;
    uint64_t h2d_async_calls = 0;
    uint64_t d2d_async_calls = 0;
    uint64_t event_record_calls = 0;
    uint64_t event_sync_calls = 0;
    uint64_t stream_sync_calls = 0;

    // 1-indexed call number to fail (0 = never fail).
    uint64_t fail_h2d_at = 0;
    uint64_t fail_h2d_at_2 = 0;
    uint64_t fail_d2h_at = 0;
    uint64_t fail_h2d_async_at = 0;
    uint64_t fail_d2d_async_at = 0;
    uint64_t fail_event_record_at = 0;
    uint64_t fail_stream_sync_at = 0;
    bool fail_all_stream_syncs = false;
    bool poison_on_fail = true;

    bool h2d_complete = true;
    bool commit_complete = true;

    void reset_counters() {
        h2d_calls = d2h_calls = h2d_async_calls = d2d_async_calls = 0;
        event_record_calls = event_sync_calls = stream_sync_calls = 0;
        fail_h2d_at = fail_h2d_at_2 = fail_d2h_at = fail_h2d_async_at = fail_d2d_async_at =
            fail_event_record_at = fail_stream_sync_at = 0;
        fail_all_stream_syncs = false;
    }

    hipError_t h2d(void* dst, const void* src, size_t bytes) noexcept {
        ++h2d_calls;
        if (h2d_calls == fail_h2d_at || h2d_calls == fail_h2d_at_2) {
            if (poison_on_fail && dst && bytes > 0u) {
                std::memset(dst, 0xEE, std::min<size_t>(bytes, 32u)); // simulate partial corruption
            }
            return hipErrorMemoryAllocation;
        }
        std::memcpy(dst, src, bytes);
        return hipSuccess;
    }

    hipError_t d2h(void* dst, const void* src, size_t bytes) noexcept {
        ++d2h_calls;
        if (d2h_calls == fail_d2h_at) return hipErrorMemoryAllocation;
        std::memcpy(dst, src, bytes);
        return hipSuccess;
    }

    hipError_t h2d_async(void* dst, const void* src, size_t bytes, hipStream_t) noexcept {
        ++h2d_async_calls;
        if (h2d_async_calls == fail_h2d_async_at) return hipErrorMemoryAllocation;
        std::memcpy(dst, src, bytes);
        return hipSuccess;
    }

    hipError_t d2d_async(void* dst, const void* src, size_t bytes, hipStream_t) noexcept {
        ++d2d_async_calls;
        if (d2d_async_calls == fail_d2d_async_at) {
            if (poison_on_fail && dst && bytes > 0u) {
                std::memset(dst, 0xDD, std::min<size_t>(bytes, 32u));
            }
            return hipErrorMemoryAllocation;
        }
        std::memcpy(dst, src, bytes);
        return hipSuccess;
    }

    hipError_t d2h_async(void* dst, const void* src, size_t bytes, hipStream_t) noexcept {
        return d2h(dst, src, bytes);
    }

    hipError_t event_record(hipEvent_t, hipStream_t) noexcept {
        ++event_record_calls;
        if (event_record_calls == fail_event_record_at) return hipErrorRuntimeOther;
        return hipSuccess;
    }

    hipError_t event_query(hipEvent_t ev) const noexcept {
        if (ev == h2d_ev_id) return h2d_complete ? hipSuccess : hipErrorNotReady;
        if (ev == commit_ev_id) return commit_complete ? hipSuccess : hipErrorNotReady;
        return hipSuccess;
    }

    hipError_t event_synchronize(hipEvent_t ev) noexcept {
        ++event_sync_calls;
        if (ev == h2d_ev_id) h2d_complete = true;
        if (ev == commit_ev_id) commit_complete = true;
        return hipSuccess;
    }

    hipError_t stream_synchronize(hipStream_t) noexcept {
        ++stream_sync_calls;
        if (fail_all_stream_syncs || stream_sync_calls == fail_stream_sync_at) return hipErrorRuntimeOther;
        return hipSuccess;
    }
};

struct SyntheticGpuBacking {
    std::array<std::array<std::vector<uint8_t>, ExpertOffload::planes>, ExpertOffload::layers> gpu_planes;

    void init_and_attach(ExpertOffload& offload, const ExpertOffload::Strides& st,
                         const std::vector<unsigned>& mirror_layers) {
        for (unsigned l = 0; l < ExpertOffload::layers; ++l) {
            const unsigned hot = offload.hot_count(l);
            for (unsigned p = 0; p < ExpertOffload::planes; ++p) {
                gpu_planes[l][p].resize(size_t(hot) * st[l][p]);
                offload.set_static_gpu_plane(l, p, gpu_planes[l][p].data());
                for (unsigned phys = 0; phys < hot; ++phys) {
                    const unsigned logical = unsigned(offload.inv_perm(l)[phys]);
                    fill_expert_pattern(gpu_planes[l][p].data() + size_t(phys) * st[l][p], st[l][p], l, logical, p);
                }
                for (unsigned phys = hot; phys < ExpertOffload::experts; ++phys) {
                    const unsigned logical = unsigned(offload.inv_perm(l)[phys]);
                    uint8_t* h = offload.host_expert_ptr(l, phys, p);
                    require(h != nullptr, "static cold host_expert_ptr must be non-null");
                    fill_expert_pattern(h, st[l][p], l, logical, p);
                }
            }
            for (unsigned phys = hot; phys < ExpertOffload::experts; ++phys) {
                offload.set_slot_mirror_valid_for_test(l, phys, true);
            }
        }
        for (unsigned l : mirror_layers) {
            const unsigned hot = offload.hot_count(l);
            offload.attach_resident_mirror_for_test(l, 0u, hot, true);
            for (unsigned p = 0; p < ExpertOffload::planes; ++p) {
                for (unsigned phys = 0; phys < hot; ++phys) {
                    uint8_t* hm = offload.host_expert_ptr(l, phys, p);
                    require(hm != nullptr, "attached resident mirror ptr null");
                    std::memcpy(hm, gpu_planes[l][p].data() + size_t(phys) * st[l][p], st[l][p]);
                }
            }
        }
    }
};

void test_telemetry_pod_and_phase_counters() {
    static_assert(std::is_trivially_copyable_v<ExpertCacheTelemetry>,
                  "ExpertCacheTelemetry must be trivially copyable POD");
    static_assert(std::is_standard_layout_v<ExpertCacheTelemetry>,
                  "ExpertCacheTelemetry must have standard layout");

    const auto st = make_uniform_strides();
    auto plan = make_synthetic_plan(st, 16u);
    ExpertOffload offload(plan, st, 256ull << 20, 16u, /*want_elastic=*/false,
                          /*automatic=*/false, /*need_prefill_dma=*/false, 4096u, 4096u);

    require(offload.placement_gen() == 1u, "initial placement_gen must be 1");
    require(offload.telemetry().placement_gen == 1u, "telemetry placement_gen mismatch");
    require(!offload.unhealthy() && !offload.telemetry().unhealthy, "initially healthy");
    require(offload.telemetry().online_staging_bytes == 0u, "online staging must be 0 when not reserved");
    require(offload.telemetry().pinned_mirror_bytes > 0u, "static cold mirrors must be accounted");
    require(offload.telemetry().fixed_expert_bytes > 0u, "fixed expert bytes must be accounted");
    require(offload.telemetry().mapped_kv_bytes > 0u, "mapped kv bytes must be accounted");
    require(offload.telemetry().available_handles == 0u, "static mode has 0 VMM handles");

    // Separate prefill and decode 40x256 exact logical counters.
    std::vector<uint32_t> dec_gpu(ExpertOffload::layers * ExpertOffload::experts, 0u);
    std::vector<uint32_t> pre_gpu(ExpertOffload::layers * ExpertOffload::experts, 0u);
    dec_gpu[size_t(3) * 256u + 245u] = 12u;
    pre_gpu[size_t(3) * 256u + 245u] = 99u;
    pre_gpu[size_t(7) * 256u + 250u] = 40u;

    offload.add_hit(3u, 245u, 4u);
    offload.add_prefill_hit(3u, 245u, 1u);
    require(offload.fold_decode_gpu_hits(dec_gpu.data()) == 12u, "decode GPU fold count mismatch");
    require(offload.fold_prefill_gpu_hits(pre_gpu.data()) == 139u, "prefill GPU fold count mismatch");

    require(offload.decode_hit(3u, 245u) == 16u, "decode hit must be 16 (not polluted by prefill)");
    require(offload.decode_hit(7u, 250u) == 0u, "prefill hit leaked into decode counter");
    require(offload.prefill_hit(3u, 245u) == 100u, "prefill hit must be 100 (not polluted by decode)");
    require(offload.prefill_hit(7u, 250u) == 40u, "prefill hit fold mismatch");

    // Serving-tier assignment counters.
    offload.record_prefill_routing(320u, 20u);
    offload.record_decode_routing(290u, 30u, 40u, 14u);
    offload.add_mailbox_wait_us(123u);
    const auto t = offload.telemetry();
    require(t.prefill_routed_assignments == 320u && t.prefill_dma_assignments == 20u, "prefill routing counters");
    require(t.decode_routed_assignments == 320u && t.decode_gpu_assignments == 290u &&
            t.decode_cpu_assignments == 30u, "decode routing counters");
    require(t.decode_token_layers_total == 40u && t.decode_token_layers_with_cpu == 14u, "token-layer counters");
    require(t.mailbox_wait_us == 123u, "mailbox wait counter");

    // Windowed route aging: long request vs multiple short requests age identically.
    offload.set_decode_age_window_routes(100u);
    require(offload.maybe_age_decode_hits(50u) == 0u, "below window must not age");
    require(offload.decode_hit(3u, 245u) == 16u, "count changed before window");
    require(offload.maybe_age_decode_hits(49u) == 0u, "99 routes still below window");
    require(offload.maybe_age_decode_hits(1u) == 1u, "exact 100 routes triggers 1 halving");
    require(offload.decode_hit(3u, 245u) == 8u, "halving should reduce 16 -> 8");
    require(offload.prefill_hit(3u, 245u) == 100u, "decode aging must not touch prefill hits");

    // Two windows in one large step.
    require(offload.maybe_age_decode_hits(205u) == 2u, "205 routes triggers 2 halvings");
    require(offload.decode_hit(3u, 245u) == 2u, "2 halvings should reduce 8 -> 2");
    require(offload.decode_routes_since_age() == 5u, "remainder routes preserved");

    // Separate prefill aging & clearing.
    offload.decay_prefill_hits();
    require(offload.prefill_hit(3u, 245u) == 50u && offload.decode_hit(3u, 245u) == 2u, "prefill decay isolated");
    offload.clear_prefill_hits();
    require(offload.prefill_hit(3u, 245u) == 0u && offload.decode_hit(3u, 245u) == 2u, "prefill clear isolated");

    std::cout << "[PASS] Telemetry POD, separate phase counters, and windowed route aging\n";
}

void test_candidate_selection_dedup_probation_cost_aware() {
    const auto st = make_tiered_strides(1024u); // layer 0: ~1.20KB, layer 35: ~1.63KB
    auto plan = make_synthetic_plan(st, 16u);
    ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);

    // Populate baseline hits for resident experts on layer 0 and layer 35.
    for (unsigned e = 0; e < 240u; ++e) {
        offload.add_hit(0u, e, 10u);
        offload.add_hit(35u, e, 10u);
    }

    // 1. Admission margin check.
    PromotionPolicyConfig pol{};
    pol.admit_margin = 5u;
    pol.admit_ratio = 1.0;
    pol.probation = false;
    pol.cost_aware = false;
    offload.set_promotion_policy(pol);

    offload.add_hit(0u, 240u, 14u); // delta = 4 < margin 5
    require(!offload.select_promotion_candidate().has_value(), "below admission margin must not be selected");

    offload.add_hit(0u, 240u, 1u); // delta = 5 == margin 5
    auto c1 = offload.select_promotion_candidate();
    require(c1.has_value() && c1->layer == 0u && c1->promote_logical == 240u, "at margin must be selected");

    // 2. Probationary 1-miss filter.
    pol.probation = true;
    offload.set_promotion_policy(pol);
    require(!offload.select_promotion_candidate().has_value(), "first observation enters probation");
    require(!offload.select_promotion_candidate().has_value(), "without a new miss, stays in probation");
    offload.add_hit(0u, 240u, 1u); // 1 new miss after entering probation (now 16)
    auto c_prob = offload.select_promotion_candidate();
    require(c_prob.has_value() && c_prob->layer == 0u && c_prob->promote_logical == 240u,
            "second miss must pass probation");

    // 3. Size/cost-aware scoring: equal demand delta, smaller byte layer (0) beats larger byte layer (35).
    pol.probation = false;
    pol.cost_aware = true;
    offload.set_promotion_policy(pol);
    offload.add_hit(35u, 241u, 16u); // same 16 hits vs 10 resident (delta=6) on larger layer 35
    require(offload.expert_bytes(0u) < offload.expert_bytes(35u), "tiered stride assumption");
    auto c_cost = offload.select_promotion_candidate();
    require(c_cost.has_value() && c_cost->layer == 0u && c_cost->promote_logical == 240u,
            "cost-aware policy must prefer smaller-byte layer at equal demand delta");

    // 4. Deduplication in queue & resident rejection.
    offload.set_promotion_queue_cap(2u);
    require(offload.enqueue_promotion_candidate(*c_cost), "first enqueue should succeed");
    require(!offload.enqueue_promotion_candidate(*c_cost), "duplicate enqueue must be rejected");
    PromotionCandidate resident_cand = *c_cost;
    resident_cand.promote_logical = 5u; // already resident!
    require(!offload.enqueue_promotion_candidate(resident_cand), "resident candidate must be rejected");

    // Selector must now skip (layer 0, expert 240) and pick layer 35, expert 241!
    auto c_next = offload.select_promotion_candidate();
    require(c_next.has_value() && c_next->layer == 35u && c_next->promote_logical == 241u,
            "selector must deduplicate against queued candidates");
    require(offload.enqueue_promotion_candidate(*c_next), "second enqueue fills queue cap 2");
    require(offload.pending_queue_size() == 2u, "queue size should be 2");

    // 5. Prefill warm queue respects cap, deduplication, and decays prefill hits without touching decode hits.
    offload.clear_promotion_queue();
    offload.set_promotion_queue_cap(4u);
    pol.admit_margin = 2u;
    pol.cost_aware = false;
    offload.set_promotion_policy(pol);
    for (unsigned i = 0; i < 6u; ++i) {
        offload.add_prefill_hit(2u, 240u + i, 20u + i);
    }
    const uint64_t dec_before = offload.decode_hit(0u, 240u);
    const uint32_t queued = offload.enqueue_prefill_warm_candidates(3u, /*decay_after=*/true);
    require(queued == 3u && offload.pending_queue_size() == 3u, "prefill warm queue bounded by max_candidates");
    require(offload.prefill_hit(2u, 245u) == 12u, "prefill hits halved after enqueue");
    require(offload.decode_hit(0u, 240u) == dec_before, "prefill warm enqueue must not mutate decode hits");

    // Calling again should not duplicate already-queued experts (245, 244, 243) and stops at queue cap 4.
    const uint32_t queued2 = offload.enqueue_prefill_warm_candidates(4u, /*decay_after=*/false);
    require(queued2 == 1u && offload.pending_queue_size() == 4u, "second prefill enqueue respects cap & dedup");

    std::cout << "[PASS] Candidate selection (margin, probation, cost-aware, dedup, prefill warm queue)\n";
}

void test_confirmed_mirror_swap_and_second_swap_recovery() {
    const auto st = make_uniform_strides(512u, 512u, 768u);
    auto plan = make_synthetic_plan(st, 16u);
    ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);

    SyntheticGpuBacking backing;
    backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
    MockCopyOps ops;

    // Layer 0 has verified mirrors on resident slots; Layer 1 does NOT.
    require(offload.has_verified_mirror(0u, 0u), "layer 0 slot 0 must have verified mirror");
    require(!offload.has_verified_mirror(1u, 0u), "layer 1 slot 0 must NOT have verified mirror");

    // ---- Verified mirror swap #1: (layer 0) promote logical 240 into phys 0 (evicting logical 0 to phys 240) ----
    const uint64_t gen0 = offload.placement_gen();
    require(offload.swap_slot_drained(0u, 240u, 0u, ops) == hipSuccess, "verified swap #1 failed");
    require(ops.d2h_calls == 0u, "verified mirror swap MUST skip D2H snapshot");
    require(ops.h2d_calls == 3u, "verified swap must copy 3 planes H2D");
    require(offload.placement_gen() == gen0 + 1u, "placement_gen must increment on swap");
    require(offload.telemetry().mirror_verified_swaps == 1u && offload.telemetry().d2h_snapshot_swaps == 0u,
            "telemetry must record verified swap");
    require(offload.telemetry().d2h_bytes_swap == 0u && offload.telemetry().h2d_bytes_swap == offload.expert_bytes(0u),
            "verified swap byte accounting");
    require(offload.perm(0u)[240u] == 0 && offload.perm(0u)[0u] == 240, "perm after verified swap #1");
    require(offload.inv_perm(0u)[0u] == 240 && offload.inv_perm(0u)[240u] == 0, "inv_perm after verified swap #1");
    require(offload.layer_permuted(0u) && offload.any_permuted(), "permuted flags set");
    for (unsigned p = 0; p < 3u; ++p) {
        require(check_expert_pattern(backing.gpu_planes[0][p].data(), st[0][p], 0u, 240u, p),
                "GPU slot 0 must hold logical 240 after swap #1");
        require(check_expert_pattern(offload.host_expert_ptr(0u, 0u, p), st[0][p], 0u, 240u, p),
                "host mirror slot 0 must hold logical 240 after swap #1");
        require(check_expert_pattern(offload.host_expert_ptr(0u, 240u, p), st[0][p], 0u, 0u, p),
                "host cold slot 240 must hold logical 0 after swap #1");
    }

    // ---- Verified mirror swap #2 on the EXACT SAME physical slot 0: promote 241, demote 240 ----
    require(offload.has_verified_mirror(0u, 0u), "slot 0 must stay verified after swap #1");
    require(offload.swap_slot_drained(0u, 241u, 240u, ops) == hipSuccess, "verified swap #2 failed");
    require(ops.d2h_calls == 0u, "second verified mirror swap MUST still skip D2H");
    require(offload.telemetry().mirror_verified_swaps == 2u, "mirror_verified_swaps == 2");
    require(offload.perm(0u)[241u] == 0 && offload.perm(0u)[240u] == 241 && offload.perm(0u)[0u] == 240,
            "perm after second swap of same slot");
    require(offload.check_vmm_invariants(), "perm/inv_perm bijection after swap #2");
    for (unsigned p = 0; p < 3u; ++p) {
        require(check_expert_pattern(backing.gpu_planes[0][p].data(), st[0][p], 0u, 241u, p),
                "GPU slot 0 must hold logical 241 after swap #2");
        require(check_expert_pattern(offload.host_expert_ptr(0u, 0u, p), st[0][p], 0u, 241u, p),
                "host mirror slot 0 must hold logical 241 after swap #2");
        require(check_expert_pattern(offload.host_expert_ptr(0u, 241u, p), st[0][p], 0u, 240u, p),
                "host cold slot 241 must hold logical 240 after swap #2");
        require(check_expert_pattern(offload.host_expert_ptr(0u, 240u, p), st[0][p], 0u, 0u, p),
                "host cold slot 240 must still hold logical 0 after swap #2");
    }

    // ---- Unmirrored (D2H fallback) swap #1 and #2 on layer 1 slot 0 ----
    ops.reset_counters();
    require(offload.swap_slot_drained(1u, 240u, 0u, ops) == hipSuccess, "unmirrored swap #1 failed");
    require(ops.d2h_calls == 3u && ops.h2d_calls == 3u, "unmirrored swap must take 3-plane D2H snapshot");
    require(offload.telemetry().d2h_snapshot_swaps == 1u, "d2h_snapshot_swaps == 1");
    require(!offload.has_verified_mirror(1u, 0u), "unmirrored slot stays unmirrored");
    require(offload.swap_slot_drained(1u, 241u, 240u, ops) == hipSuccess, "unmirrored swap #2 failed");
    require(ops.d2h_calls == 6u, "second unmirrored swap takes 3-plane D2H snapshot");
    for (unsigned p = 0; p < 3u; ++p) {
        require(check_expert_pattern(backing.gpu_planes[1][p].data(), st[1][p], 1u, 241u, p),
                "unmirrored GPU slot 0 holds 241");
        require(check_expert_pattern(offload.host_expert_ptr(1u, 241u, p), st[1][p], 1u, 240u, p),
                "unmirrored cold slot 241 holds 240");
        require(check_expert_pattern(offload.host_expert_ptr(1u, 240u, p), st[1][p], 1u, 0u, p),
                "unmirrored cold slot 240 holds 0");
    }

    std::cout << "[PASS] Confirmed-mirror swap (0-D2H), D2H fallback, and second-swap recovery\n";
}

void test_swap_fault_injection_each_plane_and_rollback_failure() {
    const auto st = make_uniform_strides(512u, 512u, 768u);
    auto plan = make_synthetic_plan(st, 16u);
    ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);

    SyntheticGpuBacking backing;
    backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
    MockCopyOps ops;

    // Test failure on plane 0, plane 1, and plane 2 for BOTH verified (layer 0) and unmirrored (layer 1).
    uint64_t expected_restored = 0;
    for (unsigned layer : {0u, 1u}) {
        const bool verified = (layer == 0u);
        for (unsigned fail_plane = 0u; fail_plane < 3u; ++fail_plane) {
            ops.reset_counters();
            ops.fail_h2d_at = fail_plane + 1u; // 1-indexed H2D call
            const uint64_t gen_before = offload.placement_gen();

            const hipError_t err = offload.swap_slot_drained(layer, 242u, 2u, ops);
            require(err != hipSuccess, "injected H2D plane failure must return error");
            ++expected_restored;
            require(!offload.unhealthy(), "clean rollback must NOT mark unhealthy");
            require(offload.telemetry().online_failed_restored == expected_restored, "failed_restored count");
            require(offload.telemetry().online_failed_corrupt == 0u, "corrupt count must be 0");
            require(offload.placement_gen() == gen_before, "failed swap must not bump placement_gen");
            require(offload.perm(layer)[242u] == 242 && offload.perm(layer)[2u] == 2,
                    "failed swap must leave perm untouched");
            require(offload.inv_perm(layer)[242u] == 242 && offload.inv_perm(layer)[2u] == 2,
                    "failed swap must leave inv_perm untouched");
            require(verified ? (ops.d2h_calls == 0u) : (ops.d2h_calls == 3u),
                    "D2H call count on fault injection");

            for (unsigned p = 0; p < 3u; ++p) {
                require(check_expert_pattern(backing.gpu_planes[layer][p].data() + 2u * st[layer][p],
                                             st[layer][p], layer, 2u, p),
                        "GPU slot 2 must be restored bit-for-bit after plane fault");
                require(check_expert_pattern(offload.host_expert_ptr(layer, 242u, p),
                                             st[layer][p], layer, 242u, p),
                        "host cold slot 242 must remain intact after plane fault");
                if (verified) {
                    require(check_expert_pattern(offload.host_expert_ptr(layer, 2u, p),
                                                 st[layer][p], layer, 2u, p),
                            "verified host mirror slot 2 must remain intact after plane fault");
                }
            }
        }
    }

    // Test injected rollback failure -> marks unhealthy and increments online_failed_corrupt!
    ops.reset_counters();
    ops.fail_h2d_at = 2u;   // fail plane 1 H2D
    ops.fail_h2d_at_2 = 3u; // fail rollback of plane 0!
    const hipError_t corrupt_err = offload.swap_slot_drained(0u, 243u, 3u, ops);
    require(corrupt_err != hipSuccess, "corrupt rollback swap must return error");
    require(offload.unhealthy() && offload.telemetry().unhealthy, "rollback failure MUST mark unhealthy");
    require(offload.telemetry().online_failed_corrupt == 1u, "online_failed_corrupt must increment");
    require(offload.perm(0u)[243u] == 243 && offload.perm(0u)[3u] == 3, "perm untouched on corrupt failure");
    // Further swaps must be refused once unhealthy.
    ops.reset_counters();
    require(offload.swap_slot_drained(0u, 244u, 4u, ops) != hipSuccess, "unhealthy offload refuses swaps");

    std::cout << "[PASS] Swap fault injection on planes 0/1/2 (verified & D2H) and rollback corruption handling\n";
}

void test_online_promotion_state_machine_synthetic() {
    const auto st = make_uniform_strides(512u, 512u, 768u);
    auto plan = make_synthetic_plan(st, 16u);
    ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);

    SyntheticGpuBacking backing;
    backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
    MockCopyOps ops;

    // Attach CPU mock disjoint online staging buffers.
    std::array<std::vector<uint8_t>, 3> stage_buf;
    std::array<uint8_t*, 3> stage_ptrs{};
    uint64_t stage_bytes = 0;
    for (unsigned p = 0; p < 3u; ++p) {
        stage_buf[p].resize(st[0][p]);
        stage_ptrs[p] = stage_buf[p].data();
        stage_bytes += ExpertOffload::align256(st[0][p]);
    }
    offload.set_online_staging_for_test(stage_ptrs, stage_bytes, ops.h2d_ev_id, ops.commit_ev_id);
    require(offload.telemetry().online_staging_bytes == stage_bytes, "online staging bytes accounted");
    require(offload.poll_online_promotion_with_ops(ops) == OnlinePollStatus::none, "initially none");

    auto make_cand = [&](unsigned l, unsigned e_cold, unsigned e_hot) {
        PromotionCandidate c{};
        c.layer = l;
        c.promote_logical = e_cold;
        c.victim_logical = e_hot;
        c.phys_cold = unsigned(offload.perm(l)[e_cold]);
        c.phys_hot = unsigned(offload.perm(l)[e_hot]);
        c.source = PromotionSource::decode;
        return c;
    };

    // 1. Unrecorded event MUST NEVER be treated as complete, even if event_query returns hipSuccess!
    ops.h2d_complete = true;
    require(offload.try_begin_online_promotion_with_ops(make_cand(0u, 240u, 0u), nullptr, ops),
            "begin online promo #1");
    offload.set_pending_h2d_recorded_for_test(false);
    require(offload.poll_online_promotion_with_ops(ops) == OnlinePollStatus::h2d_pending,
            "unrecorded event MUST NOT return ready_to_commit");
    require(!offload.commit_online_promotion_with_ops(nullptr, {}, ops),
            "commit MUST reject unrecorded event");
    require(offload.telemetry().online_skipped_busy == 1u, "unrecorded commit increments skipped_busy");

    // 2. Incomplete copy stays pending & blocks concurrent second promotion.
    offload.set_pending_h2d_recorded_for_test(true);
    ops.h2d_complete = false;
    require(offload.poll_online_promotion_with_ops(ops) == OnlinePollStatus::h2d_pending,
            "incomplete H2D must report h2d_pending");
    require(!offload.commit_online_promotion_with_ops(nullptr, {}, ops),
            "incomplete H2D must not commit");
    require(!offload.try_begin_online_promotion_with_ops(make_cand(0u, 241u, 1u), nullptr, ops),
            "second in-flight promotion must be rejected");
    require(offload.telemetry().online_skipped_busy == 3u, "skipped_busy tracking");

    // 3. Complete H2D -> happy-path verified-mirror commit + staging retirement guard!
    ops.h2d_complete = true;
    ops.commit_complete = false; // simulate D2D still reading staging after commit enqueue
    require(offload.poll_online_promotion_with_ops(ops) == OnlinePollStatus::ready_to_commit,
            "completed H2D must report ready_to_commit");
    bool sync_called = false;
    unsigned sync_layer = 999u;
    int32_t synced_perm_240 = -1;
    uint32_t synced_hot = 0u;
    const uint64_t gen_pre = offload.placement_gen();
    const bool committed = offload.commit_online_promotion_with_ops(
        nullptr,
        [&](unsigned layer, const int32_t* perm, uint32_t hot) {
            sync_called = true;
            sync_layer = layer;
            synced_perm_240 = perm[240];
            synced_hot = hot;
        },
        ops);
    require(committed, "verified online commit must succeed");
    require(sync_called && sync_layer == 0u && synced_perm_240 == 0 && synced_hot == 240u,
            "sync_dev_table_fn called with updated perm & hot");
    require(ops.d2h_calls == 0u, "verified online commit skips D2H");
    require(ops.d2d_async_calls == 3u, "online commit issues 3 D2D plane copies");
    require(offload.placement_gen() == gen_pre + 1u, "online commit bumps placement_gen");
    require(offload.telemetry().online_committed == 1u && offload.telemetry().mirror_verified_swaps == 1u,
            "online commit telemetry");
    for (unsigned p = 0; p < 3u; ++p) {
        require(check_expert_pattern(backing.gpu_planes[0][p].data(), st[0][p], 0u, 240u, p),
                "GPU slot 0 holds promoted 240");
        require(check_expert_pattern(offload.host_expert_ptr(0u, 0u, p), st[0][p], 0u, 240u, p),
                "host mirror slot 0 holds 240");
        require(check_expert_pattern(offload.host_expert_ptr(0u, 240u, p), st[0][p], 0u, 0u, p),
                "host cold slot 240 holds demoted 0");
    }

    // Synchronized device mapping publication waits on compute_stream before committing,
    // confirming both weight D2D and permutation H2D completion and retiring staging immediately.
    require(ops.stream_sync_calls == 1u,
            "sync_dev_table_fn commit must synchronize compute_stream before committing");
    require(!offload.online_staging_busy(),
            "staging must retire immediately once publication stream_synchronize succeeds");

    // 3b. Async no-callback commit keeps staging retirement guarded until commit event completes.
    ops.reset_counters();
    ops.h2d_complete = true;
    ops.commit_complete = false;
    require(offload.try_begin_online_promotion_with_ops(make_cand(0u, 250u, 10u), nullptr, ops),
            "begin async no-callback online promo");
    require(offload.commit_online_promotion_with_ops(nullptr, {}, ops),
            "async no-callback commit must succeed");
    require(ops.stream_sync_calls == 0u, "no-callback commit keeps event-based async staging retirement");
    require(offload.online_staging_busy(), "staging must be busy until commit event retires");
    require(!offload.try_begin_online_promotion_with_ops(make_cand(1u, 240u, 0u), nullptr, ops),
            "must not reuse staging before prior commit D2D retires");
    ops.commit_complete = true;

    // 4. Happy-path unmirrored victim (layer 1): takes D2H rollback snapshot before D2D.
    ops.reset_counters();
    ops.h2d_complete = true;
    ops.commit_complete = true;
    require(offload.try_begin_online_promotion_with_ops(make_cand(1u, 240u, 0u), nullptr, ops),
            "begin unmirrored online promo");
    require(offload.poll_online_promotion_with_ops(ops) == OnlinePollStatus::ready_to_commit, "ready");
    require(offload.commit_online_promotion_with_ops(nullptr, {}, ops), "unmirrored online commit succeeds");
    require(ops.d2h_calls == 3u && ops.d2d_async_calls == 3u, "unmirrored commit takes 3 D2H + 3 D2D");
    for (unsigned p = 0; p < 3u; ++p) {
        require(check_expert_pattern(backing.gpu_planes[1][p].data(), st[1][p], 1u, 240u, p),
                "layer 1 GPU slot 0 holds 240");
        require(check_expert_pattern(offload.host_expert_ptr(1u, 240u, p), st[1][p], 1u, 0u, p),
                "layer 1 cold slot 240 holds 0");
    }

    // 5. Stale placement_gen auto-cancels without touching weights or perm.
    ops.reset_counters();
    ops.h2d_complete = true;
    require(offload.try_begin_online_promotion_with_ops(make_cand(0u, 241u, 1u), nullptr, ops),
            "begin promo for stale-gen test");
    offload.bump_placement_gen_for_test();
    require(offload.poll_online_promotion_with_ops(ops) == OnlinePollStatus::stale_cancelled,
            "stale placement_gen must return stale_cancelled");
    require(!offload.has_pending_promotion(), "stale promo cleared");
    require(offload.telemetry().online_cancelled == 1u, "online_cancelled == 1");
    require(offload.perm(0u)[241u] == 241 && offload.perm(0u)[1u] == 1, "stale cancel left perm untouched");

    // 6. Cancel/reset with H2D in flight retires staging safely.
    ops.reset_counters();
    ops.h2d_complete = false;
    require(offload.try_begin_online_promotion_with_ops(make_cand(0u, 241u, 1u), nullptr, ops),
            "begin promo for in-flight cancel test");
    offload.cancel_pending_promotion_with_ops(/*wait_gpu_retire=*/false, ops);
    require(!offload.has_pending_promotion(), "cancelled immediately");
    require(offload.online_staging_busy(), "staging still retiring while H2D not ready");
    require(!offload.try_begin_online_promotion_with_ops(make_cand(0u, 242u, 2u), nullptr, ops),
            "cannot reuse staging while cancelled H2D is still in flight");
    offload.cancel_pending_promotion_with_ops(/*wait_gpu_retire=*/true, ops);
    require(ops.event_sync_calls == 1u, "wait_gpu_retire synchronized H2D event");
    require(!offload.online_staging_busy(), "staging retired after wait");

    // 7. Commit D2D failure on plane 0, 1, 2 restores exact GPU/host/perm; rollback failure marks unhealthy.
    for (unsigned fail_p = 0u; fail_p < 3u; ++fail_p) {
        ops.reset_counters();
        ops.h2d_complete = true;
        ops.commit_complete = true;
        require(offload.try_begin_online_promotion_with_ops(make_cand(0u, 242u, 2u), nullptr, ops),
                "begin promo for D2D fault");
        ops.fail_d2d_async_at = fail_p + 1u;
        require(!offload.commit_online_promotion_with_ops(nullptr, {}, ops),
                "D2D plane failure must fail commit");
        require(!offload.unhealthy(), "clean D2D rollback stays healthy");
        require(offload.perm(0u)[242u] == 242 && offload.perm(0u)[2u] == 2, "perm intact after D2D fault");
        for (unsigned p = 0; p < 3u; ++p) {
            require(check_expert_pattern(backing.gpu_planes[0][p].data() + 2u * st[0][p], st[0][p], 0u, 2u, p),
                    "GPU slot 2 restored after D2D plane fault");
            require(check_expert_pattern(offload.host_expert_ptr(0u, 242u, p), st[0][p], 0u, 242u, p),
                    "cold slot 242 intact after D2D fault");
        }
    }

    // D2D fault + rollback H2D fault -> unhealthy!
    ops.reset_counters();
    ops.h2d_complete = true;
    require(offload.try_begin_online_promotion_with_ops(make_cand(0u, 243u, 3u), nullptr, ops),
            "begin promo for D2D corrupt rollback");
    ops.fail_d2d_async_at = 2u;
    ops.fail_h2d_at = 1u;
    require(!offload.commit_online_promotion_with_ops(nullptr, {}, ops), "corrupt commit fails");
    require(offload.unhealthy() && offload.telemetry().online_failed_corrupt == 1u,
            "D2D rollback failure marks unhealthy & increments corrupt");

    std::cout << "[PASS] Online promotion state machine (unrecorded event, pending, stale gen, cancel, D2D rollback)\n";
}

void test_online_promotion_sync_dev_table_failure_safety() {
    const auto st = make_uniform_strides(512u, 512u, 768u);

    auto make_cand = [](const ExpertOffload& offload, unsigned l, unsigned e_cold, unsigned e_hot) {
        PromotionCandidate c{};
        c.layer = l;
        c.promote_logical = e_cold;
        c.victim_logical = e_hot;
        c.phys_cold = unsigned(offload.perm(l)[e_cold]);
        c.phys_hot = unsigned(offload.perm(l)[e_hot]);
        c.source = PromotionSource::decode;
        return c;
    };

    auto attach_staging = [&](ExpertOffload& offload, MockCopyOps& ops,
                              std::array<std::vector<uint8_t>, 3>& stage_buf) {
        std::array<uint8_t*, 3> stage_ptrs{};
        uint64_t stage_bytes = 0;
        for (unsigned p = 0; p < 3u; ++p) {
            stage_buf[p].assign(st[0][p], 0u);
            stage_ptrs[p] = stage_buf[p].data();
            stage_bytes += ExpertOffload::align256(st[0][p]);
        }
        offload.set_online_staging_for_test(stage_ptrs, stage_bytes, ops.h2d_ev_id, ops.commit_ev_id);
    };

    // Case A (verified mirror layer 0 & unmirrored D2H-snapshot layer 1):
    // sync_dev_table_fn throws on commit, GPU plane restore + restore-table sync both succeed.
    for (unsigned layer : {0u, 1u}) {
        const bool verified = (layer == 0u);
        auto plan = make_synthetic_plan(st, 16u);
        ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);
        SyntheticGpuBacking backing;
        backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
        MockCopyOps ops;
        std::array<std::vector<uint8_t>, 3> stage_buf;
        attach_staging(offload, ops, stage_buf);

        ops.h2d_complete = true;
        ops.commit_complete = false; // ensure staging retirement is verified via rollback sync
        require(offload.try_begin_online_promotion_with_ops(make_cand(offload, layer, 240u, 0u), nullptr, ops),
                "Case A: begin promo");
        const uint64_t gen_before = offload.placement_gen();

        unsigned sync_calls = 0u;
        bool saw_proposed_and_unmutated_host = false;
        bool saw_restored_table_sync = false;
        bool caught = false;
        try {
            (void)offload.commit_online_promotion_with_ops(
                nullptr,
                [&](unsigned l, const int32_t* perm, uint32_t hot) {
                    ++sync_calls;
                    require(l == layer && hot == 240u, "Case A: sync callback args");
                    if (sync_calls == 1u) {
                        saw_proposed_and_unmutated_host =
                            (perm[240] == 0 && perm[0] == 240 &&
                             offload.perm(layer)[240] == 240 && offload.perm(layer)[0] == 0);
                        throw std::runtime_error("injected sync_dev_table_fn commit failure");
                    }
                    saw_restored_table_sync = (perm[240] == 240 && perm[0] == 0);
                },
                ops);
        } catch (const std::runtime_error& e) {
            caught = (std::string(e.what()) == "injected sync_dev_table_fn commit failure");
        }

        require(caught, "Case A: original sync_dev_table_fn exception must be rethrown");
        require(sync_calls == 2u, "Case A: sync_dev_table_fn called for commit and restore");
        require(saw_proposed_and_unmutated_host,
                "Case A: host perm_ must stay unmutated during sync_dev_table_fn");
        require(saw_restored_table_sync, "Case A: restore call must pass original perm_");
        require(!offload.unhealthy() && !offload.telemetry().unhealthy, "Case A: clean restore stays healthy");
        require(offload.telemetry().online_committed == 0u && offload.telemetry().total_swaps == 0u &&
                offload.telemetry().mirror_verified_swaps == 0u &&
                offload.telemetry().d2h_snapshot_swaps == 0u,
                "Case A: failed publication must not increment commit/swap counters");
        require(offload.telemetry().online_failed_restored == 1u &&
                offload.telemetry().online_failed_corrupt == 0u,
                "Case A: clean restore increments online_failed_restored");
        require(offload.placement_gen() == gen_before, "Case A: placement_gen must not change");
        require(!offload.has_pending_promotion() && !offload.online_staging_busy(),
                "Case A: pending promotion and staging cleared after synced rollback");
        require(offload.perm(layer)[240u] == 240 && offload.perm(layer)[0u] == 0 &&
                offload.inv_perm(layer)[240u] == 240 && offload.inv_perm(layer)[0u] == 0 &&
                !offload.layer_permuted(layer) && !offload.any_permuted(),
                "Case A: perm_/inv_perm_ restored to original");
        require(offload.check_vmm_invariants(), "Case A: invariants intact");
        for (unsigned p = 0; p < 3u; ++p) {
            require(check_expert_pattern(backing.gpu_planes[layer][p].data(), st[layer][p], layer, 0u, p),
                    "Case A: GPU weight plane restored to original victim");
            require(check_expert_pattern(offload.host_expert_ptr(layer, 240u, p), st[layer][p], layer, 240u, p),
                    "Case A: host cold slot retains original promoted expert");
            if (verified) {
                require(check_expert_pattern(offload.host_expert_ptr(layer, 0u, p), st[layer][p], layer, 0u, p),
                        "Case A: verified host hot mirror retains original victim");
            }
        }

        // Subsequent promotion after clean restore must succeed without staging deadlock.
        ops.reset_counters();
        ops.h2d_complete = true;
        ops.commit_complete = true;
        require(offload.try_begin_online_promotion_with_ops(make_cand(offload, layer, 240u, 0u), nullptr, ops),
                "Case A: follow-up promotion begins cleanly");
        require(offload.commit_online_promotion_with_ops(nullptr, {}, ops),
                "Case A: follow-up promotion commits cleanly");
        require(offload.telemetry().online_committed == 1u && offload.perm(layer)[240u] == 0,
                "Case A: follow-up promotion state updated");
        offload.cancel_pending_promotion_with_ops(true, ops);
    }

    // Case B: sync_dev_table_fn throws on commit AND throws on restore-table sync -> unhealthy + corrupt!
    {
        auto plan = make_synthetic_plan(st, 16u);
        ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);
        SyntheticGpuBacking backing;
        backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
        MockCopyOps ops;
        std::array<std::vector<uint8_t>, 3> stage_buf;
        attach_staging(offload, ops, stage_buf);

        ops.h2d_complete = true;
        require(offload.try_begin_online_promotion_with_ops(make_cand(offload, 0u, 241u, 1u), nullptr, ops),
                "Case B: begin promo");
        const uint64_t gen_before = offload.placement_gen();

        unsigned sync_calls = 0u;
        bool caught_orig = false;
        try {
            (void)offload.commit_online_promotion_with_ops(
                nullptr,
                [&](unsigned, const int32_t*, uint32_t) {
                    ++sync_calls;
                    if (sync_calls == 1u) {
                        throw std::runtime_error("Case B commit sync error");
                    }
                    throw std::runtime_error("Case B restore sync error");
                },
                ops);
        } catch (const std::runtime_error& e) {
            caught_orig = (std::string(e.what()) == "Case B commit sync error");
        }

        require(caught_orig, "Case B: original commit exception must be rethrown");
        require(sync_calls == 2u, "Case B: restore sync attempted");
        require(offload.unhealthy() && offload.telemetry().unhealthy,
                "Case B: failed restore sync must mark unhealthy");
        require(offload.telemetry().online_committed == 0u && offload.telemetry().total_swaps == 0u &&
                offload.telemetry().online_failed_restored == 0u &&
                offload.telemetry().online_failed_corrupt == 1u,
                "Case B: telemetry records online_failed_corrupt == 1");
        require(offload.placement_gen() == gen_before, "Case B: placement_gen unchanged");
        require(!offload.has_pending_promotion(), "Case B: pending_promo cleared");
        require(offload.perm(0u)[241u] == 241 && offload.perm(0u)[1u] == 1 &&
                offload.inv_perm(0u)[241u] == 241 && offload.inv_perm(0u)[1u] == 1,
                "Case B: host perm_/inv_perm_ left untouched");
        require(!offload.try_begin_online_promotion_with_ops(make_cand(offload, 0u, 242u, 2u), nullptr, ops),
                "Case B: unhealthy cache rejects try_begin_online_promotion");
        require(!offload.commit_online_promotion_with_ops(nullptr, {}, ops),
                "Case B: unhealthy cache rejects commit_online_promotion");
    }

    // Case C: sync_dev_table_fn throws on commit AND GPU plane rollback fails on plane 1 -> unhealthy + corrupt!
    {
        auto plan = make_synthetic_plan(st, 16u);
        ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);
        SyntheticGpuBacking backing;
        backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
        MockCopyOps ops;
        std::array<std::vector<uint8_t>, 3> stage_buf;
        attach_staging(offload, ops, stage_buf);

        ops.h2d_complete = true;
        require(offload.try_begin_online_promotion_with_ops(make_cand(offload, 0u, 242u, 2u), nullptr, ops),
                "Case C: begin promo");
        const uint64_t gen_before = offload.placement_gen();
        ops.fail_h2d_at = 2u; // fail plane 1 during 3-plane GPU weight rollback

        unsigned sync_calls = 0u;
        bool caught_orig = false;
        try {
            (void)offload.commit_online_promotion_with_ops(
                nullptr,
                [&](unsigned, const int32_t*, uint32_t) {
                    ++sync_calls;
                    throw std::runtime_error("Case C commit sync error");
                },
                ops);
        } catch (const std::runtime_error& e) {
            caught_orig = (std::string(e.what()) == "Case C commit sync error");
        }

        require(caught_orig, "Case C: original commit exception must be rethrown");
        require(sync_calls == 1u, "Case C: restore table sync skipped after corrupt weight rollback");
        require(ops.h2d_calls == 3u, "Case C: attempted rollback on all 3 planes");
        require(offload.unhealthy() && offload.telemetry().unhealthy,
                "Case C: plane 1 rollback failure must mark unhealthy");
        require(offload.telemetry().online_committed == 0u && offload.telemetry().total_swaps == 0u &&
                offload.telemetry().online_failed_restored == 0u &&
                offload.telemetry().online_failed_corrupt == 1u,
                "Case C: telemetry records online_failed_corrupt == 1");
        require(offload.placement_gen() == gen_before, "Case C: placement_gen unchanged");
        require(offload.perm(0u)[242u] == 242 && offload.perm(0u)[2u] == 2,
                "Case C: host perm_ untouched");
        require(!offload.try_begin_online_promotion_with_ops(make_cand(offload, 0u, 243u, 3u), nullptr, ops),
                "Case C: unhealthy cache rejects try_begin_online_promotion");
        require(!offload.commit_online_promotion_with_ops(nullptr, {}, ops),
                "Case C: unhealthy cache rejects commit_online_promotion");
    }

    // Case D: sync_dev_table_fn throws on commit, weights & restore-table sync succeed,
    // but post-restore stream_synchronize fails -> unhealthy + corrupt!
    {
        auto plan = make_synthetic_plan(st, 16u);
        ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);
        SyntheticGpuBacking backing;
        backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
        MockCopyOps ops;
        std::array<std::vector<uint8_t>, 3> stage_buf;
        attach_staging(offload, ops, stage_buf);

        ops.h2d_complete = true;
        require(offload.try_begin_online_promotion_with_ops(make_cand(offload, 0u, 243u, 3u), nullptr, ops),
                "Case D: begin promo");
        ops.fail_stream_sync_at = 2u; // 1st sync drains D2D; 2nd sync confirms restore table H2D

        unsigned sync_calls = 0u;
        bool caught_orig = false;
        try {
            (void)offload.commit_online_promotion_with_ops(
                nullptr,
                [&](unsigned, const int32_t*, uint32_t) {
                    ++sync_calls;
                    if (sync_calls == 1u) throw std::runtime_error("Case D commit sync error");
                },
                ops);
        } catch (const std::runtime_error& e) {
            caught_orig = (std::string(e.what()) == "Case D commit sync error");
        }

        require(caught_orig, "Case D: original commit exception must be rethrown");
        require(offload.unhealthy() && offload.telemetry().unhealthy,
                "Case D: post-restore stream_synchronize failure must mark unhealthy");
        require(offload.telemetry().online_failed_restored == 0u &&
                offload.telemetry().online_failed_corrupt == 1u,
                "Case D: online_failed_corrupt == 1");
    }

    // Case E1: sync_dev_table_fn enqueues without throwing, but post-publication stream_synchronize
    // fails transiently -> GPU planes & device mapping rolled back cleanly, host perm_/mirrors untouched.
    {
        auto plan = make_synthetic_plan(st, 16u);
        ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);
        SyntheticGpuBacking backing;
        backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
        MockCopyOps ops;
        std::array<std::vector<uint8_t>, 3> stage_buf;
        attach_staging(offload, ops, stage_buf);

        ops.h2d_complete = true;
        ops.commit_complete = false;
        require(offload.try_begin_online_promotion_with_ops(make_cand(offload, 0u, 244u, 4u), nullptr, ops),
                "Case E1: begin promo");
        const uint64_t gen_before = offload.placement_gen();
        ops.fail_stream_sync_at = 1u; // post-publication sync fails; rollback sync (#2) and post-restore sync (#3) succeed

        unsigned sync_calls = 0u;
        bool saw_restore = false;
        bool caught = false;
        try {
            (void)offload.commit_online_promotion_with_ops(
                nullptr,
                [&](unsigned, const int32_t* perm, uint32_t) {
                    ++sync_calls;
                    if (sync_calls == 2u) saw_restore = (perm[244] == 244 && perm[4] == 4);
                },
                ops);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        require(caught, "Case E1: post-publication stream_synchronize failure must throw");
        require(sync_calls == 2u && saw_restore, "Case E1: original mapping must be restored");
        require(ops.stream_sync_calls == 3u, "Case E1: expected 3 stream_synchronize calls (pub + rollback + restore)");
        require(!offload.unhealthy() && !offload.online_staging_busy(),
                "Case E1: clean restore stays healthy and retires staging");
        require(offload.placement_gen() == gen_before &&
                offload.perm(0u)[244] == 244 && offload.perm(0u)[4] == 4,
                "Case E1: host perm_ and placement_gen_ must remain unmutated");
        require(offload.telemetry().online_committed == 0u &&
                offload.telemetry().online_failed_restored == 1u &&
                offload.telemetry().online_failed_corrupt == 0u,
                "Case E1: telemetry mismatch");
        for (unsigned p = 0; p < 3u; ++p) {
            require(check_expert_pattern(backing.gpu_planes[0][p].data() + 4u * st[0][p], st[0][p], 0u, 4u, p),
                    "Case E1: GPU slot 4 restored to original expert 4");
        }
    }

    // Case E2: sync_dev_table_fn enqueues without throwing, post-publication stream_synchronize AND
    // rollback stream_synchronize both fail (sticky GPU error) -> unhealthy + corrupt + staging held busy.
    {
        auto plan = make_synthetic_plan(st, 16u);
        ExpertOffload offload(plan, st, 256ull << 20, 16u, false, false, false, 4096u, 4096u);
        SyntheticGpuBacking backing;
        backing.init_and_attach(offload, st, /*mirror_layers=*/{0u});
        MockCopyOps ops;
        std::array<std::vector<uint8_t>, 3> stage_buf;
        attach_staging(offload, ops, stage_buf);

        ops.h2d_complete = true;
        ops.commit_complete = false;
        require(offload.try_begin_online_promotion_with_ops(make_cand(offload, 0u, 245u, 5u), nullptr, ops),
                "Case E2: begin promo");
        ops.fail_all_stream_syncs = true;

        bool caught = false;
        try {
            (void)offload.commit_online_promotion_with_ops(
                nullptr, [](unsigned, const int32_t*, uint32_t) {}, ops);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        require(caught, "Case E2: sticky stream_synchronize failure must throw");
        require(offload.unhealthy() && offload.telemetry().unhealthy,
                "Case E2: sticky sync failure must mark unhealthy");
        require(offload.online_staging_busy(),
                "Case E2: staging must stay busy when rollback sync also fails");
        require(offload.telemetry().online_committed == 0u &&
                offload.telemetry().online_failed_restored == 0u &&
                offload.telemetry().online_failed_corrupt == 1u,
                "Case E2: online_failed_corrupt == 1");
        require(offload.perm(0u)[245] == 245 && offload.perm(0u)[5] == 5,
                "Case E2: host perm_ must stay unmutated");
        require(!offload.try_begin_online_promotion_with_ops(make_cand(offload, 0u, 246u, 6u), nullptr, ops),
                "Case E2: unhealthy cache rejects subsequent promotion");
    }

    std::cout << "[PASS] Online promotion sync_dev_table_fn failure safety (Cases A/B/C/D/E1/E2)\n";
}

void test_vmm_spread_tail_vs_reverse_cpu_geometry() {
    // 1. Uniform strides across 4 KiB, 64 KiB, 2 MiB granularities.
    const auto uniform_st = make_uniform_strides(409600u, 409600u, 434176u); // ~1.20 MiB/expert, ~12.2 GiB total
    const uint32_t pages = 4000u;
    const size_t k_page = 34816u;
    const size_t v_page = 18432u;
    const uint64_t budget = 13ull << 30; // ~13 GiB -> forces elastic groups + partial cold start

    for (size_t gran : {size_t(4096u), size_t(65536u), size_t(2097152u)}) {
        const auto rev = ExpertOffload::plan_elastic_layout_preview(
            uniform_st, pages, k_page, v_page, budget, gran, VmmInitPolicy::reverse);
        const auto spr = ExpertOffload::plan_elastic_layout_preview(
            uniform_st, pages, k_page, v_page, budget, gran, VmmInitPolicy::spread_tail);
        require(rev.has_value() && spr.has_value(), "elastic layout preview must succeed");
        require(rev->geometry.unit_bytes == spr->geometry.unit_bytes &&
                rev->geometry.pages_per_slab == spr->geometry.pages_per_slab &&
                rev->geometry.group_experts == spr->geometry.group_experts &&
                rev->geometry.kv_max_handles == spr->geometry.kv_max_handles &&
                rev->geometry.kv_min_handles == spr->geometry.kv_min_handles &&
                rev->max_slabs == spr->max_slabs,
                "spread_tail and reverse must share exact VMM & KV geometry");
        require(rev->committed_vram_bytes == spr->committed_vram_bytes,
                "spread_tail and reverse must commit identical VRAM bytes");
        const bool exact_aligned =
            ((size_t(rev->geometry.group_experts) * uniform_st[0][0]) % rev->geometry.unit_bytes == 0u) &&
            ((size_t(rev->geometry.group_experts) * uniform_st[0][1]) % rev->geometry.unit_bytes == 0u) &&
            ((size_t(rev->geometry.group_experts) * uniform_st[0][2]) % rev->geometry.unit_bytes == 0u);
        if (exact_aligned) {
            require(rev->total_elastic_groups == spr->total_elastic_groups,
                    "block-aligned uniform strides: identical total elastic groups");
            require(rev->total_pool_handles == spr->total_pool_handles,
                    "block-aligned uniform strides: identical pool handles");
            require(rev->initial_cold_experts == spr->initial_cold_experts,
                    "block-aligned uniform strides: identical initial cold experts");
            require(rev->initial_mapped_slabs == spr->initial_mapped_slabs,
                    "block-aligned uniform strides: identical initial mapped KV slabs");
        } else {
            require(spr->total_elastic_groups >= rev->total_elastic_groups,
                    "unaligned tail rounding cannot reduce elastic groups");
        }

        unsigned rev_layers_with_elastic = 0u;
        unsigned spr_layers_with_elastic = 0u;
        for (unsigned l = 0; l < ExpertOffload::layers; ++l) {
            if (rev->elastic_group_count[l] > 0u) ++rev_layers_with_elastic;
            if (spr->elastic_group_count[l] > 0u) ++spr_layers_with_elastic;
            require(spr->initial_hot[l] >= spr->fixed_hot[l] && spr->initial_hot[l] <= 256u,
                    "spread_tail initial_hot bounds");
        }
        require(spr_layers_with_elastic > rev_layers_with_elastic,
                "spread_tail must spread elastic groups across more layers than reverse");
    }

    // 1b. Block-aligned uniform strides (16 * 512 KiB = 8 MiB, exact multiple of 2 MiB unit).
    {
        const auto aligned_st = make_uniform_strides(524288u, 524288u, 524288u);
        const auto rev_a = ExpertOffload::plan_elastic_layout_preview(
            aligned_st, 4000u, k_page, v_page, 16ull << 30, 2097152u, VmmInitPolicy::reverse);
        const auto spr_a = ExpertOffload::plan_elastic_layout_preview(
            aligned_st, 4000u, k_page, v_page, 16ull << 30, 2097152u, VmmInitPolicy::spread_tail);
        require(rev_a.has_value() && spr_a.has_value(), "aligned 2 MiB layout preview must succeed");
        require(rev_a->committed_vram_bytes == spr_a->committed_vram_bytes &&
                rev_a->total_elastic_groups == spr_a->total_elastic_groups &&
                rev_a->total_pool_handles == spr_a->total_pool_handles &&
                rev_a->initial_cold_experts == spr_a->initial_cold_experts &&
                rev_a->initial_mapped_slabs == spr_a->initial_mapped_slabs,
                "block-aligned 2 MiB strides must match exact elastic group, handle, cold, and slab counts");
    }

    // 2. Realistic 3-tier Qwen4 strides (~1.20 / 1.45 / 1.63 MiB).
    const auto tiered_st = make_tiered_strides(1u);
    const auto rev_t = ExpertOffload::plan_elastic_layout_preview(
        tiered_st, 6000u, 34816u, 18432u, 14ull << 30, 65536u, VmmInitPolicy::reverse);
    const auto spr_t = ExpertOffload::plan_elastic_layout_preview(
        tiered_st, 6000u, 34816u, 18432u, 14ull << 30, 65536u, VmmInitPolicy::spread_tail);
    require(rev_t.has_value() && spr_t.has_value(), "tiered Qwen4 layout preview must succeed");
    require(rev_t->committed_vram_bytes == spr_t->committed_vram_bytes,
            "tiered strides: identical committed VRAM bytes");
    require(rev_t->max_slabs == spr_t->max_slabs &&
            rev_t->geometry.kv_max_handles == spr_t->geometry.kv_max_handles,
            "tiered strides: identical usable KV capacity");

    std::cout << "[PASS] VMM spread_tail vs reverse CPU geometry invariance (4 KiB / 64 KiB / 2 MiB + 3-tier)\n";
}

void test_gpu_live_online_promotion_and_vmm_cross_layer() {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::cout << "[SKIP] No HIP device available for live GPU tests\n";
        return;
    }

    // ---- Part A: Real GPU HIP buffers + async DMA/compute stream online promotion ----
    {
        const auto st = make_uniform_strides(4096u, 4096u, 4096u);
        auto plan = make_synthetic_plan(st, 16u);
        ExpertOffload offload(plan, st, 512ull << 20, 16u, false, false, false, 4096u, 4096u);

        hipStream_t dma_stream = nullptr;
        hipStream_t compute_stream = nullptr;
        require(hipStreamCreate(&dma_stream) == hipSuccess, "create dma_stream");
        require(hipStreamCreate(&compute_stream) == hipSuccess, "create compute_stream");

        std::array<void*, 3> d_l0{};
        std::vector<uint8_t> h_init(240u * 4096u);
        for (unsigned p = 0; p < 3u; ++p) {
            require(hipMalloc(&d_l0[p], 240u * 4096u) == hipSuccess, "hipMalloc d_l0");
            for (unsigned phys = 0; phys < 240u; ++phys) {
                fill_expert_pattern(h_init.data() + size_t(phys) * 4096u, 4096u, 0u, phys, p);
            }
            require(hipMemcpy(d_l0[p], h_init.data(), h_init.size(), hipMemcpyHostToDevice) == hipSuccess,
                    "upload d_l0");
            offload.set_static_gpu_plane(0u, p, static_cast<uint8_t*>(d_l0[p]));
            for (unsigned phys = 240u; phys < 256u; ++phys) {
                fill_expert_pattern(offload.host_expert_ptr(0u, phys, p), 4096u, 0u, phys, p);
            }
        }
        for (unsigned phys = 240u; phys < 256u; ++phys) offload.set_slot_mirror_valid_for_test(0u, phys, true);

        require(offload.reserve_online_staging(), "reserve_online_staging on GPU");
        require(offload.telemetry().online_staging_bytes == offload.online_staging_required_bytes(),
                "GPU online_staging_bytes accounted");

        PromotionCandidate cand{};
        cand.layer = 0u;
        cand.promote_logical = 245u;
        cand.victim_logical = 7u;
        cand.phys_cold = 245u;
        cand.phys_hot = 7u;
        require(offload.try_begin_online_promotion(cand, dma_stream), "GPU try_begin_online_promotion");
        require(hipStreamSynchronize(dma_stream) == hipSuccess, "sync dma_stream");
        require(offload.poll_online_promotion() == OnlinePollStatus::ready_to_commit,
                "GPU poll_online_promotion must be ready_to_commit");
        bool synced = false;
        require(offload.commit_online_promotion(compute_stream, [&](unsigned l, const int32_t* perm, uint32_t hot) {
            synced = (l == 0u && perm[245] == 7 && perm[7] == 245 && hot == 240u);
        }), "GPU commit_online_promotion");
        require(synced, "GPU sync_dev_table_fn verified");
        require(hipStreamSynchronize(compute_stream) == hipSuccess, "sync compute_stream");

        std::vector<uint8_t> readback(4096u);
        for (unsigned p = 0; p < 3u; ++p) {
            require(hipMemcpy(readback.data(), static_cast<uint8_t*>(d_l0[p]) + 7u * 4096u,
                              4096u, hipMemcpyDeviceToHost) == hipSuccess, "readback GPU slot 7");
            require(check_expert_pattern(readback.data(), 4096u, 0u, 245u, p),
                    "GPU slot 7 bit-exact match for promoted expert 245");
            require(check_expert_pattern(offload.host_expert_ptr(0u, 245u, p), 4096u, 0u, 7u, p),
                    "cold slot 245 bit-exact match for demoted expert 7");
        }

        offload.release_online_staging();
        require(offload.telemetry().online_staging_bytes == 0u, "release_online_staging zeroes accounting");
        for (void* p : d_l0) (void)hipFree(p);
        (void)hipStreamDestroy(dma_stream);
        (void)hipStreamDestroy(compute_stream);
    }

    // ---- Part B: Real ROCm VMM spread_tail + cross-layer handle-priced rebalance + lazy-D2H ----
    int dev = 0;
    size_t gran = 0;
    if (!g4::qwen4::query_vmm_granularity(dev, gran)) {
        std::cout << "[SKIP] ROCm VMM unsupported on this device\n";
        return;
    }

    // Use compact strides so total VRAM is ~160 MiB (fast & light on RX 7900 XTX).
    const auto vmm_st = make_uniform_strides(8192u, 8192u, 8192u); // 24 KiB/expert, 6 MiB/layer, 240 MiB total
    const uint32_t pages = 512u;
    const size_t k_page = 16384u;
    const size_t v_page = 16384u; // 512 * 10 * 32 KiB = 160 MiB max KV
    const uint64_t avail_vmm = 260ull << 20; // forces elastic pool + partial initial cold experts

    {
        ScopedEnv env_pol("G4_QWEN4_VMM_INIT_POLICY", "spread_tail");
        ScopedEnv env_lazy("G4_ELASTIC_LAZY_D2H", "0");
        auto plan = make_synthetic_plan(vmm_st, 0u, pages, k_page, v_page);
        ExpertOffload offload(plan, vmm_st, avail_vmm, 0u, /*want_elastic=*/true,
                              /*automatic=*/true, /*need_prefill_dma=*/false, k_page, v_page);
        require(offload.elastic(), "spread_tail VMM must activate elastic mode");
        require(offload.vmm_init_policy() == VmmInitPolicy::spread_tail, "policy must be spread_tail");
        require(offload.check_vmm_invariants(), "initial spread_tail VMM invariants");
        require(offload.telemetry().fixed_expert_bytes > 0u &&
                offload.telemetry().mapped_kv_bytes >= offload.kv_min_handles() * offload.unit_bytes(),
                "VMM memory telemetry populated");

        // Force KV growth if all groups started resident so we have both resident and evicted elastic groups.
        if (offload.cold_experts() == 0u) {
            offload.ensure_pages(std::min<uint32_t>(pages, offload.mapped_pages() + offload.pages_per_slab() * 2u));
        }
        require(offload.cold_experts() > 0u, "need at least one evicted group for cross-layer test");
        require(offload.check_vmm_invariants(), "invariants after ensure_pages");

        // Find one layer with an evicted elastic group (dst) and a different layer with a resident elastic group (src).
        unsigned dst_l = ExpertOffload::layers;
        unsigned src_l = ExpertOffload::layers;
        for (unsigned l = 0; l < ExpertOffload::layers; ++l) {
            if (dst_l == ExpertOffload::layers && offload.handles_needed_to_promote_layer(l) > 0u) {
                dst_l = l;
            }
        }
        for (unsigned l = 0; l < ExpertOffload::layers; ++l) {
            if (l != dst_l && offload.handles_freed_on_evict_layer(l) >= offload.handles_needed_to_promote_layer(dst_l) &&
                offload.handles_freed_on_evict_layer(l) > 0u) {
                src_l = l;
                break;
            }
        }
        require(dst_l < ExpertOffload::layers && src_l < ExpertOffload::layers,
                "spread_tail must provide cross-layer dst & src elastic groups");

        // Give evicted group on dst_l high hits and resident group on src_l 0 hits.
        const unsigned dst_hot_before = offload.hot_count(dst_l);
        const unsigned src_hot_before = offload.hot_count(src_l);
        for (unsigned s = dst_hot_before; s < std::min<unsigned>(256u, dst_hot_before + 16u); ++s) {
            offload.add_hit(dst_l, unsigned(offload.inv_perm(dst_l)[s]), 50u);
        }
        // Keep all other resident groups higher than src_l so src_l is uniquely the coldest donor.
        for (unsigned l = 0; l < ExpertOffload::layers; ++l) {
            if (l == src_l) continue;
            for (unsigned s = 0; s < offload.hot_count(l); ++s) {
                offload.add_hit(l, unsigned(offload.inv_perm(l)[s]), 20u);
            }
        }

        // Guard 1: used_page_end > mapped_pages() must refuse cross-layer move.
        require(offload.rebalance_vmm_cross_layer(offload.mapped_pages() + 1u, 2u, true) == 0u,
                "must refuse cross-layer move when used_page_end > mapped_pages()");

        // Execute cross-layer handle-priced rebalance.
        const uint64_t gen_before = offload.placement_gen();
        const uint32_t moved = offload.rebalance_vmm_cross_layer(offload.mapped_pages(), 1u, /*ignore_cooldown=*/true);
        require(moved == 1u, "cross-layer rebalance must perform 1 move");
        require(offload.telemetry().vmm_cross_layer_swaps == 1u, "vmm_cross_layer_swaps == 1");
        require(offload.placement_gen() > gen_before, "cross-layer swap bumps placement_gen");
        require(offload.hot_count(dst_l) > dst_hot_before, "dst layer hot_count must increase");
        require(offload.hot_count(src_l) < src_hot_before, "src layer hot_count must decrease");
        require(offload.check_vmm_invariants(), "VMM invariants after cross-layer swap");

        // Guard 2: cooldown respected when ignore_cooldown == false right after eviction.
        require(offload.rebalance_vmm_cross_layer(offload.mapped_pages(), 2u, /*ignore_cooldown=*/false) == 0u,
                "cross-layer rebalance must respect cooldown after eviction");
    }

    // ---- Part C: Lazy-D2H mirror lifetime (unmirrored -> evict D2H -> mirrored -> promote -> unmirrored) ----
    {
        ScopedEnv env_pol("G4_QWEN4_VMM_INIT_POLICY", "reverse");
        ScopedEnv env_lazy("G4_ELASTIC_LAZY_D2H", "1");
        auto plan = make_synthetic_plan(vmm_st, 0u, pages, k_page, v_page);
        ExpertOffload offload(plan, vmm_st, avail_vmm + (64ull << 20), 0u, /*want_elastic=*/true,
                              /*automatic=*/true, /*need_prefill_dma=*/false, k_page, v_page);
        require(offload.elastic() && !offload.pre_mirrored(), "lazy-D2H elastic mode expected");
        const unsigned l39 = 39u;
        const unsigned init_hot = offload.hot_count(l39);
        require(init_hot > 0u, "layer 39 should have resident slots");
        require(!offload.has_verified_mirror(l39, init_hot - 1u),
                "lazy-D2H resident slot must NOT have verified mirror before eviction");

        // Grow KV to trigger lazy eviction D2H.
        offload.ensure_pages(pages);
        require(offload.telemetry().vmm_evict_d2h_bytes > 0u, "lazy eviction must record vmm_evict_d2h_bytes");
        require(offload.check_vmm_invariants(), "lazy-D2H invariants after grow");

        // Force reclaim back to GPU and verify mirror drops back to unmirrored.
        const uint32_t reclaimed = offload.reclaim(0u, 0u, /*force=*/true);
        require(reclaimed > 0u, "force reclaim must promote evicted groups");
        require(offload.telemetry().vmm_promote_h2d_bytes > 0u, "reclaim records vmm_promote_h2d_bytes");
        require(!offload.has_verified_mirror(l39, offload.hot_count(l39) - 1u),
                "lazy-D2H promoted slot must clear verified mirror after releasing host buf");
        require(offload.check_vmm_invariants(), "lazy-D2H invariants after reclaim");
    }

    std::cout << "[PASS] Live GPU online promotion + ROCm VMM spread_tail / cross-layer / lazy-D2H tests\n";
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--cpu-only") cpu_only = true;
    }
    try {
        test_telemetry_pod_and_phase_counters();
        test_candidate_selection_dedup_probation_cost_aware();
        test_confirmed_mirror_swap_and_second_swap_recovery();
        test_swap_fault_injection_each_plane_and_rollback_failure();
        test_online_promotion_state_machine_synthetic();
        test_online_promotion_sync_dev_table_failure_safety();
        test_vmm_spread_tail_vs_reverse_cpu_geometry();
        if (!cpu_only) {
            test_gpu_live_online_promotion_and_vmm_cross_layer();
        }
        std::cout << "ALL QWEN4 EXPERT CACHE UNIT TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST FAILURE: " << e.what() << '\n';
        return 1;
    }
}
