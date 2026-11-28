// Same-build synthetic comparison against the current native wave32 kernels.
// Build: hipcc -O3 -std=c++20 --offload-arch=gfx1100 -Iinclude \
//   tools/fast_linear_bench.hip src/fast_linear.hip src/kernels.hip \
//   src/batch_kernels.hip -o /tmp/g4-fast-linear-bench
// Run only inside the coordinating agent's granted GPU window.
#define G4_FAST_LINEAR_FIXTURE_ONLY
#include "../tests/fast_linear_test.hip"
#include "g4/kernels.hpp"
#include "g4/batch_kernels.hpp"
#include <iomanip>

namespace {
using namespace fast_test;
struct Shape { const char* name; int rows, cols; bool expert, down; };
struct Capture {
    hipStream_t stream{};
    hipEvent_t start{}, stop{};
    std::array<hipGraph_t, 6> graph{};
    std::array<hipGraphExec_t, 6> exec{};
    Capture() {
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    }
    ~Capture() {
        if (stream) (void)hipStreamSynchronize(stream);
        for (auto e : exec) if (e) (void)hipGraphExecDestroy(e);
        for (auto g : graph) if (g) (void)hipGraphDestroy(g);
        if (start) (void)hipEventDestroy(start);
        if (stop) (void)hipEventDestroy(stop);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

void bench(const Shape& shape, int tokens, int iterations, int warmup,
           int warmup_ms, bool direct,
           const std::string& variant, const hipDeviceProp_t& props) {
    const int batch = shape.expert ? tokens * 8 : tokens;
    const int experts = shape.expert ? 128 : 1;
    const int group = shape.expert && !shape.down ? 8 : 1;
    Fixture f(shape.rows, shape.cols, batch, experts, group, shape.cols, shape.expert);
    const bool dot = variant == "fdot2";
    if (dot) make_half_exact(f, false);
    Buffer dw(f.w.size()), dx(f.x.size() * 4), dy(size_t(batch) * shape.rows * 4),
           di(f.ids.size() * 4);
    const size_t ws_bytes = g4::gpu::fast_q4_fdot2_workspace_bytes(shape.cols, batch, shape.cols, group);
    Buffer ws(ws_bytes);
    check(hipMemcpy(dw.p, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(di.p, f.ids.data(), f.ids.size() * 4, hipMemcpyHostToDevice));
    Capture resources;
    // packed4 is always measured as the current candidate baseline, even when
    // selecting only a different row grouping with --variant.
    std::vector<int> choices{0, 1};
    for (int i = 1; i < 3; ++i)
        if (variant == "all" || variant == g4::gpu::fast_q4_variant_name(variants[i]))
            choices.push_back(i + 1);
    if (dot) { choices.push_back(4); choices.push_back(5); }
    const auto name = [&](int choice) {
        if (choice == 0) return "wave32";
        if (choice == 4) return "fdot2_with_prepare";
        if (choice == 5) return "fdot2_prepared_only";
        return g4::gpu::fast_q4_variant_name(variants[choice - 1]);
    };
    const auto launch = [&](int choice) {
        if (choice == 0) {
            if (shape.expert)
                g4::gpu::expert_batch_q4(dw.p, dx.f(), static_cast<const int32_t*>(di.p),
                    dy.f(), experts, shape.rows, shape.cols, tokens, shape.down, resources.stream);
            else
                g4::gpu::q4_matvec_batch(dw.p, dx.f(), dy.f(), shape.rows,
                    shape.cols, tokens, resources.stream);
        } else if (choice < 4) {
            g4::gpu::fast_q4_matvec_variant(dw.p, dx.f(), dy.f(), shape.rows,
                shape.cols, batch, shape.expert ? static_cast<const int32_t*>(di.p) : nullptr,
                experts, shape.cols, group, variants[choice - 1], resources.stream);
        } else {
            const auto* ids = shape.expert ? static_cast<const int32_t*>(di.p) : nullptr;
            if (choice == 4)
                g4::gpu::fast_q4_fdot2_matvec(dw.p, dx.f(), dy.f(), shape.rows, shape.cols,
                    batch, ids, experts, shape.cols, group, true, ws.p, ws_bytes, resources.stream);
            else
                g4::gpu::fast_q4_fdot2_prepared(dw.p, dx.f(), dy.f(), shape.rows, shape.cols,
                    batch, ids, experts, shape.cols, group, true, ws.p, ws_bytes, resources.stream);
        }
    };
    std::vector<float> baseline(size_t(batch) * shape.rows), output(baseline.size());
    std::array<double, 6> cpu_max_abs{}, wave32_max_abs{};
    for (int choice : choices) {
        launch(choice); check(hipStreamSynchronize(resources.stream));
        check(hipMemcpy(output.data(), dy.p, output.size() * 4, hipMemcpyDeviceToHost));
        cpu_max_abs[choice] = f.verify(output, true);
        if (choice == 0) baseline = output;
        else {
            for (size_t i = 0; i < output.size(); ++i) {
                const double error = std::abs(double(output[i]) - baseline[i]);
                wave32_max_abs[choice] = std::max(wave32_max_abs[choice], error);
                if (!std::isfinite(output[i]) ||
                    error > 1e-3)
                    throw std::runtime_error("full output wave32 comparison failed before timing");
            }
        }
        if (!direct) {
            check(hipStreamBeginCapture(resources.stream, hipStreamCaptureModeThreadLocal));
            launch(choice);
            check(hipStreamEndCapture(resources.stream, &resources.graph[choice]));
            check(hipGraphInstantiate(&resources.exec[choice], resources.graph[choice], nullptr, nullptr, 0));
        }
    }
    int fallback_count = 0;
    if (dot) {
        const int groups = (batch - 1) / group + 1;
        std::vector<uint32_t> flags(groups);
        check(hipMemcpy(flags.data(), static_cast<unsigned char*>(ws.p) +
            size_t(groups) * shape.cols * 4, groups * 4, hipMemcpyDeviceToHost));
        fallback_count = std::count_if(flags.begin(), flags.end(), [](uint32_t flag) {return flag != 0;});
        expect(fallback_count == 0, "fdot2 benchmark fell back instead of testing dot2");
    }
    const auto enqueue = [&](int choice) {
        if (direct) launch(choice);
        else check(hipGraphLaunch(resources.exec[choice], resources.stream));
    };
    // Sustain work across every candidate before the first trial. The minimum
    // iteration count alone can be just a few milliseconds for tiny shapes.
    check(hipEventRecord(resources.start, resources.stream));
    int warmed = 0;
    float warm_elapsed = 0;
    do {
        for (int choice : choices)
            for (int i = 0; i < 100; ++i) enqueue(choice);
        warmed += 100;
        check(hipEventRecord(resources.stop, resources.stream));
        check(hipEventSynchronize(resources.stop));
        check(hipEventElapsedTime(&warm_elapsed, resources.start, resources.stop));
    } while (warmed < warmup || warm_elapsed < warmup_ms);
    std::array<std::array<double, 5>, 6> samples{};
    // Alternate trial order to reduce bias from drift. No correctness work or
    // allocation in the timed interval; all candidates share one executable.
    for (int trial = 0; trial < 5; ++trial) {
        for (size_t index = 0; index < choices.size(); ++index) {
            const int choice = choices[(index + trial) % choices.size()];
            check(hipEventRecord(resources.start, resources.stream));
            for (int i = 0; i < iterations; ++i) enqueue(choice);
            check(hipEventRecord(resources.stop, resources.stream));
            check(hipEventSynchronize(resources.stop));
            float elapsed = 0;
            check(hipEventElapsedTime(&elapsed, resources.start, resources.stop));
            expect(std::isfinite(elapsed) && elapsed > 0, "invalid event timing");
            samples[choice][trial] = double(elapsed) / iterations;
        }
    }
    auto ref_sorted = samples[0]; std::sort(ref_sorted.begin(), ref_sorted.end());
    auto packed_sorted = samples[1]; std::sort(packed_sorted.begin(), packed_sorted.end());
    for (int choice : choices) {
        auto sorted = samples[choice]; std::sort(sorted.begin(), sorted.end());
        const int rows_per_wave = choice == 2 ? 2 : choice == 3 ? 4 : 1;
        const size_t blocks = ((size_t(shape.rows) + rows_per_wave * 4 - 1) /
                               (rows_per_wave * 4)) * batch;
        const size_t weight_bytes = size_t(shape.rows) * (shape.cols / 32) * 18 *
                                    (shape.expert ? batch : 1);
        std::cout << std::setprecision(12)
            << "{\"kind\":\"synthetic_q4_gemv\",\"model_speed_claim\":false,\"shape\":\""
            << shape.name << "\",\"rows\":" << shape.rows << ",\"cols\":" << shape.cols
            << ",\"tokens\":" << tokens << ",\"batch\":" << batch
            << ",\"group_size\":" << group << ",\"input_stride\":" << shape.cols
            << ",\"backend\":\"" << name(choice)
            << "\",\"mode\":\"" << (direct ? "direct" : "graph")
            << "\",\"gfx_target\":\"" << props.gcnArchName
            << "\",\"iterations\":" << iterations << ",\"trials\":5,\"median_ms\":" << sorted[2]
            << ",\"warmup_iterations_per_backend\":" << warmed
            << ",\"warmup_group_elapsed_ms\":" << warm_elapsed
            << ",\"speedup_over_wave32\":" << ref_sorted[2] / sorted[2]
            << ",\"speedup_over_packed4\":" << packed_sorted[2] / sorted[2]
            << ",\"sample_max_over_min\":" << sorted[4] / sorted[0]
            << ",\"first_over_last_sample\":" << samples[choice][0] / samples[choice][4]
            << ",\"workgroups\":" << blocks << ",\"compute_units\":" << props.multiProcessorCount
            << ",\"logical_weight_bytes\":" << weight_bytes
            << ",\"logical_weight_GBps\":" << weight_bytes / (sorted[2] * 1e6)
            << ",\"bandwidth_basis\":\"logical_weights_not_measured_dram\""
            << ",\"cache_policy\":\"repeated_same_weights_cache_reuse_possible\""
            << ",\"exact_half_weight_fixture\":" << (dot ? "true" : "false")
            << ",\"fdot2_fallback_groups\":" << fallback_count
            << ",\"includes_activation_prepare\":" << (choice == 4 ? "true" : "false")
            << ",\"cpu_reference\":\"PASS_SUBSET\",\"wave32_reference\":\""
            << (choice ? "PASS_FULL" : "SELF_BASELINE") << "\""
            << ",\"cpu_max_abs_error\":" << cpu_max_abs[choice]
            << ",\"wave32_max_abs_error\":" << wave32_max_abs[choice]
            << ",\"max_abs_tolerance\":0.001,\"timing\":\"hip_gpu_events\",\"samples_ms\":[";
        for (int trial = 0; trial < 5; ++trial)
            std::cout << (trial ? "," : "") << samples[choice][trial];
        std::cout << "]}\n" << std::flush;
    }
}

void bench_fusion(const char* label, std::array<int, 3> rows, int count, bool activation,
                    int batch, int iterations, int warmup, int warmup_ms, bool direct) {
    constexpr int cols = 2816;
    const int total = rows[0] + rows[1] + (count == 3 ? rows[2] : 0);
    Fixture f(total, cols, batch, 1, 1, cols);
    for (float& value : f.x) value *= 0.25f;
    Buffer dw(f.w.size()), dx(f.x.size() * 4), dy(size_t(total) * batch * 4);
    check(hipMemcpy(dw.p, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    std::array<g4::gpu::FastQ4Projection, 3> plan{};
    size_t wb = 0, out_offset = 0;
    for (int p = 0; p < count; ++p) {
        plan[p] = {static_cast<unsigned char*>(dw.p) + wb, dy.f() + out_offset, rows[p]};
        wb += size_t(rows[p]) * (cols / 32) * 18;
        out_offset += size_t(rows[p]) * batch;
    }
    Capture res;
    const auto launch = [&](int mode) {
        if (!mode) {
            for (int p = 0; p < count; ++p)
                g4::gpu::fast_q4_matvec(plan[p].weights, dx.f(), plan[p].output,
                    rows[p], cols, batch, nullptr, 1, cols, 1, res.stream);
            if (activation)
                g4::gpu::gelu_gate(plan[0].output, plan[1].output, plan[0].output,
                    size_t(rows[0]) * batch, res.stream);
        } else if (activation)
            g4::gpu::fast_q4_gate_up(plan[0].weights, plan[1].weights, dx.f(), dy.f(),
                rows[0], cols, batch, cols, res.stream);
        else g4::gpu::fast_q4_multi_project(plan.data(), count, dx.f(), cols, batch, cols, res.stream);
    };
    const size_t output_elements = size_t(activation ? rows[0] : total) * batch;
    std::vector<float> baseline(output_elements), got(output_elements);
    double cpu_max = 0, gpu_max = 0;
    for (int mode = 0; mode < 2; ++mode) {
        launch(mode); check(hipStreamSynchronize(res.stream));
        check(hipMemcpy(got.data(), dy.p, got.size() * 4, hipMemcpyDeviceToHost));
        if (!mode) baseline = got;
        for (size_t i = 0; i < got.size(); ++i) {
            const double error = std::abs(double(got[i]) - baseline[i]);
            gpu_max = std::max(gpu_max, error);
            expect(std::isfinite(got[i]) && error <= 1e-3, "fusion full baseline comparison");
        }
        int source_row = 0; size_t output = 0;
        for (int p = 0; p < (activation ? 1 : count); ++p) {
            const std::array<int, 7> sample{0, 1, rows[p] / 7, rows[p] / 3, rows[p] / 2, rows[p] - 2, rows[p] - 1};
            for (int b = 0; b < batch; ++b)
                for (int r : sample) {
                    double ref = f.reference(b, source_row + r);
                    if (activation) {
                        const float a = float(ref), u = float(f.reference(b, rows[0] + r));
                        ref = 0.5f * a * (1 + std::tanh(0.7978845608028654f *
                            (a + 0.044715f * a * a * a))) * u;
                    }
                    const double error = std::abs(got[output + size_t(b) * rows[p] + r] - ref);
                    cpu_max = std::max(cpu_max, error);
                    expect(error <= 1e-3, "fusion CPU subset reference");
                }
            source_row += rows[p]; output += size_t(rows[p]) * batch;
        }
        if (!direct) {
            check(hipStreamBeginCapture(res.stream, hipStreamCaptureModeThreadLocal));
            launch(mode);
            check(hipStreamEndCapture(res.stream, &res.graph[mode]));
            check(hipGraphInstantiate(&res.exec[mode], res.graph[mode], nullptr, nullptr, 0));
        }
    }
    const auto enqueue = [&](int mode) {
        if (direct) launch(mode); else check(hipGraphLaunch(res.exec[mode], res.stream));
    };
    int warmed = 0; float elapsed = 0;
    check(hipEventRecord(res.start, res.stream));
    do {
        for (int mode = 0; mode < 2; ++mode)
            for (int i = 0; i < 100; ++i) enqueue(mode);
        warmed += 100;
        check(hipEventRecord(res.stop, res.stream)); check(hipEventSynchronize(res.stop));
        check(hipEventElapsedTime(&elapsed, res.start, res.stop));
    } while (warmed < warmup || elapsed < warmup_ms);
    std::array<std::array<double, 5>, 2> samples{};
    for (int trial = 0; trial < 5; ++trial)
        for (int order = 0; order < 2; ++order) {
            const int mode = (trial + order) % 2;
            check(hipEventRecord(res.start, res.stream));
            for (int i = 0; i < iterations; ++i) enqueue(mode);
            check(hipEventRecord(res.stop, res.stream)); check(hipEventSynchronize(res.stop));
            float ms = 0; check(hipEventElapsedTime(&ms, res.start, res.stop));
            expect(ms > 0 && std::isfinite(ms), "fusion event timing");
            samples[mode][trial] = double(ms) / iterations;
        }
    auto base_sorted = samples[0]; std::sort(base_sorted.begin(), base_sorted.end());
    for (int mode = 0; mode < 2; ++mode) {
        auto sorted = samples[mode]; std::sort(sorted.begin(), sorted.end());
        std::cout << std::setprecision(12) << "{\"kind\":\"synthetic_q4_fusion\",\"model_speed_claim\":false,\"shape\":\""
            << label << "\",\"backend\":\"" << (mode ? "fused" : "separate_packed4")
            << "\",\"mode\":\"" << (direct ? "direct" : "graph") << "\",\"batch\":" << batch
            << ",\"cols\":" << cols << ",\"projection_count\":" << count
            << ",\"launches_per_invocation\":" << (mode ? 1 : count + int(activation))
            << ",\"iterations\":" << iterations << ",\"trials\":5,\"warmup_iterations\":" << warmed
            << ",\"median_ms\":" << sorted[2] << ",\"speedup\":" << base_sorted[2] / sorted[2]
            << ",\"sample_max_over_min\":" << sorted[4] / sorted[0]
            << ",\"cpu_subset_max_abs\":" << cpu_max << ",\"full_gpu_baseline_max_abs\":" << gpu_max
            << ",\"correctness\":\"PASS\",\"timing\":\"hip_gpu_events\",\"samples_ms\":[";
        for (int trial = 0; trial < 5; ++trial) std::cout << (trial ? "," : "") << samples[mode][trial];
        std::cout << "]}\n" << std::flush;
    }
}

void bench_layout(const Shape& shape, int tokens, int iterations, int warmup,
                    int warmup_ms, bool direct) {
    const int batch = shape.expert ? tokens * 8 : tokens;
    const int experts = shape.expert ? 128 : 1;
    const int group = shape.expert && !shape.down ? 8 : 1;
    Fixture f(shape.rows, shape.cols, batch, experts, group, shape.cols, shape.expert);
    const size_t original_bytes = f.w.size();
    const size_t repack_bytes = g4::gpu::fast_q4_repack_bytes(shape.rows, shape.cols, experts);
    const size_t repack_stride = (repack_bytes + 255) & ~size_t(255);
    // Rotate physical matrix addresses (dense) or selected IDs (experts) across
    // >128 MiB where possible. This reduces repeated-small-matrix cache bias;
    // no measured DRAM/cache-counter claim follows from this working-set model.
    const int copies = shape.expert ? 1 : int(std::max<size_t>(1, ((128ull << 20) + original_bytes - 1) / original_bytes));
    const int phases = shape.expert ? (experts + batch - 1) / batch : copies;
    Buffer dw(original_bytes * copies), dr(repack_stride * copies), dx(f.x.size() * 4),
           dy(size_t(shape.rows) * batch * 4), di(size_t(phases) * batch * 4);
    std::vector<int32_t> all_ids(size_t(phases) * batch);
    for (size_t i = 0; i < all_ids.size(); ++i) all_ids[i] = int(i % experts);
    check(hipMemcpy(dx.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(di.p, all_ids.data(), all_ids.size() * 4, hipMemcpyHostToDevice));
    for (int copy = 0; copy < copies; ++copy)
        check(hipMemcpy(static_cast<unsigned char*>(dw.p) + size_t(copy) * original_bytes,
            f.w.data(), original_bytes, hipMemcpyHostToDevice));
    Capture res;
    check(hipEventRecord(res.start, res.stream));
    for (int copy = 0; copy < copies; ++copy)
        g4::gpu::fast_q4_repack(static_cast<unsigned char*>(dw.p) + size_t(copy) * original_bytes,
            static_cast<unsigned char*>(dr.p) + size_t(copy) * repack_stride, repack_bytes,
            shape.rows, shape.cols, experts, res.stream);
    check(hipEventRecord(res.stop, res.stream)); check(hipEventSynchronize(res.stop));
    float repack_ms = 0; check(hipEventElapsedTime(&repack_ms, res.start, res.stop));
    const auto name = [](int choice) {
        return choice == 0 ? "selected_original" : choice == 1 ? "repack_split2" :
            choice == 2 ? "repack_split4" : choice == 3 ? "repack_split8" : "block32_original";
    };
    const auto launch = [&](int choice, int phase) {
        const int copy = shape.expert ? 0 : phase;
        const auto* w = static_cast<const unsigned char*>(dw.p) + size_t(copy) * original_bytes;
        const auto* packed = static_cast<const unsigned char*>(dr.p) + size_t(copy) * repack_stride;
        const auto* ids = shape.expert ? static_cast<const int32_t*>(di.p) + size_t(phase) * batch : nullptr;
        if (!choice)
            g4::gpu::fast_q4_matvec_variant(w, dx.f(), dy.f(), shape.rows, shape.cols,
                batch, ids, experts, shape.cols, group,
                shape.down ? FastQ4Variant::rows4 : FastQ4Variant::packed4, res.stream);
        else if (choice == 4)
            g4::gpu::fast_q4_block32(w, dx.f(), dy.f(), shape.rows, shape.cols,
                batch, ids, experts, shape.cols, group, res.stream);
        else
            g4::gpu::fast_q4_repacked_matvec(packed, repack_bytes, dx.f(), dy.f(),
                shape.rows, shape.cols, batch, ids, experts, shape.cols, group,
                static_cast<g4::gpu::FastQ4RepackVariant>(choice - 1), res.stream);
    };
    const size_t elements = size_t(shape.rows) * batch;
    std::vector<std::vector<float>> baseline(phases, std::vector<float>(elements));
    std::vector<float> got(elements);
    std::array<double, 5> cpu_error{}, gpu_error{};
    for (int choice = 0; choice < 5; ++choice) {
        for (int phase = 0; phase < phases; ++phase) {
            launch(choice, phase); check(hipStreamSynchronize(res.stream));
            check(hipMemcpy(got.data(), dy.p, elements * 4, hipMemcpyDeviceToHost));
            if (shape.expert)
                std::copy_n(all_ids.begin() + size_t(phase) * batch, batch, f.ids.begin());
            cpu_error[choice] = std::max(cpu_error[choice], f.verify(got, true));
            if (!choice) baseline[phase] = got;
            else for (size_t i = 0; i < elements; ++i) {
                const double error = std::abs(double(got[i]) - baseline[phase][i]);
                gpu_error[choice] = std::max(gpu_error[choice], error);
                expect(std::isfinite(got[i]) && error <= 1e-3, "layout full baseline comparison");
            }
        }
        if (!direct) {
            check(hipStreamBeginCapture(res.stream, hipStreamCaptureModeThreadLocal));
            for (int phase = 0; phase < phases; ++phase) launch(choice, phase);
            check(hipStreamEndCapture(res.stream, &res.graph[choice]));
            check(hipGraphInstantiate(&res.exec[choice], res.graph[choice], nullptr, nullptr, 0));
        }
    }
    const auto enqueue = [&](int choice) {
        if (direct) for (int phase = 0; phase < phases; ++phase) launch(choice, phase);
        else check(hipGraphLaunch(res.exec[choice], res.stream));
    };
    int warmed = 0; float elapsed = 0;
    check(hipEventRecord(res.start, res.stream));
    do {
        for (int choice = 0; choice < 5; ++choice) enqueue(choice);
        warmed += phases;
        check(hipEventRecord(res.stop, res.stream)); check(hipEventSynchronize(res.stop));
        check(hipEventElapsedTime(&elapsed, res.start, res.stop));
    } while (warmed < warmup || elapsed < warmup_ms);
    std::array<std::array<double, 5>, 5> samples{};
    for (int trial = 0; trial < 5; ++trial)
        for (int order = 0; order < 5; ++order) {
            const int choice = (trial + order) % 5;
            check(hipEventRecord(res.start, res.stream));
            for (int i = 0; i < iterations; ++i) enqueue(choice);
            check(hipEventRecord(res.stop, res.stream)); check(hipEventSynchronize(res.stop));
            float ms = 0; check(hipEventElapsedTime(&ms, res.start, res.stop));
            expect(ms > 0 && std::isfinite(ms), "layout event timing");
            samples[choice][trial] = double(ms) / iterations / phases;
        }
    auto base = samples[0]; std::sort(base.begin(), base.end());
    for (int choice = 0; choice < 5; ++choice) {
        auto sorted = samples[choice]; std::sort(sorted.begin(), sorted.end());
        std::cout << std::setprecision(12) << "{\"kind\":\"synthetic_q4_layout\",\"model_speed_claim\":false,\"shape\":\""
            << shape.name << "\",\"backend\":\"" << name(choice) << "\",\"mode\":\""
            << (direct ? "direct" : "graph") << "\",\"rows\":" << shape.rows
            << ",\"cols\":" << shape.cols << ",\"tokens\":" << tokens << ",\"batch\":" << batch
            << ",\"trials\":5,\"iterations_per_phase\":" << iterations
            << ",\"rotating_phases\":" << phases << ",\"warmup_invocations\":" << warmed
            << ",\"physical_original_weight_working_set\":" << original_bytes * copies
            << ",\"original_tensor_bytes\":" << original_bytes << ",\"repacked_tensor_bytes\":" << repack_bytes
            << ",\"one_time_repack_gpu_ms_all_copies\":" << repack_ms
            << ",\"median_ms\":" << sorted[2] << ",\"speedup_over_selected_original\":" << base[2] / sorted[2]
            << ",\"sample_max_over_min\":" << sorted[4] / sorted[0]
            << ",\"cpu_subset_max_abs\":" << cpu_error[choice]
            << ",\"full_gpu_baseline_max_abs\":" << gpu_error[choice]
            << ",\"correctness\":\"PASS\",\"timing\":\"hip_gpu_events\",\"bandwidth_counters\":\"NOT_RUN\",\"samples_ms\":[";
        for (int i = 0; i < 5; ++i) std::cout << (i ? "," : "") << samples[choice][i];
        std::cout << "]}\n" << std::flush;
    }
}

void bench_launch256(const char* name, std::array<int, 3> rows, int count, int cols, bool timed = true) {
    const int total = rows[0] + (count > 1 ? rows[1] : 0) + (count > 2 ? rows[2] : 0);
    Fixture f(total, cols, 1);
    const size_t bytes = f.w.size();
    const int copies = timed ? int(std::max<size_t>(2, ((256ull << 20) + bytes - 1) / bytes)) : 1;
    Buffer w(bytes * copies), x(cols * 4), y((total + 2) * 4);
    check(hipMemcpy(x.p, f.x.data(), cols * 4, hipMemcpyHostToDevice));
    for (int i = 0; i < copies; ++i)
        check(hipMemcpy(static_cast<unsigned char*>(w.p) + bytes * i, f.w.data(), bytes, hipMemcpyHostToDevice));
    Capture res;
    const auto launch = [&](int mode, int phase) {
        const auto* weights = static_cast<const unsigned char*>(w.p) + bytes * phase;
        if (count == 1) {
            if (mode) g4::gpu::fast_q4_matvec_256(weights, x.f(), y.f() + 1, total, cols,
                1, nullptr, 1, 0, 1, res.stream);
            else g4::gpu::fast_q4_matvec_variant(weights, x.f(), y.f() + 1, total, cols,
                1, nullptr, 1, 0, 1, FastQ4Variant::packed4, res.stream);
        } else {
            g4::gpu::FastQ4Projection p[3]{};
            int offset = 0;
            for (int i = 0; i < count; ++i) {
                p[i] = {weights + size_t(offset) * (cols / 32) * 18, y.f() + 1 + offset, rows[i]};
                offset += rows[i];
            }
            if (mode) g4::gpu::fast_q4_multi_project_256(p, count, x.f(), cols, 1, 0, res.stream);
            else g4::gpu::fast_q4_multi_project(p, count, x.f(), cols, 1, 0, res.stream);
        }
    };
    std::vector<float> baseline(total + 2, -12345.25f), got(total + 2);
    check(hipMemcpy(y.p, baseline.data(), baseline.size() * 4, hipMemcpyHostToDevice));
    launch(0, 0); check(hipStreamSynchronize(res.stream));
    check(hipMemcpy(baseline.data(), y.p, baseline.size() * 4, hipMemcpyDeviceToHost));
    const double cpu_error = f.verify(std::vector<float>(baseline.begin() + 1, baseline.end() - 1), true);
    for (int phase = 0; phase < copies; ++phase) {
        launch(1, phase); check(hipStreamSynchronize(res.stream));
        check(hipMemcpy(got.data(), y.p, got.size() * 4, hipMemcpyDeviceToHost));
        expect(std::memcmp(baseline.data(), got.data(), got.size() * 4) == 0,
            "launch256 all-output bitwise comparison");
        expect(got.front() == -12345.25f && got.back() == -12345.25f, "launch256 projection guards");
    }
    std::cout << "launch256_correctness=PASS shape=" << name << " all_outputs_bitwise=PASS cpu_subset_max_abs="
        << cpu_error << '\n' << std::flush;
    if (!timed) return;
    for (int mode = 0; mode < 2; ++mode) {
        check(hipStreamBeginCapture(res.stream, hipStreamCaptureModeThreadLocal));
        for (int phase = 0; phase < copies; ++phase) launch(mode, phase);
        check(hipStreamEndCapture(res.stream, &res.graph[mode]));
        check(hipGraphInstantiate(&res.exec[mode], res.graph[mode], nullptr, nullptr, 0));
    }
    float elapsed = 0; int warm = 0;
    check(hipEventRecord(res.start, res.stream));
    do {
        for (int mode = 0; mode < 2; ++mode) check(hipGraphLaunch(res.exec[mode], res.stream));
        warm += copies; check(hipEventRecord(res.stop, res.stream)); check(hipEventSynchronize(res.stop));
        check(hipEventElapsedTime(&elapsed, res.start, res.stop));
    } while (warm < 500 || elapsed < 100);
    std::array<std::array<double, 5>, 2> samples{};
    for (int trial = 0; trial < 5; ++trial)
        for (int order = 0; order < 2; ++order) {
            const int mode = (trial + order) % 2;
            check(hipEventRecord(res.start, res.stream));
            for (int i = 0; i < 30; ++i) check(hipGraphLaunch(res.exec[mode], res.stream));
            check(hipEventRecord(res.stop, res.stream)); check(hipEventSynchronize(res.stop));
            float ms = 0; check(hipEventElapsedTime(&ms, res.start, res.stop));
            samples[mode][trial] = double(ms) / 30 / copies;
        }
    auto base = samples[0]; std::sort(base.begin(), base.end());
    for (int mode = 0; mode < 2; ++mode) {
        auto sorted = samples[mode]; std::sort(sorted.begin(), sorted.end());
        std::cout << std::setprecision(12) << "{\"kind\":\"synthetic_q4_launch256\",\"shape\":\"" << name
            << "\",\"backend\":\"" << (mode ? "packed4_256threads" : "packed4_128threads")
            << "\",\"rows\":[" << rows[0] << ',' << rows[1] << ',' << rows[2] << "],\"cols\":" << cols
            << ",\"copies\":" << copies << ",\"physical_weight_working_set_bytes\":" << bytes * copies
            << ",\"iterations_per_copy\":30,\"trials\":5,\"warmup_invocations\":" << warm
            << ",\"median_ms\":" << sorted[2] << ",\"speedup\":" << base[2] / sorted[2]
            << ",\"sample_max_over_min\":" << sorted[4] / sorted[0] << ",\"cpu_subset_max_abs\":" << cpu_error
            << ",\"all_outputs_bitwise\":\"PASS\",\"timing\":\"hip_gpu_events_graph\""
            << ",\"cache_policy\":\"physical_weight_rotation_min256MiB\",\"hardware_counters\":\"NOT_RUN\""
            << ",\"model_speed_claim\":false,\"samples_ms\":[";
        for (int i = 0; i < 5; ++i) std::cout << (i ? "," : "") << samples[mode][i];
        std::cout << "]}\n" << std::flush;
    }
}
void bench_c4(const char* name, std::array<int,3> rows, int count, int cols,
              bool activation=false, int batch=4) {
    const int total=rows[0]+rows[1]+rows[2];
    Fixture f(total,cols,batch,1,1,cols);
    if(activation)for(auto& v:f.x)v*=0.25f;
    const size_t bytes=f.w.size();
    const int copies=int(((256ull<<20)+bytes-1)/bytes);
    const size_t elements=size_t(activation?rows[0]:total)*batch;
    Buffer w(bytes*copies),x(f.x.size()*4),y((size_t(total)*batch+2)*4);
    for(int phase=0;phase<copies;++phase)
        check(hipMemcpy(static_cast<unsigned char*>(w.p)+bytes*phase,
                        f.w.data(),bytes,hipMemcpyHostToDevice));
    check(hipMemcpy(x.p,f.x.data(),f.x.size()*4,hipMemcpyHostToDevice));
    Capture res;
    const auto launch=[&](int mode,int phase){
        auto* weights=static_cast<unsigned char*>(w.p)+bytes*phase;
        if(count==1){
            if(mode)g4::gpu::fast_q4_matvec(weights,x.f(),y.f()+1,rows[0],cols,
                batch,nullptr,1,cols,1,res.stream);
            else g4::gpu::detail::fast_q4_matvec_c4_reference(weights,x.f(),y.f()+1,
                rows[0],cols,batch,cols,res.stream);
        }else if(activation){
            auto* up=weights+size_t(rows[0])*(cols/32)*18;
            if(mode)g4::gpu::fast_q4_gate_up(weights,up,x.f(),y.f()+1,
                rows[0],cols,batch,cols,res.stream);
            else g4::gpu::detail::fast_q4_gate_up_c4_reference(weights,up,x.f(),y.f()+1,
                rows[0],cols,batch,cols,res.stream);
        }else{
            std::array<g4::gpu::FastQ4Projection,3> p{};
            size_t wb=0,out=1;
            for(int i=0;i<count;++i){
                p[i]={weights+wb,y.f()+out,rows[i]};
                wb+=size_t(rows[i])*(cols/32)*18;out+=size_t(rows[i])*batch;
            }
            if(mode)g4::gpu::fast_q4_multi_project(p.data(),count,x.f(),cols,batch,cols,res.stream);
            else g4::gpu::detail::fast_q4_multi_project_c4_reference(p.data(),count,
                x.f(),cols,batch,cols,res.stream);
        }
    };
    std::vector<float> base(size_t(total)*batch+2,-12345.25f),got(base.size());
    check(hipMemcpy(y.p,base.data(),base.size()*4,hipMemcpyHostToDevice));
    launch(0,0);check(hipStreamSynchronize(res.stream));
    check(hipMemcpy(base.data(),y.p,base.size()*4,hipMemcpyDeviceToHost));
    double cpu_error=0;
    int source_row=0;size_t output=1;
    for(int p=0;p<(activation?1:count);++p){
        const std::array<int,7> sample{0,1,rows[p]/7,rows[p]/3,rows[p]/2,rows[p]-2,rows[p]-1};
        for(int b=0;b<batch;++b)for(int r:sample){
            double ref=f.reference(b,source_row+r);
            if(activation){
                const float a=float(ref),u=float(f.reference(b,rows[0]+r));
                ref=0.5f*a*(1+std::tanh(0.7978845608028654f*(a+0.044715f*a*a*a)))*u;
            }
            double err=std::abs(base[output+size_t(b)*rows[p]+r]-ref);
            expect(std::isfinite(ref)&&err<=1e-3,"C4 benchmark CPU subset");
            cpu_error=std::max(cpu_error,err);
        }
        source_row+=rows[p];output+=size_t(rows[p])*batch;
    }
    for(int phase=0;phase<copies;++phase){
        std::fill(got.begin(),got.end(),-12345.25f);
        check(hipMemcpy(y.p,got.data(),got.size()*4,hipMemcpyHostToDevice));
        launch(1,phase);check(hipStreamSynchronize(res.stream));
        check(hipMemcpy(got.data(),y.p,got.size()*4,hipMemcpyDeviceToHost));
        expect(std::memcmp(base.data(),got.data(),base.size()*4)==0,"C4 benchmark all-output bits");
        expect(got.front()==-12345.25f&&got[elements+1]==-12345.25f,"C4 benchmark guards");
    }
    std::cout<<"c4_shape_correctness=PASS shape="<<name<<" batch="<<batch
             <<" all_outputs_bitwise=PASS cpu_subset_max_abs="<<cpu_error<<'\n'<<std::flush;
    for(int mode=0;mode<2;++mode){
        check(hipStreamBeginCapture(res.stream,hipStreamCaptureModeThreadLocal));
        for(int phase=0;phase<copies;++phase)launch(mode,phase);
        check(hipStreamEndCapture(res.stream,&res.graph[mode]));
        check(hipGraphInstantiate(&res.exec[mode],res.graph[mode],nullptr,nullptr,0));
    }
    float elapsed=0;int warm=0;
    check(hipEventRecord(res.start,res.stream));
    do{
        for(int mode=0;mode<2;++mode)check(hipGraphLaunch(res.exec[mode],res.stream));
        ++warm;check(hipEventRecord(res.stop,res.stream));check(hipEventSynchronize(res.stop));
        check(hipEventElapsedTime(&elapsed,res.start,res.stop));
    }while(elapsed<20);
    constexpr int iterations=5;
    std::array<std::array<double,5>,2> samples{};
    for(int trial=0;trial<5;++trial)for(int order=0;order<2;++order){
        const int mode=(trial+order)%2;
        check(hipEventRecord(res.start,res.stream));
        for(int i=0;i<iterations;++i)check(hipGraphLaunch(res.exec[mode],res.stream));
        check(hipEventRecord(res.stop,res.stream));check(hipEventSynchronize(res.stop));
        float ms=0;check(hipEventElapsedTime(&ms,res.start,res.stop));
        expect(std::isfinite(ms)&&ms>0,"C4 event timing");
        samples[mode][trial]=double(ms)/iterations/copies;
    }
    auto baseline=samples[0];std::sort(baseline.begin(),baseline.end());
    for(int mode=0;mode<2;++mode){
        auto sorted=samples[mode];std::sort(sorted.begin(),sorted.end());
        std::cout<<std::setprecision(12)<<"{\"kind\":\"synthetic_q4_c4\",\"shape\":\""<<name
            <<"\",\"backend\":\""<<(mode?"c4_candidate":"pre_c4_batch_grid")
            <<"\",\"batch\":"<<batch<<",\"rows\":["<<rows[0]<<','<<rows[1]<<','<<rows[2]
            <<"],\"cols\":"<<cols<<",\"copies\":"<<copies
            <<",\"physical_weight_working_set_bytes\":"<<bytes*copies
            <<",\"trials\":5,\"iterations_per_copy\":"<<iterations
            <<",\"warmup_graph_pairs\":"<<warm<<",\"median_ms\":"<<sorted[2]
            <<",\"speedup\":"<<baseline[2]/sorted[2]
            <<",\"sample_max_over_min\":"<<sorted[4]/sorted[0]
            <<",\"all_outputs_bitwise\":\"PASS\",\"cpu_subset_max_abs\":"<<cpu_error
            <<",\"cache_policy\":\"physical_weight_rotation_min256MiB\""
            <<",\"timing\":\"hip_gpu_events_graph\",\"hardware_counters\":\"NOT_RUN\""
            <<",\"model_speed_claim\":false,\"samples_ms\":[";
        for(int i=0;i<5;++i)std::cout<<(i?",":"")<<samples[mode][i];
        std::cout<<"]}\n"<<std::flush;
    }
}

void c4_bench_suite() {
    hipDeviceProp_t props{};int device=0;
    check(hipGetDevice(&device));check(hipGetDeviceProperties(&props,device));
    expect(props.warpSize==32,"requires wave32");
    c4_tests();
    bench_c4("outputhead",{262144,0,0},1,2816);
    bench_c4("projection4096",{4096,0,0},1,2816);
    bench_c4("attention_out",{2816,0,0},1,4096);
    bench_c4("shared_down",{2816,0,0},1,2112);
    bench_c4("local_qkv",{4096,2048,2048},3,2816);
    bench_c4("global_qk",{8192,1024,0},2,2816);
    bench_c4("shared_gate_up",{2112,2112,0},2,2816,true);
    for(int b:{1,2}){
        bench_c4("projection4096",{4096,0,0},1,2816,false,b);
        bench_c4("local_qkv",{4096,2048,2048},3,2816,false,b);
        bench_c4("shared_gate_up",{2112,2112,0},2,2816,true,b);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--c4-reuse") == 0) {
            c4_bench_suite(); return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--launch256") == 0) {
            hipDeviceProp_t props{}; int device = 0;
            check(hipGetDevice(&device)); check(hipGetDeviceProperties(&props, device));
            expect(props.warpSize == 32, "requires wave32");
            launch256_edge_test();
            bench_launch256("partial_qkv", {19, 7, 13}, 3, 96, false);
            bench_launch256("outputhead", {262144, 0, 0}, 1, 2816);
            bench_launch256("local_qkv", {4096, 2048, 2048}, 3, 2816);
            bench_launch256("attention_out", {2816, 0, 0}, 1, 4096);
            return 0;
        }
        std::string shape_filter = "all", variant = "packed4";
        int iterations = 30, tokens = 1, warmup = 500, warmup_ms = 100;
        bool direct = false, fusion = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help") {
                std::cout << "Usage: fast_linear_bench [--shape NAME|small|all] [--tokens 1|2|4] "
                    "[--variant packed4|rows2|rows4|all|fdot2|repack] [--iterations N] "
                    "[--warmup N] [--warmup-ms N] [--direct] [--fusion] | --c4-reuse\n";
                return 0;
            }
            if (arg == "--direct") { direct = true; continue; }
            if (arg == "--fusion") { fusion = true; continue; }
            if (++i == argc) throw std::invalid_argument("missing option value");
            if (arg == "--shape") shape_filter = argv[i];
            else if (arg == "--variant") variant = argv[i];
            else if (arg == "--iterations" || arg == "--tokens" ||
                     arg == "--warmup" || arg == "--warmup-ms") {
                const std::string value = argv[i];
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                    throw std::invalid_argument("expected positive integer");
                const int n = std::stoi(value);
                if (n <= 0 || n > 100000) throw std::invalid_argument("integer out of range");
                if (arg == "--iterations") iterations = n;
                else if (arg == "--warmup") warmup = n;
                else if (arg == "--warmup-ms") warmup_ms = n;
                else tokens = n;
            } else throw std::invalid_argument("unknown option");
        }
        expect(tokens == 1 || tokens == 2 || tokens == 4, "tokens must be 1, 2 or 4");
        expect(variant == "all" || variant == "packed4" || variant == "rows2" || variant == "rows4" || variant == "fdot2" || variant == "repack",
               "unknown variant");
        const Shape shapes[]{
            {"outputhead", 262144, 2816, false, false},
            {"projection4096", 4096, 2816, false, false},
            {"projection8192", 8192, 2816, false, false},
            {"key2048", 2048, 2816, false, false},
            {"key1024", 1024, 2816, false, false},
            {"attention_out", 2816, 4096, false, false},
            {"global_out", 2816, 8192, false, false},
            {"shared_up", 2112, 2816, false, false},
            {"shared_down", 2816, 2112, false, false},
            {"expert_gate_up", 1408, 2816, true, false},
            {"expert_down", 2816, 704, true, true}};
        bool found = false;
        const auto selected = [&](const Shape& s) {
            return shape_filter == "all" || shape_filter == s.name ||
                   (shape_filter == "small" && s.rows < 262144);
        };
        for (const auto& s : shapes) found |= selected(s);
        expect(found, "unknown shape");
        hipDeviceProp_t props{}; int device = 0;
        check(hipGetDevice(&device)); check(hipGetDeviceProperties(&props, device));
        expect(props.warpSize == 32, "requires wave32 device");
        g4::gpu::set_linear_backend(g4::gpu::LinearBackend::wave32);
        if (fusion) {
            bench_fusion("local_qkv", {4096, 2048, 2048}, 3, false,
                tokens, iterations, warmup, warmup_ms, direct);
            bench_fusion("global_qk", {8192, 1024, 0}, 2, false,
                tokens, iterations, warmup, warmup_ms, direct);
            bench_fusion("dense_gate_up_pair", {2112, 2112, 0}, 2, false,
                tokens, iterations, warmup, warmup_ms, direct);
            bench_fusion("dense_gate_up_gelu", {2112, 2112, 0}, 2, true,
                tokens, iterations, warmup, warmup_ms, direct);
            return 0;
        }
        for (const auto& s : shapes)
            if (selected(s)) {
                if (variant == "repack") bench_layout(s, tokens, iterations, warmup, warmup_ms, direct);
                else bench(s, tokens, iterations, warmup, warmup_ms, direct, variant, props);
            }
    } catch (const std::exception& e) {
        std::cerr << "fast_linear_bench: " << e.what() << '\n'; return 1;
    }
}
