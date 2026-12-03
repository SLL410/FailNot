#include "g4/decode_wmma.hpp"
#include "g4/fast_linear.hpp"
#include "g4/fast_misc.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace g4::gpu;
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void require(bool b, const char* s) { if (!b) throw std::runtime_error(s); }
struct Device {
    void* p = nullptr;
    explicit Device(size_t bytes) { check(hipMalloc(&p, bytes)); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& o) noexcept : p(o.p) { o.p = nullptr; }
    Device& operator=(Device&& o) noexcept {
        if (this != &o) { if (p) (void)hipFree(p); p = o.p; o.p = nullptr; }
        return *this;
    }
    template<class T> T* as() const { return static_cast<T*>(p); }
};
__global__ void ref_gelu(const float* x, float* y, int hidden) {
    const int i = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    if (i < hidden) {
        const float a = x[size_t(b) * hidden * 2 + i];
        y[size_t(b) * hidden + i] = 0.5f * a * (1 + tanhf(0.7978845608028654f *
            (a + 0.044715f * a * a * a))) * x[size_t(b) * hidden * 2 + hidden + i];
    }
}
__global__ void ref_reduce_scaled_rows(const float* x, const float* scales, const int32_t* ids,
                                       const float* route, float* y, int rows, int experts) {
    #pragma clang fp contract(off)
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int id = ids[e];
        const float scaled = id >= 0 && id < experts ? x[size_t(e) * rows + row] * scales[id] : NAN;
        sum = __builtin_fmaf(route[e], scaled, sum);
    }
    y[row] = sum;
}
struct Shape { int rows, cols, experts, selected; bool gate; };
struct Fixture {
    Shape s;
    std::vector<unsigned char> w;
    std::vector<float> scale;
    Device weights, device_scale;
    hipStream_t stream = nullptr;
    explicit Fixture(Shape shape)
        : s(shape), w(size_t(s.experts) * s.rows * (s.gate ? 2 : 1) * (s.cols / 32) * 18),
          scale(s.experts), weights(w.size()), device_scale(scale.size() * 4) {
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        std::mt19937 gen(1937 + s.rows + s.cols);
        std::uniform_real_distribution<float> val(-1.f, 1.f);
        for (size_t b = 0; b < w.size(); b += 18) {
            const __half h = __float2half(val(gen) * .031f);
            uint16_t bits; std::memcpy(&bits, &h, 2);
            w[b] = bits & 255; w[b + 1] = bits >> 8;
            for (int i = 0; i < 16; ++i) w[b + 2 + i] = gen() & 255;
        }
        for (int e = 0; e < s.experts; ++e) scale[e] = (e & 1 ? -1.f : 1.f) * (.5f + .03125f * e);
        check(hipMemcpy(weights.p, w.data(), w.size(), hipMemcpyHostToDevice));
        check(hipMemcpy(device_scale.p, scale.data(), scale.size() * 4, hipMemcpyHostToDevice));
    }
    ~Fixture() { if (stream) { (void)hipStreamSynchronize(stream); (void)hipStreamDestroy(stream); } }
};
void host_cases() {
    alignas(4) unsigned char w[36]{};
    float x = 0.f, scale = 1.f, route = 1.f, out = 0.f;
    int32_t id = 0;
    auto rejects = [](auto fn) {
        bool rejected = false;
        try { fn(); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "expert batch outside 1..4 was accepted");
    };
    for (int batch : {-1, 0, 5}) {
        rejects([&] { decode_q4_expert_gate_up_batch(w, &x, &id, &out, 1, 1, 1, 32, batch); });
        rejects([&] { decode_q4_expert_down_reduce_batch(w, &x, &id, &scale, &route, &out, 1, 1, 32, 4, batch); });
    }
    std::cout << "PASS expert batch argument bounds (host-only)\n";
}
void batch_case(Shape s, int batch, int tile = 4) {
    require(s.gate || s.selected == 8, "down batch requires eight selections");
    Fixture f(s);
    const size_t input_stride = size_t(s.gate ? 1 : s.selected) * s.cols;
    const size_t output_stride = size_t(s.gate ? s.selected : 1) * s.rows;
    const size_t count = size_t(batch) * output_stride;
    std::vector<float> x(size_t(batch) * input_stride), route(size_t(batch) * s.selected);
    std::vector<int32_t> ids(size_t(batch) * s.selected);
    constexpr float probabilities[8]{0.f, -.75f, .25f, .75f, -.5f, .33f, .77f, -.85f};
    std::mt19937 random(8191 + s.rows + s.cols);
    std::uniform_real_distribution<float> independent(-1.f, 1.f);
    for (int token = 0; token < batch; ++token) {
        for (size_t i = 0; i < input_stride; ++i)
            x[size_t(token) * input_stride + i] = independent(random) *
                (token == 0 ? 1.f : token == 1 ? -1.375f : token == 2 ? .001f : 8.f);
        for (int e = 0; e < s.selected; ++e) {
            ids[size_t(token) * s.selected + e] = (token * 19 + e * 17 + 3) % s.experts;
            route[size_t(token) * s.selected + e] = probabilities[(e + token) % 8] * (1.f + .0625f * token);
        }
    }
    Device input(x.size() * 4), device_ids(ids.size() * 4), device_route(route.size() * 4),
        intermediate(size_t(s.selected) * s.rows * (s.gate ? 2 : 1) * 4),
        baseline(count * 4), candidate((count + 32) * 4);
    auto* output = candidate.as<float>() + 16;
    check(hipMemcpy(input.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(device_ids.p, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(device_route.p, route.data(), route.size() * 4, hipMemcpyHostToDevice));
    auto reference = [&] {
        for (int token = 0; token < batch; ++token) {
            const auto* xx = input.as<float>() + size_t(token) * input_stride;
            const auto* ii = device_ids.as<int32_t>() + size_t(token) * s.selected;
            auto* yy = baseline.as<float>() + size_t(token) * output_stride;
            if (s.gate) {
                fast_q4_matvec_variant(f.weights.p, xx, intermediate.as<float>(), s.rows * 2, s.cols,
                    s.selected, ii, s.experts, 0, 1, FastQ4Variant::packed4, f.stream);
                ref_gelu<<<dim3((s.rows + 255) / 256, s.selected), 256, 0, f.stream>>>(
                    intermediate.as<float>(), yy, s.rows);
                check(hipGetLastError());
            } else {
                fast_q4_matvec_variant(f.weights.p, xx, intermediate.as<float>(), s.rows, s.cols,
                    8, ii, s.experts, s.cols, 1, FastQ4Variant::rows4, f.stream);
                if (s.rows == 2816 && s.experts == 128)
                    fast_scale_reduce_experts(intermediate.as<float>(), ii, f.device_scale.as<float>(),
                        device_route.as<float>() + size_t(token) * 8, yy, 1, 128, f.stream);
                else {
                    ref_reduce_scaled_rows<<<(s.rows + 255) / 256, 256, 0, f.stream>>>(
                        intermediate.as<float>(), f.device_scale.as<float>(), ii,
                        device_route.as<float>() + size_t(token) * 8, yy, s.rows, s.experts);
                    check(hipGetLastError());
                }
            }
        }
    };
    auto fused = [&] {
        if (s.gate) decode_q4_expert_gate_up_batch(f.weights.p, input.as<float>(), device_ids.as<int32_t>(),
            output, s.experts, s.selected, s.rows, s.cols, batch, f.stream);
        else decode_q4_expert_down_reduce_batch(f.weights.p, input.as<float>(), device_ids.as<int32_t>(),
            f.device_scale.as<float>(), device_route.as<float>(), output, s.experts, s.rows, s.cols, tile, batch, f.stream);
    };
    auto compare = [&] {
        std::vector<int32_t> active_ids(ids.size());
        check(hipMemcpy(active_ids.data(), device_ids.p, active_ids.size() * 4, hipMemcpyDeviceToHost));
        check(hipMemsetAsync(candidate.p, 0xcd, (count + 32) * 4, f.stream));
        reference(); fused(); check(hipStreamSynchronize(f.stream));
        std::vector<float> a(count), b(count);
        check(hipMemcpy(a.data(), baseline.p, count * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(), output, count * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            const size_t token = i / output_stride;
            bool invalid = false;
            for (int slot = 0; slot < s.selected; ++slot) {
                const int id = active_ids[token * s.selected + slot];
                if ((id < 0 || id >= s.experts) &&
                    (!s.gate || (i % output_stride) / s.rows == size_t(slot))) invalid = true;
            }
            if (invalid) require(std::isnan(a[i]) && std::isnan(b[i]), "batch invalid ID did not produce NaN");
            else {
                require(std::isfinite(a[i]) && std::isfinite(b[i]), "batch contaminated valid output");
                if (s.gate) {
                    if (std::fabs(double(a[i]) - b[i]) > 1e-3) {
                        throw std::runtime_error("gate_up numerical gate failed: batch=" + std::to_string(batch) +
                            " i=" + std::to_string(i) + " a=" + std::to_string(a[i]) + " b=" + std::to_string(b[i]));
                    }
                }
                else require(std::memcmp(&a[i], &b[i], 4) == 0, "down_reduce differs bitwise from reference");
            }
        }
        uint32_t guard[32];
        check(hipMemcpy(guard, candidate.p, 64, hipMemcpyDeviceToHost));
        check(hipMemcpy(guard + 16, output + count, 64, hipMemcpyDeviceToHost));
        for (auto v : guard) require(v == 0xcdcdcdcd, "batch output guard overwritten");
    };
    compare();
    if (s.gate && batch > 1) {
        auto shared = ids;
        for (int pattern = 0; pattern < 8; ++pattern) {
            for (int token = 0; token < batch; ++token) for (int slot = 0; slot < s.selected; ++slot) {
                int id = (token * s.selected + slot) % s.experts;
                if (pattern == 1 && slot == 0) id = 0;
                else if (pattern == 2 && slot < s.selected / 2) id = slot;
                else if (pattern == 3) id = (s.selected - 1 - slot + token) % s.selected;
                else if (pattern == 4) id = 0;
                else if (pattern == 5) id = ((token % 2) * s.selected + slot / 2) % s.experts;
                else if (pattern >= 6) id = int(random() % s.experts);
                shared[size_t(token) * s.selected + slot] = id;
            }
            check(hipMemcpy(device_ids.p, shared.data(), shared.size() * 4, hipMemcpyHostToDevice));
            compare();
        }
        check(hipMemcpy(device_ids.p, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
    }
    for (int token = 0; token < batch; ++token) for (int edge = 0; edge < 2; ++edge) {
        const int slot = edge ? s.selected - 1 : 0;
        const int32_t bad = edge ? -1 : s.experts;
        check(hipMemcpy(device_ids.as<int32_t>() + size_t(token) * s.selected + slot, &bad, 4, hipMemcpyHostToDevice));
        compare();
        check(hipMemcpy(device_ids.p, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
    }
    std::cout << "PASS " << (s.gate ? "gate_up_batch" : "down_reduce_batch")
              << " batch=" << batch << " rows=" << s.rows << " cols=" << s.cols
              << " selected=" << s.selected << " tile=" << (s.gate ? 0 : tile) << '\n';
}

// Standalone correctness + HIP Graph replay + optional microbench test for
// decode_persistent_ffn_layer at real Gemma 4 26B-A4B dimensions (H=2816,
// dense_hidden=2112, experts=128, selected=8, moe_hidden=704).
void persistent_ffn_case(int batch, bool has_next_norm, bool aliased, bool bench) {
    constexpr int H = 2816, D = 2112, E = 128, S = 8, M = 704;
    constexpr float eps = 1e-6f;
    const float router_scalar = 1.f / std::sqrt(float(H));
    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() { if (s) { (void)hipStreamSynchronize(s); (void)hipStreamDestroy(s); } }
    } sguard{stream};

    std::mt19937 gen(42421 + batch * 97 + (has_next_norm ? 13 : 0) + (aliased ? 31 : 0));
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    auto make_q4 = [&](size_t rows, size_t cols) {
        std::vector<unsigned char> v(rows * (cols / 32) * 18);
        for (size_t b = 0; b < v.size(); b += 18) {
            const __half h = __float2half(dist(gen) * 0.02f);
            uint16_t bits; std::memcpy(&bits, &h, 2);
            v[b] = bits & 255; v[b + 1] = bits >> 8;
            for (int i = 0; i < 16; ++i) v[b + 2 + i] = gen() & 255;
        }
        return v;
    };
    auto make_f32 = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dist(gen) * scale;
        return v;
    };

    const auto h_dg = make_q4(D, H), h_du = make_q4(D, H), h_dd = make_q4(H, D);
    const auto h_mgu = make_q4(size_t(E) * 2 * M, H), h_md = make_q4(size_t(E) * H, M);
    const auto h_rw = make_f32(size_t(E) * H, 0.25f);
    const auto h_mscale = make_f32(E, 0.75f);
    const auto h_post_attn = make_f32(H, 1.f), h_ffn_n = make_f32(H, 1.f),
               h_pre2 = make_f32(H, 1.f), h_rscale = make_f32(H, 1.f),
               h_post1 = make_f32(H, 1.f), h_post2 = make_f32(H, 1.f),
               h_postf = make_f32(H, 1.f), h_nextn = make_f32(H, 1.f);
    const std::vector<float> h_lscale{0.875f};
    const auto h_att = make_f32(size_t(batch) * H, 1.25f);
    const auto h_res = make_f32(size_t(batch) * H, 1.25f);

    auto upload = [](const auto& v) {
        const size_t bytes = v.size() * sizeof(v[0]);
        Device d(bytes);
        check(hipMemcpy(d.p, v.data(), bytes, hipMemcpyHostToDevice));
        return d;
    };
    Device d_dg = upload(h_dg), d_du = upload(h_du), d_dd = upload(h_dd);
    Device d_mgu = upload(h_mgu), d_md = upload(h_md), d_rw = upload(h_rw);
    Device d_mscale = upload(h_mscale), d_post_attn = upload(h_post_attn),
           d_ffn_n = upload(h_ffn_n), d_pre2 = upload(h_pre2), d_rscale = upload(h_rscale),
           d_post1 = upload(h_post1), d_post2 = upload(h_post2), d_postf = upload(h_postf),
           d_nextn = upload(h_nextn), d_lscale = upload(h_lscale);

    const size_t bh = size_t(batch) * H;
    Device ref_att(bh * 4), ref_res(bh * 4), ref_dense_in(bh * 4), ref_moe_in(bh * 4),
           ref_router_in(bh * 4), ref_dgate(size_t(batch) * D * 4), ref_dout(bh * 4),
           ref_rlog(size_t(batch) * E * 4), ref_rids(size_t(batch) * S * 4),
           ref_rwts(size_t(batch) * S * 4), ref_mact(size_t(batch) * S * M * 4),
           ref_mraw(bh * 4), ref_out(bh * 4), ref_next(bh * 4), ref_sync(4);

    Device p_att(bh * 4), p_res(bh * 4), p_dense_in(bh * 4), p_moe_in(bh * 4),
           p_router_in(bh * 4), p_dgate(size_t(batch) * D * 4), p_dout(bh * 4),
           p_rlog(size_t(batch) * E * 4), p_rids(size_t(batch) * S * 4),
           p_rwts(size_t(batch) * S * 4), p_mact(size_t(batch) * S * M * 4),
           p_mraw(bh * 4), p_out(bh * 4), p_next(bh * 4), p_gsync(8);
    check(hipMemsetAsync(ref_sync.p, 0, 4, stream));
    check(hipMemsetAsync(p_gsync.p, 0, 8, stream));

    auto reset_inputs = [&] {
        check(hipMemcpyAsync(ref_att.p, h_att.data(), bh * 4, hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(ref_res.p, h_res.data(), bh * 4, hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(p_att.p, h_att.data(), bh * 4, hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(p_res.p, h_res.data(), bh * 4, hipMemcpyHostToDevice, stream));
    };

    auto run_ref = [&] {
        fast_post_attention_norm_three(ref_att.as<float>(), ref_res.as<float>(),
            d_post_attn.as<float>(), d_ffn_n.as<float>(), d_pre2.as<float>(), d_rscale.as<float>(),
            ref_res.as<float>(), ref_dense_in.as<float>(), ref_moe_in.as<float>(),
            ref_router_in.as<float>(), batch, eps, router_scalar, stream);
        fast_q4_gate_up(d_dg.p, d_du.p, ref_dense_in.as<float>(), ref_dgate.as<float>(),
            D, H, batch, H, stream);
        fast_q4_down_router_top8(d_dd.p, ref_dgate.as<float>(), ref_dout.as<float>(),
            H, D, d_rw.as<float>(), ref_router_in.as<float>(), ref_rlog.as<float>(),
            ref_rids.as<int32_t>(), ref_rwts.as<float>(), ref_sync.as<uint32_t>(),
            E, H, batch, D, H, stream);
        decode_q4_expert_gate_up_batch(d_mgu.p, ref_moe_in.as<float>(), ref_rids.as<int32_t>(),
            ref_mact.as<float>(), E, S, M, H, batch, stream);
        decode_q4_expert_down_reduce_batch(d_md.p, ref_mact.as<float>(), ref_rids.as<int32_t>(),
            d_mscale.as<float>(), ref_rwts.as<float>(), ref_mraw.as<float>(),
            E, H, M, 4, batch, stream);
        if (has_next_norm) {
            fast_ffn_finish_next_norm(ref_dout.as<float>(), ref_mraw.as<float>(),
                ref_res.as<float>(), d_post1.as<float>(), d_post2.as<float>(),
                d_postf.as<float>(), d_lscale.as<float>(), d_nextn.as<float>(),
                ref_out.as<float>(), ref_next.as<float>(), batch, H, eps, stream);
        } else {
            fast_ffn_finish(ref_dout.as<float>(), ref_mraw.as<float>(), ref_res.as<float>(),
                d_post1.as<float>(), d_post2.as<float>(), d_postf.as<float>(),
                d_lscale.as<float>(), ref_out.as<float>(), batch, H, eps, stream);
        }
    };

    PersistentFfnParams pp{};
    pp.att_raw = p_att.as<float>();
    pp.residual = p_res.as<float>();
    pp.residual_out = aliased ? p_res.as<float>() : p_out.as<float>();
    pp.dense_in = p_dense_in.as<float>();
    pp.moe_in = aliased ? p_att.as<float>() : p_moe_in.as<float>();
    pp.router_in = p_router_in.as<float>();
    pp.dense_gate = p_dgate.as<float>();
    pp.dense_out = p_dout.as<float>();
    pp.router_logits = p_rlog.as<float>();
    pp.router_ids = p_rids.as<int32_t>();
    pp.router_weights = p_rwts.as<float>();
    pp.moe_act = p_mact.as<float>();
    pp.moe_raw = p_mraw.as<float>();
    pp.out = aliased ? p_res.as<float>() : p_out.as<float>();
    pp.next_norm = has_next_norm ? (aliased ? p_dense_in.as<float>() : p_next.as<float>()) : nullptr;
    pp.post_attn_norm_w = d_post_attn.as<float>();
    pp.ffn_norm_w = d_ffn_n.as<float>();
    pp.pre_ffw_norm_2_w = d_pre2.as<float>();
    pp.router_scale_w = d_rscale.as<float>();
    pp.dense_gate_w = d_dg.p;
    pp.dense_up_w = d_du.p;
    pp.dense_down_w = d_dd.p;
    pp.router_w = d_rw.as<float>();
    pp.moe_gate_up_w = d_mgu.p;
    pp.moe_down_w = d_md.p;
    pp.moe_down_scale_w = d_mscale.as<float>();
    pp.post_ffw_norm_1_w = d_post1.as<float>();
    pp.post_ffw_norm_2_w = d_post2.as<float>();
    pp.post_ffw_norm_w = d_postf.as<float>();
    pp.layer_scale_w = d_lscale.as<float>();
    pp.next_norm_w = has_next_norm ? d_nextn.as<float>() : nullptr;
    pp.grid_sync = p_gsync.as<uint32_t>();
    pp.batch = batch;
    pp.eps = eps;
    pp.router_scalar = router_scalar;

    auto verify = [&](const char* phase) {
        check(hipStreamSynchronize(stream));
        std::vector<int32_t> rids(size_t(batch) * S), pids(size_t(batch) * S);
        std::vector<float> rout(bh), pout(bh), rnext(bh), pnext(bh);
        check(hipMemcpy(rids.data(), ref_rids.p, rids.size() * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(pids.data(), p_rids.p, pids.size() * 4, hipMemcpyDeviceToHost));
        require(rids == pids, "persistent_ffn_layer router_ids mismatch");
        check(hipMemcpy(rout.data(), ref_out.p, bh * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(pout.data(), pp.out, bh * 4, hipMemcpyDeviceToHost));
        double max_out = 0.0;
        bool bitwise_out = (std::memcmp(rout.data(), pout.data(), bh * 4) == 0);
        for (size_t i = 0; i < bh; ++i) {
            require(std::isfinite(pout[i]), "persistent_ffn_layer nonfinite out");
            max_out = std::max(max_out, std::fabs(double(rout[i]) - pout[i]));
        }
        require(max_out <= 1e-5, "persistent_ffn_layer out numerical mismatch");
        double max_next = 0.0;
        bool bitwise_next = true;
        if (has_next_norm) {
            check(hipMemcpy(rnext.data(), ref_next.p, bh * 4, hipMemcpyDeviceToHost));
            check(hipMemcpy(pnext.data(), pp.next_norm, bh * 4, hipMemcpyDeviceToHost));
            bitwise_next = (std::memcmp(rnext.data(), pnext.data(), bh * 4) == 0);
            for (size_t i = 0; i < bh; ++i) {
                require(std::isfinite(pnext[i]), "persistent_ffn_layer nonfinite next_norm");
                max_next = std::max(max_next, std::fabs(double(rnext[i]) - pnext[i]));
            }
            require(max_next <= 1e-5, "persistent_ffn_layer next_norm numerical mismatch");
        }
        std::cout << "PASS persistent_ffn_layer [" << phase << "] batch=" << batch
                  << " next_norm=" << has_next_norm << " aliased=" << aliased
                  << " max_out=" << max_out << " bitwise_out=" << bitwise_out
                  << " max_next=" << max_next << " bitwise_next=" << bitwise_next << '\n';
    };

    // Two direct launches back-to-back without resetting grid_sync (monotonic epoch test).
    for (int run = 0; run < 2; ++run) {
        reset_inputs();
        run_ref();
        decode_persistent_ffn_layer(pp, stream);
        verify(run == 0 ? "direct1" : "direct2");
    }

    // HIP Graph capture + 2 replays (verifying graph replay & epoch monotonicity).
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    decode_persistent_ffn_layer(pp, stream);
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
        reset_inputs();
        run_ref();
        check(hipGraphLaunch(exec, stream));
        verify(replay == 0 ? "graph1" : "graph2");
    }
    check(hipGraphExecDestroy(exec));
    check(hipGraphDestroy(graph));

    // Edge-case stress at B=4: all-equal tokens (forces n_peers==4 on every expert)
    // and NaN injection (forces invalid router_ids==-1 across all 32 slots, zero hangs).
    if (batch == 4 && has_next_norm && aliased) {
        std::vector<float> dup_att(bh), dup_res(bh);
        for (int b = 0; b < 4; ++b) {
            std::copy_n(h_att.data(), H, dup_att.data() + size_t(b) * H);
            std::copy_n(h_res.data(), H, dup_res.data() + size_t(b) * H);
        }
        check(hipMemcpyAsync(ref_att.p, dup_att.data(), bh * 4, hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(ref_res.p, dup_res.data(), bh * 4, hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(p_att.p, dup_att.data(), bh * 4, hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(p_res.p, dup_res.data(), bh * 4, hipMemcpyHostToDevice, stream));
        run_ref();
        decode_persistent_ffn_layer(pp, stream);
        verify("n_peers4_dup");

        std::vector<float> nan_att(bh, std::numeric_limits<float>::quiet_NaN());
        check(hipMemcpyAsync(p_att.p, nan_att.data(), bh * 4, hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(p_res.p, dup_res.data(), bh * 4, hipMemcpyHostToDevice, stream));
        decode_persistent_ffn_layer(pp, stream);
        check(hipStreamSynchronize(stream));
        std::vector<int32_t> nan_ids(size_t(batch) * S);
        check(hipMemcpy(nan_ids.data(), p_rids.p, nan_ids.size() * 4, hipMemcpyDeviceToHost));
        for (int32_t id : nan_ids) require(id == -1, "persistent_ffn_layer NaN router_id must be -1");
        std::cout << "PASS persistent_ffn_layer [nan_safe] batch=4\n" << std::flush;
    }

    if (bench && has_next_norm && aliased) {
        // HIP Graph replay 5-trial x 40-iter GPU timing: persistent_ffn_layer vs unfused 6-kernel FFN.
        // Inputs are reset before warmup and each trial so weights/activations stay realistic & bounded.
        hipGraph_t ug = nullptr, pg = nullptr;
        hipGraphExec_t ue = nullptr, pe = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        run_ref();
        check(hipStreamEndCapture(stream, &ug));
        check(hipGraphInstantiate(&ue, ug, nullptr, nullptr, 0));

        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        decode_persistent_ffn_layer(pp, stream);
        check(hipStreamEndCapture(stream, &pg));
        check(hipGraphInstantiate(&pe, pg, nullptr, nullptr, 0));

        hipEvent_t e0, e1;
        check(hipEventCreate(&e0));
        check(hipEventCreate(&e1));
        auto measure = [&](hipGraphExec_t gexec) {
            reset_inputs();
            for (int w = 0; w < 5; ++w) check(hipGraphLaunch(gexec, stream));
            check(hipStreamSynchronize(stream));
            std::vector<float> trials(5);
            for (int t = 0; t < 5; ++t) {
                reset_inputs();
                check(hipEventRecord(e0, stream));
                for (int it = 0; it < 40; ++it) check(hipGraphLaunch(gexec, stream));
                check(hipEventRecord(e1, stream));
                check(hipEventSynchronize(e1));
                float ms = 0.f;
                check(hipEventElapsedTime(&ms, e0, e1));
                trials[t] = (ms * 1000.f) / 40.f;
            }
            std::sort(trials.begin(), trials.end());
            return trials[2];
        };
        const float unfused_us = measure(ue);
        const float persistent_us = measure(pe);
        std::cout << "BENCH persistent_ffn_layer (HIP Graph) batch=" << batch
                  << " unfused_us=" << unfused_us
                  << " persistent_us=" << persistent_us
                  << " delta_30layers_ms=" << ((persistent_us - unfused_us) * 30.f / 1000.f)
                  << '\n' << std::flush;
        check(hipEventDestroy(e0));
        check(hipEventDestroy(e1));
        check(hipGraphExecDestroy(ue)); check(hipGraphDestroy(ug));
        check(hipGraphExecDestroy(pe)); check(hipGraphDestroy(pg));
    }
}
} // namespace
int main(int argc, char** argv) {
    try {
        bool gpu = false;
        bool bench_persistent = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--run-gpu") gpu = true;
            else if (arg == "--host-only") gpu = false;
            else if (arg == "--bench-persistent") { gpu = true; bench_persistent = true; }
            else throw std::invalid_argument("usage: decode_wmma_test [--host-only | --run-gpu | --bench-persistent]");
        }
        host_cases();
        if (!gpu) { std::cout << "GPU=NOT_RUN; pass --run-gpu\n"; return 0; }
        for (int batch : {1, 2, 3, 4}) {
            batch_case({35, 96, 11, 3, true}, batch);
            batch_case({35, 96, 11, 8, true}, batch);
            for (int tile : {2, 4, 8}) batch_case({35, 96, 11, 8, false}, batch, tile);
        }
        for (int batch : {1, 2, 4}) {
            batch_case({704, 2816, 128, 8, true}, batch);
            batch_case({2816, 704, 128, 8, false}, batch, 4);
        }
        for (int batch : {1, 2, 4}) {
            persistent_ffn_case(batch, true, true, bench_persistent);
            if (!bench_persistent) {
                persistent_ffn_case(batch, false, false, false);
            }
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
