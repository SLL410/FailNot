#include "g4/fast_misc.hpp"
#include "g4/batch_kernels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Synthetic GPU correctness for live src/fast_misc.hip kernels called by src/model.cpp.
namespace {
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
void expect(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { check(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T))); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& values, hipStream_t s) {
        check(hipMemcpyAsync(p, values.data(), values.size() * sizeof(T), hipMemcpyHostToDevice, s));
    }
    std::vector<T> get(size_t count, hipStream_t s) const {
        std::vector<T> result(count);
        check(hipMemcpyAsync(result.data(), p, count * sizeof(T), hipMemcpyDeviceToHost, s));
        check(hipStreamSynchronize(s));
        return result;
    }
};
bool same(float a, float b) {
    return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, sizeof(a)) == 0;
}
void require_parity(const std::vector<float>& reference,
                    const std::vector<float>& candidate, const char* label) {
    expect(reference.size() == candidate.size(), "parity shape mismatch");
    for (size_t i = 0; i < reference.size(); ++i) {
        if (!same(reference[i], candidate[i])) {
            std::fprintf(stderr, "%s mismatch at %zu: original=%a candidate=%a\n",
                         label, i, double(reference[i]), double(candidate[i]));
            throw std::runtime_error(label);
        }
    }
}
void reference_top8(const float* x, int32_t* ids, float* w, int batch, hipStream_t s) {
    for (int begin = 0; begin < batch; begin += 128) {
        int count = std::min(128, batch - begin);
        g4::gpu::top8_batch(x + size_t(begin) * 128, 128, ids + begin * 8, w + begin * 8, count, s);
    }
}
void routing_tests(hipStream_t s) {
    std::mt19937 random(731);
    for (int batch : {1, 4, 5, 128, 512}) {
        std::vector<float> x(size_t(batch) * 128);
        for (auto& a : x) a = float(int(random() % 1001) - 500) * .03125f;
        for (int row = 0; row < batch; ++row) {
            float* p = x.data() + size_t(row) * 128;
            switch (row % 8) {
            case 0: std::fill(p, p + 128, 0.f); break;
            case 1: for (int j = 0; j < 128; ++j) p[j] = j % 3 ? -1.f : 1.f; break;
            case 2: p[127] = std::numeric_limits<float>::quiet_NaN(); break;
            case 3: p[0] = INFINITY; break;
            case 4: p[65] = -INFINITY; break;
            case 5: p[0] = std::numeric_limits<float>::max();
                    p[1] = -std::numeric_limits<float>::max(); break;
            case 6: for (int j = 0; j < 128; ++j) p[j] = j & 1 ? -0.f : 0.f; break;
            default: break;
            }
        }
        Device<float> dx(x.size()), rw(size_t(batch) * 8), fw(size_t(batch) * 8);
        Device<int32_t> ri(size_t(batch) * 8), fi(size_t(batch) * 8);
        dx.put(x, s);
        reference_top8(dx.p, ri.p, rw.p, batch, s);
        auto ref_ids = ri.get(batch * 8, s);
        auto ref_w = rw.get(batch * 8, s);
        g4::gpu::top8_batch_fast(dx.p, 128, fi.p, fw.p, batch, s);
        expect(ref_ids == fi.get(batch * 8, s), "top8_batch_fast IDs differ");
        require_parity(ref_w, fw.get(batch * 8, s), "top8_batch_fast weights");
        if (batch == 1) {
            g4::gpu::top8_fast(dx.p, 128, fi.p, fw.p, s);
            expect(ref_ids == fi.get(8, s), "top8_fast IDs differ");
            require_parity(ref_w, fw.get(8, s), "top8_fast weights");
        }
        for (int variant : {0, 1}) {
            g4::gpu::top8_batch_sort_candidate(dx.p, 128, fi.p, fw.p, batch, variant, s);
            auto cand_ids = fi.get(batch * 8, s);
            expect(ref_ids == cand_ids, "top8_batch_sort_candidate IDs differ");
            require_parity(ref_w, fw.get(batch * 8, s), "top8_batch_sort_candidate weights");
        }
        // Independent CPU stable-sort ordering oracle on finite rows.
        for (int row = 0; row < batch; ++row) {
            const float* p = x.data() + row * 128;
            if (!std::all_of(p, p + 128, [](float v) { return std::isfinite(v); })) {
                for (int k = 0; k < 8; ++k) expect(ref_ids[row * 8 + k] == -1, "nonfinite row accepted");
                continue;
            }
            std::array<int, 128> order;
            for (int i = 0; i < 128; ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [p](int a, int b) { return p[a] > p[b]; });
            for (int k = 0; k < 8; ++k) expect(ref_ids[row * 8 + k] == order[k], "CPU top8 oracle failed");
        }
    }
    std::puts("PASS top8_fast / top8_batch_fast / top8_batch_sort_candidate");
}

void argmax_case(int vocab, int batch, float cap, int mode, hipStream_t s) {
    std::mt19937 random(193);
    std::vector<float> x(size_t(vocab) * batch);
    for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0078125f;
    for (int row = 0; row < batch; ++row) {
        float* p = x.data() + size_t(row) * vocab;
        if (mode == 1) { std::fill(p, p + vocab, -100.f); p[0] = 1000.f; p[vocab - 1] = 2000.f; }
        else if (mode == 2) { std::fill(p, p + vocab, -1000.f); p[0] = -2000.f; }
        else if (mode == 3) { std::fill(p, p + vocab, -0.f); p[vocab - 1] = 0.f; }
        else if (mode == 4) { p[(row * 997 + vocab - 1) % vocab] = row % 3 == 0 ? NAN : row % 3 == 1 ? INFINITY : -INFINITY; }
        else if (vocab > 4097) { p[2047] = p[2048] = p[4096] = 50.f; }
    }
    Device<float> dx(x.size()), rv(batch), fv(batch);
    Device<int32_t> ri(batch), fi(batch);
    size_t bytes = g4::gpu::argmax_fast_workspace_bytes(vocab, batch);
    Device<unsigned char> scratch(bytes);
    dx.put(x, s);
    for (int row = 0; row < batch; ++row)
        g4::gpu::argmax_checked(dx.p + size_t(row) * vocab, vocab, ri.p + row, rv.p + row, cap, s);
    g4::gpu::argmax_batch_fast_checked(dx.p, vocab, fi.p, batch, scratch.p, bytes, fv.p, cap, s);
    auto ref_ids = ri.get(batch, s), fast_ids = fi.get(batch, s);
    expect(ref_ids == fast_ids, "argmax IDs differ");
    require_parity(rv.get(batch, s), fv.get(batch, s), "argmax values");
    g4::gpu::argmax_fast_checked(dx.p, vocab, fi.p, scratch.p, bytes, nullptr, cap, s);
    expect(fi.get(1, s)[0] == ref_ids[0], "argmax_fast_checked mismatch");
}
void argmax_tests(hipStream_t s) {
    for (int n : {1, 31, 256, 2048, 2049, 262144}) {
        argmax_case(n, 4, 30.f, 0, s);
        argmax_case(n, 4, 0.f, 0, s);
    }
    for (int mode = 1; mode <= 4; ++mode) argmax_case(262144, 4, 30.f, mode, s);
    argmax_case(257, 512, 30.f, 0, s);
    std::puts("PASS argmax_fast_checked / argmax_batch_fast_checked");
}

void reference_router_input(const float* x, const float* channels, float* out,
                            int rows, float eps, float factor, hipStream_t s) {
    g4::gpu::rms_norm(x, nullptr, out, rows, 2816, eps, s);
    g4::gpu::scale(out, factor, out, size_t(rows) * 2816, s);
    for (int row = 0; row < rows; ++row)
        g4::gpu::mul(out + size_t(row) * 2816, channels, out + size_t(row) * 2816, 2816, s);
}
void reference_norm_residual(const float* x, const float* weight, const float* residual,
                             float* out, int rows, float eps, const float* layer_scale, hipStream_t s) {
    g4::gpu::rms_norm(x, weight, out, rows, 2816, eps, s);
    g4::gpu::add(residual, out, out, size_t(rows) * 2816, s);
    if (layer_scale) g4::gpu::scale_device(out, layer_scale, out, size_t(rows) * 2816, s);
}
void norm_and_residual_tests(hipStream_t s) {
    std::mt19937 random(8491);
    for (int cols : {256, 512, 2816}) for (int rows : {1, 4, 32, 512}) {
        std::vector<float> x(size_t(rows) * cols), w(cols);
        for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0009765625f;
        for (auto& a : w) a = float(int(random() % 2049) - 1024) * .001953125f;
        Device<float> dx(x.size()), dw(cols), ref(x.size()), cand(x.size());
        dx.put(x, s); dw.put(w, s);
        for (bool weighted : {false, true}) {
            const float* weight = weighted ? dw.p : nullptr;
            g4::gpu::rms_norm(dx.p, weight, ref.p, rows, cols, 1e-6f, s);
            g4::gpu::fast_norm_exact(dx.p, weight, cand.p, rows, cols, 1e-6f, s);
            auto expected = ref.get(x.size(), s);
            require_parity(expected, cand.get(x.size(), s), "fast_norm_exact");
            g4::gpu::fast_norm_exact(dx.p, weight, dx.p, rows, cols, 1e-6f, s);
            require_parity(expected, dx.get(x.size(), s), "fast_norm_exact inplace");
            dx.put(x, s);
        }
    }
    constexpr int cols = 2816;
    for (int rows : {1, 4, 32, 512}) for (int mode = 0; mode < 6; ++mode) {
        std::vector<float> x(size_t(rows) * cols), residual(x.size()), weight(cols);
        for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0009765625f;
        for (auto& a : residual) a = float(int(random() % 8193) - 4096) * .0009765625f;
        for (auto& a : weight) a = float(int(random() % 2049) - 1024) * .001953125f;
        if (mode == 1) for (size_t i = 0; i < residual.size(); ++i) residual[i] = std::ldexp(x[i], -24);
        if (mode == 2) { std::fill(x.begin(), x.end(), -0.f); std::fill(residual.begin(), residual.end(), 0.f); }
        if (mode == 3) { for (auto& a : x) a *= 1e-20f; std::fill(weight.begin(), weight.end(), 1e30f); }
        if (mode == 4) x[cols - 1] = INFINITY;
        if (mode == 5) x[0] = NAN;
        float eps = mode == 3 ? 1e-12f : 1e-6f;
        Device<float> dx(x.size()), dr(x.size()), dw(cols), ref(x.size()), actual(x.size()), ds(1);
        dw.put(weight, s);
        for (bool weighted : {false, true}) for (int scaled = 0; scaled < 3; ++scaled) {
            dx.put(x, s); dr.put(residual, s);
            std::vector<float> scalar{scaled == 2 ? -0.f : -1.25f}; ds.put(scalar, s);
            const float* ls = scaled ? ds.p : nullptr;
            const float* w = weighted ? dw.p : nullptr;
            reference_norm_residual(dx.p, w, dr.p, ref.p, rows, eps, ls, s);
            auto expected = ref.get(x.size(), s);
            g4::gpu::fast_norm_residual(dx.p, w, dr.p, actual.p, rows, cols, eps, ls, s);
            require_parity(expected, actual.get(x.size(), s), "fast_norm_residual");
            g4::gpu::fast_norm_residual(dx.p, w, dr.p, dr.p, rows, cols, eps, ls, s);
            require_parity(expected, dr.get(x.size(), s), "fast_norm_residual alias residual");
        }
    }
    std::puts("PASS fast_norm_exact / fast_norm_residual");
}

void scale_reduce_tests(hipStream_t s) {
    std::mt19937 random(9361);
    for (int rows : {1, 4, 128, 512}) for (int mode = 0; mode < 4; ++mode) {
        size_t n = size_t(rows) * 2816;
        std::vector<float> ex(n * 8), scale(128), route(rows * 8);
        std::vector<int32_t> ids(rows * 8);
        for (auto& a : ex) a = float(int(random() % 20001) - 10000) * .0009765625f;
        for (auto& a : scale) a = float(int(random() % 20001) - 10000) * .000244140625f;
        for (auto& a : route) a = float(random() % 1025) / 8192.f;
        for (auto& a : ids) a = random() % 128;
        if (mode == 1) { for (auto& a : ex) a *= 1e-38f; std::fill(scale.begin(), scale.end(), 1e38f); }
        if (mode == 2) { ids[0] = -1; ids.back() = 128; ex[2816] = NAN; }
        if (mode == 3) { for (size_t i = 0; i < ex.size(); ++i) ex[i] = i & 1 ? -0.f : 0.f; std::fill(route.begin(), route.end(), -0.f); }
        Device<float> de(ex.size()), ds(128), dr(rows * 8), scaled(ex.size()), ref(n), actual(n);
        Device<int32_t> di(rows * 8);
        de.put(ex, s); ds.put(scale, s); dr.put(route, s); di.put(ids, s);
        for (int begin = 0; begin < rows; begin += 128) {
            int count = std::min(128, rows - begin);
            size_t b = size_t(begin) * 8 * 2816;
            g4::gpu::scale_expert_outputs(de.p + b, ds.p, di.p + begin * 8, scaled.p + b, 128, count, 2816, s);
            g4::gpu::reduceexpert(scaled.p + b, dr.p + begin * 8, ref.p + size_t(begin) * 2816, count, 2816, s);
        }
        g4::gpu::fast_scale_reduce_experts(de.p, di.p, ds.p, dr.p, actual.p, rows, 128, s);
        require_parity(ref.get(n, s), actual.get(n, s), "fast_scale_reduce_experts");
    }
    std::puts("PASS fast_scale_reduce_experts");
}

void vertical_fusion_tests(hipStream_t s) {
    std::mt19937 random(29173);
    // 1. fast_post_attention_norm_three_candidate
    for (int rows : {1, 4, 32}) for (int mode = 0; mode < 5; ++mode) {
        size_t n = size_t(rows) * 2816;
        std::vector<float> att(n), res(n), pw(2816), dw(2816), mw(2816), rw(2816);
        auto fill = [&](auto& v) { for (auto& a : v) a = float(int(random() % 20001) - 10000) * .000244140625f; };
        fill(att); fill(res); fill(pw); fill(dw); fill(mw); fill(rw);
        if (mode == 1) { std::fill(att.begin(), att.end(), -0.f); std::fill(res.begin(), res.end(), 0.f); }
        if (mode == 2) { for (auto& a : att) a *= 1e-20f; std::fill(pw.begin(), pw.end(), 1e30f); }
        if (mode == 3) att[2815] = INFINITY;
        if (mode == 4) res[0] = NAN;
        float eps = mode == 2 ? 1e-12f : 1e-6f, factor = 1 / std::sqrt(2816.f);
        Device<float> da(n), dx(n), dp(2816), dd(2816), dm(2816), dr(2816);
        Device<float> rr(n), rd(n), rm(n), rt(n), ar(n), ad(n), am(n), at(n), tmp(n);
        da.put(att, s); dx.put(res, s); dp.put(pw, s); dd.put(dw, s); dm.put(mw, s); dr.put(rw, s);
        g4::gpu::rms_norm(da.p, dp.p, tmp.p, rows, 2816, eps, s);
        g4::gpu::add(dx.p, tmp.p, rr.p, n, s);
        g4::gpu::rms_norm(rr.p, dd.p, rd.p, rows, 2816, eps, s);
        g4::gpu::rms_norm(rr.p, dm.p, rm.p, rows, 2816, eps, s);
        reference_router_input(rr.p, dr.p, rt.p, rows, eps, factor, s);
        auto er = rr.get(n, s), ed = rd.get(n, s), em = rm.get(n, s), et = rt.get(n, s);
        for (bool alias : {false, true}) for (int variant : {0, 1}) {
            da.put(att, s); dx.put(res, s);
            float* rout = alias ? dx.p : ar.p;
            float* mout = alias ? da.p : am.p;
            g4::gpu::fast_post_attention_norm_three_candidate(da.p, dx.p, dp.p, dd.p, dm.p, dr.p,
                rout, ad.p, mout, at.p, rows, eps, factor, variant, s);
            require_parity(er, alias ? dx.get(n, s) : ar.get(n, s), "post_attn_three residual");
            require_parity(ed, ad.get(n, s), "post_attn_three dense");
            require_parity(em, alias ? da.get(n, s) : am.get(n, s), "post_attn_three moe");
            require_parity(et, at.get(n, s), "post_attn_three router");
        }
    }
    // 2. fast_ffn_finish_next_norm_candidate
    for (int rows : {1, 4, 32}) for (int mode = 0; mode < 5; ++mode) {
        size_t n = size_t(rows) * 2816;
        std::vector<float> d(n), m(n), r(n), w(2816), wmoe(2816), wfinal(2816), nw(2816), scale{.875f};
        auto fill = [&](auto& v) { for (auto& a : v) a = float(int(random() % 20001) - 10000) * .000244140625f; };
        fill(d); fill(m); fill(r); fill(w); fill(wmoe); fill(wfinal); fill(nw);
        if (mode == 1) { std::fill(d.begin(), d.end(), -0.f); std::fill(m.begin(), m.end(), 0.f); scale[0] = -0.f; }
        if (mode == 2) { for (auto& a : d) a *= 1e-20f; for (auto& a : m) a *= 1e-20f; }
        if (mode == 3) d[0] = INFINITY;
        if (mode == 4) m[2815] = NAN;
        Device<float> dd(n), dm(n), dr(n), dw(2816), dwm(2816), dwf(2816), dnw(2816), ds(1);
        Device<float> ref(n), rn(n), out(n), next(n), a(n), b(n), c(n);
        dd.put(d, s); dm.put(m, s); dr.put(r, s);
        dw.put(w, s); dwm.put(wmoe, s); dwf.put(wfinal, s); dnw.put(nw, s); ds.put(scale, s);
        g4::gpu::rms_norm(dd.p, dw.p, a.p, rows, 2816, 1e-6f, s);
        g4::gpu::rms_norm(dm.p, dwm.p, b.p, rows, 2816, 1e-6f, s);
        g4::gpu::add(a.p, b.p, c.p, n, s);
        g4::gpu::rms_norm(c.p, dwf.p, ref.p, rows, 2816, 1e-6f, s);
        g4::gpu::add(dr.p, ref.p, ref.p, n, s);
        g4::gpu::scale_device(ref.p, ds.p, ref.p, n, s);
        g4::gpu::rms_norm(ref.p, dnw.p, rn.p, rows, 2816, 1e-6f, s);
        auto er = ref.get(n, s), en = rn.get(n, s);
        for (bool alias : {false, true}) for (int variant : {0, 1}) {
            dr.put(r, s);
            float* target = alias ? dr.p : out.p;
            g4::gpu::fast_ffn_finish_next_norm_candidate(dd.p, dm.p, dr.p, dw.p, dwm.p, dwf.p, ds.p, dnw.p,
                target, next.p, rows, 2816, 1e-6f, variant, s);
            require_parity(er, alias ? dr.get(n, s) : out.get(n, s), "ffn_finish_next_norm output");
            require_parity(en, next.get(n, s), "ffn_finish_next_norm next");
        }
    }
    std::puts("PASS fast_post_attention_norm_three_candidate / fast_ffn_finish_next_norm_candidate");
}

void reference_rope(float* x, int batch, int heads, int dim,
                    const uint32_t* positions, const float* factors, hipStream_t s) {
    for (int begin = 0; begin < batch; begin += 128) {
        float* row = x + size_t(begin) * heads * dim;
        g4::gpu::rope_batch_neox(row, row, std::min(128, batch - begin), heads,
            dim, dim, positions + begin, dim == 512 ? 1000000. : 10000., factors, s);
    }
}
void rope_table_tests(hipStream_t s) {
    std::mt19937 random(3199);
    constexpr std::array<uint32_t, 8> cases{0, 1, 127, 1024, 200000, 262143, 262144, UINT32_MAX};
    for (int batch : {1, 4, 128, 512}) for (int mode = 0; mode < 2; ++mode) {
        std::vector<uint32_t> positions(batch);
        for (int row = 0; row < batch; ++row) positions[row] = cases[row % cases.size()];
        std::vector<float> factors(256, 1e30f);
        for (int j = 0; j < 64; ++j) factors[j] = 1.f;
        Device<uint32_t> dp(batch); Device<float> df(256), tables(size_t(batch) * 768);
        dp.put(positions, s); df.put(factors, s);
        const float* full_factors = mode ? df.p : nullptr;
        g4::gpu::prepare_rope_tables(dp.p, batch, tables.p, full_factors, s);
        for (int dim : {256, 512}) {
            const float* active_factors = dim == 512 ? full_factors : nullptr;
            int qheads = 16, kheads = dim == 512 ? 2 : 8;
            std::vector<float> q(size_t(batch) * qheads * dim), k(size_t(batch) * kheads * dim);
            for (auto& a : q) a = float(int(random() % 20001) - 10000) * .0009765625f;
            for (auto& a : k) a = float(int(random() % 20001) - 10000) * .0009765625f;
            Device<float> dq(q.size()), dk(k.size()), rq(q.size()), rk(k.size());
            dq.put(q, s); dk.put(k, s); rq.put(q, s); rk.put(k, s);
            reference_rope(rq.p, batch, qheads, dim, dp.p, active_factors, s);
            reference_rope(rk.p, batch, kheads, dim, dp.p, active_factors, s);
            g4::gpu::fast_qk_rope(dq.p, dk.p, batch, qheads, kheads, dim, tables.p, s);
            require_parity(rq.get(q.size(), s), dq.get(q.size(), s), "fast_qk_rope Q");
            require_parity(rk.get(k.size(), s), dk.get(k.size(), s), "fast_qk_rope K");
            // Also validate prefill_key_rope on K-only path.
            dk.put(k, s);
            g4::gpu::prefill_key_rope(dk.p, batch, kheads, dim, tables.p, s);
            require_parity(rk.get(k.size(), s), dk.get(k.size(), s), "prefill_key_rope K");
            if (batch == 4 && mode == 1) {
                hipGraph_t graph; hipGraphExec_t exec;
                check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
                g4::gpu::prepare_rope_tables(dp.p, batch, tables.p, full_factors, s);
                g4::gpu::fast_qk_rope(dq.p, dk.p, batch, qheads, kheads, dim, tables.p, s);
                check(hipStreamEndCapture(s, &graph));
                check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                for (auto& p : positions) p += 200000u;
                dp.put(positions, s); dq.put(q, s); dk.put(k, s); rq.put(q, s); rk.put(k, s);
                reference_rope(rq.p, batch, qheads, dim, dp.p, active_factors, s);
                reference_rope(rk.p, batch, kheads, dim, dp.p, active_factors, s);
                check(hipGraphLaunch(exec, s));
                require_parity(rq.get(q.size(), s), dq.get(q.size(), s), "graph Q RoPE");
                require_parity(rk.get(k.size(), s), dk.get(k.size(), s), "graph K RoPE");
                check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph));
                for (int row = 0; row < batch; ++row) positions[row] = cases[row % cases.size()];
                dp.put(positions, s);
                g4::gpu::prepare_rope_tables(dp.p, batch, tables.p, full_factors, s);
            }
        }
    }
    std::puts("PASS prepare_rope_tables / fast_qk_rope / prefill_key_rope");
}

template<class F> void rejects(F call) {
    bool rejected = false;
    try { call(); } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "invalid host argument accepted");
}
void host_validation_tests(hipStream_t s) {
    Device<float> x(2816), w(8);
    Device<int32_t> ids(8);
    Device<unsigned char> scratch(1536);
    rejects([&] { g4::gpu::top8_batch_fast(x.p, 127, ids.p, w.p, 1, s); });
    rejects([&] { g4::gpu::top8_batch_fast(x.p, 128, ids.p, w.p, 1025, s); });
    rejects([&] { g4::gpu::top8_fast(nullptr, 128, ids.p, w.p, s); });
    rejects([&] { g4::gpu::top8_batch_sort_candidate(x.p, 128, ids.p, w.p, 1, 2, s); });
    rejects([&] { g4::gpu::argmax_fast_workspace_bytes(262145); });
    rejects([&] { g4::gpu::argmax_fast_checked(x.p, 262144, ids.p, scratch.p, 1535, nullptr, 30.f, s); });
    rejects([&] { g4::gpu::argmax_fast_checked(x.p, 1, ids.p, scratch.p, 1536, nullptr, NAN, s); });
    rejects([&] { g4::gpu::fast_norm_exact(x.p, nullptr, x.p, 1, 128, 1e-6f, s); });
    rejects([&] { g4::gpu::fast_norm_residual(x.p, nullptr, x.p, x.p, 1, 256, 1e-6f, nullptr, s); });
    rejects([&] { g4::gpu::fast_norm_residual(x.p, nullptr, nullptr, x.p, 1, 2816, 1e-6f, nullptr, s); });
    rejects([&] { g4::gpu::rope_tables_workspace_bytes(1025); });
    rejects([&] { g4::gpu::prepare_rope_tables(nullptr, 1, x.p, nullptr, s); });
    rejects([&] { g4::gpu::fast_qk_rope(x.p, x.p, 1, 16, 8, 256, w.p, s); });
    rejects([&] { g4::gpu::fast_scale_reduce_experts(x.p, ids.p, x.p, x.p, x.p, 1, 128, s); });
    rejects([&] { g4::gpu::fast_scale_reduce_experts(x.p, ids.p, x.p, x.p, w.p, 1025, 128, s); });
    std::puts("PASS invalid host arguments");
}

void sampling_tests(hipStream_t s) {
    constexpr int V = 262144;
    const size_t ws_bytes = g4::gpu::sample_fast_workspace_bytes(V, 4);
    Device<float> logits(size_t(V) * 4);
    Device<int32_t> ids(4);
    Device<uint32_t> pos(4);
    Device<uint8_t> ws(ws_bytes);

    // 1. Top-K / Min-P / Top-P filtering & deterministic non-greedy diversity across positions.
    std::vector<float> host(size_t(V) * 4, -20.f);
    const int cands[4] = {17, 4099, 131072, 262140};
    for (int r = 0; r < 4; ++r) {
        host[size_t(r) * V + cands[0]] = 5.0f;
        host[size_t(r) * V + cands[1]] = 4.9f;
        host[size_t(r) * V + cands[2]] = 4.8f;
        host[size_t(r) * V + cands[3]] = -10.f; // filtered by min_p=0.05
    }
    logits.put(host, s);
    g4::gpu::SampleConfig cfg{0.5f, 64, 0.95f, 0.05f, 30.f, 42};
    int hits[3]{0, 0, 0};
    for (uint32_t step = 0; step < 32; ++step) {
        std::vector<uint32_t> pvec{step, step + 100, step + 200, step + 300};
        pos.put(pvec, s);
        g4::gpu::sample_batch_fast_checked(logits.p, V, ids.p, 4, pos.p, 0, ws.p, ws_bytes, cfg, s);
        auto out = ids.get(4, s);
        for (int r = 0; r < 4; ++r) {
            bool ok = false;
            for (int k = 0; k < 3; ++k) if (out[r] == cands[k]) { ++hits[k]; ok = true; }
            if (!ok) throw std::runtime_error("sample_batch_fast_checked picked filtered token");
        }
    }
    if (!hits[0] || !hits[1] || !hits[2])
        throw std::runtime_error("sample_batch_fast_checked lacked expected distribution coverage");

    // 2. Temperature=0 or top_k=1 must match exact greedy argmax.
    auto greedy_cfg = cfg; greedy_cfg.temperature = 0.f;
    g4::gpu::sample_batch_fast_checked(logits.p, V, ids.p, 4, pos.p, 0, ws.p, ws_bytes, greedy_cfg, s);
    for (int id : ids.get(4, s))
        if (id != cands[0]) throw std::runtime_error("temperature=0 did not select argmax");

    // 3. Non-finite rejection on any logit in row.
    host[size_t(2) * V + 200000] = NAN;
    logits.put(host, s);
    g4::gpu::sample_batch_fast_checked(logits.p, V, ids.p, 4, pos.p, 0, ws.p, ws_bytes, cfg, s);
    auto out = ids.get(4, s);
    if (out[2] != -1 || out[0] < 0 || out[1] < 0 || out[3] < 0)
        throw std::runtime_error("sample_batch_fast_checked failed nonfinite isolation");
    std::puts("PASS sample_batch_fast_checked (top-k/min-p/top-p/temp/nonfinite)");
}
} // namespace

int main() {
    try {
        hipStream_t stream;
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        host_validation_tests(stream);
        routing_tests(stream);
        argmax_tests(stream);
        sampling_tests(stream);
        norm_and_residual_tests(stream);
        scale_reduce_tests(stream);
        vertical_fusion_tests(stream);
        rope_table_tests(stream);
        check(hipStreamDestroy(stream));
        std::puts("PASS fast_misc synthetic GPU correctness; real-model gate NOT_RUN");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL fast_misc: %s\n", error.what());
        return 1;
    }
}
