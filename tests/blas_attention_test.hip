#include "g4/blas_attention.hpp"
#include "g4/fast_attention.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Host contract checks run unconditionally; GPU checks require --gpu-test.
namespace {
using namespace g4::gpu;
constexpr int D = 512, H = 16, KH = 2;
void check(hipError_t s) { if (s != hipSuccess) throw std::runtime_error(hipGetErrorString(s)); }
void expect(bool x) { if (!x) throw std::runtime_error("blas_attention test failed"); }
template<class F> void rejects(F f) {
    bool bad = false; try { f(); } catch (const std::invalid_argument&) { bad = true; }
    expect(bad);
}
PrefillAttention host_global(int n, uint32_t start) {
    PrefillAttention a;
    a.query_heads = H; a.kv_heads = KH; a.key_dim = a.value_dim = D;
    a.N = n; a.start_position = start; a.kv_end = start + n; a.capacity = a.kv_end;
    return a;
}
void host_contract() {
    BlasAttentionConfig c;
    expect(!c.enabled);
    const size_t need = BlasAttention::workspace_bytes(c);
    expect(need == (120ull << 20) + (64ull << 10));
    for (int n : {1, 7, 128, 511, 512}) {
        BlasAttention::validate(host_global(n, 200000 - n), c);
        BlasAttention::validate(host_global(n, 0), c);
    }
    BlasAttention::validate(host_global(1, UINT32_MAX - 1), c);
    auto a = host_global(512, 200000 - 512);
    for (int field = 0; field < 12; ++field) {
        auto bad = a;
        switch (field) {
            case 0: bad.N = 0; break;
            case 1: bad.N = 513; break;
            case 2: bad.query_heads = 8; break;
            case 3: bad.kv_heads = 8; break;
            case 4: bad.key_dim = 256; break;
            case 5: bad.value_dim = 256; break;
            case 6: bad.ring = true; break;
            case 7: bad.window = 1024; break;
            case 8: bad.kv_begin = 1; break;
            case 9: --bad.capacity; break;
            case 10: --bad.kv_end; break;
            case 11: bad.start_position = UINT32_MAX; break;
        }
        rejects([&] { BlasAttention::validate(bad, c); });
    }
    for (int n : {0, -1, 513}) { auto bad = c; bad.max_queries = n; rejects([&] { (void)BlasAttention::workspace_bytes(bad); }); }
    for (int t : {0, 255, 257, 8448}) { auto bad = c; bad.tile_tokens = t; rejects([&] { (void)BlasAttention::workspace_bytes(bad); }); }
    for (size_t bytes : {size_t(0), size_t(255), std::numeric_limits<size_t>::max() & ~size_t(255)}) {
        auto bad = c; bad.blas_workspace_bytes = bytes;
        rejects([&] { (void)BlasAttention::workspace_bytes(bad); });
    }
    for (int n : {1, 7, 512}) for (int tile : {256, 2048, 8192}) {
        c.max_queries = n; c.tile_tokens = tile;
        detail::BlasAttentionLayout l(c);
        size_t off[] = {l.q, l.acc, l.k, l.v, l.scores, l.stats, l.blas, l.total};
        size_t bytes[] = {size_t(n)*16*512*4, size_t(n)*16*512*4,
            size_t(tile)*2*512*4, size_t(tile)*2*512*4, size_t(n)*16*tile*4,
            size_t(n)*16*2*4, c.blas_workspace_bytes};
        for (int i = 0; i < 7; ++i) {
            expect(off[i] % 256 == 0 && off[i + 1] % 256 == 0);
            expect(off[i + 1] - off[i] == ((bytes[i] + 255) & ~size_t(255)));
        }
        expect(l.total == BlasAttention::workspace_bytes(c));
    }
    c.max_queries = 7;
    rejects([&] { BlasAttention::validate(host_global(8, 0), c); });
    std::cout << "PASS CPU shape/scratch contracts; default_scratch_bytes=" << need << '\n';
}
template<class T> struct Device {
    T* p = nullptr;
    size_t size;
    explicit Device(size_t n) : size(n) { check(hipMalloc(&p, n * sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) { put(v); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    void put(const std::vector<T>& v) { expect(v.size() == size); check(hipMemcpy(p, v.data(), size*sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> get() const { std::vector<T> v(size); check(hipMemcpy(v.data(), p, size*sizeof(T), hipMemcpyDeviceToHost)); return v; }
};
struct Stream {
    hipStream_t s = nullptr;
    Stream() { check(hipStreamCreate(&s)); }
    ~Stream() { if (s) { (void)hipStreamSynchronize(s); (void)hipStreamDestroy(s); } }
};
// Ensure completion before the borrowed handle/workspace destructors, even on
// exception after a partial enqueue. Declared after the candidate in each scope.
struct Drain { hipStream_t s; ~Drain() { (void)hipStreamSynchronize(s); } };
PrefillAttention shape(int n, uint32_t end) {
    PrefillAttention a;
    a.query_heads = H; a.kv_heads = KH; a.key_dim = a.value_dim = D;
    a.N = n; a.start_position = end - n; a.kv_end = a.capacity = end; a.max_splits = 64;
    return a;
}
FastAttention production_shape(const PrefillAttention& a) {
    // Match Model::Impl prefill: automatic splits, exact exclusive position bucket.
    FastAttention f;
    f.query_heads = H; f.kv_heads = KH; f.key_dim = f.value_dim = D;
    f.queries = a.N; f.capacity = a.capacity; f.position_upper_bound = a.kv_end;
    return f;
}
std::vector<uint32_t> positions(const PrefillAttention& a) {
    std::vector<uint32_t> p(a.N);
    for (int i = 0; i < a.N; ++i) p[i] = a.start_position + uint32_t(i);
    return p;
}
float sample(size_t i, int seed) { return float(int((i*37 + seed*13) % 127) - 63) / 127.f; }
std::vector<float> queries(int n, float scale) {
    std::vector<float> q(size_t(n)*H*D);
    for (size_t i = 0; i < q.size(); ++i) q[i] = sample(i, 19)*scale;
    return q;
}
void near(const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol, const char* label) {
    expect(got.size() == ref.size());
    double maximum = 0, squares = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::abs(double(got[i]) - ref[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i]) || err > atol + rtol*std::abs(ref[i]))
            throw std::runtime_error(std::string(label) + " mismatch index=" + std::to_string(i) +
                " got=" + std::to_string(got[i]) + " ref=" + std::to_string(ref[i]));
        maximum = std::max(maximum, err); squares += err*err;
    }
    std::cout << label << " max_abs=" << maximum << " rms=" << std::sqrt(squares/got.size()) << '\n';
}
// Independent two-pass FP64 oracle: materializes all short-context logits, then
// normalizes once. For periodic long synthetic inputs it uses exact multiplicity
// of each token class, with no tile recurrence or GPU reduction code reuse.
template<class S>
std::vector<float> oracle(const std::vector<float>& q, const std::vector<S>& k,
                          const std::vector<S>& v, const PrefillAttention& a, int period = 0) {
    std::vector<float> out(q.size());
    for (int token = 0; token < a.N; ++token) for (int h = 0; h < H; ++h) {
        const uint64_t end = uint64_t(a.start_position) + token + 1;
        const size_t classes = period ? std::min<uint64_t>(period, end) : end;
        std::vector<double> logits(classes), weights(classes);
        double mx = -INFINITY, den = 0;
        const size_t row = (size_t(token)*H + h)*D;
        for (size_t p = 0; p < classes; ++p) {
            double dot = 0;
            for (int d = 0; d < D; ++d) dot += double(q[row + d])*double(float(k[(p*KH + h/8)*D + d]));
            logits[p] = dot; mx = std::max(mx, dot);
        }
        for (size_t p = 0; p < classes; ++p) {
            const uint64_t multiplicity = period ? end/period + (p < end%period) : 1;
            weights[p] = std::exp(logits[p] - mx)*double(multiplicity); den += weights[p];
        }
        for (int d = 0; d < D; ++d) {
            double num = 0;
            for (size_t p = 0; p < classes; ++p) num += weights[p]*double(float(v[(p*KH + h/8)*D + d]));
            out[row + d] = float(num/den);
        }
    }
    return out;
}
template<class S>
void short_case(int n, uint32_t end, int tile, float qscale, bool large_cache = false, bool uniform = false) {
    auto a = shape(n, end);
    auto q = queries(n, uniform ? 0.f : qscale);
    std::vector<S> k(size_t(end)*KH*D), v(k.size());
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = S(sample(i, 3)*(large_cache ? 262144.f : .25f));
        v[i] = S(sample(i, 7)*(large_cache ? 262144.f : 1.f));
    }
    Device<float> dq(q), out(q.size()), scalar(q.size()), prod(q.size()); Device<S> dk(k), dv(v);
    Device<uint32_t> dp(positions(a)); const auto f = production_shape(a);
    const size_t fbytes = fast_attention_workspace_bytes(f);
    Device<unsigned char> fws(std::max(size_t(256), fbytes));
    BlasAttentionConfig c; c.enabled = true; c.max_queries = n; c.tile_tokens = tile;
    const size_t bytes = BlasAttention::workspace_bytes(c);
    Device<unsigned char> ws(bytes), sws(attention_prefill_workspace_bytes(a));
    Stream stream;
    rejects([&] { auto disabled = c; disabled.enabled = false; BlasAttention bad(disabled, ws.p, bytes, stream.s); });
    rejects([&] { BlasAttention bad(c, ws.p, bytes-1, stream.s); });
    rejects([&] { BlasAttention bad(c, ws.p+1, bytes, stream.s); });
    BlasAttention candidate(c, ws.p, bytes, stream.s); Drain drain{stream.s};
    rejects([&] { candidate.enqueue(dq.p, dk.p, dv.p, dq.p, a); });
    rejects([&] { candidate.enqueue(nullptr, dk.p, dv.p, out.p, a); });
    auto local = a; local.window = 1024;
    rejects([&] { candidate.enqueue(dq.p, dk.p, dv.p, out.p, local); });
    candidate.enqueue(dq.p, dk.p, dv.p, out.p, a);
    attention_prefill(dq.p, dk.p, dv.p, scalar.p, sws.p, sws.size, a, stream.s);
    fast_attention(dq.p, dk.p, dv.p, dp.p, prod.p, fws.p, fbytes, f, stream.s);
    check(hipStreamSynchronize(stream.s));
    auto actual = out.get();
    std::vector<float> ref;
    if (uniform) {
        // Independent uniform-attention prefix mean for the N=512 boundary.
        ref.resize(q.size()); std::vector<double> sum(KH*D, 0);
        for (uint32_t p = 0; p < end; ++p) {
            for (int j = 0; j < KH*D; ++j) sum[j] += float(v[size_t(p)*KH*D+j]);
            if (p >= a.start_position) for (int h = 0; h < H; ++h) for (int d = 0; d < D; ++d)
                ref[(size_t(p-a.start_position)*H+h)*D+d] = float(sum[h/8*D+d]/(p+1));
        }
    } else ref = oracle(q, k, v, a);
    const float atol = large_cache ? .08f : 3e-5f, rtol = 8e-5f;
    near(actual, ref, atol, rtol, "candidate/oracle");
    near(scalar.get(), ref, atol, rtol, "scalar/oracle");
    near(prod.get(), ref, atol, rtol, "production fast_attention/oracle");
    // Reuse scratch without clearing it, then check strict future-value masking.
    if (n > 1) {
        for (uint32_t p = a.start_position+1; p < end; ++p)
            std::fill_n(v.begin()+size_t(p)*KH*D, KH*D, S(123.f));
        dv.put(v); candidate.enqueue(dq.p, dk.p, dv.p, out.p, a); check(hipStreamSynchronize(stream.s));
        const auto changed = out.get();
        near(std::vector<float>(changed.begin(), changed.begin()+H*D),
             std::vector<float>(actual.begin(), actual.begin()+H*D), 0, 0, "causal invariance");
    }
    std::cout << "PASS short storage_bits=" << sizeof(S)*8 << " N=" << n << " end=" << end << " tile=" << tile << '\n';
}
void nonrepresentable() {
    auto a = shape(1, 2);
    std::vector<float> q(H*D, 0);
    std::vector<__half> k(2*KH*D, __half(0.f)), v(k.size());
    const float base = 1.f + std::ldexp(1.f, -12);
    const float x = base + std::ldexp(1.f, -23);
    // Two components h=half(x), l=half((x-h)*4096) lose the final FP32 bit.
    const float hi = float(__half(x)), lo = float(__half((x-hi)*4096.f));
    expect(hi + lo/4096.f != x);
    for (int h = 0; h < H; ++h) { q[h*D] = x; q[h*D+1] = -base; }
    for (int p = 0; p < 2; ++p) for (int h = 0; h < KH; ++h) {
        // Powers of two keep the full FP32 products exact under cancellation.
        const float sign = (p == h ? 1.f : -1.f);
        k[(p*KH+h)*D] = k[(p*KH+h)*D+1] = __half(sign*8192.f);
        for (int d = 0; d < D; ++d) v[(p*KH+h)*D+d] = __half(sign*.5f);
    }
    const auto ref = oracle(q, k, v, a);
    expect(std::abs(ref[0]) > 4e-4f);
    Device<float> dq(q), out(q.size()); Device<__half> dk(k), dv(v);
    BlasAttentionConfig c; c.enabled = true; c.max_queries = 1; c.tile_tokens = 256;
    Device<unsigned char> ws(BlasAttention::workspace_bytes(c));
    Stream stream; BlasAttention candidate(c, ws.p, ws.size, stream.s); Drain drain{stream.s};
    candidate.enqueue(dq.p, dk.p, dv.p, out.p, a); check(hipStreamSynchronize(stream.s));
    near(out.get(), ref, 3e-5f, 8e-5f, "nonrepresentable cancellation/oracle");
    // A second query reuses scratch with values that cannot be represented even
    // by finite FP16 components, but have ordinary finite FP32 products.
    for (int h = 0; h < H; ++h) { q[h*D] = std::ldexp(1.f, 30); q[h*D+1] = -std::ldexp(1.f, 30); }
    dq.put(q); candidate.enqueue(dq.p, dk.p, dv.p, out.p, a); check(hipStreamSynchronize(stream.s));
    near(out.get(), oracle(q, k, v, a), 3e-5f, 8e-5f, "wide query cancellation/oracle");
    std::cout << "PASS nonrepresentable queries\n";
}
}
int main(int argc, char** argv) { try {
    std::cout << std::unitbuf;
    host_contract();
    if (argc < 2 || std::string(argv[1]) == "--host-only") {
        std::cout << "GPU correctness NOT_RUN; pass --gpu-test\n";
        return 0;
    }
    expect(argc == 2 && std::string(argv[1]) == "--gpu-test");
    short_case<float>(1, 1, 256, .125f);
    short_case<__half>(7, 258, 256, .125f);
    short_case<float>(3, 771, 256, 8.f);
    short_case<__half>(17, 17, 2048, 8.f);
    short_case<float>(2, 4097, 2048, 1.f);
    short_case<__half>(2, 4097, 2048, .125f);
    short_case<float>(2, 5, 256, 262144.f);
    short_case<__half>(2, 5, 256, 262144.f);
    short_case<float>(2, 5, 256, 1e-6f, true);
    short_case<__half>(512, 512, 256, 0.f, false, true);
    nonrepresentable();
    check(hipDeviceSynchronize());
    std::cout << "PASS synthetic GPU gates; real model/four-session capacity NOT_RUN\n";
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; } }
