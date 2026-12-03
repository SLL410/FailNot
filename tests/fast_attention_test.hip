#include "g4/fast_attention.hpp"
#include "g4/gpu_arch.hpp"
#include "g4/decode_gqa.hpp"
#include "g4/decode_qkv.hpp"
#include "g4/fast_misc.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// Consolidated correctness test for live src/fast_attention.hip kernels:
// fast_attention (single + separate_caches batched), fast_kv_copy, and fast_attention_local32.
namespace {
using namespace g4::gpu;
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
template<class T> struct Device {
    T* p = nullptr;
    size_t count;
    explicit Device(size_t n) : count(n) {
        if (n) check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& x) {
        require(x.size() <= count, "upload shape");
        check(hipMemcpy(p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> x(count);
        check(hipMemcpy(x.data(), p, count * sizeof(T), hipMemcpyDeviceToHost));
        return x;
    }
};
struct Stream {
    hipStream_t s = nullptr;
    Stream() { check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking)); }
    ~Stream() { if (s) { (void)hipStreamSynchronize(s); (void)hipStreamDestroy(s); } }
};
float sample(uint64_t i) {
    i += 0x9e3779b97f4a7c15ULL;
    i = (i ^ (i >> 30)) * 0xbf58476d1ce4e5b9ULL;
    i = (i ^ (i >> 27)) * 0x94d049bb133111ebULL;
    return float(int((i ^ (i >> 31)) & 65535) - 32768) / 32768.f;
}
template<class S> float as_float(S x) { return float(x); }
template<> float as_float(__half x) { return __half2float(x); }
template<class S> S convert(float x) { return S(x); }
template<> __half convert(float x) { return __float2half_rn(x); }

FastAttention shape(int dim, int kv_heads, int n, uint32_t bound,
                    uint32_t window = 0, bool ring = false, int splits = 0) {
    FastAttention a;
    a.key_dim = a.value_dim = dim; a.kv_heads = kv_heads; a.queries = n;
    a.position_upper_bound = bound; a.window = window; a.ring = ring;
    a.capacity = ring ? std::min(bound, window + uint32_t(n) - 1) : bound;
    a.splits = splits;
    return a;
}
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "host validation did not reject invalid shape");
}
void host_validation() {
    auto a = shape(256, 8, 1, 1024, 1024, true);
    require(fast_attention_splits(a) == 4, "automatic split count");
    require(fast_attention_workspace_bytes(a) == size_t(16 * 4 * 258 * 4), "scratch size");
    a.splits = 1; require(fast_attention_workspace_bytes(a) == 0, "direct scratch");
    for (int splits : {32, 64, 128}) {
        a.splits = splits;
        require(fast_attention_workspace_bytes(a) == size_t(16 * splits * 258 * 4), "explicit splits");
    }
    a.splits = 129; rejects([&] { fast_attention_workspace_bytes(a); });
    a = shape(512, 2, 1, 262144);
    require(fast_attention_splits(a) == 32, "automatic split cap must remain 32");
    a = shape(256, 8, 1, 1024, 1024, true); a.position_upper_bound = 0;
    require(fast_attention_splits(a) == 4, "capacity-only ring");
    require(fast_attention_workspace_bytes(1, 16, 256, 1024) >= fast_attention_workspace_bytes(a), "conservative scratch");
    a = shape(512, 2, 512, 262144, 1024, true);
    require(a.capacity == 1535 && fast_attention_splits(a) == 1, "prefill ring bound");
    --a.capacity; rejects([&] { fast_attention_workspace_bytes(a); });
    a = shape(256, 8, 1, 128); a.capacity = 127; rejects([&] { fast_attention_workspace_bytes(a); });
    a = shape(256, 8, 1, 128); a.key_dim = 128; rejects([&] { fast_attention_workspace_bytes(a); });
    a = shape(256, 8, 1, 128); a.kv_heads = 3; rejects([&] { fast_attention_workspace_bytes(a); });
    a = shape(256, 8, 1, 128); a.queries = 513; rejects([&] { fast_attention_workspace_bytes(a); });
    // Separate-caches host contract.
    FastAttention b;
    b.query_heads = 4; b.kv_heads = 2; b.key_dim = b.value_dim = 256;
    b.queries = 4; b.capacity = 1024; b.window = 1024; b.ring = true;
    b.separate_caches = true; b.splits = 32;
    require(fast_attention_splits(b) == 32, "separate-cache ring fits one window");
    require(fast_attention_workspace_bytes(b) == size_t(4 * 4 * 32 * 258 * 4), "batch scratch extent");
    b.separate_caches = false; rejects([&] { (void)fast_attention_workspace_bytes(b); });
    b.separate_caches = true; b.queries = 5; rejects([&] { (void)fast_attention_workspace_bytes(b); });
    b.queries = 0; rejects([&] { (void)fast_attention_workspace_bytes(b); });
    a = shape(256, 8, 1, 128);
    rejects([&] { fast_attention(nullptr, static_cast<const float*>(nullptr),
        static_cast<const float*>(nullptr), nullptr, nullptr, nullptr, 0, a); });
    std::puts("PASS fast_attention host validation");
}

template<class S> struct Fixture {
    FastAttention a;
    std::vector<uint32_t> positions;
    std::vector<float> q;
    std::vector<S> k, v;
    Device<float> dq, out;
    Device<S> dk, dv;
    Device<uint32_t> dp;
    Device<unsigned char> scratch;
    explicit Fixture(FastAttention args, uint32_t first, float qscale = .2f)
        : a(args), positions(a.queries),
          q(size_t(a.queries) * a.query_heads * a.key_dim),
          k(size_t(a.capacity) * a.kv_heads * a.key_dim),
          v(size_t(a.capacity) * a.kv_heads * a.value_dim),
          dq(q.size()), out(size_t(a.queries) * a.query_heads * a.value_dim),
          dk(k.size()), dv(v.size()), dp(positions.size()),
          scratch(fast_attention_workspace_bytes(a)) {
        for (int row = 0; row < a.queries; ++row) positions[row] = first + row;
        for (size_t i = 0; i < q.size(); ++i) q[i] = qscale * sample(i + 101);
        const uint32_t end = positions.back() + 1;
        const uint32_t begin = a.ring && end > a.capacity ? end - a.capacity : 0;
        for (uint32_t p = begin; p < end; ++p) {
            const uint32_t slot = a.ring ? p % a.capacity : p;
            for (int h = 0; h < a.kv_heads; ++h) {
                for (int d = 0; d < a.key_dim; ++d) {
                    const uint64_t abs = (uint64_t(p) * a.kv_heads + h) * a.key_dim + d;
                    k[(size_t(slot) * a.kv_heads + h) * a.key_dim + d] = convert<S>(.4f * sample(abs + 200003));
                }
                for (int d = 0; d < a.value_dim; ++d) {
                    const uint64_t abs = (uint64_t(p) * a.kv_heads + h) * a.value_dim + d;
                    v[(size_t(slot) * a.kv_heads + h) * a.value_dim + d] = convert<S>(sample(abs + 300007));
                }
            }
        }
        dq.put(q); dk.put(k); dv.put(v); dp.put(positions);
    }
    void run(hipStream_t stream = nullptr) {
        fast_attention(dq.p, dk.p, dv.p, dp.p, out.p, scratch.p, scratch.count, a, stream);
    }
    void compare(const std::vector<float>& actual) const {
        for (int row = 0; row < a.queries; ++row) {
            if (a.queries > 64 && row != 0 && row != 1 && row != a.queries / 2 && row != a.queries - 1) continue;
            const uint32_t end = positions[row] + 1;
            uint32_t begin = a.kv_begin;
            if (a.window && end > a.window) begin = std::max(begin, end - a.window);
            begin = std::min(begin, end);
            for (int head = 0; head < a.query_heads; ++head) {
                const int kh = head / (a.query_heads / a.kv_heads);
                std::vector<double> scores(end - begin), expected(a.value_dim);
                double m = -std::numeric_limits<double>::infinity(), den = 0;
                for (uint32_t p = begin; p < end; ++p) {
                    const uint32_t slot = a.ring ? p % a.capacity : p;
                    double score = 0;
                    for (int d = 0; d < a.key_dim; ++d)
                        score += double(q[(size_t(row) * a.query_heads + head) * a.key_dim + d]) *
                                 as_float(k[(size_t(slot) * a.kv_heads + kh) * a.key_dim + d]);
                    scores[p - begin] = score; m = std::max(m, score);
                }
                for (uint32_t p = begin; p < end; ++p) {
                    const double prob = std::exp(scores[p - begin] - m); den += prob;
                    const uint32_t slot = a.ring ? p % a.capacity : p;
                    for (int d = 0; d < a.value_dim; ++d)
                        expected[d] += prob * as_float(v[(size_t(slot) * a.kv_heads + kh) * a.value_dim + d]);
                }
                for (int d = 0; d < a.value_dim; ++d) {
                    const double want = den ? expected[d] / den : 0;
                    const float got = actual[(size_t(row) * a.query_heads + head) * a.value_dim + d];
                    const double err = std::abs(got - want);
                    if (!std::isfinite(got) || err > 1e-3 || err > 5e-5 + 5e-4 * std::abs(want))
                        throw std::runtime_error("fast_attention FP64 oracle mismatch");
                }
            }
        }
    }
};

template<class S> void core_correctness() {
    for (int dim : {256, 512}) {
        const int kvh = dim == 256 ? 8 : 2;
        for (uint32_t p : {0u, 31u, 64u, 127u, 256u, 1023u}) {
            Fixture<S> f(shape(dim, kvh, 1, p + 1), p);
            f.run(); f.compare(f.out.get());
        }
        for (int splits : {1, 3, 32, 64}) {
            Fixture<S> f(shape(dim, kvh, 1, 2049, 0, false, splits), 1537);
            f.run(); auto first = f.out.get(); f.compare(first);
            f.run(); auto second = f.out.get();
            require(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0, "nondeterministic split");
        }
        for (uint32_t p : {0u, 1023u, 1024u, 2053u, 200000u}) {
            Fixture<S> f(shape(dim, kvh, 1, p + 1, 1024, true), p);
            if (p >= 1023) f.a.position_upper_bound = 0;
            f.run(); f.compare(f.out.get());
        }
        for (int n : {7, 33, 512}) {
            Fixture<S> f(shape(dim, kvh, n, 4096, 1024, true), 1731);
            f.run(); f.compare(f.out.get());
        }
        Fixture<S> sharp(shape(dim, kvh, 5, 256, 0, false, 3), 123, 10.f);
        sharp.run(); sharp.compare(sharp.out.get());
        Fixture<S> empty(shape(dim, kvh, 1, 1024), 13);
        empty.a.kv_begin = 30; empty.run(); empty.compare(empty.out.get());
        Fixture<S> invalid(shape(dim, kvh, 1, 1024), 13);
        invalid.dp.put(std::vector<uint32_t>{1024}); invalid.run();
        for (float x : invalid.out.get()) require(std::isnan(x), "invalid position must yield NaN");
    }
    auto a = shape(256, 8, 9, 1024); a.value_dim = 512;
    Fixture<S> mixed(a, 65); mixed.run(); mixed.compare(mixed.out.get());
    a = shape(512, 2, 7, 1024); a.value_dim = 256;
    Fixture<S> rev(a, 63); rev.run(); rev.compare(rev.out.get());
}

template<class S> void graph_and_kv_copy(bool ring) {
    auto a = shape(256, 8, 1, 4096, ring ? 1024 : 0, ring);
    Fixture<S> f(a, ring ? 2053 : 17);
    f.a.position_upper_bound = 0;
    const size_t nk = size_t(a.kv_heads) * a.key_dim, nv = size_t(a.kv_heads) * a.value_dim;
    std::vector<float> k(nk), v(nv);
    for (size_t i = 0; i < nk; ++i) k[i] = .3f * sample(i + 17);
    for (size_t i = 0; i < nv; ++i) v[i] = .7f * sample(i + 19);
    Device<float> dk(nk), dv(nv); dk.put(k); dv.put(v);
    Stream stream;
    hipGraph_t graph; hipGraphExec_t exec;
    check(hipStreamBeginCapture(stream.s, hipStreamCaptureModeGlobal));
    fast_kv_copy(dk.p, dv.p, f.dk.p, f.dv.p, f.dp.p, 1, a.kv_heads, a.key_dim, a.value_dim, a.capacity, ring, stream.s);
    f.run(stream.s);
    check(hipStreamEndCapture(stream.s, &graph));
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
        const uint32_t p = f.positions[0], slot = ring ? p % a.capacity : p;
        for (size_t i = 0; i < nk; ++i) f.k[size_t(slot) * nk + i] = convert<S>(k[i]);
        for (size_t i = 0; i < nv; ++i) f.v[size_t(slot) * nv + i] = convert<S>(v[i]);
        check(hipGraphLaunch(exec, stream.s)); check(hipStreamSynchronize(stream.s));
        f.compare(f.out.get());
        if (replay == 0) { ++f.positions[0]; f.dp.put(f.positions); }
    }
    check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph));
}

template<class S> void separate_caches_batch(int batch, int kd, int vd, uint32_t capacity, bool ring, int splits) {
    FastAttention a;
    a.query_heads = 4; a.kv_heads = 2; a.key_dim = kd; a.value_dim = vd;
    a.queries = batch; a.capacity = capacity; a.window = ring ? 1024 : 0; a.ring = ring;
    a.splits = splits; a.separate_caches = true;
    const size_t stride = size_t(capacity) * a.kv_heads * std::max(kd, vd) + 16;
    const size_t qstride = size_t(a.query_heads) * kd, ostride = size_t(a.query_heads) * vd;
    std::vector<S> k(size_t(batch) * stride), v(k.size());
    for (int s = 0; s < batch; ++s) for (size_t i = 0; i < stride; ++i) {
        k[size_t(s) * stride + i] = convert<S>(.07f * sample(i + s * 1171) + .01f * s);
        v[size_t(s) * stride + i] = convert<S>(.3f * sample(i + s * 2213) + .2f * s);
    }
    Device<S> dk(k.size()), dv(v.size()); dk.put(k); dv.put(v);
    Device<float> dq(size_t(batch) * qstride), reference(size_t(batch) * ostride), output(size_t(batch) * ostride + 32);
    Device<uint32_t> dp(batch);
    const size_t bytes = fast_attention_workspace_bytes(a);
    Device<unsigned char> scratch(bytes);
    Stream stream;
    std::vector<float> q(size_t(batch) * qstride);
    std::vector<uint32_t> positions(batch);
    for (int row = 0; row < batch; ++row) {
        const int sess = batch - 1 - row;
        a.cache_row_offsets[row] = uint64_t(sess) * stride;
        positions[row] = ring ? capacity * 3 + 7 + sess * 43 : capacity - 1 - sess * 19;
        for (size_t i = 0; i < qstride; ++i) q[size_t(row) * qstride + i] = .15f * sample(i + sess * 7919);
    }
    dq.put(q); dp.put(positions);
    auto single = a; single.queries = 1; single.separate_caches = false;
    for (auto& off : single.cache_row_offsets) off = UINT64_MAX;
    for (int row = 0; row < batch; ++row) {
        const size_t off = a.cache_row_offsets[row];
        fast_attention(dq.p + size_t(row) * qstride, dk.p + off, dv.p + off, dp.p + row,
            reference.p + size_t(row) * ostride, scratch.p, bytes, single, stream.s);
    }
    const size_t count = size_t(batch) * ostride;
    std::vector<float> expected(count), actual(count);
    check(hipStreamSynchronize(stream.s));
    check(hipMemcpy(expected.data(), reference.p, count * 4, hipMemcpyDeviceToHost));
    check(hipMemsetAsync(output.p, 0xcd, (count + 32) * 4, stream.s));
    fast_attention(dq.p, dk.p, dv.p, dp.p, output.p + 16, scratch.p, bytes, a, stream.s);
    check(hipStreamSynchronize(stream.s));
    check(hipMemcpy(actual.data(), output.p + 16, count * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
        require(std::isfinite(expected[i]) && std::isfinite(actual[i]), "nonfinite batch output");
        if (std::memcmp(&expected[i], &actual[i], 4) != 0) {
            throw std::runtime_error("separate_caches differs bitwise from C1: batch=" + std::to_string(batch) +
                " i=" + std::to_string(i) + " exp=" + std::to_string(expected[i]) + " act=" + std::to_string(actual[i]));
        }
    }
    uint32_t guard[32];
    check(hipMemcpy(guard, output.p, 64, hipMemcpyDeviceToHost));
    check(hipMemcpy(guard + 16, output.p + 16 + count, 64, hipMemcpyDeviceToHost));
    for (auto word : guard) require(word == 0xcdcdcdcd, "batch output guard overwritten");
}

__device__ float dev_sample(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; x ^= x >> 31;
    return float(int(x & 65535) - 32768) / 32768.f;
}
template<class T> __global__ void dev_init(T* x, size_t n, float scale, uint64_t seed) {
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < n; i += size_t(gridDim.x) * 256)
        x[i] = T(scale * dev_sample(i + seed));
}
void local32_correctness(int c) {
    FastAttention a;
    a.key_dim = a.value_dim = 256; a.kv_heads = 8; a.queries = c;
    a.capacity = 1535; a.window = 1024; a.ring = true; a.splits = 32;
    a.position_upper_bound = 200001; a.separate_caches = true;
    const size_t stride = size_t(1535) * 8 * 256 + 16, kvcount = 7 * stride;
    const size_t qcount = size_t(c) * 4096, records = size_t(c) * 16 * 32 * 258;
    const int slots[4] = {3, 0, 6, 2};
    for (int r = 0; r < c; ++r) a.cache_row_offsets[r] = uint64_t(slots[r]) * stride;
    Stream stream;
    Device<__half> k(kvcount), v(kvcount);
    Device<float> q(qcount), bo(qcount), co(qcount + 32), bs(records), cs(records + 32);
    Device<uint32_t> pos(c);
    dev_init<<<1024, 256, 0, stream.s>>>(k.p, k.count, .75f, 31);
    dev_init<<<1024, 256, 0, stream.s>>>(v.p, v.count, .5f, 917);
    auto verify = [&] {
        check(hipMemsetAsync(co.p, 0xcd, co.count * 4, stream.s));
        check(hipMemsetAsync(cs.p, 0xcd, cs.count * 4, stream.s));
        fast_attention(q.p, k.p, v.p, pos.p, bo.p, bs.p, records * 4, a, stream.s);
        fast_attention_local32(q.p, k.p, v.p, pos.p, co.p + 16, cs.p + 16, records * 4, a, stream.s);
        check(hipStreamSynchronize(stream.s));
        auto exact = [&](const float* x, const float* y, size_t n) {
            std::vector<uint32_t> bx(n), cx(n);
            check(hipMemcpy(bx.data(), x, n * 4, hipMemcpyDeviceToHost));
            check(hipMemcpy(cx.data(), y, n * 4, hipMemcpyDeviceToHost));
            require(bx == cx, "local32 bitwise mismatch");
        };
        exact(bo.p, co.p + 16, qcount);
        exact(bs.p, cs.p + 16, records);
        for (auto ptr : {co.p, cs.p}) {
            const size_t n = ptr == co.p ? qcount : records;
            uint32_t g[32];
            check(hipMemcpy(g, ptr, 64, hipMemcpyDeviceToHost));
            check(hipMemcpy(g + 16, ptr + 16 + n, 64, hipMemcpyDeviceToHost));
            for (auto x : g) require(x == 0xcdcdcdcd, "local32 guard overwritten");
        }
    };
    std::vector<uint32_t> positions(c);
    auto set_pos = [&](uint32_t p) {
        for (int r = 0; r < c; ++r) positions[r] = p - std::min(p, uint32_t(r * 37));
        pos.put(positions);
    };
    for (float scale : {0.f, 1.25f, 32.f}) {
        dev_init<<<128, 256, 0, stream.s>>>(q.p, q.count, scale, 411);
        for (uint32_t p : {0u, 63u, 1023u, 1024u, 1534u, 1535u, 12003u, 199999u}) {
            set_pos(p); a.kv_begin = 0; verify();
        }
    }
    set_pos(199999);
    for (uint32_t begin : {199998u, 200000u}) { a.kv_begin = begin; verify(); }
    a.kv_begin = 0;
    positions.back() = a.position_upper_bound; pos.put(positions); verify();
    if (c == 1) { a.separate_caches = false; set_pos(199999); verify(); }
}

__global__ void dev_init_q4(unsigned char* w, size_t n_blocks, uint64_t seed) {
    for (size_t b = size_t(blockIdx.x) * 256 + threadIdx.x; b < n_blocks; b += size_t(gridDim.x) * 256) {
        unsigned char* p = w + b * 18;
        const __half sc = __float2half_rn(0.0625f * (0.25f + fabsf(dev_sample(b + seed))));
        const __half_raw raw = sc;
        p[0] = static_cast<unsigned char>(raw.x & 0xffu);
        p[1] = static_cast<unsigned char>((raw.x >> 8) & 0xffu);
        uint64_t h = (b + seed) * 0x9e3779b97f4a7c15ULL;
        for (int j = 0; j < 16; ++j) {
            h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
            p[2 + j] = static_cast<unsigned char>((h >> 24) & 0xffu);
        }
    }
}

template<int Batch>
__global__ __launch_bounds__(128) void ref_packed4_gemv(
    const unsigned char* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, offset = (lane & 3) * 4;
    const size_t row = size_t(blockIdx.x) * 4 + size_t(wave);
    if (row >= size_t(rows)) return;
    const int blocks = cols / 32;
    const unsigned char* ww = w + row * size_t(blocks) * 18;
    float acc[Batch][4]{};
#pragma unroll 2
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const unsigned char* blk = ww + size_t(qb) * 18;
        uint16_t sbits;
        __builtin_memcpy(&sbits, __builtin_assume_aligned(blk, 2), 2);
        __half_raw raw; raw.x = sbits;
        const __half hs = raw;
        const float d = __half2float(hs);
        uint32_t q;
        __builtin_memcpy(&q, __builtin_assume_aligned(blk + 2 + offset, 2), 4);
        const uint32_t qs = q ^ 0x88888888u;
        float a[8] = {
            d * float(int32_t(qs << 28) >> 28), d * float(int32_t(qs << 20) >> 28),
            d * float(int32_t(qs << 12) >> 28), d * float(int32_t(qs << 4) >> 28),
            d * float(int32_t(qs << 24) >> 28), d * float(int32_t(qs << 16) >> 28),
            d * float(int32_t(qs << 8) >> 28),  d * float(int32_t(qs) >> 28)
        };
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Batch; ++b) {
            const float* xx = x + size_t(b) * cols + col;
            float4 lo, hi;
            __builtin_memcpy(&lo, xx, 16);
            __builtin_memcpy(&hi, xx + 16, 16);
            acc[b][0] = __builtin_fmaf(a[0], lo.x, acc[b][0]);
            acc[b][1] = __builtin_fmaf(a[1], lo.y, acc[b][1]);
            acc[b][2] = __builtin_fmaf(a[2], lo.z, acc[b][2]);
            acc[b][3] = __builtin_fmaf(a[3], lo.w, acc[b][3]);
            acc[b][0] = __builtin_fmaf(a[4], hi.x, acc[b][0]);
            acc[b][1] = __builtin_fmaf(a[5], hi.y, acc[b][1]);
            acc[b][2] = __builtin_fmaf(a[6], hi.z, acc[b][2]);
            acc[b][3] = __builtin_fmaf(a[7], hi.w, acc[b][3]);
        }
    }
#pragma unroll
    for (int b = 0; b < Batch; ++b) {
        float v = (acc[b][0] + acc[b][1]) + (acc[b][2] + acc[b][3]);
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) v += __shfl_down(v, delta, 32);
        if (!lane) y[size_t(b) * rows + row] = v;
    }
}

template<int Batch>
__global__ __launch_bounds__(128) void ref_packed4_qkv(
    const unsigned char* __restrict__ qw, const unsigned char* __restrict__ kw,
    const unsigned char* __restrict__ vw, const float* __restrict__ x,
    float* __restrict__ qout, float* __restrict__ kout, float* __restrict__ vout,
    int q_rows, int kv_rows, int cols, bool has_v) {
    const uint32_t q_tiles = uint32_t(q_rows / 4), kv_tiles = uint32_t(kv_rows / 4);
    uint32_t tile = blockIdx.x;
    const unsigned char* w = qw;
    float* y = qout;
    int rows = q_rows;
    if (tile >= q_tiles) {
        tile -= q_tiles;
        if (has_v && tile >= kv_tiles) {
            tile -= kv_tiles; w = vw; y = vout;
        } else {
            w = kw; y = kout;
        }
        rows = kv_rows;
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, offset = (lane & 3) * 4;
    const size_t row = size_t(tile) * 4 + size_t(wave);
    const int blocks = cols / 32;
    const unsigned char* ww = w + row * size_t(blocks) * 18;
    float acc[Batch][4]{};
#pragma unroll 2
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const unsigned char* blk = ww + size_t(qb) * 18;
        uint16_t sbits;
        __builtin_memcpy(&sbits, __builtin_assume_aligned(blk, 2), 2);
        __half_raw raw; raw.x = sbits;
        const __half hs = raw;
        const float d = __half2float(hs);
        uint32_t q;
        __builtin_memcpy(&q, __builtin_assume_aligned(blk + 2 + offset, 2), 4);
        const uint32_t qs = q ^ 0x88888888u;
        float a[8] = {
            d * float(int32_t(qs << 28) >> 28), d * float(int32_t(qs << 20) >> 28),
            d * float(int32_t(qs << 12) >> 28), d * float(int32_t(qs << 4) >> 28),
            d * float(int32_t(qs << 24) >> 28), d * float(int32_t(qs << 16) >> 28),
            d * float(int32_t(qs << 8) >> 28),  d * float(int32_t(qs) >> 28)
        };
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Batch; ++b) {
            const float* xx = x + size_t(b) * cols + col;
            float4 lo, hi;
            __builtin_memcpy(&lo, xx, 16);
            __builtin_memcpy(&hi, xx + 16, 16);
            acc[b][0] = __builtin_fmaf(a[0], lo.x, acc[b][0]);
            acc[b][1] = __builtin_fmaf(a[1], lo.y, acc[b][1]);
            acc[b][2] = __builtin_fmaf(a[2], lo.z, acc[b][2]);
            acc[b][3] = __builtin_fmaf(a[3], lo.w, acc[b][3]);
            acc[b][0] = __builtin_fmaf(a[4], hi.x, acc[b][0]);
            acc[b][1] = __builtin_fmaf(a[5], hi.y, acc[b][1]);
            acc[b][2] = __builtin_fmaf(a[6], hi.z, acc[b][2]);
            acc[b][3] = __builtin_fmaf(a[7], hi.w, acc[b][3]);
        }
    }
#pragma unroll
    for (int b = 0; b < Batch; ++b) {
        float v = (acc[b][0] + acc[b][1]) + (acc[b][2] + acc[b][3]);
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) v += __shfl_down(v, delta, 32);
        if (!lane) y[size_t(b) * rows + row] = v;
    }
}

void run_ref_qkv(int batch, const unsigned char* qw, const unsigned char* kw,
                 const unsigned char* vw, const float* x, float* q, float* k, float* v,
                 int q_rows, int kv_rows, bool has_v, hipStream_t s) {
    const int tiles = q_rows / 4 + (has_v ? 2 : 1) * (kv_rows / 4);
    if (batch == 4) ref_packed4_qkv<4><<<tiles, 128, 0, s>>>(qw, kw, vw, x, q, k, v, q_rows, kv_rows, 2816, has_v);
    else if (batch == 2) ref_packed4_qkv<2><<<tiles, 128, 0, s>>>(qw, kw, vw, x, q, k, v, q_rows, kv_rows, 2816, has_v);
    else ref_packed4_qkv<1><<<tiles, 128, 0, s>>>(qw, kw, vw, x, q, k, v, q_rows, kv_rows, 2816, has_v);
}
void run_ref_out(int batch, const unsigned char* ow, const float* att, float* out, int cols, hipStream_t s) {
    const int tiles = 2816 / 4;
    if (batch == 4) ref_packed4_gemv<4><<<tiles, 128, 0, s>>>(ow, att, out, 2816, cols);
    else if (batch == 2) ref_packed4_gemv<2><<<tiles, 128, 0, s>>>(ow, att, out, 2816, cols);
    else ref_packed4_gemv<1><<<tiles, 128, 0, s>>>(ow, att, out, 2816, cols);
}

void persistent_attn_case(int batch, bool full) {
    constexpr int H = 2816, QH = 16;
    const int D = full ? 512 : 256, KVH = full ? 2 : 8;
    const int splits = full ? 96 : 32;
    const uint32_t cap = full ? 2048u : 1535u;
    const size_t q_rows = size_t(QH) * D, kv_rows = size_t(KVH) * D;
    const size_t stride = size_t(cap) * KVH * D;
    const size_t kv_total = size_t(batch) * stride;
    Stream stream;
    Device<unsigned char> qw(q_rows * (H / 32) * 18), kw(kv_rows * (H / 32) * 18);
    Device<unsigned char> vw(full ? 18 : kv_rows * (H / 32) * 18), ow(size_t(H) * (q_rows / 32) * 18);
    Device<float> norm_in(size_t(batch) * H), qnw(D), knw(D), rope_factors(256), tables(size_t(batch) * 768);
    Device<float> q_ref(size_t(batch) * q_rows), k_ref(size_t(batch) * kv_rows), v_ref(size_t(batch) * kv_rows);
    Device<float> q_cand(size_t(batch) * q_rows), k_cand(size_t(batch) * kv_rows), v_cand(size_t(batch) * kv_rows);
    Device<float> att_ref(size_t(batch) * q_rows), att_cand(size_t(batch) * q_rows);
    Device<float> out_ref(size_t(batch) * H), out_cand(size_t(batch) * H);
    const size_t scratch_floats = size_t(batch) * QH * splits * (D + 2);
    Device<float> sc_ref(scratch_floats), sc_cand(scratch_floats);
    Device<__half> ck_ref(kv_total), cv_ref(kv_total), ck_cand(kv_total), cv_cand(kv_total);
    Device<uint32_t> pos(batch), grid_sync(2);

    dev_init_q4<<<256, 256, 0, stream.s>>>(qw.p, qw.count / 18, 101);
    dev_init_q4<<<256, 256, 0, stream.s>>>(kw.p, kw.count / 18, 202);
    if (!full) dev_init_q4<<<256, 256, 0, stream.s>>>(vw.p, vw.count / 18, 303);
    dev_init_q4<<<256, 256, 0, stream.s>>>(ow.p, ow.count / 18, 404);
    dev_init<<<64, 256, 0, stream.s>>>(norm_in.p, norm_in.count, 0.5f, 505);
    dev_init<<<16, 256, 0, stream.s>>>(qnw.p, qnw.count, 1.0f, 606);
    dev_init<<<16, 256, 0, stream.s>>>(knw.p, knw.count, 1.0f, 707);
    dev_init<<<512, 256, 0, stream.s>>>(ck_ref.p, ck_ref.count, 0.3f, 808);
    dev_init<<<512, 256, 0, stream.s>>>(cv_ref.p, cv_ref.count, 0.3f, 909);
    check(hipMemcpyAsync(ck_cand.p, ck_ref.p, kv_total * sizeof(__half), hipMemcpyDeviceToDevice, stream.s));
    check(hipMemcpyAsync(cv_cand.p, cv_ref.p, kv_total * sizeof(__half), hipMemcpyDeviceToDevice, stream.s));
    check(hipMemsetAsync(grid_sync.p, 0, 8, stream.s));
    std::vector<float> rf(256, 1e30f);
    for (int i = 0; i < 64; ++i) rf[i] = 1.f;
    rope_factors.put(rf);

    std::vector<uint32_t> host_pos(batch);
    for (int r = 0; r < batch; ++r)
        host_pos[r] = (full ? 1600u : 12000u) - uint32_t(r * 37);

    FastAttention fa;
    fa.query_heads = QH; fa.kv_heads = KVH; fa.key_dim = fa.value_dim = D;
    fa.queries = batch; fa.capacity = cap; fa.window = full ? 0u : 1024u; fa.ring = !full;
    fa.splits = splits; fa.separate_caches = batch > 1;
    fa.position_upper_bound = full ? cap : 200000u;
    DecodeCacheRows rows_off;
    for (int r = 0; r < batch; ++r) {
        const uint64_t off = uint64_t(batch - 1 - r) * stride;
        fa.cache_row_offsets[r] = off;
        rows_off.offsets[r] = off;
    }

    PersistentAttnParams pp;
    pp.norm_in = norm_in.p; pp.q_w = qw.p; pp.k_w = kw.p; pp.v_w = full ? nullptr : vw.p; pp.out_w = ow.p;
    pp.q_norm_w = qnw.p; pp.k_norm_w = knw.p; pp.positions = pos.p; pp.rope_tables = tables.p;
    pp.q_buf = q_cand.p; pp.k_buf = k_cand.p; pp.v_buf = full ? nullptr : v_cand.p;
    pp.cache_k = ck_cand.p; pp.cache_v = cv_cand.p;
    pp.att_buf = att_cand.p; pp.scratch = sc_cand.p; pp.scratch_bytes = sc_cand.count * 4;
    pp.out = out_cand.p; pp.grid_sync = grid_sync.p;
    pp.batch = batch; pp.full = full; pp.separate_caches = batch > 1;
    pp.capacity = cap; pp.position_upper_bound = fa.position_upper_bound; pp.splits = splits;
    for (int r = 0; r < batch; ++r) pp.cache_row_offsets[r] = fa.cache_row_offsets[r];

    auto run_unfused = [&] {
        run_ref_qkv(batch, qw.p, kw.p, vw.p, norm_in.p, q_ref.p, k_ref.p, v_ref.p, int(q_rows), int(kv_rows), !full, stream.s);
        if (batch == 1) {
            fast_qkv_transform(q_ref.p, k_ref.p, v_ref.p, ck_ref.p, cv_ref.p, pos.p, tables.p,
                qnw.p, knw.p, 1, QH, KVH, D, cap, !full, false, full, stream.s);
        } else {
            const DecodeQkv shape{batch, QH, KVH, D, cap, !full, full};
            fast_qkv_cache_batch(q_ref.p, k_ref.p, v_ref.p, ck_ref.p, cv_ref.p, pos.p, tables.p,
                qnw.p, knw.p, shape, rows_off, false, stream.s);
        }
        if (!full) {
            fast_attention_local32(q_ref.p, ck_ref.p, cv_ref.p, pos.p, att_ref.p, sc_ref.p, sc_ref.count * 4, fa, stream.s);
        } else {
            fast_attention_gqa_wave(q_ref.p, ck_ref.p, cv_ref.p, pos.p, att_ref.p, sc_ref.p, sc_ref.count * 4, fa, 8, stream.s);
        }
        run_ref_out(batch, ow.p, att_ref.p, out_ref.p, int(q_rows), stream.s);
    };
    auto check_outputs = [&](const char* tag) {
        check(hipStreamSynchronize(stream.s));
        auto r = out_ref.get(), c = out_cand.get();
        float max_abs = 0.f;
        size_t bad_i = 0;
        bool bitwise_ok = true;
        for (size_t i = 0; i < r.size(); ++i) {
            require(std::isfinite(r[i]) && std::isfinite(c[i]), "persistent_attn nonfinite output");
            const float diff = std::fabs(r[i] - c[i]);
            if (diff > max_abs) { max_abs = diff; bad_i = i; }
            if (std::memcmp(&r[i], &c[i], 4) != 0) bitwise_ok = false;
        }
        if (!bitwise_ok) {
            auto qr = q_ref.get(), qc = q_cand.get();
            auto ar = att_ref.get(), ac = att_cand.get();
            auto sr = sc_ref.get(), scv = sc_cand.get();
            auto ckr = ck_ref.get(), ckc = ck_cand.get();
            auto cvr = cv_ref.get(), cvc = cv_cand.get();
            float q_max = 0.f, a_max = 0.f, s_max = 0.f, ck_max = 0.f, cv_max = 0.f;
            size_t a_i = 0, s_i = 0;
            for (size_t i = 0; i < qr.size(); ++i) q_max = std::max(q_max, std::fabs(qr[i] - qc[i]));
            for (size_t i = 0; i < ar.size(); ++i) {
                const float d = std::fabs(ar[i] - ac[i]);
                if (d > a_max) { a_max = d; a_i = i; }
            }
            for (size_t i = 0; i < sr.size(); ++i) {
                const float d = std::fabs(sr[i] - scv[i]);
                if (d > s_max) { s_max = d; s_i = i; }
            }
            for (size_t i = 0; i < ckr.size(); ++i) {
                ck_max = std::max(ck_max, std::fabs(__half2float(ckr[i]) - __half2float(ckc[i])));
                cv_max = std::max(cv_max, std::fabs(__half2float(cvr[i]) - __half2float(cvc[i])));
            }
            const size_t s_rec = size_t(D + 2);
            const size_t s_d = s_i % s_rec, s_sp = (s_i / s_rec) % size_t(splits);
            const size_t s_rh = (s_i / s_rec) / size_t(splits);
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                "persistent_attn %s mismatch %s B=%d i=%zu got=%.7g ref=%.7g max_abs=%.3e "
                "q_max=%.3e ck_max=%.3e cv_max=%.3e sc_max=%.3e(rh=%zu sp=%zu d=%zu got=%.7g ref=%.7g) "
                "att_max=%.3e(rh=%zu d=%zu got=%.7g ref=%.7g)",
                full ? "global" : "local", tag, batch, bad_i, c[bad_i], r[bad_i], max_abs,
                q_max, ck_max, cv_max, s_max, s_rh, s_sp, s_d, scv[s_i], sr[s_i],
                a_max, a_i / size_t(D), a_i % size_t(D), ac[a_i], ar[a_i]);
            throw std::runtime_error(buf);
        }
    };

    // 2 consecutive direct calls
    for (int step = 0; step < 2; ++step) {
        pos.put(host_pos);
        prepare_rope_tables(pos.p, batch, tables.p, rope_factors.p, stream.s);
        run_unfused();
        decode_persistent_attn_layer(pp, stream.s);
        check_outputs(step == 0 ? "direct0" : "direct1");
        for (auto& p : host_pos) ++p;
    }

    // HIP Graph capture + 2 replays
    hipGraph_t ug = nullptr, cg = nullptr;
    hipGraphExec_t ue = nullptr, ce = nullptr;
    check(hipStreamBeginCapture(stream.s, hipStreamCaptureModeThreadLocal));
    run_unfused();
    check(hipStreamEndCapture(stream.s, &ug));
    check(hipGraphInstantiate(&ue, ug, nullptr, nullptr, 0));
    check(hipStreamBeginCapture(stream.s, hipStreamCaptureModeThreadLocal));
    decode_persistent_attn_layer(pp, stream.s);
    check(hipStreamEndCapture(stream.s, &cg));
    check(hipGraphInstantiate(&ce, cg, nullptr, nullptr, 0));
    for (int rep = 0; rep < 2; ++rep) {
        pos.put(host_pos);
        prepare_rope_tables(pos.p, batch, tables.p, rope_factors.p, stream.s);
        check(hipGraphLaunch(ue, stream.s));
        check(hipGraphLaunch(ce, stream.s));
        check_outputs(rep == 0 ? "graph0" : "graph1");
        for (auto& p : host_pos) ++p;
    }
    check(hipGraphExecDestroy(ue)); check(hipGraphDestroy(ug));
    check(hipGraphExecDestroy(ce)); check(hipGraphDestroy(cg));
    std::printf("PASS persistent_attn B=%d %s (direct x2 + graph x2)\n", batch, full ? "global" : "local");
}

void bench_persistent() {
    constexpr int H = 2816, QH = 16, trials = 5, iters = 40;
    Stream stream;
    Device<float> rope_factors(256);
    std::vector<float> rf(256, 1e30f);
    for (int i = 0; i < 64; ++i) rf[i] = 1.f;
    rope_factors.put(rf);
    for (int batch : {1, 2, 4}) {
        double loc_unfused_us = 0, loc_pers_us = 0, glob_unfused_us = 0, glob_pers_us = 0;
        for (bool full : {false, true}) {
            const int D = full ? 512 : 256, KVH = full ? 2 : 8;
            const int splits = full ? 96 : 32;
            const uint32_t cap = full ? 10240u : 1535u;
            const size_t q_rows = size_t(QH) * D, kv_rows = size_t(KVH) * D;
            const size_t stride = size_t(cap) * KVH * D;
            const size_t kv_total = size_t(batch) * stride;
            Device<unsigned char> qw(q_rows * (H / 32) * 18), kw(kv_rows * (H / 32) * 18);
            Device<unsigned char> vw(full ? 18 : kv_rows * (H / 32) * 18), ow(size_t(H) * (q_rows / 32) * 18);
            Device<float> norm_in(size_t(batch) * H), qnw(D), knw(D), tables(size_t(batch) * 768);
            Device<float> q_b(size_t(batch) * q_rows), k_b(size_t(batch) * kv_rows), v_b(size_t(batch) * kv_rows);
            Device<float> att_b(size_t(batch) * q_rows), out_b(size_t(batch) * H);
            Device<float> sc(size_t(batch) * QH * splits * (D + 2));
            Device<__half> ck(kv_total), cv(kv_total);
            Device<uint32_t> pos(batch), grid_sync(2);
            dev_init_q4<<<256, 256, 0, stream.s>>>(qw.p, qw.count / 18, 11);
            dev_init_q4<<<256, 256, 0, stream.s>>>(kw.p, kw.count / 18, 22);
            if (!full) dev_init_q4<<<256, 256, 0, stream.s>>>(vw.p, vw.count / 18, 33);
            dev_init_q4<<<256, 256, 0, stream.s>>>(ow.p, ow.count / 18, 44);
            dev_init<<<64, 256, 0, stream.s>>>(norm_in.p, norm_in.count, 0.5f, 55);
            dev_init<<<16, 256, 0, stream.s>>>(qnw.p, qnw.count, 1.0f, 66);
            dev_init<<<16, 256, 0, stream.s>>>(knw.p, knw.count, 1.0f, 77);
            dev_init<<<512, 256, 0, stream.s>>>(ck.p, ck.count, 0.3f, 88);
            dev_init<<<512, 256, 0, stream.s>>>(cv.p, cv.count, 0.3f, 99);
            check(hipMemsetAsync(grid_sync.p, 0, 8, stream.s));
            std::vector<uint32_t> host_pos(batch);
            for (int r = 0; r < batch; ++r) host_pos[r] = 9999u - uint32_t(r * 37);
            pos.put(host_pos);
            prepare_rope_tables(pos.p, batch, tables.p, rope_factors.p, stream.s);

            FastAttention fa;
            fa.query_heads = QH; fa.kv_heads = KVH; fa.key_dim = fa.value_dim = D;
            fa.queries = batch; fa.capacity = cap; fa.window = full ? 0u : 1024u; fa.ring = !full;
            fa.splits = splits; fa.separate_caches = batch > 1;
            fa.position_upper_bound = full ? cap : 200000u;
            DecodeCacheRows rows_off;
            for (int r = 0; r < batch; ++r) {
                const uint64_t off = uint64_t(r) * stride;
                fa.cache_row_offsets[r] = off;
                rows_off.offsets[r] = off;
            }
            PersistentAttnParams pp;
            pp.norm_in = norm_in.p; pp.q_w = qw.p; pp.k_w = kw.p; pp.v_w = full ? nullptr : vw.p; pp.out_w = ow.p;
            pp.q_norm_w = qnw.p; pp.k_norm_w = knw.p; pp.positions = pos.p; pp.rope_tables = tables.p;
            pp.q_buf = q_b.p; pp.k_buf = k_b.p; pp.v_buf = full ? nullptr : v_b.p;
            pp.cache_k = ck.p; pp.cache_v = cv.p;
            pp.att_buf = att_b.p; pp.scratch = sc.p; pp.scratch_bytes = sc.count * 4;
            pp.out = out_b.p; pp.grid_sync = grid_sync.p;
            pp.batch = batch; pp.full = full; pp.separate_caches = batch > 1;
            pp.capacity = cap; pp.position_upper_bound = fa.position_upper_bound; pp.splits = splits;
            for (int r = 0; r < batch; ++r) pp.cache_row_offsets[r] = fa.cache_row_offsets[r];

            hipGraph_t ug = nullptr, cg = nullptr;
            hipGraphExec_t ue = nullptr, ce = nullptr;
            check(hipStreamBeginCapture(stream.s, hipStreamCaptureModeThreadLocal));
            run_ref_qkv(batch, qw.p, kw.p, vw.p, norm_in.p, q_b.p, k_b.p, v_b.p, int(q_rows), int(kv_rows), !full, stream.s);
            if (batch == 1) {
                fast_qkv_transform(q_b.p, k_b.p, v_b.p, ck.p, cv.p, pos.p, tables.p,
                    qnw.p, knw.p, 1, QH, KVH, D, cap, !full, false, full, stream.s);
            } else {
                const DecodeQkv shape{batch, QH, KVH, D, cap, !full, full};
                fast_qkv_cache_batch(q_b.p, k_b.p, v_b.p, ck.p, cv.p, pos.p, tables.p,
                    qnw.p, knw.p, shape, rows_off, false, stream.s);
            }
            if (!full) fast_attention_local32(q_b.p, ck.p, cv.p, pos.p, att_b.p, sc.p, sc.count * 4, fa, stream.s);
            else fast_attention_gqa_wave(q_b.p, ck.p, cv.p, pos.p, att_b.p, sc.p, sc.count * 4, fa, 8, stream.s);
            run_ref_out(batch, ow.p, att_b.p, out_b.p, int(q_rows), stream.s);
            check(hipStreamEndCapture(stream.s, &ug));
            check(hipGraphInstantiate(&ue, ug, nullptr, nullptr, 0));

            check(hipStreamBeginCapture(stream.s, hipStreamCaptureModeThreadLocal));
            decode_persistent_attn_layer(pp, stream.s);
            check(hipStreamEndCapture(stream.s, &cg));
            check(hipGraphInstantiate(&ce, cg, nullptr, nullptr, 0));

            auto time_exec = [&](hipGraphExec_t exec) -> double {
                for (int w = 0; w < 5; ++w) check(hipGraphLaunch(exec, stream.s));
                check(hipStreamSynchronize(stream.s));
                hipEvent_t e0, e1;
                check(hipEventCreate(&e0)); check(hipEventCreate(&e1));
                std::vector<double> samples(trials);
                for (int t = 0; t < trials; ++t) {
                    check(hipEventRecord(e0, stream.s));
                    for (int i = 0; i < iters; ++i) check(hipGraphLaunch(exec, stream.s));
                    check(hipEventRecord(e1, stream.s));
                    check(hipEventSynchronize(e1));
                    float ms = 0.f;
                    check(hipEventElapsedTime(&ms, e0, e1));
                    samples[t] = (double(ms) * 1000.0) / iters;
                }
                check(hipEventDestroy(e0)); check(hipEventDestroy(e1));
                std::sort(samples.begin(), samples.end());
                return samples[trials / 2];
            };
            const double u_us = time_exec(ue);
            const double p_us = time_exec(ce);
            if (!full) { loc_unfused_us = u_us; loc_pers_us = p_us; }
            else { glob_unfused_us = u_us; glob_pers_us = p_us; }
            check(hipGraphExecDestroy(ue)); check(hipGraphDestroy(ug));
            check(hipGraphExecDestroy(ce)); check(hipGraphDestroy(cg));
        }
        const double d_loc = (loc_pers_us - loc_unfused_us) * 25.0 / 1000.0;
        const double d_glob = (glob_pers_us - glob_unfused_us) * 5.0 / 1000.0;
        std::printf("BENCH persistent_attn P=10k B=%d: local unfused=%.2f us persistent=%.2f us (25L delta=%+.3f ms) | global unfused=%.2f us persistent=%.2f us (5L delta=%+.3f ms) | 30L total delta=%+.3f ms\n",
            batch, loc_unfused_us, loc_pers_us, d_loc, glob_unfused_us, glob_pers_us, d_glob, d_loc + d_glob);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        host_validation();
        if (argc == 2 && std::strcmp(argv[1], "--host-only") == 0) return 0;
        const bool bench = (argc == 2 && std::strcmp(argv[1], "--bench-persistent") == 0);
        require(argc == 1 || bench, "usage: fast_attention_test [--host-only | --bench-persistent]");
        hipDeviceProp_t props{}; check(hipGetDeviceProperties(&props, 0));
        require(props.warpSize == 32 && g4::gpu_arch::is_supported_wmma_arch(props.gcnArchName),
                "fast_attention_test requires RDNA3/RDNA4 wave32");
        check(hipSetDevice(0));
        if (bench) {
            bench_persistent();
            return 0;
        }
        core_correctness<__half>();
        core_correctness<float>();
        graph_and_kv_copy<__half>(false); graph_and_kv_copy<__half>(true);
        graph_and_kv_copy<float>(false); graph_and_kv_copy<float>(true);
        for (int batch : {2, 4}) {
            separate_caches_batch<__half>(batch, 256, 256, 259, false, 32);
            separate_caches_batch<__half>(batch, 512, 512, 1024, true, 32);
            separate_caches_batch<float>(batch, 512, 256, 259, false, 32);
            separate_caches_batch<float>(batch, 256, 512, 96, false, 1);
        }
        for (int c : {1, 2, 4}) local32_correctness(c);
        for (int batch : {1, 2, 4}) {
            persistent_attn_case(batch, false);
            persistent_attn_case(batch, true);
        }
        std::puts("PASS fast_attention + separate_caches + kv_copy + local32 + persistent_attn; real_model=NOT_RUN");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fast_attention_test: %s\n", e.what());
        return 1;
    }
}
