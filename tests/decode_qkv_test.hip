#include "g4/decode_qkv.hpp"
#include "g4/fast_misc.hpp"
#include "g4/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace g4::gpu;
namespace {
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void require(bool ok, const char *s) { if (!ok) throw std::runtime_error(s); }
template<class T> struct Device {
  T *p = nullptr; size_t n;
  explicit Device(size_t count) : n(count) { check(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T))); }
  ~Device() { if (p) (void)hipFree(p); }
  Device(const Device &) = delete;
  void put(const std::vector<T> &v) { require(v.size() == n, "upload size"); check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
  std::vector<T> get() const { std::vector<T> v(n); check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }
};
float sample(uint64_t i) {
  i ^= i >> 30; i *= 0xbf58476d1ce4e5b9ULL;
  i ^= i >> 27; i *= 0x94d049bb133111ebULL; i ^= i >> 31;
  return float(int(i & 65535) - 32768) / 4096.f;
}
template<class T> void equal(const std::vector<T> &a, const std::vector<T> &b, const char *label) {
  require(a.size() == b.size(), "comparison size");
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(T))) {
      std::fprintf(stderr, "%s mismatch index=%zu expected=%.9g actual=%.9g\n", label, i, float(a[i]), float(b[i]));
      throw std::runtime_error("bitwise parity failed");
    }
  }
}
template<class S> struct Fixture {
  DecodeQkv a;
  std::vector<float> hq, hk, hv;
  std::vector<uint32_t> positions;
  std::vector<uint64_t> offsets;
  Device<float> q, k, v, oq, ok, ov, rq, rk, rv, qw, kw, tables;
  Device<uint32_t> dp;
  Device<uint64_t> offsets_device;
  Device<S> ck, cv, rck, rcv;
  bool weighted, use_offsets, inplace;
  Fixture(int dim, int batch, bool ring, bool shared, bool weights,
          bool offset_mode, bool in_place, uint32_t first)
      : a{batch, 16, dim == 256 ? 8 : 2, dim, ring ? 1024u : 4096u, ring, shared, 1e-6f},
        hq(size_t(batch) * 16 * dim), hk(size_t(batch) * a.kv_heads * dim), hv(hk.size()),
        positions(batch), offsets(batch), q(hq.size()), k(hk.size()), v(hv.size()),
        oq(hq.size()), ok(hk.size()), ov(hv.size()), rq(hq.size()), rk(hk.size()), rv(hv.size()),
        qw(dim), kw(dim), tables(size_t(batch) * 768), dp(batch), offsets_device(batch),
        ck(size_t(batch) * a.capacity * a.kv_heads * dim), cv(ck.n), rck(ck.n), rcv(ck.n),
        weighted(weights), use_offsets(offset_mode), inplace(in_place) {
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = sample(i + 11);
    for (size_t i = 0; i < hk.size(); ++i) { hk[i] = sample(i + 23); hv[i] = sample(i + 37); }
    std::vector<float> wq(dim), wk(dim), factors(256);
    for (int i = 0; i < dim; ++i) { wq[i] = sample(i + 101) / 4; wk[i] = sample(i + 103) / 4; }
    for (int i = 0; i < 256; ++i) factors[i] = 1.f + float(i % 17) / 8.f;
    for (int row = 0; row < batch; ++row) {
      positions[row] = first + row * 3;
      offsets[row] = size_t(batch - 1 - row) * a.capacity * a.kv_heads * dim;
    }
    q.put(hq); k.put(hk); v.put(hv); qw.put(wq); kw.put(wk); dp.put(positions); offsets_device.put(offsets);
    Device<float> df(256); df.put(factors);
    prepare_rope_tables(dp.p, batch, tables.p, df.p);
    check(hipDeviceSynchronize());
    check(hipMemset(ck.p, 0xa5, ck.n * sizeof(S))); check(hipMemset(cv.p, 0xa5, cv.n * sizeof(S)));
    check(hipMemset(rck.p, 0xa5, rck.n * sizeof(S))); check(hipMemset(rcv.p, 0xa5, rcv.n * sizeof(S)));
  }
  float *output_q() { return inplace ? q.p : oq.p; }
  float *output_k() { return inplace ? k.p : ok.p; }
  float *output_v() { return inplace ? v.p : ov.p; }
  void fused(hipStream_t stream = nullptr, bool cache_only = false) {
    fast_qkv_transform(q.p, k.p, a.value_from_key ? nullptr : v.p,
        output_q(), cache_only ? nullptr : output_k(), cache_only ? nullptr : output_v(),
        ck.p, cv.p, dp.p, tables.p, weighted ? qw.p : nullptr, weighted ? kw.p : nullptr,
        a, use_offsets ? offsets_device.p : nullptr, stream);
  }
  void reference(hipStream_t stream = nullptr) {
    rms_norm(q.p, weighted ? qw.p : nullptr, rq.p, a.batch * a.query_heads, a.head_dim, a.eps, stream);
    rms_norm(k.p, weighted ? kw.p : nullptr, rk.p, a.batch * a.kv_heads, a.head_dim, a.eps, stream);
    if (a.value_from_key) {
      check(hipMemcpyAsync(rv.p, k.p, hk.size() * sizeof(float), hipMemcpyDeviceToDevice, stream));
      rms_norm(rv.p, nullptr, rv.p, a.batch * a.kv_heads, a.head_dim, a.eps, stream);
    } else rms_norm(v.p, nullptr, rv.p, a.batch * a.kv_heads, a.head_dim, a.eps, stream);
    fast_qk_rope(rq.p, rk.p, a.batch, a.query_heads, a.kv_heads, a.head_dim, tables.p, stream);
    for (int row = 0; row < a.batch; ++row) {
      const size_t offset = use_offsets ? offsets[row] : size_t(row) * a.capacity * a.kv_heads * a.head_dim;
      const size_t base = size_t(row) * a.kv_heads * a.head_dim;
      kv_copy_dynamic(rk.p + base, rv.p + base, rck.p + offset, rcv.p + offset,
          a.kv_heads, a.head_dim, dp.p + row, a.capacity, a.ring, std::is_same_v<S, float>, stream);
    }
  }
  void verify(bool cache_only = false) {
    reference(); fused(nullptr, cache_only);
    auto actual_q = inplace ? q.get() : oq.get();
    equal(rq.get(), actual_q, "Q");
    if (!cache_only) {
      equal(rk.get(), inplace ? k.get() : ok.get(), "K");
      equal(rv.get(), inplace ? v.get() : ov.get(), "V");
    }
    equal(rck.get(), ck.get(), "cache K"); equal(rcv.get(), cv.get(), "cache V");
    std::printf("bitwise PASS dim=%d batch=%d ring=%d shared=%d weighted=%d offsets=%d inplace=%d cache_only=%d storage=%s\n",
        a.head_dim, a.batch, a.ring, a.value_from_key, weighted, use_offsets, inplace, cache_only,
        std::is_same_v<S, float> ? "f32" : "f16");
  }
};
template<class S> void correctness() {
  for (int dim : {256, 512}) {
    for (bool shared : {false, true}) for (bool ring : {false, true}) {
      Fixture<S> one(dim, 1, ring, shared, true, false, true, ring ? 200000 : 511); one.verify();
      Fixture<S> many(dim, 4, ring, shared, true, true, false, ring ? 1023 : 4093); many.verify();
      Fixture<S> unweighted(dim, 1, ring, shared, false, false, false, 0); unweighted.verify();
      Fixture<S> cache_only(dim, 4, ring, shared, false, true, false, 63); cache_only.verify(true);
    }
    Fixture<S> extreme(dim, 1, false, false, true, false, false, 1023);
    for (size_t i = 0; i < extreme.hq.size(); ++i)
      extreme.hq[i] = i % 5 == 0 ? 1e-16f : i % 7 == 0 ? -10000.f : sample(i + 123);
    extreme.q.put(extreme.hq); extreme.verify();
    Fixture<S> zero(dim, 1, false, true, true, false, true, 0);
    std::fill(zero.hq.begin(), zero.hq.end(), 0.f); std::fill(zero.hk.begin(), zero.hk.end(), 0.f);
    zero.q.put(zero.hq); zero.k.put(zero.hk); zero.verify();
  }
}
void graph_replay() {
  Fixture<__half> f(512, 1, true, true, true, false, false, 1023);
  hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  hipGraph_t graph; hipGraphExec_t exec;
  check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  prepare_rope_tables(f.dp.p, 1, f.tables.p, nullptr, stream); f.fused(stream);
  check(hipStreamEndCapture(stream, &graph)); check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (uint32_t position : {1023u, 1024u, 200000u}) {
    f.positions[0] = position; f.dp.put(f.positions);
    check(hipGraphLaunch(exec, stream)); check(hipStreamSynchronize(stream));
    f.reference(); equal(f.rq.get(), f.oq.get(), "graph Q"); equal(f.rk.get(), f.ok.get(), "graph K");
    equal(f.rv.get(), f.ov.get(), "graph V"); equal(f.rck.get(), f.ck.get(), "graph cache K");
    equal(f.rcv.get(), f.cv.get(), "graph cache V");
  }
  check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph)); check(hipStreamDestroy(stream));
  std::puts("dynamic position graph replay PASS");
}
void benchmark() {
  for (int dim : {256, 512}) for (int batch : {1, 4}) {
    Fixture<__half> f(dim, batch, dim == 256, dim == 512, true, false, false, 511);
    f.verify();
    hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (bool graph_mode : {false, true}) {
      for (bool fused : {false, true}) {
        hipGraph_t graph = nullptr; hipGraphExec_t exec = nullptr;
        auto run = [&] { if (fused) f.fused(stream); else f.reference(stream); };
        if (graph_mode) {
          check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal)); run();
          check(hipStreamEndCapture(stream, &graph)); check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        }
        auto launch = [&] { if (graph_mode) check(hipGraphLaunch(exec, stream)); else run(); };
        for (int i = 0; i < 50; ++i) launch();
        check(hipStreamSynchronize(stream));
        hipEvent_t start, stop; check(hipEventCreate(&start)); check(hipEventCreate(&stop));
        std::vector<float> trials;
        for (int trial = 0; trial < 5; ++trial) {
          check(hipEventRecord(start, stream));
          for (int repeat = 0; repeat < 200; ++repeat) launch();
          check(hipEventRecord(stop, stream)); check(hipEventSynchronize(stop));
          float ms; check(hipEventElapsedTime(&ms, start, stop)); trials.push_back(ms * 5.f);
          std::printf("timing dim=%d batch=%d graph=%d fused=%d trial=%d us=%.6f\n", dim, batch, graph_mode, fused, trial + 1, trials.back());
        }
        std::sort(trials.begin(), trials.end());
        std::printf("median dim=%d batch=%d graph=%d fused=%d us=%.6f\n", dim, batch, graph_mode, fused, trials[2]);
        check(hipEventDestroy(start)); check(hipEventDestroy(stop));
        if (graph_mode) { check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph)); }
      }
    }
    check(hipStreamDestroy(stream));
  }
}
void host_validation() {
  bool rejected = false;
  try { fast_qkv_transform(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      static_cast<float *>(nullptr), static_cast<float *>(nullptr), nullptr, nullptr,
      nullptr, nullptr, DecodeQkv{}); }
  catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "invalid shape was accepted"); std::puts("host validation PASS");
}
} // namespace
int main(int argc, char **argv) {
  try {
    host_validation();
    if (argc == 2 && std::strcmp(argv[1], "--host-only") == 0) return 0;
    hipDeviceProp_t props; check(hipGetDeviceProperties(&props, 0));
    require(props.warpSize == 32 && std::strncmp(props.gcnArchName, "gfx1100", 7) == 0, "requires gfx1100/wave32");
    check(hipSetDevice(0));
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) benchmark();
    else { correctness<__half>(); correctness<float>(); graph_replay(); }
    std::puts("decode QKV PASS; real_model=NOT_RUN decode200=NOT_RUN"); return 0;
  } catch (const std::exception &e) { std::fprintf(stderr, "decode_qkv_test: %s\n", e.what()); return 1; }
}
