#include "g4/fast_attention.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace g4::gpu;
namespace {
bool split_short_mode = false;
bool graph_bench_mode = false;
bool last_block_mode = false;
bool paired_last_block = false;
int v_prefetch_rows = 0;
#ifdef G4_FAST_ATTENTION_WMMA
bool wmma_mode = false;
bool wmma_cached_mode = false;
size_t test_scratch_bytes(const FastAttention &a) {
  return wmma_cached_mode ? fast_attention_wmma_cached_workspace_bytes(a) : fast_attention_workspace_bytes(a);
}
#endif
void check(hipError_t e) {
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
template<class T> struct Device {
  T *p = nullptr;
  size_t count;
  explicit Device(size_t n) : count(n) {
    if (n) check(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
  }
  ~Device() { if (p) (void)hipFree(p); }
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
  void put(const std::vector<T> &x) {
    require(x.size() == count, "upload shape");
    check(hipMemcpy(p, x.data(), count * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> x(count);
    check(hipMemcpy(x.data(), p, count * sizeof(T), hipMemcpyDeviceToHost));
    return x;
  }
};
float sample(uint64_t i) {
  i ^= i >> 30; i *= 0xbf58476d1ce4e5b9ULL;
  i ^= i >> 27; i *= 0x94d049bb133111ebULL; i ^= i >> 31;
  return (float(int(i & 65535) - 32768) / 32768.f);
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
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "host validation did not reject invalid shape");
}
void host_validation() {
  auto a = shape(256, 8, 1, 1024, 1024, true);
  require(fast_attention_splits(a) == 4, "automatic split count");
  require(fast_attention_workspace_bytes(a) == size_t(16 * 4 * 258 * 4), "scratch size");
  a.splits = 1; require(fast_attention_workspace_bytes(a) == 0, "direct scratch");
  for (int splits : {32, 64, 128}) {
    a.splits = splits;
    require(fast_attention_workspace_bytes(a) == size_t(16 * splits * 258 * 4), "explicit large splits");
  }
  a.splits = 129; rejects([&] { fast_attention_workspace_bytes(a); });
  a = shape(512, 2, 1, 262144);
  require(fast_attention_splits(a) == 32, "automatic split cap must remain 32");
  a = shape(256, 8, 1, 1024, 1024, true); a.position_upper_bound = 0;
  require(fast_attention_splits(a) == 4, "capacity-only ring");
  require(fast_attention_workspace_bytes(1, 16, 256, 1024) >=
              fast_attention_workspace_bytes(a), "capacity-only conservative scratch");
  a.splits = fast_attention_decode_candidate_splits(a);
  require(fast_attention_workspace_bytes(1, 16, 256, 1024, a.splits) ==
              fast_attention_workspace_bytes(a), "forced decode scratch");
  a = shape(512, 2, 512, 262144, 1024, true);
  require(a.capacity == 1535 && fast_attention_splits(a) == 1, "prefill ring bound");
  --a.capacity; rejects([&] { fast_attention_workspace_bytes(a); });
  a = shape(256, 8, 1, 128); a.capacity = 127;
  rejects([&] { fast_attention_workspace_bytes(a); });
  a = shape(256, 8, 1, 128); a.key_dim = 128;
  rejects([&] { fast_attention_workspace_bytes(a); });
  a = shape(256, 8, 1, 128); a.kv_heads = 3;
  rejects([&] { fast_attention_workspace_bytes(a); });
  a = shape(256, 8, 1, 128); a.queries = 513;
  rejects([&] { fast_attention_workspace_bytes(a); });
  a = shape(256, 8, 1, 128);
  rejects([&] { fast_attention(nullptr, static_cast<const float *>(nullptr),
      static_cast<const float *>(nullptr), nullptr, nullptr, nullptr, 0, a); });
  std::puts("host validation PASS");
}

template<class S> struct Fixture {
  FastAttention a;
  std::vector<uint32_t> positions;
  std::vector<float> q;
  std::vector<S> k, v;
  Device<float> dq, out;
  Device<S> dk, dv;
  Device<uint32_t> dp;
  Device<uint32_t> counters;
  Device<unsigned char> scratch;
#ifdef G4_FAST_ATTENTION_WMMA
  Device<uint32_t> status{1};
#endif
  explicit Fixture(FastAttention args, uint32_t first, float qscale = .2f)
      : a(args), positions(a.queries),
        q(size_t(a.queries) * a.query_heads * a.key_dim),
        k(size_t(a.capacity) * a.kv_heads * a.key_dim),
        v(size_t(a.capacity) * a.kv_heads * a.value_dim), dq(q.size()),
        out(size_t(a.queries) * a.query_heads * a.value_dim), dk(k.size()), dv(v.size()),
        dp(positions.size()), counters(a.query_heads), scratch(
#ifdef G4_FAST_ATTENTION_WMMA
            test_scratch_bytes(a)
#else
            fast_attention_workspace_bytes(a)
#endif
        ) {
    for (int row = 0; row < a.queries; ++row) positions[row] = first + row;
    for (size_t i = 0; i < q.size(); ++i) q[i] = qscale * sample(i + 101);
    const uint32_t end = positions.back() + 1;
    const uint32_t begin = a.ring && end > a.capacity ? end - a.capacity : 0;
    for (uint32_t p = begin; p < end; ++p) {
      const uint32_t slot = a.ring ? p % a.capacity : p;
      for (int h = 0; h < a.kv_heads; ++h) {
        for (int d = 0; d < a.key_dim; ++d) {
          const uint64_t absolute = (uint64_t(p) * a.kv_heads + h) * a.key_dim + d;
          k[(size_t(slot) * a.kv_heads + h) * a.key_dim + d] =
              convert<S>(.4f * sample(absolute + 200003));
        }
        for (int d = 0; d < a.value_dim; ++d) {
          const uint64_t absolute = (uint64_t(p) * a.kv_heads + h) * a.value_dim + d;
          v[(size_t(slot) * a.kv_heads + h) * a.value_dim + d] =
              convert<S>(sample(absolute + 300007));
        }
      }
    }
    dq.put(q); dk.put(k); dv.put(v); dp.put(positions);
    fast_attention_last_block_init(counters.p, a.query_heads);
#ifdef G4_FAST_ATTENTION_WMMA
    status.put(std::vector<uint32_t>{0});
#endif
  }
  void run(hipStream_t stream = nullptr) {
    if (v_prefetch_rows) {
      fast_attention_v_prefetch(dq.p, dk.p, dv.p, dp.p, out.p, scratch.p, scratch.count, a, v_prefetch_rows, stream);
      return;
    }
    if (last_block_mode) {
      fast_attention_last_block(dq.p, dk.p, dv.p, dp.p, out.p, scratch.p, scratch.count, a, counters.p, stream);
      return;
    }
    if (split_short_mode) {
      fast_attention_split_short(dq.p, dk.p, dv.p, dp.p, out.p, scratch.p, scratch.count, a, stream);
      return;
    }
#ifdef G4_FAST_ATTENTION_WMMA
    if (wmma_mode) {
      if constexpr (std::is_same_v<S, __half>) {
        if (wmma_cached_mode)
          fast_attention_wmma(dq.p, dk.p, dv.p, dp.p, out.p, scratch.p, scratch.count, a, status.p, stream);
        else fast_attention_wmma(dq.p, dk.p, dv.p, dp.p, out.p, a, status.p, stream);
      }
      else throw std::invalid_argument("WMMA requires FP16 KV");
      return;
    }
#endif
    fast_attention(dq.p, dk.p, dv.p, dp.p, out.p, scratch.p, scratch.count, a, stream);
  }
  void compare(const std::vector<float> &actual) const {
    if (last_block_mode) for (uint32_t counter : counters.get()) require(counter == 0, "last-block counter was not reset");
#ifdef G4_FAST_ATTENTION_WMMA
    if (wmma_mode) require(status.get()[0] == 0, "WMMA numerical status is nonzero");
#endif
    double worst = 0;
    for (int row = 0; row < a.queries; ++row) {
      if (a.queries > 64 && row != 0 && row != 1 && row != a.queries / 2 && row != a.queries - 1)
        continue;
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
          const double prob = std::exp(scores[p - begin] - m);
          den += prob;
          const uint32_t slot = a.ring ? p % a.capacity : p;
          for (int d = 0; d < a.value_dim; ++d)
            expected[d] += prob * as_float(v[(size_t(slot) * a.kv_heads + kh) * a.value_dim + d]);
        }
        for (int d = 0; d < a.value_dim; ++d) {
          const double want = den ? expected[d] / den : 0;
          const float got = actual[(size_t(row) * a.query_heads + head) * a.value_dim + d];
          const double error = std::abs(got - want);
          worst = std::max(worst, error);
          if (!std::isfinite(got) || error > 1e-3 || error > 5e-5 + 5e-4 * std::abs(want)) {
            std::fprintf(stderr, "mismatch row=%d head=%d dim=%d got=%.9g want=%.12g error=%.6g\n",
                         row, head, d, got, want, error);
            throw std::runtime_error("double precision dense oracle mismatch");
          }
        }
      }
    }
    std::printf("oracle PASS storage=%s n=%d kd=%d vd=%d kvh=%d bound=%u pos=%u window=%u ring=%d splits=%d max_abs=%.3g\n",
        std::is_same_v<S, float> ? "f32" : "f16", a.queries, a.key_dim, a.value_dim,
        a.kv_heads, a.position_upper_bound, positions[0], a.window, a.ring,
        fast_attention_splits(a), worst);
  }
};
template<class S> void correctness() {
  for (int dim : {256, 512}) {
    const int kvh = dim == 256 ? 8 : 2;
    for (uint32_t p : {0u, 2u, 31u, 63u, 64u, 126u, 127u, 128u, 255u, 256u, 1023u}) {
      Fixture<S> f(shape(dim, kvh, 1, p + 1), p);
      f.run(); f.compare(f.out.get());
    }
    for (int splits : {1, 3, 16, 32}) {
      Fixture<S> f(shape(dim, kvh, 1, 4097, 0, false, splits), 3073);
      f.run(); auto first = f.out.get(); f.compare(first);
      f.run(); auto second = f.out.get();
      require(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0,
              "nondeterministic split reduction");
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
    empty.a.kv_begin = 30;
    empty.run(); empty.compare(empty.out.get());
    Fixture<S> invalid(shape(dim, kvh, 1, 1024), 13);
    invalid.dp.put(std::vector<uint32_t>{1024}); invalid.run();
    for (float x : invalid.out.get()) require(std::isnan(x), "invalid position did not yield NaN");
  }
  auto a = shape(256, 8, 9, 1024); a.value_dim = 512;
  Fixture<S> mixed(a, 65); mixed.run(); mixed.compare(mixed.out.get());
  a = shape(512, 2, 7, 1024); a.value_dim = 256;
  Fixture<S> mixed_reverse(a, 63); mixed_reverse.run(); mixed_reverse.compare(mixed_reverse.out.get());
}

template<class S> void graph_replay(bool ring) {
  auto a = shape(256, 8, 1, 4096, ring ? 1024 : 0, ring);
  if (split_short_mode || last_block_mode) a.splits = 16;
  Fixture<S> f(a, ring ? 2053 : 17);
  f.a.position_upper_bound = 0;
  const size_t nk = size_t(a.kv_heads) * a.key_dim, nv = size_t(a.kv_heads) * a.value_dim;
  std::vector<float> k(nk), v(nv);
  for (size_t i = 0; i < nk; ++i) k[i] = .3f * sample(i + 17);
  for (size_t i = 0; i < nv; ++i) v[i] = .7f * sample(i + 19);
  Device<float> dk(nk), dv(nv); dk.put(k); dv.put(v);
  hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  hipGraph_t graph; hipGraphExec_t exec;
  check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  fast_kv_copy(dk.p, dv.p, f.dk.p, f.dv.p, f.dp.p, 1, a.kv_heads,
               a.key_dim, a.value_dim, a.capacity, ring, stream);
  f.run(stream);
  check(hipStreamEndCapture(stream, &graph));
  check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (int replay = 0; replay < 2; ++replay) {
    const uint32_t p = f.positions[0];
    const uint32_t slot = ring ? p % a.capacity : p;
    for (size_t i = 0; i < nk; ++i) f.k[size_t(slot) * nk + i] = convert<S>(k[i]);
    for (size_t i = 0; i < nv; ++i) f.v[size_t(slot) * nv + i] = convert<S>(v[i]);
    check(hipGraphLaunch(exec, stream)); check(hipStreamSynchronize(stream));
    f.compare(f.out.get());
    if (replay == 0) { ++f.positions[0]; f.dp.put(f.positions); }
  }
  check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph)); check(hipStreamDestroy(stream));
  std::printf("graph replay and dynamic KV copy PASS storage=%s ring=%d\n",
              std::is_same_v<S, float> ? "f32" : "f16", ring);
}
template<class S> void copy_batch() {
  const int n = 7, nh = 2, kd = 512, vd = 256;
  const uint32_t cap = 11;
  std::vector<uint32_t> positions(n);
  std::vector<float> k(size_t(n) * nh * kd), v(size_t(n) * nh * vd);
  for (int i = 0; i < n; ++i) positions[i] = 19 + i;
  for (size_t i = 0; i < k.size(); ++i) k[i] = sample(i + 23);
  for (size_t i = 0; i < v.size(); ++i) v[i] = sample(i + 29);
  Device<float> dk(k.size()), dv(v.size()); Device<uint32_t> dp(n);
  Device<S> ck(size_t(cap) * nh * kd), cv(size_t(cap) * nh * vd);
  dk.put(k); dv.put(v); dp.put(positions);
  fast_kv_copy(dk.p, dv.p, ck.p, cv.p, dp.p, n, nh, kd, vd, cap, true);
  auto hk = ck.get(), hv = cv.get();
  for (int row = 0; row < n; ++row) {
    const uint32_t slot = positions[row] % cap;
    for (int i = 0; i < nh * kd; ++i)
      require(as_float(hk[size_t(slot) * nh * kd + i]) == as_float(convert<S>(k[size_t(row) * nh * kd + i])), "batch K copy");
    for (int i = 0; i < nh * vd; ++i)
      require(as_float(hv[size_t(slot) * nh * vd + i]) == as_float(convert<S>(v[size_t(row) * nh * vd + i])), "batch V copy");
  }
  std::puts("batch dynamic KV copy PASS");
}

template<class S> void split_short_correctness() {
  for (int dim : {256, 512}) for (int splits : {3, 16, 32}) {
    for (uint32_t p : {0u, 2u, 63u, 127u, 511u, 512u, 1023u, 2053u, 4095u}) {
      auto a = shape(dim, dim == 256 ? 8 : 2, 1, std::max(1024u, p + 1),
                     dim == 256 ? 1024 : 0, dim == 256, splits);
      Fixture<S> f(a, p);
      f.run(); auto first = f.out.get(); f.compare(first);
      f.run(); auto second = f.out.get();
      require(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0,
              "nondeterministic split-short output");
    }
  }
  auto a = shape(256, 8, 1, 1024, 1024, true, 32); a.value_dim = 512;
  Fixture<S> mixed(a, 511); mixed.run(); mixed.compare(mixed.out.get());
  a = shape(512, 2, 1, 1024, 0, false, 16); a.value_dim = 256;
  Fixture<S> reverse(a, 511); reverse.run(); reverse.compare(reverse.out.get());
  Fixture<S> invalid(shape(256, 8, 1, 1024, 0, false, 16), 13);
  invalid.dp.put(std::vector<uint32_t>{1024}); invalid.run();
  for (float x : invalid.out.get()) require(std::isnan(x), "split-short invalid position output");
  Fixture<S> empty(shape(256, 8, 1, 1024, 0, false, 32), 13);
  empty.a.kv_begin = 30; empty.run(); empty.compare(empty.out.get());
}
template<class S> void last_block_stress() {
  for (int dim : {256, 512}) for (bool ring : {false, true}) for (int splits : {16, 32}) {
    auto a = shape(dim, dim == 256 ? 8 : 2, 1, 4096, ring ? 1024 : 0, ring, splits);
    Fixture<S> f(a, ring ? 2053u : 511u);
    last_block_mode = false; f.run(); const auto reference = f.out.get();
    last_block_mode = true; f.run(); auto actual = f.out.get(); f.compare(actual);
    require(std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)) == 0,
            "last-block output differs bitwise from separate merge");
    hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipGraph_t graph; hipGraphExec_t exec;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal)); f.run(stream);
    check(hipStreamEndCapture(stream, &graph)); check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int round = 0; round < 10; ++round) {
      for (int replay = 0; replay < 100; ++replay) check(hipGraphLaunch(exec, stream));
      check(hipStreamSynchronize(stream)); actual = f.out.get();
      require(std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)) == 0,
              "last-block graph stress bitwise mismatch");
      for (uint32_t counter : f.counters.get()) require(counter == 0, "last-block graph stress counter reset failed");
    }
    check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph)); check(hipStreamDestroy(stream));
    std::printf("last_block_stress PASS dim=%d ring=%d splits=%d storage=%s replays=1000 bitwise=PASS counters=ZERO\n",
        dim, ring, splits, std::is_same_v<S, float> ? "f32" : "f16");
  }
}

#ifdef G4_FAST_ATTENTION_WMMA
void wmma_validation() {
  auto a = shape(512, 2, 128, 4096);
  require(fast_attention_wmma_workspace_bytes(a) == 0, "WMMA must use no global scratch");
  a.splits = 2; rejects([&] { fast_attention_wmma_workspace_bytes(a); });
  for (int dim : {256, 512}) {
    for (int n : {1, 7, 16, 17, 33, 128, 512}) {
      Fixture<__half> f(shape(dim, dim == 256 ? 8 : 2, n, 4096,
                              dim == 256 ? 1024 : 0, dim == 256), 1731);
      f.a.position_upper_bound = 0;
      f.run(); auto first = f.out.get(); f.compare(first);
      f.run(); auto second = f.out.get();
      require(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0,
              "nondeterministic WMMA output");
    }
    for (int n : {17, 128, 512}) {
      Fixture<__half> f(shape(dim, dim == 256 ? 8 : 2, n, n), 0);
      f.run(); f.compare(f.out.get());
    }
    Fixture<__half> sharp(shape(dim, dim == 256 ? 8 : 2, 17, 256), 123, 10.f);
    sharp.run(); sharp.compare(sharp.out.get());
    Fixture<__half> tiny(shape(dim, dim == 256 ? 8 : 2, 17, 256), 63, 1e-7f);
    tiny.run(); tiny.compare(tiny.out.get());
    Fixture<__half> empty(shape(dim, dim == 256 ? 8 : 2, 17, 256), 13);
    empty.a.kv_begin = 100; empty.run(); empty.compare(empty.out.get());
  }
  a = shape(256, 8, 17, 256); a.value_dim = 512;
  Fixture<__half> mixed(a, 63); mixed.run(); mixed.compare(mixed.out.get());
  a = shape(512, 2, 17, 256); a.value_dim = 256;
  Fixture<__half> mixed_reverse(a, 65); mixed_reverse.run(); mixed_reverse.compare(mixed_reverse.out.get());
  Fixture<__half> invalid(shape(256, 8, 1, 256), 13);
  invalid.dp.put(std::vector<uint32_t>{256}); invalid.run();
  for (float x : invalid.out.get()) require(std::isnan(x), "WMMA invalid position output");
  require(invalid.status.get()[0] & fast_attention_wmma_invalid_position, "WMMA position status");
  Fixture<__half> overflow(shape(256, 8, 1, 256), 13);
  overflow.q[0] = 70000.f; overflow.dq.put(overflow.q); overflow.run();
  (void)overflow.out.get();
  require(overflow.status.get()[0] & fast_attention_wmma_query_overflow, "WMMA Q overflow status");
  Fixture<__half> nonfinite(shape(256, 8, 1, 256), 13);
  nonfinite.q[0] = std::numeric_limits<float>::infinity(); nonfinite.dq.put(nonfinite.q); nonfinite.run();
  (void)nonfinite.out.get();
  require(nonfinite.status.get()[0] & fast_attention_wmma_nonfinite, "WMMA Q nonfinite status");
  graph_replay<__half>(false); graph_replay<__half>(true);
  std::puts("WMMA synthetic correctness PASS; real_model=NOT_RUN speed_targets=NOT_RUN");
}
#endif

void benchmark(uint32_t bound, int n, int dim, bool ring, int splits, int64_t first_position = -1) {
  auto a = shape(dim, dim == 256 ? 8 : 2, n, bound, ring ? 1024 : 0, ring, splits);
#ifdef G4_FAST_ATTENTION_WMMA
  if (wmma_mode) std::printf("backend=%s experimental=1 global_scratch_bytes=%zu\n",
      wmma_cached_mode ? "wmma_dual_half_cached_q" : "wmma_dual_half",
      wmma_cached_mode ? fast_attention_wmma_cached_workspace_bytes(a) : 0);
#endif
  Fixture<__half> f(a, first_position < 0 ? bound - uint32_t(n) : uint32_t(first_position));
  f.run(); f.compare(f.out.get());
  hipEvent_t start, stop; check(hipEventCreate(&start)); check(hipEventCreate(&stop));
  hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  hipGraph_t graph = nullptr; hipGraphExec_t exec = nullptr;
  if (graph_bench_mode) {
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal)); f.run(stream);
    check(hipStreamEndCapture(stream, &graph)); check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  }
  auto launch = [&] { if (graph_bench_mode) check(hipGraphLaunch(exec, stream)); else f.run(stream); };
  std::printf("split_short=%d graph=%d\n", split_short_mode, graph_bench_mode);
  for (int i = 0; i < 20; ++i) launch();
  check(hipStreamSynchronize(stream));
  std::vector<float> trials;
  const int repeats = n > 32 ? 10 : 100;
  for (int trial = 0; trial < 5; ++trial) {
    check(hipEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) launch();
    check(hipEventRecord(stop, stream)); check(hipEventSynchronize(stop));
    float ms; check(hipEventElapsedTime(&ms, start, stop));
    trials.push_back(ms * 1000 / repeats);
    std::printf("synthetic_kernel trial=%d bound=%u n=%d dim=%d ring=%d splits=%d us=%.3f\n",
                trial + 1, bound, n, dim, ring, fast_attention_splits(a), trials.back());
  }
  std::sort(trials.begin(), trials.end());
  size_t workspace = fast_attention_workspace_bytes(a);
#ifdef G4_FAST_ATTENTION_WMMA
  if (wmma_mode) workspace = wmma_cached_mode ? fast_attention_wmma_cached_workspace_bytes(a) : 0;
#endif
  std::printf("synthetic_kernel median_us=%.3f scratch_bytes=%zu; model_speed=NOT_RUN\n",
              trials[2], workspace);
  check(hipEventDestroy(start)); check(hipEventDestroy(stop)); check(hipStreamDestroy(stream));
  if (graph_bench_mode) { check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph)); }
}
void paired_decode_benchmark(int dim, uint32_t position, int splits) {
  auto a = shape(dim, dim == 256 ? 8 : 2, 1, 1024, dim == 256 ? 1024 : 0, dim == 256, splits);
  Fixture<__half> f(a, position);
  hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  hipGraph_t graphs[2]; hipGraphExec_t execs[2];
  for (int mode = 0; mode < 2; ++mode) {
    split_short_mode = mode != 0 && !paired_last_block;
    last_block_mode = mode != 0 && paired_last_block;
    f.run(stream); check(hipStreamSynchronize(stream)); f.compare(f.out.get());
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal)); f.run(stream);
    check(hipStreamEndCapture(stream, &graphs[mode]));
    check(hipGraphInstantiate(&execs[mode], graphs[mode], nullptr, nullptr, 0));
  }
  for (int i = 0; i < 1500; ++i) check(hipGraphLaunch(execs[i % 2], stream));
  check(hipStreamSynchronize(stream));
  hipEvent_t begin, end; check(hipEventCreate(&begin)); check(hipEventCreate(&end));
  std::vector<float> trials[2];
  for (int trial = 0; trial < 5; ++trial) for (int order = 0; order < 2; ++order) {
    const int mode = (trial + order) % 2;
    check(hipEventRecord(begin, stream));
    for (int i = 0; i < 500; ++i) check(hipGraphLaunch(execs[mode], stream));
    check(hipEventRecord(end, stream)); check(hipEventSynchronize(end));
    float ms; check(hipEventElapsedTime(&ms, begin, end)); trials[mode].push_back(ms * 2.f);
    std::printf("paired dim=%d position=%u splits=%d mode=%s trial=%d us=%.6f\n",
        dim, position, splits, mode ? (paired_last_block ? "last_block" : "split_short") : "tiled", trial + 1, trials[mode].back());
  }
  for (int mode = 0; mode < 2; ++mode) {
    std::sort(trials[mode].begin(), trials[mode].end());
    std::printf("paired_median dim=%d position=%u splits=%d mode=%s us=%.6f\n",
        dim, position, splits, mode ? (paired_last_block ? "last_block" : "split_short") : "tiled", trials[mode][2]);
    check(hipGraphExecDestroy(execs[mode])); check(hipGraphDestroy(graphs[mode]));
  }
  check(hipEventDestroy(begin)); check(hipEventDestroy(end)); check(hipStreamDestroy(stream));
}

template<class S> void large_splits_correctness() {
  for (int dim : {256, 512}) for (uint32_t length : {4096u, 8192u}) {
    for (int splits : {32, 64, 128}) {
      auto a = shape(dim, dim == 256 ? 8 : 2, 1, length,
                     dim == 256 ? 1024 : 0, dim == 256, splits);
      if (a.ring) a.capacity = 1041;
      Fixture<S> f(a, length - 1);
      f.run(); auto expected = f.out.get(); f.compare(expected);
      f.run(); auto repeated = f.out.get();
      require(std::memcmp(expected.data(), repeated.data(), repeated.size() * sizeof(float)) == 0,
              "large-split deterministic repeat failed");
      hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
      hipGraph_t graph; hipGraphExec_t exec;
      check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal)); f.run(stream);
      check(hipStreamEndCapture(stream, &graph)); check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      for (int i = 0; i < 50; ++i) check(hipGraphLaunch(exec, stream));
      check(hipStreamSynchronize(stream)); repeated = f.out.get();
      require(std::memcmp(expected.data(), repeated.data(), repeated.size() * sizeof(float)) == 0,
              "large-split graph repeat failed");
      f.positions[0] = length - 18; f.dp.put(f.positions);
      check(hipGraphLaunch(exec, stream)); check(hipStreamSynchronize(stream)); f.compare(f.out.get());
      check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph)); check(hipStreamDestroy(stream));
    }
  }
  for (int splits : {64, 128}) {
    Fixture<S> tiny(shape(256, 8, 1, 1024, 0, false, splits), 0);
    tiny.run(); tiny.compare(tiny.out.get());
    Fixture<S> empty(shape(512, 2, 1, 1024, 0, false, splits), 13);
    empty.a.kv_begin = 30; empty.run(); empty.compare(empty.out.get());
  }
}

template<class S> void large_splits_benchmark(uint32_t length) {
  for (int dim : {256, 512}) {
    auto a = shape(dim, dim == 256 ? 8 : 2, 1, length,
                   dim == 256 ? 1024 : 0, dim == 256, 128);
    Fixture<S> f(a, length - 1);
    hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipGraph_t graphs[3]; hipGraphExec_t execs[3];
    const int candidates[3] = {32, 64, 128};
    for (int mode = 0; mode < 3; ++mode) {
      f.a.splits = candidates[mode]; f.run(stream); check(hipStreamSynchronize(stream)); f.compare(f.out.get());
      check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal)); f.run(stream);
      check(hipStreamEndCapture(stream, &graphs[mode]));
      check(hipGraphInstantiate(&execs[mode], graphs[mode], nullptr, nullptr, 0));
    }
    for (int i = 0; i < 1500; ++i) check(hipGraphLaunch(execs[i % 3], stream));
    check(hipStreamSynchronize(stream));
    hipEvent_t begin, end; check(hipEventCreate(&begin)); check(hipEventCreate(&end));
    std::vector<float> trials[3];
    for (int trial = 0; trial < 5; ++trial) for (int order = 0; order < 3; ++order) {
      const int mode = (trial + order) % 3;
      check(hipEventRecord(begin, stream));
      for (int i = 0; i < 500; ++i) check(hipGraphLaunch(execs[mode], stream));
      check(hipEventRecord(end, stream)); check(hipEventSynchronize(end));
      float ms; check(hipEventElapsedTime(&ms, begin, end)); trials[mode].push_back(ms * 2.f);
      std::printf("large_splits storage=%s dim=%d length=%u window=%u splits=%d trial=%d us=%.6f\n",
          std::is_same_v<S, float> ? "f32" : "f16", dim, length, a.window, candidates[mode], trial + 1, trials[mode].back());
    }
    for (int mode = 0; mode < 3; ++mode) {
      std::sort(trials[mode].begin(), trials[mode].end());
      std::printf("large_splits_median storage=%s dim=%d length=%u window=%u splits=%d us=%.6f\n",
          std::is_same_v<S, float> ? "f32" : "f16", dim, length, a.window, candidates[mode], trials[mode][2]);
      check(hipGraphExecDestroy(execs[mode])); check(hipGraphDestroy(graphs[mode]));
    }
    check(hipEventDestroy(begin)); check(hipEventDestroy(end)); check(hipStreamDestroy(stream));
  }
}
template<class S> void v_prefetch_correctness() {
  for (int dim : {256, 512}) for (bool ring : {false, true}) {
    for (uint32_t position : {0u, 2u, 32u, 62u, 510u, 1022u, 4094u, 8190u}) {
      const uint32_t length = std::max(1024u, position + 1);
      auto a = shape(dim, dim == 256 ? 8 : 2, 1, length, ring ? 1024 : 0, ring, 32);
      Fixture<S> f(a, position);
      v_prefetch_rows = 0; f.run(); const auto reference = f.out.get();
      const auto reference_partials = f.scratch.get();
      for (int rows : {4, 8}) {
        v_prefetch_rows = rows; f.run(); const auto actual = f.out.get(); f.compare(actual);
        const auto actual_partials = f.scratch.get();
        require(std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)) == 0,
                "V-prefetch output bitwise mismatch");
        require(reference_partials == actual_partials, "V-prefetch partials bitwise mismatch");
        std::printf("v_prefetch_bitwise PASS storage=%s dim=%d ring=%d position=%u rows=%d partials=IDENTICAL\n",
            std::is_same_v<S, float> ? "f32" : "f16", dim, ring, position, rows);
      }
    }
  }
  for (int dim : {256, 512}) for (int splits : {1, 3, 64, 128}) {
    auto a = shape(dim, dim == 256 ? 8 : 2, 7, 2048, dim == 256 ? 1024 : 0, dim == 256, splits);
    a.value_dim = dim == 256 ? 512 : 256;
    Fixture<S> f(a, 1731);
    v_prefetch_rows = 0; f.run(); const auto reference = f.out.get();
    for (int rows : {4, 8}) {
      v_prefetch_rows = rows; f.run(); const auto actual = f.out.get(); f.compare(actual);
      require(std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)) == 0,
              "V-prefetch mixed dimensions or split bitwise mismatch");
    }
  }
  for (int rows : {4, 8}) { v_prefetch_rows = rows; graph_replay<S>(false); graph_replay<S>(true); }
  v_prefetch_rows = 0;
}
template<class S> void v_prefetch_benchmark(uint32_t length) {
  for (int dim : {256, 512}) {
    auto a = shape(dim, dim == 256 ? 8 : 2, 1, length, dim == 256 ? 1024 : 0, dim == 256, 32);
    Fixture<S> f(a, length - 1);
    hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipGraph_t graphs[3]; hipGraphExec_t execs[3]; const int candidates[3] = {0, 4, 8};
    v_prefetch_rows = 0; f.run(); const auto expected = f.out.get();
    for (int mode = 0; mode < 3; ++mode) {
      v_prefetch_rows = candidates[mode]; f.run(stream); check(hipStreamSynchronize(stream));
      const auto actual = f.out.get(); f.compare(actual);
      require(std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)) == 0,
              "V-prefetch benchmark bitwise mismatch");
      check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal)); f.run(stream);
      check(hipStreamEndCapture(stream, &graphs[mode])); check(hipGraphInstantiate(&execs[mode], graphs[mode], nullptr, nullptr, 0));
    }
    for (int i = 0; i < 1500; ++i) check(hipGraphLaunch(execs[i % 3], stream));
    check(hipStreamSynchronize(stream));
    hipEvent_t begin, end; check(hipEventCreate(&begin)); check(hipEventCreate(&end));
    std::vector<float> trials[3];
    for (int trial = 0; trial < 5; ++trial) for (int order = 0; order < 3; ++order) {
      const int mode = (trial + order) % 3;
      check(hipEventRecord(begin, stream));
      for (int i = 0; i < 500; ++i) check(hipGraphLaunch(execs[mode], stream));
      check(hipEventRecord(end, stream)); check(hipEventSynchronize(end));
      float ms; check(hipEventElapsedTime(&ms, begin, end)); trials[mode].push_back(ms * 2.f);
      std::printf("v_prefetch storage=%s dim=%d length=%u splits=32 rows=%d trial=%d us=%.6f\n",
          std::is_same_v<S, float> ? "f32" : "f16", dim, length, candidates[mode], trial + 1, trials[mode].back());
    }
    for (int mode = 0; mode < 3; ++mode) {
      std::sort(trials[mode].begin(), trials[mode].end());
      std::printf("v_prefetch_median storage=%s dim=%d length=%u splits=32 rows=%d us=%.6f\n",
          std::is_same_v<S, float> ? "f32" : "f16", dim, length, candidates[mode], trials[mode][2]);
      check(hipGraphExecDestroy(execs[mode])); check(hipGraphDestroy(graphs[mode]));
    }
    check(hipEventDestroy(begin)); check(hipEventDestroy(end)); check(hipStreamDestroy(stream));
  }
  v_prefetch_rows = 0;
}
} // namespace
int main(int argc, char **argv) {
  try {
    host_validation();
    if (argc == 2 && std::strcmp(argv[1], "--host-only") == 0) return 0;
    const bool large_test = argc == 2 && std::strcmp(argv[1], "--large-splits") == 0;
    const bool large_bench = argc == 3 && std::strcmp(argv[1], "--large-splits-bench") == 0;
    const bool prefetch_test = argc == 2 && std::strcmp(argv[1], "--v-prefetch") == 0;
    const bool prefetch_bench = argc == 3 && std::strcmp(argv[1], "--v-prefetch-bench") == 0;
    paired_last_block = argc == 2 && std::strcmp(argv[1], "--last-block-bench") == 0;
    const bool last_block_test = argc == 2 && std::strcmp(argv[1], "--last-block") == 0;
    last_block_mode = last_block_test;
    const bool paired_bench = paired_last_block || (argc == 2 && std::strcmp(argv[1], "--paired-decode-bench") == 0);
    const bool split_test = argc == 2 && std::strcmp(argv[1], "--split-short") == 0;
    const bool split_bench = argc > 1 && (std::strcmp(argv[1], "--split-short-bench") == 0 ||
        std::strcmp(argv[1], "--split-short-graph-bench") == 0);
    graph_bench_mode = argc > 1 && (std::strcmp(argv[1], "--graph-bench") == 0 ||
        std::strcmp(argv[1], "--split-short-graph-bench") == 0);
    split_short_mode = split_test || split_bench;
#ifdef G4_FAST_ATTENTION_WMMA
    wmma_cached_mode = argc > 1 && (std::strcmp(argv[1], "--wmma-cached") == 0 ||
        std::strcmp(argv[1], "--wmma-cached-bench") == 0);
    const bool wmma_test = argc == 2 && (std::strcmp(argv[1], "--wmma") == 0 ||
        std::strcmp(argv[1], "--wmma-cached") == 0);
    const bool wmma_bench = argc > 1 && (std::strcmp(argv[1], "--wmma-bench") == 0 ||
        std::strcmp(argv[1], "--wmma-cached-bench") == 0);
    wmma_mode = wmma_test || wmma_bench;
#else
    constexpr bool wmma_test = false, wmma_bench = false;
#endif
    if (argc > 1 && std::strcmp(argv[1], "--bench") != 0 && !wmma_test && !wmma_bench &&
        !split_test && !split_bench && !graph_bench_mode && !paired_bench && !last_block_test && !large_test && !large_bench && !prefetch_test && !prefetch_bench)
      throw std::invalid_argument("usage: fast_attention_test [--host-only | --bench bound n dim ring splits]");
    hipDeviceProp_t props; check(hipGetDeviceProperties(&props, 0));
    require(props.warpSize == 32 && std::strncmp(props.gcnArchName, "gfx1100", 7) == 0,
            "fast attention test requires gfx1100/wave32");
    check(hipSetDevice(0));
    if (prefetch_test) {
      v_prefetch_correctness<__half>(); v_prefetch_correctness<float>();
      std::puts("V-prefetch4/8 correctness PASS bitwise=IDENTICAL model_speed=NOT_RUN"); return 0;
    }
    if (prefetch_bench) {
      const auto length = uint32_t(std::strtoul(argv[2], nullptr, 10));
      require(length == 512 || length == 4096 || length == 8192, "V-prefetch benchmark length invalid");
      v_prefetch_benchmark<__half>(length); v_prefetch_benchmark<float>(length); return 0;
    }
    if (large_test) {
      large_splits_correctness<__half>(); large_splits_correctness<float>();
      std::puts("large splits correctness PASS; absolute_error_limit=1e-3 automatic_dispatch=UNCHANGED model_speed=NOT_RUN");
      return 0;
    }
    if (large_bench) {
      const auto length = uint32_t(std::strtoul(argv[2], nullptr, 10));
      require(length == 4096 || length == 8192, "large splits benchmark length must be 4096 or 8192");
      large_splits_benchmark<__half>(length); large_splits_benchmark<float>(length); return 0;
    }
    if (last_block_test) {
      split_short_correctness<__half>(); split_short_correctness<float>();
      graph_replay<__half>(false); graph_replay<__half>(true);
      graph_replay<float>(false); graph_replay<float>(true);
      last_block_stress<__half>(); last_block_stress<float>();
      std::puts("last-block GPU correctness PASS; model_speed=NOT_RUN"); return 0;
    }
    if (paired_bench) {
      for (int dim : {256, 512}) for (uint32_t position : {511u, 1023u})
        for (int splits : {16, 32}) paired_decode_benchmark(dim, position, splits);
      return 0;
    }
    if (split_test) {
      split_short_correctness<__half>(); split_short_correctness<float>();
      graph_replay<__half>(false); graph_replay<__half>(true);
      graph_replay<float>(false); graph_replay<float>(true);
      std::puts("split-short GPU correctness PASS; real_model=NOT_RUN decode200=NOT_RUN"); return 0;
    }
#ifdef G4_FAST_ATTENTION_WMMA
    if (wmma_test) { wmma_validation(); return 0; }
#endif
    if (argc > 1) {
      require(argc == 7 || argc == 8, "usage: --bench bound n dim ring splits [first_position]");
      const long bound = std::strtol(argv[2], nullptr, 10), n = std::strtol(argv[3], nullptr, 10);
      require(bound > 0 && bound <= 262144 && n > 0 && n <= 512 && n <= bound,
              "benchmark bound or queries invalid");
      const int64_t first = argc == 8 ? std::strtoll(argv[7], nullptr, 10) : -1;
      require(first == -1 || (first >= 0 && first + n <= bound), "benchmark first position invalid");
      benchmark(uint32_t(bound), int(n), std::atoi(argv[4]), std::atoi(argv[5]) != 0, std::atoi(argv[6]), first);
      return 0;
    }
    correctness<__half>(); correctness<float>();
    graph_replay<__half>(false); graph_replay<__half>(true);
    graph_replay<float>(false); graph_replay<float>(true);
    copy_batch<__half>(); copy_batch<float>();
    std::puts("fast_attention synthetic correctness PASS; real_model=NOT_RUN speed_targets=NOT_RUN");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "fast_attention_test: %s\n", e.what()); return 1;
  }
}
