#include "g4/decode_attention_wmma.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Standalone build, outside shared build directories (Main owns execution):
// source /opt/gemma4-rocm10.2/env.sh
// hipcc -O3 -std=c++20 --offload-arch=gfx1100 -Iinclude \
//   src/fast_attention.hip src/decode_attention_wmma.hip \
//   tests/decode_attention_wmma_test.hip -o /tmp/decode_attention_wmma_test
// GPU gates are opt-in: --run-gpu [--bench] [--graph]. No fast-math.
namespace {
using namespace g4::gpu;
void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
template<class T> struct Device {
  T *p = nullptr;
  explicit Device(size_t n) { check(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T))); }
  ~Device() { if (p) (void)hipFree(p); }
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
  void put(const std::vector<T> &x) { check(hipMemcpy(p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice)); }
};
struct Stream {
  hipStream_t p = nullptr;
  Stream() { check(hipStreamCreateWithFlags(&p, hipStreamNonBlocking)); }
  ~Stream() { if (p) { (void)hipStreamSynchronize(p); (void)hipStreamDestroy(p); } }
};
struct Graph {
  hipGraph_t graph = nullptr;
  hipGraphExec_t executable = nullptr;
  ~Graph() { if (executable) (void)hipGraphExecDestroy(executable); if (graph) (void)hipGraphDestroy(graph); }
  template<class Fn> void capture(Fn fn, hipStream_t stream) {
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    fn(); check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  }
};
float sample(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; x ^= x >> 31;
  return float(int(x & 65535) - 32768) / 32768.f;
}
void host_cases() {
  FastAttention a; a.key_dim = a.value_dim = 512; a.kv_heads = 2; a.capacity = 20000; a.splits = 32;
  for (int s : {32, 64, 128}) {
    a.splits = s;
    require(decode_attention_wmma_workspace_bytes(a) == size_t(16) * s * 514 * 4, "scratch size mismatch");
  }
  auto reject = [](FastAttention bad) {
    bool caught = false;
    try { (void)decode_attention_wmma_workspace_bytes(bad); }
    catch (const std::invalid_argument &) { caught = true; }
    require(caught, "host configuration validation failed");
  };
  auto bad = a; bad.key_dim = 256; reject(bad);
  bad = a; bad.queries = 5; reject(bad);
  bad = a; bad.window = 1024; reject(bad);
  bad = a; bad.ring = true; reject(bad);
  bad = a; bad.kv_heads = 4; reject(bad);
  bad = a; bad.splits = 0; reject(bad);
  bad = a; bad.splits = 16; reject(bad);
  bad = a; bad.capacity = 0; reject(bad);
  bad = a; bad.position_upper_bound = a.capacity + 1; reject(bad);
  bool caught = false;
  try { decode_attention_wmma(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, a, nullptr); }
  catch (const std::invalid_argument &) { caught = true; }
  require(caught, "null buffer validation failed");
  std::cout << "PASS host validation; GPU_correctness=NOT_RUN GPU_speed=NOT_RUN model_gate=NOT_RUN\n";
}
template<class Fn> float timed(Fn fn, hipStream_t stream) {
  hipEvent_t start, end; check(hipEventCreate(&start)); check(hipEventCreate(&end));
  check(hipEventRecord(start, stream));
  for (int i = 0; i < 16; ++i) fn();
  check(hipEventRecord(end, stream)); check(hipEventSynchronize(end));
  float ms = 0; check(hipEventElapsedTime(&ms, start, end));
  check(hipEventDestroy(start)); check(hipEventDestroy(end)); return ms / 16;
}
float median(std::array<float, 5> x) { std::sort(x.begin(), x.end()); return x[2]; }
template<class Base, class Candidate>
void benchmark(Base baseline, Candidate candidate, hipStream_t stream,
               int batch, uint32_t position, int splits, bool graph) {
  for (int i = 0; i < 3; ++i) { baseline(); candidate(); }
  check(hipStreamSynchronize(stream));
  std::array<float, 5> b{}, c{};
  for (int i = 0; i < 5; ++i) {
    if (i & 1) { c[i] = timed(candidate, stream); b[i] = timed(baseline, stream); }
    else { b[i] = timed(baseline, stream); c[i] = timed(candidate, stream); }
  }
  std::cout << std::setprecision(9) << "{\"evidence\":\"synthetic_decode_WMMA\",\"batch\":" << batch
    << ",\"position\":" << position << ",\"splits\":" << splits << ",\"graph\":" << (graph ? "true" : "false")
    << ",\"same_build\":true,\"trials\":5,\"iterations\":16,\"includes_merge_and_status_clear\":true"
    << ",\"native_ms\":" << median(b) << ",\"wmma_ms\":" << median(c)
    << ",\"speedup\":" << median(b) / median(c) << ",\"native_samples_ms\":[";
  for (int i = 0; i < 5; ++i) { if (i) std::cout << ','; std::cout << b[i]; }
  std::cout << "],\"wmma_samples_ms\":[";
  for (int i = 0; i < 5; ++i) { if (i) std::cout << ','; std::cout << c[i]; }
  std::cout << "],\"model_gate\":\"NOT_RUN\"}\n";
}
void run_case(int batch, uint32_t position, int splits, float scale, bool ties,
              bool bench, bool graph_bench, bool shared_cache = false) {
  FastAttention a; a.key_dim = a.value_dim = 512; a.kv_heads = 2; a.queries = batch;
  a.capacity = position + 2; a.position_upper_bound = position + 1; a.splits = splits;
  a.separate_caches = !shared_cache;
  const size_t stride = size_t(a.capacity) * 1024 + 17, count = size_t(batch) * 8192;
  const int caches = shared_cache ? 1 : batch;
  std::vector<__half> k(size_t(caches) * stride), v(k.size());
  std::vector<float> q(count);
  std::vector<uint32_t> positions(batch);
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = __float2half_rn(.1f * sample(i + 31));
    v[i] = __float2half_rn(.5f * sample(i + 917));
  }
  for (size_t i = 0; i < q.size(); ++i) q[i] = scale * sample(i + 411);
  for (int row = 0; row < batch; ++row) {
    a.cache_row_offsets[row] = uint64_t(batch - 1 - row) * stride;
    positions[row] = position - std::min(position, uint32_t(row * 37));
  }
  if (ties) {
    // Almost identical signed key vectors create correlated scores and ties.
    for (int cache = 0; cache < caches; ++cache)
      for (uint32_t p = 0; p < a.capacity; ++p)
        for (int kh = 0; kh < 2; ++kh)
          for (int d = 0; d < 512; ++d)
            k[size_t(cache) * stride + (size_t(p) * 2 + kh) * 512 + d] =
              __float2half_rn(.1f * sample(kh * 512 + d + 73) + float(int(p % 3) - 1) * 0.00001f);
    for (int row = 0; row < batch; ++row)
      for (int h = 0; h < 16; ++h)
        for (int d = 0; d < 512; ++d)
          q[(size_t(row) * 16 + h) * 512 + d] = scale * sample((h / 8) * 512 + d + 73);
  }
  // Even heads exercise signed half-exact Q, odd heads retain FP32 residuals.
  for (size_t i = 0; i < count; ++i)
    if ((i / 512) % 2 == 0) q[i] = __half2float(__float2half_rn(q[i]));
  Device<__half> dk(k.size()), dv(v.size()); Device<float> dq(count), reference(count), candidate(count + 32);
  Device<uint32_t> dp(batch), status(1);
  const size_t bytes = decode_attention_wmma_workspace_bytes(a);
  Device<float> ref_scratch(bytes / 4 + 32), cand_scratch(bytes / 4 + 32);
  Stream stream; dk.put(k); dv.put(v); dq.put(q); dp.put(positions);
  auto native = [&] { fast_attention(dq.p, dk.p, dv.p, dp.p, reference.p, ref_scratch.p + 16, bytes, a, stream.p); };
  auto wmma = [&] { decode_attention_wmma(dq.p, dk.p, dv.p, dp.p, candidate.p + 16,
      cand_scratch.p + 16, bytes, a, status.p, stream.p); };
  auto flag = [&] { uint32_t x; check(hipMemcpy(&x, status.p, 4, hipMemcpyDeviceToHost)); return x; };
  auto guards = [&] {
    uint32_t guard[32];
    for (auto pair : {std::make_pair(candidate.p, count), std::make_pair(cand_scratch.p, bytes / 4)}) {
      check(hipMemcpy(guard, pair.first, 64, hipMemcpyDeviceToHost));
      check(hipMemcpy(guard + 16, pair.first + 16 + pair.second, 64, hipMemcpyDeviceToHost));
      for (auto x : guard) require(x == 0xcdcdcdcd, "output/scratch guard overwritten");
    }
  };
  auto compare = [&] {
    check(hipMemsetAsync(candidate.p, 0xcd, (count + 32) * 4, stream.p));
    check(hipMemsetAsync(cand_scratch.p, 0xcd, bytes + 128, stream.p));
    check(hipMemsetAsync(status.p, 0, 4, stream.p));
    native(); wmma(); check(hipStreamSynchronize(stream.p));
    require(flag() == 0, "unexpected WMMA status");
    std::vector<float> x(count), y(count);
    check(hipMemcpy(x.data(), reference.p, count * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(y.data(), candidate.p + 16, count * 4, hipMemcpyDeviceToHost));
    float max_abs = 0; size_t failures = 0;
    for (size_t i = 0; i < count; ++i) {
      const float delta = std::fabs(x[i] - y[i]); max_abs = std::max(max_abs, delta);
      if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || delta > 1e-3f + 1e-3f * std::fabs(x[i])) ++failures;
    }
    std::cout << "WMMA C=" << batch << " position=" << position << " splits=" << splits
      << " Qscale=" << scale << " ties=" << ties << " separate=" << a.separate_caches
      << " max_abs=" << std::setprecision(9) << max_abs << " failures=" << failures << '\n';
    guards(); require(!failures, "combined tolerance 1e-3 + 1e-3*abs(native) failed");
  };
  compare();
  if (bench) {
    // A fresh status word is included in every candidate invocation. Both
    // timings include the two attention dispatches and final output merge.
    auto measured = [&] { check(hipMemsetAsync(status.p, 0, 4, stream.p)); wmma(); };
    benchmark(native, measured, stream.p, batch, position, splits, false);
    require(flag() == 0, "benchmark status failed");
    if (graph_bench) {
      Graph ng, wg; ng.capture(native, stream.p); wg.capture(measured, stream.p);
      auto nr = [&] { check(hipGraphLaunch(ng.executable, stream.p)); };
      auto wr = [&] { check(hipGraphLaunch(wg.executable, stream.p)); };
      benchmark(nr, wr, stream.p, batch, position, splits, true);
      require(flag() == 0, "graph benchmark status failed");
    }
  }
  if (position != 17) return;
  auto expect_bad = [&](uint32_t expected, bool all_heads) {
    check(hipMemsetAsync(status.p, 0, 4, stream.p)); wmma(); check(hipStreamSynchronize(stream.p));
    const uint32_t actual = flag();
    if ((actual & expected) != expected)
      throw std::runtime_error("missing sticky error flag: expected=" + std::to_string(expected) +
                               " actual=" + std::to_string(actual));
    std::vector<float> output(count); check(hipMemcpy(output.data(), candidate.p + 16, count * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
      const bool affected = all_heads ? i / 8192 == size_t(batch - 1) : i < 512;
      require(affected ? std::isnan(output[i]) : std::isfinite(output[i]), "error NaN isolation failed");
    }
    guards();
  };
  const float saved = q[0];
  for (float x : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                  -std::numeric_limits<float>::infinity(), 65505.f, -65505.f}) {
    q[0] = x; dq.put(q);
    expect_bad(std::isfinite(x) ? fast_attention_wmma_query_overflow : fast_attention_wmma_nonfinite, false);
  }
  q[0] = saved; dq.put(q);
  const uint32_t sticky = flag(); wmma(); check(hipStreamSynchronize(stream.p));
  require(flag() == sticky, "status was reset by a valid invocation");
  compare();
  for (uint32_t p : {a.position_upper_bound, a.capacity, UINT32_MAX}) {
    positions.back() = p; dp.put(positions); expect_bad(fast_attention_wmma_invalid_position, true);
  }
  std::cout << "PASS exceptional inputs, sticky status, guards\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    bool gpu = false, bench = false, graph = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--run-gpu") gpu = true; else if (arg == "--bench") bench = true;
      else if (arg == "--graph") graph = true;
      else throw std::invalid_argument("usage: decode_attention_wmma_test [--run-gpu] [--bench] [--graph]");
    }
    host_cases();
    if (!gpu) return 0;
    hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop, 0));
    require(std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0 && prop.warpSize == 32, "gfx1100/wave32 required");
    // Correctness gates finish before any timing. Stop on the first failed gate.
    for (int splits : {32, 64}) for (int batch : {1, 2, 4}) {
      run_case(batch, 17, splits, 1, false, false, false);
      for (uint32_t p : {12003u, 19007u}) for (float scale : {1.f, 10.f, 100.f})
        run_case(batch, p, splits, scale, false, false, false);
      for (uint32_t p : {12003u, 19007u}) run_case(batch, p, splits, 100, true, false, false);
    }
    run_case(3, 17, 128, 10, false, false, false);
    run_case(4, 17, 64, 1, false, false, false, true);
    std::cout << "PASS synthetic correctness; model_gate=NOT_RUN\n";
    if (bench) for (int splits : {32, 64}) for (int batch : {1, 2, 4})
      for (uint32_t p : {12003u, 19007u}) run_case(batch, p, splits, 1, false, true, graph);
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
