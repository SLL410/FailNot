// Native synthetic Q4_0 microbenchmark; no model execution or speed claims.
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1100 -Iinclude tools/kernel_bench.hip src/kernels.hip -o /tmp/g4-kernel-bench
#include "g4/kernels.hpp"
#include "g4/json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(hipError_t e) {
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
struct Buffer {
  void *p = nullptr;
  explicit Buffer(size_t bytes) { check(hipMalloc(&p, bytes)); }
  ~Buffer() { if (p) (void)hipFree(p); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};
struct Resources {
  hipStream_t stream = nullptr;
  hipEvent_t start = nullptr, stop = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  ~Resources() {
    if (stream) (void)hipStreamSynchronize(stream);
    if (exec) (void)hipGraphExecDestroy(exec);
    if (graph) (void)hipGraphDestroy(graph);
    if (start) (void)hipEventDestroy(start);
    if (stop) (void)hipEventDestroy(stop);
    if (stream) (void)hipStreamDestroy(stream);
  }
};
struct Shape { const char *name; int rows, cols; };
struct Device { hipDeviceProp_t props{}; int index = 0, driver = 0, runtime = 0; };

void verify(const Shape &s, int batch, const std::vector<unsigned char> &w,
            const std::vector<float> &x, const Buffer &out) {
  const std::array<int, 5> rows{0, 1, s.rows / 3, s.rows / 2, s.rows - 1};
  for (int b = 0; b < batch; ++b) {
    for (int row : rows) {
      double expected = 0;
      for (int j = 0; j < s.cols; ++j) {
        size_t block = (size_t(row) * (s.cols / 32) + j / 32) * 18;
        __half_raw raw;
        raw.x = unsigned(w[block]) | (unsigned(w[block + 1]) << 8);
        __half scale = raw;
        int packed = w[block + 2 + j % 16];
        int q = ((j % 32 < 16 ? packed : packed >> 4) & 15) - 8;
        expected += double(__half2float(scale)) * q * x[size_t(b) * s.cols + j];
      }
      float actual = 0;
      check(hipMemcpy(&actual, static_cast<const float *>(out.p) + size_t(b) * s.rows + row,
                      sizeof(actual), hipMemcpyDeviceToHost));
      if (!std::isfinite(actual) || std::abs(actual - expected) > 2e-4 * (1 + std::abs(expected)))
        throw std::runtime_error(std::string("CPU subset mismatch: ") + s.name +
                                 " batch=" + std::to_string(b) + " row=" + std::to_string(row));
    }
  }
}

void bench(const Shape &s, int batch, int iterations, const Device &device) {
  const size_t weight_bytes = size_t(s.rows) * (s.cols / 32) * 18;
  std::vector<unsigned char> w(weight_bytes);
  // Exact binary half scales and integer arithmetic make the seed reproducible.
  for (size_t block = 0; block < w.size() / 18; ++block) {
    __half_raw raw = __float2half(float(block % 7 + 1) / 32);
    w[block * 18] = raw.x & 255;
    w[block * 18 + 1] = raw.x >> 8;
    for (int j = 0; j < 16; ++j)
      w[block * 18 + 2 + j] = ((j + 3 * block) % 16) | (((7 * j + block) % 16) << 4);
  }
  std::vector<float> x(size_t(batch) * s.cols);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = float(int((i * 17 + 13) % 257) - 128) / 512;
  Buffer dw(weight_bytes), dx(x.size() * sizeof(float)), dy(size_t(batch) * s.rows * sizeof(float));
  Resources r;
  check(hipStreamCreateWithFlags(&r.stream, hipStreamNonBlocking));
  check(hipEventCreate(&r.start));
  check(hipEventCreate(&r.stop));
  check(hipMemcpy(dw.p, w.data(), weight_bytes, hipMemcpyHostToDevice));
  check(hipMemcpy(dx.p, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  auto launch = [&] {
    if (batch == 1)
      g4::gpu::q4_matvec(dw.p, static_cast<float *>(dx.p), static_cast<float *>(dy.p), s.rows, s.cols, r.stream);
    else
      g4::gpu::q4_matvec_batch(dw.p, static_cast<float *>(dx.p), static_cast<float *>(dy.p), s.rows, s.cols, batch, r.stream);
  };
  for (int i = 0; i < 3; ++i) launch();
  check(hipStreamSynchronize(r.stream));
  verify(s, batch, w, x, dy);
  // One fixed-shape launch per replay, captured once outside all timed trials.
  check(hipStreamBeginCapture(r.stream, hipStreamCaptureModeThreadLocal));
  launch();
  check(hipStreamEndCapture(r.stream, &r.graph));
  check(hipGraphInstantiate(&r.exec, r.graph, nullptr, nullptr, 0));
  for (int mode = 0; mode < 2; ++mode) {
    auto enqueue = [&] { if (mode) check(hipGraphLaunch(r.exec, r.stream)); else launch(); };
    for (int i = 0; i < 3; ++i) enqueue();
    check(hipStreamSynchronize(r.stream));
    verify(s, batch, w, x, dy);
    std::array<double, 5> samples{};
    for (double &sample : samples) {
      check(hipEventRecord(r.start, r.stream));
      for (int i = 0; i < iterations; ++i) enqueue();
      check(hipEventRecord(r.stop, r.stream));
      check(hipEventSynchronize(r.stop));
      float elapsed = 0;
      check(hipEventElapsedTime(&elapsed, r.start, r.stop));
      sample = double(elapsed) / iterations;
      if (!(sample > 0) || !std::isfinite(sample)) throw std::runtime_error("Invalid event timing");
    }
    double mean = 0, variance = 0;
    for (double v : samples) mean += v / samples.size();
    for (double v : samples) variance += (v - mean) * (v - mean) / samples.size();
    auto sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    std::cout << std::setprecision(12)
              << "{\"kind\":\"kernel_microbenchmark\",\"synthetic\":true,\"model_speed_claim\":false,\"shape\":";
    g4::json_string(std::cout, s.name);
    std::cout << ",\"backend\":\"" << g4::gpu::linear_backend_name() << "\",\"mode\":\"" << (mode ? "hip_graph_replay" : "direct")
              << "\",\"api\":\"" << (batch == 1 ? "q4_matvec" : "q4_matvec_batch")
              << "\",\"rows\":" << s.rows << ",\"cols\":" << s.cols << ",\"batch\":" << batch
              << ",\"iterations\":" << iterations << ",\"repetitions\":5,\"median_ms\":" << sorted[2]
              << ",\"min_ms\":" << sorted[0] << ",\"stddev_ms\":" << std::sqrt(variance)
              << ",\"variance_ms2\":" << variance << ",\"estimated_weight_bytes\":" << weight_bytes
              // Unique shared weights once per invocation: not measured DRAM traffic.
              << ",\"estimated_weight_bytes_per_second\":" << weight_bytes * 1000.0 / sorted[2]
              << ",\"bandwidth_basis\":\"unique_shared_weights_per_invocation_not_measured_dram\""
              << ",\"cpu_subset_check\":\"PASS\",\"checked_rows_per_batch\":5,\"seed\":0"
              << ",\"timing\":\"hip_events_per_invocation\",\"samples_ms\":[";
    for (size_t i = 0; i < samples.size(); ++i) std::cout << (i ? "," : "") << samples[i];
    std::cout << "],\"device_index\":" << device.index << ",\"gpu\":";
    g4::json_string(std::cout, device.props.name);
    std::cout << ",\"gfx_target\":";
    g4::json_string(std::cout, device.props.gcnArchName);
    std::cout << ",\"hip_driver_version\":" << device.driver
              << ",\"hip_runtime_version\":" << device.runtime << "}\n" << std::flush;
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    int override_iterations = 0;
    std::string backend = "reference";
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--help") == 0) {
        std::cout << "Usage: kernel_bench [--iterations N] [--backend reference|wave32]\n"
                     "Default: 10 iterations for token_output, 100 for other shapes; five trials per mode.\n"
                     "Synthetic native kernel timings only; no engine speed or capacity claim.\n";
        return 0;
      }
      if (std::strcmp(argv[i], "--backend") == 0) {
        if (++i == argc) throw std::invalid_argument("Missing backend");
        backend = argv[i];
        if (backend != "reference" && backend != "wave32") throw std::invalid_argument("Unknown backend");
        continue;
      }
      if (std::strcmp(argv[i], "--iterations") != 0 || ++i == argc)
        throw std::invalid_argument("Expected --iterations N or --help");
      const std::string value = argv[i];
      if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Iterations must be a positive integer");
      size_t used = 0;
      override_iterations = std::stoi(value, &used);
      if (used != value.size() || override_iterations <= 0)
        throw std::invalid_argument("Iterations must be a positive integer");
    }
    g4::gpu::set_linear_backend(backend == "reference" ? g4::gpu::LinearBackend::reference : g4::gpu::LinearBackend::wave32);
    Device d;
    check(hipGetDevice(&d.index));
    check(hipGetDeviceProperties(&d.props, d.index));
    check(hipDriverGetVersion(&d.driver));
    check(hipRuntimeGetVersion(&d.runtime));
    const Shape shapes[] = {{"projection", 2816, 4096}, {"expansion", 8192, 2816},
                            {"token_output", 262144, 2816},
                            {"expert_gate_up", 1408, 2816}, {"expert_down", 2816, 704}};
    for (const auto &s : shapes)
      for (int batch : {1, 2, 4})
        bench(s, batch, override_iterations ? override_iterations : (s.rows == 262144 ? 10 : 100), d);
  } catch (const std::exception &e) {
    std::cerr << "kernel_bench: " << e.what() << '\n';
    return 1;
  }
}
