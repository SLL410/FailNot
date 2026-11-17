#include "g4/fast_misc.hpp"
#include "g4/batch_kernels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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
// Frozen pre-parallel-exp route128 for same-build performance comparison.
struct RouteBaselinePartial { float value; int32_t id; int bad; };
__device__ bool route_baseline_better(float a, int ai, float b, int bi) {
  return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
}
// Logical wave32 partitions also work on wave64; no cross-partition votes.
__device__ RouteBaselinePartial route_baseline_wave_max(RouteBaselinePartial p) {
  for (int delta = 16; delta; delta /= 2) {
    float value = __shfl_down(p.value, delta, 32);
    int id = __shfl_down(p.id, delta, 32);
    p.bad |= __shfl_down(p.bad, delta, 32);
    if (route_baseline_better(value, id, p.value, p.id)) { p.value = value; p.id = id; }
  }
  return p;
}
__global__ void route128_serial_exp_baseline(const float* x, int32_t* ids, float* weights, int batch) {
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  // Keep every physical wave active through shuffles, including tail rows.
  bool active = row < batch;
  float values[4];
  int bad = 0;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    values[j] = active ? x[size_t(row) * 128 + j * 32 + lane] : 0.f;
    bad |= !isfinite(values[j]);
  }
  RouteBaselinePartial finite = route_baseline_wave_max({0.f, lane, bad});
  bad = __shfl(finite.bad, 0, 32);
  if (bad) {
    if (active && lane < 8) {
      ids[size_t(row) * 8 + lane] = -1;
      weights[size_t(row) * 8 + lane] = NAN;
    }
    return;
  }
  float selected[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    RouteBaselinePartial p{-INFINITY, -1, 0};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int id = j * 32 + lane;
      if (values[j] != -INFINITY && route_baseline_better(values[j], id, p.value, p.id))
        p = {values[j], id, 0};
    }
    p = route_baseline_wave_max(p);
    int winner = __shfl(p.id, 0, 32);
    if (!lane) {
      selected[k] = p.value;
      if (active) ids[size_t(row) * 8 + k] = winner;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j * 32 + lane == winner) values[j] = -INFINITY;
  }
  if (active && !lane) {
    float total = 0.f, maximum = selected[0];
    // This loop deliberately retains the serial expf/sum operation order.
    for (int k = 0; k < 8; ++k) {
      selected[k] = expf(selected[k] - maximum);
      total += selected[k];
    }
    for (int k = 0; k < 8; ++k)
      weights[size_t(row) * 8 + k] = total ? selected[k] / total : NAN;
  }
}

void reference_top8(const float* x, int32_t* ids, float* w, int batch, hipStream_t s) {
  for (int begin = 0; begin < batch; begin += 128) {
    int count = std::min(128, batch - begin);
    g4::gpu::top8_batch(x + size_t(begin) * 128, 128, ids + begin * 8,
                        w + begin * 8, count, s);
  }
}
void routing_tests(hipStream_t s) {
  std::mt19937 random(731);
  for (int batch : {1, 3, 4, 5, 128, 512}) {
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
    g4::gpu::top8_batch_fast(dx.p, 128, fi.p, fw.p, batch, s);
    auto ref_ids = ri.get(batch * 8, s), fast_ids = fi.get(batch * 8, s);
    auto ref_weights = rw.get(batch * 8, s), fast_weights = fw.get(batch * 8, s);
    expect(ref_ids == fast_ids, "top8 ordered IDs differ from original");
    for (size_t i = 0; i < fast_weights.size(); ++i)
      expect(same(ref_weights[i], fast_weights[i]), "top8 weight bits differ from original");
    for (int k = 0; k < 8; ++k) {
      expect(fast_ids[k] == k, "top8 lowest-ID tie failed");
      expect(fast_weights[k] == .125f, "top8 selected normalization failed");
    }
    // Independent ordering oracle for finite rows.
    for (int row = 0; row < batch; ++row) {
      const float* p = x.data() + row * 128;
      bool finite = std::all_of(p, p + 128, [](float v) { return std::isfinite(v); });
      if (!finite) {
        for (int k = 0; k < 8; ++k) {
          expect(fast_ids[row * 8 + k] == -1, "top8 accepted nonfinite input");
          expect(std::isnan(fast_weights[row * 8 + k]), "top8 failure weight is not NaN");
        }
        continue;
      }
      std::array<int, 128> order;
      for (int i = 0; i < 128; ++i) order[i] = i;
      std::stable_sort(order.begin(), order.end(), [p](int a, int b) { return p[a] > p[b]; });
      for (int k = 0; k < 8; ++k)
        expect(fast_ids[row * 8 + k] == order[k], "top8 CPU ordering oracle failed");
    }
  }
  std::puts("PASS top8: exact original IDs/weight bits; batch 1..512, ties, NaN/Inf");
}

void routing_parallel_exp_tests(hipStream_t s) {
  std::mt19937 random(101719);
  for (int batch : {1, 4, 5, 128, 512}) {
    Device<float> dx(size_t(batch)*128), rw(batch*8), fw(batch*8), bw(batch*8);
    Device<int32_t> ri(batch*8), fi(batch*8), bi(batch*8);
    for (int round=0;round<24;++round) {
      std::vector<float> x(size_t(batch)*128);
      const float magnitude=round%4==0 ? 1e-6f : round%4==1 ? .0009765625f : round%4==2 ? .03125f : 1e20f;
      for(auto& a:x) a=float(int(random()%20001)-10000)*magnitude;
      for(int row=0;row<batch;++row) {
        float* p=x.data()+size_t(row)*128;
        if(round%8==0) {
          std::fill(p,p+128,-200.f);p[0]=0.f;
          for(int k=1;k<8;++k)p[k]=-84.f-k;
        }
        if(round%8==1) for(int k=0;k<128;++k)p[k]=float(k%11)*.00001f;
        if(round%8==2 && row%4==0) p[random()%128]=NAN;
        if(round%8==3 && row%4==1) p[random()%128]=INFINITY;
        if(round%8==4 && row%4==2) p[random()%128]=-INFINITY;
        if(round%8==5) for(int k=0;k<128;++k)p[k]=k&1 ? -0.f : 0.f;
        if(round%8==6) {
          std::fill(p,p+128,-std::numeric_limits<float>::max());
          p[0]=std::numeric_limits<float>::max();
        }
      }
      dx.put(x,s);
      reference_top8(dx.p,ri.p,rw.p,batch,s);
      route128_serial_exp_baseline<<<(batch+3)/4,128,0,s>>>(dx.p,bi.p,bw.p,batch);
      check(hipGetLastError());
      g4::gpu::top8_batch_fast(dx.p,128,fi.p,fw.p,batch,s);
      auto original=ri.get(batch*8,s),baseline=bi.get(batch*8,s),candidate=fi.get(batch*8,s);
      expect(original==baseline && original==candidate,"parallel exp routing IDs changed");
      auto original_w=rw.get(batch*8,s),baseline_w=bw.get(batch*8,s),candidate_w=fw.get(batch*8,s);
      for(size_t k=0;k<original_w.size();++k) {
        expect(same(original_w[k],baseline_w[k]),"frozen routing baseline weight bits changed");
        expect(same(original_w[k],candidate_w[k]),"parallel exp routing exact weight bits changed");
      }
      for(int variant : {0,1}) {
        g4::gpu::top8_batch_sort_candidate(dx.p,128,fi.p,fw.p,batch,variant,s);
        candidate=fi.get(batch*8,s);candidate_w=fw.get(batch*8,s);
        expect(original==candidate,"sort candidate original ordered IDs changed");
        for(size_t k=0;k<original_w.size();++k)
          expect(same(original_w[k],candidate_w[k]),"sort candidate exact original weight bits changed");
        for(int row=0;row<batch;++row) {
          const float* p=x.data()+size_t(row)*128;
          if(!std::all_of(p,p+128,[](float a){return std::isfinite(a);}))continue;
          std::array<int,128> order;
          for(int i=0;i<128;++i)order[i]=i;
          std::stable_sort(order.begin(),order.end(),[p](int a,int b){return p[a]>p[b];});
          for(int k=0;k<8;++k)expect(candidate[row*8+k]==order[k],"sort candidate CPU stable-order oracle failed");
        }
      }
    }
  }
  std::puts("PASS routing/sort candidates: CPU stable IDs; original and previous-fast ID/weight bits; 24 rounds, batch 1..512, subnormal exp, nonfinite, ties");
}
void argmax_case(int vocab, int batch, float cap, int mode, hipStream_t s) {
  std::mt19937 random(193);
  std::vector<float> x(size_t(vocab) * batch);
  for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0078125f;
  for (int row = 0; row < batch; ++row) {
    float* p = x.data() + size_t(row) * vocab;
    if (mode == 1) {
      std::fill(p, p + vocab, -100.f);
      // Different raw maxima tie only AFTER FP32 softcap saturation.
      p[0] = 1000.f;
      p[vocab - 1] = 2000.f;
    } else if (mode == 2) {
      std::fill(p, p + vocab, -1000.f);
      p[0] = -2000.f;
    } else if (mode == 3) {
      std::fill(p, p + vocab, -0.f);
      p[vocab - 1] = 0.f;
    } else if (mode == 4) {
      p[(row * 997 + vocab - 1) % vocab] = row % 3 == 0 ? NAN : row % 3 == 1 ? INFINITY : -INFINITY;
    } else if (vocab > 4097) {
      p[2047] = 50.f; p[2048] = 50.f; p[4096] = 50.f;
    }
  }
  Device<float> dx(x.size()), rv(batch), fv(batch);
  Device<int32_t> ri(batch), fi(batch);
  size_t bytes = g4::gpu::argmax_fast_workspace_bytes(vocab, batch);
  Device<unsigned char> scratch(bytes);
  dx.put(x, s);
  for (int row = 0; row < batch; ++row)
    g4::gpu::argmax_checked(dx.p + size_t(row) * vocab, vocab,
                            ri.p + row, rv.p + row, cap, s);
  g4::gpu::argmax_batch_fast_checked(dx.p, vocab, fi.p, batch, scratch.p, bytes, fv.p, cap, s);
  auto ref_ids = ri.get(batch, s), fast_ids = fi.get(batch, s);
  auto ref_values = rv.get(batch, s), fast_values = fv.get(batch, s);
  expect(ref_ids == fast_ids, "argmax IDs differ from original");
  for (int row = 0; row < batch; ++row) {
    expect(same(ref_values[row], fast_values[row]), "argmax value bits differ from original");
    if (mode >= 1 && mode <= 3) expect(fast_ids[row] == 0, "argmax transformed tie did not choose ID 0");
    if (mode == 4) {
      expect(fast_ids[row] == -1 && std::isnan(fast_values[row]), "argmax accepted nonfinite input");
    }
  }
  // Null values, single-row wrapper, and caller scratch reuse on the same stream.
  g4::gpu::argmax_fast_checked(dx.p, vocab, fi.p, scratch.p, bytes, nullptr, cap, s);
  expect(fi.get(1, s)[0] == ref_ids[0], "argmax single wrapper failed");
}
void argmax_tests(hipStream_t s) {
  for (int n : {1, 31, 255, 256, 2047, 2048, 2049, 262144}) {
    argmax_case(n, 4, 30.f, 0, s);
    argmax_case(n, 4, 0.f, 0, s);
  }
  for (int mode = 1; mode <= 4; ++mode) argmax_case(262144, 4, 30.f, mode, s);
  argmax_case(257, 512, 30.f, 0, s);
  std::puts("PASS argmax: exact original IDs/value bits; saturation, boundaries, nonfinite, batch 512");
}

void norm_tests(hipStream_t s) {
  std::mt19937 random(927);
  float max_abs = 0.f, max_rel = 0.f;
  for (int cols : {256, 512, 2816}) for (int rows : {1, 3, 4, 5, 32, 512}) {
    for (int mode = 0; mode < 4; ++mode) {
      std::vector<float> x(size_t(rows) * cols), w(cols);
      for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0009765625f;
      for (auto& a : w) a = float(int(random() % 2049) - 1024) * .001953125f;
      if (mode == 1) std::fill(x.begin(), x.end(), 0.f);
      if (mode == 2) for (auto& a : x) a *= 1e-10f;
      if (mode == 3) for (size_t i = 0; i < x.size(); ++i) x[i] = i % 31 == 0 ? 1000.f : 1e-4f;
      Device<float> dx(x.size()), dw(cols), reference(x.size()), fast(x.size());
      dx.put(x, s); dw.put(w, s);
      const float* weight = mode & 1 ? nullptr : dw.p;
      g4::gpu::rms_norm(dx.p, weight, reference.p, rows, cols, 1e-6f, s);
      g4::gpu::rms_norm_fast(dx.p, weight, fast.p, rows, cols, 1e-6f, s);
      auto ref = reference.get(x.size(), s), actual = fast.get(x.size(), s);
      for (size_t i = 0; i < x.size(); ++i) {
        float d = std::abs(ref[i] - actual[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(std::abs(ref[i]), 1e-20f));
        expect(std::isfinite(actual[i]) && d <= 3e-6f + 3e-6f * std::abs(ref[i]),
               "RMSNorm original tolerance failed");
      }
      g4::gpu::rms_norm_fast(dx.p, weight, dx.p, rows, cols, 1e-6f, s);
      auto inplace = dx.get(x.size(), s);
      for (size_t i = 0; i < x.size(); ++i)
        expect(same(inplace[i], actual[i]), "RMSNorm in-place differs from out-of-place");
    }
  }
  std::printf("PASS RMSNorm: original tolerance atol=3e-6 rtol=3e-6; max_abs=%.9g max_rel=%.9g\n", max_abs, max_rel);
}

void reference_router_input(const float* x, const float* channels, float* out,
                             int rows, float eps, float factor, hipStream_t s) {
  g4::gpu::rms_norm(x, nullptr, out, rows, 2816, eps, s);
  g4::gpu::scale(out, factor, out, size_t(rows) * 2816, s);
  for (int row = 0; row < rows; ++row)
    g4::gpu::mul(out + size_t(row) * 2816, channels,
                  out + size_t(row) * 2816, 2816, s);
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
void ordered_norm_tests(hipStream_t s) {
  std::mt19937 random(8491);
  for (int cols : {256, 512}) for (int rows : {1, 4, 32, 512}) {
    std::vector<float> x(size_t(rows) * cols), w(cols);
    for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0009765625f;
    for (auto& a : w) a = float(int(random() % 2049) - 1024) * .001953125f;
    Device<float> dx(x.size()), dw(cols), reference(x.size()), candidate(x.size());
    dx.put(x, s); dw.put(w, s);
    for (bool weighted : {false, true}) {
      const float* weight = weighted ? dw.p : nullptr;
      g4::gpu::rms_norm(dx.p, weight, reference.p, rows, cols, 1e-6f, s);
      g4::gpu::fast_norm_exact(dx.p, weight, candidate.p, rows, cols, 1e-6f, s);
      std::string label = "ordered head norm cols=" + std::to_string(cols) +
          " rows=" + std::to_string(rows) + " weighted=" + std::to_string(weighted);
      require_parity(reference.get(x.size(), s), candidate.get(x.size(), s), label.c_str());
    }
  }
  constexpr int cols = 2816;
  const float factor = 1 / std::sqrt(float(cols));
  for (int rows : {1, 3, 4, 5, 32, 512}) for (int mode = 0; mode < 8; ++mode) {
    std::vector<float> x(size_t(rows) * cols), w(cols);
    for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0009765625f;
    for (auto& a : w) a = float(int(random() % 2049) - 1024) * .001953125f;
    if (mode == 1) for (size_t i = 0; i < x.size(); ++i) x[i] = i & 1 ? -0.f : 0.f;
    if (mode == 2) for (auto& a : x) a *= 1e-20f;
    if (mode == 3) for (size_t i = 0; i < x.size(); ++i) x[i] = i % 31 ? 1e-4f : 1000.f;
    if (mode == 4) {
      // Exponent spread exercises the original FMA chain and reduction grouping.
      for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::ldexp(float(int(i % 127) - 63), int(i % 101) - 60);
    }
    if (mode == 5) {
      // Intermediate FP32 under/overflow makes multiplication reassociation visible.
      std::array<float, 8> channels{0.f, -0.f, 1.f, -1.f, 1e-38f, 1e38f,
          std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max()};
      for (int col = 0; col < cols; ++col) w[col] = channels[col % channels.size()];
    }
    if (mode == 6) x[cols - 1] = INFINITY;
    if (mode == 7) x[0] = NAN;
    float eps = mode == 2 ? 1e-12f : mode == 4 ? .125f : 1e-6f;
    Device<float> dx(x.size()), dw(cols), reference(x.size()), candidate(x.size());
    dx.put(x, s); dw.put(w, s);
    for (bool weighted : {false, true}) {
      const float* weight = weighted ? dw.p : nullptr;
      g4::gpu::rms_norm(dx.p, weight, reference.p, rows, cols, eps, s);
      g4::gpu::rms_norm_2816_ordered(dx.p, weight, candidate.p, rows, eps, s);
      auto ref = reference.get(x.size(), s), actual = candidate.get(x.size(), s);
      require_parity(ref, actual, "ordered RMSNorm exact-original parity");
      g4::gpu::rms_norm_2816_ordered(dx.p, weight, dx.p, rows, eps, s);
      require_parity(ref, dx.get(x.size(), s), "ordered RMSNorm in-place parity");
      dx.put(x, s);
    }
    for (float scale : {factor, 1e-38f}) {
      reference_router_input(dx.p, dw.p, reference.p, rows, eps, scale, s);
      g4::gpu::router_input_2816(dx.p, dw.p, candidate.p, rows, eps, scale, s);
      auto ref = reference.get(x.size(), s), actual = candidate.get(x.size(), s);
      require_parity(ref, actual, "router input exact-original FP32 boundaries");
      g4::gpu::router_input_2816(dx.p, dw.p, dx.p, rows, eps, scale, s);
      require_parity(ref, dx.get(x.size(), s), "router input in-place parity");
      dx.put(x, s);
    }
  }
  std::puts("PASS ordered H2816 RMSNorm/router fusion: original output bits (NaNs by classification), in-place, FP32 boundaries");
}
void reference_norm_residual(const float* x, const float* weight,
                              const float* residual, float* out, int rows,
                              float eps, const float* layer_scale, hipStream_t s) {
  g4::gpu::rms_norm(x, weight, out, rows, 2816, eps, s);
  g4::gpu::add(residual, out, out, size_t(rows) * 2816, s);
  if (layer_scale) g4::gpu::scale_device(out, layer_scale, out, size_t(rows) * 2816, s);
}
void norm_residual_tests(hipStream_t s) {
  constexpr int cols = 2816;
  std::mt19937 random(519);
  for (int rows : {1, 3, 4, 5, 32, 512}) for (int mode = 0; mode < 6; ++mode) {
    std::vector<float> x(size_t(rows) * cols), residual(x.size()), weight(cols);
    for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0009765625f;
    for (auto& a : residual) a = float(int(random() % 8193) - 4096) * .0009765625f;
    for (auto& a : weight) a = float(int(random() % 2049) - 1024) * .001953125f;
    if (mode == 1) {
      // Small residuals beside normalized values expose an accidental FMA.
      for (size_t i = 0; i < residual.size(); ++i) residual[i] = std::ldexp(x[i], -24);
    }
    if (mode == 2) {
      std::fill(x.begin(), x.end(), -0.f);
      std::fill(residual.begin(), residual.end(), 0.f);
    }
    if (mode == 3) {
      for (auto& a : x) a *= 1e-20f;
      std::fill(weight.begin(), weight.end(), 1e30f);
      for (auto& a : residual) a *= 1e-30f;
    }
    if (mode == 4) x[cols - 1] = INFINITY;
    if (mode == 5) x[0] = NAN;
    float eps = mode == 3 ? 1e-12f : 1e-6f;
    Device<float> dx(x.size()), dr(x.size()), dw(cols), ref(x.size()), actual(x.size()), ds(1);
    dw.put(weight, s);
    for (bool weighted : {false, true}) for (int scaled = 0; scaled < 3; ++scaled) {
      dx.put(x, s); dr.put(residual, s);
      // Zero scale must follow the rounded addition (rather than distributing).
      std::vector<float> scalar{scaled == 2 ? -0.f : -1.25f}; ds.put(scalar, s);
      const float* layer_scale = scaled ? ds.p : nullptr;
      const float* w = weighted ? dw.p : nullptr;
      reference_norm_residual(dx.p, w, dr.p, ref.p, rows, eps, layer_scale, s);
      auto expected = ref.get(x.size(), s);
      g4::gpu::fast_norm_residual(dx.p, w, dr.p, actual.p, rows, cols, eps, layer_scale, s);
      require_parity(expected, actual.get(x.size(), s), "norm/residual/scale original parity");
      g4::gpu::fast_norm_residual(dx.p, w, dr.p, dr.p, rows, cols, eps, layer_scale, s);
      require_parity(expected, dr.get(x.size(), s), "norm/residual output aliases residual");
      dr.put(residual, s);
      g4::gpu::fast_norm_residual(dx.p, w, dr.p, dx.p, rows, cols, eps, layer_scale, s);
      require_parity(expected, dx.get(x.size(), s), "norm/residual output aliases x");
      dx.put(x, s);
      reference_norm_residual(dx.p, w, dx.p, ref.p, rows, eps, layer_scale, s);
      expected = ref.get(x.size(), s);
      g4::gpu::fast_norm_residual(dx.p, w, dx.p, dx.p, rows, cols, eps, layer_scale, s);
      require_parity(expected, dx.get(x.size(), s), "norm/residual all inputs/output alias");
    }
  }
  std::puts("PASS ordered norm/residual/device-scale: original output bits (NaNs by classification), all alias combinations");
}
void reference_ffn_finish(const float* dense, const float* moe, const float* residual,
                           const float* dw, const float* mw, const float* fw,
                           const float* scale, float* out, float* d, float* m,
                           float* combined, int rows, float eps, hipStream_t s,
                           bool optimized = false) {
  if (optimized) {
    g4::gpu::fast_norm_exact(dense, dw, d, rows, 2816, eps, s);
    g4::gpu::fast_norm_exact(moe, mw, m, rows, 2816, eps, s);
    g4::gpu::add(d, m, combined, size_t(rows) * 2816, s);
    g4::gpu::fast_norm_residual(combined, fw, residual, out, rows, 2816, eps, scale, s);
  } else {
    g4::gpu::rms_norm(dense, dw, d, rows, 2816, eps, s);
    g4::gpu::rms_norm(moe, mw, m, rows, 2816, eps, s);
    g4::gpu::add(d, m, combined, size_t(rows) * 2816, s);
    g4::gpu::rms_norm(combined, fw, out, rows, 2816, eps, s);
    g4::gpu::add(residual, out, out, size_t(rows) * 2816, s);
    g4::gpu::scale_device(out, scale, out, size_t(rows) * 2816, s);
  }
}
void reference_expert_moe(const float* raw, const int32_t* ids, const float* scales,
                           const float* weights, float* scaled, float* moe,
                           int rows, hipStream_t s) {
  for (int begin = 0; begin < rows; begin += 128) {
    int count = std::min(128, rows - begin);
    size_t b = size_t(begin) * 8 * 2816;
    g4::gpu::scale_expert_outputs(raw + b, scales, ids + begin * 8, scaled + b,
                                   128, count, 2816, s);
    g4::gpu::reduceexpert(scaled + b, weights + begin * 8, moe + size_t(begin) * 2816,
                           count, 2816, s);
  }
}
void ffn_finish_tests(hipStream_t s) {
  constexpr int cols = 2816;
  std::mt19937 random(77319);
  for (int rows : {1, 3, 4, 32}) for (int mode = 0; mode < 9; ++mode) {
    size_t n = size_t(rows) * cols;
    std::vector<float> dense(n), moe(n), residual(n), ex(n * 8);
    std::vector<float> dw(cols), mw(cols), fw(cols), scales(128), weights(rows * 8);
    std::vector<int32_t> ids(rows * 8);
    auto fill = [&](auto& v, float factor) {
      for (auto& a : v) a = float(int(random() % 20001) - 10000) * factor;
    };
    fill(dense, .0009765625f); fill(moe, .0009765625f); fill(residual, .000244140625f);
    fill(ex, .0009765625f); fill(dw, .000244140625f); fill(mw, .0001220703125f);
    fill(fw, .000244140625f); fill(scales, .0001220703125f);
    for (auto& a : weights) a = float(random() % 1025) / 8192.f;
    for (auto& a : ids) a = random() % 128;
    if (mode == 1) {
      std::fill(dense.begin(), dense.end(), -0.f);
      std::fill(moe.begin(), moe.end(), 0.f);
      std::fill(ex.begin(), ex.end(), -0.f);
    }
    if (mode == 2) for (size_t i = 0; i < n; ++i) {
      dense[i] = std::ldexp(float(int(i % 127) - 63), int(i % 101) - 60);
      moe[i] = dense[n - i - 1];
    }
    if (mode == 3) {
      for (auto& a : dense) a *= 1e-20f;
      for (auto& a : moe) a *= 1e-20f;
      for (auto& a : ex) a *= 1e-20f;
      std::fill(dw.begin(), dw.end(), 1e30f);
      std::fill(mw.begin(), mw.end(), -1e30f);
    }
    if (mode == 4) dense[cols - 1] = INFINITY;
    if (mode == 5) { moe[0] = NAN; ex[cols - 1] = NAN; }
    if (mode == 6) ids[0] = -1;
    if (mode == 7) ids.back() = 128;
    if (mode == 8) {
      std::fill(scales.begin(), scales.end(), std::numeric_limits<float>::max());
      for (auto& a : ex) a *= 1e-38f;
    }
    float eps = mode == 3 ? 1e-12f : 1e-6f;
    std::vector<float> scale{mode == 1 ? -0.f : -.875f};
    Device<float> dd(n), dm(n), dr(n), de(n * 8), dsc(128), drw(rows * 8);
    Device<float> ddw(cols), dmw(cols), dfw(cols), ds(1), out(n), ref(n), nd(n), nm(n), combined(n), scaled(n * 8), reduced(n);
    Device<int32_t> di(rows * 8);
    ddw.put(dw,s); dmw.put(mw,s); dfw.put(fw,s); ds.put(scale,s);
    dsc.put(scales,s); drw.put(weights,s); di.put(ids,s); de.put(ex,s);
    dd.put(dense,s); dm.put(moe,s); dr.put(residual,s);
    reference_ffn_finish(dd.p, dm.p, dr.p, ddw.p, dmw.p, dfw.p, ds.p,
                         ref.p, nd.p, nm.p, combined.p, rows, eps, s);
    auto expected = ref.get(n,s);
    for (int alias = -1; alias < 3; ++alias) {
      dd.put(dense,s); dm.put(moe,s); dr.put(residual,s);
      float* target = alias == 0 ? dd.p : alias == 1 ? dm.p : alias == 2 ? dr.p : out.p;
      g4::gpu::fast_ffn_finish(dd.p, dm.p, dr.p, ddw.p, dmw.p, dfw.p, ds.p,
                               target, rows, cols, eps, s);
      auto actual = alias == 0 ? dd.get(n,s) : alias == 1 ? dm.get(n,s) : alias == 2 ? dr.get(n,s) : out.get(n,s);
      require_parity(expected, actual, "FFN finish original pipeline bits");
    }
    dd.put(dense,s); dr.put(residual,s);
    reference_expert_moe(de.p, di.p, dsc.p, drw.p, scaled.p, reduced.p, rows, s);
    auto raw_expected = reduced.get(n,s);
    g4::gpu::fast_scale_reduce_experts(de.p, di.p, dsc.p, drw.p, dm.p, rows, 128, s);
    require_parity(raw_expected, dm.get(n,s), "parallel scale/reduce original output bits");
    reference_ffn_finish(dd.p, reduced.p, dr.p, ddw.p, dmw.p, dfw.p, ds.p,
                         ref.p, nd.p, nm.p, combined.p, rows, eps, s);
    expected = ref.get(n,s);
    g4::gpu::fast_ffn_finish(dd.p, dm.p, dr.p, ddw.p, dmw.p, dfw.p, ds.p,
                             out.p, rows, cols, eps, s);
    require_parity(expected, out.get(n,s), "parallel scale/reduce plus plain FFN finish original bits");
    for (int alias = -1; alias < 2; ++alias) {
      dd.put(dense,s); dr.put(residual,s);
      float* target = alias == 0 ? dd.p : alias == 1 ? dr.p : out.p;
      g4::gpu::fast_ffn_finish_experts(dd.p, de.p, di.p, dsc.p, drw.p, dr.p,
          ddw.p, dmw.p, dfw.p, ds.p, target, rows, cols, 128, eps, s);
      auto actual = alias == 0 ? dd.get(n,s) : alias == 1 ? dr.get(n,s) : out.get(n,s);
      require_parity(expected, actual, "FFN expert finish original scale/reduce/pipeline bits");
    }
  }
  std::puts("PASS FFN finish/raw-experts: original bits (NaNs by classification), aliases, nonfinite, invalid IDs, FP32 boundaries");
}
void scale_reduce_tests(hipStream_t s) {
  std::mt19937 random(9361);
  for(int rows : {1,4,128,512}) for(int mode=0;mode<4;++mode) {
    size_t n=size_t(rows)*2816;
    std::vector<float> ex(n*8),scale(128),route(rows*8);
    std::vector<int32_t> ids(rows*8);
    for(auto& a:ex)a=float(int(random()%20001)-10000)*.0009765625f;
    for(auto& a:scale)a=float(int(random()%20001)-10000)*.000244140625f;
    for(auto& a:route)a=float(random()%1025)/8192.f;
    for(auto& a:ids)a=random()%128;
    if(mode==1) {
      for(auto& a:ex)a*=1e-38f;
      std::fill(scale.begin(),scale.end(),1e38f);
    }
    if(mode==2) {ids[0]=-1;ids.back()=128;ex[2816]=NAN;}
    if(mode==3) {
      for(size_t i=0;i<ex.size();++i)ex[i]=i&1 ? -0.f : 0.f;
      std::fill(route.begin(),route.end(),-0.f);
    }
    Device<float> de(ex.size()),ds(128),dr(rows*8),scaled(ex.size()),ref(n),actual(n);
    Device<int32_t> di(rows*8);
    de.put(ex,s);ds.put(scale,s);dr.put(route,s);di.put(ids,s);
    reference_expert_moe(de.p,di.p,ds.p,dr.p,scaled.p,ref.p,rows,s);
    g4::gpu::fast_scale_reduce_experts(de.p,di.p,ds.p,dr.p,actual.p,rows,128,s);
    require_parity(ref.get(n,s),actual.get(n,s),"parallel scale/reduce rows 1..512 original bits");
  }
  std::puts("PASS fast_scale_reduce_experts: original output bits (NaNs by classification), rows 1..512, invalid IDs, signed zero, tiny scaled inputs");
}
void ffn_next_tests(hipStream_t s) {
  std::mt19937 random(29173);
  for(int rows : {1,4,32}) for(int mode=0;mode<7;++mode) {
    size_t n=size_t(rows)*2816;
    std::vector<float> d(n),m(n),r(n),w(2816),wmoe(2816),wfinal(2816),nw(2816),scale{.875f};
    auto fill=[&](auto& v){for(auto& a:v)a=float(int(random()%20001)-10000)*.000244140625f;};
    fill(d);fill(m);fill(r);fill(w);fill(wmoe);fill(wfinal);fill(nw);
    if(mode==1){std::fill(d.begin(),d.end(),-0.f);std::fill(m.begin(),m.end(),0.f);scale[0]=-0.f;}
    if(mode==2){for(auto& a:d)a*=1e-20f;for(auto& a:m)a*=1e-20f;}
    if(mode==3)d[0]=INFINITY;
    if(mode==4)m[2815]=NAN;
    if(mode==5)scale[0]=1e-30f;
    if(mode==6)scale[0]=1e30f;
    Device<float> dd(n),dm(n),dr(n),dw(2816),dwm(2816),dwf(2816),dnw(2816),ds(1),ref(n),rn(n),out(n),next(n),a(n),b(n),c(n);
    dd.put(d,s);dm.put(m,s);dr.put(r,s);dw.put(w,s);dwm.put(wmoe,s);dwf.put(wfinal,s);dnw.put(nw,s);ds.put(scale,s);
    reference_ffn_finish(dd.p,dm.p,dr.p,dw.p,dwm.p,dwf.p,ds.p,ref.p,a.p,b.p,c.p,rows,1e-6f,s);
    g4::gpu::rms_norm(ref.p,dnw.p,rn.p,rows,2816,1e-6f,s);
    auto er=ref.get(n,s),en=rn.get(n,s);
    for(bool alias : {false,true}) for(int variant : {-1,0,1}) {
      dr.put(r,s);
      float* target=alias?dr.p:out.p;
      if(variant<0)g4::gpu::fast_ffn_finish_next_norm(dd.p,dm.p,dr.p,dw.p,dwm.p,dwf.p,ds.p,dnw.p,
          target,next.p,rows,2816,1e-6f,s);
      else g4::gpu::fast_ffn_finish_next_norm_candidate(dd.p,dm.p,dr.p,dw.p,dwm.p,dwf.p,ds.p,dnw.p,
          target,next.p,rows,2816,1e-6f,variant,s);
      require_parity(er,alias?dr.get(n,s):out.get(n,s),"FFN next norm output original bits");
      require_parity(en,next.get(n,s),"FFN next norm fourth variance original bits");
    }
    g4::gpu::fast_ffn_finish(dd.p,dm.p,dr.p,dw.p,dwm.p,dwf.p,ds.p,out.p,rows,2816,1e-6f,s);
    g4::gpu::fast_norm_exact(out.p,dnw.p,rn.p,rows,2816,1e-6f,s);
    g4::gpu::fast_ffn_finish_next_norm(dd.p,dm.p,dr.p,dw.p,dwm.p,dwf.p,ds.p,dnw.p,ref.p,next.p,rows,2816,1e-6f,s);
    require_parity(out.get(n,s),ref.get(n,s),"FFN next norm current finish output bits");
    require_parity(rn.get(n,s),next.get(n,s),"FFN next norm current finish+exact norm bits");
  }
  std::puts("PASS FFN finish next norm and preload variants 0/1: original and finish+exact-norm output bits, residual alias, nonfinite, tiny/large scales");
}
void post_attention_three_tests(hipStream_t s) {
  std::mt19937 random(8123);
  for(int rows : {1,4,32}) for(int mode=0;mode<6;++mode) {
    size_t n=size_t(rows)*2816;
    std::vector<float> att(n),res(n),pw(2816),dw(2816),mw(2816),rw(2816);
    auto fill=[&](auto& v){for(auto& a:v)a=float(int(random()%20001)-10000)*.000244140625f;};
    fill(att);fill(res);fill(pw);fill(dw);fill(mw);fill(rw);
    if(mode==1){std::fill(att.begin(),att.end(),-0.f);std::fill(res.begin(),res.end(),0.f);}
    if(mode==2){for(auto& a:att)a*=1e-20f;std::fill(pw.begin(),pw.end(),1e30f);}
    if(mode==3)att[2815]=INFINITY;
    if(mode==4)res[0]=NAN;
    if(mode==5)for(auto& a:att)a*=1e20f;
    float eps=mode==2?1e-12f:1e-6f,factor=1/std::sqrt(2816.f);
    Device<float> da(n),dx(n),dp(2816),dd(2816),dm(2816),dr(2816);
    Device<float> rr(n),rd(n),rm(n),rt(n),ar(n),ad(n),am(n),at(n),tmp(n);
    da.put(att,s);dx.put(res,s);dp.put(pw,s);dd.put(dw,s);dm.put(mw,s);dr.put(rw,s);
    g4::gpu::rms_norm(da.p,dp.p,tmp.p,rows,2816,eps,s);
    g4::gpu::add(dx.p,tmp.p,rr.p,n,s);
    g4::gpu::rms_norm(rr.p,dd.p,rd.p,rows,2816,eps,s);
    g4::gpu::rms_norm(rr.p,dm.p,rm.p,rows,2816,eps,s);
    reference_router_input(rr.p,dr.p,rt.p,rows,eps,factor,s);
    auto er=rr.get(n,s),ed=rd.get(n,s),em=rm.get(n,s),et=rt.get(n,s);
    for(bool alias : {false,true}) for(int variant : {-1,0,1}) {
      da.put(att,s);dx.put(res,s);
      float* residual_out=alias?dx.p:ar.p;
      float* moe_out=alias?da.p:am.p;
      if(variant<0)g4::gpu::fast_post_attention_norm_three(da.p,dx.p,dp.p,dd.p,dm.p,dr.p,
          residual_out,ad.p,moe_out,at.p,rows,eps,factor,s);
      else g4::gpu::fast_post_attention_norm_three_candidate(da.p,dx.p,dp.p,dd.p,dm.p,dr.p,
          residual_out,ad.p,moe_out,at.p,rows,eps,factor,variant,s);
      require_parity(er,alias?dx.get(n,s):ar.get(n,s),"post-attention/triple residual original bits");
      require_parity(ed,ad.get(n,s),"post-attention/triple dense original bits");
      require_parity(em,alias?da.get(n,s):am.get(n,s),"post-attention/triple MoE original bits");
      require_parity(et,at.get(n,s),"post-attention/triple router original bits");
    }
  }
  std::puts("PASS post-attention/triple norm and preload variants 0/1: original bits (NaNs by classification), aliases, FP32 boundaries, nonfinite");
}
void three_norm_tests(hipStream_t s) {
  constexpr int cols = 2816;
  std::mt19937 random(7761);
  for (int rows : {1, 3, 4, 128, 512}) for (int mode = 0; mode < 8; ++mode) {
    std::vector<float> x(size_t(rows) * cols), dw(cols), mw(cols), rw(cols);
    for (auto& a : x) a = float(int(random() % 20001) - 10000) * .0009765625f;
    for (auto& a : dw) a = float(int(random() % 4097) - 2048) * .001953125f;
    for (auto& a : mw) a = float(int(random() % 4097) - 2048) * .0009765625f;
    for (auto& a : rw) a = float(int(random() % 4097) - 2048) * .00048828125f;
    if (mode == 1) for (size_t i = 0; i < x.size(); ++i) x[i] = i & 1 ? -0.f : 0.f;
    if (mode == 2) for (size_t i = 0; i < x.size(); ++i)
      x[i] = std::ldexp(float(int(i % 127) - 63), int(i % 101) - 60);
    if (mode == 3) {
      for (auto& a : x) a *= 1e-20f;
      std::array<float, 8> extreme{0.f,-0.f,1.f,-1.f,1e-38f,1e38f,
          std::numeric_limits<float>::denorm_min(),std::numeric_limits<float>::max()};
      for (int j = 0; j < cols; ++j) { dw[j] = extreme[j % 8]; mw[j] = extreme[(j + 1) % 8]; rw[j] = extreme[(j + 2) % 8]; }
    }
    if (mode == 4) x[cols - 1] = INFINITY;
    if (mode == 5) x[0] = NAN;
    if (mode == 6) for (auto& a : x) a *= 1e20f;
    if (mode == 7) for (size_t i = 0; i < x.size(); ++i) x[i] = i % 31 ? 1e-4f : 1000.f;
    float eps = mode == 3 ? 1e-12f : mode == 2 ? .125f : 1e-6f;
    Device<float> dx(x.size()), ddw(cols), dmw(cols), drw(cols);
    Device<float> rd(x.size()), rm(x.size()), rr(x.size()), ad(x.size()), am(x.size()), ar(x.size());
    ddw.put(dw, s); dmw.put(mw, s); drw.put(rw, s);
    for (float factor : {1 / std::sqrt(float(cols)), 1e-38f}) {
      dx.put(x, s);
      g4::gpu::rms_norm(dx.p, ddw.p, rd.p, rows, cols, eps, s);
      g4::gpu::rms_norm(dx.p, dmw.p, rm.p, rows, cols, eps, s);
      reference_router_input(dx.p, drw.p, rr.p, rows, eps, factor, s);
      auto dense = rd.get(x.size(), s), moe = rm.get(x.size(), s), router = rr.get(x.size(), s);
      for (int alias = -1; alias < 3; ++alias) {
        dx.put(x, s);
        float* d = alias == 0 ? dx.p : ad.p;
        float* m = alias == 1 ? dx.p : am.p;
        float* r = alias == 2 ? dx.p : ar.p;
        g4::gpu::rms_norm_three(dx.p, ddw.p, dmw.p, drw.p, d, m, r, rows, eps, factor, s);
        auto actual_d = alias == 0 ? dx.get(x.size(), s) : ad.get(x.size(), s);
        auto actual_m = alias == 1 ? dx.get(x.size(), s) : am.get(x.size(), s);
        auto actual_r = alias == 2 ? dx.get(x.size(), s) : ar.get(x.size(), s);
        require_parity(dense, actual_d, "triple norm dense original bits");
        require_parity(moe, actual_m, "triple norm MoE original bits");
        require_parity(router, actual_r, "triple norm router original FP32 boundaries");
      }
    }
  }
  std::puts("PASS rms_norm_three: all original output bits (NaNs by classification), rows 1..512, three aliases, FP32 boundaries");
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
  for (int batch : {1, 4, 5, 128, 512}) for (int mode = 0; mode < 3; ++mode) {
    std::vector<uint32_t> positions(batch);
    for (int row = 0; row < batch; ++row) positions[row] = cases[row % cases.size()];
    std::vector<float> factors(256, 1e30f);
    if (mode == 2) for (int j = 0; j < 256; ++j) factors[j] = 1.25f + j / 256.f;
    Device<uint32_t> dp(batch); Device<float> df(256), tables(size_t(batch) * 768);
    dp.put(positions, s); df.put(factors, s);
    const float* full_factors = mode ? df.p : nullptr;
    g4::gpu::prepare_rope_tables(dp.p, batch, tables.p, full_factors, s);
    auto table_values = tables.get(size_t(batch) * 768, s);
    for (int dim : {256, 512}) {
      const float* active_factors = dim == 512 ? full_factors : nullptr;
      // Original RoPE acting on a basis vector yields {cos,sin}; this checks
      // stored trigonometric values without a duplicate pow/sin/cos oracle.
      std::vector<float> basis(size_t(batch) * dim, 0.f);
      for (int row = 0; row < batch; ++row)
        std::fill(basis.begin() + size_t(row) * dim, basis.begin() + size_t(row) * dim + dim / 2, 1.f);
      Device<float> dbasis(basis.size()); dbasis.put(basis, s);
      reference_rope(dbasis.p, batch, 1, dim, dp.p, active_factors, s);
      auto transformed = dbasis.get(basis.size(), s);
      for (int row = 0; row < batch; ++row) for (int j = 0; j < dim / 2; ++j) {
        size_t off = size_t(row) * 768 + (dim == 512 ? 256 : 0) + 2 * j;
        expect(same(table_values[off], transformed[size_t(row) * dim + j + dim / 2]),
               "prepared sine differs from original RoPE basis");
        expect(same(table_values[off + 1], transformed[size_t(row) * dim + j]),
               "prepared cosine differs from original RoPE basis");
      }
      int qheads = 16, kheads = dim == 512 ? 2 : 8;
      std::vector<float> q(size_t(batch) * qheads * dim), k(size_t(batch) * kheads * dim);
      for (auto& a : q) a = float(int(random() % 20001) - 10000) * .0009765625f;
      for (auto& a : k) a = float(int(random() % 20001) - 10000) * .0009765625f;
      Device<float> dq(q.size()), dk(k.size()), rq(q.size()), rk(k.size());
      dq.put(q, s); dk.put(k, s); rq.put(q, s); rk.put(k, s);
      reference_rope(rq.p, batch, qheads, dim, dp.p, active_factors, s);
      reference_rope(rk.p, batch, kheads, dim, dp.p, active_factors, s);
      g4::gpu::fast_qk_rope(dq.p, dk.p, batch, qheads, kheads, dim, tables.p, s);
      require_parity(rq.get(q.size(), s), dq.get(q.size(), s), "table Q RoPE exact original parity");
      require_parity(rk.get(k.size(), s), dk.get(k.size(), s), "table K RoPE exact original parity");
      if (batch == 4 && mode == 1) {
        // Captured table preparation must consume updated device positions.
        hipGraph_t graph; hipGraphExec_t executable;
        check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        g4::gpu::prepare_rope_tables(dp.p, batch, tables.p, full_factors, s);
        g4::gpu::fast_qk_rope(dq.p, dk.p, batch, qheads, kheads, dim, tables.p, s);
        check(hipStreamEndCapture(s, &graph));
        check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (auto& p : positions) p = p + 200000u;
        dp.put(positions, s); dq.put(q, s); dk.put(k, s); rq.put(q, s); rk.put(k, s);
        reference_rope(rq.p, batch, qheads, dim, dp.p, active_factors, s);
        reference_rope(rk.p, batch, kheads, dim, dp.p, active_factors, s);
        check(hipGraphLaunch(executable, s));
        require_parity(rq.get(q.size(), s), dq.get(q.size(), s), "captured Q RoPE positions updated");
        require_parity(rk.get(k.size(), s), dk.get(k.size(), s), "captured K RoPE positions updated");
        check(hipGraphExecDestroy(executable)); check(hipGraphDestroy(graph));
        // Restore this table before testing the next head dimension.
        for (int row = 0; row < batch; ++row) positions[row] = cases[row % cases.size()];
        dp.put(positions, s);
        g4::gpu::prepare_rope_tables(dp.p, batch, tables.p, full_factors, s);
      }
      if (batch == 1) {
        rq.put(q, s); rk.put(k, s);
        g4::gpu::rope_neox(rq.p, rq.p, qheads, dim, dim, positions[0],
            dim == 512 ? 1000000. : 10000., active_factors, s);
        g4::gpu::rope_neox(rk.p, rk.p, kheads, dim, dim, positions[0],
            dim == 512 ? 1000000. : 10000., active_factors, s);
        require_parity(rq.get(q.size(), s), dq.get(q.size(), s), "table Q RoPE original serial parity");
        require_parity(rk.get(k.size(), s), dk.get(k.size(), s), "table K RoPE original serial parity");
      }
    }
  }
  std::puts("PASS reusable RoPE tables/QK: original bits, dims 256/512, batch 1..512, uint32 positions, factors, capture replay");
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
  rejects([&] { g4::gpu::top8_batch_fast(x.p, 128, ids.p, w.p, 513, s); });
  rejects([&] { g4::gpu::top8_fast(nullptr, 128, ids.p, w.p, s); });
  rejects([&] { g4::gpu::top8_batch_sort_candidate(x.p,128,ids.p,w.p,1,2,s); });
  rejects([&] { g4::gpu::top8_batch_sort_candidate(x.p,128,ids.p,w.p,513,0,s); });
  rejects([&] { g4::gpu::argmax_fast_workspace_bytes(262145); });
  rejects([&] { g4::gpu::argmax_fast_workspace_bytes(262144, 0); });
  rejects([&] { g4::gpu::argmax_fast_checked(x.p, 262144, ids.p, scratch.p, 1535, nullptr, 30.f, s); });
  rejects([&] { g4::gpu::argmax_fast_checked(x.p, 1, ids.p, scratch.p + 1, 1535, nullptr, 30.f, s); });
  rejects([&] { g4::gpu::argmax_fast_checked(x.p, 1, ids.p, scratch.p, 1536, nullptr, NAN, s); });
  rejects([&] { g4::gpu::rms_norm_fast(x.p, nullptr, x.p, 1, 257, 1e-6f, s); });
  rejects([&] { g4::gpu::rms_norm_fast(x.p, nullptr, x.p, 1, 2816, 0.f, s); });
  rejects([&] { g4::gpu::rms_norm_2816_ordered(x.p, nullptr, x.p, 0, 1e-6f, s); });
  rejects([&] { g4::gpu::rms_norm_2816_ordered(x.p, nullptr, x.p, 1, NAN, s); });
  rejects([&] { g4::gpu::fast_norm_exact(x.p, nullptr, x.p, 1, 128, 1e-6f, s); });
  rejects([&] { g4::gpu::router_input_2816(x.p, nullptr, x.p, 1, 1e-6f, 1.f, s); });
  rejects([&] { g4::gpu::router_input_2816(x.p, w.p, x.p, 513, 1e-6f, 1.f, s); });
  rejects([&] { g4::gpu::router_input_2816(x.p, w.p, x.p, 1, 1e-6f, INFINITY, s); });
  rejects([&] { g4::gpu::fast_norm_residual(x.p, nullptr, x.p, x.p, 1, 256, 1e-6f, nullptr, s); });
  rejects([&] { g4::gpu::fast_norm_residual(x.p, nullptr, nullptr, x.p, 1, 2816, 1e-6f, nullptr, s); });
  rejects([&] { g4::gpu::fast_norm_residual(x.p, nullptr, x.p, x.p, 0, 2816, 1e-6f, nullptr, s); });
  rejects([&] { g4::gpu::fast_norm_residual(x.p, nullptr, x.p, x.p, 1, 2816, INFINITY, nullptr, s); });
  rejects([&] { g4::gpu::rope_tables_workspace_bytes(513); });
  rejects([&] { g4::gpu::prepare_rope_tables(nullptr, 1, x.p, nullptr, s); });
  rejects([&] { g4::gpu::fast_qk_rope(x.p, x.p, 1, 16, 8, 256, w.p, s); });
  rejects([&] { g4::gpu::fast_qk_rope(x.p, w.p, 1, 16, 8, 128, w.p, s); });
  rejects([&] { g4::gpu::rms_norm_three(x.p, x.p, x.p, x.p, x.p, x.p, x.p, 1, 1e-6f, 1.f, s); });
  rejects([&] { g4::gpu::rms_norm_three(x.p, x.p, x.p, x.p, x.p, w.p, scratch.p ? reinterpret_cast<float*>(scratch.p) : nullptr, 0, 1e-6f, 1.f, s); });
  rejects([&] { g4::gpu::fast_ffn_finish(x.p,x.p,x.p,x.p,x.p,x.p,x.p,x.p,1,256,1e-6f,s); });
  rejects([&] { g4::gpu::fast_ffn_finish(x.p,x.p,x.p,x.p,x.p,x.p,x.p,x.p,0,2816,1e-6f,s); });
  rejects([&] { g4::gpu::fast_ffn_finish(x.p,x.p,x.p,x.p,x.p,x.p,nullptr,x.p,1,2816,1e-6f,s); });
  rejects([&] { g4::gpu::fast_ffn_finish_experts(x.p,x.p,ids.p,x.p,x.p,x.p,x.p,x.p,x.p,x.p,x.p,1,2816,0,1e-6f,s); });
  rejects([&] { g4::gpu::fast_scale_reduce_experts(x.p,ids.p,x.p,x.p,x.p,1,128,s); });
  rejects([&] { g4::gpu::fast_scale_reduce_experts(x.p,ids.p,x.p,x.p,w.p,513,128,s); });
  std::puts("PASS invalid host arguments");
}

std::array<float, 5> timing(const std::function<void()>& call, hipStream_t s) {
  hipGraph_t graph;
  hipGraphExec_t executable;
  check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
  for (int i = 0; i < 100; ++i) call();
  check(hipStreamEndCapture(s, &graph));
  check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  for (int i = 0; i < 3; ++i) check(hipGraphLaunch(executable, s));
  check(hipStreamSynchronize(s));
  hipEvent_t begin, end;
  check(hipEventCreate(&begin)); check(hipEventCreate(&end));
  std::array<float, 5> trials;
  for (auto& us : trials) {
    check(hipEventRecord(begin, s));
    check(hipGraphLaunch(executable, s));
    check(hipEventRecord(end, s));
    check(hipEventSynchronize(end));
    float ms;
    check(hipEventElapsedTime(&ms, begin, end));
    us = ms * 10.f;
  }
  check(hipEventDestroy(begin)); check(hipEventDestroy(end));
  check(hipGraphExecDestroy(executable)); check(hipGraphDestroy(graph));
  return trials;
}
void compare_timing(const char* name, const std::function<void()>& original,
                    const std::function<void()>& candidate, hipStream_t s) {
  auto baseline = timing(original, s), fast = timing(candidate, s);
  std::printf("TIMING %s original_us=", name);
  for (auto x : baseline) std::printf(" %.4f", x);
  std::printf(" candidate_us=");
  for (auto x : fast) std::printf(" %.4f", x);
  std::sort(baseline.begin(), baseline.end()); std::sort(fast.begin(), fast.end());
  std::printf(" median_speedup=%.4f\n", baseline[2] / fast[2]);
}
void compare_interleaved(const char* name, const std::function<void()>& baseline,
                          const std::function<void()>& candidate, hipStream_t s) {
  hipGraph_t graphs[2];hipGraphExec_t exec[2];
  for(int which=0;which<2;++which) {
    check(hipStreamBeginCapture(s,hipStreamCaptureModeThreadLocal));
    for(int i=0;i<100;++i) { if(which)candidate();else baseline(); }
    check(hipStreamEndCapture(s,&graphs[which]));
    check(hipGraphInstantiate(&exec[which],graphs[which],nullptr,nullptr,0));
  }
  for(int i=0;i<20;++i) {
    check(hipGraphLaunch(exec[0],s));check(hipGraphLaunch(exec[1],s));
  }
  check(hipStreamSynchronize(s));
  hipEvent_t begin,end;check(hipEventCreate(&begin));check(hipEventCreate(&end));
  std::array<float,5> trials[2];
  for(int trial=0;trial<5;++trial)for(int offset=0;offset<2;++offset) {
    int which=(trial+offset)&1;
    check(hipEventRecord(begin,s));check(hipGraphLaunch(exec[which],s));
    check(hipEventRecord(end,s));check(hipEventSynchronize(end));
    float ms;check(hipEventElapsedTime(&ms,begin,end));trials[which][trial]=ms*10.f;
  }
  std::printf("INTERLEAVED %s current_us=",name);
  for(auto x:trials[0])std::printf(" %.4f",x);
  std::printf(" candidate_us=");for(auto x:trials[1])std::printf(" %.4f",x);
  std::sort(trials[0].begin(),trials[0].end());std::sort(trials[1].begin(),trials[1].end());
  std::printf(" median_speedup=%.4f\n",trials[0][2]/trials[1][2]);
  check(hipEventDestroy(begin));check(hipEventDestroy(end));
  for(int which=0;which<2;++which){check(hipGraphExecDestroy(exec[which]));check(hipGraphDestroy(graphs[which]));}
}
void ordered_norm_benchmarks(hipStream_t s) {
  for (int cols : {256, 512}) for (int rows : {1, 16, 32, 512}) {
    std::vector<float> x(size_t(rows) * cols, .125f), w(cols, 1.25f);
    Device<float> dx(x.size()), dw(cols), out(x.size()); dx.put(x, s); dw.put(w, s);
    std::string name = "ordered_head_norm_" + std::to_string(rows) + "x" + std::to_string(cols);
    compare_timing(name.c_str(),
        [&] { g4::gpu::rms_norm(dx.p, dw.p, out.p, rows, cols, 1e-6f, s); },
        [&] { g4::gpu::fast_norm_exact(dx.p, dw.p, out.p, rows, cols, 1e-6f, s); }, s);
  }
  constexpr int cols = 2816;
  float factor = 1 / std::sqrt(float(cols));
  for (int rows : {1, 4, 32, 128, 512}) {
    std::vector<float> x(size_t(rows) * cols, .125f), w(cols, 1.25f);
    Device<float> dx(x.size()), dw(cols), out(x.size()), residual(x.size()), scalar(1);
    dx.put(x, s); dw.put(w, s); residual.put(x, s);
    std::vector<float> layer_scale{.875f}; scalar.put(layer_scale, s);
    std::string norm_name = "ordered_rms_" + std::to_string(rows) + "x2816";
    compare_timing(norm_name.c_str(),
        [&] { g4::gpu::rms_norm(dx.p, dw.p, out.p, rows, cols, 1e-6f, s); },
        [&] { g4::gpu::rms_norm_2816_ordered(dx.p, dw.p, out.p, rows, 1e-6f, s); }, s);
    std::string router_name = "fused_router_input_" + std::to_string(rows) + "x2816";
    compare_timing(router_name.c_str(),
        [&] { reference_router_input(dx.p, dw.p, out.p, rows, 1e-6f, factor, s); },
        [&] { g4::gpu::router_input_2816(dx.p, dw.p, out.p, rows, 1e-6f, factor, s); }, s);
    for (bool scaled : {false, true}) {
      const float* scale = scaled ? scalar.p : nullptr;
      std::string residual_name = std::string(scaled ? "fused_norm_residual_scale_" : "fused_norm_residual_") +
          std::to_string(rows) + "x2816";
      compare_timing(residual_name.c_str(),
          [&] { reference_norm_residual(dx.p, dw.p, residual.p, out.p, rows, 1e-6f, scale, s); },
          [&] { g4::gpu::fast_norm_residual(dx.p, dw.p, residual.p, out.p, rows, cols, 1e-6f, scale, s); }, s);
    }
  }
}
void ffn_finish_benchmarks(hipStream_t s) {
  for (int rows : {1, 4}) {
    size_t n = size_t(rows) * 2816;
    std::vector<float> d(n), m(n), r(n,.125f), ex(n * 8), w(2816,1.25f), scales(128,.875f), route(rows*8,.125f), scalar{.875f};
    std::vector<int32_t> ids(rows*8);
    for (size_t i=0;i<n;++i) { d[i]=float(int(i%257)-128)*.00390625f; m[i]=float(int(i%127)-63)*.00390625f; }
    for (size_t i=0;i<ex.size();++i) ex[i]=float(int(i%251)-125)*.00390625f;
    for (size_t i=0;i<ids.size();++i) ids[i]=i%128;
    Device<float> dd(n),dm(n),dr(n),de(n*8),dw(2816),ds(1),dsc(128),drw(rows*8),out(n),nd(n),nm(n),combined(n),scaled(n*8),reduced(n);
    Device<int32_t> di(rows*8);
    dd.put(d,s);dm.put(m,s);dr.put(r,s);de.put(ex,s);dw.put(w,s);ds.put(scalar,s);dsc.put(scales,s);drw.put(route,s);di.put(ids,s);
    std::string name="ffn_finish_vs_current_batch"+std::to_string(rows);
    compare_timing(name.c_str(),[&]{reference_ffn_finish(dd.p,dm.p,dr.p,dw.p,dw.p,dw.p,ds.p,out.p,nd.p,nm.p,combined.p,rows,1e-6f,s,true);},
        [&]{g4::gpu::fast_ffn_finish(dd.p,dm.p,dr.p,dw.p,dw.p,dw.p,ds.p,out.p,rows,2816,1e-6f,s);},s);
    name="ffn_finish_experts_vs_current_batch"+std::to_string(rows);
    compare_timing(name.c_str(),[&]{reference_expert_moe(de.p,di.p,dsc.p,drw.p,scaled.p,reduced.p,rows,s);reference_ffn_finish(dd.p,reduced.p,dr.p,dw.p,dw.p,dw.p,ds.p,out.p,nd.p,nm.p,combined.p,rows,1e-6f,s,true);},
        [&]{g4::gpu::fast_ffn_finish_experts(dd.p,de.p,di.p,dsc.p,drw.p,dr.p,dw.p,dw.p,dw.p,ds.p,out.p,rows,2816,128,1e-6f,s);},s);
    name="ffn_experts_fused_vs_scale_reduce_finish_batch"+std::to_string(rows);
    compare_timing(name.c_str(),[&]{reference_expert_moe(de.p,di.p,dsc.p,drw.p,scaled.p,reduced.p,rows,s);g4::gpu::fast_ffn_finish(dd.p,reduced.p,dr.p,dw.p,dw.p,dw.p,ds.p,out.p,rows,2816,1e-6f,s);},
        [&]{g4::gpu::fast_ffn_finish_experts(dd.p,de.p,di.p,dsc.p,drw.p,dr.p,dw.p,dw.p,dw.p,ds.p,out.p,rows,2816,128,1e-6f,s);},s);
    name="parallel_scale_reduce_vs_original_batch"+std::to_string(rows);
    compare_timing(name.c_str(),[&]{reference_expert_moe(de.p,di.p,dsc.p,drw.p,scaled.p,reduced.p,rows,s);},
        [&]{g4::gpu::fast_scale_reduce_experts(de.p,di.p,dsc.p,drw.p,reduced.p,rows,128,s);},s);
    name="parallel_scale_reduce_plain_finish_vs_single_expert_finish_batch"+std::to_string(rows);
    compare_timing(name.c_str(),[&]{g4::gpu::fast_ffn_finish_experts(dd.p,de.p,di.p,dsc.p,drw.p,dr.p,dw.p,dw.p,dw.p,ds.p,out.p,rows,2816,128,1e-6f,s);},
        [&]{g4::gpu::fast_scale_reduce_experts(de.p,di.p,dsc.p,drw.p,reduced.p,rows,128,s);g4::gpu::fast_ffn_finish(dd.p,reduced.p,dr.p,dw.p,dw.p,dw.p,ds.p,out.p,rows,2816,1e-6f,s);},s);
  }
}
void ffn_next_preload_benchmarks(hipStream_t s) {
  for(int rows : {1,4}) {
    size_t n=size_t(rows)*2816;
    std::vector<float> d(n),m(n),r(n),dw(2816),mw(2816),fw(2816),nw(2816),scale{.875f};
    for(size_t i=0;i<n;++i){d[i]=float(int(i%257)-128)*.00390625f;m[i]=float(int(i%127)-63)*.00390625f;r[i]=float(int(i%113)-56)*.001953125f;}
    for(int i=0;i<2816;++i){dw[i]=.75f+(i%31)*.00390625f;mw[i]=1.f+(i%37)*.00390625f;fw[i]=.5f+(i%41)*.00390625f;nw[i]=.875f+(i%43)*.00390625f;}
    Device<float> dd(n),dm(n),dr(n),wd(2816),wm(2816),wf(2816),wn(2816),sc(1),out(n),next(n);
    dd.put(d,s);dm.put(m,s);dr.put(r,s);wd.put(dw,s);wm.put(mw,s);wf.put(fw,s);wn.put(nw,s);sc.put(scale,s);
    for(int variant : {0,1}) {
      std::string name="ffn_next_preload_variant"+std::to_string(variant)+"_batch"+std::to_string(rows);
      compare_interleaved(name.c_str(),[&]{
        g4::gpu::fast_ffn_finish_next_norm(dd.p,dm.p,dr.p,wd.p,wm.p,wf.p,sc.p,wn.p,out.p,next.p,rows,2816,1e-6f,s);
      },[&]{g4::gpu::fast_ffn_finish_next_norm_candidate(dd.p,dm.p,dr.p,wd.p,wm.p,wf.p,sc.p,wn.p,out.p,next.p,rows,2816,1e-6f,variant,s);},s);
    }
  }
}
void ffn_next_benchmarks(hipStream_t s) {
  for(int rows : {1,4}) {
    size_t n=size_t(rows)*2816;
    std::vector<float> values(n),weights(2816,1.25f),scale{.875f};
    for(size_t i=0;i<n;++i)values[i]=float(int(i%257)-128)*.00390625f;
    Device<float> d(n),m(n),r(n),w(2816),sc(1),out(n),next(n);
    d.put(values,s);m.put(values,s);r.put(values,s);w.put(weights,s);sc.put(scale,s);
    std::string name="ffn_finish_next_norm_vs_separate_batch"+std::to_string(rows);
    compare_timing(name.c_str(),[&]{
      g4::gpu::fast_ffn_finish(d.p,m.p,r.p,w.p,w.p,w.p,sc.p,out.p,rows,2816,1e-6f,s);
      g4::gpu::fast_norm_exact(out.p,w.p,next.p,rows,2816,1e-6f,s);
    },[&]{g4::gpu::fast_ffn_finish_next_norm(d.p,m.p,r.p,w.p,w.p,w.p,sc.p,w.p,out.p,next.p,rows,2816,1e-6f,s);},s);
  }
}
void post_attention_preload_benchmarks(hipStream_t s) {
  for(int rows : {1,4}) {
    size_t n=size_t(rows)*2816;
    std::vector<float> att(n),res(n),pw(2816),dw(2816),mw(2816),rw(2816);
    for(size_t i=0;i<n;++i) {
      att[i]=float(int(i%257)-128)*.00390625f;
      res[i]=float(int(i%127)-63)*.001953125f;
    }
    for(int i=0;i<2816;++i){pw[i]=.75f+(i%31)*.00390625f;dw[i]=1.f+(i%37)*.00390625f;mw[i]=.5f+(i%41)*.00390625f;rw[i]=.875f+(i%43)*.00390625f;}
    Device<float> da(n),dx(n),p(2816),d(2816),m(2816),r(2816),ro(n),dd(n),mm(n),rr(n);
    da.put(att,s);dx.put(res,s);p.put(pw,s);d.put(dw,s);m.put(mw,s);r.put(rw,s);
    float factor=1/std::sqrt(2816.f);
    for(int variant : {0,1}) {
      std::string name="post_attention_preload_variant"+std::to_string(variant)+"_batch"+std::to_string(rows);
      compare_interleaved(name.c_str(),[&]{
        g4::gpu::fast_post_attention_norm_three(da.p,dx.p,p.p,d.p,m.p,r.p,ro.p,dd.p,mm.p,rr.p,rows,1e-6f,factor,s);
      },[&]{g4::gpu::fast_post_attention_norm_three_candidate(da.p,dx.p,p.p,d.p,m.p,r.p,
          ro.p,dd.p,mm.p,rr.p,rows,1e-6f,factor,variant,s);},s);
    }
  }
}
void post_attention_three_benchmarks(hipStream_t s) {
  for(int rows : {1,4}) {
    size_t n=size_t(rows)*2816;
    std::vector<float> att(n),res(n,.125f),weight(2816,1.25f);
    for(size_t i=0;i<n;++i)att[i]=float(int(i%257)-128)*.00390625f;
    Device<float> da(n),dx(n),dw(2816),r(n),d(n),m(n),router(n);
    da.put(att,s);dx.put(res,s);dw.put(weight,s);
    float factor=1/std::sqrt(2816.f);
    std::string name="post_attention_triple_vs_current_batch"+std::to_string(rows);
    compare_timing(name.c_str(),[&]{
      g4::gpu::fast_norm_residual(da.p,dw.p,dx.p,r.p,rows,2816,1e-6f,nullptr,s);
      g4::gpu::rms_norm_three(r.p,dw.p,dw.p,dw.p,d.p,m.p,router.p,rows,1e-6f,factor,s);
    },[&]{g4::gpu::fast_post_attention_norm_three(da.p,dx.p,dw.p,dw.p,dw.p,dw.p,
        r.p,d.p,m.p,router.p,rows,1e-6f,factor,s);},s);
  }
}
void three_norm_benchmarks(hipStream_t s) {
  constexpr int cols = 2816;
  float factor = 1 / std::sqrt(float(cols));
  for (int rows : {1, 4, 128, 512}) {
    std::vector<float> x(size_t(rows) * cols), dw(cols, 1.25f), mw(cols, .75f), rw(cols, .875f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 257) - 128) * .00390625f;
    Device<float> dx(x.size()), ddw(cols), dmw(cols), drw(cols), d(x.size()), m(x.size()), r(x.size());
    dx.put(x, s); ddw.put(dw, s); dmw.put(mw, s); drw.put(rw, s);
    std::string name = "triple_norm_vs_current_" + std::to_string(rows) + "x2816";
    compare_timing(name.c_str(), [&] {
      g4::gpu::rms_norm_2816_ordered(dx.p, ddw.p, d.p, rows, 1e-6f, s);
      g4::gpu::rms_norm_2816_ordered(dx.p, dmw.p, m.p, rows, 1e-6f, s);
      g4::gpu::router_input_2816(dx.p, drw.p, r.p, rows, 1e-6f, factor, s);
    }, [&] {
      g4::gpu::rms_norm_three(dx.p, ddw.p, dmw.p, drw.p, d.p, m.p, r.p, rows, 1e-6f, factor, s);
    }, s);
  }
}
void rope_table_benchmarks(hipStream_t s) {
  for (int batch : {1, 4, 128}) {
    std::vector<uint32_t> positions(batch);
    for (int row = 0; row < batch; ++row) positions[row] = 200000 + row;
    std::vector<float> q(size_t(batch) * 16 * 512, .125f);
    std::vector<float> k(size_t(batch) * 8 * 512, .25f), factors(256, 1e30f);
    Device<float> dq(q.size()), dk(k.size()), df(256), tables(size_t(batch) * 768);
    Device<uint32_t> dp(batch);
    dq.put(q, s); dk.put(k, s); df.put(factors, s); dp.put(positions, s);
    std::string name = "rope_stack30_including_prepare_batch" + std::to_string(batch);
    compare_timing(name.c_str(), [&] {
      for (int layer = 0; layer < 30; ++layer) {
        bool full = layer % 6 == 5;
        int dim = full ? 512 : 256, kh = full ? 2 : 8;
        reference_rope(dq.p, batch, 16, dim, dp.p, full ? df.p : nullptr, s);
        reference_rope(dk.p, batch, kh, dim, dp.p, full ? df.p : nullptr, s);
      }
    }, [&] {
      g4::gpu::prepare_rope_tables(dp.p, batch, tables.p, df.p, s);
      for (int layer = 0; layer < 30; ++layer) {
        bool full = layer % 6 == 5;
        g4::gpu::fast_qk_rope(dq.p, dk.p, batch, 16, full ? 2 : 8,
                              full ? 512 : 256, tables.p, s);
      }
    }, s);
  }
}
void routing_parallel_exp_benchmarks(hipStream_t s) {
  for(int batch : {1,4,128,512}) {
    std::vector<float> x(size_t(batch)*128);
    for(size_t i=0;i<x.size();++i)x[i]=float(int((i*73)%137)-68)*.03125f;
    Device<float> dx(x.size()),weights(batch*8);Device<int32_t> ids(batch*8);
    dx.put(x,s);
    std::string name="route_parallel_exp_vs_previous_fast_batch"+std::to_string(batch);
    compare_timing(name.c_str(),[&]{route128_serial_exp_baseline<<<(batch+3)/4,128,0,s>>>(dx.p,ids.p,weights.p,batch);check(hipGetLastError());},
        [&]{g4::gpu::top8_batch_fast(dx.p,128,ids.p,weights.p,batch,s);},s);
    for(int variant : {0,1}) {
      name="sort_variant"+std::to_string(variant)+"_batch"+std::to_string(batch);
      compare_interleaved(name.c_str(),
          [&]{g4::gpu::top8_batch_fast(dx.p,128,ids.p,weights.p,batch,s);},
          [&]{g4::gpu::top8_batch_sort_candidate(dx.p,128,ids.p,weights.p,batch,variant,s);},s);
    }
  }
}
void benchmarks(hipStream_t s) {
  for (int batch : {1, 4, 128, 512}) {
    std::vector<float> x(size_t(batch) * 128);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(i % 137) * .03125f;
    Device<float> dx(x.size()), weights(batch * 8); Device<int32_t> ids(batch * 8);
    dx.put(x, s);
    std::string name = "top8_batch" + std::to_string(batch);
    compare_timing(name.c_str(), [&] { reference_top8(dx.p, ids.p, weights.p, batch, s); },
        [&] { g4::gpu::top8_batch_fast(dx.p, 128, ids.p, weights.p, batch, s); }, s);
  }
  for (int cols : {256, 512, 2816}) for (int rows : {1, 32, 512}) {
    std::vector<float> x(size_t(cols) * rows, .125f), w(cols, 1.25f);
    Device<float> dx(x.size()), dw(cols), out(x.size()); dx.put(x, s); dw.put(w, s);
    std::string name = "rms_" + std::to_string(rows) + "x" + std::to_string(cols);
    compare_timing(name.c_str(), [&] { g4::gpu::rms_norm(dx.p, dw.p, out.p, rows, cols, 1e-6f, s); },
        [&] { g4::gpu::rms_norm_fast(dx.p, dw.p, out.p, rows, cols, 1e-6f, s); }, s);
  }
  for (int batch : {1, 4}) {
    constexpr int vocab = 262144;
    std::vector<float> x(size_t(batch) * vocab);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(i % 1023) * .03125f;
    Device<float> dx(x.size()), values(batch); Device<int32_t> ids(batch);
    size_t bytes = g4::gpu::argmax_fast_workspace_bytes(vocab, batch);
    Device<unsigned char> scratch(bytes); dx.put(x, s);
    std::string name = "argmax_262144_batch" + std::to_string(batch);
    compare_timing(name.c_str(), [&] { g4::gpu::argmax_batch_checked(dx.p, vocab, ids.p, batch, values.p, 30.f, s); },
        [&] { g4::gpu::argmax_batch_fast_checked(dx.p, vocab, ids.p, batch, scratch.p, bytes, values.p, 30.f, s); }, s);
  }
}
} // namespace
int main(int argc, char** argv) {
  try {
    bool full_bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    bool norm_only = argc == 2 && std::strcmp(argv[1], "--norm-only") == 0;
    bool norm_bench = argc == 2 && std::strcmp(argv[1], "--norm-bench") == 0;
    bool rope_only = argc == 2 && std::strcmp(argv[1], "--rope-only") == 0;
    bool rope_bench = argc == 2 && std::strcmp(argv[1], "--rope-bench") == 0;
    bool three_only = argc == 2 && std::strcmp(argv[1], "--three-only") == 0;
    bool three_bench = argc == 2 && std::strcmp(argv[1], "--three-bench") == 0;
    bool ffn_only = argc == 2 && std::strcmp(argv[1], "--ffn-only") == 0;
    bool ffn_bench = argc == 2 && std::strcmp(argv[1], "--ffn-bench") == 0;
    bool route_only = argc == 2 && std::strcmp(argv[1], "--route-only") == 0;
    bool route_bench = argc == 2 && std::strcmp(argv[1], "--route-bench") == 0;
    bool vertical_only = argc == 2 && std::strcmp(argv[1], "--vertical-only") == 0;
    bool vertical_bench = argc == 2 && std::strcmp(argv[1], "--vertical-bench") == 0;
    if (argc > 2 || (argc == 2 && !full_bench && !norm_only && !norm_bench && !rope_only && !rope_bench && !three_only && !three_bench && !ffn_only && !ffn_bench && !route_only && !route_bench && !vertical_only && !vertical_bench)) {
      std::fprintf(stderr, "usage: fast_misc_test [--bench|--norm-only|--norm-bench|--rope-only|--rope-bench|--three-only|--three-bench|--ffn-only|--ffn-bench|--route-only|--route-bench]\n"); return 2;
    }
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    host_validation_tests(stream);
    if(vertical_only || vertical_bench) {
      post_attention_three_tests(stream);
      ffn_next_tests(stream);
      if(vertical_bench)post_attention_three_benchmarks(stream);
      if(vertical_bench)post_attention_preload_benchmarks(stream);
      if(vertical_bench)ffn_next_benchmarks(stream);
      if(vertical_bench)ffn_next_preload_benchmarks(stream);
      check(hipStreamDestroy(stream));
      std::puts("PASS vertical fusion synthetic gates; real-model gate NOT_RUN");
      return 0;
    }
    if(route_only || route_bench) {
      routing_tests(stream);
      routing_parallel_exp_tests(stream);
      if(route_bench)routing_parallel_exp_benchmarks(stream);
      check(hipStreamDestroy(stream));
      std::puts("PASS parallel exp routing synthetic gates; real-model gate NOT_RUN");
      return 0;
    }
    if (ffn_only || ffn_bench) {
      ffn_finish_tests(stream);
      scale_reduce_tests(stream);
      if (ffn_bench) ffn_finish_benchmarks(stream);
      check(hipStreamDestroy(stream));
      std::puts("PASS FFN finish synthetic GPU gates; real-model gate NOT_RUN");
      return 0;
    }
    if (three_only || three_bench) {
      three_norm_tests(stream);
      ffn_finish_tests(stream);
      if (three_bench) three_norm_benchmarks(stream);
      check(hipStreamDestroy(stream));
      std::puts("PASS triple norm synthetic GPU gates; real-model gate NOT_RUN");
      return 0;
    }
    if (!norm_only && !norm_bench && !rope_only && !rope_bench) {
      routing_tests(stream);
      routing_parallel_exp_tests(stream);
      argmax_tests(stream);
      norm_tests(stream);
    }
    if (!rope_only && !rope_bench) {
      ordered_norm_tests(stream);
      norm_residual_tests(stream);
      three_norm_tests(stream);
    }
    if (!norm_only && !norm_bench) rope_table_tests(stream);
    if (full_bench) benchmarks(stream);
    if (full_bench) routing_parallel_exp_benchmarks(stream);
    if (full_bench || norm_bench) ordered_norm_benchmarks(stream);
    if (full_bench || norm_bench) three_norm_benchmarks(stream);
    if (full_bench || norm_bench) ffn_finish_benchmarks(stream);
    if (full_bench || rope_bench) rope_table_benchmarks(stream);
    check(hipStreamDestroy(stream));
    std::puts("PASS fast_misc synthetic GPU correctness; real-model and end-to-end gates NOT_RUN");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL fast_misc: %s\n", error.what()); return 1;
  }
}
