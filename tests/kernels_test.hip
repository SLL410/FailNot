#include "g4/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace g4::gpu;
void hipok(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
template <class T> struct Dev {
  T *p;
  size_t n;
  Dev(size_t n) : n(n) { hipok(hipMalloc(&p, n * sizeof(T))); }
  Dev(const std::vector<T> &x) : Dev(x.size()) { put(x); }
  ~Dev() { (void)hipFree(p); }
  void put(const std::vector<T> &x) {
    hipok(hipMemcpy(p, x.data(), n * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> get() {
    std::vector<T> x(n);
    hipok(hipMemcpy(x.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return x;
  }
};
void near(double a, double b, double tol = 2e-5) {
  if (!std::isfinite(a) || !std::isfinite(b) ||
      std::abs(a - b) > tol * (1 + std::abs(b)))
    throw std::runtime_error("mismatch: " + std::to_string(a) + " vs " +
                             std::to_string(b));
}
std::vector<float> values(size_t n, float f = .1f) {
  std::vector<float> x(n);
  for (size_t i = 0; i < n; i++)
    x[i] = float(std::sin(double(i) * .37) * f);
  return x;
}
std::vector<unsigned char> weights(int rows, int c) {
  std::vector<unsigned char> w(size_t(rows) * c / 32 * 18);
  for (size_t b = 0; b < w.size() / 18; b++) {
    __half h = __float2half(float(b % 7 + 1) / 32);
    __half_raw raw = h;
    w[b * 18] = raw.x & 255;
    w[b * 18 + 1] = raw.x >> 8;
    for (int j = 0; j < 16; j++)
      w[b * 18 + 2 + j] = ((j + 3 * b) % 16) | (((j * 7 + b) % 16) << 4);
  }
  return w;
}
double qw(const std::vector<unsigned char> &w, int row, int j, int c) {
  size_t b = (size_t(row) * c / 32 + j / 32) * 18;
  __half_raw raw;
  raw.x = w[b] | (unsigned(w[b + 1]) << 8);
  __half h = raw;
  int z = w[b + 2 + j % 16];
  return __half2float(h) * (((j % 32 < 16 ? z : z >> 4) & 15) - 8);
}
void matrices() {
  int r = 7, c = 96, b = 3;
  auto w = weights(r, c);
  auto x = values(c * b);
  Dev<unsigned char> dw(w);
  Dev<float> dx(x), dy(r * b);
  q4_matvec_batch(dw.p, dx.p, dy.p, r, c, b);
  auto y = dy.get();
  for (int k = 0; k < b; k++)
    for (int i = 0; i < r; i++) {
      double s = 0;
      for (int j = 0; j < c; j++)
        s += qw(w, i, j, c) * x[k * c + j];
      near(y[k * r + i], s);
    }
  q4_matvec(dw.p, dx.p, dy.p, r, c);
  y = dy.get();
  for (int i = 0; i < r; i++) {
    double s = 0;
    for (int j = 0; j < c; j++)
      s += qw(w, i, j, c) * x[j];
    near(y[i], s);
  }
}
void basics() {
  int c = 96, r = 3;
  auto x = values(r * c), w = values(c, .8);
  Dev<float> dx(x), dw(w), dy(r * c);
  rms_norm(dx.p, dw.p, dy.p, r, c, 1e-6);
  auto y = dy.get();
  for (int b = 0; b < r; b++) {
    double ss = 0;
    for (int j = 0; j < c; j++)
      ss += double(x[b * c + j]) * x[b * c + j];
    for (int j = 0; j < c; j++)
      near(y[b * c + j], x[b * c + j] * w[j] / std::sqrt(ss / c + 1e-6));
  }
  rms_norm(dx.p, nullptr, dx.p, r, c, 1e-6);
  y = dx.get();
  for (int b = 0; b < r; b++) {
    double ss = 0;
    for (int j = 0; j < c; j++)
      ss += double(x[b * c + j]) * x[b * c + j];
    for (int j = 0; j < c; j++)
      near(y[b * c + j], x[b * c + j] / std::sqrt(ss / c + 1e-6));
  }
  dx.put(x);
  scale(dx.p, 2, dy.p, x.size());
  y = dy.get();
  for (size_t i = 0; i < x.size(); i++)
    near(y[i], 2 * x[i]);
  add(dx.p, dx.p, dy.p, x.size());
  y = dy.get();
  for (size_t i = 0; i < x.size(); i++)
    near(y[i], 2 * x[i]);
  mul(dx.p, dx.p, dy.p, x.size());
  y = dy.get();
  for (size_t i = 0; i < x.size(); i++)
    near(y[i], x[i] * x[i]);
  gelu_gate(dx.p, dx.p, dy.p, x.size());
  y = dy.get();
  for (size_t i = 0; i < x.size(); i++) {
    double a = x[i];
    near(y[i],
         .5 * a * a *
             (1 + std::tanh(.7978845608028654 * (a + .044715 * a * a * a))));
  }
  auto ww = weights(7, c);
  Dev<unsigned char> dww(ww);
  embedding_q4(dww.p, dy.p, 7, c, 4);
  y = dy.get();
  for (int j = 0; j < c; j++)
    near(y[j], qw(ww, 4, j, c));
  auto fw = values(c * 7);
  Dev<float> dfw(fw);
  f32_matvec(dfw.p, dx.p, dy.p, 7, c);
  y = dy.get();
  for (int i = 0; i < 7; i++) {
    double s = 0;
    for (int j = 0; j < c; j++)
      s += double(fw[i * c + j]) * x[j];
    near(y[i], s);
  }
  for (uint32_t pos : {0u, 65536u, 131072u, 200000u, 4294967294u}) {
    auto f = values(32);
    for (auto &a : f)
      a = 1.5f + std::abs(a);
    Dev<float> df(f);
    dx.put(x);
    rope_neox(dx.p, dx.p, 3, 96, 64, pos, 10000, df.p);
    y = dx.get();
    for (int h = 0; h < 3; h++)
      for (int j = 0; j < 32; j++) {
        double a = double(pos) * std::pow(10000., -2. * j / 64) / f[j];
        near(y[h * 96 + j],
             x[h * 96 + j] * cos(a) - x[h * 96 + j + 32] * sin(a));
        near(y[h * 96 + j + 32],
             x[h * 96 + j] * sin(a) + x[h * 96 + j + 32] * cos(a));
      }
    for (int h = 0; h < 3; h++)
      for (int j = 64; j < 96; j++)
        near(y[h * 96 + j], x[h * 96 + j]);
  }
}
void experts() {
  int ne = 11, k = 8, r = 5, c = 64;
  auto logits = values(ne, 2);
  logits[3] = logits[4] = 4;
  Dev<float> dl(logits), prob(8);
  Dev<int32_t> ids(8);
  top8(dl.p, ne, ids.p, prob.p);
  auto ix = ids.get();
  auto pr = prob.get();
  std::vector<int> ref(ne);
  for (int i = 0; i < ne; i++)
    ref[i] = i;
  std::stable_sort(ref.begin(), ref.end(),
                   [&](int a, int b) { return logits[a] > logits[b]; });
  double den = 0;
  for (int j = 0; j < 8; j++)
    den += exp(double(logits[ref[j]]) - logits[ref[0]]);
  for (int j = 0; j < 8; j++) {
    if (ix[j] != ref[j])
      throw std::runtime_error("top8 ids");
    near(pr[j], exp(double(logits[ix[j]]) - logits[ix[0]]) / den);
  }
  auto w = weights(ne * r, c);
  auto x = values(k * c);
  Dev<unsigned char> dw(w);
  Dev<float> dx(x), dy(k * r), out(r);
  for (bool px : {false, true}) {
    expert_q4(dw.p, dx.p, ids.p, dy.p, ne, k, r, c, px);
    auto y = dy.get();
    for (int e = 0; e < k; e++)
      for (int row = 0; row < r; row++) {
        double s = 0;
        for (int j = 0; j < c; j++)
          s += qw(w, ix[e] * r + row, j, c) * x[(px ? e * c : 0) + j];
        near(y[e * r + row], s);
      }
    expert_reduce(dy.p, prob.p, out.p, k, r);
    auto z = out.get();
    for (int row = 0; row < r; row++) {
      double s = 0;
      for (int e = 0; e < k; e++)
        s += double(pr[e]) * y[e * r + row];
      near(z[row], s);
    }
  }
  Dev<int32_t> di(1);
  Dev<float> dv(1);
  argmax(dl.p, ne, di.p, dv.p, 0);
  if (di.get()[0] != 3)
    throw std::runtime_error("argmax tie");
  near(dv.get()[0], 4);
  argmax(dl.p, ne, di.p, dv.p, 2);
  if (di.get()[0] != 3)
    throw std::runtime_error("argmax cap");
  near(dv.get()[0], 2 * tanh(2.));
  logits.assign(ne, NAN);
  dl.put(logits);
  argmax(dl.p, ne, di.p);
  if (di.get()[0] != -1)
    throw std::runtime_error("argmax NaN");
}
template<class Storage = __half>
void attention_case(int kd, int vd, bool ring, uint32_t begin, uint32_t end,
                    uint32_t query, uint32_t window, int chunk, int qh = 4, int kh = 2) {
  Attention a;
  a.query_heads = qh;
  a.kv_heads = kh;
  a.key_dim = kd;
  a.value_dim = vd;
  a.kv_begin = begin;
  a.kv_end = end;
  a.query_position = query;
  a.capacity = ring ? 37 : std::max(1u, end);
  a.ring = ring;
  a.window = window;
  a.chunk_size = chunk;
  auto q = values(qh * kd, .07f), kf = values(size_t(a.capacity) * kh * kd, .2f),
       vf = values(size_t(a.capacity) * kh * vd, .9f);
  std::vector<Storage> k(kf.size()), v(vf.size());
  for (size_t i = 0; i < k.size(); i++)
    k[i] = Storage(kf[i]);
  for (size_t i = 0; i < v.size(); i++)
    v[i] = Storage(vf[i]);
  Dev<float> dq(q), dy(qh * vd);
  Dev<Storage> dk(k), dv(v);
  Dev<unsigned char> ws(attention_workspace_bytes(a));
  attention_decode(dq.p, dk.p, dv.p, dy.p, ws.p, ws.n, a);
  auto y = dy.get();
  uint64_t lo = begin, hi = std::min(uint64_t(end), uint64_t(query) + 1);
  if (window && uint64_t(query) + 1 > window)
    lo = std::max(lo, uint64_t(query) + 1 - window);
  for (int h = 0; h < qh; h++) {
    std::vector<double> scores;
    double mx = -INFINITY;
    for (uint64_t p = lo; p < hi; p++) {
      size_t slot = ring ? p % a.capacity : p;
      double s = 0;
      for (int d = 0; d < kd; d++)
        s += double(q[h * kd + d]) *
             float(k[(slot * kh + h / (qh / kh)) * kd + d]);
      scores.push_back(s);
      mx = std::max(mx, s);
    }
    double den = 0;
    for (auto &s : scores) {
      s = exp(s - mx);
      den += s;
    }
    for (int d = 0; d < vd; d++) {
      double s = 0;
      for (size_t j = 0; j < scores.size(); j++) {
        size_t p = lo + j, slot = ring ? p % a.capacity : p;
        s += scores[j] * float(v[(slot * kh + h / (qh / kh)) * vd + d]);
      }
      near(y[h * vd + d], den ? s / den : 0, 4e-5);
    }
  }
  // Verify storage writes with both layouts, including nonzero slots.
  auto one_k = values(kh * kd, .6f), one_v = values(kh * vd, .7f);
  Dev<float> ok(one_k), ov(one_v);
  uint32_t pos = ring ? 200001 : a.capacity - 1;
  kv_copy(ok.p, ov.p, dk.p, dv.p, kh, kd, vd, pos, a.capacity, ring);
  k = dk.get();
  v = dv.get();
  size_t slot = ring ? pos % a.capacity : pos;
  for (size_t i = 0; i < one_k.size(); i++)
    near(float(k[slot * one_k.size() + i]),
         float(Storage(one_k[i])), 0);
  for (size_t i = 0; i < one_v.size(); i++)
    near(float(v[slot * one_v.size() + i]),
         float(Storage(one_v[i])), 0);
}
void errors_and_stream() {
  int count = 0;
  auto rejected = [&](auto fn) {
    try {
      fn();
    } catch (const std::invalid_argument &) {
      count++;
    }
  };
  Attention a;
  a.query_heads = 4;
  a.kv_heads = 2;
  a.key_dim = 256;
  a.value_dim = 512;
  a.capacity = 8;
  a.kv_end = 8;
  auto bad = a;
  bad.key_dim = 128;
  rejected([&] { attention_workspace_bytes(bad); });
  bad = a;
  bad.query_heads = 3;
  rejected([&] { attention_workspace_bytes(bad); });
  bad = a;
  bad.kv_end = 9;
  rejected([&] { attention_workspace_bytes(bad); });
  bad = a;
  bad.chunk_size = 0;
  rejected([&] { attention_workspace_bytes(bad); });
  Dev<float> x(values(64)), out(64);
  Dev<unsigned char> w(weights(1, 64));
  rejected([&] { embedding_q4(w.p, out.p, 1, 64, 1); });
  rejected([&] { rms_norm(x.p, nullptr, out.p, 1, 64, 0); });
  rejected([&] { rope_neox(x.p, out.p, 1, 64, 63, 0, 10000); });
  rejected(
      [&] { attention_decode(x.p, nullptr, nullptr, out.p, nullptr, 0, a); });
  if (count != 8)
    throw std::runtime_error("host validation contracts");
  Dev<int32_t> ids(std::vector<int32_t>{-1, 1});
  Dev<float> ex(2);
  expert_q4(w.p, x.p, ids.p, ex.p, 1, 2, 1, 64, false);
  for (float z : ex.get())
    if (!std::isnan(z))
      throw std::runtime_error("invalid expert ID");
  hipStream_t stream;
  hipok(hipStreamCreate(&stream));
  scale(x.p, 3, out.p, 64, stream);
  hipok(hipStreamSynchronize(stream));
  auto y = out.get(), ref = x.get();
  for (int i = 0; i < 64; i++)
    near(y[i], 3 * ref[i]);
  hipok(hipStreamDestroy(stream));
}
void model_scaling_rope() {
  auto x = values(1024, 1.5f);
  std::vector<float> factors(256, 1e30f);
  std::fill(factors.begin(), factors.begin() + 64, 1.f);
  Dev<float> dx(x), out(x.size()), df(factors);
  for (uint32_t pos : {0u, 65536u, 131072u, 200000u, 4294967294u}) {
    dx.put(x);
    rope_neox(dx.p, dx.p, 2, 512, 512, pos, 1000000., df.p);
    auto y = dx.get();
    for (int h = 0; h < 2; ++h)
      for (int j = 0; j < 256; ++j) {
        double angle =
            double(pos) * std::pow(1000000., -2. * j / 512) / factors[j];
        near(y[h * 512 + j],
             x[h * 512 + j] * cos(angle) - x[h * 512 + j + 256] * sin(angle));
        near(y[h * 512 + j + 256],
             x[h * 512 + j] * sin(angle) + x[h * 512 + j + 256] * cos(angle));
      }
  }
  Dev<float> scalar(std::vector<float>{-2.5f});
  dx.put(x);
  scale_device(dx.p, scalar.p, dx.p, x.size());
  auto y = dx.get();
  for (size_t i = 0; i < x.size(); ++i)
    near(y[i], x[i] * -2.5f);
  std::vector<float> scales{1.f, -3.f, .5f, 0.f, 7.f};
  std::vector<int32_t> ids{4, 1, 4, 3, 0, 2, -1, 5};
  std::vector<float> selected{.1f, .2f, .3f, .4f, .5f, .6f, .7f, .8f};
  Dev<float> ds(scales), sel(selected);
  Dev<int32_t> di(ids);
  gather_mul(sel.p, ds.p, di.p, sel.p, 8, 5);
  y = sel.get();
  for (int i = 0; i < 6; ++i)
    near(y[i], selected[i] * scales[ids[i]]);
  if (!std::isnan(y[6]) || !std::isnan(y[7]))
    throw std::runtime_error("gather invalid IDs");
  bool rejected = false;
  try {
    gather_mul(sel.p, ds.p, di.p, sel.p, 8, 0);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  if (!rejected)
    throw std::runtime_error("gather validation");
}
void mixed_linear_shapes() {
  for (int cols : {32, 64, 96, 704, 2112, 2816, 4096, 8192})
    for (int rows : {1, 5, 17}) {
      const int batch = 3, ne = 3;
      auto w = weights(ne * rows, cols);
      auto x = values(batch * cols, .7f);
      // Include negative scales to exercise the signed fp16 block multiplier.
      for (size_t b = 1; b < w.size() / 18; b += 3)
        w[b * 18 + 1] ^= 128;
      Dev<unsigned char> dw(w);
      Dev<float> dx(x), dy(batch * rows);
      Dev<int32_t> ids(std::vector<int32_t>{2, 0, 2});
      for (auto backend : {LinearBackend::reference, LinearBackend::wave32}) {
        set_linear_backend(backend);
        for (int mode = 0; mode < 3; mode++) {
          if (mode == 0)
            q4_matvec_batch(dw.p, dx.p, dy.p, rows, cols, batch);
          else
            expert_q4(dw.p, dx.p, ids.p, dy.p, ne, batch, rows, cols,
                      mode == 2);
          auto y = dy.get();
          for (int b = 0; b < batch; b++)
            for (int row = 0; row < rows; row++) {
              double ref = 0;
              int e = mode == 0 ? 0 : (b == 1 ? 0 : 2);
              int xb = (mode == 1 ? 0 : b) * cols;
              for (int j = 0; j < cols; j++)
                ref += qw(w, e * rows + row, j, cols) * x[xb + j];
              near(y[b * rows + row], ref, 3e-5);
            }
        }
        // Zero activations have an exact zero result under both reduction
        // orders.
        dx.put(std::vector<float>(batch * cols, 0));
        q4_matvec_batch(dw.p, dx.p, dy.p, rows, cols, batch);
        for (float v : dy.get())
          near(v, 0, 0);
        dx.put(x);
      }
    }
  bool rejected = false;
  try {
    set_linear_backend(static_cast<LinearBackend>(99));
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  if (!rejected)
    throw std::runtime_error("backend validation");
  set_linear_backend(LinearBackend::reference);
}
void linear_bench() {
  for (auto shape : {std::pair<int, int>{262144, 2816},
                     {8192, 2816},
                     {2816, 4096},
                     {2816, 704}}) {
    int rows = shape.first, cols = shape.second;
    auto w = weights(rows, cols);
    auto x = values(cols, .7f);
    Dev<unsigned char> dw(w);
    Dev<float> dx(x), dy(rows);
    double times[2]{};
    for (int b = 0; b < 2; b++) {
      set_linear_backend(b ? LinearBackend::wave32 : LinearBackend::reference);
      q4_matvec(dw.p, dx.p, dy.p, rows, cols);
      auto y = dy.get();
      for (int row : {0, rows / 2, rows - 1}) {
        double ref = 0;
        for (int j = 0; j < cols; j++)
          ref += qw(w, row, j, cols) * x[j];
        near(y[row], ref, 3e-5);
      }
      for (int i = 0; i < 5; i++)
        q4_matvec(dw.p, dx.p, dy.p, rows, cols);
      hipok(hipDeviceSynchronize());
      hipEvent_t start, stop;
      hipok(hipEventCreate(&start));
      hipok(hipEventCreate(&stop));
      std::vector<float> samples;
      for (int trial = 0; trial < 5; trial++) {
        hipok(hipEventRecord(start));
        for (int i = 0; i < 20; i++)
          q4_matvec(dw.p, dx.p, dy.p, rows, cols);
        hipok(hipEventRecord(stop));
        hipok(hipEventSynchronize(stop));
        float ms = 0;
        hipok(hipEventElapsedTime(&ms, start, stop));
        samples.push_back(ms / 20);
      }
      std::sort(samples.begin(), samples.end());
      times[b] = samples[2];
      hipok(hipEventDestroy(start));
      hipok(hipEventDestroy(stop));
      std::cout << "BENCH rows=" << rows << " cols=" << cols
                << " backend=" << linear_backend_name()
                << " median_ms=" << times[b] << " min_ms=" << samples.front()
                << " max_ms=" << samples.back() << "\n";
    }
    std::cout << "SPEEDUP " << rows << "x" << cols << " " << times[0] / times[1]
              << "x\n";
  }
  set_linear_backend(LinearBackend::reference);
}
void finite_safety() {
  auto x = values(1031);
  x[3] = x[997] = 4;
  Dev<float> dx(x), value(1), prob(8);
  Dev<int32_t> index(1), ids(8);
  for (float cap : {0.f, 2.f}) {
    argmax_checked(dx.p, int(x.size()), index.p, value.p, cap);
    if (index.get()[0] != 3)
      throw std::runtime_error("checked finite tie");
    near(value.get()[0], cap ? cap * tanh(4. / cap) : 4.);
    for (float bad : {NAN, INFINITY, -INFINITY})
      for (int at : {0, 255, 256, 1030}) {
        auto invalid = x;
        invalid[at] = bad;
        dx.put(invalid);
        argmax_checked(dx.p, int(x.size()), index.p, value.p, cap);
        if (index.get()[0] != -1 || !std::isnan(value.get()[0]))
          throw std::runtime_error("checked nonfinite");
        argmax_checked(dx.p, int(x.size()), index.p, nullptr, cap);
        if (index.get()[0] != -1)
          throw std::runtime_error("checked null value");
        top8(dx.p, int(x.size()), ids.p, prob.p);
        for (auto id : ids.get())
          if (id != -1)
            throw std::runtime_error("routing invalid IDs");
        for (float p : prob.get())
          if (!std::isnan(p))
            throw std::runtime_error("routing invalid weights");
      }
    dx.put(x);
  }
  x[0] = NAN;
  dx.put(x);
  argmax(dx.p, int(x.size()), index.p);
  if (index.get()[0] != 3)
    throw std::runtime_error("diagnostic argmax compatibility");
  x.assign(x.size(), NAN);
  dx.put(x);
  argmax_checked(dx.p, int(x.size()), index.p, value.p);
  if (index.get()[0] != -1 || !std::isnan(value.get()[0]))
    throw std::runtime_error("checked all NaN");
  std::cout << "PASS finite safety: NaN/+Inf/-Inf, softcap, routing, "
               "diagnostic compatibility\n";
}
int main(int argc, char **argv) {
  try {
    hipDeviceProp_t p{};
    hipok(hipGetDeviceProperties(&p, 0));
    std::cout << p.name << " " << p.gcnArchName << "\n";
    if (linear_backend() != LinearBackend::reference)
      throw std::runtime_error("default backend");
    finite_safety();
    mixed_linear_shapes();
    for (auto backend : {LinearBackend::reference, LinearBackend::wave32}) {
      set_linear_backend(backend);
      matrices();
      basics();
      experts();
      errors_and_stream();
      std::cout << "PASS backend=" << linear_backend_name()
                << " CPU reference/mixed-shape/expert tests\n";
    }
    set_linear_backend(LinearBackend::reference);
    model_scaling_rope();
    int cases = 0;
    for (int kd : {256, 512})
      for (int vd : {256, 512})
        for (int chunk : {1, 7, 64}) {
          attention_case(kd, vd, false, 0, 29, 17, 0, chunk);
          attention_case(kd, vd, true, 199980, 200017, 200011, 19, chunk);
          attention_case(kd, vd, true, 199980, 200017, 200011, 0, chunk);
          attention_case(kd, vd, true, 199980, 200017, 199970, 0, chunk);
          attention_case(kd, vd, true, 4294967258u, 4294967295u, 4294967294u,
                         11, chunk);
          attention_case<float>(kd, vd, false, 0, 29, 17, 0, chunk);
          attention_case<float>(kd, vd, true, 199980, 200017, 200011, 19, chunk);
          attention_case<float>(kd, vd, true, 199980, 200017, 200011, 0, chunk);
          attention_case<float>(kd, vd, true, 199980, 200017, 199970, 0, chunk);
          attention_case<float>(kd, vd, true, 4294967258u, 4294967295u, 4294967294u, 11, chunk);
          cases += 10;
        }
    attention_case<float>(256, 256, true, 199980, 200017, 200011, 19, 7, 16, 8);
    attention_case<float>(512, 512, false, 0, 29, 17, 0, 7, 16, 2);
    cases += 2;
    bool bad = false;
    try {
      q4_matvec(nullptr, nullptr, nullptr, 1, 33);
    } catch (const std::invalid_argument &) {
      bad = true;
    }
    if (!bad)
      throw std::runtime_error("validation");
    hipok(hipDeviceSynchronize());
    std::cout << "PASS q4 "
                 "batch/embedding/f32/norm/vector/GELU/RoPE/expert/top8/argmax/"
                 "KV/device-scale/gather/global-RoPE512; attention cases="
              << cases << "\n";
    if (argc > 1 && std::string(argv[1]) == "--bench")
      linear_bench();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
  }
}
