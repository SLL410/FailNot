#include "g4/blas_local_attention.hpp"
#include "g4/fast_attention.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// Original project tests; independent FP64 oracle, no upstream code.
// Build in the isolated ROCm 10.2 environment, without fast math:
// hipcc -std=c++20 -O3 --offload-arch=gfx1100 -Iinclude -x hip \
//   src/blas_local_attention.hip src/prefill_kernels.hip src/fast_attention.hip \
//   tests/blas_local_attention_test.hip -lrocblas -o /tmp/g4-blas-local-attention-test
// GPU modes include --gpu-test, --benchmark, --profile, --native-pv-ab and --native-qk-ab. Acquire
// /tmp/g4-gpu-sprint.lock before run-7900xtx. --benchmark includes correctness.
// --profile runs a single warmed candidate for external kernel profiling.
namespace {
using namespace g4::gpu;
constexpr int H = 16, KH = 8, D = 256;
void check(hipError_t s) { if (s != hipSuccess) throw std::runtime_error(hipGetErrorString(s)); }
void expect(bool ok) { if (!ok) throw std::runtime_error("local attention test failed"); }
void blas_check(rocblas_status s) { expect(s == rocblas_status_success); }
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected);
}
template<class T> struct Device {
    T* p = nullptr; size_t size;
    explicit Device(size_t n) : size(n) { check(hipMalloc(&p, size * sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) { put(v); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    void put(const std::vector<T>& v) { expect(v.size() == size); check(hipMemcpy(p, v.data(), size*sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> get() { std::vector<T> v(size); check(hipMemcpy(v.data(), p, size*sizeof(T), hipMemcpyDeviceToHost)); return v; }
};
struct Stream {
    hipStream_t s = nullptr;
    Stream() { check(hipStreamCreate(&s)); }
    ~Stream() { if (s) { (void)hipStreamSynchronize(s); (void)hipStreamDestroy(s); } }
};
struct Drain { hipStream_t s; ~Drain() { (void)hipStreamSynchronize(s); } };
struct Handle {
    rocblas_handle h = nullptr;
    Handle() { blas_check(rocblas_create_handle(&h)); }
    ~Handle() { if (h) (void)rocblas_destroy_handle(h); }
};
PrefillAttention shape(int n, uint32_t start, uint32_t extra = 0, bool ring = true) {
    PrefillAttention a;
    a.query_heads = H; a.kv_heads = KH; a.key_dim = a.value_dim = D;
    a.start_position = start; a.N = n; a.kv_end = start + uint32_t(n);
    a.kv_begin = start >= 1024 ? start - 1023 : 0;
    a.capacity = (ring ? a.kv_end - a.kv_begin : a.kv_end) + extra;
    a.window = 1024; a.ring = ring; a.max_splits = 64;
    return a;
}
float sample(uint64_t i, uint64_t seed) {
    i += seed * 0x9e3779b97f4a7c15ull;
    i = (i ^ (i >> 30)) * 0xbf58476d1ce4e5b9ull;
    i = (i ^ (i >> 27)) * 0x94d049bb133111ebull;
    return float(int((i ^ (i >> 31)) & 65535) - 32768) / 65536.f;
}
std::vector<float> queries(int n, float scale) {
    std::vector<float> q(size_t(n)*H*D);
    for (size_t i = 0; i < q.size(); ++i) q[i] = sample(i, 19) * scale;
    return q;
}
template<class S> void cache(std::vector<S>& k, std::vector<S>& v, const PrefillAttention& a, float scale = 1.f) {
    std::fill(k.begin(), k.end(), S(17.f)); std::fill(v.begin(), v.end(), S(-13.f));
    for (uint64_t p = a.kv_begin; p < a.kv_end; ++p) for (int h = 0; h < KH; ++h) for (int d = 0; d < D; ++d) {
        const size_t abs = (p*KH+h)*D+d, i = ((a.ring ? p%a.capacity : p)*KH+h)*D+d;
        k[i] = S(sample(abs, 3)*.25f*scale); v[i] = S(sample(abs, 7)*scale);
    }
}
// Complete short cases; spread-out query rows for N512. Every dimension and head
// of selected rows is checked. The full N512 output is also checked vs scalar.
std::vector<int> oracle_rows(int n) {
    std::vector<int> rows;
    for (int i = 0; i < n; ++i)
        if (n <= 17 || i == 0 || i == 1 || i == n/4 || i == n/2-1 || i == n/2 || i == n-2 || i == n-1) rows.push_back(i);
    return rows;
}
template<class S> std::vector<float> oracle(const std::vector<float>& q, const std::vector<S>& k,
    const std::vector<S>& v, const PrefillAttention& a, const std::vector<int>& rows) {
    std::vector<float> out;
    out.reserve(rows.size()*H*D);
    // Independent two-pass FP64 dot, max, exp/sum, weighted value. No tiling,
    // packed layout, online recurrence, or GPU reduction implementation reused.
    for (int token : rows) for (int h = 0; h < H; ++h) {
        const uint64_t end = uint64_t(a.start_position) + token + 1;
        const uint64_t begin = end > 1024 ? end - 1024 : 0;
        std::vector<double> logits(end-begin);
        double mx = -INFINITY, den = 0;
        for (uint64_t p = begin; p < end; ++p) {
            const size_t base = ((a.ring ? p%a.capacity : p)*KH+h/2)*D;
            double dot = 0;
            for (int d = 0; d < D; ++d) dot += double(q[(size_t(token)*H+h)*D+d])*double(float(k[base+d]));
            logits[p-begin] = dot; mx = std::max(mx, dot);
        }
        for (double& x : logits) { x = std::exp(x-mx); den += x; }
        for (int d = 0; d < D; ++d) {
            double num = 0;
            for (uint64_t p = begin; p < end; ++p)
                num += logits[p-begin]*double(float(v[((a.ring ? p%a.capacity : p)*KH+h/2)*D+d]));
            out.push_back(float(num/den));
        }
    }
    return out;
}
std::vector<float> select(const std::vector<float>& v, const std::vector<int>& rows) {
    std::vector<float> out;
    for (int r : rows) out.insert(out.end(), v.begin()+size_t(r)*H*D, v.begin()+size_t(r+1)*H*D);
    return out;
}
void near(const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol, const char* label) {
    expect(got.size() == ref.size()); double maximum = 0, squares = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::abs(double(got[i])-ref[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i]) || err > atol+rtol*std::abs(ref[i]))
            throw std::runtime_error(std::string(label)+" mismatch i="+std::to_string(i)+" got="+std::to_string(got[i])+" ref="+std::to_string(ref[i]));
        maximum = std::max(maximum, err); squares += err*err;
    }
    std::cout << label << " max_abs=" << maximum << " rms=" << std::sqrt(squares/got.size()) << '\n';
}
void host_contract() {
    BlasLocalAttentionConfig c;
    const auto l = detail::BlasLocalAttentionLayout(c);
    expect(l.total == BlasLocalAttention::workspace_bytes(c) && l.blas+c.blas_workspace_bytes == l.total);
    expect(l.q%256 == 0 && l.k%256 == 0 && l.v%256 == 0 && l.scores%256 == 0 && l.acc%256 == 0 && l.blas%256 == 0);
    auto a = shape(512, 100000); BlasLocalAttention::validate(a, c);
    for (int n : {0, 513}) { auto b = a; b.N = n; rejects([&] { BlasLocalAttention::validate(b,c); }); }
    auto bad = a; bad.kv_begin++; rejects([&] { BlasLocalAttention::validate(bad,c); });
    bad = a; bad.capacity--; rejects([&] { BlasLocalAttention::validate(bad,c); });
    bad = a; bad.window = 0; rejects([&] { BlasLocalAttention::validate(bad,c); });
    bad = a; bad.kv_heads = 2; rejects([&] { BlasLocalAttention::validate(bad,c); });
    bad = a; bad.key_dim = 512; rejects([&] { BlasLocalAttention::validate(bad,c); });
    bad = a; bad.ring = false; rejects([&] { BlasLocalAttention::validate(bad,c); });
    bad = a; bad.start_position = UINT32_MAX; rejects([&] { BlasLocalAttention::validate(bad,c); });
    for (int n : {0, 513}) { auto b = c; b.max_queries = n; rejects([&] { (void)BlasLocalAttention::workspace_bytes(b); }); }
    auto cc = c; cc.blas_workspace_bytes = SIZE_MAX-255;
    rejects([&] { (void)BlasLocalAttention::workspace_bytes(cc); });
    cc = c; cc.blas_workspace_bytes = 1;
    rejects([&] { (void)BlasLocalAttention::workspace_bytes(cc); });
    std::cout << "PASS host-only contract workspace_bytes=" << l.total << '\n';
}
template<class S> void correctness(int n, uint32_t start, float qscale = .25f, bool uniform = false,
                                  uint32_t extra = 0, bool linear = false, float cscale = 1.f) {
    auto a = shape(n, start, extra, !linear);
    // Exercise an older resident prefix: selection must still gather only the
    // union of active windows, not the entire admitted resident range.
    if (extra && a.kv_begin >= extra) a.kv_begin -= extra;
    auto q = queries(n, uniform ? 0.f : qscale);
    std::vector<S> k(size_t(a.capacity)*KH*D), v(k.size()); cache(k,v,a,cscale);
    const auto rows = oracle_rows(n);
    const auto ref = oracle(q,k,v,a,rows);
    Device<float> dq(q), out(q.size()), scalar(q.size()); Device<S> dk(k), dv(v);
    BlasLocalAttentionConfig c; c.enabled = true; c.max_queries = n;
    Device<unsigned char> ws(BlasLocalAttention::workspace_bytes(c)), sws(attention_prefill_workspace_bytes(a));
    Stream stream;
    rejects([&] { auto disabled=c; disabled.enabled=false; BlasLocalAttention b(disabled,ws.p,ws.size,stream.s); });
    rejects([&] { BlasLocalAttention b(c,ws.p,ws.size-1,stream.s); });
    rejects([&] { BlasLocalAttention b(c,ws.p+1,ws.size,stream.s); });
    BlasLocalAttention candidate(c,ws.p,ws.size,stream.s); Drain drain{stream.s};
    rejects([&] { candidate.enqueue(dq.p,dk.p,dv.p,dq.p,a); });
    rejects([&] { candidate.enqueue(nullptr,dk.p,dv.p,out.p,a); });
    rejects([&] { candidate.enqueue(dq.p,dk.p,dk.p,out.p,a); });
    auto run = [&] { candidate.enqueue(dq.p,dk.p,dv.p,out.p,a); };
    run(); attention_prefill(dq.p,dk.p,dv.p,scalar.p,sws.p,sws.size,a,stream.s);
    check(hipStreamSynchronize(stream.s));
    const auto actual = out.get(), scalar_output = scalar.get();
    const float atol = cscale > 1 ? .125f : 5e-5f, rtol = 2e-4f;
    near(select(actual,rows),ref,atol,rtol,"candidate/FP64");
    near(select(scalar_output,rows),ref,atol,rtol,"production_scalar/FP64");
    near(actual,scalar_output,atol,rtol,"all_rows candidate/production_scalar");
    // Repeated enqueue overwrites all scratch, including the varying count.
    run(); check(hipStreamSynchronize(stream.s)); near(out.get(),actual,0,0,"scratch reuse");
    if (n > 1 || start >= 1024) {
        const uint64_t end = uint64_t(start)+1, begin = end>1024 ? end-1024 : 0;
        for (uint64_t p = a.kv_begin; p < a.kv_end; ++p) if (p < begin || p >= end) {
            const size_t offset = (a.ring ? p%a.capacity : p)*KH*D;
            std::fill_n(k.begin()+offset,KH*D,S(11.f)); std::fill_n(v.begin()+offset,KH*D,S(123.f));
        }
        dk.put(k); dv.put(v); run(); check(hipStreamSynchronize(stream.s));
        near(select(out.get(),{0}),select(actual,{0}),0,0,"causal/window invariance");
    }
    std::cout << "PASS correctness bits=" << sizeof(S)*8 << " N=" << n << " start=" << start
              << " capacity=" << a.capacity << " ring=" << a.ring << " uniform=" << uniform << '\n';
}
// Exercise the borrowed-handle integration API, nonrepresentable FP32 query,
// exact half expansion, high dynamic range, and rejection of wrong handle modes.
void detail_precision() {
    auto a = shape(1,1);
    const float base = 1.f+std::ldexp(1.f,-12), x = base+std::ldexp(1.f,-23);
    expect(float(__half(x))+float(__half((x-float(__half(x)))*4096.f))/4096.f != x);
    auto q = queries(1,0);
    std::vector<__half> k(size_t(a.capacity)*KH*D,__half(0.f)), v(k.size());
    for (int h=0;h<H;++h) { q[h*D]=x; q[h*D+1]=-base; }
    for (int p=0;p<2;++p) for (int h=0;h<KH;++h) {
        const float sign = ((p+h)%2) ? -1.f : 1.f;
        k[(p*KH+h)*D]=k[(p*KH+h)*D+1]=__half(sign*8192.f);
        std::fill_n(v.begin()+(p*KH+h)*D,D,__half(sign*.5f));
    }
    BlasLocalAttentionConfig c; c.enabled=true; c.max_queries=1;
    detail::BlasLocalAttentionLayout l(c);
    Device<unsigned char> ws(l.total); Device<float> dq(q), out(q.size()); Device<__half> dk(k),dv(v);
    Stream stream; Handle handle; Drain drain{stream.s};
    blas_check(rocblas_set_workspace(handle.h,ws.p+l.blas,c.blas_workspace_bytes));
    blas_check(rocblas_set_stream(handle.h,stream.s));
    blas_check(rocblas_set_pointer_mode(handle.h,rocblas_pointer_mode_host));
    blas_check(rocblas_set_math_mode(handle.h,rocblas_default_math));
    blas_check(rocblas_set_atomics_mode(handle.h,rocblas_atomics_not_allowed));
    auto run = [&] { detail::blas_local_attention(handle.h,c,ws.p,l.blas,stream.s,dq.p,dk.p,dv.p,out.p,a); };
    rejects([&] { detail::blas_local_attention(handle.h,c,ws.p,l.blas-1,stream.s,dq.p,dk.p,dv.p,out.p,a); });
    blas_check(rocblas_set_pointer_mode(handle.h,rocblas_pointer_mode_device)); rejects(run);
    blas_check(rocblas_set_pointer_mode(handle.h,rocblas_pointer_mode_host));
    blas_check(rocblas_set_atomics_mode(handle.h,rocblas_atomics_allowed)); rejects(run);
    blas_check(rocblas_set_atomics_mode(handle.h,rocblas_atomics_not_allowed));
    run(); check(hipStreamSynchronize(stream.s));
    const auto ref = oracle(q,k,v,a,{0}); expect(std::abs(ref[0])>4e-4f);
    near(out.get(),ref,3e-5f,8e-5f,"nonrepresentable FP32 Q/FP64");
    for (int h=0;h<H;++h) { q[h*D]=std::ldexp(1.f,30); q[h*D+1]=-std::ldexp(1.f,30); }
    dq.put(q); run(); check(hipStreamSynchronize(stream.s));
    near(out.get(),oracle(q,k,v,a,{0}),3e-5f,8e-5f,"wide FP32 Q/FP64");
    check(hipStreamBeginCapture(stream.s,hipStreamCaptureModeGlobal));
    rejects(run);
    hipGraph_t graph=nullptr; check(hipStreamEndCapture(stream.s,&graph));
    if(graph) check(hipGraphDestroy(graph));
    std::cout << "PASS borrowed handle/precision/capture contracts\n";
}
void wmma_local_correctness_and_bench() {
    auto test_case = [](int n, uint32_t start, float qscale, bool uniform, uint32_t extra, bool linear) {
        auto a = shape(n, start, extra, !linear);
        if (extra && a.kv_begin >= extra) a.kv_begin -= extra;
        auto q = queries(n, uniform ? 0.f : qscale);
        std::vector<__half> k(size_t(a.capacity)*KH*D), v(k.size()); cache(k,v,a,1.f);
        const auto rows = oracle_rows(n);
        const auto ref = oracle(q,k,v,a,rows);
        Device<float> dq(q), out(q.size()); Device<__half> dk(k), dv(v);
        BlasLocalAttentionConfig c; c.enabled = true; c.max_queries = n; c.online_softmax = true;
        Device<unsigned char> ws(BlasLocalAttention::workspace_bytes(c));
        Stream stream;
        BlasLocalAttention candidate(c, ws.p, ws.size, stream.s); Drain drain{stream.s};
        candidate.enqueue(dq.p, dk.p, dv.p, out.p, a);
        check(hipStreamSynchronize(stream.s));
        const auto actual = out.get();
        near(select(actual, rows), ref, 2e-3f, 2e-3f, "wmma_local/FP64");
        if (n > 1 || start >= 1024) {
            const uint64_t end = uint64_t(start)+1, begin = end>1024 ? end-1024 : 0;
            for (uint64_t p = a.kv_begin; p < a.kv_end; ++p) if (p < begin || p >= end) {
                const size_t offset = (a.ring ? p%a.capacity : p)*KH*D;
                std::fill_n(k.begin()+offset, KH*D, __half(11.f)); std::fill_n(v.begin()+offset, KH*D, __half(123.f));
            }
            dk.put(k); dv.put(v); candidate.enqueue(dq.p, dk.p, dv.p, out.p, a);
            check(hipStreamSynchronize(stream.s));
            near(select(out.get(), {0}), select(actual, {0}), 1e-6f, 1e-6f, "wmma_local causal/window invariance");
        }
        std::cout << "PASS wmma_local N=" << n << " start=" << start << " ring=" << a.ring << " uniform=" << uniform << '\n';
    };
    test_case(1, 0, .25f, false, 0, false);
    test_case(7, 1018, .25f, false, 0, false);
    test_case(17, 1030, 4.f, false, 0, false);
    test_case(3, 100000, 4.f, false, 19, false);
    test_case(7, 1020, .25f, false, 0, true);
    test_case(128, 100000, .25f, false, 0, false);
    test_case(512, 0, 0.f, true, 0, false);
    test_case(512, 100000, .25f, false, 0, false);

    // Microbenchmark N=512 start=100000: FP32 exact vs Fused FP16 WMMA
    auto a = shape(512, 100000);
    auto q = queries(512, .25f);
    std::vector<__half> k(size_t(a.capacity)*KH*D), v(k.size()); cache(k,v,a,1.f);
    Device<float> dq(q), out(q.size()); Device<__half> dk(k), dv(v);
    Stream stream;
    for (bool wmma : {false, true}) {
        BlasLocalAttentionConfig c; c.enabled = true; c.max_queries = 512; c.online_softmax = wmma;
        Device<unsigned char> ws(BlasLocalAttention::workspace_bytes(c));
        BlasLocalAttention attn(c, ws.p, ws.size, stream.s);
        for (int i = 0; i < 5; ++i) attn.enqueue(dq.p, dk.p, dv.p, out.p, a);
        check(hipStreamSynchronize(stream.s));
        hipEvent_t e0, e1; check(hipEventCreate(&e0)); check(hipEventCreate(&e1));
        check(hipEventRecord(e0, stream.s));
        constexpr int iters = 50;
        for (int i = 0; i < iters; ++i) attn.enqueue(dq.p, dk.p, dv.p, out.p, a);
        check(hipEventRecord(e1, stream.s)); check(hipEventSynchronize(e1));
        float ms = 0; check(hipEventElapsedTime(&ms, e0, e1));
        check(hipEventDestroy(e0)); check(hipEventDestroy(e1));
        std::cout << "BENCH local N=512 start=100000 wmma=" << wmma
                  << " us_per_call=" << (ms * 1000.f / iters)
                  << " est_500_calls_ms=" << (ms / iters * 500.f) << '\n';
    }
}
} // namespace
int main(int argc,char** argv) { try {
    std::cout << std::unitbuf; host_contract();
    if(argc==1) { std::cout << "GPU correctness NOT_RUN; pass --gpu-test\n"; return 0; }
    if(argc==2 && std::string(argv[1])=="--wmma-test") {
        wmma_local_correctness_and_bench();
        check(hipDeviceSynchronize());
        std::cout << "PASS wmma_local synthetic gates\n";
        return 0;
    }
    expect(argc==2 && std::string(argv[1])=="--gpu-test");
    correctness<float>(1,0);
    correctness<__half>(7,1018);
    correctness<float>(17,1030,16.f);
    correctness<__half>(3,100000,16.f);
    correctness<float>(3,1030,.25f,false,19);
    correctness<__half>(7,1020,.25f,false,0,true);
    correctness<float>(2,3,1e-6f,false,0,false,262144.f);
    correctness<__half>(512,0,0.f,true);
    correctness<float>(512,100000);
    correctness<__half>(512,100000);
    detail_precision();
    check(hipDeviceSynchronize());
    std::cout << "PASS synthetic gates; checkpoint/model/four-session capacity/speed NOT_RUN\n";
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; } }
