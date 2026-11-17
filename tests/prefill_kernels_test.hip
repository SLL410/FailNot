#include "g4/prefill_kernels.hpp"
#include "g4/batch_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

// Synthetic GPU correctness only. No checkpoint, capacity, or speed claim.
// hipcc --offload-arch=gfx1100 -std=c++17 -Iinclude src/kernels.hip
//   src/batch_kernels.hip src/prefill_kernels.hip tests/prefill_kernels_test.hip -o <test>
namespace {
using namespace g4::gpu;
void check(hipError_t e) { if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void expect(bool b) { if(!b) throw std::runtime_error("assertion failed"); }
template<class T> struct Device {
  T* p=nullptr; size_t n;
  explicit Device(size_t n):n(n) { check(hipMalloc(&p,n*sizeof(T))); }
  explicit Device(const std::vector<T>&x):Device(x.size()) { put(x); }
  ~Device() { (void)hipFree(p); }
  Device(const Device&)=delete;
  void put(const std::vector<T>&x) { expect(x.size()==n); check(hipMemcpy(p,x.data(),n*sizeof(T),hipMemcpyHostToDevice)); }
  std::vector<T> get() { std::vector<T>x(n); check(hipMemcpy(x.data(),p,n*sizeof(T),hipMemcpyDeviceToHost)); return x; }
};
void near(const std::vector<float>&a,const std::vector<float>&b,float tol=3e-5f) {
  expect(a.size()==b.size());
  for(size_t j=0;j<a.size();++j) if(!std::isfinite(a[j]) || !std::isfinite(b[j]) || std::abs(a[j]-b[j])>tol*(1+std::abs(b[j])))
    throw std::runtime_error("numeric mismatch at "+std::to_string(j)+": "+std::to_string(a[j])+" vs "+std::to_string(b[j]));
}
template<class F> void rejects(F f) { bool bad=false; try { f(); } catch(const std::invalid_argument&) {bad=true;} expect(bad); }
float sample(uint32_t p,int h,int d,int seed) { return float(int((uint64_t(p)*17+h*31+d*13+seed)%113)-56)/197.f; }
template<class S> void run(int n,uint32_t start,bool ring,int kd,int vd,int qh,int kh,int max_splits=32, float query_scale=1.f) {
  PrefillAttention a;
  a.N=n; a.start_position=start; a.kv_end=start+n; a.window=ring?1024:0; a.ring=ring;
  a.kv_begin=ring && start+1>1024 ? start+1-1024 : 0;
  a.capacity=ring?std::min<uint32_t>(a.kv_end,1024+n-1):a.kv_end;
  a.key_dim=kd; a.value_dim=vd; a.query_heads=qh; a.kv_heads=kh; a.max_splits=max_splits;
  std::vector<S> k(size_t(a.capacity)*kh*kd),v(size_t(a.capacity)*kh*vd);
  for(uint32_t p=a.kv_begin;p<start;++p) {
    size_t slot=ring?p%a.capacity:p;
    for(int h=0;h<kh;++h) {
      for(int d=0;d<kd;++d) k[(slot*kh+h)*kd+d]=S(sample(p,h,d,3));
      for(int d=0;d<vd;++d) v[(slot*kh+h)*vd+d]=S(sample(p,h,d,7));
    }
  }
  std::vector<float> ck(size_t(n)*kh*kd),cv(size_t(n)*kh*vd),q(size_t(n)*qh*kd);
  for(int i=0;i<n;++i) {
    for(int h=0;h<kh;++h) {
      size_t slot=ring?(start+i)%a.capacity:start+i;
      for(int d=0;d<kd;++d) { auto x=sample(start+i,h,d,3); ck[(size_t(i)*kh+h)*kd+d]=x; k[(slot*kh+h)*kd+d]=S(x); }
      for(int d=0;d<vd;++d) { auto x=sample(start+i,h,d,7); cv[(size_t(i)*kh+h)*vd+d]=x; v[(slot*kh+h)*vd+d]=S(x); }
    }
    for(int h=0;h<qh;++h) for(int d=0;d<kd;++d) q[(size_t(i)*qh+h)*kd+d]=query_scale*sample(start+i,h,d,19);
  }
  // Initialize prefix only, then exercise the batched copy including ring wrap.
  auto prefix_k=k,prefix_v=v;
  for(int i=0;i<n;++i) {
    size_t slot=ring?(start+i)%a.capacity:start+i;
    std::fill_n(prefix_k.begin()+slot*kh*kd,kh*kd,S(0.f));
    std::fill_n(prefix_v.begin()+slot*kh*vd,kh*vd,S(0.f));
  }
  Device<S> dk(prefix_k),dv(prefix_v); Device<float> xk(ck),xv(cv),dq(q),out(size_t(n)*qh*vd);
  kv_copy_prefill(xk.p,xv.p,dk.p,dv.p,kh,kd,vd,start,n,a.capacity,ring);
  auto gotk=dk.get(),gotv=dv.get();
  for(size_t j=0;j<k.size();++j) expect(float(gotk[j])==float(k[j]));
  for(size_t j=0;j<v.size();++j) expect(float(gotv[j])==float(v[j]));
  size_t bytes=attention_prefill_workspace_bytes(a);
  size_t ns=std::min<uint64_t>(max_splits,(uint64_t(a.kv_end)-a.kv_begin+255)/256);
  expect(bytes==size_t(n)*qh*ns*(vd+2)*sizeof(float));
  Device<float> ws(bytes/4);
  attention_prefill(dq.p,dk.p,dv.p,out.p,ws.p,bytes,a);
  auto actual=out.get(); std::vector<float> cpu(actual.size());
  for(int i=0;i<n;++i) for(int h=0;h<qh;++h) {
    uint32_t end=start+i+1,begin=std::max(a.kv_begin,a.window && end>a.window?end-a.window:0);
    int kvh=h/(qh/kh); std::vector<double> logits(end-begin); double mx=-INFINITY;
    for(uint32_t p=begin;p<end;++p) {
      size_t slot=ring?p%a.capacity:p; double dot=0;
      for(int d=0;d<kd;++d) dot+=double(q[(size_t(i)*qh+h)*kd+d])*float(k[(slot*kh+kvh)*kd+d]);
      logits[p-begin]=dot; mx=std::max(mx,dot);
    }
    double den=0; for(auto&l:logits) { l=std::exp(l-mx); den+=l; }
    for(int d=0;d<vd;++d) { double num=0;
      for(uint32_t p=begin;p<end;++p) {size_t slot=ring?p%a.capacity:p; num+=logits[p-begin]*float(v[(slot*kh+kvh)*vd+d]);}
      cpu[(size_t(i)*qh+h)*vd+d]=float(num/den);
    }
  }
  near(actual,cpu);
  if(n==2 && !ring && start==257) {
    hipStream_t stream; check(hipStreamCreate(&stream));
    hipGraph_t graph; hipGraphExec_t exec;
    check(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal));
    kv_copy_prefill(xk.p,xv.p,dk.p,dv.p,kh,kd,vd,start,n,a.capacity,ring,stream);
    attention_prefill(dq.p,dk.p,dv.p,out.p,ws.p,bytes,a,stream);
    check(hipStreamEndCapture(stream,&graph));
    check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    check(hipGraphLaunch(exec,stream)); check(hipStreamSynchronize(stream));
    near(out.get(),actual,0);
    check(hipGraphExecDestroy(exec));check(hipGraphDestroy(graph));check(hipStreamDestroy(stream));
  }
  rejects([&]{attention_prefill(dq.p,dk.p,dv.p,out.p,static_cast<char*>(static_cast<void*>(ws.p))+1,bytes,a);});
  rejects([&]{attention_prefill(static_cast<const float*>(nullptr),dk.p,dv.p,out.p,ws.p,bytes,a);});
  rejects([&]{kv_copy_prefill(xk.p,xv.p,dk.p,dv.p,kh,kd,vd,UINT32_MAX,2,a.capacity,ring);});
  {
    Attention b; b.query_heads=qh;b.kv_heads=kh;b.key_dim=kd;b.value_dim=vd;
    b.kv_begin=a.kv_begin;b.kv_end=a.kv_end;b.capacity=a.capacity;b.window=a.window;b.ring=ring;
    Device<float> dw(attention_workspace_bytes(b)/4),dec(size_t(n)*qh*vd);
    for(int i=0;i<n;++i) {
      b.query_position=start+i;
      attention_decode(dq.p+size_t(i)*qh*kd,dk.p,dv.p,dec.p+size_t(i)*qh*vd,dw.p,dw.n*4,b);
    }
    near(actual,dec.get());
  }
  rejects([&]{attention_prefill(dq.p,dk.p,dv.p,out.p,ws.p,bytes-1,a);});
  // Future KV is already resident. Alter all later token values; query zero must be invariant.
  if(n>1) {
    auto changed=v;
    for(int i=1;i<n;++i) {size_t slot=ring?(start+i)%a.capacity:start+i; std::fill_n(changed.begin()+slot*kh*vd,kh*vd,S(100.f));}
    dv.put(changed); attention_prefill(dq.p,dk.p,dv.p,out.p,ws.p,bytes,a);
    auto future=out.get();
    near(std::vector<float>(future.begin(),future.begin()+qh*vd),std::vector<float>(actual.begin(),actual.begin()+qh*vd),0);
  }
  std::cout<<"PASS prefill N="<<n<<" start="<<start<<" ring="<<ring<<" dims="<<kd<<"/"<<vd<<" storage="<<sizeof(S)*8<<" splits="<<ns<<"\n";
}
void helpers(int n) {
  int cols=256,vocab=17,heads=2,experts=16;
  std::vector<unsigned char>w(size_t(vocab)*cols/32*18);
  for(size_t b=0;b<w.size()/18;++b) {w[b*18+1]=0x30;for(int j=0;j<16;++j) w[b*18+2+j]=(b*7+j*13)%256;}
  std::vector<uint32_t> ids(n),positions(n);for(int i=0;i<n;++i){ids[i]=i%vocab;positions[i]=200000+i;}
  Device<unsigned char> dw(w);Device<uint32_t>di(ids),dp(positions);
  Device<float>y(size_t(n)*cols),ref(size_t(n)*cols);
  embedding_batch_q4(dw.p,di.p,y.p,vocab,cols,n);
  for(int i=0;i<n;++i) embedding_q4(dw.p,ref.p+size_t(i)*cols,vocab,cols,ids[i]);
  near(y.get(),ref.get(),0);
  std::vector<float>x(size_t(n)*heads*cols);for(size_t j=0;j<x.size();++j)x[j]=sample(j,0,0,9);
  Device<float>dx(x),ry(x.size()),rr(x.size());
  rope_batch_neox(dx.p,ry.p,n,heads,cols,cols,dp.p,1000000);
  for(int i=0;i<n;++i) rope_neox(dx.p+size_t(i)*heads*cols,rr.p+size_t(i)*heads*cols,heads,cols,cols,positions[i],1000000);
  near(ry.get(),rr.get(),0);
  std::vector<float>log(size_t(n)*experts);for(size_t j=0;j<log.size();++j)log[j]=sample(j,0,0,7);
  Device<float>dl(log),weights(n*8),wr(n*8);Device<int32_t>sel(n*8),sr(n*8);
  top8_batch(dl.p,experts,sel.p,weights.p,n);
  for(int i=0;i<n;++i)top8(dl.p+i*experts,experts,sr.p+i*8,wr.p+i*8);
  expect(sel.get()==sr.get());near(weights.get(),wr.get(),0);
  std::cout<<"PASS embedding/rope/top8 N="<<n<<"\n";
}
void invalid() {
  PrefillAttention a; a.N=2;a.start_position=1024;a.kv_end=1026;a.kv_begin=1;a.capacity=1025;
  a.query_heads=4;a.kv_heads=2;a.key_dim=256;a.value_dim=512;a.window=1024;a.ring=true;
  expect(attention_prefill_workspace_bytes(a)>0);
  auto bad=a;bad.capacity=1024;rejects([&]{attention_prefill_workspace_bytes(bad);});
  for(int n:{0,129}) {bad=a;bad.N=n;rejects([&]{attention_prefill_workspace_bytes(bad);});}
  bad=a;bad.start_position=UINT32_MAX;bad.kv_end=0;rejects([&]{attention_prefill_workspace_bytes(bad);});
  bad=a;bad.kv_begin=2;rejects([&]{attention_prefill_workspace_bytes(bad);});
  bad=a;bad.window=0;rejects([&]{attention_prefill_workspace_bytes(bad);});
  bad=a;bad.max_splits=65;rejects([&]{attention_prefill_workspace_bytes(bad);});
  bad=a;bad.query_heads=3;rejects([&]{attention_prefill_workspace_bytes(bad);});
}
}
int main() {try {
  hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));std::cout<<"Device "<<prop.gcnArchName<<"\n";
  invalid();
  run<float>(1,0,false,256,512,4,2);
  run<__half>(1,2047,true,512,256,4,1);
  run<float>(2,257,false,512,512,4,2);
  run<__half>(7,1100,true,256,512,4,2);
  run<float>(32,2030,true,512,256,4,1);
  run<__half>(128,0,false,256,256,2,1);
  run<float>(128,1100,true,256,512,2,1,1);
  run<float>(2,17000,false,256,256,2,1,64,32.f);
  run<float>(7,UINT32_MAX-7,true,256,256,2,1);
  helpers(32);helpers(128);check(hipDeviceSynchronize());
  std::cout<<"PASS synthetic GPU correctness; real model/capacity/performance NOT_RUN\n";
} catch(const std::exception&e) {std::cerr<<e.what()<<"\n";return 1;}}
