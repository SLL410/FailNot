#include "g4/batch_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

// Synthetic GPU equivalence tests, not checkpoint/capacity/performance evidence.
// Build: hipcc --offload-arch=gfx1100 -std=c++17 -Iinclude
//   src/kernels.hip src/batch_kernels.hip tests/batch_kernels_test.hip -o <test>
namespace {
void check(hipError_t e) { if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
template<class T> struct Device {
  T *p=nullptr; size_t n;
  explicit Device(size_t count):n(count) { check(hipMalloc(&p,n*sizeof(T))); }
  explicit Device(const std::vector<T>& x):Device(x.size()) { put(x); }
  ~Device() { (void)hipFree(p); }
  Device(const Device&)=delete;
  void put(const std::vector<T>& x) { if(x.size()!=n) throw std::runtime_error("extent"); check(hipMemcpy(p,x.data(),n*sizeof(T),hipMemcpyHostToDevice)); }
  std::vector<T> get() { std::vector<T> x(n); check(hipMemcpy(x.data(),p,n*sizeof(T),hipMemcpyDeviceToHost)); return x; }
};
void expect(bool b) { if(!b) throw std::runtime_error("test assertion"); }
void near(const std::vector<float>& a,const std::vector<float>& b,float tol=0) {
  expect(a.size()==b.size());
  for(size_t i=0;i<a.size();++i) {
    if(std::isnan(a[i]) && std::isnan(b[i])) continue;
    if(!(std::isfinite(a[i]) && std::isfinite(b[i]) && std::abs(a[i]-b[i])<=tol*(1+std::abs(b[i]))))
      throw std::runtime_error("numeric mismatch at "+std::to_string(i));
  }
}
std::vector<float> data(size_t n) { std::vector<float> a(n); for(size_t i=0;i<n;++i) a[i]=float(int(i*17%113)-56)/57; return a; }
std::vector<unsigned char> packed(size_t rows,int c) {
  std::vector<unsigned char> w(rows*(c/32)*18);
  for(size_t b=0;b<rows*(c/32);++b) {
    w[b*18]=0; w[b*18+1]=0x30; // FP16 0.125, exact CPU decoding.
    for(int j=0;j<16;++j) w[b*18+2+j]=(b*7+j*13)%256;
  } return w;
}
float deq(const std::vector<unsigned char>& w,size_t row,int j,int c) {
  int q=w[(row*(c/32)+j/32)*18+2+j%16];
  return .125f*float(((j%32<16?q:q>>4)&15)-8);
}
void run(int n,g4::gpu::LinearBackend backend) {
  using namespace g4::gpu;
  set_linear_backend(backend);
  const int c=704,r=13,e=128,h=256,heads=2;
  auto wh=packed(size_t(e)*r,c); Device<unsigned char> w(wh);
  auto xh=data(size_t(n)*8*c); Device<float> x(xh),y(size_t(n)*8*r),ref(size_t(n)*8*r);
  std::vector<int32_t> ih(n*8); for(int b=0;b<n;++b) for(int k=0;k<8;++k) ih[b*8+k]=(b*29+k*11)%e;
  Device<int32_t> ids(ih);
  for(bool px:{false,true}) {
    expert_batch_q4(w.p,x.p,ids.p,y.p,e,r,c,n,px);
    for(int b=0;b<n;++b) expert_q4(w.p,x.p+size_t(b)*(px?8:1)*c,ids.p+b*8,ref.p+b*8*r,e,8,r,c,px);
    near(y.get(),ref.get());
    std::vector<float> cpu(n*8*r);
    for(int b=0;b<n;++b) for(int k=0;k<8;++k) for(int row=0;row<r;++row) {
      double a=0; for(int j=0;j<c;++j) a+=double(xh[(size_t(b)*(px?8:1)+(px?k:0))*c+j])*deq(wh,size_t(ih[b*8+k])*r+row,j,c);
      cpu[(b*8+k)*r+row]=float(a);
    } near(y.get(),cpu,2e-5f);
  }
  ih[0]=-1; if(n>1) ih[8]=e; ids.put(ih);
  expert_batch_q4(w.p,x.p,ids.p,y.p,e,r,c,n,false);
  auto bad=y.get(); for(int j=0;j<r;++j) expect(std::isnan(bad[j]));
  if(n>1) for(int j=0;j<r;++j) expect(std::isnan(bad[8*r+j]));

  std::vector<uint32_t> tokens(n); for(int b=0;b<n;++b) tokens[b]=b*7;
  Device<uint32_t> tok(tokens); Device<float> emb(size_t(n)*c),er(size_t(n)*c);
  embedding_batch_q4(w.p,tok.p,emb.p,e*r,c,n);
  for(int b=0;b<n;++b) embedding_q4(w.p,er.p+b*c,e*r,c,tokens[b]);
  near(emb.get(),er.get());
  tokens[0]=e*r; tok.put(tokens); embedding_batch_q4(w.p,tok.p,emb.p,e*r,c,n);
  expect(std::isnan(emb.get()[0]));

  Device<float> rx(data(size_t(n)*heads*h)),ry(size_t(n)*heads*h),rr(size_t(n)*heads*h);
  std::vector<uint32_t> positions{0,199999,200000,17}; positions.resize(n);
  Device<uint32_t> pos(positions);
  std::vector<float> fh(h/2,1); for(int j=32;j<h/2;++j) fh[j]=1e30f;
  Device<float> factors(fh);
  for(int rd:{128,256}) for(bool fact:{false,true}) {
    rope_batch_neox(rx.p,ry.p,n,heads,h,rd,pos.p,1000000,fact?factors.p:nullptr);
    for(int b=0;b<n;++b) rope_neox(rx.p+b*heads*h,rr.p+b*heads*h,heads,h,rd,positions[b],1000000,fact?factors.p:nullptr);
    near(ry.get(),rr.get());
  }
  rope_batch_neox(rx.p,rx.p,n,heads,h,h,pos.p,1000000,factors.p);
  near(rx.get(),rr.get());

  Device<float> fw(data(size_t(e)*c)),fy(size_t(n)*e),fr(size_t(n)*e);
  f32_matvec_batch(fw.p,x.p,fy.p,e,c,n);
  for(int b=0;b<n;++b) f32_matvec(fw.p,x.p+b*c,fr.p+b*e,e,c);
  near(fy.get(),fr.get());
  auto logits=data(size_t(n)*e); for(int b=0;b<n;++b) logits[b*e+(b*23)%e]=10;
  Device<float> log(logits),weights(n*8),wr(n*8); Device<int32_t> selected(n*8),sr(n*8);
  top8_batch(log.p,e,selected.p,weights.p,n);
  for(int b=0;b<n;++b) top8(log.p+b*e,e,sr.p+b*8,wr.p+b*8);
  expect(selected.get()==sr.get()); near(weights.get(),wr.get());
  for(float invalid:{NAN,INFINITY,-INFINITY}) {
    auto broken=logits; broken[e-1]=invalid; log.put(broken);
    top8_batch(log.p,e,selected.p,weights.p,n);
    auto si=selected.get(); auto sw=weights.get();
    for(int k=0;k<8;++k) { expect(si[k]==-1); expect(std::isnan(sw[k])); }
  }
  log.put(logits); top8_batch(log.p,e,selected.p,weights.p,n);
  Device<float> scales(data(e)),scaled(n*8),scaledref(n*8);
  scale_gather_batch(weights.p,scales.p,selected.p,scaled.p,e,n);
  gather_mul(weights.p,scales.p,selected.p,scaledref.p,n*8,e);
  near(scaled.get(),scaledref.get());
  ids.put(ih); scale_gather_batch(weights.p,scales.p,ids.p,scaled.p,e,n);
  expect(std::isnan(scaled.get()[0]));

  Device<float> gu(data(size_t(n)*8*1408)),act(size_t(n)*8*704),ar(size_t(n)*8*704);
  gelu_expert(gu.p,act.p,n);
  for(int b=0;b<n*8;++b) gelu_gate(gu.p+b*1408,gu.p+b*1408+704,ar.p+b*704,704);
  near(act.get(),ar.get());
  Device<float> reduced(size_t(n)*704),redref(size_t(n)*704);
  reduceexpert(act.p,weights.p,reduced.p,n,704);
  for(int b=0;b<n;++b) expert_reduce(act.p+b*8*704,weights.p+b*8,redref.p+b*704,8,704);
  near(reduced.get(),redref.get());
  auto before_scale=act.get(),scale_values=scales.get();auto expert_ids=selected.get();
  std::vector<float> expected_scaled(before_scale.size());
  for(int row=0;row<n*8;++row)for(int j=0;j<704;++j)
    expected_scaled[size_t(row)*704+j]=before_scale[size_t(row)*704+j]*scale_values[expert_ids[row]];
  scale_expert_outputs(act.p,scales.p,selected.p,act.p,e,n,704);
  near(act.get(),expected_scaled);
  scale_expert_outputs(ar.p,scales.p,ids.p,act.p,e,n,704);
  expect(std::isnan(act.get()[0]));

  const int vocab=262144;
  auto lh=data(size_t(n)*vocab);
  for(int b=0;b<n;++b) { lh[b*vocab+3]=1000; lh[b*vocab+19]=2000; }
  Device<float> ll(lh),values(n),vr(n); Device<int32_t> chosen(n),cr(n);
  argmax_batch_checked(ll.p,vocab,chosen.p,n,values.p);
  for(int b=0;b<n;++b) argmax_checked(ll.p+b*vocab,vocab,cr.p+b,vr.p+b,30);
  expect(chosen.get()==cr.get()); near(values.get(),vr.get());
  for(auto id:chosen.get()) expect(id==3);
  for(float invalid:{NAN,INFINITY,-INFINITY}) {
    auto broken=lh; broken[vocab-1]=invalid; ll.put(broken);
    argmax_batch_checked(ll.p,vocab,chosen.p,n,values.p);
    expect(chosen.get()[0]==-1); expect(std::isnan(values.get()[0]));
  }
  // Capture the entire helper chain: no device-to-host reads or allocation in helpers.
  hipStream_t stream; check(hipStreamCreate(&stream));
  hipGraph_t graph; hipGraphExec_t exec;
  check(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal));
  embedding_batch_q4(w.p,tok.p,emb.p,e*r,c,n,stream);
  rope_batch_neox(rx.p,ry.p,n,heads,h,h,pos.p,1000000,factors.p,stream);
  f32_matvec_batch(fw.p,x.p,fy.p,e,c,n,stream);
  top8_batch(log.p,e,selected.p,weights.p,n,stream);
  expert_batch_q4(w.p,x.p,selected.p,y.p,e,r,c,n,false,stream);
  gelu_expert(gu.p,act.p,n,704,stream);
  scale_gather_batch(weights.p,scales.p,selected.p,scaled.p,e,n,stream);
  scale_expert_outputs(act.p,scales.p,selected.p,act.p,e,n,704,stream);
  reduceexpert(act.p,weights.p,reduced.p,n,704,stream);
  argmax_batch_checked(ll.p,vocab,chosen.p,n,values.p,30,stream);
  check(hipStreamEndCapture(stream,&graph));
  check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
  check(hipGraphLaunch(exec,stream)); check(hipStreamSynchronize(stream));
  check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph)); check(hipStreamDestroy(stream));
  bool rejected=false;
  try { top8_batch(log.p,e,selected.p,weights.p,0); }
  catch(const std::invalid_argument&) { rejected=true; }
  expect(rejected);
  rejected=false;
  try { expert_batch_q4(w.p,x.p,selected.p,y.p,e,r,703,n,false); }
  catch(const std::invalid_argument&) { rejected=true; }
  expect(rejected);
  check(hipDeviceSynchronize());
  std::cout<<"PASS synthetic batch="<<n<<" backend="<<linear_backend_name()<<"\n";
}
}
int main() {
  try {
    for(auto backend:{g4::gpu::LinearBackend::reference,g4::gpu::LinearBackend::wave32})
      for(int n:{1,2,4}) run(n,backend);
  } catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
