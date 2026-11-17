#include "g4/decode_gqa.hpp"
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
using namespace g4::gpu;
void require(bool ok,const char* s) {if(!ok)throw std::runtime_error(s);}
void check(hipError_t e) {if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n) {check(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device() {if(p)(void)hipFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void put(const std::vector<T>& x) {check(hipMemcpy(p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice));}
};
struct Stream {
    hipStream_t p=nullptr;
    Stream() {check(hipStreamCreateWithFlags(&p,hipStreamNonBlocking));}
    ~Stream() {if(p){(void)hipStreamSynchronize(p);(void)hipStreamDestroy(p);}}
};
float sample(uint64_t x) {
    x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;x^=x>>31;
    return float(int(x&65535)-32768)/32768.f;
}
void host_cases() {
    FastAttention a;a.key_dim=a.value_dim=512;a.kv_heads=2;a.capacity=20000;a.splits=32;
    auto reject=[&](FastAttention invalid) {
        bool caught=false;
        try {fast_attention_gqa(nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,invalid);}
        catch(const std::invalid_argument&) {caught=true;}
        require(caught,"GQA host validation accepted invalid arguments");
    };
    reject(a);
    auto bad=a;bad.key_dim=256;reject(bad);
    bad=a;bad.queries=5;reject(bad);
    bad=a;bad.window=1024;reject(bad);
    bad=a;bad.kv_heads=4;reject(bad);
    bad=a;bad.splits=1;reject(bad);
    std::cout<<"PASS GQA host validation\n";
}
template<class Fn> float timed(Fn fn,hipStream_t stream) {
    hipEvent_t start,end;check(hipEventCreate(&start));check(hipEventCreate(&end));
    check(hipEventRecord(start,stream));
    for(int i=0;i<16;++i)fn();
    check(hipEventRecord(end,stream));check(hipEventSynchronize(end));
    float ms=0;check(hipEventElapsedTime(&ms,start,end));
    check(hipEventDestroy(start));check(hipEventDestroy(end));return ms/16;
}
float median(std::array<float,5> values) {std::sort(values.begin(),values.end());return values[2];}
void run_case(int batch,uint32_t position,int splits,bool bench) {
    FastAttention a;a.key_dim=a.value_dim=512;a.kv_heads=2;a.queries=batch;
    a.capacity=position+1;a.position_upper_bound=a.capacity;a.splits=splits;
    a.separate_caches=batch>1;
    const size_t stride=size_t(a.capacity)*2*512+16,count=size_t(batch)*16*512;
    std::vector<__half> k(size_t(batch)*stride),v(k.size());
    std::vector<float> q(count);
    std::vector<uint32_t> positions(batch);
    for(size_t i=0;i<k.size();++i) {
        k[i]=__float2half_rn(.1f*sample(i+31));
        v[i]=__float2half_rn(.5f*sample(i+917));
    }
    for(size_t i=0;i<q.size();++i)q[i]=.2f*sample(i+411);
    for(int row=0;row<batch;++row) {
        a.cache_row_offsets[row]=uint64_t(batch-1-row)*stride;
        positions[row]=position-std::min(position,uint32_t(row*37));
    }
    Device<__half> dk(k.size()),dv(v.size());Device<float> dq(count),reference(count),candidate(count+32);
    Device<uint32_t> dp(batch);
    const size_t bytes=fast_attention_workspace_bytes(a),records=bytes/4;
    Device<float> ref_scratch(records),cand_scratch(records);
    Stream stream;dk.put(k);dv.put(v);dq.put(q);dp.put(positions);
    auto baseline=[&]{fast_attention(dq.p,dk.p,dv.p,dp.p,reference.p,ref_scratch.p,bytes,a,stream.p);};
    auto fused=[&]{fast_attention_gqa(dq.p,dk.p,dv.p,dp.p,candidate.p+16,cand_scratch.p,bytes,a,stream.p);};
    auto compare=[&](bool exceptional=false) {
        check(hipMemset(candidate.p,0xcd,(count+32)*4));
        baseline();fused();check(hipStreamSynchronize(stream.p));
        auto exact=[&](const float* left,const float* right,size_t n) {
            std::vector<float> x(n),y(n);
            check(hipMemcpy(x.data(),left,n*4,hipMemcpyDeviceToHost));
            check(hipMemcpy(y.data(),right,n*4,hipMemcpyDeviceToHost));
            for(size_t i=0;i<n;++i) {
                if(exceptional && std::isnan(x[i]) && std::isnan(y[i]))continue;
                if(std::memcmp(&x[i],&y[i],4)) {
                    std::cerr<<"mismatch i="<<i<<" native="<<std::hexfloat<<x[i]<<" gqa="<<y[i]<<std::defaultfloat<<'\n';
                    throw std::runtime_error("GQA bitwise parity failed");
                }
                require(!std::isnan(x[i]),"unexpected NaN");
            }
        };
        exact(reference.p,candidate.p+16,count);
        exact(ref_scratch.p,cand_scratch.p,records);
        uint32_t guard[32];check(hipMemcpy(guard,candidate.p,64,hipMemcpyDeviceToHost));
        check(hipMemcpy(guard+16,candidate.p+16+count,64,hipMemcpyDeviceToHost));
        for(auto x:guard)require(x==0xcdcdcdcd,"GQA output guard overwritten");
    };
    compare();
    std::cout<<"PASS GQA batch="<<batch<<" position="<<position<<" splits="<<splits
        <<" scratch_bitwise=true output_bitwise=true reversed_offsets=true\n";
    if(bench) {
        for(int i=0;i<3;++i){baseline();fused();}
        check(hipStreamSynchronize(stream.p));
        std::array<float,5> base{},cand{};
        for(int i=0;i<5;++i) {
            if(i&1){cand[i]=timed(fused,stream.p);base[i]=timed(baseline,stream.p);}
            else {base[i]=timed(baseline,stream.p);cand[i]=timed(fused,stream.p);}
        }
        std::cout<<std::setprecision(9)<<"{\"evidence\":\"synthetic_GQA\",\"batch\":"<<batch
            <<",\"position\":"<<position<<",\"splits\":"<<splits<<",\"trials\":5,\"iterations\":16"
            <<",\"baseline_ms\":"<<median(base)<<",\"candidate_ms\":"<<median(cand)
            <<",\"speedup\":"<<median(base)/median(cand)<<",\"baseline_samples_ms\":[";
        for(int i=0;i<5;++i){if(i)std::cout<<',';std::cout<<base[i];}
        std::cout<<"],\"candidate_samples_ms\":[";
        for(int i=0;i<5;++i){if(i)std::cout<<',';std::cout<<cand[i];}
        std::cout<<"],\"model_gate\":\"NOT_RUN\"}\n";
    }
    positions.back()=a.capacity;dp.put(positions);compare(true);
}
} // namespace
int main(int argc,char** argv) {
    try {
        bool gpu=false,bench=false;
        for(int i=1;i<argc;++i) {
            const std::string arg=argv[i];
            if(arg=="--run-gpu")gpu=true;else if(arg=="--bench")bench=true;
            else throw std::invalid_argument("usage: decode_gqa_test [--run-gpu] [--bench]");
        }
        host_cases();
        if(!gpu){std::cout<<"GPU=NOT_RUN; use --run-gpu inside the shared GPU flock\n";return 0;}
        for(int splits:{32,64}) {
            for(uint32_t position:{12003u,19007u})run_case(2,position,splits,bench);
            for(int batch:{1,3,4})run_case(batch,17,splits,false);
        }
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
