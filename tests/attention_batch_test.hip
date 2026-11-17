#include "g4/fast_attention.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace g4::gpu;
void require(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}
void check(hipError_t e) {if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n) {if(n)check(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device() {if(p)(void)hipFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void put(const std::vector<T>& values) {
        check(hipMemcpy(p,values.data(),values.size()*sizeof(T),hipMemcpyHostToDevice));
    }
};
struct Stream {
    hipStream_t value=nullptr;
    Stream() {check(hipStreamCreateWithFlags(&value,hipStreamNonBlocking));}
    ~Stream() {if(value){(void)hipStreamSynchronize(value);(void)hipStreamDestroy(value);}}
};
template<class F> void rejects(F fn,const char* message) {
    bool rejected=false;
    try {fn();} catch(const std::invalid_argument& e) {
        rejected=std::string(e.what()).find(message)!=std::string::npos;
    }
    require(rejected,"expected host validation rejection");
}
void host_cases() {
    FastAttention a;
    a.query_heads=4;a.kv_heads=2;a.key_dim=a.value_dim=256;
    a.queries=4;a.capacity=1024;a.window=1024;a.ring=true;
    a.separate_caches=true;a.splits=32;
    require(fast_attention_splits(a)==32,"separate-cache ring must fit one window");
    require(fast_attention_workspace_bytes(a)==size_t(4*4*32*258*4),"batch scratch extent");
    a.separate_caches=false;
    rejects([&]{(void)fast_attention_workspace_bytes(a);},"ring");
    a.separate_caches=true;a.queries=5;
    rejects([&]{(void)fast_attention_workspace_bytes(a);},"1..4");
    a.queries=0;
    rejects([&]{(void)fast_attention_workspace_bytes(a);},"query count");
    a.queries=1;
    rejects([&]{fast_attention_split_short(nullptr,static_cast<const float*>(nullptr),
        static_cast<const float*>(nullptr),nullptr,nullptr,nullptr,0,a);},"separate caches");
    rejects([&]{fast_attention_last_block(nullptr,static_cast<const float*>(nullptr),
        static_cast<const float*>(nullptr),nullptr,nullptr,nullptr,0,a,nullptr);},"separate caches");
    std::cout<<"PASS attention batch host validation\n";
}
float sample(size_t i) {
    uint64_t v=uint64_t(i)+0x9e3779b97f4a7c15ULL;
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
    v=(v^(v>>27))*0x94d049bb133111ebULL;v^=v>>31;
    return float(int(v&65535)-32768)/32768.f;
}
template<class S> S convert(float x) {return S(x);}
template<> __half convert(float x) {return __float2half_rn(x);}
template<class S> void batch_case(int batch,int kd,int vd,uint32_t capacity,bool ring,int splits) {
    FastAttention a;
    a.query_heads=4;a.kv_heads=2;a.key_dim=kd;a.value_dim=vd;
    a.queries=batch;a.capacity=capacity;a.window=ring?1024:0;a.ring=ring;
    a.splits=splits;a.separate_caches=true;
    // Padding and one common element stride exercise unequal K/V dimensions.
    const size_t stride=size_t(capacity)*a.kv_heads*std::max(kd,vd)+16;
    const size_t qstride=size_t(a.query_heads)*kd,ostride=size_t(a.query_heads)*vd;
    std::vector<S> k(size_t(batch)*stride),v(k.size());
    for(int session=0;session<batch;++session)for(size_t i=0;i<stride;++i) {
        k[size_t(session)*stride+i]=convert<S>(.07f*sample(i+session*1171)+.01f*session);
        v[size_t(session)*stride+i]=convert<S>(.3f*sample(i+session*2213)+.2f*session);
    }
    Device<S> dk(k.size()),dv(v.size());dk.put(k);dv.put(v);
    Device<float> dq(size_t(batch)*qstride),reference(size_t(batch)*ostride),output(size_t(batch)*ostride+32);
    Device<uint32_t> dp(batch);
    const size_t bytes=fast_attention_workspace_bytes(a);
    Device<unsigned char> scratch(bytes);
    Stream stream;
    for(int permutation=0;permutation<(batch==4?2:1);++permutation) {
        std::vector<float> q(size_t(batch)*qstride);
        std::vector<uint32_t> positions(batch);
        constexpr int shuffled[4]{2,0,3,1};
        for(int row=0;row<batch;++row) {
            const int session=permutation?shuffled[row]:batch-1-row;
            a.cache_row_offsets[row]=uint64_t(session)*stride;
            positions[row]=ring?capacity*3+7+session*43:capacity-1-session*19;
            for(size_t i=0;i<qstride;++i)q[size_t(row)*qstride+i]=.15f*sample(i+session*7919);
        }
        dq.put(q);dp.put(positions);
        auto single=a;single.queries=1;single.separate_caches=false;
        // Ignored offsets must not change legacy shared-cache/C1 behavior.
        for(auto& offset:single.cache_row_offsets)offset=UINT64_MAX;
        for(int row=0;row<batch;++row) {
            const size_t offset=a.cache_row_offsets[row];
            fast_attention(dq.p+size_t(row)*qstride,dk.p+offset,dv.p+offset,dp.p+row,
                reference.p+size_t(row)*ostride,scratch.p,bytes,single,stream.value);
        }
        const size_t count=size_t(batch)*ostride;
        std::vector<float> expected(count),actual(count);
        check(hipStreamSynchronize(stream.value));
        check(hipMemcpy(expected.data(),reference.p,count*4,hipMemcpyDeviceToHost));
        for(int prefetch:{0,4,8}) {
            check(hipMemset(output.p,0xcd,(count+32)*4));
            if(prefetch)fast_attention_v_prefetch(dq.p,dk.p,dv.p,dp.p,output.p+16,
                scratch.p,bytes,a,prefetch,stream.value);
            else fast_attention(dq.p,dk.p,dv.p,dp.p,output.p+16,scratch.p,bytes,a,stream.value);
            check(hipStreamSynchronize(stream.value));
            check(hipMemcpy(actual.data(),output.p+16,count*4,hipMemcpyDeviceToHost));
            for(size_t i=0;i<count;++i) {
                require(std::isfinite(expected[i]) && std::isfinite(actual[i]),"nonfinite batch output");
                require(std::memcmp(&expected[i],&actual[i],4)==0,"batch differs bitwise from sequential C1");
            }
            uint32_t guard[32];
            check(hipMemcpy(guard,output.p,64,hipMemcpyDeviceToHost));
            check(hipMemcpy(guard+16,output.p+16+count,64,hipMemcpyDeviceToHost));
            for(auto word:guard)require(word==0xcdcdcdcd,"attention batch output guard overwritten");
        }
    }
    std::cout<<"PASS attention batch="<<batch<<" storage="<<(std::is_same_v<S,float>?"F32":"F16")
        <<" kd="<<kd<<" vd="<<vd<<" ring="<<ring<<" splits="<<splits
        <<" reversed_rows=true bitwise=true prefetch=0,4,8\n";
}
template<class S> void cases(int batch) {
    batch_case<S>(batch,256,256,259,false,32);
    batch_case<S>(batch,512,512,1024,true,32);
    batch_case<S>(batch,512,256,259,false,32);
    batch_case<S>(batch,256,512,96,false,1);
}
} // namespace
int main(int argc,char** argv) {
    try {
        bool gpu=false;
        for(int i=1;i<argc;++i) {
            if(std::string(argv[i])=="--run-gpu")gpu=true;
            else throw std::invalid_argument("usage: attention_batch_test [--run-gpu]");
        }
        host_cases();
        if(!gpu){std::cout<<"GPU=NOT_RUN; use --run-gpu inside the shared GPU flock\n";return 0;}
        for(int batch:{2,4}) {cases<float>(batch);cases<__half>(batch);}
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
