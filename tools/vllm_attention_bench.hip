#include "g4/fast_attention.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T>struct Buffer{
    T* p=nullptr;
    explicit Buffer(size_t n){check(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Buffer(){if(p)(void)hipFree(p);}
    void put(const std::vector<T>& v){check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
};
struct Kernel{
    hipModule_t module=nullptr;hipFunction_t function=nullptr;
    unsigned threads=0,shared=0,x=0,y=0,z=0;
    Kernel(const std::string& root,std::istream& config){
        std::string name;config>>name>>threads>>shared>>x>>y>>z;
        if(!config || !threads || !x || !y || !z)throw std::runtime_error("invalid AOT launch config");
        check(hipModuleLoad(&module,(root+"/"+name+".hsaco").c_str()));
        check(hipModuleGetFunction(&function,module,name.c_str()));
    }
    ~Kernel(){if(module)(void)hipModuleUnload(module);}
    void launch(void** args,hipStream_t stream){check(hipModuleLaunchKernel(function,x,y,z,threads,1,1,shared,stream,args,nullptr));}
};
float value(size_t i){uint32_t v=uint32_t(i)*747796405u+2891336453u;v=((v>>((v>>28)+4))^v)*277803737u;v=(v>>22)^v;return float(int(v%20001)-10000)/8192.f;}
}
int main(int argc,char** argv){try{
    if(argc!=2)throw std::invalid_argument("usage: vllm_attention_bench AOT_DIRECTORY");
    constexpr int batch=2,capacity=32768,heads=16,kvheads=2,dim=512,segments=128;
    const size_t qcount=size_t(batch)*heads*dim,kcount=size_t(batch)*capacity*kvheads*dim;
    std::vector<float> hostq(qcount);for(size_t i=0;i<qcount;++i)hostq[i]=value(i);
    std::vector<__half> hostkv(kcount);for(size_t i=0;i<kcount;++i)hostkv[i]=__float2half_rn(value(i+qcount));
    Buffer<float> q(qcount),out(qcount),ref(qcount),partial(size_t(batch)*heads*segments*dim),maxima(batch*heads*segments),sums(batch*heads*segments);
    Buffer<__half> k(kcount),v(kcount);q.put(hostq);k.put(hostkv);
    for(auto& item:hostkv)item=__float2half_rn(-__half2float(item)*.73f);v.put(hostkv);
    std::vector<int32_t> hosttable(batch*capacity/16);for(size_t i=0;i<hosttable.size();++i)hosttable[i]=i;
    Buffer<int32_t> table(hosttable.size()),lengths(batch),starts(batch+1);
    table.put(hosttable);starts.put({0,1,2});
    Buffer<uint32_t> positions(batch);
    g4::gpu::FastAttention a;a.queries=batch;a.query_heads=heads;a.kv_heads=kvheads;a.key_dim=a.value_dim=dim;
    a.capacity=capacity;a.position_upper_bound=capacity;a.separate_caches=true;a.cache_row_offsets[1]=size_t(capacity)*kvheads*dim;a.splits=32;
    const auto bytes=g4::gpu::fast_attention_workspace_bytes(a);Buffer<unsigned char> scratch(bytes);
    std::ifstream config(std::string(argv[1])+"/launch_config.txt");Kernel attention(argv[1],config),merge(argv[1],config);
    std::ifstream precision_file(std::string(argv[1])+"/precision.txt");std::string precision;
    if(!(precision_file>>precision) || (precision!="ieee" && precision!="bf16x6" && precision!="f16x2_compensated"))
        throw std::runtime_error("missing AOT precision provenance");
    hipStream_t stream;check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    void* global=nullptr;void* profile=nullptr;
    void* args[]={&out.p,&q.p,&k.p,&v.p,&table.p,&lengths.p,&starts.p,&partial.p,&maxima.p,&sums.p,&global,&profile};
    void* merge_args[]={&out.p,&partial.p,&maxima.p,&sums.p,&lengths.p,&starts.p,&global,&profile};
    auto launch=[&](bool upstream){if(upstream){attention.launch(args,stream);merge.launch(merge_args,stream);}else g4::gpu::fast_attention(q.p,k.p,v.p,positions.p,ref.p,scratch.p,bytes,a,stream);};
    for(int position:{12003,19007}){
        positions.put({uint32_t(position),uint32_t(position-37)});lengths.put({position+1,position-36});
        launch(false);launch(true);check(hipStreamSynchronize(stream));
        std::vector<float> expected(qcount),actual(qcount);check(hipMemcpy(expected.data(),ref.p,qcount*4,hipMemcpyDeviceToHost));check(hipMemcpy(actual.data(),out.p,qcount*4,hipMemcpyDeviceToHost));
        double maximum=0;size_t failures=0;
        for(size_t i=0;i<qcount;++i){const double err=std::abs(double(actual[i])-expected[i]);maximum=std::max(maximum,err);failures+=!std::isfinite(actual[i]) || err>1e-3+1e-3*std::abs(expected[i]);}
        std::cout<<"correctness position="<<position<<" max_abs="<<maximum<<" failures="<<failures<<'\n'<<std::flush;
        if(failures)throw std::runtime_error("AOT attention numerical gate failed");
        for(int i=0;i<20;++i){launch(false);launch(true);}
        hipEvent_t start,stop;check(hipEventCreate(&start));check(hipEventCreate(&stop));
        for(bool upstream:{false,true}){
            std::array<float,5> samples{};
            for(float& ms:samples){check(hipEventRecord(start,stream));for(int i=0;i<16;++i)launch(upstream);check(hipEventRecord(stop,stream));check(hipEventSynchronize(stop));check(hipEventElapsedTime(&ms,start,stop));ms/=16;}
            std::sort(samples.begin(),samples.end());std::cout<<"position="<<position<<" upstream="<<upstream<<" median_ms="<<samples[2]<<" trials=5 input_precision="<<(upstream?precision:"native_fp32")<<" model_speed_claim=false\n"<<std::flush;
        }
        check(hipEventDestroy(start));check(hipEventDestroy(stop));
    }
    check(hipStreamDestroy(stream));return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
