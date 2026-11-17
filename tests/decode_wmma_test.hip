#include "g4/decode_wmma.hpp"
#include "g4/fast_linear.hpp"
#include "g4/fast_misc.hpp"
#include "g4/gguf.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace g4::gpu;
void check(hipError_t e) {if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));}
void require(bool b,const char* s) {if (!b) throw std::runtime_error(s);}
struct Device {
    void* p=nullptr;explicit Device(size_t bytes) {check(hipMalloc(&p,bytes));}
    ~Device() {if (p) (void)hipFree(p);}
    template<class T> T* as() const {return static_cast<T*>(p);}
};
__global__ void gelu(const float* x,float* y,int hidden) {
    const int i=blockIdx.x*256+threadIdx.x,b=blockIdx.y;
    if (i<hidden) {
        const float a=x[size_t(b)*hidden*2+i];
        y[size_t(b)*hidden+i]=0.5f*a*(1+tanhf(0.7978845608028654f*
            (a+0.044715f*a*a*a)))*x[size_t(b)*hidden*2+hidden+i];
    }
}
__global__ void scales(const float* x,const float* s,const int32_t* ids,float* y,int rows) {
    const int i=blockIdx.x*256+threadIdx.x,b=blockIdx.y;
    if (i<rows) y[size_t(b)*rows+i]=x[size_t(b)*rows+i]*s[ids[b]];
}
// General-row test oracle for tails; model-shaped tests call the actual
// fast_scale_reduce_experts implementation from src/fast_misc.hip.
__global__ void reduce_scaled_rows(const float* x,const float* scales,const int32_t* ids,
                                   const float* route,float* y,int rows,int experts) {
    #pragma clang fp contract(off)
    const int row=blockIdx.x*256+threadIdx.x;
    if(row>=rows)return;
    float sum=0.f;
    #pragma unroll
    for(int e=0;e<8;++e) {
        const int id=ids[e];
        const float scaled=id>=0 && id<experts?x[size_t(e)*rows+row]*scales[id]:NAN;
        sum=__builtin_fmaf(route[e],scaled,sum);
    }
    y[row]=sum;
}
struct Shape {int rows,cols,experts,selected;bool gate;};
struct Fixture {
    Shape s;
    std::vector<unsigned char> w;
    std::vector<float> x,scale;
    std::vector<int32_t> ids;
    Device weights,input,device_scale,device_ids,intermediate,baseline,candidate;
    hipStream_t stream=nullptr;
    explicit Fixture(Shape shape):s(shape),w(size_t(s.experts)*s.rows*(s.gate?2:1)*(s.cols/32)*18),
        x(size_t(s.gate?1:s.selected)*s.cols),scale(s.experts),ids(s.selected),
        weights(w.size()),input(x.size()*4),device_scale(scale.size()*4),device_ids(ids.size()*4),
        intermediate(size_t(s.selected)*s.rows*(s.gate?2:1)*4),baseline(size_t(s.selected)*s.rows*4),
        candidate((size_t(s.selected)*s.rows+16)*4) {
        check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        std::mt19937 gen(1937+s.rows+s.cols);
        std::uniform_real_distribution<float> val(-1.f,1.f);
        for (size_t b=0;b<w.size();b+=18) {
            const __half h=__float2half(val(gen)*.031f);uint16_t bits;std::memcpy(&bits,&h,2);
            w[b]=bits&255;w[b+1]=bits>>8;
            for (int i=0;i<16;++i)w[b+2+i]=gen()&255;
        }
        for (auto& v:x) v=val(gen);
        for (auto& v:scale) v=.5f+std::fabs(val(gen));
        for (int i=0;i<s.selected;++i) ids[i]=(i*17+3)%s.experts;
        check(hipMemcpy(weights.p,w.data(),w.size(),hipMemcpyHostToDevice));
        check(hipMemcpy(input.p,x.data(),x.size()*4,hipMemcpyHostToDevice));
        check(hipMemcpy(device_scale.p,scale.data(),scale.size()*4,hipMemcpyHostToDevice));
        check(hipMemcpy(device_ids.p,ids.data(),ids.size()*4,hipMemcpyHostToDevice));
        check(hipMemset(candidate.p,0xcd,(size_t(s.selected)*s.rows+16)*4));
    }
    ~Fixture() {if(stream){(void)hipStreamSynchronize(stream);(void)hipStreamDestroy(stream);}}
    void reference() {
        fast_q4_matvec_variant(weights.p,input.as<float>(),intermediate.as<float>(),s.rows*(s.gate?2:1),
            s.cols,s.selected,device_ids.as<int32_t>(),s.experts,s.gate?0:s.cols,1,
            s.gate?FastQ4Variant::packed4:FastQ4Variant::rows4,stream);
        if (s.gate) gelu<<<dim3((s.rows+255)/256,s.selected),256,0,stream>>>(
            intermediate.as<float>(),baseline.as<float>(),s.rows);
        else scales<<<dim3((s.rows+255)/256,s.selected),256,0,stream>>>(
            intermediate.as<float>(),device_scale.as<float>(),device_ids.as<int32_t>(),baseline.as<float>(),s.rows);
        check(hipGetLastError());
    }
    void fused() {
        if (s.gate) decode_q4_expert_gate_up(weights.p,input.as<float>(),device_ids.as<int32_t>(),
            candidate.as<float>(),s.experts,s.selected,s.rows,s.cols,stream);
        else decode_q4_expert_down_scaled(weights.p,input.as<float>(),device_ids.as<int32_t>(),
            device_scale.as<float>(),candidate.as<float>(),s.experts,s.selected,s.rows,s.cols,stream);
    }
    double verify() {
        reference();fused();check(hipStreamSynchronize(stream));
        const size_t n=size_t(s.selected)*s.rows;
        std::vector<float> a(n),b(n);
        check(hipMemcpy(a.data(),baseline.p,n*4,hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(),candidate.p,n*4,hipMemcpyDeviceToHost));
        double maxerr=0;
        for (size_t i=0;i<n;++i) {
            require(std::isfinite(a[i]) && std::isfinite(b[i]),"nonfinite finite-input output");
            maxerr=std::max(maxerr,std::fabs(double(a[i])-b[i]));
        }
        require(maxerr<=1e-3,"fused expert numerical gate failed");
        uint32_t guard[16];check(hipMemcpy(guard,candidate.as<float>()+n,64,hipMemcpyDeviceToHost));
        for (auto v:guard) require(v==0xcdcdcdcd,"output guard overwritten");
        std::cout<<"PASS "<<(s.gate?"gate_up_gelu":"down_scale")<<" rows="<<s.rows<<" cols="<<s.cols
                 <<" selected="<<s.selected<<" max_abs="<<maxerr<<'\n';
        return maxerr;
    }
    void invalid_id() {
        int32_t invalid=-1;check(hipMemcpy(device_ids.p,&invalid,4,hipMemcpyHostToDevice));
        fused();check(hipStreamSynchronize(stream));std::vector<float> y(s.rows);
        check(hipMemcpy(y.data(),candidate.p,y.size()*4,hipMemcpyDeviceToHost));
        for (float v:y) require(std::isnan(v),"invalid expert ID not rejected");
        check(hipMemcpy(device_ids.p,ids.data(),ids.size()*4,hipMemcpyHostToDevice));
    }
};
void batch_argument_cases() {
    alignas(4) unsigned char w[36]{};
    float x=0.f,scale=1.f,route=1.f,out=0.f;
    int32_t id=0;
    auto rejects=[](auto fn) {
        bool rejected=false;
        try {fn();} catch(const std::invalid_argument&) {rejected=true;}
        require(rejected,"expert batch outside 1..4 was accepted");
    };
    for(int batch:{-1,0,5}) {
        rejects([&]{decode_q4_expert_gate_up_batch(w,&x,&id,&out,1,1,1,32,batch);});
        rejects([&]{decode_q4_expert_down_reduce_batch(w,&x,&id,&scale,&route,&out,1,1,32,4,batch);});
    }
    std::cout<<"PASS expert batch argument bounds (host-only)\n";
}
void batch_case(Shape s,int batch,int tile=4) {
    require(s.gate || s.selected==8,"down batch requires eight selections");
    Fixture f(s);
    const size_t input_stride=size_t(s.gate?1:s.selected)*s.cols;
    const size_t output_stride=size_t(s.gate?s.selected:1)*s.rows;
    const size_t count=size_t(batch)*output_stride;
    std::vector<float> x(size_t(batch)*input_stride),route(size_t(batch)*s.selected);
    std::vector<int32_t> ids(size_t(batch)*s.selected);
    constexpr float probabilities[8]{0.f,-.75f,.25f,.75f,-.5f,.33f,.77f,-.85f};
    for(int token=0;token<batch;++token) {
        for(size_t i=0;i<input_stride;++i)
            x[size_t(token)*input_stride+i]=f.x[i]*(1.f+.125f*token)+.0625f*token;
        for(int e=0;e<s.selected;++e) {
            ids[size_t(token)*s.selected+e]=(token*19+e*17+3)%s.experts;
            route[size_t(token)*s.selected+e]=probabilities[(e+token)%8]*(1.f+.0625f*token);
        }
    }
    for(int e=0;e<s.experts;++e)f.scale[e]=(e&1?-1.f:1.f)*(.5f+.03125f*e);
    Device input(x.size()*4),device_ids(ids.size()*4),device_route(route.size()*4),
        baseline(count*4),candidate((count+32)*4);
    auto* output=candidate.as<float>()+16;
    check(hipMemcpy(input.p,x.data(),x.size()*4,hipMemcpyHostToDevice));
    check(hipMemcpy(device_ids.p,ids.data(),ids.size()*4,hipMemcpyHostToDevice));
    check(hipMemcpy(device_route.p,route.data(),route.size()*4,hipMemcpyHostToDevice));
    check(hipMemcpy(f.device_scale.p,f.scale.data(),f.scale.size()*4,hipMemcpyHostToDevice));
    check(hipMemset(candidate.p,0xcd,(count+32)*4));
    auto reference=[&] {
        for(int token=0;token<batch;++token) {
            const auto* xx=input.as<float>()+size_t(token)*input_stride;
            const auto* ii=device_ids.as<int32_t>()+size_t(token)*s.selected;
            auto* yy=baseline.as<float>()+size_t(token)*output_stride;
            if(s.gate)decode_q4_expert_gate_up(f.weights.p,xx,ii,yy,
                s.experts,s.selected,s.rows,s.cols,f.stream);
            else decode_q4_expert_down_reduce(f.weights.p,xx,ii,f.device_scale.as<float>(),
                device_route.as<float>()+size_t(token)*8,yy,s.experts,s.rows,s.cols,tile,f.stream);
        }
    };
    auto fused=[&] {
        if(s.gate)decode_q4_expert_gate_up_batch(f.weights.p,input.as<float>(),device_ids.as<int32_t>(),
            output,s.experts,s.selected,s.rows,s.cols,batch,f.stream);
        else decode_q4_expert_down_reduce_batch(f.weights.p,input.as<float>(),device_ids.as<int32_t>(),
            f.device_scale.as<float>(),device_route.as<float>(),output,s.experts,s.rows,s.cols,tile,batch,f.stream);
    };
    auto compare=[&](int bad_token=-1,int bad_slot=-1) {
        reference();fused();check(hipStreamSynchronize(f.stream));
        std::vector<float> a(count),b(count);
        check(hipMemcpy(a.data(),baseline.p,count*4,hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(),output,count*4,hipMemcpyDeviceToHost));
        for(size_t i=0;i<count;++i) {
            const bool invalid=bad_token>=0 && i/output_stride==size_t(bad_token) &&
                (!s.gate || (i%output_stride)/s.rows==size_t(bad_slot));
            if(invalid)require(std::isnan(a[i]) && std::isnan(b[i]),"batch invalid ID did not produce NaN");
            else {
                require(std::isfinite(a[i]) && std::isfinite(b[i]),"batch contaminated a valid selection/session");
                require(std::memcmp(&a[i],&b[i],4)==0,"batch differs bitwise from per-session C1");
            }
        }
        uint32_t guard[32];
        check(hipMemcpy(guard,candidate.p,64,hipMemcpyDeviceToHost));
        check(hipMemcpy(guard+16,output+count,64,hipMemcpyDeviceToHost));
        for(auto v:guard)require(v==0xcdcdcdcd,"batch output guard overwritten");
    };
    compare();
    if(s.gate && batch==2){
        auto shared=ids;
        for(int i=0;i<s.selected;++i)shared[s.selected+i]=shared[s.selected-1-i];
        check(hipMemcpy(device_ids.p,shared.data(),shared.size()*4,hipMemcpyHostToDevice));
        compare();
        std::fill(shared.begin(),shared.end(),0);
        check(hipMemcpy(device_ids.p,shared.data(),shared.size()*4,hipMemcpyHostToDevice));
        compare();
        check(hipMemcpy(device_ids.p,ids.data(),ids.size()*4,hipMemcpyHostToDevice));
    }
    for(int edge=0;edge<2;++edge) {
        const int token=edge?batch-1:0,slot=edge?s.selected-1:0;
        const int32_t bad=edge?-1:s.experts;
        check(hipMemcpy(device_ids.as<int32_t>()+size_t(token)*s.selected+slot,&bad,4,hipMemcpyHostToDevice));
        compare(token,slot);
        check(hipMemcpy(device_ids.p,ids.data(),ids.size()*4,hipMemcpyHostToDevice));
    }
    std::cout<<"PASS "<<(s.gate?"gate_up_batch":"down_reduce_batch")<<" batch="<<batch
        <<" rows="<<s.rows<<" cols="<<s.cols<<" selected="<<s.selected<<" tile="<<(s.gate?0:tile)
        <<" bitwise=true distinct_sessions=true invalid_ids=true guards=true"<<std::endl;
}
void batch_cases(bool gate_only,bool down_only,int tile) {
    require(tile==2 || tile==4 || tile==8,"rows-per-cta must be 2,4,8");
    for(int batch:{1,2,3,4}) {
        if(!down_only)batch_case({35,96,11,3,true},batch);
        if(!gate_only)for(int tail_tile:{2,4,8})batch_case({35,96,11,8,false},batch,tail_tile);
    }
    for(int batch:{2,4}) {
        if(!down_only)batch_case({704,2816,128,8,true},batch);
        if(!gate_only)batch_case({2816,704,128,8,false},batch,tile);
    }
}
struct Graph {
    hipGraph_t graph=nullptr;hipGraphExec_t exec=nullptr;
    ~Graph() {if(exec)(void)hipGraphExecDestroy(exec);if(graph)(void)hipGraphDestroy(graph);}
};
template<class Fn> float timed(Fn fn,hipStream_t stream,int iterations) {
    Graph g;check(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));fn();
    check(hipStreamEndCapture(stream,&g.graph));check(hipGraphInstantiate(&g.exec,g.graph,nullptr,nullptr,0));
    for (int i=0;i<3;++i)check(hipGraphLaunch(g.exec,stream));
    hipEvent_t a,b;check(hipEventCreate(&a));check(hipEventCreate(&b));check(hipEventRecord(a,stream));
    for (int i=0;i<iterations;++i)check(hipGraphLaunch(g.exec,stream));
    check(hipEventRecord(b,stream));check(hipEventSynchronize(b));float ms=0;check(hipEventElapsedTime(&ms,a,b));
    check(hipEventDestroy(a));check(hipEventDestroy(b));return ms/iterations;
}
float median(std::array<float,5> a){std::sort(a.begin(),a.end());return a[2];}
void benchmark(Fixture& f,double error) {
    std::array<float,5>a{},b{};
    for (int i=0;i<5;++i) {
        auto ref=[&]{a[i]=timed([&]{f.reference();},f.stream,64);};
        auto cand=[&]{b[i]=timed([&]{f.fused();},f.stream,64);};
        if (i&1){cand();ref();}else{ref();cand();}
    }
    std::cout<<"{\"evidence\":\"synthetic_C1_graph\",\"candidate\":\""
             <<(f.s.gate?"gate_up_gelu":"down_scale")<<"\",\"reference_ms\":"<<median(a)
             <<",\"fused_ms\":"<<median(b)<<",\"speedup\":"<<median(a)/median(b)
             <<",\"max_abs\":"<<error<<",\"trials\":5,\"iterations\":64,\"samples_ms\":[";
    for (int i=0;i<5;++i){if(i)std::cout<<',';std::cout<<b[i];}
    std::cout<<"],\"model_gate\":\"NOT_RUN\",\"decode_200\":\"NOT_RUN\"}\n";
}
void vector_case(int rows,int cols,bool expert,bool routed) {
    // Keep the fixture allocation/output extent exact; its gate flag controls
    // shared versus per-selection X. Only the first rows are used as weights.
    Fixture f({rows,cols,expert?128:1,expert?8:1,!routed});
    for (size_t i=0;i<f.w.size();i+=18) {
        uint16_t bits=(uint16_t(f.w[i])|(uint16_t(f.w[i+1])<<8))&uint16_t(0xfff8);
        f.w[i]=bits&255;f.w[i+1]=bits>>8;
    }
    check(hipMemcpy(f.weights.p,f.w.data(),f.w.size(),hipMemcpyHostToDevice));
    Device status(4);check(hipMemset(status.p,0,4));
    auto reference=[&]{fast_q4_matvec_variant(f.weights.p,f.input.as<float>(),f.baseline.as<float>(),
        rows,cols,f.s.selected,expert?f.device_ids.as<int32_t>():nullptr,f.s.experts,routed?cols:0,1,
        expert&&routed?FastQ4Variant::rows4:FastQ4Variant::packed4,f.stream);};
    auto candidate=[&]{decode_q4_wmma_vector(f.weights.p,f.input.as<float>(),f.candidate.as<float>(),
        rows,cols,f.s.selected,expert?f.device_ids.as<int32_t>():nullptr,f.s.experts,routed?cols:0,
        status.as<uint32_t>(),f.stream);};
    reference();candidate();check(hipStreamSynchronize(f.stream));
    uint32_t flags=~0u;check(hipMemcpy(&flags,status.p,4,hipMemcpyDeviceToHost));
    require(flags==0,"WMMA vector status failed");
    const size_t count=size_t(rows)*f.s.selected;
    std::vector<float>a(count),b(count);
    check(hipMemcpy(a.data(),f.baseline.p,count*4,hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(),f.candidate.p,count*4,hipMemcpyDeviceToHost));
    double error=0,error2=0,ref2=0;
    for (size_t i=0;i<count;++i) {
        require(std::isfinite(b[i]),"nonfinite WMMA vector output");
        const double d=double(a[i])-b[i];error=std::max(error,std::fabs(d));error2+=d*d;ref2+=double(a[i])*a[i];
    }
    const double rel=std::sqrt(error2/std::max(ref2,1e-30));
    require(error<=1e-3 && rel<=8e-6,"WMMA vector numerical gate failed");
    std::array<float,5>base{},cand{};
    for (int i=0;i<5;++i) {
        auto ra=[&]{base[i]=timed(reference,f.stream,32);};
        auto rb=[&]{cand[i]=timed(candidate,f.stream,32);};
        if(i&1){rb();ra();}else{ra();rb();}
    }
    std::cout<<"{\"evidence\":\"synthetic_C1_graph\",\"candidate\":\"wmma_vector\",\"rows\":"<<rows
        <<",\"cols\":"<<cols<<",\"selected\":"<<f.s.selected<<",\"routed\":"<<(routed?"true":"false")
        <<",\"baseline_ms\":"<<median(base)<<",\"wmma_ms\":"<<median(cand)
        <<",\"speedup\":"<<median(base)/median(cand)<<",\"max_abs\":"<<error<<",\"relative_l2\":"<<rel
        <<",\"trials\":5,\"model_gate\":\"NOT_RUN\",\"decode_200\":\"NOT_RUN\"}"<<std::endl;
}
template<class T> std::vector<T> read_values(const std::filesystem::path& path,size_t count) {
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    require(bool(file),"cannot open captured routing file");
    require(file.tellg()==std::streamoff(count*sizeof(T)),"captured routing extent mismatch");
    std::vector<T> values(count);file.seekg(0);file.read(reinterpret_cast<char*>(values.data()),count*sizeof(T));
    require(bool(file),"cannot read captured routing file");return values;
}
template<class Fn> float timed_sequence(Fn fn,hipStream_t stream) {
    // Many nodes in one graph avoid measuring host submission gaps as kernel
    // gains. Both paths receive the same 64 consecutive dependent operations.
    Graph graph;check(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
    for(int i=0;i<64;++i)fn();
    check(hipStreamEndCapture(stream,&graph.graph));
    check(hipGraphInstantiate(&graph.exec,graph.graph,nullptr,nullptr,0));
    check(hipGraphLaunch(graph.exec,stream));check(hipStreamSynchronize(stream));
    hipEvent_t a,b;check(hipEventCreate(&a));check(hipEventCreate(&b));
    check(hipEventRecord(a,stream));
    for(int i=0;i<4;++i)check(hipGraphLaunch(graph.exec,stream));
    check(hipEventRecord(b,stream));check(hipEventSynchronize(b));
    float ms=0;check(hipEventElapsedTime(&ms,a,b));
    check(hipEventDestroy(a));check(hipEventDestroy(b));return ms/256;
}
void down_reduce_case(int rows,int cols,int tile,bool bench,const g4::GgufReader* checkpoint,
                      const std::filesystem::path& routing_dir,int layer) {
    Fixture f({rows,cols,128,8,false});
    std::vector<float> route{.21f,.17f,.15f,.13f,.11f,.09f,.08f,.06f};
    bool actual=false;
    if(checkpoint) {
        require(rows==2816 && cols==704,"checkpoint down shape mismatch");
        const auto prefix="blk."+std::to_string(layer)+".ffn_down_exps";
        const auto w=checkpoint->tensor_data(prefix+".weight");
        const auto s=checkpoint->tensor_data(prefix+".scale");
        require(w.size()==f.w.size() && s.size()==f.scale.size()*4,"checkpoint tensor extent mismatch");
        check(hipMemcpy(f.weights.p,w.data(),w.size(),hipMemcpyHostToDevice));
        std::memcpy(f.scale.data(),s.data(),s.size());
        f.ids=read_values<int32_t>(routing_dir/("router_ids_layer_"+std::to_string(layer)+".i32"),8);
        route=read_values<float>(routing_dir/("router_weights_layer_"+std::to_string(layer)+".f32"),8);
        for(auto id:f.ids)require(id>=0 && id<128,"captured expert ID outside checkpoint");
        actual=true;
    }
    check(hipMemcpy(f.device_scale.p,f.scale.data(),f.scale.size()*4,hipMemcpyHostToDevice));
    check(hipMemcpy(f.device_ids.p,f.ids.data(),f.ids.size()*4,hipMemcpyHostToDevice));
    Device route_device(32);check(hipMemcpy(route_device.p,route.data(),32,hipMemcpyHostToDevice));
    auto reference=[&]{
        fast_q4_matvec_variant(f.weights.p,f.input.as<float>(),f.intermediate.as<float>(),rows,cols,
            8,f.device_ids.as<int32_t>(),128,cols,1,FastQ4Variant::rows4,f.stream);
        if(rows==2816)fast_scale_reduce_experts(f.intermediate.as<float>(),f.device_ids.as<int32_t>(),
            f.device_scale.as<float>(),route_device.as<float>(),f.baseline.as<float>(),1,128,f.stream);
        else {
            reduce_scaled_rows<<<(rows+255)/256,256,0,f.stream>>>(f.intermediate.as<float>(),
                f.device_scale.as<float>(),f.device_ids.as<int32_t>(),route_device.as<float>(),
                f.baseline.as<float>(),rows,128);check(hipGetLastError());
        }
    };
    auto fused=[&]{decode_q4_expert_down_reduce(f.weights.p,f.input.as<float>(),f.device_ids.as<int32_t>(),
        f.device_scale.as<float>(),route_device.as<float>(),f.candidate.as<float>(),128,rows,cols,tile,f.stream);};
    auto compare=[&](bool exceptional=false){
        reference();fused();check(hipStreamSynchronize(f.stream));
        std::vector<float>a(rows),b(rows);
        check(hipMemcpy(a.data(),f.baseline.p,rows*4,hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(),f.candidate.p,rows*4,hipMemcpyDeviceToHost));
        size_t mismatches=0;
        for(int i=0;i<rows;++i) {
            if(exceptional && std::isnan(a[i]) && std::isnan(b[i]))continue;
            if(std::memcmp(&a[i],&b[i],4)) {
                if(!mismatches)std::cerr<<"first mismatch row="<<i<<" baseline="<<std::hexfloat<<a[i]
                    <<" fused="<<b[i]<<std::defaultfloat<<'\n';
                ++mismatches;
            }
        }
        require(mismatches==0,"fused down scale/reduce bitwise gate failed");
        uint32_t guard[16];check(hipMemcpy(guard,f.candidate.as<float>()+rows,64,hipMemcpyDeviceToHost));
        for(auto v:guard)require(v==0xcdcdcdcd,"fused down output tail overwritten");
    };
    compare();
    std::cout<<"PASS down_reduce rows="<<rows<<" cols="<<cols<<" tile="<<tile
        <<" bitwise=true checkpoint_weights_scales_routing="<<(actual?"true":"false")
        <<" layer="<<layer<<" activation=synthetic"<<std::endl;
    if(bench) {
        std::array<float,5>a{},b{};
        for(int trial=0;trial<5;++trial) {
            auto ra=[&]{a[trial]=timed_sequence(reference,f.stream);};
            auto rb=[&]{b[trial]=timed_sequence(fused,f.stream);};
            if(trial&1){rb();ra();}else{ra();rb();}
        }
        std::cout<<std::setprecision(10)<<"{\"candidate\":\"down_scale_route_sum\",\"rows_per_cta\":"<<tile
            <<",\"rows\":"<<rows<<",\"cols\":"<<cols<<",\"bitwise\":true,\"actual_weights_scales_routing\":"
            <<(actual?"true":"false")<<",\"layer\":"<<layer<<",\"activation\":\"synthetic\",\"trials\":5"
            <<",\"iterations_per_trial\":256,\"baseline_ms\":"<<median(a)<<",\"fused_ms\":"<<median(b)
            <<",\"speedup\":"<<median(a)/median(b)<<",\"baseline_samples_ms\":[";
        for(int i=0;i<5;++i){if(i)std::cout<<',';std::cout<<a[i];}
        std::cout<<"],\"fused_samples_ms\":[";
        for(int i=0;i<5;++i){if(i)std::cout<<',';std::cout<<b[i];}
        std::cout<<"],\"model_gate\":\"NOT_RUN\",\"decode_200\":\"NOT_RUN\"}"<<std::endl;
    }
    if(!actual) {
        // Repeated selections, zeros, signed scales and cancellation stress the
        // exact expert ordering and the standalone scale rounding boundary.
        std::fill(f.ids.begin(),f.ids.end(),3);
        for(size_t i=0;i<f.scale.size();++i)f.scale[i]=(i&1)?-0.73f:1.071f;
        route={0.f,-.75f,.25f,.75f,-.5f,.33f,.77f,-.85f};
        check(hipMemcpy(f.device_ids.p,f.ids.data(),32,hipMemcpyHostToDevice));
        check(hipMemcpy(f.device_scale.p,f.scale.data(),f.scale.size()*4,hipMemcpyHostToDevice));
        check(hipMemcpy(route_device.p,route.data(),32,hipMemcpyHostToDevice));
        compare();
        for(int invalid_slot:{0,7}) {
            const int32_t bad=invalid_slot?-1:128;
            check(hipMemcpy(f.device_ids.as<int32_t>()+invalid_slot,&bad,4,hipMemcpyHostToDevice));
            compare(true);
            check(hipMemcpy(f.device_ids.p,f.ids.data(),32,hipMemcpyHostToDevice));
        }
        std::cout<<"PASS down_reduce duplicate IDs, signed/canceling route, invalid IDs tile="<<tile<<std::endl;
    }
}
} // namespace
int main(int argc,char** argv) {
    try {
        bool gpu=false,bench=false,wmma=false,gate_only=false,down_reduce=false,all_layers=false,batch_only=false;
        int tile=4,layer=0;
        std::string checkpoint_path,routing_dir;
        for (int i=1;i<argc;++i) {
            const std::string arg=argv[i];
            if(arg=="--run-gpu")gpu=true;else if(arg=="--bench")bench=true;
            else if(arg=="--wmma")wmma=true;
            else if(arg=="--gate-only")gate_only=true;
            else if(arg=="--down-reduce")down_reduce=true;
            else if(arg=="--batch-only")batch_only=true;
            else if(arg=="--all-layers")all_layers=true;
            else if(arg=="--rows-per-cta" && i+1<argc)tile=std::stoi(argv[++i]);
            else if(arg=="--checkpoint" && i+1<argc)checkpoint_path=argv[++i];
            else if(arg=="--routing-dir" && i+1<argc)routing_dir=argv[++i];
            else if(arg=="--layer" && i+1<argc)layer=std::stoi(argv[++i]);
            else throw std::invalid_argument("usage: decode_wmma_test [--run-gpu] [--bench] [--batch-only]");
        }
        batch_argument_cases();
        if(!gpu){std::cout<<"GPU=NOT_RUN; use --run-gpu inside the shared GPU flock\n";return 0;}
        if(batch_only) {batch_cases(gate_only && !down_reduce,down_reduce,tile);return 0;}
        if(down_reduce) {
            require(tile==2 || tile==4 || tile==8,"rows-per-cta must be 2,4,8");
            for(int rows:{1,3,5,35})down_reduce_case(rows,96,tile,false,nullptr,{},0);
            if(checkpoint_path.empty())down_reduce_case(2816,704,tile,bench,nullptr,{},0);
            else {
                require(!routing_dir.empty() && layer>=0 && layer<30,"checkpoint requires routing-dir and layer 0..29");
                g4::GgufReader checkpoint(checkpoint_path);
                if(all_layers)for(int l=0;l<30;++l)down_reduce_case(2816,704,tile,bench,&checkpoint,routing_dir,l);
                else down_reduce_case(2816,704,tile,bench,&checkpoint,routing_dir,layer);
            }
            batch_cases(false,true,tile);
            return 0;
        }
        if(wmma) {
            vector_case(33,64,false,false);
            vector_case(1408,2816,true,false);
            vector_case(2816,704,true,true);
            vector_case(4096,2816,false,false);
            vector_case(2816,8192,false,false);
            return 0;
        }
        for(auto s:{Shape{17,32,4,3,true},Shape{35,96,4,3,true},Shape{17,32,4,3,false},
                    Shape{35,96,4,3,false},Shape{704,2816,128,8,true},Shape{2816,704,128,8,false}}) {
            if(gate_only && !s.gate)continue;
            Fixture f(s);const double error=f.verify();f.invalid_id();
            if(bench && s.experts==128)benchmark(f,error);
        }
        batch_cases(gate_only,false,tile);
        return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
