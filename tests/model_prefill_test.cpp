#include "g4/model.hpp"
#include "g4/blas.hpp"
#include "g4/prefill_kernels.hpp"
#include "g4/fast_attention.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class F>void rejects(F fn){bool caught=false;try{fn();}catch(const std::exception&){caught=true;}require(caught,"expected rejection");}
uint64_t align256(uint64_t n){return (n+255)/256*256;}
uint64_t prefill_lane_aliased(uint64_t attention_bytes, unsigned rows=128){
    auto sz=[&](uint64_t n){return align256(n*rows*4);};
    // Persistent lane state (carried across layer phases).
    uint64_t persistent=sz(2816)+sz(2816)+sz(128)+sz(8)+sz(8)+sz(1)+sz(1)+align256(uint64_t(rows)*768*4);
    // Phase 1: Q, K, V, Att + max(attention workspace, Q4Blas workspace).
    const uint64_t phase1=sz(8192)+sz(2048)+sz(2048)+sz(8192)+
        std::max(align256(attention_bytes),uint64_t(g4::gpu::Q4Blas::workspace_bytes));
    // Phase 2B: tmp, dense, moe + max(exgu+exdown, exdown+exact).
    const uint64_t phase2=sz(2816)+sz(2816)+sz(2816)+sz(8ull*1408)+sz(8ull*2816);
    return persistent+std::max(phase1,phase2);
}
void inspection(const g4::GgufReader& r){
    g4::ModelOptions o;
    require(o.prefill_backend==g4::PrefillBackend::sequential && o.prefill_chunk==128,"default prefill API");
    const auto serial=g4::inspect_model(r,o);
    o.prefill_backend=g4::PrefillBackend::rocblas;
    const auto chunk=g4::inspect_model(r,o);
    require(chunk.kv_bytes-serial.kv_bytes==uint64_t(o.sessions)*127*25*8*256*4,"local ring growth");
    require(chunk.weight_bytes==serial.weight_bytes,"weights changed");
    g4::gpu::PrefillAttention a;a.query_heads=16;a.kv_heads=2;a.key_dim=a.value_dim=512;
    a.N=128;a.start_position=o.context-128;a.kv_end=a.capacity=o.context;a.max_splits=64;
    const auto attention=g4::gpu::attention_prefill_workspace_bytes(a);
    require(attention==uint64_t(128)*16*64*514*4,"exact attention workspace");
    const uint64_t probability_bytes=uint64_t(o.context)*16*sizeof(float);
    require(chunk.workspace_bytes-serial.workspace_bytes==prefill_lane_aliased(probability_bytes),"FP16 prefill workspace accounting");
    g4::require_memory(chunk,chunk.total_bytes());
    rejects([&]{g4::require_memory(chunk,chunk.total_bytes()-1);});
    for(auto n:{0u,129u,UINT32_MAX}){o.prefill_chunk=n;rejects([&]{g4::inspect_model(r,o);});}
    o.prefill_chunk=1;auto one=g4::inspect_model(r,o);
    require(one.kv_bytes==serial.kv_bytes,"chunk1 ring capacity");
    require(one.workspace_bytes<chunk.workspace_bytes,"single-row workspace charged a full chunk");
    o.prefill_chunk=128;o.fast_attention=true;
    const auto fast=g4::inspect_model(r,o);
    o.prefill_backend=g4::PrefillBackend::sequential;
    const auto fast_serial=g4::inspect_model(r,o);
    const auto tail=g4::gpu::fast_attention_workspace_bytes(2,16,512,o.context);
    require(tail>0 && fast.workspace_bytes-fast_serial.workspace_bytes>=prefill_lane_aliased(tail),
        "fast attention omitted short final chunk workspace");
    o.fast_attention=false;
    o.prefill_backend=static_cast<g4::PrefillBackend>(99);rejects([&]{g4::inspect_model(r,o);});
    o.prefill_backend=g4::PrefillBackend::rocblas;o.prefill_chunk=128;
    o.kv_format=g4::KvFormat::f32;rejects([&]{g4::inspect_model(r,o);});
    o.diagnostic_name="prefill-f32-memory";auto fp32=g4::inspect_model(r,o);
    require(fp32.kv_bytes==2*chunk.kv_bytes &&
        fp32.workspace_bytes-serial.workspace_bytes==prefill_lane_aliased(attention),
        "FP32 diagnostic accounting");
    // A short context clamps both cache capacities rather than charging a full ring.
    o.context=32;o.sessions=1;const auto short_chunk=g4::inspect_model(r,o);
    o.prefill_backend=g4::PrefillBackend::sequential;const auto short_serial=g4::inspect_model(r,o);
    require(short_chunk.kv_bytes==short_serial.kv_bytes,"short ring clamp");
    std::cout<<"prefill_memory_preflight PASS aliased_f16_lane="<<prefill_lane_aliased(probability_bytes)
             <<" attention_bytes="<<attention<<" blas_bytes="<<g4::gpu::Q4Blas::workspace_bytes<<std::endl;
}
float difference(const std::vector<float>& expected,const std::vector<float>& actual){
    require(expected.size()==actual.size(),"diagnostic shape");float maximum=0;
    for(size_t i=0;i<expected.size();++i){
        require(std::isfinite(expected[i]) && std::isfinite(actual[i]),"nonfinite output");
        maximum=std::max(maximum,std::abs(expected[i]-actual[i]));
    }
    return maximum;
}
size_t combined_failures(const std::vector<float>& expected,const std::vector<float>& actual){
    require(expected.size()==actual.size(),"diagnostic shape");size_t failures=0;
    for(size_t i=0;i<expected.size();++i)
        failures+=!std::isfinite(actual[i]) || std::abs(expected[i]-actual[i])>0.001f+0.001f*std::abs(expected[i]);
    return failures;
}
bool numerical(const g4::GgufReader& r,g4::KvFormat format,uint32_t length,uint32_t chunk){
    g4::ModelOptions o;o.context=length+4;o.sessions=1;o.kv_format=format;
    o.diagnostic_name="native-prefill-correctness";o.prefill_backend=g4::PrefillBackend::rocblas;o.prefill_chunk=chunk;
    g4::Model model(r,o);
    std::vector<uint32_t> prompt(length);prompt[0]=2;
    for(uint32_t i=1;i<length;++i)prompt[i]=100+i%7;
    // step always uses the preserved serial kernels, including in a rocBLAS profile.
    uint32_t expected=0;for(auto token:prompt)expected=model.step(0,token);
    const auto logits=model.logits(),hidden=model.final_hidden();
    const auto continuation=model.step(0,109);const auto next_logits=model.logits();
    model.reset(0);const auto actual=model.prefill(0,prompt);
    const auto logit_error=difference(logits,model.logits());
    const auto hidden_error=difference(hidden,model.final_hidden());
    require(model.position(0)==length,"chunk position commit");
    const auto saved=model.logits();
    const std::array<uint32_t,2> invalid{100,262144};
    rejects([&]{model.prefill(0,invalid);});rejects([&]{model.prefill(0,{});});
    rejects([&]{model.prefill(1,prompt);});
    require(model.position(0)==length && model.logits()==saved,"preflight changed state");
    const auto actual_next=model.step(0,109);
    const auto next_error=difference(next_logits,model.logits());
    model.reset(0);
    // An incremental append uses absolute positions even before host commit.
    const auto split=std::max(1u,length/2);
    model.prefill(0,std::span(prompt).first(split));
    if(split<length)model.prefill(0,std::span(prompt).subspan(split));
    const auto append_error=difference(logits,model.logits());
    // Report the original independent-reference tolerance as a separate diagnostic.
    // The stricter absolute-only test below retains its existing pass/fail rule.
    const auto append_combined_failures=combined_failures(logits,model.logits());
    const bool passed=logit_error<=1e-3f && hidden_error<=1e-3f && next_error<=1e-3f && append_error<=1e-3f && expected==actual && continuation==actual_next;
    std::cout<<"native_prefill N="<<length<<" chunk="<<chunk<<" kv="<<(format==g4::KvFormat::f32?"f32":"f16")
             <<" logits_max_abs="<<logit_error<<" hidden_max_abs="<<hidden_error
             <<" decode_max_abs="<<next_error<<" append_max_abs="<<append_error
             <<" append_original_combined_failed="<<append_combined_failures
             <<" ids_equal="<<(expected==actual && continuation==actual_next)
             <<" threshold=0.001 "<<(passed?"PASS":"FAIL")<<std::endl;
    return passed;
}
std::vector<float> tensor(const std::filesystem::path& p){
    const auto bytes=std::filesystem::file_size(p);require(bytes%4==0,"dump shape");
    std::vector<float> result(bytes/4);std::ifstream file(p,std::ios::binary);
    file.read(reinterpret_cast<char*>(result.data()),bytes);require(bool(file),"dump read");return result;
}
bool causal_and_failure(const g4::GgufReader& r,g4::KvFormat format){
#ifdef _WIN32
    const auto root=std::filesystem::temp_directory_path()/("g4-native-prefill-"+std::to_string(_getpid()));
#else
    const auto root=std::filesystem::temp_directory_path()/("g4-native-prefill-"+std::to_string(getpid()));
#endif
    require(std::filesystem::create_directory(root),"dump fixture exists");
    struct Cleanup {std::filesystem::path p;~Cleanup(){std::error_code ec;std::filesystem::remove_all(p,ec);}} cleanup{root};
    g4::ModelOptions o;o.sessions=1;o.context=4;o.diagnostic_name="prefill-causal-dump";
    o.kv_format=format;o.prefill_backend=g4::PrefillBackend::rocblas;o.dump_dir=(root/"dump").string();
    g4::Model model(r,o);model.step(0,2);
    std::filesystem::rename(root/"dump",root/"serial");model.reset(0);
    const std::array<uint32_t,2> prompt{2,100};model.prefill(0,prompt);
    float maximum=0;
    // Token zero's every layer must be unaffected by the later chunk token.
    for(int l=0;l<30;++l)for(auto kind:{"key","value","query","attention","layer"}){
        auto name=std::string(kind)+(std::string(kind)=="layer"?"_":"_layer_")+std::to_string(l)+".f32";
        maximum=std::max(maximum,difference(tensor(root/"serial"/"token_0"/name),tensor(root/"dump"/"token_0"/name)));
    }
    require(!std::filesystem::exists(root/"dump"/"token_0"/"raw_logits.f32"),"intermediate head computed");
    require(std::filesystem::file_size(root/"dump"/"token_1"/"raw_logits.f32")==262144*4,"final head missing");
    model.reset(0);std::filesystem::remove_all(root/"dump");std::filesystem::create_directory(root/"dump");
    {std::ofstream blocker(root/"dump"/"token_1");blocker<<"failure fixture";}
    rejects([&]{model.prefill(0,prompt);});require(model.position(0)==0,"failed execution committed position");
    rejects([&]{model.step(0,2);});rejects([&]{model.prefill(0,prompt);});rejects([&]{model.logits();});
    std::filesystem::remove(root/"dump"/"token_1");model.reset(0);model.prefill(0,prompt);
    require(model.position(0)==2,"reset recovery");
    std::cout<<"native_prefill_causality_dump_failure_reset max_abs="<<maximum<<" threshold=0.001 "<<(maximum<=1e-3f?"PASS":"FAIL")<<std::endl;
    return maximum<=1e-3f;
}
}
int main(int argc,char** argv){try{
    if(argc<2){std::cout<<"real_model_prefill NOT_RUN (checkpoint required)\n";return 77;}
    g4::GgufReader reader(argv[1]);inspection(reader);
    bool gpu=false,extended=false,ring=false,dump=false;uint32_t length=2,chunk=128;
    auto format=g4::KvFormat::f16;
    for(int i=2;i<argc;++i){const std::string arg=argv[i];
        if(arg=="--gpu")gpu=true;else if(arg=="--f32")format=g4::KvFormat::f32;
        else if(arg=="--extended")extended=true;else if(arg=="--ring")ring=true;else if(arg=="--dump")dump=true;
        else if(arg=="--tokens" && i+1<argc)length=uint32_t(std::stoul(argv[++i]));
        else if(arg=="--chunk" && i+1<argc)chunk=uint32_t(std::stoul(argv[++i]));
        else throw std::invalid_argument("unknown test argument");
    }
    if(!gpu){std::cout<<"real_model_prefill NOT_RUN (--gpu required); performance=NOT_RUN\n";return 0;}
    require(length>0 && length<=2048 && chunk>=1 && chunk<=128,"bounded test extent");
    bool passed=numerical(reader,format,length,chunk);
    if(extended)for(auto n:{32u,129u})passed=numerical(reader,format,n,chunk) && passed;
    if(ring)passed=numerical(reader,format,1153,128) && passed;
    if(dump)passed=causal_and_failure(reader,format) && passed;
    std::cout<<"real_model_prefill "<<(passed?"PASS":"FAIL")<<"; long_context_quality=NOT_RUN; performance=NOT_RUN\n";
    return passed?0:1;
}catch(const std::exception& e){std::cerr<<"model_prefill FAIL: "<<e.what()<<'\n';return 1;}}
