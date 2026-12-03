#include "g4/model.hpp"
#include "g4/ggml_prefill.hpp"
#include "g4/blas_attention.hpp"
#include "g4/kernels.hpp"
#include "g4/tokenizer.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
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
void require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
template<class F>void rejects(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}require(rejected,"expected rejection");}
g4::ModelOptions options(unsigned chunk,g4::KvFormat format=g4::KvFormat::f16){
    g4::ModelOptions o;o.context=10008;o.sessions=1;o.diagnostic_name="prefill-chunk-ab";
    o.kv_format=format;o.prefill_backend=g4::PrefillBackend::ggml;o.prefill_chunk=chunk;
    o.prefill_passes=3;o.decode_graph=true;o.fast_attention=true;o.tiled_prefill_attention=true;
    o.local_attention_splits=32;return o;
}
void inspection(const g4::GgufReader& reader){
    auto o=options(512);const auto a=g4::inspect_model(reader,o);
    o.prefill_chunk=1024;const auto b=g4::inspect_model(reader,o);
    require(a.weight_bytes==b.weight_bytes,"weight plan changed");
    require(b.kv_bytes==a.kv_bytes,"query-subtile ring capacity");
    const uint64_t expected_growth =
        (2816ull + 2816 + 128 + 8 + 8 + 1 + 1 + 768 + 8192 + 2048 + 2048 + 8192) * 512 * 4;
    require(b.workspace_bytes-a.workspace_bytes==expected_growth,"workspace growth");
    g4::require_memory(b,b.total_bytes());rejects([&]{g4::require_memory(b,b.total_bytes()-1);});
    for(auto n:{0u,1025u,2048u,UINT32_MAX}){o.prefill_chunk=n;rejects([&]{g4::inspect_model(reader,o);});}
    o.prefill_backend=g4::PrefillBackend::wmma;o.prefill_chunk=1025;rejects([&]{g4::inspect_model(reader,o);});
    o.prefill_backend=g4::PrefillBackend::rocblas;o.prefill_chunk=129;rejects([&]{g4::inspect_model(reader,o);});
    o=options(1024);o.kv_format=g4::KvFormat::f32;const auto f32=g4::inspect_model(reader,o);
    require(f32.kv_bytes==2*b.kv_bytes&&f32.workspace_bytes>=b.workspace_bytes,"FP16/FP32 admission");
    o=options(1024);o.context=257;const auto short_plan=g4::inspect_model(reader,o);
    o.prefill_chunk=512;const auto short_base=g4::inspect_model(reader,o);
    require(short_plan.kv_bytes==short_base.kv_bytes&&short_plan.workspace_bytes==short_base.workspace_bytes,"short context clamp");
    std::cout<<"{\"kind\":\"inspection\",\"status\":\"PASS\",\"weight_bytes\":"<<a.weight_bytes
        <<",\"kv_512\":"<<a.kv_bytes<<",\"kv_1024\":"<<b.kv_bytes
        <<",\"workspace_512\":"<<a.workspace_bytes<<",\"workspace_1024\":"<<b.workspace_bytes<<"}\n"<<std::flush;
}
std::vector<uint32_t> prompt(const g4::Tokenizer& t,unsigned n){
    auto ids=t.encode("Independent session 1. ");
    auto body=t.encode("The morning light falls across the quiet library. A reader opens a book and considers how rivers connect distant towns. Clear notes preserve observations for another day. ",false);
    require(!body.empty()&&ids.size()<n,"token fixture");
    while(ids.size()<n){auto count=std::min<size_t>(body.size(),n-ids.size());ids.insert(ids.end(),body.begin(),body.begin()+count);}
    return {ids.begin(),ids.end()};
}
struct State {std::vector<float> logits,hidden,next;uint32_t token{},continuation{};};
template<class M>State forward(M& m,const std::vector<uint32_t>& p,bool split=false){
    m.reset(0);State s;
    if(split){m.prefill(0,std::span(p).first(1025));s.token=m.prefill(0,std::span(p).subspan(1025));}
    else s.token=m.prefill(0,p);
    require(m.position(0)==p.size(),"position commit");s.logits=m.logits();s.hidden=m.final_hidden();
    const auto saved=s.logits;const auto pos=m.position(0);
    const std::array<uint32_t,2> invalid{100,262144};
    rejects([&]{m.prefill(0,invalid);});rejects([&]{m.prefill(0,{});});rejects([&]{m.prefill(1,p);});
    std::vector<uint32_t> overflow(10009,100);rejects([&]{m.prefill(0,overflow);});
    require(m.position(0)==pos&&m.logits()==saved,"preflight changed completed state");
    s.continuation=m.step(0,109);s.next=m.logits();return s;
}
struct Error {double maximum=0,l2=0;size_t different=0;};
Error compare(const std::vector<float>& a,const std::vector<float>& b){
    require(a.size()==b.size(),"output extent");Error e;double sum=0,ref=0;
    for(size_t i=0;i<a.size();++i){require(std::isfinite(a[i])&&std::isfinite(b[i]),"nonfinite model output");
        double d=double(a[i])-b[i];e.maximum=std::max(e.maximum,std::abs(d));sum+=d*d;ref+=double(a[i])*a[i];
        e.different+=std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);
    }
    e.l2=std::sqrt(sum/std::max(ref,1e-30));require(e.maximum<=.001,"existing absolute numerical gate failed");return e;
}
void check_states(const State& a,const State& b,unsigned n,bool split,g4::KvFormat format){
    const auto logits=compare(a.logits,b.logits),hidden=compare(a.hidden,b.hidden),next=compare(a.next,b.next);
    require(a.token==b.token&&a.continuation==b.continuation,"greedy or decode continuation differs");
    std::cout<<"{\"kind\":\"numeric\",\"tokens\":"<<n<<",\"split\":"<<(split?"true":"false")
      <<",\"kv\":\""<<(format==g4::KvFormat::f16?"f16":"f32")<<"\",\"max_logits\":"<<logits.maximum
      <<",\"max_hidden\":"<<hidden.maximum<<",\"max_decode\":"<<next.maximum
      <<",\"logits_different\":"<<logits.different<<",\"relative_l2\":"<<logits.l2<<",\"status\":\"PASS\"}\n"<<std::flush;
}
void numeric(const g4::GgufReader& reader,const g4::Tokenizer& tokenizer){
    const auto p4097=prompt(tokenizer,4097),p10000=prompt(tokenizer,10000);
    std::array<State,3> base;
    {g4::Model m(reader,options(512));base[0]=forward(m,p4097);base[1]=forward(m,p10000);base[2]=forward(m,p4097,true);}
    {g4::Model m(reader,options(1024));check_states(base[0],forward(m,p4097),4097,false,g4::KvFormat::f16);
      check_states(base[1],forward(m,p10000),10000,false,g4::KvFormat::f16);
      check_states(base[2],forward(m,p4097,true),4097,true,g4::KvFormat::f16);}
    {g4::Model m(reader,options(512,g4::KvFormat::f32));base[0]=forward(m,p4097);}
    {g4::Model m(reader,options(1024,g4::KvFormat::f32));check_states(base[0],forward(m,p4097),4097,false,g4::KvFormat::f32);}
}
void failure(const g4::GgufReader& reader){
#ifdef _WIN32
    const auto path=std::filesystem::temp_directory_path()/("g4-chunk-failure-"+std::to_string(_getpid()));
#else
    const auto path=std::filesystem::temp_directory_path()/("g4-chunk-failure-"+std::to_string(getpid()));
#endif
    require(!std::filesystem::exists(path),"failure fixture exists");
    struct Cleanup{std::filesystem::path p;~Cleanup(){std::error_code e;std::filesystem::remove_all(p,e);}}cleanup{path};
    {std::ofstream f(path);f<<"blocker";}
    auto o=options(1024);o.dump_dir=path.string();g4::Model m(reader,o);
    std::vector<uint32_t> p(1024,100);p[0]=2;rejects([&]{m.prefill(0,p);});
    require(m.position(0)==0,"failed chunk committed");rejects([&]{m.step(0,2);});rejects([&]{m.prefill(0,p);});rejects([&]{m.logits();});
    std::filesystem::remove(path);m.reset(0);const std::array<uint32_t,1> one{2};m.prefill(0,one);
    require(m.position(0)==1,"failed chunk reset recovery");
    std::cout<<"{\"kind\":\"failure_reset\",\"status\":\"PASS\"}\n"<<std::flush;
}
}
int main(int argc,char** argv){try{
    std::cout<<std::setprecision(12);if(argc<2)return 77;g4::GgufReader reader(argv[1]);inspection(reader);
    if(argc==2){std::cout<<"GPU=NOT_RUN\n";return 0;}
    require(argc==3&&std::string(argv[2])=="--gpu","usage: prefill_chunk_model_test MODEL [--gpu]");
    g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4);g4::Tokenizer tokenizer(reader);
    numeric(reader,tokenizer);failure(reader);std::cout<<"ALL_NUMERIC_GATES=PASS\n"<<std::flush;
    return 0;
}catch(const std::exception& e){std::cerr<<"prefill_chunk_model_test FAIL: "<<e.what()<<'\n';return 1;}}
