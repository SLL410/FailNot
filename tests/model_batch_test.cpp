#include "g4/model.hpp"
#include "g4/tokenizer.hpp"
#include "g4/kernels.hpp"
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
constexpr size_t V=262144;
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class F>void rejects(F fn){bool rejected=false;try{fn();}catch(const std::exception&){rejected=true;}require(rejected,"expected preflight rejection");}
void compare(const std::vector<float>& expected,const float* actual,float& maximum){
    for(size_t i=0;i<V;++i){
        require(std::isfinite(expected[i]) && std::isfinite(actual[i]),"nonfinite logits");
        maximum=std::max(maximum,std::abs(expected[i]-actual[i]));
    }
}
void run(const g4::GgufReader& reader,uint32_t count,g4::KvFormat format,bool fast=false){
    g4::ModelOptions options;options.sessions=count;options.context=8;
    options.diagnostic_name="batch-serial-correctness";options.kv_format=format;
    options.fast_attention=fast;options.decode_graph=fast;options.local_attention_splits=32;
    g4::Model model(reader,options);
    std::vector<std::vector<uint32_t>> prefixes(count);
    std::vector<g4::DecodeInput> inputs;
    std::array<std::vector<std::vector<float>>,2> expected;
    std::array<std::vector<uint32_t>,2> expected_ids;
    for(int t=0;t<2;++t){expected[t].resize(count);expected_ids[t].resize(count);}
    // Reverse input order and mixed lengths detect accidental row/session coupling.
    for(uint32_t row=0;row<count;++row){
        const uint32_t session=count-1-row;
        prefixes[session]={2};
        for(uint32_t j=0;j<session;++j)prefixes[session].push_back(100+j);
        inputs.push_back({session,101+session});
        model.prefill(session,prefixes[session]);
        for(uint32_t t=0;t<2;++t){
            expected_ids[t][row]=model.step(session,inputs.back().token+t);
            expected[t][row]=model.logits();
        }
    }
    for(uint32_t session=0;session<count;++session){model.reset(session);model.prefill(session,prefixes[session]);}
    float maximum=0;
    bool same_ids=true;
    std::vector<float> logits;
    for(uint32_t t=0;t<2;++t){
        auto current=inputs;for(auto& input:current)input.token+=t;
        const auto ids=model.step_batch(current);logits=model.batch_logits();
        same_ids=same_ids && ids==expected_ids[t];
        require(logits.size()==count*V,"batch logits shape");
        for(uint32_t row=0;row<count;++row){
            compare(expected[t][row],logits.data()+row*V,maximum);
            require(model.position(inputs[row].session)==prefixes[inputs[row].session].size()+1+t,"batch position mismatch");
        }
    }
    // All invalid inputs must preserve completed diagnostics and every position.
    std::vector<uint32_t> positions(count);for(uint32_t s=0;s<count;++s)positions[s]=model.position(s);
    rejects([&]{model.step_batch({});});
    const std::array<g4::DecodeInput,5> oversized{};
    rejects([&]{model.step_batch(oversized);});
    const std::array<g4::DecodeInput,2> duplicate{{{0,2},{0,100}}};
    rejects([&]{model.step_batch(duplicate);});
    const std::array<g4::DecodeInput,1> invalid_session{{{count,2}}},invalid_token{{{0,uint32_t(V)}}};
    rejects([&]{model.step_batch(invalid_session);});rejects([&]{model.step_batch(invalid_token);});
    require(model.batch_logits()==logits,"preflight mutated batch diagnostics");
    for(uint32_t s=0;s<count;++s)require(model.position(s)==positions[s],"preflight mutated position");
    // Identical prefixes followed by distinct tokens expose shared-cache mistakes.
    for(uint32_t s=0;s<count;++s){
        model.reset(s);model.step(s,2);
        expected_ids[0][s]=model.step(s,100+s);expected[0][s]=model.logits();
    }
    for(uint32_t s=0;s<count;++s)model.reset(s);
    rejects([&]{model.batch_logits();});
    inputs.clear();for(uint32_t s=0;s<count;++s)inputs.push_back({s,2});
    auto first=model.step_batch(inputs);for(auto id:first)require(id==first[0],"same-prefix sessions disagree");
    for(uint32_t s=0;s<count;++s)inputs[s].token=100+s;
    const auto diverged=model.step_batch(inputs);const auto independent=model.batch_logits();
    same_ids=same_ids && diverged==expected_ids[0];
    for(uint32_t s=0;s<count;++s)compare(expected[0][s],independent.data()+s*V,maximum);
    model.reset(0);require(model.position(0)==0,"reset position");
    for(uint32_t s=1;s<count;++s)require(model.position(s)==2,"reset affected another session");
    // Exhaust one session, then reject the entire batch before any row executes.
    while(model.position(0)<options.context)model.step(0,2);
    inputs.clear();if(count>1)inputs.push_back({1,100});inputs.push_back({0,2});
    auto old=count>1?model.position(1):0;
    rejects([&]{model.step_batch(inputs);});
    require(model.position(0)==options.context && (count==1 || model.position(1)==old),"overflow mutated positions");
    std::vector<g4::GenerationRequest> requests;
    std::vector<g4::GenerationResult> serial;
    for(uint32_t row=0;row<count;++row){
        const auto session=count-1-row;
        const auto limit=count==1?3u:session+1;
        requests.push_back({session,prefixes[session],limit});
        serial.push_back(model.generate(session,prefixes[session],limit));
    }
    const auto generated=model.generate_batch(requests);
    for(size_t row=0;row<serial.size();++row){
        require(generated[row].tokens==serial[row].tokens &&
                generated[row].stopped_eos==serial[row].stopped_eos,"batched generation changed successors");
        require(model.position(requests[row].session)==
                requests[row].prompt.size()+generated[row].tokens.size()-1,"batched generation position");
    }
    std::cout<<"batch C="<<count<<" kv="<<(format==g4::KvFormat::f32?"f32":"f16")
             <<" max_abs="<<maximum<<" threshold=0.001 "<<" ids_equal="<<same_ids<<" "<<(maximum<=1e-3f && same_ids?"PASS":"FAIL")<<std::endl;
    require(same_ids,"batch successor mismatch");
    require(maximum<=1e-3f,"batch logits exceed original 1e-3 threshold");
}
void tool_response_stop(const g4::GgufReader& reader,g4::KvFormat format,bool fast){
    g4::Tokenizer tokenizer(reader);
    const auto chat=tokenizer.encode_chat_user("Use the lookup tool to get the weather in Seoul.");
    std::vector<uint32_t> tool_prompt(chat.begin(),chat.end());
    const auto call=tokenizer.encode("call:lookup{}",false);
    tool_prompt.push_back(48);
    tool_prompt.insert(tool_prompt.end(),call.begin(),call.end());
    tool_prompt.push_back(49);
    const std::array<uint32_t,2> peer_prompt{2,100};
    g4::ModelOptions options;
    options.sessions=2;
    options.context=64;
    options.kv_format=format;
    options.decode_graph=fast;
    options.fast_attention=fast;
    options.diagnostic_name="batch-tool-response-stop";
    g4::Model model(reader,options);
    const auto peer=model.generate(1,peer_prompt,4);
    const std::array<g4::GenerationRequest,2> requests{{{1,peer_prompt,4},{0,tool_prompt,4}}};
    const auto results=model.generate_batch(requests);
    require(results[1].tokens==std::vector<uint32_t>{50} && results[1].stopped_eos,
            "tool-response token must stop the tool session");
    require(model.position(0)==tool_prompt.size(),"stopped token entered the tool session cache");
    require(results[0].tokens==peer.tokens && results[0].tokens.size()==4 && !results[0].stopped_eos,
            "peer generation changed after the tool session stopped");
    require(model.position(1)==peer_prompt.size()+3,"peer cache position after tool stop");
    std::cout<<"mixed_batch_tool_response_stop PASS\n";
}
void dump_failure(const g4::GgufReader& reader,g4::KvFormat format){
#ifdef _WIN32
    auto root=std::filesystem::temp_directory_path()/("g4-batch-failure-"+std::to_string(_getpid()));
#else
    auto root=std::filesystem::temp_directory_path()/("g4-batch-failure-"+std::to_string(getpid()));
#endif
    require(std::filesystem::create_directory(root),"dump fixture exists");
    struct Cleanup {std::filesystem::path p;~Cleanup(){std::error_code ec;std::filesystem::remove_all(p,ec);}} cleanup{root};
    g4::ModelOptions o;o.sessions=1;o.context=2;o.kv_format=format;
    o.diagnostic_name="batch-dump-failure";o.dump_dir=root.string();
    g4::Model model(reader,o);std::array<g4::DecodeInput,1> input{{{0,2}}};
    {std::ofstream blocker(root/"token_0");blocker<<"block dump directory";}
    rejects([&]{model.step_batch(input);});
    require(model.position(0)==0,"failed batch committed position");
    rejects([&]{model.step_batch(input);});rejects([&]{model.step(0,2);});
    rejects([&]{model.batch_logits();});rejects([&]{model.logits();});
    std::filesystem::remove(root/"token_0");model.reset(0);
    const auto result=model.step_batch(input);
    require(result.size()==1 && model.position(0)==1,"batch reset recovery");
    require(std::filesystem::file_size(root/"token_0"/"raw_logits.f32")==V*4,"batch dump missing");
    require(model.batch_logits()==model.logits(),"batch1 diagnostic mismatch");
    std::cout<<"batch1_dump_failure_reset PASS\n";
}
}
int main(int argc,char** argv){try{
    if(argc<2){std::cout<<"real_model_batch NOT_RUN (checkpoint required)\n";return 77;}
    g4::GgufReader reader(argv[1]);
    if(argc<3 || std::string(argv[2])!="--gpu"){(void)g4::inspect_model(reader);std::cout<<"real_model_batch NOT_RUN (--gpu required)\n";return 0;}
    const auto format=argc>3 && std::string(argv[3])=="--f32"?g4::KvFormat::f32:g4::KvFormat::f16;
    const bool fast=argc>5 && std::string(argv[5])=="--fast";
    if(fast)g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4);
    else if(argc>5 && std::string(argv[5])=="--wave32")g4::gpu::set_linear_backend(g4::gpu::LinearBackend::wave32);
    if(argc>4){
        const auto count=uint32_t(std::stoul(argv[4]));
        run(reader,count,format,fast);
        if(count==2)tool_response_stop(reader,format,fast);
    }else {
        for(uint32_t count:{1u,2u,4u})run(reader,count,format);
        tool_response_stop(reader,format,false);
        dump_failure(reader,format);
    }
    std::cout<<"real_model_batch PASS; performance=NOT_RUN\n";return 0;
}catch(const std::exception& e){std::cerr<<"model_batch FAIL: "<<e.what()<<'\n';return 1;}}
