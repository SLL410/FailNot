#include "g4/model.hpp"
#include "g4/kernels.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
uint32_t number(const char* text) {
    const std::string_view value(text);
    uint32_t result{};
    const auto [end, error] = std::from_chars(value.data(), value.data()+value.size(), result);
    if(error != std::errc{} || end != value.data()+value.size())
        throw std::invalid_argument("invalid unsigned integer: "+std::string(value));
    return result;
}
}

int main(int argc,char** argv){try{
    if(argc<2)return 2;
    const uint32_t p=argc>2?number(argv[2]):512,g=argc>3?number(argv[3]):32;
    const bool gpu_loop=argc>6 && std::string(argv[6])=="gpu-loop";
    g4::ModelOptions o;
    o.sessions=argc>8?number(argv[8]):1;
    if(!p || !g || uint64_t(p)+g+1>200000 || !o.sessions || o.sessions>4)
        throw std::invalid_argument("positive prompt/decode counts fitting 200000 tokens and 1..4 sessions required");
    if(gpu_loop && o.sessions!=1)
        throw std::invalid_argument("gpu-loop requires exactly one session");
    o.context=std::max(32768u,p+g+1);o.diagnostic_name="sprint-profile";
    o.parallel_ffn=argc>7 && std::string(argv[7])=="parallel";o.local_attention_splits=32;
    const auto splits=[](const char* value){
        const auto n=number(value);
        if(n<2 || n>128)throw std::invalid_argument("attention splits must be in 2..128");
        return int(n);
    };
    if(argc>9)o.global_attention_splits=splits(argv[9]);
    if(argc>10)o.local_attention_splits=splits(argv[10]);
    o.decode_graph=true;o.fast_attention=true;o.prefill_backend=g4::PrefillBackend::rocblas;
    if(argc>4 && std::string(argv[4])=="wmma"){o.prefill_backend=g4::PrefillBackend::wmma;o.prefill_chunk=512;}
    if(argc>5 && std::string(argv[5])=="f32")o.kv_format=g4::KvFormat::f32;
    g4::GgufReader r(argv[1]);
    g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4);
    g4::Model model(r,o);std::vector<uint32_t> prompt(p);prompt[0]=2;
    for(uint32_t i=1;i<p;++i)prompt[i]=100+i%7;
    std::vector<g4::DecodeInput> batch;
    auto begin=std::chrono::steady_clock::now();
    for(uint32_t session=0;session<o.sessions;++session){
        prompt.back()=100+session;batch.push_back({session,model.prefill(session,prompt)});
        if(model.position(session)!=p)throw std::runtime_error("prefill position mismatch");
    }
    auto token=batch[0].token;
    // Prefill already selected the untimed prime. Consume it exactly once in the timed loop.
    auto after=std::chrono::steady_clock::now();
    auto decode=std::chrono::steady_clock::now();
    const auto epoch_seconds=[] { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    const double decode_start_unix=epoch_seconds();
    uint32_t completed_steps=0;
    if(gpu_loop){
      const auto result=model.decode_fixed(0,batch[0].token,g);
      if(result.size()!=g)throw std::runtime_error("fixed decode result count mismatch");
      completed_steps=uint32_t(result.size());token=result.back();
    }
    else {
      auto window_start=decode;uint32_t window_steps=0;
      for(uint32_t i=0;i<g;++i){
        auto result=model.step_batch(batch);
        if(result.size()!=batch.size())throw std::runtime_error("batch result count mismatch");
        for(uint32_t s=0;s<o.sessions;++s)batch[s].token=result[s];
        token=result[0];
        ++completed_steps;
        if(++window_steps==1000 || i+1==g){
          const auto now=std::chrono::steady_clock::now();
          std::cerr.precision(17);
          std::cerr<<"{\"kind\":\"decode_window\",\"completed_steps\":"<<i+1
            <<",\"end_unix\":"<<epoch_seconds()<<",\"seconds\":"<<std::chrono::duration<double>(now-window_start).count()
            <<",\"tokens\":"<<window_steps*o.sessions<<"}\n";
          window_start=now;window_steps=0;
        }
      }
    }
    auto end=std::chrono::steady_clock::now();
    for(uint32_t session=0;session<o.sessions;++session)
        if(model.position(session)!=p+completed_steps)throw std::runtime_error("decode position mismatch");
    const uint64_t timed_tokens=uint64_t(completed_steps)*o.sessions;
    std::cout.precision(17);
    std::cout<<"{\"prefill_tokens_s\":"<<p*o.sessions/std::chrono::duration<double>(after-begin).count()
        <<",\"decode_tokens_s\":"<<timed_tokens/std::chrono::duration<double>(end-decode).count()
        <<",\"prompt\":"<<p<<",\"generated\":"<<completed_steps<<",\"last_id\":"<<token
        <<",\"requested_decode_steps_per_session\":"<<g
        <<",\"actual_timed_decode_tokens\":"<<timed_tokens
        <<",\"generated_per_session_including_prime\":"<<completed_steps+1
        <<",\"concurrency\":"<<o.sessions<<",\"decode_start_unix\":"<<decode_start_unix
        <<",\"global_attention_splits\":"<<o.global_attention_splits<<",\"local_attention_splits\":"<<o.local_attention_splits
        <<",\"fixture\":\"synthetic_integer_pattern\",\"untimed_decode_warmup_steps\":0"
        <<",\"prime_tokens_per_session\":1,\"prime_in_decode_count\":false,\"eos_suppressed\":true"
        <<",\"decode_execution\":\""<<(gpu_loop?"gpu-loop":"host-loop")<<"\""
        <<",\"decode_completion_scope\":\""<<(gpu_loop?"single_readback_after_all_steps":"host_readback_per_batch")<<"\""
        <<",\"scope\":\"single_diagnostic_not_acceptance\"}\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
