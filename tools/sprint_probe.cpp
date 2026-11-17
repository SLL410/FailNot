#include "g4/model.hpp"
#include "g4/kernels.hpp"
#include <chrono>
#include <iostream>
#include <vector>

int main(int argc,char** argv){try{
    if(argc<2)return 2;
    const uint32_t p=argc>2?std::stoul(argv[2]):512,g=argc>3?std::stoul(argv[3]):32;
    g4::GgufReader r(argv[1]);g4::ModelOptions o;
    o.sessions=argc>8?std::stoul(argv[8]):1;o.context=std::max(32768u,p+g+1);o.diagnostic_name="sprint-profile";
    o.parallel_ffn=argc>7 && std::string(argv[7])=="parallel";o.local_attention_splits=32;
    if(argc>9)o.global_attention_splits=std::stoi(argv[9]);
    if(argc>10)o.local_attention_splits=std::stoi(argv[10]);
    o.decode_graph=true;o.fast_attention=true;o.prefill_backend=g4::PrefillBackend::rocblas;
    if(argc>4 && std::string(argv[4])=="wmma"){o.prefill_backend=g4::PrefillBackend::wmma;o.prefill_chunk=512;}
    if(argc>5 && std::string(argv[5])=="f32")o.kv_format=g4::KvFormat::f32;
    g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4);
    g4::Model model(r,o);std::vector<uint32_t> prompt(p);prompt[0]=2;
    for(uint32_t i=1;i<p;++i)prompt[i]=100+i%7;
    std::vector<g4::DecodeInput> batch;
    auto begin=std::chrono::steady_clock::now();
    for(uint32_t session=0;session<o.sessions;++session){prompt.back()=100+session;batch.push_back({session,model.prefill(session,prompt)});}
    auto token=batch[0].token;
    auto after=std::chrono::steady_clock::now();auto initial=model.step_batch(batch);
    for(uint32_t s=0;s<o.sessions;++s)batch[s].token=initial[s];
    auto decode=std::chrono::steady_clock::now();
    const auto epoch_seconds=[] { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    const double decode_start_unix=epoch_seconds();
    if(argc>6 && std::string(argv[6])=="gpu-loop")token=model.decode_fixed(0,token,g).back();
    else {
      auto window_start=decode;uint32_t window_steps=0;
      for(uint32_t i=0;i<g;++i){
        auto result=model.step_batch(batch);for(uint32_t s=0;s<o.sessions;++s)batch[s].token=result[s];token=result[0];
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
    std::cout.precision(17);
    std::cout<<"{\"prefill_tokens_s\":"<<p*o.sessions/std::chrono::duration<double>(after-begin).count()
        <<",\"decode_tokens_s\":"<<g*o.sessions/std::chrono::duration<double>(end-decode).count()
        <<",\"prompt\":"<<p<<",\"generated\":"<<g<<",\"last_id\":"<<token
        <<",\"concurrency\":"<<o.sessions<<",\"decode_start_unix\":"<<decode_start_unix
        <<",\"global_attention_splits\":"<<o.global_attention_splits<<",\"local_attention_splits\":"<<o.local_attention_splits
        <<",\"fixture\":\"synthetic_integer_pattern\",\"untimed_decode_warmup_steps\":1"
        <<",\"scope\":\"single_diagnostic_not_acceptance\"}\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
