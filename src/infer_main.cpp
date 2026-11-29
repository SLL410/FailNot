#include "g4/model.hpp"
#include "g4/tokenizer.hpp"
#include "g4/kernels.hpp"
#include <hip/hip_runtime.h>
#include <memory>
#include <fstream>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
uint32_t number(const std::string& s){uint32_t n=0;auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),n);if(e!=std::errc{} || p!=s.data()+s.size())throw std::invalid_argument("invalid integer: "+s);return n;}
uint64_t number64(const std::string& s){uint64_t n=0;auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),n);if(e!=std::errc{} || p!=s.data()+s.size())throw std::invalid_argument("invalid uint64: "+s);return n;}
float real_number(const std::string& s){char* end=nullptr;const float v=std::strtof(s.c_str(),&end);if(!end || end!=s.c_str()+s.size())throw std::invalid_argument("invalid float: "+s);return v;}
std::string json_string(const std::string& s){
    std::string out="\"";const char* hex="0123456789abcdef";
    for(unsigned char c:s){if(c=='"' || c=='\\'){out+='\\';out+=char(c);}else if(c<32){out+="\\u00";out+=hex[c>>4];out+=hex[c&15];}else out+=char(c);}
    return out+'"';
}
int main(int argc,char** argv){try{
    std::string path,text,dump_prefix;bool text_given=false,chat=false,kv_pool_auto=false;g4::ModelOptions options;std::vector<uint32_t> tokens;uint32_t output=16;bool inspect=false,prefill_chunk_given=false;
    // CLI defaults to translation-friendly non-greedy GPU sampling; pass --greedy (or --temp 0) for greedy decoding.
    options.sampling.greedy=false;
    options.sampling.temperature=0.3f;
    options.sampling.top_k=64;
    options.sampling.top_p=0.95f;
    options.sampling.min_p=0.05f;
    options.sampling.seed=42;
    auto backend=g4::gpu::LinearBackend::reference;
    for(int i=1;i<argc;++i){std::string a=argv[i];
        auto value=[&](){if(++i>=argc)throw std::invalid_argument("missing value for "+a);return std::string(argv[i]);};
        if(a=="--model")path=value();else if(a=="--context")options.context=number(value());
        else if(a=="--sessions")options.sessions=number(value());else if(a=="--diagnostic")options.diagnostic_name=value();
        else if(a=="--text"){text=value();text_given=true;}else if((a=="--chat" || a=="--chat-user")){chat=true;}
        else if(a=="--kv-format"){auto format=value();
            if(!g4::parse_kv_format(format,options.kv_format))
                throw std::invalid_argument("unsupported KV format: "+format);}
        else if(a=="--kv-k-format"){auto format=value();g4::KvFormat fmt{};
            if(!g4::parse_kv_format(format,fmt))
                throw std::invalid_argument("unsupported K KV format: "+format);
            options.kv_k_format=fmt;}
        else if(a=="--kv-v-format"){auto format=value();g4::KvFormat fmt{};
            if(!g4::parse_kv_format(format,fmt))
                throw std::invalid_argument("unsupported V KV format: "+format);
            options.kv_v_format=fmt;}
        else if(a=="--paged-kv")options.paged_kv=true;
        else if(a=="--kv-pool-tokens"){auto v=value();options.paged_kv=true;
            if(v=="auto"){kv_pool_auto=true;options.kv_pool_tokens=0;}
            else{kv_pool_auto=false;options.kv_pool_tokens=number(v);}}
        else if(a=="--prefill-backend"){auto b=value();
            if(b=="sequential")options.prefill_backend=g4::PrefillBackend::sequential;
            else if(b=="rocblas")options.prefill_backend=g4::PrefillBackend::rocblas;
            else if(b=="wmma")options.prefill_backend=g4::PrefillBackend::wmma;
            else if(b=="ggml")options.prefill_backend=g4::PrefillBackend::ggml;
            else throw std::invalid_argument("unsupported prefill backend: "+b);}
        else if(a=="--decode-graph")options.decode_graph=true;
        else if(a=="--tiled-prefill-attention") options.tiled_prefill_attention=true;
        else if(a=="--fast-attention")options.fast_attention=true;
        else if(a=="--parallel-ffn")options.parallel_ffn=true;
        else if(a=="--fused-ffn-dag")options.fused_ffn_dag=true;
        else if(a=="--repack-global-output")options.repack_global_output=true;
        else if(a=="--local-attention-splits")options.local_attention_splits=number(value());
        else if(a=="--global-attention-splits")options.global_attention_splits=number(value());
        else if(a=="--prefill-chunk"){options.prefill_chunk=number(value());prefill_chunk_given=true;}
        else if(a=="--prefill-passes")options.prefill_passes=number(value());
        else if(a=="--dump-dir"){options.dump_dir=value();}
        else if(a=="--dump-prefix"){dump_prefix=value();}
        else if(a=="--backend"){auto b=value();
            if(b=="reference")backend=g4::gpu::LinearBackend::reference;
            else if(b=="wave32")backend=g4::gpu::LinearBackend::wave32;
            else if(b=="packed4")backend=g4::gpu::LinearBackend::packed4;
            else throw std::invalid_argument("unsupported backend: "+b);}
        else if(a=="--max-output")output=number(value());else if(a=="--inspect")inspect=true;
        else if(a=="--greedy"){options.sampling.greedy=true;options.sampling.temperature=0.f;}
        else if(a=="--temp" || a=="--temperature"){options.sampling.temperature=real_number(value());options.sampling.greedy=(options.sampling.temperature<=0.f);}
        else if(a=="--top-k"){options.sampling.top_k=int(number(value()));}
        else if(a=="--top-p"){options.sampling.top_p=real_number(value());}
        else if(a=="--min-p"){options.sampling.min_p=real_number(value());}
        else if(a=="--seed"){options.sampling.seed=number64(value());}
        else if(a=="--tokens"){auto s=value();for(char& c:s)if(c==',')c=' ';std::istringstream in(s);std::string v;while(in>>v)tokens.push_back(number(v));}
        else if(a=="--help"){std::cout<<"--model PATH [--inspect] [--tokens 2,123 | --text TEXT [--chat-user]] [--max-output 16]\n"
            "[--temp 0.3] [--top-k 64] [--top-p 0.95] [--min-p 0.05] [--seed 42] [--greedy]\n"
            "[--context N --diagnostic NAME] [--sessions 1..4] [--dump-dir DIR | --dump-prefix PATH]\n"
            "[--kv-format f16|q8_0|q4_0|f32] [--kv-k-format f16|q8_0|q4_0|f32] [--kv-v-format f16|q8_0|q4_0|f32] [--paged-kv] [--kv-pool-tokens N|auto] [--backend reference|wave32|packed4]\n"
            "[--prefill-backend sequential|rocblas|wmma|ggml] [--prefill-chunk N (rocblas<=128, wmma<=1024, ggml<=1024)]\n"
            "[--prefill-passes 1..3 (ggml)] [--decode-graph] [--fast-attention] [--tiled-prefill-attention] [--local-attention-splits 2..128] [--global-attention-splits 2..128] [--parallel-ffn | --fused-ffn-dag] [--repack-global-output]\n";return 0;}
        else throw std::invalid_argument("unsupported feature or option: "+a);
    }
    if(options.prefill_backend==g4::PrefillBackend::ggml && !prefill_chunk_given)options.prefill_chunk=512;
    if(path.empty())throw std::invalid_argument("--model is required");
    if(!dump_prefix.empty()){
        if(!options.dump_dir.empty())throw std::invalid_argument("choose --dump-dir or --dump-prefix");
        if(options.prefill_backend!=g4::PrefillBackend::sequential)
            throw std::invalid_argument("--dump-prefix uses per-token decode; requires --prefill-backend sequential");
        if(options.diagnostic_name.empty())throw std::invalid_argument("--dump-prefix requires --diagnostic");
        if(options.sessions!=1)throw std::invalid_argument("reference dump requires one session");
    }
    const std::string kv_k_fmt=g4::kv_format_name(options.effective_kv_k_format());
    const std::string kv_v_fmt=g4::kv_format_name(options.effective_kv_v_format());
    const std::string kv_format=(kv_k_fmt==kv_v_fmt)?kv_k_fmt:(kv_k_fmt+"/"+kv_v_fmt);
    const std::string prefill_backend=options.prefill_backend==g4::PrefillBackend::ggml?"ggml":options.prefill_backend==g4::PrefillBackend::wmma?"wmma":options.prefill_backend==g4::PrefillBackend::rocblas?"rocblas":"sequential";
    g4::GgufReader reader(path);
    if(kv_pool_auto){
        size_t free_bytes=0,total_bytes=0;
        const auto err=hipMemGetInfo(&free_bytes,&total_bytes);
        if(err!=hipSuccess)throw std::runtime_error(std::string("hipMemGetInfo failed: ")+hipGetErrorString(err));
        options.kv_pool_tokens=g4::recommend_paged_kv_pool_tokens(reader,options,free_bytes);
    }
    auto plan=g4::inspect_model(reader,options);
    std::cout<<"{\"kind\":\"inspection\",\"weight_bytes\":"<<plan.weight_bytes<<",\"kv_bytes\":"<<plan.kv_bytes<<",\"workspace_bytes\":"<<plan.workspace_bytes<<",\"required_bytes\":"<<plan.total_bytes()<<",\"context\":"<<options.context<<",\"sessions\":"<<options.sessions<<",\"kv_format\":"<<json_string(kv_format)<<",\"kv_k_format\":"<<json_string(kv_k_fmt)<<",\"kv_v_format\":"<<json_string(kv_v_fmt)<<",\"paged_kv\":"<<(options.effective_paged_kv()?"true":"false")<<",\"global_kv_pages\":"<<plan.global_kv_pages<<",\"diagnostic\":"<<json_string(options.diagnostic_name)<<"}\n";
    if(inspect)return 0;
    if(chat && !text_given)throw std::invalid_argument("--chat requires --text");
    if(text_given && !tokens.empty())throw std::invalid_argument("choose --tokens or --text");
    std::unique_ptr<g4::Tokenizer> tokenizer;
    if(text_given){tokenizer=std::make_unique<g4::Tokenizer>(reader);auto encoded=chat?tokenizer->encode_chat_user(text):tokenizer->encode(text);
        for(auto id:encoded){if(id<0)throw std::runtime_error("negative tokenizer ID");tokens.push_back(uint32_t(id));}}
    g4::validate_request(options.context,tokens,(!options.dump_dir.empty() || !dump_prefix.empty())?0:output);
    g4::gpu::set_linear_backend(backend);g4::Model model(reader,options);
    std::cout<<"{\"kind\":\"backend_dispatch\",\"backend\":"<<json_string(g4::gpu::linear_backend_name())<<",\"kv_format\":"<<json_string(kv_format)<<",\"prefill_backend\":"<<json_string(prefill_backend)<<",\"prefill_chunk\":"<<options.prefill_chunk<<",\"prefill_passes\":"<<options.prefill_passes<<",\"decode_graph\":"<<(options.decode_graph?"true":"false")<<",\"fast_attention\":"<<(options.fast_attention?"true":"false")<<",\"tiled_prefill_attention\":"<<(options.tiled_prefill_attention?"true":"false")<<",\"local_attention_splits\":"<<options.local_attention_splits<<",\"global_attention_splits\":"<<options.global_attention_splits<<",\"parallel_ffn\":"<<(options.parallel_ffn?"true":"false")<<",\"fused_ffn_dag\":"<<(options.fused_ffn_dag?"true":"false")<<",\"repack_global_output\":"<<(options.repack_global_output?"true":"false")<<",\"diagnostic\":"<<json_string(options.diagnostic_name)<<"}\n";
    if(!options.dump_dir.empty()){
        model.reset(0);
        if(options.prefill_backend!=g4::PrefillBackend::sequential)model.prefill(0,tokens);
        else for(auto token:tokens)model.step(0,token);
        std::cout<<"{\"kind\":\"diagnostic_layer_dump\",\"steps\":"<<tokens.size()<<",\"format\":\"little_endian_f32\",\"cache_readback_format\":"<<(options.kv_format==g4::KvFormat::f16?"\"little_endian_f16\"":"null")<<",\"logits\":\"after_softcap\",\"intermediate_logits_computed\":"<<(options.prefill_backend==g4::PrefillBackend::sequential?"true":"false")<<",\"reference_gate\":\"NOT_RUN\"}\n";
        return 0;
    }
    if(!dump_prefix.empty()){
        model.reset(0);
        for(size_t i=0;i<tokens.size();++i){
            auto logits=model.forward_logits(0,tokens[i]);auto hidden=model.final_hidden();
            auto write=[&](const std::string& suffix,const std::vector<float>& values){
                std::ofstream out(dump_prefix+".step"+std::to_string(i)+suffix,std::ios::binary);
                if(!out.write(reinterpret_cast<const char*>(values.data()),std::streamsize(values.size()*4)))throw std::runtime_error("failed reference dump write");
            };
            write(".logits.f32",logits);write(".hidden.f32",hidden);
        }
        std::cout<<"{\"kind\":\"diagnostic_reference_dump\",\"steps\":"<<tokens.size()<<",\"logits_format\":\"raw_f32_native_endian_262144\",\"hidden_format\":\"post_output_norm_f32_2816\",\"reference_gate\":\"NOT_RUN\"}\n";
        return 0;
    }
    std::vector<g4::GenerationRequest> requests;
    for(uint32_t s=0;s<options.sessions;++s)requests.push_back({s,tokens,output});
    const auto results=model.generate_batch(requests);
    for(uint32_t s=0;s<options.sessions;++s){const auto& r=results[s];
        std::cout<<"{\"kind\":\"prototype_generation\",\"session\":"<<s<<",\"execution\":"<<json_string(options.sessions>1?"batched_decode":"single_session")<<",\"prefill\":"<<json_string(prefill_backend=="ggml"?"layerwise_ggml_mmq_chunked":prefill_backend=="wmma"?"layerwise_hipblaslt_wmma_chunked":prefill_backend=="rocblas"?"layerwise_rocblas_chunked":"chunked_sequential_last_head")<<",\"draft_enabled\":false,\"tokenizer_reference\":\"NOT_RUN\",\"numerical_reference\":\"NOT_RUN\",\"capacity_target\":\"NOT_RUN\",\"prefill_seconds\":"<<r.prefill_seconds<<",\"decode_seconds\":"<<r.decode_seconds<<",\"decode_timed_steps\":"<<(r.tokens.empty()?0:r.tokens.size()-1)<<",\"tokens\":[";
        for(size_t i=0;i<r.tokens.size();++i){if(i)std::cout<<',';std::cout<<r.tokens[i];}std::cout<<"]";
        if(tokenizer){std::vector<g4::TokenId> ids(r.tokens.begin(),r.tokens.end());std::cout<<",\"text\":"<<json_string(tokenizer->decode(ids,g4::DecodePolicy::tool_calls));}
        std::cout<<"}\n";
    }return 0;
}catch(const std::exception& e){std::cerr<<"g4_infer: "<<e.what()<<'\n';return 1;}}
