#include "g4/model.hpp"
#include "g4/kernels.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
namespace {
void require(bool b){if(!b)throw std::runtime_error("contract test failed");}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught);}
float scalar(const std::byte* p){float x;std::memcpy(&x,p,4);return x;}
float q4(const std::byte* p,size_t index){
    p+=(index/32)*18;uint16_t bits;std::memcpy(&bits,p,2);
    float scale=float(std::bit_cast<_Float16>(bits));size_t lane=index%32;
    unsigned b=std::to_integer<unsigned>(p[2+lane%16]);
    return scale*(int(lane<16?b&15:b>>4)-8);
}
void hipcheck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
struct Device {void* p=nullptr;explicit Device(size_t bytes){hipcheck(hipMalloc(&p,bytes));}~Device(){if(p)(void)hipFree(p);}float* f(){return static_cast<float*>(p);}};
void softcap_greedy_contract(){
    const std::array<float,2> raw{1000.f,2000.f};Device logits(sizeof(raw)),selected(sizeof(int32_t));
    hipcheck(hipMemcpy(logits.p,raw.data(),sizeof(raw),hipMemcpyHostToDevice));
    g4::gpu::argmax_checked(logits.f(),2,static_cast<int32_t*>(selected.p),nullptr,30.f);
    int32_t id=-1;hipcheck(hipMemcpy(&id,selected.p,sizeof(id),hipMemcpyDeviceToHost));
    require(id==0);
    for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
        const std::array<float,2> invalid{bad,2000.f};
        hipcheck(hipMemcpy(logits.p,invalid.data(),sizeof(invalid),hipMemcpyHostToDevice));
        g4::gpu::argmax_checked(logits.f(),2,static_cast<int32_t*>(selected.p),nullptr,30.f);
        hipcheck(hipMemcpy(&id,selected.p,sizeof(id),hipMemcpyDeviceToHost));require(id==-1);
    }
    std::cout<<"softcap_greedy_saturation_earliest_id PASS\n";
}
void actual_layer_projection(const g4::GgufReader& r){
    constexpr size_t hidden=2816,rows=4096;constexpr uint32_t token=2;
    auto emb=r.tensor_data("token_embd.weight"),norm=r.tensor_data("blk.0.attn_norm.weight"),w=r.tensor_data("blk.0.attn_q.weight");
    std::vector<float> input(hidden),expected(rows),actual(rows);
    float sum=0;for(size_t j=0;j<hidden;++j){input[j]=q4(emb.data()+token*(hidden/32)*18,j)*std::sqrt(float(hidden));sum+=input[j]*input[j];}
    float inv=1/std::sqrt(sum/hidden+1e-6f);
    for(size_t j=0;j<hidden;++j)input[j]*=inv*scalar(norm.data()+j*4);
    for(size_t row=0;row<rows;++row){float acc=0;for(size_t j=0;j<hidden;++j)acc+=q4(w.data()+row*(hidden/32)*18,j)*input[j];expected[row]=acc;}
    Device dw(w.size()),dx(hidden*4),dy(rows*4);
    hipcheck(hipMemcpy(dw.p,w.data(),w.size(),hipMemcpyHostToDevice));
    hipcheck(hipMemcpy(dx.p,input.data(),hidden*4,hipMemcpyHostToDevice));
    g4::gpu::q4_matvec(dw.p,dx.f(),dy.f(),rows,hidden);
    hipcheck(hipMemcpy(actual.data(),dy.p,rows*4,hipMemcpyDeviceToHost));
    float max_abs=0;for(size_t i=0;i<rows;++i){
        require(std::isfinite(actual[i]));float err=std::abs(actual[i]-expected[i]);max_abs=std::max(max_abs,err);
        if(err>0.003f+0.0003f*std::abs(expected[i]))throw std::runtime_error("independent layer-0 Q projection mismatch");
    }
    std::cout<<"actual_layer0_q_projection PASS max_abs="<<max_abs<<" tolerance=0.003+0.0003*abs(reference)\n";
}

void exact(const std::vector<float>& reference,const std::vector<float>& actual){
    require(reference.size()==actual.size());
    for(size_t i=0;i<reference.size();++i){
        require(std::isfinite(reference[i]) && std::isfinite(actual[i]));
        if(std::bit_cast<uint32_t>(reference[i])!=std::bit_cast<uint32_t>(actual[i]))
            throw std::runtime_error("prefill versus step must be bitwise equal");
    }
}
void prefill_contract(g4::Model& model){
    const std::array<uint32_t,3> prefix{2,100,101};
    model.reset(0);model.reset(1);
    require(model.position(0)==0 && model.position(1)==0);
    require(model.is_stop(1) && model.is_stop(50) && model.is_stop(106));
    require(!model.is_stop(2) && !model.is_stop(262144));

    model.step(0,prefix[0]);auto expected=model.step(0,prefix[1]);
    auto expected_logits=model.logits();auto expected_hidden=model.final_hidden();
    require(model.prefill(1,std::span(prefix).first(2))==expected);
    exact(expected_logits,model.logits());exact(expected_hidden,model.final_hidden());
    require(model.position(0)==2 && model.position(1)==2);
    // An invalid token late in a chunk must be rejected before writing any KV.
    const std::array<uint32_t,2> invalid{100,262144};
    rejects([&]{model.prefill(1,invalid);});
    rejects([&]{model.prefill(1,{});});
    rejects([&]{model.prefill(2,prefix);});
    rejects([&]{model.position(2);});
    rejects([&]{model.prefill(1,prefix);});
    require(model.position(1)==2);exact(expected_logits,model.logits());
    expected=model.step(0,prefix[2]);expected_logits=model.logits();
    require(model.prefill(1,std::span(prefix).last(1))==expected);
    exact(expected_logits,model.logits());
    // The following decode exercises the entire prefetched K/V prefix.
    auto continuation=model.step(0,expected);expected_logits=model.logits();
    require(model.step(1,expected)==continuation);exact(expected_logits,model.logits());
    require(model.position(0)==4 && model.position(1)==4);
    rejects([&]{model.prefill(1,std::span(prefix).first(1));});
    require(model.position(1)==4);

    model.reset(0);model.reset(1);
    expected=model.step(0,prefix[0]);
    require(model.prefill(1,std::span(prefix).first(1))==expected);
    expected=model.step(0,prefix[1]);expected=model.step(0,prefix[2]);
    expected_logits=model.logits();
    require(model.prefill(1,std::span(prefix).subspan(1))==expected);
    exact(expected_logits,model.logits());
    require(model.position(1)==3);

    model.reset(0);model.step(0,2);uint32_t token=model.step(0,100);
    std::vector<uint32_t> expected_tokens{token};
    if(!model.is_stop(token))expected_tokens.push_back(model.step(0,token));
    auto result=model.generate(1,std::span(prefix).first(2),2);
    require(result.tokens==expected_tokens);
    require(result.stopped_eos==model.is_stop(expected_tokens.back()));
    require(model.position(1)==2+expected_tokens.size()-1);
    std::cout<<"actual_prefill_chunk_append_logits_hidden_decode_generation_bitwise PASS\n";
}
std::vector<char> read_binary(const std::filesystem::path& path){
    std::ifstream in(path,std::ios::binary);
    if(!in)throw std::runtime_error("missing diagnostic tensor");
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
void prefill_dump_contract(const g4::GgufReader& r,g4::KvFormat format=g4::KvFormat::f16){
#ifdef _WIN32
    auto root=std::filesystem::temp_directory_path()/("g4-prefill-contract-"+std::to_string(_getpid()));
#else
    auto root=std::filesystem::temp_directory_path()/("g4-prefill-contract-"+std::to_string(getpid()));
#endif
    if(!std::filesystem::create_directory(root))throw std::runtime_error("diagnostic test directory exists");
    struct Cleanup {std::filesystem::path path;~Cleanup(){std::error_code ec;std::filesystem::remove_all(path,ec);}} cleanup{root};
    g4::ModelOptions options;options.context=4;options.sessions=1;options.diagnostic_name="prefill-dump-contract";
    options.kv_format=format;
    auto dump=root/"dump";options.dump_dir=dump.string();
    g4::Model model(r,options);const std::array<uint32_t,2> prefix{2,100};
    model.step(0,2);auto expected=model.step(0,100);
    std::filesystem::rename(dump,root/"step");model.reset(0);
    require(model.prefill(0,prefix)==expected);
    for(int token=0;token<2;++token){
        auto relative="token_"+std::to_string(token);
        for(int l=0;l<30;++l){auto name="layer_"+std::to_string(l)+".f32";
            require(read_binary(root/"step"/relative/name)==read_binary(dump/relative/name));
            const size_t dim=l%6==5?512:256,heads=l%6==5?2:8;
            for(auto kind:{"key","value","query","attention"}){
                auto tensor=std::string(kind)+"_layer_"+std::to_string(l)+".f32";
                auto bytes=read_binary(dump/relative/tensor);
                require(bytes.size()==4*dim*((std::string(kind)=="key" || std::string(kind)=="value")?heads:16));
                require(read_binary(root/"step"/relative/tensor)==bytes);
                for(size_t j=0;j<bytes.size();j+=4){float value;std::memcpy(&value,bytes.data()+j,4);require(std::isfinite(value));}
            }
            for(auto kind:{"router_logits","router_ids","router_weights","router_scaled_weights"}){
                auto router_name=std::string(kind)+"_layer_"+std::to_string(l)+(std::string(kind)=="router_ids"?".i32":".f32");
                auto bytes=read_binary(dump/relative/router_name);
                require(bytes.size()==(std::string(kind)=="router_logits"?128u:8u)*4);
                require(read_binary(root/"step"/relative/router_name)==bytes);
            }
        }
    }
    require(!std::filesystem::exists(dump/"token_0"/"raw_logits.f32"));
    for(auto name:{"raw_logits.f32","logits.f32","final_hidden.f32"}){
        require(read_binary(root/"step"/"token_1"/name)==read_binary(dump/"token_1"/name));
    }
    // A late diagnostic I/O error exercises the same failed-execution boundary
    // without injecting GPU faults that could affect other workers' processes.
    std::filesystem::remove_all(dump);std::filesystem::create_directory(dump);
    {std::ofstream blocker(dump/"token_1");blocker<<"block directory creation";}
    model.reset(0);rejects([&]{model.prefill(0,prefix);});require(model.position(0)==0);
    rejects([&]{model.step(0,2);});rejects([&]{model.logits();});
    std::filesystem::remove(dump/"token_1");model.reset(0);
    require(model.prefill(0,prefix)==expected);require(model.position(0)==2);
    std::cout<<"actual_prefill_dump_and_failed_execution_position_commit PASS\n";
}
template<class T>void append_number(std::vector<char>& bytes,T value){
    if constexpr(std::is_floating_point_v<T>){
        using Bits=std::conditional_t<sizeof(T)==4,uint32_t,uint64_t>;
        append_number(bytes,std::bit_cast<Bits>(value));
    } else if constexpr(std::is_same_v<T,bool>)bytes.push_back(value?1:0);
    else {auto bits=static_cast<std::make_unsigned_t<T>>(value);
        for(size_t j=0;j<sizeof(T);++j)bytes.push_back(char((bits>>(8*j))&255));}
}
void append_string(std::vector<char>& bytes,std::string_view value){
    append_number(bytes,uint64_t(value.size()));bytes.insert(bytes.end(),value.begin(),value.end());
}
void nonfinite_metadata_contract(const g4::GgufReader& reader){
    // Scalar metadata is checked before tensor mapping, so no tensor payload or
    // sparse 14 GB checkpoint copy is required for this malformed-header test.
    const std::string key="gemma4.rope.freq_base";
    uint64_t count=0;
    for(const auto& [name,entry]:reader.metadata())
        if((name.starts_with("gemma4.") || name=="general.architecture") &&
           std::holds_alternative<g4::MetadataScalar>(entry.value))++count;
#ifdef _WIN32
    auto path=std::filesystem::temp_directory_path()/("g4-metadata-contract-"+std::to_string(_getpid())+".gguf");
#else
    auto path=std::filesystem::temp_directory_path()/("g4-metadata-contract-"+std::to_string(getpid())+".gguf");
#endif
    if(std::filesystem::exists(path))throw std::runtime_error("metadata fixture exists");
    struct Cleanup {std::filesystem::path p;~Cleanup(){std::error_code ec;std::filesystem::remove(p,ec);}} cleanup{path};
    for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
        std::vector<char> bytes{'G','G','U','F'};append_number(bytes,uint32_t(3));
        append_number(bytes,uint64_t(0));append_number(bytes,count);
        for(const auto& [name,entry]:reader.metadata()){
            auto scalar=std::get_if<g4::MetadataScalar>(&entry.value);
            if(!scalar || (!name.starts_with("gemma4.") && name!="general.architecture"))continue;
            append_string(bytes,name);
            if(name==key){append_number(bytes,uint32_t(g4::MetadataType::float32));append_number(bytes,bad);continue;}
            append_number(bytes,uint32_t(entry.type));
            std::visit([&](auto value){
                if constexpr(std::is_same_v<decltype(value),std::string_view>)append_string(bytes,value);
                else append_number(bytes,value);
            },*scalar);
        }
        while(bytes.size()%32)bytes.push_back(0);
        {std::ofstream file(path,std::ios::binary);file.write(bytes.data(),std::streamsize(bytes.size()));require(bool(file));}
        g4::GgufReader invalid(path);bool rejected=false;
        try{(void)g4::inspect_model(invalid);}catch(const std::runtime_error& error){
            rejected=std::string(error.what())=="unsupported metadata: "+key;
        }
        require(rejected);
    }
    std::cout<<"nonfinite_metadata_nan_positive_negative_inf PASS\n";
}
}
int main(int argc,char** argv){try{
    std::vector<uint32_t> prompt{2,100};
    g4::validate_request(4,prompt,2);
    rejects([&]{g4::validate_request(4,prompt,3);});
    rejects([&]{g4::validate_request(4,{},0);});
    std::vector<uint32_t> bad{262144};rejects([&]{g4::validate_request(4,bad,0);});
    g4::ModelInspection p;p.weight_bytes=100;p.kv_bytes=200;p.workspace_bytes=30;p.reserve_bytes=10;
    require(p.total_bytes()==340);g4::require_memory(p,340);rejects([&]{g4::require_memory(p,339);});
    p.weight_bytes=UINT64_MAX;rejects([&]{(void)p.total_bytes();});
    if(argc>1){g4::GgufReader r(argv[1]);auto full=g4::inspect_model(r);
        nonfinite_metadata_contract(r);
        g4::ModelOptions precision;precision.kv_format=g4::KvFormat::f32;
        rejects([&]{g4::inspect_model(r,precision);});
        precision.diagnostic_name="f32-kv-contract";
        auto f32=g4::inspect_model(r,precision);
        require(f32.kv_bytes==2*full.kv_bytes && f32.context==200000 && f32.sessions==4);
        require(f32.weight_bytes==full.weight_bytes && f32.workspace_bytes==full.workspace_bytes);
        precision.kv_format=static_cast<g4::KvFormat>(99);rejects([&]{g4::inspect_model(r,precision);});
        precision.kv_format=g4::KvFormat::f32;precision.context=262144;
        auto largest=g4::inspect_model(r,precision);require(largest.kv_bytes>f32.kv_bytes);
        precision.reserve_bytes=UINT64_MAX;rejects([&]{g4::inspect_model(r,precision);});
        require(full.kv_bytes==uint64_t(4)*(uint64_t(25)*1024*8*256*4+uint64_t(5)*200000*2*512*4));
        rejects([&]{g4::require_memory(full,25753026560ull);});
        if(argc>2 && std::string(argv[2])=="--gpu"){
            softcap_greedy_contract();
            actual_layer_projection(r);
            {
            g4::ModelOptions test_options;test_options.context=4;test_options.sessions=2;test_options.diagnostic_name="contract-isolation";
            g4::Model model(r,test_options);
            require(model.step(0,2)==model.step(1,2));
            auto first=model.logits();require(first.size()==262144);
            for(float x:first)require(std::isfinite(x));
            auto left=model.step(0,100);auto right=model.step(1,101);
            model.reset(0);model.step(0,2);require(model.step(0,101)==right);
            model.reset(1);model.step(1,2);require(model.step(1,100)==left);
            rejects([&]{model.reset(2);});rejects([&]{model.step(2,2);});
            rejects([&]{model.step(0,262144);});
            model.step(0,2);model.step(0,2);rejects([&]{model.step(0,2);});
            std::cout<<"actual_model_finite_logits_session_reset_isolation PASS; full_reference=NOT_RUN\n";
            prefill_contract(model);
            }
            prefill_dump_contract(r);
            prefill_dump_contract(r,g4::KvFormat::f32);
        }
        g4::ModelOptions o;o.context=32;o.sessions=1;rejects([&]{g4::inspect_model(r,o);});
        o.diagnostic_name="contract-short";auto short_plan=g4::inspect_model(r,o);
        require(short_plan.kv_bytes==uint64_t(32)*(25ull*8*256*4+5ull*2*512*4));
    }
    std::cout<<"model contract PASS; numerical_reference=NOT_RUN\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
