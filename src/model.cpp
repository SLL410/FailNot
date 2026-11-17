#include "g4/model.hpp"
#include "g4/kernels.hpp"
#include "g4/batch_kernels.hpp"
#include "g4/blas.hpp"
#include "g4/prefill_kernels.hpp"
#include "g4/fast_misc.hpp"
#include "g4/fast_attention.hpp"
#include "g4/prefill_wmma.hpp"
#include "g4/decode_control.hpp"
#include "g4/fast_linear.hpp"
#include "g4/decode_qkv.hpp"
#include "g4/decode_wmma.hpp"
#include "g4/ggml_prefill.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <bit>
#include <fstream>
#include <filesystem>
#include <type_traits>

// Original native execution plan. Equation/storage cross-check (not a runtime dependency):
// ggml-org/llama.cpp 9214bdb554544c35e4a9e2c2e8b75d8cfee330ab,
// src/models/gemma4.cpp and conversion/gemma.py. No engine is invoked or linked.
namespace g4 {
namespace {
constexpr uint32_t H=2816, V=262144;
uint64_t plus(uint64_t a,uint64_t b) {
    if(b>UINT64_MAX-a) throw std::overflow_error("model memory sum overflow");
    return a+b;
}
uint64_t times(uint64_t a,uint64_t b) {
    if(a && b>UINT64_MAX/a) throw std::overflow_error("model memory product overflow");
    return a*b;
}
uint64_t aligned(uint64_t n) { return times(plus(n,255)/256,256); }
void check(hipError_t e) { if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
struct Buffer {
    void* p=nullptr;
    Buffer()=default;
    explicit Buffer(uint64_t n) { if(n) check(hipMalloc(&p,n)); }
    ~Buffer(){ if(p) (void)hipFree(p); }
    Buffer(Buffer&& b) noexcept:p(std::exchange(b.p,nullptr)){}
    Buffer& operator=(Buffer&& b) noexcept { if(this!=&b){if(p) (void)hipFree(p);p=std::exchange(b.p,nullptr);}return *this; }
    Buffer(const Buffer&)=delete;
    float* f() const {return static_cast<float*>(p);}
};
// Keep admission and arena allocation identical, including each alignment gap.
uint64_t activation_bytes(uint32_t batch, bool prefill=false) {
    uint64_t bytes=0;
    for(uint64_t n:std::initializer_list<uint64_t>{uint64_t(H),uint64_t(H),8192ull,2048ull,2048ull,8192ull,
                   uint64_t(H),uint64_t(H),2112ull,2112ull,128ull,8ull,
                   8ull*1408,8ull*704,8ull*H,uint64_t(H),uint64_t(V),8ull,1ull,
                   1ull,1ull}){
        if(prefill && n==V)continue;
        bytes=plus(bytes,aligned(times(times(n,batch),4)));
    }
    return bytes;
}
uint32_t local_capacity(const ModelOptions& o) {
    return std::min(o.context,1024u+(o.prefill_backend!=PrefillBackend::sequential?o.prefill_chunk-1:0));
}
gpu::PrefillAttention prefill_attention(const ModelOptions& o,bool full,uint32_t start,uint32_t n) {
    gpu::PrefillAttention a;
    a.query_heads=16;a.kv_heads=full?2:8;a.key_dim=a.value_dim=full?512:256;
    a.start_position=start;a.N=int(n);a.kv_end=start+n;
    a.kv_begin=full?0:(start+1>1024?start+1-1024:0);
    a.capacity=full?o.context:local_capacity(o);a.window=full?0:1024;a.ring=!full;
    a.max_splits=64;
    return a;
}
uint64_t prefill_attention_bytes(const ModelOptions& o) {
    const auto n=std::min(o.context,o.prefill_chunk);
    if(o.fast_attention)return gpu::fast_attention_workspace_bytes(n,16,512,o.context);
    // Ask the kernel API for both worst resident ranges, including its exact
    // split rounding. Admission and the allocated region use this same value.
    return std::max(gpu::attention_prefill_workspace_bytes(prefill_attention(o,true,o.context-n,n)),
                    gpu::attention_prefill_workspace_bytes(prefill_attention(o,false,o.context-n,n)));
}
uint64_t decode_workspace_bytes(const ModelOptions& o) {
    gpu::Attention a;a.query_heads=16;a.kv_heads=2;a.key_dim=a.value_dim=512;
    a.capacity=o.context;a.kv_end=o.context;a.query_position=o.context-1;
    const auto attention=o.fast_attention?size_t(o.sessions)*16*std::max(o.local_attention_splits,o.global_attention_splits)*514*4:gpu::attention_workspace_bytes(a);
    return plus(plus(activation_bytes(o.sessions),aligned(gpu::rope_tables_workspace_bytes(o.sessions))),aligned(std::max(attention,gpu::argmax_fast_workspace_bytes(V,o.sessions))));
}
void integer(const GgufReader& r,const char* key,uint64_t expected) {
    if(r.get_uint(key)!=expected) throw std::runtime_error(std::string("unsupported metadata: ")+key);
}
}
uint64_t ModelInspection::total_bytes() const {
    return plus(plus(weight_bytes,kv_bytes),plus(workspace_bytes,reserve_bytes));
}
ModelInspection inspect_model(const GgufReader& r,const ModelOptions& o) {
    if(!o.context || o.context>262144 || !o.sessions || o.sessions>4)
        throw std::invalid_argument("context must be 1..262144 and sessions 1..4");
    if(o.prefill_backend!=PrefillBackend::sequential && o.prefill_backend!=PrefillBackend::rocblas && o.prefill_backend!=PrefillBackend::wmma && o.prefill_backend!=PrefillBackend::ggml)
        throw std::invalid_argument("unsupported prefill backend");
    if(!o.prefill_chunk || o.prefill_chunk>((o.prefill_backend==PrefillBackend::wmma || o.prefill_backend==PrefillBackend::ggml)?512u:128u))
        throw std::invalid_argument("prefill chunk must be 1..128");
    if(o.prefill_passes<1 || o.prefill_passes>3)throw std::invalid_argument("prefill passes must be 1..3");
#ifndef G4_HAS_GGML_PREFILL
    if(o.prefill_backend==PrefillBackend::ggml)throw std::invalid_argument("ggml prefill was not compiled");
#endif
    if(o.context!=200000 && o.diagnostic_name.empty())
        throw std::invalid_argument("context override requires a named diagnostic");
    if(o.kv_format!=KvFormat::f16 && o.kv_format!=KvFormat::f32)
        throw std::invalid_argument("unsupported KV format");
    if(o.kv_format==KvFormat::f32 && o.diagnostic_name.empty())
        throw std::invalid_argument("FP32 KV requires a named diagnostic");
    if(o.decode_rows_per_wave!=1 && o.decode_rows_per_wave!=2 && o.decode_rows_per_wave!=4)
        throw std::invalid_argument("decode rows per wave must be 1, 2, or 4");
    if(o.local_attention_splits<2 || o.local_attention_splits>128 ||
       o.global_attention_splits<2 || o.global_attention_splits>128)
        throw std::invalid_argument("attention splits must be 2..128");
    if(o.parallel_ffn && o.fused_ffn_dag)
        throw std::invalid_argument("parallel FFN and fused FFN DAG are alternative schedules");
    if(r.get_string("general.architecture")!="gemma4") throw std::runtime_error("unsupported architecture");
    for(auto [k,v]:std::initializer_list<std::pair<const char*,uint64_t>>{
        {"gemma4.block_count",30},{"gemma4.context_length",262144},
        {"gemma4.embedding_length",H},{"gemma4.feed_forward_length",2112},
        {"gemma4.attention.head_count",16},{"gemma4.expert_count",128},
        {"gemma4.expert_used_count",8},{"gemma4.expert_feed_forward_length",704},
        {"gemma4.attention.sliding_window",1024},{"gemma4.attention.shared_kv_layers",0},
        {"gemma4.embedding_length_per_layer_input",0},
        {"gemma4.attention.key_length",512},{"gemma4.attention.value_length",512},
        {"gemma4.attention.key_length_swa",256},{"gemma4.attention.value_length_swa",256},
        {"gemma4.rope.dimension_count",512},{"gemma4.rope.dimension_count_swa",256}}) integer(r,k,v);
    for(auto [k,v]:std::initializer_list<std::pair<const char*,double>>{
        {"gemma4.rope.freq_base",1000000},{"gemma4.rope.freq_base_swa",10000},
        {"gemma4.final_logit_softcapping",30},{"gemma4.attention.layer_norm_rms_epsilon",1e-6}}) {
        auto x=r.get_float(k); if(!x || !std::isfinite(*x) || std::abs(*x-v)>std::abs(v)*1e-6) throw std::runtime_error(std::string("unsupported metadata: ")+k);
    }
    for(const auto& [key,e]:r.metadata()) {
        if(key.starts_with("clip.") || key.starts_with("draft.") || key.starts_with("mtp."))
            throw std::runtime_error("unsupported image/drafting metadata");
        (void)e;
    }
    auto pattern=[&](const char* key,bool boolean) {
        auto it=r.metadata().find(key);
        if(it==r.metadata().end()) throw std::runtime_error(std::string("missing ")+key);
        auto a=std::get_if<MetadataArray>(&it->second.value);
        if(!a || a->values.size()!=30) throw std::runtime_error("invalid layer pattern");
        for(size_t i=0;i<30;++i) {
            bool ok=std::visit([&](auto x){using T=decltype(x);if constexpr(std::is_arithmetic_v<T>) return boolean ? double(x)==double(i%6!=5) : double(x)==double(i%6==5?2:8);else return false;},a->values[i]);
            if(!ok) throw std::runtime_error("unsupported attention layer pattern");
        }
    };
    pattern("gemma4.attention.head_count_kv",false);
    pattern("gemma4.attention.sliding_window_pattern",true);
    std::map<std::string,std::pair<std::vector<uint64_t>,uint32_t>> expected;
    auto add=[&](std::string n,std::initializer_list<uint64_t> d,uint32_t t){expected.emplace(std::move(n),std::make_pair(std::vector<uint64_t>(d),t));};
    add("token_embd.weight",{H,V},2);add("output_norm.weight",{H},0);add("rope_freqs.weight",{256},0);
    for(int i=0;i<30;++i){
        std::string p="blk."+std::to_string(i)+".";uint64_t d=i%6==5?512:256,k=i%6==5?2:8;
        add(p+"attn_q.weight",{H,16*d},2);add(p+"attn_k.weight",{H,k*d},2);
        if(i%6!=5)add(p+"attn_v.weight",{H,k*d},2);
        add(p+"attn_output.weight",{16*d,H},2);
        for(auto n:{"attn_q_norm.weight","attn_k_norm.weight"})add(p+n,{d},0);
        for(auto n:{"attn_norm.weight","ffn_norm.weight","post_attention_norm.weight","post_ffw_norm.weight","post_ffw_norm_1.weight","post_ffw_norm_2.weight","pre_ffw_norm_2.weight","ffn_gate_inp.scale"})add(p+n,{H},0);
        add(p+"layer_output_scale.weight",{1},0);
        add(p+"ffn_gate_inp.weight",{H,128},0);add(p+"ffn_down_exps.scale",{128},0);
        add(p+"ffn_gate.weight",{H,2112},2);add(p+"ffn_up.weight",{H,2112},2);add(p+"ffn_down.weight",{2112,H},2);
        add(p+"ffn_gate_up_exps.weight",{H,1408,128},2);add(p+"ffn_down_exps.weight",{704,H,128},2);
    }
    if(expected.size()!=r.tensors().size())throw std::runtime_error("unsupported tensor count");
    ModelInspection out;out.context=o.context;out.sessions=o.sessions;out.reserve_bytes=o.reserve_bytes;
    for(const auto& t:r.tensors()){
        auto it=expected.find(std::string(t.name));
        if(it==expected.end() || it->second.first!=t.dimensions || it->second.second!=t.dtype)
            throw std::runtime_error("unsupported tensor layout: "+std::string(t.name));
        uint64_t elements=1;for(auto d:t.dimensions)elements=times(elements,d);
        uint64_t bytes=t.dtype==0?times(elements,4):times(elements/32,18);
        if(bytes!=t.byte_size)throw std::runtime_error("invalid packed tensor byte size");
        out.weight_bytes=plus(out.weight_bytes,aligned(bytes));
    }
    auto factors=r.tensor_data("rope_freqs.weight");
    for(size_t j=0;j<256;++j){float factor;std::memcpy(&factor,factors.data()+j*4,4);
        if(!std::isfinite(factor) || (j<64 ? factor!=1.f : std::abs(factor/1e30f-1.f)>1e-6f))
            throw std::runtime_error("unsupported proportional RoPE factor table");
    }
    out.kv_bytes=times(o.kv_format==KvFormat::f32?2:1,times(o.sessions,plus(times(local_capacity(o),25ull*8*256*4),times(o.context,5ull*2*512*4))));
    out.workspace_bytes=decode_workspace_bytes(o);
    if(o.repack_global_output)
        out.workspace_bytes=plus(out.workspace_bytes,5*aligned(gpu::fast_q4_repack_bytes(H,8192)));
    if(o.prefill_backend!=PrefillBackend::sequential){
        const bool large=o.prefill_backend==PrefillBackend::wmma || o.prefill_backend==PrefillBackend::ggml;
        const auto backend_bytes=o.prefill_backend==PrefillBackend::ggml?gpu::GgmlPrefill::workspace_bytes+256:
            o.prefill_backend==PrefillBackend::wmma?aligned(gpu::q4_wmma_route_workspace_bytes({512,128,8}))+256+gpu::Q4Blas::workspace_bytes:gpu::Q4Blas::workspace_bytes;
        out.workspace_bytes=plus(out.workspace_bytes,plus(backend_bytes,
            plus(plus(activation_bytes(large?512:128,true),aligned(gpu::rope_tables_workspace_bytes(large?512:128))),aligned(prefill_attention_bytes(o)))));
    }
    (void)out.total_bytes();return out;
}
void require_memory(const ModelInspection& i,uint64_t available) {
    if(i.total_bytes()>available)throw std::runtime_error("aggregate device memory admission rejected: required="+std::to_string(i.total_bytes())+" available="+std::to_string(available));
}
void validate_request(uint32_t context,std::span<const uint32_t> p,uint32_t n) {
    if(p.empty())throw std::invalid_argument("empty token prompt");
    if(p.size()>context || n>context-p.size())throw std::invalid_argument("prompt plus max output exceeds context");
    for(auto t:p)if(t>=V)throw std::invalid_argument("token ID outside vocabulary");
}

struct Model::Impl {
    ModelOptions options;
    ModelInspection plan;
    Buffer weights,work,cache,prefill_work;
    Buffer wmma_routes,wmma_status;
    size_t wmma_route_bytes=0;
    hipStream_t execution_stream=nullptr;
    hipStream_t dense_stream=nullptr;
    hipEvent_t dense_ready=nullptr,dense_done=nullptr;
    std::map<uint64_t,hipGraphExec_t> decode_graphs;
    ~Impl(){
        if(execution_stream)(void)hipStreamSynchronize(execution_stream);
        if(dense_stream)(void)hipStreamSynchronize(dense_stream);
        for(auto [key,graph]:decode_graphs){(void)key;(void)hipGraphExecDestroy(graph);}
#ifdef G4_HAS_GGML_PREFILL
        // The adapter borrows execution_stream and must release it before destruction.
        ggml_prefill.reset();
#endif
        if(execution_stream)(void)hipStreamDestroy(execution_stream);
        if(dense_stream)(void)hipStreamDestroy(dense_stream);
        if(dense_ready)(void)hipEventDestroy(dense_ready);
        if(dense_done)(void)hipEventDestroy(dense_done);
    }
    std::unique_ptr<gpu::Q4Blas> blas;
#ifdef G4_HAS_GGML_PREFILL
    std::unique_ptr<gpu::GgmlPrefill> ggml_prefill;
#endif
    struct PrefillScratch {
        float *x,*norm,*q,*k,*v,*att,*tmp,*dense,*gate,*up,*router,*route_weights;
        float *exgu,*exact,*exdown,*moe;
        int32_t *ids,*unused_next;
        uint32_t *tokens,*positions;
        float* rope_table;
        void* attention=nullptr;
        size_t attention_bytes=0;
    } pf{};
    std::map<std::string,void*> tensors;
    std::vector<uint32_t> positions;
    std::vector<bool> failed_sessions;
    std::vector<std::array<std::pair<void*,void*>,30>> kv;
    float *x,*norm,*q,*k,*v,*att,*tmp,*dense,*gate,*up,*router,*route_weights,*exgu,*exact,*exdown,*moe,*logit;
    int32_t *ids,*next;
    uint32_t *batch_tokens,*batch_positions;
    float* decode_rope_table=nullptr;
    uint32_t batch_rows=0;
    void* attention_work=nullptr;
    size_t attention_bytes=0;
    struct LayerWeights {
        const void* attn_k_weight=nullptr;
        const void* attn_k_norm_weight=nullptr;
        const void* attn_norm_weight=nullptr;
        const void* attn_output_weight=nullptr;
        const void* attn_q_weight=nullptr;
        const void* attn_q_norm_weight=nullptr;
        const void* attn_v_weight=nullptr;
        const void* ffn_down_weight=nullptr;
        const void* ffn_down_exps_scale=nullptr;
        const void* ffn_down_exps_weight=nullptr;
        const void* ffn_gate_weight=nullptr;
        const void* ffn_gate_inp_scale=nullptr;
        const void* ffn_gate_inp_weight=nullptr;
        const void* ffn_gate_up_exps_weight=nullptr;
        const void* ffn_norm_weight=nullptr;
        const void* ffn_up_weight=nullptr;
        const void* layer_output_scale_weight=nullptr;
        const void* post_attention_norm_weight=nullptr;
        const void* post_ffw_norm_weight=nullptr;
        const void* post_ffw_norm_1_weight=nullptr;
        const void* post_ffw_norm_2_weight=nullptr;
        const void* pre_ffw_norm_2_weight=nullptr;
    };
    std::array<LayerWeights,30> layers;
    Buffer repacked_outputs;
    std::array<const void*,30> packed_output{};
    const void* embedding=nullptr;
    const float *output_norm=nullptr,*rope_factors=nullptr;
    std::vector<uint32_t> stop_ids;
    bool valid_logits=false;
    explicit Impl(const GgufReader& r,ModelOptions o):options(std::move(o)),plan(inspect_model(r,options)) {
        integer(r,"tokenizer.ggml.eos_token_id",1);
        stop_ids.push_back(1);
        auto tok=r.metadata().find("tokenizer.ggml.tokens");
        if(tok==r.metadata().end())throw std::runtime_error("missing token vocabulary");
        auto arr=std::get_if<MetadataArray>(&tok->second.value);
        if(!arr || arr->values.size()!=V)throw std::runtime_error("invalid token vocabulary");
        for(uint32_t i=0;i<V;++i)if(auto t=std::get_if<std::string_view>(&arr->values[i]);t && *t=="<turn|>")stop_ids.push_back(i);
        if(!options.dump_dir.empty() && (options.diagnostic_name.empty() || options.sessions!=1))
            throw std::invalid_argument("tensor dump requires named single-session diagnostic");
        size_t free=0,total=0;check(hipMemGetInfo(&free,&total));require_memory(plan,free);
        // Admission precedes every device allocation, including the packed weight arena.
        weights=Buffer(plan.weight_bytes);work=Buffer(decode_workspace_bytes(options));cache=Buffer(plan.kv_bytes);
        uint64_t offset=0;
        for(const auto& t:r.tensors()) {
            auto p=static_cast<std::byte*>(weights.p)+offset;tensors.emplace(t.name,p);
            auto source=r.tensor_data(t.name);check(hipMemcpy(p,source.data(),source.size(),hipMemcpyHostToDevice));
            offset+=aligned(t.byte_size);
        }
        embedding=w("token_embd.weight");output_norm=f("output_norm.weight");rope_factors=f("rope_freqs.weight");
        for(int l=0;l<30;++l){auto p="blk."+std::to_string(l)+".";auto& lw=layers[l];
            lw.attn_k_weight=w(p+"attn_k.weight");
            lw.attn_k_norm_weight=w(p+"attn_k_norm.weight");
            lw.attn_norm_weight=w(p+"attn_norm.weight");
            lw.attn_output_weight=w(p+"attn_output.weight");
            lw.attn_q_weight=w(p+"attn_q.weight");
            lw.attn_q_norm_weight=w(p+"attn_q_norm.weight");
            if(l%6!=5)lw.attn_v_weight=w(p+"attn_v.weight");
            lw.ffn_down_weight=w(p+"ffn_down.weight");
            lw.ffn_down_exps_scale=w(p+"ffn_down_exps.scale");
            lw.ffn_down_exps_weight=w(p+"ffn_down_exps.weight");
            lw.ffn_gate_weight=w(p+"ffn_gate.weight");
            lw.ffn_gate_inp_scale=w(p+"ffn_gate_inp.scale");
            lw.ffn_gate_inp_weight=w(p+"ffn_gate_inp.weight");
            lw.ffn_gate_up_exps_weight=w(p+"ffn_gate_up_exps.weight");
            lw.ffn_norm_weight=w(p+"ffn_norm.weight");
            lw.ffn_up_weight=w(p+"ffn_up.weight");
            lw.layer_output_scale_weight=w(p+"layer_output_scale.weight");
            lw.post_attention_norm_weight=w(p+"post_attention_norm.weight");
            lw.post_ffw_norm_weight=w(p+"post_ffw_norm.weight");
            lw.post_ffw_norm_1_weight=w(p+"post_ffw_norm_1.weight");
            lw.post_ffw_norm_2_weight=w(p+"post_ffw_norm_2.weight");
            lw.pre_ffw_norm_2_weight=w(p+"pre_ffw_norm_2.weight");
        }
        auto cursor=static_cast<std::byte*>(work.p);
        auto alloc=[&](size_t n){auto p=reinterpret_cast<float*>(cursor);cursor+=aligned(n*options.sessions*4);return p;};
        x=alloc(H);norm=alloc(H);q=alloc(8192);k=alloc(2048);v=alloc(2048);att=alloc(8192);
        tmp=alloc(H);dense=alloc(H);gate=alloc(2112);up=alloc(2112);router=alloc(128);route_weights=alloc(8);
        exgu=alloc(8*1408);exact=alloc(8*704);exdown=alloc(8*H);moe=alloc(H);logit=alloc(V);
        ids=reinterpret_cast<int32_t*>(alloc(8));next=reinterpret_cast<int32_t*>(alloc(1));
        batch_tokens=reinterpret_cast<uint32_t*>(alloc(1));
        batch_positions=reinterpret_cast<uint32_t*>(alloc(1));
        if(uint64_t(cursor-static_cast<std::byte*>(work.p))!=activation_bytes(options.sessions))
            throw std::overflow_error("workspace layout exceeds plan");
        decode_rope_table=reinterpret_cast<float*>(cursor);cursor+=aligned(gpu::rope_tables_workspace_bytes(options.sessions));
        attention_work=cursor;attention_bytes=decode_workspace_bytes(options)-(cursor-static_cast<std::byte*>(work.p));
        if(options.prefill_backend!=PrefillBackend::sequential){
            const uint32_t batch_capacity=(options.prefill_backend==PrefillBackend::wmma || options.prefill_backend==PrefillBackend::ggml)?512:128;
            const auto bytes=plus(plus(activation_bytes(batch_capacity,true),aligned(gpu::rope_tables_workspace_bytes(batch_capacity))),aligned(prefill_attention_bytes(options)));
            prefill_work=Buffer(bytes);
            auto start=static_cast<std::byte*>(prefill_work.p);auto pc=start;
            auto pa=[&](size_t n){auto p=reinterpret_cast<float*>(pc);pc+=aligned(n*batch_capacity*4);return p;};
            pf.x=pa(H);pf.norm=pa(H);pf.q=pa(8192);pf.k=pa(2048);pf.v=pa(2048);pf.att=pa(8192);
            pf.tmp=pa(H);pf.dense=pa(H);pf.gate=pa(2112);pf.up=pa(2112);pf.router=pa(128);pf.route_weights=pa(8);
            pf.exgu=pa(8*1408);pf.exact=pa(8*704);pf.exdown=pa(8*H);pf.moe=pa(H);
            pf.ids=reinterpret_cast<int32_t*>(pa(8));pf.unused_next=reinterpret_cast<int32_t*>(pa(1));
            pf.tokens=reinterpret_cast<uint32_t*>(pa(1));pf.positions=reinterpret_cast<uint32_t*>(pa(1));
            if(uint64_t(pc-start)!=activation_bytes(batch_capacity,true))throw std::logic_error("prefill layout does not match plan");
            pf.rope_table=reinterpret_cast<float*>(pc);pc+=aligned(gpu::rope_tables_workspace_bytes(batch_capacity));
            pf.attention=pc;pf.attention_bytes=bytes-(pc-start);
            if(options.prefill_backend==PrefillBackend::wmma){
                wmma_route_bytes=gpu::q4_wmma_route_workspace_bytes({512,128,8});
                wmma_routes=Buffer(aligned(wmma_route_bytes));wmma_status=Buffer(256);
            }
#ifdef G4_HAS_GGML_PREFILL
            if(options.prefill_backend==PrefillBackend::ggml){
                ggml_prefill=std::make_unique<gpu::GgmlPrefill>();wmma_status=Buffer(256);
            }else
#endif
            blas=std::make_unique<gpu::Q4Blas>(4096);
        }
        check(hipStreamCreateWithFlags(&execution_stream,hipStreamNonBlocking));
        if(options.repack_global_output){
            const auto bytes=aligned(gpu::fast_q4_repack_bytes(H,8192));
            repacked_outputs=Buffer(5*bytes);
            for(int l=5;l<30;l+=6){
                auto* destination=static_cast<std::byte*>(repacked_outputs.p)+(l/6)*bytes;
                gpu::fast_q4_repack(layers[l].attn_output_weight,destination,bytes,H,8192,1,execution_stream);
                packed_output[l]=destination;
            }
            check(hipStreamSynchronize(execution_stream));
        }
        if(options.parallel_ffn){
            check(hipStreamCreateWithFlags(&dense_stream,hipStreamNonBlocking));
            check(hipEventCreateWithFlags(&dense_ready,hipEventDisableTiming));
            check(hipEventCreateWithFlags(&dense_done,hipEventDisableTiming));
        }
        positions.resize(options.sessions,0);failed_sessions.resize(options.sessions,false);kv.resize(options.sessions);
        auto c=static_cast<std::byte*>(cache.p);
        for(uint32_t s=0;s<options.sessions;++s)for(int l=0;l<30;++l){
            uint64_t count= l%6==5 ? uint64_t(options.context)*1024 : uint64_t(local_capacity(options))*2048;
            const auto bytes=times(count,options.kv_format==KvFormat::f32?4:2);
            auto kp=c;c+=bytes;auto vp=c;c+=bytes;kv[s][l]={kp,vp};
        }
        if(uint64_t(c-static_cast<std::byte*>(cache.p))!=plan.kv_bytes)
            throw std::logic_error("KV layout does not match plan");
    }
    const void* w(const std::string& n) const{return tensors.at(n);}
    const float* f(const std::string& n) const{return static_cast<const float*>(w(n));}
    void norm_to(const float* in,const float* weight,float* out,int rows=1,int cols=H){
        gpu::fast_norm_exact(in,weight,out,rows,cols,1e-6f,execution_stream);
    }
    template<class T>
    void dump(uint32_t position,const std::string& name,const T* device,size_t count,bool softcap=false){
        if(options.dump_dir.empty())return;
        auto dir=std::filesystem::path(options.dump_dir)/("token_"+std::to_string(position));
        std::filesystem::create_directories(dir);
        std::vector<T> values(count);check(hipMemcpyAsync(values.data(),device,count*4,hipMemcpyDeviceToHost,execution_stream));check(hipStreamSynchronize(execution_stream));
        std::ofstream file(dir/name,std::ios::binary);
        for(T value:values){
            if constexpr(std::is_same_v<T,float>){if(softcap)value=30.f*std::tanh(value/30.f);}
            uint32_t bits=std::bit_cast<uint32_t>(value);
            char bytes[4];for(int j=0;j<4;++j)bytes[j]=char((bits>>(8*j))&255);
            file.write(bytes,4);
        }
        if(!file)throw std::runtime_error("failed diagnostic tensor dump");
    }
    // All work uses the same ordered stream and the preallocated shared workspace.
    // Host-visible positions are committed by append only after GPU completion.
    template<bool Batched,bool Prefill=false>
    void run_model_plan(std::span<const DecodeInput> inputs,uint32_t serial_pos,bool compute_logits,uint32_t graph_bucket=0){
        const int n=int(inputs.size());
        const uint32_t pos=Prefill?serial_pos:(Batched?positions[inputs[0].session]:serial_pos);
        float* x=Prefill?pf.x:this->x;
        float* norm=Prefill?pf.norm:this->norm;
        float* q=Prefill?pf.q:this->q;
        float* k=Prefill?pf.k:this->k;
        float* v=Prefill?pf.v:this->v;
        float* att=Prefill?pf.att:this->att;
        float* tmp=Prefill?pf.tmp:this->tmp;
        float* dense=Prefill?pf.dense:this->dense;
        float* gate=Prefill?pf.gate:this->gate;
        float* up=Prefill?pf.up:this->up;
        float* router=Prefill?pf.router:this->router;
        float* route_weights=Prefill?pf.route_weights:this->route_weights;
        float* exgu=Prefill?pf.exgu:this->exgu;
        float* exact=Prefill?pf.exact:this->exact;
        float* exdown=Prefill?pf.exdown:this->exdown;
        float* moe=Prefill?pf.moe:this->moe;
        int32_t* ids=Prefill?pf.ids:this->ids;
        const uint32_t* device_positions=Prefill?pf.positions:batch_positions;
        auto project=[&](const void* w,const float* in,float* out,int rows,int cols){
            if constexpr(Prefill){
#ifdef G4_HAS_GGML_PREFILL
                if(options.prefill_backend==PrefillBackend::ggml)
                    ggml_prefill->project(w,in,out,n,rows,cols,nullptr,1,false,options.prefill_passes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
                else
#endif
                if(options.prefill_backend==PrefillBackend::wmma)
                    blas->enqueue_half(w,in,out,n,rows,cols,static_cast<uint32_t*>(wmma_status.p),execution_stream);
                else blas->enqueue(w,in,out,n,rows,cols,execution_stream);
            }
            else if(options.decode_rows_per_wave!=1 && gpu::linear_backend()==gpu::LinearBackend::packed4)
                gpu::fast_q4_matvec_variant(w,in,out,rows,cols,n,nullptr,1,cols,1,
                    options.decode_rows_per_wave==4?gpu::FastQ4Variant::rows4:gpu::FastQ4Variant::rows2,execution_stream);
            else if constexpr(Batched)gpu::q4_matvec_batch(w,in,out,rows,cols,n,execution_stream);
            else gpu::q4_matvec(w,in,out,rows,cols,execution_stream);
        };
        if constexpr(Batched)gpu::embedding_batch_q4(embedding,Prefill?pf.tokens:batch_tokens,x,V,H,n,execution_stream);
        else gpu::embedding_q4(embedding,x,V,H,inputs[0].token,execution_stream);
        gpu::scale(x,std::sqrt(float(H)),x,n*H,execution_stream);
        float* rope_table=Prefill?pf.rope_table:decode_rope_table;
        if constexpr(Batched)gpu::prepare_rope_tables(device_positions,n,rope_table,rope_factors,execution_stream);
        for(int l=0;l<30;++l){
            const auto& lw=layers[l];bool full=l%6==5;
            int dim=full?512:256,heads=full?2:8;
            if(l==0 || !options.dump_dir.empty())norm_to(x,static_cast<const float*>(lw.attn_norm_weight),norm,n);
            const bool fused_projection=!Prefill && gpu::linear_backend()==gpu::LinearBackend::packed4 && options.decode_rows_per_wave==1;
            if(fused_projection){
                const gpu::FastQ4Projection p[]={{lw.attn_q_weight,q,16*dim},{lw.attn_k_weight,k,heads*dim},{lw.attn_v_weight,v,heads*dim}};
                gpu::fast_q4_multi_project(p,full?2:3,norm,H,n,H,execution_stream);
            }else{
                project(lw.attn_q_weight,norm,q,16*dim,H);
                project(lw.attn_k_weight,norm,k,heads*dim,H);
                if(!full)project(lw.attn_v_weight,norm,v,heads*dim,H);
            }
            // V consumes the raw shared projection before K's learned norm and RoPE.
            const bool fused_qkv=Batched && !Prefill && options.fast_attention && options.dump_dir.empty();
            if(fused_qkv){
                for(int row=0;row<n;++row){
                auto [ck,cv]=kv[inputs[row].session][l];const auto capacity=full?options.context:local_capacity(options);
                gpu::fast_qkv_transform(q+row*16*dim,k+row*heads*dim,v+row*heads*dim,ck,cv,device_positions+row,rope_table+row*768,
                    static_cast<const float*>(lw.attn_q_norm_weight),static_cast<const float*>(lw.attn_k_norm_weight),
                    1,16,heads,dim,capacity,!full,options.kv_format==KvFormat::f32,full,execution_stream);
                }
            }else{
            if(full)check(hipMemcpyAsync(v,k,n*heads*dim*4,hipMemcpyDeviceToDevice,execution_stream));
            norm_to(q,static_cast<const float*>(lw.attn_q_norm_weight),q,n*16,dim);
            norm_to(k,static_cast<const float*>(lw.attn_k_norm_weight),k,n*heads,dim);
            gpu::rms_norm(v,nullptr,v,n*heads,dim,1e-6f,execution_stream);
            // The checkpoint encodes proportional global rotation in its factor table.
            const float* factors=full?rope_factors:nullptr;
            if constexpr(Batched)gpu::fast_qk_rope(q,k,n,16,heads,dim,rope_table,execution_stream);
            else gpu::rope_neox(q,q,16,dim,dim,pos,full?1000000.:10000.,factors,execution_stream);
            if constexpr(!Batched)gpu::rope_neox(k,k,heads,dim,dim,pos,full?1000000.:10000.,factors,execution_stream);
            }
            if constexpr(Prefill){
                const auto session=inputs[0].session;
                auto [ck,cv]=kv[session][l];
                const auto a=prefill_attention(options,full,pos,uint32_t(n));
                gpu::FastAttention fa;fa.query_heads=16;fa.kv_heads=heads;fa.key_dim=fa.value_dim=dim;
                fa.queries=n;fa.capacity=a.capacity;fa.position_upper_bound=pos+n;fa.window=a.window;fa.ring=a.ring;
                if(options.kv_format==KvFormat::f32){
                    gpu::kv_copy_prefill(k,v,static_cast<float*>(ck),static_cast<float*>(cv),heads,dim,dim,pos,n,a.capacity,a.ring,execution_stream);
                    if(options.fast_attention)gpu::fast_attention(q,static_cast<const float*>(ck),static_cast<const float*>(cv),device_positions,att,pf.attention,pf.attention_bytes,fa,execution_stream);
                    else gpu::attention_prefill(q,static_cast<const float*>(ck),static_cast<const float*>(cv),att,pf.attention,pf.attention_bytes,a,execution_stream);
                }else{
                    gpu::kv_copy_prefill(k,v,static_cast<__half*>(ck),static_cast<__half*>(cv),heads,dim,dim,pos,n,a.capacity,a.ring,execution_stream);
                    if(options.fast_attention)gpu::fast_attention(q,static_cast<const __half*>(ck),static_cast<const __half*>(cv),device_positions,att,pf.attention,pf.attention_bytes,fa,execution_stream);
                    else gpu::attention_prefill(q,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att,pf.attention,pf.attention_bytes,a,execution_stream);
                }
                if(!options.dump_dir.empty())for(int row=0;row<n;++row){
                    auto suffix="_layer_"+std::to_string(l)+".f32";
                    dump(pos+row,"key"+suffix,k+row*heads*dim,heads*dim);
                    dump(pos+row,"value"+suffix,v+row*heads*dim,heads*dim);
                    dump(pos+row,"query"+suffix,q+row*16*dim,16*dim);
                }
            }else if(fused_qkv && n>1){
                const auto capacity=full?options.context:local_capacity(options);
                gpu::FastAttention fa;fa.query_heads=16;fa.kv_heads=heads;fa.key_dim=fa.value_dim=dim;
                fa.queries=n;fa.capacity=capacity;fa.window=full?0:1024;fa.ring=!full;
                fa.splits=full?options.global_attention_splits:options.local_attention_splits;
                fa.separate_caches=true;
                const auto first=std::min_element(inputs.begin(),inputs.end(),[](auto a,auto b){return a.session<b.session;})->session;
                auto [ck,cv]=kv[first][l];
                const size_t width=options.kv_format==KvFormat::f32?4:2;
                uint32_t maximum=0;
                for(int row=0;row<n;++row){
                    maximum=std::max(maximum,positions[inputs[row].session]+1);
                    fa.cache_row_offsets[row]=(static_cast<const std::byte*>(kv[inputs[row].session][l].first)-static_cast<const std::byte*>(ck))/width;
                }
                fa.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):maximum;
                if(options.kv_format==KvFormat::f32)
                    gpu::fast_attention(q,static_cast<const float*>(ck),static_cast<const float*>(cv),device_positions,att,attention_work,attention_bytes,fa,execution_stream);
                else gpu::fast_attention(q,static_cast<const __half*>(ck),static_cast<const __half*>(cv),device_positions,att,attention_work,attention_bytes,fa,execution_stream);
            }else for(int row=0;row<n;++row){
                const auto session=inputs[row].session;
                const auto pos=Batched?positions[session]:serial_pos;
                const float* rowq=q+row*16*dim;
                const float* rowk=k+row*heads*dim;
                const float* rowv=v+row*heads*dim;
                float* rowatt=att+row*16*dim;
                auto [ck,cv]=kv[session][l];uint32_t capacity=full?options.context:local_capacity(options);
                if(!options.dump_dir.empty()){
                    const auto suffix="_layer_"+std::to_string(l)+".f32";
                    dump(pos,"key"+suffix,rowk,heads*dim);
                    dump(pos,"value"+suffix,rowv,heads*dim);
                    dump(pos,"query"+suffix,rowq,16*dim);
                }
                gpu::Attention a;a.query_heads=16;a.kv_heads=heads;a.key_dim=a.value_dim=dim;
                a.query_position=pos;a.kv_begin=full?0:(pos+1>capacity?pos+1-capacity:0);
                a.kv_end=pos+1;a.capacity=capacity;a.window=full?0:1024;a.ring=!full;
                if constexpr(Batched)if(graph_bucket){
                    a.kv_end=std::min(graph_bucket,options.context);
                    a.query_position=a.kv_end-1;
                    a.kv_begin=full?0:(a.kv_end>capacity?a.kv_end-capacity:0);
                    a.device_position=batch_positions+row;
                    if(!fused_qkv)gpu::kv_copy_dynamic(rowk,rowv,ck,cv,heads,dim,batch_positions+row,capacity,!full,
                                         options.kv_format==KvFormat::f32,execution_stream);
                }
                gpu::FastAttention fa;fa.query_heads=16;fa.kv_heads=heads;fa.key_dim=fa.value_dim=dim;
                fa.capacity=capacity;fa.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):pos+1;fa.window=a.window;fa.ring=a.ring;
                fa.splits=full?options.global_attention_splits:options.local_attention_splits;
                if(options.kv_format==KvFormat::f32){
                    if(!graph_bucket && !fused_qkv)gpu::kv_copy(rowk,rowv,static_cast<float*>(ck),static_cast<float*>(cv),heads,dim,dim,pos,capacity,!full,execution_stream);
                    if(options.fast_attention)gpu::fast_attention(rowq,static_cast<const float*>(ck),static_cast<const float*>(cv),batch_positions+row,rowatt,attention_work,attention_bytes,fa,execution_stream);
                    else gpu::attention_decode(rowq,static_cast<const float*>(ck),static_cast<const float*>(cv),rowatt,attention_work,attention_bytes,a,execution_stream);
                } else {
                    if(!graph_bucket && !fused_qkv)gpu::kv_copy(rowk,rowv,static_cast<__half*>(ck),static_cast<__half*>(cv),heads,dim,dim,pos,capacity,!full,execution_stream);
                    if(options.fast_attention)gpu::fast_attention(rowq,static_cast<const __half*>(ck),static_cast<const __half*>(cv),batch_positions+row,rowatt,attention_work,attention_bytes,fa,execution_stream);
                    else gpu::attention_decode(rowq,static_cast<const __half*>(ck),static_cast<const __half*>(cv),rowatt,attention_work,attention_bytes,a,execution_stream);
                }
            }
            if(!options.dump_dir.empty())for(int row=0;row<(Prefill?n:1);++row)
                dump(pos+row,"attention_layer_"+std::to_string(l)+".f32",att+row*16*dim,16*dim);
            if(!Prefill && full && options.repack_global_output)
                gpu::fast_q4_repacked_matvec(packed_output[l],gpu::fast_q4_repack_bytes(H,8192),att,tmp,H,8192,n,
                    nullptr,1,8192,1,gpu::FastQ4RepackVariant::split8,execution_stream);
            else project(lw.attn_output_weight,att,tmp,H,16*dim);
            gpu::fast_post_attention_norm_three_candidate(tmp,x,static_cast<const float*>(lw.post_attention_norm_weight),
                static_cast<const float*>(lw.ffn_norm_weight),static_cast<const float*>(lw.pre_ffw_norm_2_weight),
                static_cast<const float*>(lw.ffn_gate_inp_scale),x,norm,tmp,att,n,1e-6f,1/std::sqrt(float(H)),1,execution_stream);
            const bool parallel_dense=fused_projection && options.parallel_ffn && options.dump_dir.empty();
            const bool combined_dag=fused_projection && n==1 && options.fused_ffn_dag && options.dump_dir.empty();
            if(combined_dag)gpu::fast_q4_gate_up_router(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,
                static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,execution_stream);
            else if(parallel_dense){
                check(hipEventRecord(dense_ready,execution_stream));check(hipStreamWaitEvent(dense_stream,dense_ready,0));
                gpu::fast_q4_gate_up(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,n,H,dense_stream);
                gpu::q4_matvec_batch(lw.ffn_down_weight,gate,dense,H,2112,n,dense_stream);
                check(hipEventRecord(dense_done,dense_stream));
            }
            else if(fused_projection)gpu::fast_q4_gate_up(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,n,H,execution_stream);
            else{
                project(lw.ffn_gate_weight,norm,gate,2112,H);
                project(lw.ffn_up_weight,norm,up,2112,H);
                gpu::gelu_gate(gate,up,gate,n*2112,execution_stream);
            }
            const bool mixed_projection=fused_projection && !parallel_dense && !combined_dag;
            if(mixed_projection)gpu::fast_q4_down_router_ordered(lw.ffn_down_weight,gate,dense,H,2112,
                static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,n,2112,H,execution_stream);
            else if(!parallel_dense && !combined_dag)project(lw.ffn_down_weight,gate,dense,H,2112);
            const bool fused_finish=options.dump_dir.empty();
            if(!fused_finish)norm_to(dense,static_cast<const float*>(lw.post_ffw_norm_1_weight),dense,n);
            if(!mixed_projection && !combined_dag){
                if constexpr(Batched)gpu::f32_matvec_batch(static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,n,execution_stream);
                else gpu::f32_matvec(static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,execution_stream);
            }
            if(!Prefill)gpu::top8_batch_sort_candidate(router,128,ids,route_weights,n,1,execution_stream);
            else if constexpr(Batched)gpu::top8_batch_fast(router,128,ids,route_weights,n,execution_stream);
            else gpu::top8_fast(router,128,ids,route_weights,execution_stream);
            if(!options.dump_dir.empty())for(int row=0;row<(Prefill?n:1);++row){
                const auto suffix="_layer_"+std::to_string(l);
                dump(pos+row,"router_logits"+suffix+".f32",router+row*128,128);
                dump(pos+row,"router_ids"+suffix+".i32",ids+row*8,8);
                dump(pos+row,"router_weights"+suffix+".f32",route_weights+row*8,8);
            }
            bool grouped=false;
            if constexpr(Prefill)grouped=options.prefill_backend==PrefillBackend::wmma;
            const bool ggml_grouped=Prefill && options.prefill_backend==PrefillBackend::ggml;
            const bool fused_expert=!Prefill && gpu::linear_backend()==gpu::LinearBackend::packed4 && options.decode_rows_per_wave==1;
            if(combined_dag)gpu::fast_q4_dense_down_expert_gate_up(lw.ffn_down_weight,gate,dense,H,2112,
                lw.ffn_gate_up_exps_weight,tmp,ids,exact,128,8,704,H,execution_stream);
            else if(fused_expert)gpu::decode_q4_expert_gate_up_batch(lw.ffn_gate_up_exps_weight,tmp,ids,exact,128,8,704,H,n,execution_stream);
#ifdef G4_HAS_GGML_PREFILL
            else if(ggml_grouped)ggml_prefill->project(lw.ffn_gate_up_exps_weight,tmp,exgu,n,1408,H,ids,128,false,options.prefill_passes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(grouped){
                gpu::q4_wmma_build_routes(ids,wmma_routes.p,wmma_route_bytes,{n,128,8},execution_stream);
                gpu::q4_wmma_grouped(lw.ffn_gate_up_exps_weight,tmp,exgu,1408,H,false,wmma_routes.p,wmma_route_bytes,{n,128,8},
                    {gpu::Q4WmmaPrecision::exact_weight_half,static_cast<uint32_t*>(wmma_status.p)},execution_stream);
            }
            else if(options.decode_rows_per_wave!=1 && gpu::linear_backend()==gpu::LinearBackend::packed4)
                gpu::fast_q4_matvec_variant(lw.ffn_gate_up_exps_weight,tmp,exgu,1408,H,n*8,ids,128,H,8,
                    options.decode_rows_per_wave==4?gpu::FastQ4Variant::rows4:gpu::FastQ4Variant::rows2,execution_stream);
            else if constexpr(Batched)gpu::expert_batch_q4(lw.ffn_gate_up_exps_weight,tmp,ids,exgu,128,1408,H,n,false,execution_stream);
            else gpu::expert_q4(lw.ffn_gate_up_exps_weight,tmp,ids,exgu,128,8,1408,H,false,execution_stream);
            // Fused rows are [gate(704),up(704)] for each selected expert.
            if(fused_expert){}
            else if constexpr(Batched)gpu::gelu_expert(exgu,exact,n,704,execution_stream);
            else for(int e=0;e<8;++e)gpu::gelu_gate(exgu+e*1408,exgu+e*1408+704,exact+e*704,704,execution_stream);
            const bool fused_expert_down=fused_expert && fused_finish;
            if(fused_expert_down)gpu::decode_q4_expert_down_reduce_batch(lw.ffn_down_exps_weight,exact,ids,
                static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,moe,128,H,704,4,n,execution_stream);
#ifdef G4_HAS_GGML_PREFILL
            else if(ggml_grouped)ggml_prefill->project(lw.ffn_down_exps_weight,exact,exdown,n,H,704,ids,128,true,options.prefill_passes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(grouped)gpu::q4_wmma_grouped(lw.ffn_down_exps_weight,exact,exdown,H,704,true,wmma_routes.p,wmma_route_bytes,{n,128,8},
                    {gpu::Q4WmmaPrecision::exact_weight_half,static_cast<uint32_t*>(wmma_status.p)},execution_stream);
            else if constexpr(Batched)gpu::expert_batch_q4(lw.ffn_down_exps_weight,exact,ids,exdown,128,H,704,n,true,execution_stream);
            else gpu::expert_q4(lw.ffn_down_exps_weight,exact,ids,exdown,128,8,H,704,true,execution_stream);
            // Preserve the reference's rounding boundary: scale the expert down
            // projection output first, then multiply by its routing probability.
            // Google Gemma revision 9e1f741, gemma4/_moe.py lines 173-197.
            if(fused_finish){
                if(parallel_dense)check(hipStreamWaitEvent(execution_stream,dense_done,0));
                if(!fused_expert_down)gpu::fast_scale_reduce_experts(exdown,ids,static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,moe,n,128,execution_stream);
                gpu::fast_ffn_finish_next_norm_candidate(dense,moe,x,
                    static_cast<const float*>(lw.post_ffw_norm_1_weight),static_cast<const float*>(lw.post_ffw_norm_2_weight),
                    static_cast<const float*>(lw.post_ffw_norm_weight),static_cast<const float*>(lw.layer_output_scale_weight),
                    l==29?output_norm:static_cast<const float*>(layers[l+1].attn_norm_weight),x,norm,n,H,1e-6f,1,execution_stream);
                continue;
            }
            gpu::scale_expert_outputs(exdown,static_cast<const float*>(lw.ffn_down_exps_scale),ids,exdown,128,n,H,execution_stream);
            if(!options.dump_dir.empty()){
                // Retain this diagnostic product without using it for execution.
                gpu::scale_gather_batch(route_weights,static_cast<const float*>(lw.ffn_down_exps_scale),ids,router,128,n,execution_stream);
                for(int row=0;row<(Prefill?n:1);++row)
                    dump(pos+row,"router_scaled_weights_layer_"+std::to_string(l)+".f32",router+row*8,8);
            }
            if constexpr(Batched)gpu::reduceexpert(exdown,route_weights,moe,n,H,execution_stream);
            else gpu::expert_reduce(exdown,route_weights,moe,8,H,execution_stream);
            norm_to(moe,static_cast<const float*>(lw.post_ffw_norm_2_weight),moe,n);
            gpu::add(dense,moe,tmp,n*H,execution_stream);
            gpu::fast_norm_residual(tmp,static_cast<const float*>(lw.post_ffw_norm_weight),x,x,n,H,1e-6f,
                                    static_cast<const float*>(lw.layer_output_scale_weight),execution_stream);
            if(!options.dump_dir.empty())for(int row=0;row<(Prefill?n:1);++row)
                dump(pos+row,"layer_"+std::to_string(l)+".f32",x+row*H,Prefill?H:n*H);
        }
        if(!compute_logits)return;
        if constexpr(Prefill){
            // Only the last token needs a vocabulary projection. Copy its hidden
            // state into ordinary diagnostic storage after all chunk kernels.
            if(options.dump_dir.empty())check(hipMemcpyAsync(this->norm,norm+(n-1)*H,H*4,hipMemcpyDeviceToDevice,execution_stream));
            else norm_to(x+(n-1)*H,output_norm,this->norm);
            gpu::q4_matvec(embedding,this->norm,logit,V,H,execution_stream);
            const auto last=pos+n-1;
            if(!options.dump_dir.empty()){
                dump(last,"final_hidden.f32",this->norm,H);
                dump(last,"raw_logits.f32",logit,V);
                dump(last,"logits.f32",logit,V,true);
            }
            gpu::argmax_fast_checked(logit,V,next,attention_work,attention_bytes,nullptr,30.f,execution_stream);
            return;
        }
        if(!options.dump_dir.empty())norm_to(x,output_norm,norm,n);
        project(embedding,norm,logit,V,H);
        if(!options.dump_dir.empty()){
            dump(pos,"final_hidden.f32",norm,H);
            dump(pos,"raw_logits.f32",logit,V);
            dump(pos,"logits.f32",logit,V,true);
        }
        // FP32 softcap may collapse distinct logits to a tie; select after capping
        // to preserve the model's final-logit semantics and earliest-ID tie break.
        if constexpr(Batched)gpu::argmax_batch_fast_checked(logit,V,next,n,attention_work,attention_bytes,nullptr,30.f,execution_stream);
        else gpu::argmax_fast_checked(logit,V,next,attention_work,attention_bytes,nullptr,30.f,execution_stream);
    }
    void run_model(uint32_t session,uint32_t token,uint32_t pos,bool compute_logits){
        const DecodeInput input{session,token};
        if(options.fast_attention){
            check(hipMemcpyAsync(batch_tokens,&token,4,hipMemcpyHostToDevice,execution_stream));
            check(hipMemcpyAsync(batch_positions,&pos,4,hipMemcpyHostToDevice,execution_stream));
            // Stack upload values must remain live until their copies complete.
            check(hipStreamSynchronize(execution_stream));
            const auto saved=positions[session];positions[session]=pos;
            try{run_model_plan<true>(std::span(&input,1),pos,compute_logits);}catch(...){positions[session]=saved;throw;}
            positions[session]=saved;return;
        }
        run_model_plan<false>(std::span(&input,1),pos,compute_logits);
    }
    void run_model_batch(std::span<const DecodeInput> inputs){
        if(!options.decode_graph){run_model_plan<true>(inputs,0,true);return;}
        if(!options.dump_dir.empty())throw std::invalid_argument("graph execution cannot emit intermediate tensor dumps");
        uint32_t maximum=0,bucket=256;
        uint64_t signature=inputs.size();
        for(auto input:inputs){maximum=std::max(maximum,positions[input.session]+1);signature=(signature<<3)|(input.session+1);}
        while(bucket<maximum)bucket*=2;
        const uint64_t key=(signature<<32)|(uint64_t(bucket)<<2)|uint64_t(gpu::linear_backend());
        auto found=decode_graphs.find(key);
        if(found==decode_graphs.end()){
            hipGraph_t graph=nullptr;
            check(hipStreamBeginCapture(execution_stream,hipStreamCaptureModeThreadLocal));
            try {run_model_plan<true>(inputs,0,true,bucket);}
            catch(...){(void)hipStreamEndCapture(execution_stream,&graph);if(graph)(void)hipGraphDestroy(graph);throw;}
            check(hipStreamEndCapture(execution_stream,&graph));
            hipGraphExec_t executable=nullptr;
            const auto status=hipGraphInstantiate(&executable,graph,nullptr,nullptr,0);
            (void)hipGraphDestroy(graph);check(status);
            found=decode_graphs.emplace(key,executable).first;
        }
        check(hipGraphLaunch(found->second,execution_stream));
    }
    std::vector<uint32_t> append_batch(std::span<const DecodeInput> inputs){
        if(inputs.empty() || inputs.size()>options.sessions)
            throw std::invalid_argument("batch size must be 1..configured sessions");
        std::array<bool,4> seen{};
        std::array<uint32_t,4> tokens{}, starts{};
        for(size_t row=0;row<inputs.size();++row){
            const auto [session,token]=inputs[row];
            if(session>=positions.size())throw std::out_of_range("session ID");
            if(seen[session])throw std::invalid_argument("duplicate batch session");
            seen[session]=true;
            if(failed_sessions[session])throw std::logic_error("session execution failed; reset required");
            validate_request(options.context-positions[session],std::span(&token,1),0);
            tokens[row]=token;starts[row]=positions[session];
        }
        // Allocate host results before enqueuing or invalidating diagnostics.
        std::vector<uint32_t> result(inputs.size());
        std::array<int32_t,4> chosen{};
        valid_logits=false;batch_rows=0;
        try {
            check(hipMemcpyAsync(batch_tokens,tokens.data(),inputs.size()*4,hipMemcpyHostToDevice,execution_stream));
            check(hipMemcpyAsync(batch_positions,starts.data(),inputs.size()*4,hipMemcpyHostToDevice,execution_stream));
            run_model_batch(inputs);
            // The only completion/readback in the production batch path.
            check(hipMemcpyAsync(chosen.data(),next,inputs.size()*4,hipMemcpyDeviceToHost,execution_stream));check(hipStreamSynchronize(execution_stream));
            for(size_t row=0;row<inputs.size();++row){
                if(chosen[row]<0 || chosen[row]>=int32_t(V))throw std::runtime_error("nonfinite model logits");
                result[row]=uint32_t(chosen[row]);
            }
            for(size_t row=0;row<inputs.size();++row)positions[inputs[row].session]=starts[row]+1;
            batch_rows=uint32_t(inputs.size());valid_logits=batch_rows==1;
            return result;
        } catch(...) {
            for(const auto& input:inputs)failed_sessions[input.session]=true;
            (void)hipStreamSynchronize(execution_stream);
            throw;
        }
    }
    uint32_t append(uint32_t session,std::span<const uint32_t> tokens,bool use_prefill=false){
        if((options.decode_graph || options.fast_attention) && !use_prefill && tokens.size()==1){
            const DecodeInput input{session,tokens[0]};return append_batch(std::span(&input,1))[0];
        }
        if(session>=positions.size())throw std::out_of_range("session ID");
        if(failed_sessions[session])throw std::logic_error("session execution failed; reset required");
        const auto start=positions[session];
        validate_request(options.context-start,tokens,0);
        // Host upload storage lives until the final completion. No chunk reuses
        // host position storage while its asynchronous copy may be outstanding.
        std::vector<uint32_t> starts;
        const bool chunked=use_prefill && options.prefill_backend!=PrefillBackend::sequential;
        if(chunked){starts.resize(tokens.size());for(size_t i=0;i<tokens.size();++i)starts[i]=start+uint32_t(i);}
        valid_logits=false;batch_rows=0;
        try {
            if(chunked){
                if(wmma_status.p)check(hipMemsetAsync(wmma_status.p,0,4,execution_stream));
                for(size_t i=0;i<tokens.size();i+=options.prefill_chunk){
                    const auto count=std::min<size_t>(options.prefill_chunk,tokens.size()-i);
                    check(hipMemcpyAsync(pf.tokens,tokens.data()+i,count*4,hipMemcpyHostToDevice,execution_stream));
                    check(hipMemcpyAsync(pf.positions,starts.data()+i,count*4,hipMemcpyHostToDevice,execution_stream));
                    std::array<DecodeInput,512> inputs{};
                    for(size_t row=0;row<count;++row)inputs[row]={session,tokens[i+row]};
                    run_model_plan<true,true>(std::span(inputs).first(count),start+uint32_t(i),i+count==tokens.size());
                }
            }else for(size_t i=0;i<tokens.size();++i)
                run_model(session,tokens[i],start+uint32_t(i),i+1==tokens.size());
            // This single synchronous readback completes all tokens in the chunk.
            int32_t chosen=-1;check(hipMemcpyAsync(&chosen,next,sizeof(chosen),hipMemcpyDeviceToHost,execution_stream));check(hipStreamSynchronize(execution_stream));
            if(chunked && wmma_status.p){
                uint32_t status=0;check(hipMemcpy(&status,wmma_status.p,4,hipMemcpyDeviceToHost));
                if(status)throw std::runtime_error("WMMA numerical status="+std::to_string(status));
            }
            if(chosen<0 || chosen>=int32_t(V))throw std::runtime_error("nonfinite model logits");
            positions[session]=start+uint32_t(tokens.size());
            valid_logits=true;
            return uint32_t(chosen);
        } catch(...) {
            // A partial ring write can overwrite old KV. Drain before allowing a
            // different session to reuse scratch; reset checks stream health again.
            failed_sessions[session]=true;
            (void)hipStreamSynchronize(execution_stream);
            throw;
        }
    }
    std::vector<uint32_t> decode_fixed(uint32_t session,uint32_t token,uint32_t steps){
        if(!options.decode_graph || options.sessions!=1 || session!=0 || options.diagnostic_name.empty() || steps==0)
            throw std::invalid_argument("fixed GPU decode requires a named single-session graph diagnostic");
        if(failed_sessions[session])throw std::logic_error("reset failed session before decode");
        if(token>=V || steps>options.context-positions[session])throw std::invalid_argument("fixed decode exceeds capacity");
        Buffer outputs(size_t(steps)*4);std::vector<uint32_t> result(steps);
        const auto start=positions[session];
        check(hipMemcpyAsync(batch_tokens,&token,4,hipMemcpyHostToDevice,execution_stream));
        check(hipMemcpyAsync(batch_positions,&start,4,hipMemcpyHostToDevice,execution_stream));
        valid_logits=false;batch_rows=0;
        try{
            for(uint32_t i=0;i<steps;++i){
                const DecodeInput input{session,token};positions[session]=start+i;
                run_model_batch(std::span(&input,1));
                gpu::advance_decode(next,batch_tokens,batch_positions,static_cast<uint32_t*>(outputs.p),i,execution_stream);
            }
            check(hipMemcpyAsync(result.data(),outputs.p,size_t(steps)*4,hipMemcpyDeviceToHost,execution_stream));
            check(hipStreamSynchronize(execution_stream));
            for(auto value:result)if(value>=V)throw std::runtime_error("nonfinite fixed decode output");
            positions[session]=start+steps;valid_logits=true;batch_rows=1;return result;
        }catch(...){positions[session]=start;failed_sessions[session]=true;(void)hipStreamSynchronize(execution_stream);throw;}
    }
    void reset(uint32_t session){
        if(session>=positions.size())throw std::out_of_range("session ID");
        if(failed_sessions[session])check(hipStreamSynchronize(execution_stream));
        positions[session]=0;failed_sessions[session]=false;valid_logits=false;batch_rows=0;
    }
};
Model::Model(const GgufReader& r,ModelOptions o):impl_(std::make_unique<Impl>(r,std::move(o))){}
Model::~Model()=default;
Model::Model(Model&&) noexcept=default;
Model& Model::operator=(Model&&) noexcept=default;
const ModelInspection& Model::inspection() const{return impl_->plan;}
void Model::reset(uint32_t s){impl_->reset(s);}
uint32_t Model::position(uint32_t s) const{return impl_->positions.at(s);}
bool Model::is_stop(uint32_t t) const noexcept{
    return std::find(impl_->stop_ids.begin(),impl_->stop_ids.end(),t)!=impl_->stop_ids.end();
}
uint32_t Model::step(uint32_t s,uint32_t t){return impl_->append(s,std::span<const uint32_t>(&t,1));}
std::vector<uint32_t> Model::step_batch(std::span<const DecodeInput> inputs){return impl_->append_batch(inputs);}
std::vector<uint32_t> Model::decode_fixed(uint32_t session,uint32_t token,uint32_t steps){return impl_->decode_fixed(session,token,steps);}
std::vector<float> Model::batch_logits() const {
    if(!impl_->batch_rows)throw std::logic_error("no completed batch logits");
    std::vector<float> result(size_t(impl_->batch_rows)*V);
    check(hipMemcpy(result.data(),impl_->logit,result.size()*sizeof(float),hipMemcpyDeviceToHost));
    return result;
}
uint32_t Model::prefill(uint32_t s,std::span<const uint32_t> tokens){return impl_->append(s,tokens,true);}
GenerationResult Model::generate(uint32_t s,std::span<const uint32_t> prompt,uint32_t n){
    validate_request(impl_->options.context,prompt,n);reset(s);GenerationResult result;
    if(!n)return result;
    auto start=std::chrono::steady_clock::now();
    uint32_t token=prefill(s,prompt);
    auto prefilled=std::chrono::steady_clock::now();
    result.prefill_seconds=std::chrono::duration<double>(prefilled-start).count();
    for(uint32_t i=0;i<n;++i){
        result.tokens.push_back(token);
        if(is_stop(token)){result.stopped_eos=true;break;}
        if(i+1<n)token=step(s,token);
    }
    result.decode_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-prefilled).count();return result;
}
std::vector<float> Model::logits() const {
    if(!impl_->valid_logits)throw std::logic_error("no completed step logits");
    std::vector<float> v(V);check(hipMemcpy(v.data(),impl_->logit,V*4,hipMemcpyDeviceToHost));return v;
}
std::vector<float> Model::forward_logits(uint32_t session,uint32_t token) {
    step(session,token);return logits();
}
std::vector<float> Model::final_hidden() const {
    if(!impl_->valid_logits)throw std::logic_error("no completed step hidden state");
    std::vector<float> result(H);check(hipMemcpy(result.data(),impl_->norm,H*4,hipMemcpyDeviceToHost));return result;
}
} // namespace g4
