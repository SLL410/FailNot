#include "g4/model.hpp"
#include "g4/model_engine.hpp"
#include "g4/models/gemma4_31b.hpp"
#include "g4/models/gemma4_31b_mtp.hpp"
#include "g4/models/gemma4_26b_mtp.hpp"
#include "g4/models/qwen4_35b.hpp"
#include "g4/kernels.hpp"
#ifdef G4_HAS_GEMMA4_26B
#include "g4/models/gemma4_26b_verify_attn.hpp"
#include "g4/models/gemma4_26b_verify_linear.hpp"
#include "reference_fp16.hpp"
#include "g4/batch_kernels.hpp"
#include "g4/blas.hpp"
#include "g4/blas_attention.hpp"
#include "g4/prefill_kernels.hpp"
#include "g4/fast_misc.hpp"
#include "g4/fast_attention.hpp"
#include "g4/prefill_wmma.hpp"
#include "g4/decode_control.hpp"
#include "g4/fast_linear.hpp"
#include "g4/decode_qkv.hpp"
#include "g4/decode_gqa.hpp"
#include "g4/decode_wmma.hpp"
#include "g4/kv_quant.hpp"
#include "g4/cpu_moe_q4.hpp"
#include "g4/gemma4_expert_prior.hpp"
#include "g4/ggml_prefill.hpp"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <malloc.h>
#endif
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <bit>
#include <fstream>
#include <filesystem>
#include <type_traits>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

// Original native execution plan. Equation/storage cross-check (not a runtime dependency):
// ggml-org/llama.cpp 9214bdb554544c35e4a9e2c2e8b75d8cfee330ab,
// src/models/gemma4.cpp and conversion/gemma.py. No engine is invoked or linked.
namespace g4 {
namespace {
uint64_t plus(uint64_t a,uint64_t b) {
    if(b>UINT64_MAX-a) throw std::overflow_error("model memory sum overflow");
    return a+b;
}
void validate_parallel_options(const ParallelConfig& parallel, bool apply_device) {
    if(parallel.mode!=ParallelMode::single) {
        throw std::invalid_argument(
            std::string("parallel mode '")+parallel_mode_name(parallel.mode)+
            "' is not supported yet; only ParallelMode::single is currently implemented");
    }
    if(parallel.tp_size>1u || parallel.pp_size>1u) {
        throw std::invalid_argument(
            "multi-GPU tp_size/pp_size > 1 is not supported yet; only single-GPU execution is implemented");
    }
    if(parallel.device_ids.size()>1u) {
        throw std::invalid_argument(
            "multi-GPU device_ids (> 1 device) is not supported yet; specify at most one device_id");
    }
    if(parallel.device_ids.size()==1u) {
        if(parallel.device_ids[0]<0)
            throw std::invalid_argument("parallel.device_ids[0] must be >= 0");
        if(apply_device) {
            const hipError_t err=hipSetDevice(parallel.device_ids[0]);
            if(err!=hipSuccess) {
                throw std::runtime_error(
                    std::string("hipSetDevice(")+std::to_string(parallel.device_ids[0])+
                    ") failed: "+hipGetErrorString(err));
            }
        }
    }
}
#ifdef G4_HAS_GEMMA4_26B
constexpr uint32_t V=262144;
constexpr uint32_t H=2816;
constexpr uint32_t kLocalAttentionWindow=1024;
constexpr uint64_t kExpertGateUpBytes=1408ull*(H/32u)*18ull; // 2,230,272 B
constexpr uint64_t kExpertDownBytes=uint64_t(H)*(704u/32u)*18ull; // 1,115,136 B
constexpr uint64_t kExpertTotalBytes=kExpertGateUpBytes+kExpertDownBytes; // 3,345,408 B (~3.190 MiB)
constexpr uint32_t kOffloadDmaBatch=8u;
constexpr uint32_t kOffloadCpuScatterChunk=128u;
constexpr int16_t kElasticResidentSlot=30000;
constexpr int16_t kElasticEvictedSlot=-30000;
constexpr auto kElasticReclaimCooldown=std::chrono::seconds(2);
struct ElasticSlabGeometry {
    uint32_t pages_per_slab=0;
    uint32_t experts_per_slab=0;
    uint64_t plane_k_bytes=0;
    uint64_t plane_v_bytes=0;
    uint64_t slab_bytes=0;
    size_t vmm_gran=0;
};
bool query_vmm_granularity(int& dev_out,size_t& gran_out){
    int dev=0;
    if(hipGetDevice(&dev)!=hipSuccess)return false;
    int supported=0;
    if(hipDeviceGetAttribute(&supported,hipDeviceAttributeVirtualMemoryManagementSupported,dev)!=hipSuccess || !supported)
        return false;
    hipMemAllocationProp prop{};
    prop.type=hipMemAllocationTypePinned;
    prop.location.type=hipMemLocationTypeDevice;
    prop.location.id=dev;
    size_t gran=0;
    if(hipMemGetAllocationGranularity(&gran,&prop,hipMemAllocationGranularityMinimum)!=hipSuccess || gran==0)
        return false;
    dev_out=dev;
    gran_out=gran;
    return true;
}
ElasticSlabGeometry compute_elastic_slab_geometry(KvFormat kv_k_fmt,KvFormat kv_v_fmt,size_t vmm_gran){
    ElasticSlabGeometry g{};
    g.vmm_gran=vmm_gran;
    const uint64_t k_pg=uint64_t(kKvPageTokens)*kv_token_bytes(kv_k_fmt,2u,512u);
    const uint64_t v_pg=uint64_t(kKvPageTokens)*kv_token_bytes(kv_v_fmt,2u,512u);
    const uint64_t per_page_all5=5ull*(k_pg+v_pg);
    uint64_t step_p=1;
    while(((step_p*k_pg)%vmm_gran)!=0 || ((step_p*v_pg)%vmm_gran)!=0){
        ++step_p;
        if(step_p>4096)return g;
    }
    const uint64_t target_bytes=32ull<<20; // >=32 MiB/slab => >=9 experts/slab, >=90% packing efficiency
    const uint64_t step_bytes=step_p*per_page_all5;
    const uint64_t mult=std::max<uint64_t>(1ull,(target_bytes+step_bytes-1ull)/step_bytes);
    const uint64_t pages=mult*step_p;
    g.pages_per_slab=uint32_t(pages);
    g.plane_k_bytes=pages*k_pg;
    g.plane_v_bytes=pages*v_pg;
    g.slab_bytes=5ull*(g.plane_k_bytes+g.plane_v_bytes);
    g.experts_per_slab=uint32_t(g.slab_bytes/kExpertTotalBytes);
    return g;
}
uint64_t offload_device_workspace_bytes(const ModelOptions& o,uint32_t k_off){
    if(k_off==0)return 0;
    const uint64_t max_rows=std::max<uint64_t>(o.sessions,o.prefill_backend!=PrefillBackend::sequential?1280ull:4ull);
    uint64_t meta=0;
    // hot_tok, hot_slot, hot_out, wmma_ids[2], cold_out_slots (each int32[max_rows*8])
    meta+=6ull*((max_rows*8ull*4ull+255ull)&~255ull);
    // cold_out scatter staging [128, H] FP32 (~1.375 MiB)
    meta+=((uint64_t(kOffloadCpuScatterChunk)*H*4ull+255ull)&~255ull);
    // Pointer tables d_gu_ptrs[30][128], d_dn_ptrs[30][128], d_expert_hits[30][128],
    // d_has_cold[30], d_step_seq[1], d_timeout_flag[1] (~77 KiB)
    meta+=((30ull*128ull*sizeof(void*)+255ull)&~255ull)*2ull;
    meta+=((30ull*128ull*sizeof(uint32_t)+255ull)&~255ull);
    meta+=((64ull*sizeof(uint32_t)+255ull)&~255ull);
    if(o.prefill_backend!=PrefillBackend::sequential){
        // Double-buffered DMA staging: 2 * kOffloadDmaBatch experts (~51.05 MiB)
        meta+=2ull*((uint64_t(kOffloadDmaBatch)*kExpertGateUpBytes+255ull)&~255ull);
        meta+=2ull*((uint64_t(kOffloadDmaBatch)*kExpertDownBytes+255ull)&~255ull);
    }
    return meta;
}
// Computes globally optimal per-layer non-uniform offload placement from Gemma 4's
// empirical expert frequency prior (total offloaded experts == 30 * k_off_avg).
// Gives flatter layers (e.g. L0/L29) more GPU slots and offloads more from ultra-skewed layers.
void compute_offload_placement(uint32_t k_off_avg,
                               std::array<uint32_t,30>& k_off_layer,
                               std::array<std::array<bool,128>,30>& is_off){
    k_off_layer.fill(0);
    for(auto& row:is_off)row.fill(false);
    if(k_off_avg==0)return;
    if(k_off_avg>=128){
        k_off_layer.fill(128);
        for(auto& row:is_off)row.fill(true);
        return;
    }
    struct Entry { uint16_t freq; uint8_t l; uint8_t e; };
    std::array<Entry,30*128> all{};
    size_t idx=0;
    for(uint8_t l=0;l<30;++l){
        for(uint8_t e=0;e<128;++e){
            all[idx++]={kGemma4ExpertPrior[l][e],l,e};
        }
    }
    std::stable_sort(all.begin(),all.end(),[](const Entry& a,const Entry& b){
        return a.freq<b.freq;
    });
    const size_t total_off=size_t(k_off_avg)*30u;
    for(size_t i=0;i<total_off;++i){
        is_off[all[i].l][all[i].e]=true;
        ++k_off_layer[all[i].l];
    }
}
bool query_coherent_mailbox_supported() noexcept {
    int dev=0;
    if(hipGetDevice(&dev)!=hipSuccess)return false;
    int supported=0;
    if(hipDeviceGetAttribute(&supported,hipDeviceAttributeHostNativeAtomicSupported,dev)!=hipSuccess || !supported)
        return false;
    return true;
}
struct CoherentMailboxBuf {
    gpu::OffloadMailboxLayer* host=nullptr;
    gpu::OffloadMailboxLayer* dev=nullptr;
    CoherentMailboxBuf()=default;
    explicit CoherentMailboxBuf(size_t count){
        if(!count)return;
        if(!query_coherent_mailbox_supported())
            throw std::runtime_error("device does not support host-native coherent atomics");
        const size_t bytes=count*sizeof(gpu::OffloadMailboxLayer);
        const auto err=hipHostMalloc(reinterpret_cast<void**>(&host),bytes,
                                     hipHostMallocCoherent|hipHostMallocMapped);
        if(err!=hipSuccess)throw std::runtime_error(std::string("hipHostMalloc(Coherent) failed: ")+hipGetErrorString(err));
        std::memset(host,0,bytes);
        const auto err2=hipHostGetDevicePointer(reinterpret_cast<void**>(&dev),host,0);
        if(err2!=hipSuccess){
            (void)hipHostFree(host);host=nullptr;
            throw std::runtime_error(std::string("hipHostGetDevicePointer failed: ")+hipGetErrorString(err2));
        }
    }
    ~CoherentMailboxBuf(){if(host)(void)hipHostFree(host);}
    CoherentMailboxBuf(const CoherentMailboxBuf&)=delete;
    CoherentMailboxBuf& operator=(const CoherentMailboxBuf&)=delete;
    CoherentMailboxBuf(CoherentMailboxBuf&& o) noexcept : host(o.host),dev(o.dev){o.host=nullptr;o.dev=nullptr;}
    CoherentMailboxBuf& operator=(CoherentMailboxBuf&& o) noexcept {
        if(this!=&o){if(host)(void)hipHostFree(host);host=o.host;dev=o.dev;o.host=nullptr;o.dev=nullptr;}
        return *this;
    }
};
struct PinnedHostBuf {
    void* p=nullptr;
    size_t bytes=0;
    bool hip_pinned=false;
    PinnedHostBuf()=default;
    explicit PinnedHostBuf(size_t n):bytes(n){
        if(!n)return;
        if(hipHostMalloc(&p,n,hipHostMallocDefault)==hipSuccess){
            hip_pinned=true;
        }else{
            (void)hipGetLastError();
            const size_t aligned_n=(n+63u)&~size_t(63u);
#ifdef _WIN32
            p=_aligned_malloc(aligned_n,64);
#else
            p=std::aligned_alloc(64,aligned_n);
#endif
            if(!p)throw std::bad_alloc();
            hip_pinned=false;
        }
    }
    ~PinnedHostBuf(){reset();}
    PinnedHostBuf(const PinnedHostBuf&)=delete;
    PinnedHostBuf& operator=(const PinnedHostBuf&)=delete;
    PinnedHostBuf(PinnedHostBuf&& o) noexcept:p(o.p),bytes(o.bytes),hip_pinned(o.hip_pinned){
        o.p=nullptr;o.bytes=0;o.hip_pinned=false;
    }
    PinnedHostBuf& operator=(PinnedHostBuf&& o) noexcept{
        if(this!=&o){reset();p=o.p;bytes=o.bytes;hip_pinned=o.hip_pinned;o.p=nullptr;o.bytes=0;o.hip_pinned=false;}
        return *this;
    }
    void reset() noexcept{
        if(!p)return;
        if(hip_pinned)(void)hipHostFree(p);
#ifdef _WIN32
        else _aligned_free(p);
#else
        else std::free(p);
#endif
        p=nullptr;bytes=0;hip_pinned=false;
    }
};
bool parse_expert_tensor_name(std::string_view name,int& layer_out,bool& is_gate_up_out){
    if(name.rfind("blk.",0)!=0)return false;
    const size_t dot=name.find('.',4);
    if(dot==std::string_view::npos)return false;
    int l=0;
    for(size_t i=4;i<dot;++i){
        if(name[i]<'0' || name[i]>'9')return false;
        l=l*10+(name[i]-'0');
    }
    if(l<0 || l>=30)return false;
    const std::string_view tail=name.substr(dot+1);
    if(tail=="ffn_gate_up_exps.weight"){layer_out=l;is_gate_up_out=true;return true;}
    if(tail=="ffn_down_exps.weight"){layer_out=l;is_gate_up_out=false;return true;}
    return false;
}
uint32_t local_attention_begin(uint32_t position) {
    return position>=kLocalAttentionWindow ? position-(kLocalAttentionWindow-1) : 0;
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
bool env_flag(const char* name,bool fallback) {
    const char* v=std::getenv(name);
    if(!v || !*v)return fallback;
    return std::strcmp(v,"0")!=0 && std::strcmp(v,"false")!=0 && std::strcmp(v,"off")!=0;
}
int env_tristate(const char* name) {
    const char* v=std::getenv(name);
    if(!v || !*v)return -1;
    return (std::strcmp(v,"0")!=0 && std::strcmp(v,"false")!=0 && std::strcmp(v,"off")!=0)?1:0;
}
int env_int(const char* name,int fallback,int lo,int hi) {
    const char* v=std::getenv(name);
    if(!v || !*v)return fallback;
    const int x=std::atoi(v);
    return x>=lo && x<=hi?x:fallback;
}
size_t expert_workspace(uint32_t rows) {
    const int n=int(rows);
    if(n>1024)
        return gpu::q4_wmma_routed_fragment_bytes_large(704,true,{n,128,8});
    if(n>=257 || env_int("G4_FP16_PREFILL_FAST_WMMA",1,0,2)>0)
        return gpu::q4_wmma_routed_fragment_bytes(704,true,{n,128,8});
    return gpu::q4_wmma_route_workspace_bytes({n,128,8});
}
uint32_t prefill_lane_rows(const ModelOptions& o, bool is_second_lane = false) {
    const uint32_t base=std::min(o.prefill_chunk,o.context);
    if(is_second_lane || o.prefill_backend!=PrefillBackend::wmma ||
       o.prefill_chunk<512 || o.vision_max_tokens<=o.prefill_chunk)
        return base;
    // Expand primary prefill lane up to min(context, 1280, vision_max_tokens + 128)
    // so 1120-tier coalesced image spans execute in a single batch (zero tail MoE scan),
    // while text-only and <=560 tiers remain at +0 B VRAM.
    const uint32_t target=std::min<uint32_t>({o.context,1280u,o.vision_max_tokens+128u});
    return std::max(base,target);
}
bool can_overlap_chunks(const ModelOptions& o){
    return o.prefill_backend==PrefillBackend::wmma && o.tiled_prefill_attention && o.dump_dir.empty() && o.context>=2*o.prefill_chunk && o.prefill_chunk>=256;
}
uint32_t local_capacity(const ModelOptions& o) {
    // KV writes complete attention one query subtile at a time. Later
    // subtiles cannot overwrite keys still needed by an earlier subtile.
    return std::min(o.context,kLocalAttentionWindow+(o.prefill_backend!=PrefillBackend::sequential?std::min(o.prefill_chunk,512u)-1:0));
}
gpu::PrefillAttention prefill_attention(const ModelOptions& o,bool full,uint32_t start,uint32_t n) {
    gpu::PrefillAttention a;
    a.query_heads=16;a.kv_heads=full?2:8;a.key_dim=a.value_dim=full?512:256;
    a.start_position=start;a.N=int(n);a.kv_end=start+n;
    a.kv_begin=full?0:local_attention_begin(start);
    a.capacity=full?o.context:local_capacity(o);a.window=full?0:kLocalAttentionWindow;a.ring=!full;
    a.max_splits=64;
    return a;
}
gpu::BlasAttentionConfig blas_attention_config(const ModelOptions& o) {
    gpu::BlasAttentionConfig c{};
    c.enabled=o.tiled_prefill_attention;
    c.max_queries=int(std::min({o.context,o.prefill_chunk,512u}));
    c.include_local=true;
    const bool kv_not_f32=o.effective_kv_k_format()!=KvFormat::f32 && o.effective_kv_v_format()!=KvFormat::f32;
    const bool fast_wmma=kv_not_f32 &&
        env_int("G4_FP16_PREFILL_FAST_WMMA",1,0,2)>0 &&
        env_flag("G4_FAST_WMMA_ONLINE_ATTN",true);
    if(fast_wmma) {
        c.online_softmax=true;
        if(c.max_queries>=64 && env_flag("G4_GLOBAL_ATTN_WMMA",true) && env_flag("G4_LOCAL_ATTN_WMMA",true)) {
            c.blas_workspace_bytes=4ull<<20;
        }
    }
    return c;
}
uint64_t prefill_attention_bytes(const ModelOptions& o) {
    const auto n=std::min({o.context,o.prefill_chunk,512u});
    if(o.prefill_backend==PrefillBackend::rocblas && o.kv_format==KvFormat::f16 && !o.fast_attention)
        return size_t(o.context)*16*sizeof(float);
    if(o.tiled_prefill_attention)
        return gpu::BlasAttention::workspace_bytes(blas_attention_config(o));
    if(o.fast_attention){
        // A short final chunk can select more KV splits than a full chunk.
        size_t peak=0;
        for(uint32_t rows=1;rows<=n;++rows)
            peak=std::max(peak,gpu::fast_attention_workspace_bytes(rows,16,512,o.context));
        return peak;
    }
    // Ask the kernel API for both worst resident ranges, including its exact
    // split rounding. Admission and the allocated region use this same value.
    return std::max(gpu::attention_prefill_workspace_bytes(prefill_attention(o,true,o.context-n,n)),
                    gpu::attention_prefill_workspace_bytes(prefill_attention(o,false,o.context-n,n)));
}
struct DecodeAttnConfig {
    bool single_pass=false;
    int local_single_splits=32,global_single_splits=32;
    bool wave_local=false,wave_global=true,local32_u4=false;
    int local_wave_splits=16,global_wave_splits=96,global_wave_mode=8;
};
void decode_attention_f16(const float* q,const __half* k,const __half* v,const uint32_t* positions,
                          float* out,void* workspace,size_t bytes,const gpu::FastAttention& a,
                          uint32_t* counters,const DecodeAttnConfig& cfg,hipStream_t stream) {
    if(cfg.single_pass && counters && a.queries>=1 && a.queries<=4) {
        if(a.window==1024 && a.key_dim==256 && a.value_dim==256 && a.kv_heads==8 &&
           uintptr_t(k)%16==0 && uintptr_t(v)%16==0) {
            bool aligned8=true;
            if(a.separate_caches)for(int r=0;r<a.queries;++r)aligned8=aligned8 && a.cache_row_offsets[r]%8==0;
            if(aligned8) {
                auto sa=a;
                sa.splits=cfg.local_single_splits;
                while(sa.splits>1 && gpu::fast_attention_workspace_bytes(sa)>bytes)sa.splits/=2;
                return gpu::fast_attention_local_single(q,k,v,positions,out,workspace,bytes,sa,counters,stream);
            }
        }
        if(a.window==0 && !a.ring && a.key_dim==512 && a.value_dim==512 && a.kv_heads==2) {
            auto sa=a;
            sa.splits=cfg.global_single_splits;
            while(sa.splits>1 && gpu::fast_attention_workspace_bytes(sa)>bytes)sa.splits/=2;
            return gpu::fast_attention_gqa_single(q,k,v,positions,out,workspace,bytes,sa,counters,stream);
        }
    }
    // Wave 3/4a decode attention paths.
    if(cfg.wave_local && a.window==1024 && a.key_dim==256 && a.value_dim==256 &&
       a.kv_heads==8 && a.queries>=1 && a.queries<=4) {
        auto sa=a;
        sa.splits=cfg.local_wave_splits;
        while(sa.splits>1 && gpu::fast_attention_workspace_bytes(sa)>bytes)sa.splits/=2;
        return gpu::fast_attention_local_wave2(q,k,v,positions,out,workspace,bytes,sa,stream);
    }
    if(cfg.local32_u4 && a.window==1024 && a.key_dim==256 && a.value_dim==256 &&
       a.kv_heads==8 && a.queries>=1 && a.queries<=4 && a.splits==32) {
        return gpu::fast_attention_local32_u4(q,k,v,positions,out,workspace,bytes,a,stream);
    }
    if((cfg.wave_global || a.page_table) && a.window==0 && !a.ring && a.key_dim==512 && a.value_dim==512 &&
       a.kv_heads==2 && a.queries>=1 && a.queries<=4) {
        auto sa=a;
        sa.splits=cfg.global_wave_splits;
        while(sa.splits>1 && gpu::fast_attention_workspace_bytes(sa)>bytes)sa.splits/=2;
        return gpu::fast_attention_gqa_wave(q,k,v,positions,out,workspace,bytes,sa,cfg.global_wave_mode,stream);
    }
    // Legacy Wave 1/2 two-dispatch fallback.
    if(a.window==1024 && a.ring && a.capacity==1535 && a.splits==32 && a.queries!=3)
        return gpu::fast_attention_local32(q,k,v,positions,out,workspace,bytes,a,stream);
    if(a.window==0 && a.splits==32 && a.queries!=3 && a.position_upper_bound>=10000 &&
       a.position_upper_bound<=32768){
        gpu::fast_attention_gqa_packed(q,k,v,positions,out,workspace,bytes,a,stream);
    }else gpu::fast_attention(q,k,v,positions,out,workspace,bytes,a,stream);
}
struct PrefillLaneLayout {
    // Persistent per-lane buffers (live across layer phases).
    uint32_t row_capacity=0;
    uint64_t x=0,norm=0,router=0,route_weights=0,ids=0,tokens=0,positions=0,rope_table=0;
    // Phase-aliased transient arena (Attention/BLAS vs Dense FFN vs MoE are disjoint).
    uint64_t group_t=0;
    uint64_t q=0,k=0,v=0,att=0,phase1_work=0,attention_size=0;
    uint64_t tmp=0,dense=0,gate=0,up=0;
    uint64_t wmma_routes=0,wmma_routes_size=0,moe=0,exgu=0,exdown_fused=0,exdown_unfused=0,exact=0;
    uint64_t arena_bytes=0,total_bytes=0;
    bool uses_q4blas=false;
};
PrefillLaneLayout make_prefill_lane_layout(const ModelOptions& o, bool is_second_lane = false) {
    const uint32_t rows=prefill_lane_rows(o,is_second_lane);
    auto sz=[&](uint64_t elems){ return aligned(times(times(elems,rows),4)); };
    PrefillLaneLayout L{};
    L.row_capacity=rows;
    uint64_t off=0;
    auto take=[&](uint64_t bytes){ const uint64_t p=off; off=plus(off,bytes); return p; };
    L.x=take(sz(H));
    L.norm=take(sz(H));
    L.router=take(sz(128));
    L.route_weights=take(sz(8));
    L.ids=take(sz(8));
    L.tokens=take(sz(1));
    L.positions=take(sz(1));
    L.rope_table=take(aligned(rows<=1024 ? gpu::rope_tables_workspace_bytes(rows)
                                         : times(times(uint64_t(rows),768ull),4ull)));
    L.group_t=off;

    // Phase 1 (QKV projection -> Attention -> AttnOut projection):
    // k and v stay contiguous (rows*2048 floats, exact 256B multiple) for pair_project.
    L.q=L.group_t;
    L.k=plus(L.q,sz(8192));
    L.v=plus(L.k,sz(2048));
    L.att=plus(L.v,sz(2048));
    L.phase1_work=plus(L.att,sz(8192));
    L.attention_size=aligned(prefill_attention_bytes(o));
    L.uses_q4blas=(o.prefill_backend==PrefillBackend::wmma || o.prefill_backend==PrefillBackend::rocblas);
    const uint64_t blas_size=L.uses_q4blas?gpu::Q4Blas::workspace_bytes:0;
    const uint64_t phase1_end=plus(L.phase1_work,std::max(L.attention_size,blas_size));

    // Phase 2A (Post-Attn Norm -> Dense FFN -> Router):
    // tmp, dense, gate, up fit strictly before att (router_in) and phase1_work (blas_scratch).
    // gate and up stay contiguous (rows*2112 floats, exact 256B multiple) for pair_project.
    L.tmp=L.group_t;
    L.dense=plus(L.tmp,sz(H));
    L.gate=plus(L.dense,sz(H));
    L.up=plus(L.gate,sz(2112));

    // Phase 2B (MoE Gate/Up -> GELU/Down -> Reduce -> Finish):
    // wmma_routes and moe are sequentially disjoint; exdown_unfused reuses dead exgu.
    L.wmma_routes_size=o.prefill_backend==PrefillBackend::wmma?aligned(expert_workspace(rows)):0;
    L.wmma_routes=plus(L.dense,sz(H));
    L.moe=L.wmma_routes;
    const uint64_t moe_base=plus(L.wmma_routes,std::max(L.wmma_routes_size,sz(H)));
    L.exgu=moe_base;
    L.exdown_fused=plus(L.exgu,sz(8ull*1408));
    L.exdown_unfused=moe_base;
    L.exact=plus(L.exdown_unfused,sz(8ull*H));
    const uint64_t phase2_end=plus(moe_base,
        std::max(plus(sz(8ull*1408),sz(8ull*H)),plus(sz(8ull*H),sz(8ull*704))));

    L.arena_bytes=std::max(phase1_end,phase2_end);
    L.total_bytes=L.arena_bytes;
    if(o.prefill_backend==PrefillBackend::ggml)
        L.total_bytes=plus(L.total_bytes,gpu::GgmlPrefill::workspace_bytes+256);
    else if(o.prefill_backend==PrefillBackend::wmma)
        L.total_bytes=plus(L.total_bytes,256);
    if(o.prefill_backend==PrefillBackend::wmma && rows>=512)
        L.total_bytes=plus(L.total_bytes,gpu::Q4Blas::pair_queue_reserve_bytes);
    return L;
}
uint64_t prefill_lane_bytes(const ModelOptions& o, bool is_second_lane = false){
    return make_prefill_lane_layout(o,is_second_lane).total_bytes;
}
uint32_t mm_staging_needed_tokens(const ModelOptions& o){
    if(o.vision_max_tokens==0)return 0;
    const uint32_t cap=std::min(o.vision_max_tokens,o.context);
    if(o.prefill_backend==PrefillBackend::sequential)return cap;
    const uint32_t direct_limit=std::min(o.prefill_chunk,512u);
    if(cap<=direct_limit)return 0;
    // Add 128-token headroom so large atomic spans (560/1120) can coalesce
    // short leading/trailing text without per-request hipMalloc.
    return std::min(o.context,cap+128u);
}
uint64_t mm_staging_bytes(const ModelOptions& o,uint32_t max_tokens){
    if(max_tokens==0)return 0;
    const uint64_t x_b=aligned(times(times(uint64_t(max_tokens),uint64_t(H)),4ull));
    const uint64_t k_b=aligned(times(uint64_t(max_tokens),kv_token_bytes(o.effective_kv_k_format(),8u,256u)));
    const uint64_t v_b=aligned(times(uint64_t(max_tokens),kv_token_bytes(o.effective_kv_v_format(),8u,256u)));
    const uint64_t pos_b=aligned(times(uint64_t(max_tokens),4ull));
    const uint64_t tok_b=aligned(times(uint64_t(max_tokens),4ull));
    return plus(plus(x_b,plus(pos_b,tok_b)),plus(k_b,v_b));
}
constexpr uint32_t kMaxPenaltyTokens=512;
struct SamplingDeviceLayout {
    size_t configs=aligned(4*sizeof(gpu::SampleConfig));
    size_t token_array=aligned(4*size_t(kMaxPenaltyTokens)*sizeof(uint32_t));
    size_t lengths=aligned(4*sizeof(uint32_t));
    size_t penalty=aligned(4*sizeof(float));
    size_t bytes() const{return configs+2*token_array+lengths+3*penalty;}
};
uint64_t decode_workspace_bytes(const ModelOptions& o) {
    gpu::Attention a;a.query_heads=16;a.kv_heads=2;a.key_dim=a.value_dim=512;
    a.capacity=o.context;a.kv_end=o.context;a.query_position=o.context-1;
    const int global_single=env_int("G4_GLOBAL_SINGLE_SPLITS",32,1,128);
    const int global_wave=env_int("G4_GLOBAL_WAVE_SPLITS",96,1,128);
    const int max_splits=std::max({o.local_attention_splits,o.global_attention_splits,
        env_flag("G4_SINGLE_PASS_ATTN",false)?global_single:0,
        env_flag("G4_WAVE_GLOBAL_ATTN",true)?global_wave:0,
        env_flag("G4_PERSISTENT_ATTN",false)?std::max(32,global_wave):0});
    const auto attention=o.fast_attention?size_t(o.sessions)*16*max_splits*514*4:gpu::attention_workspace_bytes(a);
    const auto select_ws=std::max(gpu::argmax_fast_workspace_bytes(V,o.sessions),
        gpu::sample_fast_workspace_bytes(V,o.sessions));
    return plus(plus(activation_bytes(o.sessions),aligned(gpu::rope_tables_workspace_bytes(o.sessions))),aligned(std::max(attention,select_ws)));
}
void validate_sampling_options(const SamplingOptions& s) {
    if(!std::isfinite(s.repeat_penalty) || s.repeat_penalty<=0.f)
        throw std::invalid_argument("repeat_penalty must be finite and > 0");
    if(!std::isfinite(s.presence_penalty) || s.presence_penalty<-2.f || s.presence_penalty>2.f)
        throw std::invalid_argument("presence_penalty must be in [-2, 2]");
    if(!std::isfinite(s.frequency_penalty) || s.frequency_penalty<-2.f || s.frequency_penalty>2.f)
        throw std::invalid_argument("frequency_penalty must be in [-2, 2]");
    if(!s.greedy){
        if(!std::isfinite(s.temperature) || s.temperature<0.f)
            throw std::invalid_argument("temperature must be finite and >= 0");
        if(s.top_k<1 || s.top_k>128)
            throw std::invalid_argument("top_k must be 1..128");
        if(!std::isfinite(s.top_p) || s.top_p<=0.f || s.top_p>1.f)
            throw std::invalid_argument("top_p must be in (0, 1]");
        if(!std::isfinite(s.min_p) || s.min_p<0.f || s.min_p>1.f)
            throw std::invalid_argument("min_p must be in [0, 1]");
    }
}
void integer(const GgufReader& r,const char* key,uint64_t expected) {
    if(r.get_uint(key)!=expected) throw std::runtime_error(std::string("unsupported metadata: ")+key);
}
#endif
}
bool supports_gemma4_26b() noexcept {
#ifdef G4_HAS_GEMMA4_26B
    return true;
#else
    return false;
#endif
}
bool supports_gemma4_31b() noexcept {
#ifdef G4_HAS_GEMMA4_31B
    return true;
#else
    return false;
#endif
}
bool supports_qwen4_35b() noexcept {
#ifdef G4_HAS_QWEN4_35B
    return true;
#else
    return false;
#endif
}
bool is_mtp_model(const GgufReader& r) {
    if(r.get_string("general.architecture")!="gemma4-assistant") return false;
    const auto h_out=r.get_uint("gemma4-assistant.embedding_length_out");
    if(!h_out) return false;
#ifdef G4_HAS_GEMMA4_26B
    if(*h_out==2816u) return is_gemma4_26b_mtp(r);
#endif
#ifdef G4_HAS_GEMMA4_31B
    if(*h_out==5376u) return is_gemma4_31b_mtp(r);
#endif
    return *h_out==2816u || *h_out==5376u;
}
MtpInspection inspect_mtp(const GgufReader& r) {
    const auto arch=r.get_string("general.architecture");
    if(!arch || *arch!="gemma4-assistant")
        throw std::invalid_argument("MTP GGUF general.architecture must be \"gemma4-assistant\"");
    const auto h_out=r.get_uint("gemma4-assistant.embedding_length_out");
    if(!h_out)
        throw std::invalid_argument("MTP GGUF missing gemma4-assistant.embedding_length_out");
    MtpInspection out{};
    (void)out;
    if(*h_out==2816u) {
#ifdef G4_HAS_GEMMA4_26B
        const auto p=inspect_gemma4_26b_mtp(r);
        out.block_count=p.block_count;
        out.hidden_dim=p.hidden_dim;
        out.backbone_hidden_dim=p.backbone_hidden_dim;
        out.ffn_dim=p.ffn_dim;
        out.query_heads=p.query_heads;
        out.vocab_size=p.vocab_size;
        out.tensor_count=p.tensor_count;
        out.weight_bytes=p.weight_bytes;
        out.weight_arena_bytes=p.weight_arena_bytes;
        out.scratch_bytes=p.scratch_bytes;
        out.kv_bytes=p.kv_bytes;
        return out;
#else
        throw std::logic_error("Gemma 4 26B-A4B + MTP support is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_26B=ON)");
#endif
    }
    if(*h_out==5376u) {
#ifdef G4_HAS_GEMMA4_31B
        const auto p=inspect_gemma4_31b_mtp(r);
        out.block_count=p.block_count;
        out.hidden_dim=p.hidden_dim;
        out.backbone_hidden_dim=p.backbone_hidden_dim;
        out.ffn_dim=p.ffn_dim;
        out.query_heads=p.query_heads;
        out.vocab_size=p.vocab_size;
        out.tensor_count=p.tensor_count;
        out.weight_bytes=p.weight_bytes;
        out.weight_arena_bytes=p.weight_arena_bytes;
        out.scratch_bytes=p.scratch_bytes;
        out.kv_bytes=p.kv_bytes;
        return out;
#else
        throw std::logic_error("Gemma 4 31B + MTP support is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_31B=ON)");
#endif
    }
    throw std::invalid_argument("unsupported MTP gemma4-assistant.embedding_length_out: "+std::to_string(*h_out));
}
uint64_t estimate_mtp_reserve_bytes(const MtpInspection& mtp,const ModelOptions& options) {
    const uint64_t w_bytes=std::max(mtp.weight_bytes,mtp.weight_arena_bytes);
    if(mtp.backbone_hidden_dim==2816u) {
#ifdef G4_HAS_GEMMA4_26B
        constexpr uint32_t kMaxB=kMtp26B_MaxVerifyBatch; // 8
        const size_t route_b=gpu::m26b::moe_verify_route_ws_bytes_26b(int(kMaxB));
        const size_t lm_b=gpu::m26b::q4_verify_lm_head_ws_bytes_26b(int(V),int(kMaxB));
        size_t attn_b=0;
        const uint32_t ctx=std::max<uint32_t>(1u,options.context);
        uint32_t max_bucket=256u;
        while(max_bucket<ctx && max_bucket<(1u<<30))max_bucket*=2u;
        const uint32_t lcap=local_capacity(options);
        const uint32_t gcap=options.kv_pool_tokens>0?options.kv_pool_tokens:ctx;
        for(int b=1;b<=int(kMaxB);++b){
            for(uint32_t ub=256u;;ub*=2u){
                gpu::m26b::Attn26BParams pl{};
                pl.batch=b;pl.query_heads=16;pl.kv_heads=8;pl.head_dim=256;
                pl.capacity=lcap;
                pl.position_upper_bound=std::min<uint32_t>(ub,kLocalAttentionWindow);
                pl.window=kLocalAttentionWindow;pl.ring=true;
                attn_b=std::max(attn_b,gpu::m26b::verify_attn_26b_ws_bytes(pl));

                gpu::m26b::Attn26BParams pg{};
                pg.batch=b;pg.query_heads=16;pg.kv_heads=2;pg.head_dim=512;
                pg.capacity=gcap;
                pg.position_upper_bound=ub;pg.window=0;pg.ring=false;
                attn_b=std::max(attn_b,gpu::m26b::verify_attn_26b_ws_bytes(pg));
                if(ub>=max_bucket)break;
            }
        }
        uint64_t slab=0;
        auto add=[&](size_t bytes){slab=plus(slab,aligned(bytes));};
        add(size_t(kMaxB)*H*sizeof(float));
        add(size_t(kMaxB)*H*sizeof(float));
        add(size_t(kMaxB)*H*sizeof(_Float16));
        add(size_t(kMaxB)*8192u*sizeof(float));
        add(size_t(kMaxB)*2048u*sizeof(float));
        add(size_t(kMaxB)*2048u*sizeof(float));
        add(size_t(kMaxB)*8192u*sizeof(float));
        add(size_t(kMaxB)*H*sizeof(float));
        add(size_t(kMaxB)*H*sizeof(float));
        add(size_t(kMaxB)*2112u*sizeof(float));
        add(size_t(kMaxB)*2112u*sizeof(_Float16));
        add(size_t(kMaxB)*128u*sizeof(float));
        add(size_t(kMaxB)*8u*sizeof(float));
        add(size_t(kMaxB)*8u*sizeof(int32_t));
        add(size_t(kMaxB)*8u*704u*sizeof(float));
        add(size_t(kMaxB)*8u*H*sizeof(float));
        add(size_t(kMaxB)*sizeof(int32_t));
        add(size_t(kMaxB)*sizeof(uint32_t));
        add(size_t(kMaxB)*sizeof(uint32_t));
        add(size_t(kMaxB)*sizeof(uint16_t));
        add(sizeof(uint32_t));
        add(2u*sizeof(uint32_t));
        add(size_t(std::max<uint32_t>(1u,options.sessions))*H*sizeof(float));
        add(route_b);
        add(attn_b);
        add(lm_b);

        uint64_t swa_backup=0;
        const uint32_t need_swa=std::min<uint32_t>(ctx,kLocalAttentionWindow+kMaxB-1u);
        if(lcap<need_swa){
            const uint64_t k_tok=kv_token_bytes(options.effective_kv_k_format(),8u,256u);
            const uint64_t v_tok=kv_token_bytes(options.effective_kv_v_format(),8u,256u);
            swa_backup=times(25ull*uint64_t(kMaxB),plus(k_tok,v_tok));
        }
        // Include lazy non-greedy verify logit buffer (ensure_verify_logit_buf: 8 x 262144 x 4B = 8 MiB).
        const uint64_t logit_buf=times(uint64_t(kMaxB)*uint64_t(V),sizeof(float));
        const uint64_t assistant_sc=mtp.scratch_bytes?mtp.scratch_bytes:(8ull<<20);
        return plus(w_bytes,plus(plus(slab,swa_backup),plus(logit_buf,assistant_sc)));
#endif
    }
    const uint64_t assistant_sc=mtp.scratch_bytes?mtp.scratch_bytes:(8ull<<20);
    return plus(w_bytes,assistant_sc);
}
uint64_t ModelInspection::total_bytes() const {
    return plus(plus(weight_bytes,kv_bytes),plus(workspace_bytes,reserve_bytes));
}
ModelInspection inspect_model(const GgufReader& r,const ModelOptions& o) {
    validate_parallel_options(o.parallel,false);
    if(is_qwen4_35b(r)) {
#ifdef G4_HAS_QWEN4_35B
        return inspect_qwen4_35b(r,o);
#else
        throw std::logic_error("Qwen4-35B-A3B MoE engine is not enabled in this build (rebuild with -DG4_ENABLE_QWEN4_35B=ON)");
#endif
    }
    if(!o.dflash2_model_path.empty()) {
        throw std::invalid_argument("dflash2_model_path is only supported on Qwen4-35B-A3B");
    }
    if(is_gemma4_31b(r)) {
#ifdef G4_HAS_GEMMA4_31B
        return inspect_gemma4_31b(r,o);
#else
        throw std::logic_error("Gemma 4 31B Dense engine is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_31B=ON)");
#endif
    }
#ifndef G4_HAS_GEMMA4_26B
    throw std::logic_error("Gemma 4 26B-A4B MoE engine is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_26B=ON)");
#else
    if(!o.context || o.context>262144 || !o.sessions || o.sessions>4)
        throw std::invalid_argument("context must be 1..262144 and sessions 1..4");
    if(o.vision_max_tokens>262144)
        throw std::invalid_argument("vision_max_tokens exceeds 262144");
    if(o.prefill_backend!=PrefillBackend::sequential && o.prefill_backend!=PrefillBackend::rocblas && o.prefill_backend!=PrefillBackend::wmma && o.prefill_backend!=PrefillBackend::ggml)
        throw std::invalid_argument("unsupported prefill backend");
    if(!o.prefill_chunk || o.prefill_chunk>(o.prefill_backend==PrefillBackend::ggml?1024u:o.prefill_backend==PrefillBackend::wmma?1024u:128u))
        throw std::invalid_argument("prefill chunk exceeds the supported backend range");
    if(o.tiled_prefill_attention && (!o.fast_attention || o.prefill_backend==PrefillBackend::sequential))
        throw std::invalid_argument("tiled prefill attention requires fast attention and chunked prefill");
    if(o.prefill_passes<1 || o.prefill_passes>3)throw std::invalid_argument("prefill passes must be 1..3");
#ifndef G4_HAS_GGML_PREFILL
    if(o.prefill_backend==PrefillBackend::ggml)throw std::invalid_argument("ggml prefill was not compiled");
#endif
    if(o.context!=200000 && o.diagnostic_name.empty())
        throw std::invalid_argument("context override requires a named diagnostic");
    const auto kv_k_fmt=o.effective_kv_k_format();
    const auto kv_v_fmt=o.effective_kv_v_format();
    auto valid_kv=[](KvFormat f){return f==KvFormat::f16 || f==KvFormat::f32 || f==KvFormat::q8_0 || f==KvFormat::q4_0;};
    if(!valid_kv(kv_k_fmt) || !valid_kv(kv_v_fmt))
        throw std::invalid_argument("unsupported KV format");
    if(o.kv_transform!=KvTransform::none)
        throw std::invalid_argument("kv_transform is only supported on Qwen4-35B-A3B");
    validate_sampling_options(o.sampling);
    if((kv_k_fmt==KvFormat::f32 || kv_v_fmt==KvFormat::f32) && o.diagnostic_name.empty())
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
    if(o.offload_experts_per_layer>128)
        throw std::invalid_argument("offload_experts_per_layer must be in 0..128");
    const uint32_t k_off=o.offload_experts_per_layer;
    std::array<uint32_t,30> k_off_layer{};
    std::array<std::array<bool,128>,30> is_off{};
    if(k_off>0)compute_offload_placement(k_off,k_off_layer,is_off);
    for(const auto& t:r.tensors()){
        auto it=expected.find(std::string(t.name));
        if(it==expected.end() || it->second.first!=t.dimensions || it->second.second!=t.dtype)
            throw std::runtime_error("unsupported tensor layout: "+std::string(t.name));
        uint64_t elements=1;for(auto d:t.dimensions)elements=times(elements,d);
        uint64_t bytes=t.dtype==0?times(elements,4):times(elements/32,18);
        if(bytes!=t.byte_size)throw std::runtime_error("invalid packed tensor byte size");
        int el=0;bool is_gu=false;
        if(k_off>0 && parse_expert_tensor_name(t.name,el,is_gu)){
            const uint64_t per_exp=is_gu?kExpertGateUpBytes:kExpertDownBytes;
            const uint32_t l_off=k_off_layer[el];
            const uint32_t l_res=128u-l_off;
            const uint64_t gpu_b=times(uint64_t(l_res),per_exp);
            const uint64_t host_b=times(uint64_t(l_off),per_exp);
            if(gpu_b>0)out.weight_bytes=plus(out.weight_bytes,aligned(gpu_b));
            out.offload_host_bytes=plus(out.offload_host_bytes,host_b);
        }else{
            out.weight_bytes=plus(out.weight_bytes,aligned(bytes));
        }
    }
    out.offload_experts_per_layer=k_off;
    if(k_off>0){
        out.offload_host_bytes=plus(out.offload_host_bytes,30ull*sizeof(gpu::OffloadMailboxLayer));
        out.offload_dma_workspace_bytes=offload_device_workspace_bytes(o,k_off);
        out.cpu_isa=cpu_moe_isa_name(detect_cpu_moe_isa());
        out.cpu_threads=o.cpu_threads>0?o.cpu_threads:default_cpu_moe_threads();
    }
    auto factors=r.tensor_data("rope_freqs.weight");
    for(size_t j=0;j<256;++j){float factor;std::memcpy(&factor,factors.data()+j*4,4);
        if(!std::isfinite(factor) || (j<64 ? factor!=1.f : std::abs(factor/1e30f-1.f)>1e-6f))
            throw std::runtime_error("unsupported proportional RoPE factor table");
    }
    const uint64_t local_k_b=times(local_capacity(o),times(25ull,kv_token_bytes(kv_k_fmt,8,256)));
    const uint64_t local_v_b=times(local_capacity(o),times(25ull,kv_token_bytes(kv_v_fmt,8,256)));
    const uint64_t per_tok_global_b=plus(times(5ull,kv_token_bytes(kv_k_fmt,2,512)),
                                         times(5ull,kv_token_bytes(kv_v_fmt,2,512)));
    if(o.effective_paged_kv()){
        const uint64_t max_pool_tokens=times(uint64_t(o.sessions),uint64_t(o.context));
        const uint64_t req_tokens=o.kv_pool_tokens?uint64_t(o.kv_pool_tokens):max_pool_tokens;
        if(req_tokens==0 || req_tokens>max_pool_tokens)
            throw std::invalid_argument("kv_pool_tokens must be in 1..sessions*context");
        const uint64_t pages=(req_tokens+kKvPageMask)>>kKvPageShift;
        if(pages>UINT32_MAX)throw std::overflow_error("global KV page count overflow");
        out.global_kv_pages=uint32_t(pages);
        const uint64_t phys_tokens=times(pages,uint64_t(kKvPageTokens));
        const uint64_t local_total=times(o.sessions,plus(local_k_b,local_v_b));
        const uint64_t global_total=times(phys_tokens,per_tok_global_b);
        const uint64_t pt_bytes=aligned(times(times(uint64_t(o.sessions),uint64_t(kv_pages_for_tokens(o.context))),4ull));
        out.kv_bytes=plus(plus(local_total,global_total),pt_bytes);
    }else{
        const uint64_t global_k_b=times(o.context,times(5ull,kv_token_bytes(kv_k_fmt,2,512)));
        const uint64_t global_v_b=times(o.context,times(5ull,kv_token_bytes(kv_v_fmt,2,512)));
        out.kv_bytes=times(o.sessions,plus(plus(local_k_b,local_v_b),plus(global_k_b,global_v_b)));
    }
    out.workspace_bytes=plus(decode_workspace_bytes(o),SamplingDeviceLayout{}.bytes());
    if(o.repack_global_output)
        out.workspace_bytes=plus(out.workspace_bytes,5*aligned(gpu::fast_q4_repack_bytes(H,8192)));
    if(o.prefill_backend!=PrefillBackend::sequential){
        const auto lane_bytes=prefill_lane_bytes(o,false);
        const auto lane2_bytes=prefill_lane_bytes(o,true);
        out.workspace_bytes=plus(out.workspace_bytes,lane_bytes);
        if(can_overlap_chunks(o) && env_flag("G4_SECOND_LANE",true) && lane2_bytes>256)
            out.second_lane_bytes=lane2_bytes-256;
    }
    if(const uint32_t mm_stage=mm_staging_needed_tokens(o); mm_stage>0)
        out.workspace_bytes=plus(out.workspace_bytes,mm_staging_bytes(o,mm_stage));
    if(out.offload_dma_workspace_bytes>0)
        out.workspace_bytes=plus(out.workspace_bytes,out.offload_dma_workspace_bytes);
    if(k_off>0)out.second_lane_bytes=0;
    (void)out.total_bytes();return out;
#endif
}
uint32_t recommend_paged_kv_pool_tokens(const GgufReader& r,const ModelOptions& o,uint64_t available) {
    validate_parallel_options(o.parallel,false);
    if(is_qwen4_35b(r)) {
#ifdef G4_HAS_QWEN4_35B
        return recommend_paged_kv_pool_tokens_qwen4(r,o,available);
#else
        (void)available;
        throw std::logic_error("Qwen4-35B-A3B MoE engine is not enabled in this build (rebuild with -DG4_ENABLE_QWEN4_35B=ON)");
#endif
    }
    if(is_gemma4_31b(r)) {
#ifdef G4_HAS_GEMMA4_31B
        return recommend_paged_kv_pool_tokens_31b(r,o,available);
#else
        throw std::logic_error("Gemma 4 31B Dense engine is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_31B=ON)");
#endif
    }
#ifndef G4_HAS_GEMMA4_26B
    (void)available;
    throw std::logic_error("Gemma 4 26B-A4B MoE engine is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_26B=ON)");
#else
    const uint64_t max_tokens=times(uint64_t(o.sessions),uint64_t(o.context));
    ModelOptions probe=o;
    probe.paged_kv=true;
    probe.kv_pool_tokens=uint32_t(std::min<uint64_t>(max_tokens,kKvPageTokens));
    const auto base=inspect_model(r,probe);
    const auto kv_k_fmt=probe.effective_kv_k_format();
    const auto kv_v_fmt=probe.effective_kv_v_format();
    const uint64_t per_page_bytes=times(uint64_t(kKvPageTokens),
        plus(times(5ull,kv_token_bytes(kv_k_fmt,2,512)),times(5ull,kv_token_bytes(kv_v_fmt,2,512))));
    const uint64_t fixed_bytes=base.total_bytes()-per_page_bytes;
    if(available<=fixed_bytes || available-fixed_bytes<per_page_bytes)
        throw std::runtime_error("insufficient device memory for even 1 paged global KV page");
    const uint64_t max_pages=(max_tokens+kKvPageMask)>>kKvPageShift;
    const uint64_t fit_pages=std::min(max_pages,(available-fixed_bytes)/per_page_bytes);
    const uint64_t fit_tokens=std::min(max_tokens,fit_pages*uint64_t(kKvPageTokens));
    return uint32_t(fit_tokens);
#endif
}
void require_memory(const ModelInspection& i,uint64_t available) {
    if(i.total_bytes()>available)throw std::runtime_error("aggregate device memory admission rejected: required="+std::to_string(i.total_bytes())+" available="+std::to_string(available));
}
void validate_request(uint32_t context,std::span<const uint32_t> p,uint32_t n,std::size_t vocab_size) {
    if(p.empty())throw std::invalid_argument("empty token prompt");
    if(vocab_size==0)throw std::invalid_argument("invalid vocabulary size");
    if(p.size()>context || n>context-p.size())throw std::invalid_argument("prompt plus max output exceeds context");
    for(auto t:p)if(static_cast<std::size_t>(t)>=vocab_size)throw std::invalid_argument("token ID outside vocabulary");
}

#ifdef G4_HAS_GEMMA4_26B
struct Gemma4_26B_Impl {
    ModelOptions options;
    ModelInspection plan;
    Buffer weights,work,cache,prefill_work;
    Buffer wmma_status,decode_counters;
    DecodeAttnConfig decode_attn_cfg{};
    bool fused_qkv_global=true,fused_qkv_local=false;
    bool quant_b1_verify_attn=true,quant_b1_fused_qkv=true;
    int fused_down_top8_mode=-1; // -1: default ON for B<=2, OFF for B>2; 0/1: explicit override
    bool fused_attn_out=false,fused_down_finish=false;
    int parallel_dense_mode=-1; // -1: default ON for B>=4, OFF for B<4; 0/1: explicit override
    int persistent_attn_mode=0; // 0: OFF (default); 1: opt-in ON for B=1..4
    int persistent_attn_max_batch=-1; // optional explicit max batch 0..4 override
    bool persistent_attn_global=true;
    int persistent_ffn_mode=0; // 0: OFF (default); 1: opt-in ON for B=1..4 (respects explicit G4_PARALLEL_DENSE=1)
    int moe_wmma_3slice_mode=0; // 0: OFF (default bitwise FP32); 1: opt-in 3-slice 16-K exact-flush WMMA; 2: opt-in 2-slice WMMA fragments
    int fp16_prefill_fast_wmma=0; // 0: OFF (default 0-bit-exact); 1: opt-in fast WMMA/GGML + fixed Global/Local Attn; 2: + fixed-token RMSNorm
    int fast_wmma_skip_lo=0; // bit 0: skip Dense lo-pass; bit 1: skip MoE lo-pass (only active when fp16_prefill_fast_wmma>0)
    bool fast_wmma_online_attn=true; // use 1-pass FlashAttention online-softmax when fp16_prefill_fast_wmma>0
    bool prefill_parallel_dense=false;
    bool pair_lanes_active=false;
    size_t wmma_route_bytes=0;
    hipStream_t execution_stream=nullptr;
    hipStream_t dense_stream=nullptr;
    hipEvent_t dense_ready=nullptr,dense_done=nullptr;
    Buffer dense_pf_work;
    float *dense_pf_gate=nullptr,*dense_pf_up=nullptr;
    std::unique_ptr<gpu::Q4Blas> dense_blas;
    std::map<uint64_t,hipGraphExec_t> decode_graphs;

    // Lazy 26B-A4B MTP speculative verify workspace (0 B VRAM when MTP is detached!).
    struct VerifyGraphKey {
        uint32_t session=0;
        uint32_t batch=0;
        uint32_t bucket=0;
        bool fast_fp16=false;
        bool paged_kv=false;
        bool offload_ptr=false;
        bool is_tree=false;
        bool fused_argmax=false;
        uintptr_t tok_ptr=0;
        uintptr_t pos_ptr=0;
        uintptr_t mask_ptr=0;
        uintptr_t kv_base_ptr=0;
        auto operator<=>(const VerifyGraphKey&) const = default;
    };
    struct VerifyWorkspace {
        Buffer slab;
        Buffer logit_buf;       // Lazy [8, V] FP32 (0 B in greedy mode!).
        Buffer swa_backup_buf;  // Lazy 25L SWA ring rollback backup when local_cap < min(ctx, 1031).
        PinnedHostBuf h_stage;
        float *x=nullptr,*norm=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*att=nullptr;
        float *tmp=nullptr,*dense=nullptr,*gate=nullptr,*router=nullptr,*route_weights=nullptr;
        float *exact=nullptr,*exdown=nullptr,*pending_h=nullptr;
        _Float16 *norm_fp16=nullptr,*gate_fp16=nullptr;
        int32_t *ids=nullptr,*next=nullptr;
        uint32_t *tokens=nullptr,*positions=nullptr,*tree_kv_base=nullptr,*router_sync=nullptr;
        uint16_t *tree_mask=nullptr;
        void *route_ws=nullptr,*attn_ws=nullptr,*lm_ws=nullptr;
        size_t route_ws_bytes=0,attn_ws_bytes=0,lm_ws_bytes=0,total_slab_bytes=0;
        size_t swa_backup_bytes=0,logit_buf_bytes=0;
        uint32_t *h_tokens=nullptr,*h_positions=nullptr,*h_tree_kv_base=nullptr;
        uint16_t *h_tree_mask=nullptr;
    } vw{};
    struct SwaBackupState {
        bool active=false;
        uint32_t pos0=0;
        uint32_t count=0;
        uint32_t prev_valid_from=0;
    };
    std::vector<SwaBackupState> swa_backup;
    std::vector<bool> pending_h_valid;
    std::map<VerifyGraphKey,hipGraphExec_t> verify_graphs;

    // Hybrid CPU-GPU MoE offload state (allocated ONLY when offload_experts_per_layer > 0; 0 B when 100% GPU).
    struct OffloadState {
        bool active=false;
        bool mailbox_enabled=false;
        uint32_t k_off=0;
        uint32_t active_cold_count=0;
        std::array<uint32_t,30> k_off_layer{};
        std::array<uint32_t,30> k_res_layer{};
        int pcie_threshold=4;
        uint32_t max_rows=0;
        std::array<std::array<int16_t,128>,30> slot_map{};
        std::array<std::array<uint64_t,128>,30> expert_hits{};
        std::array<std::array<const void*,128>,30> dev_gu_ptrs_host{};
        std::array<std::array<const void*,128>,30> dev_dn_ptrs_host{};
        std::array<std::array<const void*,128>,30> host_gu_ptrs{};
        std::array<std::array<const void*,128>,30> host_dn_ptrs{};
        std::array<PinnedHostBuf,30> host_gu;
        std::array<PinnedHostBuf,30> host_dn;
        bool has_any_cold() const noexcept { return active && active_cold_count>0u; }
        Buffer dev_work;
        int32_t* d_hot_tok=nullptr;
        int32_t* d_hot_slot=nullptr;
        int32_t* d_hot_out=nullptr;
        int32_t* d_cold_slots=nullptr;
        int32_t* d_wmma_ids[2]={nullptr,nullptr};
        float* d_cold_out=nullptr;
        const void** d_gu_ptrs=nullptr;   // [30 * 128] device pointer table (nullptr = cold)
        const void** d_dn_ptrs=nullptr;   // [30 * 128] device pointer table (nullptr = cold)
        uint32_t* d_expert_hits=nullptr;  // [30 * 128] GPU routing counters
        uint32_t* d_has_cold=nullptr;     // [30] per-layer cold flag
        uint32_t* d_step_seq=nullptr;     // [1] monotonic step sequence
        uint32_t* d_timeout_flag=nullptr; // [1] bounded-spin timeout status
        void* d_stage_gu[2]={nullptr,nullptr};
        void* d_stage_dn[2]={nullptr,nullptr};
        PinnedHostBuf h_ids_buf,h_tmp_buf,h_cold_out_buf;
        PinnedHostBuf h_hot_tok_buf,h_hot_slot_buf,h_hot_out_buf,h_cold_slots_buf;
        PinnedHostBuf h_wmma_ids_buf[2];
        CoherentMailboxBuf mailbox;
        hipStream_t dma_stream=nullptr;
        hipEvent_t ids_ready_ev=nullptr;
        hipEvent_t buf_ready_ev[2]={nullptr,nullptr};
        hipEvent_t buf_free_ev[2]={nullptr,nullptr};
        std::unique_ptr<CpuMoePool> cpu_pool;

        // Coherent mailbox CPU poller thread (hot-spins during active decode, sleeps 0% CPU when idle).
        alignas(64) std::atomic<bool> mb_stop{false};
        alignas(64) std::atomic<bool> mb_active{false};
        alignas(64) std::atomic<bool> mb_busy{false};
        alignas(64) std::atomic<uint32_t> mb_sleeping{0};
        std::mutex mb_mu;
        std::condition_variable mb_cv;
        std::thread mb_thread;

        ~OffloadState(){ teardown(); }

        // Ensures the CPU mailbox poller has finished processing any pending or timed-out
        // request across all 30 layers before reusing mailbox slots or mutating host pointers.
        void wait_mailbox_quiescent() noexcept {
            if(!active || !mailbox_enabled || !mailbox.host || !mb_thread.joinable()) return;
            WakeGuard wake(*this,true);
            while(!mb_stop.load(std::memory_order_acquire)){
                bool pending=mb_busy.load(std::memory_order_seq_cst);
                if(!pending){
                    for(int l=0;l<30;++l){
                        const uint32_t req=reinterpret_cast<std::atomic<uint32_t>*>(&mailbox.host[l].req_seq)->load(std::memory_order_seq_cst);
                        const uint32_t done=reinterpret_cast<std::atomic<uint32_t>*>(&mailbox.host[l].done_seq)->load(std::memory_order_seq_cst);
                        if(req!=done){ pending=true; break; }
                    }
                }
                if(!pending && !mb_busy.load(std::memory_order_seq_cst)) break;
                std::this_thread::yield();
            }
        }

        struct WakeGuard {
            OffloadState& s;
            bool armed;
            explicit WakeGuard(OffloadState& st,bool force=false)
                : s(st), armed(st.active && st.mailbox_enabled && (force || st.active_cold_count>0u)) {
                if(armed){
                    s.mb_active.store(true,std::memory_order_seq_cst);
                    if(s.mb_sleeping.load(std::memory_order_seq_cst)>0u){
                        std::lock_guard<std::mutex> lk(s.mb_mu);
                        s.mb_cv.notify_all();
                    }
                }
            }
            ~WakeGuard(){
                if(armed) s.mb_active.store(false,std::memory_order_seq_cst);
            }
        };

        void start_mailbox_thread(){
            mb_stop.store(false,std::memory_order_seq_cst);
            mb_active.store(false,std::memory_order_seq_cst);
            mb_sleeping.store(0u,std::memory_order_seq_cst);
            mb_thread=std::thread([this](){
                uint32_t seen[30]{};
                int idle_spins=0;
                while(!mb_stop.load(std::memory_order_acquire)){
                    bool any=false;
                    for(int l=0;l<30;++l){
                        auto* req_p=reinterpret_cast<std::atomic<uint32_t>*>(&mailbox.host[l].req_seq);
                        const uint32_t seq=req_p->load(std::memory_order_acquire);
                        if(seq!=seen[l]){
                            mb_busy.store(true,std::memory_order_seq_cst);
                            seen[l]=seq;
                            any=true;
                            idle_spins=0;
                            const uint32_t cnt=std::min<uint32_t>(mailbox.host[l].cold_count,32u);
                            if(cnt>0u){
                                std::array<CpuMoeTask,32> tasks{};
                                for(uint32_t m=0;m<cnt;++m){
                                    const int tok=mailbox.host[l].cold_tok[m];
                                    const int eid=mailbox.host[l].cold_eid[m];
                                    const int slot=mailbox.host[l].cold_slot[m];
                                    tasks[m].gate_up_q4=host_gu_ptrs[l][eid];
                                    tasks[m].down_q4=host_dn_ptrs[l][eid];
                                    tasks[m].input=mailbox.host[l].input_buf+size_t(tok)*H;
                                    tasks[m].output=mailbox.host[l].cold_out+size_t(slot)*H;
                                }
                                cpu_pool->run_experts({tasks.data(),cnt},int(H),704);
                            }
                            auto* done_p=reinterpret_cast<std::atomic<uint32_t>*>(&mailbox.host[l].done_seq);
                            done_p->store(seq,std::memory_order_release);
                            mb_busy.store(false,std::memory_order_seq_cst);
                        }
                    }
                    if(!any){
                        if(mb_active.load(std::memory_order_acquire)){
                            idle_spins=0;
                        }else if(++idle_spins>80000){
                            std::unique_lock<std::mutex> lk(mb_mu);
                            mb_sleeping.store(1u,std::memory_order_seq_cst);
                            mb_cv.wait(lk,[this](){
                                return mb_stop.load(std::memory_order_seq_cst) ||
                                       mb_active.load(std::memory_order_seq_cst);
                            });
                            mb_sleeping.store(0u,std::memory_order_seq_cst);
                            idle_spins=0;
                            continue;
                        }
#if defined(__x86_64__)
                        _mm_pause();
#else
                        std::this_thread::yield();
#endif
                    }
                }
            });
        }

        void teardown() noexcept{
            mb_stop.store(true,std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mb_mu);
                mb_active.store(true,std::memory_order_release);
            }
            mb_cv.notify_all();
            if(mb_thread.joinable())mb_thread.join();
            if(dma_stream)(void)hipStreamSynchronize(dma_stream);
            cpu_pool.reset();
            if(ids_ready_ev){(void)hipEventDestroy(ids_ready_ev);ids_ready_ev=nullptr;}
            for(int i=0;i<2;++i){
                if(buf_ready_ev[i]){(void)hipEventDestroy(buf_ready_ev[i]);buf_ready_ev[i]=nullptr;}
                if(buf_free_ev[i]){(void)hipEventDestroy(buf_free_ev[i]);buf_free_ev[i]=nullptr;}
            }
            if(dma_stream){(void)hipStreamDestroy(dma_stream);dma_stream=nullptr;}
        }
    } offload;

    // ROCm 10.2 Hardware VMM Elastic KV <-> Expert shared VRAM pool (10 whole handles per slab:
    // 5 global K planes + 5 global V planes, mapped with offset == 0 either contiguously into va_exp
    // or individually into va_kv_k[0..4]/va_kv_v[0..4]). Zero runtime hipMalloc fragmentation.
    struct ElasticState {
        bool active=false;
        bool pre_mirrored=false;
        int dev=0;
        ElasticSlabGeometry geom{};
        uint32_t total_phys_slabs=0;
        uint32_t max_kv_slabs=0;
        uint32_t min_kv_slabs=1;
        uint32_t mapped_kv_slabs=0;
        uint32_t evicted_slabs=0;
        uint64_t evictions=0;
        uint64_t promotions=0;
        std::chrono::steady_clock::time_point last_evict_time{};

        std::array<void*,5> va_kv_k{};
        std::array<void*,5> va_kv_v{};
        void* va_exp=nullptr;
        size_t va_kv_k_size=0,va_kv_v_size=0,va_exp_size=0;

        struct VmmSlab {
            std::array<hipMemGenericAllocationHandle_t,5> k_h{};
            std::array<hipMemGenericAllocationHandle_t,5> v_h{};
            std::array<bool,5> k_valid{};
            std::array<bool,5> v_valid{};
            std::array<void*,5> k_mapped{};
            std::array<void*,5> v_mapped{};
        };
        std::vector<VmmSlab> phys_slabs;
        std::vector<int32_t> kv_slab_phys;       // [max_kv_slabs]: phys slab idx or -1
        std::vector<uint32_t> kv_slab_used_pages; // [max_kv_slabs]: live pages in each KV slab

        struct ExpEntry {
            uint8_t layer=0;
            uint8_t expert=0;
            uint32_t offset=0; // byte offset inside va_exp slab and host_buf
        };
        struct ExpSlab {
            std::vector<ExpEntry> experts;
            int32_t phys_slab=-1; // >=0 if mapped in va_exp; -1 if evicted to CPU
            PinnedHostBuf host_buf;
            bool host_valid=false;
        };
        std::vector<ExpSlab> exp_slabs;
        // Maps (layer, expert) -> -1 if pinned in weights, else (slab_idx << 8) | entry_idx.
        std::array<std::array<int32_t,128>,30> expert_to_slab{};

        ~ElasticState(){ teardown(); }

        void* exp_slab_va(uint32_t exp_slot) const noexcept {
            return static_cast<std::byte*>(va_exp)+size_t(exp_slot)*size_t(geom.slab_bytes);
        }

        void map_slab_to_expert(int32_t phys_idx,uint32_t exp_slot){
            auto& sl=phys_slabs.at(size_t(phys_idx));
            hipMemAccessDesc access{};
            access.location.type=hipMemLocationTypeDevice;
            access.location.id=dev;
            access.flags=hipMemAccessFlagsProtReadWrite;
            auto* base=static_cast<std::byte*>(exp_slab_va(exp_slot));
            size_t off=0;
            for(int gl=0;gl<5;++gl){
                check(hipMemMap(base+off,size_t(geom.plane_k_bytes),0,sl.k_h[gl],0));
                sl.k_mapped[gl]=base+off;
                off+=size_t(geom.plane_k_bytes);
            }
            for(int gl=0;gl<5;++gl){
                check(hipMemMap(base+off,size_t(geom.plane_v_bytes),0,sl.v_h[gl],0));
                sl.v_mapped[gl]=base+off;
                off+=size_t(geom.plane_v_bytes);
            }
            check(hipMemSetAccess(base,size_t(geom.slab_bytes),&access,1));
        }

        void map_slab_to_kv(int32_t phys_idx,uint32_t kv_slot){
            auto& sl=phys_slabs.at(size_t(phys_idx));
            hipMemAccessDesc access{};
            access.location.type=hipMemLocationTypeDevice;
            access.location.id=dev;
            access.flags=hipMemAccessFlagsProtReadWrite;
            for(int gl=0;gl<5;++gl){
                auto* kva=static_cast<std::byte*>(va_kv_k[gl])+size_t(kv_slot)*size_t(geom.plane_k_bytes);
                check(hipMemMap(kva,size_t(geom.plane_k_bytes),0,sl.k_h[gl],0));
                sl.k_mapped[gl]=kva;
                check(hipMemSetAccess(kva,size_t(geom.plane_k_bytes),&access,1));
                auto* vva=static_cast<std::byte*>(va_kv_v[gl])+size_t(kv_slot)*size_t(geom.plane_v_bytes);
                check(hipMemMap(vva,size_t(geom.plane_v_bytes),0,sl.v_h[gl],0));
                sl.v_mapped[gl]=vva;
                check(hipMemSetAccess(vva,size_t(geom.plane_v_bytes),&access,1));
            }
        }

        hipError_t unmap_slab(int32_t phys_idx) noexcept {
            auto& sl=phys_slabs[size_t(phys_idx)];
            hipError_t first_error=hipSuccess;
            auto unmap_plane=[&](void*& address,size_t bytes){
                if(!address)return;
                const auto status=hipMemUnmap(address,bytes);
                if(status==hipSuccess)address=nullptr;
                else if(first_error==hipSuccess)first_error=status;
            };
            for(int gl=0;gl<5;++gl){
                unmap_plane(sl.k_mapped[gl],size_t(geom.plane_k_bytes));
                unmap_plane(sl.v_mapped[gl],size_t(geom.plane_v_bytes));
            }
            return first_error;
        }

        uint32_t evictable_slabs_remaining() const noexcept {
            if(!active)return 0;
            const uint32_t exp_cnt=uint32_t(exp_slabs.size());
            const uint32_t res_exp=(exp_cnt>evicted_slabs)?(exp_cnt-evicted_slabs):0u;
            const uint32_t kv_room=(max_kv_slabs>mapped_kv_slabs)?(max_kv_slabs-mapped_kv_slabs):0u;
            return std::min(res_exp,kv_room);
        }

        void teardown() noexcept {
            for(size_t i=0;i<phys_slabs.size();++i){
                (void)unmap_slab(int32_t(i));
                for(int gl=0;gl<5;++gl){
                    if(phys_slabs[i].k_valid[gl]){
                        (void)hipMemRelease(phys_slabs[i].k_h[gl]);
                        phys_slabs[i].k_valid[gl]=false;
                    }
                    if(phys_slabs[i].v_valid[gl]){
                        (void)hipMemRelease(phys_slabs[i].v_h[gl]);
                        phys_slabs[i].v_valid[gl]=false;
                    }
                }
            }
            phys_slabs.clear();
            exp_slabs.clear();
            if(va_exp){(void)hipMemAddressFree(va_exp,va_exp_size);va_exp=nullptr;va_exp_size=0;}
            for(int gl=0;gl<5;++gl){
                if(va_kv_k[gl]){(void)hipMemAddressFree(va_kv_k[gl],va_kv_k_size);va_kv_k[gl]=nullptr;}
                if(va_kv_v[gl]){(void)hipMemAddressFree(va_kv_v[gl],va_kv_v_size);va_kv_v[gl]=nullptr;}
            }
            va_kv_k_size=va_kv_v_size=0;
            active=false;
        }
    } elastic;
    ~Gemma4_26B_Impl(){
        if(execution_stream)(void)hipStreamSynchronize(execution_stream);
        if(dense_stream)(void)hipStreamSynchronize(dense_stream);
        offload.teardown();
        for(auto [key,graph]:decode_graphs){(void)key;(void)hipGraphExecDestroy(graph);}
        for(auto& [key,graph]:verify_graphs){(void)key;(void)hipGraphExecDestroy(graph);}
        verify_graphs.clear();
        elastic.teardown();
#ifdef G4_HAS_GGML_PREFILL
        // The adapter borrows execution_stream and must release it before destruction.
        ggml_prefill.reset();
#endif
        if(wave_stream)(void)hipStreamSynchronize(wave_stream);
        wave_attn.reset();wave_blas.reset();
        dense_blas.reset();
        if(wave_stream)(void)hipStreamDestroy(wave_stream);
        if(kv_ready)(void)hipEventDestroy(kv_ready);
        if(wave_done)(void)hipEventDestroy(wave_done);
        tiled_prefill.reset();
        if(execution_stream)(void)hipStreamDestroy(execution_stream);
        if(dense_stream)(void)hipStreamDestroy(dense_stream);
        if(dense_ready)(void)hipEventDestroy(dense_ready);
        if(dense_done)(void)hipEventDestroy(dense_done);
    }
    std::unique_ptr<gpu::Q4Blas> blas;
    std::unique_ptr<gpu::BlasAttention> tiled_prefill;
#ifdef G4_HAS_GGML_PREFILL
    std::unique_ptr<gpu::GgmlPrefill> ggml_prefill;
#endif
    struct PrefillScratch {
        uint32_t row_capacity=0;
        float *x,*norm,*q,*k,*v,*att,*tmp,*dense,*gate,*up,*router,*route_weights;
        float *exgu,*exact,*exdown_fused,*exdown_unfused,*moe;
        int32_t *ids;
        uint32_t *tokens,*positions;
        float* rope_table;
        void* attention=nullptr;
        size_t attention_bytes=0;
        void* blas_scratch=nullptr;
        void* wmma_routes=nullptr;
        size_t wmma_route_bytes=0;
    } pf{},wave_pf{};
    void allocate_prefill_scratch(PrefillScratch& scratch, Buffer& arena, bool is_second_lane = false){
        const auto L=make_prefill_lane_layout(options,is_second_lane);
        arena=Buffer(L.arena_bytes);
        scratch.row_capacity=L.row_capacity;
        auto start=static_cast<std::byte*>(arena.p);
        auto pf_at=[&](uint64_t off){return reinterpret_cast<float*>(start+off);};
        scratch.x=pf_at(L.x);scratch.norm=pf_at(L.norm);
        scratch.router=pf_at(L.router);scratch.route_weights=pf_at(L.route_weights);
        scratch.ids=reinterpret_cast<int32_t*>(start+L.ids);
        scratch.tokens=reinterpret_cast<uint32_t*>(start+L.tokens);
        scratch.positions=reinterpret_cast<uint32_t*>(start+L.positions);
        scratch.rope_table=pf_at(L.rope_table);
        scratch.q=pf_at(L.q);scratch.k=pf_at(L.k);scratch.v=pf_at(L.v);scratch.att=pf_at(L.att);
        scratch.tmp=pf_at(L.tmp);scratch.dense=pf_at(L.dense);scratch.gate=pf_at(L.gate);scratch.up=pf_at(L.up);
        scratch.wmma_routes=L.wmma_routes_size?static_cast<void*>(start+L.wmma_routes):nullptr;
        scratch.wmma_route_bytes=L.wmma_routes_size?expert_workspace(L.row_capacity):0;
        scratch.moe=pf_at(L.moe);scratch.exgu=pf_at(L.exgu);
        scratch.exdown_fused=pf_at(L.exdown_fused);scratch.exdown_unfused=pf_at(L.exdown_unfused);
        scratch.exact=pf_at(L.exact);
        scratch.attention=start+L.phase1_work;scratch.attention_bytes=L.attention_size;
        scratch.blas_scratch=L.uses_q4blas?static_cast<void*>(start+L.phase1_work):nullptr;
    }
    Buffer wave_work;
    std::unique_ptr<gpu::Q4Blas> wave_blas;
    std::unique_ptr<gpu::BlasAttention> wave_attn;
    hipStream_t wave_stream=nullptr;
    hipEvent_t kv_ready=nullptr,wave_done=nullptr;
    bool second_lane_checked=false;
    void init_second_lane(){
        if(wave_stream)return;
        check(hipStreamCreateWithFlags(&wave_stream,hipStreamNonBlocking));
        check(hipEventCreateWithFlags(&kv_ready,hipEventDisableTiming));
        check(hipEventCreateWithFlags(&wave_done,hipEventDisableTiming));
        allocate_prefill_scratch(wave_pf,wave_work,true);
        void* shared_lt=blas?blas->lt_handle():nullptr;
        wave_blas=std::make_unique<gpu::Q4Blas>(4096,wave_pf.blas_scratch,gpu::Q4Blas::workspace_bytes,shared_lt,true);
        if(fp16_prefill_fast_wmma>0) wave_blas->set_fast_mode(true,(fast_wmma_skip_lo&1)!=0);
        auto attn_cfg=blas_attention_config(options);
        wave_attn=std::make_unique<gpu::BlasAttention>(attn_cfg,wave_pf.attention,wave_pf.attention_bytes,wave_stream,shared_lt,true);
    }
    void swap_lane(){
        std::swap(pf,wave_pf);std::swap(blas,wave_blas);std::swap(tiled_prefill,wave_attn);
        std::swap(execution_stream,wave_stream);
        wmma_route_bytes=pf.wmma_route_bytes;
    }
    struct LaneGuard{
        Gemma4_26B_Impl& self;
        bool active;
        LaneGuard(Gemma4_26B_Impl& owner,bool alternate):self(owner),active(alternate){
            if(active)self.swap_lane();
        }
        ~LaneGuard(){if(active)self.swap_lane();}
    };
    std::map<std::string,void*> tensors;
    std::vector<uint32_t> positions;
    std::vector<bool> failed_sessions;
    std::atomic<const char*> model_corrupted_reason{nullptr};
    void mark_model_corrupted(const char* reason) noexcept {
        const char* previous=nullptr;
        model_corrupted_reason.compare_exchange_strong(previous,reason,std::memory_order_release);
        std::fill(failed_sessions.begin(),failed_sessions.end(),true);
    }
    void require_model_healthy() const {
        if(const char* reason=model_corrupted_reason.load(std::memory_order_acquire)){
            throw std::runtime_error(
                std::string("model device memory mapping is corrupted and unusable (restart required): ")+reason);
        }
    }
    std::vector<std::array<std::pair<void*,void*>,30>> kv;
    bool use_paged_kv=false;
    uint32_t global_pool_pages=0;
    uint32_t global_pool_tokens=0;
    uint32_t max_logical_pages=0;
    int32_t* d_page_table=nullptr;
    std::array<std::pair<void*,void*>,5> global_pool_kv{};
    std::vector<int32_t> free_global_pages;
    std::vector<std::vector<int32_t>> session_global_pages;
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
    std::vector<SamplingOptions> session_sampling;
    std::vector<std::vector<uint32_t>> session_recent_tokens;
    std::vector<uint32_t> local_ring_valid_from;
    std::vector<std::vector<std::pair<uint32_t,uint32_t>>> session_image_spans;
    Buffer mm_staging;
    uint32_t mm_staging_tokens=0;
    void ensure_mm_staging(uint32_t needed_tokens){
        if(needed_tokens<=mm_staging_tokens)return;
        mm_staging=Buffer(mm_staging_bytes(options,needed_tokens));
        mm_staging_tokens=needed_tokens;
    }
    Buffer sample_state_buf;
    gpu::SampleConfig* device_sample_cfgs=nullptr;
    uint32_t* device_pen_ids=nullptr;
    uint32_t* device_pen_counts=nullptr;
    uint32_t* device_pen_lens=nullptr;
    float* device_pen_rp=nullptr;
    float* device_pen_pp=nullptr;
    float* device_pen_fp=nullptr;
    // Host staging arrays kept alive across async H2D copies in append/append_batch.
    std::array<gpu::SampleConfig,4> host_sample_cfgs{};
    std::array<uint32_t,4*kMaxPenaltyTokens> host_pen_ids{};
    std::array<uint32_t,4*kMaxPenaltyTokens> host_pen_counts{};
    std::array<uint32_t,4> host_pen_lens{};
    std::array<float,4> host_pen_rp{};
    std::array<float,4> host_pen_pp{};
    std::array<float,4> host_pen_fp{};
    bool active_dynamic_sampling=false;
    explicit Gemma4_26B_Impl(const GgufReader& r,ModelOptions o):options(std::move(o)),plan(inspect_model(r,options)) {
        session_sampling.assign(options.sessions,options.sampling);
        session_recent_tokens.resize(options.sessions);
        local_ring_valid_from.assign(options.sessions,0);
        session_image_spans.resize(options.sessions);
        pending_h_valid.assign(options.sessions,false);
        swa_backup.resize(options.sessions);
        integer(r,"tokenizer.ggml.eos_token_id",1);
        stop_ids.push_back(1);
        auto tok=r.metadata().find("tokenizer.ggml.tokens");
        if(tok==r.metadata().end())throw std::runtime_error("missing token vocabulary");
        auto arr=std::get_if<MetadataArray>(&tok->second.value);
        if(!arr || arr->values.size()!=V)throw std::runtime_error("invalid token vocabulary");
        for(uint32_t i=0;i<V;++i)if(auto t=std::get_if<std::string_view>(&arr->values[i]);t && (*t=="<turn|>" || *t=="<|tool_response>"))stop_ids.push_back(i);
        if(!options.dump_dir.empty() && (options.diagnostic_name.empty() || options.sessions!=1))
            throw std::invalid_argument("tensor dump requires named single-session diagnostic");
        size_t free=0,total=0;check(hipMemGetInfo(&free,&total));
        const uint64_t avail_vram=options.vram_budget_bytes>0
            ? std::min<uint64_t>(uint64_t(free),options.vram_budget_bytes) : uint64_t(free);
        uint32_t elastic_k_el=0;
        uint64_t elastic_cache_buf_bytes=0;
        std::array<uint32_t,30> elastic_pinned_layer{};
        std::array<std::array<bool,128>,30> elastic_is_el{};
        if(options.offload_experts_per_layer==0 && plan.total_bytes()>avail_vram && options.auto_offload){
            const uint64_t full_req=plan.total_bytes();
            bool elastic_selected=false;
            int vmm_dev=0;
            size_t vmm_gran=0;
            if(options.elastic_offload && env_flag("G4_ELASTIC_OFFLOAD",true) &&
               query_vmm_granularity(vmm_dev,vmm_gran)){
                const auto kv_k_fmt=options.effective_kv_k_format();
                const auto kv_v_fmt=options.effective_kv_v_format();
                const auto geom=compute_elastic_slab_geometry(kv_k_fmt,kv_v_fmt,vmm_gran);
                if(geom.pages_per_slab>0 && geom.experts_per_slab>0){
                    const uint64_t max_toks=options.kv_pool_tokens>0
                        ? uint64_t(options.kv_pool_tokens)
                        : times(uint64_t(options.sessions),uint64_t(options.context));
                    const uint32_t max_kv_pages_raw=uint32_t((max_toks+kKvPageMask)>>kKvPageShift);
                    const uint32_t n_kv_max_slabs=(max_kv_pages_raw+geom.pages_per_slab-1u)/geom.pages_per_slab;
                    const uint32_t max_kv_pages=n_kv_max_slabs*geom.pages_per_slab;
                    const uint64_t elastic_pool_bytes=times(uint64_t(n_kv_max_slabs),geom.slab_bytes);
                    const uint64_t local_k_b=times(local_capacity(options),times(25ull,kv_token_bytes(kv_k_fmt,8,256)));
                    const uint64_t local_v_b=times(local_capacity(options),times(25ull,kv_token_bytes(kv_v_fmt,8,256)));
                    const uint64_t local_total=times(uint64_t(options.sessions),plus(local_k_b,local_v_b));
                    const uint64_t pt_bytes=aligned(times(times(uint64_t(options.sessions),
                        uint64_t(kv_pages_for_tokens(options.context))),4ull));
                    const uint64_t local_and_pt=plus(local_total,pt_bytes);
                    const uint64_t total_kv_and_pool=plus(local_and_pt,elastic_pool_bytes);

                    uint32_t chosen_el=0;
                    ModelInspection chosen_tp{};
                    for(uint32_t k=1;k<=128;++k){
                        ModelOptions trial=options;
                        trial.paged_kv=true;
                        trial.kv_pool_tokens=uint32_t(std::min<uint64_t>(
                            times(uint64_t(options.sessions),uint64_t(options.context)),kKvPageTokens));
                        trial.offload_experts_per_layer=k;
                        auto tp=inspect_model(r,trial);
                        tp.kv_bytes=total_kv_and_pool;
                        tp.global_kv_pages=max_kv_pages;
                        if(tp.total_bytes()<=avail_vram){
                            chosen_el=k;
                            chosen_tp=std::move(tp);
                            break;
                        }
                    }
                    if(chosen_el>0 && n_kv_max_slabs>=2u){
                        elastic_selected=true;
                        elastic_k_el=chosen_el;
                        elastic_cache_buf_bytes=local_and_pt;
                        options.paged_kv=true;
                        options.kv_pool_tokens=uint32_t(std::min<uint64_t>(
                            times(uint64_t(options.sessions),uint64_t(options.context)),
                            times(uint64_t(max_kv_pages),uint64_t(kKvPageTokens))));
                        const uint32_t total_el_experts=30u*chosen_el;
                        const uint32_t m_elastic=(total_el_experts+geom.experts_per_slab-1u)/geom.experts_per_slab;
                        const uint32_t init_exp_slabs=std::min<uint32_t>(m_elastic,n_kv_max_slabs-1u);
                        const uint32_t init_kv_slabs=n_kv_max_slabs-init_exp_slabs;
                        const uint32_t init_evicted=m_elastic-init_exp_slabs;
                        const uint64_t pre_mirror_b=uint64_t(total_el_experts)*kExpertTotalBytes;
                        const uint64_t avail_host=query_available_host_ram_bytes();
                        const bool force_lazy=env_flag("G4_ELASTIC_LAZY_D2H",false);
                        const bool use_pre_mirror=!force_lazy && (avail_host>=pre_mirror_b+(2ull<<30));

                        elastic.active=true;
                        elastic.pre_mirrored=use_pre_mirror;
                        elastic.dev=vmm_dev;
                        elastic.geom=geom;
                        elastic.total_phys_slabs=n_kv_max_slabs;
                        elastic.max_kv_slabs=n_kv_max_slabs;
                        elastic.min_kv_slabs=1u;
                        elastic.mapped_kv_slabs=init_kv_slabs;
                        elastic.evicted_slabs=init_evicted;

                        plan=std::move(chosen_tp);
                        plan.auto_offload_triggered=true;
                        plan.elastic_active=true;
                        plan.elastic_total_slabs=n_kv_max_slabs;
                        plan.elastic_expert_slabs=m_elastic;
                        plan.elastic_initial_evicted_slabs=init_evicted;
                        plan.elastic_pages_per_slab=geom.pages_per_slab;
                        plan.elastic_experts_per_slab=geom.experts_per_slab;
                        plan.elastic_initial_kv_pages=init_kv_slabs*geom.pages_per_slab;
                        plan.elastic_host_mirror_mode=use_pre_mirror?"pre-mirrored":"lazy-d2h";
                        plan.offload_experts_per_layer=(init_evicted==0u)?0u:
                            ((init_evicted*geom.experts_per_slab+29u)/30u);
                        plan.offload_host_bytes=plus(
                            use_pre_mirror?pre_mirror_b:(uint64_t(init_evicted)*geom.experts_per_slab*kExpertTotalBytes),
                            30ull*sizeof(gpu::OffloadMailboxLayer));

                        std::cerr
                            << "WARNING: [FailNot] Worst-case VRAM requirement (" << (full_req>>20)
                            << " MiB) exceeds available VRAM (" << (avail_vram>>20) << " MiB).\n"
                            << "WARNING: [FailNot] Automatically enabling ROCm VMM Elastic KV<->Expert VRAM Pool:\n"
                            << "WARNING: [FailNot]   shared_slabs=" << n_kv_max_slabs
                            << " (" << (geom.slab_bytes>>20) << " MiB/slab, " << geom.pages_per_slab
                            << " KV pages or " << geom.experts_per_slab << " experts/slab), pinned_experts="
                            << (3840u-total_el_experts) << "/3840, elastic_experts=" << total_el_experts << "/3840\n"
                            << "WARNING: [FailNot]   initial_state: " << init_evicted << "/" << m_elastic
                            << " expert slabs evicted (offload=" << plan.offload_experts_per_layer
                            << "/128), initial_kv=" << (uint64_t(plan.elastic_initial_kv_pages)*kKvPageTokens)
                            << " tokens before first eviction, max_kv="
                            << (uint64_t(max_kv_pages)*kKvPageTokens) << " tokens\n"
                            << "WARNING: [FailNot]   host_mirror=" << plan.elastic_host_mirror_mode
                            << " (host_ram=" << (plan.offload_host_bytes>>20) << " MiB, avail_host="
                            << (avail_host>>20) << " MiB, CPU ISA=" << plan.cpu_isa
                            << ", cpu_threads=" << plan.cpu_threads << ").\n";
                    }
                }
            }
            if(!elastic_selected){
                uint32_t chosen_k=0;
                ModelInspection chosen_plan{};
                for(uint32_t k=1;k<=128;++k){
                    ModelOptions trial=options;
                    trial.offload_experts_per_layer=k;
                    auto tp=inspect_model(r,trial);
                    if(tp.total_bytes()<=avail_vram){
                        chosen_k=k;
                        chosen_plan=std::move(tp);
                        break;
                    }
                }
                if(chosen_k==0){
                    ModelOptions max_trial=options;
                    max_trial.offload_experts_per_layer=128;
                    require_memory(inspect_model(r,max_trial),avail_vram);
                }
                options.offload_experts_per_layer=chosen_k;
                plan=std::move(chosen_plan);
                plan.auto_offload_triggered=true;
                const uint64_t freed_vram=full_req>plan.total_bytes()?(full_req-plan.total_bytes()):0;
                std::cerr
                    << "WARNING: [FailNot] Worst-case VRAM requirement (" << (full_req>>20)
                    << " MiB) exceeds available VRAM (" << (avail_vram>>20) << " MiB).\n"
                    << "WARNING: [FailNot] Automatically enabling hybrid CPU-GPU MoE offload: offloading "
                    << chosen_k << "/128 experts/layer (net VRAM saved=" << (freed_vram>>20)
                    << " MiB, host RAM=" << (plan.offload_host_bytes>>20)
                    << " MiB, DMA staging=" << (plan.offload_dma_workspace_bytes>>20)
                    << " MiB, CPU ISA=" << plan.cpu_isa << ", cpu_threads=" << plan.cpu_threads << ").\n"
                    << "WARNING: [FailNot] To stay 100% GPU-resident, use --kv-format q8_0 / --kv-v-format q4_0"
                    << " or smaller --context/--sessions, or pass --no-auto-offload to fail strictly on OOM.\n";
            }
        }
        require_memory(plan,avail_vram);
        if(plan.offload_experts_per_layer>0 || elastic.active){
            offload.active=true;
            offload.k_off=elastic.active?elastic_k_el:plan.offload_experts_per_layer;
            offload.pcie_threshold=env_int("G4_OFFLOAD_PCIE_THRESHOLD",4,1,128);
            options.fused_ffn_dag=false;
        }
        const uint64_t extra=(!offload.active && can_overlap_chunks(options))?prefill_lane_bytes(options,true)-256:0;
        const bool use_second_lane=!offload.active && env_flag("G4_SECOND_LANE_EAGER",false) && env_flag("G4_SECOND_LANE",true) && extra && extra<=avail_vram-plan.total_bytes();
        if(use_second_lane)plan.workspace_bytes=plus(plan.workspace_bytes,extra);
        const bool want_prefill_parallel_dense=env_flag("G4_PREFILL_PARALLEL_DENSE",true) &&
            options.prefill_backend==PrefillBackend::wmma && options.dump_dir.empty();
        const uint64_t dense_pf_gate_b=want_prefill_parallel_dense
            ? aligned(times(times(uint64_t(prefill_lane_rows(options,false)),2112ull),4ull)) : 0;
        const uint64_t dense_pf_buf_bytes=want_prefill_parallel_dense
            ? plus(times(2ull,dense_pf_gate_b),gpu::Q4Blas::workspace_bytes) : 0;
        const uint64_t dense_pf_total_bytes=want_prefill_parallel_dense
            ? plus(dense_pf_buf_bytes,gpu::Q4Blas::pair_queue_reserve_bytes) : 0;
        const bool use_prefill_parallel_dense=want_prefill_parallel_dense &&
            dense_pf_total_bytes<=avail_vram-plan.total_bytes();
        if(use_prefill_parallel_dense)plan.workspace_bytes=plus(plan.workspace_bytes,dense_pf_total_bytes);
        // Admission precedes every device allocation, including the packed weight arena.
        weights=Buffer(plan.weight_bytes);
        work=Buffer(decode_workspace_bytes(options));
        const uint64_t cache_buf_bytes=elastic.active?elastic_cache_buf_bytes:plan.kv_bytes;
        cache=Buffer(cache_buf_bytes);
        {
            const SamplingDeviceLayout layout;
            sample_state_buf=Buffer(layout.bytes());
            check(hipMemset(sample_state_buf.p,0,layout.bytes()));
            auto* base=static_cast<uint8_t*>(sample_state_buf.p);
            size_t off=0;
            device_sample_cfgs=reinterpret_cast<gpu::SampleConfig*>(base+off);off+=layout.configs;
            device_pen_ids=reinterpret_cast<uint32_t*>(base+off);off+=layout.token_array;
            device_pen_counts=reinterpret_cast<uint32_t*>(base+off);off+=layout.token_array;
            device_pen_lens=reinterpret_cast<uint32_t*>(base+off);off+=layout.lengths;
            device_pen_rp=reinterpret_cast<float*>(base+off);off+=layout.penalty;
            device_pen_pp=reinterpret_cast<float*>(base+off);off+=layout.penalty;
            device_pen_fp=reinterpret_cast<float*>(base+off);
        }
        if(const uint32_t mm_stage=mm_staging_needed_tokens(options); mm_stage>0)
            ensure_mm_staging(mm_stage);
        decode_counters=Buffer(256);check(hipMemset(decode_counters.p,0,256));
        decode_attn_cfg.single_pass=env_flag("G4_SINGLE_PASS_ATTN",false);
        decode_attn_cfg.local_single_splits=env_int("G4_LOCAL_SINGLE_SPLITS",32,1,32);
        decode_attn_cfg.global_single_splits=env_int("G4_GLOBAL_SINGLE_SPLITS",32,1,128);
        decode_attn_cfg.wave_local=env_flag("G4_WAVE_LOCAL_ATTN",false);
        decode_attn_cfg.wave_global=env_flag("G4_WAVE_GLOBAL_ATTN",true);
        decode_attn_cfg.local32_u4=env_flag("G4_LOCAL32_U4",false);
        decode_attn_cfg.local_wave_splits=env_int("G4_LOCAL_WAVE_SPLITS",16,1,32);
        decode_attn_cfg.global_wave_splits=env_int("G4_GLOBAL_WAVE_SPLITS",96,1,128);
        decode_attn_cfg.global_wave_mode=env_int("G4_GLOBAL_WAVE_MODE",8,4,8)==4?4:8;
        const int qkv_all=env_tristate("G4_FUSED_QKV");
        fused_qkv_global=env_flag("G4_FUSED_QKV_GLOBAL",qkv_all<0?true:(qkv_all!=0));
        fused_qkv_local=env_flag("G4_FUSED_QKV_LOCAL",qkv_all<0?false:(qkv_all!=0));
        quant_b1_verify_attn=env_flag("G4_26B_QUANT_B1_VERIFY_ATTN",true);
        quant_b1_fused_qkv=env_flag("G4_26B_QUANT_B1_FUSED_QKV",true);
        fused_down_top8_mode=env_tristate("G4_FUSED_DOWN_TOP8");
        fused_attn_out=env_flag("G4_FUSED_ATTN_OUT",false);
        fused_down_finish=offload.active?false:env_flag("G4_FUSED_DOWN_FINISH",false);
        parallel_dense_mode=env_tristate("G4_PARALLEL_DENSE");
        persistent_attn_mode=env_flag("G4_PERSISTENT_ATTN",false)?1:0;
        persistent_attn_max_batch=env_int("G4_PERSISTENT_ATTN_MAX_BATCH",-1,0,4);
        persistent_attn_global=env_flag("G4_PERSISTENT_ATTN_GLOBAL",true);
        persistent_ffn_mode=offload.active?0:(env_flag("G4_PERSISTENT_FFN",false)?1:0);
        moe_wmma_3slice_mode=env_int("G4_MOE_WMMA_3SLICE",0,0,2);
        // Default: fast WMMA prefill in skip0 (full 2-pass hi+lo/256 Dense+MoE +
        // FP16 WMMA attention). Set G4_FAST_WMMA_SKIP_LO=3 or G4_ULTRA_FAST=1 for
        // ultra-fast 1-pass mode, or G4_FP16_PREFILL_FAST_WMMA=0 for 0-bit-exact mode.
        fp16_prefill_fast_wmma=env_int("G4_FP16_PREFILL_FAST_WMMA",1,0,2);
        fast_wmma_skip_lo=env_int("G4_FAST_WMMA_SKIP_LO",env_flag("G4_ULTRA_FAST",false)?3:0,0,3);
        fast_wmma_online_attn=env_flag("G4_FAST_WMMA_ONLINE_ATTN",true);
        std::array<std::array<bool,128>,30> offload_is_off{};
        if(offload.active){
            if(elastic.active){
                std::array<uint32_t,30> k_el_layer{};
                compute_offload_placement(elastic_k_el,k_el_layer,elastic_is_el);
                for(auto& row:elastic.expert_to_slab)row.fill(-1);
                struct PriorPair { uint16_t freq; uint8_t l; uint8_t e; };
                std::vector<PriorPair> el_list;
                el_list.reserve(size_t(elastic_k_el)*30u);
                for(uint8_t l=0;l<30;++l){
                    elastic_pinned_layer[l]=128u-k_el_layer[l];
                    int g_slot=0;
                    for(uint8_t e=0;e<128;++e){
                        offload.expert_hits[l][e]=0;
                        offload.dev_gu_ptrs_host[l][e]=nullptr;
                        offload.dev_dn_ptrs_host[l][e]=nullptr;
                        offload.host_gu_ptrs[l][e]=nullptr;
                        offload.host_dn_ptrs[l][e]=nullptr;
                        if(elastic_is_el[l][e]){
                            el_list.push_back({kGemma4ExpertPrior[l][e],l,e});
                        }else{
                            offload.slot_map[l][e]=int16_t(g_slot++);
                        }
                    }
                }
                // Sort elastic experts hottest-first so slab 0 holds hottest elastic experts
                // and slab M_elastic-1 holds the coldest (evicted first).
                std::stable_sort(el_list.begin(),el_list.end(),[](const PriorPair& a,const PriorPair& b){
                    return a.freq>b.freq;
                });
                const uint32_t m_elastic=plan.elastic_expert_slabs;
                const uint32_t e_per_slab=elastic.geom.experts_per_slab;
                elastic.exp_slabs.resize(m_elastic);
                for(size_t idx=0;idx<el_list.size();++idx){
                    const uint32_t s_idx=uint32_t(idx/e_per_slab);
                    const uint32_t in_idx=uint32_t(idx%e_per_slab);
                    auto& es=elastic.exp_slabs[s_idx];
                    es.experts.push_back({el_list[idx].l,el_list[idx].e,
                                          uint32_t(size_t(in_idx)*kExpertTotalBytes)});
                    elastic.expert_to_slab[el_list[idx].l][el_list[idx].e]=int32_t((s_idx<<8)|in_idx);
                }
                // Reserve virtual address ranges (0 B physical VRAM until mapped).
                elastic.va_kv_k_size=size_t(elastic.max_kv_slabs)*size_t(elastic.geom.plane_k_bytes);
                elastic.va_kv_v_size=size_t(elastic.max_kv_slabs)*size_t(elastic.geom.plane_v_bytes);
                elastic.va_exp_size=size_t(m_elastic)*size_t(elastic.geom.slab_bytes);
                for(int gl=0;gl<5;++gl){
                    check(hipMemAddressReserve(&elastic.va_kv_k[gl],elastic.va_kv_k_size,elastic.geom.vmm_gran,nullptr,0));
                    check(hipMemAddressReserve(&elastic.va_kv_v[gl],elastic.va_kv_v_size,elastic.geom.vmm_gran,nullptr,0));
                }
                check(hipMemAddressReserve(&elastic.va_exp,elastic.va_exp_size,elastic.geom.vmm_gran,nullptr,0));
                // Upfront physical VMM slab creation (10 whole handles per slab, OOM-proof).
                hipMemAllocationProp prop{};
                prop.type=hipMemAllocationTypePinned;
                prop.location.type=hipMemLocationTypeDevice;
                prop.location.id=elastic.dev;
                elastic.phys_slabs.resize(elastic.total_phys_slabs);
                for(uint32_t ps=0;ps<elastic.total_phys_slabs;++ps){
                    auto& sl=elastic.phys_slabs[ps];
                    for(int gl=0;gl<5;++gl){
                        check(hipMemCreate(&sl.k_h[gl],size_t(elastic.geom.plane_k_bytes),&prop,0));
                        sl.k_valid[gl]=true;
                        check(hipMemCreate(&sl.v_h[gl],size_t(elastic.geom.plane_v_bytes),&prop,0));
                        sl.v_valid[gl]=true;
                    }
                }
                elastic.kv_slab_phys.assign(elastic.max_kv_slabs,-1);
                elastic.kv_slab_used_pages.assign(elastic.max_kv_slabs,0u);
                const uint32_t init_exp_slabs=m_elastic-elastic.evicted_slabs;
                uint32_t next_phys=0;
                for(uint32_t s=0;s<init_exp_slabs;++s){
                    elastic.map_slab_to_expert(int32_t(next_phys),s);
                    elastic.exp_slabs[s].phys_slab=int32_t(next_phys);
                    ++next_phys;
                }
                for(uint32_t ks=0;ks<elastic.mapped_kv_slabs;++ks){
                    elastic.map_slab_to_kv(int32_t(next_phys),ks);
                    elastic.kv_slab_phys[ks]=int32_t(next_phys);
                    ++next_phys;
                }
                // Allocate pinned host mirror buffers for pre-mirrored mode OR initially-evicted slabs.
                offload.k_off_layer.fill(0u);
                offload.k_res_layer.fill(128u);
                offload.active_cold_count=0u;
                for(uint32_t s=0;s<m_elastic;++s){
                    auto& es=elastic.exp_slabs[s];
                    const bool is_res=(es.phys_slab>=0);
                    if(elastic.pre_mirrored || !is_res){
                        es.host_buf=PinnedHostBuf(es.experts.size()*kExpertTotalBytes);
                        es.host_valid=true;
                    }
                    auto* gpu_base=is_res?static_cast<std::byte*>(elastic.exp_slab_va(s)):nullptr;
                    auto* host_base=es.host_valid?static_cast<std::byte*>(es.host_buf.p):nullptr;
                    for(const auto& loc:es.experts){
                        if(is_res){
                            offload.slot_map[loc.layer][loc.expert]=kElasticResidentSlot;
                            offload.dev_gu_ptrs_host[loc.layer][loc.expert]=gpu_base+loc.offset;
                            offload.dev_dn_ptrs_host[loc.layer][loc.expert]=gpu_base+loc.offset+kExpertGateUpBytes;
                        }else{
                            offload.slot_map[loc.layer][loc.expert]=kElasticEvictedSlot;
                            ++offload.k_off_layer[loc.layer];
                            --offload.k_res_layer[loc.layer];
                            ++offload.active_cold_count;
                        }
                        if(es.host_valid){
                            offload.host_gu_ptrs[loc.layer][loc.expert]=host_base+loc.offset;
                            offload.host_dn_ptrs[loc.layer][loc.expert]=host_base+loc.offset+kExpertGateUpBytes;
                        }
                    }
                }
            }else{
                compute_offload_placement(offload.k_off,offload.k_off_layer,offload_is_off);
                offload.active_cold_count=0u;
                for(int l=0;l<30;++l){
                    offload.k_res_layer[l]=128u-offload.k_off_layer[l];
                    offload.active_cold_count+=offload.k_off_layer[l];
                    if(offload.k_off_layer[l]>0){
                        offload.host_gu[l]=PinnedHostBuf(size_t(offload.k_off_layer[l])*kExpertGateUpBytes);
                        offload.host_dn[l]=PinnedHostBuf(size_t(offload.k_off_layer[l])*kExpertDownBytes);
                    }
                    int g_slot=0,h_slot=0;
                    for(uint32_t e=0;e<128;++e){
                        offload.expert_hits[l][e]=0;
                        offload.dev_gu_ptrs_host[l][e]=nullptr;
                        offload.dev_dn_ptrs_host[l][e]=nullptr;
                        if(offload_is_off[l][e]){
                            offload.slot_map[l][e]=int16_t(-h_slot-1);
                            offload.host_gu_ptrs[l][e]=static_cast<const std::byte*>(offload.host_gu[l].p)+size_t(h_slot)*kExpertGateUpBytes;
                            offload.host_dn_ptrs[l][e]=static_cast<const std::byte*>(offload.host_dn[l].p)+size_t(h_slot)*kExpertDownBytes;
                            ++h_slot;
                        }else{
                            offload.slot_map[l][e]=int16_t(g_slot);
                            offload.host_gu_ptrs[l][e]=nullptr;
                            offload.host_dn_ptrs[l][e]=nullptr;
                            ++g_slot;
                        }
                    }
                }
            }
            offload.max_rows=std::max<uint32_t>(options.sessions,
                options.prefill_backend!=PrefillBackend::sequential?1280u:4u);
            const size_t id_bytes=aligned(size_t(offload.max_rows)*8u*4u);
            const size_t cold_out_b=aligned(size_t(kOffloadCpuScatterChunk)*H*4u);
            const size_t ptr_tbl_b=aligned(30ull*128ull*sizeof(void*));
            const size_t hits_b=aligned(30ull*128ull*sizeof(uint32_t));
            const size_t flags_b=aligned(64ull*sizeof(uint32_t));
            offload.dev_work=Buffer(plan.offload_dma_workspace_bytes);
            auto* dp=static_cast<std::byte*>(offload.dev_work.p);
            auto take=[&](size_t b){void* rptr=dp;dp+=b;return rptr;};
            offload.d_hot_tok=static_cast<int32_t*>(take(id_bytes));
            offload.d_hot_slot=static_cast<int32_t*>(take(id_bytes));
            offload.d_hot_out=static_cast<int32_t*>(take(id_bytes));
            offload.d_cold_slots=static_cast<int32_t*>(take(id_bytes));
            offload.d_wmma_ids[0]=static_cast<int32_t*>(take(id_bytes));
            offload.d_wmma_ids[1]=static_cast<int32_t*>(take(id_bytes));
            offload.d_cold_out=static_cast<float*>(take(cold_out_b));
            offload.d_gu_ptrs=static_cast<const void**>(take(ptr_tbl_b));
            offload.d_dn_ptrs=static_cast<const void**>(take(ptr_tbl_b));
            offload.d_expert_hits=static_cast<uint32_t*>(take(hits_b));
            auto* d_flags=static_cast<uint32_t*>(take(flags_b));
            offload.d_has_cold=d_flags;
            offload.d_step_seq=d_flags+32;
            offload.d_timeout_flag=d_flags+33;
            check(hipMemset(offload.d_expert_hits,0,hits_b));
            check(hipMemset(d_flags,0,flags_b));
            if(options.prefill_backend!=PrefillBackend::sequential){
                const size_t sgu_b=aligned(size_t(kOffloadDmaBatch)*kExpertGateUpBytes);
                const size_t sdn_b=aligned(size_t(kOffloadDmaBatch)*kExpertDownBytes);
                for(int b=0;b<2;++b){
                    offload.d_stage_gu[b]=take(sgu_b);
                    offload.d_stage_dn[b]=take(sdn_b);
                }
            }
            offload.h_ids_buf=PinnedHostBuf(id_bytes);
            offload.h_tmp_buf=PinnedHostBuf(size_t(offload.max_rows)*H*4u);
            offload.h_cold_out_buf=PinnedHostBuf(cold_out_b);
            offload.h_hot_tok_buf=PinnedHostBuf(id_bytes);
            offload.h_hot_slot_buf=PinnedHostBuf(id_bytes);
            offload.h_hot_out_buf=PinnedHostBuf(id_bytes);
            offload.h_cold_slots_buf=PinnedHostBuf(id_bytes);
            offload.h_wmma_ids_buf[0]=PinnedHostBuf(id_bytes);
            offload.h_wmma_ids_buf[1]=PinnedHostBuf(id_bytes);
            if(env_flag("G4_OFFLOAD_MAILBOX",true)){
                try{
                    offload.mailbox=CoherentMailboxBuf(30);
                }catch(const std::exception& e){
                    std::cerr << "WARNING: [FailNot] Coherent mailbox allocation failed (" << e.what()
                              << "); falling back to DMA offload path.\n";
                    offload.mailbox={};
                }
            }
            check(hipStreamCreateWithFlags(&offload.dma_stream,hipStreamNonBlocking));
            check(hipEventCreateWithFlags(&offload.ids_ready_ev,hipEventDisableTiming));
            for(int b=0;b<2;++b){
                check(hipEventCreateWithFlags(&offload.buf_ready_ev[b],hipEventDisableTiming));
                check(hipEventCreateWithFlags(&offload.buf_free_ev[b],hipEventDisableTiming));
            }
            const auto detected_isa=detect_cpu_moe_isa();
            offload.cpu_pool=std::make_unique<CpuMoePool>(
                options.cpu_threads,detected_isa,detect_cpu_moe_precision(detected_isa));
        }
        // Streamed H2D upload through an RAII pinned staging buffer (64 MiB default,
        // configurable via G4_STAGING_MIB=4..2048). Avoids faulting the 14+ GiB GGUF
        // mmap into host RAM / amdgpu svm_range_restore livelocks on 16 GiB RAM hosts.
        uint64_t stage_bytes = 64ull << 20;
        if (const char* s = std::getenv("G4_STAGING_MIB")) {
            const long v = std::atol(s);
            if (v >= 4 && v <= 2048) stage_bytes = uint64_t(v) << 20;
        }
        PinnedHostBuf stage_buf(stage_bytes);
        auto* stage = static_cast<std::byte*>(stage_buf.p);
        auto file_copy = [&](void* dst, uint64_t file_off, uint64_t n) {
            r.read_at(file_off, dst, size_t(n));
            r.drop_cache(file_off, size_t(n));
        };
        auto gpu_upload = [&](std::byte* dst, uint64_t file_off, uint64_t n) {
            for (uint64_t done = 0; done < n;) {
                const uint64_t c = std::min(n - done, stage_bytes);
                r.read_at(file_off + done, stage, size_t(c));
                check(hipMemcpy(dst + done, stage, size_t(c), hipMemcpyHostToDevice));
                r.drop_cache(file_off + done, size_t(c));
                done += c;
            }
        };
        uint64_t offset=0;
        for(const auto& t:r.tensors()) {
            const uint64_t t_begin=r.data_offset()+t.offset;
            int el=0;bool is_gu=false;
            if(offload.active && parse_expert_tensor_name(t.name,el,is_gu)){
                const uint64_t per_exp=is_gu?kExpertGateUpBytes:kExpertDownBytes;
                const uint32_t l_pin=elastic.active?elastic_pinned_layer[el]:offload.k_res_layer[el];
                const uint64_t gpu_b=uint64_t(l_pin)*per_exp;
                std::byte* gbase=nullptr;
                if(gpu_b>0){
                    gbase=static_cast<std::byte*>(weights.p)+offset;
                    tensors.emplace(t.name,gbase);
                    offset+=aligned(gpu_b);
                }else{
                    tensors.emplace(t.name,nullptr);
                }
                if(elastic.active){
                    const size_t part_off=is_gu?0u:size_t(kExpertGateUpBytes);
                    for(uint32_t e=0;e<128;++e){
                        const uint64_t src=t_begin+uint64_t(e)*per_exp;
                        const int32_t code=elastic.expert_to_slab[el][e];
                        if(code<0){
                            const int16_t sm=offload.slot_map[el][e];
                            std::byte* dst=gbase+size_t(sm)*per_exp;
                            gpu_upload(dst,src,per_exp);
                            if(is_gu)offload.dev_gu_ptrs_host[el][e]=dst;
                            else offload.dev_dn_ptrs_host[el][e]=dst;
                        }else{
                            const uint32_t s_idx=uint32_t(code>>8);
                            const uint32_t in_idx=uint32_t(code&0xFF);
                            auto& es=elastic.exp_slabs[s_idx];
                            const size_t sub_off=size_t(es.experts[in_idx].offset)+part_off;
                            if(es.host_valid){
                                auto* hdst=static_cast<std::byte*>(es.host_buf.p)+sub_off;
                                r.read_at(src,hdst,size_t(per_exp));
                                if(es.phys_slab>=0){
                                    check(hipMemcpy(static_cast<std::byte*>(elastic.exp_slab_va(s_idx))+sub_off,
                                                    hdst,size_t(per_exp),hipMemcpyHostToDevice));
                                }
                                r.drop_cache(src,size_t(per_exp));
                            }else if(es.phys_slab>=0){
                                gpu_upload(static_cast<std::byte*>(elastic.exp_slab_va(s_idx))+sub_off,
                                           src,per_exp);
                            }
                        }
                    }
                }else{
                    auto* hbase=static_cast<std::byte*>(is_gu?offload.host_gu[el].p:offload.host_dn[el].p);
                    for(uint32_t e=0;e<128;++e){
                        const int16_t sm=offload.slot_map[el][e];
                        const uint64_t src=t_begin+uint64_t(e)*per_exp;
                        if(sm>=0){
                            std::byte* dst=gbase+size_t(sm)*per_exp;
                            gpu_upload(dst,src,per_exp);
                            if(is_gu)offload.dev_gu_ptrs_host[el][e]=dst;
                            else offload.dev_dn_ptrs_host[el][e]=dst;
                        }else{
                            const size_t hidx=size_t(-int(sm)-1);
                            file_copy(hbase+hidx*per_exp,src,per_exp);
                        }
                    }
                }
            }else{
                auto p=static_cast<std::byte*>(weights.p)+offset;tensors.emplace(t.name,p);
                gpu_upload(p,t_begin,t.byte_size);
                offset+=aligned(t.byte_size);
            }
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
            allocate_prefill_scratch(pf,prefill_work,false);
            if(options.prefill_backend==PrefillBackend::wmma){
                wmma_route_bytes=pf.wmma_route_bytes;
                wmma_status=Buffer(256);
            }
#ifdef G4_HAS_GGML_PREFILL
            if(options.prefill_backend==PrefillBackend::ggml){
                ggml_prefill=std::make_unique<gpu::GgmlPrefill>();wmma_status=Buffer(256);
            }else
#endif
            blas=std::make_unique<gpu::Q4Blas>(4096,pf.blas_scratch,gpu::Q4Blas::workspace_bytes);
            if(blas && fp16_prefill_fast_wmma>0) blas->set_fast_mode(true,(fast_wmma_skip_lo&1)!=0);
        }
        check(hipStreamCreateWithFlags(&execution_stream,hipStreamNonBlocking));
        if(offload.active){
            sync_offload_ptr_tables();
            offload.mailbox_enabled=offload.mailbox.host && probe_offload_mailbox();
            if(offload.mailbox_enabled)offload.start_mailbox_thread();
            else if(!elastic.active)options.decode_graph=false;
        }
        auto attn_cfg=blas_attention_config(options);
        if(options.tiled_prefill_attention)
            tiled_prefill=std::make_unique<gpu::BlasAttention>(attn_cfg,pf.attention,pf.attention_bytes,execution_stream,blas?blas->lt_handle():nullptr);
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
        if(use_second_lane){
            second_lane_checked=true;
            init_second_lane();
        }
        prefill_parallel_dense=use_prefill_parallel_dense;
        const bool need_dense_stream=prefill_parallel_dense || (!options.fused_ffn_dag &&
            (options.parallel_ffn || parallel_dense_mode>0 || (parallel_dense_mode<0 && options.sessions>=4)));
        if(need_dense_stream){
            check(hipStreamCreateWithFlags(&dense_stream,hipStreamNonBlocking));
            check(hipEventCreateWithFlags(&dense_ready,hipEventDisableTiming));
            check(hipEventCreateWithFlags(&dense_done,hipEventDisableTiming));
        }
        if(prefill_parallel_dense && blas){
            dense_pf_work=Buffer(dense_pf_buf_bytes);
            auto* db=static_cast<std::byte*>(dense_pf_work.p);
            dense_pf_gate=reinterpret_cast<float*>(db);
            dense_pf_up=reinterpret_cast<float*>(db+dense_pf_gate_b);
            dense_blas=std::make_unique<gpu::Q4Blas>(4096,db+times(2ull,dense_pf_gate_b),
                gpu::Q4Blas::workspace_bytes,blas->lt_handle(),true);
            if(fp16_prefill_fast_wmma>0) dense_blas->set_fast_mode(true,(fast_wmma_skip_lo&1)!=0);
        }
        positions.resize(options.sessions,0);failed_sessions.resize(options.sessions,false);kv.resize(options.sessions);
        auto c=static_cast<std::byte*>(cache.p);
        const auto kv_k_fmt=options.effective_kv_k_format();
        const auto kv_v_fmt=options.effective_kv_v_format();
        use_paged_kv=options.effective_paged_kv();
        if(use_paged_kv){
            global_pool_pages=plan.global_kv_pages;
            global_pool_tokens=global_pool_pages*kKvPageTokens;
            max_logical_pages=kv_pages_for_tokens(options.context);
            for(uint32_t s=0;s<options.sessions;++s)for(int l=0;l<30;++l){
                if(l%6==5)continue;
                const uint64_t cap=uint64_t(local_capacity(options));
                const auto kbytes=times(cap,kv_token_bytes(kv_k_fmt,8u,256u));
                const auto vbytes=times(cap,kv_token_bytes(kv_v_fmt,8u,256u));
                auto kp=c;c+=kbytes;auto vp=c;c+=vbytes;kv[s][l]={kp,vp};
            }
            if(elastic.active){
                for(int gl=0;gl<5;++gl){
                    global_pool_kv[gl]={elastic.va_kv_k[gl],elastic.va_kv_v[gl]};
                    for(uint32_t s=0;s<options.sessions;++s)kv[s][gl*6+5]=global_pool_kv[gl];
                }
            }else{
                for(int gl=0;gl<5;++gl){
                    const auto kbytes=times(uint64_t(global_pool_tokens),kv_token_bytes(kv_k_fmt,2u,512u));
                    const auto vbytes=times(uint64_t(global_pool_tokens),kv_token_bytes(kv_v_fmt,2u,512u));
                    auto kp=c;c+=kbytes;auto vp=c;c+=vbytes;
                    global_pool_kv[gl]={kp,vp};
                    for(uint32_t s=0;s<options.sessions;++s)kv[s][gl*6+5]={kp,vp};
                }
            }
            const uint64_t pt_bytes=aligned(times(times(uint64_t(options.sessions),uint64_t(max_logical_pages)),4ull));
            d_page_table=reinterpret_cast<int32_t*>(c);c+=pt_bytes;
            check(hipMemset(d_page_table,0,pt_bytes));
            const uint32_t init_mapped_pages=elastic.active
                ? (elastic.mapped_kv_slabs*elastic.geom.pages_per_slab)
                : global_pool_pages;
            free_global_pages.reserve(global_pool_pages);
            free_global_pages.resize(init_mapped_pages);
            for(uint32_t p=0;p<init_mapped_pages;++p)free_global_pages[p]=int32_t(p);
            std::make_heap(free_global_pages.begin(),free_global_pages.end(),std::greater<int32_t>{});
            session_global_pages.resize(options.sessions);
            for(auto& sp:session_global_pages)sp.reserve(max_logical_pages);
        }else{
            for(uint32_t s=0;s<options.sessions;++s)for(int l=0;l<30;++l){
                const bool full=(l%6==5);
                const uint64_t cap=full?uint64_t(options.context):uint64_t(local_capacity(options));
                const uint32_t kh=full?2u:8u, hd=full?512u:256u;
                const auto kbytes=times(cap,kv_token_bytes(kv_k_fmt,kh,hd));
                const auto vbytes=times(cap,kv_token_bytes(kv_v_fmt,kh,hd));
                auto kp=c;c+=kbytes;auto vp=c;c+=vbytes;kv[s][l]={kp,vp};
            }
        }
        if(uint64_t(c-static_cast<std::byte*>(cache.p))!=cache_buf_bytes)
            throw std::logic_error("KV layout does not match plan");
    }
    int32_t pop_free_global_page(){
        std::pop_heap(free_global_pages.begin(),free_global_pages.end(),std::greater<int32_t>{});
        const int32_t p=free_global_pages.back();
        free_global_pages.pop_back();
        if(elastic.active){
            const uint32_t ks=uint32_t(p)/elastic.geom.pages_per_slab;
            ++elastic.kv_slab_used_pages[ks];
        }
        return p;
    }
    void push_free_global_page(int32_t p){
        if(elastic.active){
            const uint32_t ks=uint32_t(p)/elastic.geom.pages_per_slab;
            if(elastic.kv_slab_used_pages[ks]>0)--elastic.kv_slab_used_pages[ks];
        }
        free_global_pages.push_back(p);
        std::push_heap(free_global_pages.begin(),free_global_pages.end(),std::greater<int32_t>{});
    }
    void unmap_elastic_slab(int32_t phys){
        const auto status=elastic.unmap_slab(phys);
        if(status!=hipSuccess){
            mark_model_corrupted("elastic VMM slab unmap failed");
            check(status);
        }
    }
    // Evicts the coldest GPU-resident elastic expert slab to CPU host RAM and remaps
    // its 10 physical VMM handles into the next contiguous global KV slab (~230 us when pre-mirrored).
    bool elastic_evict_one_slab(){
        require_model_healthy();
        if(!elastic.active || elastic.evictable_slabs_remaining()==0u)return false;
        if(execution_stream)check(hipStreamSynchronize(execution_stream));
        if(dense_stream)check(hipStreamSynchronize(dense_stream));
        if(offload.dma_stream)check(hipStreamSynchronize(offload.dma_stream));
        offload.wait_mailbox_quiescent();

        // Pick coldest GPU-resident elastic slab (lowest aggregate hit score; tie-break: highest index = coldest prior).
        int victim_slot=-1;
        uint64_t best_hits=UINT64_MAX;
        for(int s=int(elastic.exp_slabs.size())-1;s>=0;--s){
            const auto& es=elastic.exp_slabs[size_t(s)];
            if(es.phys_slab<0)continue;
            uint64_t sh=0;
            for(const auto& loc:es.experts)sh+=offload.expert_hits[loc.layer][loc.expert];
            if(victim_slot<0 || sh<best_hits){
                best_hits=sh;
                victim_slot=s;
            }
        }
        if(victim_slot<0)return false;

        auto& victim=elastic.exp_slabs[size_t(victim_slot)];
        // Ensure host copy exists BEFORE mutating any GPU mapping (transactional safety).
        if(!victim.host_valid){
            PinnedHostBuf lazy_buf(victim.experts.size()*kExpertTotalBytes);
            check(hipMemcpy(lazy_buf.p,elastic.exp_slab_va(uint32_t(victim_slot)),
                            victim.experts.size()*kExpertTotalBytes,hipMemcpyDeviceToHost));
            victim.host_buf=std::move(lazy_buf);
            victim.host_valid=true;
        }

        const int32_t phys=victim.phys_slab;
        const uint32_t new_kv_slot=elastic.mapped_kv_slabs;
        // Remap physical slab: va_exp[victim_slot] -> va_kv[new_kv_slot].
        unmap_elastic_slab(phys);
        try{
            elastic.map_slab_to_kv(phys,new_kv_slot);
        }catch(...){
            // Best-effort rollback back into va_exp. If rollback fails, va_exp[victim_slot]
            // stays unmapped while d_gu_ptrs still references it -> permanently poison model.
            try{
                check(elastic.unmap_slab(phys));
                elastic.map_slab_to_expert(phys,uint32_t(victim_slot));
                check(hipMemcpy(elastic.exp_slab_va(uint32_t(victim_slot)),victim.host_buf.p,
                                victim.experts.size()*kExpertTotalBytes,hipMemcpyHostToDevice));
            }catch(...){
                mark_model_corrupted("elastic VMM eviction rollback failed");
            }
            throw;
        }

        victim.phys_slab=-1;
        elastic.kv_slab_phys[new_kv_slot]=phys;
        ++elastic.mapped_kv_slabs;
        ++elastic.evicted_slabs;
        ++elastic.evictions;
        elastic.last_evict_time=std::chrono::steady_clock::now();

        auto* hbase=static_cast<const std::byte*>(victim.host_buf.p);
        for(const auto& loc:victim.experts){
            offload.slot_map[loc.layer][loc.expert]=kElasticEvictedSlot;
            offload.dev_gu_ptrs_host[loc.layer][loc.expert]=nullptr;
            offload.dev_dn_ptrs_host[loc.layer][loc.expert]=nullptr;
            offload.host_gu_ptrs[loc.layer][loc.expert]=hbase+loc.offset;
            offload.host_dn_ptrs[loc.layer][loc.expert]=hbase+loc.offset+kExpertGateUpBytes;
            ++offload.k_off_layer[loc.layer];
            if(offload.k_res_layer[loc.layer]>0)--offload.k_res_layer[loc.layer];
            ++offload.active_cold_count;
        }
        try{ sync_offload_ptr_tables(); }
        catch(...){
            mark_model_corrupted("elastic VMM eviction pointer-table sync failed");
            throw;
        }

        const uint32_t p_begin=new_kv_slot*elastic.geom.pages_per_slab;
        for(uint32_t i=0;i<elastic.geom.pages_per_slab;++i){
            free_global_pages.push_back(int32_t(p_begin+i));
            std::push_heap(free_global_pages.begin(),free_global_pages.end(),std::greater<int32_t>{});
        }
        std::cerr << "[FailNot Elastic] Evicted expert slab #" << victim_slot
                  << " (" << victim.experts.size() << " experts -> CPU, "
                  << (elastic.pre_mirrored?"0-copy pre-mirrored":"lazy-d2h")
                  << ") -> +" << elastic.geom.pages_per_slab << " KV pages (mapped_kv="
                  << (elastic.mapped_kv_slabs*elastic.geom.pages_per_slab) << "/" << global_pool_pages
                  << " pages, active_offloaded=" << offload.active_cold_count << "/3840 experts)\n";
        return true;
    }
    std::optional<std::chrono::steady_clock::time_point> elastic_reclaim_deadline() const noexcept {
        if(!elastic.active || elastic.evicted_slabs==0u || model_corrupted_reason.load(std::memory_order_acquire))
            return std::nullopt;
        if(elastic.mapped_kv_slabs<=elastic.min_kv_slabs)return std::nullopt;
        const uint32_t top_kv=elastic.mapped_kv_slabs-1u;
        if(elastic.kv_slab_used_pages[top_kv]!=0u)return std::nullopt;
        const bool live_pages=std::any_of(session_global_pages.begin(),session_global_pages.end(),
                                          [](const auto& pages){return !pages.empty();});
        if(live_pages && free_global_pages.size()<2u*size_t(elastic.geom.pages_per_slab))return std::nullopt;
        return elastic.evictions>0 ? elastic.last_evict_time+kElasticReclaimCooldown
                                   : std::chrono::steady_clock::time_point::min();
    }
    // Reclaims unused tail KV slabs back into GPU-resident expert slabs when safe.
    uint32_t reclaim_elastic_expert_slabs(bool force=false){
        require_model_healthy();
        if(!elastic.active || elastic.evicted_slabs==0u)return 0u;
        if(!force && elastic.evictions>0){
            const auto elapsed=std::chrono::steady_clock::now()-elastic.last_evict_time;
            if(elapsed<kElasticReclaimCooldown)return 0u;
        }
        uint32_t total_used_pages=0u;
        for(const auto& sp:session_global_pages)total_used_pages+=uint32_t(sp.size());

        auto can_reclaim_top=[&]() -> bool {
            if(elastic.evicted_slabs==0u || elastic.mapped_kv_slabs<=elastic.min_kv_slabs)return false;
            const uint32_t top_kv=elastic.mapped_kv_slabs-1u;
            if(elastic.kv_slab_used_pages[top_kv]!=0u)return false;
            if(!force && total_used_pages>0u && free_global_pages.size()<2u*size_t(elastic.geom.pages_per_slab))
                return false;
            return true;
        };
        if(!can_reclaim_top())return 0u;

        if(execution_stream)check(hipStreamSynchronize(execution_stream));
        if(dense_stream)check(hipStreamSynchronize(dense_stream));
        if(offload.dma_stream)check(hipStreamSynchronize(offload.dma_stream));
        offload.wait_mailbox_quiescent();

        uint32_t promoted=0u;
        while(can_reclaim_top()){
            // Pick hottest evicted elastic slab (highest hit score; tie-break: lowest index = hottest prior).
            int target_slot=-1;
            uint64_t best_hits=0;
            for(size_t s=0;s<elastic.exp_slabs.size();++s){
                const auto& es=elastic.exp_slabs[s];
                if(es.phys_slab>=0)continue;
                uint64_t sh=0;
                for(const auto& loc:es.experts)sh+=offload.expert_hits[loc.layer][loc.expert];
                if(target_slot<0 || sh>best_hits){
                    best_hits=sh;
                    target_slot=int(s);
                }
            }
            if(target_slot<0)break;

            const uint32_t top_kv=elastic.mapped_kv_slabs-1u;
            const int32_t phys=elastic.kv_slab_phys[top_kv];
            const int32_t p_lo=int32_t(top_kv*elastic.geom.pages_per_slab);
            const int32_t p_hi=int32_t((top_kv+1u)*elastic.geom.pages_per_slab);
            auto& target=elastic.exp_slabs[size_t(target_slot)];

            // Unmap top KV slab and map back into va_exp[target_slot].
            unmap_elastic_slab(phys);
            try{
                elastic.map_slab_to_expert(phys,uint32_t(target_slot));
                check(hipMemcpy(elastic.exp_slab_va(uint32_t(target_slot)),target.host_buf.p,
                                target.experts.size()*kExpertTotalBytes,hipMemcpyHostToDevice));
            }catch(...){
                try{
                    check(elastic.unmap_slab(phys));
                    elastic.map_slab_to_kv(phys,top_kv);
                }catch(...){
                    mark_model_corrupted("elastic VMM reclamation rollback failed");
                }
                if(promoted>0){
                    try{ sync_offload_ptr_tables(); }
                    catch(...){ mark_model_corrupted("elastic VMM reclamation pointer-table sync failed"); }
                }
                throw;
            }

            // Remove top_kv page IDs from free_global_pages min-heap.
            free_global_pages.erase(
                std::remove_if(free_global_pages.begin(),free_global_pages.end(),
                               [p_lo,p_hi](int32_t p){ return p>=p_lo && p<p_hi; }),
                free_global_pages.end());
            std::make_heap(free_global_pages.begin(),free_global_pages.end(),std::greater<int32_t>{});

            target.phys_slab=phys;
            elastic.kv_slab_phys[top_kv]=-1;
            --elastic.mapped_kv_slabs;
            --elastic.evicted_slabs;
            ++elastic.promotions;

            auto* gbase=static_cast<const std::byte*>(elastic.exp_slab_va(uint32_t(target_slot)));
            for(const auto& loc:target.experts){
                offload.slot_map[loc.layer][loc.expert]=kElasticResidentSlot;
                offload.dev_gu_ptrs_host[loc.layer][loc.expert]=gbase+loc.offset;
                offload.dev_dn_ptrs_host[loc.layer][loc.expert]=gbase+loc.offset+kExpertGateUpBytes;
                if(!elastic.pre_mirrored){
                    offload.host_gu_ptrs[loc.layer][loc.expert]=nullptr;
                    offload.host_dn_ptrs[loc.layer][loc.expert]=nullptr;
                }
                if(offload.k_off_layer[loc.layer]>0)--offload.k_off_layer[loc.layer];
                ++offload.k_res_layer[loc.layer];
                if(offload.active_cold_count>0)--offload.active_cold_count;
            }
            if(!elastic.pre_mirrored){
                target.host_buf=PinnedHostBuf{};
                target.host_valid=false;
            }
            ++promoted;
        }
        if(promoted>0){
            try{ sync_offload_ptr_tables(); }
            catch(...){ mark_model_corrupted("elastic VMM reclamation pointer-table sync failed"); throw; }
            std::cerr << "[FailNot Elastic] Reclaimed " << promoted
                      << " expert slab(s) back to GPU (mapped_kv="
                      << (elastic.mapped_kv_slabs*elastic.geom.pages_per_slab) << "/" << global_pool_pages
                      << " pages, active_offloaded=" << offload.active_cold_count << "/3840 experts)\n";
        }
        return promoted;
    }
    void ensure_global_pages_batch(std::span<const std::pair<uint32_t,uint32_t>> reqs){
        if(!use_paged_kv)return;
        size_t extra_needed=0;
        for(auto [s,needed_tokens]:reqs){
            const uint32_t need=kv_pages_for_tokens(needed_tokens);
            if(need>max_logical_pages)throw std::invalid_argument("paged KV request exceeds context");
            if(need>session_global_pages[s].size())extra_needed+=need-session_global_pages[s].size();
        }
        while(extra_needed>free_global_pages.size() && elastic.active){
            if(!elastic_evict_one_slab())break;
        }
        if(extra_needed>free_global_pages.size())
            throw std::runtime_error("paged global KV pool exhausted: needed="+std::to_string(extra_needed)+
                " pages, free="+std::to_string(free_global_pages.size())+
                " (total="+std::to_string(global_pool_pages)+")");
        for(auto [s,needed_tokens]:reqs){
            const uint32_t need=kv_pages_for_tokens(needed_tokens);
            auto& sp=session_global_pages[s];
            if(need<=sp.size())continue;
            const size_t old_sz=sp.size();
            while(sp.size()<need){
                sp.push_back(pop_free_global_page());
            }
            check(hipMemcpyAsync(d_page_table+size_t(s)*max_logical_pages+old_sz,
                sp.data()+old_sz,(need-old_sz)*sizeof(int32_t),hipMemcpyHostToDevice,execution_stream));
        }
    }
    void release_global_pages(uint32_t session){
        if(!use_paged_kv)return;
        auto& sp=session_global_pages[session];
        for(auto it=sp.rbegin();it!=sp.rend();++it)push_free_global_page(*it);
        sp.clear();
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
        std::vector<T> values(count);
        check(hipMemcpyAsync(values.data(),device,count*sizeof(T),hipMemcpyDeviceToHost,execution_stream));
        check(hipStreamSynchronize(execution_stream));
        if constexpr(std::is_same_v<T,float>){
            if(softcap) for(float& value:values) value=30.f*std::tanh(value/30.f);
        }
        std::ofstream file(dir/name,std::ios::binary);
        if constexpr(std::endian::native==std::endian::little){
            file.write(reinterpret_cast<const char*>(values.data()),std::streamsize(count*sizeof(T)));
        }else{
            for(T value:values){
                auto bytes=std::bit_cast<std::array<char,sizeof(T)>>(value);
                std::reverse(bytes.begin(),bytes.end());
                file.write(bytes.data(),bytes.size());
            }
        }
        if(!file)throw std::runtime_error("failed diagnostic tensor dump");
    }
    uint32_t cache_row(uint32_t session,uint32_t position,bool full) const{
        if(!full)return position%local_capacity(options);
        if(!use_paged_kv)return position;
        const auto page=session_global_pages[session][position>>kKvPageShift];
        return uint32_t(page)*kKvPageTokens+(position&kKvPageMask);
    }
    void dump_fp16_cache(uint32_t position,int layer,const void* keys,const void* values,
                         uint32_t row,int width) {
        if(options.effective_kv_k_format()!=KvFormat::f16 || options.effective_kv_v_format()!=KvFormat::f16)return;
        const size_t offset=size_t(row)*width;
        const auto suffix="_layer_"+std::to_string(layer)+".f16";
        dump(position,"cache_key"+suffix,static_cast<const uint16_t*>(keys)+offset,width);
        dump(position,"cache_value"+suffix,static_cast<const uint16_t*>(values)+offset,width);
    }
    void dump_output_logits(uint32_t position,const float* hidden){
        if(options.dump_dir.empty())return;
        dump(position,"final_hidden.f32",hidden,H);
        dump(position,"raw_logits.f32",logit,V);
        dump(position,"logits.f32",logit,V,true);
    }
    // All work uses the same ordered stream and the preallocated shared workspace.
    // Host-visible positions are committed by append only after GPU completion.
    void select_logits(int rows,const uint32_t* token_positions,uint32_t position,
                       std::span<float> raw_logits={}){
        if(!raw_logits.empty())
            check(hipMemcpyAsync(raw_logits.data(),logit,raw_logits.size_bytes(),hipMemcpyDeviceToHost,execution_stream));
        if(active_dynamic_sampling){
            gpu::apply_logit_penalties_batch(logit,V,rows,device_pen_ids,device_pen_counts,
                device_pen_lens,int(kMaxPenaltyTokens),device_pen_rp,device_pen_pp,
                device_pen_fp,30.f,execution_stream);
            gpu::sample_batch_fast_checked_per_row(logit,V,next,rows,token_positions,position,
                attention_work,attention_bytes,device_sample_cfgs,execution_stream);
        }else{
            // Select after softcap to preserve the earliest-token tie break.
            gpu::argmax_batch_fast_checked(logit,V,next,rows,attention_work,attention_bytes,nullptr,30.f,execution_stream);
        }
    }

    // Hybrid CPU-GPU MoE execution for offload.active == true.
    // Writes all n*8 raw unscaled expert down outputs directly into exdown[(row*8 + k)*H]
    // so downstream fast_scale_reduce_experts preserves exact k=0..7 FP32 summation order,
    // ffn_down_exps_scale rounding boundary, and final norms.
    void run_offloaded_moe(int l,const LayerWeights& lw,int n,
                           const float* tmp_in,const int32_t* ids_dev,
                           float* exgu_buf,float* exact_buf,float* exdown_buf,
                           bool use_wmma_prefill,bool moe_skip_lo,bool allow_fp16_round){
        (void)lw;
        const bool can_wmma_path=use_wmma_prefill && (n>=16 || offload.k_off_layer[l]==0u) &&
            pf.wmma_routes && offload.d_stage_gu[0]!=nullptr;
        auto launch_wmma_pair=[&](const void* w_gu,const void* w_dn,const int32_t* d_ids,int n_exp,
                                  const void* const* gu_ptrs,const void* const* dn_ptrs){
            if(n>1024){
                gpu::q4_wmma_grouped_fragments_large(w_gu,tmp_in,exgu_buf,1408,int(H),false,
                    d_ids,pf.wmma_routes,wmma_route_bytes,{n,n_exp,8},
                    static_cast<uint32_t*>(wmma_status.p),execution_stream,
                    moe_skip_lo,false,allow_fp16_round,true,gu_ptrs);
                gpu::q4_wmma_grouped_fragments_large(w_dn,exgu_buf,exdown_buf,int(H),704,true,
                    nullptr,pf.wmma_routes,wmma_route_bytes,{n,n_exp,8},
                    static_cast<uint32_t*>(wmma_status.p),execution_stream,
                    moe_skip_lo,true,allow_fp16_round,true,dn_ptrs);
            }else{
                gpu::q4_wmma_grouped_fragments(w_gu,tmp_in,exgu_buf,1408,int(H),false,
                    d_ids,pf.wmma_routes,wmma_route_bytes,{n,n_exp,8},
                    static_cast<uint32_t*>(wmma_status.p),execution_stream,
                    moe_skip_lo,false,allow_fp16_round,true,gu_ptrs);
                gpu::q4_wmma_grouped_fragments(w_dn,exgu_buf,exdown_buf,int(H),704,true,
                    nullptr,pf.wmma_routes,wmma_route_bytes,{n,n_exp,8},
                    static_cast<uint32_t*>(wmma_status.p),execution_stream,
                    moe_skip_lo,true,allow_fp16_round,true,dn_ptrs);
            }
        };

        // Zero-sync full-GPU WMMA fast path when layer l has 0 cold experts (e.g. Elastic 0/128 offloaded!).
        if(can_wmma_path && offload.k_off_layer[l]==0u){
            launch_wmma_pair(nullptr,nullptr,ids_dev,128,
                             offload.d_gu_ptrs+size_t(l)*128u,offload.d_dn_ptrs+size_t(l)*128u);
            return;
        }

        const int total_slots=n*8;
        auto* h_ids=static_cast<int32_t*>(offload.h_ids_buf.p);
        check(hipMemcpyAsync(h_ids,ids_dev,size_t(total_slots)*sizeof(int32_t),
                             hipMemcpyDeviceToHost,execution_stream));
        check(hipEventRecord(offload.ids_ready_ev,execution_stream));
        check(hipEventSynchronize(offload.ids_ready_ev));

        const auto& smap=offload.slot_map[l];
        auto& hits=offload.expert_hits[l];

        if(!can_wmma_path){
            // Decode fallback (n=1..4) and small prefill (n=1..15) path:
            // Resident hot experts run on GPU via pointer-table indexed kernels; cold experts run in
            // parallel on CpuMoePool (AVX-512 / AVX2 / Scalar) directly from pinned host RAM.
            auto* h_hot_tok=static_cast<int32_t*>(offload.h_hot_tok_buf.p);
            auto* h_hot_slot=static_cast<int32_t*>(offload.h_hot_slot_buf.p);
            auto* h_hot_out=static_cast<int32_t*>(offload.h_hot_out_buf.p);
            int num_hot=0;
            struct ColdEntry { int tok, out_slot, eid; };
            std::vector<ColdEntry> cold_entries;
            cold_entries.reserve(size_t(total_slots));
            for(int i=0;i<total_slots;++i){
                const int32_t eid=h_ids[i];
                if(eid<0 || eid>=128)continue;
                ++hits[eid];
                if(smap[eid]>=0){
                    h_hot_tok[num_hot]=i/8;
                    h_hot_slot[num_hot]=eid;
                    h_hot_out[num_hot]=i;
                    ++num_hot;
                }else{
                    cold_entries.push_back({i/8,i,eid});
                }
            }
            if(!cold_entries.empty()){
                check(hipStreamWaitEvent(offload.dma_stream,offload.ids_ready_ev,0));
                check(hipMemcpyAsync(offload.h_tmp_buf.p,tmp_in,size_t(n)*H*sizeof(float),
                                     hipMemcpyDeviceToHost,offload.dma_stream));
            }
            if(num_hot>0 && offload.k_res_layer[l]>0){
                check(hipMemcpyAsync(offload.d_hot_tok,h_hot_tok,size_t(num_hot)*4u,
                                     hipMemcpyHostToDevice,execution_stream));
                check(hipMemcpyAsync(offload.d_hot_slot,h_hot_slot,size_t(num_hot)*4u,
                                     hipMemcpyHostToDevice,execution_stream));
                check(hipMemcpyAsync(offload.d_hot_out,h_hot_out,size_t(num_hot)*4u,
                                     hipMemcpyHostToDevice,execution_stream));
                gpu::expert_q4_indexed_gate_up_gelu(
                    nullptr,tmp_in,offload.d_hot_tok,offload.d_hot_slot,
                    exact_buf,num_hot,128,704,int(H),execution_stream,
                    offload.d_gu_ptrs+size_t(l)*128u);
                gpu::expert_q4_indexed_down(
                    nullptr,exact_buf,offload.d_hot_slot,offload.d_hot_out,
                    exdown_buf,num_hot,128,int(H),704,execution_stream,
                    offload.d_dn_ptrs+size_t(l)*128u);
            }
            if(!cold_entries.empty()){
                check(hipStreamSynchronize(offload.dma_stream));
                const auto* h_tmp=static_cast<const float*>(offload.h_tmp_buf.p);
                auto* h_cold_out=static_cast<float*>(offload.h_cold_out_buf.p);
                auto* h_cold_slots=static_cast<int32_t*>(offload.h_cold_slots_buf.p);
                std::vector<CpuMoeTask> tasks;
                for(size_t off=0;off<cold_entries.size();off+=kOffloadCpuScatterChunk){
                    if(off>0)check(hipStreamSynchronize(execution_stream));
                    const size_t cnt=std::min<size_t>(kOffloadCpuScatterChunk,cold_entries.size()-off);
                    tasks.resize(cnt);
                    for(size_t m=0;m<cnt;++m){
                        const auto& ce=cold_entries[off+m];
                        tasks[m].gate_up_q4=offload.host_gu_ptrs[l][ce.eid];
                        tasks[m].down_q4=offload.host_dn_ptrs[l][ce.eid];
                        tasks[m].input=h_tmp+size_t(ce.tok)*H;
                        tasks[m].output=h_cold_out+m*H;
                        h_cold_slots[m]=ce.out_slot;
                    }
                    offload.cpu_pool->run_experts(tasks,int(H),704);
                    check(hipMemcpyAsync(offload.d_cold_out,h_cold_out,cnt*H*sizeof(float),
                                         hipMemcpyHostToDevice,execution_stream));
                    check(hipMemcpyAsync(offload.d_cold_slots,h_cold_slots,cnt*sizeof(int32_t),
                                         hipMemcpyHostToDevice,execution_stream));
                    gpu::scatter_rows_f32(offload.d_cold_out,offload.d_cold_slots,exdown_buf,
                                          int(cnt),int(H),execution_stream);
                }
            }
            return;
        }

        // Large Prefill (n >= 16) hybrid path:
        // 1. Hot resident experts (pinned + elastic) run via full RDNA3 WMMA pointer-table kernel.
        // 2. Low-frequency cold experts (count < pcie_threshold) run on CPU SIMD in parallel with GPU hot WMMA.
        // 3. High-frequency cold experts (count >= pcie_threshold) stream via CGOPipe double-buffered DMA -> GPU WMMA.
        auto* h_hot_wmma=static_cast<int32_t*>(offload.h_wmma_ids_buf[0].p);
        std::array<int,128> cold_cnt{};
        int hot_total=0;
        for(int i=0;i<total_slots;++i){
            const int32_t eid=h_ids[i];
            if(eid<0 || eid>=128){h_hot_wmma[i]=-1;continue;}
            ++hits[eid];
            if(smap[eid]>=0){
                h_hot_wmma[i]=eid;
                ++hot_total;
            }else{
                h_hot_wmma[i]=-1;
                ++cold_cnt[eid];
            }
        }
        std::vector<int> cpu_cold_exps,dma_cold_exps;
        for(int e=0;e<128;++e){
            if(cold_cnt[e]==0)continue;
            if(cold_cnt[e]<offload.pcie_threshold)cpu_cold_exps.push_back(e);
            else dma_cold_exps.push_back(e);
        }
        std::array<bool,128> is_cpu_cold{};
        for(int e:cpu_cold_exps)is_cpu_cold[e]=true;

        // Start D2H of tmp_in on dma_stream immediately if any cold experts will run on CPU.
        if(!cpu_cold_exps.empty()){
            check(hipStreamWaitEvent(offload.dma_stream,offload.ids_ready_ev,0));
            check(hipMemcpyAsync(offload.h_tmp_buf.p,tmp_in,size_t(n)*H*sizeof(float),
                                 hipMemcpyDeviceToHost,offload.dma_stream));
        }

        // Launch GPU hot resident WMMA immediately on execution_stream.
        if(hot_total>0 && offload.k_res_layer[l]>0){
            check(hipMemcpyAsync(offload.d_wmma_ids[0],h_hot_wmma,size_t(total_slots)*4u,
                                 hipMemcpyHostToDevice,execution_stream));
            launch_wmma_pair(nullptr,nullptr,offload.d_wmma_ids[0],128,
                             offload.d_gu_ptrs+size_t(l)*128u,offload.d_dn_ptrs+size_t(l)*128u);
            // Record buf_free_ev[0] so DMA batch 0 waits before reusing d_wmma_ids[0]/h_wmma_ids_buf[0].
            check(hipEventRecord(offload.buf_free_ev[0],execution_stream));
        }

        // Compute low-count cold experts on CPU concurrently while GPU runs hot WMMA.
        if(!cpu_cold_exps.empty()){
            struct CpuEntry { int tok, out_slot, eid; };
            std::vector<CpuEntry> cpu_entries;
            for(int i=0;i<total_slots;++i){
                const int32_t eid=h_ids[i];
                if(eid>=0 && eid<128 && is_cpu_cold[eid]){
                    cpu_entries.push_back({i/8,i,eid});
                }
            }
            check(hipStreamSynchronize(offload.dma_stream));
            const auto* h_tmp=static_cast<const float*>(offload.h_tmp_buf.p);
            auto* h_cold_out=static_cast<float*>(offload.h_cold_out_buf.p);
            auto* h_cold_slots=static_cast<int32_t*>(offload.h_cold_slots_buf.p);
            std::vector<CpuMoeTask> tasks;
            for(size_t off=0;off<cpu_entries.size();off+=kOffloadCpuScatterChunk){
                if(off>0)check(hipStreamSynchronize(execution_stream));
                const size_t cnt=std::min<size_t>(kOffloadCpuScatterChunk,cpu_entries.size()-off);
                tasks.resize(cnt);
                for(size_t m=0;m<cnt;++m){
                    const auto& ce=cpu_entries[off+m];
                    tasks[m].gate_up_q4=offload.host_gu_ptrs[l][ce.eid];
                    tasks[m].down_q4=offload.host_dn_ptrs[l][ce.eid];
                    tasks[m].input=h_tmp+size_t(ce.tok)*H;
                    tasks[m].output=h_cold_out+m*H;
                    h_cold_slots[m]=ce.out_slot;
                }
                offload.cpu_pool->run_experts(tasks,int(H),704);
                check(hipMemcpyAsync(offload.d_cold_out,h_cold_out,cnt*H*sizeof(float),
                                     hipMemcpyHostToDevice,execution_stream));
                check(hipMemcpyAsync(offload.d_cold_slots,h_cold_slots,cnt*sizeof(int32_t),
                                     hipMemcpyHostToDevice,execution_stream));
                gpu::scatter_rows_f32(offload.d_cold_out,offload.d_cold_slots,exdown_buf,
                                      int(cnt),int(H),execution_stream);
            }
        }

        // Stream high-count cold experts via CGOPipe double-buffered DMA -> GPU WMMA.
        if(!dma_cold_exps.empty()){
            const size_t n_batches=(dma_cold_exps.size()+kOffloadDmaBatch-1u)/kOffloadDmaBatch;
            std::array<int32_t,128> local_map{};
            for(size_t bi=0;bi<n_batches;++bi){
                const int buf=int(bi&1u);
                const size_t e_beg=bi*kOffloadDmaBatch;
                const size_t e_cnt=std::min<size_t>(kOffloadDmaBatch,dma_cold_exps.size()-e_beg);
                if(bi>=2 || (bi==0 && hot_total>0 && offload.k_res_layer[l]>0)){
                    check(hipEventSynchronize(offload.buf_free_ev[buf]));
                }
                local_map.fill(-1);
                auto* dst_gu=static_cast<std::byte*>(offload.d_stage_gu[buf]);
                auto* dst_dn=static_cast<std::byte*>(offload.d_stage_dn[buf]);
                for(size_t k=0;k<e_cnt;++k){
                    const int eid=dma_cold_exps[e_beg+k];
                    local_map[eid]=int32_t(k);
                    check(hipMemcpyAsync(dst_gu+k*kExpertGateUpBytes,
                                         offload.host_gu_ptrs[l][eid],
                                         kExpertGateUpBytes,hipMemcpyHostToDevice,offload.dma_stream));
                    check(hipMemcpyAsync(dst_dn+k*kExpertDownBytes,
                                         offload.host_dn_ptrs[l][eid],
                                         kExpertDownBytes,hipMemcpyHostToDevice,offload.dma_stream));
                }
                check(hipEventRecord(offload.buf_ready_ev[buf],offload.dma_stream));
                auto* h_b_ids=static_cast<int32_t*>(offload.h_wmma_ids_buf[buf].p);
                for(int i=0;i<total_slots;++i){
                    const int32_t eid=h_ids[i];
                    h_b_ids[i]=(eid>=0 && eid<128)?local_map[eid]:-1;
                }
                check(hipMemcpyAsync(offload.d_wmma_ids[buf],h_b_ids,size_t(total_slots)*4u,
                                     hipMemcpyHostToDevice,execution_stream));
                check(hipStreamWaitEvent(execution_stream,offload.buf_ready_ev[buf],0));
                launch_wmma_pair(offload.d_stage_gu[buf],offload.d_stage_dn[buf],
                                 offload.d_wmma_ids[buf],int(e_cnt),nullptr,nullptr);
                check(hipEventRecord(offload.buf_free_ev[buf],execution_stream));
            }
            // Wait for final DMA batch's id/weight reads to clear before next layer overwrites h_wmma_ids_buf.
            check(hipEventSynchronize(offload.buf_free_ev[(n_batches-1u)&1u]));
        }
    }

    // Uploads per-layer [128] device pointer tables (nullptr = offloaded to CPU).
    // Because decode HIP graphs read d_gu_ptrs/d_dn_ptrs indirectly, rebalancing or
    // elastic slab eviction requires ZERO HIP graph invalidation or recapture!
    void sync_offload_ptr_tables(){
        if(!offload.active)return;
        check(hipMemcpy(offload.d_gu_ptrs,&offload.dev_gu_ptrs_host[0][0],
                        30u*128u*sizeof(void*),hipMemcpyHostToDevice));
        check(hipMemcpy(offload.d_dn_ptrs,&offload.dev_dn_ptrs_host[0][0],
                        30u*128u*sizeof(void*),hipMemcpyHostToDevice));
    }

    // Exercise the same system-scope handshake with isolated GPU and CPU storage.
    bool probe_offload_mailbox(){
        struct ProbeDevice {
            const void* gate_up[128];
            int32_t ids[8];
            alignas(16) float input[H];
            uint32_t has_cold,step,timeout;
        };
        try{
            CoherentMailboxBuf mailbox(1);
            Buffer device_buffer(sizeof(ProbeDevice));
            auto* device=static_cast<ProbeDevice*>(device_buffer.p);
            ProbeDevice input{};
            std::fill_n(input.input,H,1.f);
            input.step=1;
            bool received=false;
            std::jthread responder([&](std::stop_token stop){
                auto& slot=*mailbox.host;
                std::atomic_ref<uint32_t> request(slot.req_seq);
                while(!stop.stop_requested()){
                    if(request.load(std::memory_order_acquire)==input.step){
                        received=slot.batch_size==1 && slot.cold_count==8 &&
                            std::all_of(slot.input_buf,slot.input_buf+H,[](float value){return value==1.f;});
                        std::atomic_ref<uint32_t>(slot.done_seq).store(input.step,std::memory_order_release);
                        return;
                    }
                    std::this_thread::yield();
                }
            });
            uint32_t timeout=1;
            try{
                check(hipMemcpyAsync(device,&input,sizeof(input),hipMemcpyHostToDevice,execution_stream));
                gpu::decode_offload_mailbox_dispatch(device->ids,device->input,device->gate_up,nullptr,
                    &device->has_cold,&device->step,mailbox.dev,1,int(H),execution_stream);
                gpu::decode_offload_mailbox_wait(&device->has_cold,&device->step,mailbox.dev,
                    &device->timeout,execution_stream);
                check(hipMemcpyAsync(&timeout,&device->timeout,sizeof(timeout),hipMemcpyDeviceToHost,execution_stream));
                check(hipStreamSynchronize(execution_stream));
            }catch(...){
                (void)hipStreamSynchronize(execution_stream);
                return false;
            }
            responder.request_stop();
            responder.join();
            return received && timeout==0;
        }catch(...){
            return false;
        }
    }

    // Safe global quiescent-point expert cache rebalance: synchronizes ALL streams so no session
    // kernel is reading any slot, pulls GPU live hit counters, promotes highest-hit experts into
    // GPU slots using a single 3.19 MiB bounce buffer, updates d_gu_ptrs/d_dn_ptrs in place,
    // and applies W-TinyLFU exponential aging (hits >>= 1) for smooth workload adaptation.
    uint32_t rebalance_expert_cache(){
        require_model_healthy();
        if(!offload.active)return 0;
        if(execution_stream)check(hipStreamSynchronize(execution_stream));
        if(dense_stream)check(hipStreamSynchronize(dense_stream));
        if(offload.dma_stream)check(hipStreamSynchronize(offload.dma_stream));
        offload.wait_mailbox_quiescent();

        // Fold GPU-side routing counters from coherent mailbox decode steps into expert_hits.
        if(offload.d_expert_hits){
            std::vector<uint32_t> gpu_hits(30u*128u,0u);
            check(hipMemcpy(gpu_hits.data(),offload.d_expert_hits,gpu_hits.size()*sizeof(uint32_t),hipMemcpyDeviceToHost));
            check(hipMemsetAsync(offload.d_expert_hits,0,gpu_hits.size()*sizeof(uint32_t),execution_stream));
            for(int l=0;l<30;++l){
                for(int e=0;e<128;++e){
                    offload.expert_hits[l][e]+=gpu_hits[size_t(l)*128u+size_t(e)];
                }
            }
        }

        uint32_t swaps=0;
        if(offload.has_any_cold()){
            std::vector<unsigned char> bounce_gu(kExpertGateUpBytes);
            std::vector<unsigned char> bounce_dn(kExpertDownBytes);
            std::array<int,128> order{};
            for(int l=0;l<30;++l){
                const uint32_t l_res=offload.k_res_layer[l];
                const uint32_t l_off=offload.k_off_layer[l];
                if(l_res==0 || l_off==0)continue;
                std::iota(order.begin(),order.end(),0);
                const auto& hits=offload.expert_hits[l];
                std::stable_sort(order.begin(),order.end(),[&](int a,int b){
                    if(hits[a]!=hits[b])return hits[a]>hits[b];
                    return kGemma4ExpertPrior[l][a]>kGemma4ExpertPrior[l][b];
                });
                std::array<bool,128> want_gpu{};
                for(uint32_t i=0;i<l_res;++i)want_gpu[order[i]]=true;
                std::vector<int> promote,demote;
                for(int e=0;e<128;++e){
                    const bool on_gpu=(offload.slot_map[l][e]>=0);
                    if(want_gpu[e] && !on_gpu)promote.push_back(e);
                    else if(!want_gpu[e] && on_gpu)demote.push_back(e);
                }
                const size_t n_sw=std::min(promote.size(),demote.size());
                for(size_t i=0;i<n_sw;++i){
                    const int e_hot=promote[i];
                    const int e_cold=demote[i];
                    auto* dst_g_gu=const_cast<std::byte*>(static_cast<const std::byte*>(offload.dev_gu_ptrs_host[l][e_cold]));
                    auto* dst_g_dn=const_cast<std::byte*>(static_cast<const std::byte*>(offload.dev_dn_ptrs_host[l][e_cold]));
                    auto* src_h_gu=const_cast<unsigned char*>(static_cast<const unsigned char*>(offload.host_gu_ptrs[l][e_hot]));
                    auto* src_h_dn=const_cast<unsigned char*>(static_cast<const unsigned char*>(offload.host_dn_ptrs[l][e_hot]));
                    if(!dst_g_gu || !dst_g_dn || !src_h_gu || !src_h_dn)continue;
                    try{
                        // Stage 1: read resident e_cold into bounce buffers (no mutation yet).
                        check(hipMemcpy(bounce_gu.data(),dst_g_gu,kExpertGateUpBytes,hipMemcpyDeviceToHost));
                        check(hipMemcpy(bounce_dn.data(),dst_g_dn,kExpertDownBytes,hipMemcpyDeviceToHost));
                        // Stage 2: write promoted e_hot to GPU slot; roll back on partial failure so
                        // GPU gate_up and down always stay paired with the same expert.
                        const hipError_t e1=hipMemcpy(dst_g_gu,src_h_gu,kExpertGateUpBytes,hipMemcpyHostToDevice);
                        if(e1!=hipSuccess){
                            if(hipMemcpy(dst_g_gu,bounce_gu.data(),kExpertGateUpBytes,hipMemcpyHostToDevice)!=hipSuccess)
                                mark_model_corrupted("expert rebalance gate_up rollback failed");
                            check(e1);
                        }
                        const hipError_t e2=hipMemcpy(dst_g_dn,src_h_dn,kExpertDownBytes,hipMemcpyHostToDevice);
                        if(e2!=hipSuccess){
                            const hipError_t rb1=hipMemcpy(dst_g_gu,bounce_gu.data(),kExpertGateUpBytes,hipMemcpyHostToDevice);
                            const hipError_t rb2=hipMemcpy(dst_g_dn,bounce_dn.data(),kExpertDownBytes,hipMemcpyHostToDevice);
                            if(rb1!=hipSuccess || rb2!=hipSuccess)
                                mark_model_corrupted("expert rebalance down rollback failed");
                            check(e2);
                        }
                    }catch(...){
                        if(swaps>0){
                            try{ sync_offload_ptr_tables(); }
                            catch(...){ mark_model_corrupted("expert rebalance pointer-table sync failed"); }
                        }
                        throw;
                    }
                    // Stage 3: commit host copy & metadata (all noexcept).
                    if(elastic.active){
                        const int32_t code_hot=elastic.expert_to_slab[l][e_hot];
                        const int32_t code_cold=elastic.expert_to_slab[l][e_cold];
                        // If e_cold resided in a pre-mirrored elastic slab, copy e_hot into that slab's
                        // host mirror too so 0-copy eviction invariant stays intact!
                        if(code_cold>=0){
                            auto& es_cold=elastic.exp_slabs[size_t(code_cold>>8)];
                            const uint32_t in_cold=uint32_t(code_cold&0xFF);
                            if(es_cold.host_valid){
                                auto* m_base=static_cast<unsigned char*>(es_cold.host_buf.p)+es_cold.experts[in_cold].offset;
                                std::memcpy(m_base,src_h_gu,kExpertGateUpBytes);
                                std::memcpy(m_base+kExpertGateUpBytes,src_h_dn,kExpertDownBytes);
                            }
                            es_cold.experts[in_cold].layer=uint8_t(l);
                            es_cold.experts[in_cold].expert=uint8_t(e_hot);
                        }
                        if(code_hot>=0){
                            auto& es_hot=elastic.exp_slabs[size_t(code_hot>>8)];
                            const uint32_t in_hot=uint32_t(code_hot&0xFF);
                            es_hot.experts[in_hot].layer=uint8_t(l);
                            es_hot.experts[in_hot].expert=uint8_t(e_cold);
                        }
                        elastic.expert_to_slab[l][e_hot]=code_cold;
                        elastic.expert_to_slab[l][e_cold]=code_hot;
                    }
                    std::memcpy(src_h_gu,bounce_gu.data(),kExpertGateUpBytes);
                    std::memcpy(src_h_dn,bounce_dn.data(),kExpertDownBytes);
                    const int16_t old_cold_slot=offload.slot_map[l][e_cold];
                    const int16_t old_hot_slot=offload.slot_map[l][e_hot];
                    offload.slot_map[l][e_hot]=old_cold_slot;
                    offload.slot_map[l][e_cold]=old_hot_slot;
                    offload.dev_gu_ptrs_host[l][e_hot]=dst_g_gu;
                    offload.dev_dn_ptrs_host[l][e_hot]=dst_g_dn;
                    offload.dev_gu_ptrs_host[l][e_cold]=nullptr;
                    offload.dev_dn_ptrs_host[l][e_cold]=nullptr;
                    const void* cold_mirror_gu=offload.host_gu_ptrs[l][e_cold];
                    const void* cold_mirror_dn=offload.host_dn_ptrs[l][e_cold];
                    offload.host_gu_ptrs[l][e_hot]=cold_mirror_gu;
                    offload.host_dn_ptrs[l][e_hot]=cold_mirror_dn;
                    offload.host_gu_ptrs[l][e_cold]=src_h_gu;
                    offload.host_dn_ptrs[l][e_cold]=src_h_dn;
                    ++swaps;
                }
            }
            if(swaps>0){
                try{ sync_offload_ptr_tables(); }
                catch(...){ mark_model_corrupted("expert rebalance pointer-table sync failed"); throw; }
            }
        }
        // W-TinyLFU exponential aging: halve all hit counters after each rebalance epoch
        // so long-running servers adapt smoothly to workload shifts without stale bias.
        for(int l=0;l<30;++l){
            for(int e=0;e<128;++e){
                offload.expert_hits[l][e]>>=1;
            }
        }
        return swaps;
    }
    bool decode_is_ordered() const{
        const bool pure_f16_kv=(options.effective_kv_k_format()==KvFormat::f16 && options.effective_kv_v_format()==KvFormat::f16);
        return pure_f16_kv && !options.fast_attention && gpu::linear_backend()==gpu::LinearBackend::reference;
    }
    bool can_use_offload_ptr_decode(int n,bool ordered) const{
        return !ordered && options.dump_dir.empty() && offload.active && n>=1 && n<=4 &&
            (!offload.has_any_cold() || offload.mailbox_enabled);
    }
    bool can_use_offload_mailbox_decode(int n,bool ordered) const{
        return can_use_offload_ptr_decode(n,ordered) && offload.has_any_cold();
    }
    bool can_capture_decode_graph(int n) const{
        if(!options.decode_graph || !options.dump_dir.empty())return false;
        if(offload.active && !can_use_offload_ptr_decode(n,decode_is_ordered()))return false;
        return true;
    }
    void check_offload_mailbox_timeout(){
        if(!offload.has_any_cold() || !offload.mailbox_enabled || !offload.d_timeout_flag)return;
        uint32_t to_flag=0u;
        check(hipMemcpy(&to_flag,offload.d_timeout_flag,sizeof(uint32_t),hipMemcpyDeviceToHost));
        if(to_flag)throw std::runtime_error("offload coherent mailbox timed out waiting for CPU worker");
    }
    template<bool Batched,bool Prefill=false>
    void run_model_plan(std::span<const DecodeInput> inputs,uint32_t serial_pos,bool compute_logits,uint32_t graph_bucket=0,int first_layer=0,int last_layer=30,bool signal_kv=false,
                        std::span<float> raw_logits={},std::span<const ImageEmbeddingSpan> chunk_images={},
                        const PrefillLogitSink& logit_sink={}){
        int n=int(inputs.size());
        const auto kv_k_fmt=options.effective_kv_k_format();
        const auto kv_v_fmt=options.effective_kv_v_format();
        const bool pure_f16_kv=(kv_k_fmt==KvFormat::f16 && kv_v_fmt==KvFormat::f16);
        const bool pure_f32_kv=(kv_k_fmt==KvFormat::f32 && kv_v_fmt==KvFormat::f32);
        const bool custom_kv=(!pure_f16_kv && !pure_f32_kv);
        const bool ordered_prefill = Prefill && options.prefill_backend==PrefillBackend::rocblas &&
            pure_f16_kv && !options.fast_attention;
        const bool fp16_accel_prefill = Prefill && pure_f16_kv && fp16_prefill_fast_wmma==0 &&
            (options.prefill_backend==PrefillBackend::wmma || options.prefill_backend==PrefillBackend::ggml ||
             (options.prefill_backend==PrefillBackend::rocblas && options.fast_attention));
        const bool ordered = ordered_prefill || fp16_accel_prefill || (!Prefill && pure_f16_kv &&
            !options.fast_attention && gpu::linear_backend()==gpu::LinearBackend::reference);
        auto normalize = [&](const float* in,const float* weight,float* out,int tokens,int heads=1,int width=H) {
            if(ordered || (Prefill && options.kv_format==KvFormat::f16 && fp16_prefill_fast_wmma==2))
                gpu::reference_fp16::rms(in,weight,out,tokens,heads,width,execution_stream);
            else norm_to(in,weight,out,tokens*heads,width);
        };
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
        float* moe=Prefill?pf.moe:this->moe;
        int32_t* ids=Prefill?pf.ids:this->ids;
        const uint32_t* device_positions=Prefill?pf.positions:batch_positions;
        auto project=[&](const void* w,const float* in,float* out,int rows,int cols){
            if(ordered) {
                if constexpr(Prefill){
#ifdef G4_HAS_GGML_PREFILL
                    if(options.prefill_backend==PrefillBackend::ggml){
                        ggml_prefill->project_ordered(w,in,out,n,rows,cols,nullptr,1,false,
                            static_cast<uint32_t*>(wmma_status.p),execution_stream);
                        return;
                    }
#endif
                    if(blas){
                        blas->enqueue_ordered(w,in,out,n,rows,cols,execution_stream,
                            wmma_status.p ? static_cast<uint32_t*>(wmma_status.p) : nullptr);
                        return;
                    }
                }
                gpu::reference_fp16::project(w,in,out,rows,cols,n,execution_stream);
                return;
            }
            if constexpr(Prefill){
#ifdef G4_HAS_GGML_PREFILL
                if(options.prefill_backend==PrefillBackend::ggml)
                    ggml_prefill->project(w,in,out,n,rows,cols,nullptr,1,false,options.prefill_passes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
                else
#endif
                if(options.prefill_backend==PrefillBackend::wmma) {
                    if(n==1 && fp16_prefill_fast_wmma>0) {
                        gpu::q4_matvec(w,in,out,rows,cols,execution_stream);
                        return;
                    }
                    if(n>512 && blas->try_enqueue_half_batch(w,in,out,n,rows,cols,
                        static_cast<uint32_t*>(wmma_status.p),execution_stream))
                        return;
                    for(int begin=0;begin<n;begin+=512)
                        blas->enqueue_half(w,in+size_t(begin)*cols,out+size_t(begin)*rows,std::min(512,n-begin),
                                           rows,cols,static_cast<uint32_t*>(wmma_status.p),execution_stream);
                }else blas->enqueue(w,in,out,n,rows,cols,execution_stream);
            }
            else if(options.decode_rows_per_wave!=1 && gpu::linear_backend()==gpu::LinearBackend::packed4)
                gpu::fast_q4_matvec_variant(w,in,out,rows,cols,n,nullptr,1,cols,1,
                    options.decode_rows_per_wave==4?gpu::FastQ4Variant::rows4:gpu::FastQ4Variant::rows2,execution_stream);
            else if constexpr(Batched)gpu::q4_matvec_batch(w,in,out,rows,cols,n,execution_stream);
            else gpu::q4_matvec(w,in,out,rows,cols,execution_stream);
        };
        const bool aggregate=Prefill && !ordered && options.prefill_backend==PrefillBackend::wmma;
        auto pair_project=[&](const void* w0,const void* w1,float* y,int width) {
            const auto stride=size_t(pf.row_capacity)*width;
            return aggregate && blas->try_enqueue_half_pair(w0,w1,norm,y,stride,n,width,H,
                static_cast<uint32_t*>(wmma_status.p),execution_stream);
        };
#ifdef G4_HAS_GGML_PREFILL
        const bool shared_dense=Prefill && options.prefill_backend==PrefillBackend::ggml;
        auto project_shared=[&](const gpu::GgmlDenseProjection* projections,int count){
            if(ordered)
                ggml_prefill->project_shared_ordered(projections,count,norm,n,H,
                                                     static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else
                ggml_prefill->project_shared(projections,count,norm,n,H,options.prefill_passes,
                                             static_cast<uint32_t*>(wmma_status.p),execution_stream);
        };
#endif
        float* rope_table=Prefill?pf.rope_table:decode_rope_table;
        const bool offload_ptr_decode=!Prefill && can_use_offload_ptr_decode(n,ordered);
        const bool offload_mailbox_decode=offload_ptr_decode && offload.has_any_cold();
        if(first_layer==0){
            if(offload_mailbox_decode)
                gpu::decode_offload_increment_step(offload.d_step_seq,execution_stream);
            const bool pure_image_chunk = Prefill && chunk_images.size()==1 &&
                chunk_images[0].token_offset==0 && chunk_images[0].token_count==uint32_t(n);
            if(!pure_image_chunk){
                if constexpr(Batched)gpu::embedding_batch_q4(embedding,Prefill?pf.tokens:batch_tokens,x,V,H,n,execution_stream);
                else gpu::embedding_q4(embedding,x,V,H,inputs[0].token,execution_stream);
                gpu::scale(x,std::sqrt(float(H)),x,n*H,execution_stream);
            }
            if constexpr(Prefill){
                for(const auto& sp:chunk_images){
                    float* dst=x+size_t(sp.token_offset)*H;
                    const size_t bytes=size_t(sp.token_count)*H*sizeof(float);
                    if(sp.host_embeddings)
                        check(hipMemcpyAsync(dst,sp.host_embeddings,bytes,hipMemcpyHostToDevice,execution_stream));
                    else
                        check(hipMemcpyAsync(dst,sp.device_embeddings,bytes,hipMemcpyDeviceToDevice,execution_stream));
                }
            }
            if constexpr(Batched)gpu::prepare_rope_tables(device_positions,n,rope_table,rope_factors,execution_stream);
        }
        for(int l=first_layer;l<last_layer;++l){
            const auto& lw=layers[l];bool full=l%6==5;
            int dim=full?512:256,heads=full?2:8;
            if(ordered || l==0 || !options.dump_dir.empty())normalize(x,static_cast<const float*>(lw.attn_norm_weight),norm,n);
            // For nonfinal chunks the last layer's only cross-token dependency
            // is its KV cache. Tensor diagnostics still execute every operation.
            const bool cache_only=Prefill && !compute_logits && l==29 && options.dump_dir.empty();
            const bool paged_global=use_paged_kv && full;
            const bool quant_b1_attn=!Prefill && options.fast_attention && quant_b1_verify_attn && (n==1) &&
                (kv_k_fmt==KvFormat::q8_0 || kv_k_fmt==KvFormat::q4_0 ||
                 kv_v_fmt==KvFormat::q8_0 || kv_v_fmt==KvFormat::q4_0) &&
                (kv_k_fmt!=KvFormat::f32 && kv_v_fmt!=KvFormat::f32);
            const bool fused_quant_qkv=Batched && quant_b1_attn && quant_b1_fused_qkv &&
                options.dump_dir.empty() && (paged_global || custom_kv);
            const bool fused_projection=!Prefill && gpu::linear_backend()==gpu::LinearBackend::packed4 && options.decode_rows_per_wave==1;
            const bool fused_qkv=Batched && !Prefill && options.fast_attention && options.dump_dir.empty() && !custom_kv && !paged_global;
            const int pattn_limit=persistent_attn_max_batch>=0?persistent_attn_max_batch:(persistent_attn_mode>0?4:0);
            const bool want_persistent_attn=fused_projection && fused_qkv &&
                pure_f16_kv && n>=1 && n<=pattn_limit &&
                !(full && options.repack_global_output) && (!full || persistent_attn_global);
            bool use_persistent_attn=false;
            if(want_persistent_attn){
                const auto capacity=full?options.context:local_capacity(options);
                const auto first=n==1?inputs.front().session:
                    std::min_element(inputs.begin(),inputs.end(),[](auto a,auto b){return a.session<b.session;})->session;
                auto [ck,cv]=kv[first][l];
                int p_splits=full?decode_attn_cfg.global_wave_splits:32;
                if(full)while(p_splits>1 && size_t(n)*16*size_t(p_splits)*514*4>attention_bytes)p_splits/=2;
                const size_t p_need=p_splits>1?size_t(n)*16*size_t(p_splits)*size_t(dim+2)*4:0;
                if((!p_need || p_need<=attention_bytes) && (full || uintptr_t(cv)%4==0)){
                    uint32_t maximum=0;
                    for(int row=0;row<n;++row)maximum=std::max(maximum,positions[inputs[row].session]+1);
                    gpu::PersistentAttnParams pp{};
                    pp.norm_in=norm;pp.q_w=lw.attn_q_weight;pp.k_w=lw.attn_k_weight;
                    pp.v_w=full?nullptr:lw.attn_v_weight;pp.out_w=lw.attn_output_weight;
                    pp.q_norm_w=static_cast<const float*>(lw.attn_q_norm_weight);
                    pp.k_norm_w=static_cast<const float*>(lw.attn_k_norm_weight);
                    pp.positions=device_positions;pp.rope_tables=rope_table;
                    pp.q_buf=q;pp.k_buf=k;pp.v_buf=full?nullptr:v;
                    pp.cache_k=static_cast<__half*>(ck);pp.cache_v=static_cast<__half*>(cv);
                    pp.att_buf=att;pp.scratch=static_cast<float*>(attention_work);
                    pp.scratch_bytes=attention_bytes;pp.out=tmp;
                    pp.grid_sync=static_cast<uint32_t*>(decode_counters.p)+48;
                    pp.batch=n;pp.full=full;pp.separate_caches=n>1;
                    pp.capacity=capacity;
                    pp.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):maximum;
                    pp.kv_begin=0;pp.splits=p_splits;pp.eps=1e-6f;
                    if(n>1)for(int row=0;row<n;++row)
                        pp.cache_row_offsets[row]=(static_cast<const std::byte*>(kv[inputs[row].session][l].first)-static_cast<const std::byte*>(ck))/2;
                    gpu::decode_persistent_attn_layer(pp,execution_stream);
                    use_persistent_attn=true;
                }
            }
            const bool want_persistent_ffn=(persistent_ffn_mode>0) && !Prefill && Batched &&
                fused_projection && options.dump_dir.empty() && !options.parallel_ffn &&
                !options.fused_ffn_dag && parallel_dense_mode<=0 && n>=1 && n<=4;
            if(!use_persistent_attn){
            const bool qkv_fused_all=(full?fused_qkv_global:fused_qkv_local) && fused_projection && fused_qkv && n>=1 && n<=4;
            if(qkv_fused_all){
                const auto capacity=full?options.context:local_capacity(options);
                const auto first=n==1?inputs.front().session:
                    std::min_element(inputs.begin(),inputs.end(),[](auto a,auto b){return a.session<b.session;})->session;
                auto [ck,cv]=kv[first][l];
                const size_t width=options.kv_format==KvFormat::f32?4:2;
                gpu::FastQ4QkvFusedParams qp;
                qp.batch=n;qp.query_heads=16;qp.kv_heads=heads;qp.head_dim=dim;qp.cols=H;
                qp.capacity=capacity;qp.ring=!full;qp.value_from_key=full;
                qp.kv_fp32=(options.kv_format==KvFormat::f32);qp.eps=1e-6f;
                for(int row=0;row<n;++row)
                    qp.cache_row_offsets[row]=(static_cast<const std::byte*>(kv[inputs[row].session][l].first)-static_cast<const std::byte*>(ck))/width;
                gpu::fast_q4_qkv_transform_fused(
                    lw.attn_q_weight,lw.attn_k_weight,full?nullptr:lw.attn_v_weight,norm,
                    q,k,full?nullptr:v,ck,cv,device_positions,rope_table,
                    static_cast<const float*>(lw.attn_q_norm_weight),static_cast<const float*>(lw.attn_k_norm_weight),
                    static_cast<uint32_t*>(decode_counters.p),qp,execution_stream);
            }
            else if(fused_projection){
                const gpu::FastQ4Projection p[]={{lw.attn_q_weight,q,16*dim},{lw.attn_k_weight,k,heads*dim},{lw.attn_v_weight,v,heads*dim}};
                gpu::fast_q4_multi_project(p,full?2:3,norm,H,n,H,execution_stream);
            }
#ifdef G4_HAS_GGML_PREFILL
            else if(shared_dense && !cache_only){
                const gpu::GgmlDenseProjection p[]={{lw.attn_q_weight,q,16*dim},
                    {lw.attn_k_weight,k,heads*dim},{lw.attn_v_weight,v,heads*dim}};
                project_shared(p,full?2:3);
            }
#endif
            else{
                if(!cache_only)project(lw.attn_q_weight,norm,q,16*dim,H);
                if(full || !pair_project(lw.attn_k_weight,lw.attn_v_weight,k,heads*dim)){
                    project(lw.attn_k_weight,norm,k,heads*dim,H);
                    if(!full)project(lw.attn_v_weight,norm,v,heads*dim,H);
                }
            }
            // V consumes the raw shared projection before K's learned norm and RoPE.
            if(qkv_fused_all){}
            else if(fused_qkv && n==1){
                auto [ck,cv]=kv[inputs.front().session][l];
                gpu::fast_qkv_transform(q,k,v,ck,cv,device_positions,rope_table,
                    static_cast<const float*>(lw.attn_q_norm_weight),static_cast<const float*>(lw.attn_k_norm_weight),
                    1,16,heads,dim,full?options.context:local_capacity(options),!full,
                    options.kv_format==KvFormat::f32,full,execution_stream);
            }else if(fused_quant_qkv){
                const auto session=inputs.front().session;
                auto [ck,cv]=paged_global?global_pool_kv[l/6]:kv[session][l];
                const uint32_t capacity=paged_global?global_pool_tokens:(full?options.context:local_capacity(options));
                gpu::m26b::qkv_norm_rope_kvstore_verify_26b(
                    q,k,full?nullptr:v,
                    static_cast<const float*>(lw.attn_q_norm_weight),
                    static_cast<const float*>(lw.attn_k_norm_weight),
                    full?rope_factors:nullptr,
                    ck,cv,kv_k_fmt,kv_v_fmt,
                    device_positions,nullptr,
                    1,16,heads,dim,capacity,
                    /*ring=*/!full,/*copy_v_from_k=*/full,
                    1e-6f,full?1000000.0:10000.0,
                    paged_global?d_page_table:nullptr,
                    paged_global?max_logical_pages:0u,
                    session,execution_stream);
            }else if(!fused_qkv){
            if(full)check(hipMemcpyAsync(v,k,n*heads*dim*4,hipMemcpyDeviceToDevice,execution_stream));
            if(!cache_only)normalize(q,static_cast<const float*>(lw.attn_q_norm_weight),q,n,16,dim);
            normalize(k,static_cast<const float*>(lw.attn_k_norm_weight),k,n,heads,dim);
            if(ordered) normalize(v,nullptr,v,n,heads,dim);
            else gpu::rms_norm(v,nullptr,v,n*heads,dim,1e-6f,execution_stream);
            // The checkpoint encodes proportional global rotation in its factor table.
            const float* factors=full?rope_factors:nullptr;
            if(ordered){
                const auto* positions=Batched?device_positions:nullptr;
                if(!cache_only)gpu::reference_fp16::rope(q,16,dim,n,pos,positions,factors,execution_stream);
                gpu::reference_fp16::rope(k,heads,dim,n,pos,positions,factors,execution_stream);
            }else if constexpr(Batched){
                if(cache_only)gpu::prefill_key_rope(k,n,heads,dim,rope_table,execution_stream);
                else gpu::fast_qk_rope(q,k,n,16,heads,dim,rope_table,execution_stream);
            }
            else{
                gpu::rope_neox(q,q,16,dim,dim,pos,full?1000000.:10000.,factors,execution_stream);
                gpu::rope_neox(k,k,heads,dim,dim,pos,full?1000000.:10000.,factors,execution_stream);
            }
            }
            if constexpr(Prefill){
                const auto session=inputs[0].session;
                auto [ck,cv]=kv[session][l];
                // Projection chunks share one cache, while each attention call
                // retains the proven <=512-query shape and its own causal/bidir end.
                // On local layers with embedded image spans, align subtile boundaries
                // so no image span is ever split across two local ring writes.
                const int max_subtile = int(std::min(options.prefill_chunk, 512u));
                for(int begin=0, end=0; begin<n; begin=end){
                    end = std::min(n, begin + (full || chunk_images.empty() ? 512 : max_subtile));
                    if(!full && !chunk_images.empty()){
                        for(const auto& sp:chunk_images){
                            const int s = int(sp.token_offset);
                            const int e = int(sp.token_offset + sp.token_count);
                            if(s < end && e > end){ end = s; break; }
                        }
                    }
                    const int count = end - begin;
                    auto a=prefill_attention(options,full,pos+uint32_t(begin),uint32_t(count));
                    if(!full && !chunk_images.empty()){
                        uint32_t sc=0;
                        for(const auto& sp:chunk_images){
                            const int s = int(sp.token_offset);
                            const int e = int(sp.token_offset + sp.token_count);
                            if(s >= begin && e <= end){
                                a.bidir_spans[sc++] = {pos + sp.token_offset, pos + sp.token_offset + sp.token_count};
                            }
                        }
                        a.bidir_span_count = sc;
                        if(sc == 1){
                            a.bidir_begin = a.bidir_spans[0].begin;
                            a.bidir_end = a.bidir_spans[0].end;
                        }
                    }
                    const bool local_bidir=!full && (a.bidir_span_count>0 || a.bidir_begin<a.bidir_end);
                    const auto kv_offset=size_t(begin)*heads*dim,query_offset=size_t(begin)*16*dim;
                    gpu::FastAttention fa;fa.query_heads=16;fa.kv_heads=heads;fa.key_dim=fa.value_dim=dim;
                    fa.queries=count;fa.capacity=a.capacity;fa.position_upper_bound=a.kv_end;fa.window=a.window;fa.ring=a.ring;
                    auto run_local_bidir_fallback=[&]{
                        gpu::LocalBidirAttention lba{};
                        lba.start_position=a.start_position;
                        lba.N=count;
                        lba.kv_begin=a.kv_begin;
                        lba.kv_end=a.kv_end;
                        lba.hist_capacity=a.capacity;
                        lba.hist_ring=a.ring;
                        lba.window=kLocalAttentionWindow;
                        lba.bidir_begin=a.bidir_begin;
                        lba.bidir_end=a.bidir_end;
                        lba.bidir_span_count=a.bidir_span_count;
                        for(uint32_t bi=0;bi<a.bidir_span_count;++bi)lba.bidir_spans[bi]=a.bidir_spans[bi];
                        lba.k_fmt=kv_k_fmt;
                        lba.v_fmt=kv_v_fmt;
                        gpu::attention_prefill_local_bidir(
                            q+query_offset,ck,cv,nullptr,nullptr,att+query_offset,
                            pf.attention,pf.attention_bytes,lba,execution_stream);
                    };
                    if(paged_global){
                        const int32_t* pt_sess=d_page_table+size_t(session)*max_logical_pages;
                        gpu::kv_store_prefill_quant(k+kv_offset,v+kv_offset,ck,cv,kv_k_fmt,kv_v_fmt,
                            heads,dim,a.start_position,count,global_pool_tokens,false,execution_stream,pt_sess);
                        if(cache_only)continue;
                        auto a_paged=a;a_paged.capacity=global_pool_tokens;
                        if(tiled_prefill){
                            if(custom_kv)
                                tiled_prefill->enqueue_quant(q+query_offset,ck,cv,kv_k_fmt,kv_v_fmt,att+query_offset,a_paged,pt_sess);
                            else if(pure_f32_kv)
                                tiled_prefill->enqueue(q+query_offset,static_cast<const float*>(ck),static_cast<const float*>(cv),att+query_offset,a_paged,pt_sess);
                            else
                                tiled_prefill->enqueue(q+query_offset,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att+query_offset,a_paged,pt_sess);
                        }else{
                            gpu::DecodeAttnQuantParams dp{};
                            dp.batch=1;dp.query_heads=16;dp.kv_heads=heads;dp.head_dim=dim;
                            dp.capacity=options.context;dp.window=0;dp.ring=false;
                            dp.splits=std::max(options.global_attention_splits,decode_attn_cfg.global_wave_splits);
                            dp.k_fmt=kv_k_fmt;dp.v_fmt=kv_v_fmt;
                            dp.page_table=d_page_table;dp.page_table_stride=max_logical_pages;
                            dp.sessions[0]=session;
                            for(int qi=0;qi<count;++qi){
                                dp.position_upper_bound=a.start_position+uint32_t(qi)+1;
                                gpu::decode_attention_quant(q+query_offset+size_t(qi)*16*dim,ck,cv,
                                    device_positions+begin+qi,att+query_offset+size_t(qi)*16*dim,
                                    pf.attention,pf.attention_bytes,dp,execution_stream);
                            }
                        }
                    }else if(custom_kv){
                        gpu::kv_store_prefill_quant(k+kv_offset,v+kv_offset,ck,cv,kv_k_fmt,kv_v_fmt,
                            heads,dim,a.start_position,count,a.capacity,a.ring,execution_stream);
                        if(cache_only)continue;
                        if(tiled_prefill)
                            tiled_prefill->enqueue_quant(q+query_offset,ck,cv,kv_k_fmt,kv_v_fmt,att+query_offset,a);
                        else if(local_bidir)
                            run_local_bidir_fallback();
                        else {
                            gpu::DecodeAttnQuantParams dp{};
                            dp.batch=1;dp.query_heads=16;dp.kv_heads=heads;dp.head_dim=dim;
                            dp.capacity=a.capacity;dp.window=a.window;dp.ring=a.ring;
                            dp.splits=full?std::max(options.global_attention_splits,decode_attn_cfg.global_wave_splits):options.local_attention_splits;
                            dp.k_fmt=kv_k_fmt;dp.v_fmt=kv_v_fmt;
                            for(int qi=0;qi<count;++qi){
                                dp.position_upper_bound=a.start_position+uint32_t(qi)+1;
                                gpu::decode_attention_quant(q+query_offset+size_t(qi)*16*dim,ck,cv,
                                    device_positions+begin+qi,att+query_offset+size_t(qi)*16*dim,
                                    pf.attention,pf.attention_bytes,dp,execution_stream);
                            }
                        }
                    }else if(pure_f32_kv){
                        gpu::kv_copy_prefill(k+kv_offset,v+kv_offset,static_cast<float*>(ck),static_cast<float*>(cv),heads,dim,dim,a.start_position,count,a.capacity,a.ring,execution_stream);
                        if(cache_only)continue;
                        if(tiled_prefill)
                            tiled_prefill->enqueue(q+query_offset,static_cast<const float*>(ck),static_cast<const float*>(cv),att+query_offset,a);
                        else if(local_bidir && options.fast_attention)
                            run_local_bidir_fallback();
                        else if(options.fast_attention)gpu::fast_attention(q+query_offset,static_cast<const float*>(ck),static_cast<const float*>(cv),device_positions+begin,att+query_offset,pf.attention,pf.attention_bytes,fa,execution_stream);
                        else gpu::attention_prefill(q+query_offset,static_cast<const float*>(ck),static_cast<const float*>(cv),att+query_offset,pf.attention,pf.attention_bytes,a,execution_stream);
                    }else{
                        gpu::kv_copy_prefill(k+kv_offset,v+kv_offset,static_cast<__half*>(ck),static_cast<__half*>(cv),heads,dim,dim,a.start_position,count,a.capacity,a.ring,execution_stream);
                        if(cache_only)continue;
                        if(ordered_prefill){
                            if(local_bidir){
                                run_local_bidir_fallback();
                            }else{
                                gpu::Attention row;
                                row.query_heads=16;row.kv_heads=heads;row.key_dim=row.value_dim=dim;
                                row.capacity=a.capacity;row.ring=a.ring;row.window=a.window;
                                for(int qi=0;qi<count;++qi){
                                    row.query_position=a.start_position+qi;row.kv_end=row.query_position+1;
                                    const size_t offset=query_offset+size_t(qi)*16*dim;
                                    gpu::reference_fp16::attention(q+offset,static_cast<const __half*>(ck),
                                        static_cast<const __half*>(cv),att+offset,row,static_cast<float*>(pf.attention),
                                        pf.attention_bytes,execution_stream);
                                }
                            }
                        }else if(tiled_prefill)
                            tiled_prefill->enqueue(q+query_offset,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att+query_offset,a);
                        else if(local_bidir && options.fast_attention)
                            run_local_bidir_fallback();
                        else if(options.fast_attention)gpu::fast_attention(q+query_offset,static_cast<const __half*>(ck),static_cast<const __half*>(cv),device_positions+begin,att+query_offset,pf.attention,pf.attention_bytes,fa,execution_stream);
                        else gpu::attention_prefill(q+query_offset,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att+query_offset,pf.attention,pf.attention_bytes,a,execution_stream);
                    }
                }
                if(signal_kv)check(hipEventRecord(kv_ready,execution_stream));
                if(cache_only)return;
                if(!options.dump_dir.empty())for(int row=0;row<n;++row){
                    auto suffix="_layer_"+std::to_string(l)+".f32";
                    dump_fp16_cache(pos+row,l,ck,cv,cache_row(session,pos+row,full),heads*dim);
                    dump(pos+row,"key"+suffix,k+row*heads*dim,heads*dim);
                    dump(pos+row,"value"+suffix,v+row*heads*dim,heads*dim);
                    dump(pos+row,"query"+suffix,q+row*16*dim,16*dim);
                }
            }else if(paged_global){
                auto [ck,cv]=global_pool_kv[l/6];
                const uint32_t* pos_dev=Batched?device_positions:batch_positions;
                if constexpr(!Batched){
                    check(hipMemcpyAsync(batch_positions,&serial_pos,sizeof(uint32_t),hipMemcpyHostToDevice,execution_stream));
                }
                uint32_t maximum=0;
                for(int row=0;row<n;++row){
                    const uint32_t p_row=Batched?positions[inputs[row].session]:serial_pos;
                    maximum=std::max(maximum,p_row+1);
                }
                if(!fused_quant_qkv){
                    gpu::KvStoreDecodeParams sp{};
                    sp.batch=n;sp.kv_heads=heads;sp.head_dim=dim;sp.capacity=global_pool_tokens;sp.ring=false;
                    sp.k_fmt=kv_k_fmt;sp.v_fmt=kv_v_fmt;
                    sp.page_table=d_page_table;sp.page_table_stride=max_logical_pages;
                    for(int row=0;row<n;++row)sp.sessions[row]=inputs[row].session;
                    gpu::kv_store_decode_quant(k,v,ck,cv,pos_dev,sp,execution_stream);
                }
                if(!options.dump_dir.empty()){
                    const auto session=inputs[0].session;
                    const auto suffix="_layer_"+std::to_string(l)+".f32";
                    dump(pos,"key"+suffix,k,heads*dim);
                    dump(pos,"value"+suffix,v,heads*dim);
                    dump(pos,"query"+suffix,q,16*dim);
                    dump_fp16_cache(pos,l,ck,cv,cache_row(session,pos,true),heads*dim);
                }
                if(pure_f16_kv && options.fast_attention){
                    gpu::FastAttention fa;fa.query_heads=16;fa.kv_heads=heads;fa.key_dim=fa.value_dim=dim;
                    fa.queries=n;fa.capacity=options.context;fa.window=0;fa.ring=false;
                    fa.splits=options.global_attention_splits;
                    fa.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):maximum;
                    fa.page_table=d_page_table;fa.page_table_stride=max_logical_pages;
                    for(int row=0;row<n;++row)fa.page_sessions[row]=inputs[row].session;
                    decode_attention_f16(q,static_cast<const __half*>(ck),static_cast<const __half*>(cv),
                        pos_dev,att,attention_work,attention_bytes,fa,
                        static_cast<uint32_t*>(decode_counters.p),decode_attn_cfg,execution_stream);
                }else if(quant_b1_attn){
                    gpu::m26b::Attn26BParams ap{};
                    ap.batch=1;ap.query_heads=16;ap.kv_heads=heads;ap.head_dim=dim;
                    ap.capacity=global_pool_tokens;
                    ap.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):maximum;
                    ap.kv_begin=0u;ap.window=0u;ap.ring=false;ap.exclusive_kv_end=false;
                    ap.page_table=d_page_table;ap.page_table_stride=max_logical_pages;
                    ap.session=inputs[0].session;
                    ap.splits=gpu::m26b::verify_attn_26b_splits(ap);
                    const size_t per_split=size_t(ap.batch)*size_t(ap.query_heads)*size_t(ap.head_dim+2)*sizeof(float);
                    const size_t max_fit_splits=per_split>0?(attention_bytes/per_split):1u;
                    if(ap.splits>1 && size_t(ap.splits)>max_fit_splits)ap.splits=std::max(1,int(max_fit_splits));
                    gpu::m26b::verify_attn_global_26b(q,ck,cv,kv_k_fmt,kv_v_fmt,pos_dev,
                        att,attention_work,attention_bytes,ap,execution_stream);
                }else{
                    gpu::DecodeAttnQuantParams dp{};
                    dp.batch=n;dp.query_heads=16;dp.kv_heads=heads;dp.head_dim=dim;
                    dp.capacity=options.context;dp.window=0;dp.ring=false;
                    dp.splits=std::max(options.global_attention_splits,decode_attn_cfg.global_wave_splits);
                    dp.k_fmt=kv_k_fmt;dp.v_fmt=kv_v_fmt;
                    dp.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):maximum;
                    dp.page_table=d_page_table;dp.page_table_stride=max_logical_pages;
                    for(int row=0;row<n;++row)dp.sessions[row]=inputs[row].session;
                    gpu::decode_attention_quant(q,ck,cv,pos_dev,att,attention_work,attention_bytes,dp,execution_stream);
                }
            }else if(custom_kv){
                const auto capacity=full?options.context:local_capacity(options);
                const auto first=n==1?inputs.front().session:
                    std::min_element(inputs.begin(),inputs.end(),[](auto a,auto b){return a.session<b.session;})->session;
                auto [ck,cv]=kv[first][l];
                const uint32_t* pos_dev=Batched?device_positions:batch_positions;
                if constexpr(!Batched){
                    check(hipMemcpyAsync(batch_positions,&serial_pos,sizeof(uint32_t),hipMemcpyHostToDevice,execution_stream));
                }
                uint32_t maximum=0;
                for(int row=0;row<n;++row){
                    const uint32_t p_row=Batched?positions[inputs[row].session]:serial_pos;
                    maximum=std::max(maximum,p_row+1);
                }
                if(!fused_quant_qkv){
                    gpu::KvStoreDecodeParams sp{};
                    sp.batch=n;sp.kv_heads=heads;sp.head_dim=dim;sp.capacity=capacity;sp.ring=!full;
                    sp.k_fmt=kv_k_fmt;sp.v_fmt=kv_v_fmt;
                    for(int row=0;row<n;++row){
                        sp.cache_k_byte_offsets[row]=static_cast<const std::byte*>(kv[inputs[row].session][l].first)-static_cast<const std::byte*>(ck);
                        sp.cache_v_byte_offsets[row]=static_cast<const std::byte*>(kv[inputs[row].session][l].second)-static_cast<const std::byte*>(cv);
                    }
                    gpu::kv_store_decode_quant(k,v,ck,cv,pos_dev,sp,execution_stream);
                }
                if(quant_b1_attn){
                    gpu::m26b::Attn26BParams ap{};
                    ap.batch=1;ap.query_heads=16;ap.kv_heads=heads;ap.head_dim=dim;
                    ap.capacity=capacity;
                    ap.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):maximum;
                    if(!full)ap.position_upper_bound=std::min<uint32_t>(ap.position_upper_bound,kLocalAttentionWindow);
                    ap.kv_begin=0u;ap.window=full?0u:kLocalAttentionWindow;ap.ring=!full;ap.exclusive_kv_end=false;
                    ap.splits=gpu::m26b::verify_attn_26b_splits(ap);
                    const size_t per_split=size_t(ap.batch)*size_t(ap.query_heads)*size_t(ap.head_dim+2)*sizeof(float);
                    const size_t max_fit_splits=per_split>0?(attention_bytes/per_split):1u;
                    if(ap.splits>1 && size_t(ap.splits)>max_fit_splits)ap.splits=std::max(1,int(max_fit_splits));
                    if(full){
                        gpu::m26b::verify_attn_global_26b(q,ck,cv,kv_k_fmt,kv_v_fmt,pos_dev,
                            att,attention_work,attention_bytes,ap,execution_stream);
                    }else{
                        gpu::m26b::verify_attn_local_26b(q,ck,cv,kv_k_fmt,kv_v_fmt,pos_dev,
                            att,attention_work,attention_bytes,ap,execution_stream);
                    }
                }else{
                    gpu::DecodeAttnQuantParams dp{};
                    dp.batch=n;dp.query_heads=16;dp.kv_heads=heads;dp.head_dim=dim;
                    dp.capacity=capacity;dp.window=full?0:1024;dp.ring=!full;
                    dp.splits=full?std::max(options.global_attention_splits,decode_attn_cfg.global_wave_splits):options.local_attention_splits;
                    dp.k_fmt=kv_k_fmt;dp.v_fmt=kv_v_fmt;
                    for(int row=0;row<n;++row){
                        dp.cache_k_byte_offsets[row]=static_cast<const std::byte*>(kv[inputs[row].session][l].first)-static_cast<const std::byte*>(ck);
                        dp.cache_v_byte_offsets[row]=static_cast<const std::byte*>(kv[inputs[row].session][l].second)-static_cast<const std::byte*>(cv);
                    }
                    dp.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):maximum;
                    gpu::decode_attention_quant(q,ck,cv,pos_dev,att,attention_work,attention_bytes,dp,execution_stream);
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
                if(!qkv_fused_all) {
                    gpu::DecodeCacheRows cache_rows;
                    std::copy_n(fa.cache_row_offsets,n,cache_rows.offsets);
                    const gpu::DecodeQkv shape{n,16,heads,dim,capacity,!full,full};
                    gpu::fast_qkv_cache_batch(q,k,v,ck,cv,device_positions,rope_table,
                        static_cast<const float*>(lw.attn_q_norm_weight),static_cast<const float*>(lw.attn_k_norm_weight),
                        shape,cache_rows,options.kv_format==KvFormat::f32,execution_stream);
                }
                fa.position_upper_bound=graph_bucket?std::min(graph_bucket,options.context):maximum;
                if(options.kv_format==KvFormat::f32)
                    gpu::fast_attention(q,static_cast<const float*>(ck),static_cast<const float*>(cv),device_positions,att,attention_work,attention_bytes,fa,execution_stream);
                else decode_attention_f16(q,static_cast<const __half*>(ck),static_cast<const __half*>(cv),device_positions,att,attention_work,attention_bytes,fa,
                    static_cast<uint32_t*>(decode_counters.p),decode_attn_cfg,execution_stream);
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
                    if(options.fast_attention)decode_attention_f16(rowq,static_cast<const __half*>(ck),static_cast<const __half*>(cv),batch_positions+row,rowatt,attention_work,attention_bytes,fa,
                        static_cast<uint32_t*>(decode_counters.p),decode_attn_cfg,execution_stream);
                    else if(ordered) gpu::reference_fp16::attention(rowq,static_cast<const __half*>(ck),
                        static_cast<const __half*>(cv),rowatt,a,static_cast<float*>(attention_work),attention_bytes,execution_stream);
                    else gpu::attention_decode(rowq,static_cast<const __half*>(ck),static_cast<const __half*>(cv),rowatt,attention_work,attention_bytes,a,execution_stream);
                }
                if(!options.dump_dir.empty())dump_fp16_cache(pos,l,ck,cv,cache_row(session,pos,full),heads*dim);
            }
            if(!options.dump_dir.empty())for(int row=0;row<(Prefill?n:1);++row)
                dump(pos+row,"attention_layer_"+std::to_string(l)+".f32",att+row*16*dim,16*dim);
            const float* attention_output=att;
            if constexpr(Prefill){
                // When only the last row feeds the language-model head, keep
                // its attention and residual paired and skip the other rows.
                if(l==29 && compute_logits && !logit_sink && n>1 && options.dump_dir.empty()
                   && (options.prefill_backend==PrefillBackend::ggml ||
                       options.prefill_backend==PrefillBackend::wmma)){
                    const size_t last_row=n-1;
                    attention_output+=last_row*16*dim;
                    x+=last_row*H;
                    n=1;
                }
            }
            const bool attn_out_fused_norm=!use_persistent_attn && !want_persistent_ffn &&
                fused_attn_out && !Prefill && options.dump_dir.empty() &&
                fused_projection && n>=1 && n<=4 && !(full && options.repack_global_output);
            if(attn_out_fused_norm){
                gpu::fast_q4_attn_out_post_norm(
                    lw.attn_output_weight,attention_output,tmp,16*dim,x,
                    static_cast<const float*>(lw.post_attention_norm_weight),
                    static_cast<const float*>(lw.ffn_norm_weight),
                    static_cast<const float*>(lw.pre_ffw_norm_2_weight),
                    static_cast<const float*>(lw.ffn_gate_inp_scale),
                    x,norm,tmp,att,static_cast<uint32_t*>(decode_counters.p),
                    n,1e-6f,1/std::sqrt(float(H)),execution_stream);
            }else{
                if(!Prefill && full && options.repack_global_output)
                    gpu::fast_q4_repacked_matvec(packed_output[l],gpu::fast_q4_repack_bytes(H,8192),att,tmp,H,8192,n,
                        nullptr,1,8192,1,gpu::FastQ4RepackVariant::split8,execution_stream);
                else project(lw.attn_output_weight,attention_output,tmp,H,16*dim);
            }
            }
            if(want_persistent_ffn){
                gpu::PersistentFfnParams fp{};
                fp.att_raw=tmp;fp.residual=x;fp.residual_out=x;
                fp.dense_in=norm;fp.moe_in=tmp;fp.router_in=att;
                fp.dense_gate=gate;fp.dense_out=dense;
                fp.router_logits=router;fp.router_ids=ids;fp.router_weights=route_weights;
                fp.moe_act=exact;fp.moe_raw=moe;fp.out=x;fp.next_norm=norm;
                fp.post_attn_norm_w=static_cast<const float*>(lw.post_attention_norm_weight);
                fp.ffn_norm_w=static_cast<const float*>(lw.ffn_norm_weight);
                fp.pre_ffw_norm_2_w=static_cast<const float*>(lw.pre_ffw_norm_2_weight);
                fp.router_scale_w=static_cast<const float*>(lw.ffn_gate_inp_scale);
                fp.dense_gate_w=lw.ffn_gate_weight;fp.dense_up_w=lw.ffn_up_weight;
                fp.dense_down_w=lw.ffn_down_weight;
                fp.router_w=static_cast<const float*>(lw.ffn_gate_inp_weight);
                fp.moe_gate_up_w=lw.ffn_gate_up_exps_weight;
                fp.moe_down_w=lw.ffn_down_exps_weight;
                fp.moe_down_scale_w=static_cast<const float*>(lw.ffn_down_exps_scale);
                fp.post_ffw_norm_1_w=static_cast<const float*>(lw.post_ffw_norm_1_weight);
                fp.post_ffw_norm_2_w=static_cast<const float*>(lw.post_ffw_norm_2_weight);
                fp.post_ffw_norm_w=static_cast<const float*>(lw.post_ffw_norm_weight);
                fp.layer_scale_w=static_cast<const float*>(lw.layer_output_scale_weight);
                fp.next_norm_w=l==29?output_norm:static_cast<const float*>(layers[l+1].attn_norm_weight);
                fp.grid_sync=static_cast<uint32_t*>(decode_counters.p)+56;
                fp.batch=n;fp.eps=1e-6f;fp.router_scalar=1.f/std::sqrt(float(H));
                gpu::decode_persistent_ffn_layer(fp,execution_stream);
                continue;
            }
            const bool attn_out_already_normed=!use_persistent_attn && fused_attn_out &&
                !Prefill && options.dump_dir.empty() && fused_projection && n>=1 && n<=4 &&
                !(full && options.repack_global_output);
            if(!attn_out_already_normed){
                if(ordered){
                    normalize(tmp,static_cast<const float*>(lw.post_attention_norm_weight),tmp,n);
                    gpu::add(x,tmp,x,n*H,execution_stream);
                    normalize(x,static_cast<const float*>(lw.ffn_norm_weight),norm,n);
                    normalize(x,static_cast<const float*>(lw.pre_ffw_norm_2_weight),tmp,n);
                    normalize(x,nullptr,att,n);
                    gpu::reference_fp16::scale_mul_rows(att,1.f/std::sqrt(float(H)),
                        static_cast<const float*>(lw.ffn_gate_inp_scale),n,H,execution_stream);
                }else gpu::fast_post_attention_norm_three_candidate(tmp,x,static_cast<const float*>(lw.post_attention_norm_weight),
                    static_cast<const float*>(lw.ffn_norm_weight),static_cast<const float*>(lw.pre_ffw_norm_2_weight),
                    static_cast<const float*>(lw.ffn_gate_inp_scale),x,norm,tmp,att,n,1e-6f,1/std::sqrt(float(H)),1,execution_stream);
            }
            if(offload_ptr_decode){
                if(offload_mailbox_decode){
                    // Reordered zero-stall hybrid CPU-GPU FFN (HIP Graph safe!):
                    // 1. Router + Top-8 runs first (~8 us) since att is already ready.
                    // 2. Mailbox dispatch rings CPU doorbell ONLY on cold misses (0 us bypass on 0-miss layers!).
                    // 3. GPU executes Dense FFN + Hot MoE gate_up (~83 us shadow) while CPU runs cold experts in parallel.
                    // 4. Mailbox wait (0.3 us bypass if 0-miss, ~0.5 us if CPU already finished during shadow).
                    // 5. Fused pointer-table Hot+Cold down_reduce preserves exact k=0..7 FP32 scale*route order.
                    gpu::fast_f32_router_top8(
                        static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,ids,route_weights,
                        static_cast<uint32_t*>(decode_counters.p),128,H,n,H,execution_stream);
                    gpu::decode_offload_mailbox_dispatch(
                        ids,tmp,offload.d_gu_ptrs+size_t(l)*128u,offload.d_expert_hits+size_t(l)*128u,
                        offload.d_has_cold+l,offload.d_step_seq,offload.mailbox.dev+l,n,int(H),execution_stream,
                        offload.d_timeout_flag);
                    gpu::fast_q4_gate_up(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,n,H,execution_stream);
                    gpu::q4_matvec_batch(lw.ffn_down_weight,gate,dense,H,2112,n,execution_stream);
                    gpu::decode_q4_expert_gate_up_ptr_batch(
                        offload.d_gu_ptrs+size_t(l)*128u,tmp,ids,exact,128,8,704,H,n,execution_stream);
                    gpu::decode_offload_mailbox_wait(
                        offload.d_has_cold+l,offload.d_step_seq,offload.mailbox.dev+l,
                        offload.d_timeout_flag,execution_stream);
                    gpu::decode_q4_expert_down_reduce_ptr_batch(
                        offload.d_dn_ptrs+size_t(l)*128u,exact,ids,
                        static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,
                        offload.mailbox.dev[l].cold_out,moe,128,H,704,4,n,execution_stream);
                    gpu::fast_ffn_finish_next_norm_candidate(dense,moe,x,
                        static_cast<const float*>(lw.post_ffw_norm_1_weight),
                        static_cast<const float*>(lw.post_ffw_norm_2_weight),
                        static_cast<const float*>(lw.post_ffw_norm_weight),
                        static_cast<const float*>(lw.layer_output_scale_weight),
                        l==29?output_norm:static_cast<const float*>(layers[l+1].attn_norm_weight),
                        x,norm,n,H,1e-6f,1,execution_stream);
                }else{
                    // Elastic 0/128 offloaded fast path: ALL 128 experts reside in VRAM (pinned + va_exp).
                    // Zero mailbox kernels, zero CPU spinning -> full ~240 tok/s GPU-resident decode speed!
                    const bool want_parallel_dense=options.parallel_ffn ||
                        (parallel_dense_mode<0?(n>=4):(parallel_dense_mode!=0));
                    const bool parallel_dense=want_parallel_dense && dense_stream;
                    if(parallel_dense){
                        check(hipEventRecord(dense_ready,execution_stream));
                        check(hipStreamWaitEvent(dense_stream,dense_ready,0));
                        gpu::fast_q4_gate_up(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,n,H,dense_stream);
                        gpu::q4_matvec_batch(lw.ffn_down_weight,gate,dense,H,2112,n,dense_stream);
                        check(hipEventRecord(dense_done,dense_stream));
                        gpu::fast_f32_router_top8(static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,ids,route_weights,
                            static_cast<uint32_t*>(decode_counters.p),128,H,n,H,execution_stream);
                    }else{
                        gpu::fast_q4_gate_up(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,n,H,execution_stream);
                        const bool want_down_top8=fused_down_top8_mode<0?(n<=2):(fused_down_top8_mode!=0);
                        if(want_down_top8){
                            gpu::fast_q4_down_router_top8(lw.ffn_down_weight,gate,dense,H,2112,
                                static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,ids,route_weights,
                                static_cast<uint32_t*>(decode_counters.p),128,H,n,2112,H,execution_stream);
                        }else{
                            gpu::fast_q4_down_router_ordered(lw.ffn_down_weight,gate,dense,H,2112,
                                static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,n,2112,H,execution_stream);
                            gpu::top8_batch_sort_candidate(router,128,ids,route_weights,n,1,execution_stream);
                        }
                    }
                    gpu::decode_q4_expert_gate_up_ptr_batch(
                        offload.d_gu_ptrs+size_t(l)*128u,tmp,ids,exact,128,8,704,H,n,execution_stream);
                    gpu::decode_q4_expert_down_reduce_ptr_batch(
                        offload.d_dn_ptrs+size_t(l)*128u,exact,ids,
                        static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,
                        nullptr,moe,128,H,704,4,n,execution_stream);
                    if(parallel_dense)check(hipStreamWaitEvent(execution_stream,dense_done,0));
                    gpu::fast_ffn_finish_next_norm_candidate(dense,moe,x,
                        static_cast<const float*>(lw.post_ffw_norm_1_weight),
                        static_cast<const float*>(lw.post_ffw_norm_2_weight),
                        static_cast<const float*>(lw.post_ffw_norm_weight),
                        static_cast<const float*>(lw.layer_output_scale_weight),
                        l==29?output_norm:static_cast<const float*>(layers[l+1].attn_norm_weight),
                        x,norm,n,H,1e-6f,1,execution_stream);
                }
                continue;
            }
            const bool want_parallel_dense=options.parallel_ffn ||
                (parallel_dense_mode<0?(n>=4):(parallel_dense_mode!=0));
            const bool parallel_dense=fused_projection && !options.fused_ffn_dag &&
                want_parallel_dense && dense_stream && options.dump_dir.empty();
            const bool parallel_prefill_dense=Prefill && !ordered && prefill_parallel_dense &&
                dense_stream && dense_blas && !pair_lanes_active && n>=16 && options.dump_dir.empty();
            const bool combined_dag=fused_projection && n==1 && options.fused_ffn_dag && options.dump_dir.empty();
            if(combined_dag)gpu::fast_q4_gate_up_router(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,
                static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,execution_stream);
            else if(parallel_dense){
                check(hipEventRecord(dense_ready,execution_stream));check(hipStreamWaitEvent(dense_stream,dense_ready,0));
                gpu::fast_q4_gate_up(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,n,H,dense_stream);
                gpu::q4_matvec_batch(lw.ffn_down_weight,gate,dense,H,2112,n,dense_stream);
                check(hipEventRecord(dense_done,dense_stream));
            }
            else if(parallel_prefill_dense){
                check(hipEventRecord(dense_ready,execution_stream));check(hipStreamWaitEvent(dense_stream,dense_ready,0));
                const auto dstride=size_t(pf.row_capacity)*2112;
                auto dproj=[&](const void* w,const float* in,float* out,int rows,int cols){
                    if(n>512 && dense_blas->try_enqueue_half_batch(w,in,out,n,rows,cols,
                        static_cast<uint32_t*>(wmma_status.p),dense_stream))return;
                    for(int begin=0;begin<n;begin+=512)
                        dense_blas->enqueue_half(w,in+size_t(begin)*cols,out+size_t(begin)*rows,std::min(512,n-begin),
                            rows,cols,static_cast<uint32_t*>(wmma_status.p),dense_stream);
                };
                if(!dense_blas->try_enqueue_half_pair(lw.ffn_gate_weight,lw.ffn_up_weight,norm,dense_pf_gate,dstride,n,2112,H,
                    static_cast<uint32_t*>(wmma_status.p),dense_stream)){
                    dproj(lw.ffn_gate_weight,norm,dense_pf_gate,2112,H);
                    dproj(lw.ffn_up_weight,norm,dense_pf_up,2112,H);
                }
                gpu::gelu_gate(dense_pf_gate,dense_pf_up,dense_pf_gate,size_t(n)*2112,dense_stream);
                dproj(lw.ffn_down_weight,dense_pf_gate,dense,H,2112);
                check(hipEventRecord(dense_done,dense_stream));
            }
            else if(fused_projection)gpu::fast_q4_gate_up(lw.ffn_gate_weight,lw.ffn_up_weight,norm,gate,2112,H,n,H,execution_stream);
            else{
#ifdef G4_HAS_GGML_PREFILL
                if(shared_dense){
                    const gpu::GgmlDenseProjection p[]={{lw.ffn_gate_weight,gate,2112},{lw.ffn_up_weight,up,2112}};
                    project_shared(p,2);
                }else
#endif
                if(!pair_project(lw.ffn_gate_weight,lw.ffn_up_weight,gate,2112))
                {
                    project(lw.ffn_gate_weight,norm,gate,2112,H);
                    project(lw.ffn_up_weight,norm,up,2112,H);
                }
                if(ordered) gpu::reference_fp16::activation(gate,up,gate,n,2112,2112,execution_stream);
                else gpu::gelu_gate(gate,up,gate,n*2112,execution_stream);
            }
            const bool mixed_projection=fused_projection && !parallel_dense && !combined_dag;
            const bool want_down_top8=fused_down_top8_mode<0?(n<=2):(fused_down_top8_mode!=0);
            const bool down_router_fused_top8=want_down_top8 && mixed_projection && n>=1 && n<=4 && options.dump_dir.empty();
            if(down_router_fused_top8)gpu::fast_q4_down_router_top8(lw.ffn_down_weight,gate,dense,H,2112,
                static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,ids,route_weights,
                static_cast<uint32_t*>(decode_counters.p),128,H,n,2112,H,execution_stream);
            else if(mixed_projection)gpu::fast_q4_down_router_ordered(lw.ffn_down_weight,gate,dense,H,2112,
                static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,n,2112,H,execution_stream);
            else if(!parallel_dense && !parallel_prefill_dense && !combined_dag)project(lw.ffn_down_weight,gate,dense,H,2112);
            const bool fused_finish=!ordered && options.dump_dir.empty();
            if(!fused_finish)normalize(dense,static_cast<const float*>(lw.post_ffw_norm_1_weight),dense,n);
            if(ordered) gpu::reference_fp16::router(static_cast<const float*>(lw.ffn_gate_inp_weight),
                att,router,ids,route_weights,n,execution_stream);
            else if(!mixed_projection && !combined_dag){
                if constexpr(Batched)gpu::f32_matvec_batch(static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,n,execution_stream);
                else gpu::f32_matvec(static_cast<const float*>(lw.ffn_gate_inp_weight),att,router,128,H,execution_stream);
            }
            if(ordered || down_router_fused_top8){}
            else if(!Prefill)gpu::top8_batch_sort_candidate(router,128,ids,route_weights,n,1,execution_stream);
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
            const bool moe_skip_lo=fp16_prefill_fast_wmma>0 && (fast_wmma_skip_lo&2)!=0;
            const bool allow_fp16_round=fp16_prefill_fast_wmma>0;
            const bool fragments=grouped &&
                wmma_route_bytes>=gpu::q4_wmma_routed_fragment_bytes(704,true,{n,128,8}) &&
                (n>=257 || (fp16_prefill_fast_wmma>0 && n>=1));
            const bool offload_wmma_path=offload.active && fragments && !ordered && options.dump_dir.empty() &&
                (n>=16 || !offload.has_any_cold()) && pf.wmma_routes!=nullptr && offload.d_stage_gu[0]!=nullptr;
            const bool fused_moe_gelu=offload.active?offload_wmma_path:(fragments && !ordered && options.dump_dir.empty());
            float* exdown=Prefill?(fused_moe_gelu?pf.exdown_fused:pf.exdown_unfused):this->exdown;
            const bool ggml_grouped=Prefill && options.prefill_backend==PrefillBackend::ggml;
            const bool fused_expert=!offload.active && !Prefill && gpu::linear_backend()==gpu::LinearBackend::packed4 && options.decode_rows_per_wave==1;
            const bool wmma_ordered_experts=!offload.active && ordered && grouped && pf.wmma_routes &&
                wmma_route_bytes>=gpu::reference_fp16::experts_route_workspace_bytes(n);
            const bool wmma_moe_3slice=wmma_ordered_experts && moe_wmma_3slice_mode==1;
            const bool wmma_moe_2slice=wmma_ordered_experts && moe_wmma_3slice_mode==2 && n>=257;
            const bool fused_expert_down=fused_expert && fused_finish;
            const bool ggml_reduce=!offload.active && ggml_grouped && fused_finish && options.prefill_passes==3;
            const bool ggml_reduce_ordered=!offload.active && ordered && ggml_grouped && options.dump_dir.empty();
            if(offload.active){
                run_offloaded_moe(l,lw,n,tmp,ids,exgu,exact,exdown,
                                  offload_wmma_path,moe_skip_lo,allow_fp16_round);
            }else{
            if(wmma_moe_3slice){
                gpu::q4_wmma_grouped_3slice(lw.ffn_gate_up_exps_weight,tmp,exgu,1408,H,false,
                    ids,pf.wmma_routes,wmma_route_bytes,{n,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream);
            }else if(wmma_moe_2slice){
                gpu::q4_wmma_grouped_fragments(lw.ffn_gate_up_exps_weight,tmp,exgu,1408,H,false,
                    ids,pf.wmma_routes,wmma_route_bytes,{n,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream);
            }else if(wmma_ordered_experts){
                gpu::reference_fp16::experts_build_routes(ids,pf.wmma_routes,wmma_route_bytes,n,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
                gpu::reference_fp16::experts_grouped(lw.ffn_gate_up_exps_weight,tmp,exgu,1408,H,n,false,
                    pf.wmma_routes,wmma_route_bytes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
            }
#ifdef G4_HAS_GGML_PREFILL
            else if(ordered && ggml_grouped)
                ggml_prefill->project_ordered(lw.ffn_gate_up_exps_weight,tmp,exgu,n,1408,H,ids,128,false,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(ordered) gpu::reference_fp16::experts(lw.ffn_gate_up_exps_weight,tmp,ids,exgu,1408,H,n,false,execution_stream);
            else if(combined_dag)gpu::fast_q4_dense_down_expert_gate_up(lw.ffn_down_weight,gate,dense,H,2112,
                lw.ffn_gate_up_exps_weight,tmp,ids,exact,128,8,704,H,execution_stream);
            else if(fused_expert)gpu::decode_q4_expert_gate_up_batch(lw.ffn_gate_up_exps_weight,tmp,ids,exact,128,8,704,H,n,execution_stream);
#ifdef G4_HAS_GGML_PREFILL
            else if(ggml_grouped)ggml_prefill->project(lw.ffn_gate_up_exps_weight,tmp,exgu,n,1408,H,ids,128,false,options.prefill_passes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(fragments)gpu::q4_wmma_grouped_fragments(lw.ffn_gate_up_exps_weight,tmp,exgu,1408,H,false,
                ids,pf.wmma_routes,wmma_route_bytes,{n,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream,
                fp16_prefill_fast_wmma>0 && (fast_wmma_skip_lo&2)!=0,false,allow_fp16_round);
            else if(grouped){
                gpu::q4_wmma_build_routes(ids,pf.wmma_routes,wmma_route_bytes,{n,128,8},execution_stream);
                gpu::q4_wmma_grouped_exact_cached_routes(lw.ffn_gate_up_exps_weight,tmp,exgu,1408,H,false,
                    pf.wmma_routes,wmma_route_bytes,{n,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream);
            }
            else if(options.decode_rows_per_wave!=1 && gpu::linear_backend()==gpu::LinearBackend::packed4)
                gpu::fast_q4_matvec_variant(lw.ffn_gate_up_exps_weight,tmp,exgu,1408,H,n*8,ids,128,H,8,
                    options.decode_rows_per_wave==4?gpu::FastQ4Variant::rows4:gpu::FastQ4Variant::rows2,execution_stream);
            else if constexpr(Batched)gpu::expert_batch_q4(lw.ffn_gate_up_exps_weight,tmp,ids,exgu,128,1408,H,n,false,execution_stream);
            else gpu::expert_q4(lw.ffn_gate_up_exps_weight,tmp,ids,exgu,128,8,1408,H,false,execution_stream);
            // Fused rows are [gate(704),up(704)] for each selected expert.
            if(ordered) gpu::reference_fp16::activation(exgu,exgu+704,exact,n*8,704,1408,execution_stream);
            else if(fused_expert || fused_moe_gelu){}
            else if constexpr(Batched)gpu::gelu_expert(exgu,exact,n,704,execution_stream);
            else for(int e=0;e<8;++e)gpu::gelu_gate(exgu+e*1408,exgu+e*1408+704,exact+e*704,704,execution_stream);
            const bool down_finish_fused=fused_down_finish && fused_expert_down && !parallel_dense && n>=1 && n<=4;
            if(down_finish_fused){
                gpu::decode_q4_expert_down_reduce_finish(
                    lw.ffn_down_exps_weight,exact,ids,
                    static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,moe,
                    dense,x,
                    static_cast<const float*>(lw.post_ffw_norm_1_weight),
                    static_cast<const float*>(lw.post_ffw_norm_2_weight),
                    static_cast<const float*>(lw.post_ffw_norm_weight),
                    static_cast<const float*>(lw.layer_output_scale_weight),
                    l==29?output_norm:static_cast<const float*>(layers[l+1].attn_norm_weight),
                    x,norm,static_cast<uint32_t*>(decode_counters.p),
                    128,H,704,4,n,1e-6f,execution_stream);
                continue;
            }
            if(wmma_moe_3slice)
                gpu::q4_wmma_grouped_3slice(lw.ffn_down_exps_weight,exact,exdown,H,704,true,
                    nullptr,pf.wmma_routes,wmma_route_bytes,{n,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else if(wmma_moe_2slice)
                gpu::q4_wmma_grouped_fragments(lw.ffn_down_exps_weight,exact,exdown,H,704,true,
                    nullptr,pf.wmma_routes,wmma_route_bytes,{n,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else if(wmma_ordered_experts)
                gpu::reference_fp16::experts_grouped(lw.ffn_down_exps_weight,exact,exdown,H,704,n,true,
                    pf.wmma_routes,wmma_route_bytes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
#ifdef G4_HAS_GGML_PREFILL
            else if(ggml_reduce_ordered)
                ggml_prefill->project_down_reduced_ordered(lw.ffn_down_exps_weight,exact,exdown,n,
                    ids,static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,moe,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else if(ordered && ggml_grouped)
                ggml_prefill->project_ordered(lw.ffn_down_exps_weight,exact,exdown,n,H,704,ids,128,true,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(ordered) gpu::reference_fp16::experts(lw.ffn_down_exps_weight,exact,ids,exdown,H,704,n,true,execution_stream);
            else if(fused_expert_down)gpu::decode_q4_expert_down_reduce_batch(lw.ffn_down_exps_weight,exact,ids,
                static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,moe,128,H,704,4,n,execution_stream);
#ifdef G4_HAS_GGML_PREFILL
            else if(ggml_reduce)ggml_prefill->project_down_reduced(lw.ffn_down_exps_weight,exact,exdown,n,
                ids,static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,moe,
                static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else if(ggml_grouped)ggml_prefill->project(lw.ffn_down_exps_weight,exact,exdown,n,H,704,ids,128,true,options.prefill_passes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(fragments)gpu::q4_wmma_grouped_fragments(lw.ffn_down_exps_weight,fused_moe_gelu?exgu:exact,exdown,H,704,true,
                nullptr,pf.wmma_routes,wmma_route_bytes,{n,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream,
                moe_skip_lo,fused_moe_gelu,allow_fp16_round);
            else if(grouped)gpu::q4_wmma_grouped(lw.ffn_down_exps_weight,exact,exdown,H,704,true,pf.wmma_routes,wmma_route_bytes,{n,128,8},
                    {gpu::Q4WmmaPrecision::exact_weight_half,static_cast<uint32_t*>(wmma_status.p),
                     n==512?gpu::Q4WmmaExpertTile::register64_k32:gpu::Q4WmmaExpertTile::validated32},execution_stream);
            else if constexpr(Batched)gpu::expert_batch_q4(lw.ffn_down_exps_weight,exact,ids,exdown,128,H,704,n,true,execution_stream);
            else gpu::expert_q4(lw.ffn_down_exps_weight,exact,ids,exdown,128,8,H,704,true,execution_stream);
            }
            // Preserve the reference's rounding boundary: scale the expert down
            // projection output first, then multiply by its routing probability.
            // Google Gemma revision 9e1f741, gemma4/_moe.py lines 173-197.
            if(fused_finish){
                if(!fused_expert_down && !ggml_reduce)gpu::fast_scale_reduce_experts(exdown,ids,static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,moe,n,128,execution_stream);
                if(parallel_dense || parallel_prefill_dense)check(hipStreamWaitEvent(execution_stream,dense_done,0));
                gpu::fast_ffn_finish_next_norm_candidate(dense,moe,x,
                    static_cast<const float*>(lw.post_ffw_norm_1_weight),static_cast<const float*>(lw.post_ffw_norm_2_weight),
                    static_cast<const float*>(lw.post_ffw_norm_weight),static_cast<const float*>(lw.layer_output_scale_weight),
                    l==29?output_norm:static_cast<const float*>(layers[l+1].attn_norm_weight),x,norm,n,H,1e-6f,1,execution_stream);
                continue;
            }
            if(!ggml_reduce_ordered){
                if(ordered && options.dump_dir.empty()){
                    gpu::reference_fp16::scale_reduce(exdown,ids,static_cast<const float*>(lw.ffn_down_exps_scale),route_weights,moe,n,H,execution_stream);
                }else{
                    gpu::scale_expert_outputs(exdown,static_cast<const float*>(lw.ffn_down_exps_scale),ids,exdown,128,n,H,execution_stream);
                    if(!options.dump_dir.empty()){
                        // Retain this diagnostic product without using it for execution.
                        gpu::scale_gather_batch(route_weights,static_cast<const float*>(lw.ffn_down_exps_scale),ids,router,128,n,execution_stream);
                        for(int row=0;row<(Prefill?n:1);++row)
                            dump(pos+row,"router_scaled_weights_layer_"+std::to_string(l)+".f32",router+row*8,8);
                    }
                    if(ordered) gpu::reference_fp16::reduce(exdown,route_weights,moe,n,H,execution_stream);
                    else if constexpr(Batched)gpu::reduceexpert(exdown,route_weights,moe,n,H,execution_stream);
                    else gpu::expert_reduce(exdown,route_weights,moe,8,H,execution_stream);
                }
            }
            normalize(moe,static_cast<const float*>(lw.post_ffw_norm_2_weight),moe,n);
            gpu::add(dense,moe,tmp,n*H,execution_stream);
            if(ordered){
                normalize(tmp,static_cast<const float*>(lw.post_ffw_norm_weight),tmp,n);
                gpu::add(x,tmp,x,n*H,execution_stream);
                gpu::scale_device(x,static_cast<const float*>(lw.layer_output_scale_weight),x,n*H,execution_stream);
            }else gpu::fast_norm_residual(tmp,static_cast<const float*>(lw.post_ffw_norm_weight),x,x,n,H,1e-6f,
                                    static_cast<const float*>(lw.layer_output_scale_weight),execution_stream);
            if(!options.dump_dir.empty())for(int row=0;row<(Prefill?n:1);++row)
                dump(pos+row,"layer_"+std::to_string(l)+".f32",x+row*H,Prefill?H:n*H);
        }
        if(!compute_logits || last_layer<30)return;
        if constexpr(Prefill){
            auto project_row=[&](int row){
                if(ordered)normalize(x+row*H,output_norm,this->norm,1);
                else if(options.dump_dir.empty())check(hipMemcpyAsync(this->norm,norm+row*H,H*4,hipMemcpyDeviceToDevice,execution_stream));
                else norm_to(x+row*H,output_norm,this->norm);
                if(ordered)gpu::reference_fp16::project(embedding,this->norm,logit,V,H,1,execution_stream);
                else gpu::q4_matvec(embedding,this->norm,logit,V,H,execution_stream);
            };
            if(logit_sink){
                std::vector<float> row_logits(V);
                for(int row=0;row<n;++row){
                    project_row(row);
                    check(hipMemcpyAsync(row_logits.data(),logit,V*sizeof(float),hipMemcpyDeviceToHost,execution_stream));
                    check(hipStreamSynchronize(execution_stream));
                    logit_sink(row_logits);
                }
            }else project_row(n-1);
            const auto last=pos+uint32_t(inputs.size())-1;
            dump_output_logits(last,this->norm);
            select_logits(1,nullptr,last,raw_logits);
            return;
        }
        if(ordered || !options.dump_dir.empty())normalize(x,output_norm,norm,n);
        project(embedding,norm,logit,V,H);
        dump_output_logits(pos,norm);
        select_logits(n,Batched?device_positions:nullptr,pos,raw_logits);
    }
    void record_recent_tokens(uint32_t session,std::span<const uint32_t> tokens){
        auto& rec=session_recent_tokens[session];
        constexpr size_t kKeepMax=2048;
        if(tokens.size()>=kKeepMax){
            rec.assign(tokens.end()-kKeepMax,tokens.end());
            return;
        }
        rec.insert(rec.end(),tokens.begin(),tokens.end());
        if(rec.size()>kKeepMax)rec.erase(rec.begin(),rec.end()-kKeepMax);
    }
    bool prepare_sampling_rows(std::span<const uint32_t> row_sessions){
        bool any_dyn=false;
        for(uint32_t s:row_sessions){
            const auto& so=session_sampling[s];
            if(!so.is_greedy() || so.has_penalties()){any_dyn=true;break;}
        }
        active_dynamic_sampling=any_dyn;
        if(!any_dyn)return false;
        const size_t nrows=row_sessions.size();
        bool any_pen=false;
        for(size_t row=0;row<nrows;++row){
            const auto& so=session_sampling[row_sessions[row]];
            const bool has_pen=so.has_penalties() && !session_recent_tokens[row_sessions[row]].empty();
            host_sample_cfgs[row]={so.is_greedy()?0.f:so.temperature,so.top_k,so.top_p,so.min_p,
                                   has_pen?0.f:30.f,so.seed};
            host_pen_rp[row]=so.repeat_penalty;
            host_pen_pp[row]=so.presence_penalty;
            host_pen_fp[row]=so.frequency_penalty;
            uint32_t n_unique=0;
            if(has_pen){
                const auto& rec=session_recent_tokens[row_sessions[row]];
                const size_t win=so.repeat_last_n>0?std::min<size_t>(rec.size(),so.repeat_last_n):rec.size();
                const size_t start=rec.size()-win;
                auto* dst_ids=host_pen_ids.data()+row*kMaxPenaltyTokens;
                auto* dst_cnt=host_pen_counts.data()+row*kMaxPenaltyTokens;
                std::unordered_map<uint32_t,uint32_t> counts;
                counts.reserve(std::min<size_t>(win,kMaxPenaltyTokens));
                for(size_t i=start;i<rec.size();++i)++counts[rec[i]];
                for(const auto& [tid,cnt]:counts){
                    if(n_unique>=kMaxPenaltyTokens)break;
                    dst_ids[n_unique]=tid;
                    dst_cnt[n_unique]=cnt;
                    ++n_unique;
                }
                if(n_unique>0)any_pen=true;
            }
            host_pen_lens[row]=n_unique;
            if(n_unique==0)host_sample_cfgs[row].softcap=30.f;
        }
        check(hipMemcpyAsync(device_sample_cfgs,host_sample_cfgs.data(),nrows*sizeof(gpu::SampleConfig),hipMemcpyHostToDevice,execution_stream));
        check(hipMemcpyAsync(device_pen_lens,host_pen_lens.data(),nrows*sizeof(uint32_t),hipMemcpyHostToDevice,execution_stream));
        if(any_pen){
            check(hipMemcpyAsync(device_pen_ids,host_pen_ids.data(),nrows*kMaxPenaltyTokens*sizeof(uint32_t),hipMemcpyHostToDevice,execution_stream));
            check(hipMemcpyAsync(device_pen_counts,host_pen_counts.data(),nrows*kMaxPenaltyTokens*sizeof(uint32_t),hipMemcpyHostToDevice,execution_stream));
            check(hipMemcpyAsync(device_pen_rp,host_pen_rp.data(),nrows*sizeof(float),hipMemcpyHostToDevice,execution_stream));
            check(hipMemcpyAsync(device_pen_pp,host_pen_pp.data(),nrows*sizeof(float),hipMemcpyHostToDevice,execution_stream));
            check(hipMemcpyAsync(device_pen_fp,host_pen_fp.data(),nrows*sizeof(float),hipMemcpyHostToDevice,execution_stream));
        }
        return true;
    }
    void run_model(uint32_t session,uint32_t token,uint32_t pos,bool compute_logits,
                   std::span<float> raw_logits){
        const DecodeInput input{session,token};
        if(options.fast_attention){
            check(hipMemcpyAsync(batch_tokens,&token,4,hipMemcpyHostToDevice,execution_stream));
            check(hipMemcpyAsync(batch_positions,&pos,4,hipMemcpyHostToDevice,execution_stream));
            // Stack upload values must remain live until their copies complete.
            check(hipStreamSynchronize(execution_stream));
            const auto saved=positions[session];positions[session]=pos;
            try{run_model_plan<true>(std::span(&input,1),pos,compute_logits,0,0,30,false,raw_logits);}catch(...){positions[session]=saved;throw;}
            positions[session]=saved;return;
        }
        run_model_plan<false>(std::span(&input,1),pos,compute_logits,0,0,30,false,raw_logits);
    }
    void run_model_batch(std::span<const DecodeInput> inputs){
        if(!options.decode_graph){run_model_plan<true>(inputs,0,true);return;}
        if(!options.dump_dir.empty())throw std::invalid_argument("graph execution cannot emit intermediate tensor dumps");
        if(!can_capture_decode_graph(int(inputs.size()))){run_model_plan<true>(inputs,0,true);return;}
        uint32_t maximum=0,bucket=256;
        uint64_t signature=inputs.size();
        for(auto input:inputs){maximum=std::max(maximum,positions[input.session]+1);signature=(signature<<3)|(input.session+1);}
        while(bucket<maximum)bucket*=2;
        const uint64_t key=(signature<<33)|(uint64_t(offload.has_any_cold()?1u:0u)<<31)|(uint64_t(bucket)<<3)|(uint64_t(active_dynamic_sampling?1:0)<<2)|uint64_t(gpu::linear_backend());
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
        require_model_healthy();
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
        std::array<std::pair<uint32_t,uint32_t>,4> page_reqs{};
        for(size_t row=0;row<inputs.size();++row)page_reqs[row]={inputs[row].session,starts[row]+1};
        ensure_global_pages_batch(std::span(page_reqs).first(inputs.size()));
        // Allocate host results before enqueuing or invalidating diagnostics.
        std::vector<uint32_t> result(inputs.size());
        std::array<int32_t,4> chosen{};
        valid_logits=false;batch_rows=0;
        std::array<uint32_t,4> row_sessions{};
        for(size_t row=0;row<inputs.size();++row){
            row_sessions[row]=inputs[row].session;
            record_recent_tokens(inputs[row].session,std::span<const uint32_t>(&inputs[row].token,1));
        }
        try {
            OffloadState::WakeGuard mb_guard(offload);
            (void)prepare_sampling_rows(std::span(row_sessions).first(inputs.size()));
            check(hipMemcpyAsync(batch_tokens,tokens.data(),inputs.size()*4,hipMemcpyHostToDevice,execution_stream));
            check(hipMemcpyAsync(batch_positions,starts.data(),inputs.size()*4,hipMemcpyHostToDevice,execution_stream));
            run_model_batch(inputs);
            if(vw.pending_h){
                for(size_t row=0;row<inputs.size();++row){
                    check(hipMemcpyAsync(vw.pending_h+size_t(inputs[row].session)*H,
                                         this->norm+row*H,H*sizeof(float),hipMemcpyDeviceToDevice,execution_stream));
                }
            }
            // The only completion/readback in the production batch path.
            check(hipMemcpyAsync(chosen.data(),next,inputs.size()*4,hipMemcpyDeviceToHost,execution_stream));check(hipStreamSynchronize(execution_stream));
            check_offload_mailbox_timeout();
            for(size_t row=0;row<inputs.size();++row){
                if(chosen[row]<0 || chosen[row]>=int32_t(V))throw std::runtime_error("nonfinite model logits");
                result[row]=uint32_t(chosen[row]);
            }
            for(size_t row=0;row<inputs.size();++row){
                const uint32_t np=starts[row]+1;
                positions[inputs[row].session]=np;
                advance_local_ring_watermark(inputs[row].session,np);
                if(vw.pending_h)pending_h_valid[inputs[row].session]=true;
                swa_backup[inputs[row].session].active=false;
            }
            batch_rows=uint32_t(inputs.size());valid_logits=batch_rows==1;
            return result;
        } catch(...) {
            for(const auto& input:inputs)failed_sessions[input.session]=true;
            (void)hipStreamSynchronize(execution_stream);
            if(dense_stream)(void)hipStreamSynchronize(dense_stream);
            if(wave_stream)(void)hipStreamSynchronize(wave_stream);
            throw;
        }
    }
    size_t prefill_pairs(uint32_t session,std::span<const uint32_t> tokens,std::span<const uint32_t> starts,
                         uint32_t start,std::span<float> raw_logits,bool allow_logits=true){
        struct PairGuard{bool& active; explicit PairGuard(bool& a):active(a){active=true;} ~PairGuard(){active=false;}} pg{pair_lanes_active};
        size_t i=0;
        const size_t chunk=options.prefill_chunk;
        std::array<DecodeInput,2048> rows{};
        for(;i+2*chunk<=tokens.size();i+=2*chunk){
            // Both lanes reuse their own mutable workspaces. Publish the prior
            // pair and status clear before the second lane can start.
            check(hipEventRecord(wave_done,execution_stream));
            check(hipStreamWaitEvent(wave_stream,wave_done,0));
            for(int l=0;l<30;++l)for(int lane=0;lane<2;++lane){
                LaneGuard guard(*this,lane==1);
                const size_t base=i+lane*chunk;
                auto batch=std::span(rows).subspan(lane*chunk,chunk);
                if(!l){
                    for(size_t j=0;j<chunk;++j)batch[j]={session,tokens[base+j]};
                    check(hipMemcpyAsync(pf.tokens,tokens.data()+base,chunk*4,hipMemcpyHostToDevice,execution_stream));
                    check(hipMemcpyAsync(pf.positions,starts.data()+base,chunk*4,hipMemcpyHostToDevice,execution_stream));
                }
                if(lane)check(hipStreamWaitEvent(execution_stream,kv_ready,0));
                const bool want_logits=allow_logits && (base+chunk==tokens.size());
                run_model_plan<true,true>(batch,start+uint32_t(base),want_logits,0,l,l+1,!lane,want_logits?raw_logits:std::span<float>{});
            }
            check(hipEventRecord(wave_done,wave_stream));
            check(hipStreamWaitEvent(execution_stream,wave_done,0));
        }
        return i;
    }
    uint32_t append(uint32_t session,std::span<const uint32_t> tokens,bool use_prefill=false,
                    std::span<float> raw_logits={},const PrefillLogitSink& logit_sink={}){
        require_model_healthy();
        if(!raw_logits.empty() && raw_logits.size()!=V)throw std::invalid_argument("prefill logits must match vocabulary size");
        if((options.decode_graph || options.fast_attention) && !use_prefill && tokens.size()==1){
            const DecodeInput input{session,tokens[0]};return append_batch(std::span(&input,1))[0];
        }
        if(session>=positions.size())throw std::out_of_range("session ID");
        if(failed_sessions[session])throw std::logic_error("session execution failed; reset required");
        const auto start=positions[session];
        validate_request(options.context-start,tokens,0);
        const std::pair<uint32_t,uint32_t> page_req{session,start+uint32_t(tokens.size())};
        ensure_global_pages_batch(std::span(&page_req,1));
        // Host upload storage lives until the final completion. No chunk reuses
        // host position storage while its asynchronous copy may be outstanding.
        std::vector<uint32_t> starts;
        const bool chunked=use_prefill && options.prefill_backend!=PrefillBackend::sequential;
        if(chunked){starts.resize(tokens.size());for(size_t i=0;i<tokens.size();++i)starts[i]=start+uint32_t(i);}
        valid_logits=false;batch_rows=0;
        record_recent_tokens(session,tokens);
        try {
            OffloadState::WakeGuard mb_guard(offload);
            const uint32_t one_session=session;
            (void)prepare_sampling_rows(std::span<const uint32_t>(&one_session,1));
            if(chunked){
                if(wmma_status.p)check(hipMemsetAsync(wmma_status.p,0,4,execution_stream));
                size_t i=0;
                if(!offload.active && !second_lane_checked && tokens.size()>=2*options.prefill_chunk &&
                   can_overlap_chunks(options) && env_flag("G4_SECOND_LANE",true)){
                    second_lane_checked=true;
                    size_t free_now=0,total_now=0;
                    check(hipMemGetInfo(&free_now,&total_now));
                    const uint64_t extra=prefill_lane_bytes(options,true)-256;
                    if(free_now>=plus(extra,options.reserve_bytes)){
                        init_second_lane();
                        plan.workspace_bytes=plus(plan.workspace_bytes,extra);
                    }
                }
                if(wave_stream && tokens.size()>=2*options.prefill_chunk){
                    i=prefill_pairs(session,tokens,starts,start,raw_logits);
                }
                for(;i<tokens.size();){
                    const auto count=std::min<size_t>(options.prefill_chunk,tokens.size()-i);
                    check(hipMemcpyAsync(pf.tokens,tokens.data()+i,count*4,hipMemcpyHostToDevice,execution_stream));
                    check(hipMemcpyAsync(pf.positions,starts.data()+i,count*4,hipMemcpyHostToDevice,execution_stream));
                    std::array<DecodeInput,1024> inputs{};
                    for(size_t row=0;row<count;++row)inputs[row]={session,tokens[i+row]};
                    run_model_plan<true,true>(std::span(inputs).first(count),start+uint32_t(i),i+count==tokens.size(),
                                              0,0,30,false,raw_logits,{},logit_sink);
                    i+=count;
                }
            }else for(size_t i=0;i<tokens.size();++i)
                run_model(session,tokens[i],start+uint32_t(i),i+1==tokens.size(),raw_logits);
            if(vw.pending_h){
                check(hipMemcpyAsync(vw.pending_h+size_t(session)*H,
                                     this->norm,H*sizeof(float),hipMemcpyDeviceToDevice,execution_stream));
            }
            // This single synchronous readback completes all tokens in the chunk.
            int32_t chosen=-1;check(hipMemcpyAsync(&chosen,next,sizeof(chosen),hipMemcpyDeviceToHost,execution_stream));check(hipStreamSynchronize(execution_stream));
            check_offload_mailbox_timeout();
            if(chunked && wmma_status.p){
                uint32_t status=0;check(hipMemcpy(&status,wmma_status.p,4,hipMemcpyDeviceToHost));
                if(status)throw std::runtime_error("WMMA numerical status="+std::to_string(status));
            }
            if(chosen<0 || chosen>=int32_t(V))throw std::runtime_error("nonfinite model logits");
            const uint32_t np=start+uint32_t(tokens.size());
            positions[session]=np;
            advance_local_ring_watermark(session,np);
            if(vw.pending_h)pending_h_valid[session]=true;
            swa_backup[session].active=false;
            valid_logits=true;
            return uint32_t(chosen);
        } catch(...) {
            // A partial ring write can overwrite old KV. Drain before allowing a
            // different session to reuse scratch; reset checks stream health again.
            failed_sessions[session]=true;
            (void)hipStreamSynchronize(execution_stream);
            if(dense_stream)(void)hipStreamSynchronize(dense_stream);
            if(wave_stream)(void)hipStreamSynchronize(wave_stream);
            throw;
        }
    }
    // Atomic layer-by-layer execution for an image span whose length L exceeds
    // the direct single-chunk limit (e.g. 560 or 1120 soft tokens, small
    // prefill_chunk, or sequential backend). Computes ALL L tokens' K/V in each
    // local layer into mm_staging BEFORE running local bidirectional attention
    // over [history ring] + [staged image], then commits the staged image K/V
    // into the local ring buffer so older sliding-window keys are never overwritten.
    void run_atomic_image_span(uint32_t session,uint32_t abs_start,std::span<const uint32_t> span_tokens,
                               uint32_t img_rel_off,const ImageEmbeddingSpan& span,const uint32_t* host_positions,
                               bool compute_logits,std::span<float> raw_logits){
        const uint32_t L=uint32_t(span_tokens.size());
        ensure_mm_staging(L);
        const auto kv_k_fmt=options.effective_kv_k_format();
        const auto kv_v_fmt=options.effective_kv_v_format();
        const bool pure_f16_kv=(kv_k_fmt==KvFormat::f16 && kv_v_fmt==KvFormat::f16);
        const bool pure_f32_kv=(kv_k_fmt==KvFormat::f32 && kv_v_fmt==KvFormat::f32);
        const bool custom_kv=(!pure_f16_kv && !pure_f32_kv);
        const bool use_pf=(options.prefill_backend!=PrefillBackend::sequential);
        const bool ordered_prefill=use_pf && options.prefill_backend==PrefillBackend::rocblas &&
            pure_f16_kv && !options.fast_attention;
        const bool fp16_accel_prefill=use_pf && pure_f16_kv && fp16_prefill_fast_wmma==0 &&
            (options.prefill_backend==PrefillBackend::wmma || options.prefill_backend==PrefillBackend::ggml ||
             (options.prefill_backend==PrefillBackend::rocblas && options.fast_attention));
        const bool ordered=ordered_prefill || fp16_accel_prefill || (!use_pf && pure_f16_kv &&
            !options.fast_attention && gpu::linear_backend()==gpu::LinearBackend::reference);

        const uint64_t x_b=aligned(times(times(uint64_t(L),uint64_t(H)),4ull));
        const uint64_t k_b=aligned(times(uint64_t(L),kv_token_bytes(kv_k_fmt,8u,256u)));
        const uint64_t v_b=aligned(times(uint64_t(L),kv_token_bytes(kv_v_fmt,8u,256u)));
        const uint64_t pos_b=aligned(times(uint64_t(L),4ull));
        auto* stage_base=static_cast<std::byte*>(mm_staging.p);
        float* x_stage=reinterpret_cast<float*>(stage_base);
        void* k_stage=stage_base+x_b;
        void* v_stage=stage_base+x_b+k_b;
        uint32_t* pos_stage=reinterpret_cast<uint32_t*>(stage_base+x_b+k_b+v_b);
        uint32_t* tok_stage=reinterpret_cast<uint32_t*>(stage_base+x_b+k_b+v_b+pos_b);

        const uint32_t img_len=span.token_count;
        const uint32_t img_abs_begin=abs_start+img_rel_off;
        const uint32_t img_abs_end=img_abs_begin+img_len;

        // Embed leading/trailing text rows with Q4 embed_tokens * sqrt(H); copy
        // projected vision embeddings directly into [img_rel_off, img_rel_off + img_len).
        if(img_rel_off>0 || img_rel_off+img_len<L){
            check(hipMemcpyAsync(tok_stage,span_tokens.data(),size_t(L)*sizeof(uint32_t),hipMemcpyHostToDevice,execution_stream));
            auto embed_text_range=[&](uint32_t rel_begin,uint32_t rel_count){
                if(rel_count==0)return;
                if(use_pf){
                    for(uint32_t off=0;off<rel_count;){
                        const uint32_t c=std::min<uint32_t>(options.prefill_chunk,rel_count-off);
                        float* dst=x_stage+size_t(rel_begin+off)*H;
                        gpu::embedding_batch_q4(embedding,tok_stage+rel_begin+off,dst,V,H,int(c),execution_stream);
                        gpu::scale(dst,std::sqrt(float(H)),dst,size_t(c)*H,execution_stream);
                        off+=c;
                    }
                }else{
                    for(uint32_t off=0;off<rel_count;++off){
                        float* dst=x_stage+size_t(rel_begin+off)*H;
                        gpu::embedding_q4(embedding,dst,V,H,span_tokens[rel_begin+off],execution_stream);
                        gpu::scale(dst,std::sqrt(float(H)),dst,H,execution_stream);
                    }
                }
            };
            embed_text_range(0,img_rel_off);
            embed_text_range(img_rel_off+img_len,L-(img_rel_off+img_len));
        }
        if(span.host_embeddings)
            check(hipMemcpyAsync(x_stage+size_t(img_rel_off)*H,span.host_embeddings,size_t(img_len)*H*sizeof(float),hipMemcpyHostToDevice,execution_stream));
        else
            check(hipMemcpyAsync(x_stage+size_t(img_rel_off)*H,span.device_embeddings,size_t(img_len)*H*sizeof(float),hipMemcpyDeviceToDevice,execution_stream));
        // Hoist host position H2D upload ONCE outside the 30-layer loop.
        check(hipMemcpyAsync(pos_stage,host_positions,size_t(L)*sizeof(uint32_t),hipMemcpyHostToDevice,execution_stream));

        const uint32_t pf_cap=use_pf ? (ordered ? std::min(options.prefill_chunk,options.context) : pf.row_capacity) : 1u;
        const uint32_t step_proj=use_pf ? std::min<uint32_t>(L,pf_cap) : 1u;
        const bool single_batch=use_pf && (L<=step_proj);
        const bool precomputed_rope=use_pf && (L<=pf_cap);
        const bool carry_norm=single_batch && !ordered && options.dump_dir.empty();

        float* norm_buf=use_pf?pf.norm:this->norm;
        float* q_buf=use_pf?pf.q:this->q;
        float* k_buf=use_pf?pf.k:this->k;
        float* v_buf=use_pf?pf.v:this->v;
        float* att_buf=use_pf?pf.att:this->att;
        float* tmp_buf=use_pf?pf.tmp:this->tmp;
        float* dense_buf=use_pf?pf.dense:this->dense;
        float* gate_buf=use_pf?pf.gate:this->gate;
        float* up_buf=use_pf?pf.up:this->up;
        float* router_buf=use_pf?pf.router:this->router;
        float* route_w_buf=use_pf?pf.route_weights:this->route_weights;
        float* exgu_buf=use_pf?pf.exgu:this->exgu;
        float* exact_buf=use_pf?pf.exact:this->exact;
        float* moe_buf=use_pf?pf.moe:this->moe;
        int32_t* ids_buf=use_pf?pf.ids:this->ids;
        float* rope_table=use_pf?pf.rope_table:decode_rope_table;
        void* attn_ws=use_pf?pf.attention:attention_work;
        const size_t attn_ws_bytes=use_pf?pf.attention_bytes:attention_bytes;

        auto prepare_rope_chunked=[&](const uint32_t* pos_ptr,int count,float* table_ptr){
            for(int off=0;off<count;off+=1024)
                gpu::prepare_rope_tables(pos_ptr+off,std::min(1024,count-off),table_ptr+size_t(off)*768,rope_factors,execution_stream);
        };
        auto qk_rope_chunked=[&](float* q_ptr,float* k_ptr,int count,int qh,int kh,int dim,const float* rope_ptr){
            for(int off=0;off<count;off+=1024)
                gpu::fast_qk_rope(q_ptr+size_t(off)*qh*dim,k_ptr+size_t(off)*kh*dim,std::min(1024,count-off),
                    qh,kh,dim,rope_ptr+size_t(off)*768,execution_stream);
        };
        auto key_rope_chunked=[&](float* k_ptr,int count,int heads,int dim,const float* rope_ptr){
            for(int off=0;off<count;off+=1024)
                gpu::prefill_key_rope(k_ptr+size_t(off)*heads*dim,std::min(1024,count-off),
                    heads,dim,rope_ptr+size_t(off)*768,execution_stream);
        };
        if(precomputed_rope){
            prepare_rope_chunked(pos_stage,int(L),rope_table);
        }

        auto normalize=[&](const float* in,const float* weight,float* out,int tokens,int heads=1,int width=H){
            if(ordered || (use_pf && options.kv_format==KvFormat::f16 && fp16_prefill_fast_wmma==2))
                gpu::reference_fp16::rms(in,weight,out,tokens,heads,width,execution_stream);
            else norm_to(in,weight,out,tokens*heads,width);
        };
        auto project=[&](const void* w,const float* in,float* out,int rows,int cols,int n){
            if(ordered){
                if(use_pf){
#ifdef G4_HAS_GGML_PREFILL
                    if(options.prefill_backend==PrefillBackend::ggml){
                        ggml_prefill->project_ordered(w,in,out,n,rows,cols,nullptr,1,false,
                            static_cast<uint32_t*>(wmma_status.p),execution_stream);
                        return;
                    }
#endif
                    if(blas){
                        blas->enqueue_ordered(w,in,out,n,rows,cols,execution_stream,
                            wmma_status.p ? static_cast<uint32_t*>(wmma_status.p) : nullptr);
                        return;
                    }
                }
                gpu::reference_fp16::project(w,in,out,rows,cols,n,execution_stream);
                return;
            }
            if(use_pf){
#ifdef G4_HAS_GGML_PREFILL
                if(options.prefill_backend==PrefillBackend::ggml){
                    ggml_prefill->project(w,in,out,n,rows,cols,nullptr,1,false,options.prefill_passes,
                        static_cast<uint32_t*>(wmma_status.p),execution_stream);
                    return;
                }
#endif
                if(options.prefill_backend==PrefillBackend::wmma){
                    if(n==1 && fp16_prefill_fast_wmma>0){
                        gpu::q4_matvec(w,in,out,rows,cols,execution_stream);
                        return;
                    }
                    if(n>512 && blas->try_enqueue_half_batch(w,in,out,n,rows,cols,
                        static_cast<uint32_t*>(wmma_status.p),execution_stream))
                        return;
                    for(int begin=0;begin<n;begin+=512)
                        blas->enqueue_half(w,in+size_t(begin)*cols,out+size_t(begin)*rows,std::min(512,n-begin),
                            rows,cols,static_cast<uint32_t*>(wmma_status.p),execution_stream);
                }else blas->enqueue(w,in,out,n,rows,cols,execution_stream);
            }else{
                gpu::q4_matvec(w,in,out,rows,cols,execution_stream);
            }
        };
        const bool aggregate=use_pf && !ordered && options.prefill_backend==PrefillBackend::wmma;
        auto pair_project=[&](const void* w0,const void* w1,float* y,int width,int n){
            const auto stride=size_t(pf.row_capacity)*width;
            return aggregate && blas->try_enqueue_half_pair(w0,w1,norm_buf,y,stride,n,width,H,
                static_cast<uint32_t*>(wmma_status.p),execution_stream);
        };
#ifdef G4_HAS_GGML_PREFILL
        const bool shared_dense=use_pf && options.prefill_backend==PrefillBackend::ggml;
        auto project_shared=[&](const gpu::GgmlDenseProjection* projections,int count,int n){
            if(ordered)
                ggml_prefill->project_shared_ordered(projections,count,norm_buf,n,H,
                                                     static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else
                ggml_prefill->project_shared(projections,count,norm_buf,n,H,options.prefill_passes,
                                             static_cast<uint32_t*>(wmma_status.p),execution_stream);
        };
#endif

        const uint32_t local_cap=local_capacity(options);
        const uint32_t abs_end=abs_start+L;
        // First-turn zero triple-KV-copy: when abs_end <= local_cap, every position in
        // [0, abs_end) maps injectively to slot `pos` in the local ring with zero wrap-around,
        // so no older sliding-window keys can be overwritten. Write K/V directly to ck/cv,
        // run BlasLocalAttention directly, and skip kv_commit_staged_to_cache across all 25 local layers.
        const bool direct_local_kv=(abs_end<=local_cap);

        auto rope_for_sub=[&](uint32_t sub_b,int c) -> const float* {
            if(precomputed_rope)return rope_table+size_t(sub_b)*768;
            prepare_rope_chunked(pos_stage+sub_b,c,rope_table);
            return rope_table;
        };

        auto store_global_kv=[&](int l,void* ck,void* cv,uint32_t sub_pos,int c,bool paged_global){
            for(int ab=0;ab<c;ab+=512){
                const int ac=std::min(512,c-ab);
                const size_t kvo=size_t(ab)*2*512;
                if(paged_global){
                    const int32_t* pt_sess=d_page_table+size_t(session)*max_logical_pages;
                    gpu::kv_store_prefill_quant(k_buf+kvo,v_buf+kvo,ck,cv,kv_k_fmt,kv_v_fmt,
                        2,512,sub_pos+uint32_t(ab),ac,global_pool_tokens,false,execution_stream,pt_sess);
                }else if(custom_kv){
                    gpu::kv_store_prefill_quant(k_buf+kvo,v_buf+kvo,ck,cv,kv_k_fmt,kv_v_fmt,
                        2,512,sub_pos+uint32_t(ab),ac,options.context,false,execution_stream);
                }else if(pure_f32_kv){
                    gpu::kv_copy_prefill(k_buf+kvo,v_buf+kvo,static_cast<float*>(ck),static_cast<float*>(cv),
                        2,512,512,sub_pos+uint32_t(ab),ac,options.context,false,execution_stream);
                }else{
                    gpu::kv_copy_prefill(k_buf+kvo,v_buf+kvo,static_cast<__half*>(ck),static_cast<__half*>(cv),
                        2,512,512,sub_pos+uint32_t(ab),ac,options.context,false,execution_stream);
                }
            }
            if(!options.dump_dir.empty()){
                const auto suffix="_layer_"+std::to_string(l)+".f32";
                for(int row=0;row<c;++row){
                    const auto position=sub_pos+uint32_t(row);
                    dump(position,"key"+suffix,k_buf+size_t(row)*2*512,2*512);
                    dump(position,"value"+suffix,v_buf+size_t(row)*2*512,2*512);
                    dump_fp16_cache(position,l,ck,cv,cache_row(session,position,true),2*512);
                }
            }
        };

        auto run_global_attn=[&](void* ck,void* cv,uint32_t sub_b,uint32_t sub_pos,int c,bool paged_global){
            const int heads=2, dim=512;
            if(use_pf){
                for(int ab=0;ab<c;ab+=512){
                    const int ac=std::min(512,c-ab);
                    const uint32_t ap=sub_pos+uint32_t(ab);
                    const size_t qo=size_t(ab)*16*dim;
                    const uint32_t* pos_sub=pos_stage+sub_b+uint32_t(ab);
                    const auto a=prefill_attention(options,true,ap,uint32_t(ac));
                    gpu::FastAttention fa;fa.query_heads=16;fa.kv_heads=heads;fa.key_dim=fa.value_dim=dim;
                    fa.queries=ac;fa.capacity=a.capacity;fa.position_upper_bound=a.kv_end;fa.window=0;fa.ring=false;
                    if(paged_global){
                        const int32_t* pt_sess=d_page_table+size_t(session)*max_logical_pages;
                        auto a_paged=a;a_paged.capacity=global_pool_tokens;
                        if(tiled_prefill){
                            if(custom_kv)tiled_prefill->enqueue_quant(q_buf+qo,ck,cv,kv_k_fmt,kv_v_fmt,att_buf+qo,a_paged,pt_sess);
                            else if(pure_f32_kv)tiled_prefill->enqueue(q_buf+qo,static_cast<const float*>(ck),static_cast<const float*>(cv),att_buf+qo,a_paged,pt_sess);
                            else tiled_prefill->enqueue(q_buf+qo,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att_buf+qo,a_paged,pt_sess);
                        }else{
                            gpu::DecodeAttnQuantParams dp{};
                            dp.batch=1;dp.query_heads=16;dp.kv_heads=heads;dp.head_dim=dim;
                            dp.capacity=options.context;dp.window=0;dp.ring=false;
                            dp.splits=std::max(options.global_attention_splits,decode_attn_cfg.global_wave_splits);
                            dp.k_fmt=kv_k_fmt;dp.v_fmt=kv_v_fmt;
                            dp.page_table=d_page_table;dp.page_table_stride=max_logical_pages;
                            dp.sessions[0]=session;
                            for(int qi=0;qi<ac;++qi){
                                dp.position_upper_bound=ap+uint32_t(qi)+1;
                                gpu::decode_attention_quant(q_buf+qo+size_t(qi)*16*dim,ck,cv,
                                    pos_sub+qi,att_buf+qo+size_t(qi)*16*dim,attn_ws,attn_ws_bytes,dp,execution_stream);
                            }
                        }
                    }else if(custom_kv){
                        if(tiled_prefill)tiled_prefill->enqueue_quant(q_buf+qo,ck,cv,kv_k_fmt,kv_v_fmt,att_buf+qo,a);
                        else{
                            gpu::DecodeAttnQuantParams dp{};
                            dp.batch=1;dp.query_heads=16;dp.kv_heads=heads;dp.head_dim=dim;
                            dp.capacity=a.capacity;dp.window=0;dp.ring=false;
                            dp.splits=std::max(options.global_attention_splits,decode_attn_cfg.global_wave_splits);
                            dp.k_fmt=kv_k_fmt;dp.v_fmt=kv_v_fmt;
                            for(int qi=0;qi<ac;++qi){
                                dp.position_upper_bound=ap+uint32_t(qi)+1;
                                gpu::decode_attention_quant(q_buf+qo+size_t(qi)*16*dim,ck,cv,
                                    pos_sub+qi,att_buf+qo+size_t(qi)*16*dim,attn_ws,attn_ws_bytes,dp,execution_stream);
                            }
                        }
                    }else if(pure_f32_kv){
                        if(tiled_prefill)tiled_prefill->enqueue(q_buf+qo,static_cast<const float*>(ck),static_cast<const float*>(cv),att_buf+qo,a);
                        else if(options.fast_attention)gpu::fast_attention(q_buf+qo,static_cast<const float*>(ck),static_cast<const float*>(cv),pos_sub,att_buf+qo,attn_ws,attn_ws_bytes,fa,execution_stream);
                        else gpu::attention_prefill(q_buf+qo,static_cast<const float*>(ck),static_cast<const float*>(cv),att_buf+qo,attn_ws,attn_ws_bytes,a,execution_stream);
                    }else{
                        if(ordered_prefill){
                            gpu::Attention row;
                            row.query_heads=16;row.kv_heads=heads;row.key_dim=row.value_dim=dim;
                            row.capacity=a.capacity;row.ring=false;row.window=0;
                            for(int qi=0;qi<ac;++qi){
                                row.query_position=ap+uint32_t(qi);row.kv_end=row.query_position+1;
                                gpu::reference_fp16::attention(q_buf+qo+size_t(qi)*16*dim,static_cast<const __half*>(ck),
                                    static_cast<const __half*>(cv),att_buf+qo+size_t(qi)*16*dim,row,
                                    static_cast<float*>(attn_ws),attn_ws_bytes,execution_stream);
                            }
                        }else if(tiled_prefill)tiled_prefill->enqueue(q_buf+qo,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att_buf+qo,a);
                        else if(options.fast_attention)gpu::fast_attention(q_buf+qo,static_cast<const __half*>(ck),static_cast<const __half*>(cv),pos_sub,att_buf+qo,attn_ws,attn_ws_bytes,fa,execution_stream);
                        else gpu::attention_prefill(q_buf+qo,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att_buf+qo,attn_ws,attn_ws_bytes,a,execution_stream);
                    }
                }
            }else{
                // Sequential backend (c == 1) global causal attention.
                const uint32_t* pos_sub=pos_stage+sub_b;
                gpu::Attention da;da.query_heads=16;da.kv_heads=heads;da.key_dim=da.value_dim=dim;
                da.query_position=sub_pos;da.kv_begin=0;da.kv_end=sub_pos+1;da.capacity=options.context;da.window=0;da.ring=false;
                gpu::FastAttention fa;fa.query_heads=16;fa.kv_heads=heads;fa.key_dim=fa.value_dim=dim;
                fa.queries=1;fa.capacity=options.context;fa.position_upper_bound=sub_pos+1;fa.window=0;fa.ring=false;
                fa.splits=options.global_attention_splits;
                if(paged_global){
                    if(pure_f16_kv && options.fast_attention){
                        fa.page_table=d_page_table;fa.page_table_stride=max_logical_pages;fa.page_sessions[0]=session;
                        decode_attention_f16(q_buf,static_cast<const __half*>(ck),static_cast<const __half*>(cv),
                            pos_sub,att_buf,attn_ws,attn_ws_bytes,fa,static_cast<uint32_t*>(decode_counters.p),decode_attn_cfg,execution_stream);
                    }else{
                        gpu::DecodeAttnQuantParams dp{};
                        dp.batch=1;dp.query_heads=16;dp.kv_heads=heads;dp.head_dim=dim;
                        dp.capacity=options.context;dp.window=0;dp.ring=false;dp.position_upper_bound=sub_pos+1;
                        dp.splits=std::max(options.global_attention_splits,decode_attn_cfg.global_wave_splits);
                        dp.k_fmt=kv_k_fmt;dp.v_fmt=kv_v_fmt;
                        dp.page_table=d_page_table;dp.page_table_stride=max_logical_pages;dp.sessions[0]=session;
                        gpu::decode_attention_quant(q_buf,ck,cv,pos_sub,att_buf,attn_ws,attn_ws_bytes,dp,execution_stream);
                    }
                }else if(custom_kv){
                    gpu::DecodeAttnQuantParams dp{};
                    dp.batch=1;dp.query_heads=16;dp.kv_heads=heads;dp.head_dim=dim;
                    dp.capacity=options.context;dp.window=0;dp.ring=false;dp.position_upper_bound=sub_pos+1;
                    dp.splits=std::max(options.global_attention_splits,decode_attn_cfg.global_wave_splits);
                    dp.k_fmt=kv_k_fmt;dp.v_fmt=kv_v_fmt;
                    gpu::decode_attention_quant(q_buf,ck,cv,pos_sub,att_buf,attn_ws,attn_ws_bytes,dp,execution_stream);
                }else if(pure_f32_kv){
                    if(options.fast_attention)gpu::fast_attention(q_buf,static_cast<const float*>(ck),static_cast<const float*>(cv),pos_sub,att_buf,attn_ws,attn_ws_bytes,fa,execution_stream);
                    else gpu::attention_decode(q_buf,static_cast<const float*>(ck),static_cast<const float*>(cv),att_buf,attn_ws,attn_ws_bytes,da,execution_stream);
                }else{
                    if(options.fast_attention)decode_attention_f16(q_buf,static_cast<const __half*>(ck),static_cast<const __half*>(cv),pos_sub,att_buf,attn_ws,attn_ws_bytes,fa,static_cast<uint32_t*>(decode_counters.p),decode_attn_cfg,execution_stream);
                    else if(ordered)gpu::reference_fp16::attention(q_buf,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att_buf,da,static_cast<float*>(attn_ws),attn_ws_bytes,execution_stream);
                    else gpu::attention_decode(q_buf,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att_buf,attn_ws,attn_ws_bytes,da,execution_stream);
                }
            }
        };

        auto run_local_bidir_attn=[&](void* ck,void* cv,uint32_t sub_pos,int c){
            const int max_sub=use_pf ? int(std::min({options.context,options.prefill_chunk,512u})) : 512;
            const bool local_wmma_ready=use_pf && tiled_prefill && !ordered_prefill && !pure_f32_kv &&
                fp16_prefill_fast_wmma>0 && fast_wmma_online_attn &&
                tiled_prefill->local_wmma_ready();
            for(int ab=0;ab<c;ab+=max_sub){
                const int ac=std::min(max_sub,c-ab);
                const uint32_t ap=sub_pos+uint32_t(ab);
                const size_t qo=size_t(ab)*16*256;
                const bool overlaps_bidir=(ap<img_abs_end) && (ap+uint32_t(ac)>img_abs_begin);
                const uint32_t sub_kv_end=overlaps_bidir ? std::max(ap+uint32_t(ac),img_abs_end) : (ap+uint32_t(ac));
                const uint32_t first=local_attention_begin(ap);
                const bool can_tiled=use_pf && tiled_prefill && !ordered_prefill &&
                    (local_wmma_ready || (sub_kv_end-first<=kLocalAttentionWindow+uint32_t(max_sub)-1u));
                if(can_tiled){
                    auto a=prefill_attention(options,false,ap,uint32_t(ac));
                    a.kv_end=sub_kv_end;
                    if(!direct_local_kv){
                        a.stage_k=k_stage;
                        a.stage_v=v_stage;
                        a.stage_begin=abs_start;
                        a.stage_count=L;
                    }
                    if(overlaps_bidir){
                        a.bidir_begin=img_abs_begin;
                        a.bidir_end=img_abs_end;
                        a.bidir_span_count=1;
                        a.bidir_spans[0]={img_abs_begin,img_abs_end};
                    }
                    if(custom_kv)tiled_prefill->enqueue_quant(q_buf+qo,ck,cv,kv_k_fmt,kv_v_fmt,att_buf+qo,a);
                    else if(pure_f32_kv)tiled_prefill->enqueue(q_buf+qo,static_cast<const float*>(ck),static_cast<const float*>(cv),att_buf+qo,a);
                    else tiled_prefill->enqueue(q_buf+qo,static_cast<const __half*>(ck),static_cast<const __half*>(cv),att_buf+qo,a);
                    continue;
                }
                gpu::LocalBidirAttention lba{};
                lba.start_position=ap;
                lba.N=ac;
                lba.kv_begin=first;
                lba.kv_end=sub_kv_end;
                lba.hist_capacity=local_cap;
                lba.hist_ring=true;
                if(!direct_local_kv){
                    lba.stage_begin=abs_start;
                    lba.stage_count=L;
                }
                lba.window=kLocalAttentionWindow;
                if(overlaps_bidir){
                    lba.bidir_begin=img_abs_begin;
                    lba.bidir_end=img_abs_end;
                    lba.bidir_span_count=1;
                    lba.bidir_spans[0]={img_abs_begin,img_abs_end};
                }
                lba.k_fmt=kv_k_fmt;
                lba.v_fmt=kv_v_fmt;
                gpu::attention_prefill_local_bidir(
                    q_buf+qo,ck,cv,direct_local_kv?nullptr:k_stage,direct_local_kv?nullptr:v_stage,
                    att_buf+qo,attn_ws,attn_ws_bytes,lba,execution_stream);
            }
        };

        auto run_post_attn_ffn_moe=[&](int l,const LayerWeights& lw,int dim,float* x_sub,uint32_t sub_pos,int c,bool emit_next_norm){
            // AttnOut + Post-Attn Norm + Dense FFN + Router + MoE + Finish -> updates x_sub in-place.
            project(lw.attn_output_weight,att_buf,tmp_buf,H,16*dim,c);
            if(ordered){
                normalize(tmp_buf,static_cast<const float*>(lw.post_attention_norm_weight),tmp_buf,c);
                gpu::add(x_sub,tmp_buf,x_sub,size_t(c)*H,execution_stream);
                normalize(x_sub,static_cast<const float*>(lw.ffn_norm_weight),norm_buf,c);
                normalize(x_sub,static_cast<const float*>(lw.pre_ffw_norm_2_weight),tmp_buf,c);
                normalize(x_sub,nullptr,att_buf,c);
                gpu::reference_fp16::scale_mul_rows(att_buf,1.f/std::sqrt(float(H)),
                    static_cast<const float*>(lw.ffn_gate_inp_scale),c,H,execution_stream);
            }else{
                for(int off=0;off<c;off+=1024){
                    const int ch=std::min(1024,c-off);
                    gpu::fast_post_attention_norm_three_candidate(
                        tmp_buf+size_t(off)*H,x_sub+size_t(off)*H,
                        static_cast<const float*>(lw.post_attention_norm_weight),
                        static_cast<const float*>(lw.ffn_norm_weight),
                        static_cast<const float*>(lw.pre_ffw_norm_2_weight),
                        static_cast<const float*>(lw.ffn_gate_inp_scale),
                        x_sub+size_t(off)*H,norm_buf+size_t(off)*H,tmp_buf+size_t(off)*H,att_buf+size_t(off)*H,
                        ch,1e-6f,1/std::sqrt(float(H)),1,execution_stream);
                }
            }

            const bool parallel_prefill_dense=use_pf && !ordered && prefill_parallel_dense &&
                dense_stream && dense_blas && c>=16 && options.dump_dir.empty();
            if(parallel_prefill_dense){
                check(hipEventRecord(dense_ready,execution_stream));check(hipStreamWaitEvent(dense_stream,dense_ready,0));
                const auto dstride=size_t(pf.row_capacity)*2112;
                auto dproj=[&](const void* w,const float* in,float* out,int rows,int cols){
                    if(c>512 && dense_blas->try_enqueue_half_batch(w,in,out,c,rows,cols,
                        static_cast<uint32_t*>(wmma_status.p),dense_stream))return;
                    for(int begin=0;begin<c;begin+=512)
                        dense_blas->enqueue_half(w,in+size_t(begin)*cols,out+size_t(begin)*rows,std::min(512,c-begin),
                            rows,cols,static_cast<uint32_t*>(wmma_status.p),dense_stream);
                };
                if(!dense_blas->try_enqueue_half_pair(lw.ffn_gate_weight,lw.ffn_up_weight,norm_buf,dense_pf_gate,dstride,c,2112,H,
                    static_cast<uint32_t*>(wmma_status.p),dense_stream)){
                    dproj(lw.ffn_gate_weight,norm_buf,dense_pf_gate,2112,H);
                    dproj(lw.ffn_up_weight,norm_buf,dense_pf_up,2112,H);
                }
                gpu::gelu_gate(dense_pf_gate,dense_pf_up,dense_pf_gate,size_t(c)*2112,dense_stream);
                dproj(lw.ffn_down_weight,dense_pf_gate,dense_buf,H,2112);
                check(hipEventRecord(dense_done,dense_stream));
            }else{
#ifdef G4_HAS_GGML_PREFILL
                if(shared_dense){
                    const gpu::GgmlDenseProjection p[]={{lw.ffn_gate_weight,gate_buf,2112},{lw.ffn_up_weight,up_buf,2112}};
                    project_shared(p,2,c);
                }else
#endif
                if(!pair_project(lw.ffn_gate_weight,lw.ffn_up_weight,gate_buf,2112,c)){
                    project(lw.ffn_gate_weight,norm_buf,gate_buf,2112,H,c);
                    project(lw.ffn_up_weight,norm_buf,up_buf,2112,H,c);
                }
                if(ordered)gpu::reference_fp16::activation(gate_buf,up_buf,gate_buf,c,2112,2112,execution_stream);
                else gpu::gelu_gate(gate_buf,up_buf,gate_buf,size_t(c)*2112,execution_stream);
                project(lw.ffn_down_weight,gate_buf,dense_buf,H,2112,c);
            }

            const bool fused_finish=!ordered && options.dump_dir.empty();
            if(!fused_finish)normalize(dense_buf,static_cast<const float*>(lw.post_ffw_norm_1_weight),dense_buf,c);
            if(ordered){
                gpu::reference_fp16::router(static_cast<const float*>(lw.ffn_gate_inp_weight),
                    att_buf,router_buf,ids_buf,route_w_buf,c,execution_stream);
            }else if(use_pf){
                for(int off=0;off<c;off+=1024){
                    const int ch=std::min(1024,c-off);
                    gpu::f32_matvec_batch(static_cast<const float*>(lw.ffn_gate_inp_weight),
                        att_buf+size_t(off)*H,router_buf+size_t(off)*128,128,H,ch,execution_stream);
                    gpu::top8_batch_fast(router_buf+size_t(off)*128,128,
                        ids_buf+size_t(off)*8,route_w_buf+size_t(off)*8,ch,execution_stream);
                }
            }else{
                gpu::f32_matvec(static_cast<const float*>(lw.ffn_gate_inp_weight),att_buf,router_buf,128,H,execution_stream);
                gpu::top8_fast(router_buf,128,ids_buf,route_w_buf,execution_stream);
            }
            if(!options.dump_dir.empty()){
                const auto suffix="_layer_"+std::to_string(l);
                for(int row=0;row<c;++row){
                    dump(sub_pos+uint32_t(row),"router_logits"+suffix+".f32",router_buf+size_t(row)*128,128);
                    dump(sub_pos+uint32_t(row),"router_ids"+suffix+".i32",ids_buf+size_t(row)*8,8);
                    dump(sub_pos+uint32_t(row),"router_weights"+suffix+".f32",route_w_buf+size_t(row)*8,8);
                }
            }

            const bool grouped=use_pf && options.prefill_backend==PrefillBackend::wmma;
            const bool moe_skip_lo=fp16_prefill_fast_wmma>0 && (fast_wmma_skip_lo&2)!=0;
            const bool allow_fp16_round=fp16_prefill_fast_wmma>0;
            const size_t frag_need=(c>1024)
                ? gpu::q4_wmma_routed_fragment_bytes_large(704,true,{c,128,8})
                : gpu::q4_wmma_routed_fragment_bytes(704,true,{c,128,8});
            const bool fragments=grouped && wmma_route_bytes>=frag_need &&
                (c>=257 || (fp16_prefill_fast_wmma>0 && c>=1));
            const bool offload_wmma_path=offload.active && fragments && !ordered && options.dump_dir.empty() &&
                (c>=16 || !offload.has_any_cold()) && pf.wmma_routes!=nullptr && offload.d_stage_gu[0]!=nullptr;
            const bool fused_moe_gelu=offload.active?offload_wmma_path:(fragments && !ordered && options.dump_dir.empty());
            float* exdown_buf=use_pf?(fused_moe_gelu?pf.exdown_fused:pf.exdown_unfused):this->exdown;
            const bool ggml_grouped=use_pf && options.prefill_backend==PrefillBackend::ggml;
            const bool wmma_ordered_experts=!offload.active && ordered && grouped && pf.wmma_routes &&
                wmma_route_bytes>=gpu::reference_fp16::experts_route_workspace_bytes(c);
            const bool ggml_reduce=!offload.active && ggml_grouped && fused_finish && options.prefill_passes==3;
            const bool ggml_reduce_ordered=!offload.active && ordered && ggml_grouped && options.dump_dir.empty();

            if(offload.active){
                run_offloaded_moe(l,lw,c,tmp_buf,ids_buf,exgu_buf,exact_buf,exdown_buf,
                                  offload_wmma_path,moe_skip_lo,allow_fp16_round);
            }else{
            if(wmma_ordered_experts){
                gpu::reference_fp16::experts_build_routes(ids_buf,pf.wmma_routes,wmma_route_bytes,c,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
                gpu::reference_fp16::experts_grouped(lw.ffn_gate_up_exps_weight,tmp_buf,exgu_buf,1408,H,c,false,
                    pf.wmma_routes,wmma_route_bytes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
            }
#ifdef G4_HAS_GGML_PREFILL
            else if(ordered && ggml_grouped)
                ggml_prefill->project_ordered(lw.ffn_gate_up_exps_weight,tmp_buf,exgu_buf,c,1408,H,ids_buf,128,false,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(ordered)gpu::reference_fp16::experts(lw.ffn_gate_up_exps_weight,tmp_buf,ids_buf,exgu_buf,1408,H,c,false,execution_stream);
#ifdef G4_HAS_GGML_PREFILL
            else if(ggml_grouped)ggml_prefill->project(lw.ffn_gate_up_exps_weight,tmp_buf,exgu_buf,c,1408,H,ids_buf,128,false,options.prefill_passes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(fragments){
                if(c>1024)gpu::q4_wmma_grouped_fragments_large(lw.ffn_gate_up_exps_weight,tmp_buf,exgu_buf,1408,H,false,
                    ids_buf,pf.wmma_routes,wmma_route_bytes,{c,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream,
                    moe_skip_lo,false,allow_fp16_round);
                else gpu::q4_wmma_grouped_fragments(lw.ffn_gate_up_exps_weight,tmp_buf,exgu_buf,1408,H,false,
                    ids_buf,pf.wmma_routes,wmma_route_bytes,{c,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream,
                    moe_skip_lo,false,allow_fp16_round);
            }else if(grouped){
                gpu::q4_wmma_build_routes(ids_buf,pf.wmma_routes,wmma_route_bytes,{c,128,8},execution_stream);
                gpu::q4_wmma_grouped_exact_cached_routes(lw.ffn_gate_up_exps_weight,tmp_buf,exgu_buf,1408,H,false,
                    pf.wmma_routes,wmma_route_bytes,{c,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream);
            }else if(use_pf)gpu::expert_batch_q4(lw.ffn_gate_up_exps_weight,tmp_buf,ids_buf,exgu_buf,128,1408,H,c,false,execution_stream);
            else gpu::expert_q4(lw.ffn_gate_up_exps_weight,tmp_buf,ids_buf,exgu_buf,128,8,1408,H,false,execution_stream);

            if(ordered)gpu::reference_fp16::activation(exgu_buf,exgu_buf+704,exact_buf,c*8,704,1408,execution_stream);
            else if(fused_moe_gelu){}
            else if(use_pf){
                for(int off=0;off<c;off+=1024){
                    const int ch=std::min(1024,c-off);
                    gpu::gelu_expert(exgu_buf+size_t(off)*8*1408,exact_buf+size_t(off)*8*704,ch,704,execution_stream);
                }
            }else for(int e=0;e<8;++e)gpu::gelu_gate(exgu_buf+e*1408,exgu_buf+e*1408+704,exact_buf+e*704,704,execution_stream);

            if(wmma_ordered_experts)
                gpu::reference_fp16::experts_grouped(lw.ffn_down_exps_weight,exact_buf,exdown_buf,H,704,c,true,
                    pf.wmma_routes,wmma_route_bytes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
#ifdef G4_HAS_GGML_PREFILL
            else if(ggml_reduce_ordered)
                ggml_prefill->project_down_reduced_ordered(lw.ffn_down_exps_weight,exact_buf,exdown_buf,c,
                    ids_buf,static_cast<const float*>(lw.ffn_down_exps_scale),route_w_buf,moe_buf,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else if(ordered && ggml_grouped)
                ggml_prefill->project_ordered(lw.ffn_down_exps_weight,exact_buf,exdown_buf,c,H,704,ids_buf,128,true,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else if(ggml_reduce)
                ggml_prefill->project_down_reduced(lw.ffn_down_exps_weight,exact_buf,exdown_buf,c,
                    ids_buf,static_cast<const float*>(lw.ffn_down_exps_scale),route_w_buf,moe_buf,
                    static_cast<uint32_t*>(wmma_status.p),execution_stream);
            else if(ggml_grouped)
                ggml_prefill->project(lw.ffn_down_exps_weight,exact_buf,exdown_buf,c,H,704,ids_buf,128,true,options.prefill_passes,static_cast<uint32_t*>(wmma_status.p),execution_stream);
#endif
            else if(ordered)gpu::reference_fp16::experts(lw.ffn_down_exps_weight,exact_buf,ids_buf,exdown_buf,H,704,c,true,execution_stream);
            else if(fragments){
                if(c>1024)gpu::q4_wmma_grouped_fragments_large(lw.ffn_down_exps_weight,fused_moe_gelu?exgu_buf:exact_buf,exdown_buf,H,704,true,
                    nullptr,pf.wmma_routes,wmma_route_bytes,{c,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream,
                    moe_skip_lo,fused_moe_gelu,allow_fp16_round);
                else gpu::q4_wmma_grouped_fragments(lw.ffn_down_exps_weight,fused_moe_gelu?exgu_buf:exact_buf,exdown_buf,H,704,true,
                    nullptr,pf.wmma_routes,wmma_route_bytes,{c,128,8},static_cast<uint32_t*>(wmma_status.p),execution_stream,
                    moe_skip_lo,fused_moe_gelu,allow_fp16_round);
            }else if(grouped)gpu::q4_wmma_grouped(lw.ffn_down_exps_weight,exact_buf,exdown_buf,H,704,true,pf.wmma_routes,wmma_route_bytes,{c,128,8},
                {gpu::Q4WmmaPrecision::exact_weight_half,static_cast<uint32_t*>(wmma_status.p),
                 c==512?gpu::Q4WmmaExpertTile::register64_k32:gpu::Q4WmmaExpertTile::validated32},execution_stream);
            else if(use_pf)gpu::expert_batch_q4(lw.ffn_down_exps_weight,exact_buf,ids_buf,exdown_buf,128,H,704,c,true,execution_stream);
            else gpu::expert_q4(lw.ffn_down_exps_weight,exact_buf,ids_buf,exdown_buf,128,8,H,704,true,execution_stream);
            }

            if(fused_finish){
                if(!ggml_reduce){
                    for(int off=0;off<c;off+=1024){
                        const int ch=std::min(1024,c-off);
                        gpu::fast_scale_reduce_experts(exdown_buf+size_t(off)*8*H,ids_buf+size_t(off)*8,
                            static_cast<const float*>(lw.ffn_down_exps_scale),route_w_buf+size_t(off)*8,
                            moe_buf+size_t(off)*H,ch,128,execution_stream);
                    }
                }
                if(parallel_prefill_dense)check(hipStreamWaitEvent(execution_stream,dense_done,0));
                if(emit_next_norm || c>512){
                    for(int off=0;off<c;off+=1024){
                        const int ch=std::min(1024,c-off);
                        gpu::fast_ffn_finish_next_norm_candidate(dense_buf+size_t(off)*H,moe_buf+size_t(off)*H,x_sub+size_t(off)*H,
                            static_cast<const float*>(lw.post_ffw_norm_1_weight),
                            static_cast<const float*>(lw.post_ffw_norm_2_weight),
                            static_cast<const float*>(lw.post_ffw_norm_weight),
                            static_cast<const float*>(lw.layer_output_scale_weight),
                            l==29?output_norm:static_cast<const float*>(layers[l+1].attn_norm_weight),
                            x_sub+size_t(off)*H,norm_buf+size_t(off)*H,ch,H,1e-6f,1,execution_stream);
                    }
                }else{
                    gpu::fast_ffn_finish(dense_buf,moe_buf,x_sub,
                        static_cast<const float*>(lw.post_ffw_norm_1_weight),
                        static_cast<const float*>(lw.post_ffw_norm_2_weight),
                        static_cast<const float*>(lw.post_ffw_norm_weight),
                        static_cast<const float*>(lw.layer_output_scale_weight),
                        x_sub,c,H,1e-6f,execution_stream);
                }
            }else{
                if(!ggml_reduce_ordered){
                    if(ordered && options.dump_dir.empty()){
                        gpu::reference_fp16::scale_reduce(exdown_buf,ids_buf,static_cast<const float*>(lw.ffn_down_exps_scale),route_w_buf,moe_buf,c,H,execution_stream);
                    }else{
                        for(int off=0;off<c;off+=1024){
                            const int ch=std::min(1024,c-off);
                            gpu::scale_expert_outputs(exdown_buf+size_t(off)*8*H,static_cast<const float*>(lw.ffn_down_exps_scale),
                                ids_buf+size_t(off)*8,exdown_buf+size_t(off)*8*H,128,ch,H,execution_stream);
                        }
                        if(!options.dump_dir.empty()){
                            for(int off=0;off<c;off+=1024){
                                const int ch=std::min(1024,c-off);
                                gpu::scale_gather_batch(route_w_buf+size_t(off)*8,static_cast<const float*>(lw.ffn_down_exps_scale),
                                    ids_buf+size_t(off)*8,router_buf+size_t(off)*8,128,ch,execution_stream);
                            }
                            const auto name="router_scaled_weights_layer_"+std::to_string(l)+".f32";
                            for(int row=0;row<c;++row)dump(sub_pos+uint32_t(row),name,router_buf+size_t(row)*8,8);
                        }
                        if(ordered)gpu::reference_fp16::reduce(exdown_buf,route_w_buf,moe_buf,c,H,execution_stream);
                        else if(use_pf){
                            for(int off=0;off<c;off+=1024){
                                const int ch=std::min(1024,c-off);
                                gpu::reduceexpert(exdown_buf+size_t(off)*8*H,route_w_buf+size_t(off)*8,moe_buf+size_t(off)*H,ch,H,execution_stream);
                            }
                        }else gpu::expert_reduce(exdown_buf,route_w_buf,moe_buf,8,H,execution_stream);
                    }
                }
                normalize(moe_buf,static_cast<const float*>(lw.post_ffw_norm_2_weight),moe_buf,c);
                gpu::add(dense_buf,moe_buf,tmp_buf,size_t(c)*H,execution_stream);
                if(ordered){
                    normalize(tmp_buf,static_cast<const float*>(lw.post_ffw_norm_weight),tmp_buf,c);
                    gpu::add(x_sub,tmp_buf,x_sub,size_t(c)*H,execution_stream);
                    gpu::scale_device(x_sub,static_cast<const float*>(lw.layer_output_scale_weight),x_sub,size_t(c)*H,execution_stream);
                }else gpu::fast_norm_residual(tmp_buf,static_cast<const float*>(lw.post_ffw_norm_weight),x_sub,x_sub,c,H,1e-6f,
                    static_cast<const float*>(lw.layer_output_scale_weight),execution_stream);
            }
            if(!options.dump_dir.empty()){
                const auto name="layer_"+std::to_string(l)+".f32";
                for(int row=0;row<c;++row)dump(sub_pos+uint32_t(row),name,x_sub+size_t(row)*H,H);
            }
        };

        if(carry_norm){
            normalize(x_stage,static_cast<const float*>(layers[0].attn_norm_weight),norm_buf,int(L));
        }

        for(int l=0;l<30;++l){
            const auto& lw=layers[l];
            const bool full=(l%6==5);
            const int dim=full?512:256, heads=full?2:8;
            const bool paged_global=use_paged_kv && full;
            const bool cache_only=!compute_logits && l==29 && options.dump_dir.empty();
            auto [ck,cv]=kv[session][l];

            if(full){
                // Global layers are strictly causal: single-pass execution (no 2-pass K/V split).
                const bool last_layer_tail_only=(l==29 && compute_logits && options.dump_dir.empty());
                for(uint32_t b=0;b<L;b+=step_proj){
                    const int c=int(std::min<uint32_t>(step_proj,L-b));
                    const uint32_t sub_pos=abs_start+b;
                    float* x_sub=x_stage+size_t(b)*H;
                    const float* rope_sub=rope_for_sub(b,c);
                    if(!carry_norm)normalize(x_sub,static_cast<const float*>(lw.attn_norm_weight),norm_buf,c);

                    if(cache_only || (last_layer_tail_only && b+uint32_t(c)<L)){
                        project(lw.attn_k_weight,norm_buf,k_buf,heads*dim,H,c);
                        check(hipMemcpyAsync(v_buf,k_buf,size_t(c)*heads*dim*4,hipMemcpyDeviceToDevice,execution_stream));
                        normalize(k_buf,static_cast<const float*>(lw.attn_k_norm_weight),k_buf,c,heads,dim);
                        if(ordered)normalize(v_buf,nullptr,v_buf,c,heads,dim);
                        else gpu::rms_norm(v_buf,nullptr,v_buf,c*heads,dim,1e-6f,execution_stream);
                        if(ordered)gpu::reference_fp16::rope(k_buf,heads,dim,c,sub_pos,pos_stage+b,rope_factors,execution_stream);
                        else key_rope_chunked(k_buf,c,heads,dim,rope_sub);
                        store_global_kv(l,ck,cv,sub_pos,c,paged_global);
                        continue;
                    }

                    if(last_layer_tail_only){
                        // Final global sub-batch: populate KV for all c tokens, then run Q/Attn/FFN/MoE only on last token.
                        project(lw.attn_k_weight,norm_buf,k_buf,heads*dim,H,c);
                        check(hipMemcpyAsync(v_buf,k_buf,size_t(c)*heads*dim*4,hipMemcpyDeviceToDevice,execution_stream));
                        normalize(k_buf,static_cast<const float*>(lw.attn_k_norm_weight),k_buf,c,heads,dim);
                        if(ordered)normalize(v_buf,nullptr,v_buf,c,heads,dim);
                        else gpu::rms_norm(v_buf,nullptr,v_buf,c*heads,dim,1e-6f,execution_stream);
                        if(ordered)gpu::reference_fp16::rope(k_buf,heads,dim,c,sub_pos,pos_stage+b,rope_factors,execution_stream);
                        else key_rope_chunked(k_buf,c,heads,dim,rope_sub);
                        store_global_kv(l,ck,cv,sub_pos,c,paged_global);

                        const uint32_t last_b=L-1;
                        const uint32_t last_pos=abs_start+last_b;
                        float* x_last=x_stage+size_t(last_b)*H;
                        const float* norm_last=norm_buf+size_t(c-1)*H;
                        const float* rope_last=precomputed_rope ? (rope_table+size_t(last_b)*768) : (rope_sub+size_t(c-1)*768);
                        project(lw.attn_q_weight,norm_last,q_buf,16*dim,H,1);
                        normalize(q_buf,static_cast<const float*>(lw.attn_q_norm_weight),q_buf,1,16,dim);
                        if(ordered)gpu::reference_fp16::rope(q_buf,16,dim,1,last_pos,pos_stage+last_b,rope_factors,execution_stream);
                        else gpu::prefill_key_rope(q_buf,1,16,dim,rope_last,execution_stream);
                        run_global_attn(ck,cv,last_b,last_pos,1,paged_global);
                        run_post_attn_ffn_moe(l,lw,dim,x_last,last_pos,1,carry_norm);
                        continue;
                    }

#ifdef G4_HAS_GGML_PREFILL
                    if(shared_dense){
                        const gpu::GgmlDenseProjection p[]={{lw.attn_q_weight,q_buf,16*dim},{lw.attn_k_weight,k_buf,heads*dim}};
                        project_shared(p,2,c);
                    }else
#endif
                    {
                        project(lw.attn_q_weight,norm_buf,q_buf,16*dim,H,c);
                        project(lw.attn_k_weight,norm_buf,k_buf,heads*dim,H,c);
                    }
                    check(hipMemcpyAsync(v_buf,k_buf,size_t(c)*heads*dim*4,hipMemcpyDeviceToDevice,execution_stream));
                    normalize(q_buf,static_cast<const float*>(lw.attn_q_norm_weight),q_buf,c,16,dim);
                    normalize(k_buf,static_cast<const float*>(lw.attn_k_norm_weight),k_buf,c,heads,dim);
                    if(ordered)normalize(v_buf,nullptr,v_buf,c,heads,dim);
                    else gpu::rms_norm(v_buf,nullptr,v_buf,c*heads,dim,1e-6f,execution_stream);
                    if(ordered){
                        gpu::reference_fp16::rope(q_buf,16,dim,c,sub_pos,pos_stage+b,rope_factors,execution_stream);
                        gpu::reference_fp16::rope(k_buf,heads,dim,c,sub_pos,pos_stage+b,rope_factors,execution_stream);
                    }else{
                        qk_rope_chunked(q_buf,k_buf,c,16,heads,dim,rope_sub);
                    }
                    store_global_kv(l,ck,cv,sub_pos,c,paged_global);
                    run_global_attn(ck,cv,b,sub_pos,c,paged_global);
                    if(!options.dump_dir.empty()){
                        const auto suffix="_layer_"+std::to_string(l)+".f32";
                        for(int row=0;row<c;++row){
                            dump(sub_pos+uint32_t(row),"query"+suffix,q_buf+size_t(row)*16*dim,16*dim);
                            dump(sub_pos+uint32_t(row),"attention"+suffix,att_buf+size_t(row)*16*dim,16*dim);
                        }
                    }
                    run_post_attn_ffn_moe(l,lw,dim,x_sub,sub_pos,c,carry_norm);
                }
                if(cache_only)break;
                continue;
            }

            // Local layer: either single-batch (L <= step_proj, zero duplicate attn_norm + fused QKV/RoPE)
            // or multi-batch (Sub-pass 1 stages all L tokens' K/V before Sub-pass 2 local bidir attention).
            if(single_batch){
                const int c=int(L);
                const float* rope_sub=rope_for_sub(0,c);
                if(!carry_norm)normalize(x_stage,static_cast<const float*>(lw.attn_norm_weight),norm_buf,c);
#ifdef G4_HAS_GGML_PREFILL
                if(shared_dense){
                    const gpu::GgmlDenseProjection p[]={{lw.attn_q_weight,q_buf,16*dim},{lw.attn_k_weight,k_buf,heads*dim},{lw.attn_v_weight,v_buf,heads*dim}};
                    project_shared(p,3,c);
                }else
#endif
                {
                    project(lw.attn_q_weight,norm_buf,q_buf,16*dim,H,c);
                    if(!pair_project(lw.attn_k_weight,lw.attn_v_weight,k_buf,heads*dim,c)){
                        project(lw.attn_k_weight,norm_buf,k_buf,heads*dim,H,c);
                        project(lw.attn_v_weight,norm_buf,v_buf,heads*dim,H,c);
                    }
                }
                normalize(q_buf,static_cast<const float*>(lw.attn_q_norm_weight),q_buf,c,16,dim);
                normalize(k_buf,static_cast<const float*>(lw.attn_k_norm_weight),k_buf,c,heads,dim);
                if(ordered)normalize(v_buf,nullptr,v_buf,c,heads,dim);
                else gpu::rms_norm(v_buf,nullptr,v_buf,c*heads,dim,1e-6f,execution_stream);
                if(ordered){
                    gpu::reference_fp16::rope(q_buf,16,dim,c,abs_start,pos_stage,nullptr,execution_stream);
                    gpu::reference_fp16::rope(k_buf,heads,dim,c,abs_start,pos_stage,nullptr,execution_stream);
                }else{
                    qk_rope_chunked(q_buf,k_buf,c,16,heads,dim,rope_sub);
                }
                if(direct_local_kv){
                    gpu::kv_store_prefill_quant(k_buf,v_buf,ck,cv,kv_k_fmt,kv_v_fmt,
                        8,256,abs_start,c,local_cap,true,execution_stream);
                }else{
                    gpu::kv_store_prefill_quant(k_buf,v_buf,k_stage,v_stage,kv_k_fmt,kv_v_fmt,
                        8,256,0,c,L,false,execution_stream);
                }
                if(!options.dump_dir.empty()){
                    const auto suffix="_layer_"+std::to_string(l)+".f32";
                    for(int row=0;row<c;++row){
                        const auto position=abs_start+uint32_t(row);
                        dump(position,"key"+suffix,k_buf+size_t(row)*heads*dim,heads*dim);
                        dump(position,"value"+suffix,v_buf+size_t(row)*heads*dim,heads*dim);
                        if(direct_local_kv)dump_fp16_cache(position,l,ck,cv,cache_row(session,position,false),heads*dim);
                        else dump_fp16_cache(position,l,k_stage,v_stage,uint32_t(row),heads*dim);
                    }
                }
                run_local_bidir_attn(ck,cv,abs_start,c);
                if(!options.dump_dir.empty()){
                    const auto suffix="_layer_"+std::to_string(l)+".f32";
                    for(int row=0;row<c;++row){
                        dump(abs_start+uint32_t(row),"query"+suffix,q_buf+size_t(row)*16*dim,16*dim);
                        dump(abs_start+uint32_t(row),"attention"+suffix,att_buf+size_t(row)*16*dim,16*dim);
                    }
                }
                run_post_attn_ffn_moe(l,lw,dim,x_stage,abs_start,c,carry_norm);
            }else{
                // Multi-batch local layer: Sub-pass 1 stages all L tokens' K/V first.
                for(uint32_t b=0;b<L;b+=step_proj){
                    const int c=int(std::min<uint32_t>(step_proj,L-b));
                    const uint32_t sub_pos=abs_start+b;
                    const float* rope_sub=rope_for_sub(b,c);
                    normalize(x_stage+size_t(b)*H,static_cast<const float*>(lw.attn_norm_weight),norm_buf,c);
                    if(!pair_project(lw.attn_k_weight,lw.attn_v_weight,k_buf,heads*dim,c)){
                        project(lw.attn_k_weight,norm_buf,k_buf,heads*dim,H,c);
                        project(lw.attn_v_weight,norm_buf,v_buf,heads*dim,H,c);
                    }
                    normalize(k_buf,static_cast<const float*>(lw.attn_k_norm_weight),k_buf,c,heads,dim);
                    if(ordered)normalize(v_buf,nullptr,v_buf,c,heads,dim);
                    else gpu::rms_norm(v_buf,nullptr,v_buf,c*heads,dim,1e-6f,execution_stream);
                    if(ordered)gpu::reference_fp16::rope(k_buf,heads,dim,c,sub_pos,pos_stage+b,nullptr,execution_stream);
                    else key_rope_chunked(k_buf,c,heads,dim,rope_sub);
                    if(direct_local_kv){
                        gpu::kv_store_prefill_quant(k_buf,v_buf,ck,cv,kv_k_fmt,kv_v_fmt,
                            8,256,sub_pos,c,local_cap,true,execution_stream);
                    }else{
                        gpu::kv_store_prefill_quant(k_buf,v_buf,k_stage,v_stage,kv_k_fmt,kv_v_fmt,
                            8,256,b,c,L,false,execution_stream);
                    }
                    if(!options.dump_dir.empty()){
                        const auto suffix="_layer_"+std::to_string(l)+".f32";
                        for(int row=0;row<c;++row){
                            const auto position=sub_pos+uint32_t(row);
                            dump(position,"key"+suffix,k_buf+size_t(row)*heads*dim,heads*dim);
                            dump(position,"value"+suffix,v_buf+size_t(row)*heads*dim,heads*dim);
                            if(direct_local_kv)dump_fp16_cache(position,l,ck,cv,cache_row(session,position,false),heads*dim);
                            else dump_fp16_cache(position,l,k_stage,v_stage,b+uint32_t(row),heads*dim);
                        }
                    }
                }
                // Sub-pass 2: Q, local bidirectional attention over [history ring] + [staged K/V], AttnOut, FFN, MoE.
                for(uint32_t b=0;b<L;b+=step_proj){
                    const int c=int(std::min<uint32_t>(step_proj,L-b));
                    const uint32_t sub_pos=abs_start+b;
                    float* x_sub=x_stage+size_t(b)*H;
                    const float* rope_sub=rope_for_sub(b,c);
                    normalize(x_sub,static_cast<const float*>(lw.attn_norm_weight),norm_buf,c);
                    project(lw.attn_q_weight,norm_buf,q_buf,16*dim,H,c);
                    normalize(q_buf,static_cast<const float*>(lw.attn_q_norm_weight),q_buf,c,16,dim);
                    if(ordered)gpu::reference_fp16::rope(q_buf,16,dim,c,sub_pos,pos_stage+b,nullptr,execution_stream);
                    else key_rope_chunked(q_buf,c,16,dim,rope_sub);
                    run_local_bidir_attn(ck,cv,sub_pos,c);
                    if(!options.dump_dir.empty()){
                        const auto suffix="_layer_"+std::to_string(l)+".f32";
                        for(int row=0;row<c;++row){
                            dump(sub_pos+uint32_t(row),"query"+suffix,q_buf+size_t(row)*16*dim,16*dim);
                            dump(sub_pos+uint32_t(row),"attention"+suffix,att_buf+size_t(row)*16*dim,16*dim);
                        }
                    }
                    run_post_attn_ffn_moe(l,lw,dim,x_sub,sub_pos,c,false);
                }
            }

            // Sub-pass 3: commit staged local KV to the session's local ring buffer
            // AFTER all L queries have finished layer-l local bidirectional attention.
            if(!direct_local_kv){
                const uint32_t keep=std::min<uint32_t>(L,local_cap);
                const uint32_t src_off=L-keep;
                gpu::kv_commit_staged_to_cache(
                    k_stage,v_stage,ck,cv,kv_k_fmt,kv_v_fmt,8,256,
                    src_off,abs_start+src_off,keep,local_cap,true,execution_stream);
            }
        }

        if(compute_logits){
            float* last_x=x_stage+size_t(L-1)*H;
            if(carry_norm){
                // Layer 29 last_layer_tail_only wrote norm_buf[0] = RMS(last_x, output_norm).
                check(hipMemcpyAsync(this->norm,norm_buf,H*sizeof(float),hipMemcpyDeviceToDevice,execution_stream));
            }else if(ordered){
                normalize(last_x,output_norm,this->norm,1);
            }else{
                norm_to(last_x,output_norm,this->norm,1);
            }
            if(ordered)gpu::reference_fp16::project(embedding,this->norm,logit,V,H,1,execution_stream);
            else gpu::q4_matvec(embedding,this->norm,logit,V,H,execution_stream);
            dump_output_logits(abs_end-1,this->norm);
            select_logits(1,nullptr,abs_end-1,raw_logits);
        }
    }
    uint32_t append_multimodal(uint32_t session,std::span<const uint32_t> tokens,
                               std::span<const ImageEmbeddingSpan> image_spans,
                               std::span<float> raw_logits={}){
        require_model_healthy();
        if(image_spans.empty())return append(session,tokens,true,raw_logits);
        if(!raw_logits.empty() && raw_logits.size()!=V)throw std::invalid_argument("prefill logits must match vocabulary size");
        if(session>=positions.size())throw std::out_of_range("session ID");
        if(failed_sessions[session])throw std::logic_error("session execution failed; reset required");
        const auto start=positions[session];
        validate_request(options.context-start,tokens,0);
        if(!options.vision_max_tokens)
            throw std::invalid_argument("image embedding spans require vision_max_tokens > 0");
        uint32_t prev_end=0;
        for(const auto& sp:image_spans){
            if(sp.token_count==0)throw std::invalid_argument("image embedding span must have token_count > 0");
            if(sp.token_count>options.vision_max_tokens)
                throw std::invalid_argument("image embedding span exceeds vision_max_tokens");
            if(sp.embedding_dim!=H)
                throw std::invalid_argument("image embedding_dim mismatch: got "+std::to_string(sp.embedding_dim)+
                    ", expected "+std::to_string(H));
            if(sp.token_offset<prev_end || sp.token_offset>tokens.size() ||
               sp.token_count>tokens.size()-sp.token_offset)
                throw std::invalid_argument("image embedding spans must be sorted, non-overlapping, and within tokens");
            if((sp.host_embeddings==nullptr)==(sp.device_embeddings==nullptr))
                throw std::invalid_argument("image embedding span must provide exactly one of host_embeddings or device_embeddings");
            if(sp.host_embeddings){
                const size_t elems=size_t(sp.token_count)*H;
                for(size_t k=0;k<elems;++k)
                    if(!std::isfinite(sp.host_embeddings[k]))
                        throw std::invalid_argument("nonfinite image embedding value");
            }
            prev_end=sp.token_offset+sp.token_count;
        }
        const std::pair<uint32_t,uint32_t> page_req{session,start+uint32_t(tokens.size())};
        ensure_global_pages_batch(std::span(&page_req,1));

        std::vector<uint32_t> starts(tokens.size());
        for(size_t i=0;i<tokens.size();++i)starts[i]=start+uint32_t(i);
        const bool chunked=(options.prefill_backend!=PrefillBackend::sequential);
        valid_logits=false;batch_rows=0;
        record_recent_tokens(session,tokens);
        try{
            OffloadState::WakeGuard mb_guard(offload);
            const uint32_t one_session=session;
            (void)prepare_sampling_rows(std::span<const uint32_t>(&one_session,1));
            if(chunked && wmma_status.p)check(hipMemsetAsync(wmma_status.p,0,4,execution_stream));

            auto run_text_segment=[&](size_t seg_begin,size_t seg_end,bool is_final_seg){
                if(seg_begin>=seg_end)return;
                const size_t seg_len=seg_end-seg_begin;
                auto seg_tokens=tokens.subspan(seg_begin,seg_len);
                auto seg_starts=std::span<const uint32_t>(starts).subspan(seg_begin,seg_len);
                const uint32_t seg_pos=start+uint32_t(seg_begin);
                if(chunked){
                    size_t off=0;
                    if(!offload.active && !second_lane_checked && seg_len>=2*options.prefill_chunk &&
                       can_overlap_chunks(options) && env_flag("G4_SECOND_LANE",true)){
                        second_lane_checked=true;
                        size_t free_now=0,total_now=0;
                        check(hipMemGetInfo(&free_now,&total_now));
                        const uint64_t extra=prefill_lane_bytes(options,true)-256;
                        if(free_now>=plus(extra,options.reserve_bytes)){
                            init_second_lane();
                            plan.workspace_bytes=plus(plan.workspace_bytes,extra);
                        }
                    }
                    if(wave_stream && seg_len>=2*options.prefill_chunk){
                        off=prefill_pairs(session,seg_tokens,seg_starts,seg_pos,
                            is_final_seg?raw_logits:std::span<float>{},is_final_seg);
                    }
                    for(;off<seg_len;){
                        const auto count=std::min<size_t>(options.prefill_chunk,seg_len-off);
                        check(hipMemcpyAsync(pf.tokens,seg_tokens.data()+off,count*4,hipMemcpyHostToDevice,execution_stream));
                        check(hipMemcpyAsync(pf.positions,seg_starts.data()+off,count*4,hipMemcpyHostToDevice,execution_stream));
                        std::array<DecodeInput,1024> inputs{};
                        for(size_t row=0;row<count;++row)inputs[row]={session,seg_tokens[off+row]};
                        const bool want_logits=is_final_seg && (off+count==seg_len);
                        run_model_plan<true,true>(std::span(inputs).first(count),seg_pos+uint32_t(off),
                            want_logits,0,0,30,false,want_logits?raw_logits:std::span<float>{});
                        off+=count;
                    }
                }else{
                    for(size_t off=0;off<seg_len;++off){
                        const bool want_logits=is_final_seg && (off+1==seg_len);
                        run_model(session,seg_tokens[off],seg_pos+uint32_t(off),want_logits,
                            want_logits?raw_logits:std::span<float>{});
                    }
                }
            };

            if(!chunked){
                size_t cursor=0;
                for(const auto& sp:image_spans){
                    run_text_segment(cursor,sp.token_offset,false);
                    const uint32_t L=sp.token_count;
                    const uint32_t abs_start=start+sp.token_offset;
                    const bool is_final_seg=(sp.token_offset+L==tokens.size());
                    run_atomic_image_span(session,abs_start,tokens.subspan(sp.token_offset,L),0u,sp,
                        starts.data()+sp.token_offset,is_final_seg,is_final_seg?raw_logits:std::span<float>{});
                    cursor=size_t(sp.token_offset)+size_t(L);
                }
                run_text_segment(cursor,tokens.size(),true);
            }else{
                // Coalesced mixed text+image chunk schedule (synchronized 100% with
                // safe_multimodal_chunk_aligned_prefix in src/chat.cpp):
                // - Never splits any image span across chunk boundaries.
                // - Packs [text + direct image(s) + text] into single chunks <= prefill_chunk
                //   (up to kMaxBidirSpans=16 images per chunk; local attention subtiles align
                //   to image boundaries <= min(prefill_chunk, 512)).
                // - Coalesces short leading/trailing text around large staged images (560/1120)
                //   within preallocated mm_staging_tokens (zero per-request hipMalloc).
                const size_t chunk_limit=options.prefill_chunk;
                const uint32_t max_subtile=std::min(options.prefill_chunk,512u);
                size_t cursor=0;
                size_t idx=0;
                while(cursor<tokens.size()){
                    const size_t text_end=(idx<image_spans.size()) ? size_t(image_spans[idx].token_offset) : tokens.size();
                    if(text_end-cursor>=chunk_limit){
                        const size_t full_len=((text_end-cursor)/chunk_limit)*chunk_limit;
                        const bool is_final=(cursor+full_len==tokens.size());
                        run_text_segment(cursor,cursor+full_len,is_final);
                        cursor+=full_len;
                        continue;
                    }
                    if(idx>=image_spans.size()){
                        run_text_segment(cursor,tokens.size(),true);
                        cursor=tokens.size();
                        break;
                    }
                    const auto& sp=image_spans[idx];
                    const size_t sp_off=size_t(sp.token_offset);
                    const size_t sp_end=sp_off+size_t(sp.token_count);
                    if(sp.token_count<=max_subtile){
                        if(sp_end-cursor>chunk_limit){
                            run_text_segment(cursor,sp_off,false);
                            cursor=sp_off;
                        }
                        size_t chunk_end=std::min<size_t>(tokens.size(),cursor+chunk_limit);
                        size_t j=idx;
                        while(j<image_spans.size()){
                            const size_t j_off=size_t(image_spans[j].token_offset);
                            const size_t j_end=j_off+size_t(image_spans[j].token_count);
                            if(j_off>=chunk_end)break;
                            if(image_spans[j].token_count>max_subtile || j_end>chunk_end ||
                               (j-idx)>=size_t(gpu::kMaxBidirSpans)){
                                chunk_end=j_off;
                                break;
                            }
                            ++j;
                        }
                        const size_t count=chunk_end-cursor;
                        std::array<ImageEmbeddingSpan,gpu::kMaxBidirSpans> rel_spans{};
                        const size_t n_rel=j-idx;
                        for(size_t k=0;k<n_rel;++k){
                            rel_spans[k]=image_spans[idx+k];
                            rel_spans[k].token_offset=uint32_t(size_t(image_spans[idx+k].token_offset)-cursor);
                        }
                        const bool pure_img=(n_rel==1 && rel_spans[0].token_offset==0 && rel_spans[0].token_count==uint32_t(count));
                        if(!pure_img){
                            check(hipMemcpyAsync(pf.tokens,tokens.data()+cursor,count*4,hipMemcpyHostToDevice,execution_stream));
                        }
                        check(hipMemcpyAsync(pf.positions,starts.data()+cursor,count*4,hipMemcpyHostToDevice,execution_stream));
                        std::array<DecodeInput,1024> inputs{};
                        for(size_t row=0;row<count;++row)inputs[row]={session,tokens[cursor+row]};
                        const bool want_logits=(chunk_end==tokens.size());
                        run_model_plan<true,true>(std::span(inputs).first(count),start+uint32_t(cursor),
                            want_logits,0,0,30,false,want_logits?raw_logits:std::span<float>{},
                            std::span<const ImageEmbeddingSpan>(rel_spans.data(),n_rel));
                        cursor=chunk_end;
                        idx=j;
                    }else{
                        const size_t max_stage=std::max<size_t>(mm_staging_tokens,size_t(sp.token_count));
                        if(sp_end-cursor>max_stage){
                            run_text_segment(cursor,sp_off,false);
                            cursor=sp_off;
                        }
                        const size_t next_off=(idx+1<image_spans.size()) ? size_t(image_spans[idx+1].token_offset) : tokens.size();
                        const size_t stage_limit=(sp_end-cursor<=chunk_limit)
                            ? std::min<size_t>(max_stage,chunk_limit)
                            : max_stage;
                        const size_t span_end=std::min<size_t>(next_off,cursor+stage_limit);
                        const bool is_final=(span_end==tokens.size());
                        run_atomic_image_span(session,start+uint32_t(cursor),tokens.subspan(cursor,span_end-cursor),
                            uint32_t(sp_off-cursor),sp,starts.data()+cursor,is_final,
                            is_final?raw_logits:std::span<float>{});
                        cursor=span_end;
                        ++idx;
                    }
                }
            }

            if(vw.pending_h){
                check(hipMemcpyAsync(vw.pending_h+size_t(session)*H,
                                     this->norm,H*sizeof(float),hipMemcpyDeviceToDevice,execution_stream));
            }
            int32_t chosen=-1;
            check(hipMemcpyAsync(&chosen,next,sizeof(chosen),hipMemcpyDeviceToHost,execution_stream));
            check(hipStreamSynchronize(execution_stream));
            check_offload_mailbox_timeout();
            if(chunked && wmma_status.p){
                uint32_t status=0;check(hipMemcpy(&status,wmma_status.p,4,hipMemcpyDeviceToHost));
                if(status)throw std::runtime_error("WMMA numerical status="+std::to_string(status));
            }
            if(chosen<0 || chosen>=int32_t(V))throw std::runtime_error("nonfinite model logits");
            const uint32_t np=start+uint32_t(tokens.size());
            positions[session]=np;
            advance_local_ring_watermark(session,np);
            if(vw.pending_h)pending_h_valid[session]=true;
            swa_backup[session].active=false;
            auto& rec_spans=session_image_spans[session];
            for(const auto& sp:image_spans)
                rec_spans.emplace_back(start+sp.token_offset,start+sp.token_offset+sp.token_count);
            valid_logits=true;
            return uint32_t(chosen);
        }catch(...){
            failed_sessions[session]=true;
            (void)hipStreamSynchronize(execution_stream);
            if(dense_stream)(void)hipStreamSynchronize(dense_stream);
            if(wave_stream)(void)hipStreamSynchronize(wave_stream);
            throw;
        }
    }
    uint32_t sample_prefill_logits(uint32_t session,std::span<const float> raw_logits){
        require_model_healthy();
        const auto position=positions.at(session);
        if(!position || failed_sessions[session])throw std::logic_error("no committed prompt for sampling");
        if(raw_logits.size()!=V)throw std::invalid_argument("prefill logits must match vocabulary size");
        valid_logits=false;batch_rows=0;
        pending_h_valid[session]=false;
        swa_backup[session].active=false;
        try{
            (void)prepare_sampling_rows(std::span(&session,1));
            check(hipMemcpyAsync(logit,raw_logits.data(),raw_logits.size_bytes(),hipMemcpyHostToDevice,execution_stream));
            select_logits(1,nullptr,position-1);
            int32_t chosen=-1;
            check(hipMemcpyAsync(&chosen,next,sizeof(chosen),hipMemcpyDeviceToHost,execution_stream));
            check(hipStreamSynchronize(execution_stream));
            if(chosen<0 || chosen>=int32_t(V))throw std::runtime_error("nonfinite model logits");
            return uint32_t(chosen);
        }catch(...){
            (void)hipStreamSynchronize(execution_stream);
            throw;
        }
    }
    std::vector<uint32_t> decode_fixed(uint32_t session,uint32_t token,uint32_t steps){
        require_model_healthy();
        if(!options.decode_graph || options.sessions!=1 || session!=0 || options.diagnostic_name.empty() || steps==0)
            throw std::invalid_argument("fixed GPU decode requires a named single-session graph diagnostic");
        if(failed_sessions[session])throw std::logic_error("reset failed session before decode");
        if(token>=V || steps>options.context-positions[session])throw std::invalid_argument("fixed decode exceeds capacity");
        const auto start=positions[session];
        const std::pair<uint32_t,uint32_t> page_req{session,start+steps};
        ensure_global_pages_batch(std::span(&page_req,1));
        Buffer outputs(size_t(steps)*4);std::vector<uint32_t> result(steps);
        const uint32_t one_session=session;
        (void)prepare_sampling_rows(std::span<const uint32_t>(&one_session,1));
        check(hipMemcpyAsync(batch_tokens,&token,4,hipMemcpyHostToDevice,execution_stream));
        check(hipMemcpyAsync(batch_positions,&start,4,hipMemcpyHostToDevice,execution_stream));
        valid_logits=false;batch_rows=0;
        pending_h_valid[session]=false;
        swa_backup[session].active=false;
        try{
            OffloadState::WakeGuard mb_guard(offload);
            for(uint32_t i=0;i<steps;++i){
                const DecodeInput input{session,token};positions[session]=start+i;
                run_model_batch(std::span(&input,1));
                gpu::advance_decode(next,batch_tokens,batch_positions,static_cast<uint32_t*>(outputs.p),i,execution_stream);
            }
            check(hipMemcpyAsync(result.data(),outputs.p,size_t(steps)*4,hipMemcpyDeviceToHost,execution_stream));
            check(hipStreamSynchronize(execution_stream));
            check_offload_mailbox_timeout();
            for(auto value:result)if(value>=V)throw std::runtime_error("nonfinite fixed decode output");
            const uint32_t np=start+steps;
            positions[session]=np;
            advance_local_ring_watermark(session,np);
            valid_logits=true;batch_rows=1;return result;
        }catch(...){positions[session]=start;failed_sessions[session]=true;(void)hipStreamSynchronize(execution_stream);throw;}
    }
    void advance_local_ring_watermark(uint32_t session,uint32_t new_pos){
        const uint32_t local_cap=local_capacity(options);
        if(new_pos>local_cap)
            local_ring_valid_from[session]=std::max(local_ring_valid_from[session],new_pos-local_cap);
    }
    void reset(uint32_t session){
        require_model_healthy();
        if(session>=positions.size())throw std::out_of_range("session ID");
        if(failed_sessions[session]){
            check(hipStreamSynchronize(execution_stream));
            offload.wait_mailbox_quiescent();
            if(decode_counters.p)check(hipMemsetAsync(decode_counters.p,0,256,execution_stream));
            if(offload.d_timeout_flag)check(hipMemsetAsync(offload.d_timeout_flag,0,sizeof(uint32_t),execution_stream));
        }
        release_global_pages(session);
        session_recent_tokens[session].clear();
        session_image_spans[session].clear();
        local_ring_valid_from[session]=0;
        pending_h_valid[session]=false;
        swa_backup[session].active=false;
        positions[session]=0;failed_sessions[session]=false;valid_logits=false;batch_rows=0;
    }
    bool can_truncate(uint32_t session,uint32_t new_position) const{
        if(model_corrupted_reason.load(std::memory_order_acquire) || session>=positions.size() || failed_sessions[session])return false;
        const uint32_t cur=positions[session];
        if(new_position>cur)return false;
        if(new_position==0)return true;
        if(!Model::is_valid_image_boundary(new_position,session_image_spans[session]))return false;
        return local_ring_valid_from[session]<=local_attention_begin(new_position);
    }
    void truncate(uint32_t session,uint32_t new_position,std::span<const uint32_t> retained_prefix_tail){
        require_model_healthy();
        if(session>=positions.size())throw std::out_of_range("session ID");
        if(new_position==0){reset(session);return;}
        if(failed_sessions[session])throw std::logic_error("reset failed session before truncate");
        if(!can_truncate(session,new_position))
            throw std::invalid_argument("cannot truncate session past intact local sliding-window ring or inside image span");
        const uint32_t cur=positions[session];
        if(use_paged_kv){
            const uint32_t need=kv_pages_for_tokens(new_position);
            auto& sp=session_global_pages[session];
            while(sp.size()>need){
                push_free_global_page(sp.back());
                sp.pop_back();
            }
        }
        auto& spans=session_image_spans[session];
        while(!spans.empty() && spans.back().first>=new_position)spans.pop_back();
        auto& rec=session_recent_tokens[session];
        if(!retained_prefix_tail.empty()){
            constexpr size_t kKeepMax=2048;
            const size_t keep=std::min<size_t>(retained_prefix_tail.size(),kKeepMax);
            rec.assign(retained_prefix_tail.end()-keep,retained_prefix_tail.end());
        }else if(cur>new_position){
            const size_t delta=cur-new_position;
            if(delta>=rec.size())rec.clear();
            else rec.resize(rec.size()-delta);
        }
        positions[session]=new_position;valid_logits=false;batch_rows=0;
        pending_h_valid[session]=false;
        swa_backup[session].active=false;
    }

    // ========================================================================
    // Dedicated Gemma 4 26B-A4B MTP Verify Workspace & Execution (Lazy: 0 B when detached)
    // ========================================================================
    static bool verify_fast_fp16_enabled() noexcept {
        if(const char* v=std::getenv("G4_26B_VERIFY_FAST"); v && *v)
            return std::strcmp(v,"0")!=0 && std::strcmp(v,"false")!=0 && std::strcmp(v,"off")!=0;
        if(const char* v=std::getenv("G4_VERIFY_FAST"); v && *v)
            return std::strcmp(v,"0")!=0 && std::strcmp(v,"false")!=0 && std::strcmp(v,"off")!=0;
        return false;
    }
    bool swa_needs_backup() const noexcept {
        const uint32_t lcap=local_capacity(options);
        const uint32_t need=std::min<uint32_t>(options.context,kLocalAttentionWindow+kMtp26B_MaxVerifyBatch-1u);
        return lcap<need;
    }
    uint32_t max_safe_verify_batch(uint32_t pos0) const noexcept {
        const uint32_t lcap=local_capacity(options);
        if(lcap>=options.context)return kMtp26B_MaxVerifyBatch;
        const uint32_t slack=(lcap>=kLocalAttentionWindow)?(lcap-kLocalAttentionWindow+1u):1u;
        const uint32_t pre_wrap=(pos0<lcap)?(lcap-pos0):1u;
        return std::min<uint32_t>(kMtp26B_MaxVerifyBatch,std::max<uint32_t>(slack,pre_wrap));
    }
    bool would_trigger_elastic_eviction(uint32_t session,uint32_t needed_tokens) const noexcept {
        if(!use_paged_kv || !elastic.active || session>=session_global_pages.size())return false;
        const uint32_t cur_pages=uint32_t(session_global_pages[session].size());
        const uint32_t need_pages=kv_pages_for_tokens(std::min<uint32_t>(options.context,needed_tokens));
        const uint32_t extra=(need_pages>cur_pages)?(need_pages-cur_pages):0u;
        return extra>uint32_t(free_global_pages.size());
    }
    uint64_t ensure_verify_workspace(){
        if(vw.slab.p)return vw.total_slab_bytes+vw.swa_backup_bytes;
        constexpr uint32_t kMaxB=kMtp26B_MaxVerifyBatch; // 8
        const size_t route_b=gpu::m26b::moe_verify_route_ws_bytes_26b(int(kMaxB));
        const size_t lm_b=gpu::m26b::q4_verify_lm_head_ws_bytes_26b(int(V),int(kMaxB));
        size_t attn_b=0;
        uint32_t max_bucket=256u;
        while(max_bucket<options.context && max_bucket<(1u<<30))max_bucket*=2u;
        for(int b=1;b<=int(kMaxB);++b){
            for(uint32_t ub=256u;;ub*=2u){
                gpu::m26b::Attn26BParams pl{};
                pl.batch=b;pl.query_heads=16;pl.kv_heads=8;pl.head_dim=256;
                pl.capacity=local_capacity(options);
                pl.position_upper_bound=std::min<uint32_t>(ub,kLocalAttentionWindow);
                pl.window=kLocalAttentionWindow;pl.ring=true;
                attn_b=std::max(attn_b,gpu::m26b::verify_attn_26b_ws_bytes(pl));

                gpu::m26b::Attn26BParams pg{};
                pg.batch=b;pg.query_heads=16;pg.kv_heads=2;pg.head_dim=512;
                pg.capacity=use_paged_kv?global_pool_tokens:options.context;
                pg.position_upper_bound=ub;pg.window=0;pg.ring=false;
                attn_b=std::max(attn_b,gpu::m26b::verify_attn_26b_ws_bytes(pg));
                if(ub>=max_bucket)break;
            }
        }
        size_t total=0;
        auto plan_off=[&](size_t bytes){const size_t off=total;total+=aligned(bytes);return off;};
        const size_t off_x=plan_off(size_t(kMaxB)*H*sizeof(float));
        const size_t off_norm=plan_off(size_t(kMaxB)*H*sizeof(float));
        const size_t off_norm_fp16=plan_off(size_t(kMaxB)*H*sizeof(_Float16));
        const size_t off_q=plan_off(size_t(kMaxB)*8192u*sizeof(float));
        const size_t off_k=plan_off(size_t(kMaxB)*2048u*sizeof(float));
        const size_t off_v=plan_off(size_t(kMaxB)*2048u*sizeof(float));
        const size_t off_att=plan_off(size_t(kMaxB)*8192u*sizeof(float));
        const size_t off_tmp=plan_off(size_t(kMaxB)*H*sizeof(float));
        const size_t off_dense=plan_off(size_t(kMaxB)*H*sizeof(float));
        const size_t off_gate=plan_off(size_t(kMaxB)*2112u*sizeof(float));
        const size_t off_gate_fp16=plan_off(size_t(kMaxB)*2112u*sizeof(_Float16));
        const size_t off_router=plan_off(size_t(kMaxB)*128u*sizeof(float));
        const size_t off_rw=plan_off(size_t(kMaxB)*8u*sizeof(float));
        const size_t off_ids=plan_off(size_t(kMaxB)*8u*sizeof(int32_t));
        const size_t off_exact=plan_off(size_t(kMaxB)*8u*704u*sizeof(float));
        const size_t off_exdown=plan_off(size_t(kMaxB)*8u*H*sizeof(float));
        const size_t off_next=plan_off(size_t(kMaxB)*sizeof(int32_t));
        const size_t off_tok=plan_off(size_t(kMaxB)*sizeof(uint32_t));
        const size_t off_pos=plan_off(size_t(kMaxB)*sizeof(uint32_t));
        const size_t off_tmask=plan_off(size_t(kMaxB)*sizeof(uint16_t));
        const size_t off_tbase=plan_off(sizeof(uint32_t));
        const size_t off_rsync=plan_off(2u*sizeof(uint32_t));
        const size_t off_ph=plan_off(size_t(options.sessions)*H*sizeof(float));
        const size_t off_rws=plan_off(route_b);
        const size_t off_aws=plan_off(attn_b);
        const size_t off_lws=plan_off(lm_b);

        vw.slab=Buffer(total);
        auto* base=static_cast<std::byte*>(vw.slab.p);
        vw.x=reinterpret_cast<float*>(base+off_x);
        vw.norm=reinterpret_cast<float*>(base+off_norm);
        vw.norm_fp16=reinterpret_cast<_Float16*>(base+off_norm_fp16);
        vw.q=reinterpret_cast<float*>(base+off_q);
        vw.k=reinterpret_cast<float*>(base+off_k);
        vw.v=reinterpret_cast<float*>(base+off_v);
        vw.att=reinterpret_cast<float*>(base+off_att);
        vw.tmp=reinterpret_cast<float*>(base+off_tmp);
        vw.dense=reinterpret_cast<float*>(base+off_dense);
        vw.gate=reinterpret_cast<float*>(base+off_gate);
        vw.gate_fp16=reinterpret_cast<_Float16*>(base+off_gate_fp16);
        vw.router=reinterpret_cast<float*>(base+off_router);
        vw.route_weights=reinterpret_cast<float*>(base+off_rw);
        vw.ids=reinterpret_cast<int32_t*>(base+off_ids);
        vw.exact=reinterpret_cast<float*>(base+off_exact);
        vw.exdown=reinterpret_cast<float*>(base+off_exdown);
        vw.next=reinterpret_cast<int32_t*>(base+off_next);
        vw.tokens=reinterpret_cast<uint32_t*>(base+off_tok);
        vw.positions=reinterpret_cast<uint32_t*>(base+off_pos);
        vw.tree_mask=reinterpret_cast<uint16_t*>(base+off_tmask);
        vw.tree_kv_base=reinterpret_cast<uint32_t*>(base+off_tbase);
        vw.router_sync=reinterpret_cast<uint32_t*>(base+off_rsync);
        vw.pending_h=reinterpret_cast<float*>(base+off_ph);
        vw.route_ws=base+off_rws;
        vw.attn_ws=base+off_aws;
        vw.lm_ws=base+off_lws;
        vw.route_ws_bytes=route_b;
        vw.attn_ws_bytes=attn_b;
        vw.lm_ws_bytes=lm_b;
        vw.total_slab_bytes=total;
        check(hipMemsetAsync(vw.router_sync,0,2u*sizeof(uint32_t),execution_stream));
        if(!dense_stream){
            check(hipStreamCreateWithFlags(&dense_stream,hipStreamNonBlocking));
            check(hipEventCreateWithFlags(&dense_ready,hipEventDisableTiming));
            check(hipEventCreateWithFlags(&dense_done,hipEventDisableTiming));
        }

        vw.h_stage=PinnedHostBuf(256u);
        auto* hb=static_cast<std::byte*>(vw.h_stage.p);
        vw.h_tokens=reinterpret_cast<uint32_t*>(hb+0u);
        vw.h_positions=reinterpret_cast<uint32_t*>(hb+64u);
        vw.h_tree_mask=reinterpret_cast<uint16_t*>(hb+128u);
        vw.h_tree_kv_base=reinterpret_cast<uint32_t*>(hb+160u);

        if(swa_needs_backup()){
            const size_t k_tok=kv_token_bytes(options.effective_kv_k_format(),8u,256u);
            const size_t v_tok=kv_token_bytes(options.effective_kv_v_format(),8u,256u);
            const size_t bbytes=25ull*size_t(kMaxB)*(k_tok+v_tok);
            vw.swa_backup_buf=Buffer(bbytes);
            vw.swa_backup_bytes=bbytes;
        }
        return vw.total_slab_bytes+vw.swa_backup_bytes;
    }
    float* ensure_verify_logit_buf(){
        if(!vw.logit_buf.p){
            const size_t lbytes=size_t(kMtp26B_MaxVerifyBatch)*size_t(V)*sizeof(float);
            vw.logit_buf=Buffer(lbytes);
            vw.logit_buf_bytes=lbytes;
        }
        return vw.logit_buf.f();
    }
    void backup_swa_slots(uint32_t session,uint32_t pos0,uint32_t B){
        swa_backup[session].active=false;
        if(!vw.swa_backup_buf.p || B==0u)return;
        const uint32_t lcap=local_capacity(options);
        if(pos0+B<=lcap)return;
        const size_t k_tok=kv_token_bytes(options.effective_kv_k_format(),8u,256u);
        const size_t v_tok=kv_token_bytes(options.effective_kv_v_format(),8u,256u);
        const size_t layer_stride=size_t(kMtp26B_MaxVerifyBatch)*(k_tok+v_tok);
        auto* dst_base=static_cast<std::byte*>(vw.swa_backup_buf.p);
        const uint32_t start_slot=pos0%lcap;
        const uint32_t first_run=std::min<uint32_t>(B,lcap-start_slot);
        const uint32_t second_run=B-first_run;
        uint32_t li=0;
        for(int l=0;l<30;++l){
            if(l%6==5)continue;
            auto* ck=static_cast<const std::byte*>(kv[session][l].first);
            auto* cv=static_cast<const std::byte*>(kv[session][l].second);
            auto* dk=dst_base+size_t(li)*layer_stride;
            auto* dv=dk+size_t(kMtp26B_MaxVerifyBatch)*k_tok;
            check(hipMemcpyAsync(dk,ck+size_t(start_slot)*k_tok,size_t(first_run)*k_tok,
                                 hipMemcpyDeviceToDevice,execution_stream));
            check(hipMemcpyAsync(dv,cv+size_t(start_slot)*v_tok,size_t(first_run)*v_tok,
                                 hipMemcpyDeviceToDevice,execution_stream));
            if(second_run>0u){
                check(hipMemcpyAsync(dk+size_t(first_run)*k_tok,ck,size_t(second_run)*k_tok,
                                     hipMemcpyDeviceToDevice,execution_stream));
                check(hipMemcpyAsync(dv+size_t(first_run)*v_tok,cv,size_t(second_run)*v_tok,
                                     hipMemcpyDeviceToDevice,execution_stream));
            }
            ++li;
        }
        swa_backup[session]={true,pos0,B,local_ring_valid_from[session]};
    }
    void restore_swa_slots(uint32_t session,uint32_t new_pos){
        if(!swa_backup[session].active)return;
        const auto sb=swa_backup[session];
        swa_backup[session].active=false;
        if(!vw.swa_backup_buf.p)return;
        if(new_pos<sb.pos0 || new_pos>=sb.pos0+sb.count)return;
        const uint32_t lcap=local_capacity(options);
        const uint32_t off=new_pos-sb.pos0;
        const uint32_t count=sb.count-off;
        const size_t k_tok=kv_token_bytes(options.effective_kv_k_format(),8u,256u);
        const size_t v_tok=kv_token_bytes(options.effective_kv_v_format(),8u,256u);
        const size_t layer_stride=size_t(kMtp26B_MaxVerifyBatch)*(k_tok+v_tok);
        auto* src_base=static_cast<const std::byte*>(vw.swa_backup_buf.p);
        const uint32_t start_slot=new_pos%lcap;
        const uint32_t first_run=std::min<uint32_t>(count,lcap-start_slot);
        const uint32_t second_run=count-first_run;
        uint32_t li=0;
        for(int l=0;l<30;++l){
            if(l%6==5)continue;
            auto* ck=static_cast<std::byte*>(kv[session][l].first);
            auto* cv=static_cast<std::byte*>(kv[session][l].second);
            auto* sk=src_base+size_t(li)*layer_stride+size_t(off)*k_tok;
            auto* sv=src_base+size_t(li)*layer_stride+size_t(kMtp26B_MaxVerifyBatch)*k_tok+size_t(off)*v_tok;
            check(hipMemcpyAsync(ck+size_t(start_slot)*k_tok,sk,size_t(first_run)*k_tok,
                                 hipMemcpyDeviceToDevice,execution_stream));
            check(hipMemcpyAsync(cv+size_t(start_slot)*v_tok,sv,size_t(first_run)*v_tok,
                                 hipMemcpyDeviceToDevice,execution_stream));
            if(second_run>0u){
                check(hipMemcpyAsync(ck,sk+size_t(first_run)*k_tok,size_t(second_run)*k_tok,
                                     hipMemcpyDeviceToDevice,execution_stream));
                check(hipMemcpyAsync(cv,sv+size_t(first_run)*v_tok,size_t(second_run)*v_tok,
                                     hipMemcpyDeviceToDevice,execution_stream));
            }
            ++li;
        }
        const uint32_t new_wm=(new_pos>lcap)?(new_pos-lcap):0u;
        local_ring_valid_from[session]=std::max(sb.prev_valid_from,new_wm);
    }
    void run_verify_layers_26b(uint32_t session,int B,uint32_t pos_upper_bound,
                               bool fast_fp16,bool is_tree,bool fused_greedy_argmax,
                               const uint32_t* tok_ptr,const uint32_t* pos_ptr,
                               const uint16_t* mask_ptr,const uint32_t* kv_base_ptr){
        const auto kv_k_fmt=options.effective_kv_k_format();
        const auto kv_v_fmt=options.effective_kv_v_format();
        const uint32_t lcap=local_capacity(options);
        const uint32_t gcap=use_paged_kv?global_pool_tokens:options.context;
        const auto vprec=fast_fp16?gpu::m26b::WmmaPrecision26B::fast_fp16
                                  :gpu::m26b::WmmaPrecision26B::two_pass;
        const bool parallel_dense=(dense_stream!=nullptr) && env_flag("G4_26B_VERIFY_PARALLEL_DENSE",true);

        gpu::embedding_batch_q4(embedding,tok_ptr,vw.x,int(V),int(H),B,execution_stream);
        gpu::scale(vw.x,std::sqrt(float(H)),vw.x,size_t(B)*H,execution_stream);
        gpu::m26b::rms_norm_26b(vw.x,static_cast<const float*>(layers[0].attn_norm_weight),
                                vw.norm,fast_fp16?vw.norm_fp16:nullptr,B,int(H),1e-6f,execution_stream);

        for(int l=0;l<30;++l){
            const auto& lw=layers[l];
            const bool full=(l%6==5);
            const int qh=16;
            const int kvh=full?2:8;
            const int dim=full?512:256;
            const int M_q=qh*dim;
            const int M_kv=kvh*dim;
            void* ck=kv[session][l].first;
            void* cv=kv[session][l].second;
            const uint32_t cap=full?gcap:lcap;

            gpu::m26b::Verify26BOptions vopts_norm{};
            vopts_norm.precision=vprec;
            vopts_norm.x_fp16=fast_fp16?vw.norm_fp16:nullptr;
            gpu::m26b::q4_verify_qkv_26b(
                lw.attn_q_weight,lw.attn_k_weight,full?nullptr:lw.attn_v_weight,
                vw.norm,vw.q,vw.k,full?nullptr:vw.v,
                M_q,M_kv,int(H),B,vopts_norm,execution_stream);

            gpu::m26b::qkv_norm_rope_kvstore_verify_26b(
                vw.q,vw.k,full?nullptr:vw.v,
                static_cast<const float*>(lw.attn_q_norm_weight),
                static_cast<const float*>(lw.attn_k_norm_weight),
                full?rope_factors:nullptr,
                ck,cv,kv_k_fmt,kv_v_fmt,
                pos_ptr,is_tree?kv_base_ptr:nullptr,
                B,qh,kvh,dim,cap,
                /*ring=*/!full,/*copy_v_from_k=*/full,
                1e-6f,full?1000000.0:10000.0,
                (full && use_paged_kv)?d_page_table:nullptr,
                (full && use_paged_kv)?max_logical_pages:0u,
                session,execution_stream);

            gpu::m26b::Attn26BParams ap{};
            ap.batch=B;
            ap.query_heads=qh;
            ap.kv_heads=kvh;
            ap.head_dim=dim;
            ap.capacity=cap;
            ap.position_upper_bound=full?pos_upper_bound:std::min<uint32_t>(pos_upper_bound,kLocalAttentionWindow);
            ap.kv_begin=0u;
            ap.window=full?0u:kLocalAttentionWindow;
            ap.ring=!full;
            ap.exclusive_kv_end=false;
            ap.splits=0;
            ap.page_table=(full && use_paged_kv)?d_page_table:nullptr;
            ap.page_table_stride=(full && use_paged_kv)?max_logical_pages:0u;
            ap.session=session;
            ap.d_tree_mask=is_tree?mask_ptr:nullptr;
            ap.d_tree_kv_base=is_tree?kv_base_ptr:nullptr;

            if(full){
                gpu::m26b::verify_attn_global_26b(vw.q,ck,cv,kv_k_fmt,kv_v_fmt,pos_ptr,
                                                  vw.att,vw.attn_ws,vw.attn_ws_bytes,ap,execution_stream);
            }else{
                gpu::m26b::verify_attn_local_26b(vw.q,ck,cv,kv_k_fmt,kv_v_fmt,pos_ptr,
                                                 vw.att,vw.attn_ws,vw.attn_ws_bytes,ap,execution_stream);
            }

            gpu::m26b::Verify26BOptions vopts_o{};
            vopts_o.precision=vprec;
            gpu::m26b::q4_verify_gemm_26b(lw.attn_output_weight,vw.att,vw.tmp,
                                          int(H),M_q,B,vopts_o,execution_stream);

            gpu::m26b::post_attn_norm_three_verify_26b(
                vw.tmp,vw.x,
                static_cast<const float*>(lw.post_attention_norm_weight),
                static_cast<const float*>(lw.ffn_norm_weight),
                static_cast<const float*>(lw.pre_ffw_norm_2_weight),
                static_cast<const float*>(lw.ffn_gate_inp_scale),
                vw.x,vw.norm,fast_fp16?vw.norm_fp16:nullptr,
                vw.tmp,vw.att,
                B,int(H),1e-6f,1.0f/std::sqrt(float(H)),execution_stream);

            // Fork Dense FFN onto dense_stream immediately after post_attn_norm_three so it overlaps
            // with Router + 1-CTA moe_compact_routes_26b + MoE inside the captured HIP Graph!
            hipStream_t d_stream=parallel_dense?dense_stream:execution_stream;
            if(parallel_dense){
                check(hipEventRecord(dense_ready,execution_stream));
                check(hipStreamWaitEvent(dense_stream,dense_ready,0));
            }
            gpu::m26b::Verify26BOptions vopts_gu{};
            vopts_gu.precision=vprec;
            vopts_gu.x_fp16=fast_fp16?vw.norm_fp16:nullptr;
            vopts_gu.out_fp16=fast_fp16?vw.gate_fp16:nullptr;
            gpu::m26b::q4_verify_gate_up_gelu_26b(
                lw.ffn_gate_weight,lw.ffn_up_weight,
                vw.norm,fast_fp16?nullptr:vw.gate,
                2112,int(H),B,vopts_gu,d_stream);

            gpu::m26b::Verify26BOptions vopts_dn{};
            vopts_dn.precision=vprec;
            vopts_dn.x_fp16=fast_fp16?vw.gate_fp16:nullptr;
            gpu::m26b::q4_verify_gemm_26b(
                lw.ffn_down_weight,fast_fp16?nullptr:vw.gate,vw.dense,
                int(H),2112,B,vopts_dn,d_stream);
            if(parallel_dense){
                check(hipEventRecord(dense_done,dense_stream));
            }

            // Fused vec4 Router + Top-8 (split into <=4 chunks so B=5..8 avoids scalar mv fallback).
            if(B<=4){
                gpu::fast_f32_router_top8(
                    static_cast<const float*>(lw.ffn_gate_inp_weight),vw.att,
                    vw.router,vw.ids,vw.route_weights,vw.router_sync,
                    128,int(H),B,int(H),execution_stream);
            }else{
                gpu::fast_f32_router_top8(
                    static_cast<const float*>(lw.ffn_gate_inp_weight),vw.att,
                    vw.router,vw.ids,vw.route_weights,vw.router_sync,
                    128,int(H),4,int(H),execution_stream);
                gpu::fast_f32_router_top8(
                    static_cast<const float*>(lw.ffn_gate_inp_weight),vw.att+size_t(4)*H,
                    vw.router+size_t(4)*128u,vw.ids+size_t(4)*8u,vw.route_weights+size_t(4)*8u,
                    vw.router_sync+1,128,int(H),B-4,int(H),execution_stream);
            }

            const void* const* gu_ptrs=offload.active?(offload.d_gu_ptrs+size_t(l)*128u):nullptr;
            const void* const* dn_ptrs=offload.active?(offload.d_dn_ptrs+size_t(l)*128u):nullptr;
            const void* gu_contig=offload.active?nullptr:lw.ffn_gate_up_exps_weight;
            const void* dn_contig=offload.active?nullptr:lw.ffn_down_exps_weight;

            gpu::m26b::moe_compact_routes_26b(
                vw.ids,vw.route_ws,vw.route_ws_bytes,B,128,8,gu_ptrs,execution_stream);
            gpu::m26b::verify_moe_gate_up_gelu_26b(
                gu_contig,gu_ptrs,vw.tmp,vw.route_ws,vw.exact,B,128,8,704,int(H),execution_stream);
            gpu::m26b::verify_moe_down_26b(
                dn_contig,dn_ptrs,vw.exact,
                static_cast<const float*>(lw.ffn_down_exps_scale),
                vw.route_ws,vw.exdown,B,128,8,int(H),704,execution_stream);

            if(parallel_dense){
                check(hipStreamWaitEvent(execution_stream,dense_done,0));
            }
            const float* next_norm_w=(l==29)?output_norm
                                            :static_cast<const float*>(layers[l+1].attn_norm_weight);
            gpu::m26b::moe_reduce_ffn_finish_verify_26b(
                vw.exdown,vw.route_weights,vw.dense,vw.x,
                static_cast<const float*>(lw.post_ffw_norm_1_weight),
                static_cast<const float*>(lw.post_ffw_norm_2_weight),
                static_cast<const float*>(lw.post_ffw_norm_weight),
                static_cast<const float*>(lw.layer_output_scale_weight),
                next_norm_w,vw.x,vw.norm,(fast_fp16 && l<29)?vw.norm_fp16:nullptr,
                B,8,int(H),1e-6f,execution_stream);
        }

        float* raw_logits_out=fused_greedy_argmax?nullptr:ensure_verify_logit_buf();
        gpu::m26b::q4_verify_lm_head_argmax_26b(
            embedding,vw.norm,int(V),int(H),B,
            vw.next,nullptr,nullptr,
            vw.lm_ws,vw.lm_ws_bytes,
            30.0f,/*nontemporal=*/true,raw_logits_out,execution_stream);
    }
    void launch_verify_graph_or_eager(uint32_t session,uint32_t B,uint32_t pos_upper_bound,
                                      bool is_tree,bool fused_greedy_argmax,
                                      const uint32_t* tok_ptr,const uint32_t* pos_ptr,
                                      const uint16_t* mask_ptr,const uint32_t* kv_base_ptr){
        if(!fused_greedy_argmax)(void)ensure_verify_logit_buf();
        const bool fast_fp16=verify_fast_fp16_enabled();
        if(options.decode_graph && options.dump_dir.empty()){
            uint32_t bucket=256u;
            while(bucket<pos_upper_bound)bucket*=2u;
            VerifyGraphKey key{};
            key.session=session;
            key.batch=B;
            key.bucket=bucket;
            key.fast_fp16=fast_fp16;
            key.paged_kv=use_paged_kv;
            key.offload_ptr=offload.active;
            key.is_tree=is_tree;
            key.fused_argmax=fused_greedy_argmax;
            key.tok_ptr=reinterpret_cast<uintptr_t>(tok_ptr);
            key.pos_ptr=reinterpret_cast<uintptr_t>(pos_ptr);
            key.mask_ptr=reinterpret_cast<uintptr_t>(mask_ptr);
            key.kv_base_ptr=reinterpret_cast<uintptr_t>(kv_base_ptr);
            auto it=verify_graphs.find(key);
            if(it==verify_graphs.end()){
                hipGraph_t graph=nullptr;
                check(hipStreamBeginCapture(execution_stream,hipStreamCaptureModeThreadLocal));
                try{
                    run_verify_layers_26b(session,int(B),bucket,fast_fp16,is_tree,fused_greedy_argmax,
                                          tok_ptr,pos_ptr,mask_ptr,kv_base_ptr);
                }catch(...){
                    (void)hipStreamEndCapture(execution_stream,&graph);
                    if(graph)(void)hipGraphDestroy(graph);
                    throw;
                }
                check(hipStreamEndCapture(execution_stream,&graph));
                hipGraphExec_t exec=nullptr;
                const hipError_t st=hipGraphInstantiate(&exec,graph,nullptr,nullptr,0);
                (void)hipGraphDestroy(graph);
                check(st);
                it=verify_graphs.emplace(key,exec).first;
            }
            check(hipGraphLaunch(it->second,execution_stream));
        }else{
            run_verify_layers_26b(session,int(B),pos_upper_bound,fast_fp16,is_tree,fused_greedy_argmax,
                                  tok_ptr,pos_ptr,mask_ptr,kv_base_ptr);
        }
    }
    void rollback_kv(uint32_t session,uint32_t new_pos){
        require_model_healthy();
        if(session>=positions.size())throw std::out_of_range("session ID");
        if(new_pos>positions[session])throw std::invalid_argument("rollback_kv new_pos exceeds current KV position");
        restore_swa_slots(session,new_pos);
        if(use_paged_kv){
            const uint32_t need=kv_pages_for_tokens(new_pos);
            auto& sp=session_global_pages[session];
            while(sp.size()>need){
                push_free_global_page(sp.back());
                sp.pop_back();
            }
        }
        positions[session]=new_pos;
        valid_logits=false;batch_rows=0;
    }
    void compact_tree_kv(uint32_t session,uint32_t pos0,std::span<const uint32_t> accepted_node_indices){
        require_model_healthy();
        if(session>=positions.size())throw std::out_of_range("session ID");
        if(accepted_node_indices.empty() || accepted_node_indices.size()>kMtp26B_MaxVerifyBatch)
            throw std::invalid_argument("compact_tree_kv accepted_node_indices must have 1..8 elements");
        if(accepted_node_indices[0]!=0u)
            throw std::invalid_argument("compact_tree_kv must begin with root node 0");
        const uint32_t cur_pos=positions[session];
        for(size_t k=0;k<accepted_node_indices.size();++k){
            if(k>0 && accepted_node_indices[k]<=accepted_node_indices[k-1])
                throw std::invalid_argument("compact_tree_kv node indices must be strictly increasing");
            if(accepted_node_indices[k]>=kMtp26B_MaxVerifyBatch || pos0+accepted_node_indices[k]>=cur_pos)
                throw std::invalid_argument("compact_tree_kv node index out of range");
        }
        std::array<uint32_t,7> src_off{};
        std::array<uint32_t,7> dst_off{};
        int num_moves=0;
        for(uint32_t k=0;k<uint32_t(accepted_node_indices.size());++k){
            const uint32_t node_idx=accepted_node_indices[k];
            if(node_idx==k)continue;
            src_off[size_t(num_moves)]=node_idx;
            dst_off[size_t(num_moves)]=k;
            ++num_moves;
        }
        if(num_moves>0){
            std::array<void*,30> lk{};
            std::array<void*,30> lv{};
            std::array<uint8_t,30> is_g{};
            for(int l=0;l<30;++l){
                lk[size_t(l)]=kv[session][l].first;
                lv[size_t(l)]=kv[session][l].second;
                is_g[size_t(l)]=(l%6==5)?1u:0u;
            }
            gpu::m26b::compact_kv_slots_26b(
                lk.data(),lv.data(),is_g.data(),30,
                options.effective_kv_k_format(),options.effective_kv_v_format(),
                local_capacity(options),use_paged_kv?global_pool_tokens:options.context,
                use_paged_kv?d_page_table:nullptr,use_paged_kv?max_logical_pages:0u,
                session,pos0,src_off.data(),dst_off.data(),num_moves,execution_stream);
        }
        rollback_kv(session,pos0+uint32_t(accepted_node_indices.size()));
    }
};

// Polymorphic Gemma 4 26B-A4B MoE engine with dedicated MTP speculative decoding host.
class Gemma4_26B_Engine final : public IModelEngine, public Gemma4_26B_MtpHost {
public:
    explicit Gemma4_26B_Engine(const GgufReader& r,ModelOptions o)
        : impl_(r,std::move(o)), mtp_queue_(impl_.options.sessions) {}
    ~Gemma4_26B_Engine() override {
        if(impl_.execution_stream)(void)hipStreamSynchronize(impl_.execution_stream);
        mtp_.reset();
    }
    const ModelInspection& inspection() const override{return impl_.plan;}
    bool healthy() const noexcept override{
        return impl_.model_corrupted_reason.load(std::memory_order_acquire)==nullptr;
    }
    Model::PagedKvStats paged_kv_stats() const override{
        Model::PagedKvStats st{};
        st.enabled=impl_.use_paged_kv;
        st.page_tokens=kKvPageTokens;
        st.total_pages=impl_.global_pool_pages;
        st.free_pages=uint32_t(impl_.free_global_pages.size());
        if(impl_.elastic.active){
            st.free_pages+=impl_.elastic.evictable_slabs_remaining()*impl_.elastic.geom.pages_per_slab;
        }
        st.session_pages.resize(impl_.options.sessions,0);
        if(st.enabled)for(uint32_t s=0;s<impl_.options.sessions;++s)
            st.session_pages[s]=uint32_t(impl_.session_global_pages[s].size());
        return st;
    }
    Model::ElasticStats elastic_stats() const override{
        Model::ElasticStats st{};
        st.active=impl_.elastic.active;
        if(!st.active)return st;
        st.pre_mirrored=impl_.elastic.pre_mirrored;
        st.total_slabs=impl_.elastic.total_phys_slabs;
        st.expert_slabs=uint32_t(impl_.elastic.exp_slabs.size());
        st.evicted_slabs=impl_.elastic.evicted_slabs;
        st.active_offloaded_experts=impl_.offload.active_cold_count;
        st.mapped_kv_pages=impl_.elastic.mapped_kv_slabs*impl_.elastic.geom.pages_per_slab;
        st.max_kv_pages=impl_.global_pool_pages;
        st.evictions=impl_.elastic.evictions;
        st.promotions=impl_.elastic.promotions;
        return st;
    }
    uint32_t reclaim_elastic_expert_slabs(bool force) override{
        return impl_.reclaim_elastic_expert_slabs(force);
    }
    std::optional<std::chrono::steady_clock::time_point> elastic_reclaim_deadline() const noexcept override{
        return impl_.elastic_reclaim_deadline();
    }
    void set_sampling(const SamplingOptions& s) override{
        validate_sampling_options(s);
        impl_.options.sampling=s;
        for(auto& ss:impl_.session_sampling)ss=s;
    }
    void set_session_sampling(uint32_t session,const SamplingOptions& s) override{
        if(session>=impl_.session_sampling.size())throw std::out_of_range("session ID");
        validate_sampling_options(s);
        impl_.session_sampling[session]=s;
    }
    SamplingOptions session_sampling(uint32_t session) const override{
        return impl_.session_sampling.at(session);
    }
    void reset(uint32_t s) override{
        if(s<mtp_queue_.size())mtp_queue_[s].clear();
        impl_.reset(s);
        if(mtp_)mtp_->on_session_reset(s);
    }
    uint32_t local_cache_capacity() const override{return local_capacity(impl_.options);}
    uint32_t multimodal_staging_capacity() const noexcept override{return impl_.mm_staging_tokens;}
    uint32_t hidden_dim() const noexcept override{return H;}
    hipStream_t execution_stream() const noexcept override{return impl_.execution_stream;}
    uint32_t rebalance_expert_cache() override{return impl_.rebalance_expert_cache();}
    bool can_truncate(uint32_t s,uint32_t new_pos) const override{
        if(impl_.model_corrupted_reason.load(std::memory_order_acquire) || s>=impl_.positions.size() || impl_.failed_sessions[s])return false;
        const uint32_t cur=position(s);
        if(new_pos>cur)return false;
        if(new_pos==0)return true;
        if(!Model::is_valid_image_boundary(new_pos,impl_.session_image_spans[s]))return false;
        return impl_.local_ring_valid_from[s]<=local_attention_begin(new_pos);
    }
    void truncate(uint32_t s,uint32_t new_pos,std::span<const uint32_t> retained_prefix_tail) override{
        flush_mtp_lookahead(s);
        impl_.truncate(s,new_pos,retained_prefix_tail);
    }
    uint32_t position(uint32_t s) const override{
        if(s>=impl_.positions.size())throw std::out_of_range("session ID");
        if(mtp_queue_[s].active)return mtp_queue_[s].logical_pos;
        return impl_.positions[s];
    }
    bool is_stop(uint32_t t) const noexcept override{
        return std::find(impl_.stop_ids.begin(),impl_.stop_ids.end(),t)!=impl_.stop_ids.end();
    }
    void attach_mtp(const GgufReader& mtp_gguf,const MtpOptions& opts={}) override{
        impl_.require_model_healthy();
        for(uint32_t s=0;s<impl_.options.sessions;++s)flush_mtp_lookahead(s);
        check(hipStreamSynchronize(impl_.execution_stream));
        const uint64_t verify_bytes=impl_.ensure_verify_workspace();
        mtp_=make_mtp_assistant_26b(*this,mtp_gguf,opts);
        const auto st=mtp_->stats();
        impl_.plan.mtp_weight_bytes=st.weight_bytes;
        impl_.plan.mtp_scratch_bytes=st.scratch_bytes+verify_bytes;
    }
    bool has_mtp() const noexcept override{return mtp_!=nullptr;}
    MtpStats mtp_stats() const override{
        if(!mtp_)return {};
        auto st=mtp_->stats();
        st.scratch_bytes+=impl_.vw.total_slab_bytes+impl_.vw.swa_backup_bytes+impl_.vw.logit_buf_bytes;
        return st;
    }
    uint32_t step(uint32_t s,uint32_t t) override{
        impl_.require_model_healthy();
        if(s>=impl_.positions.size())throw std::out_of_range("session ID");
        if(impl_.failed_sessions[s])throw std::logic_error("session execution failed; reset required");
        if(mtp_queue_[s].active){
            auto& q=mtp_queue_[s];
            if(t==q.expected_input && q.cursor<q.tokens.size()){
                const uint32_t out=q.tokens[q.cursor++];
                q.logical_pos+=1u;
                if(q.cursor>=q.tokens.size())q.clear();
                else q.expected_input=out;
                return out;
            }
            flush_mtp_lookahead(s);
        }
        if(mtp_ && impl_.options.dump_dir.empty()){
            const uint32_t pos0=impl_.positions[s];
            validate_request(impl_.options.context-pos0,std::span<const uint32_t>(&t,1),0);
            const uint32_t b_safe=impl_.max_safe_verify_batch(pos0);
            const uint32_t rem=std::min<uint32_t>(impl_.options.context-pos0,b_safe);
            const uint32_t max_need=std::min<uint32_t>(kMtp26B_MaxVerifyBatch,rem);
            const bool tree_blocked=mtp_->options().use_tree && b_safe<kMtp26B_MaxVerifyBatch;
            if(!tree_blocked && rem>=2u && impl_.pending_h_valid[s] && !impl_.offload.has_any_cold() &&
               !impl_.would_trigger_elastic_eviction(s,pos0+max_need)){
                auto emitted=mtp_->step_burst(s,t,rem,impl_.session_sampling[s]);
                if(emitted.empty())throw std::runtime_error("26B MTP step_burst returned empty token list");
                const uint32_t first=emitted[0];
                if(emitted.size()>1u){
                    auto& q=mtp_queue_[s];
                    q.active=true;
                    q.expected_input=first;
                    q.logical_pos=pos0+1u;
                    q.cursor=0;
                    q.tokens.assign(emitted.begin()+1,emitted.end());
                }
                return first;
            }
        }
        return step_target_single(s,t);
    }
    std::vector<uint32_t> step_burst(uint32_t s,uint32_t t,uint32_t max_remaining) override{
        impl_.require_model_healthy();
        if(s>=impl_.positions.size())throw std::out_of_range("session ID");
        if(impl_.failed_sessions[s])throw std::logic_error("session execution failed; reset required");
        if(max_remaining==0u)return {};
        if(mtp_queue_[s].active){
            auto& q=mtp_queue_[s];
            if(t==q.expected_input && q.cursor<q.tokens.size()){
                std::vector<uint32_t> out;
                const size_t avail=q.tokens.size()-q.cursor;
                const size_t take=std::min<size_t>(avail,size_t(max_remaining));
                out.reserve(take);
                for(size_t i=0;i<take;++i){
                    const uint32_t tok=q.tokens[q.cursor++];
                    q.logical_pos+=1u;
                    out.push_back(tok);
                    if(is_stop(tok))break;
                }
                if(q.cursor>=q.tokens.size())q.clear();
                else q.expected_input=out.back();
                return out;
            }
            flush_mtp_lookahead(s);
        }
        if(mtp_ && impl_.options.dump_dir.empty()){
            const uint32_t pos0=impl_.positions[s];
            validate_request(impl_.options.context-pos0,std::span<const uint32_t>(&t,1),0);
            const uint32_t b_safe=impl_.max_safe_verify_batch(pos0);
            const uint32_t rem=std::min<uint32_t>({impl_.options.context-pos0,max_remaining,b_safe});
            const uint32_t max_need=std::min<uint32_t>({kMtp26B_MaxVerifyBatch,impl_.options.context-pos0,b_safe});
            const bool tree_blocked=mtp_->options().use_tree && b_safe<kMtp26B_MaxVerifyBatch;
            if(!tree_blocked && rem>=2u && impl_.pending_h_valid[s] && !impl_.offload.has_any_cold() &&
               !impl_.would_trigger_elastic_eviction(s,pos0+max_need)){
                auto emitted=mtp_->step_burst(s,t,rem,impl_.session_sampling[s]);
                if(emitted.empty())throw std::runtime_error("26B MTP step_burst returned empty token list");
                return emitted;
            }
        }
        return {step_target_single(s,t)};
    }
    std::vector<uint32_t> step_batch(std::span<const DecodeInput> inputs) override{
        impl_.require_model_healthy();
        if(inputs.empty() || inputs.size()>impl_.options.sessions)
            throw std::invalid_argument("batch size must be 1..configured sessions");
        if(inputs.size()==1u && mtp_ && impl_.options.dump_dir.empty()){
            return {step(inputs[0].session,inputs[0].token)};
        }
        for(const auto& in:inputs){
            if(in.session<impl_.options.sessions)flush_mtp_lookahead(in.session);
        }
        return impl_.append_batch(inputs);
    }
    std::vector<uint32_t> decode_fixed(uint32_t session,uint32_t token,uint32_t steps) override{
        if(session<mtp_queue_.size())flush_mtp_lookahead(session);
        return impl_.decode_fixed(session,token,steps);
    }
    std::vector<float> batch_logits() const override{
        if(!impl_.batch_rows)throw std::logic_error("no completed batch logits");
        std::vector<float> result(size_t(impl_.batch_rows)*V);
        check(hipMemcpy(result.data(),impl_.logit,result.size()*sizeof(float),hipMemcpyDeviceToHost));
        return result;
    }
    uint32_t prefill(uint32_t s,std::span<const uint32_t> tokens,std::span<float> raw_logits={}) override{
        if(s<mtp_queue_.size())flush_mtp_lookahead(s);
        return impl_.append(s,tokens,true,raw_logits);
    }
    uint32_t prefill_with_logits(uint32_t s,std::span<const uint32_t> tokens,
                                 const PrefillLogitSink& sink) override{
        if(!sink || impl_.options.prefill_backend!=PrefillBackend::wmma ||
           tokens.size()>impl_.options.prefill_chunk || !impl_.options.dump_dir.empty() || mtp_)
            throw std::invalid_argument("all-token logits require a sink and one WMMA text chunk without layer dumps or MTP");
        return impl_.append(s,tokens,true,{},sink);
    }
    uint32_t prefill_multimodal(uint32_t s,std::span<const uint32_t> tokens,
                                std::span<const ImageEmbeddingSpan> image_spans,
                                std::span<float> raw_logits={}) override{
        if(s<mtp_queue_.size())flush_mtp_lookahead(s);
        return impl_.append_multimodal(s,tokens,image_spans,raw_logits);
    }
    uint32_t sample_prefill_logits(uint32_t s,std::span<const float> raw_logits) override{
        if(s<mtp_queue_.size())flush_mtp_lookahead(s);
        return impl_.sample_prefill_logits(s,raw_logits);
    }
    GenerationResult generate(uint32_t s,std::span<const uint32_t> prompt,uint32_t n) override{
        validate_request(impl_.options.context,prompt,n);reset(s);GenerationResult result;
        if(!n)return result;
        result.tokens.reserve(n);
        auto start=std::chrono::steady_clock::now();
        uint32_t token=prefill(s,prompt);
        auto prefilled=std::chrono::steady_clock::now();
        result.prefill_seconds=std::chrono::duration<double>(prefilled-start).count();
        result.tokens.push_back(token);
        if(is_stop(token)){
            result.stopped_eos=true;
            result.decode_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-prefilled).count();
            return result;
        }
        if(mtp_ && impl_.options.dump_dir.empty()){
            while(result.tokens.size()<n){
                const uint32_t pos0=impl_.positions[s];
                const uint32_t b_safe=impl_.max_safe_verify_batch(pos0);
                const uint32_t rem=std::min<uint32_t>(n-uint32_t(result.tokens.size()),b_safe);
                const uint32_t max_need=std::min<uint32_t>({kMtp26B_MaxVerifyBatch,impl_.options.context-pos0,b_safe});
                const bool tree_blocked=mtp_->options().use_tree && b_safe<kMtp26B_MaxVerifyBatch;
                if(tree_blocked || rem<2u || !impl_.pending_h_valid[s] || impl_.offload.has_any_cold() ||
                   impl_.would_trigger_elastic_eviction(s,pos0+max_need)){
                    token=step_target_single(s,token);
                    result.tokens.push_back(token);
                    if(is_stop(token)){result.stopped_eos=true;break;}
                    continue;
                }
                auto emitted=mtp_->step_burst(s,token,rem,impl_.session_sampling[s]);
                if(emitted.empty())throw std::runtime_error("26B MTP step_burst returned empty tokens");
                for(uint32_t tok:emitted){
                    result.tokens.push_back(tok);
                    token=tok;
                    if(is_stop(tok)){result.stopped_eos=true;break;}
                    if(result.tokens.size()>=n)break;
                }
                if(result.stopped_eos)break;
            }
        }else{
            while(result.tokens.size()<n){
                token=step_target_single(s,token);
                result.tokens.push_back(token);
                if(is_stop(token)){result.stopped_eos=true;break;}
            }
        }
        result.decode_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-prefilled).count();
        return result;
    }
    std::vector<GenerationResult> generate_batch(std::span<const GenerationRequest> requests) override{
        if(requests.empty() || requests.size()>impl_.options.sessions)
            throw std::invalid_argument("generation batch exceeds configured sessions");
        std::array<bool,4> seen{};
        std::array<size_t,4> result_index{};
        for(size_t i=0;i<requests.size();++i){
            const auto& request=requests[i];
            if(request.session>=impl_.options.sessions || seen[request.session])
                throw std::invalid_argument("invalid or duplicate generation session");
            seen[request.session]=true;
            result_index[request.session]=i;
            validate_request(impl_.options.context,request.prompt,request.max_output);
        }
        if(requests.size()==1){
            const auto& r=requests.front();
            return {generate(r.session,r.prompt,r.max_output)};
        }
        using Clock=std::chrono::steady_clock;
        std::vector<GenerationResult> results(requests.size());
        std::vector<DecodeInput> active;
        active.reserve(requests.size());
        for(size_t i=0;i<requests.size();++i)reset(requests[i].session);
        for(size_t i=0;i<requests.size();++i){
            const auto& r=requests[i];
            auto& result=results[i];
            if(!r.max_output)continue;
            result.tokens.reserve(r.max_output);
            const auto start=Clock::now();
            const uint32_t token=prefill(r.session,r.prompt);
            result.prefill_seconds=std::chrono::duration<double>(Clock::now()-start).count();
            result.tokens.push_back(token);
            result.stopped_eos=is_stop(token);
            if(!result.stopped_eos && r.max_output>1)active.push_back({r.session,token});
        }
        const auto start=Clock::now();
        while(!active.empty()){
            const auto tokens=step_batch(active);
            const auto elapsed=std::chrono::duration<double>(Clock::now()-start).count();
            size_t live=0;
            for(size_t row=0;row<active.size();++row){
                const auto session=active[row].session;
                const auto i=result_index[session];
                auto& result=results[i];
                result.tokens.push_back(tokens[row]);
                result.stopped_eos=is_stop(tokens[row]);
                result.decode_seconds=elapsed;
                if(!result.stopped_eos && result.tokens.size()<requests[i].max_output)
                    active[live++]={session,tokens[row]};
            }
            active.resize(live);
        }
        return results;
    }
    std::vector<float> logits() const override{
        if(!impl_.valid_logits)throw std::logic_error("no completed step logits");
        std::vector<float> v(V);check(hipMemcpy(v.data(),impl_.logit,V*4,hipMemcpyDeviceToHost));return v;
    }
    std::vector<float> forward_logits(uint32_t session,uint32_t token) override{
        if(session<mtp_queue_.size())flush_mtp_lookahead(session);
        step_target_single(session,token);
        return logits();
    }
    std::vector<float> final_hidden() const override{
        if(!impl_.valid_logits)throw std::logic_error("no completed step hidden state");
        std::vector<float> result(H);check(hipMemcpy(result.data(),impl_.norm,H*4,hipMemcpyDeviceToHost));return result;
    }

    // ========================================================================
    // Gemma4_26B_MtpHost interface
    // ========================================================================
    uint32_t context_length() const noexcept override{return impl_.options.context;}
    uint32_t sessions() const noexcept override{return impl_.options.sessions;}
    bool is_offload_active() const noexcept override{return impl_.offload.has_any_cold();}
    std::span<const uint32_t> recent_tokens(uint32_t session) const override{
        if(session>=impl_.session_recent_tokens.size())throw std::out_of_range("session ID");
        return impl_.session_recent_tokens[session];
    }
    void commit_recent_tokens(uint32_t session,std::span<const uint32_t> tokens) override{
        if(session>=impl_.session_recent_tokens.size())throw std::out_of_range("session ID");
        impl_.record_recent_tokens(session,tokens);
    }
    const void* target_token_embd_q4() const noexcept override{return impl_.embedding;}
    const float* target_rope_freqs() const noexcept override{return impl_.rope_factors;}
    KvLayerView26B kv_layer_view_28(uint32_t session) const override{
        if(session>=impl_.kv.size())throw std::out_of_range("session ID");
        KvLayerView26B v{};
        v.is_global=false;
        v.ring=true;
        v.paged=false;
        v.kv_heads=8;
        v.head_dim=256;
        v.window=kLocalAttentionWindow;
        v.capacity=local_capacity(impl_.options);
        v.k_fmt=impl_.options.effective_kv_k_format();
        v.v_fmt=impl_.options.effective_kv_v_format();
        v.cache_k=impl_.kv[session][28].first;
        v.cache_v=impl_.kv[session][28].second;
        v.page_table=nullptr;
        v.page_table_stride=0;
        v.session=session;
        v.rope_base=10000.0;
        return v;
    }
    KvLayerView26B kv_layer_view_29(uint32_t session) const override{
        if(session>=impl_.kv.size())throw std::out_of_range("session ID");
        KvLayerView26B v{};
        v.is_global=true;
        v.ring=false;
        v.paged=impl_.use_paged_kv;
        v.kv_heads=2;
        v.head_dim=512;
        v.window=0;
        v.capacity=impl_.use_paged_kv?impl_.global_pool_tokens:impl_.options.context;
        v.k_fmt=impl_.options.effective_kv_k_format();
        v.v_fmt=impl_.options.effective_kv_v_format();
        v.cache_k=impl_.kv[session][29].first;
        v.cache_v=impl_.kv[session][29].second;
        v.page_table=impl_.use_paged_kv?impl_.d_page_table:nullptr;
        v.page_table_stride=impl_.use_paged_kv?impl_.max_logical_pages:0u;
        v.session=session;
        v.rope_base=1000000.0;
        return v;
    }
    const float* pending_hidden_device(uint32_t session) const override{
        if(session>=impl_.pending_h_valid.size())throw std::out_of_range("session ID");
        if(!impl_.vw.pending_h || !impl_.pending_h_valid[session])return nullptr;
        return impl_.vw.pending_h+size_t(session)*H;
    }
    void set_pending_hidden_device(uint32_t session,const float* d_h2816) override{
        if(session>=impl_.pending_h_valid.size())throw std::out_of_range("session ID");
        if(!d_h2816 || !impl_.vw.pending_h){
            impl_.pending_h_valid[session]=false;
            return;
        }
        check(hipMemcpyAsync(impl_.vw.pending_h+size_t(session)*H,d_h2816,
                             H*sizeof(float),hipMemcpyDeviceToDevice,impl_.execution_stream));
        impl_.pending_h_valid[session]=true;
    }
    void invalidate_pending_hidden(uint32_t session) noexcept override{
        if(session<impl_.pending_h_valid.size())impl_.pending_h_valid[session]=false;
    }
    uint32_t step_target_single(uint32_t session,uint32_t token) override{
        return impl_.append(session,std::span<const uint32_t>(&token,1));
    }
    VerifyResult26B step_verify(uint32_t session,std::span<const uint32_t> tokens,
                                bool fused_greedy_argmax=false) override{
        impl_.require_model_healthy();
        if(session>=impl_.positions.size())throw std::out_of_range("session ID");
        if(impl_.failed_sessions[session])throw std::logic_error("session execution failed; reset required");
        if(tokens.empty() || tokens.size()>kMtp26B_MaxVerifyBatch)
            throw std::invalid_argument("26B step_verify batch must be in 1..8");
        if(impl_.offload.has_any_cold())
            throw std::logic_error("26B step_verify requires 0/128 cold offloaded experts");
        (void)impl_.ensure_verify_workspace();
        const uint32_t pos0=impl_.positions[session];
        validate_request(impl_.options.context-pos0,tokens,0);
        const uint32_t B=uint32_t(tokens.size());
        const std::pair<uint32_t,uint32_t> page_req{session,pos0+B};
        impl_.ensure_global_pages_batch(std::span(&page_req,1));
        if(impl_.offload.has_any_cold())
            throw std::logic_error("26B step_verify aborted: elastic VMM evicted cold experts");

        for(uint32_t i=0;i<B;++i){
            impl_.vw.h_tokens[i]=tokens[i];
            impl_.vw.h_positions[i]=pos0+i;
        }
        impl_.valid_logits=false;impl_.batch_rows=0;
        try{
            impl_.backup_swa_slots(session,pos0,B);
            check(hipMemcpyAsync(impl_.vw.tokens,impl_.vw.h_tokens,B*sizeof(uint32_t),
                                 hipMemcpyHostToDevice,impl_.execution_stream));
            check(hipMemcpyAsync(impl_.vw.positions,impl_.vw.h_positions,B*sizeof(uint32_t),
                                 hipMemcpyHostToDevice,impl_.execution_stream));
            impl_.launch_verify_graph_or_eager(session,B,pos0+B,/*is_tree=*/false,fused_greedy_argmax,
                                               impl_.vw.tokens,impl_.vw.positions,nullptr,nullptr);
            impl_.positions[session]=pos0+B;
            impl_.advance_local_ring_watermark(session,pos0+B);

            VerifyResult26B out{};
            out.d_logits=fused_greedy_argmax?nullptr:impl_.vw.logit_buf.f();
            out.d_greedy_ids=fused_greedy_argmax?impl_.vw.next:nullptr;
            out.d_hidden=impl_.vw.norm;
            out.batch=B;
            out.start_pos=pos0;
            return out;
        }catch(...){
            impl_.failed_sessions[session]=true;
            (void)hipStreamSynchronize(impl_.execution_stream);
            throw;
        }
    }
    VerifyResult26B step_verify_tree(uint32_t session,const TreeVerifyBatch26B& batch,
                                     bool fused_greedy_argmax=false) override{
        impl_.require_model_healthy();
        if(session>=impl_.positions.size())throw std::out_of_range("session ID");
        if(impl_.failed_sessions[session])throw std::logic_error("session execution failed; reset required");
        if(batch.count==0 || batch.count>kMtp26B_MaxVerifyBatch)
            throw std::invalid_argument("26B step_verify_tree count must be in 1..8");
        if(impl_.offload.has_any_cold())
            throw std::logic_error("26B step_verify_tree requires 0/128 cold offloaded experts");
        (void)impl_.ensure_verify_workspace();
        const uint32_t pos0=impl_.positions[session];
        const uint32_t B=batch.count;
        if(B>impl_.options.context-pos0)throw std::invalid_argument("26B step_verify_tree exceeds context capacity");
        if(batch.positions[0]!=pos0 || (batch.attention_mask[0]&1u)==0u)
            throw std::invalid_argument("26B step_verify_tree node 0 must be root at pos0 with bit 0 set");
        uint32_t max_pos=pos0;
        for(uint32_t i=0;i<B;++i){
            if(batch.tokens[i]>=V)throw std::invalid_argument("26B step_verify_tree token out of range");
            if(batch.positions[i]<pos0 || batch.positions[i]>=impl_.options.context)
                throw std::invalid_argument("26B step_verify_tree position out of range");
            if(batch.positions[i]>max_pos)max_pos=batch.positions[i];
            impl_.vw.h_tokens[i]=batch.tokens[i];
            impl_.vw.h_positions[i]=batch.positions[i];
            impl_.vw.h_tree_mask[i]=batch.attention_mask[i];
        }
        *impl_.vw.h_tree_kv_base=pos0;
        const uint32_t needed_slots=std::max(pos0+B,max_pos+1u);
        const std::pair<uint32_t,uint32_t> page_req{session,needed_slots};
        impl_.ensure_global_pages_batch(std::span(&page_req,1));
        if(impl_.offload.has_any_cold())
            throw std::logic_error("26B step_verify_tree aborted: elastic VMM evicted cold experts");

        impl_.valid_logits=false;impl_.batch_rows=0;
        try{
            impl_.backup_swa_slots(session,pos0,B);
            check(hipMemcpyAsync(impl_.vw.tokens,impl_.vw.h_tokens,B*sizeof(uint32_t),
                                 hipMemcpyHostToDevice,impl_.execution_stream));
            check(hipMemcpyAsync(impl_.vw.positions,impl_.vw.h_positions,B*sizeof(uint32_t),
                                 hipMemcpyHostToDevice,impl_.execution_stream));
            check(hipMemcpyAsync(impl_.vw.tree_mask,impl_.vw.h_tree_mask,B*sizeof(uint16_t),
                                 hipMemcpyHostToDevice,impl_.execution_stream));
            check(hipMemcpyAsync(impl_.vw.tree_kv_base,impl_.vw.h_tree_kv_base,sizeof(uint32_t),
                                 hipMemcpyHostToDevice,impl_.execution_stream));
            impl_.launch_verify_graph_or_eager(session,B,needed_slots,/*is_tree=*/true,fused_greedy_argmax,
                                               impl_.vw.tokens,impl_.vw.positions,
                                               impl_.vw.tree_mask,impl_.vw.tree_kv_base);
            impl_.positions[session]=pos0+B;
            impl_.advance_local_ring_watermark(session,pos0+B);

            VerifyResult26B out{};
            out.d_logits=fused_greedy_argmax?nullptr:impl_.vw.logit_buf.f();
            out.d_greedy_ids=fused_greedy_argmax?impl_.vw.next:nullptr;
            out.d_hidden=impl_.vw.norm;
            out.batch=B;
            out.start_pos=pos0;
            return out;
        }catch(...){
            impl_.failed_sessions[session]=true;
            (void)hipStreamSynchronize(impl_.execution_stream);
            throw;
        }
    }
    VerifyResult26B step_verify_tree_device(uint32_t session,const DeviceTreeVerify26B& batch,
                                            bool fused_greedy_argmax=false) override{
        impl_.require_model_healthy();
        if(session>=impl_.positions.size())throw std::out_of_range("session ID");
        if(impl_.failed_sessions[session])throw std::logic_error("session execution failed; reset required");
        if(batch.count==0 || batch.count>kMtp26B_MaxVerifyBatch)
            throw std::invalid_argument("26B step_verify_tree_device count must be in 1..8");
        if(!batch.d_tokens || !batch.d_positions || !batch.d_tree_mask || !batch.d_tree_kv_base)
            throw std::invalid_argument("26B step_verify_tree_device requires non-null device buffers");
        if(impl_.offload.has_any_cold())
            throw std::logic_error("26B step_verify_tree_device requires 0/128 cold offloaded experts");
        (void)impl_.ensure_verify_workspace();
        const uint32_t pos0=impl_.positions[session];
        const uint32_t B=batch.count;
        const uint32_t needed_delta=std::max(B,batch.max_depth+1u);
        if(needed_delta>impl_.options.context-pos0)
            throw std::invalid_argument("26B step_verify_tree_device exceeds context capacity");
        const uint32_t needed_slots=pos0+needed_delta;
        const std::pair<uint32_t,uint32_t> page_req{session,needed_slots};
        impl_.ensure_global_pages_batch(std::span(&page_req,1));
        if(impl_.offload.has_any_cold())
            throw std::logic_error("26B step_verify_tree_device aborted: elastic VMM evicted cold experts");

        impl_.valid_logits=false;impl_.batch_rows=0;
        try{
            impl_.backup_swa_slots(session,pos0,B);
            impl_.launch_verify_graph_or_eager(session,B,needed_slots,/*is_tree=*/true,fused_greedy_argmax,
                                               batch.d_tokens,batch.d_positions,
                                               batch.d_tree_mask,batch.d_tree_kv_base);
            impl_.positions[session]=pos0+B;
            impl_.advance_local_ring_watermark(session,pos0+B);

            VerifyResult26B out{};
            out.d_logits=fused_greedy_argmax?nullptr:impl_.vw.logit_buf.f();
            out.d_greedy_ids=fused_greedy_argmax?impl_.vw.next:nullptr;
            out.d_hidden=impl_.vw.norm;
            out.batch=B;
            out.start_pos=pos0;
            return out;
        }catch(...){
            impl_.failed_sessions[session]=true;
            (void)hipStreamSynchronize(impl_.execution_stream);
            throw;
        }
    }
    void compact_tree_kv(uint32_t session,uint32_t pos0,
                         std::span<const uint32_t> accepted_node_indices) override{
        impl_.compact_tree_kv(session,pos0,accepted_node_indices);
    }
    void rollback_kv(uint32_t session,uint32_t new_pos) override{
        impl_.rollback_kv(session,new_pos);
    }

private:
    struct MtpLookaheadQueue {
        bool active=false;
        uint32_t expected_input=0;
        uint32_t logical_pos=0;
        size_t cursor=0;
        std::vector<uint32_t> tokens;
        void clear() noexcept {
            active=false;expected_input=0;logical_pos=0;cursor=0;tokens.clear();
        }
    };
    void flush_mtp_lookahead(uint32_t session){
        if(session>=mtp_queue_.size() || !mtp_queue_[session].active)return;
        const uint32_t target_pos=mtp_queue_[session].logical_pos;
        const uint32_t kv_pos=impl_.positions[session];
        mtp_queue_[session].clear();
        if(kv_pos>target_pos){
            impl_.rollback_kv(session,target_pos);
            auto& rec=impl_.session_recent_tokens[session];
            const size_t delta=kv_pos-target_pos;
            if(delta>=rec.size())rec.clear();
            else rec.resize(rec.size()-delta);
        }
        impl_.pending_h_valid[session]=false;
    }
    Gemma4_26B_Impl impl_;
    std::vector<MtpLookaheadQueue> mtp_queue_;
    std::unique_ptr<IMtpAssistant26B> mtp_;
};
#endif // G4_HAS_GEMMA4_26B

#ifndef G4_HAS_GEMMA4_26B
bool is_gemma4_26b_mtp(const GgufReader&) { return false; }
MtpInspection26B inspect_gemma4_26b_mtp(const GgufReader&) {
    throw std::logic_error("Gemma 4 26B-A4B + MTP support is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_26B=ON)");
}
#endif

#ifndef G4_HAS_GEMMA4_31B
bool is_gemma4_31b_mtp(const GgufReader&) { return false; }
MtpInspection31B inspect_gemma4_31b_mtp(const GgufReader&) {
    throw std::logic_error("Gemma 4 31B + MTP support is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_31B=ON)");
}
#endif

#ifndef G4_HAS_GEMMA4_26B
namespace gpu {
namespace {
std::atomic<LinearBackend> g_linear_backend_stub{LinearBackend::packed4};
}
void set_linear_backend(LinearBackend choice) {
    if(choice!=LinearBackend::reference &&
       choice!=LinearBackend::wave32 &&
       choice!=LinearBackend::packed4)
        throw std::invalid_argument("unsupported linear backend");
    g_linear_backend_stub.store(choice,std::memory_order_relaxed);
}
LinearBackend linear_backend() noexcept {
    return g_linear_backend_stub.load(std::memory_order_relaxed);
}
const char* linear_backend_name() noexcept {
    const auto b=linear_backend();
    return b==LinearBackend::packed4 ? "packed4" :
           b==LinearBackend::reference ? "reference" : "wave32";
}
} // namespace gpu
#endif

namespace {
std::unique_ptr<IModelEngine> make_model_engine(const GgufReader& r,ModelOptions o) {
    validate_parallel_options(o.parallel,true);
    if(is_qwen4_35b(r)) {
#ifdef G4_HAS_QWEN4_35B
        return make_qwen4_35b_engine(r,std::move(o));
#else
        throw std::logic_error("Qwen4-35B-A3B MoE engine is not enabled in this build (rebuild with -DG4_ENABLE_QWEN4_35B=ON)");
#endif
    }
    if(!o.dflash2_model_path.empty()) {
        throw std::invalid_argument("dflash2_model_path is only supported on Qwen4-35B-A3B");
    }
    if(is_gemma4_31b(r)) {
#ifdef G4_HAS_GEMMA4_31B
        return make_gemma4_31b_engine(r,std::move(o));
#else
        throw std::logic_error("Gemma 4 31B Dense engine is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_31B=ON)");
#endif
    }
#ifdef G4_HAS_GEMMA4_26B
    return std::make_unique<Gemma4_26B_Engine>(r,std::move(o));
#else
    throw std::logic_error("Gemma 4 26B-A4B MoE engine is not enabled in this build (rebuild with -DG4_ENABLE_GEMMA4_26B=ON)");
#endif
}
} // namespace

struct Model::Impl {
    std::unique_ptr<IModelEngine> engine;
    explicit Impl(std::unique_ptr<IModelEngine> e):engine(std::move(e)){}
};

Model::Model(const GgufReader& r,ModelOptions o)
    : impl_(std::make_shared<Impl>(make_model_engine(r,std::move(o)))) {}
Model::~Model()=default;
Model::Model(Model&&) noexcept=default;
Model& Model::operator=(Model&&) noexcept=default;
const ModelInspection& Model::inspection() const{return impl_->engine->inspection();}
Model::PagedKvStats Model::paged_kv_stats() const{return impl_->engine->paged_kv_stats();}
Model::ElasticStats Model::elastic_stats() const{return impl_->engine->elastic_stats();}
Model::ExpertCacheStats Model::expert_cache_stats() const{return impl_->engine->expert_cache_stats();}
uint32_t Model::rebalance_vmm_cross_layer(uint32_t max_moves){return impl_->engine->rebalance_vmm_cross_layer(max_moves);}
uint32_t Model::reclaim_elastic_expert_slabs(bool force){return impl_->engine->reclaim_elastic_expert_slabs(force);}
std::optional<std::chrono::steady_clock::time_point> Model::elastic_reclaim_deadline() const noexcept{
    return impl_->engine->elastic_reclaim_deadline();
}
bool Model::healthy() const noexcept{return impl_->engine->healthy();}
void Model::set_sampling(const SamplingOptions& s){impl_->engine->set_sampling(s);}
void Model::set_session_sampling(uint32_t session,const SamplingOptions& s){impl_->engine->set_session_sampling(session,s);}
SamplingOptions Model::session_sampling(uint32_t session) const{return impl_->engine->session_sampling(session);}
void Model::reset(uint32_t s){impl_->engine->reset(s);}
uint32_t Model::local_cache_capacity() const{return impl_->engine->local_cache_capacity();}
uint32_t Model::multimodal_staging_capacity() const noexcept{return impl_->engine->multimodal_staging_capacity();}
uint32_t Model::hidden_dim() const noexcept{return impl_->engine->hidden_dim();}
void Model::attach_mtp(const GgufReader& mtp_gguf,const MtpOptions& opts){impl_->engine->attach_mtp(mtp_gguf,opts);}
bool Model::has_mtp() const noexcept{return impl_->engine->has_mtp();}
MtpStats Model::mtp_stats() const{return impl_->engine->mtp_stats();}
hipStream_t Model::execution_stream() const noexcept{return impl_->engine->execution_stream();}
void Model::ScopedVisionArena::reset() noexcept {
    if (impl_ && lease_.active) {
        impl_->engine->release_vision_arena(lease_, stream_);
    }
    impl_.reset();
    lease_ = {};
    stream_ = nullptr;
}
Model::ScopedVisionArena Model::acquire_vision_arena(size_t bytes,hipStream_t stream){
    return ScopedVisionArena(*this,impl_->engine->acquire_vision_arena(bytes,stream),stream);
}
void Model::release_vision_arena(VisionArenaLease& lease,hipStream_t stream) noexcept{
    impl_->engine->release_vision_arena(lease,stream);
}
Model::VisionArenaStats Model::vision_arena_stats() const{return impl_->engine->vision_arena_stats();}
uint32_t Model::rebalance_expert_cache(){return impl_->engine->rebalance_expert_cache();}
bool Model::is_valid_image_boundary(uint32_t position,std::span<const std::pair<uint32_t,uint32_t>> image_spans) noexcept{
    for(const auto& [s,e]:image_spans)
        if(s<position && position<e)return false;
    return true;
}
bool Model::can_truncate(uint32_t s,uint32_t new_pos) const{return impl_->engine->can_truncate(s,new_pos);}
void Model::truncate(uint32_t s,uint32_t new_pos,std::span<const uint32_t> retained_prefix_tail){
    impl_->engine->truncate(s,new_pos,retained_prefix_tail);
}
uint32_t Model::position(uint32_t s) const{return impl_->engine->position(s);}
bool Model::is_stop(uint32_t t) const noexcept{return impl_->engine->is_stop(t);}
uint32_t Model::step(uint32_t s,uint32_t t){return impl_->engine->step(s,t);}
std::vector<uint32_t> Model::step_burst(uint32_t s,uint32_t t,uint32_t max_remaining){return impl_->engine->step_burst(s,t,max_remaining);}
std::vector<uint32_t> Model::step_batch(std::span<const DecodeInput> inputs){return impl_->engine->step_batch(inputs);}
std::vector<uint32_t> Model::decode_fixed(uint32_t session,uint32_t token,uint32_t steps){
    return impl_->engine->decode_fixed(session,token,steps);
}
std::vector<float> Model::batch_logits() const{return impl_->engine->batch_logits();}
uint32_t Model::prefill(uint32_t s,std::span<const uint32_t> tokens,std::span<float> raw_logits){
    return impl_->engine->prefill(s,tokens,raw_logits);
}
uint32_t Model::prefill_with_logits(uint32_t s,std::span<const uint32_t> tokens,
                                    const PrefillLogitSink& sink){
    return impl_->engine->prefill_with_logits(s,tokens,sink);
}
uint32_t Model::prefill_multimodal(uint32_t s,std::span<const uint32_t> tokens,
                                   std::span<const ImageEmbeddingSpan> image_spans,
                                   std::span<float> raw_logits){
    return impl_->engine->prefill_multimodal(s,tokens,image_spans,raw_logits);
}
uint32_t Model::sample_prefill_logits(uint32_t s,std::span<const float> raw_logits){
    return impl_->engine->sample_prefill_logits(s,raw_logits);
}
GenerationResult Model::generate(uint32_t s,std::span<const uint32_t> prompt,uint32_t n){
    return impl_->engine->generate(s,prompt,n);
}
std::vector<GenerationResult> Model::generate_batch(std::span<const GenerationRequest> requests){
    return impl_->engine->generate_batch(requests);
}
std::vector<float> Model::logits() const{return impl_->engine->logits();}
std::vector<float> Model::forward_logits(uint32_t session,uint32_t token){
    return impl_->engine->forward_logits(session,token);
}
std::vector<float> Model::final_hidden() const{return impl_->engine->final_hidden();}
} // namespace g4
