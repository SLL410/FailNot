#include "engine_entrypoints.hpp"
#include "g4/model.hpp"
#ifndef _WIN32
#include <unistd.h>
#include <sys/wait.h>
#include <cerrno>
#endif
#include "g4/tokenizer.hpp"
#include "g4/scheduler.hpp"
#include "g4/kernels.hpp"
#include "g4/json.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef G4_ENGINE_COMMIT
#define G4_ENGINE_COMMIT "UNKNOWN"
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
double seconds(Time a, Time b) { return std::chrono::duration<double>(b-a).count(); }
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("HIP: ")+hipGetErrorString(e));
}
struct Memory { size_t free{}, total{}; };
Memory memory() { Memory m; check(hipMemGetInfo(&m.free, &m.total)); return m; }
uint32_t number(const std::string& s) {
    uint32_t n{}; auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),n);
    if (e!=std::errc{} || p!=s.data()+s.size()) throw std::invalid_argument("invalid integer: "+s);
    return n;
}
uint64_t number64(const std::string& s) {
    uint64_t n{}; auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),n);
    if (e!=std::errc{} || p!=s.data()+s.size()) throw std::invalid_argument("invalid uint64: "+s);
    return n;
}
float real_number(const std::string& s) {
    char* end=nullptr; const float v=std::strtof(s.c_str(),&end);
    if (!end || end!=s.c_str()+s.size()) throw std::invalid_argument("invalid float: "+s);
    return v;
}
// Hash the checkpoint before timing. Uses native sha256sum on POSIX and a
// self-contained FIPS-180-4 SHA-256 implementation on Windows.
std::string sha256(const std::string& path) {
#ifdef _WIN32
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t H[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(blk[4*i]) << 24) | (uint32_t(blk[4*i+1]) << 16) |
                   (uint32_t(blk[4*i+2]) << 8) | uint32_t(blk[4*i+3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i-15], 7) ^ std::rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = std::rotr(w[i-2], 17) ^ std::rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=H[0],b=H[1],c=H[2],d=H[3],e=H[4],f=H[5],g=H[6],h=H[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        H[0]+=a; H[1]+=b; H[2]+=c; H[3]+=d; H[4]+=e; H[5]+=f; H[6]+=g; H[7]+=h;
    };
    std::ifstream in(std::filesystem::path(path), std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file for SHA256: " + path);
    std::vector<uint8_t> io(1u << 20);
    uint8_t tail[64]{};
    size_t tail_len = 0;
    uint64_t total_bytes = 0;
    while (in) {
        in.read(reinterpret_cast<char*>(io.data()), std::streamsize(io.size()));
        const auto got = size_t(in.gcount());
        if (!got) break;
        total_bytes += got;
        size_t off = 0;
        if (tail_len) {
            const size_t take = std::min(64 - tail_len, got);
            std::copy_n(io.data(), take, tail + tail_len);
            tail_len += take; off += take;
            if (tail_len == 64) { compress(tail); tail_len = 0; }
        }
        while (off + 64 <= got) { compress(io.data() + off); off += 64; }
        if (off < got) { tail_len = got - off; std::copy_n(io.data() + off, tail_len, tail); }
    }
    if (in.bad()) throw std::runtime_error("read error during SHA256: " + path);
    tail[tail_len++] = 0x80u;
    if (tail_len > 56) {
        std::fill(tail + tail_len, tail + 64, uint8_t(0));
        compress(tail);
        tail_len = 0;
    }
    std::fill(tail + tail_len, tail + 56, uint8_t(0));
    const uint64_t bits = total_bytes * 8ull;
    for (int i = 0; i < 8; ++i) tail[56 + i] = uint8_t(bits >> (56 - 8 * i));
    compress(tail);
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (uint32_t v : H) hex << std::setw(8) << v;
    return hex.str();
#else
    int descriptors[2];
    if(pipe(descriptors)!=0)throw std::runtime_error("hash pipe failed");
    const pid_t pid=fork();
    if(pid<0){close(descriptors[0]);close(descriptors[1]);throw std::runtime_error("hash process failed");}
    if(pid==0){
        close(descriptors[0]);
        if(dup2(descriptors[1],STDOUT_FILENO)<0)_exit(126);
        close(descriptors[1]);
        execlp("sha256sum","sha256sum","--",path.c_str(),static_cast<char*>(nullptr));
        _exit(127);
    }
    close(descriptors[1]);std::string output;char buffer[4096];
    for(;;){const auto n=read(descriptors[0],buffer,sizeof(buffer));
        if(n>0)output.append(buffer,size_t(n));else if(n<0 && errno==EINTR)continue;else break;}
    close(descriptors[0]);int status=0;
    while(waitpid(pid,&status,0)<0)if(errno!=EINTR)throw std::runtime_error("hash wait failed");
    if(!WIFEXITED(status) || WEXITSTATUS(status)!=0 || output.size()<64)
        throw std::runtime_error("checkpoint SHA256 failed");
    const auto hash=output.substr(0,64);
    if(hash.find_first_not_of("0123456789abcdef")!=std::string::npos)
        throw std::runtime_error("invalid checkpoint SHA256 output");
    return hash;
#endif
}
struct Options {
    std::string model, output, diagnostic, backend="reference", expected_sha, sources_hash;
    std::string execution="round_robin_unbatched";
    std::string prefill_backend="sequential";
    std::string kv_format="f16";
    std::string kv_k_format, kv_v_format;
    bool paged_kv=false;
    bool kv_pool_auto=false;
    uint32_t kv_pool_tokens=0;
    std::vector<std::string> prompt_files;
    std::string prompt_dir, dump_output;
    uint32_t native_prefill_chunk=128;
    int prefill_passes=3;
    uint32_t concurrency=4, prompt=128, generated=16, repetitions=5, warmup=1, context=200000;
    uint32_t chunk=512;
    bool chat_user=false;
    bool check_prompts_only=false;
    bool ignore_eos=false;
    bool decode_graph=false;
    bool fast_attention=false;
    bool tiled_prefill_attention=false;
    bool parallel_ffn=false;
    bool fused_ffn_dag=false;
    bool repack_global_output=false;
    int rows_per_wave=1;
    int local_attention_splits=16;
    int global_attention_splits=32;
    bool greedy=false;
    float temperature=0.3f;
    int top_k=64;
    float top_p=0.95f;
    float min_p=0.05f;
    uint64_t seed=42;
};
void help() {
    std::cout<<"--model PATH [--concurrency 1..4] [--prompt-tokens N] [--generated-tokens N]\n"
        "[--repetitions 5] [--warmup 1] [--output PATH] [--backend reference|wave32|packed4]\n"
        "[--temp 0.3] [--top-k 64] [--top-p 0.95] [--min-p 0.05] [--seed 42] [--greedy]\n"
        "[--prompt-file PATH (repeat concurrency times) | --prompt-dir DIR] [--chat-user] [--dump-output DIR] [--check-prompts-only]\n"
        "[--ignore-eos] [--prefill-chunk N] [--context N --diagnostic NAME]\n"
        "[--execution round_robin_unbatched|batched_decode]\n"
        "[--prefill-backend sequential|rocblas|wmma|ggml] [--native-prefill-chunk N (rocblas<=128, wmma<=1024, ggml<=1024)]\n"
        "[--prefill-passes 1..3 (ggml)] [--decode-graph] [--fast-attention] [--tiled-prefill-attention] [--local-attention-splits 2..128] [--global-attention-splits 2..128] [--parallel-ffn | --fused-ffn-dag]\n"
        "[--repack-global-output] [--rows-per-wave 1|2|4]\n"
        "[--kv-format f16|q8_0|q4_0|f32] [--kv-k-format f16|q8_0|q4_0|f32] [--kv-v-format f16|q8_0|q4_0|f32] [--paged-kv] [--kv-pool-tokens N|auto]\n"
        "[--model-sha256 EXPECTED] [--sources-hash HASH]\n";
}
Options parse(int argc,char** argv) {
    Options o;bool native_chunk_given=false,scheduler_chunk_given=false;
    for(int i=1;i<argc;++i) {
        std::string a=argv[i];
        auto value=[&]() { if(++i==argc) throw std::invalid_argument("missing value: "+a); return std::string(argv[i]); };
        if(a=="--model") o.model=value();
        else if(a=="--output") o.output=value();
        else if(a=="--prompt-file") o.prompt_files.push_back(value());
        else if(a=="--prompt-dir") o.prompt_dir=value();
        else if(a=="--dump-output") o.dump_output=value();
        else if(a=="--chat-user") o.chat_user=true;
        else if(a=="--check-prompts-only") o.check_prompts_only=true;
        else if(a=="--backend") o.backend=value();
        else if(a=="--execution") o.execution=value();
        else if(a=="--prefill-backend") o.prefill_backend=value();
        else if(a=="--kv-format") o.kv_format=value();
        else if(a=="--kv-k-format") o.kv_k_format=value();
        else if(a=="--kv-v-format") o.kv_v_format=value();
        else if(a=="--paged-kv") o.paged_kv=true;
        else if(a=="--kv-pool-tokens"){auto v=value();o.paged_kv=true;if(v=="auto"){o.kv_pool_auto=true;o.kv_pool_tokens=0;}else{o.kv_pool_auto=false;o.kv_pool_tokens=number(v);}}
        else if(a=="--native-prefill-chunk"){o.native_prefill_chunk=number(value());native_chunk_given=true;}
        else if(a=="--prefill-passes")o.prefill_passes=number(value());
        else if(a=="--diagnostic") o.diagnostic=value();
        else if(a=="--model-sha256") o.expected_sha=value();
        else if(a=="--sources-hash") o.sources_hash=value();
        else if(a=="--concurrency") o.concurrency=number(value());
        else if(a=="--prompt-tokens") o.prompt=number(value());
        else if(a=="--generated-tokens") o.generated=number(value());
        else if(a=="--repetitions") o.repetitions=number(value());
        else if(a=="--warmup") o.warmup=number(value());
        else if(a=="--context") o.context=number(value());
        else if(a=="--prefill-chunk"){o.chunk=number(value());scheduler_chunk_given=true;}
        else if(a=="--ignore-eos") o.ignore_eos=true;
        else if(a=="--decode-graph") o.decode_graph=true;
        else if(a=="--tiled-prefill-attention") o.tiled_prefill_attention=true;
        else if(a=="--fast-attention") o.fast_attention=true;
        else if(a=="--parallel-ffn") o.parallel_ffn=true;
        else if(a=="--fused-ffn-dag") o.fused_ffn_dag=true;
        else if(a=="--repack-global-output") o.repack_global_output=true;
        else if(a=="--rows-per-wave")o.rows_per_wave=number(value());
        else if(a=="--local-attention-splits")o.local_attention_splits=number(value());
        else if(a=="--global-attention-splits")o.global_attention_splits=number(value());
        else if(a=="--greedy"){o.greedy=true;o.temperature=0.f;}
        else if(a=="--temp" || a=="--temperature"){o.temperature=real_number(value());o.greedy=(o.temperature<=0.f);}
        else if(a=="--top-k")o.top_k=int(number(value()));
        else if(a=="--top-p")o.top_p=real_number(value());
        else if(a=="--min-p")o.min_p=real_number(value());
        else if(a=="--seed")o.seed=number64(value());
        else throw std::invalid_argument("unsupported option: "+a);
    }
    if(o.prefill_backend=="ggml" && !native_chunk_given)o.native_prefill_chunk=512;
    if(o.prefill_backend=="ggml" && !scheduler_chunk_given)o.chunk=std::max(o.chunk,o.native_prefill_chunk);
    if(o.model.empty() || o.concurrency<1 || o.concurrency>4 || !o.prompt || !o.generated || !o.chunk)
        throw std::invalid_argument("model and positive token counts required; concurrency must be 1..4");
    if(!o.prompt_files.empty() && !o.prompt_dir.empty())
        throw std::invalid_argument("choose either --prompt-file or --prompt-dir");
    if(o.chat_user && o.prompt_files.empty() && o.prompt_dir.empty())
        throw std::invalid_argument("--chat-user requires --prompt-file or --prompt-dir");
    const bool standard_trials=(o.repetitions==5 && o.warmup==1);
    const bool single_diag=(!o.diagnostic.empty() && o.repetitions==1 && o.warmup<=1);
    if(!standard_trials && !single_diag)
        throw std::invalid_argument("five trials + one warmup required (or --repetitions 1 --warmup 0|1 with --diagnostic)");
    if(!o.context || o.context>262144 || uint64_t(o.prompt)+o.generated+1>o.context)
        throw std::invalid_argument("prompt + generated + prime must fit context <= 262144");
    if(o.context!=200000 && o.diagnostic.empty()) throw std::invalid_argument("context != 200000 requires --diagnostic NAME");
    if(o.backend!="reference" && o.backend!="wave32" && o.backend!="packed4") throw std::invalid_argument("invalid backend");
    if(o.execution!="round_robin_unbatched" && o.execution!="batched_decode")
        throw std::invalid_argument("invalid execution mode");
    if((o.prefill_backend!="sequential" && o.prefill_backend!="rocblas" && o.prefill_backend!="wmma" && o.prefill_backend!="ggml") || !o.native_prefill_chunk || o.native_prefill_chunk>(o.prefill_backend=="ggml"?1024u:o.prefill_backend=="wmma"?1024u:128u))
        throw std::invalid_argument("invalid prefill backend or chunk size");
    g4::KvFormat parsed_kv{};
    if(!g4::parse_kv_format(o.kv_format,parsed_kv))throw std::invalid_argument("invalid KV format");
    if(!o.kv_k_format.empty() && !g4::parse_kv_format(o.kv_k_format,parsed_kv))throw std::invalid_argument("invalid K KV format");
    if(!o.kv_v_format.empty() && !g4::parse_kv_format(o.kv_v_format,parsed_kv))throw std::invalid_argument("invalid V KV format");
    if(!o.expected_sha.empty() && (o.expected_sha.size()!=64 || o.expected_sha.find_first_not_of("0123456789abcdef")!=std::string::npos))
        throw std::invalid_argument("expected SHA256 must be 64 lowercase hex digits");
    return o;
}
struct PromptBundle {
    std::vector<std::vector<uint32_t>> tokens;
    std::vector<std::string> source_sha256;
    std::string workload;
};
std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if(!in) throw std::runtime_error("cannot open prompt file: "+path);
    std::ostringstream ss; ss<<in.rdbuf();
    if(!in && !in.eof()) throw std::runtime_error("failed reading prompt file: "+path);
    return ss.str();
}
std::vector<std::string> resolve_prompt_paths(const Options& o) {
    if(!o.prompt_files.empty()) {
        if(o.prompt_files.size()!=o.concurrency)
            throw std::invalid_argument("--prompt-file count must equal --concurrency");
        return o.prompt_files;
    }
    std::vector<std::string> files;
    for(const auto& entry:std::filesystem::directory_iterator(o.prompt_dir)) {
        if(!entry.is_regular_file()) continue;
        const auto ext=entry.path().extension().string();
        if(ext==".txt") files.push_back(entry.path().string());
    }
    std::sort(files.begin(),files.end());
    if(files.size()<o.concurrency)
        throw std::invalid_argument("--prompt-dir has fewer .txt files than --concurrency");
    files.resize(o.concurrency);
    return files;
}
PromptBundle load_prompts(const g4::Tokenizer& tokenizer,const Options& o) {
    PromptBundle bundle;
    if(!o.prompt_files.empty() || !o.prompt_dir.empty()) {
        const auto paths=resolve_prompt_paths(o);
        bool all_exact=true;
        for(const auto& path:paths) {
            const std::string text=read_text_file(path);
            if(text.empty()) throw std::runtime_error("empty prompt file: "+path);
            auto ids=o.chat_user ? tokenizer.encode_chat_user(text) : tokenizer.encode(text);
            if(o.check_prompts_only) {
                std::cout<<"{\"kind\":\"prompt_check\",\"file\":"; g4::json_string(std::cout,path);
                std::cout<<",\"tokens\":"<<ids.size()<<",\"expected\":"<<o.prompt
                    <<",\"chat_user\":"<<(o.chat_user?"true":"false")
                    <<",\"exact_match\":"<<(ids.size()==o.prompt?"true":"false")<<"}\n";
                if(ids.size()!=o.prompt) all_exact=false;
                continue;
            }
            if(ids.size()!=o.prompt)
                throw std::invalid_argument("prompt file "+path+" tokenized to "+std::to_string(ids.size())+
                    " tokens, expected exact --prompt-tokens "+std::to_string(o.prompt));
            std::vector<uint32_t> p; p.reserve(ids.size());
            for(auto id:ids) { if(id<0) throw std::runtime_error("negative prompt token ID"); p.push_back(static_cast<uint32_t>(id)); }
            if(std::find(bundle.tokens.begin(),bundle.tokens.end(),p)!=bundle.tokens.end())
                throw std::runtime_error("prompt files are not distinct");
            bundle.tokens.push_back(std::move(p));
            bundle.source_sha256.push_back(sha256(path));
        }
        if(o.check_prompts_only && !all_exact)
            throw std::invalid_argument("one or more prompt files did not match --prompt-tokens");
        bundle.workload=o.chat_user?"prompt_files_chat_user_v1":"prompt_files_raw_v1";
        return bundle;
    }
    for(uint32_t s=0;s<o.concurrency;++s) {
        const std::string prefix="Independent session "+std::to_string(s+1)+". ";
        const std::string fixture="The morning light falls across the quiet library. A reader opens a book and considers how rivers connect distant towns. Clear notes preserve observations for another day. ";
        auto ids=tokenizer.encode(prefix);
        if(ids.size()>o.prompt) throw std::invalid_argument("prompt-tokens too small for distinct session prefix");
        auto body=tokenizer.encode(fixture,false);
        if(body.empty()) throw std::runtime_error("empty tokenized fixture");
        // Take an exact token prefix of repeated real text tokens; never pad IDs.
        while(ids.size()<o.prompt) {
            auto n=std::min<size_t>(body.size(),o.prompt-ids.size());
            ids.insert(ids.end(),body.begin(),body.begin()+n);
        }
        std::vector<uint32_t> p; p.reserve(ids.size());
        for(auto id:ids) { if(id<0) throw std::runtime_error("negative fixture token ID"); p.push_back(static_cast<uint32_t>(id)); }
        if(std::find(bundle.tokens.begin(),bundle.tokens.end(),p)!=bundle.tokens.end()) throw std::runtime_error("tokenized prompts are not distinct");
        bundle.tokens.push_back(std::move(p));
    }
    bundle.workload="synthetic_repeated_natural_language_token_fixture_v1";
    return bundle;
}
struct Session {
    g4::SessionHandle handle;
    uint32_t next{}, completed{};
    uint64_t prefilled{}, prefill_calls{};
    double prefill_engine{}, ttft{};
    bool eos=false;
    int64_t first_stop_step=-1;
    Time last{}, finished{};
    std::vector<double> itl, prefill_round_seconds;
    std::vector<uint32_t> generated_tokens;
};
struct Trial {
    std::vector<Session> sessions;
    double prefill_wall{}, prefill_engine{}, decode_wall{}, engine_wall{};
    uint64_t tokens{}, plans{}, prefill_plans{}, decode_plans{}, batch_calls{}, max_batch_size{};
    size_t active_admitted{}, active_decode{}, active_final{}, pages_final{};
    Memory before{}, after{};
};
Trial run(g4::Model& model,const Options& o,const std::vector<std::vector<uint32_t>>& input,bool warmup,bool record_output=false) {
    g4::SchedulerConfig cfg;
    cfg.max_active_sessions=o.concurrency; cfg.max_queued_sessions=0; cfg.context_limit=o.context;
    cfg.prefill_chunk_tokens=o.chunk; cfg.prefill_budget_tokens=uint64_t(o.chunk)*o.concurrency;
    cfg.page_count=static_cast<size_t>(((uint64_t(o.context)+cfg.tokens_per_page-1)/cfg.tokens_per_page)*o.concurrency);
    g4::Scheduler scheduler(cfg); Trial t; t.before=memory(); t.sessions.resize(o.concurrency);
    std::map<size_t,uint32_t> slots;
    for(uint32_t s=0;s<o.concurrency;++s) {
        model.reset(s);
        if(model.position(s)!=0) throw std::runtime_error("reset did not clear position");
        if(record_output) t.sessions[s].generated_tokens.reserve(size_t(o.generated)+1);
        // The prime is a real generated token even though timing excludes it.
        t.sessions[s].handle=scheduler.submit({o.prompt,uint64_t(o.generated)+1,false,{}});
        slots.emplace(t.sessions[s].handle.slot,s);
    }
    t.active_admitted=scheduler.active_sessions();
    if(t.active_admitted!=o.concurrency || scheduler.queued_sessions()) throw std::runtime_error("all sessions must be active together");
    g4::Fence fence=0;
    const auto start=Clock::now();
    while(std::any_of(t.sessions.begin(),t.sessions.end(),[&](const Session& s){return s.prefilled<o.prompt;})) {
        auto plan=scheduler.plan(++fence); ++t.plans; ++t.prefill_plans;
        if(plan.work.empty()) throw std::runtime_error("empty prefill plan");
        std::vector<g4::SessionHandle> completed;
        for(auto w:plan.work) {
            // Ready sessions wait at the common decode barrier. Omitted work commits zero.
            if(w.kind!=g4::WorkKind::prefill) continue;
            auto s=slots.at(w.session.slot); auto& state=t.sessions[s];
            if(state.handle!=w.session || !w.tokens || w.tokens>o.chunk || state.prefilled+w.tokens>o.prompt)
                throw std::runtime_error("invalid prefill mapping or chunk");
            const auto begin=Clock::now();
            state.next=model.prefill(s,std::span<const uint32_t>(input[s]).subspan(state.prefilled,w.tokens));
            const auto end=Clock::now();
            const double elapsed=seconds(begin,end);
            state.prefill_engine+=elapsed; state.prefill_round_seconds.push_back(elapsed); ++state.prefill_calls;
            state.prefilled+=w.tokens;
            if(model.position(s)!=state.prefilled) throw std::runtime_error("prefill position mismatch");
            if(state.prefilled==o.prompt) {
                state.ttft=seconds(start,end);
                state.eos=model.is_stop(state.next);
                if(state.eos && state.first_stop_step<0) state.first_stop_step=0;
                if(record_output) state.generated_tokens.push_back(state.next);
            }
            completed.push_back(w.session);
        }
        if(completed.empty()) throw std::runtime_error("prefill made no progress");
        // Model calls return only after their device synchronization; this host fence is complete.
        scheduler.commit(plan,completed,{},fence);
    }
    t.prefill_wall=seconds(start,Clock::now());
    for(auto& s:t.sessions) t.prefill_engine+=s.prefill_engine;
    t.active_decode=scheduler.active_sessions();
    if(t.active_decode!=o.concurrency) throw std::runtime_error("resident-session barrier failed");
    // Last-prefill selection already produced these successors. Account for
    // them in logical output reservation before starting the decode clock.
    auto prime_plan=scheduler.plan(++fence);
    ++t.plans;
    std::vector<g4::SessionHandle> primed,prime_eos;
    for(const auto& item:prime_plan.work) {
        if(item.kind!=g4::WorkKind::decode || item.tokens!=1)
            throw std::runtime_error("invalid prime accounting plan");
        auto& state=t.sessions[slots.at(item.session.slot)];
        if(state.handle!=item.session) throw std::runtime_error("stale prime mapping");
        primed.push_back(item.session);
        if(state.eos && !o.ignore_eos && !warmup) prime_eos.push_back(item.session);
    }
    if(primed.size()!=o.concurrency) throw std::runtime_error("missing prime output");
    scheduler.commit(prime_plan,primed,prime_eos,fence);
    scheduler.collect(fence);
    const auto decode_start=Clock::now();
    for(auto& s:t.sessions) s.last=s.finished=decode_start;
    while(scheduler.active_sessions()) {
        auto plan=scheduler.plan(++fence); ++t.plans; ++t.decode_plans;
        if(plan.work.empty()) throw std::runtime_error("empty decode plan");
        std::vector<g4::SessionHandle> completed,eos;
        std::vector<g4::DecodeInput> batch;
        for(const auto& w:plan.work) {
            if(w.kind!=g4::WorkKind::decode || w.tokens!=1) throw std::runtime_error("unexpected decode work");
            auto s=slots.at(w.session.slot); auto& state=t.sessions[s];
            if(state.handle!=w.session) throw std::runtime_error("stale decode mapping");
            batch.push_back({s,state.next});
        }
        std::vector<uint32_t> successors;
        Time batch_end{};
        if(o.execution=="batched_decode") {
            successors=model.step_batch(batch);
            batch_end=Clock::now();
            ++t.batch_calls;
            t.max_batch_size=std::max<uint64_t>(t.max_batch_size,batch.size());
            if(successors.size()!=batch.size()) throw std::runtime_error("batch result count mismatch");
        }
        for(size_t row=0;row<plan.work.size();++row) {
            const auto& w=plan.work[row];
            const auto s=batch[row].session;
            auto& state=t.sessions[s];
            state.next=o.execution=="batched_decode"?successors[row]:model.step(s,state.next);
            const auto end=o.execution=="batched_decode"?batch_end:Clock::now();
            state.itl.push_back(seconds(state.last,end)); state.last=state.finished=end;
            ++state.completed; ++t.tokens;
            if(record_output) state.generated_tokens.push_back(state.next);
            if(model.position(s)!=uint64_t(o.prompt)+state.completed) throw std::runtime_error("decode position mismatch");
            state.eos=model.is_stop(state.next);
            if(state.eos && state.first_stop_step<0) state.first_stop_step=static_cast<int64_t>(state.completed);
            completed.push_back(w.session);
            if(state.eos && !o.ignore_eos && !warmup) eos.push_back(w.session);
        }
        scheduler.commit(plan,completed,eos,fence);
    }
    t.decode_wall=seconds(decode_start,Clock::now()); t.engine_wall=seconds(start,Clock::now());
    t.active_final=scheduler.active_sessions(); scheduler.collect(fence); t.pages_final=scheduler.free_pages();
    if(t.pages_final!=cfg.page_count) throw std::runtime_error("metadata pages were not released");
    t.after=memory(); return t;
}
void write_outputs(const g4::Tokenizer& tokenizer,const Trial& t,const std::string& dir) {
    std::filesystem::create_directories(dir);
    for(size_t i=0;i<t.sessions.size();++i) {
        const auto& s=t.sessions[i];
        std::vector<g4::TokenId> ids; ids.reserve(s.generated_tokens.size());
        for(auto tok:s.generated_tokens) ids.push_back(static_cast<g4::TokenId>(tok));
        const std::string text=tokenizer.decode(ids,g4::DecodePolicy::text);
        const auto txt_path=std::filesystem::path(dir)/("session_"+std::to_string(i)+".txt");
        std::ofstream txt(txt_path,std::ios::binary|std::ios::trunc);
        if(!txt.write(text.data(),static_cast<std::streamsize>(text.size())))
            throw std::runtime_error("failed writing decoded output: "+txt_path.string());
        const auto json_path=std::filesystem::path(dir)/("session_"+std::to_string(i)+".json");
        std::ofstream js(json_path,std::ios::out|std::ios::trunc);
        js<<"{\"session\":"<<i<<",\"prefilled_tokens\":"<<s.prefilled
            <<",\"actual_decode_tokens\":"<<s.completed
            <<",\"generated_including_prime\":"<<s.generated_tokens.size()
            <<",\"first_stop_step\":"<<s.first_stop_step
            <<",\"last_successor_is_stop\":"<<(s.eos?"true":"false")
            <<",\"tokens\":[";
        for(size_t k=0;k<s.generated_tokens.size();++k) { if(k) js<<','; js<<s.generated_tokens[k]; }
        js<<"]}\n";
        if(!js) throw std::runtime_error("failed writing token output: "+json_path.string());
    }
}
void array(std::ostream& out,const std::vector<double>& v) {
    out<<'['; for(size_t i=0;i<v.size();++i) { if(i) out<<','; out<<v[i]; } out<<']';
}
void ratio(std::ostream& out,double n,double d) { if(d>0) out<<n/d; else out<<"null"; }
void emit(std::ostream& out,const Trial& t,const Options& o,uint32_t index) {
    out<<"{\"kind\":\"engine_trial\",\"trial\":"<<index<<",\"actual_timed_decode_tokens\":"<<t.tokens
        <<",\"decode_seconds\":"<<t.decode_wall<<",\"aggregate_decode_tokens_per_second\":";
    ratio(out,static_cast<double>(t.tokens),t.decode_wall);
    out<<",\"prefill_new_nonpadding_tokens\":"<<uint64_t(o.prompt)*o.concurrency
        <<",\"prefill_seconds\":"<<t.prefill_wall<<",\"prefill_engine_seconds\":"<<t.prefill_engine
        <<",\"prefill_tokens_per_second\":"; ratio(out,double(o.prompt)*o.concurrency,t.prefill_wall);
    out<<",\"engine_seconds\":"<<t.engine_wall<<",\"scheduler_plans\":"<<t.plans
        <<",\"prefill_plans\":"<<t.prefill_plans<<",\"decode_plans\":"<<t.decode_plans
        <<",\"actual_batch_calls\":"<<t.batch_calls<<",\"largest_actual_batch\":"<<t.max_batch_size
        <<",\"active_admitted\":"<<t.active_admitted<<",\"active_at_decode_barrier\":"<<t.active_decode
        <<",\"active_final\":"<<t.active_final<<",\"metadata_free_pages_final\":"<<t.pages_final
        <<",\"device_free_before_trial\":"<<t.before.free<<",\"device_free_after_trial\":"<<t.after.free<<",\"sessions\":[";
    for(size_t i=0;i<t.sessions.size();++i) {
        const auto& s=t.sessions[i]; if(i) out<<',';
        out<<"{\"gpu_session\":"<<i<<",\"scheduler_slot\":"<<s.handle.slot
            <<",\"scheduler_generation\":"<<s.handle.generation<<",\"prefilled_tokens\":"<<s.prefilled
            <<",\"prefill_calls\":"<<s.prefill_calls<<",\"ttft_seconds\":"<<s.ttft
            <<",\"prefill_engine_seconds\":"<<s.prefill_engine<<",\"prefill_call_seconds\":";
        array(out,s.prefill_round_seconds);
        out<<",\"actual_decode_tokens\":"<<s.completed<<",\"final_position\":"<<s.prefilled+s.completed
            <<",\"first_stop_step\":"<<s.first_stop_step
            <<",\"last_successor_is_stop\":"<<(s.eos?"true":"false")<<",\"tpot_seconds\":";
        const double elapsed=std::accumulate(s.itl.begin(),s.itl.end(),0.0);
        if(s.completed) out<<elapsed/s.completed; else out<<"null";
        out<<",\"decode_completion_elapsed_seconds\":"<<elapsed<<",\"itl_seconds\":"; array(out,s.itl); out<<'}';
    }
    out<<"]}\n"; out.flush(); if(!out) throw std::runtime_error("JSONL output write failed");
}
} // namespace

extern "C" G4_ENGINE_API int failnot_engine_bench_main(int argc,char** argv) {
    std::ofstream file; std::ostream* output=&std::cout;
    try {
        if(argc==2 && std::string(argv[1])=="--help") { help(); return 0; }
        const auto o=parse(argc,argv);
        // Reject obvious aliases before opening output; never overwrite the checkpoint.
        if(!o.output.empty()) {
            if(std::filesystem::weakly_canonical(o.output)==std::filesystem::weakly_canonical(o.model) ||
               (std::filesystem::exists(o.output) && std::filesystem::equivalent(o.output,o.model)))
                throw std::invalid_argument("output aliases model checkpoint");
            file.open(o.output,std::ios::out|std::ios::trunc);
            if(!file) throw std::runtime_error("cannot open output: "+o.output);
            output=&file;
        }
        if(!o.dump_output.empty()) {
            if(std::filesystem::weakly_canonical(o.dump_output)==std::filesystem::weakly_canonical(o.model))
                throw std::invalid_argument("dump-output aliases model checkpoint");
        }
        auto& out=*output; out<<std::setprecision(17);
        auto reader=std::make_unique<g4::GgufReader>(o.model);
        g4::Tokenizer tokenizer(*reader);
        auto bundle=load_prompts(tokenizer,o);
        if(o.check_prompts_only) return 0;
        const auto hash=sha256(o.model);
        if(!o.expected_sha.empty() && o.expected_sha!=hash) throw std::runtime_error("model SHA256 mismatch: actual "+hash);
        const auto& input=bundle.tokens;
        g4::ModelOptions mo; mo.context=o.context; mo.sessions=o.concurrency; mo.diagnostic_name=o.diagnostic;
        mo.prefill_backend=o.prefill_backend=="ggml"?g4::PrefillBackend::ggml:o.prefill_backend=="wmma"?g4::PrefillBackend::wmma:o.prefill_backend=="rocblas"?g4::PrefillBackend::rocblas:g4::PrefillBackend::sequential;
        mo.prefill_chunk=o.native_prefill_chunk;
        mo.tiled_prefill_attention=o.tiled_prefill_attention;
        mo.prefill_passes=o.prefill_passes;
        mo.decode_graph=o.decode_graph;mo.fast_attention=o.fast_attention;mo.parallel_ffn=o.parallel_ffn;mo.decode_rows_per_wave=o.rows_per_wave;
        mo.repack_global_output=o.repack_global_output;
        mo.fused_ffn_dag=o.fused_ffn_dag;
        mo.local_attention_splits=o.local_attention_splits;
        mo.global_attention_splits=o.global_attention_splits;
        (void)g4::parse_kv_format(o.kv_format,mo.kv_format);
        if(!o.kv_k_format.empty()){g4::KvFormat kf{};(void)g4::parse_kv_format(o.kv_k_format,kf);mo.kv_k_format=kf;}
        if(!o.kv_v_format.empty()){g4::KvFormat vf{};(void)g4::parse_kv_format(o.kv_v_format,vf);mo.kv_v_format=vf;}
        mo.sampling.greedy=o.greedy;
        mo.sampling.temperature=o.temperature;
        mo.sampling.top_k=o.top_k;
        mo.sampling.top_p=o.top_p;
        mo.sampling.min_p=o.min_p;
        mo.sampling.seed=o.seed;
        mo.paged_kv=o.paged_kv;
        mo.kv_pool_tokens=o.kv_pool_tokens;
        const auto before=memory();
        if(o.kv_pool_auto) mo.kv_pool_tokens=g4::recommend_paged_kv_pool_tokens(*reader,mo,before.free);
        const auto inspection=g4::inspect_model(*reader,mo);
        g4::require_memory(inspection,before.free);
        g4::gpu::set_linear_backend(o.backend=="packed4"?g4::gpu::LinearBackend::packed4:o.backend=="reference"?g4::gpu::LinearBackend::reference:g4::gpu::LinearBackend::wave32);
        int device=0; check(hipGetDevice(&device)); hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop,device));
        out<<"{\"kind\":\"engine_benchmark_metadata\",\"model_sha256\":"; g4::json_string(out,hash);
        out<<",\"model_path\":"; g4::json_string(out,o.model);
        out<<",\"engine_commit\":"; g4::json_string(out,G4_ENGINE_COMMIT);
        out<<",\"sources_hash_user_supplied\":"; g4::json_string(out,o.sources_hash);
        out<<",\"diagnostic\":"; g4::json_string(out,o.diagnostic);
        out<<",\"backend\":"; g4::json_string(out,o.backend);
        out<<",\"prefill_backend\":"; g4::json_string(out,o.prefill_backend);
        const std::string eff_kv_k=g4::kv_format_name(mo.effective_kv_k_format());
        const std::string eff_kv_v=g4::kv_format_name(mo.effective_kv_v_format());
        const std::string eff_kv=(eff_kv_k==eff_kv_v)?eff_kv_k:(eff_kv_k+"/"+eff_kv_v);
        out<<",\"kv_format\":"; g4::json_string(out,eff_kv);
        out<<",\"kv_k_format\":"; g4::json_string(out,eff_kv_k);
        out<<",\"kv_v_format\":"; g4::json_string(out,eff_kv_v);
        out<<",\"paged_kv\":"<<(mo.effective_paged_kv()?"true":"false");
        out<<",\"global_kv_pages\":"<<inspection.global_kv_pages;
        out<<",\"native_prefill_chunk\":"<<o.native_prefill_chunk;
        out<<",\"prefill_passes\":"<<o.prefill_passes;
        out<<",\"decode_graph\":"<<(o.decode_graph?"true":"false");
        out<<",\"fast_attention\":"<<(o.fast_attention?"true":"false");
        out<<",\"tiled_prefill_attention\":"<<(o.tiled_prefill_attention?"true":"false");
        out<<",\"parallel_ffn\":"<<(o.parallel_ffn?"true":"false");
        out<<",\"fused_ffn_dag\":"<<(o.fused_ffn_dag?"true":"false");
        out<<",\"repack_global_output\":"<<(o.repack_global_output?"true":"false");
        out<<",\"rows_per_wave\":"<<o.rows_per_wave;
        out<<",\"local_attention_splits\":"<<o.local_attention_splits;
        out<<",\"global_attention_splits\":"<<o.global_attention_splits;
        out<<",\"device\":"; g4::json_string(out,prop.name);
        out<<",\"device_index\":"<<device<<",\"context\":"<<o.context<<",\"resident_sessions\":"<<o.concurrency
            <<",\"prompt_tokens_per_session\":"<<o.prompt<<",\"requested_decode_steps_per_session\":"<<o.generated
            <<",\"repetitions\":"<<o.repetitions<<",\"warmup_runs\":"<<o.warmup
            <<",\"acceptance_eligible\":"<<((o.repetitions==5 && o.warmup==1)?"true":"false")
            <<",\"warmup_ignores_eos_to_cover_all_shapes\":true"
            <<",\"prefill_chunk_tokens\":"<<o.chunk<<",\"eos_suppressed\":"<<(o.ignore_eos?"true":"false")
            <<",\"chat_user\":"<<(o.chat_user?"true":"false")
            <<",\"dump_output_enabled\":"<<(!o.dump_output.empty()?"true":"false")
            <<",\"execution\":\""<<o.execution<<"\",\"workload\":"; g4::json_string(out,bundle.workload);
        out<<",\"prompt_source_sha256\":[";
        for(size_t i=0;i<bundle.source_sha256.size();++i) { if(i) out<<','; g4::json_string(out,bundle.source_sha256[i]); }
        out<<"]"
            <<",\"quality_claim\":false,\"service_claim\":false,\"draft_enabled\":false"
            <<",\"prime_tokens_per_session\":1,\"prime_in_decode_count\":false"
            <<",\"prefill_throughput_scope\":\"all_prompt_tokens_including_BOS_no_padding_prime_is_output_not_input\""
            <<",\"ttft_scope\":\"common_prefill_start_to_final_prefill_successor_completion_including_scheduler_wait\""
            <<",\"itl_scope\":\"common_decode_barrier_to_first_completion_then_per_session_completion_intervals\""
            <<",\"memory_scope\":\"hipMemGetInfo_endpoint_samples_approximate_allocations_not_true_peak\""
            <<",\"scheduler_page_pool\":"<<(mo.effective_paged_kv()?"\"device_paged_global_kv\"":"\"metadata_only_not_device_KV_storage\"")
            <<",\"tokenizer_reference\":\"NOT_RUN\",\"numerical_reference\":\"NOT_RUN\""
            <<",\"capacity_target\":\"NOT_RUN\",\"speed_target\":\"NOT_RUN\""
            <<",\"required_device_bytes_estimate\":"<<inspection.total_bytes()<<",\"device_total_bytes\":"<<before.total
            <<",\"device_free_before_load\":"<<before.free<<"}\n"; out.flush();
        const auto load_start=Clock::now();
        g4::Model model(*reader,mo);
        const double model_load_seconds=seconds(load_start,Clock::now());
        // Release the GGUF file mapping immediately after Tokenizer and Model
        // construction so mapped pages do not remain pinned in host RAM.
        reader.reset();
        const auto loaded=memory();
        size_t min_free=std::min(before.free,loaded.free);
        if(o.warmup>0) {
            auto warmup=run(model,o,input,true,false);
            for(const auto& session:warmup.sessions)
                if(session.completed!=o.generated) throw std::runtime_error("incomplete full-shape warmup");
            out<<"{\"kind\":\"engine_cold_trial\",\"trial\":0,\"model_load_seconds\":"<<model_load_seconds
                <<",\"actual_timed_decode_tokens\":"<<warmup.tokens
                <<",\"decode_seconds\":"<<warmup.decode_wall<<",\"aggregate_decode_tokens_per_second\":";
            ratio(out,static_cast<double>(warmup.tokens),warmup.decode_wall);
            out<<",\"prefill_new_nonpadding_tokens\":"<<uint64_t(o.prompt)*o.concurrency
                <<",\"prefill_seconds\":"<<warmup.prefill_wall<<",\"prefill_engine_seconds\":"<<warmup.prefill_engine
                <<",\"prefill_tokens_per_second\":"; ratio(out,double(o.prompt)*o.concurrency,warmup.prefill_wall);
            out<<",\"engine_seconds\":"<<warmup.engine_wall<<",\"sessions\":[";
            for(size_t i=0;i<warmup.sessions.size();++i) {
                const auto& s=warmup.sessions[i]; if(i) out<<',';
                out<<"{\"gpu_session\":"<<i<<",\"prefilled_tokens\":"<<s.prefilled
                    <<",\"ttft_seconds\":"<<s.ttft<<",\"actual_decode_tokens\":"<<s.completed
                    <<",\"first_stop_step\":"<<s.first_stop_step
                    <<",\"itl_seconds\":"; array(out,s.itl); out<<'}';
            }
            out<<"]}\n"; out.flush(); if(!out) throw std::runtime_error("JSONL cold trial write failed");
            min_free=std::min({min_free,warmup.before.free,warmup.after.free});
        }
        double total_seconds=0; uint64_t total_tokens=0;
        for(uint32_t i=1;i<=o.repetitions;++i) {
            const bool record_out=!o.dump_output.empty() && i==o.repetitions;
            auto t=run(model,o,input,false,record_out); emit(out,t,o,i);
            if(record_out) write_outputs(tokenizer,t,o.dump_output);
            total_seconds+=t.decode_wall; total_tokens+=t.tokens;
            min_free=std::min({min_free,t.before.free,t.after.free});
        }
        const auto after=memory(); min_free=std::min(min_free,after.free);
        out<<"{\"kind\":\"engine_benchmark_summary\",\"completed_trials\":"<<o.repetitions<<",\"actual_timed_decode_tokens\":"<<total_tokens
            <<",\"total_decode_seconds\":"<<total_seconds<<",\"weighted_decode_tokens_per_second\":";
        ratio(out,static_cast<double>(total_tokens),total_seconds);
        out<<",\"device_free_after_load\":"<<loaded.free<<",\"device_free_after_trials\":"<<after.free
            <<",\"device_used_max_endpoint_sample_bytes\":"<<before.total-min_free
            <<",\"device_allocation_delta_load_bytes\":";
        if(before.free>=loaded.free) out<<before.free-loaded.free; else out<<"null";
        out<<",\"memory_is_true_peak\":false,\"warmup_complete\":"<<(o.warmup>0?"true":"false")<<",\"cache_reuse\":false"
            <<",\"tokenizer_reference\":\"NOT_RUN\",\"numerical_reference\":\"NOT_RUN\""
            <<",\"capacity_target\":\"NOT_RUN\",\"speed_target\":\"NOT_RUN\"}\n";
        out.flush(); if(!out) throw std::runtime_error("JSONL output write failed");
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"g4_engine_bench: "<<e.what()<<'\n';
        if(output->good()) { *output<<"{\"kind\":\"engine_benchmark_failure\",\"error\":"; g4::json_string(*output,e.what()); *output<<"}\n"; output->flush(); }
        return 1;
    }
}
