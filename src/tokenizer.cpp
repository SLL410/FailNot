#include "g4/tokenizer.hpp"
#include "g4/gguf.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

// Independent C++ implementation; no llama runtime or copied runtime source.
// Semantic sources pinned for review:
// Hugging Face tokenizers 0.22.2 (Apache-2.0), models/bpe/model.rs and word.rs:
// https://github.com/huggingface/tokenizers/tree/v0.22.2/tokenizers/src/models/bpe
// Gemma tokenizer.json (normalizer/BPE/decoder), SHA256:
// cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f
// https://huggingface.co/unsloth/gemma-4-26B-A4B-it/resolve/60941ad6341d0b7af91277ff25c4175f08b56819/tokenizer.json
// All vocabulary IDs and ordered merges were compared with the local GGUF.
// Cross-check only: llama.cpp (MIT), src/llama-vocab.cpp at commit
// 9214bdb554544c35e4a9e2c2e8b75d8cfee330ab (Gemma4 raw UTF-8 BPE).
// No upstream code is incorporated, so no third-party runtime license applies
// to this original implementation. Source licenses above describe references.
namespace g4 {
namespace {
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error("Tokenizer: " + s); }
constexpr std::string_view space = "\xe2\x96\x81";
bool tool_token(std::string_view s) {
    return s=="<|tool_call>" || s=="<tool_call|>" ||
           s=="<|tool_response>" || s=="<tool_response|>" || s=="<|\"|>";
}
std::string valid_utf8(std::string_view s) {
    std::string out;
    for(std::size_t p=0;p<s.size();) {
        const auto b=static_cast<unsigned char>(s[p]);
        const std::size_t n=b<0x80?1:b>=0xc2 && b<=0xdf?2:
                            b>=0xe0 && b<=0xef?3:b>=0xf0 && b<=0xf4?4:0;
        if(!n) {out+="\xef\xbf\xbd";++p;continue;}
        std::size_t k=1;
        for(;k<n && p+k<s.size();++k) {
            const auto c=static_cast<unsigned char>(s[p+k]);
            if(c<0x80 || c>0xbf || (k==1 &&
               ((b==0xe0 && c<0xa0) || (b==0xed && c>0x9f) ||
                (b==0xf0 && c<0x90) || (b==0xf4 && c>0x8f)))) break;
        }
        // Consume only the valid prefix of a malformed sequence, preserving
        // the following character and replacing a truncated prefix once.
        if(k==n) out.append(s.substr(p,n));
        else out+="\xef\xbf\xbd";
        p+=k;
    }
    return out;
}
std::uint64_t pair_key(TokenId a, TokenId b) {
    return (std::uint64_t(std::uint32_t(a)) << 32) | std::uint32_t(b);
}
// Reject malformed UTF-8 instead of silently dropping or normalizing bytes.
std::pair<std::uint32_t, std::size_t> codepoint(std::string_view s, std::size_t p) {
    auto b = static_cast<unsigned char>(s[p]);
    std::size_t n = b < 0x80 ? 1 : b >= 0xc2 && b <= 0xdf ? 2 :
                    b >= 0xe0 && b <= 0xef ? 3 : b >= 0xf0 && b <= 0xf4 ? 4 : 0;
    if (!n || n > s.size() - p) fail("invalid UTF-8 input");
    std::uint32_t c = b & (n == 1 ? 0x7f : n == 2 ? 0x1f : n == 3 ? 0xf : 7);
    for (std::size_t k = 1; k < n; ++k) {
        auto v = static_cast<unsigned char>(s[p+k]);
        if ((v & 0xc0) != 0x80) fail("invalid UTF-8 input");
        c = (c << 6) | (v & 63);
    }
    if ((n == 2 && c < 0x80) || (n == 3 && c < 0x800) ||
        (n == 4 && c < 0x10000) || (c >= 0xd800 && c <= 0xdfff) || c > 0x10ffff)
        fail("invalid UTF-8 input");
    return {c,n};
}
bool whitespace(std::uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 ||
           c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
           c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}
std::string_view trim(std::string_view s) {
    std::size_t first = s.size(), last = 0;
    for (std::size_t p = 0; p < s.size();) {
        auto [c,n] = codepoint(s,p);
        if (!whitespace(c)) { first = std::min(first,p); last = p+n; }
        p += n;
    }
    return last ? s.substr(first,last-first) : s.substr(0,0);
}
const MetadataArray& array(const GgufReader& r, std::string_view key, MetadataType t) {
    auto it = r.metadata().find(key);
    if (it == r.metadata().end() || it->second.type != MetadataType::array)
        fail("missing metadata array: " + std::string(key));
    const auto& a = std::get<MetadataArray>(it->second.value);
    if (a.element_type != t) fail("wrong array element type: " + std::string(key));
    return a;
}
bool boolean(const GgufReader& r, std::string_view key, bool fallback) {
    auto it = r.metadata().find(key);
    if (it == r.metadata().end()) return fallback;
    if (it->second.type != MetadataType::boolean) fail("wrong boolean metadata type");
    return std::get<bool>(std::get<MetadataScalar>(it->second.value));
}
} // namespace
struct Tokenizer::Impl {
    struct Rule { std::size_t rank; TokenId result; };
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    std::unordered_map<std::string,TokenId> ids;
    std::unordered_map<std::uint64_t,Rule> rules;
    std::array<TokenId,256> bytes{};
    std::string chat;
    TokenId bos = -1, eos = -1;
    bool add_bos = true;
    explicit Impl(const GgufReader& r) {
        if (r.get_string("tokenizer.ggml.model") != "gemma4") fail("only gemma4 BPE is supported");
        if (boolean(r,"tokenizer.ggml.add_space_prefix",false) ||
            boolean(r,"tokenizer.ggml.add_eos_token",false)) fail("unsupported Gemma4 metadata settings");
        add_bos = boolean(r,"tokenizer.ggml.add_bos_token",true);
        const auto& ts = array(r,"tokenizer.ggml.tokens",MetadataType::string);
        const auto& tt = array(r,"tokenizer.ggml.token_type",MetadataType::int32);
        if (ts.values.empty() || ts.values.size() > std::size_t(INT32_MAX) ||
            ts.values.size() != tt.values.size()) fail("invalid vocabulary size/types");
        tokens.reserve(ts.values.size()); types.reserve(ts.values.size()); ids.reserve(ts.values.size());
        for (std::size_t i = 0; i < ts.values.size(); ++i) {
            tokens.emplace_back(std::get<std::string_view>(ts.values[i]));
            types.push_back(std::get<std::int32_t>(tt.values[i]));
            if (tokens.back().empty() || !ids.emplace(tokens.back(),TokenId(i)).second)
                fail("empty or duplicate vocabulary entry");
            if (types.back()!=1 && types.back()!=3 && types.back()!=4 && types.back()!=6)
                fail("unsupported token type");
            if (types.back()==6) {
                const auto& b=tokens.back();
                auto hex=[](char c) {return (c>='0' && c<='9') || (c>='A' && c<='F');};
                if (b.size()!=6 || b.substr(0,3)!="<0x" || b[5]!='>' || !hex(b[3]) || !hex(b[4]))
                    fail("invalid byte fallback spelling");
            }
        }
        auto special_id = [&](std::string_view key, std::string_view spelling) {
            auto id = r.get_uint(key);
            if (!id || *id >= tokens.size() || tokens[*id] != spelling || types[*id]!=3)
                fail("invalid special token metadata: " + std::string(key));
            return TokenId(*id);
        };
        bos = special_id("tokenizer.ggml.bos_token_id","<bos>");
        eos = special_id("tokenizer.ggml.eos_token_id","<eos>");
        for (unsigned b=0;b<256;++b) {
            constexpr char hex[]="0123456789ABCDEF";
            std::string key="<0x00>"; key[3]=hex[b>>4]; key[4]=hex[b&15];
            auto it=ids.find(key);
            if (it==ids.end() || types[it->second]!=6) fail("missing byte fallback token");
            bytes[b]=it->second;
        }
        const auto& ms=array(r,"tokenizer.ggml.merges",MetadataType::string);
        rules.reserve(ms.values.size());
        for (std::size_t rank=0;rank<ms.values.size();++rank) {
            auto m=std::get<std::string_view>(ms.values[rank]);
            auto sep=m.find(' ',1);
            if (sep==std::string_view::npos || sep+1==m.size()) fail("invalid merge record");
            auto a=ids.find(std::string(m.substr(0,sep))), b=ids.find(std::string(m.substr(sep+1)));
            auto c=ids.find(std::string(m.substr(0,sep))+std::string(m.substr(sep+1)));
            if (a==ids.end() || b==ids.end() || c==ids.end() || types[c->second]!=1)
                fail("merge references invalid vocabulary entry");
            if (!rules.emplace(pair_key(a->second,b->second),Rule{rank,c->second}).second)
                fail("duplicate BPE merge");
        }
        chat=std::string(r.get_string("tokenizer.chat_template").value_or(""));
    }
    void check(TokenId id) const {
        if (id<0 || std::size_t(id)>=tokens.size()) fail("token ID out of range");
    }
    std::vector<TokenId> encode(std::string_view text, bool bos_requested) const {
        struct Node { TokenId id; std::size_t prev,next; };
        struct Candidate { std::size_t rank,left,right; TokenId a,b,result; };
        struct Later { bool operator()(const Candidate& a,const Candidate& b) const {
            return a.rank!=b.rank ? a.rank>b.rank : a.left>b.left;
        }};
        constexpr auto none=std::numeric_limits<std::size_t>::max();
        std::vector<Node> nodes;
        auto append=[&](TokenId id) { auto n=nodes.size(); nodes.push_back({id,n?n-1:none,none});
            if(n) nodes[n-1].next=n; };
        for(std::size_t p=0;p<text.size();) {
            auto [c,n]=codepoint(text,p);
            auto piece=c==32 ? space : text.substr(p,n);
            auto it=ids.find(std::string(piece));
            if(it!=ids.end() && types[it->second]==1) append(it->second);
            else for(unsigned char b:piece) append(bytes[b]);
            p+=n;
        }
        std::priority_queue<Candidate,std::vector<Candidate>,Later> q;
        auto offer=[&](std::size_t l,std::size_t r) {
            if(l==none || r==none) return;
            auto it=rules.find(pair_key(nodes[l].id,nodes[r].id));
            if(it!=rules.end()) q.push({it->second.rank,l,r,nodes[l].id,nodes[r].id,it->second.result});
        };
        for(std::size_t i=1;i<nodes.size();++i) offer(i-1,i);
        while(!q.empty()) {
            auto x=q.top();q.pop();auto& l=nodes[x.left];auto& r=nodes[x.right];
            if(l.id!=x.a || r.id!=x.b || l.next!=x.right) continue;
            l.id=x.result;l.next=r.next;r.id=-1;
            if(l.next!=none) nodes[l.next].prev=x.left;
            offer(l.prev,x.left);offer(x.left,l.next);
        }
        std::vector<TokenId> out;
        if(bos_requested && add_bos) out.push_back(bos);
        for(const auto& n:nodes) if(n.id>=0) out.push_back(n.id);
        return out;
    }
};
Tokenizer::Tokenizer(const GgufReader& r):impl_(std::make_unique<Impl>(r)) {}
Tokenizer::~Tokenizer()=default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept=default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept=default;
std::vector<TokenId> Tokenizer::encode(std::string_view text,bool bos,InputModality modality) const {
    if(modality!=InputModality::text) fail("unsupported media input; text only");
    return impl_->encode(text,bos);
}
std::string Tokenizer::token_piece(TokenId id,bool skip) const {
    impl_->check(id);auto type=impl_->types[id];const auto& s=impl_->tokens[id];
    if(type==3 || type==4) return skip ? "" : s;
    if(type==6) {
        auto hex=[](char c) {return c<='9'?c-'0':c-'A'+10;};
        return std::string(1,char((hex(s[3])<<4)|hex(s[4])));
    }
    std::string out;
    for(std::size_t p=0;p<s.size();) {
        if(s.compare(p,space.size(),space)==0) {out+=' ';p+=space.size();}
        else out+=s[p++];
    }
    return out;
}
std::string Tokenizer::decode(std::span<const TokenId> ids,bool skip) const {
    return decode(ids,skip?DecodePolicy::text:DecodePolicy::all_special);
}
std::string Tokenizer::decode(std::span<const TokenId> ids,DecodePolicy policy) const {
    std::string out;
    for(auto id:ids) {
        impl_->check(id);
        const bool skip=policy!=DecodePolicy::all_special &&
                        !(policy==DecodePolicy::tool_calls && tool_token(impl_->tokens[id]));
        out+=token_piece(id,skip);
    }
    return valid_utf8(out);
}
TokenId Tokenizer::special_token(std::string_view s) const {
    auto it=impl_->ids.find(std::string(s));
    if(it==impl_->ids.end() || !is_special(it->second)) fail("unknown special token spelling");
    if(s.find("image")!=s.npos || s.find("audio")!=s.npos || s.find("video")!=s.npos)
        fail("unsupported media special token");
    return it->second;
}
bool Tokenizer::is_special(TokenId id) const {impl_->check(id);return impl_->types[id]==3 || impl_->types[id]==4;}
bool Tokenizer::is_end_of_generation(TokenId id) const {
    impl_->check(id);return id==impl_->eos || impl_->tokens[id]=="<turn|>" ||
                           impl_->tokens[id]=="<|tool_response>";
}
std::size_t Tokenizer::vocab_size() const {return impl_->tokens.size();}
TokenId Tokenizer::bos_id() const {return impl_->bos;}
TokenId Tokenizer::eos_id() const {return impl_->eos;}
std::string_view Tokenizer::chat_template() const {return impl_->chat;}
std::vector<TokenId> Tokenizer::encode_chat_user(std::string_view text,InputModality modality) const {
    if(modality!=InputModality::text) fail("unsupported media input; text only");
    // Pin the complete embedded template, not a few matching substrings. This
    // bounded renderer must fail closed if an unverified template is supplied.
    // Supported no-thinking Gemma 4 templates:
    //  1. Official Unsloth Gemma 4 IT QAT template (len=18924,
    //     SHA256: 845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b)
    //  2. Gemma 4 Heretic template (len=16934,
    //     SHA256: 94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413)
    std::uint64_t fingerprint=14695981039346656037ULL;
    for(unsigned char b:impl_->chat) fingerprint=(fingerprint^b)*1099511628211ULL;
    const bool pinned_unsloth = impl_->chat.size()==18924 && fingerprint==0xe9f262823e5bda06ULL;
    const bool pinned_heretic = impl_->chat.size()==16934 && fingerprint==0x42c43f5ac13ede11ULL;
    if(!pinned_unsloth && !pinned_heretic)
        fail("embedded chat template is not a pinned Gemma 4 no-thinking template");
    std::vector<TokenId> out{bos_id(),special_token("<|turn>")};
    auto literal=[&](std::string_view s) {auto v=encode(s,false);out.insert(out.end(),v.begin(),v.end());};
    literal("user\n");literal(trim(text));out.push_back(special_token("<turn|>"));literal("\n");
    out.push_back(special_token("<|turn>"));literal("model\n");
    out.push_back(special_token("<|channel>"));literal("thought\n");out.push_back(special_token("<channel|>"));
    return out;
}
} // namespace g4
