#include "g4/tokenizer.hpp"
#include "g4/gguf.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Golden IDs: tokenizers==0.22.2, gguf==0.19.0; BPE constructed from local
// tokenizer.ggml.tokens and merges, Replace(" ", "▁"), ByteFallback decoder.
// Added-token matching disabled for raw user text. Source tokenizer.json SHA256
// cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f.
// Local GGUF SHA256 2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd.
// Reference vocab and ordered merges match the GGUF exactly (262144/514906).
// Regeneration: GGUFReader(path).fields[key].contents(); use BPE(vocab,
// [tuple(s.split(" ",1)) for s in merges], byte_fallback=True, unk_token="<unk>").
// Normalize with normalizers.Replace(" ", "▁"); no added tokens or BOS.
namespace {
void require(bool x,const char* s) {if(!x) throw std::runtime_error(s);}
template<class F> void rejects(F f) {
    try {f();} catch(const std::runtime_error&) {return;}
    throw std::runtime_error("expected rejection");
}
std::string unhex(std::string_view hex) {
    std::string s;
    auto nibble=[](char c) {return c<='9'?c-'0':c-'a'+10;};
    for(std::size_t p=0;p<hex.size();p+=2) s+=char((nibble(hex[p])<<4)|nibble(hex[p+1]));
    return s;
}
struct Case {std::string text;std::vector<g4::TokenId> ids;};
std::vector<Case> cases() {return {
{unhex(""),{}},
{unhex("48656c6c6f2c20776f726c6421"),{9259,236764,1902,236888}},
{unhex("54686520717569636b2062726f776e20666f78206a756d7073206f76657220746865206c617a7920646f672e"),{818,3823,8864,37423,38167,1024,506,31770,4799,236761}},
{unhex("49276d207472616e736c6174696e67204b6f7265616e20696e746f20456e676c6973682e"),{236777,236789,236757,81016,21568,1131,5422,236761}},
{unhex("ec9588eb8595ed9598ec84b8ec9a942e20ebb288ec97ad20ec9794eca784ec9e85eb8b88eb8ba42e"),{61659,236761,33520,238726,217950,15245,236761}},
{unhex("ed959ceab5adec96b420456e676c69736820e697a5e69cace8aa9e20e4b8ade6968720d8a7d984d8b9d8b1d8a8d98ad8a920e0a4b9e0a4bfe0a4a8e0a58de0a4a6e0a580"),{114216,237430,5422,33375,238582,17346,237364,87595,85394}},
{unhex("6c696e65206f6e650a6c696e652074776f0d0a0a656e64"),{1257,886,107,1257,1156,251,108,643}},
{unhex("f09f9880f09f9a80f09f91a9f09f8fbde2808df09f92bbf09faba9"),{242398,242015,243767,242713,237243,244862,478,397,409,407}},
{unhex("20206c656164696e672020206d6964646c650920747261696c696e672020"),{138,26016,139,16599,255968,45330,138}},
{unhex("0909090d0a0b0c"),{255970,251,107,249,250}},
{unhex("3c626f733e3c656f733e3c7c7475726e3e757365720a3c7475726e7c3e3c7c696d6167657c3e"),{236820,46757,1798,211827,1798,236909,887,236813,2364,107,236820,887,236909,1798,236909,3304,111038}},
{unhex("00017f"),{238,249732,251541}},
{unhex("c3a92065cc8120efbca1efbca2efbca320e291a020e38dbf"),{236859,545,238288,236743,239549,241577,240847,85761,236743,465,379,429}},
{unhex("c2a0e28083e280afe38080"),{432,398,464,366,369,464,366,413,465,366,366}},
{unhex("e29681"),{236743}},
{unhex("3c307846463e"),{236820,236771,29414,236813}},
{unhex("0a"),{107}},
{unhex("0a0a"),{108}},
{unhex("0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"),{137}},
{unhex("0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"),{137,107}},
{unhex("0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"),{137,137}},
{unhex("0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"),{137,137,107}},
{unhex("20"),{236743}},
{unhex("2020"),{138}},
{unhex("20202020202020202020202020202020202020202020202020202020202020"),{167}},
{unhex("2020202020202020202020202020202020202020202020202020202020202020"),{167,236743}},
{unhex("20202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020"),{167,167,138}},
{unhex("5921cc81cc81ec97ad0de8aa9ef09f9880e697a5ec9588e69cac0d622ecc8130"),{236874,236888,238288,238288,238726,251,238582,242398,237205,238165,237261,251,236763,236761,238288,236771}},
{unhex("e69687cc81e4b8ad3eed959c7c63eab5ad0aec97adcc81cc81ec97ad092ce697a52ee8aa9e3f62635a3eeab5ad213cf09f9880e29681"),{237364,238288,237103,236813,237384,236909,236755,238231,107,238726,238288,238288,238726,255968,236764,237205,236761,238582,236881,17027,236953,236813,238231,200322,242398,236743}},
{unhex("ebb28832e2808de69cac63ebb288cc81093ef093808061eab5ad"),{238293,236778,237243,237261,236755,238293,238288,255968,236813,478,385,366,366,236746,238231}},
{unhex("33e4b8adf09faba9ec958821ec97ad2021e69cac58e697a558622eebb288cc8161e69cac0a0ac2a0ebb288f0938080"),{236800,237103,478,397,409,407,238165,236888,238726,1717,237261,236917,237205,236917,236763,236761,238293,229580,237261,108,432,398,238293,478,385,366,366}},
{unhex("32ec9588"),{236778,238165}},
{unhex("e69cac20ec97ad0aec9588320958eab5ad09"),{237261,30325,107,238165,236778,255968,236917,238231,255968}},
{unhex("f3bcbab6f1928593f1b3978ff1889491f09593b6f0a1bda9f0bc9884f1b88b9ef180bdabf2a8b99af3898ebcf0b9a68ef18185b2f3b2a494f0ab8fa4"),{481,426,424,420,479,384,371,385,479,417,389,381,479,374,386,383,478,387,385,420,478,399,427,407,478,426,390,370,479,422,377,396,479,366,427,409,480,406,423,392,481,375,380,426,478,423,404,380,479,367,371,416,481,416,402,386,478,409,381,402}},
{unhex("f1b58493f2b08081f2a6abbbf099b68ff09397b6f3ae948ff1858486f190ac9bf1b8b6adf0a5b89af1b79092f194a49ef19bbd98f1afa898f39288be"),{479,419,370,385,480,414,366,367,480,404,409,425,478,391,420,381,478,385,389,420,481,412,386,381,479,371,370,372,479,382,410,393,479,422,420,411,478,403,422,392,479,421,382,384,479,386,402,396,479,393,427,390,479,413,406,390,481,384,374,428}},
};}
// Chat golden IDs rendered by Jinja2==3.1.6 from the complete embedded template.
std::vector<Case> chat_cases() {return {
{unhex("48656c6c6f"),{2,105,2364,107,9259,106,107,105,4368,107,100,45518,107,101}},
{unhex("ec9588eb8595ed9598ec84b8ec9a942e0aebb288ec97aded95b420eca3bcec84b8ec9a942e"),{2,105,2364,107,61659,236761,107,238293,238726,237578,193607,236761,106,107,105,4368,107,100,45518,107,101}},
{unhex("202048656c6c6f2020"),{2,105,2364,107,9259,106,107,105,4368,107,100,45518,107,101}},
{unhex("c2a02048656c6c6f20e38080"),{2,105,2364,107,9259,106,107,105,4368,107,100,45518,107,101}},
{unhex("0a0a"),{2,105,2364,107,106,107,105,4368,107,100,45518,107,101}},
{unhex("f09f9880f09f9a80"),{2,105,2364,107,242398,242015,106,107,105,4368,107,100,45518,107,101}},
{unhex("68656c6c6f0a0a776f726c64"),{2,105,2364,107,23391,108,12392,106,107,105,4368,107,100,45518,107,101}},
{unhex("09200d0a"),{2,105,2364,107,106,107,105,4368,107,100,45518,107,101}},
{unhex("48656c6c6f09776f726c64"),{2,105,2364,107,9259,255968,12392,106,107,105,4368,107,100,45518,107,101}},
{unhex("65cc8120efbca1efbca2efbca3"),{2,105,2364,107,236744,238288,236743,239549,241577,240847,106,107,105,4368,107,100,45518,107,101}}
};}
} // namespace
int main(int argc,char** argv) {
 try {
    const char* path=argc>1 ? argv[1] : std::getenv("G4_TEST_MODEL");
    if(!path) {std::cerr<<"Provide GGUF path or G4_TEST_MODEL\n";return 77;}
    // Destroy reader immediately to exercise ownership of all mmap metadata.
    bool checkpoint_add_bos = true;
    g4::Tokenizer t=[&] {
        g4::GgufReader reader(path);
        auto it = reader.metadata().find("tokenizer.ggml.add_bos_token");
        if (it != reader.metadata().end()) {
            if (auto* sc = std::get_if<g4::MetadataScalar>(&it->second.value)) {
                if (auto* b = std::get_if<bool>(sc)) checkpoint_add_bos = *b;
            }
        }
        return g4::Tokenizer(reader);
    }();
    require(t.vocab_size()==262144 && t.bos_id()==2 && t.eos_id()==1,"model contract");
    std::size_t count=0;
    for(const auto& c:cases()) {
        const auto actual=t.encode(c.text,false);
        if(actual!=c.ids) {
            std::cerr<<"mismatch case "<<count<<"\nactual:";
            for(auto id:actual) std::cerr<<' '<<id;
            std::cerr<<"\nexpected:";for(auto id:c.ids) std::cerr<<' '<<id;
            throw std::runtime_error("reference ID mismatch");
        }
        auto expected=c.text;
        for(std::size_t p=0;(p=expected.find("▁",p))!=std::string::npos;) expected.replace(p,3," ");
        require(t.decode(actual)==expected,"decode roundtrip mismatch");
        auto bos=t.encode(c.text);
        if (checkpoint_add_bos) {
            require(bos.size()==actual.size()+1 && bos.front()==2 &&
                std::equal(actual.begin(),actual.end(),bos.begin()+1),"BOS contract");
        } else {
            require(bos==actual,"BOS disabled contract");
        }
        require(std::none_of(actual.begin(),actual.end(),[&](auto id){return t.is_special(id);}),
                "literal input injected special token");
        ++count;
    }
    for(const auto& c:chat_cases())
        require(t.encode_chat_user(c.text)==c.ids,"Jinja reference chat ID mismatch");
    require(t.special_token("<|turn>")==105,"template turn token");
    require(t.token_piece(2).empty() && t.token_piece(2,false)=="<bos>","special decode policy");
    require(t.is_end_of_generation(1) && t.is_end_of_generation(106) &&
           t.special_token("<|tool_response>")==50 && t.is_end_of_generation(50) &&
           !t.is_end_of_generation(2),"stop tokens");
    const std::vector<g4::TokenId> tool_ids{2,105,48,52,9259,52,49,50,106,1};
    const auto original_ids=tool_ids;
    require(t.decode(tool_ids,g4::DecodePolicy::tool_calls)==
            "<|tool_call><|\"|>Hello<|\"|><tool_call|><|tool_response>",
            "tool structure must survive without turn/BOS/EOS markers");
    require(t.decode(tool_ids)=="Hello","default special filtering");
    require(t.decode(tool_ids,false)==
            "<bos><|turn><|tool_call><|\"|>Hello<|\"|><tool_call|><|tool_response><turn|><eos>",
            "all-special decode policy");
    require(tool_ids==original_ids,"decode changed raw tool IDs");
    const std::array<g4::TokenId,3> response{50,9259,51};
    require(t.decode(response,g4::DecodePolicy::tool_calls)=="<|tool_response>Hello<tool_response|>",
            "tool response delimiters must survive decoding");
    for(auto id:{48,49,51,52}) require(!t.is_end_of_generation(id),"nonterminal tool token");
    for(g4::TokenId id=0;std::size_t(id)<t.vocab_size();++id) {
        require(t.is_end_of_generation(id)==(id==1 || id==50 || id==106),"checkpoint EOG set");
        if(t.is_special(id)) {
            const std::vector<g4::TokenId> ids{id};
            const bool tool=id>=48 && id<=52;
            require(t.decode(ids,g4::DecodePolicy::tool_calls)==(tool?t.token_piece(id,false):""),
                    "tool policy must suppress unrelated special tokens");
        }
    }
    auto byte_ids=[&](std::string_view bytes) {
        std::vector<g4::TokenId> ids;
        for(unsigned char b:bytes) {
            const g4::TokenId id=238+b;
            require(t.token_piece(id,false)==std::string(1,char(b)),"checkpoint byte token mapping");
            ids.push_back(id);
        }
        return ids;
    };
    const auto replacement=unhex("efbfbd");
    for(unsigned b=0;b<256;++b) {
        const auto ids=byte_ids(std::string(1,char(b)));
        require(t.decode(ids)==(b<128?std::string(1,char(b)):replacement),"single-byte UTF-8 decode");
    }
    for(const auto& c:std::vector<std::pair<std::string,std::string>>{
            {"c2a2","c2a2"},{"e282ac","e282ac"},{"f09f9880","f09f9880"},
            {"c2","efbfbd"},{"e2","efbfbd"},{"e282","efbfbd"},
            {"f0","efbfbd"},{"f09f","efbfbd"},{"f09f98","efbfbd"},
            {"e28241","efbfbd41"},{"c241","efbfbd41"},
            {"c080","efbfbdefbfbd"},{"eda080","efbfbdefbfbdefbfbd"},
            {"e08080","efbfbdefbfbdefbfbd"},
            {"f4908080","efbfbdefbfbdefbfbdefbfbd"},
            {"ff8041f09f98","efbfbdefbfbd41efbfbd"},
            {"e0a080ed9fbff0908080f48fbfbf","e0a080ed9fbff0908080f48fbfbf"}}) {
        const auto ids=byte_ids(unhex(c.first));
        const auto saved=ids;
        for(auto policy:{g4::DecodePolicy::text,g4::DecodePolicy::all_special,g4::DecodePolicy::tool_calls})
            require(t.decode(ids,policy)==unhex(c.second),"UTF-8 byte fallback recovery");
        require(ids==saved,"UTF-8 recovery changed raw IDs");
    }
    for(auto mode:{g4::InputModality::image,g4::InputModality::audio,g4::InputModality::video}) {
        rejects([&]{t.encode("",true,mode);});
        rejects([&]{t.encode_chat_user("",mode);});
    }
    rejects([&]{t.special_token("<|image|>");});
    rejects([&]{t.special_token("ordinary");});
    rejects([&]{t.token_piece(-1);});rejects([&]{t.token_piece(262144);});
    for(auto bad:{std::string("\xc0\x80",2),std::string("\xed\xa0\x80",3),
                 std::string("\xf4\x90\x80\x80",4),std::string("\xe2",1)})
        rejects([&]{t.encode(bad);});
    auto chat=t.encode_chat_user("\xc2\xa0 Hello <|turn> \xe3\x80\x80");
    require(t.decode(chat,false)==
       "<bos><|turn>user\nHello <|turn><turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
       "canonical no-thinking template");
    require(std::count(chat.begin(),chat.end(),105)==2,"user text injected chat delimiter");
    require(std::count(chat.begin(),chat.end(),2)==1,"duplicate BOS in chat");
    require(t.chat_template().find("enable_thinking")!=std::string::npos,"template retained");
    std::cout<<"PASS: "<<count<<" exact reference encodings, decode, BOS, literal specials, "
             <<"10 Jinja chat cases, tool structure/EOG, UTF-8 recovery, ID bounds, and media rejection\n";
    return 0;
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
