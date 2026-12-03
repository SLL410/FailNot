#include "g4/gguf.hpp"
#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#ifdef _WIN32
#include <atomic>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("test requirement failed"); }
using Bytes = std::vector<unsigned char>;
void put(Bytes& b, std::uint64_t n, unsigned width) {
    for (unsigned i = 0; i < width; ++i) b.push_back(static_cast<unsigned char>(n >> (8*i)));
}
void str(Bytes& b, std::string_view s) {
    put(b, s.size(), 8); b.insert(b.end(), s.begin(), s.end());
}
void overwrite(Bytes& b, std::size_t pos, std::uint64_t n, unsigned width) {
    for (unsigned i = 0; i < width; ++i) b.at(pos+i) = static_cast<unsigned char>(n >> (8*i));
}
struct Fixture {
    Bytes bytes;
    std::size_t alignment, boolean, array_count, dims, dtype, offset, data;
};
Fixture fixture() {
    Fixture f{}; auto& b = f.bytes;
    put(b, 0x46554747, 4); put(b, 3, 4); put(b, 1, 8); put(b, 5, 8);
    str(b, "general.alignment"); put(b, 4, 4); f.alignment=b.size(); put(b, 64, 4);
    str(b, "name"); put(b, 8, 4); str(b, "test");
    str(b, "flag"); put(b, 7, 4); f.boolean=b.size(); put(b, 1, 1);
    str(b, "epsilon"); put(b, 6, 4); put(b, std::bit_cast<std::uint32_t>(0.5f), 4);
    str(b, "tokens"); put(b, 9, 4); put(b, 8, 4); f.array_count=b.size(); put(b, 2, 8);
    str(b, "one"); str(b, "two");
    str(b, "weight"); put(b, 2, 4); f.dims=b.size(); put(b, 32, 8); put(b, 2, 8);
    f.dtype=b.size(); put(b, 2, 4); f.offset=b.size(); put(b, 0, 8);
    while (b.size()%64) b.push_back(0);
    f.data=b.size(); b.resize(b.size()+36, 0x5a);
    return f;
}
struct Temp {
    std::filesystem::path path;
    Temp() {
#ifdef _WIN32
        static std::atomic<uint64_t> seq{0};
        path = std::filesystem::temp_directory_path() /
               ("g4-gguf-test-" + std::to_string(_getpid()) + "-" + std::to_string(++seq) + ".gguf");
#else
        char p[]="/tmp/g4-gguf-test-XXXXXX";
        int fd=::mkstemp(p); if(fd<0) throw std::runtime_error("mkstemp");
        ::close(fd); path=p;
#endif
    }
    ~Temp() { std::error_code e; std::filesystem::remove(path,e); }
    void write(const Bytes& b) {
        std::ofstream out(path, std::ios::binary|std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
        if (!out) throw std::runtime_error("fixture write failed");
    }
};
void reject(const Bytes& b) {
    Temp t; t.write(b); bool rejected=false;
    try { g4::GgufReader r(t.path); } catch(const std::runtime_error&) { rejected=true; }
    require(rejected);
}
void synthetic() {
    auto f=fixture(); Temp t; t.write(f.bytes);
    {
        g4::GgufReader r(t.path);
        require(r.alignment()==64 && r.data_offset()==f.data);
        require(r.file_byte_size()==f.bytes.size() && r.tensor_byte_size()==36);
        require(r.get_string("name")=="test" && r.get_float("epsilon")==0.5);
        require(r.get_uint("general.alignment")==64 && !r.get_uint("missing"));
        const auto& a=std::get<g4::MetadataArray>(r.metadata().at("tokens").value);
        require(a.values.size()==2 && std::get<std::string_view>(a.values[1])=="two");
        require(r.tensors().size()==1 && r.find_tensor("weight")->element_count==64);
        auto bytes=r.tensor_data("weight"); require(bytes.size()==36 && bytes[0]==std::byte{0x5a});
        require(r.tensor_file_offset("weight")==f.data);
        std::vector<std::byte> streamed(36);
        r.read_at(r.tensor_file_offset("weight"), streamed.data(), streamed.size());
        require(std::equal(streamed.begin(), streamed.end(), bytes.begin(), bytes.end()));
        r.drop_cache(r.tensor_file_offset("weight"), streamed.size());
        auto moved=std::move(r); require(moved.tensor_data("weight").data()==bytes.data());
        std::vector<std::byte> moved_streamed(36);
        moved.read_at(moved.tensor_file_offset("weight"), moved_streamed.data(), moved_streamed.size());
        require(moved_streamed == streamed);
        bool threw=false; try { (void)moved.get_uint("flag"); } catch(const std::runtime_error&) { threw=true; }
        require(threw);
        threw=false; try { (void)moved.tensor_data("missing"); } catch(const std::out_of_range&) { threw=true; }
        require(threw);
        threw=false; try { moved.read_at(moved.file_byte_size(), moved_streamed.data(), 1); } catch(const std::runtime_error&) { threw=true; }
        require(threw);
    }
    // Every proper prefix is invalid, including partial payloads and padding.
    for(std::size_t n=0;n<f.bytes.size();++n) reject(Bytes(f.bytes.begin(),f.bytes.begin()+n));
    for(auto [pos,n,width] : std::vector<std::tuple<std::size_t,std::uint64_t,unsigned>>{
        {0,0,4},{4,2,4},{8,UINT64_MAX,8},{16,UINT64_MAX,8},
        {24,UINT64_MAX,8},{f.alignment,0,4},{f.alignment,3,4},
        {f.boolean,2,1},{f.array_count,UINT64_MAX,8},
        {f.dims,0,8},{f.dims,31,8},{f.dims,UINT64_MAX,8},
        {f.dims+8,INT64_MAX,8},{f.dtype,999,4},{f.offset,1,8},
        {f.offset,UINT64_MAX-63,8},{f.offset,64,8}}) {
        auto b=f.bytes; overwrite(b,pos,n,width); reject(b);
    }
    auto b=f.bytes; overwrite(b,f.dtype,0,4); b.resize(f.data+256); t.write(b);
    { g4::GgufReader r(t.path); require(r.tensor_byte_size()==256); }
    // Duplicate tensor descriptors with otherwise valid nonoverlapping payloads.
    b=f.bytes;
    auto descriptor_begin=f.dims-18; // string length, "weight", dimension count.
    Bytes descriptor(b.begin()+descriptor_begin,b.begin()+f.offset+8);
    overwrite(descriptor,descriptor.size()-8,64,8);
    b.resize(f.offset+8); b.insert(b.end(),descriptor.begin(),descriptor.end());
    overwrite(b,8,2,8); while(b.size()%64)b.push_back(0); b.resize(b.size()+100);
    reject(b);
    // A distinct second name must still be rejected when payload ranges overlap.
    b=f.bytes;
    descriptor.assign(b.begin()+descriptor_begin,b.begin()+f.offset+8);
    descriptor[8]='W';
    b.resize(f.offset+8); b.insert(b.end(),descriptor.begin(),descriptor.end());
    overwrite(b,8,2,8); while(b.size()%64)b.push_back(0); b.resize(b.size()+100);
    reject(b);
    // Arrays cannot contain arrays, even when their element count is zero.
    b=f.bytes; overwrite(b,f.array_count-4,9,4); overwrite(b,f.array_count,0,8); reject(b);
    // Duplicate metadata keys and unknown scalar types.
    b.clear(); put(b,0x46554747,4); put(b,3,4); put(b,0,8); put(b,2,8);
    for(unsigned i=0;i<2;++i) { str(b,"duplicate"); put(b,0,4); put(b,1,1); }
    while(b.size()%32)b.push_back(0);
    reject(b);
    b=f.bytes; overwrite(b,f.boolean-4,13,4); reject(b);
}
void all_metadata_types() {
    for(std::uint32_t type=0;type<=12;++type) {
        if(type==9) continue;
        Bytes b; put(b,0x46554747,4); put(b,3,4); put(b,0,8); put(b,2,8);
        auto scalar=[&](Bytes& out) {
            if(type==8) str(out,std::string_view("a\0b",3));
            else {
                constexpr unsigned widths[]={1,1,2,2,4,4,4,1,8,0,8,8,8};
                auto value=std::uint64_t{1};
                if(type==6)value=std::bit_cast<std::uint32_t>(1.5f);
                if(type==12)value=std::bit_cast<std::uint64_t>(2.5);
                put(out,value,widths[type]);
            }
        };
        str(b,"scalar"); put(b,type,4); scalar(b);
        str(b,"array"); put(b,9,4); put(b,type,4); put(b,2,8); scalar(b); scalar(b);
        while(b.size()%32)b.push_back(0);
        Temp temp; temp.write(b); g4::GgufReader r(temp.path);
        require(static_cast<unsigned>(r.metadata().at("scalar").type)==type);
        auto& array=std::get<g4::MetadataArray>(r.metadata().at("array").value);
        require(array.values.size()==2 && static_cast<unsigned>(array.element_type)==type);
        if(type==8) require(r.get_string("scalar")->size()==3);
        else if(type==6 || type==12) require(*r.get_float("scalar")== (type==6?1.5:2.5));
        else if(type!=7)require(r.get_uint("scalar")==1);
    }
    Bytes b; put(b,0x46554747,4); put(b,3,4); put(b,0,8); put(b,1,8);
    str(b,"negative"); put(b,11,4); put(b,UINT64_MAX,8);
    while(b.size()%32)b.push_back(0);
    Temp temp; temp.write(b); g4::GgufReader r(temp.path);
    require(std::get<std::int64_t>(std::get<g4::MetadataScalar>(r.metadata().at("negative").value))==-1);
    bool threw=false; try { (void)r.get_uint("negative"); } catch(const std::runtime_error&) { threw=true; }
    require(threw);
}
void actual(const std::filesystem::path& path) {
    g4::GgufReader r(path);
    require(r.tensors().size()==658 && !r.metadata().empty());
    require(r.file_byte_size()>r.tensor_byte_size());
    std::size_t f32=0,q4=0; std::uint64_t total=0;
    const std::byte* base=nullptr;
    for(const auto& t:r.tensors()) {
        require(t.dtype==0 || t.dtype==2);
        if(t.dtype==0)++f32; else ++q4;
        auto b=r.tensor_data(t.name); require(b.size()==t.byte_size);
        require(r.find_tensor(t.name)==&t);
        auto candidate=b.data()-static_cast<std::ptrdiff_t>(t.offset);
        if(!base)base=candidate; else require(base==candidate);
        total+=b.size();
    }
    require(f32==392 && q4==266 && total==r.tensor_byte_size());
    require(r.get_string("general.architecture").has_value());
    std::cout<<"actual file: "<<f32<<" F32, "<<q4<<" Q4_0, "<<total<<" payload bytes\n";
}
}
int main(int argc,char** argv) {
    try {
        synthetic();
        all_metadata_types();
        if(argc>1)actual(argv[1]);
        std::cout<<"GGUF tests passed\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
