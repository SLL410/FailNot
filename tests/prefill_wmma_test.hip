#include "g4/prefill_wmma.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Helpers are also included by the standalone benchmark to keep its correctness
// gate identical. No test or benchmark submits GPU work without --run-gpu.
namespace g4_wmma_test {
using namespace g4::gpu;
inline bool exact_only=false;
inline bool cached_routes=false;
inline int tile_choice=0;
inline bool half_weights=false;
inline const char* precision_name(Q4WmmaPrecision p) {
    return p==Q4WmmaPrecision::fp16?"fp16":p==Q4WmmaPrecision::dual_half?"dual_half":"exact_weight_half";
}
inline void require(bool b,const char* message) {if (!b) throw std::runtime_error(message);}
inline void check(hipError_t e) {if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));}
struct Device {
    void* p=nullptr;
    explicit Device(size_t bytes) {check(hipMalloc(&p,bytes));}
    ~Device() {if (p) (void)hipFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    template<class T> T* as() const {return static_cast<T*>(p);}
};
inline uint16_t half_bits(float x) {
    const __half h=__float2half(x);uint16_t b;std::memcpy(&b,&h,2);return b;
}
inline float from_half(uint16_t bits) {
    __half h;std::memcpy(&h,&bits,2);return __half2float(h);
}
inline float weight(const unsigned char* w,size_t row,int k,int cols) {
    const auto* b=w+(row*size_t(cols/32)+k/32)*18;
    const float d=from_half(uint16_t(b[0])|(uint16_t(b[1])<<8));
    const int q=b[2+(k&15)];
    return d*float(((k&16)?(q>>4):(q&15))-8);
}
struct Fixture {
    int n,m,k,experts,top;
    bool grouped,routed;
    std::vector<unsigned char> w;
    std::vector<float> x;
    std::vector<int32_t> ids;
    Fixture(int nn,int mm,int kk,int ee=1,int tt=1,bool group=false,bool route=false,int pattern=0)
        :n(nn),m(mm),k(kk),experts(ee),top(tt),grouped(group),routed(route),
         w(size_t(ee)*mm*(kk/32)*18),x(size_t(nn)*(route?tt:1)*kk),ids(size_t(nn)*tt) {
        std::mt19937 gen(173+nn+mm+kk+pattern);
        std::uniform_real_distribution<float> val(-1.f,1.f);
        for (size_t b=0;b<w.size();b+=18) {
            // Non-power-of-two, signed half scales exercise low-half correction.
            const auto bits=half_bits(val(gen)*.173f);
            w[b]=bits&255;w[b+1]=bits>>8;
            for (int j=0;j<16;++j) w[b+2+j]=static_cast<unsigned char>(gen());
        }
        for (size_t i=0;i<x.size();++i) x[i]=val(gen)*(i%17==0?8.f:1.f)+.000137f;
        for (size_t i=0;i<ids.size();++i) {
            if (pattern==1) ids[i]=experts-1;
            else if (pattern==2) ids[i]=int(i/tt)%experts;
            else ids[i]=int(gen()%experts);
        }
    }
    size_t outputs() const {return size_t(n)*(grouped?top:1)*m;}
    double reference(size_t index,double* magnitude=nullptr) const {
        const size_t assignment=index/m, row=index%m;
        const int expert=grouped?ids[assignment]:0;
        const size_t input=grouped&&!routed?assignment/top:assignment;
        double sum=0,scale=0;
        for (int j=0;j<k;++j) {
            const double product=double(weight(w.data(),size_t(expert)*m+row,j,k))*x[input*k+j];
            sum+=product;scale+=std::fabs(product);
        }
        if (magnitude) *magnitude=scale;
        return sum;
    }
};
struct Metrics {double max_abs=0,relative_l2=0,scaled_max=0;size_t checked=0;};
inline Metrics verify(const Fixture& f,const std::vector<float>& y,Q4WmmaPrecision mode,size_t samples=8192) {
    require(y.size()==f.outputs(),"wrong output extent");
    Metrics result;
    double error2=0,reference2=0;
    // Sample evenly across every expert/token/output row for large shapes.
    const size_t count=std::min(samples,y.size());
    for (size_t sample=0;sample<count;++sample) {
        const size_t i=count==1?0:sample*(y.size()-1)/(count-1);
        double magnitude=0;const double ref=f.reference(i,&magnitude);
        require(std::isfinite(y[i]),"nonfinite output");
        const double error=std::fabs(double(y[i])-ref);
        const double tolerance=mode!=Q4WmmaPrecision::fp16?
            3e-5+2e-6*magnitude:3e-5+5e-4*magnitude;
        result.max_abs=std::max(result.max_abs,error);
        result.scaled_max=std::max(result.scaled_max,error/tolerance);
        error2+=error*error;reference2+=ref*ref;
    }
    result.checked=count;result.relative_l2=std::sqrt(error2/std::max(reference2,1e-30));
    const double l2_limit=mode!=Q4WmmaPrecision::fp16?8e-6:1e-3;
    if (result.scaled_max>1 || result.relative_l2>l2_limit) {
        std::cerr<<"numerical failure max_abs="<<result.max_abs<<" relative_l2="<<result.relative_l2
                 <<" scaled_max="<<result.scaled_max<<'\n';
        throw std::runtime_error("Q4 WMMA numerical gate failed");
    }
    return result;
}
struct GpuFixture {
    const Fixture& f;
    Device packed,input,output,ids,workspace,status;
    std::unique_ptr<Device> prepacked;
    hipStream_t stream=nullptr;
    Q4WmmaRouteShape shape;
    size_t workspace_bytes;
    explicit GpuFixture(const Fixture& fixture,bool own_routes=true):f(fixture),packed(f.w.size()+1),
        input(f.x.size()*4),output((f.outputs()+16)*4),ids(f.ids.size()*4),
        workspace(own_routes?q4_wmma_route_workspace_bytes({f.n,f.experts,f.top}):4),status(4),
        shape{f.n,f.experts,f.top},workspace_bytes(own_routes?q4_wmma_route_workspace_bytes(shape):0) {
        check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        // An unaligned weight pointer must remain supported by the byte decoder.
        check(hipMemcpy(static_cast<unsigned char*>(packed.p)+1,f.w.data(),f.w.size(),hipMemcpyHostToDevice));
        check(hipMemcpy(input.p,f.x.data(),f.x.size()*4,hipMemcpyHostToDevice));
        check(hipMemcpy(ids.p,f.ids.data(),f.ids.size()*4,hipMemcpyHostToDevice));
        check(hipMemset(output.p,0xcd,(f.outputs()+16)*4));
        check(hipMemset(status.p,0,4));
        if (half_weights && f.grouped && tile_choice) {
            prepacked=std::make_unique<Device>(q4_wmma_f16_weight_bytes(f.experts,f.m,f.k));
            expand();
        }
    }
    ~GpuFixture() {if (stream) {(void)hipStreamSynchronize(stream);(void)hipStreamDestroy(stream);}}
    const void* weights() const {return static_cast<const unsigned char*>(packed.p)+1;}
    void expand() {
        if (prepacked) q4_wmma_unpack_exact_f16(weights(),prepacked->p,f.experts,f.m,f.k,
            status.as<uint32_t>(),stream);
    }
    void prepare() {
        if (f.grouped) q4_wmma_build_routes(ids.as<int32_t>(),workspace.p,workspace_bytes,shape,stream);
    }
    void enqueue(Q4WmmaPrecision precision) {
        Q4WmmaOptions options{precision,status.as<uint32_t>()};
        if (precision==Q4WmmaPrecision::exact_weight_half && tile_choice)
            options.tile=tile_choice==1?Q4WmmaExpertTile::rows64_k128:tile_choice==2?
                Q4WmmaExpertTile::square64_k64:Q4WmmaExpertTile::register64_k32;
        if (f.grouped && cached_routes) {
            require(precision==Q4WmmaPrecision::exact_weight_half && !tile_choice && !half_weights,
                    "cached-route requires exact weights and the original packed tile");
            q4_wmma_grouped_exact_cached_routes(weights(),input.as<float>(),output.as<float>(),
                f.m,f.k,f.routed,workspace.p,workspace_bytes,shape,status.as<uint32_t>(),stream);
        } else if (f.grouped && tile_choice && precision==Q4WmmaPrecision::exact_weight_half)
            q4_wmma_grouped_exact_tiled(prepacked?prepacked->p:weights(),input.as<float>(),output.as<float>(),
                f.m,f.k,f.routed,bool(prepacked),workspace.p,workspace_bytes,shape,
                tile_choice==1?Q4WmmaExpertTile::rows64_k128:tile_choice==2?
                    Q4WmmaExpertTile::square64_k64:Q4WmmaExpertTile::register64_k32,
                status.as<uint32_t>(),stream);
        else if (f.grouped) q4_wmma_grouped(weights(),input.as<float>(),output.as<float>(),f.m,f.k,
            f.routed,workspace.p,workspace_bytes,shape,options,stream);
        else q4_wmma_dense(weights(),input.as<float>(),output.as<float>(),f.n,f.m,f.k,options,stream);
    }
    uint32_t flags() {
        check(hipStreamSynchronize(stream));uint32_t a=0,b=0;
        check(hipMemcpy(&a,status.p,4,hipMemcpyDeviceToHost));
        if (f.grouped) check(hipMemcpy(&b,q4_wmma_route_status(workspace.p),4,hipMemcpyDeviceToHost));
        return a|b;
    }
    std::vector<float> read() {
        check(hipStreamSynchronize(stream));std::vector<float> y(f.outputs());
        check(hipMemcpy(y.data(),output.p,y.size()*4,hipMemcpyDeviceToHost));
        uint32_t guard[16];
        check(hipMemcpy(guard,output.as<float>()+f.outputs(),sizeof(guard),hipMemcpyDeviceToHost));
        for (auto v:guard) require(v==0xcdcdcdcdu,"output tail overwritten");
        return y;
    }
};
inline void numerical(const Fixture& f) {
    GpuFixture g(f);g.prepare();
    for (auto mode:{Q4WmmaPrecision::fp16,Q4WmmaPrecision::dual_half}) {
        if (exact_only) continue;
        g.enqueue(mode);require(g.flags()==0,"unexpected device status");
        const auto m=verify(f,g.read(),mode);
        std::cout<<"PASS "<<(f.grouped?(f.routed?"routed":"shared"):"dense")
                 <<" N="<<f.n<<" M="<<f.m<<" K="<<f.k<<" E="<<f.experts
                 <<" precision="<<precision_name(mode)
                 <<" checked="<<m.checked<<" max_abs="<<m.max_abs<<" relative_l2="<<m.relative_l2<<'\n';
    }
    // Synthetic exact-half scales; this changes test data only, never a model.
    Fixture exact=f;
    for (size_t b=0;b<exact.w.size();b+=18) {
        uint16_t bits=uint16_t(exact.w[b])|(uint16_t(exact.w[b+1])<<8);
        if (std::fabs(from_half(bits))>4096.f) bits=half_bits(4096.f);
        bits&=uint16_t(0xfff8);exact.w[b]=bits&255;exact.w[b+1]=bits>>8;
    }
    GpuFixture e(exact);e.prepare();e.enqueue(Q4WmmaPrecision::exact_weight_half);
    require(e.flags()==0,"unexpected exact-weight device status");
    const auto actual=e.read();
    const auto m=verify(exact,actual,Q4WmmaPrecision::exact_weight_half);
    if (cached_routes && exact.grouped) {
        // The cached-route candidate changes addresses only. Compare every
        // output bit against the retained kernel, beyond the sampled FP64 oracle.
        const Q4WmmaOptions options{Q4WmmaPrecision::exact_weight_half,e.status.as<uint32_t>()};
        q4_wmma_grouped(e.weights(),e.input.as<float>(),e.output.as<float>(),exact.m,exact.k,
            exact.routed,e.workspace.p,e.workspace_bytes,e.shape,options,e.stream);
        require(e.flags()==0,"baseline status during full-output comparison");
        const auto baseline=e.read();
        require(std::memcmp(actual.data(),baseline.data(),actual.size()*4)==0,
                "cached-route output differs from bounded32 baseline");
    }
    std::cout<<"PASS "<<(f.grouped?(f.routed?"routed":"shared"):"dense")
             <<" N="<<f.n<<" M="<<f.m<<" K="<<f.k<<" E="<<f.experts
             <<" precision=exact_weight_half checked="<<m.checked<<" max_abs="<<m.max_abs
             <<" relative_l2="<<m.relative_l2<<'\n';
}
template<class Fn> inline void invalid(Fn fn) {
    bool threw=false;try {fn();} catch(const std::invalid_argument&) {threw=true;}
    require(threw,"expected invalid_argument");
}
inline void host_tests() {
    require(q4_wmma_routed_fragment_bytes(704,true,{1024,128,8})==23136512,"1024-row fragment workspace");
    invalid([]{(void)q4_wmma_routed_fragment_bytes(704,true,{1025,128,8});});
    invalid([]{(void)q4_wmma_routed_fragment_bytes(33,false,{512,128,8});});
    require(q4_wmma_route_workspace_bytes({512,256,8})==20736,"workspace bound changed");
    require(q4_wmma_route_workspace_bytes({1,1,1})==256,"minimum workspace");
    for (auto s:{Q4WmmaRouteShape{0,1,8},{513,128,8},{1,0,8},{1,257,8},{1,128,0},{1,128,9}})
        invalid([&]{(void)q4_wmma_route_workspace_bytes(s);});
    invalid([]{q4_wmma_dense(nullptr,nullptr,nullptr,1,1,31);});
    invalid([]{q4_wmma_dense(nullptr,nullptr,nullptr,513,1,32);});
    invalid([]{q4_wmma_dense(nullptr,nullptr,nullptr,1,1,32);});
    alignas(256) unsigned char fake[1024]{};
    invalid([&]{q4_wmma_build_routes(reinterpret_cast<const int32_t*>(fake),fake,1024,{1,1,1});});
    invalid([&]{q4_wmma_build_routes(nullptr,fake,255,{1,1,1});});
    invalid([&]{q4_wmma_dense(fake,reinterpret_cast<const float*>(fake),reinterpret_cast<float*>(fake),1,1,32);});
    invalid([&]{q4_wmma_route_status(fake+1);});
    invalid([&]{q4_wmma_grouped_exact_cached_routes(nullptr,nullptr,nullptr,1,31,false,
        fake,sizeof(fake),{1,1,1});});
    invalid([&]{q4_wmma_grouped_exact_cached_routes(fake,reinterpret_cast<float*>(fake+256),
        reinterpret_cast<float*>(fake+512),1,32,false,fake,255,{1,1,1});});
    invalid([&]{q4_wmma_grouped_exact_cached_routes(fake,reinterpret_cast<float*>(fake+256),
        reinterpret_cast<float*>(fake+512),1,32,false,fake,sizeof(fake),{1,1,1});});
    // Decoder sanity checks are independent of random test generation.
    unsigned char block[18]{};const auto h=half_bits(-.5f);block[0]=h&255;block[1]=h>>8;
    for (int j=0;j<16;++j) block[2+j]=static_cast<unsigned char>((15-j)<<4|j);
    for (int j=0;j<32;++j) {
        const int q=j<16?j:31-j;
        require(weight(block,0,j,32)==-.5f*(q-8),"canonical Q4 nibble order");
    }
    size_t exact=0;
    for (uint32_t bits=0;bits<65536;++bits) {
        const float d=from_half(uint16_t(bits));if (!std::isfinite(d)) continue;
        for (int q=-8;q<=7;++q) {
            const float value=d*q,scaled=value*.125f;
            const float hi=from_half(half_bits(scaled));
            const float lo=from_half(half_bits((scaled-hi)*256.f));
            require((hi+lo/256.f)*8.f==value,"finite Q4 high+low weight reconstruction");
            ++exact;
        }
    }
    std::cout<<"PASS host API validation, canonical Q4 decoder, exact weight splits="<<exact
             <<"; GPU=NOT_RUN\n";
}
inline void exceptional_gpu_tests() {
    Fixture invalid_ids(17,33,64,8,8,true,false);
    invalid_ids.ids[0]=-1;invalid_ids.ids[8]=8;
    GpuFixture a(invalid_ids);a.prepare();a.enqueue(cached_routes?Q4WmmaPrecision::exact_weight_half:Q4WmmaPrecision::dual_half);
    require(a.flags()&q4_wmma_invalid_id,"invalid IDs not flagged");
    uint32_t sticky=0;
    check(hipMemcpy(&sticky,a.status.p,4,hipMemcpyDeviceToHost));
    require(sticky&q4_wmma_invalid_id,"route error not propagated to external status");
    std::vector<int32_t> valid(invalid_ids.ids.size(),0);
    check(hipMemcpy(a.ids.p,valid.data(),valid.size()*4,hipMemcpyHostToDevice));
    a.prepare();check(hipStreamSynchronize(a.stream));
    uint32_t cleared=~0u;
    check(hipMemcpy(&cleared,q4_wmma_route_status(a.workspace.p),4,hipMemcpyDeviceToHost));
    check(hipMemcpy(&sticky,a.status.p,4,hipMemcpyDeviceToHost));
    require(cleared==0 && (sticky&q4_wmma_invalid_id),"route rebuild lost sticky error");
    Fixture nonfinite(1,16,32);nonfinite.x[0]=std::numeric_limits<float>::infinity();
    GpuFixture b(nonfinite);b.enqueue(Q4WmmaPrecision::dual_half);
    require(b.flags()&q4_wmma_nonfinite,"nonfinite input not flagged");
    Fixture overflow(1,16,32);overflow.x[0]=70000.f;
    GpuFixture c(overflow);c.enqueue(Q4WmmaPrecision::dual_half);
    require(c.flags()&q4_wmma_half_overflow,"half overflow not flagged");
    Fixture inexact(1,16,32);
    const uint16_t scale_bits=half_bits(.10101318f);
    for (size_t i=0;i<inexact.w.size();i+=18) {
        inexact.w[i]=scale_bits&255;inexact.w[i+1]=scale_bits>>8;
        for (int j=0;j<16;++j) inexact.w[i+2+j]=0xff;
    }
    GpuFixture reject(inexact);reject.enqueue(Q4WmmaPrecision::exact_weight_half);
    require(reject.flags()&q4_wmma_weight_reconstruction,"inexact weight silently accepted");
    // Maximum finite signed Q4 scale must not overflow the weight half.
    Fixture large(1,17,32);
    for (size_t i=0;i<large.w.size();i+=18) {
        const auto bits=half_bits(65504.f);large.w[i]=bits&255;large.w[i+1]=bits>>8;
        for (int j=0;j<16;++j) large.w[i+j+2]=0x0f;
    }
    numerical(large);
    // Exercise actual WMMA subnormal handling, independently of the host split
    // proof. Unit activations isolate weight reconstruction from input rounding.
    Fixture tiny(17,33,64);
    std::fill(tiny.x.begin(),tiny.x.end(),1.f);
    for (size_t i=0;i<tiny.w.size();i+=18) {
        const uint16_t bits=uint16_t(1+(i/18)%1023);
        tiny.w[i]=bits&255;tiny.w[i+1]=bits>>8;
    }
    numerical(tiny);
    std::cout<<"PASS invalid IDs, nonfinite, overflow, maximum and subnormal Q4 scales\n";
}
inline void cached_route_tests() {
    if (!cached_routes) return;
    // Exhaustive FP64 comparisons cover partial tiles, all routing top_k values,
    // repeated experts and a long K. Scales are synthetic exactly-half Q4 values.
    for (int top=1;top<=8;++top) for (bool routed:{false,true}) {
        Fixture f(17,19,top==3?8192:288,7,top,true,routed,top%3);
        for (size_t b=0;b<f.w.size();b+=18) {
            const uint16_t bits=half_bits(.0625f);
            f.w[b]=bits&255;f.w[b+1]=bits>>8;
        }
        GpuFixture g(f);g.prepare();g.enqueue(Q4WmmaPrecision::exact_weight_half);
        require(g.flags()==0,"cached-route stress status");
        (void)verify(f,g.read(),Q4WmmaPrecision::exact_weight_half,f.outputs());
        numerical(f);
    }
    // Alternating signs and small FP32 residuals exercise cancellation without
    // changing the existing tolerance or quantization of any checkpoint.
    Fixture cancellation(17,19,2816,3,3,true,false);
    for (size_t b=0;b<cancellation.w.size();b+=18) {
        const uint16_t bits=half_bits(.0625f);
        cancellation.w[b]=bits&255;cancellation.w[b+1]=bits>>8;
        std::fill_n(cancellation.w.begin()+b+2,16,0x99);
    }
    for (size_t i=0;i<cancellation.x.size();++i)
        cancellation.x[i]=(i%2?-1.f:1.f)+1.f/8192.f;
    GpuFixture c(cancellation);c.prepare();c.enqueue(Q4WmmaPrecision::exact_weight_half);
    require(c.flags()==0,"cached-route cancellation status");
    (void)verify(cancellation,c.read(),Q4WmmaPrecision::exact_weight_half,cancellation.outputs());
    numerical(cancellation);
    for (bool routed:{false,true}) {
        auto expect=[&](float value,bool activation,uint32_t bit) {
            Fixture f(17,19,64,3,3,true,routed);
            for (size_t b=0;b<f.w.size();b+=18) {
                const uint16_t bits=half_bits(activation?.0625f:value);
                f.w[b]=bits&255;f.w[b+1]=bits>>8;
                std::fill_n(f.w.begin()+b+2,16,0xff);
            }
            if (activation) f.x[0]=value;
            std::fill(f.ids.begin(),f.ids.end(),0);
            GpuFixture g(f);g.prepare();g.enqueue(Q4WmmaPrecision::exact_weight_half);
            require(g.flags()&bit,"cached-route exceptional value silently accepted");
        };
        expect(std::numeric_limits<float>::infinity(),true,q4_wmma_nonfinite);
        expect(70000.f,true,q4_wmma_half_overflow);
        expect(.10101318f,false,q4_wmma_weight_reconstruction);
        expect(std::numeric_limits<float>::infinity(),false,q4_wmma_nonfinite);
        Fixture empty(17,19,64,3,3,true,routed);
        std::fill(empty.ids.begin(),empty.ids.end(),-1);
        GpuFixture g(empty);g.prepare();g.enqueue(Q4WmmaPrecision::exact_weight_half);
        require(g.flags()==q4_wmma_invalid_id,"all-invalid route status not preserved");
        uint32_t sticky=0;check(hipMemcpy(&sticky,g.status.p,4,hipMemcpyDeviceToHost));
        require(sticky==q4_wmma_invalid_id,"all-invalid route status not propagated");
    }
    // Check null external status and the supported embedded-status alias.
    Fixture f(1,17,32,1,1,true,false);
    for (size_t b=0;b<f.w.size();b+=18) {f.w[b]=0;f.w[b+1]=0x2c;}
    GpuFixture g(f);g.prepare();
    for (auto* status:{static_cast<uint32_t*>(nullptr),q4_wmma_route_status(g.workspace.p)}) {
        q4_wmma_grouped_exact_cached_routes(g.weights(),g.input.as<float>(),g.output.as<float>(),
            f.m,f.k,false,g.workspace.p,g.workspace_bytes,g.shape,status,g.stream);
        require(g.flags()==0,"cached-route optional status");
        (void)verify(f,g.read(),Q4WmmaPrecision::exact_weight_half,f.outputs());
    }
    std::cout<<"PASS cached routes: exhaustive FP64, bitwise baseline, cancellation, exceptions, optional status\n";
}
inline void fragment_reuse_test() {
    const Q4WmmaRouteShape shape{1024,5,3};
    Fixture gate(shape.tokens,17,64,shape.experts,shape.top_k,true,false);
    Fixture down(shape.tokens,33,32,shape.experts,shape.top_k,true,true);
    // Include an empty expert and duplicate assignments in the final partial tile.
    for(size_t i=0;i<gate.ids.size();++i)gate.ids[i]=i%7==0?4:int(i%3);
    down.ids=gate.ids;
    for(Fixture* f:{&gate,&down}){
        for(size_t b=0;b<f->w.size();b+=18){
            const uint16_t bits=half_bits(b%36==0?.0625f:-.125f);
            f->w[b]=bits&255;f->w[b+1]=bits>>8;
        }
    }
    GpuFixture gu(gate,false),dn(down,false);
    const size_t bytes=std::max(q4_wmma_routed_fragment_bytes(gate.k,false,shape),
                                q4_wmma_routed_fragment_bytes(down.k,true,shape));
    Device workspace(bytes),sticky(4);
    const uint32_t preserved=32;
    check(hipMemcpy(sticky.p,&preserved,sizeof(preserved),hipMemcpyHostToDevice));
    auto run=[&](GpuFixture& g,const int32_t* ids){
        q4_wmma_grouped_fragments(g.weights(),g.input.as<float>(),g.output.as<float>(),
            g.f.m,g.f.k,g.f.routed,ids,workspace.p,bytes,shape,sticky.as<uint32_t>(),gu.stream);
    };
    run(gu,gu.ids.as<int32_t>());run(dn,nullptr);check(hipStreamSynchronize(gu.stream));
    (void)verify(gate,gu.read(),Q4WmmaPrecision::exact_weight_half);
    (void)verify(down,dn.read(),Q4WmmaPrecision::exact_weight_half);
    uint32_t status=0,route=0;
    check(hipMemcpy(&status,sticky.p,sizeof(status),hipMemcpyDeviceToHost));
    check(hipMemcpy(&route,workspace.p,sizeof(route),hipMemcpyDeviceToHost));
    require(status==preserved && route==0,"fragment route reuse or sticky status");
}
inline void gpu_tests() {
    for (int pattern : {0, 1, 2}) for (bool routed : {false, true})
        numerical(Fixture(33, 37, 96, 17, 8, true, routed, pattern));
    numerical(Fixture(512, 17, 32, 256, 8, true, false));
    numerical(Fixture(128, 1408, 2816, 128, 8, true, false));
    numerical(Fixture(128, 2816, 704, 128, 8, true, true));
    exceptional_gpu_tests();
    cached_routes = true;
    exact_only = true;
    cached_route_tests();
    cached_routes = false;
    exact_only = false;
    fragment_reuse_test();
    std::cout << "PASS synthetic GPU numerical gates; MODEL=NOT_RUN SPEED_TARGETS=NOT_RUN\n";
}
} // namespace g4_wmma_test
#ifndef G4_PREFILL_WMMA_TEST_LIBRARY
int main(int argc, char** argv) {
    try {
        bool gpu = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--run-gpu") gpu = true;
            else if (arg != "--host-only") throw std::invalid_argument("usage: prefill_wmma_test [--host-only|--run-gpu]");
        }
        g4_wmma_test::host_tests();
        if (gpu) g4_wmma_test::gpu_tests();
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
#endif
