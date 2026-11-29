#include "g4/blas.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace blas_test {
// Fixed before performance measurements; bound uses sum of absolute products.
constexpr double oracle_atol = 2e-5;
constexpr double oracle_sumabs_factor = 2e-6;
void check(hipError_t s) {
    if(s!=hipSuccess) throw std::runtime_error(hipGetErrorString(s));
}
struct Buffer {
    void* p=nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(&p,n)); }
    ~Buffer() { if(p) (void)hipFree(p); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};
struct Fixture {
    size_t n,m,k;
    std::vector<unsigned char> w;
    std::vector<float> x,y;
    Buffer dw,dx,dy;
    Fixture(size_t N,size_t M,size_t K):n(N),m(M),k(K),w(M*(K/32)*18),x(N*K),y(N*M),
        dw(w.size()+1),dx(x.size()*4),dy((y.size()+2)*4) {
        for(size_t b=0;b<w.size()/18;++b) {
            // Signed scales, normals and subnormals; both nibble orders vary.
            const uint16_t scales[]={0x3000,0xb400,0x0001,0x0000,0x3c01};
            const auto d=scales[b%5]; w[b*18]=d&255; w[b*18+1]=d>>8;
            for(size_t q=0;q<16;++q) w[b*18+2+q]=static_cast<unsigned char>((b*37+q*19)%256);
        }
        for(size_t i=0;i<x.size();++i) x[i]=float(int((i*17)%101)-50)/53.0f;
        check(hipMemcpy(static_cast<unsigned char*>(dw.p)+1,w.data(),w.size(),hipMemcpyHostToDevice));
        check(hipMemcpy(dx.p,x.data(),x.size()*4,hipMemcpyHostToDevice));
        std::vector<float> initial(y.size()+2,123456.0f);
        check(hipMemcpy(dy.p,initial.data(),initial.size()*4,hipMemcpyHostToDevice));
    }
    const void* weights() const {return static_cast<unsigned char*>(dw.p)+1;}
    float* output() const {return static_cast<float*>(dy.p)+1;}
    float weight(size_t r,size_t c) const {
        const size_t b=(r*k+c)/32*18; const unsigned lane=c%32;
        const uint16_t bits=uint16_t(w[b])|(uint16_t(w[b+1])<<8);
        // Independent binary16 decode; no GPU conversion in CPU oracle.
        const int exp=(bits>>10)&31, frac=bits&1023;
        const float d=std::ldexp(float(exp ? 1024+frac : frac), exp ? exp-25 : -24)*((bits&0x8000)?-1.f:1.f);
        const int q=(lane<16 ? w[b+2+lane%16]&15 : w[b+2+lane%16]>>4)-8;
        return d*float(q);
    }
    void verify(bool subset=false) {
        check(hipMemcpy(y.data(),output(),y.size()*4,hipMemcpyDeviceToHost));
        float guards[2];
        check(hipMemcpy(guards,dy.p,4,hipMemcpyDeviceToHost));
        check(hipMemcpy(guards+1,output()+y.size(),4,hipMemcpyDeviceToHost));
        if(guards[0]!=123456.f || guards[1]!=123456.f) throw std::runtime_error("output guard overwritten");
        const size_t count=subset ? std::min<size_t>(97,y.size()) : y.size();
        for(size_t sample=0;sample<count;++sample) {
            const size_t i=subset ? sample*(y.size()-1)/std::max<size_t>(1,count-1) : sample;
            const size_t t=i/m,r=i%m; double ref=0,mag=0;
            for(size_t c=0;c<k;++c) {const double v=double(weight(r,c))*x[t*k+c];ref+=v;mag+=std::abs(v);}
            const double err=std::abs(double(y[i])-ref);
            if(!std::isfinite(y[i]) || err>oracle_atol+oracle_sumabs_factor*mag)
                throw std::runtime_error("CPU mismatch index="+std::to_string(i)+" error="+std::to_string(err));
        }
    }
};
template<class F> void invalid(F f) {
    try {f();} catch(const std::invalid_argument&) {return;}
    throw std::runtime_error("missing invalid_argument");
}
}
#ifndef G4_BLAS_FIXTURE_ONLY
int main() {
    try {
        using namespace blas_test;
        hipStream_t stream; check(hipStreamCreate(&stream));
        {
            g4::gpu::Q4Blas adapter(2);
            Fixture tiny(1,1,32);
            invalid([&]{adapter.enqueue(tiny.weights(),static_cast<float*>(tiny.dx.p),tiny.output(),1,1,31,stream);});
            invalid([&]{adapter.enqueue(nullptr,static_cast<float*>(tiny.dx.p),tiny.output(),1,1,32,stream);});
            invalid([&]{adapter.enqueue(tiny.weights(),static_cast<float*>(tiny.dx.p),static_cast<float*>(tiny.dx.p),1,1,32,stream);});
            invalid([&]{adapter.enqueue(tiny.weights(),static_cast<float*>(tiny.dx.p),tiny.output(),size_t(-1),1,32,stream);});
            invalid([&]{adapter.enqueue(tiny.weights(),reinterpret_cast<float*>(static_cast<char*>(tiny.dx.p)+1),tiny.output(),1,1,32,stream);});
            for(size_t k:{32,704,2112,2816}) for(size_t n:{1,7,32}) for(size_t m:{1,2,3,5,13}) {
                Fixture f(n,m,k);
                adapter.enqueue(f.weights(),static_cast<float*>(f.dx.p),f.output(),n,m,k,stream);
                check(hipStreamSynchronize(stream)); f.verify();
            }
            // A projection starting inside packed storage, with a partial final tile.
            {
                Fixture f(7,13,704);
                Buffer sliced((7*10+2)*sizeof(float));
                std::vector<float> result(7*10+2,123456.f);
                check(hipMemcpy(sliced.p,result.data(),result.size()*4,hipMemcpyHostToDevice));
                auto* out=static_cast<float*>(sliced.p)+1;
                const auto* packed=static_cast<const unsigned char*>(f.weights())+3*(f.k/32)*18;
                adapter.enqueue(packed,static_cast<float*>(f.dx.p),out,7,10,f.k,stream);
                // Back-to-back submissions reuse scratch on the same stream.
                adapter.enqueue(packed,static_cast<float*>(f.dx.p),out,7,10,f.k,stream);
                check(hipStreamSynchronize(stream));
                check(hipMemcpy(result.data(),sliced.p,result.size()*4,hipMemcpyDeviceToHost));
                if(result.front()!=123456.f || result.back()!=123456.f)
                    throw std::runtime_error("slice guard overwritten");
                for(size_t t=0;t<7;++t) for(size_t r=0;r<10;++r) {
                    double ref=0,mag=0;
                    for(size_t c=0;c<f.k;++c) {double v=double(f.weight(r+3,c))*f.x[t*f.k+c];ref+=v;mag+=std::abs(v);}
                    if(!std::isfinite(result[1+t*10+r]) || std::abs(result[1+t*10+r]-ref)>oracle_atol+oracle_sumabs_factor*mag)
                        throw std::runtime_error("offset row slice mismatch");
                }
            }
            invalid([&]{adapter.enqueue(tiny.weights(),static_cast<float*>(tiny.dx.p),tiny.output(),1,1,32,nullptr);});
            Buffer status(4);
            auto* flag=static_cast<uint32_t*>(status.p);
            invalid([&]{adapter.enqueue_half(tiny.weights(),static_cast<float*>(tiny.dx.p),static_cast<float*>(tiny.dx.p),1,1,32,flag,stream);});
            invalid([&]{adapter.enqueue_half(tiny.weights(),static_cast<float*>(tiny.dx.p),tiny.output(),513,1,32,flag,stream);});
            invalid([&]{adapter.enqueue_half(tiny.weights(),static_cast<float*>(tiny.dx.p),tiny.output(),1,1,32,reinterpret_cast<uint32_t*>(tiny.dx.p),stream);});
            check(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
            invalid([&]{adapter.enqueue(tiny.weights(),static_cast<float*>(tiny.dx.p),tiny.output(),1,1,32,stream);});
            invalid([&]{adapter.enqueue_half(tiny.weights(),static_cast<float*>(tiny.dx.p),tiny.output(),1,1,32,flag,stream);});
            hipGraph_t graph; check(hipStreamEndCapture(stream,&graph)); check(hipGraphDestroy(graph));
            check(hipStreamSynchronize(stream));
        }
        // Independent FP64-oracle verification of Q4Blas::enqueue_half,
        // try_enqueue_half_1024, and try_enqueue_half_pair across Gemma 4 K
        // depths (2816, 4096, 8192) and batch widths (N=1, 2, 512, 1024),
        // using exact-FP16-representable Q4_0 scales and outlier activations.
        {
            struct HalfFixture {
                size_t n,m,k;
                std::vector<unsigned char> w;
                std::vector<float> x,y;
                Buffer dw,dx,dy;
                HalfFixture(size_t N,size_t M,size_t K,uint32_t seed=0):n(N),m(M),k(K),
                    w(M*(K/32)*18),x(N*K),y(N*M),dw(w.size()+1),dx(x.size()*4),dy((y.size()+2)*4) {
                    // Scales with (bits & 7) == 0 and exp <= 27 are exact in FP16 for all nibbles -8..7.
                    const uint16_t scales[]={0x2800,0xa400,0x2c08,0xac10,0x2418,0x0001,0x0000};
                    for(size_t b=0;b<w.size()/18;++b) {
                        const auto d=scales[(b+seed)%7];
                        w[b*18]=d&255; w[b*18+1]=d>>8;
                        for(size_t q=0;q<16;++q) w[b*18+2+q]=static_cast<unsigned char>(((b+seed)*37+q*19+seed*13)%256);
                    }
                    for(size_t i=0;i<x.size();++i) {
                        float v=float(int(((i+seed*7)*17)%101)-50)/23.0f;
                        // Include periodic Gemma 4 style activation outliers to stress cancellation & RTZ drift.
                        if((i%k)%128==0) v*=16.0f;
                        x[i]=v;
                    }
                    check(hipMemcpy(static_cast<unsigned char*>(dw.p)+1,w.data(),w.size(),hipMemcpyHostToDevice));
                    check(hipMemcpy(dx.p,x.data(),x.size()*4,hipMemcpyHostToDevice));
                    std::vector<float> initial(y.size()+2,123456.0f);
                    check(hipMemcpy(dy.p,initial.data(),initial.size()*4,hipMemcpyHostToDevice));
                }
                const void* weights() const {return static_cast<unsigned char*>(dw.p)+1;}
                float* output() const {return static_cast<float*>(dy.p)+1;}
                float weight(size_t r,size_t c) const {
                    const size_t b=(r*k+c)/32*18; const unsigned lane=c%32;
                    const uint16_t bits=uint16_t(w[b])|(uint16_t(w[b+1])<<8);
                    const int exp=(bits>>10)&31, frac=bits&1023;
                    const float d=std::ldexp(float(exp ? 1024+frac : frac), exp ? exp-25 : -24)*((bits&0x8000)?-1.f:1.f);
                    const int q=(lane<16 ? w[b+2+lane%16]&15 : w[b+2+lane%16]>>4)-8;
                    return d*float(q);
                }
                void verify_output(const float* dev_y,const char* label,size_t max_samples=256) {
                    check(hipMemcpy(y.data(),dev_y,y.size()*4,hipMemcpyDeviceToHost));
                    const size_t count=std::min(max_samples,y.size());
                    double max_abs=0,max_rel_mag=0,err_sq=0,ref_sq=0;
                    for(size_t sample=0;sample<count;++sample) {
                        const size_t i=count==y.size() ? sample : sample*(y.size()-1)/std::max<size_t>(1,count-1);
                        const size_t t=i/m,r=i%m; double ref=0,mag=0;
                        for(size_t c=0;c<k;++c) {const double v=double(weight(r,c))*x[t*k+c];ref+=v;mag+=std::abs(v);}
                        const double err=std::abs(double(y[i])-ref);
                        max_abs=std::max(max_abs,err);
                        if(mag>0) max_rel_mag=std::max(max_rel_mag,err/mag);
                        err_sq+=err*err; ref_sq+=ref*ref;
                        if(!std::isfinite(y[i]) || err>oracle_atol+oracle_sumabs_factor*mag)
                            throw std::runtime_error(std::string(label)+" mismatch index="+std::to_string(i)+
                                " err="+std::to_string(err)+" limit="+std::to_string(oracle_atol+oracle_sumabs_factor*mag)+
                                " ref="+std::to_string(ref)+" got="+std::to_string(y[i]));
                    }
                    const double rel_l2=ref_sq>0 ? std::sqrt(err_sq/ref_sq) : 0.0;
                    const auto saved_flags=std::cout.flags();
                    const auto saved_prec=std::cout.precision();
                    std::cout<<"PASS "<<label<<" N="<<n<<" M="<<m<<" K="<<k<<" checked="<<count
                             <<std::scientific<<std::setprecision(3)
                             <<" max_abs="<<max_abs<<" max_err_over_mag="<<max_rel_mag<<" rel_l2="<<rel_l2<<'\n';
                    std::cout.flags(saved_flags);
                    std::cout.precision(saved_prec);
                }
                void verify_guards() const {
                    float guards[2];
                    check(hipMemcpy(guards,dy.p,4,hipMemcpyDeviceToHost));
                    check(hipMemcpy(guards+1,output()+y.size(),4,hipMemcpyDeviceToHost));
                    if(guards[0]!=123456.f || guards[1]!=123456.f) throw std::runtime_error("half output guard overwritten");
                }
            };
            g4::gpu::Q4Blas half_adapter(4096);
            Buffer status_buf(4);
            auto* status=static_cast<uint32_t*>(status_buf.p);
            auto clear_status=[&]{
                uint32_t zero=0;
                check(hipMemcpyAsync(status,&zero,4,hipMemcpyHostToDevice,stream));
            };
            auto read_status=[&]{
                uint32_t value=0;
                check(hipStreamSynchronize(stream));
                check(hipMemcpy(&value,status,4,hipMemcpyDeviceToHost));
                return value;
            };
            // Cover K=2816, 4096, 8192 across N=1, 2, 512 (and K=2112 dense FFN down).
            struct Case { size_t n,m,k; int repeats; };
            const Case cases[]={
                {1, 128, 2816, 1}, {2, 256, 2816, 1}, {2, 256, 4096, 1}, {2, 256, 8192, 1},
                {2, 256, 2112, 1}, {272, 2048, 2816, 1}, {512, 1024, 2816, 2}, {512, 2048, 2816, 2},
                {512, 2816, 2112, 2}, {512, 2816, 4096, 2}, {512, 2816, 8192, 2}, {512, 4096, 2816, 2},
            };
            for(const auto& c:cases) {
                HalfFixture f(c.n,c.m,c.k);
                std::vector<float> sentinel(f.y.size()+2,123456.0f);
                for(int rep=0;rep<c.repeats;++rep) {
                    check(hipMemcpy(f.dy.p,sentinel.data(),sentinel.size()*4,hipMemcpyHostToDevice));
                    clear_status();
                    half_adapter.enqueue_half(f.weights(),static_cast<float*>(f.dx.p),f.output(),
                                              f.n,f.m,f.k,status,stream);
                    if(read_status()!=0) throw std::runtime_error("enqueue_half unexpected non-zero status");
                    f.verify_guards();
                    f.verify_output(f.output(), rep==0 ? "enqueue_half_cold" : "enqueue_half_warm",
                                    c.n<=2 ? f.y.size() : 256);
                }
            }
            // Verify try_enqueue_half_1024 (shares one weight expansion across two 512-token halves).
            for(auto [m,k]:std::vector<std::pair<size_t,size_t>>{{1024,2816},{2816,8192}}) {
                HalfFixture f(1024,m,k,3);
                clear_status();
                const bool used=half_adapter.try_enqueue_half_1024(f.weights(),static_cast<float*>(f.dx.p),
                                                                   f.output(),m,k,status,stream);
                if(read_status()!=0) throw std::runtime_error("try_enqueue_half_1024 non-zero status");
                if(!used) throw std::runtime_error("try_enqueue_half_1024 unexpectedly returned false");
                f.verify_guards();
                f.verify_output(f.output(),"try_enqueue_half_1024",256);
            }
            // Verify try_enqueue_half_pair (dual-stream shared-input K/V & gate/up projections, incl. N=272 tail).
            for(size_t n:{size_t(272),size_t(512),size_t(1024)}) {
                const size_t m=2048,k=2816,stride=n*m;
                HalfFixture f0(n,m,k,5),f1(n,m,k,9);
                check(hipMemcpy(f1.dx.p,f0.x.data(),f0.x.size()*4,hipMemcpyHostToDevice));
                f1.x=f0.x;
                Buffer pair_out((2*stride+2)*sizeof(float));
                std::vector<float> init(2*stride+2,123456.f);
                check(hipMemcpy(pair_out.p,init.data(),init.size()*4,hipMemcpyHostToDevice));
                auto* y=static_cast<float*>(pair_out.p)+1;
                clear_status();
                const bool used=half_adapter.try_enqueue_half_pair(f0.weights(),f1.weights(),
                    static_cast<float*>(f0.dx.p),y,stride,n,m,k,status,stream);
                if(read_status()!=0) throw std::runtime_error("try_enqueue_half_pair non-zero status");
                if(!used) throw std::runtime_error("try_enqueue_half_pair unexpectedly returned false");
                float guards[2];
                check(hipMemcpy(guards,pair_out.p,4,hipMemcpyDeviceToHost));
                check(hipMemcpy(guards+1,y+2*stride,4,hipMemcpyDeviceToHost));
                if(guards[0]!=123456.f || guards[1]!=123456.f) throw std::runtime_error("pair guard overwritten");
                f0.verify_output(y,"try_enqueue_half_pair_0",128);
                f1.verify_output(y+stride,"try_enqueue_half_pair_1",128);
            }
            // Verify shared-handle second lane (skip_warmup=true) reuses discovered
            // canonical algo/plans across both default and single-shot fast_1024 modes.
            {
                g4::gpu::Q4Blas lane1(4096,nullptr,0,half_adapter.lt_handle(),true);
                HalfFixture f1024(1024,1024,2816,11);
                clear_status();
                if(!lane1.try_enqueue_half_1024(f1024.weights(),static_cast<float*>(f1024.dx.p),
                                                f1024.output(),1024,2816,status,stream))
                    throw std::runtime_error("shared lane1 try_enqueue_half_1024 returned false");
                if(read_status()!=0) throw std::runtime_error("shared lane1 try_enqueue_half_1024 non-zero status");
                f1024.verify_guards();
                f1024.verify_output(f1024.output(),"shared_lane1_1024",128);

                lane1.set_fast_mode(true,false);
                HalfFixture ffast(1024,1024,1408,13);
                clear_status();
                if(!lane1.try_enqueue_half_1024(ffast.weights(),static_cast<float*>(ffast.dx.p),
                                                ffast.output(),1024,1408,status,stream))
                    throw std::runtime_error("shared lane1 fast_1024 try_enqueue_half_1024 returned false");
                if(read_status()!=0) throw std::runtime_error("shared lane1 fast_1024 non-zero status");
                ffast.verify_guards();
                ffast.verify_output(ffast.output(),"shared_lane1_fast_1024",128);
            }
            // Negative status checks: non-exact FP16 weight (0x3c01) and out-of-range input (>65504).
            {
                Fixture nonexact(2,16,32); // includes 0x3c01 scale
                clear_status();
                half_adapter.enqueue_half(nonexact.weights(),static_cast<float*>(nonexact.dx.p),
                                          nonexact.output(),2,16,32,status,stream);
                if((read_status()&8u)==0) throw std::runtime_error("missing non-exact FP16 weight status bit");
                HalfFixture overflow_in(1,16,32);
                overflow_in.x[0]=70000.f;
                check(hipMemcpy(overflow_in.dx.p,overflow_in.x.data(),4,hipMemcpyHostToDevice));
                clear_status();
                half_adapter.enqueue_half(overflow_in.weights(),static_cast<float*>(overflow_in.dx.p),
                                          overflow_in.output(),1,16,32,status,stream);
                if((read_status()&4u)==0) throw std::runtime_error("missing FP16 input overflow status bit");
            }
        }
        for(size_t rows:{256,4096}) {
            g4::gpu::Q4Blas candidate(rows);
            Fixture f(1,4101,2816);
            candidate.enqueue(f.weights(),static_cast<float*>(f.dx.p),f.output(),f.n,f.m,f.k,stream);
            check(hipStreamSynchronize(stream));
            f.verify();
        }
        check(hipStreamDestroy(stream));
        std::cout<<"PASS synthetic CPU oracle, tiles=2/256/4096, shape/tail/unaligned Q4/guards/validation/capture\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
#endif
