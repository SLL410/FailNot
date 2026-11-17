#include "g4/blas.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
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
