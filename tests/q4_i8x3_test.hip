#define G4_FAST_LINEAR_FIXTURE_ONLY
#include "fast_linear_test.hip"
#include "g4/q4_i8x3.hpp"

namespace {
using namespace fast_test;
void test(Fixture f,int tile=1){
    const int group=f.stride?f.group:f.batch,vectors=(f.batch+group-1)/group;
    const auto bytes=g4::gpu::q4_i8x3_workspace_bytes(f.cols,vectors);
    Buffer w(f.w.size()),x(f.x.size()*4),ids(f.ids.size()*4),y(size_t(f.rows)*f.batch*4),packed(bytes),status(4);
    check(hipMemcpy(w.p,f.w.data(),f.w.size(),hipMemcpyHostToDevice));
    check(hipMemcpy(x.p,f.x.data(),f.x.size()*4,hipMemcpyHostToDevice));
    check(hipMemcpy(ids.p,f.ids.data(),f.ids.size()*4,hipMemcpyHostToDevice));
    check(hipMemset(status.p,0,4));
    const auto* ii=f.routed?static_cast<const int32_t*>(ids.p):nullptr;
    hipStream_t stream;check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    auto launch=[&](bool candidate){
        if(candidate){
            g4::gpu::q4_i8x3_prepare(x.f(),packed.p,bytes,f.cols,vectors,f.stride,static_cast<uint32_t*>(status.p),stream);
            g4::gpu::q4_i8x3_matvec(w.p,packed.p,bytes,y.f(),f.rows,f.cols,f.batch,ii,f.experts,group,tile,stream);
        }else g4::gpu::fast_q4_matvec(w.p,x.f(),y.f(),f.rows,f.cols,f.batch,ii,f.experts,f.stride,f.group,stream);
    };
    std::vector<float> expected(size_t(f.rows)*f.batch),actual(expected.size());
    launch(false);check(hipStreamSynchronize(stream));check(hipMemcpy(expected.data(),y.p,expected.size()*4,hipMemcpyDeviceToHost));
    launch(true);check(hipStreamSynchronize(stream));check(hipMemcpy(actual.data(),y.p,actual.size()*4,hipMemcpyDeviceToHost));
    uint32_t flags;check(hipMemcpy(&flags,status.p,4,hipMemcpyDeviceToHost));expect(flags==0,"ordinary input rejected");
    double maximum=0;
    for(size_t i=0;i<actual.size();++i){
        if(std::isnan(expected[i])){expect(std::isnan(actual[i]),"invalid expert must produce NaN");continue;}
        const auto error=std::abs(double(actual[i])-expected[i]);maximum=std::max(maximum,error);
        expect(std::isfinite(actual[i]) && error<=1e-3+1e-3*std::abs(expected[i]),"native comparison failed");
    }
    const auto oracle=f.verify(actual,f.rows>4096);
    for(int i=0;i<20;++i){launch(false);launch(true);}
    std::array<std::array<float,5>,2> samples{};hipEvent_t begin,end;check(hipEventCreate(&begin));check(hipEventCreate(&end));
    for(int trial=0;trial<5;++trial)for(int order=0;order<2;++order){
        const int c=(trial+order)%2;check(hipEventRecord(begin,stream));
        for(int i=0;i<20;++i)launch(c);
        check(hipEventRecord(end,stream));check(hipEventSynchronize(end));
        check(hipEventElapsedTime(&samples[c][trial],begin,end));samples[c][trial]/=20;
    }
    auto base=samples[0],candidate=samples[1];std::sort(base.begin(),base.end());std::sort(candidate.begin(),candidate.end());
    std::cout<<"{\"rows\":"<<f.rows<<",\"cols\":"<<f.cols<<",\"batch\":"<<f.batch<<",\"group\":"<<group<<",\"tile\":"<<tile
        <<",\"baseline_ms\":"<<base[2]<<",\"candidate_with_prepare_ms\":"<<candidate[2]<<",\"speedup\":"<<base[2]/candidate[2]
        <<",\"native_max_abs\":"<<maximum<<",\"fp64_max_abs\":"<<oracle<<",\"trials\":5,\"model_gate\":\"NOT_RUN\"}\n"<<std::flush;
    if(f.rows==17){
        f.x[0]=NAN;check(hipMemcpy(x.p,f.x.data(),f.x.size()*4,hipMemcpyHostToDevice));
        launch(true);check(hipStreamSynchronize(stream));check(hipMemcpy(&flags,status.p,4,hipMemcpyDeviceToHost));expect(flags&1,"nonfinite input was not flagged");
    }
    check(hipEventDestroy(begin));check(hipEventDestroy(end));check(hipStreamDestroy(stream));
}
}
int main(){try{
    test(Fixture(17,96,2,1,1,99));
    test(Fixture(4096,2816,2,1,1,2816));
    test(Fixture(2816,8192,2,1,1,8192));
    test(Fixture(1408,2816,16,128,8,2816,true));
    test(Fixture(2816,704,16,128,1,704,true),4);
    test(Fixture(262144,2816,2,1,1,2816));
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
