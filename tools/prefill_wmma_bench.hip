#define G4_PREFILL_WMMA_TEST_LIBRARY
#include "../tests/prefill_wmma_test.hip"
#include <rocblas/rocblas.h>
#include <array>
#include <iomanip>
#include <memory>

namespace {
using namespace g4_wmma_test;
void blas_check(rocblas_status status) {
    if (status!=rocblas_status_success) throw std::runtime_error("rocBLAS status="+std::to_string(status));
}
// Baselines reproduce the repository's exact dequantization+SGEMM dense path
// and FP32 block-reduction expert GEMV arithmetic, without linking the engine.
__device__ float device_weight(const unsigned char* w,size_t row,int k,int cols) {
    const auto* p=w+(row*size_t(cols/32)+k/32)*18;
    const float scale=__half2float(__ushort_as_half(uint16_t(p[0])|(uint16_t(p[1])<<8)));
    const int q=p[2+(k&15)];return scale*float(((k&16)?q>>4:q&15)-8);
}
__global__ void scalar_expert(const unsigned char* w,const float* x,const int32_t* ids,float* y,
                              int rows,int cols,int top,bool routed) {
    __shared__ float partial[256];
    const int assignment=blockIdx.y,row=blockIdx.x,t=threadIdx.x;
    const size_t wr=size_t(ids[assignment])*rows+row;
    const auto* input=x+size_t(routed?assignment:assignment/top)*cols;
    float value=0;
    for (int k=t;k<cols;k+=256) value+=device_weight(w,wr,k,cols)*input[k];
    partial[t]=value;__syncthreads();
    for (int d=128;d;d/=2) {if (t<d) partial[t]+=partial[t+d];__syncthreads();}
    if (!t) y[size_t(assignment)*rows+row]=partial[0];
}
__global__ void expand_tile(const unsigned char* w,float* expanded,int first,int count,int cols) {
    const size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    if (i<size_t(count)*cols) expanded[i]=device_weight(w,first+i/cols,i%cols,cols);
}
struct Baseline {
    GpuFixture& g;
    std::unique_ptr<Device> scratch,blas_workspace;
    rocblas_handle handle=nullptr;
    int tile_rows=0;
    explicit Baseline(GpuFixture& fixture):g(fixture) {
        if (!g.f.grouped) {
            tile_rows=std::min(g.f.m,int((48ull<<20)/(size_t(g.f.k)*4)));
            require(tile_rows>0,"baseline K exceeds scratch bound");
            scratch=std::make_unique<Device>(size_t(tile_rows)*g.f.k*4);
            blas_workspace=std::make_unique<Device>(16ull<<20);
            blas_check(rocblas_create_handle(&handle));
            blas_check(rocblas_set_workspace(handle,blas_workspace->p,16ull<<20));
            blas_check(rocblas_set_stream(handle,g.stream));
            blas_check(rocblas_set_math_mode(handle,rocblas_default_math));
            blas_check(rocblas_set_atomics_mode(handle,rocblas_atomics_not_allowed));
            blas_check(rocblas_set_pointer_mode(handle,rocblas_pointer_mode_host));
        }
    }
    ~Baseline() {if (handle) (void)rocblas_destroy_handle(handle);}
    void enqueue() {
        const auto& f=g.f;
        if (f.grouped) {
            hipLaunchKernelGGL(scalar_expert,dim3(f.m,f.n*f.top),dim3(256),0,g.stream,
                static_cast<const unsigned char*>(g.weights()),g.input.as<float>(),g.ids.as<int32_t>(),
                g.output.as<float>(),f.m,f.k,f.top,f.routed);
            check(hipGetLastError());
        } else {
            const float alpha=1,beta=0;
            for (int first=0;first<f.m;first+=tile_rows) {
                const int count=std::min(tile_rows,f.m-first);
                hipLaunchKernelGGL(expand_tile,dim3((size_t(count)*f.k+255)/256),dim3(256),0,g.stream,
                    static_cast<const unsigned char*>(g.weights()),scratch->as<float>(),first,count,f.k);
                check(hipGetLastError());
                blas_check(rocblas_sgemm(handle,rocblas_operation_transpose,rocblas_operation_none,
                    count,f.n,f.k,&alpha,scratch->as<float>(),f.k,g.input.as<float>(),f.k,&beta,
                    g.output.as<float>()+first,f.m));
            }
        }
    }
};
struct Event {
    hipEvent_t e=nullptr;
    Event() {check(hipEventCreate(&e));}
    ~Event() {if (e) (void)hipEventDestroy(e);}
};
template<class Fn> float timed(Fn fn,hipStream_t stream,int iterations) {
    Event start,end;
    check(hipEventRecord(start.e,stream));
    for (int i=0;i<iterations;++i) fn();
    check(hipEventRecord(end.e,stream));check(hipEventSynchronize(end.e));
    float ms=0;check(hipEventElapsedTime(&ms,start.e,end.e));return ms/iterations;
}
float median(std::array<float,5> values) {std::sort(values.begin(),values.end());return values[2];}
void bench_cached_routes(const Fixture& fixture,int iterations) {
    require(fixture.grouped && !tile_choice && !half_weights,"cached-route benchmark requires packed grouped inputs");
    GpuFixture g(fixture);g.prepare();
    auto enqueue=[&](bool candidate) {
        cached_routes=candidate;g.enqueue(Q4WmmaPrecision::exact_weight_half);
    };
    enqueue(false);require(g.flags()==0,"baseline WMMA status failed");
    const auto baseline_output=g.read();
    const Metrics ref_metrics=verify(fixture,baseline_output,Q4WmmaPrecision::exact_weight_half);
    enqueue(true);require(g.flags()==0,"cached-route status failed");
    const auto candidate_output=g.read();
    const Metrics metrics=verify(fixture,candidate_output,Q4WmmaPrecision::exact_weight_half);
    require(std::memcmp(baseline_output.data(),candidate_output.data(),candidate_output.size()*4)==0,
            "cached-route benchmark output differs from baseline");
    for (int i=0;i<10;++i) {enqueue(false);enqueue(true);}
    check(hipStreamSynchronize(g.stream));
    std::array<float,5> reference{},candidate{},reference_total{},candidate_total{};
    for (int trial=0;trial<5;++trial) {
        auto a=[&] {
            reference[trial]=timed([&]{enqueue(false);},g.stream,iterations);
            reference_total[trial]=timed([&]{g.prepare();enqueue(false);},g.stream,iterations);
        };
        auto b=[&] {
            candidate[trial]=timed([&]{enqueue(true);},g.stream,iterations);
            candidate_total[trial]=timed([&]{g.prepare();enqueue(true);},g.stream,iterations);
        };
        if (trial&1) {b();a();} else {a();b();}
        require(g.flags()==0,"device status changed during A/B timing");
    }
    enqueue(true);require(g.flags()==0,"post-timing cached-route status failed");
    (void)verify(fixture,g.read(),Q4WmmaPrecision::exact_weight_half);
    const float ref=median(reference_total),total=median(candidate_total);
    int wins=0;
    for (int i=0;i<5;++i) wins+=candidate_total[i]<reference_total[i];
    // Reject noise-sized changes; down intentionally executes the same kernel.
    const bool improved=!fixture.routed && wins>=4 && total<ref*.98f;
    std::cout<<std::setprecision(9)
        <<"{\"evidence\":\"synthetic_kernel_only\",\"candidate\":\"exact_cached_routes\",\"baseline\":\"exact_bounded32\",\"mode\":\""
        <<(fixture.routed?"down":"gate_up")<<"\",\"implementation\":\""
        <<(fixture.routed?"retained_bounded32":"cached_input_rows")<<"\",\"N\":"<<fixture.n<<",\"M\":"<<fixture.m
        <<",\"K\":"<<fixture.k<<",\"experts\":"<<fixture.experts<<",\"trials\":5,\"iterations\":"<<iterations
        <<",\"baseline_kernel_ms\":"<<median(reference)<<",\"candidate_kernel_ms\":"<<median(candidate)
        <<",\"baseline_route_plus_kernel_ms\":"<<ref<<",\"candidate_route_plus_kernel_ms\":"<<total
        <<",\"speedup\":"<<ref/total<<",\"baseline_relative_l2\":"<<ref_metrics.relative_l2
        <<",\"relative_l2\":"<<metrics.relative_l2<<",\"max_abs\":"<<metrics.max_abs
        <<",\"scaled_max\":"<<metrics.scaled_max<<",\"checked\":"<<metrics.checked
        <<",\"bitwise_baseline\":true"
        <<",\"paired_wins\":"<<wins
        <<",\"candidate_gate\":\""<<(fixture.routed?"RETAINED_BASELINE":
            improved?"IMPROVED":"NOT_IMPROVED")<<"\"";
    auto array=[&](const char* name,const std::array<float,5>& values) {
        std::cout<<",\""<<name<<"\":[";
        for (int i=0;i<5;++i) {if (i) std::cout<<',';std::cout<<values[i];}
        std::cout<<']';
    };
    array("baseline_kernel_trials_ms",reference);array("candidate_kernel_trials_ms",candidate);
    array("baseline_trials_ms",reference_total);array("candidate_trials_ms",candidate_total);
    std::cout<<",\"model_gate\":\"NOT_RUN\",\"speed_targets\":\"NOT_RUN\"}\n";
}
void bench(const Fixture& fixture,Q4WmmaPrecision precision,int iterations) {
    GpuFixture g(fixture);Baseline baseline(g);g.prepare();
    baseline.enqueue();check(hipStreamSynchronize(g.stream));
    (void)verify(fixture,g.read(),Q4WmmaPrecision::dual_half);
    g.enqueue(precision);require(g.flags()==0,"WMMA device status failed");
    const Metrics metrics=verify(fixture,g.read(),precision);
    for (int i=0;i<2;++i) {baseline.enqueue();g.enqueue(precision);}
    check(hipStreamSynchronize(g.stream));
    std::array<float,5> reference{},candidate{},with_routes{},routing{},prepack{};
    for (int trial=0;trial<5;++trial) {
        auto a=[&]{reference[trial]=timed([&]{baseline.enqueue();},g.stream,iterations);};
        auto b=[&]{candidate[trial]=timed([&]{g.enqueue(precision);},g.stream,iterations);};
        if (trial&1) {b();a();} else {a();b();}
        if (fixture.grouped) {
            routing[trial]=timed([&]{g.prepare();},g.stream,iterations);
            if (g.prepacked) prepack[trial]=timed([&]{g.expand();},g.stream,iterations);
            with_routes[trial]=timed([&]{g.expand();g.prepare();g.enqueue(precision);},g.stream,iterations);
        } else with_routes[trial]=candidate[trial];
        require(g.flags()==0,"device status changed during timing");
    }
    const float ref=median(reference),kernel=median(candidate),total=median(with_routes);
    const double flops=2.*fixture.n*(fixture.grouped?fixture.top:1)*fixture.m*fixture.k;
    std::cout<<std::setprecision(8)
        <<"{\"evidence\":\"synthetic_kernel_only\",\"mode\":\""
        <<(fixture.grouped?(fixture.routed?"routed":"shared"):"dense")
        <<"\",\"precision\":\""<<precision_name(precision)
        <<"\",\"N\":"<<fixture.n<<",\"M\":"<<fixture.m<<",\"K\":"<<fixture.k
        <<",\"experts\":"<<fixture.experts<<",\"trials\":5,\"iterations\":"<<iterations
        <<",\"tile\":"<<tile_choice<<",\"half_weights\":"<<(half_weights?"true":"false")
        <<",\"prepack_ms\":"<<median(prepack)
        <<",\"baseline_ms\":"<<ref<<",\"wmma_ms\":"<<kernel<<",\"route_ms\":"<<median(routing)
        <<",\"route_plus_wmma_ms\":"<<total<<",\"speedup_including_routes\":"<<ref/total
        <<",\"effective_tflops\":"<<flops/(total*1e9)<<",\"relative_l2\":"<<metrics.relative_l2
        <<",\"max_abs\":"<<metrics.max_abs<<",\"candidate_gate\":\""
        <<(total<ref?"IMPROVED":"NOT_IMPROVED")<<"\",\"trials_ms\":[";
    for (int i=0;i<5;++i) {if (i) std::cout<<',';std::cout<<with_routes[i];}
    std::cout<<"],\"model_gate\":\"NOT_RUN\",\"speed_targets\":\"NOT_RUN\"}\n";
}
} // namespace
int main(int argc,char** argv) {
    try {
        bool run=false,all=false,compare_cached_routes=false;int n=128,iterations=5;
        Q4WmmaPrecision precision=Q4WmmaPrecision::dual_half;
        for (int i=1;i<argc;++i) {
            const std::string arg=argv[i];
            if (arg=="--run-gpu") run=true;
            else if (arg=="--cached-routes-ab") {compare_cached_routes=true;precision=Q4WmmaPrecision::exact_weight_half;}
            else if (arg=="--all") all=true;
            else if (arg=="--fp16") precision=Q4WmmaPrecision::fp16;
            else if (arg=="--exact-weight-half") precision=Q4WmmaPrecision::exact_weight_half;
            else if (arg=="--tile64x32") tile_choice=1;
            else if (arg=="--tile64x64") tile_choice=2;
            else if (arg=="--register64") tile_choice=3;
            else if (arg=="--half-weights") half_weights=true;
            else if (arg=="--tokens" && i+1<argc) n=std::stoi(argv[++i]);
            else if (arg=="--iterations" && i+1<argc) iterations=std::stoi(argv[++i]);
            else throw std::invalid_argument("usage: prefill_wmma_bench --run-gpu [--tokens 128|512] [--iterations 5] [--fp16] [--all] [--cached-routes-ab]");
        }
        require(n>0 && n<=512 && iterations>0 && iterations<=100,"invalid benchmark bound");
        if (!run) {std::cout<<"GPU=NOT_RUN; pass --run-gpu only after the GPU slot is granted\n";return 0;}
        require(!compare_cached_routes || (!all && !tile_choice && !half_weights &&
                precision==Q4WmmaPrecision::exact_weight_half),"invalid cached-route A/B combination");
        auto run_case=[&](Fixture f) {
            if (precision==Q4WmmaPrecision::exact_weight_half) {
                for (size_t b=0;b<f.w.size();b+=18) {
                    uint16_t bits=(uint16_t(f.w[b])|(uint16_t(f.w[b+1])<<8))&uint16_t(0xfff8);
                    f.w[b]=bits&255;f.w[b+1]=bits>>8;
                }
            }
            if (compare_cached_routes) bench_cached_routes(f,iterations);
            else bench(f,precision,iterations);
        };
        run_case(Fixture(n,1408,2816,128,8,true,false));
        run_case(Fixture(n,2816,704,128,8,true,true));
        if (precision!=Q4WmmaPrecision::exact_weight_half || all) run_case(Fixture(n,2112,2816));
        if (all) {
            run_case(Fixture(n,2816,2112));
            run_case(Fixture(n,4096,2816));
            run_case(Fixture(n,8192,2816));
            run_case(Fixture(n,2816,8192));
        }
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
