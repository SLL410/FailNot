// Shared synthetic oracle only; no dependency on a test executable.
#define G4_BLAS_FIXTURE_ONLY
#include "../tests/blas_test.cpp"
#include "g4/kernels.hpp"
#include <array>
#include <chrono>
#include <iomanip>
#include <memory>
#include <string>

int main(int argc,char** argv) {
    if(argc!=2 || std::string(argv[1])!="--run") {
        std::cerr<<"Usage: g4_blas_bench --run\n";
        return 2;
    }
    try {
        using namespace blas_test;
        hipStream_t stream; check(hipStreamCreate(&stream));
        hipEvent_t begin,finish; check(hipEventCreate(&begin)); check(hipEventCreate(&finish));
        const auto original_backend=g4::gpu::linear_backend();
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(90);
        auto within_budget=[&] {
            if(std::chrono::steady_clock::now()>deadline)
                throw std::runtime_error("bounded benchmark deadline reached");
        };
        for(size_t m:{4096,262144}) for(size_t n:{32,128,512}) {
            if(m==262144 && n==512) continue;
            within_budget();
            Fixture f(n,m,2816);
            std::array<float,2> baseline_medians{};
            for(int backend=0;backend<4;++backend) {
                within_budget();
                const bool blas=backend>=2;
                const size_t tile_rows=backend==2 ? 256 : backend==3 ? 4096 : 0;
                const char* name=blas ? "rocblas_sgemm" : backend==0 ? "reference" : "wave32";
                std::unique_ptr<g4::gpu::Q4Blas> adapter;
                if(blas) adapter=std::make_unique<g4::gpu::Q4Blas>(tile_rows);
                else g4::gpu::set_linear_backend(backend==0 ? g4::gpu::LinearBackend::reference : g4::gpu::LinearBackend::wave32);
                auto run=[&] {
                    if(blas) adapter->enqueue(f.weights(),static_cast<float*>(f.dx.p),f.output(),n,m,f.k,stream);
                    else g4::gpu::q4_matvec_batch(f.weights(),static_cast<float*>(f.dx.p),f.output(),int(m),int(f.k),int(n),stream);
                };
                run(); check(hipStreamSynchronize(stream)); f.verify(true);
                std::array<float,5> events{};
                // Intervals include weight dequantization and every tiled SGEMM.
                // Deadline checks cannot preempt an in-flight kernel.
                for(float& ms:events) {
                    within_budget();
                    check(hipEventRecord(begin,stream)); run();
                    check(hipEventRecord(finish,stream)); check(hipEventSynchronize(finish));
                    check(hipEventElapsedTime(&ms,begin,finish));
                }
                f.verify(true);
                auto sorted=events; std::sort(sorted.begin(),sorted.end());
                if(!blas) baseline_medians[backend]=sorted[2];
                std::cout<<std::setprecision(9)<<"{\"N\":"<<n<<",\"M\":"<<m<<",\"K\":"<<f.k
                    <<",\"backend\":\""<<name<<"\",\"tile_rows\":"<<tile_rows
                    <<",\"workspace_bytes\":"<<(blas ? g4::gpu::Q4Blas::workspace_bytes : 0)
                    <<",\"dequant_tile_bytes\":"<<(blas ? tile_rows*f.k*sizeof(float) : 0)
                    <<",\"cpu_subset\":\"PASS\",\"cpu_samples\":97,\"oracle_atol\":"<<oracle_atol
                    <<",\"oracle_sumabs_factor\":"<<oracle_sumabs_factor<<",\"events_ms\":[";
                for(size_t i=0;i<events.size();++i) std::cout<<(i ? "," : "")<<events[i];
                std::cout<<"],\"median_ms\":"<<sorted[2];
                if(blas) {
                    const int best=baseline_medians[1]<=baseline_medians[0] ? 1 : 0;
                    std::cout<<",\"best_baseline\":\""<<(best ? "wave32" : "reference")
                        <<"\",\"speedup_vs_best_baseline\":"<<baseline_medians[best]/sorted[2];
                }
                std::cout<<"}\n"<<std::flush;
                check(hipStreamSynchronize(stream));
            }
        }
        g4::gpu::set_linear_backend(original_backend);
        check(hipEventDestroy(begin)); check(hipEventDestroy(finish)); check(hipStreamDestroy(stream));
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
