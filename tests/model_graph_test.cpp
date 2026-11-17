#include "g4/model.hpp"
#include "g4/kernels.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc,char** argv) {try {
    if(argc<2)return 77;
    const uint32_t length=argc>2?uint32_t(std::stoul(argv[2])):260;
    g4::GgufReader reader(argv[1]);
    g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4);
    g4::ModelOptions options;options.sessions=1;options.context=length+2;
    options.diagnostic_name="graph-eager-equivalence";options.fast_attention=true;
    if(argc>3)options.local_attention_splits=std::stoi(argv[3]);
    if(argc>4)options.global_attention_splits=std::stoi(argv[4]);
    std::vector<uint32_t> expected;
    std::vector<float> final;
    for(bool graph:{false,true}) {
        options.decode_graph=graph;
        g4::Model model(reader,options);
        for(uint32_t position=0;position<length;++position){
            const std::array<g4::DecodeInput,1> input{{{0,position?100+position%7:2}}};
            const auto result=model.step_batch(input);
            if(!graph)expected.push_back(result[0]);
            else if(result[0]!=expected[position])throw std::runtime_error("graph token mismatch at "+std::to_string(position));
        }
        if(!graph)final=model.logits();
        else if(final!=model.logits())throw std::runtime_error("graph logits are not bitwise equal");
        model.reset(0);model.step(0,2);
        if(model.position(0)!=1)throw std::runtime_error("graph reset position");
    }
    std::cout<<"graph-eager PASS bitwise logits and tokens positions="<<length<<"\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
