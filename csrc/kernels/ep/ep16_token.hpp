#pragma once
#include "kernels/runtime/clock_wait.hpp"
namespace deep_ep {
inline void launch_ep16_token(uint64_t base,uint64_t expert,uint64_t output,void* config,void* sends,void* tasks,void* ranges,void* stream) {
 if(!base||!output||!config||!ranges||!stream)throw std::invalid_argument("Invalid token launch pointers");
 const std::string source=R"(
#include <deep_ep/impls/ep/ubx_combine_ep16_token_kernel.hpp>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void ep16_token(
 uint64_t base,uint64_t expert,uint64_t output,
 __gm__ const deep_ep::ep16_token::Config* config,
 __gm__ const deep_ep::ep16_token::Send* sends,
 __gm__ const deep_ep::ep16_token::Task* tasks,
 __gm__ const deep_ep::ep16_token::Range* ranges) {
 deep_ep::ep16_token::Kernel kernel;kernel.Run(base,expert,output,config,sends,tasks,ranges);
}
)";
 deep_jit::ascend::CompilerOptions options;options.extra_bisheng_flags=clock_wait_jit_flags();
 auto kernel=jit->compile("ep16_token",source,options);
 deep_jit::ascend::LaunchOptions launch;launch.stream=static_cast<aclrtStream>(stream);launch.num_blocks=56;launch.num_ubuf_bytes=192*1024;
 jit->launch(kernel,launch,base,expert,output,config,sends,tasks,ranges);
}
}
