#pragma once
#include "kernels/runtime/clock_wait.hpp"
namespace deep_ep {
inline void launch_wave(uint64_t base,uint64_t expert,uint64_t output,void* config,
                        void* sends,void* tasks,void* sendranges,void* taskranges,
                        void* incoming,void* outgoing,void* stream)
{
    if(!base || !output || !config || !sendranges || !taskranges || !stream)
        throw std::invalid_argument("Invalid wave kernel launch pointers");
    const std::string source=R"(
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void ep16_wave(
    uint64_t base,uint64_t expert,uint64_t output,
    __gm__ const deep_ep::ep16_wave::Config* config,
    __gm__ const deep_ep::ep16_wave::Send* sends,
    __gm__ const deep_ep::ep16_wave::Task* tasks,
    __gm__ const deep_ep::ep16_wave::Range* sendranges,
    __gm__ const deep_ep::ep16_wave::Range* taskranges,
    __gm__ const deep_ep::ep16_wave::Link* incoming,
    __gm__ const deep_ep::ep16_wave::Link* outgoing) {
    deep_ep::ep16_wave::Kernel kernel;
    kernel.Run(base,expert,output,config,sends,tasks,sendranges,taskranges,incoming,outgoing);
}
)";
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags=clock_wait_jit_flags();
    const auto kernel=jit->compile("ep16_wave",source,options);
    deep_jit::ascend::LaunchOptions launch;
    launch.stream=static_cast<aclrtStream>(stream); launch.num_blocks=56; launch.num_ubuf_bytes=112*1024;
    jit->launch(kernel,launch,base,expert,output,config,sends,tasks,sendranges,taskranges,incoming,outgoing);
}
inline void reset_wave(uint64_t base,uint64_t control,void* stream)
{
    if(!base || !control || !stream) throw std::invalid_argument("Invalid wave reset");
    const std::string source=R"(
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void ep16_wave_reset(uint64_t base,uint64_t control) {
    deep_ep::ep16_wave::Reset(base,control);
}
)";
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags=clock_wait_jit_flags();
    const auto kernel=jit->compile("ep16_wave_reset",source,options);
    deep_jit::ascend::LaunchOptions launch;
    launch.stream=static_cast<aclrtStream>(stream); launch.num_blocks=56; launch.num_ubuf_bytes=32;
    jit->launch(kernel,launch,base,control);
}
}
