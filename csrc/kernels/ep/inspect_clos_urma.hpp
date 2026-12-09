#pragma once
#include "kernels/runtime/clock_wait.hpp"
namespace deep_ep {
inline void launch_inspect_clos_urma(void* output, uint32_t rank, void* stream)
{
    if (!output || !stream || rank>=16) throw std::invalid_argument("Invalid EP16 inspection launch");
    const std::string source = R"(
#include <deep_ep/impls/ep/inspect_clos_urma.hpp>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void inspect_clos_urma(
    __gm__ uint64_t* output, uint32_t rank) { deep_ep::inspect_clos_urma_body(output,rank); }
)";
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = clock_wait_jit_flags();
    const auto kernel = jit->compile("inspect_clos_urma",source,options);
    deep_jit::ascend::LaunchOptions launch;
    launch.stream=static_cast<aclrtStream>(stream); launch.num_blocks=1; launch.num_ubuf_bytes=64;
    jit->launch(kernel,launch,output,rank);
}
}
