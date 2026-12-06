// Direct launcher keeps the same SDK identity and reports its own profiler entry.
#pragma once
#include "combine_ep16.hpp"
namespace deep_ep {
static uint32_t combine_ep16_direct_send_cores() {
    const char* raw=std::getenv("DEEPEP_UBX_EP16_DIRECT_SEND_CORES");
    const std::string value=raw?raw:"24";
    if(value!="24" && value!="28")throw std::invalid_argument("Direct send cores must be 24 or 28");
    return value=="24"?24U:28U;
}
static void launch_combine_ep16_direct(void* expert_out,void* send_counts,void* row_meta,
    void* source_plan,void* source_weights,void* y_out,void* peer_ptrs,
    int rank,int bs,int capacity_rows,int64_t peer_bytes,int cores,int ub_bytes,uint32_t send_cores,void* stream) {
    const char* probeRaw=std::getenv("DEEPEP_UBX_EP16_DIRECT_TRANSFER_PROBE");
    const std::string probe=probeRaw?probeRaw:"0";
    const char* deltaRaw=std::getenv("DEEPEP_UBX_EP16_DIRECT_TRANSFER_XOR");
    const std::string delta=deltaRaw?deltaRaw:"1";
    if(probe!="0" && probe!="1" && probe!="2" && probe!="3" && probe!="4")
        throw std::invalid_argument("Transfer probe modes: 0=off,1=initialize,2=push,3=pull,4=verify");
    if(delta!="1" && delta!="2" && delta!="3" && delta!="6")
        throw std::invalid_argument("Transfer probe XOR must be 1,2,3,6");
    const auto source=std::format(R"(
#include <deep_ep/impls/ep/ubx_combine_ep16_direct.hpp>
#ifdef DEEPEP_UBX_EP16_TRANSFER_PROBE
#include <deep_ep/impls/ep/ubx_combine_ep16_transfer_probe.hpp>
#endif
using namespace deep_ep;
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_ep16_direct_jit(
    __gm__ uint8_t* expert_out,__gm__ uint8_t* send_counts,__gm__ uint8_t* row_meta,
    __gm__ uint8_t* source_plan,__gm__ uint8_t* source_weights,__gm__ uint8_t* y_out,
    __gm__ uint8_t* peer_ptrs,int32_t rank,int32_t bs,int32_t capacity_rows,int64_t peer_bytes) {{
#ifdef DEEPEP_UBX_EP16_TRANSFER_PROBE
    ubx_combine_ep16::direct::RunTransferProbe<DEEPEP_UBX_EP16_TRANSFER_PROBE,
        DEEPEP_UBX_EP16_TRANSFER_XOR,DEEPEP_UBX_EP16_TRANSFER_CORES,DEEPEP_UBX_EP16_TRANSFER_UB>(
        peer_ptrs,y_out,rank,bs,peer_bytes,OrdinaryCoreContext());
#else
    ubx_combine_ep16::direct::RunDirect<{},{}>(expert_out,send_counts,row_meta,source_plan,
        source_weights,y_out,peer_ptrs,rank,bs,capacity_rows,peer_bytes,OrdinaryCoreContext());
#endif
}}
static void __instantiate_kernel() {{ auto p=reinterpret_cast<void*>(&combine_ep16_direct_jit);(void)p; }}
)",send_cores,ub_bytes);
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags=combine_ep16_flags(0U);
    const char* validate=std::getenv("DEEPEP_UBX_EP16_DIRECT_VALIDATE_METADATA");
    if(validate && std::string(validate)=="1")
        options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_VALIDATE_METADATA=1");
    if(probe!="0"){
        options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_TRANSFER_PROBE="+probe);
        options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_TRANSFER_XOR="+delta);
        options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_TRANSFER_CORES="+std::to_string(send_cores));
        options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_TRANSFER_UB="+std::to_string(ub_bytes));
    }
    const auto kernel=jit->compile("combine_ep16_direct",source,options);
    deep_jit::ascend::LaunchOptions launch;
    launch.stream=static_cast<aclrtStream>(stream);launch.num_blocks=cores;launch.num_ubuf_bytes=ub_bytes;
    jit->launch(kernel,launch,expert_out,send_counts,row_meta,source_plan,source_weights,y_out,
        peer_ptrs,rank,bs,capacity_rows,peer_bytes);
}
} // namespace deep_ep
