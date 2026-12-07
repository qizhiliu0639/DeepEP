#pragma once
#include "combine_ep16.hpp"
namespace deep_ep {
static uint32_t combine_ep16_pair2_strict_fm_cores(){return 16U;}
static inline uint32_t combine_ep16_pair2_strict_control_mask(){
    const char* raw=std::getenv("DEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK");
    const std::string value=raw?raw:"0";
    if(value!="0" && value!="1" && value!="2" && value!="3")
        throw std::invalid_argument("Pair2 control mask must be 0, 1, 2 or 3");
    return uint32_t(std::stoul(value));
}
static void launch_combine_ep16_pair2_strict(void* expert_out,void* send_counts,void* row_meta,
    void* pair2_strict_source_plan,void* masks,void* source_weights,void* y_out,void* peer_ptrs,void* profile_out,
    int rank,int bs,int capacity_rows,int64_t peer_bytes,int cores,int ub_bytes,uint32_t fm_cores,void* stream) {
    const auto source=std::format(R"(
#include <deep_ep/impls/ep/ubx_combine_ep16_pair2_strict.hpp>
using namespace deep_ep;
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_ep16_pair2_strict_jit(
    __gm__ uint8_t* expert_out,__gm__ uint8_t* send_counts,__gm__ uint8_t* row_meta,
    __gm__ uint8_t* pair2_strict_source_plan,__gm__ uint8_t* masks,__gm__ uint8_t* source_weights,
    __gm__ uint8_t* y_out,__gm__ uint8_t* peer_ptrs,__gm__ uint8_t* profile_out,int32_t rank,int32_t bs,int32_t capacity_rows,int64_t peer_bytes) {{
    ubx_combine_ep16::pair2_strict::RunPair2Strict<{},{}>(expert_out,send_counts,row_meta,pair2_strict_source_plan,
        masks,source_weights,y_out,peer_ptrs,profile_out,rank,bs,capacity_rows,peer_bytes,OrdinaryCoreContext());
}}
static void __instantiate_kernel() {{auto p=reinterpret_cast<void*>(&combine_ep16_pair2_strict_jit);(void)p;}}
)",fm_cores,ub_bytes);
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags=combine_ep16_flags(0U);
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16");
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK="+std::to_string(combine_ep16_pair2_strict_control_mask()));
    if(profile_out)options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_PAIR2_STRICT_PROFILE=1");
    const auto kernel=jit->compile("combine_ep16_pair2_strict",source,options);
    deep_jit::ascend::LaunchOptions launch;
    launch.stream=static_cast<aclrtStream>(stream);launch.num_blocks=cores;launch.num_ubuf_bytes=ub_bytes;
    jit->launch(kernel,launch,expert_out,send_counts,row_meta,pair2_strict_source_plan,masks,
        source_weights,y_out,peer_ptrs,profile_out,rank,bs,capacity_rows,peer_bytes);
}
} // namespace deep_ep
