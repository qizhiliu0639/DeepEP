// Private group4 launch; public ElasticBuffer signatures remain unchanged.
#pragma once
#include "combine_ep16.hpp"
namespace deep_ep {
static uint32_t combine_ep16_group4_options(){
    const char* raw=std::getenv("DEEPEP_UBX_EP16_GROUP4_OPT_MASK");
    const std::string mask=raw?raw:"0";
    if(mask.size()!=1U || mask[0]<'0' || mask[0]>'7')
        throw std::invalid_argument("Group4 optimization mask must be 0..7");
    return uint32_t(mask[0]-'0');
}
static void launch_combine_ep16_group4(void* expert,void* counts,void* meta,void* routes,
    void* weights,void* out,void* peers,int rank,int bs,int rows,int64_t bytes,int cores,int ub,uint32_t opt_mask,void* stream){
    const auto source=std::format(R"(
#include <deep_ep/impls/ep/ubx_combine_ep16_group4.hpp>
using namespace deep_ep;
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_ep16_group4_jit(
    __gm__ uint8_t* expert,__gm__ uint8_t* counts,__gm__ uint8_t* meta,__gm__ uint8_t* routes,
    __gm__ uint8_t* weights,__gm__ uint8_t* out,__gm__ uint8_t* peers,
    int32_t rank,int32_t bs,int32_t rows,int64_t bytes) {{
    ubx_combine_ep16::group4::Run<{}>(expert,counts,meta,routes,weights,out,peers,rank,bs,rows,bytes,OrdinaryCoreContext());
}}
static void __instantiate_kernel() {{auto p=reinterpret_cast<void*>(&combine_ep16_group4_jit);(void)p;}}
)",ub);
    deep_jit::ascend::CompilerOptions options;options.extra_bisheng_flags=combine_ep16_flags(0U);
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_GROUP4_OPT_MASK="+std::to_string(opt_mask));
    const auto kernel=jit->compile("combine_ep16_group4",source,options);
    deep_jit::ascend::LaunchOptions launch;launch.stream=static_cast<aclrtStream>(stream);launch.num_blocks=cores;launch.num_ubuf_bytes=ub;
    jit->launch(kernel,launch,expert,counts,meta,routes,weights,out,peers,rank,bs,rows,bytes);
}
} // namespace deep_ep
