#pragma once
#include <kernel_operator.h>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>
namespace deep_ep::ubx_combine_ep16::direct {
namespace sync=deep_ep::ubx_ep16;
struct Context {
    const __gm__ uint64_t* peer_bases;
    __gm__ uint8_t *expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*y_out;
    uint32_t rank,bs,capacity_rows,core,send_cores,recv_cores,generation;
};
__aicore__ inline AscendC::GlobalTensor<uint8_t> Input(uint64_t address){
    AscendC::GlobalTensor<uint8_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address));
    gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);return gm;
}
__aicore__ inline AscendC::GlobalTensor<uint8_t> Output(uint64_t address){return Input(address);}
__aicore__ inline void Load(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    AscendC::DataCopy(ub,Input(address),bytes);
}
__aicore__ inline void Store(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    AscendC::DataCopy(Output(address),ub,bytes);
}
__aicore__ inline void Read(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    sync::Sync<AscendC::HardEvent::S_MTE2>();
    if(bytes%32U==0U)Load(address,ub,bytes);
    else {
        EP_DEVICE_ASSERT(bytes==4U);
        AscendC::DataCopyPad(ub,Input(address),AscendC::DataCopyExtParams{1U,4U,0U,0U,0U},AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    }
    sync::Sync<AscendC::HardEvent::MTE2_S>();
}
__aicore__ inline void Write(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    sync::Sync<AscendC::HardEvent::S_MTE3>();Store(address,ub,bytes);sync::Sync<AscendC::HardEvent::MTE3_S>();
}
// Snapshot each active target before sending. Only one MTE2/V/Scalar join for
// the entire peer set; every token still requires all eight N-2 credit words.
__aicore__ inline void LoadCreditFrames(const Context& ctx,const Bank& bank,uint32_t targets,AscendC::LocalTensor<uint8_t> w){
    if(ctx.generation<3U)return;
    sync::Sync<AscendC::HardEvent::V_MTE2>();
    for(uint32_t target=0U;target<16U;++target)if(targets&(1U<<target))
        Load(ctx.peer_bases[target]+bank.credit,w[SendLayout::creditFrame+target*4096U],ctx.bs*32U);
    sync::Sync<AscendC::HardEvent::MTE2_V>();
    for(uint32_t target=0U;target<16U;++target)if(targets&(1U<<target))
        AscendC::Compares(w[SendLayout::creditMask+target*128U],
            w[SendLayout::creditFrame+target*4096U].ReinterpretCast<uint32_t>(),
            ctx.generation-2U,AscendC::CMPMODE::EQ,ctx.bs*8U);
    sync::Sync<AscendC::HardEvent::V_S>();
}
} // namespace deep_ep::ubx_combine_ep16::direct
