#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_send.hpp>
#include <deep_ep/impls/ep/ubx_ep16/smooth_bf16_wire.h>
namespace deep_ep::ubx_dispatch_ep16 {
__aicore__ inline void InitializeBf16Slots(const AscendC::LocalTensor<uint8_t>& packets,
    uint32_t slots,u::VectorEpoch& epoch) {
    for(uint32_t slot=0U;slot<slots;++slot) {
        const auto packet=packets[slot*8192U];
        AscendC::Duplicate(packet.ReinterpretCast<uint32_t>(),uint32_t(0),2048U);
        AscendC::PipeBarrier<PIPE_V>();
        for(uint32_t f=0U;f<16U;++f)
            epoch.Copy(packet[f*512U+480U].ReinterpretCast<uint32_t>(),8U);
    }
    u::Sync<AscendC::HardEvent::V_S>();
}
__aicore__ inline void ReadBf16Packet(const u::LocalSenderLaunchArgs& args,uint32_t token,
    const AscendC::LocalTensor<uint8_t>& packet) {
    u::Sync<AscendC::HardEvent::S_MTE2>();
    AscendC::GlobalTensor<uint8_t> hidden,weights;
    hidden.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.hidden+uint64_t(token)*7168U),7168U);
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.weights+uint64_t(token)*32U),32U);
    AscendC::DataCopyPad(packet,hidden,AscendC::DataCopyExtParams{14U,480U,0U,1U,0U},
        AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    AscendC::DataCopyPad(packet[7168U],hidden[6720U],AscendC::DataCopyExtParams{1U,448U,0U,0U,0U},
        AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    AscendC::DataCopyPad(packet[u::smooth::kBf16WeightsPhysical],weights,
        AscendC::DataCopyExtParams{1U,32U,0U,0U,0U},
        AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
}
__aicore__ inline void ReadBf16Compact(uint64_t address,const AscendC::LocalTensor<uint8_t>& packet) {
    u::Sync<AscendC::HardEvent::V_MTE2>();
    u::Sync<AscendC::HardEvent::S_MTE2>();
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),8192U);
    AscendC::DataCopyPad(packet,gm,AscendC::DataCopyExtParams{16U,480U,32U,0U,0U},
        AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    u::Sync<AscendC::HardEvent::MTE2_V>();
}
__aicore__ inline void StoreBf16Header(const AscendC::LocalTensor<uint8_t>& packet,const uint32_t* header) {
    const auto words=packet[u::smooth::kBf16HeaderPhysical].ReinterpretCast<uint32_t>();
    for(uint32_t i=0U;i<9U;++i)words.SetValue(i,header[i]);
}
// Route1 adds destination token masks without changing the512B count frame.
__aicore__ inline void ProduceBf16Counts(DispatchContext& ctx,uint32_t core,
    const u::ZeroBankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    const uint32_t rank=ctx.view.rank,target=core-24U,paired=rank^2U;
    const auto frame=w[4096U];
    ReadGm(uint64_t(ctx.expert_ids),w,mem.bs*32U);
    u::Sync<AscendC::HardEvent::S_V>();
    AscendC::Duplicate(frame.ReinterpretCast<uint32_t>(),uint32_t(0),128U);
    AscendC::PipeBarrier<PIPE_V>();
    CountZeroDestination(w,mem.bs,target,frame);
    if(target==paired)u::BuildZeroBitmap(w,mem.bs,rank,frame[96U]);
    u::Sync<AscendC::HardEvent::V_S>();
    const auto routes=w.ReinterpretCast<uint32_t>();
    const auto bitmap=frame[128U].ReinterpretCast<uint32_t>();
    for(uint32_t token=0U;token<mem.bs;++token) {
        bool found=false;
        for(uint32_t k=0U;k<8U;++k) {
            const uint32_t e=routes.GetValue(token*8U+k);
            found|=e<384U && e/24U==target;
        }
        if(found)bitmap.SetValue(token/32U,bitmap.GetValue(token/32U)|(1U<<(token%32U)));
    }
    epoch.Copy(frame[480U].ReinterpretCast<uint32_t>(),8U);
    u::Sync<AscendC::HardEvent::S_MTE3>();u::Sync<AscendC::HardEvent::V_MTE3>();
    const bool cross=u::zero::TwoHop(rank,target);
    const uint64_t address=cross?uint64_t(ctx.view.peer_ptr(paired))+mem.countRelay+
        u::zero::RelayIndex(rank,target)*512U:
        uint64_t(ctx.view.peer_ptr(target))+mem.countRecv+rank*512U;
    CopyOutGm(address,frame,512U);u::Sync<AscendC::HardEvent::MTE3_S>();
}
}
