#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_bf16_io.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
struct Bf16DedupSenderUb {
    static constexpr uint32_t packets=8192U,poll=73728U,bytes=96U*1024U;
};
static_assert(Bf16DedupSenderUb::packets+8U*8192U<=Bf16DedupSenderUb::poll);
static_assert(Bf16DedupSenderUb::poll+u::smooth::kBf16PollBytes<=Bf16DedupSenderUb::bytes);
__aicore__ inline void RunBf16DedupSender(const u::LocalSenderLaunchArgs& args,uint32_t core,
    const u::smooth::Bf16BankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    using L=Bf16DedupSenderUb;
    const auto segment=u::Ep16TokenSegment(args.bs,core);
    const auto routes=w.ReinterpretCast<uint32_t>();
    const auto seen=w[kZeroSenderSeen].ReinterpretCast<uint32_t>();
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    const uint32_t paired=args.rank^2U;
    ReadGm(args.expertIds,w,args.bs*32U);
    EP_DEVICE_ASSERT(ValidZeroRoutes(routes,segment.first,segment.count));
    u::Sync<AscendC::HardEvent::S_V>();
    SeedZeroSenderVector(routes,seen,segment.first);
    InitializeBf16Slots(w[L::packets],8U,epoch);
    SmoothSenderIo io{GetTPipePtr()};io.Begin();
    uint32_t cursor=0U;
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        u::smooth::TokenPlan plan;
        EP_DEVICE_ASSERT(u::smooth::PlanToken(routes,seen,args.bs,args.rank,token,plan));
        if(!plan.validMask)continue;
        const uint32_t slot=cursor++%8U;
        io.Acquire(slot);
        const auto packet=w[L::packets+slot*8192U];
        uint32_t header[9];u::smooth::DescriptorHeader(plan,header);
        StoreBf16Header(packet,header);
        ReadBf16Packet(args,token,packet);io.RelayReady(slot);
        u::Sync<AscendC::HardEvent::S_MTE3>();io.SourceReady(slot);
        const uint32_t direct=u::smooth::RankMask(plan,args.rank,false);
        for(uint32_t dest=0U;dest<16U;++dest)
            if(direct&(1U<<dest))CopyOutGm(bases[dest]+mem.TokenSlot(args.rank,token),packet,8192U);
        if(plan.relayMask)CopyOutGm(bases[paired]+mem.mirror+uint64_t(token)*8192U,packet,8192U);
        io.Record(slot);
    }
    const uint64_t frame=bases[args.rank]+mem.countRecv+uint64_t(paired)*512U;
    WaitLocalRoute(frame,1U,w[L::poll],epoch);
    ReadGm(frame+96U,w[kZeroSenderBitmap],32U);
    const auto bitmap=w[kZeroSenderBitmap].ReinterpretCast<uint32_t>();
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        if(!(bitmap.GetValue(token/32U)&(1U<<(token%32U))))continue;
        const uint64_t incoming=bases[args.rank]+mem.mirror+uint64_t(token)*8192U;
        WaitLocalRoute(incoming,16U,w[L::poll],epoch);
        const uint32_t slot=cursor++%8U;io.Acquire(slot);
        const auto packet=w[L::packets+slot*8192U];
        CopyInGm(incoming,packet,8192U);io.RelayReady(slot);
        u::Sync<AscendC::HardEvent::MTE2_S>();
        const auto header=packet[u::smooth::kBf16HeaderPhysical].ReinterpretCast<uint32_t>();
        const uint32_t count=header.GetValue(0U);
        EP_DEVICE_ASSERT(count>0U && count<=8U);
        uint32_t destinations=0U;
        for(uint32_t k=0U;k<count;++k) {
            const uint32_t d=header.GetValue(k+1U),index=(d>>4U)/args.bs;
            EP_DEVICE_ASSERT(index<384U && index%16U==paired);
            for(uint32_t j=0U;j<k;++j)EP_DEVICE_ASSERT(header.GetValue(j+1U)!=d);
            if(u::zero::TwoHop(paired,d&15U))destinations|=1U<<(d&15U);
        }
        EP_DEVICE_ASSERT(destinations!=0U);
        for(uint32_t dest=0U;dest<16U;++dest)
            if(destinations&(1U<<dest))CopyOutGm(bases[dest]+mem.TokenSlot(paired,token),packet,8192U);
        io.Record(slot);
    }
    io.Finish();
}
}
