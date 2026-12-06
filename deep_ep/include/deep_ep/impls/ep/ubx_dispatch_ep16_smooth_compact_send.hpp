#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_bf16_io.hpp>
#include <deep_ep/impls/ep/ubx_ep16/smooth_compact_layout.h>
#include <deep_ep/impls/ep/ubx_ep16/smooth_stage_profile.h>
namespace deep_ep::ubx_dispatch_ep16 {
struct Bf16CompactSenderUb {
    static constexpr uint32_t packets=8192U,poll=73728U,bytes=96U*1024U;
};
static_assert(Bf16CompactSenderUb::packets+8U*8192U<=Bf16CompactSenderUb::poll);
static_assert(Bf16CompactSenderUb::poll+u::smooth::kBf16PollBytes<=Bf16CompactSenderUb::bytes);
// Compact BF16 packets are initialized once, then Scalar/MTE2-produced only.
struct CompactSenderIo {
    AscendC::TPipe* pipe;
    int32_t loadReady[8],reuse[8];
    uint32_t pending=0U;
    u::smooth::StageProfile* trace=nullptr;
    __aicore__ inline void Begin() {
        for(uint32_t i=0U;i<8U;++i) {
            loadReady[i]=pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
            reuse[i]=pipe->AllocEventID<AscendC::HardEvent::MTE3_S>();
        }
    }
    __aicore__ inline void Acquire(uint32_t slot) {
        const uint64_t begin=trace?trace->Clock():0U;
        if(pending&(1U<<slot)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(reuse[slot]);
            pending&=~(1U<<slot);u::Sync<AscendC::HardEvent::S_MTE2>();
        }
        if(trace)trace->Elapsed(u::smooth::StageProfile::SourceReuseTicks,begin);
    }
    __aicore__ inline void LoadSubmitted(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
    __aicore__ inline void WaitLoad(uint32_t slot) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
    __aicore__ inline void Record(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(reuse[slot]);pending|=1U<<slot;
    }
    __aicore__ inline void Finish() {
        for(uint32_t i=0U;i<8U;++i)Acquire(i);
        for(uint32_t i=0U;i<8U;++i) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loadReady[i]);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_S>(reuse[i]);
        }
    }
};
__aicore__ inline bool StageCompactSource(const u::LocalSenderLaunchArgs& args,uint32_t end,
    const AscendC::LocalTensor<uint32_t>& routes,const AscendC::LocalTensor<uint32_t>& seen,
    const AscendC::LocalTensor<uint8_t>& w,CompactSenderIo& io,uint32_t& token,uint32_t& cursor,
    u::smooth::TokenPlan& plan,uint32_t& slot,uint32_t& stagedToken) {
    const uint64_t begin=io.trace?io.trace->Clock():0U;
    while(token<end) {
        const uint32_t current=token++;
        EP_DEVICE_ASSERT(u::smooth::PlanToken(routes,seen,args.bs,args.rank,current,plan));
        if(!plan.validMask)continue;
        stagedToken=current;slot=cursor++%8U;io.Acquire(slot);
        const auto packet=w[Bf16CompactSenderUb::packets+slot*8192U];
        uint32_t header[9];u::smooth::DescriptorHeader(plan,header);
        StoreBf16Header(packet,header);ReadBf16Packet(args,current,packet);
        io.LoadSubmitted(slot);
        if(io.trace){io.trace->Add(u::smooth::StageProfile::SourceTokens);
            io.trace->Add(u::smooth::StageProfile::SourceInputBytes,7200U);
            io.trace->Elapsed(u::smooth::StageProfile::SourceStageTicks,begin);}
        return true;
    }
    if(io.trace)io.trace->Elapsed(u::smooth::StageProfile::SourceStageTicks,begin);
    return false;
}
__aicore__ inline void RunCompactBf16Sender(const u::LocalSenderLaunchArgs& args,uint32_t core,
    const u::smooth::CompactBf16BankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,u::smooth::StageProfile* trace=nullptr) {
    using L=Bf16CompactSenderUb;using T=u::smooth::StageProfile;
    const auto segment=u::Ep16TokenSegment(args.bs,core);
    const auto routes=w.ReinterpretCast<uint32_t>();
    const auto seen=w[kZeroSenderSeen].ReinterpretCast<uint32_t>();
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    const uint32_t paired=args.rank^2U;
    ReadGm(args.expertIds,w,args.bs*32U);if(trace)trace->Mark(T::RouteLoaded);
    EP_DEVICE_ASSERT(ValidZeroRoutes(routes,segment.first,segment.count));
    u::Sync<AscendC::HardEvent::S_V>();
    SeedZeroSenderVector(routes,seen,segment.first);if(trace)trace->Mark(T::SourceSeeded);
    const uint32_t sourceSlots=segment.count<8U?segment.count:8U;
    InitializeBf16Slots(w[L::packets],sourceSlots,epoch);
    u::Sync<AscendC::HardEvent::V_MTE3>();
    if(trace){trace->Mark(T::SlotsInitialized);trace->Add(T::InitSlots,sourceSlots);}
    CompactSenderIo io{GetTPipePtr()};io.trace=trace;io.Begin();
    if(trace)trace->Mark(T::SourceBegin);
    uint32_t cursor=0U,token=segment.first,current=0U,slots[2],tokens[2];
    u::smooth::TokenPlan staged[2];
    if(StageCompactSource(args,segment.first+segment.count,routes,seen,w,io,token,cursor,staged[0],slots[0],tokens[0])) {
        while(true) {
            const bool haveNext=StageCompactSource(args,segment.first+segment.count,routes,seen,w,io,
                token,cursor,staged[current^1U],slots[current^1U],tokens[current^1U]);
            const uint32_t slot=slots[current];
            const auto& plan=staged[current];
            const auto packet=w[L::packets+slot*8192U];
            const uint64_t wait=trace?trace->Clock():0U;io.WaitLoad(slot);
            if(trace)trace->Elapsed(T::SourceLoadWaitTicks,wait);
            const uint64_t issue=trace?trace->Clock():0U;u::Sync<AscendC::HardEvent::S_MTE3>();
            for(uint32_t k=0U;k<8U;++k) {
                if(!(plan.validMask&(1U<<k)) || (plan.relayMask&(1U<<k)))continue;
                const uint32_t d=plan.descriptor[k];
                CopyOutGm(bases[d&15U]+mem.Task(d>>4U),packet,8192U);
                if(trace){trace->Add(T::DirectCalls);trace->Add(T::SourceOutputBytes,8192U);}
            }
            if(plan.relayMask) {
                CopyOutGm(bases[paired]+mem.mirror+uint64_t(tokens[current])*8192U,packet,8192U);
                if(trace){trace->Add(T::FirstHopCalls);trace->Add(T::SourceOutputBytes,8192U);}
            }
            io.Record(slot);if(trace)trace->Elapsed(T::SourceIssueTicks,issue);
            if(!haveNext)break;
            current^=1U;
        }
    }
    if(trace){trace->Mark(T::SourceEnd);trace->Mark(T::RelayCountBegin);}
    const uint64_t frame=bases[args.rank]+mem.countRecv+uint64_t(paired)*512U;
    WaitLocalRoute(frame,1U,w[L::poll],epoch);
    ReadGm(frame+96U,w[kZeroSenderBitmap],32U);
    if(trace){trace->Mark(T::RelayCountEnd);trace->Mark(T::RelayBegin);}
    const auto bitmap=w[kZeroSenderBitmap].ReinterpretCast<uint32_t>();
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        if(!(bitmap.GetValue(token/32U)&(1U<<(token%32U))))continue;
        const uint64_t incoming=bases[args.rank]+mem.mirror+uint64_t(token)*8192U;
        const uint64_t poll=trace?trace->Clock():0U;
        WaitLocalRoute(incoming,16U,w[L::poll],epoch);
        if(trace)trace->Elapsed(T::RelayMirrorWaitTicks,poll);
        const uint32_t slot=cursor++%8U;io.Acquire(slot);
        const auto packet=w[L::packets+slot*8192U];
        const uint64_t load=trace?trace->Clock():0U;
        CopyInGm(incoming,packet,8192U);io.LoadSubmitted(slot);io.WaitLoad(slot);
        u::Sync<AscendC::HardEvent::MTE2_S>();
        if(trace){trace->Elapsed(T::RelayLoadTicks,load);trace->Add(T::RelayTokens);}
        const uint64_t issue=trace?trace->Clock():0U;
        const auto header=packet[u::smooth::kBf16HeaderPhysical].ReinterpretCast<uint32_t>();
        const uint32_t count=header.GetValue(0U);
        EP_DEVICE_ASSERT(count>0U && count<=8U);
        for(uint32_t k=0U;k<count;++k) {
            const uint32_t d=header.GetValue(k+1U),index=(d>>4U)/args.bs;
            EP_DEVICE_ASSERT(index<384U && index%16U==paired);
            for(uint32_t j=0U;j<k;++j)EP_DEVICE_ASSERT(header.GetValue(j+1U)!=d);
            if(u::zero::TwoHop(paired,d&15U)) {
                CopyOutGm(bases[d&15U]+mem.Task(d>>4U),packet,8192U);
                if(trace){trace->Add(T::RelayCalls);trace->Add(T::RelayOutputBytes,8192U);}
            }
        }
        io.Record(slot);if(trace)trace->Elapsed(T::RelayIssueTicks,issue);
    }
    if(trace)trace->Mark(T::RelayEnd);
    const uint64_t drain=trace?trace->Clock():0U;
    io.Finish();if(trace){trace->Elapsed(T::SenderDrainTicks,drain);trace->Mark(T::SenderDrainEnd);}
}
}
