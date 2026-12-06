#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_bf16_io.hpp>
#include <deep_ep/impls/ep/ubx_ep16/smooth_expert_buckets.h>
namespace deep_ep::ubx_dispatch_ep16 {
struct ExpertMajorUb {
    static constexpr uint32_t bytes=120U*1024U,firstPackets=8192U,poll=8192U;
    static constexpr uint32_t directory=10240U,maxTasks=1024U,header=4096U,bitmap=6144U;
    static constexpr uint32_t grouped=14336U,offsets=18432U,cursors=18528U;
    static constexpr uint32_t raw=58368U,fp32=66048U,coeff=80384U,work=94720U;
    static constexpr uint32_t half=109056U,q=116224U,scalar=119808U;
};
static_assert(ExpertMajorUb::poll+u::smooth::kBf16PollBytes<=ExpertMajorUb::directory);
static_assert(ExpertMajorUb::directory+ExpertMajorUb::maxTasks*4U<=ExpertMajorUb::grouped);
static_assert(ExpertMajorUb::grouped+ExpertMajorUb::maxTasks*4U<=ExpertMajorUb::offsets);
static_assert(ExpertMajorUb::offsets+17U*4U<=ExpertMajorUb::cursors);
static_assert(ExpertMajorUb::cursors+16U*4U<=u::kLocalTokenOffset);
static_assert(ExpertMajorUb::firstPackets+8U*8192U<ExpertMajorUb::bytes);
static_assert(ExpertMajorUb::raw+7680U<=ExpertMajorUb::fp32);
static_assert(ExpertMajorUb::fp32+14336U<=ExpertMajorUb::coeff);
static_assert(ExpertMajorUb::coeff+14336U<=ExpertMajorUb::work);
static_assert(ExpertMajorUb::work+14336U<=ExpertMajorUb::half);
static_assert(ExpertMajorUb::half+7168U<=ExpertMajorUb::q);
static_assert(ExpertMajorUb::q+3584U<=ExpertMajorUb::scalar);
static_assert(ExpertMajorUb::scalar+32U<=ExpertMajorUb::bytes);

// Only the token owner emits the immutable BF16 mirror. No ordinal is assigned
// here: expert owners derive stable q from token order in their later phase.
__aicore__ inline void ExpertMajorFirstHop(const u::LocalSenderLaunchArgs& args,uint32_t core,
    const u::smooth::Bf16BankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    using L=ExpertMajorUb;
    InitializeBf16Slots(w[L::firstPackets],8U,epoch);
    SmoothSenderIo io{GetTPipePtr()};io.Begin();
    const auto segment=u::Ep16TokenSegment(args.bs,core);
    const auto routes=w.ReinterpretCast<uint32_t>();
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    uint32_t cursor=0U;
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        uint32_t header[9];EP_DEVICE_ASSERT(u::smooth::ExpertHeader(routes,token,header));
        bool cross=false;
        for(uint32_t i=1U;i<=header[0];++i)cross|=u::zero::TwoHop(args.rank,header[i]/24U);
        if(!cross)continue;
        const uint32_t slot=cursor++%8U;
        io.Acquire(slot);
        const auto packet=w[L::firstPackets+slot*8192U];
        StoreBf16Header(packet,header);ReadBf16Packet(args,token,packet);
        io.RelayReady(slot);u::Sync<AscendC::HardEvent::S_MTE3>();
        CopyOutGm(bases[args.rank^2U]+mem.mirror+uint64_t(token)*8192U,packet,8192U);
        io.Record(slot);
    }
    io.Finish();
}

__aicore__ inline void ExpertMajorOutput(const u::LocalSenderLaunchArgs& args,
    const u::smooth::Bf16BankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,
    SmoothSenderIo& io,uint32_t& cursor,uint32_t source,uint32_t expert,uint32_t q,
    const AscendC::LocalTensor<uint8_t>& weights) {
    using L=ExpertMajorUb;
    const uint32_t slot=cursor++%8U;
    io.Acquire(slot);
    const auto packet=w[u::kLocalTokenOffset+slot*4096U];
    u::smooth::PrepareToken(w[L::raw],w[L::fp32],3584U);
    const float scale=u::smooth::Quantize(w[L::q],w[L::fp32],w[L::coeff],
        w[L::work],w[L::half],w[L::scalar],3584U);
    PackSmoothHidden(packet,w[L::q]);
    packet[3808U].ReinterpretCast<float>().SetValue(0U,scale);
    // Scalar weights copy is only 8 words; the caller established MTE2_S.
    const auto from=weights.ReinterpretCast<uint32_t>();
    const auto to=packet[3936U].ReinterpretCast<uint32_t>();
    for(uint32_t i=0U;i<8U;++i)to.SetValue(i,from.GetValue(i));
    u::Sync<AscendC::HardEvent::S_MTE3>();io.SourceReady(slot);
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    EP_DEVICE_ASSERT(q<args.bs);
    CopyOutGm(bases[expert/24U]+mem.recv+uint64_t(u::zero::Slot(args.bs,expert%24U,source,q))*4096U,packet,4096U);
    io.Record(slot);
}

__aicore__ inline void RunExpertMajorSender(const u::LocalSenderLaunchArgs& args,uint32_t core,
    const u::smooth::Bf16BankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    using L=ExpertMajorUb;
    EP_DEVICE_ASSERT(core<24U && (args.bs==32U || args.bs==64U || args.bs==128U));
    ReadGm(args.expertIds,w,args.bs*32U);
    ExpertMajorFirstHop(args,core,mem,w,epoch);
    // FirstHop has drained all its output before this overlapping UB is reused.
    for(uint32_t slot=0U;slot<8U;++slot) {
        const auto packet=w[u::kLocalTokenOffset+slot*4096U];
        AscendC::Duplicate(packet.ReinterpretCast<uint32_t>(),uint32_t(0),1024U);
        AscendC::PipeBarrier<PIPE_V>();
        for(uint32_t f=0U;f<8U;++f)epoch.Copy(packet[f*512U+480U].ReinterpretCast<uint32_t>(),8U);
    }
    u::Sync<AscendC::HardEvent::V_S>();
    SmoothSenderIo io{GetTPipePtr()};io.Begin();uint32_t cursor=0U;
    const auto routes=w.ReinterpretCast<uint32_t>();
    const auto directory=w[L::directory].ReinterpretCast<uint32_t>();
    const auto grouped=w[L::grouped].ReinterpretCast<uint32_t>();
    const auto offsets=w[L::offsets].ReinterpretCast<uint32_t>();
    const auto cursors=w[L::cursors].ReinterpretCast<uint32_t>();
    uint32_t directTasks=0U;
    EP_DEVICE_ASSERT(u::smooth::CollectDirectTasks(routes,args.bs,args.rank,core,
        directory,L::maxTasks,directTasks));
    u::smooth::BucketExpertTasks(directory,directTasks,grouped,offsets,cursors);
    for(uint32_t target=0U;target<16U;++target) {
        const uint32_t begin=offsets.GetValue(target),end=offsets.GetValue(target+1U);
        if(begin==end)continue;
        const uint32_t e=target*24U+core;
        u::Sync<AscendC::HardEvent::V_MTE2>();
        ReadGm(args.scales+uint64_t(e)*14336U,w[L::coeff],14336U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        for(uint32_t i=begin;i<end;++i) {
            const uint32_t token=grouped.GetValue(i)/384U;
            u::Sync<AscendC::HardEvent::V_MTE2>();
            ReadGm(args.hidden+uint64_t(token)*7168U,w[L::raw],7168U);
            ReadGm(args.weights+uint64_t(token)*32U,w[L::raw+7168U],32U);
            u::Sync<AscendC::HardEvent::MTE2_V>();
            ExpertMajorOutput(args,mem,w,io,cursor,args.rank,e,i-begin,w[L::raw+7168U]);
        }
    }
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    const uint32_t paired=args.rank^2U;
    const uint64_t frame=bases[args.rank]+mem.countRecv+uint64_t(paired)*512U;
    WaitLocalRoute(frame,1U,w[L::poll],epoch);
    ReadGm(frame+96U,w[L::bitmap],32U);
    const auto bitmap=w[L::bitmap].ReinterpretCast<uint32_t>();
    uint32_t tasks=0U;
    for(uint32_t token=0U;token<args.bs;++token) {
        if(!(bitmap.GetValue(token/32U)&(1U<<(token%32U))))continue;
        const uint64_t mirror=bases[args.rank]+mem.mirror+uint64_t(token)*8192U;
        WaitLocalRoute(mirror,16U,w[L::poll],epoch);
        ReadGm(mirror+u::smooth::kBf16HeaderPhysical,w[L::header],64U);
        const auto header=w[L::header].ReinterpretCast<uint32_t>();
        const uint32_t count=header.GetValue(0U);EP_DEVICE_ASSERT(count>0U&&count<=8U);
        for(uint32_t i=0U;i<count;++i) {
            const uint32_t e=header.GetValue(i+1U);EP_DEVICE_ASSERT(e<384U);
            for(uint32_t j=0U;j<i;++j)EP_DEVICE_ASSERT(header.GetValue(j+1U)!=e);
            if(e%24U==core && u::zero::TwoHop(paired,e/24U)) {
                EP_DEVICE_ASSERT(tasks<L::maxTasks);directory.SetValue(tasks++,token*384U+e);
            }
        }
    }
    u::smooth::BucketExpertTasks(directory,tasks,grouped,offsets,cursors);
    for(uint32_t target=0U;target<16U;++target) {
        const uint32_t begin=offsets.GetValue(target),end=offsets.GetValue(target+1U);
        if(begin==end)continue;
        const uint32_t e=target*24U+core;
        u::Sync<AscendC::HardEvent::V_MTE2>();
        ReadGm(args.scales+uint64_t(e)*14336U,w[L::coeff],14336U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        for(uint32_t i=begin;i<end;++i) {
            const uint32_t token=grouped.GetValue(i)/384U;
            ReadBf16Compact(bases[args.rank]+mem.mirror+uint64_t(token)*8192U,w[L::raw]);
            u::Sync<AscendC::HardEvent::MTE2_S>();
            ExpertMajorOutput(args,mem,w,io,cursor,paired,e,i-begin,w[L::raw+7168U]);
        }
    }
    io.Finish();
}
}
