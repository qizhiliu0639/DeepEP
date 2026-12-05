#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_compact_control.hpp>
#include <deep_ep/impls/ep/ubx_ep16/compact_receiver_plan.h>
namespace deep_ep::ubx_dispatch_ep16 {
constexpr uint32_t kCompactReceiverUbBytes=u::CompactReceiverUbLayout::bytes;
struct CompactReceiverControlIo {
    DispatchContext& ctx;
    const u::CompactBankLayout& mem;
    AscendC::LocalTensor<uint8_t> w;
    u::VectorEpoch& epoch;
    using L=u::CompactReceiverUbLayout;
    __aicore__ inline uint64_t Local(uint64_t offset) const {return uint64_t(ctx.view.local_ptr())+offset;}
    __aicore__ inline void Wait(uint64_t address) {WaitCompactFrame(address,w[L::control],epoch);}
    __aicore__ inline uint32_t CountBody(uint32_t source,uint32_t expert) {
        ReadGm(Local(mem.counts)+source*128U+(expert/8U)*32U,w[L::body],32U);
        return w[L::body].ReinterpretCast<uint32_t>().GetValue(expert%8U);
    }
    __aicore__ inline uint32_t Count(uint32_t source,uint32_t expert) {
        Wait(Local(mem.counts)+source*128U+96U);return CountBody(source,expert);
    }
    __aicore__ inline void PublishTotal(uint32_t expert,uint32_t total) {
        const auto words=w[L::body].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<8U;++i) words.SetValue(i,i?0U:total);
        PublishCompactFrame(Local(mem.totals)+expert*64U,32U,w[L::body],w[L::ready],epoch);
    }
    __aicore__ inline uint32_t Total(uint32_t expert) {
        Wait(Local(mem.totals)+expert*64U+32U);
        ReadGm(Local(mem.totals)+expert*64U,w[L::body],32U);
        return w[L::body].ReinterpretCast<uint32_t>().GetValue(0U);
    }
    __aicore__ inline void PublishPrefix(uint32_t expert,const uint32_t* values) {
        const auto words=w[L::body].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<16U;++i) words.SetValue(i,values[i]);
        WriteGm(Local(mem.prefix)+expert*64U,w[L::body],64U);
        WriteGm(uint64_t(ctx.send_counts)+expert*64U,w[L::body],64U);
        epoch.Copy(w[L::ready].ReinterpretCast<uint32_t>(),8U);
        u::Sync<AscendC::HardEvent::V_MTE3>();
        CopyOutGm(Local(mem.prefixReady)+expert*32U,w[L::ready],32U);
        u::Sync<AscendC::HardEvent::MTE3_S>();
    }
    __aicore__ inline void PublishOutputTotals(uint32_t first,const uint32_t* values) {
        const auto words=w[L::body].ReinterpretCast<int64_t>();
        for(uint32_t i=0U;i<8U;++i) words.SetValue(i,int64_t(values[i]));
        WriteGm(uint64_t(ctx.expert_token_nums)+first*8U,w[L::body],64U);
    }
    __aicore__ inline void Prefix(uint32_t expert,uint32_t source,uint32_t& inclusive,uint32_t& previous) {
        Wait(Local(mem.prefixReady)+expert*32U);
        ReadGm(Local(mem.prefix)+expert*64U,w[L::body],64U);
        const auto words=w[L::body].ReinterpretCast<uint32_t>();
        inclusive=words.GetValue(source);previous=source?words.GetValue(source-1U):0U;
    }
};
struct CompactReceiverPayloadIo {
    ReceiverDeviceIo& io;
    const u::CompactBankLayout& mem;
    AscendC::LocalTensor<uint8_t> w;
    u::VectorEpoch& epoch;
    uint64_t recv;
    uint32_t source,pendingOffset=u::CompactReceiverUbLayout::pending,nextOffset=u::CompactReceiverUbLayout::nextPending;
    using L=u::CompactReceiverUbLayout;
    __aicore__ inline void InitPending(uint32_t tasks) {
        const auto p=w[pendingOffset].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<tasks;++i) p.SetValue(i,i);
    }
    __aicore__ inline uint32_t Pending(uint32_t i) {return w[pendingOffset].ReinterpretCast<uint32_t>().GetValue(i);}
    __aicore__ inline void Retain(uint32_t i,uint32_t task) {w[nextOffset].ReinterpretCast<uint32_t>().SetValue(i,task);}
    __aicore__ inline void SwapPending() {const uint32_t old=pendingOffset;pendingOffset=nextOffset;nextOffset=old;}
    __aicore__ inline uint64_t Address(uint32_t expert,uint32_t ordinal) const {
        return recv+uint64_t(u::compact::Slot(mem.bs,expert,source,ordinal))*4096U;
    }
    __aicore__ inline uint64_t Check(const uint32_t* experts,const uint32_t* ordinals,uint32_t count) {
        io.VectorToMte2();
        for(uint32_t i=0U;i<count;++i) io.Sample(Address(experts[i],ordinals[i]),L::flags+i*256U);
        io.SampleToVector();
        const auto mask=w[L::mask];
        const auto flags=w[L::flags].ReinterpretCast<uint32_t>();
        const auto words=w[L::flagWords].ReinterpretCast<uint32_t>();
        u::MatchEpoch(mask,flags,512U,UINT32_MAX,&epoch);u::receiver_plan::Barrier();
        AscendC::Cast(words,mask,AscendC::RoundMode::CAST_NONE,64U);u::receiver_plan::Barrier();
        AscendC::Compares(w[L::flagMask],words,uint32_t(255),AscendC::CMPMODE::EQ,64U);
        io.VectorToScalar();return w[L::flagMask].ReinterpretCast<uint64_t>().GetValue(0U);
    }
    __aicore__ inline void Acquire(uint32_t slot) {io.Acquire(slot);}
    __aicore__ inline void LoadTask(uint32_t expert,uint32_t ordinal,uint32_t slot) {io.Load(Address(expert,ordinal),slot*4096U,slot);}
    __aicore__ inline void WaitLoad(uint32_t slot) {io.WaitLoad(slot);}
    __aicore__ inline void OutputRow(uint32_t slot,uint32_t row) {io.OutputDense(0U,slot*4096U,1U,&row);}
    __aicore__ inline void Record(uint32_t slot) {io.Record(slot);}
};
template<class Trace>
__aicore__ inline void RunCompactReceiver(DispatchContext& ctx,uint32_t core,const u::CompactBankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace trace) {
    EP_DEVICE_ASSERT(core>=24U && core<56U);
    CompactReceiverControlIo control{ctx,mem,w,epoch};
    const uint32_t capacity=16U*mem.bs*8U;
    if(core<48U) u::PrepareCompactExpert(control,core-24U,capacity);
    const uint32_t source=(core-24U)%16U,half=core>=40U?1U:0U;
    const auto segments=u::PrepareCompactSegments(control,source,half,capacity,mem.bs*8U);
    epoch.ReleaseInput();
    ReceiverDeviceIo io{w,GetTPipePtr(),&ctx,&mem};io.Init();io.BeginTokens();
    CompactReceiverPayloadIo payload{io,mem,w,epoch,uint64_t(ctx.view.local_ptr())+mem.recv,source};
    trace.Mark(u::profile::PlanEnd,segments.tasks,segments.tasks);
    u::CopyCompactReceiverPayloads(payload,segments);
    io.Finish();
}
}
