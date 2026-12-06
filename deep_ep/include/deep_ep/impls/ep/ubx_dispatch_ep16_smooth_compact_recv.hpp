#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_bf16_io.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_recv.hpp>
#include <deep_ep/impls/ep/ubx_ep16/smooth_compact_layout.h>
#include <deep_ep/impls/ep/ubx_ep16/compact_receiver_engine.h>
#include <deep_ep/impls/ep/ubx_ep16/smooth_stage_profile.h>
namespace deep_ep::ubx_dispatch_ep16 {
struct SmoothCompactReceiverUb {
    static constexpr uint32_t bytes=96U*1024U,prefix=8192U,tasks=9728U;
    static constexpr uint32_t pending=11776U,next=13824U,flags=15872U,mask=19968U;
    static constexpr uint32_t matchWords=20096U,readyBits=20608U,control=20640U,totals=22208U;
    static constexpr uint32_t raw=24576U,fp32=32768U,coeff=47104U,work=61440U,half=75776U;
    static constexpr uint32_t q=82944U,reduceScalar=90112U,scale=90144U;
};
using CompactUb=SmoothCompactReceiverUb;
static_assert(8192U<=CompactUb::prefix);
static_assert(CompactUb::prefix+1536U<=CompactUb::tasks);
static_assert(CompactUb::tasks+512U*4U<=CompactUb::pending);
static_assert(CompactUb::pending+512U*4U<=CompactUb::next);
static_assert(CompactUb::next+512U*4U<=CompactUb::flags);
static_assert(CompactUb::flags+8U*16U*32U<=CompactUb::mask);
static_assert(CompactUb::mask+128U<=CompactUb::matchWords);
static_assert(CompactUb::matchWords+512U<=CompactUb::readyBits);
static_assert(CompactUb::readyBits+32U<=CompactUb::control);
static_assert(CompactUb::control+u::smooth::kBf16PollBytes<=CompactUb::totals);
static_assert(CompactUb::totals+192U<=CompactUb::raw);
static_assert(CompactUb::raw+7680U<=CompactUb::fp32);
static_assert(CompactUb::fp32+14336U<=CompactUb::coeff);
static_assert(CompactUb::coeff+14336U<=CompactUb::work);
static_assert(CompactUb::work+14336U<=CompactUb::half);
static_assert(CompactUb::half+7168U<=CompactUb::q);
static_assert(CompactUb::q+2U*3584U<=CompactUb::reduceScalar);
static_assert(CompactUb::reduceScalar+32U<=CompactUb::scale);
static_assert(CompactUb::scale+2U*32U<=CompactUb::bytes);

struct SmoothCompactReceiverIo {
    AscendC::LocalTensor<uint8_t> w;
    AscendC::TPipe* pipe;
    DispatchContext& ctx;
    u::VectorEpoch& epoch;
    uint64_t recv;
    int32_t receipt[2];
    uint32_t active=0U,pendingOffset=CompactUb::pending,nextOffset=CompactUb::next;
    u::smooth::StageProfile* trace=nullptr;
    __aicore__ inline void Begin() {
        for(uint32_t i=0U;i<2U;++i)receipt[i]=pipe->AllocEventID<AscendC::HardEvent::MTE3_S>();
    }
    __aicore__ inline void Acquire(uint32_t slot) {
        const uint64_t begin=trace?trace->Clock():0U;
        if(active&(1U<<slot)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(receipt[slot]);
            active&=~(1U<<slot);u::Sync<AscendC::HardEvent::S_V>();
        }
        if(trace)trace->Elapsed(u::smooth::StageProfile::ReceiverReuseTicks,begin);
    }
    __aicore__ inline void Record(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(receipt[slot]);active|=1U<<slot;
    }
    __aicore__ inline void Finish() {
        for(uint32_t i=0U;i<2U;++i)Acquire(i);
        for(uint32_t i=0U;i<2U;++i)pipe->ReleaseEventID<AscendC::HardEvent::MTE3_S>(receipt[i]);
    }
    __aicore__ inline uint32_t TaskSlot(uint32_t i) {return w[CompactUb::tasks].ReinterpretCast<uint32_t>().GetValue(i);}
    __aicore__ inline void InitPending(uint32_t first,uint32_t count) {
        const auto p=w[pendingOffset].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<count;++i)p.SetValue(i,first+i);
    }
    __aicore__ inline uint32_t Pending(uint32_t i) {return w[pendingOffset].ReinterpretCast<uint32_t>().GetValue(i);}
    __aicore__ inline void Retain(uint32_t i,uint32_t task) {w[nextOffset].ReinterpretCast<uint32_t>().SetValue(i,task);}
    __aicore__ inline void SwapPending(){const uint32_t old=pendingOffset;pendingOffset=nextOffset;nextOffset=old;}
    __aicore__ inline u::smooth::CompactReady Check(const uint32_t* slots,uint32_t count) {
        const uint64_t begin=trace?trace->Clock():0U;
        u::Sync<AscendC::HardEvent::V_MTE2>();u::Sync<AscendC::HardEvent::S_MTE2>();
        for(uint32_t i=0U;i<count;++i) {
            AscendC::GlobalTensor<uint8_t> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(recv+uint64_t(slots[i])*8192U+480U),7712U);
            AscendC::DataCopyPad(w[CompactUb::flags+i*512U],gm,
                AscendC::DataCopyExtParams{16U,32U,480U,0U,0U},
                AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
        }
        u::Sync<AscendC::HardEvent::MTE2_V>();
        const auto mask=w[CompactUb::mask];
        const auto words=w[CompactUb::matchWords].ReinterpretCast<uint32_t>();
        u::MatchEpoch(mask,w[CompactUb::flags].ReinterpretCast<uint32_t>(),count*128U,UINT32_MAX,&epoch);
        u::receiver_plan::Barrier();
        AscendC::Cast(words,mask,AscendC::RoundMode::CAST_NONE,count*16U);u::receiver_plan::Barrier();
        AscendC::Compares(w[CompactUb::readyBits],words,uint32_t(255),AscendC::CMPMODE::EQ,count*16U);
        u::Sync<AscendC::HardEvent::V_S>();
        const auto bits=w[CompactUb::readyBits].ReinterpretCast<uint64_t>();
        const u::smooth::CompactReady ready{{bits.GetValue(0U),count>4U?bits.GetValue(1U):0U}};
        if(trace){trace->Elapsed(u::smooth::StageProfile::ProbeTicks,begin);
            trace->Add(u::smooth::StageProfile::ProbeCalls);trace->Add(u::smooth::StageProfile::ProbeTasks,count);
            for(uint32_t i=0U;i<count;++i)if(ready.Ready(i)){trace->First();break;}}
        return ready;
    }
    __aicore__ inline void Resident(uint32_t expert) {
        const uint64_t begin=trace?trace->Clock():0U;
        u::Sync<AscendC::HardEvent::V_MTE2>();
        ReadGm(uint64_t(ctx.input_scales)+uint64_t(ctx.view.rank*24U+expert)*14336U,w[CompactUb::coeff],14336U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        if(trace){trace->Elapsed(u::smooth::StageProfile::ResidentTicks,begin);trace->Add(u::smooth::StageProfile::ResidentLoads);}
    }
    __aicore__ inline void Load(uint32_t slot) {
        const uint64_t begin=trace?trace->Clock():0U;
        ReadBf16Compact(recv+uint64_t(slot)*8192U,w[CompactUb::raw]);
        if(trace){trace->Elapsed(u::smooth::StageProfile::ReceiverLoadTicks,begin);
            trace->Add(u::smooth::StageProfile::ReadyTasks);trace->Add(u::smooth::StageProfile::ReceiverInputBytes,7680U);}
    }
    __aicore__ inline void Output(uint32_t slot,uint32_t row) {
        using T=u::smooth::StageProfile;
        const uint64_t prepare=trace?trace->Clock():0U;
        const auto q=w[CompactUb::q+slot*3584U],scale=w[CompactUb::scale+slot*32U];
        u::smooth::PrepareToken(w[CompactUb::raw],w[CompactUb::fp32],3584U);
        if(trace)trace->Elapsed(T::PrepareTicks,prepare);
        const uint64_t quant=trace?trace->Clock():0U;
        const float value=u::smooth::Quantize(q,w[CompactUb::fp32],w[CompactUb::coeff],w[CompactUb::work],
            w[CompactUb::half],w[CompactUb::reduceScalar],3584U);
        if(trace)trace->Elapsed(T::QuantTicks,quant);
        const uint64_t issue=trace?trace->Clock():0U;
        scale.ReinterpretCast<float>().SetValue(0U,value);
        u::Sync<AscendC::HardEvent::V_MTE3>();u::Sync<AscendC::HardEvent::S_MTE3>();
        CopyOutGm(uint64_t(ctx.expand_x)+uint64_t(row)*3584U,q,3584U);
        CopyOutGm(uint64_t(ctx.dynamic_scales)+uint64_t(row)*4U,scale,4U);
        if(trace){trace->Elapsed(T::OutputIssueTicks,issue);trace->Add(T::OutputRows);trace->Add(T::ReceiverOutputBytes,3588U);}
    }
};
__aicore__ inline void RunSmoothCompactReceiver(DispatchContext& ctx,uint32_t core,
    const u::smooth::CompactBf16BankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,u::smooth::StageProfile* trace=nullptr) {
    using L=SmoothCompactReceiverUb;using T=u::smooth::StageProfile;
    const uint64_t local=uint64_t(ctx.view.local_ptr());
    if(trace)trace->Mark(T::CountsWaitBegin);
    WaitZeroCounts(local+mem.countRecv,w,w[L::control],epoch);
    if(trace)trace->Mark(T::CountsWaitEnd);
    u::SmallCountPrefix384(w,w[L::prefix]);u::Sync<AscendC::HardEvent::V_S>();
    if(trace)trace->Mark(T::PrefixEnd);
    const auto prefix=w[L::prefix].ReinterpretCast<uint32_t>();
    const uint32_t total=prefix.GetValue(383U);EP_DEVICE_ASSERT(total<=16U*mem.bs*8U);
    if(core==24U) {
        const auto totals=w[L::totals].ReinterpretCast<int64_t>();uint32_t previous=0U;
        for(uint32_t e=0U;e<24U;++e) {
            const uint32_t inclusive=prefix.GetValue(e*16U+15U);
            totals.SetValue(e,int64_t(inclusive-previous));previous=inclusive;
        }
        WriteGm(uint64_t(ctx.send_counts),w[L::prefix],1536U);
        WriteGm(uint64_t(ctx.expert_token_nums),w[L::totals],192U);
    }
    const u::ZeroReceiverRange range(total,core-24U);EP_DEVICE_ASSERT(range.tasks<=512U);
    u::SmallReceiveTasks384(w[L::prefix],w[L::tasks],range.begin,range.tasks,mem.bs);
    u::Sync<AscendC::HardEvent::V_S>();epoch.ReleaseInput();
    if(trace)trace->Mark(T::TasksEnd);
    SmoothCompactReceiverIo io{w,GetTPipePtr(),ctx,epoch,local+mem.recv};io.trace=trace;io.Begin();
    if(trace)trace->Mark(T::RecvBegin);
    u::smooth::ReceiveCompactExperts(io,range.begin,range.tasks,mem.bs);
    if(trace)trace->Mark(T::RecvEnd);
    io.Finish();
    if(trace)trace->Mark(T::RecvDrainEnd);
}
}
