#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16::pair2_profile {
enum Field:uint32_t {
    Version,Entry,InitEnd,CreditEnd,SendBegin,MetadataTicks,MetadataReads,SelectedRows,
    PipeInitTicks,MemberIssueTicks,LocalIssueTicks,ClosIssueTicks,SendDrainTicks,SendEnd,
    RecvInitTicks,PartialMetadataTicks,OwnerPrefetchTicks,PartialBegin,PartialProbeTicks,
    PartialEmptyTicks,PartialReduceTicks,PartialTasks,PartialEnd,FinalBegin,FinalProbeTicks,
    FinalEmptyTicks,FinalReduceTicks,FinalTasks,FinalEnd,FinishTicks,StateTicks,End,
    FirstMemberReady,LastMemberReady,FirstFinalReady,LastFinalReady,MemberPackets,DirectPackets,
    MetadataRows,LocalReads,RemoteReads,WeightTasks,Rank,Core,Batch,Generation,FmCores,LocalRows,
    UbBytes,LoadIssueTicks,VectorIssueTicks,PackIssueTicks,OutputIssueTicks,ClearIssueTicks,
    ControlBegin,ControlEnd,ControlFrames,ControlPollTicks,ControlEmptyTicks,ControlPollCalls,
    ControlBodyTicks,ControlBodyReads,ForwardTicks,ForwardTasks
};
#ifdef DEEPEP_UBX_EP16_PAIR2_STRICT_PROFILE
struct Trace {
    uint64_t words[64]={};
    __aicore__ inline uint64_t Clock()const{return AscendC::GetSystemCycle();}
    __aicore__ inline void Mark(uint32_t i){words[i]=Clock();}
    __aicore__ inline void Add(uint32_t i,uint64_t begin){words[i]+=Clock()-begin;}
    __aicore__ inline void Count(uint32_t i,uint64_t n=1U){words[i]+=n;}
    __aicore__ inline void Interval(uint32_t total,uint32_t empty,uint64_t begin,bool ready){
        const uint64_t ticks=Clock()-begin;words[total]+=ticks;if(!ready)words[empty]+=ticks;
    }
    __aicore__ inline void Ready(bool partial){
        const uint64_t now=Clock();
        const uint32_t first=partial?FirstMemberReady:FirstFinalReady,last=partial?LastMemberReady:LastFinalReady;
        if(!words[first])words[first]=now;
        words[last]=now;
    }
    __aicore__ inline void Export(__gm__ uint8_t* dst,AscendC::LocalTensor<uint8_t> scratch){
        const auto out=scratch.ReinterpretCast<uint64_t>();
        for(uint32_t i=0;i<64U;++i)out.SetValue(i,words[i]);
        deep_ep::ubx_ep16::Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::GlobalTensor<uint8_t> gm;gm.SetGlobalBuffer(dst,512U);
        AscendC::DataCopy(gm,scratch,512U);
        deep_ep::ubx_ep16::Sync<AscendC::HardEvent::MTE3_S>();
    }
};
#define P2_CLOCK(ctx) ((ctx).trace->Clock())
#define P2_MARK(ctx,field) ((ctx).trace->Mark(::deep_ep::ubx_ep16::pair2_profile::field))
#define P2_ADD(ctx,field,begin) ((ctx).trace->Add(::deep_ep::ubx_ep16::pair2_profile::field,(begin)))
#define P2_COUNT(ctx,field,n) ((ctx).trace->Count(::deep_ep::ubx_ep16::pair2_profile::field,(n)))
#define P2_READY(ctx,partial) ((ctx).trace->Ready(partial))
#define P2_INTERVAL(ctx,total,empty,begin,ready) ((ctx).trace->Interval(::deep_ep::ubx_ep16::pair2_profile::total,::deep_ep::ubx_ep16::pair2_profile::empty,(begin),(ready)))
#else
#define P2_CLOCK(ctx) (uint64_t(0))
#define P2_MARK(ctx,field) ((void)0)
#define P2_ADD(ctx,field,begin) ((void)(begin))
#define P2_COUNT(ctx,field,n) ((void)0)
#define P2_READY(ctx,partial) ((void)0)
#define P2_INTERVAL(ctx,total,empty,begin,ready) ((void)(begin))
#endif
}

static_assert(deep_ep::ubx_ep16::pair2_profile::ControlBegin==54U && deep_ep::ubx_ep16::pair2_profile::ForwardTasks==63U);
