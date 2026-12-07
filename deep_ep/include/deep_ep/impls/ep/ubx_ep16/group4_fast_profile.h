#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16::group4_profile {
enum Field:uint32_t {
    Version,Entry,InitEnd,CreditEnd,SendBegin,MetadataTicks,MetadataReads,SelectedRows,
    PipeInitTicks,MemberIssueTicks,LocalIssueTicks,ClosIssueTicks,SendDrainTicks,SendEnd,
    RecvInitTicks,PartialMetadataTicks,OwnerPrefetchTicks,PartialBegin,PartialProbeTicks,
    PartialEmptyTicks,PartialReduceTicks,PartialTasks,PartialEnd,FinalBegin,FinalProbeTicks,
    FinalEmptyTicks,FinalReduceTicks,FinalTasks,FinalEnd,FinishTicks,StateTicks,End,
    FirstMemberReady,LastMemberReady,FirstFinalReady,LastFinalReady,MemberPackets,DirectPackets,
    MetadataRows,LocalReads,RemoteReads,WeightTasks,Rank,Core,Batch,Generation,FmCores,LocalRows,
    UbBytes,LoadIssueTicks,VectorIssueTicks,PackIssueTicks,OutputIssueTicks,ClearIssueTicks
};
#ifdef DEEPEP_UBX_EP16_GROUP4_FAST_PROFILE
struct Trace {
    uint64_t words[64]={};
    __aicore__ inline uint64_t Clock()const{return AscendC::GetSystemCycle();}
    __aicore__ inline void Mark(uint32_t i){words[i]=Clock();}
    __aicore__ inline void Add(uint32_t i,uint64_t begin){words[i]+=Clock()-begin;}
    __aicore__ inline void Count(uint32_t i,uint64_t n=1U){words[i]+=n;}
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
#define G4_CLOCK(ctx) ((ctx).trace->Clock())
#define G4_MARK(ctx,field) ((ctx).trace->Mark(::deep_ep::ubx_ep16::group4_profile::field))
#define G4_ADD(ctx,field,begin) ((ctx).trace->Add(::deep_ep::ubx_ep16::group4_profile::field,(begin)))
#define G4_COUNT(ctx,field,n) ((ctx).trace->Count(::deep_ep::ubx_ep16::group4_profile::field,(n)))
#define G4_READY(ctx,partial) ((ctx).trace->Ready(partial))
#else
#define G4_CLOCK(ctx) (uint64_t(0))
#define G4_MARK(ctx,field) ((void)0)
#define G4_ADD(ctx,field,begin) ((void)(begin))
#define G4_COUNT(ctx,field,n) ((void)0)
#define G4_READY(ctx,partial) ((void)0)
#endif
}
