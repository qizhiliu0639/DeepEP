// Optional scalar-observed wall intervals; these are not individual pipe busy cycles.
#pragma once
#include <cstdint>
namespace deep_ep::ubx_combine_ep16::group4 {
enum ProfileField : uint32_t {
    Schema,Generation,Rank,Core,Bs,Role,Entry,Prepared,RoleBegin,RoleEnd,StateEnd,ExportBegin,
    CreditTicks,MetadataTicks,PipeInitTicks,InputWaitTicks,PackTicks,SlotWaitTicks,SendDrainTicks,
    ProbeTicks,EmptyProbeTicks,ReadRawTicks,VectorTicks,PartialTicks,ClearTicks,
    FirstReady,LastReady,FirstSend,LastSend,Tasks,Packets,Probes,EmptyProbes,RawPackets,Partials,PlanTicks,
    ProfileFields=64U,ProfileRing=64U
};
class GroupProfile {
public:
    __aicore__ static inline uint64_t Clock(){
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
        return AscendC::GetSystemCycle();
#else
        return 0U;
#endif
    }
    __aicore__ inline void Init(AscendC::LocalTensor<uint8_t> w,uint64_t entry){
        (void)w;(void)entry;
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
        data_=w.ReinterpretCast<uint64_t>();
        for(uint32_t i=0U;i<ProfileFields;++i)data_.SetValue(i,0U);
        Set(Schema,1U);Set(Entry,entry);
#endif
    }
    __aicore__ inline void Set(uint32_t field,uint64_t value){
        (void)field;(void)value;
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
        data_.SetValue(field,value);
#endif
    }
    __aicore__ inline void Add(uint32_t field,uint64_t value){
        (void)field;(void)value;
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
        data_.SetValue(field,data_.GetValue(field)+value);
#endif
    }
    __aicore__ inline void Mark(uint32_t field){Set(field,Clock());}
    __aicore__ inline void Ready(uint64_t begin,bool ready){
        (void)begin;(void)ready;
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
        const auto now=Clock();Add(ProbeTicks,now-begin);Add(Probes,1U);
        if(ready){Set(LastReady,now);if(!data_.GetValue(FirstReady))Set(FirstReady,now);}
        else{Add(EmptyProbeTicks,now-begin);Add(EmptyProbes,1U);}
#endif
    }
    __aicore__ inline void Send(){
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
        const auto now=Clock();if(!data_.GetValue(FirstSend))Set(FirstSend,now);Set(LastSend,now);Add(Packets,1U);
#endif
    }
private:
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
    AscendC::LocalTensor<uint64_t> data_;
#endif
};
} // namespace deep_ep::ubx_combine_ep16::group4
