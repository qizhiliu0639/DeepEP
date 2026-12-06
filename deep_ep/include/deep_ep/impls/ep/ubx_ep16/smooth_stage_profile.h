#pragma once
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/layout/ep/diagnostics.hpp>
namespace deep_ep::ubx_ep16::smooth {
class StageProfile {
public:
    static constexpr uint64_t kTag=0x45503136534d31ULL;
    enum Point:uint32_t {Entry,EpochReady,RoleBegin,RouteLoaded,SourceSeeded,SlotsInitialized,
        SourceBegin,SourceEnd,RelayCountBegin,RelayCountEnd,RelayBegin,RelayEnd,SenderDrainEnd,
        ControlBegin,ControlEnd,CountsWaitBegin,CountsWaitEnd,PrefixEnd,TasksEnd,RecvBegin,
        FirstReady,RecvEnd,RecvDrainEnd,RoleEnd,EpochJoinBegin,EpochJoinEnd,BusinessEnd,PointCount};
    enum Stat:uint32_t {SourceStageTicks,SourceLoadWaitTicks,SourceIssueTicks,SourceReuseTicks,
        RelayMirrorWaitTicks,RelayLoadTicks,RelayIssueTicks,SenderDrainTicks,ProbeTicks,
        PrepareTicks,QuantTicks,OutputIssueTicks,ReceiverReuseTicks,ReceiverLoadTicks,ResidentTicks,
        SourceTokens,DirectCalls,FirstHopCalls,RelayTokens,RelayCalls,ProbeCalls,ProbeTasks,
        ReadyTasks,ResidentLoads,OutputRows,SourceInputBytes,SourceOutputBytes,RelayOutputBytes,
        ReceiverInputBytes,ReceiverOutputBytes,InitSlots,Reserved,StatCount};
    __aicore__ inline void Init(__gm__ uint8_t* address,uint32_t rank,uint32_t core,uint32_t bs) {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        record_=address?reinterpret_cast<__gm__ uint64_t*>(address)+core*::profile::kWordsPerCore:nullptr;
        rank_=rank;core_=core;bs_=bs;
#endif
    }
    __aicore__ inline uint64_t Clock() const {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        return record_?AscendC::GetSystemCycle():0U;
#else
        return 0U;
#endif
    }
    __aicore__ inline void Mark(Point point) {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        if(record_){points_[point]=Clock();valid_|=uint64_t(1)<<point;}
#endif
    }
    __aicore__ inline void First() {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        if(record_ && !(valid_&(uint64_t(1)<<FirstReady)))Mark(FirstReady);
#endif
    }
    __aicore__ inline void Add(Stat stat,uint64_t value=1U) {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        if(record_)totals_[stat]+=value;
#endif
    }
    __aicore__ inline void Elapsed(Stat stat,uint64_t begin) {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        if(record_)Add(stat,Clock()-begin);
#endif
    }
    __aicore__ inline void Finish() {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        if(!record_)return;
        for(uint32_t i=0U;i<128U;++i)record_[i]=0U;
        for(uint32_t i=0U;i<PointCount;++i)record_[i]=points_[i];
        for(uint32_t i=0U;i<StatCount;++i)record_[32U+i]=totals_[i];
        record_[96]=rank_;record_[97]=core_;record_[98]=16U;record_[99]=56U;
        record_[100]=bs_;record_[101]=1U;record_[102]=1U;record_[104]=1U;
        record_[105]=valid_;record_[106]=core_<24U?0U:core_<40U?1U:core_<46U?2U:3U;
        record_[127]=kTag;
        dcci_cachelines(reinterpret_cast<__gm__ uint8_t*>(record_),1023U);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
    }
private:
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    __gm__ uint64_t* record_=nullptr;
    uint64_t points_[PointCount]{},totals_[StatCount]{},valid_=0U;
    uint32_t rank_=0U,core_=0U,bs_=0U;
#endif
};
static_assert(StageProfile::PointCount==27U && StageProfile::StatCount==32U,"EP16SM1 field layout");
static_assert(::profile::kWordsPerCore>=128U,"EP16SM1 reference record capacity");
}
