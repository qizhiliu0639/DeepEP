// Opt-in scalar-observed diagnostic intervals. No additional business-path fences.
#pragma once
#include <kernel_operator.h>

namespace deep_ep::ubx_combine_ep16 {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
constexpr uint32_t kProfileBytes = 1024U;
#else
constexpr uint32_t kProfileBytes = 0U;
#endif
// Absolute timestamps use GetSystemCycle. Accumulated intervals can overlap
// outstanding DMA/Vector work and must not be interpreted as pipe busy cycles.
enum ProfileWord : uint32_t {
    PSchema, PGeneration, PRank, PCore, PBs, PMode, PEntry, PPrepared,
    PCreditBegin, PCreditPollEnd, PCreditEnd, PSendBegin, PSendEnd, PFinalBegin,
    PFinalEnd, PTransitInitEnd, PTransitBegin, PFirstReady, PTransitEnd,
    PBarrierBegin, PBarrierSyncEnd, PBarrierEnd, PStateEnd, PExportBegin,
    PProbeTicks, PEmptyProbeTicks, PProbeCount, PEmptyProbeCount,
    PPackTicks, PSendTicks, PDrainTicks, PRawCount, PPartialCount,
    PTokenCount, PRowCount, PTokenBase = 64U, PWords = 128U, PRing = 64U
};
class CombineProfile {
public:
    __aicore__ static inline uint64_t Clock() {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        return AscendC::GetSystemCycle();
#else
        return 0U;
#endif
    }
    __aicore__ inline void Init(AscendC::LocalTensor<uint8_t> scratch, uint64_t entry) {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        words_ = scratch.ReinterpretCast<uint64_t>();
        for (uint32_t j=0; j<PWords; ++j) words_.SetValue(j, 0U);
        Set(PSchema, 1U); Set(PEntry, entry);
#endif
    }
    __aicore__ inline void Set(uint32_t word, uint64_t value) {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        words_.SetValue(word, value);
#endif
    }
    __aicore__ inline void Mark(uint32_t word) { Set(word, Clock()); }
    __aicore__ inline void Probe(uint64_t begin, uint32_t ready) {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        const uint64_t now=Clock(), ticks=now-begin;
        probeTicks_+=ticks; ++probeCount_;
        if (!ready) {emptyTicks_+=ticks; ++emptyCount_;}
        else if (!firstReady_) {firstReady_=now; Set(PFirstReady,now);}
#endif
    }
    // Eight owned tokens maximum (BS128 / 24 gives at most six).
    // [token+1,begin,raw-observed-ready,partial-observed-ready,end,raw-mask,pair-mask,0].
    __aicore__ inline void TokenBegin(uint32_t i, uint32_t t, uint32_t raw, uint32_t pair) {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        const uint32_t b=PTokenBase+i*8U;
        Set(b,t+1U); Set(b+1U,Clock()); Set(b+5U,raw); Set(b+6U,pair);
        if (!raw) Set(b+2U,Clock());
        rawObserved_=0U; partialObserved_=false;
#endif
    }
    __aicore__ inline void TokenReady(uint32_t i, uint32_t rawExpected, uint32_t ready, bool partial) {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        const uint64_t observed=Clock();
        const uint32_t before=rawObserved_; rawObserved_|=ready & rawExpected;
        if (before!=rawExpected && rawObserved_==rawExpected) Set(PTokenBase+i*8U+2U,observed);
        if (partial && !partialObserved_ && (ready & (1U<<8U))) {
            partialObserved_=true; Set(PTokenBase+i*8U+3U,observed);
        }
#endif
    }
    __aicore__ inline void TokenEnd(uint32_t i) {Mark(PTokenBase+i*8U+4U);}
    __aicore__ inline void Pack(uint64_t start) {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        packTicks_+=Clock()-start;
#endif
    }
    __aicore__ inline void Send(uint64_t start) {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        sendTicks_+=Clock()-start;
#endif
    }
    __aicore__ inline void Raw() {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        ++rawCount_;
#endif
    }
    __aicore__ inline void Partial() {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        ++partialCount_;
#endif
    }
    __aicore__ inline void Export(__gm__ uint8_t* output, uint32_t generation, uint32_t core) {
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
        Set(PProbeTicks,probeTicks_); Set(PEmptyProbeTicks,emptyTicks_);
        Set(PProbeCount,probeCount_); Set(PEmptyProbeCount,emptyCount_);
        Set(PPackTicks,packTicks_); Set(PSendTicks,sendTicks_);
        Set(PRawCount,rawCount_); Set(PPartialCount,partialCount_);
        Mark(PExportBegin);
        AscendC::GlobalTensor<uint64_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(output)+
            (uint64_t(generation % PRing)*56U+core)*PWords,PWords);
        // Business MTE3 is already drained; only diagnostic source publication.
        const auto event=GetTPipePtr()->AllocEventID<AscendC::HardEvent::S_MTE3>();
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(event);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(event);
        AscendC::DataCopy(gm,words_,PWords);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_MTE3>(event);
        const auto done=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_S>();
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(done);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(done);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_S>(done);
#endif
    }
private:
#ifdef DEEPEP_UBX_EP16_COMBINE_PROFILE
    AscendC::LocalTensor<uint64_t> words_;
    uint64_t probeTicks_=0U,emptyTicks_=0U,probeCount_=0U,emptyCount_=0U;
    uint64_t firstReady_=0U,packTicks_=0U,sendTicks_=0U,rawCount_=0U,partialCount_=0U;
    uint32_t rawObserved_=0U; bool partialObserved_=false;
#endif
};
} // namespace deep_ep::ubx_combine_ep16
