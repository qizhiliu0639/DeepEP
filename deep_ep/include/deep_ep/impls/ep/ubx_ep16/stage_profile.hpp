// EP16诊断：保留接收计数/包络，独立v3 tag记录source-first时序。
// Diagnostic EP16 boundaries and receiver counters in the existing reference record.
#pragma once
#include <deep_ep/comm/device_profile.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sender_profile.h>
#include <deep_ep/impls/ep/ubx_ep16/receiver_counters.hpp>
#ifdef DEEPEP_LL_REFERENCE_PROFILE
namespace deep_ep::ubx_ep16 {
constexpr uint64_t kSourceFirstCountsTag=0x45503136524333ULL;
constexpr uint64_t kSourceFirstTimedTag=0x45503136525433ULL;
struct StageTrace {
    ::profile::DeviceProfile* sink;
    uint64_t* ticks;
    uint64_t* traffic;
    bool sender;
    ReceiverCounters* receiver=nullptr;
    ReceiverEnvelopes* envelopes=nullptr;
    // Four sender-only points use reserved words40..43, within Finish's0..127 publication.
    uint64_t* scheduleTicks=nullptr;
    __aicore__ inline bool ReceiverEnabled() const {
        return sink && sink->Enabled() && !sender && envelopes;
    }
    __aicore__ inline uint64_t EnvelopeBegin() const {
        if constexpr(kReceiverTimed) { if(ReceiverEnabled()) return sink->Clock(); }
        return 0U;
    }
    __aicore__ inline uint64_t EnvelopeEnd(uint64_t begin) const {
        if constexpr(kReceiverTimed) { if(ReceiverEnabled()) return sink->Clock()-begin; }
        return 0U;
    }
    __aicore__ inline void ReceiverFlag(uint32_t count,uint64_t elapsed) const {
        if(ReceiverEnabled()) envelopes->Flag(count,ticks[17U]!=0U,elapsed);
    }
    __aicore__ inline void ReceiverAcquire(bool pending,uint64_t elapsed) const {
        if(ReceiverEnabled()) envelopes->Acquire(pending,elapsed);
    }
    __aicore__ inline void ReceiverWaitLoad(uint64_t elapsed) const {
        if(ReceiverEnabled()) envelopes->WaitLoad(elapsed);
    }
    __aicore__ inline void ReceiverSubmit(uint64_t elapsed) const {
        if(ReceiverEnabled()) envelopes->Output(elapsed);
    }
    __aicore__ inline void ReceiverLoad() const {
        if(sink && sink->Enabled() && !sender && receiver) ++receiver->values[RcPayloadLoads];
    }
    __aicore__ inline void ReceiverOutput(uint32_t count) const {
        if(sink && sink->Enabled() && !sender && receiver) receiver->Output(count);
    }
    template<class Event>
    __aicore__ inline void Mark(Event event,uint32_t token=0U,uint32_t count=0U,uint32_t=0U) const {
        if (!sink || !sink->Enabled()) return;
        if(!sender && receiver) {
            switch(uint32_t(event)) {
                case profile::PlanEnd: receiver->values[RcTasks]+=token; break;
                case profile::ReceiverPayloadsIssued: receiver->values[RcIssued]+=token; break;
                case profile::LocalIssueBegin: ++receiver->values[RcReadyChunks]; break;
                case profile::P0ReceiverPass: receiver->Pass(); break;
                case profile::P0ReceiverScan: receiver->Scan(token,count); break;
                default: break;
            }
        }
        if(sender && scheduleTicks) {
            uint32_t scheduleSlot=4U;
            switch(uint32_t(event)) {
                case profile::SourceFirstIssueBegin: scheduleSlot=0U; break;
                case profile::SourceFirstIssueEnd: scheduleSlot=1U; break;
                case profile::SourceFirstRelayComputeBegin: scheduleSlot=2U; break;
                case profile::SourceFirstRelayComputeEnd: scheduleSlot=3U; break;
                default: break;
            }
            if(scheduleSlot<4U) scheduleTicks[scheduleSlot]=sink->Clock();
        }
        uint32_t slot=32U;
        switch(uint32_t(event)) {
            case profile::P0RunBegin: slot=0U; break;
            case profile::P0EpochLoadSubmitted: slot=1U; break;
            case profile::LocalRoutePublishBegin: slot=2U; break;
            case profile::LocalRoutePublishEnd: slot=3U; break;
            case profile::LocalRouteReceiveBegin: slot=4U; break;
            case profile::LocalRouteReceiveEnd: slot=5U; break;
            case profile::LocalPlanBegin: slot=6U; break;
            case profile::LocalPlanEnd: slot=7U; break;
            case profile::PlanBegin: slot=sender?8U:12U; break;
            case profile::PlanEnd: slot=sender?9U:13U; break;
            case profile::LocalSenderDrainBegin: slot=10U; break;
            case profile::LocalSenderDrainEnd: slot=11U; break;
            case profile::P0LlCountsBegin: slot=14U; break;
            case profile::P0LlCountsEnd: slot=15U; break;
            case profile::WatchBegin: if(!sender) slot=16U; break;
            case profile::ReceiverFirstDataReady: slot=17U; break;
            case profile::WatchEnd: if(!sender) slot=18U; break;
            case profile::ReceiverDrainBegin: slot=19U; break;
            case profile::ReceiverDrainEnd: slot=20U; break;
            case profile::P0EpochJoinBegin: slot=21U; break;
            case profile::P0EpochJoinEnd: slot=22U; break;
            case profile::P0RunEnd: slot=23U; break;
            case profile::P0RouteWaitBegin: slot=24U; break;
            case profile::P0RouteWaitEnd: slot=25U; break;
            case profile::P0FirstHopBegin: slot=26U; break;
            case profile::P0FirstHopEnd: slot=27U; break;
            case profile::P0DirectBegin: slot=28U; break;
            case profile::P0DirectEnd: slot=29U; break;
            case profile::P0RelayBegin: slot=30U; break;
            case profile::P0RelayEnd: slot=31U; break;
            default: break;
        }
        // First-ready is observed once; other selected events occur once per core.
        // Per-token issue events deliberately do not read the clock.
        if (slot<32U && (slot!=17U || !ticks[slot])) ticks[slot]=sink->Clock();
    }
    __aicore__ inline void Traffic(uint32_t direction,uint64_t bytes) const {
        if (!sink || !sink->Enabled()) return;
        ++traffic[direction*2U];
        traffic[direction*2U+1U]+=bytes;
    }
    __aicore__ inline void Export() const {
        if (!sink || !sink->Enabled()) return;
        const uint64_t tag=envelopes?
            (kReceiverTimed?kReceiverEnvelopeTimedTag:kReceiverEnvelopeCountsTag):kReceiverCountersTag;
        sink->Detail(63U,scheduleTicks?
            (kReceiverTimed?kSourceFirstTimedTag:kSourceFirstCountsTag):tag);
        if(scheduleTicks) for(uint32_t i=0U;i<4U;++i)
            sink->Detail(40U+i,scheduleTicks[i]);
        if(envelopes) for(uint32_t i=0U;i<ReCounterCount;++i)
            sink->Detail(kReceiverEnvelopeFirstWord+i,envelopes->values[i]);
        for(uint32_t i=0U;i<RcCounterCount;++i)
            sink->Detail(kReceiverCounterFirstWord+i,receiver?receiver->values[i]:0U);
        for(uint32_t i=0U;i<4U;++i) sink->Detail(4U+i,traffic[i]);
        for(uint32_t i=0U;i<32U;++i) sink->Detail(96U+i,ticks[i]);
        // DeviceProfile::Finish publishes words0..127, including this extension.
    }
};
}
#else
namespace deep_ep::ubx_ep16 { using StageTrace=NoSenderProfile; }
#endif
