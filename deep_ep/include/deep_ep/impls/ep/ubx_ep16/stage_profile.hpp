// Diagnostic-only EP16 boundaries in the existing reference-profile record.
#pragma once
#include <deep_ep/comm/device_profile.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sender_profile.h>
#ifdef DEEPEP_LL_REFERENCE_PROFILE
namespace deep_ep::ubx_ep16 {
struct StageTrace {
    ::profile::DeviceProfile* sink;
    uint64_t* ticks;
    uint64_t* traffic;
    bool sender;
    template<class Event>
    __aicore__ inline void Mark(Event event,uint32_t=0U,uint32_t=0U,uint32_t=0U) const {
        if (!sink || !sink->Enabled()) return;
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
        sink->Detail(63U,0x455031365030ULL);
        for(uint32_t i=0U;i<4U;++i) sink->Detail(4U+i,traffic[i]);
        for(uint32_t i=0U;i<32U;++i) sink->Detail(96U+i,ticks[i]);
        // DeviceProfile::Finish publishes words0..127, including this extension.
    }
};
}
#else
namespace deep_ep::ubx_ep16 { using StageTrace=NoSenderProfile; }
#endif
