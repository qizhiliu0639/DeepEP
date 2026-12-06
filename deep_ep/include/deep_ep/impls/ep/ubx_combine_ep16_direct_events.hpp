// Optional fixed IDs for the audited BS32 Direct call path. No hardware edge is removed.
#pragma once
#include <deep_ep/common/exception.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>
namespace deep_ep::ubx_combine_ep16::direct::sync {
template<AscendC::HardEvent Event>
__aicore__ inline int32_t Allocate(uint32_t slot){
    if constexpr(kFixedEvents){EP_DEVICE_ASSERT(slot<8U);return int32_t(slot);}
    else{(void)slot;return static_cast<int32_t>(GetTPipePtr()->AllocEventID<Event>());}
}
template<AscendC::HardEvent Event>
__aicore__ inline void Release(int32_t id){
    if constexpr(!kFixedEvents)GetTPipePtr()->ReleaseEventID<Event>(id);
    else (void)id;
}
template<AscendC::HardEvent Event>
__aicore__ inline void Sync(){
    if constexpr(kFixedEvents){
        // Input IDs0..5, probe6; output IDs0..1. Send's full eight-ID wire
        // pools never invoke a same-type transient sync while those IDs live.
        AscendC::SetFlag<Event>(7);AscendC::WaitFlag<Event>(7);
    }else deep_ep::ubx_ep16::Sync<Event>();
}
} // namespace deep_ep::ubx_combine_ep16::direct::sync
