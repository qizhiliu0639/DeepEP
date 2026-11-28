// Copyright (c) 2026, Lu Lu
// Independent relay readiness and multi-slot forwarding from TileXR RunRelay.
// Tasks group every local expert delivery of one source token, loading it once.
#pragma once
#include <deep_ep/impls/ep/ubx/local_sender.hpp>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_RELAY_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_RELAY_INLINE inline
#endif
namespace deep_ep::ubx {
struct RelayTask {
    uint32_t sourceRank, sourceToken, firstDelivery, deliveryCount;
};
// Caller initializes pending[i]=i. The compact pending list excludes issued
// work; Ready must compare ALL packet fragments against this exact epoch.
// LoadRemote starts MTE2, Record protects the slot through its final MTE3.
template<uint32_t Slots, class IO, class Indices>
DEEPEP_UBX_RELAY_INLINE void RunRelay(IO& io, uint32_t count, uint32_t epoch,
                                     Indices pending, Indices next) {
    static_assert(Slots > 0 && Slots <= 8);
    uint32_t remaining = count, sequence = 0;
    for (uint32_t i = 0; i < count; ++i) pending[i] = i;
    while (remaining) {
        uint32_t waiting = 0;
        for (uint32_t i = 0; i < remaining; ++i) {
            const auto task = io.Task(pending[i]);
            if (!io.Ready(task, epoch)) { next[waiting++] = pending[i]; continue; }
            const uint32_t slot = sequence++ % Slots;
            io.Acquire(slot);
            io.LoadRemote(task, slot);
            io.WaitLoad(slot);
            for (uint32_t d = 0; d < task.deliveryCount; ++d) {
                const auto target = io.Delivery(task, d);
                io.IssueLocal(target.peer, target.destinationOffset, slot);
            }
            io.Record(slot);
        }
        remaining = waiting;
        auto old = pending; pending = next; next = old;
    }
    io.Finish();
}
} // namespace deep_ep::ubx
#undef DEEPEP_UBX_RELAY_INLINE
