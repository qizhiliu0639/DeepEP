// Copyright (c) 2026, Lu Lu
// TileXR local_sender_engine.h's shared-token, multi-slot issue/drain algorithm.
// IO owns MTE events and token codec; this engine never reuses a live slot.
#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_ENGINE_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_ENGINE_INLINE inline
#endif
namespace deep_ep::ubx {
struct LocalSendTask { uint32_t sourceToken, peer; uint64_t destinationOffset; };
// Tasks must be token-major. Acquire waits previous writes; LoadToken starts
// MTE2, WaitLoad publishes to MTE3. Record follows the last fanout write.
// Finish drains all writes and releases events before local->relay UB reuse.
template<uint32_t Slots, class IO>
DEEPEP_UBX_ENGINE_INLINE void RunLocalSender(IO& io, uint32_t count) {
    static_assert(Slots > 0 && Slots <= 8);
    uint32_t cursor = 0;
    while (cursor < count) {
        uint32_t first[Slots], end[Slots], n = 0;
        while (cursor < count && n < Slots) {
            const auto task = io.Task(cursor);
            first[n] = cursor;
            do { ++cursor; } while (cursor < count && io.Task(cursor).sourceToken == task.sourceToken);
            end[n] = cursor;
            io.Acquire(n);
            io.LoadToken(task.sourceToken, n);
            ++n;
        }
        for (uint32_t slot = 0; slot < n; ++slot) {
            io.WaitLoad(slot);
            for (uint32_t t = first[slot]; t < end[slot]; ++t) {
                const auto task = io.Task(t);
                io.IssueLocal(task.peer, task.destinationOffset, slot);
            }
            io.Record(slot);
        }
    }
    io.Finish();
}
} // namespace deep_ep::ubx
#undef DEEPEP_UBX_ENGINE_INLINE
