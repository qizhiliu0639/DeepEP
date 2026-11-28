// Copyright (c) 2026, Lu Lu
// TileXR receiver pending compaction and rotating output groups. Product IO
// splits payload/scales/identity into independent tensors at their dense rows.
#pragma once
#include <deep_ep/impls/ep/ubx/planning/tasks.hpp>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_RECV_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_RECV_INLINE inline
#endif
namespace deep_ep::ubx {
// pending/next are disjoint task-count-sized lists. IO.Ready compares all
// fragment flags against epoch, never treats a historic nonzero flag as ready.
// AcquireGroup waits the previous batch using ALL slots of that group, even
// when the previous batch was short. CopyoutBatch starts the output writes;
// RecordGroup records completion after its last tensor write. Finish drains.
template<uint32_t Slots, uint32_t Batch, class IO, class Indices>
DEEPEP_UBX_RECV_INLINE void RunReceiver(IO& io, uint32_t count, uint32_t epoch,
                                        Indices pending, Indices next) {
    static_assert(Batch > 0 && Batch <= 4 && Slots >= Batch && Slots <= 16);
    constexpr uint32_t groups = (Slots + Batch - 1) / Batch;
    uint32_t remaining = count, sequence = 0;
    for (uint32_t i = 0; i < count; ++i) pending[i] = i;
    while (remaining) {
        uint32_t waiting = 0, ready[Batch], n = 0;
        for (uint32_t i = 0; i < remaining; ++i) {
            const uint32_t index = pending[i];
            if (!io.Ready(io.Task(index), epoch)) { next[waiting++] = index; continue; }
            ready[n++] = index;
            const uint32_t available = Slots - (sequence % groups) * Batch;
            const uint32_t capacity = available < Batch ? available : Batch;
            if (n != capacity && i + 1 != remaining) continue;
            const uint32_t group = sequence++ % groups;
            io.AcquireGroup(group);
            for (uint32_t b = 0; b < n; ++b) io.Load(io.Task(ready[b]), group * Batch + b);
            for (uint32_t b = 0; b < n; ++b) io.WaitLoad(group * Batch + b);
            io.CopyoutBatch(ready, group * Batch, n);
            io.RecordGroup(group);
            n = 0;
        }
        // A ready short batch may precede a final not-ready task.
        if (n) {
            const uint32_t group = sequence++ % groups;
            io.AcquireGroup(group);
            for (uint32_t b = 0; b < n; ++b) io.Load(io.Task(ready[b]), group * Batch + b);
            for (uint32_t b = 0; b < n; ++b) io.WaitLoad(group * Batch + b);
            io.CopyoutBatch(ready, group * Batch, n);
            io.RecordGroup(group);
        }
        remaining = waiting;
        auto old = pending; pending = next; next = old;
    }
    io.Finish();
}
} // namespace deep_ep::ubx
#undef DEEPEP_UBX_RECV_INLINE
