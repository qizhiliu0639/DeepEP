// Copyright (c) 2026, Lu Lu
#pragma once
// Route publication and epoch handshakes for the independent UBX bank layout.
// Adapted from TileXR route_sync.h/vector_epoch.h: exact epoch equality keeps
// stale flags from satisfying a new invocation. IO owns MTE/SHMEM ordering.
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_SYNC_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_SYNC_INLINE inline
#endif
namespace deep_ep::ubx {
// Epoch zero denotes initialized memory. Caller starts at one and rebuilds the
// Session before uint32 wrap; it must not publish epoch zero as a valid round.
struct BankEpoch {
    static constexpr DEEPEP_UBX_SYNC_INLINE uint32_t Bank(uint32_t epoch) { return (epoch - 1U) & 1U; }
    static constexpr DEEPEP_UBX_SYNC_INLINE uint32_t Previous(uint32_t epoch) { return epoch > 2U ? epoch - 2U : 0U; }

    // Called by each sender for its owned peers before writing their bank.
    // ReadConsumed(peer) reads this rank's local consumer-owned ack slot.
    // Acks are in the selected bank: completion of e+1 cannot overwrite e.
    template<uint32_t EP, class IO>
    DEEPEP_UBX_SYNC_INLINE static void WaitReusable(IO& io, uint32_t epoch,
                                                   uint32_t worker, uint32_t workers) {
        const uint32_t previous = Previous(epoch);
        if (!previous) return;
        for (uint32_t peer = worker; peer < EP; peer += workers)
            while (io.ReadConsumed(peer) < previous) io.Progress();
    }

    // All roles call CoreDone after their final async transfers/reads retire.
    // FinishRank runs on a leader only; it is a local round-end join, never a
    // route-ready or count-ready global barrier in the data path.
    template<class IO>
    DEEPEP_UBX_SYNC_INLINE static void CoreDone(IO& io, uint32_t core, uint32_t epoch) {
        io.Drain();
        io.PublishCoreDone(core, epoch);
    }
    template<uint32_t EP, class IO>
    DEEPEP_UBX_SYNC_INLINE static void FinishRank(IO& io, uint32_t consumerRank,
                                                uint32_t cores, uint32_t epoch) {
        for (uint32_t core = 0; core < cores; ++core)
            while (io.ReadCoreDone(core) != epoch) io.Progress();
        for (uint32_t source = 0; source < EP; ++source)
            io.PublishConsumed(source, consumerRank, epoch);
        // Ack TX staging must not be reused by the following invocation.
        io.Drain();
    }
};

template<uint32_t EP, uint32_t MaxBS, uint32_t TopK>
struct RouteExchange {
    static_assert(EP == 32 && MaxBS > 0 && TopK > 0);
    static constexpr uint64_t RouteBytes = uint64_t(MaxBS) * TopK * 4U;

    // PublishRoute must transfer B*K int32 values plus actual B and commit the
    // epoch only after the whole body is visible (fragment flags or ordered
    // payload/ready writes). No CountRecv exchange is involved.
    template<class IO>
    DEEPEP_UBX_SYNC_INLINE static void Publish(IO& io, uint32_t rank, uint32_t bs,
                                             uint32_t epoch, uint32_t worker, uint32_t workers) {
        for (uint32_t peer = worker; peer < EP; peer += workers)
            io.PublishRoute(peer, rank, bs, epoch);
    }
    template<class IO>
    DEEPEP_UBX_SYNC_INLINE static bool TryAcquire(IO& io, uint32_t source,
                                                uint32_t epoch, uint32_t& bs) {
        if (io.RouteEpoch(source) != epoch) return false;
        bs = io.RouteBatchSize(source);
        return true;
    }
    template<class IO>
    DEEPEP_UBX_SYNC_INLINE static uint32_t Acquire(IO& io, uint32_t source, uint32_t epoch) {
        uint32_t bs = 0;
        while (!TryAcquire(io, source, epoch, bs)) io.Progress();
        return bs;
    }
};
} // namespace deep_ep::ubx
#undef DEEPEP_UBX_SYNC_INLINE
