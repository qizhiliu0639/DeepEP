// Host + device layout, traffic model, and QP ownership for EP16 URMA vs MTE
// topology microbenchmarks (T0 FM, T1 Clos 4/8/12/16, T2 4x4 Combine, T3 8x2 Combine).
#pragma once

#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define UBX_URMA_BENCH_INLINE __aicore__ inline
#else
#define UBX_URMA_BENCH_INLINE inline
#endif

namespace deep_ep::ubx_ep16_urma_bench {

constexpr uint32_t kWorld = 16U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kHidden = 3584U;
constexpr uint32_t kRowBytes = kHidden * 2U;  // BF16 = 7168 B (no 32B flag overhead in URMA)
constexpr uint32_t kMaxBs = 512U;
constexpr uint32_t kMaxChunks = 16U;
constexpr uint32_t kMaxFanoutChunks = 1024U;
constexpr uint32_t kMaxQpsPerPeer = 2U;
constexpr uint32_t kSignalStride = 128U;  // Cache-line isolated 128B per signal slot

enum class BenchMode : uint32_t {
    FmSingle = 0U,             // T0a: rank -> rank^2 (1 FM link)
    FmAll3 = 1U,               // T0b: rank -> rank^1, rank^2, rank^3 (3 FM links parallel)
    Clos4 = 2U,                // T1a: {0,4,8,12} -> 3 same-plane Clos peers (no shared Clos port)
    Clos8SamePlane = 3U,       // T1b: {0,1,4,5,8,9,12,13} -> 6 same-plane Clos peers (shared {0,1} port)
    Clos8CrossPlane = 4U,      // T1c: {0..7} -> 4 Clos peers in opposite 4P group (2 same + 2 cross)
    Clos12 = 5U,               // T1d: {0..11} -> 8 Clos peers in other two 4P groups (4 same + 4 cross)
    Clos16SamePlane = 6U,      // T1e: {0..15} -> 6 same-plane Clos peers
    Clos16CrossPlane = 7U,     // T1f: {0..15} -> 6 cross-plane Clos peers
    Clos16AllConcurrent = 8U,  // T1g: {0..15} -> 12 Clos peers concurrently (12-to-1 incast)
    Clos16AllStaggered = 9U,   // T1h: {0..15} -> 12 Clos peers in 1-to-1 (gStep,tStep) bijection waves
    Combine4x4 = 10U,          // T2:  2-hop chunk-pipelined 4x4 Combine (FM 3-link -> Clos 12-peer)
    Combine8x2 = 11U,          // T3:  2-hop chunk-pipelined 8x2 A/B-plane Combine (FM xor2 -> Clos 6-peer)
    AllToAll4 = 12U,
    AllToAll8 = 13U,
    AllToAll12 = 14U,
    AllToAll16 = 15U,
    Fanout1 = 16U,
    Fanout2 = 17U,
    Fanout3 = 18U,
    Fanout4 = 19U,
};

constexpr uint32_t kNumModes = 20U;

enum class BenchTransport : uint32_t {
    Urma = 0U,
    Mte = 1U,
};

// SDK SQ/CQ state may be shared across peers at one physical QP index.
// Logical lanes partition traffic/signals; physical QPs are exclusively core-owned.
UBX_URMA_BENCH_INLINE constexpr uint32_t PhysicalQp(uint32_t ownerCore){return ownerCore;}
UBX_URMA_BENCH_INLINE constexpr uint8_t PatternByte(uint32_t seed,uint32_t sender,uint32_t offset){
    uint32_t x=offset^(seed*0x9e3779b9U)^((sender+1U)*0x85ebca6bU);
    x^=x>>16U;x*=0x7feb352dU;x^=x>>15U;x*=0x846ca68bU;x^=x>>16U;
    return uint8_t(x);
}

UBX_URMA_BENCH_INLINE constexpr uint32_t AlignUp32(uint32_t bytes) {
    return (bytes + 31U) & ~31U;
}

UBX_URMA_BENCH_INLINE constexpr bool SameGroup(uint32_t a, uint32_t b) {
    return (a >> 2U) == (b >> 2U);
}

UBX_URMA_BENCH_INLINE constexpr bool SamePlane(uint32_t a, uint32_t b) {
    return ((a ^ b) & 2U) == 0U;
}

// 1-to-1 Clos bijection across all 16 ranks for step = gStep*4 + tStep (0..11).
UBX_URMA_BENCH_INLINE constexpr uint32_t ClosStaggerTarget(uint32_t rank, uint32_t step) {
    const uint32_t gStep = step >> 2U;
    const uint32_t tStep = step & 3U;
    return ((((rank >> 2U) + 1U + gStep) & 3U) << 2U) | ((rank + tStep) & 3U);
}

// Exact inverse of ClosStaggerTarget: which rank sends to `rank` at wave `step`.
UBX_URMA_BENCH_INLINE constexpr uint32_t ClosStaggerSource(uint32_t rank, uint32_t step) {
    const uint32_t gStep = step >> 2U;
    const uint32_t tStep = step & 3U;
    return ((((rank >> 2U) + 3U - gStep) & 3U) << 2U) | ((rank + 4U - tStep) & 3U);
}

UBX_URMA_BENCH_INLINE constexpr bool IsFanout(BenchMode mode) {
    return uint32_t(mode) >= uint32_t(BenchMode::Fanout1) && uint32_t(mode) <= uint32_t(BenchMode::Fanout4);
}
UBX_URMA_BENCH_INLINE constexpr uint32_t FanoutLanes(BenchMode mode) {
    return IsFanout(mode) ? uint32_t(mode) - uint32_t(BenchMode::Fanout1) + 1U : 0U;
}

UBX_URMA_BENCH_INLINE constexpr bool RankActive(BenchMode mode, uint32_t rank) {
    if (rank >= kWorld) return false;
    if (IsFanout(mode)) return rank == 0U || (rank >= 4U && (rank & 3U) < FanoutLanes(mode));
    switch (mode) {
        case BenchMode::AllToAll4:
            return rank < 4U;
        case BenchMode::AllToAll8:
            return rank < 8U;
        case BenchMode::AllToAll12:
            return rank < 12U;
        case BenchMode::AllToAll16:
            return true;
        case BenchMode::Clos4:
            return (rank & 3U) == 0U;  // {0, 4, 8, 12}
        case BenchMode::Clos8SamePlane:
            return (rank & 2U) == 0U;  // {0, 1, 4, 5, 8, 9, 12, 13} (Plane A)
        case BenchMode::Clos8CrossPlane:
            return rank < 8U;          // {0..7}
        case BenchMode::Clos12:
            return rank < 12U;         // {0..11}
        default:
            return true;
    }
}

struct PeerList {
    uint32_t count = 0U;
    uint32_t peers[15] = {};
};

// Hop-1 (or single-hop) peers sent by `rank`.
UBX_URMA_BENCH_INLINE constexpr PeerList PrimaryPeers(BenchMode mode, uint32_t rank) {
    PeerList list{};
    if (!RankActive(mode, rank)) return list;
    if (IsFanout(mode)) {
        if (rank == 0U)
            for (uint32_t group = 1U; group < 4U; ++group)
                for (uint32_t lane = 0U; lane < FanoutLanes(mode); ++lane)
                    list.peers[list.count++] = group * 4U + lane;
        return list;
    }
    switch (mode) {
        case BenchMode::Fanout1:
        case BenchMode::Fanout2:
        case BenchMode::Fanout3:
        case BenchMode::Fanout4:
            return list;
        case BenchMode::AllToAll4:
        case BenchMode::AllToAll8:
        case BenchMode::AllToAll12:
        case BenchMode::AllToAll16: {
            const uint32_t n = mode == BenchMode::AllToAll4 ? 4U :
                               mode == BenchMode::AllToAll8 ? 8U :
                               mode == BenchMode::AllToAll12 ? 12U : 16U;
            for (uint32_t peer = 0U; peer < n; ++peer)
                if (peer != rank) list.peers[list.count++] = peer;
            return list;
        }
        case BenchMode::FmSingle:
            list.peers[list.count++] = rank ^ 2U;
            return list;
        case BenchMode::FmAll3:
        case BenchMode::Combine4x4:
        case BenchMode::Combine8x2:
            // Stable order: xor2 first (critical link in 8x2), then xor1, xor3.
            list.peers[list.count++] = rank ^ 2U;
            list.peers[list.count++] = rank ^ 1U;
            list.peers[list.count++] = rank ^ 3U;
            return list;
        case BenchMode::Clos4:
            for (uint32_t g = 1U; g < 4U; ++g)
                list.peers[list.count++] = (((rank >> 2U) + g) & 3U) << 2U;
            return list;
        case BenchMode::Clos8SamePlane:
            for (uint32_t step = 0U; step < 12U; ++step) {
                const uint32_t p = ClosStaggerTarget(rank, step);
                if (SamePlane(rank, p)) list.peers[list.count++] = p;
            }
            return list;
        case BenchMode::Clos8CrossPlane: {
            const uint32_t otherGroup = (rank < 4U) ? 4U : 0U;
            for (uint32_t lane = 0U; lane < 4U; ++lane)
                list.peers[list.count++] = otherGroup | ((rank + lane) & 3U);
            return list;
        }
        case BenchMode::Clos12:
            for (uint32_t g = 1U; g <= 2U; ++g) {
                const uint32_t dstGroup = ((rank >> 2U) + g) % 3U;
                for (uint32_t lane = 0U; lane < 4U; ++lane)
                    list.peers[list.count++] = (dstGroup << 2U) | ((rank + lane) & 3U);
            }
            return list;
        case BenchMode::Clos16SamePlane:
            for (uint32_t step = 0U; step < 12U; ++step) {
                const uint32_t p = ClosStaggerTarget(rank, step);
                if (SamePlane(rank, p)) list.peers[list.count++] = p;
            }
            return list;
        case BenchMode::Clos16CrossPlane:
            for (uint32_t step = 0U; step < 12U; ++step) {
                const uint32_t p = ClosStaggerTarget(rank, step);
                if (!SamePlane(rank, p)) list.peers[list.count++] = p;
            }
            return list;
        case BenchMode::Clos16AllConcurrent:
        case BenchMode::Clos16AllStaggered:
            for (uint32_t step = 0U; step < 12U; ++step)
                list.peers[list.count++] = ClosStaggerTarget(rank, step);
            return list;
    }
    return list;
}

// Directional fanout has source-only and receive-only ranks.
UBX_URMA_BENCH_INLINE constexpr PeerList IncomingPeers(BenchMode mode, uint32_t rank) {
    if (!IsFanout(mode)) return PrimaryPeers(mode, rank);
    PeerList list{};
    if (rank != 0U && RankActive(mode, rank)) list.peers[list.count++] = 0U;
    return list;
}

// Hop-2 (Clos) peers for 2-hop Combine models (T2 4x4 and T3 8x2).
UBX_URMA_BENCH_INLINE constexpr PeerList Hop2Peers(BenchMode mode, uint32_t rank) {
    PeerList list{};
    if (mode == BenchMode::Combine4x4) {
        for (uint32_t step = 0U; step < 12U; ++step)
            list.peers[list.count++] = ClosStaggerTarget(rank, step);
    } else if (mode == BenchMode::Combine8x2) {
        for (uint32_t step = 0U; step < 12U; ++step) {
            const uint32_t p = ClosStaggerTarget(rank, step);
            if (SamePlane(rank, p)) list.peers[list.count++] = p;
        }
    }
    return list;
}

// Exact Combine BF16 traffic model (H=3584, K=8, 7168 B/row, 32B-aligned):
// - T0 FM: 1.60 * BS * 7168 B per FM link (matches 4x4 FM per-link load)
// - T1 Clos: 0.50 * BS * 7168 B per Clos peer (matches unreduced Combine per-peer load)
// - T2 Combine4x4: Hop1 FM = 1.60 * BS * 7168 B per FM link;
//                  Hop2 Clos = 0.225 * BS * 7168 B per peer (2.70 * BS total across 12 peers)
// - T3 Combine8x2: Hop1 FM xor2 = 3.50 * BS * 7168 B, xor1/xor3 = 0.50 * BS * 7168 B;
//                  Hop2 Clos = (3.94 / 6) * BS * 7168 B per same-plane peer (3.94 * BS total)
UBX_URMA_BENCH_INLINE constexpr uint32_t PrimaryLinkBytes(
    BenchMode mode, uint32_t bs, uint32_t rank, uint32_t peer, uint32_t bytes_override = 0U) {
    if (bytes_override != 0U) return AlignUp32(bytes_override);
    if (IsFanout(mode)) return bs * kRowBytes;
    switch (mode) {
        case BenchMode::FmSingle:
        case BenchMode::FmAll3:
        case BenchMode::Combine4x4:
            // 1.60 * BS * 7168 = (8 * BS / 5) * 7168
            return AlignUp32((bs * 8U * kRowBytes) / 5U);
        case BenchMode::Combine8x2:
            // xor2 carries 3.50 * BS rows (3.00 relay + 0.50 local); xor1/xor3 carry 0.50 * BS rows.
            if (peer == (rank ^ 2U)) return AlignUp32((bs * 7U * kRowBytes) / 2U);
            return AlignUp32((bs * kRowBytes) / 2U);
        default:
            // All T1 Clos modes: 0.50 * BS * 7168 B per peer.
            return AlignUp32((bs * kRowBytes) / 2U);
    }
}

UBX_URMA_BENCH_INLINE constexpr uint32_t Hop2LinkBytes(
    BenchMode mode, uint32_t bs, uint32_t bytes_override = 0U) {
    if (bytes_override != 0U) return AlignUp32(bytes_override);
    if (mode == BenchMode::Combine4x4) {
        // 2.70 * BS / 12 = 0.225 * BS = (9 * BS / 40) * 7168
        return AlignUp32((bs * 9U * kRowBytes) / 40U);
    }
    if (mode == BenchMode::Combine8x2) {
        // 3.94 * BS / 6 = (197 * BS / 300) * 7168
        return AlignUp32((bs * 197U * kRowBytes) / 300U);
    }
    return 0U;
}

struct ChunkRange {
    uint32_t offset;
    uint32_t bytes;
};

// Partition `total_bytes` (32B-aligned) across `num_chunks` chunks, keeping every
// offset and chunk length 32B-aligned and summing exactly to `total_bytes`.
UBX_URMA_BENCH_INLINE constexpr ChunkRange SplitBytes(uint32_t total_bytes, uint32_t idx, uint32_t parts) {
    const uint32_t blocks = total_bytes / 32U;
    const uint32_t begin = (blocks * idx) / parts;
    const uint32_t end = (blocks * (idx + 1U)) / parts;
    return {begin * 32U, (end - begin) * 32U};
}

// Symmetric workspace layout (fits inside 256 MiB SHMEM Runtime even at BS=512).
// - srcPool:  [0, 16 MiB)                        shared immutable symmetric source pool
// - fmDst:    [16 MiB, 64 MiB)                   3 FM peer receive slots * 16 MiB each
// - closDst:  [64 MiB, 128 MiB)                  16 peer receive slots * 4 MiB each (T1 or Hop2)
// - hop1Sig:  [128 MiB, 128 MiB + 16*16*2*128B)  [peer][chunk][qp] completion epochs
// - hop2Sig:  [129 MiB, 129 MiB + 16*16*2*128B)  [peer][chunk][qp] Hop-2 completion epochs
// - epochSrc: [130 MiB, 130 MiB + 56*128B)       per-core symmetric epoch value sources
// - waveSig:  [131 MiB, 131 MiB + 16*16*128B)    staggered Clos wave handshake slots
struct Workspace {
    static constexpr uint64_t kSrcPool = 0ULL;
    static constexpr uint64_t kMaxFmLinkBytes = 16ULL << 20U;
    static constexpr uint64_t kMaxClosLinkBytes = 4ULL << 20U;
    static constexpr uint64_t kFmDstBase = 16ULL << 20U;
    static constexpr uint64_t kClosDstBase = kFmDstBase + 3ULL * kMaxFmLinkBytes;        // 64 MiB
    static constexpr uint64_t kHop1SigBase = kClosDstBase + kWorld * kMaxClosLinkBytes;  // 128 MiB
    static constexpr uint64_t kHop2SigBase = kHop1SigBase + (1ULL << 20U);               // 129 MiB
    static constexpr uint64_t kEpochSrcBase = kHop2SigBase + (1ULL << 20U);              // 130 MiB
    static constexpr uint64_t kWaveSigBase = kEpochSrcBase + (1ULL << 20U);              // 131 MiB
    static constexpr uint64_t kTotalBytes = kWaveSigBase + (1ULL << 20U);                // 132 MiB

    UBX_URMA_BENCH_INLINE static constexpr uint32_t FmSlotIndex(uint32_t self, uint32_t peer) {
        // Maps xor2 -> 0, xor1 -> 1, xor3 -> 2 (symmetric: FmSlotIndex(a,b) == FmSlotIndex(b,a)).
        const uint32_t x = (self ^ peer) & 3U;
        return x == 2U ? 0U : (x == 1U ? 1U : 2U);
    }

    UBX_URMA_BENCH_INLINE static constexpr uint64_t FmDst(uint32_t self, uint32_t sender, uint32_t offset) {
        return kFmDstBase + uint64_t(FmSlotIndex(self, sender)) * kMaxFmLinkBytes + offset;
    }

    // Onlysender0 writes fanout payload. Use the otherwise unused16MiB FM
    // slot0, allowing512 tokens*16KiB without overlapping another sender slot.
    UBX_URMA_BENCH_INLINE static constexpr uint64_t FanoutDst(uint32_t offset) {
        return kFmDstBase + offset;
    }

    UBX_URMA_BENCH_INLINE static constexpr uint64_t ClosDst(uint32_t sender, uint32_t offset) {
        return kClosDstBase + uint64_t(sender) * kMaxClosLinkBytes + offset;
    }

    UBX_URMA_BENCH_INLINE static constexpr uint64_t Hop1Sig(uint32_t sender, uint32_t chunk, uint32_t qp) {
        return kHop1SigBase + ((uint64_t(sender) * kMaxChunks + chunk) * kMaxQpsPerPeer + qp) * kSignalStride;
    }

    UBX_URMA_BENCH_INLINE static constexpr uint64_t Hop2Sig(uint32_t sender, uint32_t chunk, uint32_t qp) {
        return kHop2SigBase + ((uint64_t(sender) * kMaxChunks + chunk) * kMaxQpsPerPeer + qp) * kSignalStride;
    }

    UBX_URMA_BENCH_INLINE static constexpr uint64_t EpochSrc(uint32_t core) {
        return kEpochSrcBase + uint64_t(core) * kSignalStride;
    }

    // Fanout always has sender0: one1024-slot packet signal bank per lane
    // fits in unused wave space, disjoint from waves and per-core completion.
    UBX_URMA_BENCH_INLINE static constexpr uint64_t FanoutSig(uint32_t chunk,uint32_t qp) {
        return kWaveSigBase + 131072U + (uint64_t(chunk)*kMaxQpsPerPeer+qp)*kSignalStride;
    }

    UBX_URMA_BENCH_INLINE static constexpr uint64_t CoreDone(uint32_t core){
        return kWaveSigBase+65536U+uint64_t(core)*kSignalStride;
    }

    UBX_URMA_BENCH_INLINE static constexpr uint64_t WaveSig(uint32_t wave, uint32_t qp) {
        return kWaveSigBase + (uint64_t(wave) * kMaxQpsPerPeer + qp) * kSignalStride;
    }
};

static_assert(Workspace::CoreDone(kCores-1U)+32U<=Workspace::kTotalBytes);
static_assert(Workspace::WaveSig(11U,1U)+32U<=Workspace::CoreDone(0U));
static_assert(Workspace::FanoutSig(kMaxFanoutChunks-1U,1U)+32U <= Workspace::kTotalBytes);
static_assert(Workspace::CoreDone(kCores-1U)+32U <= Workspace::FanoutSig(0U,0U));
static_assert(Workspace::kTotalBytes <= (192ULL << 20U), "Bench workspace fits comfortably within 256 MiB");
static_assert(PrimaryLinkBytes(BenchMode::Combine8x2, 512U, 0U, 2U) <= Workspace::kMaxFmLinkBytes);
static_assert(PrimaryLinkBytes(BenchMode::Clos16AllConcurrent, 512U, 0U, 4U) <= Workspace::kMaxClosLinkBytes);
static_assert(Hop2LinkBytes(BenchMode::Combine8x2, 512U) <= Workspace::kMaxClosLinkBytes);

// Deterministic One-Owner core assignment: every active (peer, qp) has at most
// one owning core across all 56 AIVs so no two cores ever contend on a CQ.
enum class CoreRole : uint32_t {
    Idle = 0U,
    PrimarySend = 1U,
    Hop2Send = 2U,
    StaggeredSend = 3U,
};

struct CoreAssignment {
    CoreRole role = CoreRole::Idle;
    uint32_t peer = 0U;
    uint32_t qp = 0U;
    uint32_t peerIndex = 0U;
};

UBX_URMA_BENCH_INLINE constexpr CoreAssignment AssignCore(
    BenchMode mode, uint32_t rank, uint32_t core, uint32_t qps_per_peer) {
    CoreAssignment a{};
    if (!RankActive(mode, rank) || core >= kCores || qps_per_peer == 0U || qps_per_peer > kMaxQpsPerPeer)
        return a;

    if (mode == BenchMode::Clos16AllStaggered) {
        if (core < qps_per_peer) {
            a.role = CoreRole::StaggeredSend;
            a.qp = core;
        }
        return a;
    }

    const PeerList primary = PrimaryPeers(mode, rank);
    const uint32_t primaryCores = primary.count * qps_per_peer;
    if (core < primaryCores) {
        a.role = CoreRole::PrimarySend;
        a.peerIndex = core / qps_per_peer;
        a.peer = primary.peers[a.peerIndex];
        a.qp = core % qps_per_peer;
        return a;
    }

    if (mode == BenchMode::Combine4x4 || mode == BenchMode::Combine8x2) {
        const PeerList hop2 = Hop2Peers(mode, rank);
        const uint32_t hop2Offset = core - primaryCores;
        if (hop2Offset < hop2.count * qps_per_peer) {
            a.role = CoreRole::Hop2Send;
            a.peerIndex = hop2Offset / qps_per_peer;
            a.peer = hop2.peers[a.peerIndex];
            a.qp = hop2Offset % qps_per_peer;
            return a;
        }
    }
    return a;
}

}  // namespace deep_ep::ubx_ep16_urma_bench

#undef UBX_URMA_BENCH_INLINE
