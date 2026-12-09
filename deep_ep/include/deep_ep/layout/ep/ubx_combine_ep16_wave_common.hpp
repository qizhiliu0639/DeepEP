// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define EP16_WAVE_INLINE __aicore__ inline
#else
#define EP16_WAVE_INLINE inline
#endif
namespace deep_ep::ep16_wave {
constexpr uint32_t kRanks=16, kTopK=8, kCores=56, kHidden=3584, kRowBytes=7168;
constexpr uint32_t kMaxWaves=16, kStages=2, kOwnerLanes=4, kAbi=5;
constexpr uint64_t kMiB=1ULL<<20, kBase=1024*kMiB, kLine=128;
enum class Topology : uint32_t { Direct=0, Group4=1, Reduce8=2, Pairfold=3 };
enum class Transport : uint32_t { Mem=0, Urma=1, MemUb=2 };
EP16_WAVE_INLINE constexpr uint64_t Align(uint64_t x, uint64_t a=kLine) { return (x+a-1)/a*a; }
EP16_WAVE_INLINE constexpr uint32_t Group(uint32_t r) { return r>>2; }
EP16_WAVE_INLINE constexpr uint32_t Plane(uint32_t r) { return (r>>1)&1; }
EP16_WAVE_INLINE constexpr uint64_t CreditThreshold(uint64_t epoch) { return epoch>2 ? epoch-2 : 0; }
EP16_WAVE_INLINE constexpr uint32_t Bank(uint64_t epoch) { return uint32_t((epoch-1)&1); }

// All offsets are relative to the symmetric workspace. Capacity, never current
// BS, determines addresses. Each region contains two consecutive banks.
struct Layout {
    uint64_t direct=0, relay=0, fold=0, returned=0, stage=0, control=0, end=0;
    uint64_t directBank=0, relayBank=0, foldBank=0, returnBank=0, stageBank=0;
    uint32_t capacity=0, stride=0;
    EP16_WAVE_INLINE constexpr Layout(Topology topology, uint32_t cap=512,
                                      uint32_t rowStride=kRowBytes, bool fixedOwner=true)
        : capacity(cap), stride(rowStride) {
        uint64_t cursor=kBase;
        const uint64_t raw=uint64_t(cap)*kTopK*rowStride, one=uint64_t(cap)*rowStride;
        if (topology==Topology::Group4) {
            foldBank=(fixedOwner ? 4 : 16)*raw; fold=cursor; cursor+=2*foldBank;
            directBank=3*one; direct=cursor; cursor+=2*directBank;
            stageBank=(fixedOwner ? 3 : 12)*one; stage=cursor; cursor+=2*stageBank;
        } else {
            directBank=raw; direct=cursor; cursor+=2*directBank;
            if (topology!=Topology::Direct) {
                relayBank=raw; relay=cursor; cursor+=2*relayBank;
                if (topology==Topology::Pairfold) {
                    foldBank=3*raw; fold=cursor; cursor+=2*foldBank;
                }
                returnBank=one; returned=cursor; cursor+=2*returnBank;
                stageBank=(topology==Topology::Pairfold ? 4 : 1)*one;
                stage=cursor; cursor+=2*stageBank;
            }
        }
        control=Align(cursor,kMiB); end=control+2*kMiB;
    }
    EP16_WAVE_INLINE constexpr uint64_t Raw(uint64_t region, uint64_t bankBytes,
                                          uint32_t bank, uint32_t sourceIndex,
                                          uint32_t token, uint32_t k) const {
        return region+bank*bankBytes+((uint64_t(sourceIndex)*capacity+token)*kTopK+k)*stride;
    }
    // ABI v2 groups each wave's status slots into one contiguous snapshot.
    EP16_WAVE_INLINE constexpr uint64_t Wave(uint32_t bank,uint32_t stageId,uint32_t sender,
                                            uint32_t lane,uint32_t wave) const {
        return control+((((uint64_t(bank)*kStages+stageId)*kMaxWaves+wave)*kRanks+sender)*kOwnerLanes+lane)*kLine;
    }
    EP16_WAVE_INLINE constexpr uint64_t PartialDone(uint32_t bank,uint32_t core,uint32_t wave) const {
        return control+512*1024+((uint64_t(bank)*kMaxWaves+wave)*kCores+core)*kLine;
    }
    EP16_WAVE_INLINE constexpr uint64_t ConsumerDone(uint32_t bank,uint32_t core) const {
        return control+kMiB+(bank*kCores+core)*kLine;
    }
    // ABI v3: rank-local, single-writer summaries, disjoint from CQ scratch.
    EP16_WAVE_INLINE constexpr uint64_t WaveReady(uint32_t bank,uint32_t stageId,uint32_t wave) const {
        return control+kMiB+192*1024+((bank*kStages+stageId)*kMaxWaves+wave)*kLine;
    }
    EP16_WAVE_INLINE constexpr uint64_t PartialWaveReady(uint32_t bank,uint32_t wave) const {
        return control+kMiB+200*1024+(bank*kMaxWaves+wave)*kLine;
    }
    EP16_WAVE_INLINE constexpr uint64_t Credit(uint32_t peer,uint32_t bank) const {
        return control+kMiB+32*1024+(peer*2+bank)*kLine;
    }
    EP16_WAVE_INLINE constexpr uint64_t Epoch(uint32_t core) const {
        return control+kMiB+40*1024+core*kLine;
    }
    EP16_WAVE_INLINE constexpr uint64_t EpochSource(uint32_t core) const {
        return control+kMiB+48*1024+core*kLine;
    }
    EP16_WAVE_INLINE constexpr uint64_t CreditSink(uint32_t sender,uint32_t core) const {
        return control+kMiB+64*1024+(sender*kCores+core)*kLine;
    }
};

// A prepared plan is immutable during replay. All entries use original
// Dispatch row indices, original weights, and capacity-based bank-0 offsets.
struct alignas(32) Send {
    uint64_t destination, source;
    uint32_t peer, sourceIsStage, ownerLane, reserved;
};
struct Input {
    uint64_t address; // row index if local, otherwise bank-0 symmetric offset
    float weight;
    uint32_t local;
};
struct alignas(32) Task {
    Input inputs[8];
    uint64_t destination; // bank-0 staging/remote offset; final: output token
    uint32_t count, peer, remote, sourceToken, reserved[2];
};
struct Range { uint32_t begin,count; };
struct Link { uint32_t peer, lane, owner, transport; };
// Per-core, per-stage, per-wave ranges. Partial and Final task ranges occupy
// stages 0 and 1 in a separate table. Descriptor arrays are external GM.
EP16_WAVE_INLINE constexpr uint32_t RangeIndex(uint32_t core,uint32_t stage,uint32_t wave) {
    return (core*2+stage)*kMaxWaves+wave;
}
struct alignas(32) Config {
    uint32_t abi, topology, rank, capacity, bs, stride, waveTokens, fixedOwner;
    uint32_t sendCores, fmTransport, closTransport, closOwners;
    uint32_t incomingCount[2], outgoingCount[2];
    // Original validated plans leave these zero; native prepare fills the
    // lengths of each Host-bound descriptor bank before uploading Config.
    uint32_t sendCount, taskCount, fmOwnersPerPeer, reserved[5];
};
static_assert(2*kStages*kMaxWaves*kRanks*kOwnerLanes*kLine==512*1024);
static_assert(sizeof(Send)==32 && sizeof(Task)==160 && sizeof(Input)==16 && sizeof(Config)==96);
static_assert(Layout(Topology::Direct).end-kBase==58*kMiB);
static_assert(Layout(Topology::Reduce8).end-kBase==128*kMiB);
static_assert(Layout(Topology::Group4).end-kBase==268*kMiB);
static_assert(Layout(Topology::Pairfold).end-kBase==317*kMiB);
static_assert(Layout(Topology::Group4,512,kRowBytes,false).end-kBase==1003*kMiB);
} // namespace deep_ep::ep16_wave
#undef EP16_WAVE_INLINE
