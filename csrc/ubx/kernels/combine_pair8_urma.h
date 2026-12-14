// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <simt_api/device_warp_functions.h>
#include <shmem.h>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <ubx/kernels/combine_pair8_reduce.h>
#include <ubx/kernels/combine_payload_probe.h>
#include <ubx/kernels/dispatch_server_dedup_magic.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>

namespace UbxCombine::Pair8Urma {
using namespace AscendC;

constexpr uint32_t kRowHidden = DEEPEP_PAIR8_ROW_HIDDEN;
constexpr uint32_t kHidden = PayloadProbe::tileWidth;
constexpr uint32_t kRowBytes = kHidden * 2U;
constexpr uint32_t kMaxTokens = deep_ep::kEp16MaxTokens;
constexpr uint32_t kSlots = 8U;
constexpr uint32_t kQuads = 4U;
constexpr uint32_t kRemoteQuads = 3U;
constexpr uint32_t kQuadSize = 4U;
constexpr uint32_t kWaveTokens = Pair8Layout::waveTokens;
constexpr uint32_t kMaxWaves = (kMaxTokens + kWaveTokens - 1U) / kWaveTokens;
constexpr uint32_t kRanks = 16U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kReducers = 32U;
constexpr uint32_t kReadyReplicas = 16U;
constexpr uint32_t kLine = 32U;
constexpr uint32_t kWaveMaskBytes = kWaveTokens;  // 1 byte per token in wave (64 B)
constexpr uint32_t kUrmaBatch = 32U;
constexpr uint32_t kMaxMatched = kMaxTokens * kSlots * 2U;
constexpr uint32_t kScanMaxPerReducer = 2048U;
constexpr uint32_t kScanCompactStride = 32U;
constexpr uint32_t kScanChunkRows = 256U;
constexpr bool kStage1TwoQp = true;

// Complete URMA arena follows both MEM banks, before the single 4 MiB flag tail.
// Its internal ping-pong banks and control offsets are independent of MEM.
constexpr uint64_t kUrmaBase = deep_ep::kEp16CombineUrmaBase;
// Keep adjacent epochs disjoint even when successive calls change hidden size.
constexpr uint32_t kMaxRowBytes = Pair8Layout::maxTile * 2U;
constexpr uint64_t kInboxBankBytes = uint64_t(kQuads) * kMaxTokens * kSlots * kMaxRowBytes;
constexpr uint64_t kStageBankBytes = uint64_t(kRemoteQuads) * kMaxTokens * kMaxRowBytes;
constexpr uint64_t kRetBankBytes = uint64_t(kRemoteQuads) * kMaxTokens * kMaxRowBytes;

constexpr uint64_t kInboxOffset = 0ULL;
constexpr uint64_t kStageOffset = kInboxOffset + 2ULL * kInboxBankBytes;
constexpr uint64_t kRetOffset = kStageOffset + 2ULL * kStageBankBytes;
// Fixed hidden-independent offsets so switching H (e.g. H=4096 <-> H=3840) on the same
// ElasticBuffer never overlaps data buffers with epoch/control/scan regions.
constexpr uint64_t kControlOffset = 480ULL << 20U;
constexpr uint64_t kScanDataOffset = 482ULL << 20U;
constexpr uint64_t kScanDataBankBytes = uint64_t(kRanks) * kReducers * kScanMaxPerReducer * sizeof(uint32_t);
constexpr uint64_t kScanCompactOffset = 492ULL << 20U;
constexpr uint64_t kScanCompactBankBytes = uint64_t(kRanks) * kReducers * kScanCompactStride * sizeof(uint32_t);
static_assert(kRetOffset + 2ULL * kRetBankBytes <= kControlOffset);
static_assert(kScanDataOffset + 2ULL * kScanDataBankBytes <= kScanCompactOffset);
static_assert(kScanCompactOffset + 2ULL * kScanCompactBankBytes <= Pair8Layout::dafStageOffset);

constexpr uint64_t kEpochCtrl = 0ULL;
constexpr uint64_t kCreditCtrl = 4096ULL;
constexpr uint64_t kConsumerDoneCtrl = 8192ULL;
constexpr uint64_t kWaveInboxDoneCtrl = 16384ULL;
constexpr uint64_t kWaveSlotMaskCtrl = 32768ULL;
constexpr uint64_t kWaveMergedMaskCtrl = 49152ULL;
constexpr uint64_t kWaveStage1Ctrl = 65536ULL;
constexpr uint64_t kStage1MarkSrcCtrl = 73728ULL;
constexpr uint64_t kPartialDoneCtrl = 81920ULL;
constexpr uint64_t kPartialWaveReadyCtrl = 131072ULL;
constexpr uint64_t kWavePartialReadyCtrl = 147456ULL;
constexpr uint64_t kWaveFinalReadyCtrl = 180224ULL;
constexpr uint64_t kScanMetaCtrl = 196608ULL;
constexpr uint64_t kRemotePlanMetaCtrl = 204800ULL;
constexpr uint64_t kRemotePlanCtrl = 262144ULL;

constexpr uint64_t kPartialReplicaStride = 2ULL * kRemoteQuads * kMaxWaves * kLine;
constexpr uint64_t kFinalReplicaStride = 2ULL * kMaxWaves * kLine;
constexpr uint64_t kRemotePlanBankBytes = 2ULL * kMaxTokens * 64ULL;

static_assert(kEpochCtrl + kCores * kLine <= kCreditCtrl);
static_assert(kCreditCtrl + 2ULL * kRanks * kLine <= kConsumerDoneCtrl);
static_assert(kConsumerDoneCtrl + 2ULL * kCores * kLine <= kWaveInboxDoneCtrl);
static_assert(kWaveInboxDoneCtrl + 2ULL * kQuads * kMaxWaves * kQuadSize * kLine <= kWaveSlotMaskCtrl);
static_assert(kWaveSlotMaskCtrl + 2ULL * kQuads * kMaxWaves * kQuadSize * kWaveMaskBytes <= kWaveMergedMaskCtrl);
static_assert(kWaveMergedMaskCtrl + 2ULL * kQuads * kMaxWaves * kWaveMaskBytes <= kWaveStage1Ctrl);
static_assert(kWaveStage1Ctrl + 2ULL * kMaxWaves * kRemoteQuads * kLine <= kStage1MarkSrcCtrl);
static_assert(kStage1MarkSrcCtrl + 2ULL * kRemoteQuads * kMaxWaves * kLine <= kPartialDoneCtrl);
static_assert(kPartialDoneCtrl + 2ULL * kRemoteQuads * kMaxWaves * kReducers * kLine <= kPartialWaveReadyCtrl);
static_assert(kPartialWaveReadyCtrl + 2ULL * kRemoteQuads * kMaxWaves * kLine <= kWavePartialReadyCtrl);
static_assert(kWavePartialReadyCtrl + kReadyReplicas * kPartialReplicaStride <= kWaveFinalReadyCtrl);
static_assert(kWaveFinalReadyCtrl + kReadyReplicas * kFinalReplicaStride <= kScanMetaCtrl);
static_assert(kScanMetaCtrl + 2ULL * kReducers * 64ULL <= kRemotePlanMetaCtrl);
static_assert(kRemotePlanMetaCtrl + 2ULL * kLine <= kRemotePlanCtrl);
static_assert(kControlOffset + kRemotePlanCtrl + 2ULL * kRemotePlanBankBytes <= kScanDataOffset);

#ifdef DEEPEP_PAIR8_FINAL_PAIR
constexpr uint32_t kUbBytes = 192U * 1024U;
constexpr uint32_t kFinalBanks = 2U;
#else
constexpr uint32_t kUbBytes = 128U * 1024U;
constexpr uint32_t kFinalBanks = 1U;
#endif
static_assert(kWaveTokens == 2U * kReducers && 2U % kFinalBanks == 0U);

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kRoDefer{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kRoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kSoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
#endif

__simd_vf__ inline void WeightedAdd(__ubuf__ float* dst, __ubuf__ Pair8Reduce::Element* src, float weight)
{
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < kHidden / 64U; ++i) {
        Pair8Reduce::VectorElement packed;
        vector_float x, sum, product, result;
        asc_loadalign_unpack(packed, src + 64U * i);
        Pair8Reduce::ToFloat(x, packed, mask);
        asc_loadalign(sum, dst + 64U * i);
        asc_mul_scalar(product, x, weight, mask);
        asc_add(result, sum, product, mask);
        asc_storealign(dst + 64U * i, result, mask);
    }
}

template <class T>
__aicore__ inline GlobalTensor<T> Gm(uint64_t address, bool bypassL2 = true)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    if (bypassL2) t.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    return t;
}

template <HardEvent E>
__aicore__ inline void Fence(event_t ev = EVENT_ID6)
{
    SetFlag<E>(ev);
    WaitFlag<E>(ev);
}

template <class T>
__aicore__ inline void ReadGm(LocalTensor<T> dst, uint64_t src, uint32_t bytes, bool bypassL2 = true)
{
    Fence<HardEvent::S_MTE2>(EVENT_ID6);
    DataCopy(dst, Gm<T>(src, bypassL2), bytes / sizeof(T));
    Fence<HardEvent::MTE2_S>(EVENT_ID6);
}

__aicore__ inline void WriteMarker(LocalTensor<uint64_t> scratch, uint64_t dst, uint64_t epoch)
{
    for (uint32_t i = 0; i < 4U; ++i) scratch.SetValue(i, epoch);
    Fence<HardEvent::S_MTE3>(EVENT_ID6);
    DataCopy(Gm<uint64_t>(dst, true), scratch, 4U);
    Fence<HardEvent::MTE3_S>(EVENT_ID6);
}

class UrmaBatch {
public:
    __aicore__ inline void Init(uint64_t base, uint32_t rank, uint32_t core, uint32_t qp, LocalTensor<uint8_t> scratch)
    {
        base_ = base;
        rank_ = rank;
        core_ = core;
        qp_ = qp;
        scratch_ = scratch;
    }
    __aicore__ inline void EnqueuePut(uint32_t peer, uint64_t offset, uint64_t source, uint32_t bytes)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (peer >= kRanks || peer == rank_) { Trap(); return; }
        if (held_ && peer != peer_) FlushBatch();
        if (held_) PostDefer();
        peer_ = peer;
        offset_ = offset;
        source_ = source;
        bytes_ = bytes;
        held_ = true;
        if (state_.pending_count + 1U == kUrmaBatch) FlushBatch();
#endif
    }
    __aicore__ inline void FlushBatch()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (!held_) return;
        PostSubmit();
        used_[peer_] = true;
        held_ = false;
#endif
    }
    __aicore__ inline void PublishWave32(uint32_t peer, uint64_t dstOffset, uint64_t srcOffset)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        FlushBatch();
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kSoSubmit>(
            reinterpret_cast<__gm__ uint64_t*>(base_ + dstOffset),
            reinterpret_cast<__gm__ uint64_t*>(base_ + srcOffset),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_.GetPhyAddr()),
            4U, peer, qp_, EVENT_ID5);
        used_[peer] = true;
#endif
    }
    __aicore__ inline void QuietAll()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        FlushBatch();
        for (uint32_t p = 0; p < kRanks; ++p) {
            if (used_[p]) {
                aclshmemx_udma_qp_quiet(p, qp_);
                used_[p] = false;
            }
        }
#endif
    }
private:
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    __aicore__ inline void PostDefer()
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoDefer>(
            reinterpret_cast<__gm__ uint8_t*>(base_ + offset_),
            reinterpret_cast<__gm__ uint8_t*>(source_),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr()),
            bytes_, peer_, qp_, EVENT_ID5, aclshmemx_defer_t(state_));
    }
    __aicore__ inline void PostSubmit()
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoSubmit>(
            reinterpret_cast<__gm__ uint8_t*>(base_ + offset_),
            reinterpret_cast<__gm__ uint8_t*>(source_),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr()),
            bytes_, peer_, qp_, EVENT_ID5, aclshmemx_submit_t(state_));
    }
    aclshmemx_submit_state_t state_{};
#endif
    uint64_t base_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, qp_ = 0U;
    uint32_t peer_ = 0U, bytes_ = 0U;
    uint64_t offset_ = 0ULL, source_ = 0ULL;
    bool held_ = false;
    bool used_[kRanks]{};
    LocalTensor<uint8_t> scratch_;
};

// A warp processes one owner. Lane r owns the r-th reducer's compact
// slice, so stable partitioning by wave preserves the staging slot order.
static_assert(kReducers == 32U && kScanCompactStride == 32U && kMaxWaves == 8U && kWaveTokens == 64U);
__simt_vf__ __launch_bounds__(32) inline void BucketOwner(
    __ubuf__ const uint16_t* meta, __ubuf__ const uint32_t* compact,
    __ubuf__ uint32_t* out, __ubuf__ uint32_t* sizes, uint32_t owner)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t n = meta[lane * 32U + owner];
    if (asc_ballot(n > kScanCompactStride)) {
        if (lane == 0U) sizes[0] = 0xFFFFFFFFU;
        return;
    }

    const __ubuf__ uint32_t* src = compact + lane * kScanCompactStride;
    uint64_t lo = 0, hi = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t w = (src[i] >> 9U) & 7U;
        const uint64_t unit = 1ULL << (16U * (w & 3U));
        lo += w < 4U ? unit : 0ULL;
        hi += w < 4U ? 0ULL : unit;
    }
    uint64_t scanLo = lo, scanHi = hi;
    for (uint32_t d = 1U; d < 32U; d <<= 1U) {
        const uint64_t a = asc_shfl_up(scanLo, d, 32);
        const uint64_t b = asc_shfl_up(scanHi, d, 32);
        if (lane >= d) {
            scanLo += a;
            scanHi += b;
        }
    }
    const uint64_t allLo = asc_shfl(scanLo, 31, 32);
    const uint64_t allHi = asc_shfl(scanHi, 31, 32);
    if (lane < 8U) sizes[lane] = uint32_t(((lane < 4U ? allLo : allHi) >> (16U * (lane & 3U))) & 65535ULL);

    constexpr uint64_t ones = 0x0001000100010001ULL;
    constexpr uint64_t prior = ones - 1ULL;
    const uint64_t lowTotal = ((allLo * ones) >> 48U) & 65535ULL;
    const uint64_t baseLo = allLo * prior;
    const uint64_t baseHi = lowTotal * ones + allHi * prior;
    uint64_t posLo = baseLo + (scanLo - lo);
    uint64_t posHi = baseHi + (scanHi - hi);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t packed = src[i];
        const uint32_t w = (packed >> 9U) & 7U;
        const uint32_t shift = 16U * (w & 3U);
        uint64_t& pos = w < 4U ? posLo : posHi;
        const uint32_t index = uint32_t((pos >> shift) & 65535ULL);
        pos += 1ULL << shift;
        out[index] = packed;
    }
}

// Partition up to 256 route triples by owner rank inside UB.
__simt_vf__ __launch_bounds__(32) inline void PartitionChunk(
    __ubuf__ const int32_t* routes, uint32_t first, uint32_t rows,
    __ubuf__ uint32_t* out, __ubuf__ uint16_t* counts)
{
    const uint32_t lane = threadIdx.x;
    uint32_t running = 0U;
    for (uint32_t base = 0U; base < rows; base += 32U) {
        const uint32_t i = base + lane;
        const uint32_t owner = i < rows ? uint32_t(routes[3U * i]) : kRanks;
        uint32_t mask = asc_ballot(i < rows);
        for (uint32_t bit = 1U; bit < kRanks; bit <<= 1U) {
            const uint32_t set = asc_ballot(i < rows && (owner & bit) != 0U);
            mask &= (lane & bit) ? set : ~set;
        }
        const uint32_t matching = asc_shfl(mask, int32_t(owner), 32);
        const uint32_t start = asc_shfl(running, int32_t(owner), 32);
        if (i < rows) {
            const uint32_t index = start + __popc(matching & ((1U << lane) - 1U));
            const uint32_t token = uint32_t(routes[3U * i + 1U]);
            const uint32_t slot = uint32_t(routes[3U * i + 2U]);
            out[owner * kScanChunkRows + index] = ((first + i) << 12U) | (token << 3U) | slot;
        }
        running += __popc(mask);
    }
    if (lane < kRanks) counts[lane] = uint16_t(running);
}

class Kernel {
    // Shared control UB offsets (for senders / coordinator)
    static constexpr uint32_t kMarkerUb = 0U;
    static constexpr uint32_t kEpochMarkerUb = 32U;
    static constexpr uint32_t kStatusUb = 64U;                  // up to 2048 B
    static constexpr uint32_t kWaveMaskUb = 2112U;              // 64 B: slotMask[64] (or merged mask)
    static constexpr uint32_t kWqeScratchUb = 2560U;            // 2048 B (32 * 64), 512B-aligned
    static constexpr uint32_t kPayloadUb = 4608U;               // 65536 B (2*4*8KiB, also 2*32KiB remote plans)
    static constexpr uint32_t kRouteTileUb = 70144U;            // compact slices (4096 B)
    static constexpr uint32_t kSizesUb = kRouteTileUb + kReducers * kScanCompactStride * 4U;
    static constexpr uint32_t kMatchedUb = 76288U;              // 8192 * 4 = 32768 B
    static constexpr uint32_t kSkewUb = kMatchedUb + kMaxMatched * 4U; // one owner on overflow (16384 B)
    static constexpr uint32_t kPlanWords = 16U;
    static constexpr uint32_t kPlanBytes = kPlanWords * sizeof(int32_t);
    static_assert(kWaveMaskUb + kWaveMaskBytes <= kWqeScratchUb);
    static_assert(kRouteTileUb - kPayloadUb >= 2U * kMaxTokens * kPlanBytes);
    static_assert(kSizesUb + kScanChunkRows * 4U <= kMatchedUb);
    static_assert(kMaxWaves <= kScanChunkRows);
    static_assert(kSkewUb + kMaxTokens * kSlots * 4U <= kUbBytes);

    // Reducer UB offsets. Partial and final passes use the same accumulator and output.
    static constexpr uint32_t kRedAccumUb = 0U;                 // kHidden * 4 (<= 16384 B)
    static constexpr uint32_t kRedInputsUb = kHidden * 4U;      // 2 * kHidden * 2 (<= 16384 B)
    static constexpr uint32_t kRedOutUb = kRedInputsUb + 2U * kRowBytes; // kRowBytes (<= 8192 B)
    static constexpr uint32_t kRedMarkerUb = 40960U;            // 64 B
    static constexpr uint32_t kRedWaveMaskUb = 41024U;          // 64 B: WaveMergedMask[64]
    static constexpr uint32_t kPlanSliceBytes = ((kMaxTokens + kReducers - 1U) / kReducers) * kPlanBytes; // 1024 B
    static constexpr uint32_t kLocalPlanUb = 41088U;            // q=0 (rank)
    static constexpr uint32_t kQ1PlanUb = kLocalPlanUb + kPlanSliceBytes;   // q=1 (rank ^ 4)
    static constexpr uint32_t kPeerPlanUb = kQ1PlanUb + kPlanSliceBytes;    // q=2 (rank ^ 8)
    static constexpr uint32_t kQ3PlanUb = kPeerPlanUb + kPlanSliceBytes;    // q=3 (rank ^ 12)
    static constexpr uint32_t kRedScanOutUb = 45568U;           // 16 * 32 * 4 = 2048 B
    static constexpr uint32_t kRedScanCntUb = kRedScanOutUb + kRanks * kScanCompactStride * 4U; // 64 B
    static constexpr uint32_t kRedChunkCntUb = kRedScanCntUb + 64U; // 64 B
    static constexpr uint32_t kPartitionUb = kRedChunkCntUb + 64U;
    static_assert(kRedOutUb + kRowBytes <= kRedMarkerUb);
    static_assert(kQ3PlanUb + kPlanSliceBytes <= kRedScanOutUb);
    static_assert(kPartitionUb + kRanks * kScanChunkRows * 4U <= kUbBytes);
    // In 4x4P, every token has popc(directMask) + popc(retMask) <= 8 ALWAYS (each non-empty remote Quad
    // consumes at least one of the 8 TopK slots).
    static constexpr uint32_t kFinalInputsUb = kRedScanOutUb;
    static constexpr uint32_t kFinalBankBytes = kSlots * kRowBytes;
    static constexpr uint32_t kFinalInputsEnd = kFinalInputsUb + kFinalBanks * kFinalBankBytes;
    static_assert(kFinalInputsEnd <= kUbBytes);

    uint32_t entryRows_;
public:
    __aicore__ Kernel(uint64_t previousEpoch, uint32_t rows) : entryRows_(rows), epoch_(previousEpoch) {}

    __aicore__ static inline void PrefetchEpoch(LocalTensor<uint64_t> dst, GM_ADDR local,
                                                uint32_t rank, uint32_t core)
    {
        const uint64_t base = reinterpret_cast<uint64_t>(local) - uint64_t(rank) * 1024ULL + kUrmaBase;
        DataCopy(dst, Gm<uint64_t>(base + EpochOff(core), true), kLine / sizeof(uint64_t));
    }
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR plan,
                               GM_ADDR output, uint32_t ownBs, uint32_t peerBs, uint32_t maxBs,
                               uint32_t rowLimit, uint32_t planPitch)
    {
        args_ = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = args_->rank;
        util_set_ffts_config(args_->fftsVal);
        core_ = GetBlockIdx();
        if (core_ >= kCores) {
            PipeBarrier<PIPE_ALL>();
            return;
        }
        base_ = PeerUrmaBase(rank_);
        ownBs_ = ownBs;
        peerBs_ = peerBs;
        planPitch_ = planPitch;
        waves_ = Pair8Layout::WaveCount(maxBs);
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kUbBytes);

        for (uint32_t tile = 0; tile < Pair8Layout::Tiles(kRowHidden); ++tile) {
            column_ = tile * kHidden;
            RunTile(expert, destinations, plan, output, rowLimit);
        }
    }

private:
    __aicore__ static constexpr uint32_t OwnerForQuad(uint32_t r, uint32_t q) { return r ^ (q << 2U); }

    __aicore__ inline uint32_t FmPeer(uint32_t k) const
    {
        const uint32_t quadBase = rank_ & ~3U;
        const uint32_t quadPos = rank_ & 3U;
        return quadBase + ((quadPos + k + 1U) & 3U);
    }

    __aicore__ inline uint32_t ValidWidth() const
    {
        if constexpr (kRowHidden % kHidden == 0U) return kHidden;
        return kRowHidden - column_ < kHidden ? kRowHidden - column_ : kHidden;
    }

    __aicore__ inline void ReadExpert(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t>& src, uint32_t row)
    {
        DataCopy(dst, src[uint64_t(row) * kRowHidden + column_], ValidWidth());
        if constexpr (kRowHidden % kHidden != 0) {
            if (ValidWidth() < kHidden) {
                Fence<HardEvent::MTE2_V>(EVENT_ID6);
                Duplicate(dst[ValidWidth()].ReinterpretCast<float>(), 0.0f, (kHidden - ValidWidth()) / 2U);
                Fence<HardEvent::V_MTE3>(EVENT_ID6);
            }
        }
    }

    __aicore__ inline void RunTile(GM_ADDR expert, GM_ADDR destinations, GM_ADDR plan,
                                   GM_ADDR output, uint32_t rowLimit)
    {
        const bool isReducer = (core_ >= 10U && core_ < 42U);
        auto m = ub_[isReducer ? kRedMarkerUb : kMarkerUb].ReinterpretCast<uint64_t>();
        ++epoch_;
        if (!epoch_) { Trap(); return; }
        bank_ = uint32_t(epoch_ & 1ULL);
        WriteMarker(m, base_ + EpochOff(core_), epoch_);

        if (core_ >= 42U && core_ < 54U) {
            // 12 dedicated FM MTE cores: 1 core per (fmPeer k=0..2, targetQuad q=0..3).
            RunFmSender(expert);
        } else if (core_ < 3U || core_ == 9U) {
            // 4 dedicated local copy cores (q=1,2,3 on cores 0..2; q=0 on core 9).
            // Core 0 also publishes rank's + rank^8's pair8_plan to rank^4 at t=0.
            RunLocalSender(expert, plan);
        } else if (core_ >= 3U && core_ < 6U) {
            RunStage1Sender(core_ - 2U, core_ - 3U, 0U, kStage1TwoQp ? 2U : 1U);
        } else if (kStage1TwoQp && (core_ == 6U || core_ == 7U || core_ == 54U)) {
            const uint32_t idx = (core_ == 54U) ? 2U : (core_ - 6U);
            RunStage1Sender(idx + 1U, idx + 3U, 1U, 2U);
        } else if (core_ == 8U) {
            RunCoordinator();
        } else if (isReducer) {
            RunReducer(destinations, rowLimit, plan, output);
        } else {
            // Spare cores (core 55, plus cores 6, 7, 54 if !kStage1TwoQp).
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
        }

        if (core_ == 0U) {
            WaitAllConsumerDone();
            auto cm = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            for (uint32_t i = 0; i < 4U; ++i) cm.SetValue(i, epoch_);
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            // Only the 3 intra-Quad FM peers and the 3 cross-Quad return peers write into our bank.
            for (uint32_t k = 0U; k < 3U; ++k) {
                const uint32_t fm = FmPeer(k);
                DataCopy(Gm<uint64_t>(PeerUrmaBase(fm) + CreditOff(rank_, bank_), true), cm, 4U);
                const uint32_t cq = OwnerForQuad(rank_, k + 1U);
                DataCopy(Gm<uint64_t>(PeerUrmaBase(cq) + CreditOff(rank_, bank_), true), cm, 4U);
            }
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ static constexpr uint64_t InboxOff(uint32_t bank, uint32_t q, uint32_t t, uint32_t slot)
    {
        return kInboxOffset + uint64_t(bank) * kInboxBankBytes +
               ((uint64_t(q) * kMaxTokens + t) * kSlots + slot) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t StageOff(uint32_t bank, uint32_t q, uint32_t t)
    {
        return kStageOffset + uint64_t(bank) * kStageBankBytes +
               (uint64_t(q - 1U) * kMaxTokens + t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RetOff(uint32_t bank, uint32_t q, uint32_t t)
    {
        return kRetOffset + uint64_t(bank) * kRetBankBytes +
               (uint64_t(q - 1U) * kMaxTokens + t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t EpochOff(uint32_t c)
    {
        return kControlOffset + kEpochCtrl + uint64_t(c) * kLine;
    }
    __aicore__ static constexpr uint64_t CreditOff(uint32_t p, uint32_t b)
    {
        return kControlOffset + kCreditCtrl + (uint64_t(p) * 2U + b) * kLine;
    }
    __aicore__ static constexpr uint64_t ConsumerDoneOff(uint32_t b, uint32_t c)
    {
        return kControlOffset + kConsumerDoneCtrl + (uint64_t(b) * kCores + c) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveInboxDoneOff(uint32_t b, uint32_t q, uint32_t w, uint32_t quadSender)
    {
        return kControlOffset + kWaveInboxDoneCtrl +
               ((((uint64_t(b) * kQuads + q) * kMaxWaves + w) * kQuadSize) + quadSender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveSlotMaskOff(uint32_t b, uint32_t q, uint32_t w, uint32_t quadSender)
    {
        return kControlOffset + kWaveSlotMaskCtrl +
               ((((uint64_t(b) * kQuads + q) * kMaxWaves + w) * kQuadSize) + quadSender) * kWaveMaskBytes;
    }
    __aicore__ static constexpr uint64_t WaveMergedMaskOff(uint32_t b, uint32_t q, uint32_t w)
    {
        return kControlOffset + kWaveMergedMaskCtrl +
               ((uint64_t(b) * kQuads + q) * kMaxWaves + w) * kWaveMaskBytes;
    }
    __aicore__ static constexpr uint64_t WaveStage1Off(uint32_t b, uint32_t w, uint32_t q)
    {
        return kControlOffset + kWaveStage1Ctrl +
               ((uint64_t(b) * kMaxWaves + w) * kRemoteQuads + (q - 1U)) * kLine;
    }
    __aicore__ static constexpr uint64_t Stage1MarkSrcOff(uint32_t b, uint32_t q, uint32_t w)
    {
        return kControlOffset + kStage1MarkSrcCtrl +
               ((uint64_t(b) * kRemoteQuads + (q - 1U)) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialDoneOff(uint32_t b, uint32_t q, uint32_t r, uint32_t w)
    {
        return kControlOffset + kPartialDoneCtrl +
               (((uint64_t(b) * kRemoteQuads + (q - 1U)) * kMaxWaves + w) * kReducers + r) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialWaveReadyOff(uint32_t b, uint32_t q, uint32_t w)
    {
        return kControlOffset + kPartialWaveReadyCtrl +
               ((uint64_t(b) * kRemoteQuads + (q - 1U)) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WavePartialReadyOff(uint32_t b, uint32_t q, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWavePartialReadyCtrl + rep * kPartialReplicaStride +
               ((uint64_t(b) * kRemoteQuads + (q - 1U)) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveFinalReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveFinalReadyCtrl + rep * kFinalReplicaStride +
               (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t ScanMetaOff(uint32_t b, uint32_t r)
    {
        return kControlOffset + kScanMetaCtrl + (uint64_t(b) * kReducers + r) * 64ULL;
    }
    __aicore__ static constexpr uint64_t RemotePlanMetaOff(uint32_t b)
    {
        return kControlOffset + kRemotePlanMetaCtrl + uint64_t(b) * kLine;
    }
    __aicore__ static constexpr uint64_t RemotePlanOff(uint32_t b, uint32_t plane)
    {
        return kControlOffset + kRemotePlanCtrl + uint64_t(b) * kRemotePlanBankBytes +
               uint64_t(plane) * kMaxTokens * kPlanBytes;
    }
    __aicore__ static constexpr uint64_t ScanDataOff(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanDataOffset + uint64_t(b) * kScanDataBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanMaxPerReducer * sizeof(uint32_t);
    }
    __aicore__ static constexpr uint64_t ScanCompactOff(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanCompactOffset + uint64_t(b) * kScanCompactBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanCompactStride * sizeof(uint32_t);
    }

    __aicore__ inline void WaitCredit(uint32_t peer)
    {
        if (epoch_ <= 2ULL) return;
        const uint64_t need = epoch_ - 2ULL;
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        const uint64_t addr = base_ + CreditOff(peer, bank_);
        do {
            ReadGm(m, addr, kLine, true);
        } while (m.GetValue(0U) < need);
    }

    __aicore__ inline void WaitAllConsumerDone()
    {
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint64_t addr = base_ + ConsumerDoneOff(bank_, 0U);
        while (true) {
            ReadGm(st, addr, kCores * kLine, true);
            bool ok = true;
            for (uint32_t c = 1U; c < kCores; ++c) {
                if (st.GetValue(c * (kLine / sizeof(uint64_t))) < epoch_) {
                    ok = false;
                    break;
                }
            }
            if (ok) return;
        }
    }

    __aicore__ inline uint64_t PeerUrmaBase(uint32_t peer) const
    {
        return reinterpret_cast<uint64_t>(args_->peerMems[peer]) - uint64_t(peer) * 1024ULL + kUrmaBase;
    }

    __aicore__ inline void WaitScanDoneAndReadCounts()
    {
        auto meta = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint64_t metaAddr = base_ + ScanMetaOff(bank_, 0U);
        while (true) {
            ReadGm(meta, metaAddr, kReducers * 64U, true);
            bool ok = true;
            for (uint32_t r = 0; r < kReducers; ++r) {
                if (meta.GetValue(r * 8U + 4U) < epoch_) {
                    ok = false;
                    break;
                }
            }
            if (ok) return;
        }
    }

    __aicore__ inline uint32_t CollectSkewedOwner(
        uint32_t owner, uint16_t* head, uint16_t* count)
    {
        auto* meta = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr());
        auto* compact = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kRouteTileUb].GetPhyAddr());
        auto* scratch = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kSkewUb].GetPhyAddr());
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto tile = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        uint32_t sizes[kMaxWaves]{};
        uint32_t n = 0U;
        for (uint32_t r = 0U; r < kReducers; ++r) {
            const uint32_t c = meta[r * 32U + owner];
            if (n + c > kMaxTokens * kSlots) { Trap(); return 0U; }
            for (uint32_t off = 0U; off < c; off += kScanChunkRows) {
                const uint32_t chunk = c - off < kScanChunkRows ? c - off : kScanChunkRows;
                const __ubuf__ uint32_t* src = compact + r * kScanCompactStride;
                if (c > kScanCompactStride) {
                    ReadGm(tile, base_ + ScanDataOff(bank_, owner, r) + uint64_t(off) * sizeof(uint32_t),
                           ((chunk + 7U) & ~7U) * sizeof(uint32_t), true);
                    src = reinterpret_cast<__ubuf__ const uint32_t*>(tile.GetPhyAddr());
                }
                for (uint32_t i = 0; i < chunk; ++i) {
                    const uint32_t packed = src[i];
                    scratch[n++] = packed;
                    ++sizes[(packed >> 9U) & 7U];
                }
            }
        }
        uint32_t pos[kMaxWaves];
        uint32_t total = 0U;
        for (uint32_t w = 0; w < kMaxWaves; ++w) {
            pos[w] = total;
            head[w] = uint16_t(total);
            count[w] = uint16_t(sizes[w]);
            total += sizes[w];
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t packed = scratch[i];
            out[pos[(packed >> 9U) & 7U]++] = packed;
        }
        return total;
    }

    __aicore__ inline uint32_t CollectOwnerBuckets(uint32_t owner, uint16_t* head, uint16_t* count)
    {
        auto compact = ub_[kRouteTileUb].ReinterpretCast<uint32_t>();
        auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        DataCopy(compact, Gm<uint32_t>(base_ + ScanCompactOff(bank_, owner, 0U), true),
                 kReducers * kScanCompactStride);
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<BucketOwner>(dim3(32),
            reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr()),
            reinterpret_cast<__ubuf__ const uint32_t*>(compact.GetPhyAddr()), out,
            reinterpret_cast<__ubuf__ uint32_t*>(sizes.GetPhyAddr()), owner);
        Fence<HardEvent::V_S>(EVENT_ID6);
        if (sizes.GetValue(0U) == 0xFFFFFFFFU) {
            return CollectSkewedOwner(owner, head, count);
        }
        uint32_t total = 0U;
        for (uint32_t w = 0; w < kMaxWaves; ++w) {
            const uint32_t n = sizes.GetValue(w);
            head[w] = uint16_t(total);
            count[w] = uint16_t(n);
            total += n;
        }
        return total;
    }

    // At t=0 (hidden behind 11 us Phase-0 scan), send rank's + rank^8's pair8_plan (<=64 KiB) to rank^4.
    __aicore__ inline void PublishRemotePlan(GM_ADDR planAddr)
    {
        const uint32_t q1Peer = rank_ ^ 4U;
        WaitCredit(q1Peer);
        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        const uint64_t dstBase = PeerUrmaBase(q1Peer);
        if (ownBs_ > 0U) {
            auto buf0 = ub_[kPayloadUb].ReinterpretCast<int32_t>();
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(buf0, plansGm[0U], ownBs_ * kPlanWords);
            Fence<HardEvent::MTE2_MTE3>(EVENT_ID6);
            DataCopy(Gm<int32_t>(dstBase + RemotePlanOff(bank_, 0U), true), buf0, ownBs_ * kPlanWords);
        }
        if (peerBs_ > 0U) {
            auto buf1 = ub_[kPayloadUb + 32768U].ReinterpretCast<int32_t>();
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(buf1, plansGm[planPitch_ * kPlanWords], peerBs_ * kPlanWords);
            Fence<HardEvent::MTE2_MTE3>(EVENT_ID6);
            DataCopy(Gm<int32_t>(dstBase + RemotePlanOff(bank_, 1U), true), buf1, peerBs_ * kPlanWords);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        m.SetValue(0U, epoch_);
        m.SetValue(1U, uint64_t(ownBs_));
        m.SetValue(2U, uint64_t(peerBs_));
        m.SetValue(3U, 0ULL);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(dstBase + RemotePlanMetaOff(bank_), true), m, 4U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ inline void CopyQuadOwnerWaves(
        GM_ADDR expertAddr, uint32_t peer, uint32_t q, uint64_t inboxBase)
    {
        const uint32_t targetOwner = OwnerForQuad(peer, q);
        uint16_t head[kMaxWaves];
        uint16_t count[kMaxWaves];
        CollectOwnerBuckets(targetOwner, head, count);
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto mask64 = ub_[kWaveMaskUb].ReinterpretCast<uint64_t>();
        auto* maskBytes = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWaveMaskUb].GetPhyAddr());
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        const uint32_t myQuadPos = rank_ & 3U;

        for (uint32_t w = 0U; w < waves_; ++w) {
            for (uint32_t i = 0U; i < 8U; ++i) mask64.SetValue(i, 0ULL);
            uint32_t cur = head[w];
            const uint32_t end = cur + count[w];
            uint32_t ping = 0U;
            bool inFlight[2]{false, false};
            while (cur < end) {
                if (inFlight[ping]) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                    inFlight[ping] = false;
                }
                uint32_t expRows[4];
                uint64_t dsts[4];
                uint32_t chunk = 0U;
                while (cur < end && chunk < 4U) {
                    const uint32_t packed = mp[cur];
                    expRows[chunk] = packed >> 12U;
                    const uint32_t tok = (packed >> 3U) & 511U;
                    const uint32_t slot = packed & 7U;
                    maskBytes[tok & 63U] |= uint8_t(1U << slot);
                    dsts[chunk] = inboxBase + InboxOff(bank_, q, tok, slot);
                    ++chunk;
                    ++cur;
                }
                const uint32_t ubBase = kPayloadUb + ping * 4U * kRowBytes;
                for (uint32_t c = 0U; c < chunk; ++c) {
                    auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                    ReadExpert(buf, expertGm, expRows[c]);
                }
                SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                for (uint32_t c = 0U; c < chunk; ++c) {
                    auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                    DataCopy(Gm<uint16_t>(dsts[c], true), buf, kHidden);
                }
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                inFlight[ping] = true;
                ping ^= 1U;
            }
            for (uint32_t p = 0U; p < 2U; ++p) {
                if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
            }
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(inboxBase + WaveSlotMaskOff(bank_, q, w, myQuadPos), true), mask64, 8U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            WriteMarker(m, inboxBase + WaveInboxDoneOff(bank_, q, w, myQuadPos), epoch_);
        }
    }

    __aicore__ inline void RunFmSender(GM_ADDR expertAddr)
    {
        const uint32_t idx = core_ - 42U;
        const uint32_t peer = FmPeer(idx % 3U);
        // Cores 42..50 handle partial quads q=1,2,3; cores 51..53 handle direct q=0.
        const uint32_t q = ((idx / 3U) + 1U) & 3U;
        WaitCredit(peer);
        WaitScanDoneAndReadCounts();
        CopyQuadOwnerWaves(expertAddr, peer, q, PeerUrmaBase(peer));
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void RunLocalSender(GM_ADDR expertAddr, GM_ADDR planAddr)
    {
        if (core_ == 0U) {
            PublishRemotePlan(planAddr);
        }
        const uint32_t q = (core_ == 9U) ? 0U : (core_ + 1U);
        WaitScanDoneAndReadCounts();
        CopyQuadOwnerWaves(expertAddr, rank_, q, base_);
        if (core_ != 0U) {
            auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
        }
    }

    __aicore__ inline void RunStage1Sender(uint32_t q, uint32_t qp, uint32_t firstW, uint32_t stepW)
    {
        const uint32_t targetPeer = OwnerForQuad(rank_, q);
        WaitCredit(targetPeer);
        UrmaBatch batch;
        batch.Init(base_, rank_, core_, qp, ub_[kWqeScratchUb]);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();

        for (uint32_t w = firstW; w < waves_; w += stepW) {
            const uint64_t readyAddr = base_ + PartialWaveReadyOff(bank_, q, w);
            uint64_t activeBm = 0ULL;
            while (true) {
                ReadGm(m, readyAddr, kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    activeBm = m.GetValue(1U);
                    break;
                }
            }
            const uint32_t t0 = w * kWaveTokens;
            for (uint64_t bm = activeBm; bm; bm &= bm - 1ULL) {
                const uint32_t t = uint32_t(__builtin_ctzll(bm));
                const uint32_t tok = t0 + t;
                batch.EnqueuePut(targetPeer, RetOff(bank_, q, tok), base_ + StageOff(bank_, q, tok), kRowBytes);
            }
            const uint64_t markSrcOff = Stage1MarkSrcOff(bank_, q, w);
            m.SetValue(0U, epoch_);
            m.SetValue(1U, activeBm);
            m.SetValue(2U, 0ULL);
            m.SetValue(3U, 0ULL);
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(base_ + markSrcOff, true), m, 4U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            batch.PublishWave32(targetPeer, WaveStage1Off(bank_, w, q), markSrcOff);
        }
        batch.QuietAll();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void PublishReplicas(uint64_t baseOff, uint64_t stride, LocalTensor<uint64_t>& mark)
    {
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        for (uint32_t rep = 0; rep < kReadyReplicas; ++rep) {
            DataCopy(Gm<uint64_t>(base_ + baseOff + rep * stride, true), mark, 4U);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ inline uint64_t MergeQuadSlotMasks(uint32_t q, uint32_t w)
    {
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        auto merged = ub_[kWaveMaskUb].ReinterpretCast<uint64_t>();
        ReadGm(st, base_ + WaveSlotMaskOff(bank_, q, w, 0U), kQuadSize * kWaveMaskBytes, true);
        uint64_t activeBm = 0ULL;
        for (uint32_t i = 0U; i < 8U; ++i) {
            const uint64_t v = st.GetValue(i) | st.GetValue(8U + i) | st.GetValue(16U + i) | st.GetValue(24U + i);
            merged.SetValue(i, v);
            if (v != 0ULL) {
                uint64_t tmp = v;
                for (uint32_t b = 0U; b < 8U; ++b, tmp >>= 8U) {
                    if ((tmp & 0xFFULL) != 0ULL) {
                        activeBm |= 1ULL << (i * 8U + b);
                    }
                }
            }
        }
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(base_ + WaveMergedMaskOff(bank_, q, w), true), merged, 8U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        return activeBm;
    }

    __aicore__ inline void RunCoordinator()
    {
        auto mark = ub_[kEpochMarkerUb].ReinterpretCast<uint64_t>();
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        uint32_t inboxW[kQuads]{0U, 0U, 0U, 0U};
        uint32_t partialW[kRemoteQuads]{0U, 0U, 0U};
        uint32_t stage1W = 0U;
        uint64_t partialActiveBm[kRemoteQuads][kMaxWaves]{};
        uint64_t retBm[kMaxWaves][kRemoteQuads]{};

        while (inboxW[0] < waves_ || inboxW[1] < waves_ || inboxW[2] < waves_ || inboxW[3] < waves_ ||
               partialW[0] < waves_ || partialW[1] < waves_ || partialW[2] < waves_ || stage1W < waves_) {
            // 1. Check Partial Inboxes (q = 1, 2, 3) first to feed Clos Stage-1 ASAP.
            for (uint32_t q = 1U; q <= kRemoteQuads; ++q) {
                const uint32_t w = inboxW[q];
                if (w < waves_) {
                    ReadGm(st, base_ + WaveInboxDoneOff(bank_, q, w, 0U), kQuadSize * kLine, true);
                    if (st.GetValue(0U) >= epoch_ && st.GetValue(4U) >= epoch_ &&
                        st.GetValue(8U) >= epoch_ && st.GetValue(12U) >= epoch_) {
                        const uint64_t bm = MergeQuadSlotMasks(q, w);
                        partialActiveBm[q - 1U][w] = bm;
                        mark.SetValue(0U, epoch_);
                        mark.SetValue(1U, bm);
                        mark.SetValue(2U, 0ULL);
                        mark.SetValue(3U, 0ULL);
                        PublishReplicas(WavePartialReadyOff(bank_, q, w, 0U), kPartialReplicaStride, mark);
                        ++inboxW[q];
                    }
                }
            }
            // 2. Check Partial Reduction completion (q = 1, 2, 3) -> wake Stage-1 Clos senders.
            for (uint32_t q = 1U; q <= kRemoteQuads; ++q) {
                const uint32_t w = partialW[q - 1U];
                if (w < inboxW[q]) {
                    ReadGm(st, base_ + PartialDoneOff(bank_, q, 0U, w), kReducers * kLine, true);
                    bool ok = true;
                    for (uint32_t r = 0U; r < kReducers; ++r) {
                        if (st.GetValue(r * 4U) < epoch_) { ok = false; break; }
                    }
                    if (ok) {
                        mark.SetValue(0U, epoch_);
                        mark.SetValue(1U, partialActiveBm[q - 1U][w]);
                        mark.SetValue(2U, 0ULL);
                        mark.SetValue(3U, 0ULL);
                        Fence<HardEvent::S_MTE3>(EVENT_ID6);
                        DataCopy(Gm<uint64_t>(base_ + PartialWaveReadyOff(bank_, q, w), true), mark, 4U);
                        Fence<HardEvent::MTE3_S>(EVENT_ID6);
                        ++partialW[q - 1U];
                    }
                }
            }
            // 3. Check Direct Inbox (q = 0) arrival.
            if (inboxW[0] < waves_) {
                const uint32_t w = inboxW[0];
                ReadGm(st, base_ + WaveInboxDoneOff(bank_, 0U, w, 0U), kQuadSize * kLine, true);
                if (st.GetValue(0U) >= epoch_ && st.GetValue(4U) >= epoch_ &&
                    st.GetValue(8U) >= epoch_ && st.GetValue(12U) >= epoch_) {
                    MergeQuadSlotMasks(0U, w);
                    if (w < stage1W) {
                        mark.SetValue(0U, epoch_);
                        mark.SetValue(1U, retBm[w][0]);
                        mark.SetValue(2U, retBm[w][1]);
                        mark.SetValue(3U, retBm[w][2]);
                        PublishReplicas(WaveFinalReadyOff(bank_, w, 0U), kFinalReplicaStride, mark);
                    }
                    ++inboxW[0];
                }
            }
            // 4. Check incoming Stage-1 returns from rank^4, rank^8, rank^12.
            if (stage1W < waves_) {
                ReadGm(st, base_ + WaveStage1Off(bank_, stage1W, 1U), kRemoteQuads * kLine, true);
                if (st.GetValue(0U) >= epoch_ && st.GetValue(4U) >= epoch_ && st.GetValue(8U) >= epoch_) {
                    retBm[stage1W][0] = st.GetValue(1U);
                    retBm[stage1W][1] = st.GetValue(5U);
                    retBm[stage1W][2] = st.GetValue(9U);
                    if (stage1W < inboxW[0]) {
                        mark.SetValue(0U, epoch_);
                        mark.SetValue(1U, retBm[stage1W][0]);
                        mark.SetValue(2U, retBm[stage1W][1]);
                        mark.SetValue(3U, retBm[stage1W][2]);
                        PublishReplicas(WaveFinalReadyOff(bank_, stage1W, 0U), kFinalReplicaStride, mark);
                    }
                    ++stage1W;
                }
            }
        }
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void ReduceMask(uint32_t mask, uint64_t rowBase, LocalTensor<float>& weights)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        while (mask) {
            const uint32_t a = __builtin_ctz(mask);
            mask &= mask - 1U;
            const uint32_t al = queue_.Acquire();
            auto inA = ub_[kRedInputsUb + al * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(inA, Gm<uint16_t>(rowBase + uint64_t(a) * kRowBytes, true), kHidden);
            queue_.Loaded(al);
            if (!mask) {
                queue_.WaitLoaded(al);
                WeightedAdd(reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                            weights.GetValue(a));
                PipeBarrier<PIPE_V>();
                queue_.Release(al);
                break;
            }
            const uint32_t b = __builtin_ctz(mask);
            mask &= mask - 1U;
            const uint32_t bl = queue_.Acquire();
            auto inB = ub_[kRedInputsUb + bl * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(inB, Gm<uint16_t>(rowBase + uint64_t(b) * kRowBytes, true), kHidden);
            queue_.Loaded(bl);
            queue_.WaitLoaded(al);
            queue_.WaitLoaded(bl);
            Pair8Reduce::AddTwo(reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inB.GetPhyAddr()),
                                weights.GetValue(a), weights.GetValue(b));
            PipeBarrier<PIPE_V>();
            queue_.Release(al);
            queue_.Release(bl);
        }
    }

    __aicore__ inline void IssueFinalInputs4x4(uint32_t tok, uint32_t dMask, uint32_t retMask, uint32_t offset)
    {
        auto inputs = ub_[offset].ReinterpretCast<uint16_t>();
        uint32_t idx = 0U;
        for (uint32_t pending = dMask; pending; pending &= pending - 1U) {
            const uint32_t k = __builtin_ctz(pending);
            DataCopy(inputs[idx * kHidden], Gm<uint16_t>(base_ + InboxOff(bank_, 0U, tok, k)), kHidden);
            ++idx;
        }
        for (uint32_t pending = retMask; pending; pending &= pending - 1U) {
            const uint32_t m = __builtin_ctz(pending);
            DataCopy(inputs[idx * kHidden], Gm<uint16_t>(base_ + RetOff(bank_, m + 1U, tok)), kHidden);
            ++idx;
        }
    }

    __aicore__ inline void FinishFinal4x4(uint32_t tok, uint32_t dMask, uint32_t retMask, uint32_t offset,
                                          LocalTensor<float> weights, GlobalTensor<uint16_t>& outputGm)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto* rows = reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[offset].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        float ws[kSlots];
        uint32_t n = 0U;
        for (uint32_t pending = dMask; pending; pending &= pending - 1U) {
            ws[n++] = weights.GetValue(__builtin_ctz(pending));
        }
        for (uint32_t pending = retMask; pending; pending &= pending - 1U) {
            ws[n++] = 1.0f;
        }
        Duplicate(accum, 0.0f, kHidden);
        PipeBarrier<PIPE_V>();
        uint32_t i = 0U;
        while (i + 1U < n) {
            Pair8Reduce::AddTwo(sum, rows + i * kHidden, rows + (i + 1U) * kHidden, ws[i], ws[i + 1U]);
            PipeBarrier<PIPE_V>();
            i += 2U;
        }
        if (i < n) {
            WeightedAdd(sum, rows + i * kHidden, ws[i]);
            PipeBarrier<PIPE_V>();
        }
        Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(outputGm[uint64_t(tok) * kRowHidden + column_], outEl.ReinterpretCast<uint16_t>(), ValidWidth());
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ inline void RunReducer(
        GM_ADDR destAddr, uint32_t rowLimit,
        GM_ADDR planAddr, GM_ADDR outputAddr)
    {
        const uint32_t r = core_ - 10U;
        const uint32_t rep = core_ & (kReadyReplicas - 1U);
        auto m = ub_[kRedMarkerUb].ReinterpretCast<uint64_t>();

        // Phase 0 (t=0): all 32 reducers partition destinations[0..rows) into 16 owner buckets in parallel.
        {
            const uint32_t rows = entryRows_;
            if (rows > rowLimit) { Trap(); return; }

            const uint32_t beg = (r * rows) / kReducers;
            const uint32_t end = ((r + 1U) * rows) / kReducers;
            if (end - beg > kScanMaxPerReducer) { Trap(); return; }

            auto metaBuf = ub_[kRedScanCntUb].ReinterpretCast<uint64_t>();
            auto* cntPtr = reinterpret_cast<__ubuf__ uint16_t*>(metaBuf.GetPhyAddr());
            auto* meta64 = reinterpret_cast<__ubuf__ uint64_t*>(metaBuf.GetPhyAddr());
            for (uint32_t i = 0; i < 8U; ++i) meta64[i] = 0ULL;

            if (end > beg) {
                GlobalTensor<int32_t> destGm;
                destGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(destAddr));
                auto dstTile = ub_[kRedAccumUb].ReinterpretCast<int32_t>();
                auto* outPtr = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kRedScanOutUb].GetPhyAddr());
                auto* partPtr = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kPartitionUb].GetPhyAddr());
                auto* chunkCnt = reinterpret_cast<__ubuf__ uint16_t*>(ub_[kRedChunkCntUb].GetPhyAddr());
                const uint32_t n = end - beg;
                if (n <= kScanChunkRows) {
                    const uint32_t words = (n * 3U + 7U) & ~7U;
                    Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    DataCopy(dstTile, destGm[beg * 3U], words);
                    Fence<HardEvent::MTE2_V>(EVENT_ID6);
                    asc_vf_call<PartitionChunk>(dim3(32),
                        reinterpret_cast<__ubuf__ const int32_t*>(dstTile.GetPhyAddr()),
                        beg, n, partPtr, cntPtr);
                    Fence<HardEvent::V_S>(EVENT_ID6);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    for (uint32_t o = 0U; o < kRanks; ++o) {
                        const uint32_t c = cntPtr[o];
                        if (c == 0U) continue;
                        const uint64_t dst = c <= kScanCompactStride ? ScanCompactOff(bank_, o, r)
                                                                     : ScanDataOff(bank_, o, r);
                        auto slice = ub_[kPartitionUb + o * kScanChunkRows * 4U].ReinterpretCast<uint32_t>();
                        DataCopy(Gm<uint32_t>(base_ + dst, true), slice, (c + 7U) & ~7U);
                    }
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                } else {
                uint32_t flushed[kRanks]{};
                uint32_t localCnt[kRanks]{};

                for (uint32_t off = beg; off < end; off += kScanChunkRows) {
                    const uint32_t chunk = (end - off) < kScanChunkRows ? (end - off) : kScanChunkRows;
                    const uint32_t words = (chunk * 3U + 7U) & ~7U;
                    Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    DataCopy(dstTile, destGm[off * 3U], words);
                    Fence<HardEvent::MTE2_V>(EVENT_ID6);
                    asc_vf_call<PartitionChunk>(dim3(32),
                        reinterpret_cast<__ubuf__ const int32_t*>(dstTile.GetPhyAddr()),
                        off, chunk, partPtr, chunkCnt);
                    Fence<HardEvent::V_S>(EVENT_ID6);

                    for (uint32_t o = 0; o < kRanks; ++o) {
                        const uint32_t add = chunkCnt[o];
                        if (add == 0U) continue;
                        const uint32_t total = flushed[o] + localCnt[o] + add;
                        if (total <= kScanCompactStride) {
                            for (uint32_t i = 0; i < add; ++i) {
                                outPtr[o * kScanCompactStride + localCnt[o]++] = partPtr[o * kScanChunkRows + i];
                            }
                            continue;
                        }
                        if (localCnt[o] != 0U) {
                            const uint32_t aligned = (localCnt[o] + 7U) & ~7U;
                            auto slice = ub_[kRedScanOutUb + o * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                            Fence<HardEvent::S_MTE3>(EVENT_ID6);
                            DataCopy(Gm<uint32_t>(base_ + ScanDataOff(bank_, o, r) + uint64_t(flushed[o]) * 4ULL, true),
                                     slice, aligned);
                            Fence<HardEvent::MTE3_S>(EVENT_ID6);
                            flushed[o] += localCnt[o];
                            localCnt[o] = 0U;
                        }
                        const uint32_t aligned = (add + 7U) & ~7U;
                        auto slice = ub_[kPartitionUb + o * kScanChunkRows * 4U].ReinterpretCast<uint32_t>();
                        Fence<HardEvent::S_MTE3>(EVENT_ID6);
                        DataCopy(Gm<uint32_t>(base_ + ScanDataOff(bank_, o, r) + uint64_t(flushed[o]) * 4ULL, true),
                                 slice, aligned);
                        Fence<HardEvent::MTE3_S>(EVENT_ID6);
                        flushed[o] += add;
                    }
                }
                Fence<HardEvent::S_MTE3>(EVENT_ID6);
                for (uint32_t o = 0; o < kRanks; ++o) {
                    const uint32_t lc = localCnt[o];
                    const uint32_t totalC = flushed[o] + lc;
                    cntPtr[o] = uint16_t(totalC);
                    if (lc == 0U) continue;
                    const uint32_t aligned = (lc + 7U) & ~7U;
                    auto slice = ub_[kRedScanOutUb + o * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                    if (totalC <= kScanCompactStride) {
                        DataCopy(Gm<uint32_t>(base_ + ScanCompactOff(bank_, o, r), true), slice, aligned);
                    } else {
                        DataCopy(Gm<uint32_t>(base_ + ScanDataOff(bank_, o, r) + uint64_t(flushed[o]) * 4ULL, true),
                                 slice, aligned);
                    }
                }
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                }
            }
            meta64[4U] = epoch_;
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(base_ + ScanMetaOff(bank_, r), true), metaBuf, 8U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }

        // Wait for rank^4's pair8_plan (already published at t~3 us during Phase-0 scan).
        uint32_t bsQ1 = 0U, bsQ3 = 0U;
        while (true) {
            ReadGm(m, base_ + RemotePlanMetaOff(bank_), kLine, true);
            if (m.GetValue(0U) >= epoch_) {
                bsQ1 = uint32_t(m.GetValue(1U));
                bsQ3 = uint32_t(m.GetValue(2U));
                break;
            }
        }

        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        GlobalTensor<uint16_t> outputGm;
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(outputAddr));

        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto waveMask = ub_[kRedWaveMaskUb].ReinterpretCast<uint64_t>();
        auto* maskBytes = reinterpret_cast<__ubuf__ const uint8_t*>(ub_[kRedWaveMaskUb].GetPhyAddr());
        auto localPlans = ub_[kLocalPlanUb].ReinterpretCast<int32_t>();
        auto q1Plans = ub_[kQ1PlanUb].ReinterpretCast<int32_t>();
        auto peerPlans = ub_[kPeerPlanUb].ReinterpretCast<int32_t>();
        auto q3Plans = ub_[kQ3PlanUb].ReinterpretCast<int32_t>();

        constexpr uint16_t blocks = kPlanBytes / kLine;
        constexpr uint16_t gap = (kReducers - 1U) * blocks;
        const uint16_t ownCount = ownBs_ > r ? uint16_t((ownBs_ + kReducers - 1U - r) / kReducers) : 0U;
        const uint16_t q1Count = bsQ1 > r ? uint16_t((bsQ1 + kReducers - 1U - r) / kReducers) : 0U;
        const uint16_t peerCount = peerBs_ > r ? uint16_t((peerBs_ + kReducers - 1U - r) / kReducers) : 0U;
        const uint16_t q3Count = bsQ3 > r ? uint16_t((bsQ3 + kReducers - 1U - r) / kReducers) : 0U;
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        if (ownCount > 0U) {
            DataCopy(localPlans, plansGm[r * kPlanWords], DataCopyParams{ownCount, blocks, gap, 0U});
        }
        if (peerCount > 0U) {
            DataCopy(peerPlans, plansGm[(planPitch_ + r) * kPlanWords], DataCopyParams{peerCount, blocks, gap, 0U});
        }
        if (q1Count > 0U) {
            auto remoteQ1 = Gm<int32_t>(base_ + RemotePlanOff(bank_, 0U), true);
            DataCopy(q1Plans, remoteQ1[r * kPlanWords], DataCopyParams{q1Count, blocks, gap, 0U});
        }
        if (q3Count > 0U) {
            auto remoteQ3 = Gm<int32_t>(base_ + RemotePlanOff(bank_, 1U), true);
            DataCopy(q3Plans, remoteQ3[r * kPlanWords], DataCopyParams{q3Count, blocks, gap, 0U});
        }
        Fence<HardEvent::MTE2_S>(EVENT_ID6);

        const uint32_t bsTable[kQuads]{ownBs_, bsQ1, peerBs_, bsQ3};
        const uint32_t planUbTable[kQuads]{kLocalPlanUb, kQ1PlanUb, kPeerPlanUb, kQ3PlanUb};
        const uint64_t myWaveBits = (1ULL << r) | (1ULL << (r + kReducers));
        uint32_t partialW[kRemoteQuads]{0U, 0U, 0U};
        uint32_t finalW = 0U;
        bool consumerSignaled = false;

        while (partialW[0] < waves_ || partialW[1] < waves_ || partialW[2] < waves_ || finalW < waves_) {
            bool didPartial = false;
            for (uint32_t q = 1U; q <= kRemoteQuads; ++q) {
                const uint32_t pw = partialW[q - 1U];
                if (pw >= waves_) continue;
                ReadGm(m, base_ + WavePartialReadyOff(bank_, q, pw, rep), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    const uint64_t activeBm = m.GetValue(1U);
                    if ((activeBm & myWaveBits) != 0ULL) {
                        ReadGm(waveMask, base_ + WaveMergedMaskOff(bank_, q, pw), kWaveMaskBytes, true);
                        auto qPlan = ub_[planUbTable[q]].ReinterpretCast<int32_t>();
                        const uint32_t qBs = bsTable[q];
                        for (uint32_t sub = 0U; sub < (kWaveTokens / kReducers); ++sub) {
                            const uint32_t t = sub * kReducers + r;
                            const uint32_t tok = pw * kWaveTokens + t;
                            const uint32_t slotMask = uint32_t(maskBytes[t]);
                            if (tok < qBs && slotMask != 0U) {
                                auto planBuf = qPlan[(tok / kReducers) * kPlanWords];
                                auto weights = planBuf[8U].ReinterpretCast<float>();
                                Duplicate(accum, 0.0f, kHidden);
                                PipeBarrier<PIPE_V>();
                                ReduceMask(slotMask, base_ + InboxOff(bank_, q, tok, 0U), weights);
                                Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
                                Fence<HardEvent::V_MTE3>(EVENT_ID6);
                                DataCopy(Gm<uint16_t>(base_ + StageOff(bank_, q, tok), true),
                                         outEl.ReinterpretCast<uint16_t>(), kHidden);
                                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                            }
                        }
                    }
                    WriteMarker(m, base_ + PartialDoneOff(bank_, q, r, pw), epoch_);
                    ++partialW[q - 1U];
                    didPartial = true;
                }
            }
            if (didPartial) continue;

            if (finalW < waves_) {
                ReadGm(m, base_ + WaveFinalReadyOff(bank_, finalW, rep), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    const uint64_t retBm1 = m.GetValue(1U);
                    const uint64_t retBm2 = m.GetValue(2U);
                    const uint64_t retBm3 = m.GetValue(3U);
                    ReadGm(waveMask, base_ + WaveMergedMaskOff(bank_, 0U, finalW), kWaveMaskBytes, true);
                    for (uint32_t sub = 0U; sub < kWaveTokens / kReducers; sub += kFinalBanks) {
                        const uint32_t t0 = sub * kReducers + r;
                        const uint32_t tok = finalW * kWaveTokens + t0;
                        if (tok >= ownBs_) break;
                        const uint32_t next = tok + kReducers;
                        const bool paired = (kFinalBanks == 2U) && (next < ownBs_);
                        auto planBuf = localPlans[(tok / kReducers) * kPlanWords];
                        auto weights = planBuf[8U].ReinterpretCast<float>();
                        const uint32_t dMask0 = uint32_t(maskBytes[t0]);
                        const uint32_t rMask0 = uint32_t(((retBm1 >> t0) & 1ULL) |
                                                         (((retBm2 >> t0) & 1ULL) << 1U) |
                                                         (((retBm3 >> t0) & 1ULL) << 2U));
                        const uint32_t t1 = t0 + kReducers;
                        const uint32_t dMask1 = paired ? uint32_t(maskBytes[t1]) : 0U;
                        const uint32_t rMask1 = paired ? uint32_t(((retBm1 >> t1) & 1ULL) |
                                                                  (((retBm2 >> t1) & 1ULL) << 1U) |
                                                                  (((retBm3 >> t1) & 1ULL) << 2U)) : 0U;
                        Fence<HardEvent::V_MTE2>(EVENT_ID6);
                        IssueFinalInputs4x4(tok, dMask0, rMask0, kFinalInputsUb);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                        if (paired) IssueFinalInputs4x4(next, dMask1, rMask1, kFinalInputsUb + kFinalBankBytes);
                        const bool isLastSub = (sub + kFinalBanks >= kWaveTokens / kReducers) ||
                                               (tok + kFinalBanks * kReducers >= ownBs_);
                        if (partialW[0] == waves_ && partialW[1] == waves_ && partialW[2] == waves_ &&
                            finalW + 1U == waves_ && isLastSub) {
                            for (uint32_t i = 0U; i < 4U; ++i) m.SetValue(i, epoch_);
                            Fence<HardEvent::S_MTE3>(EVENT_ID5);
                            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
                            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
                            DataCopy(Gm<uint64_t>(base_ + ConsumerDoneOff(bank_, core_), true), m, 4U);
                            consumerSignaled = true;
                        }
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
                        FinishFinal4x4(tok, dMask0, rMask0, kFinalInputsUb, weights, outputGm);
                        if (paired) {
                            Fence<HardEvent::MTE2_V>(EVENT_ID6);
                            FinishFinal4x4(next, dMask1, rMask1, kFinalInputsUb + kFinalBankBytes,
                                           planBuf[kPlanWords + 8U].ReinterpretCast<float>(), outputGm);
                        }
                    }
                    ++finalW;
                }
            }
        }
        queue_.Drain();
        if (!consumerSignaled) {
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
        }
    }

    const __gm__ UbxDispatch::CommArgs* args_ = nullptr;
    uint32_t column_ = 0;
    Pair8Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    uint64_t base_ = 0ULL;
    uint32_t planPitch_ = 0;
    uint64_t epoch_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, bank_ = 0U, ownBs_ = 0U, peerBs_ = 0U, waves_ = 0U;
};
}  // namespace UbxCombine::Pair8Urma
