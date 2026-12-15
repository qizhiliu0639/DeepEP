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
constexpr uint32_t kWaveTokens = Pair8Layout::waveTokens;
constexpr uint32_t kMaxWaves = (kMaxTokens + kWaveTokens - 1U) / kWaveTokens;
constexpr uint32_t kWaveShift = (kWaveTokens == 128U) ? 10U : 9U;
constexpr uint32_t kWaveMask = kMaxWaves - 1U;
constexpr uint32_t kRanks = 16U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kReducers = 32U;
constexpr uint32_t kStage1Qps = 4U;
constexpr uint32_t kReadyReplicas = 16U;
constexpr uint32_t kLine = 32U;
constexpr uint32_t kUrmaBatch = 32U;
constexpr uint32_t kStageRingRows = 2048U;
constexpr uint32_t kWaveInboxRows = (kWaveTokens == 128U) ? 128U : 64U;
constexpr uint32_t kWaveInboxLutBytes = kWaveTokens * kSlots;
constexpr uint32_t kQuadInboxRows = 64U;
constexpr uint32_t kQuadLutBytes = 512U;
constexpr uint8_t kQuadLutFallback = 0xFEU;
constexpr uint8_t kQuadLutEmpty = 0xFFU;
constexpr uint32_t kMaxMatched = kMaxTokens * kSlots * 2U;
constexpr uint32_t kScanMaxPerReducer = 2048U;
constexpr uint32_t kScanCompactStride = 32U;
constexpr uint32_t kScanChunkRows = 256U;

// Complete URMA arena follows both MEM banks, before the single 4 MiB flag tail.
// Its internal ping-pong banks and control offsets are independent of MEM.
constexpr uint64_t kUrmaBase = deep_ep::kEp16CombineUrmaBase;
// Keep adjacent epochs disjoint even when successive calls change hidden size.
constexpr uint32_t kMaxRowBytes = Pair8Layout::maxTile * 2U;
constexpr uint64_t kDirectBankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;
constexpr uint64_t kRelayBankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;
constexpr uint64_t kStageBankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;
constexpr uint64_t kRetBankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;
constexpr uint64_t kWaveInboxSlotBytes =
    uint64_t(kWaveInboxLutBytes) + uint64_t(kWaveInboxRows) * kMaxRowBytes;
constexpr uint64_t kWaveInboxBankBytes = 8ULL * 2ULL * kMaxWaves * kWaveInboxSlotBytes;
constexpr uint64_t kExpertWaveStageBankBytes = 7ULL * 2ULL * kMaxWaves * kWaveInboxSlotBytes;
// P3 Hybrid Quad-4x4 offload buffers (for the final 64-token wave, offloading Clos to idle FM).
constexpr uint64_t kQuadSlotBytes = uint64_t(kQuadLutBytes) + uint64_t(kQuadInboxRows) * kMaxRowBytes;
constexpr uint64_t kQuadInboxBankBytes = 4ULL * 4ULL * kQuadSlotBytes;
constexpr uint64_t kQuadExpStageBankBytes = 3ULL * 4ULL * kQuadSlotBytes;
constexpr uint64_t kQuadFallbackBankBytes = 4ULL * 64ULL * kSlots * kMaxRowBytes;
constexpr uint64_t kQuadStageBankBytes = 3ULL * 64ULL * kMaxRowBytes;
constexpr uint64_t kQuadRetBankBytes = 3ULL * 64ULL * kMaxRowBytes;
constexpr uint64_t kQuadPlanBankBytes = 2ULL * 64ULL * 64ULL;

constexpr uint64_t kDirectOffset = 0ULL;
constexpr uint64_t kRelayOffset = kDirectOffset + 2ULL * kDirectBankBytes;
constexpr uint64_t kStageOffset = kRelayOffset + 2ULL * kRelayBankBytes;
constexpr uint64_t kRetOffset = kStageOffset + 2ULL * kStageBankBytes;
constexpr uint64_t kWaveInboxOffset = kRetOffset + 2ULL * kRetBankBytes;
constexpr uint64_t kExpertWaveStageOffset = kWaveInboxOffset + 2ULL * kWaveInboxBankBytes;
constexpr uint64_t kQuadInboxOffset = kExpertWaveStageOffset + 2ULL * kExpertWaveStageBankBytes;
constexpr uint64_t kQuadExpStageOffset = kQuadInboxOffset + 2ULL * kQuadInboxBankBytes;
constexpr uint64_t kQuadFallbackOffset = kQuadExpStageOffset + 2ULL * kQuadExpStageBankBytes;
constexpr uint64_t kQuadStageOffset = kQuadFallbackOffset + 2ULL * kQuadFallbackBankBytes;
constexpr uint64_t kQuadRetOffset = kQuadStageOffset + 2ULL * kQuadStageBankBytes;
constexpr uint64_t kQuadPlanOffset = kQuadRetOffset + 2ULL * kQuadRetBankBytes;
constexpr uint64_t kQuadPlanStageOffset = kQuadPlanOffset + 2ULL * kQuadPlanBankBytes;
// Fixed hidden-independent offsets so switching H (e.g. H=4096 <-> H=3840) on the same
// ElasticBuffer never overlaps data buffers with epoch/control/scan regions.
constexpr uint64_t kControlOffset = 480ULL << 20U;
constexpr uint64_t kScanDataOffset = 482ULL << 20U;
constexpr uint64_t kScanDataBankBytes = uint64_t(kRanks) * kReducers * kScanMaxPerReducer * sizeof(uint32_t);
constexpr uint64_t kScanCompactOffset = 492ULL << 20U;
constexpr uint64_t kScanCompactBankBytes = uint64_t(kRanks) * kReducers * kScanCompactStride * sizeof(uint32_t);
static_assert(kWaveInboxSlotBytes % 512ULL == 0ULL && kQuadSlotBytes % 512ULL == 0ULL);
static_assert(kQuadPlanStageOffset + 2ULL * kQuadPlanBankBytes <= kControlOffset);
static_assert(kScanDataOffset + 2ULL * kScanDataBankBytes <= kScanCompactOffset);
static_assert(kScanCompactOffset + 2ULL * kScanCompactBankBytes <= Pair8Layout::dafStageOffset);

constexpr uint64_t kEpochCtrl = 0ULL;
constexpr uint64_t kEpochSrcCtrl = 4096ULL;
constexpr uint64_t kCreditCtrl = 8192ULL;
static_assert(kEpochSrcCtrl + 2ULL * kCores * kLine <= kCreditCtrl);
constexpr uint64_t kConsumerDoneCtrl = 16384ULL;
constexpr uint64_t kWaveRelayCtrl = 32768ULL;
constexpr uint64_t kWaveDirectCtrl = 65536ULL;
constexpr uint64_t kWaveStage1Ctrl = 98304ULL;
constexpr uint64_t kPartialDoneCtrl = 114688ULL;
static_assert(kWaveStage1Ctrl + 2ULL * kMaxWaves * kStage1Qps * kLine <= kPartialDoneCtrl);
constexpr uint64_t kPartialWaveReadyCtrl = 163840ULL;
constexpr uint64_t kWaveRelayReadyCtrl = 196608ULL;
constexpr uint64_t kWaveFinalReadyCtrl = 229376ULL;
constexpr uint64_t kStageReadyCtrl = 294912ULL;
constexpr uint64_t kScanMetaCtrl = 327680ULL;
constexpr uint64_t kStageW0ProgCtrl = 339968ULL;
constexpr uint64_t kPrescanDoneCtrl = 352256ULL;
constexpr uint64_t kQuadPlanReadyCtrl = 352512ULL;
constexpr uint64_t kQuadWaveDoneCtrl = 352768ULL;
constexpr uint64_t kQuadStage1DoneCtrl = 354816ULL;
constexpr uint64_t kQuadStageReadyCtrl = 355328ULL;
static_assert(kQuadStageReadyCtrl + 2ULL * 3ULL * 4ULL * kLine <= (2ULL << 20U));

// Keep each replica's two banks and eight waves together. Concurrent
// polls of different replicas then address different 512-byte regions.
constexpr uint64_t kReplicaStride = 2ULL * kMaxWaves * kLine;
static_assert(kWaveRelayReadyCtrl + kReadyReplicas * kReplicaStride <= kWaveFinalReadyCtrl);
static_assert(kWaveFinalReadyCtrl + kReadyReplicas * kReplicaStride <= kStageReadyCtrl);

#if defined(DEEPEP_PAIR8_FINAL_PAIR) && (DEEPEP_PAIR8_WAVE_TOKENS == 64U)
constexpr uint32_t kUbBytes = 192U * 1024U;
constexpr uint32_t kFinalBanks = 2U;
#elif defined(DEEPEP_PAIR8_FINAL_PAIR)
constexpr uint32_t kUbBytes = 192U * 1024U;
constexpr uint32_t kFinalBanks = 1U;
#else
constexpr uint32_t kUbBytes = 128U * 1024U;
constexpr uint32_t kFinalBanks = 1U;
#endif
static_assert((kWaveTokens % kReducers == 0U) && ((kWaveTokens / kReducers) % kFinalBanks == 0U));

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
    __aicore__ inline void PublishWave(uint32_t peer, uint64_t offset, bool scatter = true)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        FlushBatch();
        const uint64_t srcSlot = uint64_t(core_) * 2ULL + (scatter ? 1ULL : 0ULL);
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kSoSubmit>(
            reinterpret_cast<__gm__ uint64_t*>(base_ + offset),
            reinterpret_cast<__gm__ uint64_t*>(base_ + kControlOffset + kEpochSrcCtrl + srcSlot * kLine),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_.GetPhyAddr()),
            1U, peer, qp_, EVENT_ID5);
        used_[peer] = true;
#else
        (void)peer;
        (void)offset;
        (void)scatter;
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
static_assert(kReducers == 32U && kScanCompactStride == 32U && (kMaxWaves == 8U || kMaxWaves == 4U));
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

    // Two registers hold four 16-bit wave counts each. At most 32*32
    // compact entries participate, so the prefix sums cannot carry.
    const __ubuf__ uint32_t* src = compact + lane * kScanCompactStride;
    uint64_t lo = 0, hi = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t w = (src[i] >> kWaveShift) & kWaveMask;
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
    if (lane < kMaxWaves) sizes[lane] = uint32_t(((lane < 4U ? allLo : allHi) >> (16U * (lane & 3U))) & 65535ULL);

    // Exclusive wave base + number of entries of that wave on earlier lanes.
    // Multiplication by [1,1,1,0] sums the preceding fields modulo 2^64.
    constexpr uint64_t ones = 0x0001000100010001ULL;
    constexpr uint64_t prior = ones - 1ULL;
    uint64_t posLo = allLo * prior + (scanLo - lo);
    uint64_t posHi = allHi * prior + ((allLo * ones) >> 48U) * ones + (scanHi - hi);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t packed = src[i];
        const uint32_t w = (packed >> kWaveShift) & kWaveMask;
        const uint32_t shift = 16U * (w & 3U);
        out[((w < 4U ? posLo : posHi) >> shift) & 65535ULL] = packed;
        const uint64_t unit = 1ULL << shift;
        posLo += w < 4U ? unit : 0ULL;
        posHi += w < 4U ? 0ULL : unit;
    }
}

// For a single tile, lane j keeps the running length for owner j. A
// rank selection mask and a prefix within each group of 32 preserve row
// order even if every row targets one owner. Inactive lanes still vote.
static_assert(kRanks == 16U && kScanChunkRows == 256U);
__simt_vf__ __launch_bounds__(32) inline void PartitionRoutes(
    __ubuf__ const int32_t* routes, __ubuf__ uint32_t* out, __ubuf__ uint16_t* counts,
    uint32_t first, uint32_t rows)
{
    const uint32_t lane = threadIdx.x;
    uint32_t running = 0U;
    for (uint32_t off = 0U; off < rows; off += 32U) {
        const uint32_t i = off + lane;
        const uint32_t owner = i < rows ? uint32_t(routes[3U * i]) : 0U;
        uint32_t mask = asc_ballot(i < rows);
        for (uint32_t bit = 1U; bit < kRanks; bit <<= 1U) {
            const uint32_t set = asc_ballot((owner & bit) != 0U);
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

// Multi-QP coalesced Stage-1 return scratch: 4 QPs (qp 4..7) x 2048 B each.
constexpr uint32_t kStage1QpScratchBytes = 2048U;
constexpr uint32_t kReturnScratchBytes = kStage1Qps * kStage1QpScratchBytes;

class Kernel {
    // Shared control UB offsets (for senders / stagers / coordinator)
    static constexpr uint32_t kMarkerUb = 0U;
    static constexpr uint32_t kEpochMarkerUb = 32U;
    static constexpr uint32_t kStatusUb = 64U;                  // up to 2048 B
    static constexpr uint32_t kWqeScratchUb = 2560U;            // 2048 B (32 * 64), 512B-aligned
    static constexpr uint32_t kPayloadUb = 4608U;               // 2 ping-pong banks * 4 * kRowBytes (<= 65536 B)
    static constexpr uint32_t kRouteTileUb = 70144U;            // compact slices
    static constexpr uint32_t kSizesUb = kRouteTileUb + kReducers * kScanCompactStride * 4U;
    static constexpr uint32_t kMatchedUb = 76288U;              // 8192 * 4 = 32768 B
    static constexpr uint32_t kSkewUb = kMatchedUb + kMaxMatched * 4U; // one owner on overflow
    static_assert(kSizesUb + kScanChunkRows * 4U <= kMatchedUb);
    static_assert(kMaxWaves <= kScanChunkRows);
    static constexpr uint32_t kStage1PlanUb = 4608U;
    static constexpr uint32_t kReturnWqeUb = kStage1PlanUb + kWaveTokens * 64U;
    static_assert(kReturnWqeUb % 512U == 0 && kReturnWqeUb + kReturnScratchBytes <= kRouteTileUb);
    static_assert(kSkewUb + kMaxTokens * kSlots * 4U <= kUbBytes);

    // Reducer UB offsets. Partial and final passes use the same accumulator and output.
    static constexpr uint32_t kRedAccumUb = 0U;                 // kHidden * 4 (<= 16384 B)
    static constexpr uint32_t kRedInputsUb = kHidden * 4U;      // 2 * kHidden * 2 (<= 16384 B)
    static constexpr uint32_t kRedOutUb = kRedInputsUb + 2U * kRowBytes; // kRowBytes (<= 8192 B)
    static constexpr uint32_t kRedMarkerUb = kRedOutUb + kRowBytes + 64U;
    // Both strided plan slices fit between the marker and the input banks.
    static constexpr uint32_t kPlanWords = 16U;
    static constexpr uint32_t kPlanBytes = kPlanWords * sizeof(int32_t);
    static constexpr uint32_t kLocalPlanUb = kRedMarkerUb + kLine;
    static constexpr uint32_t kPlanSliceBytes = ((kMaxTokens + kReducers - 1U) / kReducers) * kPlanBytes;
    static constexpr uint32_t kPeerPlanUb = kLocalPlanUb + kPlanSliceBytes;
    static constexpr uint32_t kRedScanOutUb = 45056U;                    // 16 * 32 * 4 = 2048 B
    static constexpr uint32_t kRedScanCntUb = kRedScanOutUb + kRanks * kScanCompactStride * 4U; // 64 B
    // Live only before reduction. Share storage with the later final inputs.
    static constexpr uint32_t kPartitionUb = kRedScanCntUb + 64U;
    static_assert(kPartitionUb + kRanks * kScanChunkRows * 4U <= kUbBytes);
    // The reducer's owner-scan scratch is dead before any wave can be consumed.
    static constexpr uint32_t kFinalInputsUb = kRedScanOutUb;
    static constexpr uint32_t kFinalBankBytes = (kSlots + 1U) * kRowBytes;
    static constexpr uint32_t kFinalInputsEnd = kFinalInputsUb + kFinalBanks * kFinalBankBytes;
    static constexpr uint32_t kRedLutUb = kFinalInputsEnd;
    static constexpr uint32_t kRedLutBytes = 8U * kWaveInboxLutBytes;
    static_assert(kPeerPlanUb + kPlanSliceBytes <= kFinalInputsUb && kRedLutUb + kRedLutBytes <= kUbBytes);

    uint32_t entryRows_;
public:
    __aicore__ Kernel(uint64_t previousEpoch, uint32_t rows) : entryRows_(rows), epoch_(previousEpoch) {}

    __aicore__ static inline void PrefetchEpoch(LocalTensor<uint64_t> dst, GM_ADDR local,
                                                uint32_t rank, uint32_t core)
    {
        // The wave control area uses the unbiased symmetric base.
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
        // Undo peer_buffer_base()'s per-rank 1024B bias to recover the exact symmetric SHMEM heap base.
        base_ = PeerUrmaBase(rank_);
        ownBs_ = ownBs;
        peerBs_ = peerBs;
        planPitch_ = planPitch;
        // All 16 ranks share the group-wide wave count derived from maxBs.
        waves_ = Pair8Layout::WaveCount(maxBs);
        // Enable Hybrid Quad-4x4 offload on the final 64-token wave when waves_ >= 4.
        hybridActive_ = (kWaveTokens == 64U && waves_ >= 4U);
        pair8Waves_ = hybridActive_ ? (waves_ - 1U) : waves_;
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kUbBytes);

        for (uint32_t tile = 0; tile < Pair8Layout::Tiles(kRowHidden); ++tile) {
            column_ = tile * kHidden;
            RunTile(expert, destinations, plan, output, rowLimit);
        }
    }

    // Standalone 32-core pre-scan kernel launched on comm_stream right after Dispatch
    // (overlapping with MoE Grouped GEMM) so Combine starts with 0 us route-scan overhead.
    __aicore__ static inline void RunPrescan(
        GM_ADDR comm, GM_ADDR destinations, GM_ADDR counts, uint32_t experts, uint32_t rowLimit)
    {
        const uint32_t r = GetBlockIdx();
        if (r >= kReducers) {
            PipeBarrier<PIPE_ALL>();
            return;
        }
        const auto* args = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        const uint32_t rank = args->rank;
        util_set_ffts_config(args->fftsVal);
        const uint64_t base =
            reinterpret_cast<uint64_t>(args->peerMems[rank]) - uint64_t(rank) * 1024ULL + kUrmaBase;
        LocalTensor<uint8_t> ub(TPosition::VECCALC, 0U, kUbBytes);

        auto m = ub[kRedMarkerUb].ReinterpretCast<uint64_t>();
        ReadGm(m, base + EpochOff(10U), kLine, true);
        const uint64_t nextEpoch = m.GetValue(0U) + 1ULL;
        const uint32_t nextBank = uint32_t(nextEpoch & 1ULL);

        auto last = ub[0U].ReinterpretCast<int32_t>();
        GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        DataCopyPad(last, prefix[experts - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        Fence<HardEvent::MTE2_S>(EVENT_ID6);
        const uint32_t rows = uint32_t(last.GetValue(0U));

        PartitionDestinations(ub, base, r, nextBank, nextEpoch, rows, rowLimit, destinations);

        if (r == 0U) {
            auto meta = ub[kStatusUb].ReinterpretCast<uint64_t>();
            const uint64_t metaAddr = base + ScanMetaOff(nextBank, 0U);
            while (true) {
                ReadGm(meta, metaAddr, kReducers * 64U, true);
                bool ok = true;
                for (uint32_t i = 0U; i < kReducers; ++i) {
                    if (meta.GetValue(i * 8U + 4U) < nextEpoch) {
                        ok = false;
                        break;
                    }
                }
                if (ok) break;
            }
            WriteMarker(m, base + PrescanDoneOff(nextBank), nextEpoch);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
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
        // The counter is private to this AIV. A second hidden tile advances
        // from the value just published, without rereading its own store.
        ++epoch_;
        if (!epoch_) { Trap(); return; }
        bank_ = uint32_t(epoch_ & 1ULL);
        WriteMarker(m, base_ + EpochOff(core_), epoch_);
        WriteMarker(m, base_ + EpochSrcOff(core_, false), epoch_ << 1U);
        WriteMarker(m, base_ + EpochSrcOff(core_, true), (epoch_ << 1U) | 1ULL);

        if (core_ >= 42U) {
            RunStage0Stager(expert);
        } else if (core_ < 7U || core_ == 9U) {
            RunStage0Sender(expert);
        } else if (core_ == 7U) {
            RunStage1Sender(plan);
        } else if (core_ == 8U) {
            RunCoordinator();
        } else {
            RunReducer(destinations, rowLimit, plan, output);
        }

        if (core_ == 0U) {
            WaitAllConsumerDone();
            auto cm = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            for (uint32_t i = 0; i < 4U; ++i) cm.SetValue(i, epoch_);
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            // Release bank credit to all 15 remote peers (covers half-world + rank^8 + rank^12 for hybrid 4x4).
            for (uint32_t p = 0U; p < kRanks; ++p) {
                if (p == rank_) continue;
                const uint64_t dst = PeerUrmaBase(p) + CreditOff(rank_, bank_);
                DataCopy(Gm<uint64_t>(dst, true), cm, 4U);
            }
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ static constexpr uint64_t DirectOff(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kDirectOffset + uint64_t(bank) * kDirectBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RelayOff(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kRelayOffset + uint64_t(bank) * kRelayBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t StageOff(uint32_t bank, uint32_t t)
    {
        return kStageOffset + uint64_t(bank) * kStageBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RetOff(uint32_t bank, uint32_t t)
    {
        return kRetOffset + uint64_t(bank) * kRetBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t WaveInboxOff(uint32_t bank, uint32_t senderSlot, uint32_t phase, uint32_t w)
    {
        return kWaveInboxOffset + uint64_t(bank) * kWaveInboxBankBytes +
               (((uint64_t(senderSlot) * 2ULL + phase) * kMaxWaves + w) * kWaveInboxSlotBytes);
    }
    __aicore__ static constexpr uint64_t ExpertWaveStageOff(uint32_t bank, uint32_t senderCore, uint32_t phase, uint32_t w)
    {
        return kExpertWaveStageOffset + uint64_t(bank) * kExpertWaveStageBankBytes +
               (((uint64_t(senderCore) * 2ULL + phase) * kMaxWaves + w) * kWaveInboxSlotBytes);
    }
    __aicore__ static constexpr uint64_t QuadInboxOff(uint32_t bank, uint32_t quadSenderLane, uint32_t targetQuad)
    {
        return kQuadInboxOffset + uint64_t(bank) * kQuadInboxBankBytes +
               (uint64_t(targetQuad) * 4ULL + quadSenderLane) * kQuadSlotBytes;
    }
    __aicore__ static constexpr uint64_t QuadExpStageOff(uint32_t bank, uint32_t fmCore, uint32_t targetQuad)
    {
        return kQuadExpStageOffset + uint64_t(bank) * kQuadExpStageBankBytes +
               (uint64_t(fmCore) * 4ULL + targetQuad) * kQuadSlotBytes;
    }
    __aicore__ static constexpr uint64_t QuadFallbackOff(uint32_t bank, uint32_t targetQuad, uint32_t tokInWave, uint32_t k)
    {
        return kQuadFallbackOffset + uint64_t(bank) * kQuadFallbackBankBytes +
               ((uint64_t(targetQuad) * 64ULL + tokInWave) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t QuadStageOff(uint32_t bank, uint32_t rIdx, uint32_t tokInWave)
    {
        return kQuadStageOffset + uint64_t(bank) * kQuadStageBankBytes +
               (uint64_t(rIdx) * 64ULL + tokInWave) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t QuadRetOff(uint32_t bank, uint32_t rIdx, uint32_t tokInWave)
    {
        return kQuadRetOffset + uint64_t(bank) * kQuadRetBankBytes +
               (uint64_t(rIdx) * 64ULL + tokInWave) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t QuadPlanOff(uint32_t bank, uint32_t plane, uint32_t tokInWave)
    {
        return kQuadPlanOffset + uint64_t(bank) * kQuadPlanBankBytes +
               (uint64_t(plane) * 64ULL + tokInWave) * 64ULL;
    }
    __aicore__ static constexpr uint64_t QuadPlanStageOff(uint32_t bank, uint32_t plane, uint32_t tokInWave)
    {
        return kQuadPlanStageOffset + uint64_t(bank) * kQuadPlanBankBytes +
               (uint64_t(plane) * 64ULL + tokInWave) * 64ULL;
    }
    __aicore__ static constexpr uint64_t QuadPlanReadyOff(uint32_t b)
    {
        return kControlOffset + kQuadPlanReadyCtrl + uint64_t(b) * kLine;
    }
    __aicore__ static constexpr uint64_t QuadWaveDoneOff(uint32_t b, uint32_t targetQuad, uint32_t quadSenderLane)
    {
        return kControlOffset + kQuadWaveDoneCtrl + ((uint64_t(b) * 4ULL + targetQuad) * 4ULL + quadSenderLane) * kLine;
    }
    __aicore__ static constexpr uint64_t QuadStage1DoneOff(uint32_t b, uint32_t rIdx)
    {
        return kControlOffset + kQuadStage1DoneCtrl + (uint64_t(b) * 3ULL + rIdx) * kLine;
    }
    __aicore__ static constexpr uint64_t QuadStageReadyOff(uint32_t b, uint32_t fmCore, uint32_t targetQuad)
    {
        return kControlOffset + kQuadStageReadyCtrl + ((uint64_t(b) * 3ULL + fmCore) * 4ULL + targetQuad) * kLine;
    }
    __aicore__ static constexpr uint64_t EpochOff(uint32_t c) { return kControlOffset + kEpochCtrl + uint64_t(c) * kLine; }
    __aicore__ static constexpr uint64_t EpochSrcOff(uint32_t c, bool scatter)
    {
        return kControlOffset + kEpochSrcCtrl + (uint64_t(c) * 2ULL + (scatter ? 1ULL : 0ULL)) * kLine;
    }
    __aicore__ static constexpr uint64_t CreditOff(uint32_t p, uint32_t b)
    {
        return kControlOffset + kCreditCtrl + (uint64_t(p) * 2U + b) * kLine;
    }
    __aicore__ static constexpr uint64_t ConsumerDoneOff(uint32_t b, uint32_t c)
    {
        return kControlOffset + kConsumerDoneCtrl + (uint64_t(b) * kCores + c) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveRelayCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveDirectOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveDirectCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1QpOff(uint32_t b, uint32_t w, uint32_t q)
    {
        return kControlOffset + kWaveStage1Ctrl + ((uint64_t(b) * kMaxWaves + w) * kStage1Qps + q) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialDoneOff(uint32_t b, uint32_t r, uint32_t w)
    {
        return kControlOffset + kPartialDoneCtrl + ((uint64_t(b) * kMaxWaves + w) * kReducers + r) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialWaveReadyOff(uint32_t b, uint32_t w)
    {
        return kControlOffset + kPartialWaveReadyCtrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveRelayReadyCtrl + rep * kReplicaStride + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveFinalReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveFinalReadyCtrl + rep * kReplicaStride + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t StageReadyOff(uint32_t b, uint32_t senderCore, uint32_t bucket)
    {
        return kControlOffset + kStageReadyCtrl + ((uint64_t(b) * 7U + senderCore) * (2U * kMaxWaves) + bucket) * kLine;
    }
    __aicore__ static constexpr uint64_t StageW0ProgOff(uint32_t b, uint32_t senderCore)
    {
        return kControlOffset + kStageW0ProgCtrl + (uint64_t(b) * 7U + senderCore) * kLine;
    }
    __aicore__ static constexpr uint64_t PrescanDoneOff(uint32_t b)
    {
        return kControlOffset + kPrescanDoneCtrl + uint64_t(b) * kLine;
    }
    __aicore__ static constexpr uint64_t ScanMetaOff(uint32_t b, uint32_t r)
    {
        return kControlOffset + kScanMetaCtrl + (uint64_t(b) * kReducers + r) * 64ULL;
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

    // Sender IDs 0..2 address the three other ranks in the local four-card group.
    __aicore__ static constexpr bool MeshNeighbor(uint32_t senderCore) { return senderCore < 3U; }

    // Both parties have the same wave counts. Keep a dense first wave on URMA
    // so an unusually hot neighbor cannot serialize the whole relay stream.
    __aicore__ static constexpr bool FirstRelayOnMesh(uint32_t senderCore, uint32_t rows)
    {
        return MeshNeighbor(senderCore) && rows <= kWaveTokens;
    }

    __aicore__ inline uint32_t PeerForSender(uint32_t senderCore) const
    {
        const uint32_t quadBase = rank_ & ~3U;
        const uint32_t quadPos = rank_ & 3U;
        const uint32_t otherQuadBase = quadBase ^ 4U;
        if (senderCore < 3U) return quadBase + ((quadPos + senderCore + 1U) & 3U);
        // Conflict-free Latin-square rotation across the 4 Clos peers eliminates 4-to-1 lockstep incast.
        if (senderCore < 7U) return otherQuadBase + ((quadPos + (senderCore - 3U)) & 3U);
        return rank_;
    }

    __aicore__ inline void WaitScanDoneAndReadCounts()
    {
        // Each 64-byte record holds 16 owner counts followed by the epoch at byte 32.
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

    __aicore__ inline uint32_t SumOwnerCount(uint32_t owner) const
    {
        auto* meta16 = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr());
        uint32_t sum = 0U;
        for (uint32_t r = 0; r < kReducers; ++r) {
            sum += uint32_t(meta16[r * 32U + owner]);
        }
        return sum;
    }

    // A slice larger than 32 entries exists only in the full directory.
    // Gather each row once in reducer order, then scatter the UB copy.
    __aicore__ inline uint32_t CollectSkewedOwner(
        uint32_t owner, uint32_t phase, uint16_t* head, uint16_t* count, uint32_t totalIn)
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
                    ++sizes[(packed >> kWaveShift) & kWaveMask];
                }
            }
        }
        uint32_t pos[kMaxWaves];
        uint32_t total = totalIn;
        for (uint32_t w = 0; w < kMaxWaves; ++w) {
            pos[w] = total;
            head[2U * w + phase] = uint16_t(total);
            count[2U * w + phase] = uint16_t(sizes[w]);
            total += sizes[w];
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t packed = scratch[i];
            out[pos[(packed >> kWaveShift) & kWaveMask]++] = packed;
        }
        return total;
    }

    __aicore__ inline uint32_t CollectOwnerBuckets(
        uint32_t owner, uint32_t phase, uint16_t* head, uint16_t* count, uint32_t totalIn)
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
            reinterpret_cast<__ubuf__ const uint32_t*>(compact.GetPhyAddr()), out + totalIn,
            reinterpret_cast<__ubuf__ uint32_t*>(sizes.GetPhyAddr()), owner);
        Fence<HardEvent::V_S>(EVENT_ID6);
        uint32_t total = totalIn;
        if (sizes.GetValue(0U) == 0xFFFFFFFFU) {
            total = CollectSkewedOwner(owner, phase, head, count, totalIn);
        } else {
            for (uint32_t w = 0; w < waves_; ++w) {
                const uint32_t size = sizes.GetValue(w);
                head[2U * w + phase] = uint16_t(total);
                count[2U * w + phase] = uint16_t(size);
                total += size;
            }
        }
        return total;
    }

    // Copy contiguous range [cur, end) of matched expert rows into GM starting at dstRowBase
    // using 4-row ping-pong UB bursts (1 contiguous MTE3 burst per 4 rows).
    __aicore__ inline void StageWaveRows(
        GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end, uint64_t dstRowBase)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        uint32_t slot = 0U;
        uint32_t ping = 0U;
        bool inFlight[2]{false, false};
        while (cur < end) {
            if (inFlight[ping]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                inFlight[ping] = false;
            }
            uint32_t expRows[4];
            uint32_t chunk = 0U;
            while (cur < end && chunk < 4U) {
                expRows[chunk++] = mp[cur] >> 12U;
                ++cur;
            }
            const uint32_t ubBase = kPayloadUb + ping * 4U * kRowBytes;
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            auto burst = ub_[ubBase].ReinterpretCast<uint16_t>();
            const uint64_t dst = dstRowBase + uint64_t(slot) * kRowBytes;
            DataCopy(Gm<uint16_t>(dst, true), burst, chunk * kHidden);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
            inFlight[ping] = true;
            slot += chunk;
            ping ^= 1U;
        }
        for (uint32_t p = 0; p < 2U; ++p) {
            if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    // Write 512 B direct LUT for [cur, end) into waveBase and stage rows [cur, cur + stageCount).
    __aicore__ inline void StageWaveCoalescedPrefix(
        GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end, uint32_t stageCount,
        uint32_t senderCore, uint32_t phase, uint32_t w)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* lut32 = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kWqeScratchUb].GetPhyAddr());
        auto* lut8 = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWqeScratchUb].GetPhyAddr());
        for (uint32_t i = 0U; i < kWaveInboxLutBytes / sizeof(uint32_t); ++i) {
            lut32[i] = 0xFFFFFFFFU;
        }
        const uint32_t count = end - cur;
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t packed = mp[cur + i];
            const uint32_t tok = (packed >> 3U) & (kWaveTokens - 1U);
            const uint32_t k = packed & 7U;
            lut8[tok * kSlots + k] = uint8_t(i);
        }
        const uint64_t waveBase = base_ + ExpertWaveStageOff(bank_, senderCore, phase, w);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint32_t>(waveBase, true), ub_[kWqeScratchUb].ReinterpretCast<uint32_t>(),
                 kWaveInboxLutBytes / sizeof(uint32_t));
        // Overlap the 512 B LUT MTE3 write with the first ReadExpert MTE2 batch;
        // StageWaveRows drains all MTE3 operations before returning.
        StageWaveRows(expertGm, cur, cur + stageCount, waveBase + kWaveInboxLutBytes);
    }

    // Stage one (senderCore, phase, wave) contiguously: 512 B direct LUT followed by count payload rows.
    __aicore__ inline void StageWaveCoalesced(
        GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end,
        uint32_t senderCore, uint32_t phase, uint32_t w)
    {
        StageWaveCoalescedPrefix(expertGm, cur, end, end - cur, senderCore, phase, w);
    }

    template <bool direct, uint32_t slots = 2U>
    __aicore__ inline void CopyMeshWave(GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end, uint64_t inbox, uint32_t w)
    {
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        static_assert(slots == 2U || slots == 4U);
        // Both schedules use the same eight payload rows. Each wave drains
        // its own events before slots can be reused with a different width.
        constexpr uint32_t chunkRows = 8U / slots;
        static_assert(kPayloadUb + slots * chunkRows * kRowBytes <= kRouteTileUb);
        uint32_t ping = 0U;
        bool inFlight[slots]{};
        while (cur < end) {
            if (inFlight[ping]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                inFlight[ping] = false;
            }
            uint32_t expRows[chunkRows];
            uint64_t dsts[chunkRows];
            uint32_t chunk = 0U;
            while (cur < end && chunk < chunkRows) {
                const uint32_t packed = mp[cur];
                expRows[chunk] = packed >> 12U;
                const uint32_t tok = (packed >> 3U) & 511U;
                const uint32_t k = packed & 7U;
                dsts[chunk] = inbox + (direct ? DirectOff(bank_, tok, k) : RelayOff(bank_, tok, k));
                ++chunk;
                ++cur;
            }
            const uint32_t ubBase = kPayloadUb + ping * chunkRows * kRowBytes;
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(Gm<uint16_t>(dsts[c], true), buf, kHidden);
            }
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
            inFlight[ping] = true;
            ping = (ping + 1U) & (slots - 1U);
        }
        for (uint32_t p = 0; p < slots; ++p) {
            if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        const uint64_t done = direct ? WaveDirectOff(bank_, rank_, w) : WaveRelayOff(bank_, rank_, w);
        WriteMarker(m, inbox + done, (epoch_ << 1U) | 1ULL);
    }

    template <bool remote>
    __aicore__ inline void CopyDirectWaves(GM_ADDR expertAddr, uint32_t peer, uint64_t inbox, uint32_t first, uint32_t step)
    {
        uint16_t lhead[2U * kMaxWaves];
        uint16_t lcount[2U * kMaxWaves];
        CollectOwnerBuckets(peer, 1U, lhead, lcount, 0U);
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        // Use four-row groups while relay traffic is heavy. The +2 and +3
        // FM writers switch to two-row groups in the second half.
        const uint32_t limit = pair8Waves_;
        const uint32_t split = remote && core_ != 43U ? (limit + 1U) / 2U : limit;
        for (uint32_t w = first; w < split; w += step) {
            const uint32_t b = 2U * w + 1U;
            CopyMeshWave<true, 2U>(expertGm, lhead[b], lhead[b] + lcount[b], inbox, w);
        }
        if constexpr (remote) {
            for (uint32_t w = split; w < limit; ++w) {
                const uint32_t b = 2U * w + 1U;
                CopyMeshWave<true, 4U>(expertGm, lhead[b], lhead[b] + lcount[b], inbox, w);
            }
        }
    }

    // Stage one (fmCore, targetQuad) Quad-4x4 wave contiguously into QuadExpStageOff (512 B LUT + rows).
    __aicore__ inline void StageQuadWave(
        GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end,
        uint32_t fmCore, uint32_t targetQuad)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* lut32 = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kWqeScratchUb].GetPhyAddr());
        auto* lut8 = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWqeScratchUb].GetPhyAddr());
        for (uint32_t i = 0U; i < kQuadLutBytes / sizeof(uint32_t); ++i) {
            lut32[i] = 0xFFFFFFFFU;
        }
        const uint32_t count = end - cur;
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t packed = mp[cur + i];
            const uint32_t tok = (packed >> 3U) & 63U;
            const uint32_t k = packed & 7U;
            lut8[tok * kSlots + k] = uint8_t(i);
        }
        const uint64_t waveBase = base_ + QuadExpStageOff(bank_, fmCore, targetQuad);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint32_t>(waveBase, true), ub_[kWqeScratchUb].ReinterpretCast<uint32_t>(),
                 kQuadLutBytes / sizeof(uint32_t));
        StageWaveRows(expertGm, cur, end, waveBase + kQuadLutBytes);
    }

    __aicore__ inline void RunStage0Stager(GM_ADDR expertAddr)
    {
        const uint32_t idx = core_ - 42U;
        const uint32_t senderCore = idx >> 1U;
        const uint32_t myPhase = idx & 1U;  // 0 = Relay buckets, 1 = Direct buckets
        const uint32_t myPeer = PeerForSender(senderCore);
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t directOwner = myPeer;

        WaitScanDoneAndReadCounts();
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        uint16_t head[2U * kMaxWaves];
        uint16_t count[2U * kMaxWaves];
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));

        // 2-core cooperative Wave-0 Relay staging + eager Quad-4x4 staging before Pair8 Direct.
        if (myPhase == 0U) {
            CollectOwnerBuckets(relayOwner, 0U, head, count, 0U);
            const uint32_t c0 = count[0U];
            if (c0 > 0U && c0 <= kWaveInboxRows) {
                const uint32_t mid = (c0 > 4U) ? ((c0 + 1U) >> 1U) : c0;
                StageWaveCoalescedPrefix(expertGm, head[0U], head[0U] + c0, mid, senderCore, 0U, 0U);
            }
            WriteMarker(m, base_ + StageW0ProgOff(bank_, senderCore), epoch_);
            for (uint32_t w = 1U; w < pair8Waves_; ++w) {
                const uint32_t b = 2U * w;
                if (count[b] > 0U && count[b] <= kWaveInboxRows) {
                    StageWaveCoalesced(expertGm, head[b], head[b] + count[b], senderCore, 0U, w);
                }
                WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, b), epoch_);
            }
            if (hybridActive_ && MeshNeighbor(senderCore)) {
                const uint32_t peerLane = myPeer & 3U;
                const uint32_t hw = pair8Waves_;
                for (uint32_t q = 0U; q < 2U; ++q) {
                    const uint32_t owner = (q << 2U) | peerLane;
                    uint16_t qhead[2U * kMaxWaves];
                    uint16_t qcount[2U * kMaxWaves];
                    CollectOwnerBuckets(owner, 0U, qhead, qcount, 0U);
                    const uint32_t b = 2U * hw;
                    if (qcount[b] <= kQuadInboxRows) {
                        StageQuadWave(expertGm, qhead[b], qhead[b] + qcount[b], senderCore, q);
                    }
                    WriteMarker(m, base_ + QuadStageReadyOff(bank_, senderCore, q), epoch_);
                }
            }
        } else {
            CollectOwnerBuckets(relayOwner, 0U, head, count, 0U);
            const uint32_t c0 = count[0U];
            if (c0 > 4U && c0 <= kWaveInboxRows) {
                const uint32_t mid = (c0 + 1U) >> 1U;
                const uint64_t dst2 = base_ + ExpertWaveStageOff(bank_, senderCore, 0U, 0U) +
                                      kWaveInboxLutBytes + uint64_t(mid) * kRowBytes;
                StageWaveRows(expertGm, head[0U] + mid, head[0U] + c0, dst2);
            }
            WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, 0U), epoch_);

            // Stage Quad-4x4 q=2,3 BEFORE Direct waves so all 4 Quads are ready the moment FM finishes Relay.
            if (hybridActive_ && MeshNeighbor(senderCore)) {
                const uint32_t peerLane = myPeer & 3U;
                const uint32_t hw = pair8Waves_;
                for (uint32_t q = 2U; q < 4U; ++q) {
                    const uint32_t owner = (q << 2U) | peerLane;
                    uint16_t qhead[2U * kMaxWaves];
                    uint16_t qcount[2U * kMaxWaves];
                    CollectOwnerBuckets(owner, 0U, qhead, qcount, 0U);
                    const uint32_t b = 2U * hw;
                    if (qcount[b] <= kQuadInboxRows) {
                        StageQuadWave(expertGm, qhead[b], qhead[b] + qcount[b], senderCore, q);
                    }
                    WriteMarker(m, base_ + QuadStageReadyOff(bank_, senderCore, q), epoch_);
                }
            }

            CollectOwnerBuckets(directOwner, 1U, head, count, 0U);
            for (uint32_t w = 0U; w < pair8Waves_; ++w) {
                const uint32_t b = 2U * w + 1U;
                if (count[b] > 0U && count[b] <= kWaveInboxRows) {
                    StageWaveCoalesced(expertGm, head[b], head[b] + count[b], senderCore, 1U, w);
                }
                WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, b), epoch_);
            }
        }
        // Core 42 (FM peer 0 Relay stager) finishes early and helps core 9 copy odd Local Direct waves.
        if (core_ == 42U) {
            CopyDirectWaves<false>(expertAddr, rank_, base_, 1U, 2U);
        }
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void SendWaveSkewFallback(
        UrmaBatch& batch, GlobalTensor<uint16_t>& expertGm,
        uint32_t myPeer, uint32_t phase, uint32_t w, uint32_t cur, uint32_t end)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        const uint64_t ringBase = base_ + ExpertWaveStageOff(bank_, core_, phase, w) + kWaveInboxLutBytes;
        uint32_t ringSlot = 0U;
        while (cur < end) {
            if (ringSlot + 4U > kWaveInboxRows) {
                batch.QuietAll();
                ringSlot = 0U;
            }
            uint32_t expRows[4];
            uint64_t dstOffs[4];
            uint64_t srcAddrs[4];
            uint32_t chunk = 0U;
            while (cur < end && chunk < 4U) {
                const uint32_t packed = mp[cur];
                expRows[chunk] = packed >> 12U;
                const uint32_t tok = (packed >> 3U) & 511U;
                const uint32_t k = packed & 7U;
                dstOffs[chunk] = (phase == 0U) ? RelayOff(bank_, tok, k) : DirectOff(bank_, tok, k);
                srcAddrs[chunk] = ringBase + uint64_t(ringSlot + chunk) * kRowBytes;
                ++chunk;
                ++cur;
            }
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            Fence<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(Gm<uint16_t>(srcAddrs[c], true), buf, kHidden);
            }
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            for (uint32_t c = 0; c < chunk; ++c) {
                batch.EnqueuePut(myPeer, dstOffs[c], srcAddrs[c], kRowBytes);
            }
            ringSlot += chunk;
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
        }
        const uint64_t wOff = (phase == 0U) ? WaveRelayOff(bank_, rank_, w) : WaveDirectOff(bank_, rank_, w);
        batch.PublishWave(myPeer, wOff, true);
    }

    __aicore__ inline void SendQuadWaveSkewFallback(
        UrmaBatch& batch, GlobalTensor<uint16_t>& expertGm,
        uint32_t myPeer, uint32_t targetQuad, uint32_t cur, uint32_t end)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* lut32 = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kStatusUb].GetPhyAddr());
        auto* lut8 = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kStatusUb].GetPhyAddr());
        for (uint32_t i = 0U; i < kQuadLutBytes / sizeof(uint32_t); ++i) lut32[i] = 0xFFFFFFFFU;
        for (uint32_t i = cur; i < end; ++i) {
            const uint32_t packed = mp[i];
            const uint32_t tok = (packed >> 3U) & 63U;
            const uint32_t k = packed & 7U;
            lut8[tok * kSlots + k] = kQuadLutFallback;
        }
        const uint64_t lutStage = base_ + QuadExpStageOff(bank_, core_, targetQuad);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint32_t>(lutStage, true), ub_[kStatusUb].ReinterpretCast<uint32_t>(),
                 kQuadLutBytes / sizeof(uint32_t));
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        batch.EnqueuePut(myPeer, QuadInboxOff(bank_, rank_ & 3U, targetQuad), lutStage, kQuadLutBytes);

        const uint64_t ringBase = lutStage + kQuadLutBytes;
        uint32_t ringSlot = 0U;
        while (cur < end) {
            if (ringSlot + 4U > kQuadInboxRows) {
                batch.QuietAll();
                ringSlot = 0U;
            }
            uint32_t expRows[4];
            uint64_t dstOffs[4];
            uint64_t srcAddrs[4];
            uint32_t chunk = 0U;
            while (cur < end && chunk < 4U) {
                const uint32_t packed = mp[cur];
                expRows[chunk] = packed >> 12U;
                const uint32_t tokInWave = (packed >> 3U) & 63U;
                const uint32_t k = packed & 7U;
                dstOffs[chunk] = QuadFallbackOff(bank_, targetQuad, tokInWave, k);
                srcAddrs[chunk] = ringBase + uint64_t(ringSlot + chunk) * kRowBytes;
                ++chunk;
                ++cur;
            }
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            Fence<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(Gm<uint16_t>(srcAddrs[c], true), buf, kHidden);
            }
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            for (uint32_t c = 0; c < chunk; ++c) {
                batch.EnqueuePut(myPeer, dstOffs[c], srcAddrs[c], kRowBytes);
            }
            ringSlot += chunk;
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
        }
        batch.PublishWave(myPeer, QuadWaveDoneOff(bank_, targetQuad, rank_ & 3U), false);
    }

    __aicore__ inline void CopyLocalQuadWave(
        GlobalTensor<uint16_t>& expertGm, uint32_t targetQuad, uint32_t cur, uint32_t end)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* lut32 = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kWqeScratchUb].GetPhyAddr());
        auto* lut8 = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWqeScratchUb].GetPhyAddr());
        for (uint32_t i = 0U; i < kQuadLutBytes / sizeof(uint32_t); ++i) lut32[i] = 0xFFFFFFFFU;
        const uint32_t count = end - cur;
        const bool useInbox = (count <= kQuadInboxRows);
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t packed = mp[cur + i];
            const uint32_t tok = (packed >> 3U) & 63U;
            const uint32_t k = packed & 7U;
            lut8[tok * kSlots + k] = useInbox ? uint8_t(i) : kQuadLutFallback;
        }
        const uint64_t inboxBase = base_ + QuadInboxOff(bank_, rank_ & 3U, targetQuad);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint32_t>(inboxBase, true), ub_[kWqeScratchUb].ReinterpretCast<uint32_t>(),
                 kQuadLutBytes / sizeof(uint32_t));
        Fence<HardEvent::MTE3_S>(EVENT_ID6);

        uint32_t slot = 0U;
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
                const uint32_t tokInWave = (packed >> 3U) & 63U;
                const uint32_t k = packed & 7U;
                dsts[chunk] = useInbox ? (inboxBase + kQuadLutBytes + uint64_t(slot + chunk) * kRowBytes)
                                       : (base_ + QuadFallbackOff(bank_, targetQuad, tokInWave, k));
                ++chunk;
                ++cur;
            }
            const uint32_t ubBase = kPayloadUb + ping * 4U * kRowBytes;
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(Gm<uint16_t>(dsts[c], true), buf, kHidden);
            }
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
            inFlight[ping] = true;
            slot += chunk;
            ping ^= 1U;
        }
        for (uint32_t p = 0; p < 2U; ++p) {
            if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        WriteMarker(m, base_ + QuadWaveDoneOff(bank_, targetQuad, rank_ & 3U), epoch_ << 1U);
    }

    __aicore__ inline void RunStage0Sender(GM_ADDR expertAddr)
    {
        const bool isLocal = (core_ == 9U);
        const uint32_t myPeer = PeerForSender(core_);
        const uint32_t qp = (core_ < 3U) ? 0U : (core_ - 3U);
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t directOwner = myPeer;

        WaitScanDoneAndReadCounts();
        uint16_t head[2U * kMaxWaves];
        uint16_t count[2U * kMaxWaves];
        // Collect Relay routes immediately; defer Direct route read until after Relay phase.
        CollectOwnerBuckets(relayOwner, 0U, head, count, 0U);
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());

        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));

        if (isLocal) {
            auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            // Core 42 handles odd self DIRECT waves for Pair8 waves.
            constexpr uint32_t phases = 2U;
            for (uint32_t phase = 0; phase < phases; ++phase) {
                if (phase == 1U) {
                    CollectOwnerBuckets(directOwner, 1U, head, count, 0U);
                }
                const uint32_t wStep = (phase == 1U) ? 2U : 1U;
                for (uint32_t w = 0; w < pair8Waves_; w += wStep) {
                    uint32_t cur = head[2U * w + phase];
                    const uint32_t end = cur + count[2U * w + phase];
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
                            const uint32_t k = packed & 7U;
                            dsts[chunk] = base_ + (phase == 0U ? RelayOff(bank_, tok, k) : DirectOff(bank_, tok, k));
                            ++chunk;
                            ++cur;
                        }
                        const uint32_t ubBase = kPayloadUb + ping * 4U * kRowBytes;
                        for (uint32_t c = 0; c < chunk; ++c) {
                            auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                            ReadExpert(buf, expertGm, expRows[c]);
                        }
                        SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                        WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                        for (uint32_t c = 0; c < chunk; ++c) {
                            auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                            DataCopy(Gm<uint16_t>(dsts[c], true), buf, kHidden);
                        }
                        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                        inFlight[ping] = true;
                        ping ^= 1U;
                    }
                    for (uint32_t p = 0; p < 2U; ++p) {
                        if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
                    }
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    const uint64_t wOff = (phase == 0U) ? WaveRelayOff(bank_, rank_, w) : WaveDirectOff(bank_, rank_, w);
                    WriteMarker(m, base_ + wOff, (epoch_ << 1U) | 1ULL);
                }
                // Copy local Quad-4x4 wave immediately after Relay (BEFORE Direct) so Quad Stage-1
                // overlaps completely with Pair8 Direct.
                if (phase == 0U && hybridActive_) {
                    const uint32_t myLane = rank_ & 3U;
                    const uint32_t hw = pair8Waves_;
                    for (uint32_t q = 0U; q < 4U; ++q) {
                        const uint32_t owner = (q << 2U) | myLane;
                        uint16_t qhead[2U * kMaxWaves];
                        uint16_t qcount[2U * kMaxWaves];
                        CollectOwnerBuckets(owner, 0U, qhead, qcount, 0U);
                        const uint32_t b = 2U * hw;
                        CopyLocalQuadWave(expertGm, q, qhead[b], qhead[b] + qcount[b]);
                    }
                }
            }
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
            return;
        }

        // Wave-coalesced URMA Stage-0 sender (cores 0..2 FM + cores 3..6 Clos).
        WaitCredit(myPeer);
        UrmaBatch batch;
        batch.Init(base_, rank_, core_, qp, ub_[kWqeScratchUb]);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        const uint32_t mySlot = rank_ & 7U;

        // Pair8 waves (0..pair8Waves_-1): Clos senders skip the hybrid Quad-4x4 wave completely.
        // FM senders insert the Quad-4x4 wave BETWEEN Relay and Direct so Quad Reduce + 3-partner
        // Clos Stage-1 overlap 100% with Pair8 Direct (eliminating the end-of-kernel Quad tail).
        for (uint32_t phase = 0U; phase < 2U; ++phase) {
            if (phase == 1U) {
                CollectOwnerBuckets(directOwner, 1U, head, count, 0U);
            }
            for (uint32_t w = 0U; w < pair8Waves_; ++w) {
                const uint32_t b = 2U * w + phase;
                const uint32_t c = count[b];
                const uint64_t wOff = (phase == 0U) ? WaveRelayOff(bank_, rank_, w) : WaveDirectOff(bank_, rank_, w);
                if (phase == 0U && w == 0U) {
                    const uint64_t pAddr = base_ + StageW0ProgOff(bank_, core_);
                    do {
                        ReadGm(m, pAddr, kLine, true);
                    } while (m.GetValue(0U) < epoch_);
                    if (c > 4U && c <= kWaveInboxRows) {
                        const uint32_t mid = (c + 1U) >> 1U;
                        const uint32_t bytes1 = kWaveInboxLutBytes + mid * kRowBytes;
                        const uint64_t rOff = WaveInboxOff(bank_, mySlot, 0U, 0U);
                        const uint64_t sAddr = base_ + ExpertWaveStageOff(bank_, core_, 0U, 0U);
                        batch.EnqueuePut(myPeer, rOff, sAddr, bytes1);
                        batch.FlushBatch();
                        const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, 0U);
                        do {
                            ReadGm(m, rAddr, kLine, true);
                        } while (m.GetValue(0U) < epoch_);
                        batch.EnqueuePut(myPeer, rOff + bytes1, sAddr + bytes1, (c - mid) * kRowBytes);
                        batch.PublishWave(myPeer, wOff, false);
                        continue;
                    }
                }
                const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, b);
                do {
                    ReadGm(m, rAddr, kLine, true);
                } while (m.GetValue(0U) < epoch_);
                if (c == 0U) {
                    batch.PublishWave(myPeer, wOff, true);
                } else if (c <= kWaveInboxRows) {
                    batch.EnqueuePut(myPeer,
                                     WaveInboxOff(bank_, mySlot, phase, w),
                                     base_ + ExpertWaveStageOff(bank_, core_, phase, w),
                                     kWaveInboxLutBytes + c * kRowBytes);
                    batch.PublishWave(myPeer, wOff, false);
                } else {
                    SendWaveSkewFallback(batch, expertGm, myPeer, phase, w, head[b], head[b] + c);
                }
            }
            // FM senders (cores 0..2) send all 4 Quads for the hybrid Quad-4x4 wave RIGHT AFTER Relay.
            if (phase == 0U && hybridActive_ && MeshNeighbor(core_)) {
                const uint32_t peerLane = myPeer & 3U;
                const uint32_t myLane = rank_ & 3U;
                const uint32_t hw = pair8Waves_;
                for (uint32_t q = 0U; q < 4U; ++q) {
                    const uint32_t owner = (q << 2U) | peerLane;
                    uint16_t qhead[2U * kMaxWaves];
                    uint16_t qcount[2U * kMaxWaves];
                    CollectOwnerBuckets(owner, 0U, qhead, qcount, 0U);
                    const uint64_t rAddr = base_ + QuadStageReadyOff(bank_, core_, q);
                    do {
                        ReadGm(m, rAddr, kLine, true);
                    } while (m.GetValue(0U) < epoch_);
                    const uint32_t b = 2U * hw;
                    const uint32_t c = qcount[b];
                    if (c <= kQuadInboxRows) {
                        batch.EnqueuePut(myPeer,
                                         QuadInboxOff(bank_, myLane, q),
                                         base_ + QuadExpStageOff(bank_, core_, q),
                                         kQuadLutBytes + c * kRowBytes);
                        batch.PublishWave(myPeer, QuadWaveDoneOff(bank_, q, myLane), false);
                    } else {
                        SendQuadWaveSkewFallback(batch, expertGm, myPeer, q, qhead[b], qhead[b] + c);
                    }
                }
            }
        }
        batch.QuietAll();
        if (core_ != 0U) {
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
        }
    }

    __aicore__ inline void RunStage1Sender(GM_ADDR planAddr)
    {
        const uint32_t partner = rank_ ^ 8U;
        WaitCredit(partner);
        // Stripe Stage-1 across all 4 idle Clos QPs (qp 4..7) with contiguous run coalescing.
        UrmaBatch batches[kStage1Qps];
        for (uint32_t q = 0U; q < kStage1Qps; ++q) {
            batches[q].Init(base_, rank_, core_, 4U + q, ub_[kReturnWqeUb + q * kStage1QpScratchBytes]);
        }
        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        auto planBuf = ub_[kStage1PlanUb].ReinterpretCast<uint32_t>();
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        auto* planPtr = reinterpret_cast<__ubuf__ const uint32_t*>(planBuf.GetPhyAddr());

        // Hybrid Quad-4x4: exchange 8 KB of wave-hw plan weights with rank^4 at t=0 over qp=7.
        if (hybridActive_) {
            const uint32_t quadPeer = rank_ ^ 4U;
            const uint32_t diagPeer = rank_ ^ 12U;
            WaitCredit(quadPeer);
            WaitCredit(diagPeer);
            const uint32_t hwT0 = pair8Waves_ * 64U;
            const uint32_t ownN = hwT0 < ownBs_ ? ((ownBs_ - hwT0) < 64U ? (ownBs_ - hwT0) : 64U) : 0U;
            const uint32_t peerN = hwT0 < peerBs_ ? ((peerBs_ - hwT0) < 64U ? (peerBs_ - hwT0) : 64U) : 0U;
            if (ownN != 0U) {
                Fence<HardEvent::S_MTE2>(EVENT_ID6);
                DataCopy(planBuf.ReinterpretCast<int32_t>(), plansGm[hwT0 * 16U], ownN * 16U);
                Fence<HardEvent::MTE2_MTE3>(EVENT_ID6);
                DataCopy(Gm<int32_t>(base_ + QuadPlanStageOff(bank_, 0U, 0U), true),
                         planBuf.ReinterpretCast<int32_t>(), ownN * 16U);
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
            }
            if (peerN != 0U) {
                Fence<HardEvent::S_MTE2>(EVENT_ID6);
                DataCopy(planBuf.ReinterpretCast<int32_t>(), plansGm[(planPitch_ + hwT0) * 16U], peerN * 16U);
                Fence<HardEvent::MTE2_MTE3>(EVENT_ID6);
                DataCopy(Gm<int32_t>(base_ + QuadPlanStageOff(bank_, 1U, 0U), true),
                         planBuf.ReinterpretCast<int32_t>(), peerN * 16U);
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
            }
            batches[3U].EnqueuePut(quadPeer, QuadPlanOff(bank_, 0U, 0U),
                                   base_ + QuadPlanStageOff(bank_, 0U, 0U), uint32_t(kQuadPlanBankBytes));
            batches[3U].PublishWave(quadPeer, QuadPlanReadyOff(bank_), true);
        }

        for (uint32_t w = 0U; w < pair8Waves_; ++w) {
            const uint32_t t0 = w * kWaveTokens;
            const uint32_t n = t0 < peerBs_ ? ((peerBs_ - t0) < kWaveTokens ? (peerBs_ - t0) : kWaveTokens) : 0U;
            uint16_t runBeg[kStage1Qps][kWaveTokens / kStage1Qps];
            uint16_t runLen[kStage1Qps][kWaveTokens / kStage1Qps];
            uint32_t runCnt[kStage1Qps]{};
            if (n != 0U) {
                Fence<HardEvent::S_MTE2>(EVENT_ID6);
                DataCopy(planBuf.ReinterpretCast<int32_t>(), plansGm[(planPitch_ + t0) * 16U], n * 16U);
                Fence<HardEvent::MTE2_S>(EVENT_ID6);
                for (uint32_t q = 0U; q < kStage1Qps; ++q) {
                    const uint32_t beg = (q * n) / kStage1Qps;
                    const uint32_t end = ((q + 1U) * n) / kStage1Qps;
                    uint32_t t = beg;
                    while (t < end) {
                        while (t < end && (planPtr[16U * t] >> 8U) == 0U) ++t;
                        const uint32_t rb = t;
                        while (t < end && (planPtr[16U * t] >> 8U) != 0U) ++t;
                        if (t > rb) {
                            const uint32_t r = runCnt[q]++;
                            runBeg[q][r] = uint16_t(rb);
                            runLen[q][r] = uint16_t(t - rb);
                        }
                    }
                }
            }
            const uint64_t readyAddr = base_ + PartialWaveReadyOff(bank_, w);
            do {
                ReadGm(m, readyAddr, kLine, true);
            } while (m.GetValue(0U) < epoch_);

            for (uint32_t q = 0U; q < kStage1Qps; ++q) {
                for (uint32_t r = 0U; r < runCnt[q]; ++r) {
                    const uint32_t tok = t0 + uint32_t(runBeg[q][r]);
                    const uint32_t bytes = uint32_t(runLen[q][r]) * kRowBytes;
                    batches[q].EnqueuePut(partner, RetOff(bank_, tok), base_ + StageOff(bank_, tok), bytes);
                }
                batches[q].PublishWave(partner, WaveStage1QpOff(bank_, w, q), true);
            }
        }
        // Hybrid Quad-4x4 Stage-1: 3 contiguous 512 KB WQEs to rank^4 (qp4), rank^8 (qp5), rank^12 (qp6).
        if (hybridActive_) {
            const uint32_t hw = pair8Waves_;
            const uint64_t readyAddr = base_ + PartialWaveReadyOff(bank_, hw);
            do {
                ReadGm(m, readyAddr, kLine, true);
            } while (m.GetValue(0U) < epoch_);
            for (uint32_t rIdx = 0U; rIdx < 3U; ++rIdx) {
                const uint32_t qPartner = rank_ ^ ((rIdx + 1U) << 2U);
                batches[rIdx].EnqueuePut(qPartner, QuadRetOff(bank_, rIdx, 0U),
                                         base_ + QuadStageOff(bank_, rIdx, 0U), 64U * kRowBytes);
                batches[rIdx].PublishWave(qPartner, QuadStage1DoneOff(bank_, rIdx), true);
            }
        }
        for (uint32_t q = 0U; q < kStage1Qps; ++q) {
            batches[q].QuietAll();
        }
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void PublishReplicasValue(uint64_t baseOff, uint64_t value)
    {
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        for (uint32_t i = 0U; i < 4U; ++i) m.SetValue(i, value);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        for (uint32_t rep = 0; rep < kReadyReplicas; ++rep) {
            DataCopy(Gm<uint64_t>(base_ + baseOff + rep * kReplicaStride, true), m, 4U);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    // Only the second of the two monotone ready cursors publishes this wave,
    // embedding the 8-bit direct coalesced sender mask in the low bits.
    __aicore__ inline void PublishFinal(uint32_t w, uint32_t directMask)
    {
        PublishReplicasValue(WaveFinalReadyOff(bank_, w, 0U), (epoch_ << 16U) | uint64_t(directMask));
    }

    __aicore__ inline void RunCoordinator()
    {
        auto epMark = ub_[kEpochMarkerUb].ReinterpretCast<uint64_t>();
        for (uint32_t i = 0; i < 4U; ++i) epMark.SetValue(i, epoch_);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);

        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint32_t halfBase = rank_ & ~7U;
        const uint64_t waveEpoch = epoch_ << 1U;
        uint32_t relayW = 0U, directW = 0U, stage1W = 0U, partialW = 0U;
        uint32_t directMask[kMaxWaves]{};

        while (relayW < waves_ || directW < waves_ || stage1W < waves_ || partialW < waves_) {
            if (relayW < pair8Waves_) {
                ReadGm(st, base_ + WaveRelayOff(bank_, halfBase, relayW), 8U * kLine, true);
                bool ok = true;
                uint32_t coalesced = 0U;
                for (uint32_t i = 0; i < 8U; ++i) {
                    const uint64_t v = st.GetValue(i * (kLine / sizeof(uint64_t)));
                    if (v < waveEpoch) { ok = false; break; }
                    if ((v & 1ULL) == 0ULL) coalesced |= (1U << i);
                }
                if (ok) {
                    PublishReplicasValue(WaveRelayReadyOff(bank_, relayW, 0U), (epoch_ << 16U) | uint64_t(coalesced));
                    ++relayW;
                }
            } else if (hybridActive_ && relayW == pair8Waves_) {
                // Quad-4x4 hybrid wave: wait for all 4 intra-Quad senders across all 4 target Quads + QuadPlan.
                ReadGm(st, base_ + QuadPlanReadyOff(bank_), kLine, true);
                bool ok = (st.GetValue(0U) >= waveEpoch);
                if (ok) {
                    ReadGm(st, base_ + QuadWaveDoneOff(bank_, 0U, 0U), 16U * kLine, true);
                    for (uint32_t i = 0U; i < 16U; ++i) {
                        if (st.GetValue(i * (kLine / sizeof(uint64_t))) < waveEpoch) { ok = false; break; }
                    }
                }
                if (ok) {
                    PublishReplicasValue(WaveRelayReadyOff(bank_, relayW, 0U), epoch_ << 16U);
                    ++relayW;
                }
            }
            if (directW < pair8Waves_) {
                ReadGm(st, base_ + WaveDirectOff(bank_, halfBase, directW), 8U * kLine, true);
                bool ok = true;
                uint32_t coalesced = 0U;
                for (uint32_t i = 0; i < 8U; ++i) {
                    const uint64_t v = st.GetValue(i * (kLine / sizeof(uint64_t)));
                    if (v < waveEpoch) { ok = false; break; }
                    if ((v & 1ULL) == 0ULL) coalesced |= (1U << i);
                }
                if (ok) {
                    directMask[directW] = coalesced;
                    if (directW < stage1W) PublishFinal(directW, coalesced);
                    ++directW;
                }
            } else if (hybridActive_ && directW == pair8Waves_) {
                const uint32_t myQuad = rank_ >> 2U;
                ReadGm(st, base_ + QuadWaveDoneOff(bank_, myQuad, 0U), 4U * kLine, true);
                bool ok = true;
                for (uint32_t i = 0U; i < 4U; ++i) {
                    if (st.GetValue(i * (kLine / sizeof(uint64_t))) < waveEpoch) { ok = false; break; }
                }
                if (ok) {
                    directMask[directW] = 0U;
                    if (directW < stage1W) PublishFinal(directW, 0U);
                    ++directW;
                }
            }
            if (stage1W < pair8Waves_) {
                ReadGm(st, base_ + WaveStage1QpOff(bank_, stage1W, 0U), kStage1Qps * kLine, true);
                bool ok = true;
                for (uint32_t q = 0U; q < kStage1Qps; ++q) {
                    if (st.GetValue(q * (kLine / sizeof(uint64_t))) < waveEpoch) { ok = false; break; }
                }
                if (ok) {
                    if (stage1W < directW) PublishFinal(stage1W, directMask[stage1W]);
                    ++stage1W;
                }
            } else if (hybridActive_ && stage1W == pair8Waves_) {
                ReadGm(st, base_ + QuadStage1DoneOff(bank_, 0U), 3U * kLine, true);
                bool ok = true;
                for (uint32_t rIdx = 0U; rIdx < 3U; ++rIdx) {
                    if (st.GetValue(rIdx * (kLine / sizeof(uint64_t))) < waveEpoch) { ok = false; break; }
                }
                if (ok) {
                    if (stage1W < directW) PublishFinal(stage1W, 0U);
                    ++stage1W;
                }
            }
            if (partialW < waves_) {
                ReadGm(st, base_ + PartialDoneOff(bank_, 0U, partialW), kReducers * kLine, true);
                bool ok = true;
                for (uint32_t r = 0; r < kReducers; ++r) {
                    if (st.GetValue(r * (kLine / sizeof(uint64_t))) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    DataCopy(Gm<uint64_t>(base_ + PartialWaveReadyOff(bank_, partialW), true), epMark, 4U);
                    ++partialW;
                }
            }
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void LoadQuadLuts(uint32_t targetQuad)
    {
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        for (uint32_t s = 0U; s < 4U; ++s) {
            auto dst = ub_[kRedLutUb + s * kQuadLutBytes].ReinterpretCast<uint32_t>();
            DataCopy(dst, Gm<uint32_t>(base_ + QuadInboxOff(bank_, s, targetQuad), true),
                     kQuadLutBytes / sizeof(uint32_t));
        }
        Fence<HardEvent::MTE2_S>(EVENT_ID6);
    }

    __aicore__ inline void AccumQuadRows(uint32_t targetQuad, uint32_t tokInWave, const float* weights)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto* luts = reinterpret_cast<__ubuf__ const uint8_t*>(ub_[kRedLutUb].GetPhyAddr());
        for (uint32_t k = 0U; k < kSlots; ++k) {
            const uint32_t lutIdx = tokInWave * kSlots + k;
            uint64_t rowAddr = 0ULL;
            for (uint32_t s = 0U; s < 4U; ++s) {
                const uint8_t idx = luts[s * kQuadLutBytes + lutIdx];
                if (idx < kQuadInboxRows) {
                    rowAddr = base_ + QuadInboxOff(bank_, s, targetQuad) + kQuadLutBytes +
                              uint64_t(idx) * kRowBytes;
                    break;
                }
                if (idx == kQuadLutFallback) {
                    rowAddr = base_ + QuadFallbackOff(bank_, targetQuad, tokInWave, k);
                    break;
                }
            }
            if (!rowAddr) continue;
            const uint32_t al = queue_.Acquire();
            auto inA = ub_[kRedInputsUb + al * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(inA, Gm<uint16_t>(rowAddr, true), kHidden);
            queue_.Loaded(al);
            queue_.WaitLoaded(al);
            WeightedAdd(reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                        weights[k]);
            PipeBarrier<PIPE_V>();
            queue_.Release(al);
        }
    }

    __aicore__ inline void RunHybridPartialWave(uint32_t r, uint32_t hw, LocalTensor<int32_t>& peerPlans)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        const uint32_t myQuad = rank_ >> 2U;
        for (uint32_t rIdx = 0U; rIdx < 3U; ++rIdx) {
            const uint32_t targetQuad = myQuad ^ (rIdx + 1U);
            LoadQuadLuts(targetQuad);
            for (uint32_t sub = 0U; sub < 2U; ++sub) {
                const uint32_t tokInWave = sub * kReducers + r;
                const uint32_t tok = hw * 64U + tokInWave;
                float wArr[kSlots]{};
                if (rIdx == 1U) {
                    if (tok < peerBs_) {
                        auto planBuf = peerPlans[(tok / kReducers) * kPlanWords];
                        auto wf = planBuf[8U].ReinterpretCast<float>();
                        for (uint32_t k = 0U; k < kSlots; ++k) wArr[k] = wf.GetValue(k);
                    }
                } else {
                    auto qPlan = ub_[kRedOutUb].ReinterpretCast<int32_t>();
                    ReadGm(qPlan, base_ + QuadPlanOff(bank_, rIdx == 0U ? 0U : 1U, tokInWave), kPlanBytes, true);
                    auto wf = qPlan[8U].ReinterpretCast<float>();
                    for (uint32_t k = 0U; k < kSlots; ++k) wArr[k] = wf.GetValue(k);
                }
                Duplicate(accum, 0.0f, kHidden);
                PipeBarrier<PIPE_V>();
                AccumQuadRows(targetQuad, tokInWave, wArr);
                Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
                Fence<HardEvent::V_MTE3>(EVENT_ID6);
                DataCopy(Gm<uint16_t>(base_ + QuadStageOff(bank_, rIdx, tokInWave), true),
                         outEl.ReinterpretCast<uint16_t>(), kHidden);
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
            }
        }
    }

    __aicore__ inline void RunHybridFinalWave(
        uint32_t r, uint32_t hw, LocalTensor<int32_t>& localPlans, GlobalTensor<uint16_t>& outputGm)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        const uint32_t myQuad = rank_ >> 2U;
        LoadQuadLuts(myQuad);
        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            const uint32_t tokInWave = sub * kReducers + r;
            const uint32_t tok = hw * 64U + tokInWave;
            if (tok >= ownBs_) break;
            auto planBuf = localPlans[(tok / kReducers) * kPlanWords];
            auto wf = planBuf[8U].ReinterpretCast<float>();
            float wArr[kSlots];
            for (uint32_t k = 0U; k < kSlots; ++k) wArr[k] = wf.GetValue(k);
            Duplicate(accum, 0.0f, kHidden);
            PipeBarrier<PIPE_V>();
            // Sum own Quad's direct expert rows weighted by localPlans.
            AccumQuadRows(myQuad, tokInWave, wArr);
            // Add the 3 compressed remote-Quad partial sums (weight 1.0).
            for (uint32_t rIdx = 0U; rIdx < 3U; ++rIdx) {
                const uint32_t al = queue_.Acquire();
                auto inA = ub_[kRedInputsUb + al * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(inA, Gm<uint16_t>(base_ + QuadRetOff(bank_, rIdx, tokInWave), true), kHidden);
                queue_.Loaded(al);
                queue_.WaitLoaded(al);
                WeightedAdd(reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()), 1.0f);
                PipeBarrier<PIPE_V>();
                queue_.Release(al);
            }
            Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
            Fence<HardEvent::V_MTE3>(EVENT_ID6);
            DataCopy(outputGm[uint64_t(tok) * kRowHidden + column_], outEl.ReinterpretCast<uint16_t>(), ValidWidth());
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
    }

    __aicore__ inline void LoadWaveLuts(uint32_t phase, uint32_t w, uint32_t coalescedMask)
    {
        if (!coalescedMask) return;
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        for (uint32_t cm = coalescedMask; cm; cm &= cm - 1U) {
            const uint32_t s = __builtin_ctz(cm);
            auto dst = ub_[kRedLutUb + s * kWaveInboxLutBytes].ReinterpretCast<uint32_t>();
            DataCopy(dst, Gm<uint32_t>(base_ + WaveInboxOff(bank_, s, phase, w), true),
                     kWaveInboxLutBytes / sizeof(uint32_t));
        }
        Fence<HardEvent::MTE2_S>(EVENT_ID6);
    }

    __aicore__ inline uint64_t ResolveRowAddr(
        uint32_t phase, uint32_t w, uint32_t tok, uint32_t k, uint32_t coalescedMask) const
    {
        if (coalescedMask) {
            const uint32_t lutIdx = (tok & (kWaveTokens - 1U)) * kSlots + k;
            auto* luts = reinterpret_cast<__ubuf__ const uint8_t*>(ub_[kRedLutUb].GetPhyAddr());
            for (uint32_t cm = coalescedMask; cm; cm &= cm - 1U) {
                const uint32_t s = __builtin_ctz(cm);
                const uint32_t rowIdx = uint32_t(luts[s * kWaveInboxLutBytes + lutIdx]);
                if (rowIdx < kWaveInboxRows) {
                    return base_ + WaveInboxOff(bank_, s, phase, w) + kWaveInboxLutBytes +
                           uint64_t(rowIdx) * kRowBytes;
                }
            }
        }
        return base_ + (phase == 0U ? RelayOff(bank_, tok, k) : DirectOff(bank_, tok, k));
    }

    __aicore__ inline void ReduceMask(
        uint32_t mask, uint32_t w, uint32_t tok, uint32_t coalescedMask, LocalTensor<float>& weights)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        while (mask) {
            const uint32_t a = __builtin_ctz(mask);
            mask &= mask - 1U;
            const uint32_t al = queue_.Acquire();
            auto inA = ub_[kRedInputsUb + al * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(inA, Gm<uint16_t>(ResolveRowAddr(0U, w, tok, a, coalescedMask), true), kHidden);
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
            DataCopy(inB, Gm<uint16_t>(ResolveRowAddr(0U, w, tok, b, coalescedMask), true), kHidden);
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

    __aicore__ inline void IssueFinalInputs(
        uint32_t w, uint32_t tok, uint32_t masks, uint32_t coalescedMask, uint32_t offset)
    {
        auto inputs = ub_[offset].ReinterpretCast<uint16_t>();
        const uint32_t directMask = masks & 255U;
        const bool needPartial = (masks >> 8U) != 0U;
        for (uint32_t pending = directMask; pending; pending &= pending - 1U) {
            const uint32_t k = __builtin_ctz(pending);
            DataCopy(inputs[k * kHidden], Gm<uint16_t>(ResolveRowAddr(1U, w, tok, k, coalescedMask)), kHidden);
        }
        if (needPartial) {
            DataCopy(inputs[kSlots * kHidden], Gm<uint16_t>(base_ + RetOff(bank_, tok)), kHidden);
        }
    }

    __aicore__ inline void FinishFinal(uint32_t tok, uint32_t masks, uint32_t offset,
                                      LocalTensor<float> weights, GlobalTensor<uint16_t>& outputGm)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto* rows = reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[offset].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        uint32_t directMask = masks & 255U;
        const bool needPartial = (masks >> 8U) != 0U;
        while (directMask) {
            const uint32_t a = __builtin_ctz(directMask);
            directMask &= directMask - 1U;
            if (directMask) {
                const uint32_t b = __builtin_ctz(directMask);
                directMask &= directMask - 1U;
                Pair8Reduce::AddTwo(sum, rows + a * kHidden, rows + b * kHidden,
                                    weights.GetValue(a), weights.GetValue(b));
            } else {
                WeightedAdd(sum, rows + a * kHidden, weights.GetValue(a));
            }
            PipeBarrier<PIPE_V>();
        }
        if (needPartial) {
            WeightedAdd(sum, rows + kSlots * kHidden, 1.0f);
            PipeBarrier<PIPE_V>();
        }
        Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(outputGm[uint64_t(tok) * kRowHidden + column_], outEl.ReinterpretCast<uint16_t>(), ValidWidth());
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ static inline void PartitionDestinations(
        LocalTensor<uint8_t>& ub, uint64_t base, uint32_t r, uint32_t bank, uint64_t targetEpoch,
        uint32_t rows, uint32_t rowLimit, GM_ADDR destAddr)
    {
        if (rows > rowLimit) { Trap(); return; }
        const uint32_t beg = (r * rows) / kReducers;
        const uint32_t end = ((r + 1U) * rows) / kReducers;
        if (end - beg > kScanMaxPerReducer) { Trap(); return; }

        auto metaBuf = ub[kRedScanCntUb].ReinterpretCast<uint64_t>();
        auto* cntPtr = reinterpret_cast<__ubuf__ uint16_t*>(metaBuf.GetPhyAddr());
        auto* meta64 = reinterpret_cast<__ubuf__ uint64_t*>(metaBuf.GetPhyAddr());
        for (uint32_t i = 0; i < 8U; ++i) meta64[i] = 0ULL;

        if (end > beg) {
            GlobalTensor<int32_t> destGm;
            destGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(destAddr));
            auto tile = ub[0U].ReinterpretCast<int32_t>();
            if (end - beg <= kScanChunkRows) {
                const uint32_t n = end - beg;
                Fence<HardEvent::S_MTE2>(EVENT_ID6);
                DataCopyPad(tile, destGm[3U * beg], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                Fence<HardEvent::MTE2_V>(EVENT_ID6);
                asc_vf_call<PartitionRoutes>(dim3(32),
                    reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(ub[kPartitionUb].GetPhyAddr()), cntPtr, beg, n);
                Fence<HardEvent::V_S>(EVENT_ID6);
                Fence<HardEvent::S_MTE3>(EVENT_ID6);
                for (uint32_t o = 0U; o < kRanks; ++o) {
                    const uint32_t c = cntPtr[o];
                    if (c == 0U) continue;
                    const uint64_t dst = c <= kScanCompactStride ? ScanCompactOff(bank, o, r)
                                                                 : ScanDataOff(bank, o, r);
                    auto slice = ub[kPartitionUb + o * kScanChunkRows * 4U].ReinterpretCast<uint32_t>();
                    DataCopy(Gm<uint32_t>(base + dst, true), slice, (c + 7U) & ~7U);
                }
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
            } else {
                // Retain the streaming path for slices of 257..2048 rows.
                uint32_t flushed[kRanks]{};
                uint32_t localCnt[kRanks]{};
                auto* tp = reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr());
                auto* outPtr = reinterpret_cast<__ubuf__ uint32_t*>(ub[kRedScanOutUb].GetPhyAddr());
                for (uint32_t off = beg; off < end; off += kScanChunkRows) {
                    const uint32_t n = (end - off < kScanChunkRows) ? (end - off) : kScanChunkRows;
                    Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    DataCopyPad(tile, destGm[3U * off], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                    Fence<HardEvent::MTE2_S>(EVENT_ID6);
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t owner = uint32_t(tp[3U * i]);
                        const uint32_t tok = uint32_t(tp[3U * i + 1U]);
                        const uint32_t k = uint32_t(tp[3U * i + 2U]);
                        const uint32_t packed = ((off + i) << 12U) | (tok << 3U) | k;
                        if (localCnt[owner] == kScanCompactStride) {
                            Fence<HardEvent::S_MTE3>(EVENT_ID6);
                            auto slice = ub[kRedScanOutUb + owner * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                            DataCopy(Gm<uint32_t>(base + ScanDataOff(bank, owner, r) + uint64_t(flushed[owner]) * 4ULL, true),
                                     slice, kScanCompactStride);
                            Fence<HardEvent::MTE3_S>(EVENT_ID6);
                            flushed[owner] += kScanCompactStride;
                            localCnt[owner] = 0U;
                        }
                        outPtr[owner * kScanCompactStride + localCnt[owner]++] = packed;
                    }
                }
                Fence<HardEvent::S_MTE3>(EVENT_ID6);
                for (uint32_t o = 0; o < kRanks; ++o) {
                    const uint32_t lc = localCnt[o];
                    const uint32_t totalC = flushed[o] + lc;
                    cntPtr[o] = uint16_t(totalC);
                    if (lc == 0U) continue;
                    const uint32_t aligned = (lc + 7U) & ~7U;
                    auto slice = ub[kRedScanOutUb + o * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                    if (totalC <= kScanCompactStride) {
                        DataCopy(Gm<uint32_t>(base + ScanCompactOff(bank, o, r), true), slice, aligned);
                    } else {
                        DataCopy(Gm<uint32_t>(base + ScanDataOff(bank, o, r) + uint64_t(flushed[o]) * 4ULL, true),
                                 slice, aligned);
                    }
                }
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
            }
        }
        meta64[4U] = targetEpoch;
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(base + ScanMetaOff(bank, r), true), metaBuf, 8U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ inline void RunReducer(
        GM_ADDR destAddr, uint32_t rowLimit,
        GM_ADDR planAddr, GM_ADDR outputAddr)
    {
        const uint32_t r = core_ - 10U;
        const uint32_t rep = core_ & (kReadyReplicas - 1U);
        auto m = ub_[kRedMarkerUb].ReinterpretCast<uint64_t>();

        // Phase 0 (t=0): skip entirely when RunPrescan already partitioned this epoch during GEMM.
        ReadGm(m, base_ + PrescanDoneOff(bank_), kLine, true);
        if (m.GetValue(0U) != epoch_) {
            PartitionDestinations(ub_, base_, r, bank_, epoch_, entryRows_, rowLimit, destAddr);
        }

        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        GlobalTensor<uint16_t> outputGm;
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(outputAddr));

        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto localPlans = ub_[kLocalPlanUb].ReinterpretCast<int32_t>();
        auto peerPlans = ub_[kPeerPlanUb].ReinterpretCast<int32_t>();
        // Publish the routing directory first. Read only rows assigned to this
        // reducer while the senders are processing their first member wave.
        // Both lengths exceed 416. Every reducer has records on both planes,
        // but Dispatch writes only the valid prefix of each plane.
        static_assert(Pair8Layout::compactTokenLimit >= kReducers);
        constexpr uint16_t blocks = kPlanBytes / kLine;
        constexpr uint16_t gap = (kReducers - 1U) * blocks;
        const uint16_t ownCount = uint16_t((ownBs_ + kReducers - 1U - r) / kReducers);
        const uint16_t peerCount = uint16_t((peerBs_ + kReducers - 1U - r) / kReducers);
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        DataCopy(localPlans, plansGm[r * kPlanWords], DataCopyParams{ownCount, blocks, gap, 0U});
        DataCopy(peerPlans, plansGm[(planPitch_ + r) * kPlanWords], DataCopyParams{peerCount, blocks, gap, 0U});
        Fence<HardEvent::MTE2_S>(EVENT_ID6);
        uint32_t partialW = 0U, finalW = 0U;

        const uint64_t readyEpochTag = epoch_ << 16U;
        while (partialW < waves_ || finalW < waves_) {
            if (partialW < waves_) {
                ReadGm(m, base_ + WaveRelayReadyOff(bank_, partialW, rep), kLine, true);
                const uint64_t rv = m.GetValue(0U);
                if (rv >= readyEpochTag) {
                    if (hybridActive_ && partialW == pair8Waves_) {
                        RunHybridPartialWave(r, partialW, peerPlans);
                    } else {
                        const uint32_t relayCoalesced = uint32_t(rv & 0xFFU);
                        LoadWaveLuts(0U, partialW, relayCoalesced);
                        for (uint32_t sub = 0; sub < (kWaveTokens / kReducers); ++sub) {
                            const uint32_t tok = partialW * kWaveTokens + sub * kReducers + r;
                            if (tok < peerBs_) {
                                auto planBuf = peerPlans[(tok / kReducers) * kPlanWords];
                                auto weights = planBuf[8U].ReinterpretCast<float>();
                                Duplicate(accum, 0.0f, kHidden);
                                PipeBarrier<PIPE_V>();
                                const uint32_t relayMask = planBuf.ReinterpretCast<uint32_t>().GetValue(0U) >> 8U;
                                if (relayMask != 0U) {
                                    ReduceMask(relayMask, partialW, tok, relayCoalesced, weights);
                                    Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
                                    Fence<HardEvent::V_MTE3>(EVENT_ID6);
                                    DataCopy(Gm<uint16_t>(base_ + StageOff(bank_, tok), true), outEl.ReinterpretCast<uint16_t>(), kHidden);
                                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                                }
                            }
                        }
                    }
                    WriteMarker(m, base_ + PartialDoneOff(bank_, r, partialW), epoch_);
                    ++partialW;
                    // Unblock the peer's return first. A miss on the next
                    // ordered wave falls through to local final reduction.
                    continue;
                }
            }
            if (finalW < waves_) {
                ReadGm(m, base_ + WaveFinalReadyOff(bank_, finalW, rep), kLine, true);
                const uint64_t fv = m.GetValue(0U);
                if (fv >= readyEpochTag) {
                    if (hybridActive_ && finalW == pair8Waves_) {
                        RunHybridFinalWave(r, finalW, localPlans, outputGm);
                    } else {
                        const uint32_t directCoalesced = uint32_t(fv & 0xFFU);
                        LoadWaveLuts(1U, finalW, directCoalesced);
                        for (uint32_t sub = 0; sub < kWaveTokens / kReducers; sub += kFinalBanks) {
                            const uint32_t tok = finalW * kWaveTokens + sub * kReducers + r;
                            if (tok >= ownBs_) break;
                            const uint32_t next = tok + kReducers;
                            const bool paired = kFinalBanks == 2U && next < ownBs_;
                            auto planBuf = localPlans[(tok / kReducers) * kPlanWords];
                            auto weights = planBuf[8U].ReinterpretCast<float>();
                            Duplicate(accum, 0.0f, kHidden);
                            PipeBarrier<PIPE_V>();
                            const uint32_t masks = planBuf.ReinterpretCast<uint32_t>().GetValue(0U);
                            const uint32_t masks1 = paired ? planBuf.ReinterpretCast<uint32_t>().GetValue(kPlanWords) : 0U;
                            Fence<HardEvent::V_MTE2>(EVENT_ID6);
                            IssueFinalInputs(finalW, tok, masks, directCoalesced, kFinalInputsUb);
                            // The first event covers only token 0. Token 1 may still
                            // be loading while the vector pipe consumes token 0.
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                            if (paired) IssueFinalInputs(finalW, next, masks1, directCoalesced, kFinalInputsUb + kFinalBankBytes);
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
                            FinishFinal(tok, masks, kFinalInputsUb, weights, outputGm);
                            if (paired) {
                                Duplicate(accum, 0.0f, kHidden);
                                PipeBarrier<PIPE_V>();
                                Fence<HardEvent::MTE2_V>(EVENT_ID6);
                                FinishFinal(next, masks1, kFinalInputsUb + kFinalBankBytes,
                                            planBuf[kPlanWords + 8U].ReinterpretCast<float>(), outputGm);
                            }
                        }
                    }
                    ++finalW;
                }
            }
        }
        queue_.Drain();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    const __gm__ UbxDispatch::CommArgs* args_ = nullptr;
    uint32_t column_ = 0;
    Pair8Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    uint64_t base_ = 0ULL;
    uint32_t planPitch_ = 0;
    uint64_t epoch_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, bank_ = 0U, ownBs_ = 0U, peerBs_ = 0U, waves_ = 0U, pair8Waves_ = 0U;
    bool hybridActive_ = false;
};
}  // namespace UbxCombine::Pair8Urma
