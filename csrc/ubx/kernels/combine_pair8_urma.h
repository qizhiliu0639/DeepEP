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
constexpr uint32_t kQuadSize = 4U;
constexpr uint32_t kWaveTokens = Pair8Layout::waveTokens;
constexpr uint32_t kMaxWaves = (kMaxTokens + kWaveTokens - 1U) / kWaveTokens;
constexpr uint32_t kRanks = 16U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kReducers = 32U;
constexpr uint32_t kReadyReplicas = 16U;
constexpr uint32_t kLine = 32U;
constexpr uint32_t kWaveMaskBytes = kWaveTokens;  // 64 B: 1 byte slot mask per token in wave
constexpr uint32_t kUrmaBatch = 32U;
constexpr uint32_t kStageRingRows = 2048U;
constexpr uint32_t kMaxMatched = kMaxTokens * kSlots * 2U;
constexpr uint32_t kScanMaxPerReducer = 2048U;
constexpr uint32_t kScanCompactStride = 32U;
constexpr uint32_t kScanChunkRows = 256U;
// Hybrid 2x8P + 4x4P offload knob: number of waves (out of 8) of Quad-3 Relay offloaded
// from Clos Stage-0 to intra-Quad FM URMA local reduction + Stage-1B return (rank -> rank^12).
// Hardware SOL on Ascend950 (4 Clos ports @ 158 GB/s + 3 FM links @ 128 GB/s) balances at K3=5..6.
#ifndef DEEPEP_PAIR8_Q3_OFFLOAD_WAVES
#define DEEPEP_PAIR8_Q3_OFFLOAD_WAVES 5U
#endif
constexpr uint32_t kOffloadWavesBase = DEEPEP_PAIR8_Q3_OFFLOAD_WAVES;
static_assert(kOffloadWavesBase <= kMaxWaves);

// Complete URMA arena follows both MEM banks, before the single 4 MiB flag tail.
constexpr uint64_t kUrmaBase = deep_ep::kEp16CombineUrmaBase;
constexpr uint32_t kMaxRowBytes = Pair8Layout::maxTile * 2U;
constexpr uint64_t kDirectBankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;   // 32 MiB
constexpr uint64_t kRelayBankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;    // 32 MiB
constexpr uint64_t kRelayQ3BankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;  // 32 MiB
constexpr uint64_t kStageBankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;             // 4 MiB
constexpr uint64_t kStageQ3BankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;           // 4 MiB
constexpr uint64_t kRetBankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;               // 4 MiB
constexpr uint64_t kRetQ3BankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;             // 4 MiB
constexpr uint64_t kExpertStageBankBytes = 7ULL * kStageRingRows * kMaxRowBytes;      // 112 MiB

constexpr uint64_t kDirectOffset = 0ULL;
constexpr uint64_t kRelayOffset = kDirectOffset + 2ULL * kDirectBankBytes;
constexpr uint64_t kRelayQ3Offset = kRelayOffset + 2ULL * kRelayBankBytes;
constexpr uint64_t kStageOffset = kRelayQ3Offset + 2ULL * kRelayQ3BankBytes;
constexpr uint64_t kStageQ3Offset = kStageOffset + 2ULL * kStageBankBytes;
constexpr uint64_t kRetOffset = kStageQ3Offset + 2ULL * kStageQ3BankBytes;
constexpr uint64_t kRetQ3Offset = kRetOffset + 2ULL * kRetBankBytes;
constexpr uint64_t kExpertStageOffset = kRetQ3Offset + 2ULL * kRetQ3BankBytes;
// Fixed hidden-independent offsets so switching H (e.g. H=4096 <-> H=3840) never overlaps control/scan.
constexpr uint64_t kControlOffset = 480ULL << 20U;
constexpr uint64_t kScanDataOffset = 482ULL << 20U;
constexpr uint64_t kScanDataBankBytes = uint64_t(kRanks) * kReducers * kScanMaxPerReducer * sizeof(uint32_t);
constexpr uint64_t kScanCompactOffset = 492ULL << 20U;
constexpr uint64_t kScanCompactBankBytes = uint64_t(kRanks) * kReducers * kScanCompactStride * sizeof(uint32_t);
static_assert(kExpertStageOffset + 2ULL * kExpertStageBankBytes <= kControlOffset);
static_assert(kScanDataOffset + 2ULL * kScanDataBankBytes <= kScanCompactOffset);
static_assert(kScanCompactOffset + 2ULL * kScanCompactBankBytes <= Pair8Layout::dafStageOffset);

constexpr uint64_t kEpochCtrl = 0ULL;
constexpr uint64_t kEpochSrcCtrl = 4096ULL;
constexpr uint64_t kCreditCtrl = 8192ULL;
constexpr uint64_t kConsumerDoneCtrl = 16384ULL;
constexpr uint64_t kWaveRelayCtrl = 32768ULL;
constexpr uint64_t kWaveRelayQ3Ctrl = 49152ULL;
constexpr uint64_t kWaveDirectCtrl = 65536ULL;
constexpr uint64_t kWaveStage1Ctrl = 98304ULL;
constexpr uint64_t kWaveStage1Q3Ctrl = 102400ULL;
constexpr uint64_t kStage1MarkSrcCtrl = 106496ULL;
constexpr uint64_t kPartialDoneCtrl = 114688ULL;
constexpr uint64_t kPartialQ3DoneCtrl = 139264ULL;
constexpr uint64_t kPartialWaveReadyCtrl = 163840ULL;
constexpr uint64_t kPartialQ3WaveReadyCtrl = 167936ULL;
constexpr uint64_t kWaveRelayReadyCtrl = 196608ULL;
constexpr uint64_t kWaveQ3ReadyCtrl = 212992ULL;
constexpr uint64_t kWaveFinalReadyCtrl = 229376ULL;
constexpr uint64_t kStageReadyCtrl = 294912ULL;
constexpr uint64_t kScanMetaCtrl = 327680ULL;
constexpr uint64_t kStageW0ProgCtrl = 339968ULL;
constexpr uint64_t kWaveSlotMaskCtrl = 344064ULL;
constexpr uint64_t kWaveMaskSrcCtrl = 360448ULL;
constexpr uint64_t kWaveMergedMaskCtrl = 376832ULL;
constexpr uint64_t kRemotePlanMetaCtrl = 385024ULL;
constexpr uint64_t kRemotePlanCtrl = 393216ULL;

constexpr uint64_t kReplicaStride = 2ULL * kMaxWaves * kLine;
constexpr uint64_t kRemotePlanBankBytes = uint64_t(kMaxTokens) * 64ULL;

static_assert(kEpochCtrl + kCores * kLine <= kEpochSrcCtrl);
static_assert(kEpochSrcCtrl + kCores * kLine <= kCreditCtrl);
static_assert(kCreditCtrl + 2ULL * kRanks * kLine <= kConsumerDoneCtrl);
static_assert(kConsumerDoneCtrl + 2ULL * kCores * kLine <= kWaveRelayCtrl);
static_assert(kWaveRelayCtrl + 2ULL * kMaxWaves * kRanks * kLine <= kWaveRelayQ3Ctrl);
static_assert(kWaveRelayQ3Ctrl + 2ULL * kMaxWaves * kQuadSize * kLine <= kWaveDirectCtrl);
static_assert(kWaveDirectCtrl + 2ULL * kMaxWaves * kRanks * kLine <= kWaveStage1Ctrl);
static_assert(kWaveStage1Ctrl + 2ULL * kMaxWaves * kLine <= kWaveStage1Q3Ctrl);
static_assert(kWaveStage1Q3Ctrl + 2ULL * kMaxWaves * kLine <= kStage1MarkSrcCtrl);
static_assert(kStage1MarkSrcCtrl + 2ULL * 2ULL * kMaxWaves * kLine <= kPartialDoneCtrl);
static_assert(kPartialDoneCtrl + 2ULL * kMaxWaves * kReducers * kLine <= kPartialQ3DoneCtrl);
static_assert(kPartialQ3DoneCtrl + 2ULL * kMaxWaves * kReducers * kLine <= kPartialWaveReadyCtrl);
static_assert(kPartialWaveReadyCtrl + 2ULL * kMaxWaves * kLine <= kPartialQ3WaveReadyCtrl);
static_assert(kPartialQ3WaveReadyCtrl + 2ULL * kMaxWaves * kLine <= kWaveRelayReadyCtrl);
static_assert(kWaveRelayReadyCtrl + kReadyReplicas * kReplicaStride <= kWaveQ3ReadyCtrl);
static_assert(kWaveQ3ReadyCtrl + kReadyReplicas * kReplicaStride <= kWaveFinalReadyCtrl);
static_assert(kWaveFinalReadyCtrl + kReadyReplicas * kReplicaStride <= kStageReadyCtrl);
static_assert(kStageReadyCtrl + 2ULL * 7ULL * (3ULL * kMaxWaves) * kLine <= kScanMetaCtrl);
static_assert(kScanMetaCtrl + 2ULL * kReducers * 64ULL <= kStageW0ProgCtrl);
static_assert(kStageW0ProgCtrl + 2ULL * 7ULL * kLine <= kWaveSlotMaskCtrl);
static_assert(kWaveSlotMaskCtrl + 2ULL * 2ULL * kMaxWaves * kQuadSize * kWaveMaskBytes <= kWaveMaskSrcCtrl);
static_assert(kWaveMaskSrcCtrl + 2ULL * 3ULL * 2ULL * kMaxWaves * kWaveMaskBytes <= kWaveMergedMaskCtrl);
static_assert(kWaveMergedMaskCtrl + 2ULL * 2ULL * kMaxWaves * kWaveMaskBytes <= kRemotePlanMetaCtrl);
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
    __aicore__ inline void PublishWave(uint32_t peer, uint64_t offset)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        FlushBatch();
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kSoSubmit>(
            reinterpret_cast<__gm__ uint64_t*>(base_ + offset),
            reinterpret_cast<__gm__ uint64_t*>(base_ + kControlOffset + kEpochSrcCtrl + uint64_t(core_) * kLine),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_.GetPhyAddr()),
            1U, peer, qp_, EVENT_ID5);
        used_[peer] = true;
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

constexpr uint32_t kWriteBytes = 64U;
constexpr uint32_t kReturnScratchBytes = (kWaveTokens + 2U) * kWriteBytes + kLine;

__simt_vf__ __launch_bounds__(32) inline void BuildReturns(
    __ubuf__ uint64_t* out, __ubuf__ const uint64_t* headers, __ubuf__ const uint32_t* plan,
    __ubuf__ uint32_t* size, uint64_t src, uint64_t dstOffset, uint32_t n)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t lo = asc_ballot(lane < n && (plan[16U * lane] >> 8U) != 0U);
    const uint32_t hi = asc_ballot(lane + 32U < n && (plan[16U * (lane + 32U)] >> 8U) != 0U);
    const uint32_t first = __popc(lo);
    const uint32_t count = first + __popc(hi);
    if (lane == 0U) size[0] = count;
    for (uint32_t part = 0; part < 2U; ++part) {
        const uint32_t mask = part ? hi : lo;
        const uint32_t bit = 1U << lane;
        if (!(mask & bit)) continue;
        const uint32_t i = (part ? first : 0U) + __popc(mask & (bit - 1U));
        const uint64_t offset = uint64_t(lane + 32U * part) * kRowBytes;
        const __ubuf__ uint64_t* header = headers + (i + 1U == count ? 8U : 0U);
        __ubuf__ uint64_t* wqe = out + 8U * i;
        wqe[0] = header[0];
        wqe[1] = header[1];
        wqe[2] = header[2];
        wqe[3] = header[3];
        wqe[4] = header[4];
        wqe[5] = header[5] + dstOffset + offset;
        wqe[6] = kRowBytes;
        wqe[7] = src + offset;
    }
}

class ReturnWrites {
public:
    __aicore__ inline void Init(uint64_t base, uint32_t peer, uint32_t qp, LocalTensor<uint8_t> arena)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        static_assert(sizeof(aclshmemi_sqe_ctx_t) == 48U && sizeof(aclshmemi_sge_ctx_t) == 16U);
        static_assert(ACLSHMEM_UDMA_DATA_MOVER_WQE_SIZE == kWriteBytes && kWaveTokens < shm::UDMA_SQ_BASKBLK_CNT);
        qp_ = qp;
        slot_ = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
        auto* info = aclshmemi_udma_qp_info_fetch();
        context_ = aclshmemi_udma_get_qp_ctx(info, slot_, qp_);
        auto* memory = aclshmemi_udma_get_mem_info(info, slot_, qp_);
        const aclshmemi_udma_addr_ctx_t translation{
            reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base), memory->addr};
        scratch_ = reinterpret_cast<__ubuf__ uint8_t*>(arena.GetPhyAddr());
        auto* header = scratch_ + kWaveTokens * kWriteBytes;
        auto* target = reinterpret_cast<__gm__ uint8_t*>(base);
        aclshmemi_udma_fill_sqe_base_ctx<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE,
            __ubuf__ aclshmemi_sqe_ctx_t*, kRoDefer>(
            reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(header), target, memory, 0U, translation);
        aclshmemi_udma_fill_sqe_base_ctx<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE,
            __ubuf__ aclshmemi_sqe_ctx_t*, kRoSubmit>(
            reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(header + kWriteBytes), target, memory, 0U, translation);
#endif
    }

    __aicore__ inline uint32_t Prepare(LocalTensor<uint32_t> plan, uint32_t n, uint64_t src, uint64_t dst)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        auto* header = scratch_ + kWaveTokens * kWriteBytes;
        auto* size = reinterpret_cast<__ubuf__ uint32_t*>(header + 2U * kWriteBytes);
        Fence<HardEvent::S_V>(EVENT_ID5);
        Fence<HardEvent::MTE2_V>(EVENT_ID5);
        asc_vf_call<BuildReturns>(dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(scratch_),
            reinterpret_cast<__ubuf__ const uint64_t*>(header),
            reinterpret_cast<__ubuf__ const uint32_t*>(plan.GetPhyAddr()), size, src, dst, n);
        Fence<HardEvent::V_S>(EVENT_ID5);
        return size[0];
#else
        return 0U;
#endif
    }

    __aicore__ inline void Submit(uint32_t count)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (!count) return;
        Fence<HardEvent::V_MTE3>(EVENT_ID5);
        aclshmemi_udma_flush_aggregate_wqes(scratch_, context_, slot_, qp_, EVENT_ID5, count, kWriteBytes);
#endif
    }
private:
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    __gm__ aclshmemi_udma_wq_ctx_t* context_ = nullptr;
    __ubuf__ uint8_t* scratch_ = nullptr;
    uint32_t slot_ = 0U, qp_ = 0U;
#endif
};

class Kernel {
    // Shared control UB offsets (senders / stagers / coordinator)
    static constexpr uint32_t kMarkerUb = 0U;
    static constexpr uint32_t kEpochMarkerUb = 32U;
    static constexpr uint32_t kStatusUb = 64U;                  // up to 2048 B
    static constexpr uint32_t kWaveMaskUb = 2112U;              // 64 B: slotMask[64]
    static constexpr uint32_t kWqeScratchUb = 2560U;            // 2048 B (32 * 64), 512B-aligned
    static constexpr uint32_t kPayloadUb = 4608U;               // 65536 B (2*4*8KiB, also <=32KiB remote plan)
    static constexpr uint32_t kRouteTileUb = 70144U;            // compact slices (4096 B)
    static constexpr uint32_t kSizesUb = kRouteTileUb + kReducers * kScanCompactStride * 4U;
    static constexpr uint32_t kMatchedUb = 76288U;              // 8192 * 4 = 32768 B
    static constexpr uint32_t kSkewUb = kMatchedUb + kMaxMatched * 4U; // one owner on overflow (16384 B)
    static constexpr uint32_t kPlanWords = 16U;
    static constexpr uint32_t kPlanBytes = kPlanWords * sizeof(int32_t);
    static constexpr uint32_t kStage1PlanUb = 4608U;
    static constexpr uint32_t kReturnWqeUb = kStage1PlanUb + kWaveTokens * 64U;
    static_assert(kWaveMaskUb + kWaveMaskBytes <= kWqeScratchUb);
    static_assert(kReturnWqeUb % 512U == 0U && kReturnWqeUb + kReturnScratchBytes <= kRouteTileUb);
    static_assert(kRouteTileUb - kPayloadUb >= kMaxTokens * kPlanBytes);
    static_assert(kSizesUb + kScanChunkRows * 4U <= kMatchedUb);
    static_assert(kMaxWaves <= kScanChunkRows);
    static_assert(kSkewUb + kMaxTokens * kSlots * 4U <= kUbBytes);

    // Reducer UB offsets.
    static constexpr uint32_t kRedAccumUb = 0U;                 // kHidden * 4 (<= 16384 B)
    static constexpr uint32_t kRedInputsUb = kHidden * 4U;      // 2 * kHidden * 2 (<= 16384 B)
    static constexpr uint32_t kRedOutUb = kRedInputsUb + 2U * kRowBytes; // kRowBytes (<= 8192 B)
    static constexpr uint32_t kRedMarkerUb = 40960U;            // 64 B
    static constexpr uint32_t kRedWaveMaskUb = 41024U;          // 64 B: WaveMergedMask[64]
    static constexpr uint32_t kPlanSliceBytes = ((kMaxTokens + kReducers - 1U) / kReducers) * kPlanBytes; // 1024 B
    static constexpr uint32_t kLocalPlanUb = 41088U;            // rank
    static constexpr uint32_t kPeerPlanUb = kLocalPlanUb + kPlanSliceBytes;   // rank ^ 8
    static constexpr uint32_t kQ3PlanUb = kPeerPlanUb + kPlanSliceBytes;      // rank ^ 12
    static constexpr uint32_t kRedScanOutUb = 44544U;           // 16 * 32 * 4 = 2048 B
    static constexpr uint32_t kRedScanCntUb = kRedScanOutUb + kRanks * kScanCompactStride * 4U; // 64 B
    static constexpr uint32_t kRedChunkCntUb = kRedScanCntUb + 64U; // 64 B
    static constexpr uint32_t kPartitionUb = kRedChunkCntUb + 64U;
    static_assert(kRedOutUb + kRowBytes <= kRedMarkerUb);
    static_assert(kQ3PlanUb + kPlanSliceBytes <= kRedScanOutUb);
    static_assert(kPartitionUb + kRanks * kScanChunkRows * 4U <= kUbBytes);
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
        // Scale Quad-3 offload proportionally with wave count (exact kOffloadWavesBase at waves_==8).
        offloadWaves_ = (kOffloadWavesBase == kMaxWaves)
                            ? waves_
                            : (waves_ * kOffloadWavesBase) / kMaxWaves;
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kUbBytes);

        for (uint32_t tile = 0; tile < Pair8Layout::Tiles(kRowHidden); ++tile) {
            column_ = tile * kHidden;
            RunTile(expert, destinations, plan, output, rowLimit);
        }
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
        ++epoch_;
        if (!epoch_) { Trap(); return; }
        bank_ = uint32_t(epoch_ & 1ULL);
        for (uint32_t i = 0; i < 4U; ++i) m.SetValue(i, epoch_);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(base_ + EpochOff(core_), true), m, 4U);
        if (core_ < 7U) {
            DataCopy(Gm<uint64_t>(base_ + EpochSrcOff(core_), true), m, 4U);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);

        if (core_ >= 42U) {
            RunStage0Stager(expert, plan);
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
            // The 7 other senders in our half, rank^8 (Stage-1A), and rank^12 (Stage-1B when offload>0).
            for (uint32_t delta = 1U; delta <= 8U; ++delta) {
                const uint64_t dst = PeerUrmaBase(rank_ ^ delta) + CreditOff(rank_, bank_);
                DataCopy(Gm<uint64_t>(dst, true), cm, 4U);
            }
            if (offloadWaves_ > 0U) {
                const uint64_t dst12 = PeerUrmaBase(rank_ ^ 12U) + CreditOff(rank_, bank_);
                DataCopy(Gm<uint64_t>(dst12, true), cm, 4U);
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
    __aicore__ static constexpr uint64_t RelayQ3Off(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kRelayQ3Offset + uint64_t(bank) * kRelayQ3BankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t StageOff(uint32_t bank, uint32_t t)
    {
        return kStageOffset + uint64_t(bank) * kStageBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t StageQ3Off(uint32_t bank, uint32_t t)
    {
        return kStageQ3Offset + uint64_t(bank) * kStageQ3BankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RetOff(uint32_t bank, uint32_t t)
    {
        return kRetOffset + uint64_t(bank) * kRetBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RetQ3Off(uint32_t bank, uint32_t t)
    {
        return kRetQ3Offset + uint64_t(bank) * kRetQ3BankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t ExpertStageOff(uint32_t bank, uint32_t senderCore, uint32_t slot)
    {
        return kExpertStageOffset + uint64_t(bank) * kExpertStageBankBytes +
               (uint64_t(senderCore) * kStageRingRows + slot) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t EpochOff(uint32_t c) { return kControlOffset + kEpochCtrl + uint64_t(c) * kLine; }
    __aicore__ static constexpr uint64_t EpochSrcOff(uint32_t c) { return kControlOffset + kEpochSrcCtrl + uint64_t(c) * kLine; }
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
    __aicore__ static constexpr uint64_t WaveRelayQ3Off(uint32_t b, uint32_t quadSender, uint32_t w)
    {
        return kControlOffset + kWaveRelayQ3Ctrl + ((uint64_t(b) * kMaxWaves + w) * kQuadSize + quadSender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveDirectOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveDirectCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1Off(uint32_t b, uint32_t w)
    {
        return kControlOffset + kWaveStage1Ctrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1Q3Off(uint32_t b, uint32_t w)
    {
        return kControlOffset + kWaveStage1Q3Ctrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t Stage1MarkSrcOff(uint32_t b, uint32_t isQ3, uint32_t w)
    {
        return kControlOffset + kStage1MarkSrcCtrl + ((uint64_t(b) * 2U + isQ3) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialDoneOff(uint32_t b, uint32_t r, uint32_t w)
    {
        return kControlOffset + kPartialDoneCtrl + ((uint64_t(b) * kMaxWaves + w) * kReducers + r) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialQ3DoneOff(uint32_t b, uint32_t r, uint32_t w)
    {
        return kControlOffset + kPartialQ3DoneCtrl + ((uint64_t(b) * kMaxWaves + w) * kReducers + r) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialWaveReadyOff(uint32_t b, uint32_t w)
    {
        return kControlOffset + kPartialWaveReadyCtrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialQ3WaveReadyOff(uint32_t b, uint32_t w)
    {
        return kControlOffset + kPartialQ3WaveReadyCtrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveRelayReadyCtrl + rep * kReplicaStride + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveQ3ReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveQ3ReadyCtrl + rep * kReplicaStride + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveFinalReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveFinalReadyCtrl + rep * kReplicaStride + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t StageReadyOff(uint32_t b, uint32_t senderCore, uint32_t bucket)
    {
        return kControlOffset + kStageReadyCtrl + ((uint64_t(b) * 7U + senderCore) * (3U * kMaxWaves) + bucket) * kLine;
    }
    __aicore__ static constexpr uint64_t StageW0ProgOff(uint32_t b, uint32_t senderCore)
    {
        return kControlOffset + kStageW0ProgCtrl + (uint64_t(b) * 7U + senderCore) * kLine;
    }
    __aicore__ static constexpr uint64_t ScanMetaOff(uint32_t b, uint32_t r)
    {
        return kControlOffset + kScanMetaCtrl + (uint64_t(b) * kReducers + r) * 64ULL;
    }
    __aicore__ static constexpr uint64_t WaveSlotMaskOff(uint32_t b, uint32_t isQ3, uint32_t w, uint32_t quadSender)
    {
        return kControlOffset + kWaveSlotMaskCtrl +
               ((((uint64_t(b) * 2U + isQ3) * kMaxWaves + w) * kQuadSize) + quadSender) * kWaveMaskBytes;
    }
    __aicore__ static constexpr uint64_t WaveMaskSrcOff(uint32_t b, uint32_t fmCore, uint32_t isQ3, uint32_t w)
    {
        return kControlOffset + kWaveMaskSrcCtrl +
               ((((uint64_t(b) * 3U + fmCore) * 2U + isQ3) * kMaxWaves) + w) * kWaveMaskBytes;
    }
    __aicore__ static constexpr uint64_t WaveMergedMaskOff(uint32_t b, uint32_t isQ3, uint32_t w)
    {
        return kControlOffset + kWaveMergedMaskCtrl +
               ((uint64_t(b) * 2U + isQ3) * kMaxWaves + w) * kWaveMaskBytes;
    }
    __aicore__ static constexpr uint64_t RemotePlanMetaOff(uint32_t b)
    {
        return kControlOffset + kRemotePlanMetaCtrl + uint64_t(b) * kLine;
    }
    __aicore__ static constexpr uint64_t RemotePlanOff(uint32_t b)
    {
        return kControlOffset + kRemotePlanCtrl + uint64_t(b) * kRemotePlanBankBytes;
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
                if (st.GetValue(c * 4U) < epoch_) {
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

    __aicore__ static constexpr bool MeshNeighbor(uint32_t senderCore) { return senderCore < 3U; }

    __aicore__ inline uint32_t PeerForSender(uint32_t senderCore) const
    {
        const uint32_t quadBase = rank_ & ~3U;
        const uint32_t quadPos = rank_ & 3U;
        const uint32_t otherQuadBase = quadBase ^ 4U;
        if (senderCore < 3U) return quadBase + ((quadPos + senderCore + 1U) & 3U);
        if (senderCore < 7U) return otherQuadBase + (senderCore - 3U);
        return rank_;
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

    __aicore__ inline uint32_t SumOwnerCount(uint32_t owner) const
    {
        auto* meta = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr());
        uint32_t total = 0U;
        for (uint32_t r = 0; r < kReducers; ++r) {
            total += meta[r * 32U + owner];
        }
        return total;
    }

    __aicore__ inline uint32_t CollectSkewedOwner(
        uint32_t owner, uint16_t* head, uint16_t* count, uint32_t totalIn)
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
        uint32_t total = totalIn;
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

    __aicore__ inline uint32_t CollectOwnerBuckets(
        uint32_t owner, uint16_t* head, uint16_t* count, uint32_t totalIn)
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
        if (sizes.GetValue(0U) == 0xFFFFFFFFU) {
            return CollectSkewedOwner(owner, head, count, totalIn);
        }
        uint32_t total = totalIn;
        for (uint32_t w = 0; w < kMaxWaves; ++w) {
            const uint32_t n = sizes.GetValue(w);
            head[w] = uint16_t(total);
            count[w] = uint16_t(n);
            total += n;
        }
        return total;
    }

    // At t=0 (hidden behind Phase-0 scan), core 43 sends Plane 1 (rank^8) pair8_plan prefix (<=32 KiB)
    // to rank^4, which is rank^4's Quad-3 offload owner ((rank^4)^12 == rank^8).
    __aicore__ inline void PublishRemoteQ3Plan(GM_ADDR planAddr)
    {
        if (offloadWaves_ == 0U) return;
        const uint32_t q1Peer = rank_ ^ 4U;
        WaitCredit(q1Peer);
        const uint32_t maxTok = offloadWaves_ * kWaveTokens;
        const uint32_t sendTok = peerBs_ < maxTok ? peerBs_ : maxTok;
        const uint64_t dstBase = PeerUrmaBase(q1Peer);
        if (sendTok > 0U) {
            GlobalTensor<int32_t> plansGm;
            plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
            auto buf = ub_[kPayloadUb].ReinterpretCast<int32_t>();
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(buf, plansGm[planPitch_ * kPlanWords], sendTok * kPlanWords);
            Fence<HardEvent::MTE2_MTE3>(EVENT_ID6);
            DataCopy(Gm<int32_t>(dstBase + RemotePlanOff(bank_), true), buf, sendTok * kPlanWords);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        m.SetValue(0U, epoch_);
        m.SetValue(1U, uint64_t(peerBs_));
        m.SetValue(2U, 0ULL);
        m.SetValue(3U, 0ULL);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(dstBase + RemotePlanMetaOff(bank_), true), m, 4U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ inline void StageBucketPipelined(
        GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end,
        uint32_t senderCore, uint32_t baseSlot)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        uint32_t slot = baseSlot;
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
                expRows[chunk++] = mp[cur++] >> 12U;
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
                DataCopy(Gm<uint16_t>(base_ + ExpertStageOff(bank_, senderCore, slot + c), true), buf, kHidden);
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
    }

    __aicore__ inline void StageFirstWaveStreaming(
        GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end,
        uint32_t senderCore, uint32_t baseSlot, LocalTensor<uint64_t>& m)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        const uint64_t progAddr = base_ + StageW0ProgOff(bank_, senderCore);
        const uint64_t epTag = epoch_ << 16U;
        uint32_t staged = 0U;
        if (cur < end) {
            uint32_t expRows[4];
            uint32_t chunk = 0U;
            while (cur < end && chunk < 4U) expRows[chunk++] = mp[cur++] >> 12U;
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            Fence<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(Gm<uint16_t>(base_ + ExpertStageOff(bank_, senderCore, baseSlot + c), true), buf, kHidden);
            }
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            staged = chunk;
            WriteMarker(m, progAddr, epTag | uint64_t(staged));
            if (cur < end) {
                StageBucketPipelined(expertGm, cur, end, senderCore, baseSlot + staged);
                staged += (end - cur);
            }
        }
        WriteMarker(m, progAddr, epTag | uint64_t(staged));
    }

    template <uint32_t kind> // 0=Relay(Q2), 1=RelayQ3, 2=Direct(Q0)
    __aicore__ inline void CopyLocalWave(
        GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end, uint32_t w, bool writeSlotMask)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto mask64 = ub_[kWaveMaskUb].ReinterpretCast<uint64_t>();
        auto* maskBytes = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWaveMaskUb].GetPhyAddr());
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        if (writeSlotMask) {
            for (uint32_t i = 0U; i < 8U; ++i) mask64.SetValue(i, 0ULL);
        }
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
                const uint32_t packed = mp[cur++];
                expRows[chunk] = packed >> 12U;
                const uint32_t tok = (packed >> 3U) & 511U;
                const uint32_t k = packed & 7U;
                if (writeSlotMask) maskBytes[tok & 63U] |= uint8_t(1U << k);
                if constexpr (kind == 0U) dsts[chunk] = base_ + RelayOff(bank_, tok, k);
                else if constexpr (kind == 1U) dsts[chunk] = base_ + RelayQ3Off(bank_, tok, k);
                else dsts[chunk] = base_ + DirectOff(bank_, tok, k);
                ++chunk;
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
        if (writeSlotMask) {
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            constexpr uint32_t isQ3 = (kind == 1U) ? 1U : 0U;
            DataCopy(Gm<uint64_t>(base_ + WaveSlotMaskOff(bank_, isQ3, w, rank_ & 3U), true), mask64, 8U);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        uint64_t done = 0ULL;
        if constexpr (kind == 0U) done = WaveRelayOff(bank_, rank_, w);
        else if constexpr (kind == 1U) done = WaveRelayQ3Off(bank_, rank_ & 3U, w);
        else done = WaveDirectOff(bank_, rank_, w);
        WriteMarker(m, base_ + done, epoch_);
    }

    __aicore__ inline void RunStage1Q3Sender()
    {
        if (offloadWaves_ == 0U) return;
        const uint32_t targetPeer = rank_ ^ 12U;
        WaitCredit(targetPeer);
        UrmaBatch batch;
        constexpr uint32_t qp = 5U;
        batch.Init(base_, rank_, core_, qp, ub_[kWqeScratchUb]);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();

        for (uint32_t w = 0U; w < offloadWaves_; ++w) {
            const uint64_t readyAddr = base_ + PartialQ3WaveReadyOff(bank_, w);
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
                batch.EnqueuePut(targetPeer, RetQ3Off(bank_, tok), base_ + StageQ3Off(bank_, tok), kRowBytes);
            }
            const uint64_t markSrcOff = Stage1MarkSrcOff(bank_, 1U, w);
            m.SetValue(0U, epoch_);
            m.SetValue(1U, activeBm);
            m.SetValue(2U, 0ULL);
            m.SetValue(3U, 0ULL);
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(base_ + markSrcOff, true), m, 4U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            batch.PublishWave32(targetPeer, WaveStage1Q3Off(bank_, w), markSrcOff);
        }
        batch.QuietAll();
    }

    __aicore__ inline void RunStage0Stager(GM_ADDR expertAddr, GM_ADDR planAddr)
    {
        const uint32_t idx = core_ - 42U;
        const uint32_t senderCore = idx >> 1U;
        const uint32_t myPhase = idx & 1U;  // 0 = Relay (+ Q3 offload on FM), 1 = Direct
        const bool isFm = MeshNeighbor(senderCore);
        const uint32_t myPeer = PeerForSender(senderCore);
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t q3Owner = myPeer ^ 12U;
        const uint32_t directOwner = myPeer;

        // Core 43 publishes Plane 1 (rank^8) plan prefix to rank^4 at t=0 during Phase-0 scan.
        if (core_ == 43U) {
            PublishRemoteQ3Plan(planAddr);
        }

        WaitScanDoneAndReadCounts();
        const uint32_t relayTotal = SumOwnerCount(relayOwner);
        const uint32_t q3TotalBound = (isFm && offloadWaves_ > 0U) ? SumOwnerCount(q3Owner) : 0U;
        const uint32_t directTotal = SumOwnerCount(directOwner);
        const uint32_t totalBound = relayTotal + q3TotalBound + directTotal;
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();

        if (totalBound <= kStageRingRows) {
            GlobalTensor<uint16_t> expertGm;
            expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
            if (isFm) {
                if (myPhase == 0U) {
                    uint16_t head2[kMaxWaves], count2[kMaxWaves];
                    uint16_t head3[kMaxWaves], count3[kMaxWaves];
                    const uint32_t off2 = CollectOwnerBuckets(relayOwner, head2, count2, 0U);
                    uint32_t slot = 0U;
                    StageFirstWaveStreaming(expertGm, head2[0], head2[0] + count2[0], senderCore, 0U, m);
                    slot += count2[0];
                    if (offloadWaves_ > 0U) {
                        CollectOwnerBuckets(q3Owner, head3, count3, off2);
                        if (count3[0] != 0U) {
                            StageBucketPipelined(expertGm, head3[0], head3[0] + count3[0], senderCore, slot);
                            slot += count3[0];
                        }
                        WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, 1U), epoch_);
                    }
                    for (uint32_t w = 1U; w < waves_; ++w) {
                        if (count2[w] != 0U) {
                            StageBucketPipelined(expertGm, head2[w], head2[w] + count2[w], senderCore, slot);
                            slot += count2[w];
                        }
                        WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, 3U * w + 0U), epoch_);
                        if (w < offloadWaves_) {
                            if (count3[w] != 0U) {
                                StageBucketPipelined(expertGm, head3[w], head3[w] + count3[w], senderCore, slot);
                                slot += count3[w];
                            }
                            WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, 3U * w + 1U), epoch_);
                        }
                    }
                } else {
                    // Phase 1 FM stager (cores 43, 45, 47): stage Q0 Direct into [kStageRingRows - directTotal, kStageRingRows).
                    uint16_t head0[kMaxWaves], count0[kMaxWaves];
                    CollectOwnerBuckets(directOwner, head0, count0, 0U);
                    uint32_t slot = kStageRingRows - directTotal;
                    for (uint32_t w = 0U; w < waves_; ++w) {
                        if (count0[w] != 0U) {
                            StageBucketPipelined(expertGm, head0[w], head0[w] + count0[w], senderCore, slot);
                            slot += count0[w];
                        }
                        WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, 3U * w + 2U), epoch_);
                    }
                }
            } else {
                // Clos stagers (cores 48..55): Relay handles w = offloadWaves_..waves_-1; Direct handles w = 0..waves_-1.
                if (myPhase == 0U) {
                    if (offloadWaves_ < waves_) {
                        uint16_t headR[kMaxWaves], countR[kMaxWaves];
                        CollectOwnerBuckets(relayOwner, headR, countR, 0U);
                        uint32_t slot = 0U;
                        for (uint32_t w = offloadWaves_; w < waves_; ++w) {
                            if (w == offloadWaves_) {
                                StageFirstWaveStreaming(expertGm, headR[w], headR[w] + countR[w], senderCore, 0U, m);
                                slot += countR[w];
                            } else {
                                if (countR[w] != 0U) {
                                    StageBucketPipelined(expertGm, headR[w], headR[w] + countR[w], senderCore, slot);
                                    slot += countR[w];
                                }
                                WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, 3U * w + 0U), epoch_);
                            }
                        }
                    }
                } else {
                    uint16_t headD[kMaxWaves], countD[kMaxWaves];
                    CollectOwnerBuckets(directOwner, headD, countD, 0U);
                    uint32_t slot = (offloadWaves_ < waves_) ? (kStageRingRows - directTotal) : 0U;
                    for (uint32_t w = 0U; w < waves_; ++w) {
                        if (offloadWaves_ == waves_ && w == 0U) {
                            StageFirstWaveStreaming(expertGm, headD[0], headD[0] + countD[0], senderCore, 0U, m);
                            slot += countD[0];
                        } else {
                            if (countD[w] != 0U) {
                                StageBucketPipelined(expertGm, headD[w], headD[w] + countD[w], senderCore, slot);
                                slot += countD[w];
                            }
                            WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, 3U * w + 2U), epoch_);
                        }
                    }
                }
            }
        }

        // Core 43 finishes its ~3 us Q0 staging for core 0 early, then runs Stage-1B (rank -> rank^12, qp=5).
        if (core_ == 43U) {
            RunStage1Q3Sender();
        }
        // Core 45 finishes its ~3 us Q0 staging for core 1 early, then helps core 9 copy odd local Direct waves.
        if (core_ == 45U) {
            uint16_t headL[kMaxWaves], countL[kMaxWaves];
            CollectOwnerBuckets(rank_, headL, countL, 0U);
            GlobalTensor<uint16_t> expertGm;
            expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
            for (uint32_t w = 1U; w < waves_; w += 2U) {
                CopyLocalWave<2U>(expertGm, headL[w], headL[w] + countL[w], w, false);
            }
        }
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void FlushSlotMaskAndPublish(
        UrmaBatch& batch, uint32_t myPeer, uint32_t isQ3, uint32_t w, uint64_t doneOff)
    {
        auto mask64 = ub_[kWaveMaskUb].ReinterpretCast<uint64_t>();
        const uint64_t srcOff = WaveMaskSrcOff(bank_, core_, isQ3, w);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(base_ + srcOff, true), mask64, 8U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        batch.EnqueuePut(myPeer, WaveSlotMaskOff(bank_, isQ3, w, rank_ & 3U), base_ + srcOff, kWaveMaskBytes);
        batch.PublishWave(myPeer, doneOff);
    }

    __aicore__ inline void CollectFmExtraBuckets(
        uint32_t off2, uint32_t q3Owner, uint16_t* head3, uint16_t* count3,
        uint32_t directOwner, uint16_t* head0, uint16_t* count0, bool& extraCollected)
    {
        uint32_t off3 = off2;
        if (offloadWaves_ > 0U) {
            off3 = CollectOwnerBuckets(q3Owner, head3, count3, off2);
        }
        CollectOwnerBuckets(directOwner, head0, count0, off3);
        extraCollected = true;
    }

    __aicore__ inline void SendInlineWave(
        GlobalTensor<uint16_t>& expertGm, UrmaBatch& batch, uint32_t myPeer, uint32_t& ringSlot,
        uint32_t cur, uint32_t end, uint32_t kind, uint32_t w, bool trackMask)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto mask64 = ub_[kWaveMaskUb].ReinterpretCast<uint64_t>();
        auto* maskBytes = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWaveMaskUb].GetPhyAddr());
        if (trackMask) for (uint32_t i = 0U; i < 8U; ++i) mask64.SetValue(i, 0ULL);
        while (cur < end) {
            if (ringSlot + 4U > kStageRingRows) {
                batch.QuietAll();
                ringSlot = 0U;
            }
            uint32_t expRows[4];
            uint64_t dstOffs[4];
            uint64_t srcAddrs[4];
            uint32_t chunk = 0U;
            while (cur < end && chunk < 4U) {
                const uint32_t packed = mp[cur++];
                expRows[chunk] = packed >> 12U;
                const uint32_t tok = (packed >> 3U) & 511U;
                const uint32_t k = packed & 7U;
                if (trackMask) maskBytes[tok & 63U] |= uint8_t(1U << k);
                dstOffs[chunk] = (kind == 0U) ? RelayOff(bank_, tok, k)
                                              : ((kind == 1U) ? RelayQ3Off(bank_, tok, k)
                                                              : DirectOff(bank_, tok, k));
                srcAddrs[chunk] = base_ + ExpertStageOff(bank_, core_, ringSlot + chunk);
                ++chunk;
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
        const uint64_t doneOff = (kind == 0U) ? WaveRelayOff(bank_, rank_, w)
                                              : ((kind == 1U) ? WaveRelayQ3Off(bank_, rank_ & 3U, w)
                                                              : WaveDirectOff(bank_, rank_, w));
        if (trackMask) {
            FlushSlotMaskAndPublish(batch, myPeer, kind == 1U ? 1U : 0U, w, doneOff);
        } else {
            batch.PublishWave(myPeer, doneOff);
        }
    }

    __aicore__ inline void RunStage0Sender(GM_ADDR expertAddr)
    {
        const bool isLocal = (core_ == 9U);
        const bool isFm = MeshNeighbor(core_);
        const uint32_t myPeer = PeerForSender(core_);
        const uint32_t qp = isFm ? 0U : (core_ - 3U);
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t q3Owner = myPeer ^ 12U;
        const uint32_t directOwner = myPeer;

        WaitScanDoneAndReadCounts();
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));

        if (isLocal) {
            uint16_t head2[kMaxWaves], count2[kMaxWaves];
            uint16_t head3[kMaxWaves], count3[kMaxWaves];
            const uint32_t off2 = CollectOwnerBuckets(relayOwner, head2, count2, 0U);
            if (offloadWaves_ > 0U) {
                CollectOwnerBuckets(q3Owner, head3, count3, off2);
            }
            for (uint32_t w = 0U; w < waves_; ++w) {
                CopyLocalWave<0U>(expertGm, head2[w], head2[w] + count2[w], w, w < offloadWaves_);
                if (w < offloadWaves_) {
                    CopyLocalWave<1U>(expertGm, head3[w], head3[w] + count3[w], w, true);
                }
            }
            uint16_t head0[kMaxWaves], count0[kMaxWaves];
            CollectOwnerBuckets(directOwner, head0, count0, 0U);
            for (uint32_t w = 0U; w < waves_; w += 2U) {
                CopyLocalWave<2U>(expertGm, head0[w], head0[w] + count0[w], w, false);
            }
            auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
            return;
        }

        // URMA Stage-0 sender (cores 0..2 FM URMA, cores 3..6 Clos URMA)
        const uint32_t relayTotal = SumOwnerCount(relayOwner);
        const uint32_t q3TotalBound = (isFm && offloadWaves_ > 0U) ? SumOwnerCount(q3Owner) : 0U;
        const uint32_t directTotal = SumOwnerCount(directOwner);
        const uint32_t totalBound = relayTotal + q3TotalBound + directTotal;

        WaitCredit(myPeer);
        UrmaBatch batch;
        batch.Init(base_, rank_, core_, qp, ub_[kWqeScratchUb]);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        auto mask64 = ub_[kWaveMaskUb].ReinterpretCast<uint64_t>();
        auto* maskBytes = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWaveMaskUb].GetPhyAddr());

        if (totalBound <= kStageRingRows) {
            if (isFm) {
                uint16_t head2[kMaxWaves], count2[kMaxWaves];
                uint16_t head3[kMaxWaves], count3[kMaxWaves];
                uint16_t head0[kMaxWaves], count0[kMaxWaves];
                const uint32_t off2 = CollectOwnerBuckets(relayOwner, head2, count2, 0U);
                bool extraCollected = false;
                uint32_t slot = 0U;
                // Wave 0 Q2 streaming to ignite FM URMA immediately, overlapping Q3+Q0 bucket collects.
                {
                    const bool trackMask = (offloadWaves_ > 0U);
                    if (trackMask) for (uint32_t i = 0U; i < 8U; ++i) mask64.SetValue(i, 0ULL);
                    uint32_t sent = 0U, cur = head2[0];
                    const uint32_t w0Count = count2[0];
                    const uint64_t progAddr = base_ + StageW0ProgOff(bank_, core_);
                    const uint64_t epTag = epoch_ << 16U;
                    while (sent < w0Count) {
                        uint64_t v = 0ULL;
                        do {
                            ReadGm(m, progAddr, kLine, true);
                            v = m.GetValue(0U);
                        } while (v < epTag || uint32_t(v & 0xFFFFU) <= sent);
                        const uint32_t avail = uint32_t(v & 0xFFFFU);
                        while (sent < avail && sent < w0Count) {
                            const uint32_t packed = mp[cur++];
                            const uint32_t tok = (packed >> 3U) & 511U;
                            const uint32_t k = packed & 7U;
                            if (trackMask) maskBytes[tok & 63U] |= uint8_t(1U << k);
                            batch.EnqueuePut(myPeer, RelayOff(bank_, tok, k),
                                             base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                            ++sent;
                            if (sent == 4U) {
                                batch.FlushBatch();
                                if (!extraCollected) {
                                    CollectFmExtraBuckets(off2, q3Owner, head3, count3, directOwner, head0, count0, extraCollected);
                                }
                            }
                        }
                        if (sent < 4U) {
                            batch.FlushBatch();
                            if (!extraCollected) {
                                CollectFmExtraBuckets(off2, q3Owner, head3, count3, directOwner, head0, count0, extraCollected);
                            }
                        }
                    }
                    if (trackMask) {
                        FlushSlotMaskAndPublish(batch, myPeer, 0U, 0U, WaveRelayOff(bank_, rank_, 0U));
                    } else {
                        batch.PublishWave(myPeer, WaveRelayOff(bank_, rank_, 0U));
                    }
                    if (!extraCollected) {
                        CollectFmExtraBuckets(off2, q3Owner, head3, count3, directOwner, head0, count0, extraCollected);
                    }
                }
                if (offloadWaves_ > 0U) {
                    for (uint32_t i = 0U; i < 8U; ++i) mask64.SetValue(i, 0ULL);
                    const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, 1U);
                    do { ReadGm(m, rAddr, kLine, true); } while (m.GetValue(0U) < epoch_);
                    for (uint32_t cur = head3[0], end = cur + count3[0]; cur < end; ++cur) {
                        const uint32_t packed = mp[cur];
                        const uint32_t tok = (packed >> 3U) & 511U;
                        const uint32_t k = packed & 7U;
                        maskBytes[tok & 63U] |= uint8_t(1U << k);
                        batch.EnqueuePut(myPeer, RelayQ3Off(bank_, tok, k),
                                         base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                    }
                    FlushSlotMaskAndPublish(batch, myPeer, 1U, 0U, WaveRelayQ3Off(bank_, rank_ & 3U, 0U));
                }
                for (uint32_t w = 1U; w < waves_; ++w) {
                    const bool trackMask = (w < offloadWaves_);
                    if (trackMask) for (uint32_t i = 0U; i < 8U; ++i) mask64.SetValue(i, 0ULL);
                    const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, 3U * w + 0U);
                    do { ReadGm(m, rAddr, kLine, true); } while (m.GetValue(0U) < epoch_);
                    for (uint32_t cur = head2[w], end = cur + count2[w]; cur < end; ++cur) {
                        const uint32_t packed = mp[cur];
                        const uint32_t tok = (packed >> 3U) & 511U;
                        const uint32_t k = packed & 7U;
                        if (trackMask) maskBytes[tok & 63U] |= uint8_t(1U << k);
                        batch.EnqueuePut(myPeer, RelayOff(bank_, tok, k),
                                         base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                    }
                    if (trackMask) {
                        FlushSlotMaskAndPublish(batch, myPeer, 0U, w, WaveRelayOff(bank_, rank_, w));
                    } else {
                        batch.PublishWave(myPeer, WaveRelayOff(bank_, rank_, w));
                    }
                    if (w < offloadWaves_) {
                        for (uint32_t i = 0U; i < 8U; ++i) mask64.SetValue(i, 0ULL);
                        const uint64_t r3Addr = base_ + StageReadyOff(bank_, core_, 3U * w + 1U);
                        do { ReadGm(m, r3Addr, kLine, true); } while (m.GetValue(0U) < epoch_);
                        for (uint32_t cur = head3[w], end = cur + count3[w]; cur < end; ++cur) {
                            const uint32_t packed = mp[cur];
                            const uint32_t tok = (packed >> 3U) & 511U;
                            const uint32_t k = packed & 7U;
                            maskBytes[tok & 63U] |= uint8_t(1U << k);
                            batch.EnqueuePut(myPeer, RelayQ3Off(bank_, tok, k),
                                             base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                        }
                        FlushSlotMaskAndPublish(batch, myPeer, 1U, w, WaveRelayQ3Off(bank_, rank_ & 3U, w));
                    }
                }
                // Phase 1 FM URMA: Direct Q0 waves (staged at kStageRingRows - directTotal).
                slot = kStageRingRows - directTotal;
                for (uint32_t w = 0U; w < waves_; ++w) {
                    const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, 3U * w + 2U);
                    do { ReadGm(m, rAddr, kLine, true); } while (m.GetValue(0U) < epoch_);
                    for (uint32_t cur = head0[w], end = cur + count0[w]; cur < end; ++cur) {
                        const uint32_t packed = mp[cur];
                        const uint32_t tok = (packed >> 3U) & 511U;
                        const uint32_t k = packed & 7U;
                        batch.EnqueuePut(myPeer, DirectOff(bank_, tok, k),
                                         base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                    }
                    batch.PublishWave(myPeer, WaveDirectOff(bank_, rank_, w));
                }
            } else {
                // Clos URMA sender (cores 3..6): Relay w = offloadWaves_..waves_-1, then Direct w = 0..waves_-1.
                uint16_t headD[kMaxWaves], countD[kMaxWaves];
                bool directCollected = false;
                if (offloadWaves_ < waves_) {
                    uint16_t headR[kMaxWaves], countR[kMaxWaves];
                    const uint32_t offR = CollectOwnerBuckets(relayOwner, headR, countR, 0U);
                    uint32_t slot = 0U;
                    // Stream first Relay wave (w = offloadWaves_) and overlap Direct bucket collect!
                    {
                        const uint32_t w0 = offloadWaves_;
                        uint32_t sent = 0U, cur = headR[w0];
                        const uint32_t w0Count = countR[w0];
                        const uint64_t progAddr = base_ + StageW0ProgOff(bank_, core_);
                        const uint64_t epTag = epoch_ << 16U;
                        while (sent < w0Count) {
                            uint64_t v = 0ULL;
                            do {
                                ReadGm(m, progAddr, kLine, true);
                                v = m.GetValue(0U);
                            } while (v < epTag || uint32_t(v & 0xFFFFU) <= sent);
                            const uint32_t avail = uint32_t(v & 0xFFFFU);
                            while (sent < avail && sent < w0Count) {
                                const uint32_t packed = mp[cur++];
                                const uint32_t tok = (packed >> 3U) & 511U;
                                const uint32_t k = packed & 7U;
                                batch.EnqueuePut(myPeer, RelayOff(bank_, tok, k),
                                                 base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                                ++sent;
                                if (sent == 4U) {
                                    batch.FlushBatch();
                                    if (!directCollected) {
                                        CollectOwnerBuckets(directOwner, headD, countD, offR);
                                        directCollected = true;
                                    }
                                }
                            }
                            if (sent < 4U) {
                                batch.FlushBatch();
                                if (!directCollected) {
                                    CollectOwnerBuckets(directOwner, headD, countD, offR);
                                    directCollected = true;
                                }
                            }
                        }
                        batch.PublishWave(myPeer, WaveRelayOff(bank_, rank_, w0));
                    }
                    for (uint32_t w = offloadWaves_ + 1U; w < waves_; ++w) {
                        const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, 3U * w + 0U);
                        do { ReadGm(m, rAddr, kLine, true); } while (m.GetValue(0U) < epoch_);
                        for (uint32_t cur = headR[w], end = cur + countR[w]; cur < end; ++cur) {
                            const uint32_t packed = mp[cur];
                            const uint32_t tok = (packed >> 3U) & 511U;
                            const uint32_t k = packed & 7U;
                            batch.EnqueuePut(myPeer, RelayOff(bank_, tok, k),
                                             base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                        }
                        batch.PublishWave(myPeer, WaveRelayOff(bank_, rank_, w));
                    }
                    if (!directCollected) {
                        CollectOwnerBuckets(directOwner, headD, countD, offR);
                    }
                    slot = kStageRingRows - directTotal;
                    for (uint32_t w = 0U; w < waves_; ++w) {
                        const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, 3U * w + 2U);
                        do { ReadGm(m, rAddr, kLine, true); } while (m.GetValue(0U) < epoch_);
                        for (uint32_t cur = headD[w], end = cur + countD[w]; cur < end; ++cur) {
                            const uint32_t packed = mp[cur];
                            const uint32_t tok = (packed >> 3U) & 511U;
                            const uint32_t k = packed & 7U;
                            batch.EnqueuePut(myPeer, DirectOff(bank_, tok, k),
                                             base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                        }
                        batch.PublishWave(myPeer, WaveDirectOff(bank_, rank_, w));
                    }
                } else {
                    // offloadWaves_ == waves_: Clos carries Direct only; stream Direct Wave 0 immediately!
                    CollectOwnerBuckets(directOwner, headD, countD, 0U);
                    uint32_t slot = 0U;
                    {
                        uint32_t sent = 0U, cur = headD[0];
                        const uint32_t w0Count = countD[0];
                        const uint64_t progAddr = base_ + StageW0ProgOff(bank_, core_);
                        const uint64_t epTag = epoch_ << 16U;
                        while (sent < w0Count) {
                            uint64_t v = 0ULL;
                            do {
                                ReadGm(m, progAddr, kLine, true);
                                v = m.GetValue(0U);
                            } while (v < epTag || uint32_t(v & 0xFFFFU) <= sent);
                            const uint32_t avail = uint32_t(v & 0xFFFFU);
                            while (sent < avail && sent < w0Count) {
                                const uint32_t packed = mp[cur++];
                                const uint32_t tok = (packed >> 3U) & 511U;
                                const uint32_t k = packed & 7U;
                                batch.EnqueuePut(myPeer, DirectOff(bank_, tok, k),
                                                 base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                                ++sent;
                            }
                            if (sent <= 4U) batch.FlushBatch();
                        }
                        batch.PublishWave(myPeer, WaveDirectOff(bank_, rank_, 0U));
                    }
                    for (uint32_t w = 1U; w < waves_; ++w) {
                        const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, 3U * w + 2U);
                        do { ReadGm(m, rAddr, kLine, true); } while (m.GetValue(0U) < epoch_);
                        for (uint32_t cur = headD[w], end = cur + countD[w]; cur < end; ++cur) {
                            const uint32_t packed = mp[cur];
                            const uint32_t tok = (packed >> 3U) & 511U;
                            const uint32_t k = packed & 7U;
                            batch.EnqueuePut(myPeer, DirectOff(bank_, tok, k),
                                             base_ + ExpertStageOff(bank_, core_, slot++), kRowBytes);
                        }
                        batch.PublishWave(myPeer, WaveDirectOff(bank_, rank_, w));
                    }
                }
            }
        } else {
            // Skew fallback (>2048 rows to one peer): inline pipelined staging with ring wrap.
            uint32_t ringSlot = 0U;
            if (isFm) {
                uint16_t head2[kMaxWaves], count2[kMaxWaves];
                uint16_t head3[kMaxWaves], count3[kMaxWaves];
                const uint32_t off2 = CollectOwnerBuckets(relayOwner, head2, count2, 0U);
                if (offloadWaves_ > 0U) CollectOwnerBuckets(q3Owner, head3, count3, off2);
                for (uint32_t w = 0U; w < waves_; ++w) {
                    SendInlineWave(expertGm, batch, myPeer, ringSlot, head2[w], head2[w] + count2[w], 0U, w, w < offloadWaves_);
                    if (w < offloadWaves_) {
                        SendInlineWave(expertGm, batch, myPeer, ringSlot, head3[w], head3[w] + count3[w], 1U, w, true);
                    }
                }
                uint16_t head0[kMaxWaves], count0[kMaxWaves];
                CollectOwnerBuckets(directOwner, head0, count0, 0U);
                for (uint32_t w = 0U; w < waves_; ++w) {
                    SendInlineWave(expertGm, batch, myPeer, ringSlot, head0[w], head0[w] + count0[w], 2U, w, false);
                }
            } else {
                if (offloadWaves_ < waves_) {
                    uint16_t headR[kMaxWaves], countR[kMaxWaves];
                    CollectOwnerBuckets(relayOwner, headR, countR, 0U);
                    for (uint32_t w = offloadWaves_; w < waves_; ++w) {
                        SendInlineWave(expertGm, batch, myPeer, ringSlot, headR[w], headR[w] + countR[w], 0U, w, false);
                    }
                }
                uint16_t headD[kMaxWaves], countD[kMaxWaves];
                CollectOwnerBuckets(directOwner, headD, countD, 0U);
                for (uint32_t w = 0U; w < waves_; ++w) {
                    SendInlineWave(expertGm, batch, myPeer, ringSlot, headD[w], headD[w] + countD[w], 2U, w, false);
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
        UrmaBatch batch;
        constexpr uint32_t qp = 4U;
        batch.Init(base_, rank_, core_, qp, ub_[kWqeScratchUb]);
        ReturnWrites returns;
        returns.Init(base_, partner, qp, ub_[kReturnWqeUb]);
        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        auto planBuf = ub_[kStage1PlanUb].ReinterpretCast<uint32_t>();
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();

        for (uint32_t w = 0U; w < waves_; ++w) {
            const uint32_t t0 = w * kWaveTokens;
            if (w < offloadWaves_) {
                const uint64_t readyAddr = base_ + PartialWaveReadyOff(bank_, w);
                uint64_t activeBm = 0ULL;
                while (true) {
                    ReadGm(m, readyAddr, kLine, true);
                    if (m.GetValue(0U) >= epoch_) {
                        activeBm = m.GetValue(1U);
                        break;
                    }
                }
                for (uint64_t bm = activeBm; bm; bm &= bm - 1ULL) {
                    const uint32_t t = uint32_t(__builtin_ctzll(bm));
                    const uint32_t tok = t0 + t;
                    batch.EnqueuePut(partner, RetOff(bank_, tok), base_ + StageOff(bank_, tok), kRowBytes);
                }
                const uint64_t markSrcOff = Stage1MarkSrcOff(bank_, 0U, w);
                m.SetValue(0U, epoch_);
                m.SetValue(1U, activeBm);
                m.SetValue(2U, 0ULL);
                m.SetValue(3U, 0ULL);
                Fence<HardEvent::S_MTE3>(EVENT_ID6);
                DataCopy(Gm<uint64_t>(base_ + markSrcOff, true), m, 4U);
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                batch.PublishWave32(partner, WaveStage1Off(bank_, w), markSrcOff);
            } else {
                const uint32_t n = t0 < peerBs_ ? ((peerBs_ - t0) < kWaveTokens ? (peerBs_ - t0) : kWaveTokens) : 0U;
                uint32_t active = 0U;
                if (n != 0U) {
                    Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    DataCopy(planBuf.ReinterpretCast<int32_t>(), plansGm[(planPitch_ + t0) * 16U], n * 16U);
                    active = returns.Prepare(planBuf, n, base_ + StageOff(bank_, t0), RetOff(bank_, t0));
                }
                const uint64_t readyAddr = base_ + PartialWaveReadyOff(bank_, w);
                do {
                    ReadGm(m, readyAddr, kLine, true);
                } while (m.GetValue(0U) < epoch_);
                returns.Submit(active);
                const uint64_t markSrcOff = Stage1MarkSrcOff(bank_, 0U, w);
                m.SetValue(0U, epoch_);
                m.SetValue(1U, ~0ULL);
                m.SetValue(2U, 0ULL);
                m.SetValue(3U, 0ULL);
                Fence<HardEvent::S_MTE3>(EVENT_ID6);
                DataCopy(Gm<uint64_t>(base_ + markSrcOff, true), m, 4U);
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                batch.PublishWave32(partner, WaveStage1Off(bank_, w), markSrcOff);
            }
        }
        batch.QuietAll();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void PublishReplicas(uint64_t baseOff, LocalTensor<uint64_t>& mark)
    {
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        for (uint32_t rep = 0; rep < kReadyReplicas; ++rep) {
            DataCopy(Gm<uint64_t>(base_ + baseOff + rep * kReplicaStride, true), mark, 4U);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ inline uint64_t MergeQuadSlotMasks(uint32_t isQ3, uint32_t w)
    {
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        auto merged = ub_[kWaveMaskUb].ReinterpretCast<uint64_t>();
        ReadGm(st, base_ + WaveSlotMaskOff(bank_, isQ3, w, 0U), kQuadSize * kWaveMaskBytes, true);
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
        DataCopy(Gm<uint64_t>(base_ + WaveMergedMaskOff(bank_, isQ3, w), true), merged, 8U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        return activeBm;
    }

    __aicore__ inline void RunCoordinator()
    {
        auto mark = ub_[kEpochMarkerUb].ReinterpretCast<uint64_t>();
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint32_t halfBase = rank_ & ~7U;
        const uint32_t quadBase = rank_ & ~3U;
        uint32_t relayW = 0U, q3W = 0U, directW = 0U, stage1W = 0U, partialW = 0U, partialQ3W = 0U;
        uint64_t partialActiveBm[kMaxWaves]{};
        uint64_t partialQ3ActiveBm[kMaxWaves]{};
        uint64_t retBm8[kMaxWaves]{};
        uint64_t retBm12[kMaxWaves]{};

        while (relayW < waves_ || q3W < offloadWaves_ || directW < waves_ ||
               stage1W < waves_ || partialW < waves_ || partialQ3W < offloadWaves_) {
            // 1. Q2 Relay arrival: for w < offloadWaves_ wait ONLY 4 Quad senders; for w >= offloadWaves_ wait 8 Half senders.
            if (relayW < waves_) {
                if (relayW < offloadWaves_) {
                    ReadGm(st, base_ + WaveRelayOff(bank_, quadBase, relayW), kQuadSize * kLine, true);
                    if (st.GetValue(0U) >= epoch_ && st.GetValue(4U) >= epoch_ &&
                        st.GetValue(8U) >= epoch_ && st.GetValue(12U) >= epoch_) {
                        const uint64_t bm = MergeQuadSlotMasks(0U, relayW);
                        partialActiveBm[relayW] = bm;
                        mark.SetValue(0U, epoch_);
                        mark.SetValue(1U, bm);
                        mark.SetValue(2U, 0ULL);
                        mark.SetValue(3U, 0ULL);
                        PublishReplicas(WaveRelayReadyOff(bank_, relayW, 0U), mark);
                        ++relayW;
                    }
                } else {
                    ReadGm(st, base_ + WaveRelayOff(bank_, halfBase, relayW), 8U * kLine, true);
                    bool ok = true;
                    for (uint32_t i = 0U; i < 8U; ++i) {
                        if (st.GetValue(i * 4U) < epoch_) { ok = false; break; }
                    }
                    if (ok) {
                        mark.SetValue(0U, epoch_);
                        mark.SetValue(1U, ~0ULL);
                        mark.SetValue(2U, 0ULL);
                        mark.SetValue(3U, 0ULL);
                        PublishReplicas(WaveRelayReadyOff(bank_, relayW, 0U), mark);
                        ++relayW;
                    }
                }
            }
            // 2. Q3 Offload Relay arrival (4 Quad senders, w < offloadWaves_).
            if (q3W < offloadWaves_) {
                ReadGm(st, base_ + WaveRelayQ3Off(bank_, 0U, q3W), kQuadSize * kLine, true);
                if (st.GetValue(0U) >= epoch_ && st.GetValue(4U) >= epoch_ &&
                    st.GetValue(8U) >= epoch_ && st.GetValue(12U) >= epoch_) {
                    const uint64_t bm = MergeQuadSlotMasks(1U, q3W);
                    partialQ3ActiveBm[q3W] = bm;
                    mark.SetValue(0U, epoch_);
                    mark.SetValue(1U, bm);
                    mark.SetValue(2U, 0ULL);
                    mark.SetValue(3U, 0ULL);
                    PublishReplicas(WaveQ3ReadyOff(bank_, q3W, 0U), mark);
                    ++q3W;
                }
            }
            // 3. Partial Q2 reduction done -> wake core 7 (rank -> rank^8).
            if (partialW < relayW) {
                ReadGm(st, base_ + PartialDoneOff(bank_, 0U, partialW), kReducers * kLine, true);
                bool ok = true;
                for (uint32_t r = 0U; r < kReducers; ++r) {
                    if (st.GetValue(r * 4U) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    mark.SetValue(0U, epoch_);
                    mark.SetValue(1U, partialActiveBm[partialW]);
                    mark.SetValue(2U, 0ULL);
                    mark.SetValue(3U, 0ULL);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    DataCopy(Gm<uint64_t>(base_ + PartialWaveReadyOff(bank_, partialW), true), mark, 4U);
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    ++partialW;
                }
            }
            // 4. Partial Q3 reduction done -> wake core 43 (rank -> rank^12).
            if (partialQ3W < q3W) {
                ReadGm(st, base_ + PartialQ3DoneOff(bank_, 0U, partialQ3W), kReducers * kLine, true);
                bool ok = true;
                for (uint32_t r = 0U; r < kReducers; ++r) {
                    if (st.GetValue(r * 4U) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    mark.SetValue(0U, epoch_);
                    mark.SetValue(1U, partialQ3ActiveBm[partialQ3W]);
                    mark.SetValue(2U, 0ULL);
                    mark.SetValue(3U, 0ULL);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    DataCopy(Gm<uint64_t>(base_ + PartialQ3WaveReadyOff(bank_, partialQ3W), true), mark, 4U);
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    ++partialQ3W;
                }
            }
            // 5. Direct arrival (all 8 Half senders).
            if (directW < waves_) {
                ReadGm(st, base_ + WaveDirectOff(bank_, halfBase, directW), 8U * kLine, true);
                bool ok = true;
                for (uint32_t i = 0U; i < 8U; ++i) {
                    if (st.GetValue(i * 4U) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    if (directW < stage1W) {
                        mark.SetValue(0U, epoch_);
                        mark.SetValue(1U, retBm8[directW]);
                        mark.SetValue(2U, retBm12[directW]);
                        mark.SetValue(3U, 0ULL);
                        PublishReplicas(WaveFinalReadyOff(bank_, directW, 0U), mark);
                    }
                    ++directW;
                }
            }
            // 6. Stage-1 return arrival (rank^8 always, plus rank^12 when stage1W < offloadWaves_).
            if (stage1W < waves_) {
                ReadGm(st, base_ + WaveStage1Off(bank_, stage1W), kLine, true);
                if (st.GetValue(0U) >= epoch_) {
                    const uint64_t bm8 = st.GetValue(1U);
                    bool ok12 = true;
                    uint64_t bm12 = 0ULL;
                    if (stage1W < offloadWaves_) {
                        ReadGm(st, base_ + WaveStage1Q3Off(bank_, stage1W), kLine, true);
                        if (st.GetValue(0U) < epoch_) {
                            ok12 = false;
                        } else {
                            bm12 = st.GetValue(1U);
                        }
                    }
                    if (ok12) {
                        retBm8[stage1W] = bm8;
                        retBm12[stage1W] = bm12;
                        if (stage1W < directW) {
                            mark.SetValue(0U, epoch_);
                            mark.SetValue(1U, bm8);
                            mark.SetValue(2U, bm12);
                            mark.SetValue(3U, 0ULL);
                            PublishReplicas(WaveFinalReadyOff(bank_, stage1W, 0U), mark);
                        }
                        ++stage1W;
                    }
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

    __aicore__ inline void IssueFinalInputsHybrid(
        uint32_t tok, uint32_t directMask, bool need8, bool need12, uint32_t offset)
    {
        auto inputs = ub_[offset].ReinterpretCast<uint16_t>();
        uint32_t idx = 0U;
        for (uint32_t pending = directMask; pending; pending &= pending - 1U) {
            const uint32_t k = __builtin_ctz(pending);
            DataCopy(inputs[idx * kHidden], Gm<uint16_t>(base_ + DirectOff(bank_, tok, k)), kHidden);
            ++idx;
        }
        if (need8) {
            DataCopy(inputs[idx * kHidden], Gm<uint16_t>(base_ + RetOff(bank_, tok)), kHidden);
            ++idx;
        }
        if (need12) {
            DataCopy(inputs[idx * kHidden], Gm<uint16_t>(base_ + RetQ3Off(bank_, tok)), kHidden);
            ++idx;
        }
    }

    __aicore__ inline void FinishFinalHybrid(
        uint32_t tok, uint32_t directMask, bool need8, bool need12, uint32_t offset,
        LocalTensor<float> weights, GlobalTensor<uint16_t>& outputGm)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto* rows = reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[offset].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        float ws[kSlots];
        uint32_t n = 0U;
        for (uint32_t pending = directMask; pending; pending &= pending - 1U) {
            ws[n++] = weights.GetValue(__builtin_ctz(pending));
        }
        if (need8) ws[n++] = 1.0f;
        if (need12) ws[n++] = 1.0f;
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

        uint32_t bsQ3 = 0U;
        if (offloadWaves_ > 0U) {
            while (true) {
                ReadGm(m, base_ + RemotePlanMetaOff(bank_), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    bsQ3 = uint32_t(m.GetValue(1U));
                    break;
                }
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
        auto peerPlans = ub_[kPeerPlanUb].ReinterpretCast<int32_t>();
        auto q3Plans = ub_[kQ3PlanUb].ReinterpretCast<int32_t>();

        constexpr uint16_t blocks = kPlanBytes / kLine;
        constexpr uint16_t gap = (kReducers - 1U) * blocks;
        const uint16_t ownCount = ownBs_ > r ? uint16_t((ownBs_ + kReducers - 1U - r) / kReducers) : 0U;
        const uint16_t peerCount = peerBs_ > r ? uint16_t((peerBs_ + kReducers - 1U - r) / kReducers) : 0U;
        const uint32_t maxOffTok = offloadWaves_ * kWaveTokens;
        const uint32_t q3ValidTok = bsQ3 < maxOffTok ? bsQ3 : maxOffTok;
        const uint16_t q3Count = q3ValidTok > r ? uint16_t((q3ValidTok + kReducers - 1U - r) / kReducers) : 0U;
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        if (ownCount > 0U) {
            DataCopy(localPlans, plansGm[r * kPlanWords], DataCopyParams{ownCount, blocks, gap, 0U});
        }
        if (peerCount > 0U) {
            DataCopy(peerPlans, plansGm[(planPitch_ + r) * kPlanWords], DataCopyParams{peerCount, blocks, gap, 0U});
        }
        if (q3Count > 0U) {
            auto remoteQ3 = Gm<int32_t>(base_ + RemotePlanOff(bank_), true);
            DataCopy(q3Plans, remoteQ3[r * kPlanWords], DataCopyParams{q3Count, blocks, gap, 0U});
        }
        Fence<HardEvent::MTE2_S>(EVENT_ID6);

        const uint64_t myWaveBits = (1ULL << r) | (1ULL << (r + kReducers));
        uint32_t partialW = 0U, partialQ3W = 0U, finalW = 0U;
        bool consumerSignaled = false;

        while (partialW < waves_ || partialQ3W < offloadWaves_ || finalW < waves_) {
            // 1. Q2 Partial wave (priority to keep core 7 Stage-1A fed).
            if (partialW < waves_) {
                ReadGm(m, base_ + WaveRelayReadyOff(bank_, partialW, rep), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    const uint64_t activeBm = m.GetValue(1U);
                    const bool isOff = (partialW < offloadWaves_);
                    if (!isOff || (activeBm & myWaveBits) != 0ULL) {
                        if (isOff) {
                            ReadGm(waveMask, base_ + WaveMergedMaskOff(bank_, 0U, partialW), kWaveMaskBytes, true);
                        }
                        for (uint32_t sub = 0U; sub < (kWaveTokens / kReducers); ++sub) {
                            const uint32_t t = sub * kReducers + r;
                            const uint32_t tok = partialW * kWaveTokens + t;
                            if (tok < peerBs_) {
                                auto planBuf = peerPlans[(tok / kReducers) * kPlanWords];
                                auto weights = planBuf[8U].ReinterpretCast<float>();
                                const uint32_t relayMask = isOff
                                                               ? uint32_t(maskBytes[t])
                                                               : (planBuf.ReinterpretCast<uint32_t>().GetValue(0U) >> 8U);
                                if (relayMask != 0U) {
                                    Duplicate(accum, 0.0f, kHidden);
                                    PipeBarrier<PIPE_V>();
                                    ReduceMask(relayMask, base_ + RelayOff(bank_, tok, 0U), weights);
                                    Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
                                    Fence<HardEvent::V_MTE3>(EVENT_ID6);
                                    DataCopy(Gm<uint16_t>(base_ + StageOff(bank_, tok), true),
                                             outEl.ReinterpretCast<uint16_t>(), kHidden);
                                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                                }
                            }
                        }
                    }
                    WriteMarker(m, base_ + PartialDoneOff(bank_, r, partialW), epoch_);
                    ++partialW;
                    continue;
                }
            }
            // 2. Q3 Offload Partial wave (priority to keep core 43 Stage-1B fed).
            if (partialQ3W < offloadWaves_) {
                ReadGm(m, base_ + WaveQ3ReadyOff(bank_, partialQ3W, rep), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    const uint64_t activeBm = m.GetValue(1U);
                    if ((activeBm & myWaveBits) != 0ULL) {
                        ReadGm(waveMask, base_ + WaveMergedMaskOff(bank_, 1U, partialQ3W), kWaveMaskBytes, true);
                        for (uint32_t sub = 0U; sub < (kWaveTokens / kReducers); ++sub) {
                            const uint32_t t = sub * kReducers + r;
                            const uint32_t tok = partialQ3W * kWaveTokens + t;
                            const uint32_t slotMask = uint32_t(maskBytes[t]);
                            if (tok < q3ValidTok && slotMask != 0U) {
                                auto planBuf = q3Plans[(tok / kReducers) * kPlanWords];
                                auto weights = planBuf[8U].ReinterpretCast<float>();
                                Duplicate(accum, 0.0f, kHidden);
                                PipeBarrier<PIPE_V>();
                                ReduceMask(slotMask, base_ + RelayQ3Off(bank_, tok, 0U), weights);
                                Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
                                Fence<HardEvent::V_MTE3>(EVENT_ID6);
                                DataCopy(Gm<uint16_t>(base_ + StageQ3Off(bank_, tok), true),
                                         outEl.ReinterpretCast<uint16_t>(), kHidden);
                                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                            }
                        }
                    }
                    WriteMarker(m, base_ + PartialQ3DoneOff(bank_, r, partialQ3W), epoch_);
                    ++partialQ3W;
                    continue;
                }
            }
            // 3. Final wave.
            if (finalW < waves_) {
                ReadGm(m, base_ + WaveFinalReadyOff(bank_, finalW, rep), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    const uint64_t retBm8 = m.GetValue(1U);
                    const uint64_t retBm12 = m.GetValue(2U);
                    const bool isOff = (finalW < offloadWaves_);
                    for (uint32_t sub = 0U; sub < kWaveTokens / kReducers; sub += kFinalBanks) {
                        const uint32_t t0 = sub * kReducers + r;
                        const uint32_t tok = finalW * kWaveTokens + t0;
                        if (tok >= ownBs_) break;
                        const uint32_t next = tok + kReducers;
                        const bool paired = (kFinalBanks == 2U) && (next < ownBs_);
                        auto planBuf = localPlans[(tok / kReducers) * kPlanWords];
                        auto weights = planBuf[8U].ReinterpretCast<float>();
                        const uint32_t masks0 = planBuf.ReinterpretCast<uint32_t>().GetValue(0U);
                        const uint32_t masks1 = paired ? planBuf.ReinterpretCast<uint32_t>().GetValue(kPlanWords) : 0U;
                        const uint32_t dMask0 = masks0 & 255U;
                        const bool n8_0 = isOff ? (((retBm8 >> t0) & 1ULL) != 0ULL) : ((masks0 >> 8U) != 0U);
                        const bool n12_0 = isOff && (((retBm12 >> t0) & 1ULL) != 0ULL);
                        const uint32_t t1 = t0 + kReducers;
                        const uint32_t dMask1 = paired ? (masks1 & 255U) : 0U;
                        const bool n8_1 = paired && (isOff ? (((retBm8 >> t1) & 1ULL) != 0ULL) : ((masks1 >> 8U) != 0U));
                        const bool n12_1 = paired && isOff && (((retBm12 >> t1) & 1ULL) != 0ULL);
                        Fence<HardEvent::V_MTE2>(EVENT_ID6);
                        IssueFinalInputsHybrid(tok, dMask0, n8_0, n12_0, kFinalInputsUb);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                        if (paired) IssueFinalInputsHybrid(next, dMask1, n8_1, n12_1, kFinalInputsUb + kFinalBankBytes);
                        const bool isLastSub = (sub + kFinalBanks >= kWaveTokens / kReducers) ||
                                               (tok + kFinalBanks * kReducers >= ownBs_);
                        if (partialW == waves_ && partialQ3W == offloadWaves_ &&
                            finalW + 1U == waves_ && isLastSub) {
                            for (uint32_t i = 0U; i < 4U; ++i) m.SetValue(i, epoch_);
                            Fence<HardEvent::S_MTE3>(EVENT_ID5);
                            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
                            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
                            DataCopy(Gm<uint64_t>(base_ + ConsumerDoneOff(bank_, core_), true), m, 4U);
                            consumerSignaled = true;
                        }
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
                        FinishFinalHybrid(tok, dMask0, n8_0, n12_0, kFinalInputsUb, weights, outputGm);
                        if (paired) {
                            Fence<HardEvent::MTE2_V>(EVENT_ID6);
                            FinishFinalHybrid(next, dMask1, n8_1, n12_1, kFinalInputsUb + kFinalBankBytes,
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
    uint32_t rank_ = 0U, core_ = 0U, bank_ = 0U, ownBs_ = 0U, peerBs_ = 0U, waves_ = 0U, offloadWaves_ = 0U;
};
}  // namespace UbxCombine::Pair8Urma
