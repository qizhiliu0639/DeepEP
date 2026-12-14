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
constexpr uint32_t kRanks = 16U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kReducers = 32U;
constexpr uint32_t kReadyReplicas = 16U;
constexpr uint32_t kLine = 32U;
constexpr uint32_t kUrmaBatch = 32U;
constexpr uint32_t kStageRingRows = 2048U;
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
constexpr uint64_t kExpertStageBankBytes = 7ULL * kStageRingRows * kMaxRowBytes;

constexpr uint64_t kDirectOffset = 0ULL;
constexpr uint64_t kRelayOffset = kDirectOffset + 2ULL * kDirectBankBytes;
constexpr uint64_t kStageOffset = kRelayOffset + 2ULL * kRelayBankBytes;
constexpr uint64_t kRetOffset = kStageOffset + 2ULL * kStageBankBytes;
constexpr uint64_t kExpertStageOffset = kRetOffset + 2ULL * kRetBankBytes;
// Fixed hidden-independent offsets so switching H (e.g. H=4096 <-> H=3840) on the same
// ElasticBuffer never overlaps data buffers with epoch/control/scan regions.
constexpr uint64_t kControlOffset = 480ULL << 20U;
constexpr uint64_t kWeightOwnerBytes = uint64_t(kMaxTokens) * kSlots * sizeof(float);
constexpr uint64_t kWeightBankBytes = uint64_t(kRanks) * kWeightOwnerBytes;
constexpr uint64_t kWeightTableOffset = 481ULL << 20U;
constexpr uint64_t kScanDataOffset = 482ULL << 20U;
constexpr uint64_t kScanDataBankBytes = uint64_t(kRanks) * kReducers * kScanMaxPerReducer * sizeof(uint32_t);
constexpr uint64_t kScanCompactOffset = 492ULL << 20U;
constexpr uint64_t kScanCompactBankBytes = uint64_t(kRanks) * kReducers * kScanCompactStride * sizeof(uint32_t);
static_assert(kExpertStageOffset + 2ULL * kExpertStageBankBytes <= kControlOffset);
static_assert(kWeightTableOffset + 2ULL * kWeightBankBytes <= kScanDataOffset);
static_assert(kScanDataOffset + 2ULL * kScanDataBankBytes <= kScanCompactOffset);
static_assert(kScanCompactOffset + 2ULL * kScanCompactBankBytes <= Pair8Layout::dafStageOffset);

constexpr uint64_t kEpochCtrl = 0ULL;
constexpr uint64_t kEpochSrcCtrl = 4096ULL;
constexpr uint64_t kCreditCtrl = 8192ULL;
constexpr uint64_t kConsumerDoneCtrl = 16384ULL;
constexpr uint64_t kWaveRelayCtrl = 32768ULL;
constexpr uint64_t kWaveDirectCtrl = 65536ULL;
constexpr uint64_t kWaveStage1Ctrl = 98304ULL;
constexpr uint64_t kPartialDoneCtrl = 114688ULL;
constexpr uint64_t kPartialWaveReadyCtrl = 163840ULL;
constexpr uint64_t kWaveRelayReadyCtrl = 196608ULL;
constexpr uint64_t kWaveFinalReadyCtrl = 229376ULL;
constexpr uint64_t kStageReadyCtrl = 294912ULL;
constexpr uint64_t kScanMetaCtrl = 327680ULL;
constexpr uint64_t kStageW0ProgCtrl = 339968ULL;
constexpr uint64_t kWeightReadyCtrl = 344064ULL;
constexpr uint64_t kWaveMetaBytes = 128ULL;  // 64 B dropMask + 64 B preWeightedMask
constexpr uint64_t kWaveMetaCtrl = 360448ULL;
constexpr uint64_t kWaveMetaSrcCtrl = 425984ULL;
constexpr uint64_t kWaveMergedMetaCtrl = 458752ULL;

// Keep each replica's two banks and eight waves together. Concurrent
// polls of different replicas then address different 512-byte regions.
constexpr uint64_t kReplicaStride = 2ULL * kMaxWaves * kLine;
static_assert(kWaveRelayReadyCtrl + kReadyReplicas * kReplicaStride <= kWaveFinalReadyCtrl);
static_assert(kWaveFinalReadyCtrl + kReadyReplicas * kReplicaStride <= kStageReadyCtrl);
static_assert(kWaveMetaCtrl + 2ULL * 2ULL * kMaxWaves * kRanks * kWaveMetaBytes <= kWaveMetaSrcCtrl);
static_assert(kWaveMetaSrcCtrl + 2ULL * 7ULL * 2ULL * kMaxWaves * kWaveMetaBytes <= kWaveMergedMetaCtrl);
static_assert(kControlOffset + kWaveMergedMetaCtrl + 2ULL * 2ULL * kMaxWaves * kWaveMetaBytes <= kWeightTableOffset);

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

__simd_vf__ inline void ScaleToAccum(__ubuf__ float* dst, __ubuf__ Pair8Reduce::Element* src, float weight)
{
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < kHidden / 64U; ++i) {
        Pair8Reduce::VectorElement packed;
        vector_float x, product;
        asc_loadalign_unpack(packed, src + 64U * i);
        Pair8Reduce::ToFloat(x, packed, mask);
        asc_mul_scalar(product, x, weight, mask);
        asc_storealign(dst + 64U * i, product, mask);
    }
}

__simd_vf__ inline void WeightedAddTwoToAccum(
    __ubuf__ float* dst, __ubuf__ Pair8Reduce::Element* a, __ubuf__ Pair8Reduce::Element* b, float wa, float wb)
{
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < kHidden / 64U; ++i) {
        const uint32_t off = uint32_t(i) * 64U;
        Pair8Reduce::VectorElement av, bv;
        vector_float x, y, wx, wy, total;
        asc_loadalign_unpack(av, a + off);
        asc_loadalign_unpack(bv, b + off);
        Pair8Reduce::ToFloat(x, av, mask);
        Pair8Reduce::ToFloat(y, bv, mask);
        asc_mul_scalar(wx, x, wa, mask);
        asc_mul_scalar(wy, y, wb, mask);
        asc_add(total, wx, wy, mask);
        asc_storealign(dst + off, total, mask);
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

    // Two registers hold four 16-bit wave counts each. At most 32*32
    // compact entries participate, so the prefix sums cannot carry.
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

    // Exclusive wave base + number of entries of that wave on earlier lanes.
    // Multiplication by [1,1,1,0] sums the preceding fields modulo 2^64.
    constexpr uint64_t ones = 0x0001000100010001ULL;
    constexpr uint64_t prior = ones - 1ULL;
    uint64_t posLo = allLo * prior + (scanLo - lo);
    uint64_t posHi = allHi * prior + ((allLo * ones) >> 48U) * ones + (scanHi - hi);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t packed = src[i];
        const uint32_t w = (packed >> 9U) & 7U;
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

// The return plan is immutable. Prepare the addresses before the partial
// wave is ready, but submit payload WQEs only after observing the ready marker.
constexpr uint32_t kWriteBytes = 64U;
constexpr uint32_t kReturnScratchBytes = (kWaveTokens + 2U) * kWriteBytes + kLine;
static_assert(kWaveTokens == 64U);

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
        // Use the SDK mapping of the symmetric base, not the peer's MTE VA.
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
        // A single signaled RO tail. The SDK owns SQ wrap, credits, UB
        // read completion and the doorbell. PublishWave follows on this QP.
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
    // Shared control UB offsets (for senders / stagers / coordinator)
    static constexpr uint32_t kMarkerUb = 0U;
    static constexpr uint32_t kEpochMarkerUb = 32U;
    static constexpr uint32_t kStatusUb = 64U;                  // up to 2048 B
    static constexpr uint32_t kWaveMetaUb = 2112U;              // 128 B: drop[64] + preWeighted[64]
    static constexpr uint32_t kWqeScratchUb = 2560U;            // 2048 B (32 * 64), 512B-aligned
    static constexpr uint32_t kPayloadUb = 4608U;               // 65536 B: 2*4 rows raw or pre-reduce in[2]+accum+out[2]
    static constexpr uint32_t kStageIn0Ub = kPayloadUb;
    static constexpr uint32_t kStageIn1Ub = kStageIn0Ub + kRowBytes;
    static constexpr uint32_t kStageAccumUb = kStageIn1Ub + kRowBytes;
    static constexpr uint32_t kStageOut0Ub = kStageAccumUb + kHidden * 4U;
    static constexpr uint32_t kStageOut1Ub = kStageOut0Ub + kRowBytes;
    static constexpr uint32_t kRouteTileUb = 70144U;            // compact slices (4096 B), reused for wave tokRows (2048 B)
    static constexpr uint32_t kSizesUb = kRouteTileUb + kReducers * kScanCompactStride * 4U;
    static constexpr uint32_t kMatchedUb = 76288U;              // 8192 * 4 = 32768 B
    static constexpr uint32_t kSkewUb = kMatchedUb + kMaxMatched * 4U; // 16384 B: skew scratch, reused for owner FP32 weights
    static_assert(kWaveMetaUb + kWaveMetaBytes <= kWqeScratchUb);
    static_assert(kStageOut1Ub + kRowBytes <= kRouteTileUb);
    static_assert(kPayloadUb + 2U * kWeightOwnerBytes <= kRouteTileUb);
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
    static constexpr uint32_t kRedMergeMetaUb = kRedOutUb + kRowBytes;   // 128 B: drop[64] + preWeighted[64]
    static constexpr uint32_t kRedMarkerUb = kRedMergeMetaUb + 128U;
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
    static_assert(kPeerPlanUb + kPlanSliceBytes <= kFinalInputsUb && kFinalInputsEnd <= kUbBytes);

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

    __aicore__ inline void ReadExpertForReduce(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t>& src, uint32_t row)
    {
        DataCopy(dst, src[uint64_t(row) * kRowHidden + column_], ValidWidth());
        if constexpr (kRowHidden % kHidden != 0) {
            if (ValidWidth() < kHidden) {
                Fence<HardEvent::MTE2_V>(EVENT_ID6);
                Duplicate(dst[ValidWidth()].ReinterpretCast<float>(), 0.0f, (kHidden - ValidWidth()) / 2U);
                PipeBarrier<PIPE_V>();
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
        for (uint32_t i = 0; i < 4U; ++i) m.SetValue(i, epoch_);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(base_ + EpochOff(core_), true), m, 4U);
        if (core_ < 8U) {
            DataCopy(Gm<uint64_t>(base_ + EpochSrcOff(core_), true), m, 4U);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);

        if (core_ >= 42U) {
            RunStage0Stager(expert, plan);
        } else if (core_ < 7U || core_ == 9U) {
            RunStage0Sender(expert, plan);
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
            // Only the seven other senders in our half and the paired
            // subtotal writer wait for this bank, even for empty waves.
            for (uint32_t delta = 1U; delta <= 8U; ++delta) {
                const uint64_t dst = PeerUrmaBase(rank_ ^ delta) + CreditOff(rank_, bank_);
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
    __aicore__ static constexpr uint64_t WaveDirectOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveDirectCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1Off(uint32_t b, uint32_t w)
    {
        return kControlOffset + kWaveStage1Ctrl + (uint64_t(b) * kMaxWaves + w) * kLine;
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
    __aicore__ static constexpr uint64_t WeightReadyOff(uint32_t b, uint32_t peerInHalf)
    {
        return kControlOffset + kWeightReadyCtrl + (uint64_t(b) * 8U + peerInHalf) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveMetaOff(uint32_t b, uint32_t phase, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveMetaCtrl +
               ((((uint64_t(b) * 2U + phase) * kMaxWaves + w) * kRanks) + sender) * kWaveMetaBytes;
    }
    __aicore__ static constexpr uint64_t WaveMetaSrcOff(uint32_t b, uint32_t c, uint32_t phase, uint32_t w)
    {
        return kControlOffset + kWaveMetaSrcCtrl +
               ((((uint64_t(b) * 7U + c) * 2U + phase) * kMaxWaves) + w) * kWaveMetaBytes;
    }
    __aicore__ static constexpr uint64_t WaveMergedMetaOff(uint32_t b, uint32_t phase, uint32_t w)
    {
        return kControlOffset + kWaveMergedMetaCtrl +
               ((uint64_t(b) * 2U + phase) * kMaxWaves + w) * kWaveMetaBytes;
    }
    __aicore__ static constexpr uint64_t WeightTableOff(uint32_t b, uint32_t owner)
    {
        return kWeightTableOffset + uint64_t(b) * kWeightBankBytes + uint64_t(owner) * kWeightOwnerBytes;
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
        if (senderCore < 7U) return otherQuadBase + (senderCore - 3U);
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
                    ++sizes[(packed >> 9U) & 7U];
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
            out[pos[(packed >> 9U) & 7U]++] = packed;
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

    __aicore__ inline void PublishMyWeights(GM_ADDR planAddr, uint32_t dstPeer, uint64_t dstBase)
    {
        if (dstPeer != rank_) WaitCredit(dstPeer);
        GlobalTensor<uint32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(planAddr));
        auto wOwn = ub_[kPayloadUb].ReinterpretCast<uint32_t>();
        auto wPeer = ub_[kPayloadUb + kWeightOwnerBytes].ReinterpretCast<uint32_t>();
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        if (ownBs_ > 0U) {
            DataCopy(wOwn, plansGm[8U], DataCopyParams{uint16_t(ownBs_), 1U, 1U, 0U});
        }
        if (peerBs_ > 0U) {
            DataCopy(wPeer, plansGm[planPitch_ * kPlanWords + 8U], DataCopyParams{uint16_t(peerBs_), 1U, 1U, 0U});
        }
        Fence<HardEvent::MTE2_MTE3>(EVENT_ID6);
        if (ownBs_ > 0U) {
            DataCopy(Gm<uint32_t>(dstBase + WeightTableOff(bank_, rank_), true), wOwn, ownBs_ * kSlots);
        }
        if (peerBs_ > 0U) {
            DataCopy(Gm<uint32_t>(dstBase + WeightTableOff(bank_, rank_ ^ 8U), true), wPeer, peerBs_ * kSlots);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        WriteMarker(m, dstBase + WeightReadyOff(bank_, rank_ & 7U), epoch_);
    }

    __aicore__ inline void LoadOwnerWeights(uint32_t owner)
    {
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        const uint64_t readyAddr = base_ + WeightReadyOff(bank_, owner & 7U);
        do {
            ReadGm(m, readyAddr, kLine, true);
        } while (m.GetValue(0U) < epoch_);
        auto wBuf = ub_[kSkewUb].ReinterpretCast<uint32_t>();
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        DataCopy(wBuf, Gm<uint32_t>(base_ + WeightTableOff(bank_, owner), true), kMaxTokens * kSlots);
        Fence<HardEvent::MTE2_S>(EVENT_ID6);
    }

    __aicore__ inline void EnsureOwnerWeights(uint32_t owner, bool& weightsLoaded)
    {
        if (weightsLoaded) return;
        LoadOwnerWeights(owner);
        weightsLoaded = true;
    }

    __aicore__ inline void WriteWaveMeta(uint64_t dstAddr)
    {
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(dstAddr, true), ub_[kWaveMetaUb].ReinterpretCast<uint64_t>(), 16U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    // Group wave entries into single-hit tokens (copied raw via MTE2->MTE3, zero vector compute)
    // and multi-hit tokens (>=2 local experts on this rank, pre-reduced in FP32 to min slot).
    __aicore__ inline void GroupWaveSelective(
        uint32_t cur, uint32_t end, __ubuf__ uint32_t* tokRows, uint8_t* tokCnt,
        uint64_t& singleMask, uint64_t& multiMask, bool buildMeta) const
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        uint64_t hit = 0ULL;
        uint64_t multi = 0ULL;
        uint8_t slotBits[kWaveTokens];
        for (uint32_t i = cur; i < end; ++i) {
            const uint32_t packed = mp[i];
            const uint32_t t = (packed >> 3U) & 63U;
            const uint32_t slot = packed & 7U;
            const uint64_t bit = 1ULL << t;
            uint32_t c = 0U;
            if (!(hit & bit)) {
                hit |= bit;
                slotBits[t] = uint8_t(1U << slot);
            } else {
                multi |= bit;
                c = tokCnt[t];
                slotBits[t] |= uint8_t(1U << slot);
            }
            if (c < kSlots) {
                tokRows[t * kSlots + c] = ((packed >> 12U) << 3U) | slot;
                tokCnt[t] = uint8_t(c + 1U);
            }
        }
        singleMask = hit & ~multi;
        multiMask = multi;
        if (buildMeta) {
            auto* meta64 = reinterpret_cast<__ubuf__ uint64_t*>(ub_[kWaveMetaUb].GetPhyAddr());
            for (uint32_t i = 0; i < 16U; ++i) meta64[i] = 0ULL;
            auto* dropArr = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWaveMetaUb].GetPhyAddr());
            auto* preArr = dropArr + kWaveTokens;
            for (uint64_t bm = multi; bm; bm &= bm - 1ULL) {
                const uint32_t t = uint32_t(__builtin_ctzll(bm));
                const uint32_t sb = slotBits[t];
                const uint32_t minBit = sb & (~sb + 1U);
                dropArr[t] = uint8_t(sb ^ minBit);
                preArr[t] = uint8_t(minBit);
            }
        }
    }

    // Sender-side lightweight wave plan: builds exact (tok, minSlot) order matching stager
    // (all singleMask ascending, then all multiMask ascending) and fills kWaveMetaUb.
    __aicore__ inline uint32_t BuildSenderWavePlan(
        uint32_t cur, uint32_t end, uint8_t* tokOrder, uint8_t* slotOrder) const
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        uint64_t hit = 0ULL;
        uint64_t multi = 0ULL;
        uint8_t slotBits[kWaveTokens];
        for (uint32_t i = cur; i < end; ++i) {
            const uint32_t packed = mp[i];
            const uint32_t t = (packed >> 3U) & 63U;
            const uint32_t slot = packed & 7U;
            const uint64_t bit = 1ULL << t;
            if (!(hit & bit)) {
                hit |= bit;
                slotBits[t] = uint8_t(1U << slot);
            } else {
                multi |= bit;
                slotBits[t] |= uint8_t(1U << slot);
            }
        }
        auto* meta64 = reinterpret_cast<__ubuf__ uint64_t*>(ub_[kWaveMetaUb].GetPhyAddr());
        for (uint32_t i = 0; i < 16U; ++i) meta64[i] = 0ULL;
        auto* dropArr = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kWaveMetaUb].GetPhyAddr());
        auto* preArr = dropArr + kWaveTokens;
        uint32_t n = 0U;
        for (uint64_t bm = hit & ~multi; bm; bm &= bm - 1ULL) {
            const uint32_t t = uint32_t(__builtin_ctzll(bm));
            tokOrder[n] = uint8_t(t);
            slotOrder[n] = uint8_t(__builtin_ctz(uint32_t(slotBits[t])));
            ++n;
        }
        for (uint64_t bm = multi; bm; bm &= bm - 1ULL) {
            const uint32_t t = uint32_t(__builtin_ctzll(bm));
            const uint32_t sb = slotBits[t];
            const uint32_t minBit = sb & (~sb + 1U);
            dropArr[t] = uint8_t(sb ^ minBit);
            preArr[t] = uint8_t(minBit);
            tokOrder[n] = uint8_t(t);
            slotOrder[n] = uint8_t(__builtin_ctz(sb));
            ++n;
        }
        return n;
    }

    __aicore__ inline void PreReduceMultiTokenToOut(
        GlobalTensor<uint16_t>& expertGm, const __ubuf__ uint32_t* rowEntries, uint32_t cnt,
        const __ubuf__ float* tokWeights, uint64_t dstAddr, uint32_t& outPing, bool* outInFlight)
    {
        auto accum = ub_[kStageAccumUb].ReinterpretCast<float>();
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        uint32_t j = 0U;
        bool hasAccum = false;
        while (j < cnt) {
            const uint32_t eA = rowEntries[j++];
            const uint32_t al = queue_.Acquire();
            auto inA = ub_[kStageIn0Ub + al * kRowBytes].ReinterpretCast<uint16_t>();
            ReadExpertForReduce(inA, expertGm, eA >> 3U);
            queue_.Loaded(al);
            if (j >= cnt) {
                queue_.WaitLoaded(al);
                WeightedAdd(sum, reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                            tokWeights[eA & 7U]);
                PipeBarrier<PIPE_V>();
                queue_.Release(al);
                break;
            }
            const uint32_t eB = rowEntries[j++];
            const uint32_t bl = queue_.Acquire();
            auto inB = ub_[kStageIn0Ub + bl * kRowBytes].ReinterpretCast<uint16_t>();
            ReadExpertForReduce(inB, expertGm, eB >> 3U);
            queue_.Loaded(bl);
            queue_.WaitLoaded(al);
            queue_.WaitLoaded(bl);
            if (!hasAccum) {
                WeightedAddTwoToAccum(sum,
                                      reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inB.GetPhyAddr()),
                                      tokWeights[eA & 7U], tokWeights[eB & 7U]);
                hasAccum = true;
            } else {
                Pair8Reduce::AddTwo(sum,
                                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inB.GetPhyAddr()),
                                    tokWeights[eA & 7U], tokWeights[eB & 7U]);
            }
            PipeBarrier<PIPE_V>();
            queue_.Release(al);
            queue_.Release(bl);
        }
        if (outInFlight[outPing]) {
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(2U + outPing));
            outInFlight[outPing] = false;
        }
        auto outEl = ub_[kStageOut0Ub + outPing * kRowBytes].ReinterpretCast<Pair8Reduce::Element>();
        Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(2U + outPing));
        WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(2U + outPing));
        DataCopy(Gm<uint16_t>(dstAddr, true), outEl.ReinterpretCast<uint16_t>(), kHidden);
        SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(2U + outPing));
        outInFlight[outPing] = true;
        outPing ^= 1U;
    }

    __aicore__ inline void DrainPreReduce(bool* outInFlight)
    {
        for (uint32_t p = 0; p < 2U; ++p) {
            if (outInFlight[p]) {
                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(2U + p));
                outInFlight[p] = false;
            }
        }
        queue_.Drain();
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    // Raw 4-row ping-pong MTE2->MTE3 burst copy for single-hit tokens (zero vector compute).
    __aicore__ inline uint32_t StageSingleMaskPipelined(
        GlobalTensor<uint16_t>& expertGm, uint64_t singleBm, const __ubuf__ uint32_t* tokRows,
        uint32_t senderCore, uint32_t baseSlot)
    {
        uint32_t slot = baseSlot;
        uint32_t ping = 0U;
        bool inFlight[2]{false, false};
        while (singleBm) {
            if (inFlight[ping]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                inFlight[ping] = false;
            }
            uint32_t expRows[4];
            uint32_t chunk = 0U;
            while (singleBm && chunk < 4U) {
                const uint32_t t = uint32_t(__builtin_ctzll(singleBm));
                singleBm &= singleBm - 1ULL;
                expRows[chunk++] = tokRows[t * kSlots] >> 3U;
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
                const uint64_t dst = base_ + ExpertStageOff(bank_, senderCore, slot + c);
                DataCopy(Gm<uint16_t>(dst, true), buf, kHidden);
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
        return slot - baseSlot;
    }

    __aicore__ inline uint32_t StageWaveSelective(
        GlobalTensor<uint16_t>& expertGm, uint32_t w, uint32_t cur, uint32_t end,
        uint32_t senderCore, uint32_t baseSlot, uint32_t owner, bool& weightsLoaded)
    {
        if (cur >= end) return 0U;
        auto* tokRows = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kRouteTileUb].GetPhyAddr());
        uint8_t tokCnt[kWaveTokens];
        uint64_t singleBm = 0ULL, multiBm = 0ULL;
        GroupWaveSelective(cur, end, tokRows, tokCnt, singleBm, multiBm, false);
        uint32_t slot = baseSlot;
        if (singleBm) {
            slot += StageSingleMaskPipelined(expertGm, singleBm, tokRows, senderCore, slot);
        }
        if (multiBm) {
            EnsureOwnerWeights(owner, weightsLoaded);
            auto* ownerWeights = reinterpret_cast<__ubuf__ const float*>(ub_[kSkewUb].GetPhyAddr());
            uint32_t outPing = 0U;
            bool outInFlight[2]{false, false};
            while (multiBm) {
                const uint32_t t = uint32_t(__builtin_ctzll(multiBm));
                multiBm &= multiBm - 1ULL;
                const uint32_t tok = w * kWaveTokens + t;
                const uint64_t dst = base_ + ExpertStageOff(bank_, senderCore, slot++);
                PreReduceMultiTokenToOut(expertGm, tokRows + t * kSlots, tokCnt[t],
                                         ownerWeights + tok * kSlots, dst, outPing, outInFlight);
            }
            DrainPreReduce(outInFlight);
        }
        return slot - baseSlot;
    }

    __aicore__ inline uint32_t StageWave0SelectiveStreaming(
        GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end,
        uint32_t senderCore, uint32_t owner, bool& weightsLoaded, LocalTensor<uint64_t>& m)
    {
        if (cur >= end) return 0U;
        auto* tokRows = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kRouteTileUb].GetPhyAddr());
        uint8_t tokCnt[kWaveTokens];
        uint64_t singleBm = 0ULL, multiBm = 0ULL;
        GroupWaveSelective(cur, end, tokRows, tokCnt, singleBm, multiBm, false);
        const uint64_t progAddr = base_ + StageW0ProgOff(bank_, senderCore);
        const uint64_t epTag = epoch_ << 16U;
        uint32_t slot = 0U;

        if (singleBm) {
            // Ignite Clos NIC immediately with up to 4 raw single-hit rows (zero vector, zero weight wait).
            uint32_t expRows[4];
            uint32_t chunk = 0U;
            while (singleBm && chunk < 4U) {
                const uint32_t t = uint32_t(__builtin_ctzll(singleBm));
                singleBm &= singleBm - 1ULL;
                expRows[chunk++] = tokRows[t * kSlots] >> 3U;
            }
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            Fence<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(Gm<uint16_t>(base_ + ExpertStageOff(bank_, senderCore, c), true), buf, kHidden);
            }
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            slot = chunk;
            WriteMarker(m, progAddr, epTag | uint64_t(slot));
            if (singleBm) {
                slot += StageSingleMaskPipelined(expertGm, singleBm, tokRows, senderCore, slot);
            }
            if (multiBm) {
                EnsureOwnerWeights(owner, weightsLoaded);
                auto* ownerWeights = reinterpret_cast<__ubuf__ const float*>(ub_[kSkewUb].GetPhyAddr());
                uint32_t outPing = 0U;
                bool outInFlight[2]{false, false};
                while (multiBm) {
                    const uint32_t t = uint32_t(__builtin_ctzll(multiBm));
                    multiBm &= multiBm - 1ULL;
                    const uint64_t dst = base_ + ExpertStageOff(bank_, senderCore, slot++);
                    PreReduceMultiTokenToOut(expertGm, tokRows + t * kSlots, tokCnt[t],
                                             ownerWeights + t * kSlots, dst, outPing, outInFlight);
                }
                DrainPreReduce(outInFlight);
            }
        } else if (multiBm) {
            // Extreme skew where every token in Wave 0 has >=2 local experts.
            EnsureOwnerWeights(owner, weightsLoaded);
            auto* ownerWeights = reinterpret_cast<__ubuf__ const float*>(ub_[kSkewUb].GetPhyAddr());
            uint32_t outPing = 0U;
            bool outInFlight[2]{false, false};
            while (multiBm && slot < 4U) {
                const uint32_t t = uint32_t(__builtin_ctzll(multiBm));
                multiBm &= multiBm - 1ULL;
                const uint64_t dst = base_ + ExpertStageOff(bank_, senderCore, slot++);
                PreReduceMultiTokenToOut(expertGm, tokRows + t * kSlots, tokCnt[t],
                                         ownerWeights + t * kSlots, dst, outPing, outInFlight);
            }
            DrainPreReduce(outInFlight);
            WriteMarker(m, progAddr, epTag | uint64_t(slot));
            if (multiBm) {
                outPing = 0U;
                while (multiBm) {
                    const uint32_t t = uint32_t(__builtin_ctzll(multiBm));
                    multiBm &= multiBm - 1ULL;
                    const uint64_t dst = base_ + ExpertStageOff(bank_, senderCore, slot++);
                    PreReduceMultiTokenToOut(expertGm, tokRows + t * kSlots, tokCnt[t],
                                             ownerWeights + t * kSlots, dst, outPing, outInFlight);
                }
                DrainPreReduce(outInFlight);
            }
        }
        return slot;
    }

    template <bool direct, uint32_t slots = 2U>
    __aicore__ inline void CopySelectiveMeshWave(
        GlobalTensor<uint16_t>& expertGm, uint32_t w, uint32_t cur, uint32_t end,
        uint64_t inbox, uint32_t owner, bool& weightsLoaded)
    {
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        static_assert(slots == 2U || slots == 4U);
        constexpr uint32_t chunkRows = 8U / slots;
        static_assert(kPayloadUb + slots * chunkRows * kRowBytes <= kRouteTileUb);
        auto* tokRows = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kRouteTileUb].GetPhyAddr());
        uint8_t tokCnt[kWaveTokens];
        uint64_t singleBm = 0ULL, multiBm = 0ULL;
        GroupWaveSelective(cur, end, tokRows, tokCnt, singleBm, multiBm, true);

        if (singleBm) {
            uint32_t ping = 0U;
            bool inFlight[slots]{};
            while (singleBm) {
                if (inFlight[ping]) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                    inFlight[ping] = false;
                }
                uint32_t expRows[chunkRows];
                uint64_t dsts[chunkRows];
                uint32_t chunk = 0U;
                while (singleBm && chunk < chunkRows) {
                    const uint32_t t = uint32_t(__builtin_ctzll(singleBm));
                    singleBm &= singleBm - 1ULL;
                    const uint32_t entry = tokRows[t * kSlots];
                    expRows[chunk] = entry >> 3U;
                    const uint32_t tok = w * kWaveTokens + t;
                    const uint32_t k = entry & 7U;
                    dsts[chunk] = inbox + (direct ? DirectOff(bank_, tok, k) : RelayOff(bank_, tok, k));
                    ++chunk;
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
        }

        if (multiBm) {
            EnsureOwnerWeights(owner, weightsLoaded);
            auto* ownerWeights = reinterpret_cast<__ubuf__ const float*>(ub_[kSkewUb].GetPhyAddr());
            auto* preArr = reinterpret_cast<__ubuf__ const uint8_t*>(ub_[kWaveMetaUb].GetPhyAddr()) + kWaveTokens;
            uint32_t outPing = 0U;
            bool outInFlight[2]{false, false};
            while (multiBm) {
                const uint32_t t = uint32_t(__builtin_ctzll(multiBm));
                multiBm &= multiBm - 1ULL;
                const uint32_t tok = w * kWaveTokens + t;
                const uint32_t kMin = uint32_t(__builtin_ctz(uint32_t(preArr[t])));
                const uint64_t dst = inbox + (direct ? DirectOff(bank_, tok, kMin) : RelayOff(bank_, tok, kMin));
                PreReduceMultiTokenToOut(expertGm, tokRows + t * kSlots, tokCnt[t],
                                         ownerWeights + tok * kSlots, dst, outPing, outInFlight);
            }
            DrainPreReduce(outInFlight);
        }

        WriteWaveMeta(inbox + WaveMetaOff(bank_, direct ? 1U : 0U, rank_, w));
        const uint64_t done = direct ? WaveDirectOff(bank_, rank_, w) : WaveRelayOff(bank_, rank_, w);
        WriteMarker(m, inbox + done, epoch_);
    }

    template <bool remote>
    __aicore__ inline void CopyDirectWaves(GM_ADDR expertAddr, uint32_t peer, uint64_t inbox, uint32_t first, uint32_t step)
    {
        uint16_t lhead[2U * kMaxWaves];
        uint16_t lcount[2U * kMaxWaves];
        CollectOwnerBuckets(peer, 1U, lhead, lcount, 0U);
        bool weightsLoaded = false;
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        const uint32_t split = remote && core_ != 43U ? (waves_ + 1U) / 2U : waves_;
        for (uint32_t w = first; w < split; w += step) {
            const uint32_t b = 2U * w + 1U;
            CopySelectiveMeshWave<true, 2U>(expertGm, w, lhead[b], lhead[b] + lcount[b], inbox, peer, weightsLoaded);
        }
        if constexpr (remote) {
            for (uint32_t w = split; w < waves_; ++w) {
                const uint32_t b = 2U * w + 1U;
                CopySelectiveMeshWave<true, 4U>(expertGm, w, lhead[b], lhead[b] + lcount[b], inbox, peer, weightsLoaded);
            }
        }
    }

    __aicore__ inline void RunStage0Stager(GM_ADDR expertAddr, GM_ADDR planAddr)
    {
        const uint32_t idx = core_ - 42U;
        const uint32_t senderCore = idx >> 1U;
        const uint32_t myPhase = idx & 1U;  // 0 = Relay buckets, 1 = Direct buckets
        const bool meshDirect = MeshNeighbor(senderCore);
        const uint32_t myPeer = PeerForSender(senderCore);

        if (meshDirect ? (myPhase == 0U) : (myPhase == 1U)) {
            PublishMyWeights(planAddr, myPeer, PeerUrmaBase(myPeer));
        }

        if (meshDirect && myPhase == 1U) {
            WaitScanDoneAndReadCounts();
            WaitCredit(myPeer);
            CopyDirectWaves<true>(expertAddr, myPeer, PeerUrmaBase(myPeer), 0U, 1U);
            auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
            return;
        }
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t directOwner = myPeer;
        const uint32_t myOwner = myPhase ? directOwner : relayOwner;

        WaitScanDoneAndReadCounts();
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        uint16_t head[2U * kMaxWaves];
        uint16_t count[2U * kMaxWaves];
        CollectOwnerBuckets(myOwner, myPhase, head, count, 0U);
        bool weightsLoaded = false;

        // Each owner has <= kMaxTokens (512) unique tokens even under extreme skew,
        // so Relay owns [0..511] and Direct owns [512..1023] in ExpertStageOff unconditionally.
        uint32_t slot = myPhase ? kMaxTokens : 0U;
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        const uint32_t first = myPhase == 0U && FirstRelayOnMesh(senderCore, count[0]) ? 1U : 0U;
        for (uint32_t w = first; w < waves_; ++w) {
            const uint32_t b = 2U * w + myPhase;
            if (myPhase == 0U && w == 0U) {
                const uint32_t uniqueN = StageWave0SelectiveStreaming(
                    expertGm, head[b], head[b] + count[b], senderCore, myOwner, weightsLoaded, m);
                slot += uniqueN;
                WriteMarker(m, base_ + StageW0ProgOff(bank_, senderCore), (epoch_ << 16U) | uint64_t(uniqueN));
            } else {
                slot += StageWaveSelective(expertGm, w, head[b], head[b] + count[b],
                                           senderCore, slot, myOwner, weightsLoaded);
                WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, b), epoch_);
            }
        }
        if (core_ == 42U) {
            CopyDirectWaves<false>(expertAddr, rank_, base_, 1U, 2U);
        }
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void RunStage0Sender(GM_ADDR expertAddr, GM_ADDR planAddr)
    {
        const bool isLocal = (core_ == 9U);
        const uint32_t myPeer = PeerForSender(core_);
        const uint32_t qp = (core_ < 3U) ? 0U : (core_ - 3U);
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t directOwner = myPeer;
        const bool meshDirect = MeshNeighbor(core_);

        if (isLocal) {
            PublishMyWeights(planAddr, rank_, base_);
        }

        WaitScanDoneAndReadCounts();
        uint16_t head[2U * kMaxWaves];
        uint16_t count[2U * kMaxWaves];
        const uint32_t relayTotal = CollectOwnerBuckets(relayOwner, 0U, head, count, 0U);
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));

        if (isLocal) {
            auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            bool weightsLoaded = false;
            for (uint32_t w = 0; w < waves_; ++w) {
                const uint32_t b = 2U * w;
                CopySelectiveMeshWave<false, 2U>(expertGm, w, head[b], head[b] + count[b], base_, relayOwner, weightsLoaded);
            }
            CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
            weightsLoaded = false;
            for (uint32_t w = 0; w < waves_; w += 2U) {
                const uint32_t b = 2U * w + 1U;
                CopySelectiveMeshWave<true, 2U>(expertGm, w, head[b], head[b] + count[b], base_, directOwner, weightsLoaded);
            }
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
            return;
        }

        // URMA Stage-0 sender (core 0..6)
        WaitCredit(myPeer);
        UrmaBatch batch;
        batch.Init(base_, rank_, core_, qp, ub_[kWqeScratchUb]);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        bool directCollected = false;

        uint32_t slot = 0U;
        if (FirstRelayOnMesh(core_, count[0])) {
            bool weightsLoaded = false;
            CopySelectiveMeshWave<false, 2U>(expertGm, 0U, head[0], head[0] + count[0],
                                             PeerUrmaBase(myPeer), relayOwner, weightsLoaded);
        } else {
            // Wave 0 Relay: ignite Clos NIC immediately on first 4 staged rows, then overlap Direct route collect.
            uint8_t tokOrder[kWaveTokens];
            uint8_t slotOrder[kWaveTokens];
            const uint32_t w0Unique = BuildSenderWavePlan(head[0U], head[0U] + count[0U], tokOrder, slotOrder);
            const uint64_t metaSrcOff = WaveMetaSrcOff(bank_, core_, 0U, 0U);
            WriteWaveMeta(base_ + metaSrcOff);
            uint32_t sent = 0U;
            const uint64_t progAddr = base_ + StageW0ProgOff(bank_, core_);
            const uint64_t epTag = epoch_ << 16U;
            while (sent < w0Unique) {
                uint64_t v = 0ULL;
                do {
                    ReadGm(m, progAddr, kLine, true);
                    v = m.GetValue(0U);
                } while (v < epTag || uint32_t(v & 0xFFFFU) <= sent);
                const uint32_t avail = uint32_t(v & 0xFFFFU);
                while (sent < avail && sent < w0Unique) {
                    batch.EnqueuePut(myPeer, RelayOff(bank_, tokOrder[sent], slotOrder[sent]),
                                     base_ + ExpertStageOff(bank_, core_, slot), kRowBytes);
                    ++slot;
                    ++sent;
                }
                if (sent <= 4U) {
                    batch.FlushBatch();
                    if (!meshDirect && !directCollected) {
                        CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
                        directCollected = true;
                    }
                }
            }
            batch.EnqueuePut(myPeer, WaveMetaOff(bank_, 0U, rank_, 0U), base_ + metaSrcOff, kWaveMetaBytes);
            batch.PublishWave(myPeer, WaveRelayOff(bank_, rank_, 0U));
        }
        for (uint32_t w = 1U; w < waves_; ++w) {
            const uint32_t b = 2U * w;
            uint8_t tokOrder[kWaveTokens];
            uint8_t slotOrder[kWaveTokens];
            const uint32_t wUnique = BuildSenderWavePlan(head[b], head[b] + count[b], tokOrder, slotOrder);
            const uint64_t metaSrcOff = WaveMetaSrcOff(bank_, core_, 0U, w);
            WriteWaveMeta(base_ + metaSrcOff);
            const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, b);
            do {
                ReadGm(m, rAddr, kLine, true);
            } while (m.GetValue(0U) < epoch_);
            for (uint32_t i = 0; i < wUnique; ++i, ++slot) {
                const uint32_t tok = w * kWaveTokens + tokOrder[i];
                batch.EnqueuePut(myPeer, RelayOff(bank_, tok, slotOrder[i]),
                                 base_ + ExpertStageOff(bank_, core_, slot), kRowBytes);
            }
            batch.EnqueuePut(myPeer, WaveMetaOff(bank_, 0U, rank_, w), base_ + metaSrcOff, kWaveMetaBytes);
            batch.PublishWave(myPeer, WaveRelayOff(bank_, rank_, w));
        }
        if (!meshDirect) {
            if (!directCollected) {
                CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
                directCollected = true;
            }
            slot = kMaxTokens;
            for (uint32_t w = 0; w < waves_; ++w) {
                const uint32_t b = 2U * w + 1U;
                uint8_t tokOrder[kWaveTokens];
                uint8_t slotOrder[kWaveTokens];
                const uint32_t wUnique = BuildSenderWavePlan(head[b], head[b] + count[b], tokOrder, slotOrder);
                const uint64_t metaSrcOff = WaveMetaSrcOff(bank_, core_, 1U, w);
                WriteWaveMeta(base_ + metaSrcOff);
                const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, b);
                do {
                    ReadGm(m, rAddr, kLine, true);
                } while (m.GetValue(0U) < epoch_);
                for (uint32_t i = 0; i < wUnique; ++i, ++slot) {
                    const uint32_t tok = w * kWaveTokens + tokOrder[i];
                    batch.EnqueuePut(myPeer, DirectOff(bank_, tok, slotOrder[i]),
                                     base_ + ExpertStageOff(bank_, core_, slot), kRowBytes);
                }
                batch.EnqueuePut(myPeer, WaveMetaOff(bank_, 1U, rank_, w), base_ + metaSrcOff, kWaveMetaBytes);
                batch.PublishWave(myPeer, WaveDirectOff(bank_, rank_, w));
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

        for (uint32_t w = 0; w < waves_; ++w) {
            const uint32_t t0 = w * kWaveTokens;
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
            batch.PublishWave(partner, WaveStage1Off(bank_, w));
        }
        batch.QuietAll();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void PublishReplicas(uint64_t baseOff, LocalTensor<uint64_t>& epMark)
    {
        for (uint32_t rep = 0; rep < kReadyReplicas; ++rep) {
            DataCopy(Gm<uint64_t>(base_ + baseOff + rep * kReplicaStride, true), epMark, 4U);
        }
    }

    __aicore__ inline void MergeAndStoreWaveMeta(uint32_t phase, uint32_t w, uint32_t halfBase)
    {
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        auto merged = ub_[kWaveMetaUb].ReinterpretCast<uint64_t>();
        ReadGm(st, base_ + WaveMetaOff(bank_, phase, halfBase, w), 8U * kWaveMetaBytes, true);
        for (uint32_t j = 0; j < 16U; ++j) {
            uint64_t acc = 0ULL;
            for (uint32_t s = 0; s < 8U; ++s) {
                acc |= st.GetValue(s * 16U + j);
            }
            merged.SetValue(j, acc);
        }
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(base_ + WaveMergedMetaOff(bank_, phase, w), true), merged, 16U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ inline void PublishFinal(uint32_t w, LocalTensor<uint64_t>& epMark)
    {
        PublishReplicas(WaveFinalReadyOff(bank_, w, 0U), epMark);
    }

    __aicore__ inline void RunCoordinator()
    {
        auto epMark = ub_[kEpochMarkerUb].ReinterpretCast<uint64_t>();
        for (uint32_t i = 0; i < 4U; ++i) epMark.SetValue(i, epoch_);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);

        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint32_t halfBase = rank_ & ~7U;
        uint32_t relayW = 0U, directW = 0U, stage1W = 0U, partialW = 0U;

        while (relayW < waves_ || directW < waves_ || stage1W < waves_ || partialW < waves_) {
            if (relayW < waves_) {
                ReadGm(st, base_ + WaveRelayOff(bank_, halfBase, relayW), 8U * kLine, true);
                bool ok = true;
                for (uint32_t i = 0; i < 8U; ++i) {
                    if (st.GetValue(i * 4U) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    MergeAndStoreWaveMeta(0U, relayW, halfBase);
                    PublishReplicas(WaveRelayReadyOff(bank_, relayW, 0U), epMark);
                    ++relayW;
                }
            }
            if (directW < waves_) {
                ReadGm(st, base_ + WaveDirectOff(bank_, halfBase, directW), 8U * kLine, true);
                bool ok = true;
                for (uint32_t i = 0; i < 8U; ++i) {
                    if (st.GetValue(i * 4U) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    MergeAndStoreWaveMeta(1U, directW, halfBase);
                    if (directW < stage1W) PublishFinal(directW, epMark);
                    ++directW;
                }
            }
            if (stage1W < waves_) {
                ReadGm(st, base_ + WaveStage1Off(bank_, stage1W), kLine, true);
                if (st.GetValue(0U) >= epoch_) {
                    if (stage1W < directW) PublishFinal(stage1W, epMark);
                    ++stage1W;
                }
            }
            if (partialW < waves_) {
                ReadGm(st, base_ + PartialDoneOff(bank_, 0U, partialW), kReducers * kLine, true);
                bool ok = true;
                for (uint32_t r = 0; r < kReducers; ++r) {
                    if (st.GetValue(r * 4U) < epoch_) { ok = false; break; }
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

    __aicore__ inline void ReduceMaskSelective(
        uint32_t mask, uint32_t preMask, uint64_t rowBase, LocalTensor<float>& weights)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        bool hasAccum = false;
        while (mask) {
            const uint32_t a = __builtin_ctz(mask);
            mask &= mask - 1U;
            const float wa = (preMask & (1U << a)) ? 1.0f : weights.GetValue(a);
            const uint32_t al = queue_.Acquire();
            auto inA = ub_[kRedInputsUb + al * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(inA, Gm<uint16_t>(rowBase + uint64_t(a) * kRowBytes, true), kHidden);
            queue_.Loaded(al);
            if (!mask) {
                queue_.WaitLoaded(al);
                if (!hasAccum) {
                    ScaleToAccum(sum, reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()), wa);
                } else {
                    WeightedAdd(sum, reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()), wa);
                }
                PipeBarrier<PIPE_V>();
                queue_.Release(al);
                break;
            }
            const uint32_t b = __builtin_ctz(mask);
            mask &= mask - 1U;
            const float wb = (preMask & (1U << b)) ? 1.0f : weights.GetValue(b);
            const uint32_t bl = queue_.Acquire();
            auto inB = ub_[kRedInputsUb + bl * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(inB, Gm<uint16_t>(rowBase + uint64_t(b) * kRowBytes, true), kHidden);
            queue_.Loaded(bl);
            queue_.WaitLoaded(al);
            queue_.WaitLoaded(bl);
            if (!hasAccum) {
                WeightedAddTwoToAccum(sum,
                                      reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inB.GetPhyAddr()),
                                      wa, wb);
                hasAccum = true;
            } else {
                Pair8Reduce::AddTwo(sum,
                                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inB.GetPhyAddr()),
                                    wa, wb);
            }
            PipeBarrier<PIPE_V>();
            queue_.Release(al);
            queue_.Release(bl);
        }
    }

    __aicore__ inline void IssueFinalInputs(uint32_t tok, uint32_t directMask, bool needPartial, uint32_t offset)
    {
        auto inputs = ub_[offset].ReinterpretCast<uint16_t>();
        for (uint32_t pending = directMask; pending; pending &= pending - 1U) {
            const uint32_t k = __builtin_ctz(pending);
            DataCopy(inputs[k * kHidden], Gm<uint16_t>(base_ + DirectOff(bank_, tok, k)), kHidden);
        }
        if (needPartial) {
            DataCopy(inputs[kSlots * kHidden], Gm<uint16_t>(base_ + RetOff(bank_, tok)), kHidden);
        }
    }

    __aicore__ inline void FinishFinalSelective(
        uint32_t tok, uint32_t directMask, uint32_t preMask, bool needPartial, uint32_t offset,
        LocalTensor<float> weights, GlobalTensor<uint16_t>& outputGm)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto* rows = reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[offset].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        bool hasAccum = false;
        while (directMask) {
            const uint32_t a = __builtin_ctz(directMask);
            directMask &= directMask - 1U;
            const float wa = (preMask & (1U << a)) ? 1.0f : weights.GetValue(a);
            if (directMask) {
                const uint32_t b = __builtin_ctz(directMask);
                directMask &= directMask - 1U;
                const float wb = (preMask & (1U << b)) ? 1.0f : weights.GetValue(b);
                if (!hasAccum) {
                    WeightedAddTwoToAccum(sum, rows + a * kHidden, rows + b * kHidden, wa, wb);
                    hasAccum = true;
                } else {
                    Pair8Reduce::AddTwo(sum, rows + a * kHidden, rows + b * kHidden, wa, wb);
                }
            } else {
                if (!hasAccum) {
                    ScaleToAccum(sum, rows + a * kHidden, wa);
                    hasAccum = true;
                } else {
                    WeightedAdd(sum, rows + a * kHidden, wa);
                }
            }
            PipeBarrier<PIPE_V>();
        }
        if (needPartial) {
            if (!hasAccum) {
                ScaleToAccum(sum, rows + kSlots * kHidden, 1.0f);
                hasAccum = true;
            } else {
                WeightedAdd(sum, rows + kSlots * kHidden, 1.0f);
            }
            PipeBarrier<PIPE_V>();
        }
        if (!hasAccum) {
            Duplicate(accum, 0.0f, kHidden);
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
                auto tile = ub_[0U].ReinterpretCast<int32_t>();
                if (end - beg <= kScanChunkRows) {
                    const uint32_t n = end - beg;
                    Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    DataCopyPad(tile, destGm[3U * beg], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                    Fence<HardEvent::MTE2_V>(EVENT_ID6);
                    asc_vf_call<PartitionRoutes>(dim3(32),
                        reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(ub_[kPartitionUb].GetPhyAddr()), cntPtr, beg, n);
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
                    // Retain the streaming path for slices of 257..2048 rows.
                    uint32_t flushed[kRanks]{};
                    uint32_t localCnt[kRanks]{};
                    auto* tp = reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr());
                    auto* outPtr = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kRedScanOutUb].GetPhyAddr());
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
                                auto slice = ub_[kRedScanOutUb + owner * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                                DataCopy(Gm<uint32_t>(base_ + ScanDataOff(bank_, owner, r) + uint64_t(flushed[owner]) * 4ULL, true),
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

        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        GlobalTensor<uint16_t> outputGm;
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(outputAddr));

        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto mergeMeta = ub_[kRedMergeMetaUb].ReinterpretCast<uint64_t>();
        auto* dropArr = reinterpret_cast<__ubuf__ const uint8_t*>(ub_[kRedMergeMetaUb].GetPhyAddr());
        auto* preArr = dropArr + kWaveTokens;
        auto localPlans = ub_[kLocalPlanUb].ReinterpretCast<int32_t>();
        auto peerPlans = ub_[kPeerPlanUb].ReinterpretCast<int32_t>();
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
        bool consumerSignaled = false;

        while (partialW < waves_ || finalW < waves_) {
            if (partialW < waves_) {
                ReadGm(m, base_ + WaveRelayReadyOff(bank_, partialW, rep), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    ReadGm(mergeMeta, base_ + WaveMergedMetaOff(bank_, 0U, partialW), kWaveMetaBytes, true);
                    for (uint32_t sub = 0; sub < (kWaveTokens / kReducers); ++sub) {
                        const uint32_t t = sub * kReducers + r;
                        const uint32_t tok = partialW * kWaveTokens + t;
                        if (tok < peerBs_) {
                            auto planBuf = peerPlans[(tok / kReducers) * kPlanWords];
                            auto weights = planBuf[8U].ReinterpretCast<float>();
                            const uint32_t rawMask = planBuf.ReinterpretCast<uint32_t>().GetValue(0U) >> 8U;
                            const uint32_t activeMask = rawMask & ~uint32_t(dropArr[t]);
                            if (activeMask != 0U) {
                                ReduceMaskSelective(activeMask, uint32_t(preArr[t]),
                                                    base_ + RelayOff(bank_, tok, 0U), weights);
                                Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
                                Fence<HardEvent::V_MTE3>(EVENT_ID6);
                                DataCopy(Gm<uint16_t>(base_ + StageOff(bank_, tok), true), outEl.ReinterpretCast<uint16_t>(), kHidden);
                                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                            }
                        }
                    }
                    WriteMarker(m, base_ + PartialDoneOff(bank_, r, partialW), epoch_);
                    ++partialW;
                    continue;
                }
            }
            if (finalW < waves_) {
                ReadGm(m, base_ + WaveFinalReadyOff(bank_, finalW, rep), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    ReadGm(mergeMeta, base_ + WaveMergedMetaOff(bank_, 1U, finalW), kWaveMetaBytes, true);
                    for (uint32_t sub = 0; sub < kWaveTokens / kReducers; sub += kFinalBanks) {
                        const uint32_t t0 = sub * kReducers + r;
                        const uint32_t tok = finalW * kWaveTokens + t0;
                        if (tok >= ownBs_) break;
                        const uint32_t next = tok + kReducers;
                        const bool paired = kFinalBanks == 2U && next < ownBs_;
                        auto planBuf = localPlans[(tok / kReducers) * kPlanWords];
                        auto weights = planBuf[8U].ReinterpretCast<float>();
                        const uint32_t masks = planBuf.ReinterpretCast<uint32_t>().GetValue(0U);
                        const uint32_t masks1 = paired ? planBuf.ReinterpretCast<uint32_t>().GetValue(kPlanWords) : 0U;
                        const uint32_t activeDirect0 = (masks & 255U) & ~uint32_t(dropArr[t0]);
                        const uint32_t preMask0 = uint32_t(preArr[t0]);
                        const bool needPartial0 = (masks >> 8U) != 0U;
                        const uint32_t t1 = t0 + kReducers;
                        const uint32_t activeDirect1 = paired ? ((masks1 & 255U) & ~uint32_t(dropArr[t1])) : 0U;
                        const uint32_t preMask1 = paired ? uint32_t(preArr[t1]) : 0U;
                        const bool needPartial1 = paired && ((masks1 >> 8U) != 0U);
                        Fence<HardEvent::V_MTE2>(EVENT_ID6);
                        IssueFinalInputs(tok, activeDirect0, needPartial0, kFinalInputsUb);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                        if (paired) IssueFinalInputs(next, activeDirect1, needPartial1, kFinalInputsUb + kFinalBankBytes);
                        const bool isLastSub = (sub + kFinalBanks >= kWaveTokens / kReducers) ||
                                               (tok + kFinalBanks * kReducers >= ownBs_);
                        if (partialW == waves_ && finalW + 1U == waves_ && isLastSub) {
                            for (uint32_t i = 0; i < 4U; ++i) m.SetValue(i, epoch_);
                            Fence<HardEvent::S_MTE3>(EVENT_ID5);
                            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
                            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
                            DataCopy(Gm<uint64_t>(base_ + ConsumerDoneOff(bank_, core_), true), m, 4U);
                            consumerSignaled = true;
                        }
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
                        FinishFinalSelective(tok, activeDirect0, preMask0, needPartial0, kFinalInputsUb, weights, outputGm);
                        if (paired) {
                            Fence<HardEvent::MTE2_V>(EVENT_ID6);
                            FinishFinalSelective(next, activeDirect1, preMask1, needPartial1,
                                                 kFinalInputsUb + kFinalBankBytes,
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
