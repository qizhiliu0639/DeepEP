// Copyright (c) 2026, Lu Lu
#pragma once
#include <shmem.h>
#include <ubx/kernels/combine_payload_probe.h>

namespace UbxCombine::UrmaPayload {
using namespace AscendC;
using PayloadProbe::payloadBytes;
// The physical row in the common mailbox keeps its ordinary BF16/FP16 bits.
// Withhold one encoded witness until all bytes (and any escape record) are visible.
constexpr uint32_t commitOffset = payloadBytes - PayloadProbe::fragmentBytes + PayloadProbe::witness;
constexpr uint32_t commitSource = payloadBytes + 32U;
constexpr uint32_t ringRows = 32U, batchRows = 4U, scratchBytes = Pair8Layout::udmaScratchBytes;
constexpr uint64_t stageBase = deep_ep::kEp16CombineUrmaBase + Pair8Layout::dafStageOffset;
static_assert(scratchBytes >= batchRows * 2U * 64U);
static_assert(ringRows % batchRows == 0U);
static_assert(commitSource + 32U <= Pair8Layout::mailboxBytes);
static_assert(Pair8Layout::dafStageOffset + 56ULL * ringRows * Pair8Layout::mailboxBytes <=
              deep_ep::kEp16CombineUrmaBytes);

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t bodyDefer{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t bodySoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
#endif

class Writer {
public:
    __aicore__ inline void Init(uint64_t symmetric, uint32_t core, uint32_t peer, uint32_t qp,
                               LocalTensor<uint8_t> scratch)
    {
        // The QP API translates a local symmetric address for the designated peer.
        remote_ = symmetric + uint64_t(peer) * 1024U;
        stage_ = symmetric + stageBase + uint64_t(core) * ringRows * Pair8Layout::mailboxBytes;
        peer_ = peer;
        qp_ = qp;
        scratch_ = scratch;
    }

    __aicore__ inline void Put(uint64_t mailboxOffset, LocalTensor<uint8_t> packet)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (next_ == ringRows) Drain();
        const uint64_t src = stage_ + uint64_t(next_++) * Pair8Layout::mailboxBytes;
        const uint64_t dst = remote_ + mailboxOffset;
        auto record = packet[payloadBytes].ReinterpretCast<uint32_t>();
        PayloadProbe::Encode(reinterpret_cast<__ubuf__ uint32_t*>(packet[PayloadProbe::witness].GetPhyAddr()),
                             reinterpret_cast<__ubuf__ uint32_t*>(record.GetPhyAddr()));
        UbxTransport::Sync<HardEvent::V_S>(7);
        auto gate = packet[commitOffset].ReinterpretCast<uint32_t>();
        packet[commitSource].ReinterpretCast<uint32_t>().SetValue(0, gate.GetValue(0));
        gate.SetValue(0, 0);
        const bool escaped = record.GetValue(0) != 0U;
        UbxTransport::Sync<HardEvent::S_MTE3>(7);
        GlobalTensor<uint8_t> staging;
        staging.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
        staging.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(staging, packet, commitSource + 32U);
        UbxTransport::Sync<HardEvent::MTE3_S>(7);
        pendingDst_[pending_] = dst;
        pendingSrc_[pending_] = src;
        pendingEsc_[pending_] = escaped ? 1U : 0U;
        ++pending_;
        if (pending_ == batchRows) Flush();
#endif
    }

    __aicore__ inline void Flush()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (pending_ == 0U) return;
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr());
        // Phase 1: submit all relaxed-order bodies (and optional escape footers) in one doorbell,
        // with SO on the final WQE so quiet() guarantees every prior RO body has landed before
        // any witness commit is issued (otherwise a late RO body could overwrite the witness with 0).
        aclshmemx_submit_state_t bodyBatch{};
        for (uint32_t i = 0; i < pending_; ++i) {
            const bool last = (i + 1U == pending_);
            const bool escaped = pendingEsc_[i] != 0U;
            if (last && !escaped) {
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, bodySoSubmit>(
                    reinterpret_cast<__gm__ uint8_t*>(pendingDst_[i]),
                    reinterpret_cast<__gm__ uint8_t*>(pendingSrc_[i]), scratch,
                    payloadBytes, peer_, qp_, EVENT_ID5, aclshmemx_submit_t(bodyBatch));
            } else {
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, bodyDefer>(
                    reinterpret_cast<__gm__ uint8_t*>(pendingDst_[i]),
                    reinterpret_cast<__gm__ uint8_t*>(pendingSrc_[i]), scratch,
                    payloadBytes, peer_, qp_, EVENT_ID5, aclshmemx_defer_t(bodyBatch));
            }
            if (escaped) {
                if (last) {
                    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, bodySoSubmit>(
                        reinterpret_cast<__gm__ uint8_t*>(pendingDst_[i] + PayloadProbe::footer),
                        reinterpret_cast<__gm__ uint8_t*>(pendingSrc_[i] + payloadBytes), scratch,
                        32U, peer_, qp_, EVENT_ID5, aclshmemx_submit_t(bodyBatch));
                } else {
                    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, bodyDefer>(
                        reinterpret_cast<__gm__ uint8_t*>(pendingDst_[i] + PayloadProbe::footer),
                        reinterpret_cast<__gm__ uint8_t*>(pendingSrc_[i] + payloadBytes), scratch,
                        32U, peer_, qp_, EVENT_ID5, aclshmemx_defer_t(bodyBatch));
                }
            }
        }
        // Wait for the trailing SO WQE CQE: every body/footer in the batch is now visible remotely.
        aclshmemx_udma_qp_quiet(peer_, qp_);
        // Phase 2: publish all witness commits in a single doorbell, with SO on the last
        // 4B commit so Drain()'s quiet() guarantees all commits have finished reading stage_.
        aclshmemx_submit_state_t commitBatch{};
        for (uint32_t i = 0; i < pending_; ++i) {
            if (i + 1U == pending_) {
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, bodySoSubmit>(
                    reinterpret_cast<__gm__ uint8_t*>(pendingDst_[i] + commitOffset),
                    reinterpret_cast<__gm__ uint8_t*>(pendingSrc_[i] + commitSource), scratch,
                    sizeof(uint32_t), peer_, qp_, EVENT_ID5, aclshmemx_submit_t(commitBatch));
            } else {
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, bodyDefer>(
                    reinterpret_cast<__gm__ uint8_t*>(pendingDst_[i] + commitOffset),
                    reinterpret_cast<__gm__ uint8_t*>(pendingSrc_[i] + commitSource), scratch,
                    sizeof(uint32_t), peer_, qp_, EVENT_ID5, aclshmemx_defer_t(commitBatch));
            }
        }
        pending_ = 0U;
#endif
    }

    __aicore__ inline void Drain()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        Flush();
        if (next_) aclshmemx_udma_qp_quiet(peer_, qp_);
        next_ = 0;
#endif
    }

private:
    LocalTensor<uint8_t> scratch_;
    uint64_t stage_ = 0, remote_ = 0;
    uint64_t pendingDst_[batchRows]{};
    uint64_t pendingSrc_[batchRows]{};
    uint32_t pendingEsc_[batchRows]{};
    uint32_t peer_ = 0, qp_ = 0, next_ = 0, pending_ = 0;
};
}  // namespace UbxCombine::UrmaPayload
