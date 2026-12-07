// AscendC device kernel for EP16 URMA (UDMA) vs MTE topology microbenchmarks:
// T0 (FM single/all3), T1 (Clos 4/8/12/16), T2 (4x4 Combine), T3 (8x2 Combine).
#pragma once

#include <cstdint>
#include <kernel_operator.h>
#include <shmem.h>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/layout/ep/ubx_ep16_urma_bench.hpp>

namespace deep_ep::ubx_ep16_urma_bench {

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kUrmaRo{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kUrmaSo{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};

// Per-core UB layout: 256B WQE scratch, 64B signal scratch, 128 KiB MTE copy staging.
struct BenchUb {
    static constexpr uint32_t kWqeOffset = 0U;
    static constexpr uint32_t kSigOffset = 256U;
    static constexpr uint32_t kMteStageOffset = 512U;
    static constexpr uint32_t kMteStageBytes = 128U * 1024U;
    static constexpr uint32_t kTotalBytes = kMteStageOffset + kMteStageBytes;
};

__aicore__ inline void WriteLocalEpoch(
    __gm__ uint8_t* sym_base, uint64_t offset, uint64_t epoch, AscendC::LocalTensor<uint64_t> sig_ub) {
    sig_ub.SetValue(0U, epoch);
    sig_ub.SetValue(1U, 0ULL);
    sig_ub.SetValue(2U, 0ULL);
    sig_ub.SetValue(3U, 0ULL);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
    AscendC::GlobalTensor<uint64_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(sym_base + offset));
    AscendC::DataCopy(gm, sig_ub, 4U);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
}

__aicore__ inline void WaitLocalEpoch(
    __gm__ uint8_t* sym_base, uint64_t offset, uint64_t expected, AscendC::LocalTensor<uint64_t> sig_ub) {
    AscendC::GlobalTensor<uint64_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(sym_base + offset));
    gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    for (;;) {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
        AscendC::DataCopy(sig_ub, gm, 4U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        if (sig_ub.GetValue(0U) >= expected) return;
    }
}

__aicore__ inline void MtePutBytes(
    __gm__ uint8_t* sym_base, uint64_t dst_off, uint64_t src_off, uint32_t bytes, uint32_t peer,
    AscendC::LocalTensor<uint8_t> stage) {
    if (bytes == 0U) return;
    auto* remote = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(sym_base + dst_off, int(peer)));
    uint32_t done = 0U;
    while (done < bytes) {
        const uint32_t chunk = (bytes - done) < BenchUb::kMteStageBytes ? (bytes - done) : BenchUb::kMteStageBytes;
        AscendC::GlobalTensor<uint8_t> src_gm, dst_gm;
        src_gm.SetGlobalBuffer(sym_base + src_off + done);
        dst_gm.SetGlobalBuffer(remote + done);
        dst_gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        AscendC::DataCopy(stage, src_gm, chunk);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
        AscendC::DataCopy(dst_gm, stage, chunk);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        done += chunk;
    }
}

__aicore__ inline void MtePublishEpoch(
    __gm__ uint8_t* sym_base, uint64_t sig_off, uint64_t epoch, uint32_t peer,
    AscendC::LocalTensor<uint64_t> sig_ub) {
    sig_ub.SetValue(0U, epoch);
    sig_ub.SetValue(1U, 0ULL);
    sig_ub.SetValue(2U, 0ULL);
    sig_ub.SetValue(3U, 0ULL);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
    auto* remote = reinterpret_cast<__gm__ uint64_t*>(aclshmem_ptr(sym_base + sig_off, int(peer)));
    AscendC::GlobalTensor<uint64_t> gm;
    gm.SetGlobalBuffer(remote);
    gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    AscendC::DataCopy(gm, sig_ub, 4U);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
}

template <BenchTransport kTransport>
__aicore__ inline void IssueChunkAndSignal(
    __gm__ uint8_t* sym_base, uint64_t dst_off, uint64_t src_off, uint32_t bytes,
    uint64_t sig_off, uint64_t local_epoch_off, uint64_t epoch, uint32_t peer, uint32_t qp,
    __ubuf__ uint8_t* wqe_ub, AscendC::LocalTensor<uint8_t> stage_ub, AscendC::LocalTensor<uint64_t> sig_ub) {
    if constexpr (kTransport == BenchTransport::Urma) {
        if (bytes != 0U) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUrmaRo>(
                sym_base + dst_off, sym_base + src_off, wqe_ub, bytes, peer, qp, EVENT_ID0);
        }
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kUrmaSo>(
            reinterpret_cast<__gm__ uint64_t*>(sym_base + sig_off),
            reinterpret_cast<__gm__ uint64_t*>(sym_base + local_epoch_off),
            reinterpret_cast<__ubuf__ uint64_t*>(wqe_ub), 1U, peer, qp, EVENT_ID0);
    } else {
        MtePutBytes(sym_base, dst_off, src_off, bytes, peer, stage_ub);
        MtePublishEpoch(sym_base, sig_off, epoch, peer, sig_ub);
    }
}

template <BenchMode kMode, BenchTransport kTransport, uint32_t kUbBytes>
__aicore__ inline void RunEp16UrmaBench(
    __gm__ uint8_t* sym_base, __gm__ uint64_t* timing_out,
    uint32_t rank, uint32_t bs, uint32_t num_chunks, uint32_t qps_per_peer,
    uint32_t bytes_override, uint64_t epoch) {
    static_assert(BenchUb::kTotalBytes <= kUbBytes, "Bench UB exceeds core budget");
    const uint32_t core = AscendC::GetBlockIdx();
    EP_DEVICE_ASSERT(rank < kWorld && core < kCores && bs > 0U && bs <= kMaxBs);
    EP_DEVICE_ASSERT(num_chunks >= 1U && num_chunks <= kMaxChunks);
    EP_DEVICE_ASSERT(qps_per_peer >= 1U && qps_per_peer <= kMaxQpsPerPeer);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, BenchUb::kTotalBytes);
    auto raw = buf.Get<uint8_t>();
    auto* wqe_ub = reinterpret_cast<__ubuf__ uint8_t*>(raw[BenchUb::kWqeOffset].GetPhyAddr());
    auto sig_ub = raw[BenchUb::kSigOffset].ReinterpretCast<uint64_t>();
    auto stage_ub = raw[BenchUb::kMteStageOffset];

    const uint64_t t_start = static_cast<uint64_t>(AscendC::GetSystemCycle());
    if (!RankActive(kMode, rank)) {
        if (core == 0U && timing_out != nullptr) {
            sig_ub.SetValue(0U, t_start);
            sig_ub.SetValue(1U, t_start);
            sig_ub.SetValue(2U, t_start);
            sig_ub.SetValue(3U, 0ULL);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::GlobalTensor<uint64_t> out_gm;
            out_gm.SetGlobalBuffer(timing_out);
            AscendC::DataCopy(out_gm, sig_ub, 4U);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        }
        return;
    }

    const uint64_t local_epoch_off = Workspace::EpochSrc(core);
    WriteLocalEpoch(sym_base, local_epoch_off, epoch, sig_ub);

    const CoreAssignment task = AssignCore(kMode, rank, core, qps_per_peer);
    uint64_t t_hop1_done = t_start;

    if constexpr (kMode == BenchMode::Clos16AllStaggered) {
        // Strict 1-to-1 (gStep, tStep) Clos bijection waves: wave w pairs rank
        // with ClosStaggerTarget(rank, w) and receives from ClosStaggerSource(rank, w).
        if (task.role == CoreRole::StaggeredSend) {
            const uint32_t total = PrimaryLinkBytes(kMode, bs, rank, ClosStaggerTarget(rank, 0U), bytes_override);
            const ChunkRange qp_slice = SplitBytes(total, task.qp, qps_per_peer);
            for (uint32_t w = 0U; w < 12U; ++w) {
                const uint32_t peer = ClosStaggerTarget(rank, w);
                const uint64_t dst = Workspace::ClosDst(rank, qp_slice.offset);
                const uint64_t src = Workspace::kSrcPool + qp_slice.offset;
                const uint64_t sig = Workspace::WaveSig(w, task.qp);
                IssueChunkAndSignal<kTransport>(
                    sym_base, dst, src, qp_slice.bytes, sig, local_epoch_off, epoch,
                    peer, task.qp, wqe_ub, stage_ub, sig_ub);
                WaitLocalEpoch(sym_base, Workspace::WaveSig(w, task.qp), epoch, sig_ub);
            }
            if constexpr (kTransport == BenchTransport::Urma) {
                for (uint32_t w = 0U; w < 12U; ++w) {
                    aclshmemx_udma_qp_quiet(ClosStaggerTarget(rank, w), task.qp);
                }
            }
        }
        if (core == 0U) {
            // Wait for all QP lanes of the final wave to land locally.
            for (uint32_t qp = 0U; qp < qps_per_peer; ++qp) {
                WaitLocalEpoch(sym_base, Workspace::WaveSig(11U, qp), epoch, sig_ub);
            }
            t_hop1_done = static_cast<uint64_t>(AscendC::GetSystemCycle());
        }
    } else if constexpr (kMode == BenchMode::Combine4x4 || kMode == BenchMode::Combine8x2) {
        // 2-hop chunk-pipelined Combine traffic model:
        // Hop 1: FM cores stream chunk c (RO PUT + SO Done(epoch)) across FM peers.
        // Hop 2: Clos cores poll local FM chunk c SO Done and immediately fire
        //        reduced Clos chunk c (RO PUT + SO Done(epoch)), draining Quiet once at end.
        if (task.role == CoreRole::PrimarySend) {
            const uint32_t total = PrimaryLinkBytes(kMode, bs, rank, task.peer, bytes_override);
            const ChunkRange qp_slice = SplitBytes(total, task.qp, qps_per_peer);
            for (uint32_t c = 0U; c < num_chunks; ++c) {
                const ChunkRange cs = SplitBytes(qp_slice.bytes, c, num_chunks);
                const uint32_t off = qp_slice.offset + cs.offset;
                const uint64_t dst = Workspace::FmDst(task.peer, rank, off);
                const uint64_t src = Workspace::kSrcPool + off;
                const uint64_t sig = Workspace::Hop1Sig(rank, c, task.qp);
                IssueChunkAndSignal<kTransport>(
                    sym_base, dst, src, cs.bytes, sig, local_epoch_off, epoch,
                    task.peer, task.qp, wqe_ub, stage_ub, sig_ub);
            }
            if constexpr (kTransport == BenchTransport::Urma) {
                aclshmemx_udma_qp_quiet(task.peer, task.qp);
            }
            if (core == 0U) t_hop1_done = static_cast<uint64_t>(AscendC::GetSystemCycle());
        } else if (task.role == CoreRole::Hop2Send) {
            const uint32_t total = Hop2LinkBytes(kMode, bs, bytes_override);
            const ChunkRange qp_slice = SplitBytes(total, task.qp, qps_per_peer);
            const PeerList fm_deps = PrimaryPeers(kMode, rank);
            const uint32_t dep_count = (kMode == BenchMode::Combine8x2) ? 1U : fm_deps.count;  // 8x2 waits xor2 only
            for (uint32_t c = 0U; c < num_chunks; ++c) {
                for (uint32_t d = 0U; d < dep_count; ++d) {
                    const uint32_t src_fm = fm_deps.peers[d];
                    for (uint32_t fqp = 0U; fqp < qps_per_peer; ++fqp) {
                        WaitLocalEpoch(sym_base, Workspace::Hop1Sig(src_fm, c, fqp), epoch, sig_ub);
                    }
                }
                const ChunkRange cs = SplitBytes(qp_slice.bytes, c, num_chunks);
                const uint32_t off = qp_slice.offset + cs.offset;
                const uint64_t dst = Workspace::ClosDst(rank, off);
                const uint64_t src = Workspace::kSrcPool + off;
                const uint64_t sig = Workspace::Hop2Sig(rank, c, task.qp);
                IssueChunkAndSignal<kTransport>(
                    sym_base, dst, src, cs.bytes, sig, local_epoch_off, epoch,
                    task.peer, task.qp, wqe_ub, stage_ub, sig_ub);
            }
            if constexpr (kTransport == BenchTransport::Urma) {
                aclshmemx_udma_qp_quiet(task.peer, task.qp);
            }
        }
        if (core == 0U) {
            const PeerList fm_in = PrimaryPeers(kMode, rank);
            for (uint32_t i = 0U; i < fm_in.count; ++i) {
                for (uint32_t qp = 0U; qp < qps_per_peer; ++qp) {
                    WaitLocalEpoch(sym_base, Workspace::Hop1Sig(fm_in.peers[i], num_chunks - 1U, qp), epoch, sig_ub);
                }
            }
            const PeerList clos_in = Hop2Peers(kMode, rank);
            for (uint32_t i = 0U; i < clos_in.count; ++i) {
                for (uint32_t qp = 0U; qp < qps_per_peer; ++qp) {
                    WaitLocalEpoch(sym_base, Workspace::Hop2Sig(clos_in.peers[i], num_chunks - 1U, qp), epoch, sig_ub);
                }
            }
        }
    } else {
        // Single-hop modes (T0 FM_SINGLE/FM_ALL3 and T1 Clos 4/8/12/16).
        const bool is_fm = (kMode == BenchMode::FmSingle || kMode == BenchMode::FmAll3);
        if (task.role == CoreRole::PrimarySend) {
            const uint32_t total = PrimaryLinkBytes(kMode, bs, rank, task.peer, bytes_override);
            const ChunkRange qp_slice = SplitBytes(total, task.qp, qps_per_peer);
            for (uint32_t c = 0U; c < num_chunks; ++c) {
                const ChunkRange cs = SplitBytes(qp_slice.bytes, c, num_chunks);
                const uint32_t off = qp_slice.offset + cs.offset;
                const uint64_t dst = is_fm ? Workspace::FmDst(task.peer, rank, off)
                                           : Workspace::ClosDst(rank, off);
                const uint64_t src = Workspace::kSrcPool + off;
                const uint64_t sig = Workspace::Hop1Sig(rank, c, task.qp);
                IssueChunkAndSignal<kTransport>(
                    sym_base, dst, src, cs.bytes, sig, local_epoch_off, epoch,
                    task.peer, task.qp, wqe_ub, stage_ub, sig_ub);
            }
            if constexpr (kTransport == BenchTransport::Urma) {
                aclshmemx_udma_qp_quiet(task.peer, task.qp);
            }
        }
        if (core == 0U) {
            const PeerList incoming = PrimaryPeers(kMode, rank);
            for (uint32_t i = 0U; i < incoming.count; ++i) {
                for (uint32_t qp = 0U; qp < qps_per_peer; ++qp) {
                    WaitLocalEpoch(sym_base, Workspace::Hop1Sig(incoming.peers[i], num_chunks - 1U, qp), epoch, sig_ub);
                }
            }
            t_hop1_done = static_cast<uint64_t>(AscendC::GetSystemCycle());
        }
    }

    if (core == 0U && timing_out != nullptr) {
        const uint64_t t_end = static_cast<uint64_t>(AscendC::GetSystemCycle());
        sig_ub.SetValue(0U, t_start);
        sig_ub.SetValue(1U, t_hop1_done);
        sig_ub.SetValue(2U, t_end);
        sig_ub.SetValue(3U, 1ULL);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::GlobalTensor<uint64_t> out_gm;
        out_gm.SetGlobalBuffer(timing_out);
        AscendC::DataCopy(out_gm, sig_ub, 4U);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
    }
}
#endif

}  // namespace deep_ep::ubx_ep16_urma_bench
