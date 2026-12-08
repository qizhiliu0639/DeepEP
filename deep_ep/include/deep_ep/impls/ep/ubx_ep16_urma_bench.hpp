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
        // SDK immediate NBI requires CQE. Stage the no-CQE RO payload and
        // submit it with one SO completion checkpoint using the same batch,
        // peer/physical QP and UB base. Two WQEs occupy128B of256B scratch.
        aclshmemx_submit_state_t batch{};
        if (bytes != 0U) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUrmaRo>(
                sym_base + dst_off, sym_base + src_off, wqe_ub, bytes, peer, qp, EVENT_ID0, aclshmemx_defer_t{batch});
        }
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kUrmaSo>(
            reinterpret_cast<__gm__ uint64_t*>(sym_base + sig_off),
            reinterpret_cast<__gm__ uint64_t*>(sym_base + local_epoch_off),
            reinterpret_cast<__ubuf__ uint64_t*>(wqe_ub), 1U, peer, qp, EVENT_ID0, aclshmemx_submit_t{batch});
    } else {
        MtePutBytes(sym_base, dst_off, src_off, bytes, peer, stage_ub);
        MtePublishEpoch(sym_base, sig_off, epoch, peer, sig_ub);
    }
}

template <BenchMode kMode, BenchTransport kTransport, uint32_t kUbBytes>
__aicore__ inline void RunEp16UrmaBench(
    __gm__ uint8_t* sym_base, __gm__ uint64_t* timing_out,
    uint32_t rank, uint32_t bs, uint32_t num_chunks, uint32_t qps_per_peer,
    uint32_t bytes_override, uint64_t epoch, uint32_t packet_bytes = 0U) {
    static_assert(BenchUb::kTotalBytes <= kUbBytes, "Bench UB exceeds core budget");
    const uint32_t core = AscendC::GetBlockIdx();
    EP_DEVICE_ASSERT(rank < kWorld && core < kCores && bs > 0U && bs <= kMaxBs);
    EP_DEVICE_ASSERT(num_chunks >= 1U && num_chunks <= (IsFanout(kMode) ? kMaxFanoutChunks : kMaxChunks));
    EP_DEVICE_ASSERT(!IsFanout(kMode) || (qps_per_peer == 1U &&
        (packet_bytes == 4096U || packet_bytes == 8192U || packet_bytes == 16384U)));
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

    const CoreAssignment task = AssignCore(kMode, rank, core, qps_per_peer);
    const uint32_t physical_qp=PhysicalQp(core);
    const uint64_t local_epoch_off = Workspace::EpochSrc(core);
    if(task.role!=CoreRole::Idle)WriteLocalEpoch(sym_base, local_epoch_off, epoch, sig_ub);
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
                    peer, physical_qp, wqe_ub, stage_ub, sig_ub);
                WaitLocalEpoch(sym_base, Workspace::WaveSig(w, task.qp), epoch, sig_ub);
            }
            if constexpr (kTransport == BenchTransport::Urma) {
                for (uint32_t w = 0U; w < 12U; ++w) {
                    aclshmemx_udma_qp_quiet(ClosStaggerTarget(rank, w), physical_qp);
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
                    task.peer, physical_qp, wqe_ub, stage_ub, sig_ub);
            }
            if constexpr (kTransport == BenchTransport::Urma) {
                aclshmemx_udma_qp_quiet(task.peer, physical_qp);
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
                    task.peer, physical_qp, wqe_ub, stage_ub, sig_ub);
            }
            if constexpr (kTransport == BenchTransport::Urma) {
                aclshmemx_udma_qp_quiet(task.peer, physical_qp);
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
                const uint32_t packet_off = c * packet_bytes;
                const ChunkRange cs = IsFanout(kMode)
                    ? ChunkRange{packet_off, (qp_slice.bytes-packet_off)<packet_bytes ? qp_slice.bytes-packet_off : packet_bytes}
                    : SplitBytes(qp_slice.bytes, c, num_chunks);
                const uint32_t off = qp_slice.offset + cs.offset;
                const uint64_t dst = IsFanout(kMode) ? Workspace::FanoutDst(off) : is_fm ? Workspace::FmDst(task.peer, rank, off)
                                           : Workspace::ClosDst(rank, off);
                const uint64_t src = Workspace::kSrcPool + off;
                const uint64_t sig = IsFanout(kMode) ? Workspace::FanoutSig(c,task.qp) : Workspace::Hop1Sig(rank,c,task.qp);
                IssueChunkAndSignal<kTransport>(
                    sym_base, dst, src, cs.bytes, sig, local_epoch_off, epoch,
                    task.peer, physical_qp, wqe_ub, stage_ub, sig_ub);
            }
            if constexpr (kTransport == BenchTransport::Urma) {
                aclshmemx_udma_qp_quiet(task.peer, physical_qp);
            }
        }
        if (core == 0U) {
            const PeerList incoming = IncomingPeers(kMode, rank);
            for (uint32_t i = 0U; i < incoming.count; ++i) {
                for (uint32_t qp = 0U; qp < qps_per_peer; ++qp) {
                    WaitLocalEpoch(sym_base, IsFanout(kMode) ? Workspace::FanoutSig(num_chunks-1U,qp) :
                        Workspace::Hop1Sig(incoming.peers[i],num_chunks-1U,qp),epoch,sig_ub);
                }
            }
            t_hop1_done = static_cast<uint64_t>(AscendC::GetSystemCycle());
        }
    }

    // Each active owner reaches here only after its own final Quiet (URMA)
    // or MTE payload/signal drain. Idle cores neither write nor join this set.
    if(task.role!=CoreRole::Idle)WriteLocalEpoch(sym_base,Workspace::CoreDone(core),epoch,sig_ub);
    if(core==0U){
        for(uint32_t owner=0U;owner<kCores;++owner)
            if(AssignCore(kMode,rank,owner,qps_per_peer).role!=CoreRole::Idle)
                WaitLocalEpoch(sym_base,Workspace::CoreDone(owner),epoch,sig_ub);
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
// Untimed read-only diagnostic. Row[core][peer] contains private queue addresses
// for local validation only; callers must not export these addresses in evidence.
template<BenchMode kMode,uint32_t kUbBytes>
__aicore__ inline void RunEp16UrmaInspect(__gm__ uint64_t* out,uint32_t rank,uint32_t qps){
    static_assert(kUbBytes>=1024U,"Inspector UB row");
    const uint32_t core=AscendC::GetBlockIdx();
    EP_DEVICE_ASSERT(out && core<kCores && rank<kWorld && qps>=1U && qps<=2U);
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,1024U);const auto rows=buf.Get<uint64_t>();
    for(uint32_t i=0U;i<128U;++i)rows.SetValue(i,0ULL);
    const auto task=AssignCore(kMode,rank,core,qps);
    if(task.role!=CoreRole::Idle){
        const uint32_t peers=task.role==CoreRole::StaggeredSend?12U:1U;
        for(uint32_t i=0U;i<peers;++i){
            const uint32_t peer=task.role==CoreRole::StaggeredSend?ClosStaggerTarget(rank,i):task.peer;
            const uint32_t base=peer*8U,physical=PhysicalQp(core);
            uint64_t status=0U,sqstate=0U,cqstate=0U,sqbuf=0U,cqbuf=0U;
            auto* info=aclshmemi_udma_qp_info_fetch();
            if(!info)status|=128U;
            else if(physical>=info->qp_num)status|=1U;
            else {
                auto* table=aclshmemi_udma_active_table(info);
                if(!table)status|=256U;
                else if(!table->sq_ptr || !table->scq_ptr)status|=2U;
                else {
                    const uint32_t slot=aclshmemi_udma_compute_slot(peer,UINT32_MAX);
                    auto* sq=aclshmemi_udma_get_qp_ctx(info,slot,physical);
                    auto* cq=reinterpret_cast<__gm__ aclshmemi_udma_cq_ctx_t*>(table->scq_ptr+
                        (uint64_t(slot)*info->qp_num+physical)*sizeof(aclshmemi_udma_cq_ctx_t));
                    if(!sq)status|=4U;
                    else {sqstate=sq->state_addr;sqbuf=sq->buf_addr;}
                    cqstate=cq->state_addr;cqbuf=cq->buf_addr;
                    if(!sqstate)status|=8U;
                    if(!cqstate)status|=16U;
                    if(!sqbuf)status|=32U;
                    if(!cqbuf)status|=64U;
                }
            }
            rows.SetValue(base,1U);rows.SetValue(base+1U,peer);rows.SetValue(base+2U,physical);
            rows.SetValue(base+3U,sqstate);rows.SetValue(base+4U,cqstate);
            rows.SetValue(base+5U,sqbuf);rows.SetValue(base+6U,cqbuf);rows.SetValue(base+7U,status);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
    AscendC::GlobalTensor<uint64_t> target;target.SetGlobalBuffer(out+uint64_t(core)*128U);
    AscendC::DataCopy(target,rows,128U);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
}

#endif

}  // namespace deep_ep::ubx_ep16_urma_bench
