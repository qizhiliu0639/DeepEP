// Copyright (c) 2026, Lu Lu
#pragma once

// UBX packets use DeepEP's SHMEM QPs and per-AIV staging allocation. Each Put
// owns a GM slot until Quiet; normal WRs use separate 128B SDK scratch, while
// explicit QP batches share a 64+128*n workspace. Packet sizes may vary by WR.
#include <deep_ep/comm/transport.hpp>

namespace deep_ep::ubx {
class UBXTransportAdapter {
    comm::TransportView view_{};
    __gm__ uint8_t* staging_ = nullptr;
    __ubuf__ uint8_t* scratch_ = nullptr;
    uint32_t packetBytes_ = 0, capacity_ = 0, pending_ = 0, peers_ = 0;
    comm::PutBatchState batchState_{};
    uint32_t batchPeer_ = 0, batchRemaining_ = 0;
    bool aggregatePending_ = false;
public:
    static constexpr uint32_t kScratchBytes = 128;

    // maxPacketBytes includes every aggregated token and its flags. The caller
    // reserves (floor(kCoreBytes/maxPacketBytes)+1)*128 bytes of SDK scratch.
    __aicore__ inline void Init(const comm::TransportView& view, uint32_t maxPacketBytes,
                               __ubuf__ uint8_t* scratch) {
        if (pending_ || !maxPacketBytes || maxPacketBytes % 512U ||
            maxPacketBytes > rdma::kCoreBytes || view.num_ranks != 32U || !scratch) {
            trap(); return;
        }
        view_ = view;
        packetBytes_ = maxPacketBytes;
        capacity_ = rdma::kCoreBytes / packetBytes_;
        staging_ = comm::Stage(view_, capacity_ * packetBytes_);
        scratch_ = scratch;
        peers_ = 0;
    }

    // Pinned public SHMEM aggregate contract caps each submit at 1023 WRs.
    __aicore__ inline uint32_t RemoteBatchCapacity() const { return capacity_ < 1023U ? capacity_ : 1023U; }
    // One peer/QP, stable UB workspace and GM staging until Quiet. Flush any
    // earlier ordinary route/control Put before borrowing the aggregate area.
    __aicore__ inline void BeginRemoteBatch(uint32_t peer, uint32_t count) {
        if(batchRemaining_ || !count || count>RemoteBatchCapacity() || peer>=32U ||
           !comm::RemoteWrite(view_,peer)) {trap();return;}
        FlushRemote();
        // Diagnostic control: retain packet planning and chunk boundaries, but
        // submit each complete packet through ordinary Put with separate scratch.
        // Token aggregation and delayed Quiet remain unchanged.
    }

    // One call posts exactly one WR. Planning must merge consecutive token
    // slots into packet before calling this function; batching alone is not
    // token aggregation. No GM slot or SDK scratch is reused before FlushRemote.
    __aicore__ inline void SendRemoteAsync(uint32_t peer, uint64_t offset,
                                           __ubuf__ uint8_t* packet, uint32_t bytes) {
        if (!capacity_ || !bytes || bytes % 512U || bytes > packetBytes_ ||
            peer >= 32U || !comm::RemoteWrite(view_, peer)) {
            trap(); return;
        }
        if(batchRemaining_ && peer!=batchPeer_) {trap();return;}
        if(aggregatePending_ && !batchRemaining_) FlushRemote();
        comm::Check(view_, peer, offset, bytes);
        auto stage = staging_ + uint64_t(pending_) * packetBytes_;
        asc_copy_ub2gm_align(stage, packet, 1U, bytes,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        if(batchRemaining_) {
            const bool submit=--batchRemaining_==0;
            comm::PutBatch(view_,peer,comm::RemoteAddress(view_,peer,offset),stage,bytes,
                           scratch_,batchState_,submit);
        } else comm::Put(view_, peer, comm::RemoteAddress(view_, peer, offset), stage, bytes,
                         scratch_ + uint64_t(pending_) * kScratchBytes);
        peers_ |= uint32_t(1) << peer;
        if (++pending_ == capacity_) FlushRemote();
    }

    __aicore__ inline void FlushRemote() {
        if(batchRemaining_) {trap();return;}
        if (!pending_) return;
        auto quietScratch = aggregatePending_ ? scratch_ : scratch_ + uint64_t(capacity_) * kScratchBytes;
        for (uint32_t peer = 0; peer < 32U; ++peer)
            if (peers_ & (uint32_t(1) << peer)) comm::Quiet(peer, quietScratch);
        pending_ = peers_ = 0;aggregatePending_=false;
    }

    // Synchronous local publication: after return the caller may reuse the UB
    // packet/events or transition from local sender to relay. Data-as-flag
    // construction remains the token codec's responsibility.
    __aicore__ inline void SendLocal(uint32_t peer, uint64_t offset,
                                     __ubuf__ uint8_t* packet, uint32_t bytes) {
        if (!bytes || bytes % 32U || !comm::SameHost(view_, peer)) { trap(); return; }
        comm::Check(view_, peer, offset, bytes);
        asc_copy_ub2gm_align(view_.peer_ptr(peer) + offset, packet, 1U, bytes,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    }
};
} // namespace deep_ep::ubx
