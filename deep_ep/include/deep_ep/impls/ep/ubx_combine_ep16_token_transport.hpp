// Token-ready transport: independently forked P3 path; SO copies all 32B epoch bytes.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
#include <simt_api/device_sync_functions.h>
#include <deep_ep/layout/ep/ubx_combine_ep16_wave_common.hpp>

namespace deep_ep::ep16_token_transport {
using ep16_wave::kRanks;using ep16_wave::kRowBytes;using ep16_wave::Layout;using ep16_wave::Topology;
using namespace AscendC;
template<class T> __aicore__ inline GlobalTensor<T> Gm(uint64_t address,bool bypassL2=true) {
    GlobalTensor<T> t; t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    if (bypassL2) t.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    return t;
}
template<HardEvent E> __aicore__ inline void Fence(event_t event=EVENT_ID0) {
    SetFlag<E>(event); WaitFlag<E>(event);
}
template<class T> __aicore__ inline void Read(LocalTensor<T> dst,uint64_t src,uint32_t bytes,bool bypassL2=true) {
    Fence<HardEvent::S_MTE2>();
    DataCopy(dst,Gm<T>(src,bypassL2),bytes / sizeof(T));
    Fence<HardEvent::MTE2_S>();
}
__aicore__ inline void Store(LocalTensor<uint8_t> src,uint64_t dst,uint32_t bytes) {
    DataCopy(Gm<uint8_t>(dst),src,bytes);
}
__aicore__ inline uint64_t Remote(uint64_t base,uint32_t peer,uint64_t offset) {
    auto* mapped=aclshmem_ptr(reinterpret_cast<__gm__ uint8_t*>(base),peer);
    if (!mapped) { trap(); return 0; }
    return reinterpret_cast<uint64_t>(mapped)+offset;
}
__aicore__ inline void Marker(LocalTensor<uint64_t> scratch,uint64_t dst,uint64_t epoch) {
    for (uint32_t i=0;i<4;++i) scratch.SetValue(i,epoch);
    Fence<HardEvent::S_MTE3>();
    DataCopy(Gm<uint64_t>(dst),scratch,4);
    Fence<HardEvent::MTE3_S>();
}
__aicore__ inline bool Ready(LocalTensor<uint64_t> scratch,uint64_t address,uint64_t epoch) {
    Read(scratch,address,32); return scratch.GetValue(0)>=epoch;
}

// Eight independently fenced payload buffers. The last write to a slot must
// finish before its next MTE2 load. No per-token remote flag is published.
class MemStream {
public:
    __aicore__ void Init(uint64_t base,LocalTensor<uint8_t> scratch) {
        base_=base; buffers_=scratch;
        for (uint32_t i=0;i<8;++i) SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(i));
    }
    __aicore__ void EnqueuePut(uint32_t peer,uint64_t off,uint64_t source,uint32_t bytes,bool localSource=false) {
        const uint32_t lane=sequence_++%8;
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(lane));
        auto buffer=buffers_[lane*kRowBytes];
        DataCopy(buffer,Gm<uint8_t>(source,!localSource),bytes);
        Fence<HardEvent::MTE2_MTE3>(static_cast<event_t>(lane));
        Store(buffer,Mapped(peer)+off,bytes);
        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(lane));
    }
    __aicore__ void FlushBatch() { Fence<HardEvent::MTE3_S>(); }
    __aicore__ void PublishWave(uint32_t peer,uint64_t off,uint64_t epoch,LocalTensor<uint64_t> marker) {
        FlushBatch(); Marker(marker,Mapped(peer)+off,epoch);
    }
    __aicore__ void QuietAll() {
        for (uint32_t i=0;i<8;++i) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(i));
    }
private:
    __aicore__ uint64_t Mapped(uint32_t peer) {
        if (!mapped_[peer]) mapped_[peer]=Remote(base_,peer,0);
        return mapped_[peer];
    }
    uint64_t mapped_[kRanks]{};
    uint64_t base_=0; uint32_t sequence_=0; LocalTensor<uint8_t> buffers_;
};

// The -xasc host pass does not expose SHMEM device declarations. Keep the
// public device-call signatures visible there, but never parse SDK queue types.
constexpr uint32_t kBatch=32, kWqeBytes=64, kRequests=2048, kHeaders=3072,
                   kCreditScratch=4096, kUrmaScratch=6144, kMaxPeersPerOwner=4;
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kWaveRo{0U,0U,0U,ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kWaveSo{1U,0U,0U,ACLSHMEMX_UDMA_ODR_SO};
__simt_vf__ __launch_bounds__(32) inline void BuildWaveWqes(
    __ubuf__ uint64_t* out,__ubuf__ uint64_t* requests,__ubuf__ uint64_t* headers,uint32_t count) {
    const uint32_t i=threadIdx.x;
    if (i>=count) return;
    auto* r=requests+i*4; auto* h=headers+r[3]*8; auto* w=out+i*8;
    for (uint32_t k=0;k<5;++k) w[k]=h[k];
    w[5]=r[0]; w[6]=r[2]; w[7]=r[1];
}

class UrmaBatch {
    struct Peer { uint32_t rank,slot,completionOwner; uint64_t state,remote; __gm__ aclshmemi_udma_wq_ctx_t* ctx; };
public:
    __aicore__ void Init(uint64_t base,uint32_t rank,uint32_t core,uint32_t qp,
                        LocalTensor<uint8_t> scratch,const Layout& layout) {
        base_=base; rank_=rank; core_=core; qp_=qp; scratch_=scratch; layout_=layout;
        if (aclshmemi_udma_qp_info_fetch()->qp_num!=8) trap();
    }
    __aicore__ void EnqueuePut(uint32_t peer,uint64_t offset,uint64_t source,uint32_t bytes) {
        const uint32_t p=Find(peer);
        if (pending_ && peers_[p].state!=peers_[last_].state) FlushBatch();
        auto requests=scratch_[kRequests].ReinterpretCast<uint64_t>();
        requests.SetValue(pending_*4,peers_[p].remote+offset);
        requests.SetValue(pending_*4+1,source);
        requests.SetValue(pending_*4+2,bytes);
        requests.SetValue(pending_*4+3,p);
        last_=p;
        if (++pending_==kBatch) FlushBatch();
    }
    __aicore__ void FlushBatch() {
        if (!pending_) return;
        auto& p=peers_[last_];
        auto* q=reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(p.state);
        uint32_t head=q->sq_head;
        const uint32_t depth=p.ctx->depth;
        const uint32_t required=pending_+1+ACLSHMEM_UDMA_AGGREGATE_CREDIT_GUARD;
        if (depth!=shm::UDMA_SQ_BASKBLK_CNT) trap();
        if (uint64_t(uint32_t(head-q->sq_tail))+required>=depth) {
            if (q->cqe_cnt!=q->cq_tail) aclshmemx_udma_qp_quiet(p.rank,qp_);
            if (uint64_t(uint32_t(head-q->sq_tail))+required>=depth) {
                if (uint64_t(uint32_t(head-q->sq_tail))+1+ACLSHMEM_UDMA_AGGREGATE_CREDIT_GUARD>=depth) trap();
                PostSo(last_,layout_.CreditSink(rank_,core_));
                aclshmemx_udma_qp_quiet(p.rank,qp_); head=q->sq_head;
            }
        }
        if (uint64_t(uint32_t(head-q->sq_tail))+required>=depth) trap();
        Fence<HardEvent::S_V>(EVENT_ID5);
        auto* raw=reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr());
        asc_vf_call<BuildWaveWqes>(dim3(32),reinterpret_cast<__ubuf__ uint64_t*>(raw),
            reinterpret_cast<__ubuf__ uint64_t*>(raw+kRequests),
            reinterpret_cast<__ubuf__ uint64_t*>(raw+kHeaders),pending_);
        Fence<HardEvent::V_MTE3>(EVENT_ID5);
        uint32_t slot=head%depth, first=pending_<depth-slot ? pending_ : depth-slot;
        aclshmemi_udma_copy_wqe_from_ub_async(reinterpret_cast<__gm__ uint8_t*>(p.ctx->buf_addr+slot*kWqeBytes),scratch_,first*kWqeBytes,EVENT_ID5);
        aclshmemi_udma_wait_wqe_copy_from_ub(EVENT_ID5);
        if (first!=pending_) {
            auto tail=scratch_[first*kWqeBytes];
            aclshmemi_udma_copy_wqe_from_ub_async(reinterpret_cast<__gm__ uint8_t*>(p.ctx->buf_addr),tail,(pending_-first)*kWqeBytes,EVENT_ID5);
            aclshmemi_udma_wait_wqe_copy_from_ub(EVENT_ID5);
        }
        aclshmemi_udma_post_send_update_info(head+pending_,p.ctx,q);
        dirty_[p.completionOwner]=true;
        pending_=0; // RO batches produce no CQE; SO owns completion accounting.
    }
    __aicore__ void PublishWave(uint32_t peer,uint64_t off,uint64_t,LocalTensor<uint64_t>) {
        FlushBatch(); PostSo(Find(peer),off);
    }
    __aicore__ void QuietAll() {
        FlushBatch();
        for (uint32_t i=0;i<count_;++i) {
            if (peers_[i].completionOwner!=i) continue;
            // Quiet only observes CQE-producing posts. A final RO batch needs
            // an SO on this same physical SQ before its source can be reused.
            if (dirty_[i]) PostSo(i,layout_.CreditSink(rank_,core_));
            aclshmemx_udma_qp_quiet(peers_[i].rank,qp_);
        }
    }
private:
    __aicore__ void PostSo(uint32_t index,uint64_t off) {
        const auto& p=peers_[index];
        aclshmemx_udma_qp_put_nbi<uint64_t,PIPE_MTE3,kWaveSo>(
            reinterpret_cast<__gm__ uint64_t*>(base_+off),
            reinterpret_cast<__gm__ uint64_t*>(base_+layout_.EpochSource(core_)),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_.GetPhyAddr()+kCreditScratch),
            4U,p.rank,qp_,EVENT_ID5);
        dirty_[p.completionOwner]=false;
    }
    __aicore__ uint32_t Find(uint32_t peer) {
        for (uint32_t i=0;i<count_;++i) if (peers_[i].rank==peer) return i;
        if (count_==kMaxPeersPerOwner) { trap(); return 0; }
        auto* info=aclshmemi_udma_qp_info_fetch();
        const uint32_t slot=aclshmemi_udma_compute_slot(peer,static_cast<uint32_t>(-1));
        auto* ctx=aclshmemi_udma_get_qp_ctx(info,slot,qp_);
        if (!ctx->state_addr || !ctx->buf_addr || ctx->wqe_size!=kWqeBytes) trap();
        auto* memory=aclshmemi_udma_get_mem_info(info,slot,qp_);
        const aclshmemi_udma_addr_ctx_t address{reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base),memory->addr};
        auto header=scratch_[kHeaders+count_*kWqeBytes].ReinterpretCast<uint64_t>();
        aclshmemi_udma_fill_sqe_base_ctx<uint8_t,aclshmemi_udma_opcode_t::UDMA_OP_WRITE,
            __ubuf__ aclshmemi_sqe_ctx_t*,kWaveRo>(
            reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(header.GetPhyAddr()),
            reinterpret_cast<__gm__ uint8_t*>(base_),memory,0U,address);
        uint32_t completionOwner=count_;
        for (uint32_t i=0;i<count_;++i) if (peers_[i].state==ctx->state_addr) {
            completionOwner=peers_[i].completionOwner; break;
        }
        peers_[count_]={peer,slot,completionOwner,ctx->state_addr,header.GetValue(5),ctx};
        return count_++;
    }
    uint64_t base_=0; uint32_t rank_=0,core_=0,qp_=0,count_=0,pending_=0,last_=0;
    bool dirty_[kMaxPeersPerOwner]{};
    Peer peers_[kMaxPeersPerOwner]{}; LocalTensor<uint8_t> scratch_; Layout layout_{Topology::Direct};
};
#else
class UrmaBatch {
public:
    __aicore__ void Init(uint64_t,uint32_t,uint32_t,uint32_t,LocalTensor<uint8_t>,const Layout&);
    __aicore__ void EnqueuePut(uint32_t,uint64_t,uint64_t,uint32_t);
    __aicore__ void FlushBatch();
    __aicore__ void PublishWave(uint32_t,uint64_t,uint64_t,LocalTensor<uint64_t>);
    __aicore__ void QuietAll();
};
#endif
} // namespace deep_ep::ep16_wave
