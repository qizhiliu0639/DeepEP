// Token-ready transport: independently forked P3 path; SO copies all 32B epoch bytes.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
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

// SDK action batches own WQE assembly, SQ space management and doorbell.
// One token is a same-PE, same-QP two-operation batch: RO payload then SO epoch.
constexpr uint32_t kUrmaScratch=128;
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kTokenRo{0U,0U,0U,ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kTokenSo{1U,0U,0U,ACLSHMEMX_UDMA_ODR_SO};
class UrmaBatch {
public:
    __aicore__ void Init(uint64_t base,uint32_t rank,uint32_t core,uint32_t qp,
                        LocalTensor<uint8_t> scratch,const Layout& layout) {
        base_=base;rank_=rank;core_=core;qp_=qp;scratch_=scratch;layout_=layout;
    }
    __aicore__ void EnqueuePut(uint32_t peer,uint64_t offset,uint64_t source,uint32_t bytes) {
        if(state_.pending_count || peer>=kRanks || peer==rank_) {trap();return;}
        peer_=peer;
        aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_MTE3,kTokenRo>(
            reinterpret_cast<__gm__ uint8_t*>(base_+offset),
            reinterpret_cast<__gm__ uint8_t*>(source),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr()),
            bytes,peer,qp_,EVENT_ID5,aclshmemx_defer_t(state_));
    }
    __aicore__ void PublishWave(uint32_t peer,uint64_t offset,uint64_t,
                               LocalTensor<uint64_t>) {
        if(state_.pending_count!=1 || peer!=peer_) {trap();return;}
        aclshmemx_udma_qp_put_nbi<uint64_t,PIPE_MTE3,kTokenSo>(
            reinterpret_cast<__gm__ uint64_t*>(base_+offset),
            reinterpret_cast<__gm__ uint64_t*>(base_+layout_.EpochSource(core_)),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_.GetPhyAddr()),
            4U,peer,qp_,EVENT_ID5,aclshmemx_submit_t(state_));
        used_[peer]=true;
    }
    __aicore__ void QuietAll() {
        if(state_.pending_count) {trap();return;}
        for(uint32_t peer=0;peer<kRanks;++peer)
            if(used_[peer])aclshmemx_udma_qp_quiet(peer,qp_);
    }
private:
    uint64_t base_=0;uint32_t rank_=0,core_=0,qp_=0,peer_=0;
    bool used_[kRanks]{};aclshmemx_submit_state_t state_{};
    LocalTensor<uint8_t> scratch_;Layout layout_{Topology::Direct};
};
#else
class UrmaBatch {
public:
    __aicore__ void Init(uint64_t,uint32_t,uint32_t,uint32_t,LocalTensor<uint8_t>,const Layout&);
    __aicore__ void EnqueuePut(uint32_t,uint64_t,uint64_t,uint32_t);
    __aicore__ void PublishWave(uint32_t,uint64_t,uint64_t,LocalTensor<uint64_t>);
    __aicore__ void QuietAll();
};
#endif
} // namespace deep_ep::ep16_token_transport
