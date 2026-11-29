// Copyright (c) 2026, Lu Lu
// TileXR receiver pending compaction and rotating output groups. Product IO
// splits payload/scales/identity into independent tensors at their dense rows.
#pragma once
#include <deep_ep/impls/ep/ubx/planning/tasks.hpp>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_RECV_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_RECV_INLINE inline
#endif
namespace deep_ep::ubx {
// Each check samples up to eight tasks and returns two compact index lists.
// Copyout groups own their UB slots through the final MTE3 completion event.
// WaitLoad fences all loads issued for the group, not just one token channel.
template<uint32_t Batch,class IO>
DEEPEP_UBX_RECV_INLINE void CopyReceiverGroup(IO& io,const uint32_t* ready,
    uint32_t group,uint32_t count) {
    io.AcquireGroup(group);
    for(uint32_t b=0;b<count;++b)io.Load(io.Task(ready[b]),group*Batch+b);
    io.WaitLoad(group*Batch+count-1);
    io.CopyoutBatch(ready,group*Batch,count);
    io.RecordGroup(group);
}
template<uint32_t Slots, uint32_t Batch, class IO, class Indices>
DEEPEP_UBX_RECV_INLINE void RunReceiver(IO& io,uint32_t count,uint32_t epoch,
    Indices pending,Indices next) {
    static_assert(Batch>0 && Batch<=4 && Slots>=Batch && Slots<=16);
    constexpr uint32_t groups=(Slots+Batch-1)/Batch;
    uint32_t remaining=count,sequence=0;
    for(uint32_t i=0;i<count;++i)pending[i]=i;
    while(remaining) {
        uint32_t waiting=0;
        for(uint32_t first=0;first<remaining;first+=8) {
            const uint32_t samples=remaining-first<8?remaining-first:8;
            const uint32_t readyCount=io.CheckReady(pending+first,samples,epoch);
            for(uint32_t i=0;i<samples-readyCount;++i)next[waiting++]=io.WaitingIndex(i);
            uint32_t consumed=0;
            while(consumed<readyCount) {
                const uint32_t group=sequence++%groups;
                const uint32_t available=Slots-group*Batch;
                const uint32_t capacity=available<Batch?available:Batch;
                const uint32_t n=readyCount-consumed<capacity?readyCount-consumed:capacity;
                uint32_t ready[Batch];
                for(uint32_t i=0;i<n;++i)ready[i]=io.ReadyIndex(consumed+i);
                CopyReceiverGroup<Batch>(io,ready,group,n);
                consumed+=n;
            }
        }
        remaining=waiting;
        auto old=pending;pending=next;next=old;
    }
    io.Finish();
}
} // namespace deep_ep::ubx
#undef DEEPEP_UBX_RECV_INLINE
