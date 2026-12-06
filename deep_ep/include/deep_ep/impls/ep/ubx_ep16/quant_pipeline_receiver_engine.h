#pragma once
#include <deep_ep/impls/ep/ubx_ep16/compact_receiver_engine.h>
namespace deep_ep::ubx_ep16::smooth {
// Preserve Probe's whole-core pending scan and stable ready queue. Prefetch
// only within a contiguous expert segment of that queue, never across coeffs.
template<class IO>
__aicore__ inline void ReceiveProbeQuantFused(IO& io,uint32_t begin,uint32_t tasks,uint32_t bs) {
    io.InitPending(0U,tasks);
    uint32_t remaining=tasks,issued=0U,resident=UINT32_MAX;
    while(remaining) {
        uint32_t waiting=0U,readyCount=0U;
        for(uint32_t batch=0U;batch<remaining;batch+=8U) {
            const uint32_t count=remaining-batch<8U?remaining-batch:8U;
            uint32_t ids[8],slots[8];
            for(uint32_t i=0U;i<count;++i){ids[i]=io.Pending(batch+i);slots[i]=io.TaskSlot(ids[i]);}
            const auto ready=io.Check(slots,count);
            for(uint32_t i=0U;i<count;++i) {
                if(ready.Ready(i))io.EnqueueReady(readyCount++,ids[i]);
                else io.Retain(waiting++,ids[i]);
            }
        }
        io.SwapPending();remaining=waiting;
        for(uint32_t first=0U;first<readyCount;) {
            const uint32_t firstId=io.ReadyTask(first),expert=io.TaskSlot(firstId)/(bs*16U);
            uint32_t end=first+1U;
            while(end<readyCount && io.TaskSlot(io.ReadyTask(end))/(bs*16U)==expert)++end;
            if(expert!=resident){io.Resident(expert);resident=expert;}
            io.SubmitRaw(issued%2U,io.TaskSlot(firstId));
            for(uint32_t i=first;i<end;++i) {
                if(i+1U<end)io.SubmitRaw((issued+1U)%2U,io.TaskSlot(io.ReadyTask(i+1U)));
                io.Consume(issued%2U,issued%2U,begin+io.ReadyTask(i));++issued;
            }
            first=end;
        }
    }
}
}
