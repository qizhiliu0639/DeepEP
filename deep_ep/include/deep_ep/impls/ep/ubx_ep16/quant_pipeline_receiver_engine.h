#pragma once
#include <deep_ep/impls/ep/ubx_ep16/compact_receiver_engine.h>
namespace deep_ep::ubx_ep16::smooth {
// Keep the original expert/pending partitions. Lookahead is bounded to the
// already-ready portion of one probe batch; never wait on an unready next task.
template<class IO>
__aicore__ inline void ReceiveQuantPipeline(IO& io,uint32_t begin,uint32_t tasks,uint32_t bs) {
    uint32_t issued=0U;
    for(uint32_t first=0U;first<tasks;) {
        const uint32_t expert=io.TaskSlot(first)/(bs*16U);
        uint32_t end=first+1U;
        while(end<tasks && io.TaskSlot(end)/(bs*16U)==expert)++end;
        io.Resident(expert);io.InitPending(first,end-first);
        uint32_t remaining=end-first;
        while(remaining) {
            uint32_t waiting=0U;
            for(uint32_t batch=0U;batch<remaining;batch+=8U) {
                const uint32_t count=remaining-batch<8U?remaining-batch:8U;
                uint32_t ids[8],slots[8],readyIds[8],readySlots[8],readyCount=0U;
                for(uint32_t i=0U;i<count;++i){ids[i]=io.Pending(batch+i);slots[i]=io.TaskSlot(ids[i]);}
                const auto ready=io.Check(slots,count);
                for(uint32_t i=0U;i<count;++i) {
                    if(!ready.Ready(i)){io.Retain(waiting++,ids[i]);continue;}
                    readyIds[readyCount]=ids[i];readySlots[readyCount++]=slots[i];
                }
                if(!readyCount)continue;
                io.SubmitRaw(issued%2U,readySlots[0]);
                for(uint32_t i=0U;i<readyCount;++i) {
                    if(i+1U<readyCount)io.SubmitRaw((issued+1U)%2U,readySlots[i+1U]);
                    io.Consume(issued%2U,issued%2U,begin+readyIds[i]);++issued;
                }
            }
            io.SwapPending();remaining=waiting;
        }
        first=end;
    }
}
}
