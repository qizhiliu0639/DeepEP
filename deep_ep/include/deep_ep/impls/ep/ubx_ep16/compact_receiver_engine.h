#pragma once
#include <deep_ep/common/compiled.hpp>
namespace deep_ep::ubx_ep16::smooth {
struct CompactReady {
    uint64_t words[2];
    __aicore__ inline bool Ready(uint32_t task) const {
        return ((words[task/4U]>>((task%4U)*16U))&65535U)==65535U;
    }
};
// Scan the entire stable pending table before consuming ready rows. A probe
// batch may span experts; the ready queue preserves expert/source/q row order.
template<class IO>
__aicore__ inline void ReceiveCompactExperts(IO& io,uint32_t begin,uint32_t tasks,uint32_t bs) {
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
        for(uint32_t i=0U;i<readyCount;++i) {
            const uint32_t id=io.ReadyTask(i),task=io.TaskSlot(id),expert=task/(bs*16U);
            if(expert!=resident){io.Resident(expert);resident=expert;}
            const uint32_t output=issued++%2U;
            io.Acquire(output);io.Load(task);io.Output(output,begin+id);io.Record(output);
        }
    }
}
}
