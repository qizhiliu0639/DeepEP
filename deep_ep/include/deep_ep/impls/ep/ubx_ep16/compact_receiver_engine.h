#pragma once
#include <deep_ep/common/compiled.hpp>
namespace deep_ep::ubx_ep16::smooth {
struct CompactReady {
    uint64_t words[2];
    __aicore__ inline bool Ready(uint32_t task) const {
        return ((words[task/4U]>>((task%4U)*16U))&65535U)==65535U;
    }
};
// Keep original task IDs through partial-ready rounds; expert segments remain
// contiguous even though completion order within a segment may change.
template<class IO>
__aicore__ inline void ReceiveCompactExperts(IO& io,uint32_t begin,uint32_t tasks,uint32_t bs) {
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
                uint32_t ids[8],slots[8];
                for(uint32_t i=0U;i<count;++i){ids[i]=io.Pending(batch+i);slots[i]=io.TaskSlot(ids[i]);}
                const auto ready=io.Check(slots,count);
                for(uint32_t i=0U;i<count;++i) {
                    if(!ready.Ready(i)){io.Retain(waiting++,ids[i]);continue;}
                    const uint32_t output=issued++%2U;
                    io.Acquire(output);io.Load(slots[i]);io.Output(output,begin+ids[i]);io.Record(output);
                }
            }
            io.SwapPending();remaining=waiting;
        }
        first=end;
    }
}
}
