#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16 {
// Eight 4 KiB payload slots, two worst-case 1024-task pending lists, flag scratch.
struct CompactReceiverUbLayout {
    static constexpr uint32_t payload=0U,pending=32768U,nextPending=36864U;
    static constexpr uint32_t flags=40960U,mask=43008U,flagWords=43072U,flagMask=43328U;
    static constexpr uint32_t control=43520U,body=44544U,ready=44800U;
    static constexpr uint32_t bytes=65536U,maxTasks=1024U;
};
static_assert(CompactReceiverUbLayout::pending+1024U*4U<=CompactReceiverUbLayout::nextPending);
static_assert(CompactReceiverUbLayout::nextPending+1024U*4U<=CompactReceiverUbLayout::flags);
static_assert(CompactReceiverUbLayout::flags+8U*256U<=CompactReceiverUbLayout::mask);
static_assert(CompactReceiverUbLayout::ready+32U<=CompactReceiverUbLayout::bytes);
struct CompactReceiverSegments {
    uint32_t ends[12]{},bases[12]{};
    uint32_t tasks=0U,firstExpert=0U;
    __aicore__ inline void Append(uint32_t index,uint32_t count,uint32_t inclusive) {
        bases[index]=inclusive-count;tasks+=count;ends[index]=tasks;
    }
    __aicore__ inline void Resolve(uint32_t task,uint32_t& expert,uint32_t& ordinal,uint32_t& row) const {
        uint32_t index=0U;
        while(index<11U && task>=ends[index]) ++index;
        ordinal=task-(index?ends[index-1U]:0U);
        expert=firstExpert+index;row=bases[index]+ordinal;
    }
};
// IO provides drained control reads/writes and body-before-ready publication.
// Each expert owner publishes its total before waiting on any earlier expert.
template<class IO>
__aicore__ inline void PrepareCompactExpert(IO& io,uint32_t expert,uint32_t capacity) {
    uint32_t counts[16],total=0U;
    for(uint32_t source=0U;source<16U;++source) {
        counts[source]=io.Count(source,expert);total+=counts[source];
    }
    EP_DEVICE_ASSERT(total<=capacity);
    io.PublishTotal(expert,total);
    uint32_t base=0U;
    for(uint32_t e=0U;e<expert;++e) base+=io.Total(e);
    EP_DEVICE_ASSERT(base+total<=capacity);
    uint32_t prefix[16];
    for(uint32_t source=0U;source<16U;++source) {base+=counts[source];prefix[source]=base;}
    io.PublishPrefix(expert,prefix);
    if(expert%8U==0U) {
        uint32_t totals[8];
        for(uint32_t i=0U;i<8U;++i) totals[i]=io.Total(expert+i);
        io.PublishOutputTotals(expert,totals);
    }
}
// No route or per-task directory: only twelve cumulative boundaries.
template<class IO>
__aicore__ inline CompactReceiverSegments PrepareCompactSegments(IO& io,uint32_t source,
    uint32_t half,uint32_t capacity,uint32_t maxTasks) {
    CompactReceiverSegments segments;segments.firstExpert=half*12U;
    for(uint32_t index=0U;index<12U;++index) {
        const uint32_t expert=segments.firstExpert+index;
        uint32_t inclusive=0U,previous=0U;
        io.Prefix(expert,source,inclusive,previous);
        const uint32_t count=io.CountBody(source,expert);
        EP_DEVICE_ASSERT(inclusive>=count && inclusive<=capacity);
        EP_DEVICE_ASSERT(source==0U || inclusive-previous==count);
        segments.Append(index,count,inclusive);
    }
    EP_DEVICE_ASSERT(segments.tasks<=maxTasks);
    return segments;
}
// Actual scheduler, shared by production and CPU deferred-IO tests.
template<class IO>
__aicore__ inline void CopyCompactReceiverPayloads(IO& io,const CompactReceiverSegments& segments) {
    io.InitPending(segments.tasks);
    uint32_t remaining=segments.tasks,issued=0U;
    while(remaining) {
        uint32_t waiting=0U;
        for(uint32_t batch=0U;batch<remaining;batch+=8U) {
            const uint32_t count=remaining-batch<8U?remaining-batch:8U;
            uint32_t tasks[8],experts[8],ordinals[8],rows[8];
            for(uint32_t i=0U;i<count;++i) {
                tasks[i]=io.Pending(batch+i);
                segments.Resolve(tasks[i],experts[i],ordinals[i],rows[i]);
            }
            const uint64_t flags=io.Check(experts,ordinals,count);
            for(uint32_t i=0U;i<count;++i) {
                if(((flags>>(8U*i))&255U)!=255U) {io.Retain(waiting++,tasks[i]);continue;}
                const uint32_t slot=issued%8U;
                io.Acquire(slot);io.LoadTask(experts[i],ordinals[i],slot);io.WaitLoad(slot);
                io.OutputRow(slot,rows[i]);io.Record(slot);++issued;
            }
        }
        io.SwapPending();remaining=waiting;
    }
}
}
