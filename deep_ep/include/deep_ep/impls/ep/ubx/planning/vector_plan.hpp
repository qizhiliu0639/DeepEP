// Copyright (c) 2026, Lu Lu
// Parameterized route comparisons for sender/relay/dense receiver plans. Uses
// DeepEP's asc SIMD layer; CPU reference implements the identical hit contract.
#pragma once
#include <deep_ep/impls/ep/ubx/device_io.hpp>
#include <deep_ep/impls/ep/ubx/planning/tasks.hpp>
namespace deep_ep::ubx::planning {
#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
__simd_vf__ inline void CompareRouteRange(__ubuf__ uint32_t* hits,__ubuf__ uint32_t* routes,
                                          uint32_t count,uint32_t first,uint32_t end) {
    const auto all=asc_create_mask_b32(PAT_ALL);
    for(uint32_t offset=0,remaining=count;offset<count;offset+=64) {
        vector_int32_t ids;vector_uint32_t values;
        asc_loadalign(ids,reinterpret_cast<__ubuf__ int32_t*>(routes+offset));
        const auto active=asc_update_mask_b32(remaining);
        const auto ge=asc_ge_scalar(ids,int32_t(first),active);
        const auto above=asc_ge_scalar(ids,int32_t(end),active);
        asc_duplicate_scalar(values,0U,all);
        asc_duplicate_scalar_merge(values,1U,ge);
        asc_duplicate_scalar_merge(values,0U,above);
        asc_storealign(hits+offset,values,active);
    }
}
#endif
__aicore__ inline void RouteHits(__ubuf__ uint32_t* hits,__ubuf__ uint32_t* routes,
                                uint32_t count,uint32_t first,uint32_t end) {
#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
    VectorBegin();CompareRouteRange(hits,routes,count,first,end);VectorEnd();
#else
    for(uint32_t i=0;i<count;++i)hits[i]=routes[i]>=first && routes[i]<end;
#endif
}
// Complete hit stream is packed before assigning ownership. The source/token
// and destination-offset continuity constraints remain explicit.
template<uint32_t MaxTokens,class Hit,class LandingReader,class Sink>
__aicore__ inline uint32_t PackHitTasks(uint32_t bs,uint64_t stride,const Hit& hit,
                                       const LandingReader& landing,const Sink& sink) {
    uint32_t count=0;SendTask pending{};
    for(uint32_t b=0;b<bs;++b) {
        if(!hit(b))continue;
        const auto target=landing(b);
        if(pending.tokenCount && pending.tokenCount<MaxTokens && pending.peer==target.peer &&
            pending.firstSourceToken+pending.tokenCount==b &&
            pending.destinationOffset+uint64_t(pending.tokenCount)*stride==target.offset)++pending.tokenCount;
        else {if(pending.tokenCount)sink(count++,pending);pending={target.peer,b,1,target.offset};}
    }
    if(pending.tokenCount)sink(count++,pending);
    return count;
}
} // namespace deep_ep::ubx::planning
