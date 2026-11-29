// Copyright (c) 2026, Lu Lu
// Parameterized route comparisons for sender/relay/dense receiver plans. Uses
// DeepEP's asc SIMD layer; CPU reference implements the identical hit contract.
#pragma once
#include <deep_ep/impls/ep/ubx/device_io.hpp>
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
} // namespace deep_ep::ubx::planning
