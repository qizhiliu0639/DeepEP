// Stable per-target expert buckets for one Sender owner. Wire formats stay unchanged.
#pragma once
#include <deep_ep/impls/ep/ubx_ep16/smooth_bf16_wire.h>
namespace deep_ep::ubx_ep16::smooth {
// One full route pass; each emitted entry keeps the original token identity.
template<class Routes,class Tasks>
__aicore__ inline bool CollectDirectTasks(const Routes& routes,uint32_t bs,uint32_t source,
    uint32_t owner,const Tasks& tasks,uint32_t capacity,uint32_t& count) {
    count=0U;
    for(uint32_t token=0U;token<bs;++token)for(uint32_t k=0U;k<8U;++k) {
        const uint32_t e=routes.GetValue(token*8U+k);
        if(e>=384U)continue;
        const uint32_t target=e/24U;
        if(e-target*24U!=owner || zero::TwoHop(source,target))continue;
        if(count==capacity)return false;
        tasks.SetValue(count++,token*384U+e);
    }
    return true;
}
// Input is already in token/k order. Stable scatter preserves that order in
// each expert bucket, so q remains the original expert/source/token ordinal.
template<class Tasks,class Grouped,class Offsets,class Cursors>
__aicore__ inline void BucketExpertTasks(const Tasks& tasks,uint32_t count,
    const Grouped& grouped,const Offsets& offsets,const Cursors& cursors) {
    for(uint32_t i=0U;i<=16U;++i)offsets.SetValue(i,0U);
    for(uint32_t i=0U;i<count;++i) {
        const uint32_t target=(tasks.GetValue(i)%384U)/24U;
        offsets.SetValue(target+1U,offsets.GetValue(target+1U)+1U);
    }
    for(uint32_t i=1U;i<=16U;++i)offsets.SetValue(i,offsets.GetValue(i)+offsets.GetValue(i-1U));
    for(uint32_t i=0U;i<16U;++i)cursors.SetValue(i,offsets.GetValue(i));
    for(uint32_t i=0U;i<count;++i) {
        const uint32_t task=tasks.GetValue(i),target=(task%384U)/24U;
        const uint32_t out=cursors.GetValue(target);
        grouped.SetValue(out,task);cursors.SetValue(target,out+1U);
    }
}
}
