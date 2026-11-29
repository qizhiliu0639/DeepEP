// Copyright (c) 2026, Lu Lu
// Parameterized route comparisons for sender/relay/dense receiver plans. Uses
// DeepEP's asc SIMD layer; CPU reference implements the identical hit contract.
#pragma once
#include <deep_ep/impls/ep/ubx/device_io.hpp>
#include <deep_ep/impls/ep/ubx/planning/register_scan.hpp>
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
// EP32 inclusive prefix in expert-major/source-major order. Carry the last
// source total into the next expert, matching the product send_counts contract.
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
__simd_vf__ inline void InclusivePrefix32Vector(__ubuf__ uint32_t* counts,uint32_t experts) {
    namespace R=AscendC::Reg;
    R::RegTensor<int32_t> signedLane;R::Arange(signedLane,0);
    auto& lane=reinterpret_cast<R::RegTensor<uint32_t>&>(signedLane);
    R::RegTensor<uint32_t> values,wrap,zero,carry,last;
    auto all=R::CreateMask<uint32_t>();
    R::Duplicate(wrap,63U);R::Duplicate(zero,0U);
    R::Duplicate(carry,0U);R::Duplicate(last,31U);
    uint32_t n=32;auto active=R::UpdateMask<uint32_t>(n);
    for(uint32_t e=0;e<experts;++e) {
        R::DataCopy(values,counts+e*32U);
        register_scan::Scan<1,true>::Run(values,lane,wrap,zero,all);
        R::Add(values,values,carry,all);
        R::DataCopy(counts+e*32U,values,active);
        R::Gather(carry,values,last);
    }
}
#endif
__aicore__ inline void InclusivePrefix32(__ubuf__ uint32_t* counts,uint32_t experts) {
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
    VectorBegin();InclusivePrefix32Vector(counts,experts);VectorEnd();
#else
    uint32_t sum=0;
    for(uint32_t i=0;i<experts*32U;++i) {sum+=counts[i];counts[i]=sum;}
#endif
}
// Choasp CountSource histogram, with arbitrary TopK and masked register tails.
// Reset the 16-bit histogram each block and accumulate in 32 bits so capacity
// changes cannot silently overflow a bin.
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
__simd_vf__ inline void SourceCountsVector(__ubuf__ uint32_t* output,
    __ubuf__ uint32_t* routes, uint32_t count, uint32_t first, uint32_t experts) {
    namespace R=AscendC::Reg;
    R::RegTensor<uint32_t> ids,local,invalid,counts,block;
    R::RegTensor<uint16_t> histogram,packed16;
    R::RegTensor<uint8_t> packed8;
    R::MaskReg lower,upper,match;
    auto all=R::CreateMask<uint32_t>();
    R::Duplicate(counts,0U);R::Duplicate(invalid,255U);
    for(uint32_t offset=0;offset<count;offset+=64U) {
        uint32_t n=count-offset;if(n>64U)n=64U;
        auto active=R::UpdateMask<uint32_t>(n);
        R::DataCopy(ids,routes+offset);
        R::Compares<uint32_t,AscendC::CMPMODE::GE>(lower,ids,first,active);
        R::Compares<uint32_t,AscendC::CMPMODE::LT>(upper,ids,first+experts,active);
        R::And(match,lower,upper,all);
        R::Adds(local,ids,0U-first,all);
        R::Select(local,local,invalid,match);
        R::Pack(packed16,local);R::Pack(packed8,packed16);
        n=count-offset;if(n>64U)n=64U;
        auto packedMask=R::UpdateMask<uint8_t>(n);
        R::Duplicate(histogram,uint16_t(0));
        R::Histograms<uint8_t,uint16_t,R::HistogramsBinType::BIN0,R::HistogramsType::FREQUENCY>(histogram,packed8,packedMask);
        R::UnPack(block,histogram);R::Add(counts,counts,block,all);
    }
    uint32_t n=experts;auto valid=R::UpdateMask<uint32_t>(n);
    R::DataCopy(output,counts,valid);
}
#endif
__aicore__ inline void SourceCounts(__ubuf__ uint32_t* output,
    __ubuf__ uint32_t* routes, uint32_t count, uint32_t first, uint32_t experts) {
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
    VectorBegin();SourceCountsVector(output,routes,count,first,experts);VectorEnd();
#else
    for(uint32_t e=0;e<experts;++e)output[e]=0;
    for(uint32_t i=0;i<count;++i)
        if(routes[i]>=first && routes[i]<first+experts)++output[routes[i]-first];
#endif
}
} // namespace deep_ep::ubx::planning
