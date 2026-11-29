// Copyright (c) 2026, Lu Lu
// Shared sender/relay packet shape adapted from TileXR vector_packet_shape.h.
// Prefix-max tracks the last miss across register boundaries; run parity
// determines packet heads, and lookahead supplies the second-token tail.
#pragma once
#include <deep_ep/impls/ep/ubx/planning/register_scan.hpp>
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
#define DEEPEP_UBX_SHAPE_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_SHAPE_INLINE inline
#endif
namespace deep_ep::ubx::planning {
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
template<uint32_t MaxTokens>
__simd_vf__ inline void PacketShapeVector(__ubuf__ uint32_t* hits,uint32_t bs,
    __ubuf__ uint32_t* first,__ubuf__ uint32_t* lengths,__ubuf__ uint32_t* tails) {
    namespace R=AscendC::MicroAPI;
    R::RegTensor<uint32_t> lane,wrap,zero,one,carry;
    R::RegTensor<int32_t> signedLane;
    R::Arange(signedLane,0);
    lane=reinterpret_cast<R::RegTensor<uint32_t>&>(signedLane);
    auto all=R::CreateMask<uint32_t>();
    R::Duplicate(wrap,63);R::Duplicate(zero,0);R::Duplicate(one,1);R::Duplicate(carry,0);
    for(uint32_t block=0;block<bs;block+=64) {
        R::RegTensor<uint32_t> hit,token,prefix,head,extra,index,nextHit,nextBlock,tail,value;
        R::MaskReg active,miss,hasNext,nextMiss,selected;
        R::Adds(token,lane,block+1,all);
        R::Compares<uint32_t,AscendC::CMPMODE::LE>(active,token,bs,all);
        R::DataCopy(hit,hits+block);
        R::Select(hit,hit,zero,active);
        R::Compares<uint32_t,AscendC::CMPMODE::EQ>(miss,hit,0,all);
        if constexpr(MaxTokens==2) {
            R::Select(prefix,token,carry,miss);
            register_scan::Scan<1>::Run(prefix,lane,wrap,zero,all);
            R::Gather(carry,prefix,wrap);
            R::Sub(head,token,prefix,all);R::And(head,head,one,all);
            R::Adds(index,lane,1,all);R::And(index,index,wrap,all);
            R::Gather(nextHit,hit,index);
            if(block+64<bs) {
                R::DataCopy(nextBlock,hits+block+64);
                R::Gather(nextBlock,nextBlock,zero);
            } else R::Duplicate(nextBlock,0U);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(hasNext,lane,63,all);
            R::Select(nextHit,nextHit,nextBlock,hasNext);
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(nextMiss,nextHit,0,all);
            R::Select(extra,zero,head,nextMiss);
        } else {head=hit;extra=zero;}
        R::Adds(token,lane,block,all);
        R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,hit,1,all);
        R::Add(tail,token,extra,all);
        R::Duplicate(value,UINT32_MAX);R::Select(tail,tail,value,selected);
        R::DataCopy(tails+block,tail,all);
        R::Select(value,token,value,selected);
        R::DataCopy(first+block,value,all);
        R::Add(value,head,extra,all);
        R::DataCopy(lengths+block,value,all);
    }
}
#endif
// hits must be normalized 0/1, stable throughout this call, and padded with
// accessible storage to 64 lanes. Output arrays have the same padded capacity.
// First/count are compact packet records; tails remains token-indexed and is
// UINT32_MAX for misses. All participating send/relay workers use this shape.
template<uint32_t MaxTokens,class Pointer>
DEEPEP_UBX_SHAPE_INLINE uint32_t BuildPacketShapes(Pointer hits,uint32_t bs,
    Pointer first,Pointer lengths,Pointer tails) {
    static_assert(MaxTokens==1 || MaxTokens==2);
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
    asc_sync_notify(PIPE_S,PIPE_V,EVENT_ID6);asc_sync_wait(PIPE_S,PIPE_V,EVENT_ID6);
    PacketShapeVector<MaxTokens>(hits,bs,first,lengths,tails);
    asc_sync_notify(PIPE_V,PIPE_S,EVENT_ID6);asc_sync_wait(PIPE_V,PIPE_S,EVENT_ID6);
#else
    uint32_t carry=0;
    for(uint32_t block=0;block<bs;block+=64) {
        uint32_t prefix[64];
        for(uint32_t i=0;i<64;++i)prefix[i]=block+i>=bs || !hits[block+i]?block+i+1:carry;
        register_scan::Reference(prefix,64);carry=prefix[63];
        for(uint32_t i=0;i<64 && block+i<bs;++i) {
            const uint32_t token=block+i;
            const uint32_t head=MaxTokens==1?hits[token]:((token+1-prefix[i])&1);
            const uint32_t extra=MaxTokens==2 && head && token+1<bs && hits[token+1];
            first[token]=hits[token]?token:UINT32_MAX;
            lengths[token]=head+extra;
            tails[token]=hits[token]?token+extra:UINT32_MAX;
        }
    }
#endif
    uint32_t count=0;
    for(uint32_t token=0;token<bs;++token)if(lengths[token]) {
        first[count]=first[token];lengths[count]=lengths[token];++count;
    }
    return count;
}
} // namespace deep_ep::ubx::planning
#undef DEEPEP_UBX_SHAPE_INLINE
