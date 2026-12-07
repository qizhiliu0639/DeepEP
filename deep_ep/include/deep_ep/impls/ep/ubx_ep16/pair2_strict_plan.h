#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define UBX_PAIR2_INLINE __aicore__ inline
#else
#define UBX_PAIR2_INLINE inline
#endif
namespace deep_ep::ubx_ep16::pair2_strict {
constexpr uint32_t kNoSlot=8U,kEgresses=6U,kMaxBs=128U;
UBX_PAIR2_INLINE constexpr bool SameGroup(uint32_t a,uint32_t b){return a/4U==b/4U;}
UBX_PAIR2_INLINE constexpr bool SamePlane(uint32_t a,uint32_t b){return ((a^b)&2U)==0U;}
UBX_PAIR2_INLINE constexpr bool ValidEgress(uint32_t source,uint32_t reducer){
    return source<16U && reducer<16U && !SameGroup(source,reducer) && SamePlane(source,reducer);
}
// All index functions require ValidEgress. Source-side output columns and
// reducer-side input rows are distinct coordinate systems.
UBX_PAIR2_INLINE constexpr uint32_t SourceIndex(uint32_t source,uint32_t reducer){
    return ((source/4U<reducer/4U?source/4U:source/4U-1U)<<1U)|(source&1U);
}
UBX_PAIR2_INLINE constexpr uint32_t TaskSource(uint32_t index,uint32_t reducer){
    return ((index/2U<reducer/4U?index/2U:index/2U+1U)<<2U)|(reducer&2U)|(index&1U);
}
UBX_PAIR2_INLINE constexpr uint32_t EgressRank(uint32_t index,uint32_t source){return TaskSource(index,source);}
UBX_PAIR2_INLINE constexpr uint32_t EgressIndex(uint32_t reducer,uint32_t source){return SourceIndex(reducer,source);}
UBX_PAIR2_INLINE uint32_t Count(uint32_t mask){
    mask&=255U;mask-=(mask>>1U)&0x55U;mask=(mask&0x33U)+((mask>>2U)&0x33U);return (mask+(mask>>4U))&15U;
}
UBX_PAIR2_INLINE uint32_t Anchor(uint32_t mask){
    for(uint32_t k=0;k<8U;++k)if(mask&(1U<<k))return k;
    return kNoSlot;
}
struct PairPlan {
    uint32_t mask=0U,fm_mask=0U;
    UBX_PAIR2_INLINE uint32_t LocalMask()const{return mask&~fm_mask;}
    UBX_PAIR2_INLINE bool Merge()const{return fm_mask && (mask&(mask-1U));}
    UBX_PAIR2_INLINE bool ForwardRaw()const{return fm_mask && !(mask&(mask-1U));}
    UBX_PAIR2_INLINE uint32_t AnchorSlot()const{return Anchor(mask);}
    UBX_PAIR2_INLINE uint32_t Word()const{return mask|(fm_mask<<8U);}
};
struct TokenPlan {
    uint32_t valid_mask=0U,expected_mask=0U,partial_mask=0U;
    PairPlan pairs[kEgresses];
};
// Values >=384 are invalid; source is an admitted rank0..15. No route/weight
// input is retained by reference. Repeated ranks with distinct experts are valid.
UBX_PAIR2_INLINE TokenPlan BuildTokenPlan(uint32_t source,const uint32_t* experts){
    TokenPlan p;
    for(uint32_t k=0;k<8U;++k){
        if(experts[k]>=384U)continue;
        const uint32_t rank=experts[k]/24U,bit=1U<<k;
        p.valid_mask|=bit;
        if(SameGroup(source,rank))continue;
        const bool localPlane=SamePlane(source,rank);
        const uint32_t reducer=localPlane?rank:rank^2U;
        auto& pair=p.pairs[EgressIndex(reducer,source)];
        pair.mask|=bit;if(!localPlane)pair.fm_mask|=bit;
    }
    p.expected_mask=p.valid_mask;
    for(uint32_t i=0;i<kEgresses;++i){
        const auto& pair=p.pairs[i];
        if(pair.Merge()){
            const uint32_t anchor=1U<<pair.AnchorSlot();
            p.expected_mask=(p.expected_mask&~pair.mask)|anchor;p.partial_mask|=anchor;
        }
    }
    return p;
}
UBX_PAIR2_INLINE uint32_t SourceWord(const TokenPlan& plan){return plan.expected_mask|(plan.partial_mask<<8U);}
// This word is identical for both members of a fixed rank^2 pair. Same-group
// rows stay direct; no local owner row or owner-weight DMA is required.
UBX_PAIR2_INLINE uint32_t RowWord(uint32_t source,uint32_t local,const TokenPlan& plan){
    if(SameGroup(source,local))return 0U;
    const uint32_t reducer=SamePlane(source,local)?local:local^2U;
    return plan.pairs[EgressIndex(reducer,source)].Word();
}
struct ControlLayout {
    static constexpr uint32_t version=1U,mode=2U,bytes=512U,tokens=8U;
    static constexpr uint32_t header=0U,masks=32U,weights=64U,padding=320U,flags=480U;
    static constexpr uint32_t blocks=kMaxBs/tokens,totalBytes=kEgresses*blocks*bytes;
    UBX_PAIR2_INLINE static constexpr uint64_t Frame(uint32_t sourceIndex,uint32_t token){
        return (uint64_t(sourceIndex)*blocks+token/tokens)*bytes;
    }
    UBX_PAIR2_INLINE static constexpr uint32_t Mask(uint32_t token){return masks+(token%tokens)*4U;}
    UBX_PAIR2_INLINE static constexpr uint32_t Weight(uint32_t token){return weights+(token%tokens)*32U;}
};
static_assert(ControlLayout::weights+8U*32U==ControlLayout::padding);
static_assert(ControlLayout::padding<=ControlLayout::flags);
static_assert(ControlLayout::flags+8U*4U==ControlLayout::bytes);
static_assert(ControlLayout::totalBytes==48U*1024U);
} // namespace deep_ep::ubx_ep16::pair2_strict
#undef UBX_PAIR2_INLINE
