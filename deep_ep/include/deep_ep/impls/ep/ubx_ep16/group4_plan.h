// Pure Host/device group plan. Lowest valid k elects a rank that owns a row.
#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define EP_GROUP4_INLINE __aicore__ inline
#else
#define EP_GROUP4_INLINE inline
#endif
namespace deep_ep::ubx_ep16::group4 {
constexpr uint32_t kSignature=0x47525034U;
struct Plan {uint32_t masks=0U,lanes=0U;};
EP_GROUP4_INLINE constexpr uint32_t Mask(Plan p,uint32_t group){return (p.masks>>(group*8U))&255U;}
EP_GROUP4_INLINE constexpr uint32_t Lane(Plan p,uint32_t group){return (p.lanes>>(group*2U))&3U;}
EP_GROUP4_INLINE constexpr uint32_t First(uint32_t mask){
    for(uint32_t k=0U;k<8U;++k)if(mask&(1U<<k))return k;
    return 8U;
}
EP_GROUP4_INLINE constexpr uint32_t Count(uint32_t mask){
    uint32_t n=0U;for(uint32_t k=0U;k<8U;++k)n+=(mask>>k)&1U;return n;
}
EP_GROUP4_INLINE Plan Build(const uint32_t (&experts)[8]){
    Plan p;
    for(uint32_t k=0U;k<8U;++k){
        const uint32_t e=experts[k];if(e>=384U)continue;
        const uint32_t rank=e/24U,group=rank/4U;
        if(Mask(p,group)==0U)p.lanes|=(rank&3U)<<(group*2U);
        p.masks|=(1U<<k)<<(group*8U);
    }
    return p;
}
EP_GROUP4_INLINE constexpr bool Reduce(uint32_t source,uint32_t group,uint32_t mask){
    return group!=source/4U && Count(mask)>=2U;
}
// Local staging can be read by a different elected reducer on a later route.
// All four possible old readers must retire before this producer reuses it.
EP_GROUP4_INLINE constexpr uint32_t StageReaders(uint32_t owner){return 15U<<((owner/4U)*4U);}
struct SourcePlan {uint32_t raw=0U,partials=0U,valid=0U,masks=0U,expected=0U;};
EP_GROUP4_INLINE SourcePlan BuildSource(const uint32_t (&experts)[8],uint32_t source){
    const auto p=Build(experts);SourcePlan out;out.masks=p.masks;
    for(uint32_t g=0U;g<4U;++g){
        const uint32_t mask=Mask(p,g);out.valid|=mask;
        if(Reduce(source,g,mask))out.partials|=1U<<g;else out.raw|=mask;
    }
    out.expected=Count(out.raw)+Count(out.partials);return out;
}
} // namespace deep_ep::ubx_ep16::group4
#undef EP_GROUP4_INLINE
