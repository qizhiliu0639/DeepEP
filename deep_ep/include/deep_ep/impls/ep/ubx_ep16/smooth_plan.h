// Smooth task identity is independent of packet arrival and quantization mode.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
namespace deep_ep::ubx_ep16::smooth {
struct TokenPlan {
    uint32_t expert[8]={},descriptor[8]={};
    uint8_t validMask=0U,relayMask=0U;
};
template<class Routes,class Counts>
__aicore__ inline bool PlanToken(const Routes& routes,const Counts& seen,
    uint32_t bs,uint32_t source,uint32_t token,TokenPlan& out) {
    out=TokenPlan{};
    for(uint32_t k=0U;k<8U;++k) {
        const uint32_t expert=routes.GetValue(token*8U+k);
        if(expert>=384U) continue;
        for(uint32_t j=0U;j<k;++j)
            if((out.validMask&(1U<<j)) && out.expert[j]==expert) return false;
        const uint32_t q=seen.GetValue(expert);
        if(q>=bs) return false;
        seen.SetValue(expert,q+1U);
        out.expert[k]=expert;
        out.descriptor[k]=zero::Descriptor(bs,expert/24U,expert%24U,source,q);
        out.validMask|=uint8_t(1U<<k);
        if(zero::TwoHop(source,expert/24U)) out.relayMask|=uint8_t(1U<<k);
    }
    return true;
}
__aicore__ constexpr uint32_t MirrorIndex(bool shared,uint32_t token,uint32_t k) {
    return shared?token:token*8U+k;
}
// Zero unused words as well: a reused source slot must not inherit an old header.
__aicore__ inline void MakeHeader(const TokenPlan& plan,bool shared,uint32_t k,uint32_t* header) {
    for(uint32_t word=0U;word<9U;++word) header[word]=0U;
    if(shared) {
        for(uint32_t i=0U;i<8U;++i)
            if(plan.relayMask&(1U<<i)) header[1U+header[0]++]=plan.descriptor[i];
    } else if(plan.relayMask&(1U<<k)) {
        header[0]=1U;header[1]=plan.descriptor[k];
    }
}
}
