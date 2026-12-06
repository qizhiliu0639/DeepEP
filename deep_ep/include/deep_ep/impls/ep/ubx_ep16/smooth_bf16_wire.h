#pragma once
#include <deep_ep/impls/ep/ubx_ep16/smooth_plan.h>
namespace deep_ep::ubx_ep16::smooth {
constexpr uint32_t kBf16PacketBytes=8192U,kBf16Fragments=16U;
constexpr uint32_t kBf16HiddenBytes=7168U,kBf16WeightsPhysical=7616U;
constexpr uint32_t kBf16HeaderPhysical=7680U,kBf16HeaderCompact=7200U;
constexpr uint32_t kBf16PollBytes=1536U; // GatherMask output at768 may contain128 words.
struct Bf16BankLayout : ZeroBankLayout {
    __aicore__ constexpr Bf16BankLayout(uint32_t tokens,uint32_t bank,bool rankDedup)
        :ZeroBankLayout(tokens,bank) {
        mirror=recv+uint64_t(rankDedup?16U:384U)*tokens*(rankDedup?8192U:4096U);
        countRecv=mirror+uint64_t(tokens)*8192U;
        countRelay=countRecv+8192U;end=countRelay+3072U;
    }
    __aicore__ constexpr uint64_t TokenSlot(uint32_t source,uint32_t token) const {
        return recv+(uint64_t(source)*bs+token)*8192U;
    }
};
static_assert(Bf16BankLayout(128U,1U,true).end<2U*ubx::kWindowBytes);
static_assert(Bf16BankLayout(128U,1U,false).end<2U*ubx::kWindowBytes);
__aicore__ inline uint32_t RankMask(const TokenPlan& plan,uint32_t source,bool relay) {
    uint32_t mask=0U;
    for(uint32_t k=0U;k<8U;++k)
        if((plan.validMask&(1U<<k)) && zero::TwoHop(source,plan.expert[k]/24U)==relay)
            mask|=1U<<(plan.expert[k]/24U);
    return mask;
}
__aicore__ inline void DescriptorHeader(const TokenPlan& plan,uint32_t* header) {
    for(uint32_t i=0U;i<9U;++i)header[i]=0U;
    for(uint32_t k=0U;k<8U;++k)
        if(plan.validMask&(1U<<k))header[++header[0]]=plan.descriptor[k];
}
// Expert-major mirror carries global expert IDs, not q/arrival-dependent ordinals.
template<class Routes>
__aicore__ inline bool ExpertHeader(const Routes& routes,uint32_t token,uint32_t* header) {
    for(uint32_t i=0U;i<9U;++i)header[i]=0U;
    for(uint32_t k=0U;k<8U;++k) {
        const uint32_t e=routes.GetValue(token*8U+k);
        if(e>=384U)continue;
        for(uint32_t j=1U;j<=header[0];++j)if(header[j]==e)return false;
        header[++header[0]]=e;
    }
    return true;
}
// Translate a valid stable descriptor into expert-major output row.
template<class Prefix>
__aicore__ inline bool DescriptorRow(const Prefix& prefix,uint32_t bs,uint32_t rank,
    uint32_t source,uint32_t descriptor,uint32_t& row) {
    const uint32_t slot=descriptor>>4U,index=slot/bs,q=slot%bs;
    if((descriptor&15U)!=rank || index>=384U || index%16U!=source)return false;
    const uint32_t prior=index?prefix.GetValue(index-1U):0U;
    const uint32_t end=prefix.GetValue(index);
    if(q>=end-prior)return false;
    row=prior+q;return true;
}
}
