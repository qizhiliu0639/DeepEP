// Isolated pair2_strict state and packet banks; Pair/Direct ranges remain disjoint.
#pragma once
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_plan.h>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define UBX_PAIR2_LAYOUT_INLINE __aicore__ inline
#else
#define UBX_PAIR2_LAYOUT_INLINE inline
#endif
#ifndef DEEPEP_UBX_EP16_PAIR2_STRICT_OUTPUT_SLOTS
#define DEEPEP_UBX_EP16_PAIR2_STRICT_OUTPUT_SLOTS 4
#endif
namespace deep_ep::ubx_combine_ep16::pair2_strict {
constexpr uint32_t kOutputSlots=DEEPEP_UBX_EP16_PAIR2_STRICT_OUTPUT_SLOTS;
static_assert(kOutputSlots==4U || kOutputSlots==6U);
struct FlagSpan{uint32_t low,count;};
UBX_PAIR2_LAYOUT_INLINE constexpr FlagSpan TightSpan(uint32_t mask){
    mask&=255U;if(!mask)return {0U,0U};uint32_t low=0U,high=7U;
    while((mask&(1U<<low))==0U)++low;
    while((mask&(1U<<high))==0U)--high;
    return {low,high-low+1U};
}
namespace plan=deep_ep::ubx_ep16::pair2_strict;
constexpr uint32_t kSendCores=28U,kRecvCores=28U,kTaskSlots=28U,kMetadataBatch=1024U;
constexpr uint32_t kPacketBytes=direct::kPacketBytes,kInputStride=direct::kInputStride,kLanes=6U;
constexpr uint32_t kFlagBlocks=8U*15U,kFlagWords=kFlagBlocks*8U,kNoRow=UINT32_MAX;
constexpr uint64_t kStateBase=960ULL<<20U,kDataBase=1024ULL<<20U;
struct Bank {
    uint64_t raw,member,control,credit;uint32_t localRank;
    UBX_PAIR2_LAYOUT_INLINE constexpr explicit Bank(uint32_t generation,uint32_t rank=0U)
        :raw(uint64_t(generation&1U)*ubx::kWindowBytes+kDataBase),
         member(raw+uint64_t(kMaxBs)*kTopK*kPacketBytes),
         control(member+uint64_t(6U)*kMaxBs*kTopK*kPacketBytes),
         credit(control+plan::ControlLayout::totalBytes),localRank(rank){}
    UBX_PAIR2_LAYOUT_INLINE constexpr uint64_t Raw(uint32_t t,uint32_t k)const {
        return raw+(uint64_t(t)*8U+k)*kPacketBytes;
    }
    UBX_PAIR2_LAYOUT_INLINE constexpr uint64_t Member(uint32_t s,uint32_t t,uint32_t k)const {
        return member+((uint64_t(plan::SourceIndex(s,localRank))*kMaxBs+t)*8U+k)*kPacketBytes;
    }
    UBX_PAIR2_LAYOUT_INLINE constexpr uint64_t Control(uint32_t s,uint32_t token)const {return control+plan::ControlLayout::Frame(plan::SourceIndex(s,localRank),token);}
    UBX_PAIR2_LAYOUT_INLINE constexpr uint64_t BankReady(uint32_t rank)const {return credit+uint64_t(rank)*32U;}
};
struct RecvLayout {
    static constexpr uint32_t rows=0U,owners=1792U,words=2048U,metadata=2304U;
    static constexpr uint32_t plans=35072U,weights=35584U,ownerWeights=39680U,pending=41472U;
    static constexpr uint32_t flags=41728U,sum=45824U,work=46080U,zero=48128U;
    static constexpr uint32_t acc=52224U,cast=66560U,product=80896U,input=95232U;
    static constexpr uint32_t output=input+kLanes*kInputStride;
    static constexpr uint32_t bf16=output+kOutputSlots*kPacketBytes,scratch=bf16+kInputStride,bytes=scratch+512U;
};
constexpr uint32_t kBankStamp=direct::SendLayout::bytes>RecvLayout::bytes?direct::SendLayout::bytes:RecvLayout::bytes;
constexpr uint32_t kControlFrame=kBankStamp+32U;
constexpr uint32_t kControlSample=kControlFrame+512U;
constexpr uint32_t kUbBytes=kControlSample+32U;
static_assert((6U*kMaxBs+kRecvCores-1U)/kRecvCores<=kTaskSlots);
static_assert(kTaskSlots*32U<=RecvLayout::owners);
static_assert(RecvLayout::metadata+kMetadataBatch*32U<=RecvLayout::plans);
static_assert(RecvLayout::weights+kMaxBs*32U<=RecvLayout::ownerWeights);
static_assert(RecvLayout::zero+kFlagWords*4U<=RecvLayout::acc);
static_assert(kUbBytes<=192U*1024U);
static_assert(direct::Bank(0U).credit+512U<=kStateBase);
static_assert(768ULL*1024U*1024U+13ULL*kMaxBs*kTopK*kPacketBytes+512U<=kStateBase,"group4 disjoint");
static_assert(kStateBase+56U*512U<=kDataBase);
static_assert(Bank(0U).credit+512U<ubx::kWindowBytes);
UBX_PAIR2_LAYOUT_INLINE constexpr uint64_t State(uint32_t core){return kStateBase+uint64_t(core)*512U;}
UBX_PAIR2_LAYOUT_INLINE constexpr uint32_t SourceRank(uint32_t index,uint32_t local) {
    return plan::TaskSource(index,local);
}
} // namespace deep_ep::ubx_combine_ep16::pair2_strict
#undef UBX_PAIR2_LAYOUT_INLINE
