// Isolated group4_fast state and packet banks; Pair/Direct ranges remain disjoint.
#pragma once
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define UBX_GROUP4_LAYOUT_INLINE __aicore__ inline
#else
#define UBX_GROUP4_LAYOUT_INLINE inline
#endif
#ifndef DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK
#define DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK 0
#endif
#ifndef DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE
#define DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE 0
#endif
#ifndef DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS
#define DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS 2
#endif
namespace deep_ep::ubx_combine_ep16::group4_fast {
constexpr bool kTightProbe=DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE!=0;
constexpr uint32_t kOutputSlots=DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS;
static_assert(DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE==0 || DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE==1);
static_assert(kOutputSlots==2U || kOutputSlots==4U || kOutputSlots==6U,"Group4 output slots must be2/4/6");
struct FlagSpan{uint32_t low,count;};
UBX_GROUP4_LAYOUT_INLINE constexpr FlagSpan TightSpan(uint32_t mask){
    mask&=255U;if(!mask)return {0U,0U};
    uint32_t low=0U,high=7U;
    while((mask&(1U<<low))==0U)++low;
    while((mask&(1U<<high))==0U)--high;
    return {low,high-low+1U};
}

constexpr uint32_t kPlanMask=DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK;
static_assert(kPlanMask<=3U,"Group4Fast planning mask must be0..3");
namespace plan=deep_ep::ubx_ep16::group4_fast;
constexpr uint32_t kMaxBs=plan::kMaxBs;
constexpr uint32_t kMaxLocalRows=16U*kMaxBs*8U;
constexpr uint32_t kSendCores=28U,kRecvCores=28U,kTaskSlots=plan::kTaskSlots,kMetadataBatch=kMaxBs==128U?1024U:128U;
UBX_GROUP4_LAYOUT_INLINE constexpr uint32_t Align32(uint32_t n){return (n+31U)&~31U;}
// Large native-Combine uses8B records (16-bit row/next plus22-bit route).
// At most12*BS Clos singleton records or ceil(maxRows/20) FM records.
constexpr uint32_t kSendRecordBytes=kMaxBs==128U?12U:8U;
constexpr uint32_t kFmRecordBound=(kMaxLocalRows+19U)/20U;
constexpr uint32_t kClosRecordBound=12U*kMaxBs;
constexpr uint32_t kSendRecordCapacity=Align32((kFmRecordBound>kClosRecordBound?kFmRecordBound:kClosRecordBound)*kSendRecordBytes);
constexpr uint32_t kSendShift=kMaxBs==128U?0U:(kSendRecordCapacity>direct::SendLayout::input?kSendRecordCapacity-direct::SendLayout::input:0U);
constexpr uint32_t kPacketBytes=direct::kPacketBytes,kInputStride=direct::kInputStride,kLanes=6U;
constexpr uint32_t kFlagBlocks=8U*15U,kFlagWords=kFlagBlocks*8U,kNoRow=UINT32_MAX;
constexpr uint64_t kStateBase=(kMaxBs==128U?720ULL:1280ULL)<<20U,kDataBase=(kMaxBs==128U?768ULL:1536ULL)<<20U;
struct Bank {
    uint64_t raw,member,credit;uint32_t localRank;
    UBX_GROUP4_LAYOUT_INLINE constexpr explicit Bank(uint32_t generation,uint32_t rank=0U)
        :raw(uint64_t(generation&1U)*ubx::kWindowBytes+kDataBase),
         member(raw+uint64_t(kMaxBs)*kTopK*kPacketBytes),
         credit(member+uint64_t(12U)*kMaxBs*kTopK*kPacketBytes),localRank(rank){}
    UBX_GROUP4_LAYOUT_INLINE constexpr uint64_t Raw(uint32_t t,uint32_t k)const {
        return raw+(uint64_t(t)*8U+k)*kPacketBytes;
    }
    UBX_GROUP4_LAYOUT_INLINE constexpr uint64_t Member(uint32_t s,uint32_t t,uint32_t k)const {
        return member+((uint64_t(plan::RemoteIndex(s,localRank))*kMaxBs+t)*8U+k)*kPacketBytes;
    }
    UBX_GROUP4_LAYOUT_INLINE constexpr uint64_t BankReady(uint32_t rank)const {return credit+uint64_t(rank)*32U;}
};
struct RecvLayout {
    static constexpr uint32_t rows=0U,owners=kTaskSlots*32U;
    static constexpr uint32_t words=kMaxBs==128U?2048U:Align32(owners+kTaskSlots*4U);
    static constexpr uint32_t metadata=kMaxBs==128U?2304U:Align32(words+kTaskSlots*4U);
    static constexpr uint32_t plans=metadata+kMetadataBatch*32U,weights=plans+kMaxBs*4U;
    static constexpr uint32_t ownerWeights=weights+kMaxBs*32U,pending=Align32(ownerWeights+kTaskSlots*32U);
    static constexpr uint32_t flags=kMaxBs==128U?41728U:Align32(pending+kTaskSlots*4U);
    static constexpr uint32_t sum=flags+3840U+(kTightProbe?256U:0U),work=sum+256U,zero=work+2048U;
    static constexpr uint32_t acc=zero+4096U,cast=acc+14336U,product=cast+14336U,input=product+14336U;
    static constexpr uint32_t output=input+kLanes*kInputStride;
    static constexpr uint32_t bf16=output+kOutputSlots*kPacketBytes,scratch=bf16+kInputStride,bytes=scratch+512U;
};
constexpr uint32_t kSendUbBytes=kSendShift+direct::SendLayout::bytes;
constexpr uint32_t kBankStamp=kSendUbBytes>RecvLayout::bytes?kSendUbBytes:RecvLayout::bytes;
constexpr uint32_t kUbBytes=kBankStamp+32U;
static_assert((12U*kMaxBs+kRecvCores-1U)/kRecvCores<=kTaskSlots);
static_assert(kTaskSlots*32U<=RecvLayout::owners);
static_assert(RecvLayout::metadata+kMetadataBatch*32U<=RecvLayout::plans);
static_assert(RecvLayout::weights+kMaxBs*32U<=RecvLayout::ownerWeights);
static_assert(RecvLayout::zero+kFlagWords*4U<=RecvLayout::acc);
static_assert(RecvLayout::flags+kFlagWords*4U+(kTightProbe?256U:0U)<=RecvLayout::sum);
static_assert(kUbBytes<=192U*1024U);
static_assert(direct::Bank(0U).credit+512U<=kStateBase);
static_assert(640ULL*1024U*1024U+9ULL*128U*kTopK*kPacketBytes+512U<=kStateBase,"plane8 disjoint");
static_assert(kStateBase+56U*512U<=kDataBase);
static_assert(ubx_ep16::ZeroBankLayout(kMaxBs,0U).end<=kStateBase,"Admitted Dispatch bank remains below private Group4 state");
static_assert(kSendShift+direct::SendLayout::input>=kSendRecordCapacity || kMaxBs==128U,"Compact records do not overlap shifted input");
static_assert(kMaxLocalRows<=65536U,"Large compact sender row index is16-bit");
static_assert(Bank(0U).credit+512U<ubx::kWindowBytes);
UBX_GROUP4_LAYOUT_INLINE constexpr uint64_t State(uint32_t core){return kStateBase+uint64_t(core)*512U;}
UBX_GROUP4_LAYOUT_INLINE constexpr uint32_t SourceRank(uint32_t index,uint32_t local) {
    return plan::RemoteSource(index,local);
}
} // namespace deep_ep::ubx_combine_ep16::group4_fast
#undef UBX_GROUP4_LAYOUT_INLINE
