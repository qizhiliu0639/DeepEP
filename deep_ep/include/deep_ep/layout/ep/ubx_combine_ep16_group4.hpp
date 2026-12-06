#pragma once
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <deep_ep/impls/ep/ubx_ep16/group4_plan.h>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define EP_GROUP4_LAYOUT_INLINE __aicore__ inline
#else
#define EP_GROUP4_LAYOUT_INLINE inline
#endif
#ifndef DEEPEP_UBX_EP16_GROUP4_OPT_MASK
#define DEEPEP_UBX_EP16_GROUP4_OPT_MASK 0
#endif
namespace deep_ep::ubx_combine_ep16::group4 {
constexpr uint32_t kOptMask=DEEPEP_UBX_EP16_GROUP4_OPT_MASK;
static_assert(kOptMask<=7U);
constexpr bool kDeepSend=(kOptMask&1U)!=0U,kCachedFinal=(kOptMask&2U)!=0U,kPullStages=(kOptMask&4U)!=0U;
constexpr uint32_t kSendInput=32768U,kSendWire=77824U;
namespace plan=deep_ep::ubx_ep16::group4;
constexpr uint32_t kSend=24U,kReduce=16U,kFinal=16U;
constexpr uint64_t kStateBase=direct::kControlBase+65536U;
constexpr uint64_t kInboxBase=(768ULL<<20U);
constexpr uint64_t kPartialBase=(896ULL<<20U),kReadyBase=(912ULL<<20U);
struct Bank {
    uint64_t window;
    EP_GROUP4_LAYOUT_INLINE explicit Bank(uint32_t generation):window(uint64_t(generation&1U)*ubx::kWindowBytes){}
    EP_GROUP4_LAYOUT_INLINE uint64_t Inbox(uint32_t source,uint32_t t,uint32_t k)const{
        return window+kInboxBase+((uint64_t(source)*kMaxBs+t)*8U+k)*kRawWireBytes;
    }
    EP_GROUP4_LAYOUT_INLINE uint64_t Raw(uint32_t t,uint32_t k)const{return window+direct::kDataBase+(uint64_t(t)*8U+k)*kRawWireBytes;}
    EP_GROUP4_LAYOUT_INLINE uint64_t Partial(uint32_t t,uint32_t group)const{return window+kPartialBase+(uint64_t(t)*4U+group)*kRawWireBytes;}
    EP_GROUP4_LAYOUT_INLINE uint64_t Ready(uint32_t source,uint32_t t,uint32_t k)const{
        return window+kReadyBase+((uint64_t(source)*kMaxBs+t)*8U+k)*512U;
    }
    EP_GROUP4_LAYOUT_INLINE uint64_t Credit(uint32_t rank)const{return window+kPartialBase+uint64_t(kMaxBs)*4U*kRawWireBytes+uint64_t(rank)*32U;}
};
struct L {
    static constexpr uint32_t metadata=0U,pending=32768U,acc=49152U,cast=63488U,product=77824U;
    static constexpr uint32_t input=92160U,wire=107520U,flags=122880U,sum=129024U;
    static constexpr uint32_t work=129536U,zero=133632U,credit=137728U,mask=138240U;
    static constexpr uint32_t output=138752U,routes=145920U,weights=150016U,scratch=154112U,stamp=154624U,bytes=154656U;
};
static_assert(L::bytes<=192U*1024U);
// Sender never uses reducer accumulators, pending tasks or receive flag samples.
static_assert(direct::kMaxRowsPerSender*32U<=kSendInput);
static_assert(kSendInput+6U*direct::kInputStride<=kSendWire);
static_assert(kSendWire+6U*kRawWireBytes<=L::credit);
static_assert(L::metadata+1024U*32U<=L::pending && L::pending+1024U*16U<=L::acc);
static_assert(L::acc+kHidden*4U<=L::cast && L::cast+kHidden*4U<=L::product);
static_assert(L::product+kHidden*4U<=L::input && L::input+2U*direct::kInputStride<=L::wire);
static_assert(L::wire+2U*kRawWireBytes<=L::flags && L::flags+1536U*4U<=L::sum);
static_assert(L::work+4096U<=L::zero && L::zero+3840U<=L::credit);
static_assert(L::credit+512U<=L::mask && L::mask+128U<=L::output);
static_assert(L::output+kRawDataBytes<=L::routes && L::routes+kMaxBs*32U<=L::weights);
static_assert(L::weights+kMaxBs*32U<=L::scratch && L::scratch+512U<=L::stamp);
static_assert(kInboxBase+uint64_t(16U)*kMaxBs*8U*kRawWireBytes<=kPartialBase);
static_assert(kPartialBase+uint64_t(kMaxBs)*4U*kRawWireBytes+512U<kReadyBase);
static_assert(kReadyBase+uint64_t(16U)*kMaxBs*8U*512U<ubx::kWindowBytes);
static_assert(4U*direct::kInputStride<=L::pending);
static_assert(kStateBase+56U*512U<kCombineStateBase);
static_assert(CombineBankLayout(0U).end<kInboxBase);
} // namespace deep_ep::ubx_combine_ep16::group4

#undef EP_GROUP4_LAYOUT_INLINE
