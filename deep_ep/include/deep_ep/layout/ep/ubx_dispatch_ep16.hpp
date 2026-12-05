// EP16-only layout; EP32 keeps ubx::BankLayout.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <deep_ep/impls/ep/ubx_ep16/receiver_plan.h>
#include <deep_ep/impls/ep/ubx_ep16/route_sync.h>
namespace deep_ep::ubx_ep16 {
constexpr uint32_t kSenderBegin=0U, kSenderCount=24U, kSenderEnd=24U;
constexpr uint32_t kUpperReceiverBegin=40U, kCores=56U;
__aicore__ constexpr bool IsSender(uint32_t core) { return core>=kSenderBegin && core<kSenderEnd; }
__aicore__ constexpr bool IsReceiver(uint32_t core) { return core>=24U && core<kCores; }
__aicore__ constexpr uint32_t ReceiverSource(uint32_t core) {
    return (core-24U)%16U;
}
__aicore__ constexpr uint32_t ExpertBegin(uint32_t core) { return core<kUpperReceiverBegin?0U:12U; }
constexpr uint32_t kRelayPairedRankBit=2U;
struct Ep16Segment { uint32_t first,count; };
__aicore__ constexpr Ep16Segment Ep16TokenSegment(uint32_t bs,uint32_t worker) {
    const uint32_t each=bs/kSenderCount,extra=bs%kSenderCount;
    return {worker*each+(worker<extra?worker:extra),each+uint32_t(worker<extra)};
}
// Same AB region reads the source; the other region reads its paired rank.
__aicore__ constexpr uint32_t RouteOwner(uint32_t rank,uint32_t source) {
    return ((rank^source)&kRelayPairedRankBit)?source^kRelayPairedRankBit:source;
}
struct BankLayout {
    uint32_t bs;
    uint64_t recv,localRoutes,mirror,plan,descriptor,end;
    __aicore__ constexpr explicit BankLayout(uint32_t tokens,uint32_t bank=0U)
        : bs(tokens),recv(uint64_t(bank)*ubx::kWindowBytes+32768U),
          localRoutes(ubx::Align(recv+uint64_t(24U)*16U*tokens*kLocalSlotBytes)),
          mirror(ubx::Align(localRoutes+16ULL*((tokens*32U+479U)/480U)*512U)),
          plan(ubx::Align(mirror+uint64_t(tokens)*kLocalSlotBytes)),
          descriptor(ubx::Align(plan+kDispatchPlanBytes)),
          end(ubx::Align(descriptor+sizeof(DispatchOutputSegment))) {}
    __aicore__ constexpr uint64_t LocalRoute(uint32_t source) const {
        return localRoutes+uint64_t(source)*((bs*32U+479U)/480U)*512U;
    }
};
static_assert(BankLayout(128U).end<ubx::kWindowBytes,"EP16 bank capacity");
static_assert(kSenderCount+32U==kCores,"EP16 sender/receiver partition");
// S2b-Owner candidate: separate wire/layout from the legacy EP16 planner.
struct CompactBankLayout : BankLayout {
    uint32_t bank,capacity;
    uint64_t counts,staging,bitmap,totals,prefix,prefixReady;
    __aicore__ constexpr explicit CompactBankLayout(uint32_t tokens,uint32_t selectedBank=0U)
        : BankLayout(tokens,selectedBank),bank(selectedBank),capacity(tokens*8U),
          counts(recv+uint64_t(24U)*16U*capacity*kLocalSlotBytes+uint64_t(tokens)*kLocalSlotBytes),
          staging(counts+2048U),bitmap(staging+2048U),totals(bitmap+64U),
          prefix(totals+1536U),prefixReady(prefix+1536U) {
        mirror=recv+uint64_t(24U)*16U*capacity*kLocalSlotBytes;
        end=prefixReady+768U;
        // The old plan/descriptor/routes are not part of this candidate.
        localRoutes=plan=descriptor=0U;
    }
};
namespace compact {
constexpr uint32_t kVersion=0x53324201U,kHeaderLogical=3744U,kDescriptorsLogical=3776U;
__aicore__ constexpr bool TwoHop(uint32_t source,uint32_t target) {
    return ((source^target)&2U)!=0U && source/4U!=target/4U;
}
__aicore__ constexpr uint32_t Slot(uint32_t bs,uint32_t expert,uint32_t source,uint32_t q) {
    return (expert*16U+source)*(bs*8U)+q;
}
__aicore__ constexpr uint32_t Descriptor(uint32_t bs,uint32_t target,uint32_t expert,uint32_t source,uint32_t q) {
    return (Slot(bs,expert,source,q)<<4U)|target;
}
__aicore__ constexpr uint32_t Cookie(uint32_t bs,uint32_t bank) {return 0x01000000U|(bank<<16U)|bs;}
}
static_assert(CompactBankLayout(128U).end==1611177792ULL,"S2b owner bank layout");
static_assert(CompactBankLayout(128U,1U).end<2U*ubx::kWindowBytes,"S2b owner banks");

}
