#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16::smooth {
// Per-Expert compact candidate only. Other dispatch entries keep 24/32.
struct CompactCoreSplit {
    static constexpr uint32_t senders=16U,receivers=40U,cores=56U;
    static constexpr uint32_t metadataCore=senders;
    __aicore__ static constexpr bool IsSender(uint32_t core) { return core<senders; }
    __aicore__ static constexpr bool ProducesCounts(uint32_t core) {
        return core>=senders && core<senders+16U;
    }
    __aicore__ static constexpr bool RelaysCounts(uint32_t core) {
        return core>=senders+16U && core<senders+22U;
    }
    // Existing count helpers take a logical 24/32 role index, not a physical
    // epoch/core address. Only remap that argument; ctx.core stays physical.
    __aicore__ static constexpr uint32_t CountRole(uint32_t core) { return core+8U; }
    struct Segment { uint32_t first,count; };
    __aicore__ static constexpr Segment TokenSegment(uint32_t bs,uint32_t core) {
        const uint32_t each=bs/senders,extra=bs%senders;
        return {core*each+(core<extra?core:extra),each+uint32_t(core<extra)};
    }
    struct Range { uint32_t begin,tasks; };
    __aicore__ static constexpr Range ReceiverRange(uint32_t total,uint32_t core) {
        const uint32_t receiver=core-senders,begin=total*receiver/receivers;
        return {begin,total*(receiver+1U)/receivers-begin};
    }
};
static_assert(CompactCoreSplit::senders+CompactCoreSplit::receivers==CompactCoreSplit::cores);
}
