// Per-expert BF16 receive slots: no Rank-dedup header-to-row directory.
#pragma once
#include <deep_ep/impls/ep/ubx_ep16/smooth_bf16_wire.h>
namespace deep_ep::ubx_ep16::smooth {
struct CompactBf16BankLayout : ZeroBankLayout {
    __aicore__ constexpr CompactBf16BankLayout(uint32_t tokens,uint32_t bank=0U)
        :ZeroBankLayout(tokens,bank) {
        mirror=recv+uint64_t(384U)*tokens*8192U;
        countRecv=mirror+uint64_t(tokens)*8192U;
        countRelay=countRecv+8192U;end=countRelay+3072U;
    }
    __aicore__ constexpr uint64_t Task(uint32_t slot) const {return recv+uint64_t(slot)*8192U;}
};
static_assert(CompactBf16BankLayout(128U,0U).end<ubx::kWindowBytes);
static_assert(CompactBf16BankLayout(128U,1U).end<2U*ubx::kWindowBytes);
}
