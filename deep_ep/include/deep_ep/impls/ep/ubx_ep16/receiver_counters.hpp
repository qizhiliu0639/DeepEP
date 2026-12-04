// 诊断档1：接收核本地Scalar汇总，无clock、同步或GM访问。
// Tier-1 diagnostic receiver counters; exported once after business completion.
#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16 {
constexpr uint64_t kReceiverCountersTag=0x45503136524331ULL; // EP16RC1
constexpr uint32_t kReceiverCounterFirstWord=8U;
enum ReceiverCounter : uint32_t {
    RcTasks, RcIssued, RcScanBatches, RcSampledTasks, RcReadyHits,
    RcPendingPasses, RcPendingRescans, RcReadyChunks, RcOutputCalls,
    RcOutputRows, RcOutputCount1, RcOutputCount2, RcOutputCount3,
    RcOutputCount4, RcOutputCountOther, RcPayloadLoads, RcCounterCount
};
static_assert(RcCounterCount==16U,"receiver counter schema v1");
static_assert(kReceiverCounterFirstWord+RcCounterCount<=24U,
    "EP16-only counters precede generic metadata and stay in published words0..127");
struct ReceiverCounters {
    uint64_t values[RcCounterCount]{};
    __aicore__ inline void Pass() {
        if(values[RcPendingPasses]) ++values[RcPendingRescans];
        ++values[RcPendingPasses];
    }
    __aicore__ inline void Scan(uint32_t sampled,uint32_t ready) {
        ++values[RcScanBatches]; values[RcSampledTasks]+=sampled; values[RcReadyHits]+=ready;
    }
    __aicore__ inline void Output(uint32_t count) {
        ++values[RcOutputCalls]; values[RcOutputRows]+=count;
        ++values[count>=1U && count<=4U ? RcOutputCount1+count-1U : RcOutputCountOther];
    }
};
}
