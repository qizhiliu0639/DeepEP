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

// 档2附加字段只占24..39；原32阶段和Finish发布范围不变。
namespace deep_ep::ubx_ep16 {
#ifndef DEEPEP_EP16_RECEIVER_TIMED
#define DEEPEP_EP16_RECEIVER_TIMED 0
#endif
static_assert(DEEPEP_EP16_RECEIVER_TIMED==0 || DEEPEP_EP16_RECEIVER_TIMED==1,
    "receiver diagnostic mode must be0 or1");
constexpr bool kReceiverTimed=DEEPEP_EP16_RECEIVER_TIMED!=0;
constexpr uint64_t kReceiverEnvelopeCountsTag=0x45503136524332ULL; // EP16RC2
constexpr uint64_t kReceiverEnvelopeTimedTag=0x45503136525432ULL; // EP16RT2
constexpr uint32_t kReceiverEnvelopeFirstWord=24U;
enum ReceiverEnvelopeCounter : uint32_t {
    RePreFlagBatches, RePreFlagSampled, RePostFlagBatches, RePostFlagSampled,
    RePreFlagTicks, RePostFlagTicks,
    ReAcquireCalls, ReAcquirePendingCalls, ReAcquireEmptyCalls,
    ReAcquireTicks, ReAcquirePendingTicks, ReAcquireEmptyTicks,
    ReWaitLoadCalls, ReWaitLoadTicks, ReOutputCalls, ReOutputTicks, ReCounterCount
};
static_assert(kReceiverEnvelopeFirstWord+ReCounterCount==40U,
    "receiver envelopes must fit unchanged published words0..127");
struct ReceiverEnvelopes {
    uint64_t values[ReCounterCount]{};
    __aicore__ inline void Flag(uint32_t count,bool afterReady,uint64_t ticks) {
        const uint32_t i=afterReady?RePostFlagBatches:RePreFlagBatches;
        ++values[i];values[i+1U]+=count;
        values[afterReady?RePostFlagTicks:RePreFlagTicks]+=ticks;
    }
    __aicore__ inline void Acquire(bool pending,uint64_t ticks) {
        ++values[ReAcquireCalls];values[ReAcquireTicks]+=ticks;
        ++values[pending?ReAcquirePendingCalls:ReAcquireEmptyCalls];
        values[pending?ReAcquirePendingTicks:ReAcquireEmptyTicks]+=ticks;
    }
    __aicore__ inline void WaitLoad(uint64_t ticks) {
        ++values[ReWaitLoadCalls];values[ReWaitLoadTicks]+=ticks;
    }
    __aicore__ inline void Output(uint64_t ticks) {
        ++values[ReOutputCalls];values[ReOutputTicks]+=ticks;
    }
};
}
