// Copyright (c) 2026, Lu Lu
#pragma once

// UBX bank-relative regions. Call ValidateShape before constructing runtime layouts.
// No product controls in the leading 2MiB are owned by this layout.
#include <deep_ep/layout/ep/ubx/token_layout.hpp>
#include <deep_ep/layout/ep/ubx/core_layout.hpp>

namespace deep_ep::ubx {
struct WorkspaceLayout {
    uint64_t controlBase, routeBase, routeLandingBase, relayBase, recvBase, planningBase, countBase, countReadyBase, requiredBytes;
    uint64_t routeStride, remoteTokenStride, localTokenStride, capacityRows;
    uint32_t maxBatchSize, ep, countStride;
    DEEPEP_UBX_CONSTEXPR explicit WorkspaceLayout(const Shape& s)
        : controlBase(2ULL * 1024 * 1024), routeBase(controlBase + 64U * 512U + 32U * 512U + 64U * 32U),
          routeLandingBase(routeBase + uint64_t(s.ep) * ((uint64_t(s.maxBatchSize) * s.topK * 4 + 32 + 479) / 480 * 512)),
          relayBase(routeLandingBase + 4U * ((uint64_t(s.maxBatchSize) * s.topK * 4 + 32 + 479) / 480 * 512)),
          // Dual landing: source lane s lands at lane s%8 in each payload
          // group. On that rank, s/8 selects one of two independent slots.
          recvBase(relayBase + 2U * s.maxBatchSize * TokenLayout(s).remoteTokenStride),
          planningBase(recvBase + uint64_t(s.numExperts) * s.maxBatchSize * TokenLayout(s).localTokenStride),
          countBase(planningBase + Align(uint64_t(s.numExperts) * 4, 512)),
          countReadyBase(countBase + s.ep * Align(uint64_t(s.numExperts / s.ep) * 4, 32)),
          requiredBytes(Align(countReadyBase + s.ep * 32U, 512)),
          routeStride(((uint64_t(s.maxBatchSize) * s.topK * 4 + 32 + 479) / 480 * 512)),
          remoteTokenStride(TokenLayout(s).remoteTokenStride), localTokenStride(TokenLayout(s).localTokenStride),
          capacityRows(uint64_t(s.ep) * s.maxBatchSize * (s.topK < s.numExperts / s.ep ? s.topK : s.numExperts / s.ep)),
          maxBatchSize(s.maxBatchSize), ep(s.ep), countStride(Align(uint64_t(s.numExperts / s.ep) * 4, 32)) {}
    DEEPEP_UBX_CONSTEXPR uint64_t CountOffset(uint32_t source) const { return countBase + uint64_t(source) * countStride; }
    DEEPEP_UBX_CONSTEXPR uint64_t CountReadyOffset(uint32_t source) const { return countReadyBase + uint64_t(source) * 32U; }
    // Control records are bank-relative and single-writer owned. Acks must
    // remain banked: a fast next round must not erase an earlier completion.
    DEEPEP_UBX_CONSTEXPR uint64_t EpochOffset(uint32_t core = 0) const { return controlBase + uint64_t(core) * 512U; }
    DEEPEP_UBX_CONSTEXPR uint64_t ConsumedOffset(uint32_t consumer) const {
        return controlBase + 64U * 512U + uint64_t(consumer) * 512U;
    }
    DEEPEP_UBX_CONSTEXPR uint64_t CoreDoneOffset(uint32_t core) const {
        return controlBase + 64U * 512U + 32U * 512U + uint64_t(core) * 32U;
    }
    DEEPEP_UBX_CONSTEXPR uint64_t RouteOffset(uint32_t source) const {
        return routeBase + uint64_t(source) * routeStride;
    }
    DEEPEP_UBX_CONSTEXPR uint64_t RouteDataOffset(uint32_t source) const { return RouteOffset(source) + 32U; }
    DEEPEP_UBX_CONSTEXPR uint64_t RouteLandingOffset(uint32_t sourceSlot) const {
        return routeLandingBase + uint64_t(sourceSlot) * routeStride;
    }
    DEEPEP_UBX_CONSTEXPR uint64_t RelayOffset(uint32_t sourceRank, uint32_t token) const {
        return relayBase + (uint64_t((sourceRank % 16U) / 8U) * maxBatchSize + token) * remoteTokenStride;
    }
    DEEPEP_UBX_CONSTEXPR uint64_t RecvOffset(uint32_t localExpert, uint32_t sourceRank, uint32_t token) const {
        return recvBase + ((uint64_t(localExpert) * ep + sourceRank) * maxBatchSize + token) * localTokenStride;
    }
};

#if !defined(__CCE_AICORE__) && !defined(__CCE__) && !defined(__NPU_ARCH__)
inline void ValidateShape(const Shape& s) {
    if (s.ep != 32 || s.ranksPerServer != 16)
        throw std::invalid_argument("UBX dispatch currently requires EP32 and 16 ranks/server");
    if (!s.numExperts || s.numExperts > 1024 || s.numExperts % s.ep)
        throw std::invalid_argument("UBX experts must be a multiple of EP, at most 1024");
    if (!s.topK || s.topK > 32 || s.topK > s.numExperts)
        throw std::invalid_argument("UBX TopK must be in [1,min(32,experts)]");
    if (!s.maxBatchSize || s.maxBatchSize > 16384)
        throw std::invalid_argument("UBX capacity must be in [1,16384]");
    if (!s.hiddenSize || s.hiddenSize > 65536 || s.hiddenSize % 128)
        throw std::invalid_argument("UBX Hidden must be a multiple of 128, at most 65536");
}
inline void Validate(const UBXDispatchConfig& c, const Shape& s, uint32_t batchSize,
                     uint32_t sessionCores, uint64_t ubBytes, uint64_t usableBankBytes,
                     uint64_t stageBytes) {
    ValidateShape(s);
    if (!batchSize || batchSize > s.maxBatchSize)
        throw std::invalid_argument("UBX requires 0 < BS <= capacity");
    if (!c.remoteSendCores || !c.localSendCores || !c.relayCores || !c.recvCores ||
        c.TotalCores() > 64 || c.TotalCores() != sessionCores)
        throw std::invalid_argument("UBX role cores must be positive and sum to Session cores (at most 64)");
    if (c.payloadGroupSize != 8 || c.routeGroupSize != 4)
        throw std::invalid_argument("UBX V2 requires payloadGroupSize=8 and routeGroupSize=4");
    if (c.relayCores < 4U)
        throw std::invalid_argument("UBX V2 needs at least four dedicated RELAY cores for route replication");
    if (c.remoteSendCores % 2U)
        throw std::invalid_argument("UBX V2 remote SEND cores must be divisible by two payload groups");
    if (!c.maxTokens || c.maxTokens > 2)
        throw std::invalid_argument("UBX V2 aggregation supports 1..2 tokens");
    if (!c.relayBufferSlots || c.relayBufferSlots > 8 || !c.recvBufferSlots || c.recvBufferSlots > 16 ||
        !c.recvCopyoutBatch || c.recvCopyoutBatch > 4 || c.recvCopyoutBatch > c.recvBufferSlots)
        throw std::invalid_argument("UBX slots/batch exceed pipeline event limits (relay 8, receive 16, batch 4)");
    const TokenLayout t(s);
    if (uint64_t(c.maxTokens) * t.remoteTokenStride > stageBytes)
        throw std::invalid_argument("UBX aggregate exceeds per-AIV RDMA staging");
    const uint64_t routeRawStride=Align(32ULL+uint64_t(s.maxBatchSize)*s.topK*4U,32);
    const uint64_t routeWireStride=((32ULL+uint64_t(s.maxBatchSize)*s.topK*4U+479U)/480U)*512U;
    const uint64_t packetBytes=uint64_t(c.maxTokens)*t.remoteTokenStride;
    const uint64_t maxPacketBytes=packetBytes>routeWireStride?packetBytes:routeWireStride;
    if(maxPacketBytes>stageBytes) throw std::invalid_argument("UBX route packet exceeds staging");
    const uint64_t receiverPlanBytes=uint64_t(s.maxBatchSize)*32U+uint64_t(s.numExperts)*4U;
    const uint64_t packetPlanBytes=Align(s.maxBatchSize,64)*16U;
    const uint64_t directoryBytes=Align(uint64_t(s.maxBatchSize)*s.topK*4U,32)+
        Align(uint64_t(s.numExperts/s.ep+1)*4U,32);
    const uint64_t planBytes=Align(receiverPlanBytes>packetPlanBytes?receiverPlanBytes:packetPlanBytes,32)+directoryBytes;
    const uint64_t workBytes=Align(planBytes+(routeWireStride>t.payloadBytes?routeWireStride:t.payloadBytes)+4096U,32);
    uint64_t slots=c.recvBufferSlots>c.relayBufferSlots?c.recvBufferSlots:c.relayBufferSlots;
    if(slots<c.maxTokens) slots=c.maxTokens;
    if(slots<8U) slots=8U;
    const uint64_t outputAuxStride=Align(t.scaleBytes,32)+Align(uint64_t(s.topK)*4U,32)+32U+
        Align(uint64_t(s.topK)*8U,32)+32U;
    const uint64_t requiredUb=routeRawStride+workBytes+slots*t.localTokenStride+
        uint64_t(c.recvBufferSlots)*outputAuxStride+(stageBytes/maxPacketBytes+1U)*128U;
    if(requiredUb>ubBytes)
        throw std::invalid_argument("UBX engine workspace exceeds AIV UB; choose explicit smaller slot counts");
    if (WorkspaceLayout(s).requiredBytes > usableBankBytes)
        throw std::invalid_argument("UBX layout exceeds usable symmetric bank");
}
#endif
}  // namespace deep_ep::ubx
