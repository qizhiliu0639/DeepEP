// Copyright (c) 2026, Lu Lu
#pragma once
// Static specialization contract shared by DeepJIT source and device engines.
#include <deep_ep/layout/ep/ubx/workspace.hpp>
namespace deep_ep::ubx {
template<uint32_t EP_, uint32_t RanksPerServer_, uint32_t MaxBS_, uint32_t NumExperts_,
         uint32_t TopK_, uint32_t HiddenSize_, uint32_t RemoteSendCores_,
         uint32_t LocalSendCores_, uint32_t RelayCores_, uint32_t RecvCores_,
         uint32_t MaxTokens_, bool LocalSendReuseRelay_, bool RemoteSendReuseRecv_,
         uint32_t RelaySlots_, uint32_t RecvSlots_, uint32_t CopyoutBatch_,
         bool Prequantized_, bool FullSend_ = false,
         uint32_t PayloadGroupSize_ = 8, uint32_t RouteGroupSize_ = 4>
struct UBXDispatchTraits {
    static constexpr uint32_t EP=EP_, RanksPerServer=RanksPerServer_, MaxBS=MaxBS_,
        NumExperts=NumExperts_, TopK=TopK_, HiddenSize=HiddenSize_,
        PayloadGroupSize=PayloadGroupSize_, RouteGroupSize=RouteGroupSize_,
        RemoteSendCores=RemoteSendCores_, LocalSendCores=LocalSendCores_,
        RelayCores=RelayCores_, RecvCores=RecvCores_, MaxTokens=MaxTokens_,
        RelaySlots=RelaySlots_, RecvSlots=RecvSlots_, CopyoutBatch=CopyoutBatch_;
    static constexpr bool LocalSendReuseRelay=LocalSendReuseRelay_,
        RemoteSendReuseRecv=RemoteSendReuseRecv_, Prequantized=Prequantized_, FullSend=FullSend_;
    static constexpr uint32_t NumServers=EP/RanksPerServer, ExpertsPerRank=NumExperts/EP,
        NumPayloadGroups=RanksPerServer/PayloadGroupSize, NumRouteGroups=RanksPerServer/RouteGroupSize,
        RemoteSendCoresPerGroup=RemoteSendCores/NumPayloadGroups,
        TotalCores=RemoteSendCores+LocalSendCores+RelayCores+RecvCores,
        RelayWorkers=RelayCores+(LocalSendReuseRelay?LocalSendCores:0),
        RecvWorkers=RecvCores+(RemoteSendReuseRecv?RemoteSendCores:0);
    static constexpr Shape shape{EP,RanksPerServer,MaxBS,NumExperts,TopK,HiddenSize,Prequantized};
    static constexpr TokenLayout token{shape};
    static constexpr WorkspaceLayout workspace{shape};
    static constexpr uint64_t RouteRawStride=Align(32ULL+uint64_t(MaxBS)*TopK*4U,32),
        RouteWireStride=((32ULL+uint64_t(MaxBS)*TopK*4U+479U)/480U)*512U,
        RoutesBytes=RouteRawStride,
        PacketCapacity=Align(MaxBS,64),
        ReceiverPlanBytes=uint64_t(MaxBS)*32U+uint64_t(NumExperts)*4U,
        PacketPlanBytes=PacketCapacity*16U,
        DirectoryOffset=Align(ReceiverPlanBytes>PacketPlanBytes?ReceiverPlanBytes:PacketPlanBytes,32),
        DirectoryBytes=Align(uint64_t(MaxBS)*TopK*4U,32)+Align(uint64_t(ExpertsPerRank+1)*4U,32),
        PlanBytes=DirectoryOffset+DirectoryBytes,
        WorkBytes=Align(PlanBytes+(RouteWireStride>token.payloadBytes?RouteWireStride:token.payloadBytes)+4096U,32),
        MaxPacketBytes=(uint64_t(MaxTokens)*token.remoteTokenStride>RouteWireStride?
            uint64_t(MaxTokens)*token.remoteTokenStride:RouteWireStride),
        TokenSlots=(MaxTokens>RelaySlots?(MaxTokens>RecvSlots?MaxTokens:RecvSlots):
            (RelaySlots>RecvSlots?RelaySlots:RecvSlots)),
        WireTokensBytes=(TokenSlots>8?TokenSlots:8)*token.localTokenStride,
        // Receiver tensor DMA reads this per-slot auxiliary storage until the
        // corresponding group completion event retires. Keep wire immutable.
        OutputAuxStride=Align(token.scaleBytes,32)+Align(uint64_t(TopK)*4U,32)+32U+
            Align(uint64_t(TopK)*8U,32)+32U,
        TokensBytes=WireTokensBytes+uint64_t(RecvSlots)*OutputAuxStride,
        SdkScratchBytes=(128U*1024U/MaxPacketBytes+1U)*128U,
        UbBytes=RoutesBytes+WorkBytes+TokensBytes+SdkScratchBytes;
    static_assert(MaxPacketBytes<=128U*1024U);
    static_assert(EP==32 && RanksPerServer==16 && NumExperts>0 && NumExperts%EP==0);
    static_assert(MaxBS>0 && TopK>0 && TopK<=32 && TopK<=NumExperts && HiddenSize%128==0);
    static_assert(RemoteSendCores && LocalSendCores && RelayCores && RecvCores && TotalCores<=64);
    static_assert(PayloadGroupSize==8 && RouteGroupSize==4 && RemoteSendCores%2U==0 && RelayCores>=NumRouteGroups);
    static_assert(MaxTokens>=1 && MaxTokens<=2 && RelaySlots>=1 && RelaySlots<=8);
    static_assert(RecvSlots>=1 && RecvSlots<=16 && CopyoutBatch>=1 && CopyoutBatch<=4 && CopyoutBatch<=RecvSlots);
    static_assert(uint64_t(MaxTokens)*token.remoteTokenStride<=128U*1024U);
};
} // namespace deep_ep::ubx
