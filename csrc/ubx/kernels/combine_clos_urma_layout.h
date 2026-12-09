// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

#if defined(__CCE__)
#define CLOS_URMA_LAYOUT_FN __aicore__ inline constexpr
#else
#define CLOS_URMA_LAYOUT_FN constexpr
#endif

namespace UbxCombine::ClosUrma {
constexpr uint64_t kMiB=1ULL<<20U,kGiB=1ULL<<30U;
constexpr uint32_t kRanks=16U,kCapacity=512U,kTopK=8U,kCores=56U,kOwners=6U;
constexpr uint32_t kPacketBytes=7680U,kPayloadWriteBytes=kPacketBytes-32U;
constexpr uint32_t kSlotCapacity=kRanks*kCapacity*kTopK,kProducerQueueCapacity=kSlotCapacity;
constexpr uint64_t kWindowBytes=4*kGiB,kTailReserveBytes=4*kMiB;
// Old PUT1 Dispatch/Combine are shape-admitted below this offset. In particular
// H3584/K8/E384/BS512 plain16 Dispatch ends at 1808 MiB, Combine at 512 MiB.
constexpr uint64_t kStageBegin=3*kGiB;
constexpr uint64_t kPayloadBytes=uint64_t(kSlotCapacity)*kPacketBytes;
constexpr uint64_t kDescriptorBegin=kStageBegin+kPayloadBytes;
constexpr uint64_t kDescriptorBytes=uint64_t(kSlotCapacity)*32U;
constexpr uint64_t kQueueBegin=kDescriptorBegin+kDescriptorBytes;
constexpr uint64_t kQueueBytes=uint64_t(kCores)*kProducerQueueCapacity*sizeof(uint32_t);
constexpr uint64_t kControlBegin=kQueueBegin+kQueueBytes;
constexpr uint64_t kLine=128U;
constexpr uint64_t kCountsBegin=kControlBegin;
constexpr uint64_t kProducerDoneBegin=kCountsBegin+kCores*kLine;
constexpr uint64_t kConsumerDoneBegin=kProducerDoneBegin+kCores*kLine;
// Epochs and received bank credits persist in window0, independently of magic.
constexpr uint64_t kEpochBegin=kConsumerDoneBegin+kCores*kLine;
constexpr uint64_t kEpochSourceBegin=kEpochBegin+kCores*kLine;
constexpr uint64_t kCreditBegin=kEpochSourceBegin+kCores*kLine;
constexpr uint64_t kEnd=kCreditBegin+kRanks*2*kLine;
struct alignas(32) Descriptor {
 uint64_t remoteOffset,readyEpoch;
 uint32_t bytes,peer,producer,reserved;
};
struct alignas(32) CountRecord {uint64_t epoch,count,reserved[2];};
struct alignas(32) EpochRecord {uint64_t epoch,reserved[3];};
static_assert(sizeof(Descriptor)==32&&sizeof(CountRecord)==32&&sizeof(EpochRecord)==32);
static_assert(kPayloadBytes==480*kMiB&&kDescriptorBytes==2*kMiB&&kQueueBytes==14*kMiB);
static_assert(kEnd<kWindowBytes-kTailReserveBytes,"Clos staging overlaps runtime tail");
CLOS_URMA_LAYOUT_FN uint64_t Window(uint32_t bank){return uint64_t(bank)*kWindowBytes;}
CLOS_URMA_LAYOUT_FN uint32_t BankFromWindow(uint64_t window){return uint32_t(window/kWindowBytes);}
CLOS_URMA_LAYOUT_FN uint32_t Slot(uint32_t peer,uint32_t token,uint32_t topk){return (peer*kCapacity+token)*kTopK+topk;}
CLOS_URMA_LAYOUT_FN uint64_t Stage(uint32_t bank,uint32_t slot){return Window(bank)+kStageBegin+uint64_t(slot)*kPacketBytes;}
CLOS_URMA_LAYOUT_FN uint64_t DescriptorOffset(uint32_t bank,uint32_t slot){return Window(bank)+kDescriptorBegin+uint64_t(slot)*sizeof(Descriptor);}
CLOS_URMA_LAYOUT_FN uint64_t Queue(uint32_t bank,uint32_t producer,uint32_t index){return Window(bank)+kQueueBegin+(uint64_t(producer)*kProducerQueueCapacity+index)*sizeof(uint32_t);}
CLOS_URMA_LAYOUT_FN uint64_t Count(uint32_t bank,uint32_t producer){return Window(bank)+kCountsBegin+producer*kLine;}
CLOS_URMA_LAYOUT_FN uint64_t ProducerDone(uint32_t bank,uint32_t producer){return Window(bank)+kProducerDoneBegin+producer*kLine;}
CLOS_URMA_LAYOUT_FN uint64_t ConsumerDone(uint32_t bank,uint32_t core){return Window(bank)+kConsumerDoneBegin+core*kLine;}
CLOS_URMA_LAYOUT_FN uint64_t Epoch(uint32_t core){return kEpochBegin+core*kLine;}
CLOS_URMA_LAYOUT_FN uint64_t EpochSource(uint32_t core){return kEpochSourceBegin+core*kLine;}
CLOS_URMA_LAYOUT_FN uint64_t Credit(uint32_t peer,uint32_t bank){return kCreditBegin+(peer*2U+bank)*kLine;}
CLOS_URMA_LAYOUT_FN uint64_t ReuseThreshold(uint64_t epoch){return epoch>2?epoch-2:0;}
CLOS_URMA_LAYOUT_FN bool ValidSlot(uint32_t peer,uint32_t token,uint32_t topk){return peer<kRanks&&token<kCapacity&&topk<kTopK;}
CLOS_URMA_LAYOUT_FN bool FitsLegacy(uint64_t dispatchEnd,uint64_t combineEnd){return dispatchEnd<=kStageBegin&&combineEnd<=kStageBegin;}
} // namespace UbxCombine::ClosUrma
#undef CLOS_URMA_LAYOUT_FN
