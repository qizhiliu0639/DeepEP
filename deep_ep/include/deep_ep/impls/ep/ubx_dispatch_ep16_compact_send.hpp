// EP16 compact sender: immutable token packets and stable source ordinals.
#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_compact_control.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
constexpr uint32_t kCompactSenderUbBytes=u::kLocalWorkspaceBytes;
constexpr uint32_t kCompactSenderSeen=4096U;
constexpr uint32_t kCompactSenderBitmap=6144U;
static_assert(kCompactSenderSeen+384U*4U<=kCompactSenderBitmap);
static_assert(kCompactSenderBitmap+32U<=u::kLocalIndexOffset);
static_assert(u::kLocalIndexOffset+1024U<=u::kLocalTokenOffset);
static_assert(kCompactSenderUbBytes<96U*1024U);

// These value helpers are also compiled by the host contract test.
template<class Routes,class Counts>
__aicore__ inline void SeedCompactSender(const Routes& routes,const Counts& seen,uint32_t firstToken) {
    for(uint32_t expert=0U;expert<384U;++expert) seen.SetValue(expert,0U);
    // One prefix scan per worker, not a fresh prefix scan per top-k entry.
    for(uint32_t i=0U;i<firstToken*8U;++i) {
        const uint32_t expert=routes.GetValue(i);
        if(expert<384U) seen.SetValue(expert,seen.GetValue(expert)+1U);
    }
}
template<class Routes,class Counts>
__aicore__ inline void BuildCompactTokenHeader(const Routes& routes,const Counts& seen,
    uint32_t bs,uint32_t source,uint32_t token,uint32_t epoch,uint32_t bank,uint32_t* header) {
    for(uint32_t i=0U;i<24U;++i) header[i]=0U;
    header[0]=u::compact::kVersion;header[1]=source;header[2]=token;
    header[6]=epoch;header[7]=u::compact::Cookie(bs,bank);
    for(uint32_t k=0U;k<8U;++k) {
        const uint32_t expert=routes.GetValue(token*8U+k);
        header[8U+k]=UINT32_MAX;
        if(expert>=384U) continue;
        const uint32_t q=seen.GetValue(expert),dest=expert/24U;
        seen.SetValue(expert,q+1U);
        header[3]|=1U<<k;header[5]++;
        if(u::compact::TwoHop(source,dest)) header[4]|=1U<<k;
        header[8U+k]=u::compact::Descriptor(bs,dest,expert%24U,source,q);
    }
}
template<class Header>
__aicore__ inline bool ValidateCompactRelayHeader(const Header& h,uint32_t bs,uint32_t source,
    uint32_t token,uint32_t epoch,uint32_t bank) {
    if(h.GetValue(0)!=u::compact::kVersion || h.GetValue(1)!=source || h.GetValue(2)!=token ||
        h.GetValue(6)!=epoch || h.GetValue(7)!=u::compact::Cookie(bs,bank)) return false;
    const uint32_t valid=h.GetValue(3),relay=h.GetValue(4),capacity=bs*8U;
    if((valid&~255U) || (relay&~valid) || !relay) return false;
    uint32_t count=0U;
    for(uint32_t k=0U;k<8U;++k) {
        const uint32_t descriptor=h.GetValue(8U+k);
        if(!(valid&(1U<<k))) { if(descriptor!=UINT32_MAX) return false;continue; }
        ++count;
        const uint32_t dest=descriptor&15U,slot=descriptor>>4U;
        if(slot>=24U*16U*capacity || (slot/capacity)%16U!=source) return false;
        if(bool(relay&(1U<<k))!=u::compact::TwoHop(source,dest)) return false;
        for(uint32_t earlier=0U;earlier<k;++earlier)
            if((valid&(1U<<earlier)) && h.GetValue(8U+earlier)==descriptor) return false;
    }
    if(count!=h.GetValue(5)) return false;
    for(uint32_t i=16U;i<24U;++i) if(h.GetValue(i)) return false;
    return true;
}

template<class Trace>
__aicore__ inline void RunCompactSender(const u::LocalSenderLaunchArgs& args,uint32_t core,
    const u::CompactBankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace& trace) {
    EP_DEVICE_ASSERT((args.bs==32U || args.bs==64U || args.bs==128U) && core<24U);
    const auto segment=u::Ep16TokenSegment(args.bs,core);
    EP_DEVICE_ASSERT(segment.count<u::kLocalBatchTokens);
    const auto routes=w.ReinterpretCast<uint32_t>();
    const auto seen=w[kCompactSenderSeen].ReinterpretCast<uint32_t>();
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    const uint32_t paired=args.rank^u::kRelayPairedRankBit;
    // Entry prepares epoch and joins Vector to Scalar before calling this function.
    const uint32_t epochValue=epoch.Values().GetValue(0U);
    ReadGm(args.expertIds,w,args.bs*32U);
    SeedCompactSender(routes,seen,segment.first);
    LocalSenderIo io{w,w[u::kLocalTokenOffset],&mem,&epoch};
    io.BeginTokens();
    uint32_t nextSlot=0U;
    trace.Mark(u::profile::LocalIssueBegin);
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        uint32_t header[24];
        BuildCompactTokenHeader(routes,seen,args.bs,args.rank,token,epochValue,mem.bank,header);
        if(!header[3]) continue;
        const uint32_t slot=nextSlot++,offset=u::kLocalTokenOffset+slot*u::kLocalSlotBytes;
        io.Acquire(slot);
        io.InitializeToken(offset);
        // Source has <=6 tokens and never reuses a slot. Retire the Vector
        // zero-fill before Scalar stores; publish those stores to MTE3 below.
        u::Sync<AscendC::HardEvent::V_S>();
        const auto tail=w[offset+u::LocalPayloadOffset(u::compact::kHeaderLogical)].ReinterpretCast<uint32_t>();
        for(uint32_t word=0U;word<24U;++word) tail.SetValue(word,header[word]);
        io.TokenInitReady(slot);
        u::ReadLocalToken(io,args,token,offset);
        io.TokenLoaded(slot);io.WaitLoad(slot);
        u::Sync<AscendC::HardEvent::S_MTE3>();
        for(uint32_t k=0U;k<8U;++k) if((header[3]&~header[4])&(1U<<k)) {
            const uint32_t descriptor=header[8U+k];
            CopyOutGm(bases[descriptor&15U]+mem.recv+uint64_t(descriptor>>4U)*u::kLocalSlotBytes,
                w[offset],u::kLocalSlotBytes);
        }
        if(header[4]) CopyOutGm(bases[paired]+mem.mirror+uint64_t(token)*u::kLocalSlotBytes,
            w[offset],u::kLocalSlotBytes);
        io.Record(slot);
    }
    trace.Mark(u::profile::LocalIssueEnd);
    const uint64_t local=bases[args.rank];
    WaitCompactFrame(local+mem.bitmap+32U,w[u::kLocalIndexOffset],epoch);
    ReadGm(local+mem.bitmap,w[kCompactSenderBitmap],32U);
    const auto bitmap=w[kCompactSenderBitmap].ReinterpretCast<uint32_t>();
    EP_DEVICE_ASSERT(bitmap.GetValue(4)==u::compact::kVersion && bitmap.GetValue(5)==paired &&
        bitmap.GetValue(6)==args.bs && bitmap.GetValue(7)==u::compact::Cookie(args.bs,mem.bank));
    for(uint32_t token=args.bs;token<128U;++token)
        EP_DEVICE_ASSERT(!(bitmap.GetValue(token/32U)&(1U<<(token%32U))));
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        if(!(bitmap.GetValue(token/32U)&(1U<<(token%32U)))) continue;
        const uint64_t mirror=local+mem.mirror+uint64_t(token)*u::kLocalSlotBytes;
        WaitLocalRoute(mirror,u::kLocalFragments,w[u::kLocalIndexOffset],epoch);
        const uint32_t slot=nextSlot++%u::kLocalBatchTokens,offset=u::kLocalTokenOffset+slot*u::kLocalSlotBytes;
        io.Acquire(slot);
        CopyInGm(mirror,w[offset],u::kLocalSlotBytes);
        io.TokenLoaded(slot);io.WaitLoad(slot);
        // Payload notification is consumed on MTE3; Scalar header reads require
        // this separate dependency. First candidate uses a ready batch of one.
        u::Sync<AscendC::HardEvent::MTE2_S>();
        const auto header=w[offset+u::LocalPayloadOffset(u::compact::kHeaderLogical)].ReinterpretCast<uint32_t>();
        EP_DEVICE_ASSERT(ValidateCompactRelayHeader(header,args.bs,paired,token,epochValue,mem.bank));
        const uint32_t relay=header.GetValue(4);
        for(uint32_t k=0U;k<8U;++k) if(relay&(1U<<k)) {
            const uint32_t descriptor=header.GetValue(8U+k);
            CopyOutGm(bases[descriptor&15U]+mem.recv+uint64_t(descriptor>>4U)*u::kLocalSlotBytes,
                w[offset],u::kLocalSlotBytes);
        }
        io.Record(slot);
    }
    trace.Mark(u::profile::LocalSenderDrainBegin);
    io.FinishTokenLoads();io.FinishTokenWrites();
    trace.Mark(u::profile::LocalSenderDrainEnd);
}
}
