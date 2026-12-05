// S2b-Owner control plane. No new runtime ABI, RDMA state or EP32 changes.
#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
// All eight words must match. scratch[0..1024) is private and disposable.
__aicore__ inline void WaitCompactFrame(uint64_t readyAddress,
    const AscendC::LocalTensor<uint8_t>& scratch,u::VectorEpoch& epoch) {
    const auto words=scratch.ReinterpretCast<uint32_t>();
    const auto mask=scratch[256U];
    for(;;) {
        AscendC::Duplicate(words,uint32_t(0),64U);
        u::Sync<AscendC::HardEvent::V_MTE2>();
        CopyInGm(readyAddress,scratch,32U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        u::MatchEpoch(mask,words,64U,UINT32_MAX,&epoch);
        AscendC::PipeBarrier<PIPE_V>();
        u::Sync<AscendC::HardEvent::V_S>();
        if((mask.ReinterpretCast<uint64_t>().GetValue(0U)&255ULL)==255ULL) return;
    }
}
// Payload body completes before publishing current epoch; UB is retired on return.
__aicore__ inline void PublishCompactFrame(uint64_t bodyAddress,uint32_t bodyBytes,
    const AscendC::LocalTensor<uint8_t>& body,const AscendC::LocalTensor<uint8_t>& ready,
    u::VectorEpoch& epoch) {
    WriteGm(bodyAddress,body,bodyBytes);
    epoch.Copy(ready.ReinterpretCast<uint32_t>(),8U);
    u::Sync<AscendC::HardEvent::V_MTE3>();
    CopyOutGm(bodyAddress+bodyBytes,ready,32U);
    u::Sync<AscendC::HardEvent::MTE3_S>();
}

// The existing histogram intrinsic is used with the same packed 64-lane input
// and uint16 bins as CountSource. The destination excludes its ready frame.
__aicore__ inline void CountCompactDestination(const AscendC::LocalTensor<uint8_t>& w,
    uint32_t bs,uint32_t target,const AscendC::LocalTensor<uint8_t>& body) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(w.GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(body.GetPhyAddr());
    const uint32_t lo=target*24U;
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<uint32_t> expert,local,invalid,counts;
        R::RegTensor<uint16_t> histogram,packed16;
        R::RegTensor<uint8_t> packed8;
        R::MaskReg lower,upper,match,valid;
        R::RegTensor<int32_t> lane;R::Arange(lane,0);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(valid,lane,24,all);
        uint32_t n=64U;auto packedMask=R::UpdateMask<uint8_t>(n);
        R::Duplicate(histogram,uint16_t(0));R::Duplicate(invalid,255U);
        for(uint16_t batch=0U;batch<bs/8U;++batch) {
            R::DataCopy(expert,input+batch*64U);
            R::Compares<uint32_t,AscendC::CMPMODE::GE>(lower,expert,lo,all);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(upper,expert,lo+24U,all);
            R::And(match,lower,upper,all);
            R::Adds(local,expert,0U-lo,all);
            R::Select(local,local,invalid,match);
            R::Pack(packed16,local);R::Pack(packed8,packed16);
            R::Histograms<uint8_t,uint16_t,R::HistogramsBinType::BIN0,R::HistogramsType::FREQUENCY>(histogram,packed8,packedMask);
        }
        R::UnPack(counts,histogram);R::DataCopy(output,counts,valid);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Each lower core publishes one target before waiting to forward the paired
// source. This graph has no dependency on payload, prefix or another producer.
__aicore__ inline void ProduceCompactCounts(DispatchContext& ctx,uint32_t core,
    const u::CompactBankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    const uint32_t rank=ctx.view.rank,target=core-24U,paired=rank^2U;
    constexpr uint32_t kBody=4096U,kBitmap=4224U,kReady=4256U,kPoll=4352U;
    ReadGm(uint64_t(ctx.expert_ids),w,mem.bs*32U);
    u::Sync<AscendC::HardEvent::S_V>();
    CountCompactDestination(w,mem.bs,target,w[kBody]);
    u::Sync<AscendC::HardEvent::V_S>();
    const bool cross=u::compact::TwoHop(rank,target);
    const uint64_t address=cross?uint64_t(ctx.view.peer_ptr(paired))+mem.staging+target*128U:
        uint64_t(ctx.view.peer_ptr(target))+mem.counts+rank*128U;
    PublishCompactFrame(address,96U,w[kBody],w[kReady],epoch);
    if(target==rank) {
        const auto routes=w.ReinterpretCast<uint32_t>();
        const auto bitmap=w[kBitmap].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<4U;++i) bitmap.SetValue(i,0U);
        for(uint32_t t=0U;t<mem.bs;++t) {
            bool relay=false;
            for(uint32_t k=0U;k<8U;++k) {
                const uint32_t expert=routes.GetValue(t*8U+k);
                relay|=expert<384U && u::compact::TwoHop(rank,expert/24U);
            }
            if(relay) bitmap.SetValue(t/32U,bitmap.GetValue(t/32U)|(1U<<(t%32U)));
        }
        bitmap.SetValue(4U,u::compact::kVersion);bitmap.SetValue(5U,rank);
        bitmap.SetValue(6U,mem.bs);bitmap.SetValue(7U,u::compact::Cookie(mem.bs,mem.bank));
        PublishCompactFrame(uint64_t(ctx.view.peer_ptr(paired))+mem.bitmap,32U,w[kBitmap],w[kReady],epoch);
    }
    if(u::compact::TwoHop(paired,target)) {
        const uint64_t incoming=uint64_t(ctx.view.local_ptr())+mem.staging+target*128U;
        WaitCompactFrame(incoming+96U,w[kPoll],epoch);
        ReadGm(incoming,w[kBody],96U);
        PublishCompactFrame(uint64_t(ctx.view.peer_ptr(target))+mem.counts+paired*128U,
            96U,w[kBody],w[kReady],epoch);
    }
}
}
