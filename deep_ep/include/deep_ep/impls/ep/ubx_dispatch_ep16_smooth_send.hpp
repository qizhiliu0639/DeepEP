#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_send.hpp>
#include <deep_ep/impls/ep/ubx_ep16/smooth_plan.h>
#include <deep_ep/impls/ep/ubx_ep16/smooth_quant.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
struct SmoothSenderUb {
    static constexpr uint32_t bytes=120U*1024U,assignments=6208U;
    static constexpr uint32_t raw=58368U,fp32=65536U,coeff=79872U;
    static constexpr uint32_t work=94208U,half=108544U,q=115712U,scalar=119296U;
};
static_assert(u::kLocalTokenOffset+8U*4096U<=SmoothSenderUb::raw);
static_assert(SmoothSenderUb::scalar+32U<=SmoothSenderUb::bytes);

// Source packets are Vector-produced, relayed packets are MTE2-produced.
// A Scalar receipt protects both Scalar header and Vector payload overwrite.
struct SmoothSenderIo {
    AscendC::TPipe* pipe;
    int32_t vectorReady[8],loadReady[8],reuse[8];
    uint32_t pending=0U;
    __aicore__ inline void Begin() {
        for(uint32_t i=0U;i<8U;++i) {
            vectorReady[i]=pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
            loadReady[i]=pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
            reuse[i]=pipe->AllocEventID<AscendC::HardEvent::MTE3_S>();
        }
    }
    __aicore__ inline void Acquire(uint32_t slot) {
        if(pending&(1U<<slot)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(reuse[slot]);
            pending&=~(1U<<slot);
            u::Sync<AscendC::HardEvent::S_V>();
            u::Sync<AscendC::HardEvent::S_MTE2>();
        }
    }
    __aicore__ inline void SourceReady(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vectorReady[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vectorReady[slot]);
    }
    __aicore__ inline void RelayReady(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
    __aicore__ inline void Record(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(reuse[slot]);pending|=1U<<slot;
    }
    __aicore__ inline void Finish() {
        for(uint32_t slot=0U;slot<8U;++slot) Acquire(slot);
        for(uint32_t slot=0U;slot<8U;++slot) {
            pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vectorReady[slot]);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_S>(reuse[slot]);
        }
    }
};

// 896 quantized words become seven 480B fragments plus a 224B tail.
// Gather/scatter masks preserve the eight 32B epoch fields and scale padding.
__aicore__ inline void PackSmoothHidden(const AscendC::LocalTensor<uint8_t>& packet,
    const AscendC::LocalTensor<uint8_t>& quantized) {
    AscendC::PipeBarrier<PIPE_V>(); // Quantize ends with a Vector INT8 Cast.
    auto* dst=reinterpret_cast<__ubuf__ uint32_t*>(packet.GetPhyAddr());
    auto* src=reinterpret_cast<__ubuf__ uint32_t*>(quantized.GetPhyAddr());
    for(uint16_t fragment=0U;fragment<8U;++fragment) {
        const uint32_t words=fragment==7U?56U:120U;
        __VEC_SCOPE__ {
            namespace R=AscendC::MicroAPI;
            auto all=R::CreateMask<uint32_t>(); // CANN 9.3 requires mutable MaskReg&.
            R::RegTensor<int32_t> index;R::Arange(index,0);
            auto& lane=reinterpret_cast<R::RegTensor<uint32_t>&>(index);
            R::RegTensor<uint32_t> value,from,to;
            R::MaskReg active;
            for(uint16_t base=0U;base<words;base+=64U) {
                R::Compares<uint32_t,AscendC::CMPMODE::LT>(active,lane,words-base,all);
                R::Adds(from,lane,fragment*120U+base,all);
                R::DataCopyGather(value,src,from,active);
                R::Adds(to,lane,fragment*128U+base,all);
                R::DataCopyScatter(dst,value,to,active);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

template<bool Shared>
__aicore__ inline void RunSmoothSender(const u::LocalSenderLaunchArgs& args,uint32_t core,
    const u::SmoothBankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    using L=SmoothSenderUb;
    const auto segment=u::Ep16TokenSegment(args.bs,core);
    const auto routes=w.ReinterpretCast<uint32_t>();
    const auto seen=w[kZeroSenderSeen].ReinterpretCast<uint32_t>();
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    const uint32_t paired=args.rank^2U;
    ReadGm(args.expertIds,w,args.bs*32U);
    EP_DEVICE_ASSERT(ValidZeroRoutes(routes,segment.first,segment.count));
    u::Sync<AscendC::HardEvent::S_V>();
    SeedZeroSenderVector(routes,seen,segment.first);
    for(uint32_t slot=0U;slot<8U;++slot) {
        const auto packet=w[u::kLocalTokenOffset+slot*4096U];
        AscendC::Duplicate(packet.ReinterpretCast<uint32_t>(),uint32_t(0),1024U);
        AscendC::PipeBarrier<PIPE_V>();
        for(uint32_t fragment=0U;fragment<8U;++fragment)
            epoch.Copy(packet[fragment*512U+480U].ReinterpretCast<uint32_t>(),8U);
    }
    u::Sync<AscendC::HardEvent::V_S>();
    if constexpr(Shared) {
        ReadGm(args.scales,w[L::coeff],3584U*4U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
    }
    SmoothSenderIo io{GetTPipePtr()};io.Begin();
    uint32_t cursor=0U;
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        u::smooth::TokenPlan plan;
        EP_DEVICE_ASSERT(u::smooth::PlanToken(routes,seen,args.bs,args.rank,token,plan));
        if(!plan.validMask) continue;
        u::Sync<AscendC::HardEvent::V_MTE2>();
        ReadGm(args.hidden+uint64_t(token)*7168U,w[L::raw],7168U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        u::smooth::PrepareToken(w[L::raw],w[L::fp32],3584U);
        const uint32_t limit=Shared?1U:8U;
        for(uint32_t k=0U;k<limit;++k) {
            if constexpr(!Shared) {if(!(plan.validMask&(1U<<k))) continue;}
            const uint32_t slot=cursor++%8U;
            const auto packet=w[u::kLocalTokenOffset+slot*4096U];
            io.Acquire(slot);
            if constexpr(!Shared) {
                u::Sync<AscendC::HardEvent::V_MTE2>();
                ReadGm(args.scales+uint64_t(plan.expert[k])*3584U*4U,w[L::coeff],3584U*4U);
                u::Sync<AscendC::HardEvent::MTE2_V>();
            }
            const float scale=u::smooth::Quantize(w[L::q],w[L::fp32],w[L::coeff],
                w[L::work],w[L::half],w[L::scalar],3584U);
            PackSmoothHidden(packet,w[L::q]);
            packet[3808U].ReinterpretCast<float>().SetValue(0U,scale);
            uint32_t header[9];u::smooth::MakeHeader(plan,Shared,k,header);
            const auto target=packet[u::zero::kHeaderPhysical].ReinterpretCast<uint32_t>();
            for(uint32_t word=0U;word<9U;++word) target.SetValue(word,header[word]);
            // Weights do not overlap Vector hidden or Scalar scale/header.
            ReadGm(args.weights+uint64_t(token)*32U,packet[3936U],32U);
            io.RelayReady(slot); // order the weights MTE2 before any packet write
            u::Sync<AscendC::HardEvent::S_MTE3>();
            io.SourceReady(slot);
            if constexpr(Shared) {
                for(uint32_t j=0U;j<8U;++j)
                    if((plan.validMask&(1U<<j)) && !(plan.relayMask&(1U<<j))) {
                        const uint32_t d=plan.descriptor[j];
                        CopyOutGm(bases[d&15U]+mem.recv+uint64_t(d>>4U)*4096U,packet,4096U);
                    }
            } else if(!(plan.relayMask&(1U<<k))) {
                const uint32_t d=plan.descriptor[k];
                CopyOutGm(bases[d&15U]+mem.recv+uint64_t(d>>4U)*4096U,packet,4096U);
            }
            if(header[0]) CopyOutGm(bases[paired]+mem.mirror+
                uint64_t(u::smooth::MirrorIndex(Shared,token,k))*4096U,packet,4096U);
            io.Record(slot);
        }
    }
    const uint64_t frame=bases[args.rank]+mem.countRecv+uint64_t(paired)*512U;
    WaitLocalRoute(frame,1U,w[u::kLocalIndexOffset],epoch);
    ReadGm(frame+96U,w[kZeroSenderBitmap],32U);
    if constexpr(!Shared) ReadGm(frame+128U,w[L::assignments],args.bs);
    const auto bitmap=w[kZeroSenderBitmap].ReinterpretCast<uint32_t>();
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        const bool hasRelay=(bitmap.GetValue(token/32U)&(1U<<(token%32U)))!=0U;
        const uint32_t assignment=Shared?uint32_t(hasRelay):w[L::assignments].GetValue(token);
        EP_DEVICE_ASSERT(Shared || bool(assignment)==hasRelay);
        for(uint32_t k=0U;k<(Shared?1U:8U);++k) {
            if(!(assignment&(1U<<k))) continue;
            const uint64_t incoming=bases[args.rank]+mem.mirror+
                uint64_t(u::smooth::MirrorIndex(Shared,token,k))*4096U;
            WaitLocalRoute(incoming,8U,w[u::kLocalIndexOffset],epoch);
            const uint32_t slot=cursor++%8U;
            io.Acquire(slot);
            const auto packet=w[u::kLocalTokenOffset+slot*4096U];
            CopyInGm(incoming,packet,4096U);io.RelayReady(slot);
            u::Sync<AscendC::HardEvent::MTE2_S>();
            const auto header=packet[u::zero::kHeaderPhysical].ReinterpretCast<uint32_t>();
            const uint32_t count=header.GetValue(0U);
            EP_DEVICE_ASSERT(count>0U && count<=8U && (Shared || count==1U));
            for(uint32_t j=0U;j<count;++j) {
                const uint32_t d=header.GetValue(j+1U);
                EP_DEVICE_ASSERT(ValidZeroRelayTarget(d,args.bs,paired));
                CopyOutGm(bases[d&15U]+mem.recv+uint64_t(d>>4U)*4096U,packet,4096U);
            }
            io.Record(slot);
        }
    }
    io.Finish();
}
}
