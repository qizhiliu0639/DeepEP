// One metadata pass, with compact route records separate from pre-init DMA staging.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_send.hpp>
#ifndef DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE
#define DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE 0
#endif
#ifndef DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT
#define DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT 0
#endif
namespace deep_ep::ubx_combine_ep16::group4_fast {
#if DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE
// Adapted from c35f1bcc LoadDirectWire + CombineMemberRing: loads H=3584
// (7168B = 14*480B + 448B) directly into pre-flagged wire buffers with zero
// Vector packing. Short queues (<=8 pkts) only initialize a 2-slot ring.
template<bool kInlineTail>
class DirectWirePipeline {
public:
    static constexpr uint32_t kMaxRing=6U;
    __aicore__ inline explicit DirectWirePipeline(AscendC::LocalTensor<uint8_t> w):w_(w){}
    __aicore__ inline void Init(uint32_t count){
        ring_=DirectWireRing(count);
        EP_DEVICE_ASSERT(ring_>0U && ring_<=kMaxRing);
        uint64_t mask[2]={0xffU,0U};
        for(uint32_t s=0U;s<ring_;++s){
            AscendC::Duplicate<float>(w_[d::SendLayout::wire+s*kPacketBytes+480U].ReinterpretCast<float>(),
                1.0f,mask,uint8_t(15U),1U,16U);
        }
        sync::Sync<AscendC::HardEvent::V_MTE2>();
        sync::Sync<AscendC::HardEvent::V_MTE3>();
        if constexpr(kInlineTail)sync::Sync<AscendC::HardEvent::V_S>();
        for(uint32_t s=0U;s<ring_;++s){
            loaded_[s]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
            if constexpr(kInlineTail){
                freeWire_[s]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_S>();
                scalarFree_[s]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::S_MTE2>();
                scalarReady_[s]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::S_MTE3>();
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(freeWire_[s]);
            }else{
                freeWire_[s]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(freeWire_[s]);
            }
        }
    }
    __aicore__ inline void Send(uint64_t src,uint64_t dst,uint32_t tailWord=0U){
        const uint32_t lane=sent_++%ring_;
        const auto wire=w_[d::SendLayout::wire+lane*kPacketBytes];
        if constexpr(kInlineTail){
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(freeWire_[lane]);
            wire[kInlineWeightWireOffset].ReinterpretCast<uint32_t>().SetValue(0U,tailWord);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(scalarFree_[lane]);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(scalarFree_[lane]);
            AscendC::DataCopy(wire,Input(src),AscendC::DataCopyParams{14U,15U,0U,1U});
            AscendC::DataCopy(wire[14U*512U],Input(src+14U*480U),AscendC::DataCopyParams{1U,14U,0U,0U});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loaded_[lane]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loaded_[lane]);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(scalarReady_[lane]);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(scalarReady_[lane]);
            Store(dst,wire,kPacketBytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(freeWire_[lane]);
        }else{
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(freeWire_[lane]);
            AscendC::DataCopy(wire,Input(src),AscendC::DataCopyParams{14U,15U,0U,1U});
            AscendC::DataCopy(wire[14U*512U],Input(src+14U*480U),AscendC::DataCopyParams{1U,14U,0U,0U});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loaded_[lane]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loaded_[lane]);
            Store(dst,wire,kPacketBytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(freeWire_[lane]);
        }
    }
    __aicore__ inline void Finish(){
        for(uint32_t s=0U;s<ring_;++s){
            if constexpr(kInlineTail){
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(freeWire_[s]);
                GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_S>(freeWire_[s]);
                GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_MTE2>(scalarFree_[s]);
                GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_MTE3>(scalarReady_[s]);
            }else{
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(freeWire_[s]);
                GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(freeWire_[s]);
            }
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loaded_[s]);
        }
        sync::Sync<AscendC::HardEvent::MTE3_S>();
    }
private:
    AscendC::LocalTensor<uint8_t> w_;
    int32_t freeWire_[kMaxRing],loaded_[kMaxRing],scalarFree_[kMaxRing],scalarReady_[kMaxRing];
    uint32_t ring_=0U,sent_=0U;
};
#endif
enum class SendKind:uint32_t {Skip,Member,LocalDirect,ClosDirect};
struct SendRoute{SendKind kind;uint32_t target;};
__aicore__ inline SendRoute ClassifySend(uint32_t rank,uint32_t source,uint32_t word){
    if(rank/4U==source/4U)return {SendKind::LocalDirect,source};
    const uint32_t mask=word&255U;
    if(mask && (mask&(mask-1U))){
        const uint32_t reducer=(word>>11U)&15U;
        EP_DEVICE_ASSERT(reducer/4U==rank/4U);
        return {reducer==rank?SendKind::Skip:SendKind::Member,reducer};
    }
    return {SendKind::ClosDirect,source};
}
__aicore__ inline uint32_t MemberTarget(uint32_t rank,uint32_t core,uint32_t step){
    return (rank&~3U)|((rank+1U+(core+step)%3U)&3U);
}
__aicore__ inline uint32_t ClosTarget(uint32_t rank,uint32_t groupStep,uint32_t laneStep){
    return (((rank/4U+1U+groupStep)&3U)<<2U)|((rank+laneStep)&3U);
}
template<uint32_t kRecStride=3U,class Pipe>
__aicore__ inline void SendList(const Context& ctx,const Bank& bank,
    AscendC::LocalTensor<uint32_t> records,uint32_t head,Pipe& pipe){
    for(uint32_t i=head;i!=UINT32_MAX;i=records.GetValue(i*kRecStride+2U)){
        const uint32_t row=records.GetValue(i*kRecStride),packed=records.GetValue(i*kRecStride+1U);
        const uint32_t source=packed&15U,target=(packed>>4U)&15U,token=(packed>>8U)&127U,k=(packed>>15U)&7U;
        const auto kind=SendKind((packed>>18U)&3U);
        const uint64_t offset=kind==SendKind::Member?bank.Member(source,token,k):bank.Raw(token,k);
        const uint64_t src=uint64_t(ctx.expert_out)+uint64_t(row)*kRawDataBytes;
        const uint64_t dst=ctx.peer_bases[target]+offset;
        if constexpr(kRecStride==4U){
            pipe.Queue(src,dst,records.GetValue(i*kRecStride+3U));
        }else{
            pipe.Queue(src,dst);
        }
    }
}
#if DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE
template<uint32_t kRecStride,class Pipe>
__aicore__ inline void SendListDirect(const Context& ctx,const Bank& bank,
    AscendC::LocalTensor<uint32_t> records,uint32_t head,Pipe& pipe){
    for(uint32_t i=head;i!=UINT32_MAX;i=records.GetValue(i*kRecStride+2U)){
        const uint32_t row=records.GetValue(i*kRecStride),packed=records.GetValue(i*kRecStride+1U);
        const uint32_t source=packed&15U,target=(packed>>4U)&15U,token=(packed>>8U)&127U,k=(packed>>15U)&7U;
        const auto kind=SendKind((packed>>18U)&3U);
        const uint64_t offset=kind==SendKind::Member?bank.Member(source,token,k):bank.Raw(token,k);
        const uint64_t src=uint64_t(ctx.expert_out)+uint64_t(row)*kRawDataBytes;
        const uint64_t dst=ctx.peer_bases[target]+offset;
        if constexpr(kRecStride==4U){
            pipe.Send(src,dst,records.GetValue(i*kRecStride+3U));
        }else{
            pipe.Send(src,dst);
        }
    }
}
#endif
__aicore__ inline void RunSend(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t>w){
    EP_DEVICE_ASSERT(ctx.member_cores>=20U && ctx.member_cores<=22U && ctx.core<28U);
    const uint32_t rows=ctx.local_rows;
    EP_DEVICE_ASSERT(rows<=ctx.capacity_rows && rows<=d::kMaxLocalRows);
    const bool fm=ctx.core<ctx.member_cores;
    const WorkRange range=SplitRange(rows,fm?ctx.core:ctx.core-ctx.member_cores,fm?ctx.member_cores:28U-ctx.member_cores);
    if(!range.count)return;
    EP_DEVICE_ASSERT(ctx.expert_out!=nullptr);
    // Before pipe.Init no input or wire operation exists. Use 16KiB of the wire
    // arena as temporary DMA staging and compact selected rows to 12B (or 16B
    // with inline Member weight on FM cores) records.
    // FM owns at most 820 rows (820*16B = 13120B <= 22016B). Clos selected rows
    // never need inline weights and stay 12B (<= 18432B <= 22016B).
    static_assert(d::kSendWires==16U,"group4_fast uses the qualified16-wire pipeline");
    constexpr uint32_t batch=512U;
    const bool recordWeight=(DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT!=0) && fm;
    const uint32_t recStride=recordWeight?4U:3U;
    uint32_t heads[16],tails[16],count=0U;
    for(uint32_t i=0;i<16U;++i)heads[i]=tails[i]=UINT32_MAX;
    const auto records=w[d::SendLayout::metadata].ReinterpretCast<uint32_t>();
    for(uint32_t begin=0U;begin<range.count;begin+=batch){
        const uint32_t n=range.count-begin<batch?range.count-begin:batch;
        Read(uint64_t(ctx.row_meta)+uint64_t(range.begin+begin)*32U,w[d::SendLayout::wire],n*32U);
        const auto meta=w[d::SendLayout::wire].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<n;++i){
            const uint32_t b=i*8U,source=meta.GetValue(b),token=meta.GetValue(b+1U),k=meta.GetValue(b+2U);
            EP_DEVICE_ASSERT(source<16U && token<ctx.bs && k<8U);
            const auto route=ClassifySend(ctx.rank,source,meta.GetValue(b+5U));
            if(fm ? (route.kind!=SendKind::Member && route.kind!=SendKind::LocalDirect) : route.kind!=SendKind::ClosDirect)continue;
            EP_DEVICE_ASSERT((count+1U)*recStride*4U<=d::SendLayout::input);
            const uint32_t bucket=fm?((route.kind==SendKind::Member?0U:4U)+(route.target&3U)):route.target;
            records.SetValue(count*recStride,range.begin+begin+i);
            records.SetValue(count*recStride+1U,source|(route.target<<4U)|(token<<8U)|(k<<15U)|(uint32_t(route.kind)<<18U));
            records.SetValue(count*recStride+2U,UINT32_MAX);
            if(recordWeight)records.SetValue(count*recStride+3U,meta.GetValue(b+3U));
            if(heads[bucket]==UINT32_MAX)heads[bucket]=count;
            else records.SetValue(tails[bucket]*recStride+2U,count);
            tails[bucket]=count++;
        }
    }
    if(!count)return;
#if DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE
    const bool useDirectWire=fm || (DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE==2);
    if(useDirectWire){
        if(fm){
            DirectWirePipeline<DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT!=0> pipe(w);
            pipe.Init(count);
            constexpr uint32_t kStride=(DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT!=0)?4U:3U;
            for(uint32_t step=0U;step<3U;++step)SendListDirect<kStride>(ctx,bank,records,heads[MemberTarget(ctx.rank,ctx.core,step)&3U],pipe);
            for(uint32_t step=0U;step<4U;++step)SendListDirect<kStride>(ctx,bank,records,heads[4U+((ctx.rank+ctx.core+step)&3U)],pipe);
            pipe.Finish();
        }else{
            DirectWirePipeline<false> pipe(w);
            pipe.Init(count);
            for(uint32_t g=0U;g<3U;++g)for(uint32_t t=0U;t<4U;++t)SendListDirect<3U>(ctx,bank,records,heads[ClosTarget(ctx.rank,g,t)],pipe);
            pipe.Finish();
        }
        return;
    }
#endif
#if DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT
    if(fm){
        d::InlineTailSendPipeline pipe(w);pipe.Init();
        for(uint32_t step=0U;step<3U;++step)SendList<4U>(ctx,bank,records,heads[MemberTarget(ctx.rank,ctx.core,step)&3U],pipe);
        pipe.Flush();
        for(uint32_t step=0U;step<4U;++step)SendList<4U>(ctx,bank,records,heads[4U+((ctx.rank+ctx.core+step)&3U)],pipe);
        pipe.Finish();
        return;
    }
#endif
    d::SendPipeline pipe(w);pipe.Init();
    if(fm){
        for(uint32_t step=0U;step<3U;++step)SendList<3U>(ctx,bank,records,heads[MemberTarget(ctx.rank,ctx.core,step)&3U],pipe);
        pipe.Flush();
        for(uint32_t step=0U;step<4U;++step)SendList<3U>(ctx,bank,records,heads[4U+((ctx.rank+ctx.core+step)&3U)],pipe);
    }else{
        for(uint32_t g=0U;g<3U;++g)for(uint32_t t=0U;t<4U;++t)SendList<3U>(ctx,bank,records,heads[ClosTarget(ctx.rank,g,t)],pipe);
    }
    pipe.Finish();
}
} // namespace deep_ep::ubx_combine_ep16::group4_fast
