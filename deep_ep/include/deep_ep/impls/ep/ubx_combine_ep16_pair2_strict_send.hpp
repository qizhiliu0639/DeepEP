#pragma once
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_control_config.h>
#include <deep_ep/impls/ep/ubx_combine_ep16_pair2_strict_io.hpp>
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_profile.h>
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_send.hpp>
namespace deep_ep::ubx_combine_ep16::pair2_strict {
__aicore__ inline void PublishControls(const Context&ctx,const Bank&bank,AscendC::LocalTensor<uint8_t>w){
    if(ctx.core>=6U)return;
    P2_MARK(ctx,ControlBegin);
    const uint32_t target=plan::EgressRank(ctx.core,ctx.rank);
    EP_DEVICE_ASSERT(plan::ValidEgress(ctx.rank,target));
    const Bank remote(ctx.generation,target);
    if constexpr(kBulkPublish){
        // Disjoint live regions inside the qualified wire arena. Publish retires
        // before RunSend initializes or reuses any wire slot.
        constexpr uint32_t masksOffset=8192U,weightsOffset=12288U;
        static_assert(d::kSendWires==16U && weightsOffset+4096U<=d::kSendWires*d::kPacketBytes);
        const auto frames=w[d::SendLayout::wire];
        const auto masks=w[d::SendLayout::wire+masksOffset];
        const auto weights=w[d::SendLayout::wire+weightsOffset];
        sync::Sync<AscendC::HardEvent::S_MTE2>();
        Load(uint64_t(ctx.masks),masks,ctx.bs*6U*4U);
        Load(uint64_t(ctx.source_weights),weights,ctx.bs*32U);
        AscendC::Duplicate(frames.ReinterpretCast<uint32_t>(),uint32_t(0),ctx.bs/8U*128U);
        // Both GM loads and the Vector initializer finish before Scalar fill.
        sync::Sync<AscendC::HardEvent::MTE2_S>();
        sync::Sync<AscendC::HardEvent::V_S>();
        const auto maskWords=masks.ReinterpretCast<uint32_t>();
        const auto weightWords=weights.ReinterpretCast<uint32_t>();
        for(uint32_t block=0U;block<ctx.bs/8U;++block){
            const auto words=frames[block*512U].ReinterpretCast<uint32_t>();
            words.SetValue(0U,plan::ControlLayout::version);words.SetValue(1U,ctx.rank);
            words.SetValue(2U,ctx.bs);words.SetValue(3U,block);words.SetValue(4U,plan::ControlLayout::mode);
            for(uint32_t t=0U;t<8U;++t){
                words.SetValue(8U+t,maskWords.GetValue((block*8U+t)*6U+ctx.core));
                for(uint32_t k=0U;k<8U;++k)words.SetValue(16U+t*8U+k,weightWords.GetValue((block*8U+t)*8U+k));
                words.SetValue(120U+t,ctx.generation);
            }
        }
        sync::Sync<AscendC::HardEvent::S_MTE3>();
        for(uint32_t block=0U;block<ctx.bs/8U;++block){
            Store(ctx.peer_bases[target]+remote.Control(ctx.rank,block*8U),frames[block*512U],512U);
            P2_COUNT(ctx,ControlFrames,1U);
        }
        sync::Sync<AscendC::HardEvent::MTE3_S>();
    }else{
    const auto frame=w[kControlFrame];const auto words=frame.ReinterpretCast<uint32_t>();
    for(uint32_t block=0U;block<ctx.bs/8U;++block){
        // One independent frame source, retired completely before reuse.
        for(uint32_t i=0U;i<128U;++i)words.SetValue(i,0U);
        words.SetValue(0U,plan::ControlLayout::version);words.SetValue(1U,ctx.rank);
        words.SetValue(2U,ctx.bs);words.SetValue(3U,block);words.SetValue(4U,plan::ControlLayout::mode);
        // Source table is token-major6columns. Read8 rows once then gather onecolumn.
        Read(uint64_t(ctx.masks)+uint64_t(block)*8U*6U*4U,w[d::SendLayout::metadata],192U);
        const auto masks=w[d::SendLayout::metadata].ReinterpretCast<uint32_t>();
        for(uint32_t t=0U;t<8U;++t)words.SetValue(8U+t,masks.GetValue(t*6U+ctx.core));
        Read(uint64_t(ctx.source_weights)+uint64_t(block)*256U,frame[64U],256U);
        for(uint32_t i=120U;i<128U;++i)words.SetValue(i,ctx.generation);
        Write(ctx.peer_bases[target]+remote.Control(ctx.rank,block*8U),frame,512U);
        P2_COUNT(ctx,ControlFrames,1U);
    }
    }
    P2_MARK(ctx,ControlEnd);
    (void)bank;
}
enum class SendKind:uint32_t {Skip,Member,LocalDirect,ClosDirect};
struct SendRoute{SendKind kind;uint32_t target;};
__aicore__ inline SendRoute ClassifySend(uint32_t rank,uint32_t source,uint32_t word){
    if(plan::SameGroup(rank,source))return {SendKind::LocalDirect,source};
    if(!plan::SamePlane(rank,source))return {SendKind::Member,rank^2U};
    return {((word>>8U)&255U)?SendKind::Skip:SendKind::ClosDirect,source};
}
__aicore__ inline uint32_t ClosTarget(uint32_t rank,uint32_t groupStep,uint32_t laneStep){
    return (((rank/4U+1U+groupStep)&3U)<<2U)|((rank+laneStep)&3U);
}
__aicore__ inline void SendList(const Context& ctx,const Bank& bank,
    AscendC::LocalTensor<uint32_t> records,uint32_t head,d::SendPipeline& pipe){
    for(uint32_t i=head;i!=UINT32_MAX;i=records.GetValue(i*3U+2U)){
        const uint32_t row=records.GetValue(i*3U),packed=records.GetValue(i*3U+1U);
        const uint32_t source=packed&15U,target=(packed>>4U)&15U,token=(packed>>8U)&127U,k=(packed>>15U)&7U;
        const auto kind=SendKind((packed>>18U)&3U);
        const uint64_t offset=kind==SendKind::Member?Bank(ctx.generation,target).Member(source,token,k):bank.Raw(token,k);
        P2_COUNT(ctx,MemberPackets,uint32_t(kind==SendKind::Member));
        P2_COUNT(ctx,DirectPackets,uint32_t(kind!=SendKind::Member));
        pipe.Queue(uint64_t(ctx.expert_out)+uint64_t(row)*kRawDataBytes,ctx.peer_bases[target]+offset);
    }
}
__aicore__ inline void RunSend(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t>w){
    P2_MARK(ctx,SendBegin);
    EP_DEVICE_ASSERT(ctx.member_cores==16U && ctx.core<28U);
    const uint32_t rows=ctx.local_rows;
    EP_DEVICE_ASSERT(rows<=ctx.capacity_rows && rows<=d::kMaxLocalRows);
    const bool fm=ctx.core<ctx.member_cores;
    const WorkRange range=SplitRange(rows,fm?ctx.core:ctx.core-ctx.member_cores,fm?ctx.member_cores:28U-ctx.member_cores);
    if(!range.count){P2_MARK(ctx,SendEnd);return;}
    EP_DEVICE_ASSERT(ctx.expert_out!=nullptr);
    // Before pipe.Init no input or wire operation exists. Use 16KiB of the wire
    // arena as temporary DMA staging and compact selected rows to12B records.
    // FM owns at most1024 rows. Clos selected rows have no paired FM input,
    // at most6*BS*8 perrank, but a Clos-owned rowrange is at most1366 rows,
    // hence16392B fits the qualified22KiB metadata.
    static_assert(d::kSendWires==16U,"group4_fast uses the qualified16-wire pipeline");
    constexpr uint32_t batch=512U;
    uint32_t heads[16],tails[16],count=0U;
    for(uint32_t i=0;i<16U;++i)heads[i]=tails[i]=UINT32_MAX;
    const auto records=w[d::SendLayout::metadata].ReinterpretCast<uint32_t>();
    const uint64_t metadataBegin=P2_CLOCK(ctx);
    for(uint32_t begin=0U;begin<range.count;begin+=batch){
        const uint32_t n=range.count-begin<batch?range.count-begin:batch;
        Read(uint64_t(ctx.row_meta)+uint64_t(range.begin+begin)*32U,w[d::SendLayout::wire],n*32U);
        P2_COUNT(ctx,MetadataReads,1U);P2_COUNT(ctx,MetadataRows,n);
        const auto meta=w[d::SendLayout::wire].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<n;++i){
            const uint32_t b=i*8U,source=meta.GetValue(b),token=meta.GetValue(b+1U),k=meta.GetValue(b+2U);
            EP_DEVICE_ASSERT(source<16U && token<ctx.bs && k<8U);
            const auto route=ClassifySend(ctx.rank,source,meta.GetValue(b+5U));
            if(fm ? (route.kind!=SendKind::Member && route.kind!=SendKind::LocalDirect) : route.kind!=SendKind::ClosDirect)continue;
            EP_DEVICE_ASSERT((count+1U)*12U<=d::SendLayout::input);
            const uint32_t bucket=fm?((route.kind==SendKind::Member?0U:4U)+(route.target&3U)):route.target;
            records.SetValue(count*3U,range.begin+begin+i);
            records.SetValue(count*3U+1U,source|(route.target<<4U)|(token<<8U)|(k<<15U)|(uint32_t(route.kind)<<18U));
            records.SetValue(count*3U+2U,UINT32_MAX);
            if(heads[bucket]==UINT32_MAX)heads[bucket]=count;
            else records.SetValue(tails[bucket]*3U+2U,count);
            tails[bucket]=count++;
        }
    }
    P2_ADD(ctx,MetadataTicks,metadataBegin);P2_COUNT(ctx,SelectedRows,count);
    if(!count){P2_MARK(ctx,SendEnd);return;}
    d::SendPipeline pipe(w);const uint64_t initBegin=P2_CLOCK(ctx);pipe.Init();P2_ADD(ctx,PipeInitTicks,initBegin);
    if(fm){
        const uint64_t memberBegin=P2_CLOCK(ctx);
        SendList(ctx,bank,records,heads[(ctx.rank^2U)&3U],pipe);
        pipe.Flush();P2_ADD(ctx,MemberIssueTicks,memberBegin);
        const uint64_t localBegin=P2_CLOCK(ctx);
        for(uint32_t step=0U;step<4U;++step)SendList(ctx,bank,records,heads[4U+((ctx.rank+ctx.core+step)&3U)],pipe);
        P2_ADD(ctx,LocalIssueTicks,localBegin);
    }else{
        const uint64_t closBegin=P2_CLOCK(ctx);
        for(uint32_t g=0U;g<3U;++g)for(uint32_t t=0U;t<4U;++t)SendList(ctx,bank,records,heads[ClosTarget(ctx.rank,g,t)],pipe);
        P2_ADD(ctx,ClosIssueTicks,closBegin);
    }
    const uint64_t drainBegin=P2_CLOCK(ctx);pipe.Finish();P2_ADD(ctx,SendDrainTicks,drainBegin);
    P2_MARK(ctx,SendEnd);
}
} // namespace deep_ep::ubx_combine_ep16::pair2_strict
