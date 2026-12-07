#pragma once
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_control_config.h>
#include <deep_ep/impls/ep/ubx_combine_ep16_pair2_strict_io.hpp>
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_profile.h>
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_receiver_plan.h>
namespace deep_ep::ubx_combine_ep16::pair2_strict {
// Compact ordering over only this core's at-most28 tasks. Zero/local-empty
// controls remain tasks: ordering must not depend on local RowMeta presence.
__aicore__ inline uint32_t PendingKey(uint32_t slot,uint32_t ordinal,uint32_t bs,uint32_t rank){
    const uint32_t task=ordinal+slot*28U,source=plan::TaskSource(task/bs,rank);
    const uint32_t group=((source/4U)+4U-(rank/4U)-1U)&3U,lane=(source+16U-rank)&3U;
    return (group*4U+lane)*kMaxBs+task%bs;
}
__aicore__ inline uint32_t BuildPending(AscendC::LocalTensor<uint32_t> pending,uint32_t ordinal,uint32_t bs,uint32_t rank){
    uint32_t count=0U;
    for(uint32_t task=ordinal;task<6U*bs;task+=28U){
        const uint32_t slot=task/28U,key=PendingKey(slot,ordinal,bs,rank);
        uint32_t i=count++;
        while(i && PendingKey(pending.GetValue(i-1U),ordinal,bs,rank)>key){pending.SetValue(i,pending.GetValue(i-1U));--i;}
        pending.SetValue(i,slot);
    }
    return count;
}
// One set of input/output events spans M4 and M5; output slots retire lazily.
class Receiver {
public:
    __aicore__ inline Receiver(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t> w)
        :ctx_(ctx),bank_(bank),w_(w){}
    __aicore__ inline void Init(){
        using L=RecvLayout;
        Read(uint64_t(ctx_.source_plan),w_[L::plans],ctx_.bs*4U);
        Read(uint64_t(ctx_.source_weights),w_[L::weights],ctx_.bs*32U);
        AscendC::Duplicate(w_[L::zero].ReinterpretCast<float>(),0.0f,kFlagWords);
        AscendC::Duplicate(w_[L::bf16+kRawDataBytes].ReinterpretCast<uint32_t>(),uint32_t(0),8U);
        uint64_t mask[2]={0xffU,0U};
        for(uint32_t i=0;i<kOutputSlots;++i){
            AscendC::Duplicate<float>(w_[L::output+i*kPacketBytes+480U].ReinterpretCast<float>(),1.0f,mask,uint8_t(15U),1U,16U);
            outputFree_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputFree_[i]);
        }
        for(uint32_t i=0;i<kLanes;++i){
            inputFree_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
            inputReady_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputFree_[i]);
        }
        probeFree_=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
    }
    __aicore__ inline void PartialStage(uint32_t ordinal){
        P2_MARK(ctx_,PartialBegin);const uint64_t metadataBegin=P2_CLOCK(ctx_);
        using L=RecvLayout;
        AscendC::Duplicate(w_[L::rows].ReinterpretCast<uint32_t>(),kNoRow,kTaskSlots*8U);
        if constexpr(kCacheControl)AscendC::Duplicate(w_[L::owners].ReinterpretCast<uint32_t>(),UINT32_MAX,kTaskSlots);
        sync::Sync<AscendC::HardEvent::V_S>();
        const auto table=w_[L::rows].ReinterpretCast<uint32_t>();
        for(uint32_t begin=0U;begin<ctx_.local_rows;begin+=kMetadataBatch){
            const uint32_t n=ctx_.local_rows-begin<kMetadataBatch?ctx_.local_rows-begin:kMetadataBatch;
            P2_COUNT(ctx_,MetadataRows,n);P2_COUNT(ctx_,MetadataReads,1U);
            Read(uint64_t(ctx_.row_meta)+uint64_t(begin)*32U,w_[L::metadata],n*32U);
            sync::Sync<AscendC::HardEvent::S_V>();
            deep_ep::ubx_ep16::BuildPair2ReceiverRows(w_[L::metadata],n,begin,ctx_.bs,ctx_.rank,ordinal,w_[L::rows],w_[L::scratch]);
            sync::Sync<AscendC::HardEvent::V_S>();
            EP_DEVICE_ASSERT(w_[L::scratch].ReinterpretCast<uint32_t>().GetValue(0U)==0U);
        }
        auto pending=w_[L::pending].ReinterpretCast<uint32_t>();
        uint32_t left=BuildPending(pending,ordinal,ctx_.bs,ctx_.rank);
        P2_ADD(ctx_,PartialMetadataTicks,metadataBegin);
        uint32_t scan=0U;
        while(left){
            const uint32_t slot=pending.GetValue(scan),task=ordinal+slot*28U;
            const uint32_t source=plan::TaskSource(task/ctx_.bs,ctx_.rank),token=task%ctx_.bs;
            uint32_t word=0U;
            if(!(kCacheControl?CachedControl(source,token,slot,word):Control(source,token,word))){if(++scan>=left)scan=0U;continue;}
            const uint32_t mask=word&255U,fm=(word>>8U)&255U;
            EP_DEVICE_ASSERT((word&0xffff0000U)==0U && (fm&~mask)==0U);
            bool done=!fm;
            bool rawReady=false;
            if(fm){
                const uint64_t probeBegin=P2_CLOCK(ctx_);
                rawReady=Ready(ctx_.peer_bases[ctx_.rank]+bank_.Member(source,token,0U),fm);
                P2_INTERVAL(ctx_,PartialProbeTicks,PartialEmptyTicks,probeBegin,rawReady);
            }
            if(rawReady){
                P2_READY(ctx_,true);
                const uint64_t reduceBegin=P2_CLOCK(ctx_);
                for(uint32_t k=0U;k<8U;++k){
                    const bool local=table.GetValue(slot*8U+k)!=kNoRow;
                    EP_DEVICE_ASSERT(local==bool((mask&~fm)&(1U<<k)));
                }
                if(!(mask&(mask-1U)))Forward(source,token,plan::Anchor(mask));
                else {
                    w_[L::words].ReinterpretCast<uint32_t>().SetValue(slot,plan::Anchor(mask)<<8U);
                    // Control weights were acquired in this successful iteration.
                    if constexpr(!kCacheControl){
                        const uint64_t weightsBegin=P2_CLOCK(ctx_);
                        Read(ctx_.peer_bases[ctx_.rank]+bank_.Control(source,token)+plan::ControlLayout::Weight(token),w_[L::ownerWeights+slot*32U],32U);
                        P2_ADD(ctx_,OwnerPrefetchTicks,weightsBegin);P2_COUNT(ctx_,WeightTasks,1U);
                    }
                    Reduce(source,token,mask,slot,true);
                }
                P2_ADD(ctx_,PartialReduceTicks,reduceBegin);P2_COUNT(ctx_,PartialTasks,1U);
                done=true;
            }
            if(done){for(uint32_t i=scan+1U;i<left;++i)pending.SetValue(i-1U,pending.GetValue(i));--left;}else ++scan;
            if(scan>=left)scan=0U;
        }
        P2_MARK(ctx_,PartialEnd);
    }
    __aicore__ inline void FinalStage(uint32_t ordinal,uint32_t cores){
        P2_MARK(ctx_,FinalBegin);
        using L=RecvLayout;
        const WorkRange range=SplitRange(ctx_.bs,ordinal,cores);
        auto pending=w_[L::pending].ReinterpretCast<uint32_t>();
        for(uint32_t i=0;i<range.count;++i)pending.SetValue(i,range.begin+i);
        uint32_t left=range.count,scan=0U;
        while(left){
            const uint32_t token=pending.GetValue(scan);
            const uint32_t valid=w_[L::plans].ReinterpretCast<uint32_t>().GetValue(token)&255U;
            const uint64_t probeBegin=P2_CLOCK(ctx_);
            const bool ready=Ready(ctx_.peer_bases[ctx_.rank]+bank_.Raw(token,0U),valid);
            P2_INTERVAL(ctx_,FinalProbeTicks,FinalEmptyTicks,probeBegin,ready);
            if(ready){
                P2_READY(ctx_,false);const uint64_t reduceBegin=P2_CLOCK(ctx_);
                Reduce(ctx_.rank,token,valid,0U,false);
                P2_ADD(ctx_,FinalReduceTicks,reduceBegin);P2_COUNT(ctx_,FinalTasks,1U);
                pending.SetValue(scan,pending.GetValue(--left));
            }else ++scan;
            if(scan>=left)scan=0U;
        }
        P2_MARK(ctx_,FinalEnd);
    }
    __aicore__ inline void Finish(){
        for(uint32_t i=0;i<kLanes;++i){
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputFree_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(inputFree_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReady_[i]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(probeFree_);
        for(uint32_t i=0;i<kOutputSlots;++i){
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputFree_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_V>(outputFree_[i]);
        }
        sync::Sync<AscendC::HardEvent::MTE3_S>();
    }
private:
    __aicore__ inline bool CachedControl(uint32_t source,uint32_t token,uint32_t slot,uint32_t& word){
        const auto cache=w_[RecvLayout::owners].ReinterpretCast<uint32_t>();
        word=cache.GetValue(slot);
        if(word!=UINT32_MAX)return true;
        if(!Control(source,token,word))return false;
        const uint32_t mask=word&255U,fm=(word>>8U)&255U;
        EP_DEVICE_ASSERT((word&0xffff0000U)==0U && (fm&~mask)==0U);
        if(fm && (mask&(mask-1U))){
            const uint64_t begin=P2_CLOCK(ctx_);
            const auto weights=w_[kControlFrame+plan::ControlLayout::Weight(token)].ReinterpretCast<uint32_t>();
            const auto dst=w_[RecvLayout::ownerWeights+slot*32U].ReinterpretCast<uint32_t>();
            for(uint32_t k=0U;k<8U;++k)dst.SetValue(k,weights.GetValue(k));
            P2_ADD(ctx_,OwnerPrefetchTicks,begin);P2_COUNT(ctx_,WeightTasks,1U);
        }
        cache.SetValue(slot,word);return true;
    }
    __aicore__ inline bool Control(uint32_t source,uint32_t token,uint32_t& word){
        const uint64_t begin=P2_CLOCK(ctx_);P2_COUNT(ctx_,ControlPollCalls,1U);
        const uint64_t address=ctx_.peer_bases[ctx_.rank]+bank_.Control(source,token);
        Read(address+480U,w_[kControlSample],32U);
        const auto stamp=w_[kControlSample].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<8U;++i)if(stamp.GetValue(i)!=ctx_.generation){
            P2_INTERVAL(ctx_,ControlPollTicks,ControlEmptyTicks,begin,false);return false;
        }
        const uint64_t bodyBegin=P2_CLOCK(ctx_);
        Read(address,w_[kControlFrame],480U);
        P2_ADD(ctx_,ControlBodyTicks,bodyBegin);P2_COUNT(ctx_,ControlBodyReads,1U);
        const auto header=w_[kControlFrame].ReinterpretCast<uint32_t>();
        EP_DEVICE_ASSERT(header.GetValue(0U)==plan::ControlLayout::version && header.GetValue(1U)==source);
        EP_DEVICE_ASSERT(header.GetValue(2U)==ctx_.bs && header.GetValue(3U)==token/8U && header.GetValue(4U)==plan::ControlLayout::mode);
        EP_DEVICE_ASSERT(header.GetValue(5U)==0U && header.GetValue(6U)==0U && header.GetValue(7U)==0U);
        word=header.GetValue(8U+(token&7U));P2_ADD(ctx_,ControlPollTicks,begin);return true;
    }
    __aicore__ inline void Forward(uint32_t source,uint32_t token,uint32_t k){
        const uint64_t forwardBegin=P2_CLOCK(ctx_);
        EP_DEVICE_ASSERT(plan::ValidEgress(source,ctx_.rank));
        const uint32_t out=completed_++%kOutputSlots;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputFree_[out]);
        // Previous MTE3 source ownership must also precede a new MTE2 writer.
        sync::Sync<AscendC::HardEvent::V_MTE2>();
        const auto packet=w_[RecvLayout::output+out*kPacketBytes];
        Load(ctx_.peer_bases[ctx_.rank]+bank_.Member(source,token,k),packet,kPacketBytes);
        sync::Sync<AscendC::HardEvent::MTE2_MTE3>();
        Store(ctx_.peer_bases[source]+bank_.Raw(token,k),packet,kPacketBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputFree_[out]);
        AscendC::DataCopy(Output(ctx_.peer_bases[ctx_.rank]+bank_.Member(source,token,k)+480U),w_[RecvLayout::zero],
            AscendC::DataCopyParams{15U,1U,0U,15U});
        P2_ADD(ctx_,ForwardTicks,forwardBegin);P2_COUNT(ctx_,ForwardTasks,1U);
    }

    __aicore__ inline bool Ready(uint64_t address,uint32_t valid){
        if(!valid)return true;
        using L=RecvLayout;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        const auto span=TightSpan(valid);
        AscendC::DataCopy(w_[L::flags],Input(address+uint64_t(span.low)*kPacketBytes+480U),
            AscendC::DataCopyParams{uint16_t(span.count*15U),1U,15U,0U});
        sync::Sync<AscendC::HardEvent::MTE2_V>();
        AscendC::ReduceSum(w_[L::sum].ReinterpretCast<float>(),w_[L::flags].ReinterpretCast<float>(),
            w_[L::work].ReinterpretCast<float>(),uint32_t(8U),span.count*15U,uint32_t(1U));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        sync::Sync<AscendC::HardEvent::V_S>();
        return w_[L::sum].ReinterpretCast<float>().GetValue(0U)==float(plan::Count(valid)*120U);
    }
    __aicore__ inline void Issue(uint32_t source,uint32_t token,uint32_t k,uint32_t slot,bool partial,uint32_t sequence){
        const uint32_t lane=(inputSequence_+sequence)%kLanes;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
        const auto input=w_[RecvLayout::input+lane*kInputStride];
        const uint32_t row=partial?w_[RecvLayout::rows].ReinterpretCast<uint32_t>().GetValue(slot*8U+k):kNoRow;
        const uint64_t loadBegin=P2_CLOCK(ctx_);
        P2_COUNT(ctx_,LocalReads,uint32_t(row!=kNoRow));P2_COUNT(ctx_,RemoteReads,uint32_t(row==kNoRow));
        if(row!=kNoRow)Load(uint64_t(ctx_.expert_out)+uint64_t(row)*kRawDataBytes,input,kRawDataBytes);
        else {
            const uint64_t address=ctx_.peer_bases[ctx_.rank]+(partial?bank_.Member(source,token,k):bank_.Raw(token,k));
            AscendC::DataCopy(input,Input(address),AscendC::DataCopyParams{15U,15U,1U,0U});
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady_[lane]);P2_ADD(ctx_,LoadIssueTicks,loadBegin);
    }
    __aicore__ inline void Reduce(uint32_t source,uint32_t token,uint32_t valid,uint32_t slot,bool partial,bool clearMembers=true){
        using L=RecvLayout;
        uint32_t keys[8],count=0U;
        for(uint32_t k=0;k<8U;++k)if(valid&(1U<<k))keys[count++]=k;
        for(uint32_t i=0;i<count && i<kLanes;++i)Issue(source,token,keys[i],slot,partial,i);
        auto cast=w_[L::cast].ReinterpretCast<float>();
        auto acc=w_[L::acc].ReinterpretCast<float>();
        auto product=w_[L::product].ReinterpretCast<float>();
        const uint32_t partialMask=partial?0U:(w_[L::plans].ReinterpretCast<uint32_t>().GetValue(token)>>8U)&255U;
        for(uint32_t i=0;i<count;++i){
            const uint32_t lane=(inputSequence_+i)%kLanes;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady_[lane]);
            const uint64_t vectorBegin=P2_CLOCK(ctx_);
            AscendC::Cast(cast,w_[L::input+lane*kInputStride].ReinterpretCast<bfloat16_t>(),AscendC::RoundMode::CAST_NONE,kHidden);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
            if(i+kLanes<count)Issue(source,token,keys[i+kLanes],slot,partial,i+kLanes);
            AscendC::PipeBarrier<PIPE_V>();
            const float weight=partial?w_[L::ownerWeights+slot*32U].ReinterpretCast<float>().GetValue(keys[i]):
                ((partialMask&(1U<<keys[i]))!=0U?1.0f:w_[L::weights].ReinterpretCast<float>().GetValue(token*8U+keys[i]));
            if(i==0U)AscendC::Muls(acc,cast,weight,kHidden);
            else {
                AscendC::Muls(product,cast,weight,kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(acc,acc,product,kHidden);
            }
            AscendC::PipeBarrier<PIPE_V>();P2_ADD(ctx_,VectorIssueTicks,vectorBegin);
        }
        inputSequence_+=count;
        const uint32_t out=completed_++%kOutputSlots;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputFree_[out]);
        const auto output=w_[L::output+out*kPacketBytes];
        uint64_t clearAddress;
        if(partial){
            EP_DEVICE_ASSERT(count>0U);
            const uint64_t packBegin=P2_CLOCK(ctx_);
            const auto bf16=w_[L::bf16];
            AscendC::Cast(bf16.ReinterpretCast<bfloat16_t>(),acc,AscendC::RoundMode::CAST_RINT,kHidden);
            AscendC::PipeBarrier<PIPE_V>();
            auto dst=output.ReinterpretCast<int32_t>();auto src=bf16.ReinterpretCast<int32_t>();
            AscendC::Copy(dst,src,uint64_t(64U),uint8_t(15U),{1U,1U,16U,15U});
            AscendC::Copy(dst[64U],src[64U],uint64_t(56U),uint8_t(15U),{1U,1U,16U,15U});
            sync::Sync<AscendC::HardEvent::V_MTE3>();
            P2_ADD(ctx_,PackIssueTicks,packBegin);
            const uint32_t owner=(w_[L::words].ReinterpretCast<uint32_t>().GetValue(slot)>>8U)&7U;
            EP_DEVICE_ASSERT(plan::ValidEgress(source,ctx_.rank));
            const uint64_t outputBegin=P2_CLOCK(ctx_);
            Store(ctx_.peer_bases[source]+bank_.Raw(token,owner),output,kPacketBytes);
            P2_ADD(ctx_,OutputIssueTicks,outputBegin);
            clearAddress=ctx_.peer_bases[ctx_.rank]+bank_.Member(source,token,0U)+480U;
        }else{
            if(count)AscendC::Cast(output.ReinterpretCast<bfloat16_t>(),acc,AscendC::RoundMode::CAST_RINT,kHidden);
            else AscendC::Duplicate(output.ReinterpretCast<uint32_t>(),uint32_t(0),kHidden/2U);
            sync::Sync<AscendC::HardEvent::V_MTE3>();
            const uint64_t outputBegin=P2_CLOCK(ctx_);
            Store(uint64_t(ctx_.y_out)+uint64_t(token)*kRawDataBytes,output,kRawDataBytes);
            P2_ADD(ctx_,OutputIssueTicks,outputBegin);
            clearAddress=ctx_.peer_bases[ctx_.rank]+bank_.Raw(token,0U)+480U;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputFree_[out]);
        const uint64_t clearBegin=P2_CLOCK(ctx_);
        if(!partial || clearMembers){
            uint32_t clearMask=valid;
            if(partial){clearMask=0U;for(uint32_t k=0U;k<8U;++k)
                if((valid&(1U<<k)) && w_[L::rows].ReinterpretCast<uint32_t>().GetValue(slot*8U+k)==kNoRow)clearMask|=1U<<k;}
            const auto span=TightSpan(clearMask);
            if(span.count)AscendC::DataCopy(Output(clearAddress+uint64_t(span.low)*kPacketBytes),w_[L::zero],
                AscendC::DataCopyParams{uint16_t(span.count*15U),1U,0U,15U});
        }
        P2_ADD(ctx_,ClearIssueTicks,clearBegin);
    }
    const Context& ctx_;const Bank& bank_;AscendC::LocalTensor<uint8_t> w_;
    uint32_t inputSequence_=0U,completed_=0U;
    int32_t inputFree_[kLanes],inputReady_[kLanes],outputFree_[kOutputSlots],probeFree_;
};
} // namespace deep_ep::ubx_combine_ep16::pair2_strict
