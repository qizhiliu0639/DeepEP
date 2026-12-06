// Experimental sender-side 4-rank reduction: 24 send + 16 reduce + 16 final.
#pragma once
#include <kernels/common/core_context.h>
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_io.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16_group4.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_profile.hpp>
namespace deep_ep::ubx_combine_ep16::group4 {
using direct::Input;using direct::Output;using direct::Load;using direct::Store;using direct::Read;using direct::Write;
namespace sync=deep_ep::ubx_ep16;
struct Context {
    const __gm__ uint64_t* bases;
    __gm__ uint8_t *expert,*counts,*meta,*routes,*weights,*out;
    uint32_t rank,bs,rows,core,generation;GroupProfile* profile=nullptr;
};
__aicore__ inline void Acquire(const Context& c,const Bank& b,uint32_t targets,AscendC::LocalTensor<uint8_t> w){
    if(c.generation<3U || !targets)return;
    const auto begin=GroupProfile::Clock();
    for(;;){
        sync::Sync<AscendC::HardEvent::V_MTE2>();
        Load(c.bases[c.rank]+b.Credit(0U),w[L::credit],512U);
        sync::Sync<AscendC::HardEvent::MTE2_V>();
        AscendC::Compares(w[L::mask],w[L::credit].ReinterpretCast<uint32_t>(),c.generation-2U,AscendC::CMPMODE::GE,128U);
        sync::Sync<AscendC::HardEvent::V_S>();
        uint32_t ready=0U;for(uint32_t r=0U;r<16U;++r)if(w[L::mask].GetValue(r)==255U)ready|=1U<<r;
        if((ready&targets)==targets){c.profile->Add(CreditTicks,GroupProfile::Clock()-begin);return;}
    }
}
__aicore__ inline bool Ready(uint64_t raw,uint64_t partial,uint32_t expected,AscendC::LocalTensor<uint8_t>w,GroupProfile* profile){
    const auto begin=GroupProfile::Clock();
    sync::Sync<AscendC::HardEvent::V_MTE2>();
    AscendC::DataCopy(w[L::flags],Input(raw+480U),AscendC::DataCopyParams{120U,1U,15U,0U});
    if(partial)AscendC::DataCopy(w[L::flags+3840U],Input(partial+480U),AscendC::DataCopyParams{60U,1U,15U,0U});
    sync::Sync<AscendC::HardEvent::MTE2_V>();
    // Final has 1440 sampled words, padded with 32 initialized zeros to 1472.
    AscendC::ReduceSum(w[L::sum].ReinterpretCast<float>(),w[L::flags].ReinterpretCast<float>(),
        w[L::work].ReinterpretCast<float>(),64U,partial?23U:15U,8U);
    sync::Sync<AscendC::HardEvent::V_S>();
    const bool ready=w[L::sum].ReinterpretCast<float>().GetValue(0U)==float(expected*120U);
    profile->Ready(begin,ready);return ready;
}
__aicore__ inline void Clear(uint64_t raw,uint32_t slots,AscendC::LocalTensor<uint8_t>w){
    AscendC::DataCopy(Output(raw+480U),w[L::zero],AscendC::DataCopyParams{uint16_t(slots*15U),1U,0U,15U});
}
__aicore__ inline WireHeader ReadPacket(uint64_t raw,AscendC::LocalTensor<uint8_t>w){
    sync::Sync<AscendC::HardEvent::V_MTE2>();
    AscendC::DataCopy(w[L::input],Input(raw),AscendC::DataCopyParams{15U,15U,1U,0U});
    sync::Sync<AscendC::HardEvent::MTE2_S>();sync::Sync<AscendC::HardEvent::MTE2_V>();
    return ReadWireHeader(w[L::input+kRawHeaderUbOffset]);
}
class PacketPipe {
public:
    __aicore__ inline explicit PacketPipe(AscendC::LocalTensor<uint8_t>w,GroupProfile* profile=nullptr):w_(w),profile_(profile){}
    __aicore__ inline void Init(){
        const auto begin=GroupProfile::Clock();
        uint64_t mask[2]={255U,0U};
        for(uint32_t i=0U;i<2U;++i){
            freeV_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
            freeS_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_S>();
            AscendC::Duplicate<float>(w_[L::wire+i*kRawWireBytes+480U].ReinterpretCast<float>(),1.0f,mask,uint8_t(15U),1U,16U);
        }
        sync::Sync<AscendC::HardEvent::V_MTE3>();
        if(profile_)profile_->Add(PipeInitTicks,GroupProfile::Clock()-begin);
    }
    __aicore__ inline void Queue(uint64_t input,uint64_t destination,const WireHeader& h){
        const uint32_t lane=Take();
        const auto begin=GroupProfile::Clock();
        Load(input,w_[L::input+lane*direct::kInputStride],kRawDataBytes);
        sync::Sync<AscendC::HardEvent::MTE2_V>();
        if(profile_)profile_->Add(InputWaitTicks,GroupProfile::Clock()-begin);
        Send(lane,w_[L::input+lane*direct::kInputStride],destination,h);
    }
    __aicore__ inline void Partial(AscendC::LocalTensor<uint8_t> data,uint64_t destination,const WireHeader& h){
        const uint32_t lane=Take();Send(lane,data,destination,h);
    }
    __aicore__ inline void Finish(){
        const auto begin=GroupProfile::Clock();
        for(uint32_t i=0U;i<2U;++i){
            Wait(i);GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_V>(freeV_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_S>(freeS_[i]);
        }
        if(profile_)profile_->Add(SendDrainTicks,GroupProfile::Clock()-begin);
    }
private:
    __aicore__ inline void Wait(uint32_t lane){
        if(used_&(1U<<lane)){
            const auto begin=GroupProfile::Clock();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(freeV_[lane]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(freeS_[lane]);used_&=~(1U<<lane);
            if(profile_)profile_->Add(SlotWaitTicks,GroupProfile::Clock()-begin);
        }
    }
    __aicore__ inline uint32_t Take(){const uint32_t lane=next_++&1U;Wait(lane);return lane;}
    __aicore__ inline void Send(uint32_t lane,AscendC::LocalTensor<uint8_t> data,uint64_t destination,const WireHeader& h){
        const auto begin=GroupProfile::Clock();
        auto wire=w_[L::wire+lane*kRawWireBytes];
        const auto dst=wire.ReinterpretCast<int32_t>(),src=data.ReinterpretCast<int32_t>();
        // Copy only data, never the 32B Scalar header in the last fragment.
        AscendC::Copy(dst,src,uint64_t(64U),uint8_t(15U),{1U,1U,16U,15U});
        AscendC::Copy(dst[64U],src[64U],uint64_t(56U),uint8_t(14U),{1U,1U,16U,15U});
        AscendC::Copy(dst[14U*128U+64U],src[14U*120U+64U],uint64_t(48U),uint8_t(1U),{1U,1U,16U,15U});
        WriteWireHeader(wire[kRawHeaderPhysical],h);
        sync::Sync<AscendC::HardEvent::S_MTE3>();sync::Sync<AscendC::HardEvent::V_MTE3>();
        if(profile_){profile_->Add(PackTicks,GroupProfile::Clock()-begin);profile_->Send();}
        Store(destination,wire,kRawWireBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(freeV_[lane]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(freeS_[lane]);used_|=1U<<lane;
    }
    AscendC::LocalTensor<uint8_t>w_;GroupProfile* profile_;int32_t freeV_[2],freeS_[2];uint32_t next_=0U,used_=0U;
};
__aicore__ inline void SendRows(const Context& c,const Bank& b,AscendC::LocalTensor<uint8_t>w){
    const auto begin=GroupProfile::Clock();
    const auto range=SplitRange(c.rows,c.core,kSend);c.profile->Set(Tasks,range.count);if(!range.count)return;
    EP_DEVICE_ASSERT(range.count<=direct::kMaxRowsPerSender);
    Read(uint64_t(c.meta)+uint64_t(range.begin)*32U,w[L::metadata],range.count*32U);
    const auto meta=w[L::metadata].ReinterpretCast<uint32_t>();
    uint32_t head[16],tail[16];for(uint32_t r=0U;r<16U;++r)head[r]=tail[r]=UINT32_MAX;
    uint32_t targets=0U;
    for(uint32_t i=0U;i<range.count;++i){
        const uint32_t s=meta.GetValue(i*8U),t=meta.GetValue(i*8U+1U),k=meta.GetValue(i*8U+2U);
        EP_DEVICE_ASSERT(s<16U && t<c.bs && k<8U && meta.GetValue(i*8U+7U)==plan::kSignature);
        const plan::Plan p{meta.GetValue(i*8U+5U),meta.GetValue(i*8U+6U)};
        const uint32_t group=c.rank/4U,mask=plan::Mask(p,group);
        EP_DEVICE_ASSERT(mask&(1U<<k));
        const uint32_t target=plan::Reduce(s,group,mask)?group*4U+plan::Lane(p,group):s;
        targets|=1U<<target;meta.SetValue(i*8U+7U,UINT32_MAX);
        if(head[target]==UINT32_MAX)head[target]=i;else meta.SetValue(tail[target]*8U+7U,i);
        tail[target]=i;
    }
    c.profile->Add(MetadataTicks,GroupProfile::Clock()-begin);
    Acquire(c,b,targets,w);PacketPipe pipe(w,c.profile);pipe.Init();
    for(uint32_t step=0U;step<16U;++step){
        const uint32_t target=direct::Target(c.rank,c.core,step);
        for(uint32_t i=head[target];i!=UINT32_MAX;i=meta.GetValue(i*8U+7U)){
            const uint32_t s=meta.GetValue(i*8U),t=meta.GetValue(i*8U+1U),k=meta.GetValue(i*8U+2U);
            const plan::Plan p{meta.GetValue(i*8U+5U),meta.GetValue(i*8U+6U)};
            const bool reduce=plan::Reduce(s,c.rank/4U,plan::Mask(p,c.rank/4U));
            const uint64_t dest=c.bases[target]+(reduce?b.Inbox(s,t,k):b.Raw(t,k));
            pipe.Queue(uint64_t(c.expert)+uint64_t(range.begin+i)*kRawDataBytes,dest,
                WireHeader{kWireVersion,s,t,1U<<k,kKindRawBf16,meta.GetValue(i*8U+3U),c.rank,0U});
        }
    }
    pipe.Finish();
}
__aicore__ inline void ReduceGroups(const Context& c,const Bank& b,AscendC::LocalTensor<uint8_t>w){
    const auto begin=GroupProfile::Clock();
    const uint32_t ordinal=c.core-kSend;
    const auto range=SplitRange(c.rows,ordinal,kReduce);if(!range.count)return;
    EP_DEVICE_ASSERT(range.count<=1024U);
    Read(uint64_t(c.meta)+uint64_t(range.begin)*32U,w[L::metadata],range.count*32U);
    const auto meta=w[L::metadata].ReinterpretCast<uint32_t>(),pending=w[L::pending].ReinterpretCast<uint32_t>();
    uint32_t left=0U,targets=0U;
    for(uint32_t i=0U;i<range.count;++i){
        EP_DEVICE_ASSERT(meta.GetValue(i*8U+7U)==plan::kSignature);
        const uint32_t s=meta.GetValue(i*8U),t=meta.GetValue(i*8U+1U),k=meta.GetValue(i*8U+2U),group=c.rank/4U;
        EP_DEVICE_ASSERT(s<16U && t<c.bs && k<8U);
        const plan::Plan p{meta.GetValue(i*8U+5U),meta.GetValue(i*8U+6U)};
        const uint32_t mask=plan::Mask(p,group);
        if(plan::Reduce(s,group,mask) && plan::First(mask)==k){
            EP_DEVICE_ASSERT(plan::Lane(p,group)==(c.rank&3U));
            pending.SetValue(left*4U,s);pending.SetValue(left*4U+1U,t);pending.SetValue(left*4U+2U,mask);
            ++left;targets|=1U<<s;
        }
    }
    c.profile->Add(MetadataTicks,GroupProfile::Clock()-begin);c.profile->Set(Tasks,left);
    if(!left)return;
    Acquire(c,b,targets,w);PacketPipe pipe(w,c.profile);pipe.Init();uint32_t scan=0U;
    while(left){
        const uint32_t s=pending.GetValue(scan*4U),t=pending.GetValue(scan*4U+1U),mask=pending.GetValue(scan*4U+2U);
        const uint64_t input=c.bases[c.rank]+b.Inbox(s,t,0U);
        if(Ready(input,0U,plan::Count(mask),w,c.profile)){
            bool first=true;
            for(uint32_t k=0U;k<8U;++k)if(mask&(1U<<k)){
                const auto readBegin=GroupProfile::Clock();
                const WireHeader h=ReadPacket(input+uint64_t(k)*kRawWireBytes,w);
                c.profile->Add(ReadRawTicks,GroupProfile::Clock()-readBegin);c.profile->Add(RawPackets,1U);
                const auto vectorBegin=GroupProfile::Clock();
                EP_DEVICE_ASSERT(h.version==kWireVersion && h.source==s && h.token==t && h.covered_mask==(1U<<k) && h.kind==kKindRawBf16 && h.reserved0/4U==c.rank/4U);
                AccumulateWeightedBf16(w[L::acc].ReinterpretCast<float>(),w[L::cast].ReinterpretCast<float>(),
                    w[L::input].ReinterpretCast<bfloat16_t>(),BitsToFloat(h.weight_bits),first);first=false;
                c.profile->Add(VectorTicks,GroupProfile::Clock()-vectorBegin);
            }
            const auto partialBegin=GroupProfile::Clock();
            AscendC::Cast(w[L::product].ReinterpretCast<bfloat16_t>(),w[L::acc].ReinterpretCast<float>(),AscendC::RoundMode::CAST_RINT,kHidden);
            AscendC::PipeBarrier<PIPE_V>();
            pipe.Partial(w[L::product],c.bases[s]+b.Partial(t,c.rank/4U),
                WireHeader{kWireVersion,s,t,mask,kKindPartialBf16,0U,c.rank/4U,2U});
            c.profile->Add(PartialTicks,GroupProfile::Clock()-partialBegin);c.profile->Add(Partials,1U);
            const auto clearBegin=GroupProfile::Clock();Clear(input,8U,w);
            c.profile->Add(ClearTicks,GroupProfile::Clock()-clearBegin);
            --left;for(uint32_t j=0U;j<3U;++j)pending.SetValue(scan*4U+j,pending.GetValue(left*4U+j));
        }else ++scan;
        if(scan>=left)scan=0U;
    }
    pipe.Finish();
}
__aicore__ inline void Final(const Context& c,const Bank& b,AscendC::LocalTensor<uint8_t>w){
    const auto begin=GroupProfile::Clock();
    const auto range=SplitRange(c.bs,c.core-kSend-kReduce,kFinal);c.profile->Set(Tasks,range.count);
    Read(uint64_t(c.routes),w[L::routes],c.bs*32U);Read(uint64_t(c.weights),w[L::weights],c.bs*32U);
    const auto routes=w[L::routes].ReinterpretCast<uint32_t>(),weights=w[L::weights].ReinterpretCast<uint32_t>();
    const auto pending=w[L::pending].ReinterpretCast<uint32_t>();
    for(uint32_t i=0U;i<range.count;++i)pending.SetValue(i,range.begin+i);
    c.profile->Add(MetadataTicks,GroupProfile::Clock()-begin);
    uint32_t left=range.count,scan=0U;
    while(left){
        const auto planBegin=GroupProfile::Clock();
        const uint32_t t=pending.GetValue(scan);uint32_t experts[8];
        for(uint32_t k=0U;k<8U;++k)experts[k]=routes.GetValue(t*8U+k);
        const auto p=plan::Build(experts);uint32_t raw=0U,partials=0U,valid=0U;
        for(uint32_t g=0U;g<4U;++g){const uint32_t m=plan::Mask(p,g);valid|=m;if(plan::Reduce(c.rank,g,m))partials|=1U<<g;else raw|=m;}
        const uint64_t input=c.bases[c.rank]+b.Raw(t,0U),partial=c.bases[c.rank]+b.Partial(t,0U);
        const uint32_t expected=plan::Count(raw)+plan::Count(partials);
        c.profile->Add(PlanTicks,GroupProfile::Clock()-planBegin);
        if(!expected || Ready(input,partial,expected,w,c.profile)){
            bool first=true;uint32_t consumed=0U;
            for(uint32_t k=0U;k<8U;++k)if(raw&(1U<<k)){
                const auto readBegin=GroupProfile::Clock();
                const WireHeader h=ReadPacket(input+uint64_t(k)*kRawWireBytes,w);
                c.profile->Add(ReadRawTicks,GroupProfile::Clock()-readBegin);c.profile->Add(RawPackets,1U);
                const auto vectorBegin=GroupProfile::Clock();
                EP_DEVICE_ASSERT(h.version==kWireVersion && h.source==c.rank && h.token==t && h.covered_mask==(1U<<k) && h.kind==kKindRawBf16 && h.weight_bits==weights.GetValue(t*8U+k));
                AccumulateWeightedBf16(w[L::acc].ReinterpretCast<float>(),w[L::cast].ReinterpretCast<float>(),w[L::input].ReinterpretCast<bfloat16_t>(),BitsToFloat(h.weight_bits),first);
                c.profile->Add(VectorTicks,GroupProfile::Clock()-vectorBegin);
                first=false;consumed|=1U<<k;
            }
            for(uint32_t g=0U;g<4U;++g)if(partials&(1U<<g)){
                const auto readBegin=GroupProfile::Clock();
                const WireHeader h=ReadPacket(partial+uint64_t(g)*kRawWireBytes,w);const uint32_t m=plan::Mask(p,g);
                c.profile->Add(ReadRawTicks,GroupProfile::Clock()-readBegin);c.profile->Add(Partials,1U);
                const auto vectorBegin=GroupProfile::Clock();
                EP_DEVICE_ASSERT(h.version==kWireVersion && h.source==c.rank && h.token==t && h.covered_mask==m && h.kind==kKindPartialBf16 && h.reserved0==g && h.reserved1==2U && (consumed&m)==0U);
                AccumulateWeightedBf16(w[L::acc].ReinterpretCast<float>(),w[L::cast].ReinterpretCast<float>(),w[L::input].ReinterpretCast<bfloat16_t>(),1.0f,first);
                c.profile->Add(VectorTicks,GroupProfile::Clock()-vectorBegin);
                first=false;consumed|=m;
            }
            EP_DEVICE_ASSERT(consumed==valid);
            if(first)AscendC::Duplicate(w[L::output].ReinterpretCast<uint32_t>(),uint32_t(0U),kHidden/2U);
            else AscendC::Cast(w[L::output].ReinterpretCast<bfloat16_t>(),w[L::acc].ReinterpretCast<float>(),AscendC::RoundMode::CAST_RINT,kHidden);
            sync::Sync<AscendC::HardEvent::V_MTE3>();Store(uint64_t(c.out)+uint64_t(t)*kRawDataBytes,w[L::output],kRawDataBytes);
            // One output slot: drain before its next Cast/Duplicate, and clear async.
            sync::Sync<AscendC::HardEvent::MTE3_V>();
            const auto clearBegin=GroupProfile::Clock();Clear(input,8U,w);Clear(partial,4U,w);
            c.profile->Add(ClearTicks,GroupProfile::Clock()-clearBegin);
            --left;pending.SetValue(scan,pending.GetValue(left));
        }else ++scan;
        if(scan>=left)scan=0U;
    }
}
template<uint32_t UbBytes>
__aicore__ inline void Run(__gm__ uint8_t* expert,__gm__ uint8_t* counts,__gm__ uint8_t* meta,
    __gm__ uint8_t* routes,__gm__ uint8_t* weights,__gm__ uint8_t* out,__gm__ uint8_t* peers,
    int32_t rank,int32_t bs,int32_t capacityRows,int64_t peerBytes,CoreContext core,__gm__ uint8_t* profileOut=nullptr){
    const auto entry=GroupProfile::Clock();
    static_assert(L::bytes<=UbBytes);
    EP_DEVICE_ASSERT(core.count==56U && rank>=0 && rank<16 && (bs==32 || bs==64 || bs==128));
    EP_DEVICE_ASSERT(capacityRows>=0 && uint64_t(peerBytes)>=2U*ubx::kWindowBytes);
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
    constexpr uint32_t profileOffset=(L::bytes+511U)/512U*512U;
    static_assert(profileOffset+512U<=UbBytes);pipe.InitBuffer(buffer,profileOffset+512U);
#else
    pipe.InitBuffer(buffer,L::bytes);
#endif
    auto w=buffer.Get<uint8_t>();GroupProfile profile;
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
    profile.Init(w[profileOffset],entry);
#endif
    profile.Set(Rank,uint32_t(rank));profile.Set(Core,core.index);profile.Set(Bs,uint32_t(bs));
    profile.Set(Role,core.index<kSend?0U:(core.index<kSend+kReduce?1U:2U));
    Context c{reinterpret_cast<const __gm__ uint64_t*>(peers),expert,counts,meta,routes,weights,out,uint32_t(rank),uint32_t(bs),0U,core.index,0U};
    c.profile=&profile;
    const uint64_t state=c.bases[c.rank]+kStateBase+uint64_t(c.core)*512U;
    Read(state,w[L::scratch],32U);const uint32_t previous=w[L::scratch].ReinterpretCast<uint32_t>().GetValue(0U);EP_DEVICE_ASSERT(previous!=UINT32_MAX);
    c.generation=previous+1U;const Bank bank(c.generation);profile.Set(Generation,c.generation);profile.Mark(Prepared);
    if(c.generation>=2U && c.core<16U){
        auto stamp=w[L::stamp].ReinterpretCast<uint32_t>();for(uint32_t i=0U;i<8U;++i)stamp.SetValue(i,c.generation-1U);
        sync::Sync<AscendC::HardEvent::S_MTE3>();Store(c.bases[c.core]+Bank(c.generation-1U).Credit(c.rank),w[L::stamp],32U);
    }
    AscendC::Duplicate(w[L::zero].ReinterpretCast<float>(),0.0f,960U);
    AscendC::Duplicate(w[L::flags].ReinterpretCast<float>(),0.0f,1536U);
    sync::Sync<AscendC::HardEvent::V_MTE3>();
    Read(uint64_t(c.counts)+383U*4U,w[L::scratch],4U);c.rows=w[L::scratch].ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(c.rows<=uint32_t(capacityRows) && c.rows<=direct::kMaxLocalRows);
    profile.Mark(RoleBegin);
    if(c.core<kSend)SendRows(c,bank,w);else if(c.core<kSend+kReduce)ReduceGroups(c,bank,w);else Final(c,bank,w);
    profile.Mark(RoleEnd);
    auto stamp=w[L::scratch].ReinterpretCast<uint32_t>();for(uint32_t i=0U;i<8U;++i)stamp.SetValue(i,c.generation);
    Write(state,w[L::scratch],32U);profile.Mark(StateEnd);
#ifdef DEEPEP_UBX_EP16_GROUP4_PROFILE
    profile.Mark(ExportBegin);
    Write(uint64_t(profileOut)+(uint64_t(c.generation%ProfileRing)*56U+c.core)*512U,w[profileOffset],512U);
#else
    (void)profileOut;
#endif
}
} // namespace deep_ep::ubx_combine_ep16::group4
