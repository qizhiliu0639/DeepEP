#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_compact_recv.hpp>
#include <deep_ep/impls/ep/ubx_ep16/quant_pipeline_receiver_engine.h>
#include <deep_ep/impls/ep/ubx_ep16/smooth_quant_fused.h>
#include <deep_ep/impls/ep/ubx_ep16/smooth_core_split.h>
namespace deep_ep::ubx_dispatch_ep16 {
struct SmoothQuantPipelineIo : SmoothCompactReceiverIo {
    static constexpr uint32_t raw0=CompactUb::raw,raw1=CompactUb::fp32;
    int32_t loadReady[2],rawConsumed[2],outputConsumed[2];
    uint32_t loading=0U,consumed=0U,outputs=0U;
    static_assert(raw0+7680U<=raw1 && raw1+7680U<=CompactUb::coeff);
    __aicore__ inline void Begin() {
        for(uint32_t i=0U;i<2U;++i) {
            loadReady[i]=pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
            rawConsumed[i]=pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
            outputConsumed[i]=pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        }
    }
    __aicore__ inline void Resident(uint32_t expert) {
        // A coefficient switch is a segment boundary, never a cross-expert prefetch.
        EP_DEVICE_ASSERT(loading==0U);
        SmoothCompactReceiverIo::Resident(expert);
    }
    __aicore__ inline void SubmitRaw(uint32_t slot,uint32_t task) {
        EP_DEVICE_ASSERT(!(loading&(1U<<slot)));
        if(consumed&(1U<<slot)) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(rawConsumed[slot]);
            consumed&=~(1U<<slot);
        }
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(recv+uint64_t(task)*8192U),8192U);
        AscendC::DataCopyPad(w[slot?raw1:raw0],gm,
            AscendC::DataCopyExtParams{16U,480U,32U,0U,0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loadReady[slot]);loading|=1U<<slot;
    }
    __aicore__ inline void Consume(uint32_t rawSlot,uint32_t outputSlot,uint32_t row) {
        EP_DEVICE_ASSERT(loading&(1U<<rawSlot));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loadReady[rawSlot]);loading&=~(1U<<rawSlot);
        const float maximum=u::smooth::FusedSmoothMaximum(w[rawSlot?raw1:raw0],w[CompactUb::coeff],
            w[CompactUb::work],w[CompactUb::reduceScalar],3584U);
        // Front VF and V_S have consumed this raw. Its release notification is
        // separate from the back VF, so next MTE2 need not wait for narrowing.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(rawConsumed[rawSlot]);consumed|=1U<<rawSlot;
        float alpha=0.0f,dequant=0.0f;
        if(maximum>0.0f){alpha=127.0f/maximum;dequant=1.0f/alpha;}
        // Only the back VF writes q/scale. Front reduction is free to overlap
        // the previous MTE3 read of this output slot, including the zero case.
        if(outputs&(1U<<outputSlot)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputConsumed[outputSlot]);
            outputs&=~(1U<<outputSlot);
        }
        const auto q=w[CompactUb::q+outputSlot*3584U];
        if(maximum>0.0f)u::smooth::FusedSmoothNarrow(q,w[CompactUb::work],alpha,3584U);
        else AscendC::Duplicate(q.ReinterpretCast<uint32_t>(),uint32_t(0),896U);
        const auto scale=w[CompactUb::scale+outputSlot*32U];
        AscendC::Duplicate(scale.ReinterpretCast<float>(),dequant,8U);
        u::Sync<AscendC::HardEvent::V_MTE3>();
        CopyOutGm(uint64_t(ctx.expand_x)+uint64_t(row)*3584U,q,3584U);
        CopyOutGm(uint64_t(ctx.dynamic_scales)+uint64_t(row)*4U,scale,4U);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputConsumed[outputSlot]);outputs|=1U<<outputSlot;
    }
    __aicore__ inline void Finish() {
        EP_DEVICE_ASSERT(loading==0U);
        for(uint32_t i=0U;i<2U;++i)if(consumed&(1U<<i))
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(rawConsumed[i]);
        u::Sync<AscendC::HardEvent::MTE2_S>();
        for(uint32_t i=0U;i<2U;++i)if(outputs&(1U<<i))
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputConsumed[i]);
        u::Sync<AscendC::HardEvent::V_S>();
        for(uint32_t i=0U;i<2U;++i) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(loadReady[i]);
            pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(rawConsumed[i]);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(outputConsumed[i]);
        }
        consumed=outputs=0U;
    }
};
__aicore__ inline void RunSmoothProbeQuantReceiver(DispatchContext& ctx,uint32_t core,
    const u::smooth::CompactBf16BankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    using L=SmoothCompactReceiverUb;
    const uint64_t local=uint64_t(ctx.view.local_ptr());
    WaitZeroCounts(local+mem.countRecv,w,w[L::control],epoch);
    u::SmallCountPrefix384(w,w[L::prefix]);u::Sync<AscendC::HardEvent::V_S>();
    const auto prefix=w[L::prefix].ReinterpretCast<uint32_t>();
    const uint32_t total=prefix.GetValue(383U);EP_DEVICE_ASSERT(total<=16U*mem.bs*8U);
    if(core==u::smooth::CompactCoreSplit::metadataCore) {
        const auto totals=w[L::totals].ReinterpretCast<int64_t>();uint32_t previous=0U;
        for(uint32_t e=0U;e<24U;++e) {
            const uint32_t inclusive=prefix.GetValue(e*16U+15U);
            totals.SetValue(e,int64_t(inclusive-previous));previous=inclusive;
        }
        // Probe publication: neither prefix nor totals is modified afterwards.
        // Empty metadata owner still completes them at the entry's final MTE3_S.
        u::Sync<AscendC::HardEvent::V_MTE3>();u::Sync<AscendC::HardEvent::S_MTE3>();
        CopyOutGm(uint64_t(ctx.send_counts),w[L::prefix],1536U);
        CopyOutGm(uint64_t(ctx.expert_token_nums),w[L::totals],192U);
    }
    const auto range=u::smooth::CompactCoreSplit::ReceiverRange(total,core);EP_DEVICE_ASSERT(range.tasks<=512U);
    u::SmallReceiveTasks384(w[L::prefix],w[L::tasks],range.begin,range.tasks,mem.bs);
    u::Sync<AscendC::HardEvent::V_S>();epoch.ReleaseInput();
    SmoothQuantPipelineIo io{{w,GetTPipePtr(),ctx,epoch,local+mem.recv}};io.Begin();
    u::smooth::ReceiveProbeQuantFused(io,range.begin,range.tasks,mem.bs);io.Finish();
}
}
