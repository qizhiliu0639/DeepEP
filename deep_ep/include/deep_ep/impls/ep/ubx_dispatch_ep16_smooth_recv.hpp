#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_recv.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
struct SmoothReceiverIo : ReceiverDeviceIo {
    __aicore__ inline void OutputDense(uint64_t,uint32_t offset,uint32_t count,const uint32_t* rows) {
        for(uint32_t i=0U;i<count;++i) {
            const auto token=workspace[offset+i*4096U];
            CopyOutGm(uint64_t(ctx->expand_x)+uint64_t(rows[i])*3584U,token,3584U);
            // Exact 4B write: never overwrite the following row's scale.
            CopyOutGm(uint64_t(ctx->dynamic_scales)+uint64_t(rows[i])*4U,token[3584U],4U);
        }
    }
};
template<class Trace>
__aicore__ inline void RunSmoothReceiver(DispatchContext& ctx,uint32_t core,const u::SmoothBankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace trace) {
    using L=u::ZeroReceiverUbLayout;
    EP_DEVICE_ASSERT(core>=24U && core<56U);
    WaitZeroCounts(uint64_t(ctx.view.local_ptr())+mem.countRecv,w,w[L::control],epoch);
    u::SmallCountPrefix384(w,w[L::prefix]);
    u::Sync<AscendC::HardEvent::V_S>();
    const auto prefix=w[L::prefix].ReinterpretCast<uint32_t>();
    const uint32_t total=prefix.GetValue(383U);
    EP_DEVICE_ASSERT(total<=16U*mem.bs*8U);
    if(core==24U) {
        const auto totals=w[L::totals].ReinterpretCast<int64_t>();
        uint32_t previous=0U;
        for(uint32_t e=0U;e<24U;++e) {
            const uint32_t inclusive=prefix.GetValue(e*16U+15U);
            totals.SetValue(e,int64_t(inclusive-previous));previous=inclusive;
        }
        WriteGm(uint64_t(ctx.send_counts),w[L::prefix],1536U);
        WriteGm(uint64_t(ctx.expert_token_nums),w[L::totals],192U);
    }
    const u::ZeroReceiverRange range(total,core-24U);
    EP_DEVICE_ASSERT(range.tasks<=L::maxTasks);
    u::SmallReceiveTasks384(w[L::prefix],w[L::taskSlots],range.begin,range.tasks,mem.bs);
    u::Sync<AscendC::HardEvent::V_S>();
    epoch.ReleaseInput();
    SmoothReceiverIo io{{w,GetTPipePtr(),&ctx,&mem}};io.Init();io.BeginTokens();
    ZeroReceiverPayloadIoT<SmoothReceiverIo> payload{io,w,epoch,uint64_t(ctx.view.local_ptr())+mem.recv};
    trace.Mark(u::profile::PlanEnd,range.tasks,range.tasks);
    u::CopyZeroReceiverPayloads(payload,range.begin,range.tasks);
    io.Finish();
}
}
