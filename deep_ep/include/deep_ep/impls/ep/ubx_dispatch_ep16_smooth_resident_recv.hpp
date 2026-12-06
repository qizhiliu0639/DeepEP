#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_bf16_io.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_recv.hpp>
#include <deep_ep/impls/ep/ubx_ep16/smooth_resident_plan.h>
namespace deep_ep::ubx_dispatch_ep16 {
struct SmoothResidentUb {
    static constexpr uint32_t bytes=120U*1024U,prefix=8192U,tasks=9728U,map=11776U;
    static constexpr uint32_t poll=13824U,header=15360U,totals=15424U,raw=16384U;
    static constexpr uint32_t fp32=24576U,coeff=38912U,work=53248U,half=67584U,q=74752U,scalar=78336U;
};
static_assert(SmoothResidentUb::tasks+512U*4U<=SmoothResidentUb::map);
static_assert(SmoothResidentUb::map+512U*4U<=SmoothResidentUb::poll);
static_assert(SmoothResidentUb::poll+u::smooth::kBf16PollBytes<=SmoothResidentUb::header);
static_assert(SmoothResidentUb::header+64U<=SmoothResidentUb::totals);
static_assert(SmoothResidentUb::totals+192U<=SmoothResidentUb::raw);
static_assert(SmoothResidentUb::raw+7680U<=SmoothResidentUb::fp32);
static_assert(SmoothResidentUb::fp32+14336U<=SmoothResidentUb::coeff);
static_assert(SmoothResidentUb::coeff+14336U<=SmoothResidentUb::work);
static_assert(SmoothResidentUb::work+14336U<=SmoothResidentUb::half);
static_assert(SmoothResidentUb::half+7168U<=SmoothResidentUb::q);
static_assert(SmoothResidentUb::q+3584U<=SmoothResidentUb::scalar);
static_assert(SmoothResidentUb::scalar+32U<=SmoothResidentUb::bytes);
__aicore__ inline void RunSmoothResidentReceiver(DispatchContext& ctx,uint32_t core,
    const u::smooth::Bf16BankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    using L=SmoothResidentUb;
    const uint64_t local=uint64_t(ctx.view.local_ptr());
    WaitZeroCounts(local+mem.countRecv,w,w[L::poll],epoch);
    u::SmallCountPrefix384(w,w[L::prefix]);u::Sync<AscendC::HardEvent::V_S>();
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
    EP_DEVICE_ASSERT(range.tasks<=512U);
    u::SmallReceiveTasks384(w[L::prefix],w[L::tasks],range.begin,range.tasks,mem.bs);
    u::Sync<AscendC::HardEvent::V_S>();
    const auto tasks=w[L::tasks].ReinterpretCast<uint32_t>();
    const auto map=w[L::map].ReinterpretCast<uint32_t>();
    uint32_t sources=0U;
    for(uint32_t i=0U;i<range.tasks;++i) {
        sources|=1U<<((tasks.GetValue(i)/mem.bs)%16U);map.SetValue(i,UINT32_MAX);
    }
    for(uint32_t source=0U;source<16U;++source) {
        if(!(sources&(1U<<source)))continue;
        const auto mask=w[source*512U+128U].ReinterpretCast<uint32_t>();
        for(uint32_t token=0U;token<mem.bs;++token) {
            if(!(mask.GetValue(token/32U)&(1U<<(token%32U))))continue;
            const uint64_t address=local+mem.TokenSlot(source,token);
            WaitLocalRoute(address,16U,w[L::poll],epoch);
            ReadGm(address+u::smooth::kBf16HeaderPhysical,w[L::header],64U);
            EP_DEVICE_ASSERT(u::smooth::MapResidentHeader(prefix,map,w[L::header].ReinterpretCast<uint32_t>(),
                mem.bs,ctx.view.rank,source,token,range.begin,range.tasks));
        }
    }
    for(uint32_t i=0U;i<range.tasks;++i)EP_DEVICE_ASSERT(map.GetValue(i)!=UINT32_MAX);
    epoch.ReleaseInput();
    uint32_t resident=UINT32_MAX;
    for(uint32_t i=0U;i<range.tasks;++i) {
        const uint32_t expert=tasks.GetValue(i)/(mem.bs*16U);
        if(expert!=resident) {
            u::Sync<AscendC::HardEvent::V_MTE2>();
            ReadGm(uint64_t(ctx.input_scales)+uint64_t(ctx.view.rank*24U+expert)*14336U,w[L::coeff],14336U);
            u::Sync<AscendC::HardEvent::MTE2_V>();resident=expert;
        }
        ReadBf16Compact(local+mem.recv+uint64_t(map.GetValue(i))*8192U,w[L::raw]);
        u::smooth::PrepareToken(w[L::raw],w[L::fp32],3584U);
        const float scale=u::smooth::Quantize(w[L::q],w[L::fp32],w[L::coeff],w[L::work],w[L::half],w[L::scalar],3584U);
        w[L::scalar].ReinterpretCast<float>().SetValue(0U,scale);
        u::Sync<AscendC::HardEvent::V_MTE3>();u::Sync<AscendC::HardEvent::S_MTE3>();
        CopyOutGm(uint64_t(ctx.expand_x)+uint64_t(range.begin+i)*3584U,w[L::q],3584U);
        CopyOutGm(uint64_t(ctx.dynamic_scales)+uint64_t(range.begin+i)*4U,w[L::scalar],4U);
        // Both output reads must finish before the next Vector scratch reuse.
        u::Sync<AscendC::HardEvent::MTE3_S>();u::Sync<AscendC::HardEvent::S_V>();
    }
}
}
