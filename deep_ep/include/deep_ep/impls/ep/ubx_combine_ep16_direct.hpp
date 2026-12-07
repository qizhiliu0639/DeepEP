#pragma once
#include <kernels/common/core_context.h>
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_send.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_recv.hpp>
namespace deep_ep::ubx_combine_ep16::direct {
template<uint32_t kSendCores,uint32_t kNumUbBytes>
__aicore__ inline void RunDirect(
    __gm__ uint8_t* expert_out,__gm__ uint8_t* send_counts,__gm__ uint8_t* row_meta,
    __gm__ uint8_t* source_plan,__gm__ uint8_t* source_weights,__gm__ uint8_t* y_out,
    __gm__ uint8_t* peer_ptrs,int32_t rank_idx,int32_t bs,int32_t capacity_rows,int64_t peer_mem_bytes,
    CoreContext core,__gm__ uint8_t* profile_out=nullptr){
    const uint64_t entry=DirectProfile::Clock();
    EP_STATIC_ASSERT(kSendCores==24U || kSendCores==28U,"Qualified Direct core splits");
    EP_STATIC_ASSERT(kUbBytes<=kNumUbBytes,"Direct UB exceeds SDK-reported capacity");
    EP_DEVICE_ASSERT(core.count==56U && core.index<56U);
    EP_DEVICE_ASSERT(rank_idx>=0 && rank_idx<16 && (bs==32 || bs==64 || bs==128));
    EP_DEVICE_ASSERT(capacity_rows>=0 && uint64_t(peer_mem_bytes)>=2U*ubx::kWindowBytes);
    EP_DEVICE_ASSERT(send_counts && row_meta && source_plan && source_weights && y_out && peer_ptrs);
    Context ctx{reinterpret_cast<const __gm__ uint64_t*>(peer_ptrs),expert_out,send_counts,row_meta,
        source_plan,source_weights,y_out,uint32_t(rank_idx),uint32_t(bs),uint32_t(capacity_rows),
        core.index,kSendCores,56U-kSendCores,0U};
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
    EP_STATIC_ASSERT(kUbBytes+512U<=kNumUbBytes,"Direct diagnostic UB exceeds SDK capacity");
    pipe.InitBuffer(buffer,kUbBytes+512U);
#else
    pipe.InitBuffer(buffer,kUbBytes);
#endif
    const auto w=buffer.Get<uint8_t>();
    DirectProfile profile;
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
    profile.Init(w[kUbBytes],entry);
#endif
    ctx.profile=&profile;
    profile.Set(Rank,ctx.rank);profile.Set(Core,ctx.core);profile.Set(Bs,ctx.bs);profile.Set(SendCores,kSendCores);
    const uint64_t state=ctx.peer_bases[ctx.rank]+State(ctx.core);
    const uint64_t entry_read_start=DirectProfile::Clock();
    ReadEntry(ctx,state,w);
    profile.Add(EntryReadTicks,DirectProfile::Clock()-entry_read_start);
    const uint32_t previous=w.ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(previous!=UINT32_MAX);
    ctx.generation=previous+1U;
    const Bank bank(ctx.generation);
    profile.Set(Generation,ctx.generation);profile.Mark(Prepared);
    PublishPreviousBank(ctx,w);
    if(core.index<kSendCores){
        profile.Mark(SendBegin);RunSend(ctx,bank,w);profile.Mark(SendEnd);
        profile.Mark(HelpBegin);RunHelp(ctx,bank,w);profile.Mark(HelpEnd);
    }else {profile.Mark(RecvBegin);RunReceive(ctx,bank,w,core.index-kSendCores);profile.Mark(RecvEnd);}
    // No core/rank join. Business sends, outputs and clears are drained.
    // Final Write also drains this core's posted entry release before exit.
    // The next local launch is ordered after every core of this kernel exits.
    const auto stamp=w.ReinterpretCast<uint32_t>();
    for(uint32_t i=0U;i<8U;++i)stamp.SetValue(i,ctx.generation);
    Write(state,w,32U);
    profile.Mark(StateEnd);
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
    profile.Mark(ExportBegin);
    Write(uint64_t(profile_out)+(uint64_t(ctx.generation%Ring)*56U+ctx.core)*512U,w[kUbBytes],512U);
#endif
}
} // namespace deep_ep::ubx_combine_ep16::direct
