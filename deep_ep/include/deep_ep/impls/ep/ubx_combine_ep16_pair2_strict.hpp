#pragma once
#include <kernels/common/core_context.h>
#include <deep_ep/impls/ep/ubx_combine_ep16_pair2_strict_send.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_pair2_strict_recv.hpp>
namespace deep_ep::ubx_combine_ep16::pair2_strict {
template<uint32_t kMemberCores,uint32_t kNumUbBytes>
__aicore__ inline void RunPair2Strict(
    __gm__ uint8_t* expert_out,__gm__ uint8_t* send_counts,__gm__ uint8_t* row_meta,
    __gm__ uint8_t* source_plan,__gm__ uint8_t* masks,__gm__ uint8_t* source_weights,
    __gm__ uint8_t* y_out,__gm__ uint8_t* peer_ptrs,__gm__ uint8_t* profile_out,int32_t rank,int32_t bs,int32_t capacity_rows,
    int64_t peer_bytes,CoreContext core){
#ifdef DEEPEP_UBX_EP16_PAIR2_STRICT_PROFILE
    deep_ep::ubx_ep16::pair2_profile::Trace trace;
    trace.words[deep_ep::ubx_ep16::pair2_profile::Version]=1U;
    trace.Mark(deep_ep::ubx_ep16::pair2_profile::Entry);
    constexpr uint32_t profileBytes=512U;
#else
    constexpr uint32_t profileBytes=0U;
    (void)profile_out;
#endif
    EP_STATIC_ASSERT(kMemberCores==16U,"Pair2 initial FM16");
    EP_STATIC_ASSERT(direct::kSendWires==16U,"Pair2Strict uses the qualified 16-wire sender");
    EP_STATIC_ASSERT(kUbBytes+profileBytes<=kNumUbBytes,"Pair2Strict UB exceeds SDK capacity");
    EP_DEVICE_ASSERT(core.count==56U && core.index<56U && rank>=0 && rank<16);
    EP_DEVICE_ASSERT((bs==32 || bs==64 || bs==128) && capacity_rows>=0 && uint64_t(peer_bytes)>=2U*ubx::kWindowBytes);
    EP_DEVICE_ASSERT(send_counts && row_meta && source_plan && source_weights && masks && y_out && peer_ptrs);
    Context ctx{reinterpret_cast<const __gm__ uint64_t*>(peer_ptrs),expert_out,send_counts,row_meta,
        source_plan,source_weights,masks,y_out,uint32_t(rank),uint32_t(bs),uint32_t(capacity_rows),core.index,kMemberCores,0U,0U};
#ifdef DEEPEP_UBX_EP16_PAIR2_STRICT_PROFILE
    ctx.trace=&trace;
#endif
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,kUbBytes+profileBytes);const auto w=buffer.Get<uint8_t>();
    const uint64_t state=ctx.peer_bases[ctx.rank]+State(ctx.core);
    sync::Sync<AscendC::HardEvent::S_MTE2>();
    Load(state,w,32U);
    AscendC::DataCopyPad(w[d::SendLayout::scratch],Input(uint64_t(send_counts)+383U*4U),
        AscendC::DataCopyExtParams{1U,4U,0U,0U,0U},AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    sync::Sync<AscendC::HardEvent::MTE2_S>();
    ctx.local_rows=w[d::SendLayout::scratch].ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(ctx.local_rows<=ctx.capacity_rows && ctx.local_rows<=d::kMaxLocalRows);
    const uint32_t previous=w.ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(previous!=UINT32_MAX);ctx.generation=previous+1U;
    const Bank bank(ctx.generation,ctx.rank);
    P2_MARK(ctx,InitEnd);
    if(ctx.generation>=3U)
        Load(ctx.peer_bases[ctx.rank]+bank.BankReady(0U),w[d::SendLayout::creditFrame],512U);
    PublishPreviousBank(ctx,w);AcquireBank(ctx,bank,w,ctx.generation>=3U);
    P2_MARK(ctx,CreditEnd);
    PublishControls(ctx,bank,w);
    constexpr uint32_t kFinalCores=kRecvCores+kSendCores-kMemberCores;
    if(core.index<kSendCores){
        RunSend(ctx,bank,w);
        if(core.index>=kMemberCores){
            Receiver receiver(ctx,bank,w);const uint64_t initBegin=P2_CLOCK(ctx);receiver.Init();P2_ADD(ctx,RecvInitTicks,initBegin);
            receiver.FinalStage(kRecvCores+core.index-kMemberCores,kFinalCores);
            const uint64_t finishBegin=P2_CLOCK(ctx);receiver.Finish();P2_ADD(ctx,FinishTicks,finishBegin);
        }
    }else{
        Receiver receiver(ctx,bank,w);const uint64_t initBegin=P2_CLOCK(ctx);receiver.Init();P2_ADD(ctx,RecvInitTicks,initBegin);
        receiver.PartialStage(core.index-kSendCores);
        receiver.FinalStage(core.index-kSendCores,kFinalCores);
        const uint64_t finishBegin=P2_CLOCK(ctx);receiver.Finish();P2_ADD(ctx,FinishTicks,finishBegin);
    }
    // Every local role drains before the next invocation can publish its credit.
    const uint64_t stateBegin=P2_CLOCK(ctx);
    const auto stamp=w.ReinterpretCast<uint32_t>();
    for(uint32_t i=0;i<8U;++i)stamp.SetValue(i,ctx.generation);
    Write(state,w,32U);
    P2_ADD(ctx,StateTicks,stateBegin);P2_MARK(ctx,End);
#ifdef DEEPEP_UBX_EP16_PAIR2_STRICT_PROFILE
    using namespace deep_ep::ubx_ep16::pair2_profile;
    trace.words[Rank]=ctx.rank;trace.words[Core]=ctx.core;trace.words[Batch]=ctx.bs;
    trace.words[Generation]=ctx.generation;trace.words[FmCores]=ctx.member_cores;
    trace.words[LocalRows]=ctx.local_rows;trace.words[UbBytes]=kUbBytes+profileBytes;
    EP_DEVICE_ASSERT(profile_out!=nullptr);
    trace.Export(profile_out+(uint64_t(ctx.generation&63U)*56U+ctx.core)*512U,w[kUbBytes]);
#endif
}
} // namespace deep_ep::ubx_combine_ep16::pair2_strict
