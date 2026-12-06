// EP16 BF16 Smooth INT8: independent entry, unchanged FP8/EP32 JIT ABI.
#pragma once
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_compact_send.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth_compact_recv.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
template<bool Shared,uint32_t UbBytes>
__aicore__ inline void RunSmoothCompact(DispatchContext& ctx,u::smooth::StageProfile& trace) {
    static_assert(!Shared,"Receiver-resident route is PerExpert only");
    static_assert(Bf16CompactSenderUb::bytes+u::kVectorEpochBytes<=UbBytes,"Smooth sender UB capacity");
    static_assert(SmoothCompactReceiverUb::bytes+u::kVectorEpochBytes<=UbBytes,"Smooth receiver UB capacity");
    const uint32_t core=ctx.core.index,rank=ctx.view.rank;
    const u::smooth::CompactBf16BankLayout mem(ctx.num_tokens,uint32_t(ctx.window_offset/ubx::kWindowBytes));
    EP_DEVICE_ASSERT(mem.end<=ctx.view.peer_mem_bytes);
    const uint32_t bytes=u::IsSender(core)?Bf16CompactSenderUb::bytes:SmoothCompactReceiverUb::bytes;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,bytes+u::kVectorEpochBytes);
    const auto w=buffer.Get<uint8_t>();
    u::VectorEpoch epoch(w[bytes]);
    const uint64_t epochAddress=uint64_t(ctx.view.local_ptr())+core*512U+ubx::kEpochOffset;
    epoch.Begin(epochAddress);epoch.Prepare();u::Sync<AscendC::HardEvent::V_S>();
    EP_DEVICE_ASSERT(w[bytes].ReinterpretCast<uint32_t>().GetValue(0U)!=UINT32_MAX);
    trace.Mark(u::smooth::StageProfile::EpochReady);trace.Mark(u::smooth::StageProfile::RoleBegin);
    if(u::IsSender(core)) {
        const u::LocalSenderLaunchArgs args{uint64_t(ctx.expert_ids),uint64_t(ctx.x),
            uint64_t(ctx.input_scales),uint64_t(ctx.expert_scales),uint64_t(ctx.view.peer_words),rank,mem.bs};
        RunCompactBf16Sender(args,core,mem,w,epoch,&trace);
    } else {
        if(core<46U)trace.Mark(u::smooth::StageProfile::ControlBegin);
        if(core<40U) ProduceZeroCounts<false>(ctx,core,mem,w,epoch);
        else if(core<46U) RelayZeroCounts(ctx,core,mem,w,epoch);
        if(core<46U)trace.Mark(u::smooth::StageProfile::ControlEnd);
        RunSmoothCompactReceiver(ctx,core,mem,w,epoch,&trace);
    }
    trace.Mark(u::smooth::StageProfile::RoleEnd);
    trace.Mark(u::smooth::StageProfile::EpochJoinBegin);
    epoch.Join();trace.Mark(u::smooth::StageProfile::EpochJoinEnd);
    CopyOutGm(epochAddress,epoch.Values().ReinterpretCast<uint8_t>(),32U);
    u::Sync<AscendC::HardEvent::MTE3_S>();epoch.ReleaseJoin();
    if(u::IsSender(core)) epoch.ReleaseInput();
    trace.Mark(u::smooth::StageProfile::BusinessEnd);trace.Finish();
}
}
namespace deep_ep {
template<bool Shared,uint32_t UbBytes>
__aicore__ inline void dispatch_smooth_compact_body(
    __gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
    __gm__ uint8_t* expand_x_out, __gm__ uint8_t* dynamic_scales_out, __gm__ uint8_t* expert_token_nums_out,
    __gm__ uint8_t* send_counts_out, __gm__ uint8_t* token_type_out, __gm__ uint8_t* destination_index_out,
    __gm__ uint8_t* relay_read_index_out, __gm__ uint8_t* source_mask_out, __gm__ uint8_t* source_weights_out,
    __gm__ uint8_t* input_scales, __gm__ uint8_t* peer_ptrs, __gm__ uint8_t* rdma_remote_base, __gm__ uint8_t* rdma_stage_base,
    __gm__ uint8_t* profile_out,
    const int32_t rank_idx, const int32_t num_tokens, const int32_t physical_ranks_per_host,
    const int32_t backend, const int32_t stage_block_num, const int64_t peer_mem_bytes,
    const int64_t ffts_val, CoreContext core)
{
    TransportView view{};
    view.peer_words=reinterpret_cast<__gm__ const uint64_t*>(peer_ptrs);
    view.rdma_remote_base=rdma_remote_base;view.rdma_stage_base=rdma_stage_base;
    view.rank=uint32_t(rank_idx);view.num_ranks=16U;
    view.ranks_per_host=uint32_t(physical_ranks_per_host);
    view.stage_block_num=uint32_t(stage_block_num);view.backend=uint32_t(backend);
    view.peer_mem_bytes=uint64_t(peer_mem_bytes);
    EP_DEVICE_ASSERT(view.rank<16U && view.ranks_per_host==16U && view.is_rdma());
    EP_DEVICE_ASSERT(core.count==56U && core.index<56U);
    EP_DEVICE_ASSERT(num_tokens==32 || num_tokens==64 || num_tokens==128);
    ubx_ep16::smooth::StageProfile trace;trace.Init(profile_out,view.rank,core.index,uint32_t(num_tokens));
    trace.Mark(ubx_ep16::smooth::StageProfile::Entry);
    util_set_ffts_config(uint64_t(ffts_val));
    const uint32_t magic=RotateDispatchServerDedupMagic(view,core.index);
    DispatchContext ctx{};
    ctx.view=view;ctx.x=x;ctx.expert_ids=expert_ids;ctx.expert_scales=expert_scales;
    ctx.expand_x=expand_x_out;ctx.dynamic_scales=dynamic_scales_out;
    ctx.expert_token_nums=expert_token_nums_out;ctx.send_counts=send_counts_out;
    ctx.token_type=token_type_out;ctx.destination_index=destination_index_out;
    ctx.relay_read_index=relay_read_index_out;ctx.source_mask=source_mask_out;
    ctx.source_weights=source_weights_out;ctx.input_scales=input_scales;
    ctx.rank_idx=uint32_t(rank_idx);ctx.num_tokens=uint32_t(num_tokens);ctx.core=core;
    ctx.window_offset=DispatchServerDedupWindowOffset(int64_t(magic));
    ubx_dispatch_ep16::RunSmoothCompact<Shared,UbBytes>(ctx,trace);
}
}
