// EP16 MTE path adapted from TileXR 42b69e3. EP32 is compiled separately.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_compact_send.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_compact_recv.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
template<class Layout>
__aicore__ inline void Run(DispatchContext& ctx,__ubuf__ Layout*) {
    EP_DEVICE_ASSERT(ctx.view.num_ranks==16U && ctx.view.ranks_per_host==16U);
    EP_DEVICE_ASSERT(ubx::Supported(ctx.view.num_ranks,ctx.core.count,ctx.num_tokens,
        Layout::kNumHiddenElems,Layout::kNumTopk,Layout::kNumExperts,Layout::kPrequantizedMode));
    static_assert(kCompactReceiverUbBytes+u::kVectorEpochBytes<=Layout::kNumUbBytes,
        "S2b receiver UB capacity");
    static_assert(kCompactSenderUbBytes+u::kVectorEpochBytes<=Layout::kNumUbBytes,
        "S2b sender UB capacity");
    const uint32_t core=ctx.core.index,rank=ctx.view.rank;
    const u::CompactBankLayout mem(ctx.num_tokens,uint32_t(ctx.window_offset/ubx::kWindowBytes));
    const uint32_t bytes=u::IsSender(core)?kCompactSenderUbBytes:kCompactReceiverUbBytes;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,bytes+u::kVectorEpochBytes);
    const auto w=buffer.Get<uint8_t>();
    u::VectorEpoch epoch(w[bytes]);
    const uint64_t local=uint64_t(ctx.view.local_ptr());
    const uint64_t epochAddress=local+core*512U+ubx::kEpochOffset;
    epoch.Begin(epochAddress);
    u::NoSenderProfile trace;
    epoch.Prepare();
    u::Sync<AscendC::HardEvent::V_S>();
    // This protocol refuses epoch exhaustion instead of reusing an old identity.
    EP_DEVICE_ASSERT(w[bytes].ReinterpretCast<uint32_t>().GetValue(0U)!=UINT32_MAX);
    if(u::IsSender(core)) {
        const u::LocalSenderLaunchArgs args{uint64_t(ctx.expert_ids),uint64_t(ctx.x),
            uint64_t(ctx.input_scales),uint64_t(ctx.expert_scales),uint64_t(ctx.view.peer_words),rank,mem.bs};
        RunCompactSender(args,core,mem,w,epoch,trace);
    } else {
        if(core<40U) ProduceCompactCounts(ctx,core,mem,w,epoch);
        RunCompactReceiver(ctx,core,mem,w,epoch,trace);
    }
    // DeepEP launches are stream ordered; all local IO is drained before epoch reuse.
    // Per-core epochs preserve the existing EP32 launch contract (no RDMA barrier).
    epoch.Join();
    CopyOutGm(epochAddress,epoch.Values().ReinterpretCast<uint8_t>(),32U);
    u::Sync<AscendC::HardEvent::MTE3_S>();
    epoch.ReleaseJoin();
    if(u::IsSender(core)) epoch.ReleaseInput();
}
}
