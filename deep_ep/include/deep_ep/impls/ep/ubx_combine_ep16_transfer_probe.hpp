// Private matched push/pull diagnostic. No Combine output semantics in probe mode.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp>
namespace deep_ep::ubx_combine_ep16::direct {
constexpr uint64_t kProbeInput=720ULL<<20U,kProbeOutput=736ULL<<20U;
constexpr uint32_t kProbeChunk=32768U;
static_assert(kProbeOutput+uint64_t(kMaxBs)*8U*kRawDataBytes<ubx::kWindowBytes);
static_assert(Bank(0U).credit+512U<kProbeInput);

template<uint32_t Mode,uint32_t Delta,uint32_t Active,uint32_t UbBytes>
__aicore__ inline void RunTransferProbe(__gm__ uint8_t* peers,__gm__ uint8_t* result,
    uint32_t rank,uint32_t bs,int64_t peerBytes,CoreContext core){
    static_assert(Mode>=1U && Mode<=4U && Delta>0U && Delta<16U);
    static_assert(Active==24U || Active==28U);
    static_assert(2U*kProbeChunk+32U<=UbBytes);
    EP_DEVICE_ASSERT(core.count==56U && rank<16U && (bs==32U || bs==64U || bs==128U));
    EP_DEVICE_ASSERT(uint64_t(peerBytes)>=2U*ubx::kWindowBytes);
    if(core.index>=Active)return;
    const auto bases=reinterpret_cast<const __gm__ uint64_t*>(peers);
    const uint64_t total=uint64_t(bs)*8U*kRawDataBytes;
    const uint32_t chunks=uint32_t((total+kProbeChunk-1U)/kProbeChunk);
    const auto range=SplitRange(chunks,core.index,Active);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,2U*kProbeChunk+32U);
    auto w=buffer.Get<uint8_t>();
    uint32_t errors=0U;
    if constexpr(Mode==1U || Mode==4U){
        for(uint32_t chunk=range.begin;chunk<range.begin+range.count;++chunk){
            const uint64_t offset=uint64_t(chunk)*kProbeChunk;
            const uint32_t bytes=uint32_t(total-offset<kProbeChunk?total-offset:kProbeChunk);
            const uint32_t floats=bytes/4U;
            if constexpr(Mode==1U){
                AscendC::Duplicate(w.ReinterpretCast<float>(),float(rank*1000U+chunk+1U),floats);
                sync::Sync<AscendC::HardEvent::V_MTE3>();
                Store(bases[rank]+kProbeInput+offset,w,bytes);
                sync::Sync<AscendC::HardEvent::MTE3_V>();
                AscendC::Duplicate(w.ReinterpretCast<float>(),0.0f,floats);
                sync::Sync<AscendC::HardEvent::V_MTE3>();
                Store(bases[rank]+kProbeOutput+offset,w,bytes);
                sync::Sync<AscendC::HardEvent::MTE3_V>();
            }else{
                Load(bases[rank]+kProbeOutput+offset,w,bytes);
                sync::Sync<AscendC::HardEvent::MTE2_S>();
                const float expected=float((rank^Delta)*1000U+chunk+1U);
                for(uint32_t i=0U;i<floats;++i)if(w.ReinterpretCast<float>().GetValue(i)!=expected)++errors;
                sync::Sync<AscendC::HardEvent::S_MTE2>();
            }
        }
    }else{
        int32_t free[2],loaded[2];
        for(uint32_t i=0U;i<2U;++i){
            free[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            loaded[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(free[i]);
        }
        for(uint32_t chunk=range.begin;chunk<range.begin+range.count;++chunk){
            const uint32_t lane=(chunk-range.begin)%2U;
            const uint64_t offset=uint64_t(chunk)*kProbeChunk;
            const uint32_t bytes=uint32_t(total-offset<kProbeChunk?total-offset:kProbeChunk);
            const uint32_t from=Mode==2U?rank:rank^Delta;
            const uint32_t to=Mode==2U?rank^Delta:rank;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(free[lane]);
            Load(bases[from]+kProbeInput+offset,w[lane*kProbeChunk],bytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loaded[lane]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loaded[lane]);
            Store(bases[to]+kProbeOutput+offset,w[lane*kProbeChunk],bytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(free[lane]);
        }
        for(uint32_t i=0U;i<2U;++i){
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(free[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(free[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loaded[i]);
        }
    }
    auto stamp=w[2U*kProbeChunk].ReinterpretCast<uint32_t>();
    stamp.SetValue(0U,errors);stamp.SetValue(1U,Mode);stamp.SetValue(2U,rank);stamp.SetValue(3U,Delta);
    stamp.SetValue(4U,range.begin);stamp.SetValue(5U,range.count);stamp.SetValue(6U,bs);stamp.SetValue(7U,Active);
    Write(uint64_t(result)+uint64_t(core.index)*32U,w[2U*kProbeChunk],32U);
}
} // namespace deep_ep::ubx_combine_ep16::direct
