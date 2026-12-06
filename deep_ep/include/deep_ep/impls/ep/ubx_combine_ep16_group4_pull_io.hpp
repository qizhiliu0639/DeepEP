// Pull staged BF16 only after a locally sampled, fully ready metadata frame.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_io.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16_group4.hpp>
namespace deep_ep::ubx_combine_ep16::group4 {
__aicore__ inline bool ReadyStages(uint64_t base,uint32_t mask,AscendC::LocalTensor<uint8_t>w){
    namespace sync=deep_ep::ubx_ep16;
    // Prior successful probes expose the frame header to Scalar as well.
    sync::Sync<AscendC::HardEvent::S_MTE2>();sync::Sync<AscendC::HardEvent::V_MTE2>();
    uint32_t count=0U;
    for(uint32_t k=0U;k<8U;++k)if(mask&(1U<<k))
        direct::Load(base+uint64_t(k)*512U,w[L::flags+(count++)*512U],512U);
    sync::Sync<AscendC::HardEvent::MTE2_V>();
    AscendC::Duplicate(w[L::sum].ReinterpretCast<float>(),0.0f,64U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Copy(w[L::sum].ReinterpretCast<int32_t>(),w[L::flags+480U].ReinterpretCast<int32_t>(),
        uint64_t(8U),uint8_t(count),{1U,1U,1U,16U});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceSum(w[L::mask].ReinterpretCast<float>(),w[L::sum].ReinterpretCast<float>(),
        w[L::work].ReinterpretCast<float>(),64U,1U,8U);
    sync::Sync<AscendC::HardEvent::V_S>();
    return w[L::mask].ReinterpretCast<float>().GetValue(0U)==float(count*8U);
}
__aicore__ inline void ClearReady(uint64_t base,AscendC::LocalTensor<uint8_t>w){
    AscendC::DataCopy(direct::Output(base+480U),w[L::zero],AscendC::DataCopyParams{8U,1U,0U,15U});
}
class PullInputs {
public:
    __aicore__ inline PullInputs(AscendC::LocalTensor<uint8_t>w,const __gm__ uint64_t* bases,uint32_t rank)
        :w_(w),bases_(bases),rank_(rank){}
    __aicore__ inline void Init(){
        // The first four buffers replace the no-longer-used Scalar RowMeta copy.
        deep_ep::ubx_ep16::Sync<AscendC::HardEvent::S_MTE2>();
        for(uint32_t i=0U;i<6U;++i){
            free_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
            loaded_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(free_[i]);
        }
    }
    __aicore__ inline void Accumulate(const Bank& b,uint32_t source,uint32_t token,uint32_t mask){
        uint32_t keys[8],owners[8],count=0U;float weights[8];
        for(uint32_t k=0U;k<8U;++k)if(mask&(1U<<k)){
            const WireHeader h=ReadWireHeader(w_[L::flags+count*512U]);
            EP_DEVICE_ASSERT(h.version==kWireVersion && h.source==source && h.token==token &&
                h.covered_mask==(1U<<k) && h.kind==kKindRawBf16 && h.reserved1==4U &&
                h.reserved0<16U && h.reserved0/4U==rank_/4U);
            if(k==plan::First(mask))EP_DEVICE_ASSERT(h.reserved0==rank_);
            keys[count]=k;owners[count]=h.reserved0;weights[count]=BitsToFloat(h.weight_bits);++count;
        }
        for(uint32_t i=0U;i<count && i<6U;++i)Issue(b,source,token,keys[i],owners[i],i);
        const auto acc=w_[L::acc].ReinterpretCast<float>(),conv=w_[L::cast].ReinterpretCast<float>();
        for(uint32_t i=0U;i<count;++i){
            const uint32_t lane=(sequence_+i)%6U;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded_[lane]);
            AscendC::Cast(conv,w_[InputOffset(lane)].ReinterpretCast<bfloat16_t>(),AscendC::RoundMode::CAST_NONE,kHidden);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(free_[lane]);
            if(i+6U<count)Issue(b,source,token,keys[i+6U],owners[i+6U],i+6U);
            AscendC::PipeBarrier<PIPE_V>();
            if(i==0U)AscendC::Muls(acc,conv,weights[i],kHidden);
            else{
                AscendC::Muls(conv,conv,weights[i],kHidden);AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(acc,acc,conv,kHidden);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        sequence_+=count;
    }
    __aicore__ inline void Finish(){
        for(uint32_t i=0U;i<6U;++i){
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(free_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(free_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(loaded_[i]);
        }
    }
private:
    __aicore__ inline uint32_t InputOffset(uint32_t lane)const{
        return lane<4U?lane*direct::kInputStride:L::input+(lane-4U)*direct::kInputStride;
    }
    __aicore__ inline void Issue(const Bank& b,uint32_t source,uint32_t token,uint32_t k,uint32_t owner,uint32_t member){
        const uint32_t lane=(sequence_+member)%6U;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(free_[lane]);
        direct::Load(bases_[owner]+b.Inbox(source,token,k),w_[InputOffset(lane)],kRawDataBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded_[lane]);
    }
    AscendC::LocalTensor<uint8_t>w_;const __gm__ uint64_t* bases_;uint32_t rank_,sequence_=0U;
    int32_t free_[6],loaded_[6];
};
} // namespace deep_ep::ubx_combine_ep16::group4
