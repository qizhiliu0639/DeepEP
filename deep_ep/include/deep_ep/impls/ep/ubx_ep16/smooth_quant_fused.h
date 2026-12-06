// Copyright (c) 2026, Lu Lu
// Smooth numerics adapted from PR74 55f7bf493ad85f19a3a8793b4dfc81d01ea40205.
// PerExpert compact receiver only. Shared/source helpers keep their old path.
#pragma once
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>
namespace deep_ep::ubx_ep16::smooth {
namespace fused_quant {
namespace R=AscendC::MicroAPI;
constexpr R::CastTrait kBf16ToFloat={R::RegLayout::ZERO,R::SatMode::SAT,
    R::MaskMergeMode::ZEROING,AscendC::RoundMode::CAST_NONE};
constexpr R::CastTrait kFloatToInt={R::RegLayout::ZERO,R::SatMode::SAT,
    R::MaskMergeMode::ZEROING,AscendC::RoundMode::CAST_RINT};
constexpr R::CastTrait kFloatToHalf={R::RegLayout::ZERO,R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING,AscendC::RoundMode::CAST_RINT};
constexpr R::CastTrait kHalfToInt8={R::RegLayout::ZERO,R::SatMode::SAT,
    R::MaskMergeMode::ZEROING,AscendC::RoundMode::CAST_TRUNC};

__simd_vf__ inline void Maximum(__ubuf__ float* maximum,__ubuf__ float* work,
    __ubuf__ bfloat16_t* raw,__ubuf__ float* coeff,uint32_t count) {
    auto all=R::CreateMask<float>();
    R::RegTensor<float> total,input,smooth,product,absolute,merged,reduced;
    R::RegTensor<bfloat16_t> bf16;
    R::Duplicate(total,0.0f);
    for(uint16_t base=0U;base<count;base+=64U) {
        uint32_t left=count-base;
        auto active=R::UpdateMask<float>(left);
        // Same 64-element unpack and FP32 predicate as target GenLoadL2<float,BF16>.
        R::LoadAlign<bfloat16_t,R::LoadDist::DIST_UNPACK_B16>(bf16,raw+base);
        R::Cast<float,bfloat16_t,kBf16ToFloat>(input,bf16,active);
        R::LoadAlign(smooth,coeff+base);
        R::Mul(product,input,smooth,active);
        R::StoreAlign(work+base,product,active);
        R::Abs(absolute,product,active);
        // Preserve earlier full-block maxima in inactive tail lanes.
        R::Select(merged,absolute,total,active);R::Max(total,total,merged,all);
    }
    R::ReduceMax(reduced,total,all);
    uint32_t oneValue=1U;auto one=R::UpdateMask<float>(oneValue);
    R::StoreAlign(maximum,reduced,one);
}

__simd_vf__ inline void Narrow(__ubuf__ int8_t* output,__ubuf__ float* work,float alpha,uint32_t count) {
    R::RegTensor<float> product,scaled,integerFloat;
    R::RegTensor<int32_t> integer;
    R::RegTensor<half> halfSparse;
    R::RegTensor<uint16_t> halfDense;
    R::RegTensor<int8_t> bytes;
    for(uint16_t base=0U;base<count;base+=64U) {
        const uint32_t n=count-base<64U?count-base:64U;
        uint32_t floatCount=n;auto active=R::UpdateMask<float>(floatCount);
        R::LoadAlign(product,work+base);R::Muls(scaled,product,alpha,active);
        R::Cast<int32_t,float,kFloatToInt>(integer,scaled,active);
        // Preserve the actual 3510 INT32->half macro and its unit half scale.
        // This is the exact macro identifier, not the similarly named s322F32 trait.
        R::Cast<float,int32_t,AscendC::CastParam::s322floatCastTrait>(integerFloat,integer,active);
        R::Muls(integerFloat,integerFloat,0x1p-17f,active);
        R::Muls(integerFloat,integerFloat,1.0f,active);
        R::Muls(integerFloat,integerFloat,0x1p17f,active);
        R::Cast<half,float,kFloatToHalf>(halfSparse,integerFloat,active);
        // FP32->half ZERO leaves one half in each 32-bit lane. Reproduce the
        // old PACK_B32 store + dense half load without a UB round trip.
        R::Pack(halfDense,reinterpret_cast<R::RegTensor<uint32_t>&>(halfSparse));
        uint32_t halfCount=n;auto halfMask=R::UpdateMask<half>(halfCount);
        R::Cast<int8_t,half,kHalfToInt8>(bytes,reinterpret_cast<R::RegTensor<half>&>(halfDense),halfMask);
        R::StoreAlign<int8_t,R::StoreDist::DIST_PACK_B16>(output+base,bytes,halfMask);
    }
}
}
__aicore__ inline float FusedSmoothMaximum(const AscendC::LocalTensor<uint8_t>& raw,
    const AscendC::LocalTensor<uint8_t>& coeff,const AscendC::LocalTensor<uint8_t>& work,
    const AscendC::LocalTensor<uint8_t>& scalar,uint32_t hidden) {
    // Previous back VF still reads the single product buffer.
    AscendC::PipeBarrier<PIPE_V>();
    fused_quant::Maximum(reinterpret_cast<__ubuf__ float*>(scalar.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(work.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t*>(raw.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(coeff.GetPhyAddr()),hidden);
    Sync<AscendC::HardEvent::V_S>();
    return scalar.ReinterpretCast<float>().GetValue(0U);
}
__aicore__ inline void FusedSmoothNarrow(const AscendC::LocalTensor<uint8_t>& output,
    const AscendC::LocalTensor<uint8_t>& work,float alpha,uint32_t hidden) {
    // Caller owns output-slot MTE3->V and passes alpha as a Scalar parameter;
    // no Scalar write to work/q/scale needs an S_V publication here.
    fused_quant::Narrow(reinterpret_cast<__ubuf__ int8_t*>(output.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(work.GetPhyAddr()),alpha,hidden);
    AscendC::PipeBarrier<PIPE_V>();
}
}
