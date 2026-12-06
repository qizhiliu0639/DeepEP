// Copyright (c) 2026, Lu Lu
// Smooth numerics adapted from PR74 55f7bf493ad85f19a3a8793b4dfc81d01ea40205.
#pragma once
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>

namespace deep_ep::ubx_ep16::smooth {
__simd_vf__ inline void SmoothMulAbsMaxStore(__ubuf__ float* out, __ubuf__ float* work, __ubuf__ float* token,
                                             __ubuf__ float* smooth, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    const uint32_t fullBlocks = count / 64U;
    const uint32_t tail = count - fullBlocks * 64U;
    vector_float total;
    asc_duplicate_scalar(total, 0.0f, all);
    for (uint16_t block = 0; block < fullBlocks; ++block) {
        vector_float input, coeff, product, absolute;
        asc_loadalign(input, token + block * 64U);
        asc_loadalign(coeff, smooth + block * 64U);
        asc_mul(product, input, coeff, all);
        asc_storealign(work + block * 64U, product, all);
        asc_abs(absolute, product, all);
        asc_max(total, total, absolute, all);
    }
    if (fullBlocks != 0U) {
        vector_float reduced;
        asc_reduce_max(reduced, total, all);
        if (tail != 0U) {
            vector_float input, coeff, product, absolute, tailReduced;
            uint32_t remaining = tail;
            const auto tailMask = asc_update_mask_b32(remaining);
            asc_loadalign(input, token + fullBlocks * 64U);
            asc_loadalign(coeff, smooth + fullBlocks * 64U);
            asc_mul(product, input, coeff, tailMask);
            asc_storealign(work + fullBlocks * 64U, product, tailMask);
            asc_abs(absolute, product, tailMask);
            asc_reduce_max(tailReduced, absolute, tailMask);
            asc_max(reduced, reduced, tailReduced, one);
        }
        asc_storealign(out, reduced, one);
    } else if (count != 0U) {
        vector_float input, coeff, product, absolute, tailReduced;
        uint32_t remaining = count;
        const auto tailMask = asc_update_mask_b32(remaining);
        asc_loadalign(input, token);
        asc_loadalign(coeff, smooth);
        asc_mul(product, input, coeff, tailMask);
        asc_storealign(work, product, tailMask);
        asc_abs(absolute, product, tailMask);
        asc_reduce_max(tailReduced, absolute, tailMask);
        asc_storealign(out, tailReduced, one);
    } else {
        asc_storealign(out, total, one);
    }
}


// Caller owns MTE2->V readiness and scratch lifetimes. BF16 conversion is
// reusable across all expert rows of this token.
__aicore__ inline void PrepareToken(const AscendC::LocalTensor<uint8_t>& rawBF16,
    const AscendC::LocalTensor<uint8_t>& fp32,uint32_t hidden) {
    AscendC::Cast(fp32.ReinterpretCast<float>(),rawBF16.ReinterpretCast<bfloat16_t>(),
        AscendC::RoundMode::CAST_NONE,hidden);
    AscendC::PipeBarrier<PIPE_V>();
}

// workFP32 also holds the in-place INT32 result; halfBuf holds hidden FP16s.
// Finite BF16/Smooth inputs alone do not guarantee finite intermediates:
// the product or 127/maximum may overflow. As in PR74, only maximum<=0
// is explicitly handled; nonfinite narrowing requires target validation.
// scalar32B is aligned scratch for the maximum. Output remains Vector-owned;
// the caller must order packing/publication and any later MTE2 scratch reuse.
__aicore__ inline float Quantize(const AscendC::LocalTensor<uint8_t>& qInt8,
    const AscendC::LocalTensor<uint8_t>& fp32,const AscendC::LocalTensor<uint8_t>& smoothFP32,
    const AscendC::LocalTensor<uint8_t>& workFP32,const AscendC::LocalTensor<uint8_t>& halfBuf,
    const AscendC::LocalTensor<uint8_t>& scalar32B,uint32_t hidden) {
    auto work=workFP32.ReinterpretCast<float>();
    auto halfValues=halfBuf.ReinterpretCast<half>();
    auto output=qInt8.ReinterpretCast<int8_t>();
    SmoothMulAbsMaxStore(reinterpret_cast<__ubuf__ float*>(scalar32B.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(workFP32.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(fp32.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(smoothFP32.GetPhyAddr()),hidden);
    Sync<AscendC::HardEvent::V_S>();
    const float maximum=scalar32B.ReinterpretCast<float>().GetValue(0U);
    if(!(maximum>0.0f)) {
        AscendC::Duplicate(halfValues,static_cast<half>(0.0f),hidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(output,halfValues,AscendC::RoundMode::CAST_TRUNC,hidden);
        return 0.0f;
    }
    const float alpha=127.0f/maximum;
    const float dequant=1.0f/alpha;
    Sync<AscendC::HardEvent::S_V>();
    AscendC::Muls(work,work,alpha,static_cast<int32_t>(hidden));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(workFP32.ReinterpretCast<int32_t>(),work,AscendC::RoundMode::CAST_RINT,hidden);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetDeqScale(static_cast<half>(1.0f));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(halfValues,workFP32.ReinterpretCast<int32_t>(),AscendC::RoundMode::CAST_ROUND,hidden);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(output,halfValues,AscendC::RoundMode::CAST_TRUNC,hidden);
    return dequant;
}
}
