// Copyright (c) 2026, Lu Lu
// Device primitives shared by UBX roles; product transport owns QPs and staging.
#pragma once
#include <kernel_operator.h>
#ifdef DEEPEP_LL_RDMA
// Same device prelude as the original Dispatch: SDK RDMA headers depend on
// the cache operations declared by SHMEM device collectives.
#include <shmem.h>
#endif
#include <deep_ep/comm/transport.hpp>
#include <deep_ep/impls/ep/ubx/transport_adapter.hpp>
#include <deep_ep/layout/ep/ubx/traits.hpp>

namespace deep_ep::ubx {
__aicore__ inline void ReadBytes(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes) {
    asc_copy_gm2ub_align(dst, src, 1U, bytes, 0U, 0U, false,
        asc_load_l2_cache_mode::NOTALLOC_CLEAN, bytes, uint32_t(Align(bytes, 32)));
}
// Product Dispatch uses these exact strides for its fragmented wire format.
__aicore__ inline void ReadTokenFlags(__ubuf__ uint8_t* dst,__gm__ uint8_t* src,uint32_t fragments) {
    asc_copy_gm2ub_align(dst,src+480U,fragments,32U,0U,0U,false,
        asc_load_l2_cache_mode::NOTALLOC_CLEAN,512U,32U);
}
__aicore__ inline void ReadTokenPayload(__ubuf__ uint8_t* dst,__gm__ uint8_t* src,uint32_t fragments) {
    asc_copy_gm2ub_align(dst,src,fragments,480U,0U,0U,false,
        asc_load_l2_cache_mode::NOTALLOC_CLEAN,512U,480U);
}
__aicore__ inline void ReadFence() {
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID7);
}
__aicore__ inline void ScalarPublish() {
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID6);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID6);
}
__aicore__ inline void WriteBytes(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes) {
    asc_copy_ub2gm_align(dst, src, 1U, bytes,
        asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, uint32_t(Align(bytes, 32)));
}
__aicore__ inline void WriteFence() {
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
// Each 512B fragment carries an epoch beside its own 480B payload. A tail
// flag alone cannot establish visibility of earlier NIC writes.
__aicore__ inline uint32_t WireByte(uint32_t logical) { return logical / 480U * 512U + logical % 480U; }

// FP8 scales and float32 weights retain their original bit patterns. CPU
// reference and device vector codec share the same fragmented wire contract.
__aicore__ inline void ClearPacket(__ubuf__ uint8_t* wire, uint32_t bytes) {
    auto words = reinterpret_cast<__ubuf__ uint32_t*>(wire);
    for (uint32_t i = 0; i < bytes / 4U; ++i) words[i] = 0;
}
__aicore__ inline void SetEpoch(__ubuf__ uint8_t* wire, uint32_t bytes, uint32_t epoch) {
    for (uint32_t offset = 480; offset < bytes; offset += 512)
        for (uint32_t j = 0; j < 8; ++j)
            reinterpret_cast<__ubuf__ uint32_t*>(wire + offset)[j] = epoch;
}
#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
// The product uses the same asc SIMD API for its existing packet codec. Keep
// flags beside each fragment while moving payload with masked vector loads.
__simd_vf__ inline void EncodeVector(__ubuf__ uint8_t* wire, __ubuf__ uint8_t* raw,
                                     uint32_t bytes, uint32_t wireBytes, uint32_t epoch) {
    vector_uint32_t zeros, flags;
    const auto all=asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(zeros,0U,all);asc_duplicate_scalar(flags,epoch,all);
    for(uint32_t offset=0,remaining=wireBytes/4;offset<wireBytes/4;offset+=64)
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(wire)+offset,zeros,asc_update_mask_b32(remaining));
    for(uint32_t f=0;f<wireBytes/512;++f) {
        const uint32_t logical=f*480;
        uint32_t words=logical<bytes?(bytes-logical)/4:0;if(words>120)words=120;
        for(uint32_t i=0;i<words;i+=64) {
            vector_uint32_t data;asc_loadalign(data,reinterpret_cast<__ubuf__ uint32_t*>(raw+logical)+i);
            uint32_t n=words-i;
            asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(wire+f*512)+i,data,asc_update_mask_b32(n));
        }
        uint32_t n=8;asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(wire+f*512+480),flags,asc_update_mask_b32(n));
    }
}
__simd_vf__ inline void DecodeVector(__ubuf__ uint8_t* raw,__ubuf__ uint8_t* wire,uint32_t bytes) {
    for(uint32_t logical=0;logical<bytes;logical+=480) {
        uint32_t words=(bytes-logical)/4;if(words>120)words=120;
        for(uint32_t i=0;i<words;i+=64) {
            vector_uint32_t data;asc_loadalign(data,reinterpret_cast<__ubuf__ uint32_t*>(wire+(logical/480U)*512U)+i);
            uint32_t n=words-i;
            asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(raw+logical)+i,data,asc_update_mask_b32(n));
        }
    }
}
__aicore__ inline void VectorBegin() {
    asc_sync_notify(PIPE_S,PIPE_V,EVENT_ID6);asc_sync_wait(PIPE_S,PIPE_V,EVENT_ID6);
}
__aicore__ inline void VectorEnd() {
    asc_sync_notify(PIPE_V,PIPE_S,EVENT_ID6);asc_sync_wait(PIPE_V,PIPE_S,EVENT_ID6);
}
#endif
__aicore__ inline void Encode(__ubuf__ uint8_t* wire, __ubuf__ uint8_t* raw,
                              uint32_t bytes, uint32_t wireBytes, uint32_t epoch) {
#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
    VectorBegin();EncodeVector(wire,raw,bytes,wireBytes,epoch);VectorEnd();
#else
    ClearPacket(wire, wireBytes);
    auto input = reinterpret_cast<__ubuf__ uint32_t*>(raw);
    for (uint32_t i = 0; i < (bytes + 3) / 4; ++i)
        reinterpret_cast<__ubuf__ uint32_t*>(wire)[WireByte(i * 4) / 4] = input[i];
    SetEpoch(wire, wireBytes, epoch);
#endif
}
__aicore__ inline void Decode(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* wire, uint32_t bytes) {
#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
    VectorBegin();DecodeVector(raw,wire,bytes);VectorEnd();
#else
    auto output = reinterpret_cast<__ubuf__ uint32_t*>(raw);
    for (uint32_t i = 0; i < (bytes + 3) / 4; ++i)
        output[i] = reinterpret_cast<__ubuf__ uint32_t*>(wire)[WireByte(i * 4) / 4];
#endif
}
} // namespace deep_ep::ubx
