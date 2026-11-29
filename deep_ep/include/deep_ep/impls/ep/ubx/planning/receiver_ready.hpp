// Copyright (c) 2026, Lu Lu
// Batch flag sampling and ready/pending compaction adapted from Choasp's
// receiver_engine. Preserve every word of every product fragment epoch.
#pragma once
#include <deep_ep/impls/ep/ubx/device_io.hpp>
#include <deep_ep/impls/ep/ubx/planning/register_scan.hpp>
namespace deep_ep::ubx::planning {
constexpr uint32_t ReceiverSampleTasks=8;
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
__simd_vf__ inline void CompactReceiverReadyVector(__ubuf__ uint32_t* flags,
    uint32_t words,uint32_t tasks,uint32_t epoch,__ubuf__ uint32_t* indices,
    __ubuf__ uint32_t* ready,__ubuf__ uint32_t* waiting,__ubuf__ uint32_t* readyCount) {
    namespace R=AscendC::Reg;
    R::RegTensor<int32_t> signedLane;R::Arange(signedLane,0);
    auto& lane=reinterpret_cast<R::RegTensor<uint32_t>&>(signedLane);
    R::RegTensor<uint32_t> zero,one,wrap,status;
    auto all=R::CreateMask<uint32_t>();
    R::Duplicate(zero,0U);R::Duplicate(one,1U);R::Duplicate(wrap,63U);R::Duplicate(status,0U);
    for(uint32_t task=0;task<tasks;++task) {
        R::RegTensor<uint32_t> sum;R::Duplicate(sum,0U);
        for(uint32_t offset=0;offset<words;offset+=64U) {
            R::RegTensor<uint32_t> value,validCount,part;
            uint32_t n=words-offset;auto active=R::UpdateMask<uint32_t>(n);
            R::MaskReg equal;
            R::DataCopy(value,flags+task*words+offset);
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(equal,value,epoch,active);
            R::Select(validCount,one,zero,equal);
            R::Select(validCount,validCount,zero,active);
            register_scan::Scan<1,true>::Run(validCount,lane,wrap,zero,all);
            R::Gather(part,validCount,wrap);R::Add(sum,sum,part,all);
        }
        R::MaskReg matched,selected;
        R::Compares<uint32_t,AscendC::CMPMODE::EQ>(matched,sum,words,all);
        R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,lane,task,all);
        R::And(selected,selected,matched,all);R::Select(status,one,status,selected);
    }
    R::RegTensor<uint32_t> ids,compact;
    R::DataCopy(ids,indices);
    uint32_t n=tasks;auto active=R::UpdateMask<uint32_t>(n);
    R::MaskReg selected;
    R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,status,1U,active);
    R::UnalignRegForStore readyStore;
    R::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    R::Squeeze<uint32_t,R::GatherMaskMode::STORE_REG>(compact,ids,selected);
    R::StoreUnAlign(ready,compact,readyStore);R::StoreUnAlignPost(ready,readyStore);
    R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,status,0U,active);
    R::UnalignRegForStore waitingStore;
    R::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    R::Squeeze<uint32_t,R::GatherMaskMode::STORE_REG>(compact,ids,selected);
    R::StoreUnAlign(waiting,compact,waitingStore);R::StoreUnAlignPost(waiting,waitingStore);
    register_scan::Scan<1,true>::Run(status,lane,wrap,zero,all);
    R::Gather(compact,status,wrap);
    n=1;auto first=R::UpdateMask<uint32_t>(n);R::DataCopy(readyCount,compact,first);
}
#endif
__aicore__ inline uint32_t CompactReceiverReady(__ubuf__ uint32_t* flags,
    uint32_t words,uint32_t tasks,uint32_t epoch,__ubuf__ uint32_t* indices,
    __ubuf__ uint32_t* ready,__ubuf__ uint32_t* waiting,__ubuf__ uint32_t* readyCount) {
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
    VectorBegin();CompactReceiverReadyVector(flags,words,tasks,epoch,indices,ready,waiting,readyCount);VectorEnd();
    return readyCount[0];
#else
    uint32_t nr=0,nw=0;
    for(uint32_t task=0;task<tasks;++task) {
        bool match=true;
        for(uint32_t w=0;w<words;++w)match=match && flags[task*words+w]==epoch;
        if(match)ready[nr++]=indices[task];else waiting[nw++]=indices[task];
    }
    readyCount[0]=nr;return nr;
#endif
}
}
