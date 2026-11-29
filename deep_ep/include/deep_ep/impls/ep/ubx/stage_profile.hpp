// Copyright (c) 2026, Lu Lu
#pragma once
#ifndef DEEPEP_UBX_STAGE_PROFILE
#define DEEPEP_UBX_STAGE_PROFILE 0
#endif
namespace deep_ep::ubx {
struct StageProfile {
#if DEEPEP_UBX_STAGE_PROFILE
    uint64_t records[16][4]{}; // count, summed cycles, first start, last end
    struct Scope {
        StageProfile& owner; uint32_t phase; uint64_t start;
        __aicore__ Scope(StageProfile& p,uint32_t i):owner(p),phase(i),start(AscendC::GetSystemCycle()) {}
        __aicore__ ~Scope() {
            const uint64_t end=AscendC::GetSystemCycle(); auto* row=owner.records[phase];
            if(!row[0]) row[2]=start;
            ++row[0];row[1]+=end-start;row[3]=end;
        }
    };
    __aicore__ void Save(__gm__ uint8_t* output,uint32_t core) {
        auto* dst=reinterpret_cast<__gm__ uint64_t*>(output)+uint64_t(core)*64;
        for(uint32_t i=0;i<64;++i) dst[i]=records[i/4][i%4];
        for(uint32_t line=0;line<8;++line) {
            AscendC::GlobalTensor<uint64_t> tensor; tensor.SetGlobalBuffer(dst+line*8,8);
            AscendC::DataCacheCleanAndInvalid<uint64_t,AscendC::CacheLine::SINGLE_CACHE_LINE,AscendC::DcciDst::CACHELINE_OUT>(tensor);
        }
    }
#else
    struct Scope { __aicore__ Scope(StageProfile&,uint32_t) {} };
    __aicore__ void Save(__gm__ uint8_t*,uint32_t) {}
#endif
};
}
