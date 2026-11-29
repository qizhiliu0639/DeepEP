// Copyright (c) 2026, Lu Lu
// Register prefix-max/sum adapted from TileXR UBX register_scan.h. Six gather
// stages keep the 64-lane packet-run scan inside vector registers.
#pragma once
#include <cstdint>
#if (defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)) && !defined(DEEPEP_UBX_CPU_DOUBLE)
#include <kernel_operator.h>
namespace deep_ep::ubx::planning::register_scan {
constexpr uint16_t kLanes=64;
template<uint16_t Step, bool Sum=false> struct Scan {
    __simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>& prefix,
        AscendC::MicroAPI::RegTensor<uint32_t>& lane, AscendC::MicroAPI::RegTensor<uint32_t>& wrap,
        AscendC::MicroAPI::RegTensor<uint32_t>& zero, AscendC::MicroAPI::MaskReg& all) {
        namespace R=AscendC::MicroAPI;
        R::RegTensor<uint32_t> index,shifted;
        R::MaskReg hasPrevious;
        R::Adds(index,lane,uint32_t(kLanes-Step),all);R::And(index,index,wrap,all);
        R::Gather(shifted,prefix,index);
        R::Compares<uint32_t,AscendC::CMPMODE::GE>(hasPrevious,lane,uint32_t(Step),all);
        R::Select(shifted,shifted,zero,hasPrevious);
        if constexpr(Sum) R::Add(prefix,prefix,shifted,all);
        else {
            R::MaskReg takeShifted;
            R::Compare<uint32_t,AscendC::CMPMODE::LT>(takeShifted,prefix,shifted,all);
            R::Select(prefix,shifted,prefix,takeShifted);
        }
        Scan<Step*2,Sum>::Run(prefix,lane,wrap,zero,all);
    }
};
template<bool Sum> struct Scan<64,Sum> {
    __simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>&,
        AscendC::MicroAPI::RegTensor<uint32_t>&,AscendC::MicroAPI::RegTensor<uint32_t>&,
        AscendC::MicroAPI::RegTensor<uint32_t>&,AscendC::MicroAPI::MaskReg&) {}
};
}
#endif
namespace deep_ep::ubx::planning::register_scan {
// CPU oracle uses the identical doubling-stage scan, not an independent
// packetization rule. Count is at most one physical 64-lane register.
template<bool Sum=false>
inline void Reference(uint32_t* lanes,uint32_t count) {
    for(uint32_t step=1;step<count;step*=2)
        for(uint32_t i=count;i-- >step;) {
            if constexpr(Sum) lanes[i]+=lanes[i-step];
            else if(lanes[i]<lanes[i-step]) lanes[i]=lanes[i-step];
        }
}
}
