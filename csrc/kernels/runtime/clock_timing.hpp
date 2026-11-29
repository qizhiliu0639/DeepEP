// Copyright (c) 2026, Lu Lu
// Clock sample arithmetic shared by the calibration kernel and CPU regression.
#pragma once
#include <cstdint>
#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
#define DEEPEP_CLOCK_INLINE __aicore__ inline
#else
#define DEEPEP_CLOCK_INLINE inline
#endif
namespace deepep::clock_alignment {
DEEPEP_CLOCK_INLINE bool ClockDifference(uint64_t lhs, uint64_t rhs, int64_t* result) {
    constexpr uint64_t max = 0x7fffffffffffffffULL;
    const uint64_t amount = lhs >= rhs ? lhs-rhs : rhs-lhs;
    if (amount > max) return false;
    *result = lhs >= rhs ? int64_t(amount) : -int64_t(amount);
    return true;
}
// Send endpoints must precede publication and receive endpoints must follow
// completed reads. Midpoints of overlapping DMA intervals violate this order.
DEEPEP_CLOCK_INLINE bool CalculateClockSample(uint64_t t0, uint64_t t1, uint64_t t2, uint64_t t3,
                                             uint64_t* rtt, int64_t* offset) {
    int64_t first=0,second=0;
    if (t3<t0 || t2<t1 || t3-t0<t2-t1 ||
        !ClockDifference(t1,t0,&first) || !ClockDifference(t2,t3,&second)) return false;
    *rtt=(t3-t0)-(t2-t1);
    *offset=(first<0)!=(second<0) ? (first+second)/2 :
        first/2+second/2+(first%2+second%2)/2;
    return true;
}
}
#undef DEEPEP_CLOCK_INLINE
