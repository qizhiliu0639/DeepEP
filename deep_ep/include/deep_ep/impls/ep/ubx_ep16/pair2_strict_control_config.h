#pragma once
#include <cstdint>
#ifndef DEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK
#define DEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK 0
#endif
namespace deep_ep::ubx_combine_ep16::pair2_strict {
constexpr uint32_t kControlMask=DEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK;
static_assert(kControlMask<=3U,"Pair2 control mask must be0..3");
constexpr bool kBulkPublish=(kControlMask&1U)!=0U,kCacheControl=(kControlMask&2U)!=0U;
}
