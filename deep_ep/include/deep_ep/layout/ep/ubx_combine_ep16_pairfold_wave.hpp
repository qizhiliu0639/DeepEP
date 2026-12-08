// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <deep_ep/layout/ep/ubx_combine_ep16_wave_common.hpp>
namespace deep_ep::ep16_wave::pairfold {
inline constexpr Topology kTopology = Topology::Pairfold;
inline constexpr Layout MakeLayout(uint32_t capacity=512, uint32_t stride=kRowBytes,
                                   bool fixedOwner=true) {
    return Layout(kTopology,capacity,stride,fixedOwner);
}
} // namespace deep_ep::ep16_wave::pairfold
