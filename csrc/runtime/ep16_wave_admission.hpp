// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace deepep::ep16_wave {
// Logical resource request only. Physical allocated/active Jetty counts must
// come from InspectJettys, including contexts not selected by a kernel.
inline bool Compact11Mode(const char* value)
{
    const std::string_view mode = value ? value : "";
    if (mode.empty() || mode == "default") return false;
    if (mode == "compact11") return true;
    throw std::invalid_argument("DEEPEP_UBX_EP16_URMA_JETTY_MODE must be default or compact11");
}
inline void ValidateCompact11(bool enabled, int world, bool udma, bool megamoe,
                              bool dedicated, bool rdma, bool dense)
{
    if (enabled && (world != 16 || !udma || megamoe || dedicated || rdma || dense))
        throw std::invalid_argument("compact11 requires EP16 MTE/UDMA, shared QPs and sparse admission");
}
inline constexpr uint64_t Compact11PeerMask(uint32_t rank, uint32_t peer)
{
    return rank == peer ? 0U : ((rank >> 2U) == (peer >> 2U) ? 1U : 0xffU);
}
inline void RequireLegacyHt(bool compact11)
{
    if (compact11)
        throw std::invalid_argument("compact11 Session cannot launch legacy 32-QP HT operators");
}
} // namespace deepep::ep16_wave
