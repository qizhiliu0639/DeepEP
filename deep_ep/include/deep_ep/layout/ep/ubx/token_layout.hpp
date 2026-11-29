// Copyright (c) 2026, Lu Lu
#pragma once

// Shared logical payload: hidden, opaque scales, weights. Both wire formats
// interleave each 480B payload fragment with a 32B epoch flag. Receivers check
// every fragment; a trailing flag alone cannot prove an RDMA body is visible.
#include <deep_ep/layout/ep/ubx/config.hpp>

namespace deep_ep::ubx {
DEEPEP_UBX_CONSTEXPR uint64_t Align(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}
struct TokenLayout {
    uint64_t hiddenBytes, scaleBytes, scalePaddingBytes, weightBytes;
    uint64_t scaleOffset, weightOffset, payloadBytes;
    uint64_t remoteFlagOffset, remoteTokenStride, localTokenStride;
    DEEPEP_UBX_CONSTEXPR explicit TokenLayout(const Shape& s)
        : hiddenBytes(uint64_t(s.hiddenSize) * (s.prequantized ? 1 : 2)),
          scaleBytes(s.prequantized ? ((uint64_t(s.hiddenSize) + 127) / 128) * 4 : 0),
          scalePaddingBytes(Align(scaleBytes,32)-scaleBytes),
          weightBytes(uint64_t(s.topK) * 4), scaleOffset(hiddenBytes),
          weightOffset(scaleOffset + scaleBytes + scalePaddingBytes), payloadBytes(Align(weightOffset + weightBytes, 32)),
          remoteFlagOffset(480U), remoteTokenStride(((payloadBytes + 479) / 480) * 512),
          localTokenStride(((payloadBytes + 479) / 480) * 512) {}
};
}  // namespace deep_ep::ubx
