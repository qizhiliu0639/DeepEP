// Copyright (c) 2026, Lu Lu
// Host admission for the independent UBX dispatch path. low_latency.cpp calls
// this before touching Session controls; no legacy-kernel fallback is allowed.
#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <string>
#include <deep_ep/layout/ep/ubx/workspace.hpp>

namespace deep_ep::ubx {

enum class DispatchImplementation { Default, UBX };

inline DispatchImplementation DispatchImplementationFromEnvironment()
{
    const char* value = std::getenv("DEEPEP_LL_DISPATCH_IMPL");
    const std::string_view name = value ? value : "default";
    if (name == "default") return DispatchImplementation::Default;
    if (name == "ubx") return DispatchImplementation::UBX;
    throw std::invalid_argument("DEEPEP_LL_DISPATCH_IMPL must be default or ubx");
}

inline std::string DispatchSignature(const UBXDispatchConfig& c, const Shape& s) {
    std::string key = "ubx-v2-dual-landing";
    const uint64_t values[] = {s.ep,s.ranksPerServer,s.maxBatchSize,s.numExperts,s.topK,s.hiddenSize,s.prequantized,
        c.remoteSendCores,c.localSendCores,c.relayCores,c.recvCores,c.maxTokens,
        c.localSendReuseRelay,c.remoteSendReuseRecv,c.relayBufferSlots,c.recvBufferSlots,c.recvCopyoutBatch,c.fullSend,c.payloadGroupSize,c.routeGroupSize};
    for (auto value : values) key += ":" + std::to_string(value);
    return key;
}
} // namespace deep_ep::ubx
