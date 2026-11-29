// Copyright (c) 2026, Lu Lu
#pragma once

// Host admission and device specialization share these UBX dispatch parameters.
#include <cstdint>
#if !defined(__CCE_AICORE__) && !defined(__CCE__) && !defined(__NPU_ARCH__)
#include <cstdlib>
#include <stdexcept>
#include <string>
#endif

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_CONSTEXPR constexpr __aicore__
#else
#define DEEPEP_UBX_CONSTEXPR constexpr
#endif

namespace deep_ep::ubx {
struct Shape {
    uint32_t ep = 32;
    uint32_t ranksPerServer = 16;
    uint32_t maxBatchSize = 128;
    uint32_t numExperts = 384;
    uint32_t topK = 8;
    uint32_t hiddenSize = 3584;
    bool prequantized = true;
};

struct UBXDispatchConfig {
    uint32_t remoteSendCores = 16;
    uint32_t localSendCores = 8;
    uint32_t relayCores = 16;
    uint32_t recvCores = 16;
    bool localSendReuseRelay = true;
    bool remoteSendReuseRecv = true;
    uint32_t maxTokens = 2;
    uint32_t relayBufferSlots = 8;
    uint32_t recvBufferSlots = 16;
    uint32_t recvCopyoutBatch = 4;
    bool fullSend = false;
    uint32_t payloadGroupSize = 8;
    uint32_t routeGroupSize = 4;

    DEEPEP_UBX_CONSTEXPR uint64_t TotalCores() const {
        return uint64_t(remoteSendCores) + localSendCores + relayCores + recvCores;
    }
#if !defined(__CCE_AICORE__) && !defined(__CCE__) && !defined(__NPU_ARCH__)
    static UBXDispatchConfig FromEnvironment();
#endif
};

#if !defined(__CCE_AICORE__) && !defined(__CCE__) && !defined(__NPU_ARCH__)
inline uint32_t EnvironmentUInt(const char* name, uint32_t fallback) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    uint64_t result = 0;
    if (!*value) throw std::invalid_argument(std::string(name) + " must be a nonempty unsigned integer");
    for (const char* p = value; *p; ++p) {
        if (*p < '0' || *p > '9') throw std::invalid_argument(std::string(name) + " must be unsigned decimal");
        result = result * 10 + uint32_t(*p - '0');
        if (result > UINT32_MAX) throw std::invalid_argument(std::string(name) + " exceeds uint32");
    }
    return uint32_t(result);
}
inline bool EnvironmentBool(const char* name, bool fallback) {
    uint32_t value = EnvironmentUInt(name, fallback ? 1 : 0);
    if (value > 1) throw std::invalid_argument(std::string(name) + " must be 0 or 1");
    return value != 0;
}
inline UBXDispatchConfig UBXDispatchConfig::FromEnvironment() {
    UBXDispatchConfig c;
    c.remoteSendCores = EnvironmentUInt("DEEPEP_UBX_REMOTE_SEND_CORES", c.remoteSendCores);
    c.localSendCores = EnvironmentUInt("DEEPEP_UBX_LOCAL_SEND_CORES", c.localSendCores);
    c.relayCores = EnvironmentUInt("DEEPEP_UBX_RELAY_CORES", c.relayCores);
    c.recvCores = EnvironmentUInt("DEEPEP_UBX_RECV_CORES", c.recvCores);
    c.payloadGroupSize = EnvironmentUInt("DEEPEP_UBX_PAYLOAD_GROUP_SIZE", c.payloadGroupSize);
    c.routeGroupSize = EnvironmentUInt("DEEPEP_UBX_ROUTE_GROUP_SIZE", c.routeGroupSize);
    c.maxTokens = EnvironmentUInt("DEEPEP_UBX_MAX_TOKENS", c.maxTokens);
    c.relayBufferSlots = EnvironmentUInt("DEEPEP_UBX_RELAY_SLOTS", c.relayBufferSlots);
    c.recvBufferSlots = EnvironmentUInt("DEEPEP_UBX_RECV_SLOTS", c.recvBufferSlots);
    c.recvCopyoutBatch = EnvironmentUInt("DEEPEP_UBX_COPYOUT_BATCH", c.recvCopyoutBatch);
    c.localSendReuseRelay = EnvironmentBool("DEEPEP_UBX_LOCAL_SEND_REUSE_RELAY", c.localSendReuseRelay);
    c.remoteSendReuseRecv = EnvironmentBool("DEEPEP_UBX_REMOTE_SEND_REUSE_RECV", c.remoteSendReuseRecv);
    const char* mode = std::getenv("DEEPEP_UBX_SEND_MODE");
    if (mode) {
        if (std::string(mode) != "routed" && std::string(mode) != "full_send")
            throw std::invalid_argument("DEEPEP_UBX_SEND_MODE must be routed or full_send");
        c.fullSend = std::string(mode) == "full_send";
    }
    return c;
}
#endif
}  // namespace deep_ep::ubx
