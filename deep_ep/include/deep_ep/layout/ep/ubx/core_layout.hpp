// Copyright (c) 2026, Lu Lu
#pragma once

// Physical core ranges and logical workers; source tasks stride over workers.
#include <deep_ep/layout/ep/ubx/config.hpp>
namespace deep_ep::ubx {
struct CoreLayout {
    uint64_t remoteBegin, localBegin, relayBegin, recvBegin, end;
    uint64_t relayWorkers, recvWorkers;
    DEEPEP_UBX_CONSTEXPR explicit CoreLayout(const UBXDispatchConfig& c)
        : remoteBegin(0), localBegin(c.remoteSendCores),
          relayBegin(localBegin + c.localSendCores), recvBegin(relayBegin + c.relayCores),
          end(recvBegin + c.recvCores),
          relayWorkers(uint64_t(c.relayCores) + (c.localSendReuseRelay ? c.localSendCores : 0)),
          recvWorkers(uint64_t(c.recvCores) + (c.remoteSendReuseRecv ? c.remoteSendCores : 0)) {}
};
}  // namespace deep_ep::ubx
