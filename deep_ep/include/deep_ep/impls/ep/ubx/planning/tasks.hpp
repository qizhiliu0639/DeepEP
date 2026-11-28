// Copyright (c) 2026, Lu Lu
// Parameterized route-derived plans for UBX dispatch. Adapted from TileXR
// sender_plan.h and dense_receiver_plan.h at cdeffb1. Callers provide route
// readers and task sinks so the same plan contract works with UB and CPU data.
// UBX 路由任务规划：调用方提供路由读取及任务输出，供设备与 CPU 校验共用。
#pragma once
#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_PLAN_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_PLAN_INLINE inline
#endif

namespace deep_ep::ubx::planning {
struct TaskRange { uint32_t first, count; };
// The caller validates workers > 0 and owner < workers at launch admission.
DEEPEP_UBX_PLAN_INLINE TaskRange OwnedTasks(uint32_t count, uint32_t owner, uint32_t workers) {
    const uint32_t n = count / workers, remainder = count % workers;
    return {owner * n + (owner < remainder ? owner : remainder), n + uint32_t(owner < remainder)};
}
struct SendTask {
    uint32_t peer;
    uint32_t firstSourceToken;
    uint32_t tokenCount;
    uint64_t destinationOffset;
};
struct Landing { uint32_t peer; uint64_t offset; };
struct ReceiveTask {
    uint32_t localExpert, sourceRank, sourceToken, topkIndex;
    uint64_t outputRow;
};

// All routes are validated, including in full_send mode. UINT32_MAX denotes
// an invalid/masked route; other out-of-range experts are admission errors.
template<uint32_t Experts, uint32_t TopK, class RouteReader>
DEEPEP_UBX_PLAN_INLINE bool ValidRoutes(uint32_t bs, const RouteReader& routes) {
    for (uint32_t token = 0; token < bs; ++token)
        for (uint32_t k = 0; k < TopK; ++k) {
            const uint32_t expert = routes(token, k);
            if (expert != UINT32_MAX && expert >= Experts) return false;
        }
    return true;
}

// Build the COMPLETE task stream before OwnedTasks splits it between senders.
// LandingReader(token) supplies the product layout's exact peer and sparse
// address. Grouping requires all three invariants, not merely token adjacency.
// TaskSink(index, task) writes to caller-owned planning storage.
template<uint32_t EP, uint32_t RanksPerServer, uint32_t Experts,
         uint32_t TopK, uint32_t MaxTokens, class RouteReader, class LandingReader, class TaskSink>
DEEPEP_UBX_PLAN_INLINE uint32_t GenerateSendTasks(
    uint32_t bs, uint32_t destinationServer, uint64_t stride, bool fullSend,
    const RouteReader& routes, const LandingReader& landing, const TaskSink& sink) {
    static_assert(EP == 32 && RanksPerServer == 16 && Experts % EP == 0);
    static_assert(TopK > 0 && MaxTokens > 0 && MaxTokens <= 4);
    constexpr uint32_t expertsPerServer = Experts / (EP / RanksPerServer);
    uint32_t count = 0;
    SendTask pending{};
    for (uint32_t token = 0; token < bs; ++token) {
        bool hit = fullSend;
        for (uint32_t k = 0; k < TopK; ++k) {
            const uint32_t expert = routes(token, k);
            hit |= expert != UINT32_MAX && expert / expertsPerServer == destinationServer;
        }
        if (!hit) continue;
        const Landing target = landing(token);
        if (pending.tokenCount && pending.tokenCount < MaxTokens &&
            pending.peer == target.peer && pending.firstSourceToken + pending.tokenCount == token &&
            pending.destinationOffset + uint64_t(pending.tokenCount) * stride == target.offset) {
            ++pending.tokenCount;
        } else {
            if (pending.tokenCount) sink(count++, pending);
            pending = {target.peer, token, 1, target.offset};
        }
    }
    if (pending.tokenCount) sink(count++, pending);
    return count;
}

// Dense rows and inclusive send_counts use expert-major/source-major order.
// RouteReader(source, token, k) returns the exchanged route. SourceBS(source)
// supplies actual B; capacity M never determines the number of valid rows.
// CountSink(expert, source, inclusivePrefix), ExpertSink(expert, trueCount),
// RowSink(task) write disjoint product metadata. Repeated expert IDs retain
// their separate TopK identity. Valid routing inputs may enforce uniqueness.
template<uint32_t EP, uint32_t Experts, uint32_t TopK,
         class RouteReader, class SourceBS, class CountSink, class ExpertSink, class RowSink>
DEEPEP_UBX_PLAN_INLINE uint64_t BuildDensePlan(
    uint32_t rank, const RouteReader& routes, const SourceBS& sourceBS,
    const CountSink& counts, const ExpertSink& expertCounts, const RowSink& rows) {
    static_assert(Experts % EP == 0 && TopK > 0);
    constexpr uint32_t localExperts = Experts / EP;
    uint64_t row = 0;
    for (uint32_t localExpert = 0; localExpert < localExperts; ++localExpert) {
        const uint64_t start = row;
        const uint32_t globalExpert = rank * localExperts + localExpert;
        for (uint32_t source = 0; source < EP; ++source) {
            for (uint32_t token = 0; token < sourceBS(source); ++token)
                for (uint32_t k = 0; k < TopK; ++k)
                    if (routes(source, token, k) == globalExpert) {
                        rows(ReceiveTask{localExpert, source, token, k, row});
                        ++row;
                    }
            counts(localExpert, source, row);
        }
        expertCounts(localExpert, row - start);
    }
    return row;
}

// A receiver or relay worker owns source tasks, independently of physical
// core count. With reuse enabled the caller supplies the combined worker
// count; disabling reuse redistributes the same EP source tasks.
DEEPEP_UBX_PLAN_INLINE TaskRange OwnedSources(uint32_t ep, uint32_t worker, uint32_t workers) {
    return OwnedTasks(ep, worker, workers);
}
} // namespace deep_ep::ubx::planning
#undef DEEPEP_UBX_PLAN_INLINE
