// Copyright (c) 2026, Lu Lu
// CPU contract tests for UBX route-derived task grouping and product output
// order. These exercise tasks.hpp without a CANN runtime or device emulation.
// CPU 测试：校验任务合包、分核完整性及产品输出顺序，不证明设备同步正确性。
#include <deep_ep/impls/ep/ubx/planning/tasks.hpp>
#include <array>
#include <cassert>
#include <vector>
using namespace deep_ep::ubx::planning;

template<uint32_t MaxTokens>
void aggregation() {
    // Deliberate selection gaps, peer changes and destination-address gaps.
    std::array<uint32_t, 10> routes{192, 192, 192, 192, 0, 192, 192, 192, 192, 192};
    std::array<Landing, 10> landings{};
    for (uint32_t i = 0; i < 10; ++i)
        landings[i] = {i < 7 ? 16U : 17U, uint64_t(i + (i >= 9 ? 1 : 0)) * 4096};
    auto reader = [&](uint32_t token, uint32_t) { return routes[token]; };
    auto landing = [&](uint32_t token) { return landings[token]; };
    std::vector<SendTask> tasks;
    assert((ValidRoutes<384, 1>(10, reader)));
    auto sink = [&](uint32_t index, SendTask task) { assert(index == tasks.size()); tasks.push_back(task); };
    const uint32_t count = GenerateSendTasks<32, 16, 384, 1, MaxTokens>(10, 1, 4096, false, reader, landing, sink);
    assert(count == tasks.size());
    std::array<uint32_t, 10> seen{};
    for (const auto& task : tasks) {
        assert(task.tokenCount <= MaxTokens && task.tokenCount > 0);
        for (uint32_t j = 0; j < task.tokenCount; ++j) {
            const uint32_t token = task.firstSourceToken + j;
            assert(routes[token] == 192);
            assert(landings[token].peer == task.peer);
            assert(landings[token].offset == task.destinationOffset + j * 4096);
            ++seen[token];
        }
    }
    for (uint32_t i = 0; i < 10; ++i) assert(seen[i] == uint32_t(i != 4));
    if constexpr (MaxTokens == 1) assert(count == 9);
    if constexpr (MaxTokens == 2) assert(count == 5);
    if constexpr (MaxTokens == 3) assert(count == 5);
    if constexpr (MaxTokens == 4) assert(count == 4);
    for (uint32_t workers : {1U, 8U, 16U, 24U}) {
        std::vector<uint32_t> covered(count, 0);
        for (uint32_t owner = 0; owner < workers; ++owner) {
            const auto range = OwnedTasks(count, owner, workers);
            for (uint32_t task = range.first; task < range.first + range.count; ++task) ++covered[task];
        }
        for (auto n : covered) assert(n == 1);
    }
    tasks.clear();
    GenerateSendTasks<32, 16, 384, 1, MaxTokens>(10, 1, 4096, true, reader, landing, sink);
    uint32_t tokens = 0;
    for (auto task : tasks) tokens += task.tokenCount;
    assert(tokens == 10);
    routes[0] = 384;
    assert((!ValidRoutes<384, 1>(10, reader)));
    routes[0] = UINT32_MAX;
    assert((ValidRoutes<384, 1>(10, reader)));
}

int main() {
    aggregation<1>(); aggregation<2>(); aggregation<3>(); aggregation<4>();
    // The user's two-expert/four-source example, padded to EP32 with zero B.
    const uint32_t counts[2][4]{{2,1,0,3},{1,2,1,0}};
    const uint64_t expected[2][4]{{2,3,3,6},{7,9,10,10}};
    auto route = [&](uint32_t source, uint32_t token, uint32_t k) {
        return token < counts[k][source] ? k : UINT32_MAX;
    };
    auto bs = [](uint32_t source) { return source < 4 ? 3U : 0U; };
    uint64_t prefix[2][32]{};
    uint64_t experts[2]{};
    std::vector<ReceiveTask> rows;
    uint64_t n = BuildDensePlan<32, 64, 2>(0, route, bs,
        [&](uint32_t e, uint32_t s, uint64_t p) { prefix[e][s] = p; },
        [&](uint32_t e, uint64_t c) { experts[e] = c; },
        [&](ReceiveTask task) { rows.push_back(task); });
    assert(n == 10 && rows.size() == 10 && experts[0] == 6 && experts[1] == 4);
    for (uint32_t e = 0; e < 2; ++e)
        for (uint32_t source = 0; source < 4; ++source) assert(prefix[e][source] == expected[e][source]);
    for (uint32_t i = 0; i < rows.size(); ++i) {
        assert(rows[i].outputRow == i);
        assert(rows[i].topkIndex == rows[i].localExpert);
        if (i) {
            const auto& a = rows[i-1]; const auto& b = rows[i];
            assert(a.localExpert < b.localExpert ||
                (a.localExpert == b.localExpert && (a.sourceRank < b.sourceRank ||
                    (a.sourceRank == b.sourceRank && a.sourceToken < b.sourceToken))));
        }
    }
    for (uint32_t workers : {8U, 12U, 16U, 24U, 40U}) {
        std::array<uint32_t, 32> seen{};
        for (uint32_t worker = 0; worker < workers; ++worker) {
            const auto range = OwnedSources(32, worker, workers);
            for (uint32_t s = range.first; s < range.first + range.count; ++s) ++seen[s];
        }
        for (auto count : seen) assert(count == 1);
    }
}
