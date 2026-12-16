// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdlib>
#include <format>
#include <string>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include "kernels/ep/dispatch.hpp"
#include "v2.hpp"
#include "kernels/combine_pair8_layout.h"

namespace deep_ep {
inline void launch_combine_put(void* stream, uint32_t cores, uint32_t world, uint32_t bs, uint32_t ub_bytes,
                               int h, int k, int e, bool bf16, const deepep::ubx::PutLaunchPlan& plan, void* comm, void* expert,
                               void* destination, void* counts, void* weights, void* types, void* relay, void* mask,
                               void* output, void* tiling, uint32_t pitch, void* deviceLengths)
{
    std::string source;
    const bool pair8 = world == 16U;
    if (pair8) {
        // Capacity bounds the compiled variants. The device chooses the
        // active schedule from the current Dispatch counts on each replay.
        std::string defines;
        if (ub_bytes >= 128U * 1024U && pitch > UbxCombine::Pair8Layout::compactTokenLimit) {
            defines += "#define DEEPEP_PAIR8_URMA_STRIPE 1\n";
            defines += "#define DEEPEP_PAIR8_WAVE_MAILBOX 1\n";
            if (const char* wt = std::getenv("DEEPEP_PAIR8_WAVE_TOKENS")) {
                if (std::string(wt) == "128") defines += "#define DEEPEP_PAIR8_WAVE_TOKENS 128U\n";
            }
            uint32_t rdma_qps = 2U;
            if (const char* rq = std::getenv("DEEPEP_COMBINE_RDMA_QPS")) {
                char* end = nullptr;
                const unsigned long parsed = std::strtoul(rq, &end, 10);
                if (*rq && !*end && parsed <= 4UL) rdma_qps = uint32_t(parsed);
            }
            defines += std::format("#define DEEPEP_PAIR8_RDMA_QPS {}U\n", rdma_qps);
            uint32_t stage1_mem = 0U;
            if (const char* s1m = std::getenv("DEEPEP_COMBINE_STAGE1_MEM")) {
                if (std::string(s1m) == "1") stage1_mem = 1U;
                else if (std::string(s1m) == "2") stage1_mem = 2U;
            }
            defines += std::format("#define DEEPEP_PAIR8_STAGE1_MEM {}U\n", stage1_mem);
            if (ub_bytes >= 192U * 1024U) defines += "#define DEEPEP_PAIR8_FINAL_PAIR 1\n";
        }
        source = std::format(R"(
{}#define DEEPEP_PAIR8_ROW_HIDDEN {}
#define DEEPEP_PAIR8_WAVES {}
#define DEEPEP_PAIR8_FP16 {}
#include <ubx/kernels/combine_pair8_device.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR plan, GM_ADDR output,
    uint32_t bs, uint32_t rowLimit, uint32_t pitch, GM_ADDR lengths)
{{
    UbxCombine::Pair8::RunDevice(comm, expert, destination, counts, plan, output, {}, bs, rowLimit, pitch, lengths);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)", defines, h, (pitch + 31U) / 32U, int(!bf16), e);
    } else {
        const auto group = LlGroupForWorld(world);
        source = std::format(R"(
#include <ubx/kernels/combine_entry.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR weights,
    GM_ADDR types, GM_ADDR relay, GM_ADDR mask, GM_ADDR output, GM_ADDR tiling, uint32_t rowLimit)
{{
    CombinePut<{}, {}, {}, {}, {}, {}, {}>(comm, expert, destination, counts, weights, types, relay, mask,
                                            output, tiling, rowLimit);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)",
                                    group, h, k, e, ub_bytes, plan.wholeTable, plan.remoteFirst);
    }
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = dispatch_flags();
    options.extra_bisheng_flags.emplace_back("-ffp-contract=off");
    options.extra_bisheng_flags.emplace_back("-I" + jit->backend.toolkit.asc_devkit_include.parent_path().string());
    const auto kernel = jit->compile("combine_put", source, options);
    auto launch = jit->default_launch_options;
    launch.stream = static_cast<aclrtStream>(stream);
    launch.num_blocks = cores;
    launch.num_ubuf_bytes = ub_bytes;
    if (pair8) {
        jit->launch(kernel, launch, comm, expert, destination, counts, relay, output, bs, plan.capacityRows, pitch, deviceLengths);
        return;
    }
    jit->launch(kernel, launch, comm, expert, destination, counts, weights, types, relay, mask, output, tiling,
                plan.capacityRows);
}

inline void launch_combine_prescan(void* stream, uint32_t ub_bytes, int h, int e, bool bf16,
                                   void* comm, void* destination, void* counts, uint32_t rowLimit, uint32_t pitch)
{
    std::string defines = "#define DEEPEP_PAIR8_RDMA_QPS 0U\n#define DEEPEP_PAIR8_STAGE1_MEM 0U\n";
    if (const char* wt = std::getenv("DEEPEP_PAIR8_WAVE_TOKENS")) {
        if (std::string(wt) == "128") defines += "#define DEEPEP_PAIR8_WAVE_TOKENS 128U\n";
    }
    if (ub_bytes >= 192U * 1024U) defines += "#define DEEPEP_PAIR8_FINAL_PAIR 1\n";
    const std::string source = std::format(R"(
{}#define DEEPEP_PAIR8_ROW_HIDDEN {}
#define DEEPEP_PAIR8_WAVES {}
#define DEEPEP_PAIR8_FP16 {}
#include <ubx/kernels/combine_pair8_urma.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_prescan_jit(
    GM_ADDR comm, GM_ADDR destination, GM_ADDR counts, uint32_t rowLimit)
{{
    UbxCombine::Pair8Urma::Kernel::RunPrescan(comm, destination, counts, {}, rowLimit);
}}
static void __instantiate_kernel() {{ (void)&combine_prescan_jit; }}
)", defines, h, (pitch + 31U) / 32U, int(!bf16), e);
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = dispatch_flags();
    options.extra_bisheng_flags.emplace_back("-ffp-contract=off");
    options.extra_bisheng_flags.emplace_back("-I" + jit->backend.toolkit.asc_devkit_include.parent_path().string());
    const auto kernel = jit->compile("combine_prescan", source, options);
    auto launch = jit->default_launch_options;
    launch.stream = static_cast<aclrtStream>(stream);
    launch.num_blocks = 32U;  // Matches Pair8Urma::kReducers.
    launch.num_ubuf_bytes = ub_bytes;
    jit->launch(kernel, launch, comm, destination, counts, rowLimit);
}
}  // namespace deep_ep
