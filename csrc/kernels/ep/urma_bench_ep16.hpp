// Host DeepJIT launcher for EP16 URMA (UDMA) vs MTE topology microbenchmarks.
#pragma once

#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

#include <acl/acl.h>
#include <deep_ep/layout/ep/ubx_ep16_urma_bench.hpp>

#include "combine_ep16.hpp"
#include "runtime/jit.hpp"

namespace deep_ep {

inline void launch_ep16_urma_bench(
    void* sym_base,
    void* timing_out,
    uint32_t mode,
    uint32_t transport,
    uint32_t rank,
    uint32_t bs,
    uint32_t num_chunks,
    uint32_t qps_per_peer,
    uint32_t bytes_override,
    uint64_t epoch,
    uint32_t cores,
    uint32_t ub_bytes,
    void* stream, uint32_t packet_bytes = 0U) {
    namespace b = ubx_ep16_urma_bench;
    if (sym_base == nullptr || stream == nullptr)
        throw std::invalid_argument("EP16 URMA bench requires valid symmetric workspace and stream");
    if (mode >= b::kNumModes)
        throw std::invalid_argument("EP16 URMA bench mode must be 0..19");
    if (transport > 1U)
        throw std::invalid_argument("EP16 URMA bench transport must be 0 (URMA) or 1 (MTE)");
    if (rank >= b::kWorld || cores != b::kCores)
        throw std::invalid_argument("EP16 URMA bench requires world=16, rank in 0..15, and 56 AIV cores");
    if (bs == 0U || bs > b::kMaxBs || num_chunks == 0U || num_chunks > (b::IsFanout(static_cast<b::BenchMode>(mode)) ? b::kMaxFanoutChunks : b::kMaxChunks))
        throw std::invalid_argument("EP16 URMA bench bs must be 1..512 and num_chunks exceeds mode limit (16 normal,1024 fanout)");
    if (qps_per_peer == 0U || qps_per_peer > b::kMaxQpsPerPeer)
        throw std::invalid_argument("EP16 URMA bench qps_per_peer must be 1 or 2");
    if (bytes_override > b::Workspace::kMaxFmLinkBytes)
        throw std::invalid_argument("EP16 URMA bench bytes_override exceeds workspace slot size");
    const auto bench_mode = static_cast<b::BenchMode>(mode);
    if (b::IsFanout(bench_mode) && (qps_per_peer != 1U ||
        (packet_bytes != 4096U && packet_bytes != 8192U && packet_bytes != 16384U) ||
        num_chunks != (uint64_t(bytes_override ? bytes_override : bs*b::kRowBytes)+packet_bytes-1U)/packet_bytes))
        throw std::invalid_argument("Fanout requires QP1,4/8/16KiB packets and exact chunk count");
    const bool is_clos = !b::IsFanout(bench_mode) && bench_mode != b::BenchMode::FmSingle && bench_mode != b::BenchMode::FmAll3 &&
                         bench_mode != b::BenchMode::Combine4x4 && bench_mode != b::BenchMode::Combine8x2;
    if ((is_clos || bench_mode==b::BenchMode::Combine4x4 || bench_mode==b::BenchMode::Combine8x2) && bytes_override > b::Workspace::kMaxClosLinkBytes)
        throw std::invalid_argument("EP16 URMA bench Clos bytes_override exceeds 4 MiB Clos slot");

    const std::string source = std::format(R"(
#include <deep_ep/impls/ep/ubx_ep16_urma_bench.hpp>
using namespace deep_ep::ubx_ep16_urma_bench;
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void ep16_urma_bench_jit(
    __gm__ uint8_t* sym_base, __gm__ uint64_t* timing_out,
    uint32_t rank, uint32_t bs, uint32_t num_chunks, uint32_t qps_per_peer,
    uint32_t bytes_override, uint64_t epoch, uint32_t packet_bytes) {{
    RunEp16UrmaBench<static_cast<BenchMode>({}U), static_cast<BenchTransport>({}U), {}U>(
        sym_base, timing_out, rank, bs, num_chunks, qps_per_peer, bytes_override, epoch, packet_bytes);
}}
static void __instantiate_kernel() {{
    auto p = reinterpret_cast<void*>(&ep16_urma_bench_jit);
    (void)p;
}}
)",
                                           mode, transport, ub_bytes);

    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = combine_ep16_flags(0U);
    const std::string name = std::format("ep16_urma_bench_m{}_t{}", mode, transport);
    const auto kernel = jit->compile(name, source, options);

    deep_jit::ascend::LaunchOptions launch;
    launch.stream = static_cast<aclrtStream>(stream);
    launch.num_blocks = cores;
    launch.num_ubuf_bytes = ub_bytes;
    jit->launch(kernel, launch, sym_base, timing_out, rank, bs, num_chunks, qps_per_peer, bytes_override, epoch, packet_bytes);
}

inline void launch_ep16_urma_bench_inspect(
    void* sym_base,void* out,uint32_t mode,uint32_t rank,uint32_t qps,
    uint32_t cores,uint32_t ub_bytes,void* stream){
    namespace b=ubx_ep16_urma_bench;
    if(!sym_base || !out || !stream || mode>=b::kNumModes || rank>=b::kWorld ||
       cores!=b::kCores || qps<1U || qps>b::kMaxQpsPerPeer || ub_bytes<1024U)
        throw std::invalid_argument("EP16 URMA inspector requires valid buffers/mode/rank,56 cores and1/2 lanes");
    const std::string source=std::format(R"(
#include <deep_ep/impls/ep/ubx_ep16_urma_bench.hpp>
using namespace deep_ep::ubx_ep16_urma_bench;
extern "C" [[bisheng::core_ratio(0,1)]] __global__ __aicore__ void ep16_urma_inspect_jit(
    __gm__ uint8_t* sym_base,__gm__ uint64_t* out,uint32_t rank,uint32_t qps) {{
    (void)sym_base;
    RunEp16UrmaInspect<static_cast<BenchMode>({}U),{}U>(out,rank,qps);
}}
static void __instantiate_kernel() {{auto p=reinterpret_cast<void*>(&ep16_urma_inspect_jit);(void)p;}}
)",mode,ub_bytes);
    deep_jit::ascend::CompilerOptions options;options.extra_bisheng_flags=combine_ep16_flags(0U);
    const auto kernel=jit->compile(std::format("ep16_urma_inspect_m{}",mode),source,options);
    deep_jit::ascend::LaunchOptions launch;launch.stream=static_cast<aclrtStream>(stream);
    launch.num_blocks=cores;launch.num_ubuf_bytes=ub_bytes;
    jit->launch(kernel,launch,sym_base,out,rank,qps);
}

}  // namespace deep_ep
