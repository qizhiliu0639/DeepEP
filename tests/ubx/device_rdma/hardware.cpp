// Copyright (c) 2026, Lu Lu
#include "probe.hpp"
#include "acl/acl.h"
#include "runtime/rt.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// The pinned SDK exports its Host bootstrap barrier. The API probe must not
// depend on SDK device RDMA/barrier kernels to establish whether our sends work.
int32_t aclshmemi_control_barrier_all();

namespace {
void check(int status, const char* operation)
{
    if (status) throw std::runtime_error(std::string(operation) + " status=" + std::to_string(status));
}
void barrier()
{
    check(aclshmemi_control_barrier_all(), "Host bootstrap barrier");
}
uint8_t pattern(uint32_t rank, uint32_t round, uint32_t offset)
{
    // Every four-byte group carries a round-dependent word, so stale payload
    // cannot pass after repeated use of the same 32 landing slots.
    const uint32_t word = (round * 0x9e3779b1U) ^ (rank * 0x85ebca6bU) ^ ((offset / 4) * 0xc2b2ae35U);
    return uint8_t(word >> ((offset % 4) * 8));
}
uint32_t number(const char* text, uint32_t limit)
{
    size_t end = 0;
    const auto value = std::stoull(text, &end);
    if (text[0] == '-' || text[end] != '\0' || value > limit)
        throw std::runtime_error("Invalid numeric argument");
    return uint32_t(value);
}

struct Kernel {
    std::vector<uint8_t> image;
    void* binary = nullptr;
    uint64_t signature = 0;
    explicit Kernel(const char* path)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file || file.tellg() < 64) throw std::runtime_error("Cannot read probe ELF");
        image.resize(size_t(file.tellg()));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(image.data()), image.size());
        if (!file || std::memcmp(image.data(), "\177ELF", 4)) throw std::runtime_error("Invalid probe ELF");
        rtDevBinary_t descriptor{};
        descriptor.magic = 0x41415246U;
        descriptor.data = image.data();
        descriptor.length = image.size();
        check(rtDevBinaryRegister(&descriptor, &binary), "register probe ELF");
        check(rtFunctionRegister(binary, &signature, "deepep_rdma_probe", "deepep_rdma_probe", 0),
              "register probe entry");
    }
    void launch(void* arguments, aclrtStream stream)
    {
        uint64_t address = reinterpret_cast<uint64_t>(arguments);
        rtArgsEx_t args{};
        args.args = &address;
        args.argsSize = sizeof(address);
        rtTaskCfgInfo_t task{};
        check(rtKernelLaunchWithFlagV2(&signature, 1, &args, nullptr, stream, 0, &task), "launch probe");
        check(aclrtSynchronizeStreamWithTimeout(stream, 60000), "probe completion");
    }
    void close()
    {
        check(rtDevBinaryUnRegister(binary), "unregister probe ELF");
    }
};

void run(uint32_t rank, uint32_t device, uint32_t gid_index, const char* endpoint, const char* elf,
         uint32_t total_writes, uint32_t launch_writes, uint32_t qp_count, uint32_t qp_index,
         uint32_t num_sges, uint32_t batch_writes)
{
    check(aclInit(nullptr), "aclInit");
    check(aclrtSetDevice(device), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    check(aclrtCreateStream(&stream), "create stream");
    aclshmemx_init_attr_t attr{};
    aclshmemx_uniqueid_t uid{};
    uid.version = ACLSHMEM_UNIQUEID_VERSION;
    uid.my_pe = rank;
    uid.n_pes = 2;
    attr.my_pe = rank;
    attr.n_pes = 2;
    attr.local_mem_size = 64ULL * 1024 * 1024;
    if (std::strlen(endpoint) >= sizeof(attr.ip_port)) throw std::runtime_error("Endpoint too long");
    std::strcpy(attr.ip_port, endpoint);
    attr.comm_args = &uid;
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_ROCE;
    attr.option_attr.shm_init_timeout = 120;
    attr.option_attr.shm_create_timeout = 120;
    attr.option_attr.control_operation_timeout = 120;
    check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, qp_count), "set QP count");
    std::cerr << "shmem_init_begin rank=" << rank << std::endl;
    check(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), "SHMEM init");
    std::cerr << "shmem_init_pass rank=" << rank << std::endl;
    auto* region = static_cast<uint8_t*>(aclshmem_align(64, ubx::kRdmaProbeRegionBytes));
    if (!region) throw std::runtime_error("Symmetric allocation failed");
    void *state = nullptr, *pending = nullptr, *result = nullptr, *arguments = nullptr;
    check(aclrtMalloc(&state, 64, ACL_MEM_MALLOC_HUGE_FIRST), "allocate state");
    check(aclrtMalloc(&pending, 64 * 8, ACL_MEM_MALLOC_HUGE_FIRST), "allocate pending");
    check(aclrtMalloc(&result, sizeof(ubx::RdmaProbeResult), ACL_MEM_MALLOC_HUGE_FIRST), "allocate result");
    check(aclrtMalloc(&arguments, sizeof(ubx::RdmaProbeArgs), ACL_MEM_MALLOC_HUGE_FIRST), "allocate args");
    Kernel kernel(elf);
    check(aclrtMemset(state, 64, 0, 64), "initialize queue state");
    ubx::RdmaProbeResult observed{};
    uint32_t launches = 0, expected_cq = 0;
    const uint32_t blocks_per_wr = deep_ep::rdma::wqe_blocks(num_sges);
    auto launch = [&](uint32_t first, uint32_t count, uint32_t expected) {
        ubx::RdmaProbeArgs args{reinterpret_cast<uint64_t>(region), reinterpret_cast<uint64_t>(state),
                               reinterpret_cast<uint64_t>(pending), reinterpret_cast<uint64_t>(result),
                               1U - rank, qp_index, num_sges, first, count, gid_index, batch_writes};
        expected_cq += (count + batch_writes - 1) / batch_writes;
        check(aclrtMemcpy(arguments, sizeof(args), &args, sizeof(args), ACL_MEMCPY_HOST_TO_DEVICE), "copy args");
        kernel.launch(arguments, stream);
        ++launches;
        check(aclrtMemcpy(&observed, sizeof(observed), result, sizeof(observed), ACL_MEMCPY_DEVICE_TO_HOST),
              "read probe result");
        if (observed.status) {
            std::cerr << "probe rank=" << rank << " expected=" << expected << " status=" << observed.status
                      << " syndrome=" << observed.state.syndrome
                      << " cq_snapshot=" << observed.cq_snapshot << " dw0=" << observed.cq_dw0
                      << " dw1=" << observed.cq_dw1 << " dw7=" << observed.cq_dw7
                      << " expected_wr_end=" << observed.expected_wr_end
                      << " expected_sq_end=" << observed.expected_sq_end << std::endl;
            throw std::runtime_error("Device RDMA API failed");
        }
        const auto& s = observed.state;
        if (s.sq_head != expected * blocks_per_wr || s.sq_completed != expected * blocks_per_wr || s.wr_head != expected ||
            s.wr_completed != expected || s.cq_head != expected_cq || s.cq_completed != expected_cq)
            throw std::runtime_error("SQ/WR/CQ counters differ");
    };
    barrier();
    launch(0, 0, 0); // Empty Quiet on a fresh queue.
    std::cerr << "queue rank=" << rank << " qpn=" << observed.qpn << " qp_index=" << qp_index
              << " sq_depth=" << observed.sq_depth << " cq_depth=" << observed.cq_depth << std::endl;
    // Keep each launch below the actual SQ/CQ and Pending capacities.
    if (launch_writes * blocks_per_wr >= observed.sq_depth ||
        (launch_writes + batch_writes - 1) / batch_writes > observed.cq_depth)
        throw std::runtime_error("Launch size exceeds actual queue capacity");
    uint32_t verified = 0, round = 0;
    while (verified < total_writes) {
        const uint32_t packets = std::min(32U, total_writes - verified);
        std::vector<uint8_t> data(ubx::kRdmaProbeRegionBytes, 0);
        for (uint32_t i = 0; i < ubx::kRdmaProbeTargetOffset; ++i) data[i] = pattern(rank, round, i);
        check(aclrtMemcpy(region, data.size(), data.data(), data.size(), ACL_MEMCPY_HOST_TO_DEVICE),
              "initialize round payload");
        barrier(); // Both landing areas are initialized before either sender writes.
        for (uint32_t first = 0; first < packets;) {
            const uint32_t count = std::min(launch_writes, packets - first);
            launch(first, count, verified + first + count);
            first += count;
        }
        barrier(); // Both senders are done before payload validation.
        check(aclrtMemcpy(data.data(), data.size(), region, data.size(), ACL_MEMCPY_DEVICE_TO_HOST),
              "read received region");
        for (uint32_t packet = 0; packet < packets; ++packet) {
            const uint32_t source = packet * ubx::kRdmaProbeSourceStride;
            const uint32_t target = ubx::kRdmaProbeTargetOffset + packet * ubx::kRdmaProbeTransferBytes;
            uint32_t output = target;
            for (uint32_t j = 0; j < num_sges; ++j) {
                const uint32_t offset = source + (num_sges == 1 ? 0 : ubx::kRdmaProbeSgeOffsets[j]);
                const uint32_t bytes = num_sges == 1 ? ubx::kRdmaProbeTransferBytes : ubx::kRdmaProbeSgeBytes[j];
                for (uint32_t i = 0; i < bytes; ++i)
                    if (data[output++] != pattern(1U - rank, round, offset + i))
                        throw std::runtime_error("Received payload differs at round " + std::to_string(round) +
                            " packet " + std::to_string(packet) + " SGE " + std::to_string(j) + " byte " + std::to_string(i));
            }
        }
        verified += packets;
        ++round;
        // Source and landing slots may be reused only after both readers finish.
        barrier();
        if (round % 256 == 0) std::cerr << "progress rank=" << rank << " verified_writes=" << verified << std::endl;
    }
    launch(0, 0, verified); // Empty Quiet after completed traffic, no state reset.
    std::cout << "{\"rank\":" << rank << ",\"sges\":" << num_sges << ",\"writes\":" << verified
              << ",\"batch_writes\":" << batch_writes << ",\"cqes\":" << expected_cq
              << ",\"doorbell_posts\":" << expected_cq << ",\"sq_blocks\":" << verified * blocks_per_wr
              << ",\"verified_rounds\":" << round << ",\"launches\":" << launches
              << ",\"qp_count\":" << qp_count << ",\"qp_index\":" << qp_index
              << ",\"qpn\":" << observed.qpn << ",\"sq_depth\":" << observed.sq_depth
              << ",\"cq_depth\":" << observed.cq_depth
              << ",\"sq_wrap_covered\":" << (verified * blocks_per_wr > observed.sq_depth ? "true" : "false")
              << ",\"cq_wrap_covered\":" << (expected_cq > observed.cq_depth ? "true" : "false")
              << ",\"wr16_wrap_covered\":" << (verified > 65536 ? "true" : "false")
              << ",\"empty_quiet_checks\":2,\"passed\":true}" << std::endl;
    barrier();
    kernel.close();
    check(aclrtFree(arguments), "free args");
    check(aclrtFree(result), "free result");
    check(aclrtFree(pending), "free pending");
    check(aclrtFree(state), "free state");
    aclshmem_free(region);
    check(aclshmem_finalize(), "SHMEM finalize");
    check(aclrtDestroyStream(stream), "destroy stream");
    check(aclFinalize(), "aclFinalize");
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc < 6 || argc > 12)
            throw std::runtime_error("Usage: deepep_rdma_hardware RANK DEVICE GID_INDEX tcp://IP:PORT PROBE_ELF [TOTAL_WRITES [WRITES_PER_LAUNCH [QP_COUNT [QP_INDEX [SGES [BATCH_WRITES]]]]]]");
        const auto rank = number(argv[1], 1), device = number(argv[2], 15), gid_index = number(argv[3], 127);
        const uint32_t writes = argc > 6 ? number(argv[6], 16777216) : 32;
        const uint32_t per_launch = argc > 7 ? number(argv[7], 32) : 8;
        const uint32_t qps = argc > 8 ? number(argv[8], 56) : 3;
        const uint32_t qp = argc > 9 ? number(argv[9], 55) : 1;
        const uint32_t sges = argc > 10 ? number(argv[10], 4) : 1;
        const uint32_t batch = argc > 11 ? number(argv[11], 2) : 1;
        if (!writes || !per_launch || !qp || qp >= qps || (sges != 1 && sges != 4) || !batch)
            throw std::runtime_error("Invalid writes/launch size or QP selection (QP0 is reserved)");
        run(rank, device, gid_index, argv[4], argv[5], writes, per_launch, qps, qp, sges, batch);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
