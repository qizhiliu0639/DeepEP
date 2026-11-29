// Diagnostic only: product address and transport functions, no Dispatch roles.
#include <kernel_operator.h>
#include <shmem.h>
#include <deep_ep/comm/transport.hpp>
#include "probe.h"

extern "C" __global__ __vector__ void shmem_transport_probe(
    GM_ADDR heap, uint32_t rank, uint32_t bytes, uint32_t mode) {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> workspace;
    pipe.InitBuffer(workspace, 8192 + 2048);
    auto packet = reinterpret_cast<__ubuf__ uint8_t*>(workspace.Get<uint8_t>().GetPhyAddr());
    auto scratch = packet + 8192;
    const uint32_t peer = 1U - rank;
    auto source = heap + uint64_t(rank) * 1024U;
    const uint64_t offset = kProbeDestination;
    deep_ep::comm::TransportView view{};
    view.rdma_remote_base = heap;
    view.rdma_stage_base = heap + kProbeStaging;
    view.rank = rank;
    view.num_ranks = 2;
    view.ranks_per_host = 1;  // This probe uses one card on each server.
    view.stage_block_num = 1;
    view.backend = deep_ep::rdma::kBackend;
    view.peer_mem_bytes = kProbeAllocationBytes - 1024;
    auto destination = deep_ep::comm::RemoteAddress(view, peer, offset);
    if (mode == 0) {
        // Raw SDK call, with the same destination offset as the product wrapper.
        aclshmemx_roce_qp_put_nbi(destination, source, scratch, bytes, peer, 0, 7);
        aclshmemx_roce_qp_quiet(peer, 0, scratch, 7);
    } else if (mode == 1) {
        deep_ep::comm::Put(view, peer, destination, source, bytes, scratch);
        deep_ep::comm::Quiet(peer, scratch);
    } else if (mode == 2) {
        asc_copy_gm2ub_align(packet, source, 1U, bytes, 0U, 0U, false,
            asc_load_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID7);
        deep_ep::comm::Packet(view, peer, offset, packet, bytes);
    } else {
        // Mixed lengths, three WRs, one submit. This is NOT token merging.
        // The clean product baseline has no PutBatch wrapper. Use the pinned
        // SDK's public aggregate API without changing product transport.hpp.
        aclshmemx_submit_state_t batch{};
        aclshmemx_roce_qp_put_nbi(destination, source, scratch, 4096, peer, 0, 7,
                                aclshmemx_defer_t(batch));
        aclshmemx_roce_qp_put_nbi(destination + 4096, source + 4096, scratch, 8192, peer, 0, 7,
                                aclshmemx_defer_t(batch));
        aclshmemx_roce_qp_put_nbi(destination + 12288, source + 12288, scratch, 4096, peer, 0, 7,
                                aclshmemx_submit_t(batch));
        deep_ep::comm::Quiet(peer, scratch);
    }
}
void launch_shmem_probe(void* stream, uint8_t* heap, uint32_t rank,
                        uint32_t bytes, uint32_t mode) {
    shmem_transport_probe<<<1, nullptr, stream>>>(heap, rank, bytes, mode);
}
