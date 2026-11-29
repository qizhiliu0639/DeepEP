// Copyright (c) 2026, Lu Lu
// One AIV exclusively owns the selected application QP; QP0 remains SDK-owned.
#include <deep_ep/comm/rdma.hpp>
#include "probe.hpp"

extern "C" __global__ __aicore__ void deepep_rdma_probe(__gm__ ubx::RdmaProbeArgs* args)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, deep_ep::rdma::kScratchBytes);
    const auto scratch = buffer.Get<uint8_t>();
    deep_ep::rdma::QueueContext context{};
    auto status =
        deep_ep::rdma::bind_queue(context, args->peer, args->qp_idx, reinterpret_cast<__gm__ uint8_t*>(args->region),
                                  ubx::kRdmaProbeRegionBytes, reinterpret_cast<__gm__ uint8_t*>(args->region),
                                  ubx::kRdmaProbeRegionBytes, args->state, args->pending, args->gid_index);
    if (args->batch_writes < 1 || args->batch_writes > 2 ||
        (args->num_sges != 1 && args->num_sges != 4) || args->first > 32 || args->count > 32 - args->first)
        status = deep_ep::rdma::Status::invalid;
    for (uint32_t i = 0; i < args->count && status == deep_ep::rdma::Status::success;) {
        const uint32_t remaining = args->count - i;
        const uint32_t batch = remaining < args->batch_writes ? remaining : args->batch_writes;
        const uint32_t blocks = deep_ep::rdma::wqe_blocks(args->num_sges);
        deep_ep::rdma::detail::DeviceIo io(scratch);
        for (uint32_t w = 0; w < batch; ++w) {
            const uint32_t packet = args->first + i + w;
            const uint64_t source = uint64_t(packet) * ubx::kRdmaProbeSourceStride;
            const uint64_t target = ubx::kRdmaProbeTargetOffset + uint64_t(packet) * ubx::kRdmaProbeTransferBytes;
            deep_ep::rdma::Sge sges[4];
            if (args->num_sges == 1) sges[0] = {source, ubx::kRdmaProbeTransferBytes, 0};
            else for (uint32_t j = 0; j < 4; ++j)
                sges[j] = {source + ubx::kRdmaProbeSgeOffsets[j], ubx::kRdmaProbeSgeBytes[j], 0};
            if (args->batch_writes == 1) {
                // Retain the validated public single-write path for the control case.
                status = deep_ep::rdma::post_send_sgl(context, target, sges, args->num_sges, scratch);
            } else {
                // At most 2 x 128B, below the CQ scratch at byte320. Only the
                // final WR requests a CQE; its Pending boundary retires both WRs.
                deep_ep::rdma::encode_write(context.queue, io, w * blocks * 64,
                    context.state.sq_head + w * blocks, context.state.wr_head + w,
                    target, sges, args->num_sges, ubx::kRdmaProbeTransferBytes, w + 1 == batch);
            }
        }
        if (args->batch_writes > 1) {
            status = deep_ep::rdma::post_send_batch(context.queue, context.state, io, 0, batch, batch * blocks);
            deep_ep::rdma::detail::save_state(context.state_address, context.state);
        }
        i += batch;
    }
    if (status == deep_ep::rdma::Status::success) {
        status = args->count ? deep_ep::rdma::poll_completion(context, scratch) : deep_ep::rdma::Status::success;
        if (status == deep_ep::rdma::Status::pending || status == deep_ep::rdma::Status::success)
            status = deep_ep::rdma::quiet(context, scratch);
    }
    auto* result = reinterpret_cast<__gm__ ubx::RdmaProbeResult*>(args->result);
    deep_ep::rdma::detail::save_state(args->result, context.state);
    result->status = uint32_t(status);
    result->qpn = context.queue.qpn;
    result->sq_depth = context.queue.sq_depth;
    result->cq_depth = context.queue.cq_depth;
    result->cq_snapshot = 0;
    result->cq_dw0 = result->cq_dw1 = result->cq_dw7 = 0;
    result->expected_wr_end = result->expected_sq_end = 0;
    if (status != deep_ep::rdma::Status::success && context.state.cq_completed != context.state.cq_head) {
        // Read the same unretired CQ slot after failure, without advancing it.
        // Snapshot may be not-ready on timeout; do not interpret it as a valid CQE.
        deep_ep::rdma::detail::DeviceIo io(scratch);
        const uint32_t slot = context.state.cq_completed & (context.queue.cq_depth - 1);
        io.read_cqe(context.queue.cq + uint64_t(slot) * context.queue.cqe_bytes);
        result->cq_dw0 = io.cqe_word(0);
        result->cq_dw1 = io.cqe_word(1);
        result->cq_dw7 = io.cqe_word(7);
        const auto pending = io.load_pending(context.queue.pending_address +
            uint64_t(context.state.cq_completed & (context.queue.pending_capacity - 1)) * sizeof(deep_ep::rdma::Pending));
        result->expected_wr_end = pending.wr_end;
        result->expected_sq_end = pending.sq_end;
        result->cq_snapshot = 1;
    }
    deep_ep::rdma::detail::flush(args->result, sizeof(ubx::RdmaProbeResult));
}
