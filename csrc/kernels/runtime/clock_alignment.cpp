#include "clock_alignment.h"
#include "clock_timing.hpp"

#include <cstdint>

#include "kernel_operator.h"
#include "shmem.h"

#include <deep_ep/comm/comm_args.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/common/ub.hpp>
#include <deep_ep/comm/transport.hpp>

namespace {
using Args = deep_ep::CommArgs;
using namespace deep_ep;
using Protocol = deepep::clock_alignment::Protocol;
using Sample = deepep::clock_alignment::Sample;
using ClockState = deepep::clock_alignment::ClockState;
using SampleStatus = deepep::clock_alignment::SampleStatus;

__aicore__ inline uint64_t Clock()
{
    return static_cast<uint64_t>(AscendC::GetSystemCycle());
}

__aicore__ inline uint64_t Slot(uint64_t base, uint32_t rank)
{
    return base + uint64_t(rank) * deepep::clock_alignment::kSlotBytes;
}

__aicore__ inline void ResetProtocol(__ubuf__ Protocol* protocol, uint64_t magic,
                                     uint64_t sequence, ClockState state)
{
    protocol->magic = magic;
    protocol->sequence = sequence;
    protocol->state = uint64_t(state);
    protocol->t1 = 0U;
    protocol->t2 = 0U;
    protocol->reserved0 = 0U;
    protocol->reserved1 = 0U;
    protocol->reserved2 = 0U;
}

__aicore__ inline void WriteSample(GM_ADDR samples, uint32_t index, __ubuf__ Sample* sample)
{
    // Scalar fills both successful samples and timeout evidence. Publish those
    // UB stores before MTE3 reads them; the completion fence below only protects
    // subsequent reuse and cannot establish this producer dependency.
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(samples + uint64_t(index) * sizeof(Sample)), reinterpret_cast<__ubuf__ uint8_t*>(sample), 1U, sizeof(Sample), asc_store_l2_cache_mode::NOTALLOC_CLEAN, sizeof(Sample) + 0U, math::align<uint32_t>(sizeof(Sample), 32U) + 0U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void Fail(GM_ADDR samples, uint32_t index, SampleStatus status)
{
    auto* sample = reinterpret_cast<__ubuf__ Sample*>(uint64_t(256U));
    sample->t0 = sample->t1 = sample->t2 = sample->t3 = 0U;
    sample->roundTripCycles = 0U;
    sample->offsetCycles = 0;
    sample->sequence = index;
    sample->status = uint32_t(status);
    sample->reserved = 0U;
    WriteSample(samples, index, sample);
}

// Poll's last completed GM read is retained verbatim on timeout. The status
// remains Timeout, so these diagnostic words cannot be admitted as timestamps.
__aicore__ inline void FailTimeout(GM_ADDR samples, uint32_t outputIndex,
        uint32_t sequence, ClockState expected, const __ubuf__ Protocol* snapshot) {
    auto* sample = reinterpret_cast<__ubuf__ uint64_t*>(uint64_t(256U));
    deepep::clock_alignment::FillTimeoutWords(sample, outputIndex, Clock(), snapshot->magic,
        snapshot->sequence, snapshot->state, snapshot->t1, snapshot->t2, uint32_t(expected), sequence);
    WriteSample(samples, outputIndex, reinterpret_cast<__ubuf__ Sample*>(sample));
}

__aicore__ inline uint64_t Publish(const comm::TransportView& args, uint32_t peer, uint64_t offset,
                                   __ubuf__ Protocol* protocol, __ubuf__ uint8_t* scratch)
{
    comm::Check(args, peer, offset, sizeof(Protocol));
    // ResetProtocol and timestamp fields are Scalar UB writes. Both the local
    // peer copy and RDMA staging copy consume them on MTE3.
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    const uint64_t begin = Clock();
    if (args.remote_write(peer)) {
        // Calibration is isolated from Dispatch. QP0 owns the first 64B of its
        // existing per-core stage and retires it before the next protocol word.
        auto* stage = args.rdma_stage_base;
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(stage), reinterpret_cast<__ubuf__ uint8_t*>(protocol), 1U, sizeof(Protocol), asc_store_l2_cache_mode::NOTALLOC_CLEAN, sizeof(Protocol) + 0U, math::align<uint32_t>(sizeof(Protocol), 32U) + 0U);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        const uint64_t postedBegin = Clock();
        comm::Put(args, peer, comm::RemoteAddress(args, peer, offset),
                         stage, sizeof(Protocol), scratch, 7U);
        comm::Quiet(peer, scratch, 7U);
        return postedBegin;
    }
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(comm::Address(args, peer, offset)), reinterpret_cast<__ubuf__ uint8_t*>(protocol), 1U, sizeof(Protocol), asc_store_l2_cache_mode::NOTALLOC_CLEAN, sizeof(Protocol) + 0U, math::align<uint32_t>(sizeof(Protocol), 32U) + 0U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return begin;
}

__aicore__ inline bool Poll(const comm::TransportView& args, uint64_t offset, uint64_t magic,
                            uint64_t sequence, ClockState state, uint64_t timeout_cycles,
                            __ubuf__ Protocol* snapshot, uint64_t* matched)
{
    const uint64_t begin = Clock();
    auto* local = args.local_ptr() + offset;
    while (true) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(snapshot), reinterpret_cast<__gm__ uint8_t*>(local), 1U, sizeof(Protocol), 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, sizeof(Protocol) + 0U, math::align<uint32_t>(sizeof(Protocol), 32U) + 0U);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const uint64_t readEnd = Clock();
        if (snapshot->magic == magic && snapshot->sequence == sequence &&
            snapshot->state == uint64_t(state)) {
            if (matched) *matched = readEnd;
            return true;
        }
        if (timeout_cycles && Clock() - begin >= timeout_cycles) return false;
    }
}

__aicore__ inline bool ValidArgs(const __gm__ Args* args, GM_ADDR samples,
                                 uint32_t sample_count, uint32_t warmup_count)
{
    return args && samples && args->rank >= 0 && args->rank < args->rankSize &&
        args->rankSize >= 2 && args->rankSize <= deep_ep::DISPATCH_DEDUP_MAX_RANK_SIZE &&
        args->peerMems[args->rank] && sample_count > 0U &&
        sample_count <= deepep::clock_alignment::kMaxSamples &&
        warmup_count <= deepep::clock_alignment::kMaxWarmupSamples;
}
}  // namespace

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void deepep_clock_sync_kernel(
    GM_ADDR comm_args, GM_ADDR samples, uint32_t sample_count, uint32_t warmup_count,
    uint64_t magic, uint64_t timeout_cycles)
{
    if ASCEND_IS_AIV {
    } else {
        return;
    }
    if (AscendC::GetBlockIdx() != 0U) return;
    const auto* args = reinterpret_cast<const __gm__ Args*>(comm_args);
    if (!ValidArgs(args, samples, sample_count, warmup_count)) {
        if (samples && sample_count) Fail(samples, 0U, SampleStatus::InvalidConfiguration);
        return;
    }
    set_ffts_base_addr(args->fftsVal);
    auto* protocol = reinterpret_cast<__ubuf__ Protocol*>(uint64_t(0U));
    auto* snapshot = reinterpret_cast<__ubuf__ Protocol*>(uint64_t(64U));
    auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(uint64_t(512U));
    auto* sample = reinterpret_cast<__ubuf__ Sample*>(uint64_t(256U));
    const uint32_t total = warmup_count + sample_count;
    const uint32_t rank = uint32_t(args->rank);
    const uint32_t world = uint32_t(args->rankSize);

    const auto view = comm::MakeTransportView(args);
    for (uint32_t sequence = 0U; sequence < total; ++sequence) {
        if (rank == 0U) {
            for (uint32_t peer = 1U; peer < world; ++peer) {
                ResetProtocol(protocol, magic, sequence, ClockState::Ready);
                Publish(view, peer, Slot(deepep::clock_alignment::kResponseBase, peer), protocol, scratch);

                uint64_t t1 = 0U;
                if (!Poll(view, Slot(deepep::clock_alignment::kRequestBase, peer), magic, sequence,
                          ClockState::Request, timeout_cycles, snapshot, &t1)) {
                    FailTimeout(samples, sequence < warmup_count ? 0U : sequence - warmup_count,
                        sequence, ClockState::Request, snapshot);
                    return;
                }
                ResetProtocol(protocol, magic, sequence, ClockState::Response);
                protocol->t1 = t1;
                const uint64_t t2 = Publish(
                    view, peer, Slot(deepep::clock_alignment::kResponseBase, peer), protocol, scratch);
                ResetProtocol(protocol, magic, sequence, ClockState::Timestamp);
                protocol->t2 = t2;
                Publish(view, peer, Slot(deepep::clock_alignment::kTimestampBase, peer), protocol, scratch);
                if (!Poll(view, Slot(deepep::clock_alignment::kRequestBase, peer), magic, sequence,
                          ClockState::Ack, timeout_cycles, snapshot, nullptr)) {
                    FailTimeout(samples, sequence < warmup_count ? 0U : sequence - warmup_count,
                        sequence, ClockState::Ack, snapshot);
                    return;
                }
            }
            if (sequence >= warmup_count) {
                const uint32_t index = sequence - warmup_count;
                const uint64_t now = Clock();
                sample->t0 = sample->t1 = sample->t2 = sample->t3 = now;
                sample->roundTripCycles = 0U;
                sample->offsetCycles = 0;
                sample->sequence = index;
                sample->status = uint32_t(SampleStatus::Success);
                sample->reserved = 0U;
                WriteSample(samples, index, sample);
            }
            continue;
        }

        if (!Poll(view, Slot(deepep::clock_alignment::kResponseBase, rank), magic, sequence,
                  ClockState::Ready, timeout_cycles, snapshot, nullptr)) {
            FailTimeout(samples, sequence < warmup_count ? 0U : sequence - warmup_count,
                        sequence, ClockState::Ready, snapshot);
            return;
        }
        ResetProtocol(protocol, magic, sequence, ClockState::Request);
        const uint64_t t0 = Publish(
            view, 0U, Slot(deepep::clock_alignment::kRequestBase, rank), protocol, scratch);
        uint64_t t3 = 0U;
        if (!Poll(view, Slot(deepep::clock_alignment::kResponseBase, rank), magic, sequence,
                  ClockState::Response, timeout_cycles, snapshot, &t3)) {
            FailTimeout(samples, sequence < warmup_count ? 0U : sequence - warmup_count,
                        sequence, ClockState::Response, snapshot);
            return;
        }
        const uint64_t t1 = snapshot->t1;
        if (!Poll(view, Slot(deepep::clock_alignment::kTimestampBase, rank), magic, sequence,
                  ClockState::Timestamp, timeout_cycles, snapshot, nullptr)) {
            FailTimeout(samples, sequence < warmup_count ? 0U : sequence - warmup_count,
                        sequence, ClockState::Timestamp, snapshot);
            return;
        }
        const uint64_t t2 = snapshot->t2;
        ResetProtocol(protocol, magic, sequence, ClockState::Ack);
        Publish(view, 0U, Slot(deepep::clock_alignment::kRequestBase, rank), protocol, scratch);

        if (sequence >= warmup_count) {
            const uint32_t index = sequence - warmup_count;
            sample->t0 = t0;
            sample->t1 = t1;
            sample->t2 = t2;
            sample->t3 = t3;
            sample->sequence = index;
            sample->reserved = 0U;
            uint64_t rtt = 0U;
            int64_t offset = 0;
            if (deepep::clock_alignment::CalculateClockSample(t0, t1, t2, t3, &rtt, &offset)) {
                sample->roundTripCycles = rtt;
                sample->offsetCycles = offset;
                sample->status = uint32_t(SampleStatus::Success);
            } else {
                sample->roundTripCycles = 0U;
                sample->offsetCycles = 0;
                sample->status = uint32_t(SampleStatus::InvalidTiming);
            }
            WriteSample(samples, index, sample);
        }
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void deepep_clock_sleep_at_kernel(
    uint64_t local_deadline, GM_ADDR release_cycles)
{
    if ASCEND_IS_AIV {
    } else {
        return;
    }
    if (AscendC::GetBlockIdx() != 0U) return;
    uint64_t now = Clock();
    while (now < local_deadline) now = Clock();
    if (release_cycles) reinterpret_cast<__gm__ uint64_t*>(release_cycles)[0] = now;
}

extern "C" DEEPEP_EXPORT void deepep_clock_sync_kernel_do(
    void* stream, uint8_t* comm_args, uint8_t* samples, uint32_t sample_count,
    uint32_t warmup_sample_count, uint64_t magic, uint64_t timeout_cycles)
{
    deepep_clock_sync_kernel<<<1, DEEPEP_KERNEL_LAUNCH_UB(0), stream>>>(
        comm_args, samples, sample_count, warmup_sample_count, magic, timeout_cycles);
}

extern "C" DEEPEP_EXPORT void deepep_clock_sleep_at_kernel_do(
    void* stream, uint64_t local_deadline, uint8_t* release_cycles)
{
    deepep_clock_sleep_at_kernel<<<1, DEEPEP_KERNEL_LAUNCH_UB(0), stream>>>(
        local_deadline, release_cycles);
}
