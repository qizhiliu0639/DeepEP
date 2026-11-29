#include "kernel_operator.h"
#include <deep_ep/impls/ep/ubx/transport_tilexr.hpp>
#include <array>
#include <cassert>
namespace W = TileXR::RdmaWire;
template <typename T> static uint64_t Address(T* p) { return reinterpret_cast<uint64_t>(p); }
struct Fixture {
    alignas(64) std::array<uint8_t, 256U * 64U> sq{}, cq{};
    alignas(64) TileXRRDMADeviceState state{};
    alignas(64) std::array<uint64_t, 128> pending{};
    alignas(64) std::array<uint64_t, 256> doorbell{};
    uint32_t sqDb = 0, cqDb = 0;
    TileXRRDMADeviceView view{};
    alignas(32) std::array<uint8_t, TileXR::RDMAWriteWorkScratchBytes(16)> work{};
    alignas(32) std::array<uint8_t, TileXR::RDMAWriteContextBytes(128)> ub{};
    Fixture() {
        view.version = TILEXR_RDMA_DEVICE_VERSION; view.structBytes = sizeof(view);
        view.localAddress = 0x100000000ULL; view.remoteAddress = 0x200000000ULL;
        view.localBytes = view.remoteBytes = 4096; view.localKey = 0x12345678; view.remoteKey = 0x87654321;
        auto& q = view.queue;
        q.sq = Address(sq.data()); q.cq = Address(cq.data()); q.state = Address(&state);
        q.pendingBatches = Address(pending.data()); q.pendingCapacity = 128;
        q.sqDbr = Address(&sqDb); q.cqDbr = Address(&cqDb); q.doorbell = Address(doorbell.data());
        q.doorbellBytes = sizeof(doorbell); q.qpn = 7; q.cqn = 107;
        q.sqDepth = q.cqDepth = 256; q.sqEntryBytes = q.cqEntryBytes = 64;
        q.maxSendWr = 128; q.maxSendSge = 16; q.queueAbi = TILEXR_RDMA_QUEUE_ABI_UBNIC_V2;
        q.dbMode = TILEXR_RDMA_DB_HARD; q.sqDbValue = W::MakeSqDbValue(7, 1, 5, 0);
        auto& log = RdmaWriteTest::ActivityLog(); log = {};
        log.state = q.state; log.pending = q.pendingBatches; log.pendingBytes = sizeof(pending);
        log.view = Address(&view); log.viewBytes = sizeof(view);
    }
    AscendC::LocalTensor<uint8_t> Storage() { return {ub.data(), uint32_t(ub.size())}; }
    AscendC::LocalTensor<uint8_t> Scratch() { return {work.data(), uint32_t(work.size())}; }
    void Cqe(uint32_t slot, uint32_t lastWr) {
        cq[slot * 64] = 7; cq[slot * 64 + 7] = 0x24;
        cq[slot * 64 + 30] = uint8_t(lastWr); cq[slot * 64 + 31] = uint8_t(lastWr >> 8);
    }
};

int main(){
 Fixture f;
 alignas(32) uint8_t scratch[37440]{},stage[128*1024]{},packet[8192]{};
 std::array<TileXRRDMADeviceView,32*16> views{};
 f.view.localAddress=Address(stage);f.view.localBytes=sizeof(stage);f.view.remoteBytes=sizeof(stage);
 views[16*16]=f.view;views[17*16]=f.view;
 deep_ep::ubx::UBXTransportAdapter a;
 a.Init({stage,stage},8192,AscendC::LocalTensor<uint8_t>(scratch,sizeof(scratch)),views.data(),0);
 a.BeginRemoteBatch(16,3);
 a.SendRemoteAsync(16,0,packet,4096);a.SendRemoteAsync(16,4096,packet,8192);
 assert(f.state.producer==0);
 a.SendRemoteAsync(16,12288,packet,4096);
 assert(f.state.producer==3 && f.state.completed==0);
 assert(W::PendingBatchCount(f.state)==1);
 assert(RdmaWriteTest::ActivityLog().rings==1);
 auto word=[&](unsigned off){uint32_t x;std::memcpy(&x,f.sq.data()+off,4);return W::BigEndianWord(x);};
 const uint64_t remote0=(uint64_t(word(32))<<32)|word(36);
 assert(remote0==f.view.remoteAddress+16U*1024U);
 assert(word(20)==4096 && word(64+20)==8192 && word(128+20)==4096);
 // Only the final WQE requests completion.
 assert(word(16)==0x04000000U && word(128+16)==0x24000000U);
 f.Cqe(0,2);a.FlushRemote();assert(f.state.completed==3);
 // Ordinary control send to another peer restores its QP view and is drained
 // before a following batch is allowed to reuse staging.
 a.SendRemoteAsync(17,0,packet,512);assert(f.state.producer==4);
 f.Cqe(1,3);a.BeginRemoteBatch(16,1);assert(f.state.completed==4);
 a.SendRemoteAsync(16,0,packet,4096);f.Cqe(2,4);a.FlushRemote();assert(f.state.completed==5);
 assert(stage[0]==packet[0]);
}
