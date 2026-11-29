// Copyright (c) 2026, Lu Lu
// CPU event-lifetime oracle for the production UBX portable role engines.
#include <deep_ep/impls/ep/ubx/local_sender.hpp>
#include <deep_ep/impls/ep/ubx/relay.hpp>
#include <deep_ep/impls/ep/ubx/receiver.hpp>
#include <cassert>
#include <vector>
using namespace deep_ep::ubx;
struct LocalIO {
    std::vector<LocalSendTask> tasks;
    bool loaded[8]{}, live[8]{};
    uint32_t reads=0,writes=0;
    LocalSendTask Task(uint32_t i) { return tasks[i]; }
    void Acquire(uint32_t s) { live[s]=false;loaded[s]=false; }
    void LoadToken(uint32_t,uint32_t s) { assert(!live[s]);loaded[s]=true;++reads; }
    void WaitLoad(uint32_t s) { assert(loaded[s]); }
    void IssueLocal(uint32_t,uint64_t,uint32_t s) { assert(loaded[s]); ++writes; }
    void Record(uint32_t s) { live[s]=true; }
    void Finish() { for(auto& x:live) x=false; }
};
struct RelayIO: LocalIO {
    std::vector<RelayTask> relay;
    uint32_t polls[64]{};
    RelayTask Task(uint32_t i) {return relay[i];}
    bool Ready(const RelayTask& t,uint32_t epoch) {
        assert(epoch==7);return ++polls[t.sourceToken]>t.sourceToken%3;
    }
    void LoadRemote(const RelayTask& t,uint32_t s) { LoadToken(t.sourceToken,s); }
    LocalSendTask Delivery(const RelayTask& t,uint32_t d) { return {t.sourceToken,d,t.firstDelivery+d}; }
};
struct RecvIO {
    std::vector<planning::ReceiveTask> tasks;
    uint32_t polls[64]{},seen[64]{},owner[16]{};
    bool live[16]{},loaded[16]{};
    uint32_t batches=0,rows=0;
    planning::ReceiveTask Task(uint32_t i) {return tasks[i];}
    uint32_t ready[8]{},waiting[8]{};
    uint32_t CheckReady(const uint32_t* indices,uint32_t n,uint32_t epoch) {
        assert(epoch==7 && n<=8);uint32_t nr=0,nw=0;
        for(uint32_t i=0;i<n;++i) {
            auto t=Task(indices[i]);
            if(++polls[t.sourceToken]>t.sourceToken%4)ready[nr++]=indices[i];
            else waiting[nw++]=indices[i];
        }
        return nr;
    }
    uint32_t ReadyIndex(uint32_t i) {return ready[i];}
    uint32_t WaitingIndex(uint32_t i) {return waiting[i];}
    void AcquireGroup(uint32_t g) {live[g]=false;}
    void Load(const planning::ReceiveTask& t,uint32_t s) {
        assert(!live[s/4]); loaded[s]=true;owner[s]=t.sourceToken;
    }
    void WaitLoad(uint32_t s) {assert(loaded[s]);}
    void CopyoutBatch(const uint32_t* indices,uint32_t base,uint32_t n) {
        assert(n && n<=4 && base/4==(base+n-1)/4);
        for(uint32_t i=0;i<n;++i) {
            assert(owner[base+i]==tasks[indices[i]].sourceToken);
            ++seen[tasks[indices[i]].sourceToken]; ++rows;
        }
        ++batches;
    }
    void RecordGroup(uint32_t g) {live[g]=true;}
    void Finish() {for(auto& x:live)x=false;}
};
int main() {
    LocalIO local;
    for(uint32_t t=0;t<33;++t) for(uint32_t k=0;k<t%3+1;++k) local.tasks.push_back({t,k,t*512});
    RunLocalSender<8>(local,local.tasks.size());
    assert(local.reads==33 && local.writes==local.tasks.size());
    RelayIO relay;
    for(uint32_t t=0;t<33;++t) relay.relay.push_back({16,t,0,t%3+1});
    uint32_t pending[64],next[64];
    RunRelay<8>(relay,33,7,pending,next);
    assert(relay.reads==33 && relay.writes==local.writes);
    RecvIO receiver;
    for(uint32_t t=0;t<63;++t) receiver.tasks.push_back({0,16,t,0,t});
    RunReceiver<16,4>(receiver,63,7,pending,next);
    assert(receiver.rows==63 && receiver.batches>=16);
    for(uint32_t t=0;t<63;++t) assert(receiver.seen[t]==1);
    RunReceiver<16,4>(receiver,0,7,pending,next);
    RecvIO uneven; uneven.tasks=receiver.tasks;
    RunReceiver<10,4>(uneven,63,7,pending,next);
    assert(uneven.rows==63);
    for(uint32_t t=0;t<63;++t) assert(uneven.seen[t]==1);
}
