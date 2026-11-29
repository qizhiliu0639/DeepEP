# Copyright (c) 2026, Lu Lu
"""CPU route/epoch ordering contract tests for the actual templated protocol."""
import pathlib
import shutil
import subprocess

import pytest


def test_epoch_route_and_consumer_handshake(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "route.cpp"
    source.write_text(r'''
#include <deep_ep/impls/ep/ubx/route_sync.hpp>
#include <deep_ep/layout/ep/ubx/traits.hpp>
#include <cassert>
#include <vector>
using namespace deep_ep::ubx;
struct IO {
    unsigned epoch[32]{},bs[32]{},acks[32]{},done[64]{};
    unsigned progress=0,drains=0;
    std::vector<unsigned> targets;
    void PublishRoute(unsigned peer,unsigned source,unsigned b,unsigned e) {
        targets.push_back(peer);epoch[source]=e;bs[source]=b;
    }
    unsigned RouteEpoch(unsigned source) {return epoch[source];}
    unsigned RouteBatchSize(unsigned source) {return bs[source];}
    void Progress() {
        ++progress;
        for(unsigned i=0;i<32;++i) acks[i]=1;
        epoch[7]=3;bs[7]=17;
        for(unsigned i=0;i<64;++i) done[i]=3;
    }
    unsigned ReadConsumed(unsigned peer) {return acks[peer];}
    void Drain(){++drains;}
    void PublishCoreDone(unsigned core,unsigned e){done[core]=e;}
    unsigned ReadCoreDone(unsigned core){return done[core];}
    void PublishConsumed(unsigned source,unsigned consumer,unsigned e) {
        assert(consumer==5 && e==3);
        targets.push_back(source);
    }
};
int main() {
    using T=UBXDispatchTraits<32,16,128,384,8,3584,16,8,16,16,2,true,true,8,16,4,true>;
    static_assert(T::workspace.CoreDoneOffset(63)+32<=T::workspace.routeBase);
    static_assert(T::workspace.ConsumedOffset(31)+512<=T::workspace.CoreDoneOffset(0));
    static_assert(T::MaxPacketBytes==8192 && T::UbBytes<248*1024);
    static_assert(T::RouteWireStride==4608 && T::workspace.routeStride==4608);
    static_assert(BankEpoch::Bank(1)==0 && BankEpoch::Bank(2)==1 && BankEpoch::Bank(3)==0);
    IO io;
    RouteExchange<32,128,8>::Publish(io,5,32,3,1,3);
    assert(io.targets.size()==11 && io.targets.front()==1 && io.targets.back()==31);
    io.epoch[7]=1;unsigned b=0;
    assert((!RouteExchange<32,128,8>::TryAcquire(io,7,3,b)));
    assert((RouteExchange<32,128,8>::Acquire(io,7,3)==17));
    for(auto& ack:io.acks) ack=0;
    unsigned previous=io.progress;
    BankEpoch::WaitReusable<32>(io,1,0,1);assert(io.progress==previous);
    BankEpoch::WaitReusable<32>(io,3,0,1);assert(io.progress==previous+1);
    BankEpoch::CoreDone(io,0,3);assert(io.drains==1 && io.done[0]==3);
    io.targets.clear();io.done[3]=0;
    BankEpoch::FinishRank<32>(io,5,56,3);
    assert(io.targets.size()==32 && io.drains==2 && io.done[3]==3);
}
''')
    root = pathlib.Path(__file__).resolve().parents[2]
    binary = tmp_path / "route"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I",
                    str(root / "deep_ep/include"), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
