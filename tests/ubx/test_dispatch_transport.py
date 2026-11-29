# Copyright (c) 2026, Lu Lu
"""Compile the real adapter with a CPU transport double; no device claims."""
import pathlib
import shutil
import subprocess

import pytest


def test_variable_packets_own_staging_until_quiet(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ unavailable")
    include = tmp_path / "deep_ep/comm"
    include.mkdir(parents=True)
    (include / "transport.hpp").write_text(r'''
#pragma once
#include <cstdint>
#include <cassert>
#include <cstring>
#include <vector>
#define __aicore__
#define __gm__
#define __ubuf__
constexpr int PIPE_MTE3=0, PIPE_S=1, EVENT_ID7=7;
enum class asc_store_l2_cache_mode { NOTALLOC_CLEAN };
inline void trap() { assert(false); }
inline void asc_sync_notify(int,int,int) {}
inline void asc_sync_wait(int,int,int) {}
inline void asc_copy_ub2gm_align(uint8_t* dst,uint8_t* src,unsigned,unsigned n,
                                asc_store_l2_cache_mode,unsigned,unsigned) {
    std::memcpy(dst,src,n);
}
namespace deep_ep {
namespace rdma { constexpr unsigned kCoreBytes=128*1024; }
namespace comm {
struct Pending { uint8_t* src; uint8_t* scratch; unsigned n; unsigned peer; bool aggregate=false; };
inline std::vector<Pending> pending;
inline unsigned puts=0,quiets=0,doorbells=0,defers=0,submits=0;
struct PutBatchState {unsigned count=0;};
struct TransportView {
    unsigned num_ranks=32;
    uint8_t* stage;
    uint8_t* remote;
    uint8_t* peer_ptr(unsigned) const { return remote; }
};
inline bool SameHost(const TransportView&,unsigned p) { return p<16; }
inline bool RemoteWrite(const TransportView& v,unsigned p) { return !SameHost(v,p); }
inline void Check(const TransportView&,unsigned p,uint64_t o,unsigned n) {
    assert(p<32 && o+n<=rdma::kCoreBytes);
}
inline uint8_t* Stage(const TransportView& v,unsigned n) {
    assert(n<=rdma::kCoreBytes); return v.stage;
}
inline uint8_t* RemoteAddress(const TransportView& v,unsigned,uint64_t o) {return v.remote+o;}
inline void Put(const TransportView&,unsigned p,uint8_t*,uint8_t* src,unsigned n,
                uint8_t* scratch) {
    for (auto& x:pending) {
        assert(src+n<=x.src || x.src+x.n<=src);
        assert(scratch!=x.scratch);
    }
    pending.push_back({src,scratch,n,p}); ++puts;++doorbells;
}
inline void PutBatch(const TransportView&,unsigned p,uint8_t*,uint8_t* src,unsigned n,
    uint8_t* scratch,PutBatchState& state,bool submit,unsigned=7) {
    for(auto& x:pending) {
        assert(src+n<=x.src || x.src+x.n<=src);
        assert(x.aggregate && x.peer==p && x.scratch==scratch);
    }
    pending.push_back({src,scratch,n,p,true});++puts;++state.count;
    assert(state.count<=1023);
    if(submit){++submits;++doorbells;state.count=0;}else ++defers;
}
inline void Quiet(unsigned p,uint8_t* scratch) {
    for (auto& x:pending) assert(x.aggregate || scratch!=x.scratch);
    ++quiets;
    for (auto i=pending.begin();i!=pending.end();)
        if(i->peer==p) i=pending.erase(i); else ++i;
}
}}
''')
    source = tmp_path / "test.cpp"
    source.write_text(r'''
#include <deep_ep/impls/ep/ubx/transport_adapter.hpp>
int main() {
    using namespace deep_ep;
    uint8_t stage[rdma::kCoreBytes]{},remote[rdma::kCoreBytes]{},packet[8192]{};
    uint8_t scratch[17*128]{};
    ubx::UBXTransportAdapter a;
    a.Init(comm::TransportView{32,stage,remote},8192,scratch);
    a.SendRemoteAsync(16,0,packet,4096);
    a.SendRemoteAsync(17,8192,packet,8192);
    assert(comm::puts==2 && comm::quiets==0);
    assert(comm::pending[0].n==4096 && comm::pending[1].n==8192);
    a.FlushRemote();
    assert(comm::pending.empty() && comm::quiets==2);
    for(unsigned i=0;i<16;++i) a.SendRemoteAsync(16,0,packet,8192);
    assert(comm::pending.empty() && comm::quiets==3);
    a.FlushRemote(); assert(comm::quiets==3);
    const auto oldPuts=comm::puts, oldBells=comm::doorbells, oldQuiet=comm::quiets;
    a.BeginRemoteBatch(16,3);
    a.SendRemoteAsync(16,0,packet,4096);
    a.SendRemoteAsync(16,4096,packet,8192);
    assert(comm::doorbells==oldBells+2 && comm::defers==0);
    a.SendRemoteAsync(16,12288,packet,4096);
    assert(comm::puts==oldPuts+3 && comm::doorbells==oldBells+3 && comm::submits==0);
    assert(comm::quiets==oldQuiet); // CQ retirement intentionally delayed.
    a.FlushRemote(); assert(comm::pending.empty() && comm::quiets==oldQuiet+1);
    // A normal route Put retires before the next batch borrows its workspace.
    a.SendRemoteAsync(17,0,packet,4096);
    a.BeginRemoteBatch(16,1);
    assert(comm::pending.empty() && comm::quiets==oldQuiet+2);
    a.SendRemoteAsync(16,0,packet,4096);
    assert(comm::submits==0);
    // Starting another chunk retires the previous ordinary Put workspace.
    a.BeginRemoteBatch(16,16);
    for(unsigned i=0;i<16;++i)a.SendRemoteAsync(16,0,packet,8192);
    assert(comm::pending.empty() && comm::submits==0);
    packet[0]=42; a.SendLocal(1,0,packet,512); assert(remote[0]==42);
}
''')
    root = pathlib.Path(__file__).resolve().parents[2]
    binary = tmp_path / "test"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(tmp_path), "-I", str(root / "deep_ep/include"),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
