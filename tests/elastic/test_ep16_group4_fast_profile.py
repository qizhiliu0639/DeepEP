"""Actual diagnostic Trace header, guarded exports and disabled macros; no SDK proof."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('enabled',[False,True])
def test_actual_trace_schema_counters_and_export_lifetime(tmp_path,enabled):
    compiler=shutil.which('c++')
    if not compiler: pytest.skip('requires C++17')
    # Match production io->sync->profile include order using a tiny sync stub;
    # this does not emulate the Ascend operator SDK.
    stub=tmp_path/'deep_ep/impls/ep/ubx_ep16/sync.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text('#pragma once\nnamespace deep_ep::ubx_ep16 {template<AscendC::HardEvent E>void Sync();}\n')
    src=tmp_path/'profile.cpp';exe=tmp_path/'profile'
    src.write_text(r'''
#include <cstdint>
#include <array>
#include <cassert>
#include <cstring>
#include <functional>
#define __aicore__
#define __gm__
unsigned copies=0,clocks=0,syncs=0;
std::function<void()> pending;
namespace AscendC {
enum class HardEvent{S_MTE3,MTE3_S};
inline uint64_t GetSystemCycle(){++clocks;return 100+clocks;}
template<class T>struct LocalTensor{
 uint8_t*p;
 template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}
 void SetValue(unsigned i,T value)const{std::memcpy(p+i*sizeof(T),&value,sizeof(T));}
};
template<class T>struct GlobalTensor{T*p;unsigned bytes;void SetGlobalBuffer(T*a,unsigned n){p=a;bytes=n;}};
inline void DataCopy(GlobalTensor<uint8_t>dst,LocalTensor<uint8_t>src,unsigned n){
 assert(n==512 && dst.bytes==n && !pending);++copies;
 std::array<uint8_t,512>snapshot;std::memcpy(snapshot.data(),src.p,n);
 pending=[=]{assert(std::memcmp(src.p,snapshot.data(),n)==0);std::memcpy(dst.p,src.p,n);};
}
}
// Match production io include order: SDK types, sync, then private profile header.
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_profile.h>
namespace deep_ep::ubx_ep16 {template<AscendC::HardEvent E>void Sync(){
 ++syncs;
 if constexpr(E==AscendC::HardEvent::S_MTE3){assert(!pending);}
 else {assert(pending);pending();pending={};}
}}
namespace p=deep_ep::ubx_ep16::group4_profile;
int main(){
 static_assert(p::Version==0 && p::ClearIssueTicks<64);
#ifdef DEEPEP_UBX_EP16_GROUP4_FAST_PROFILE
 p::Trace trace;struct{p::Trace*trace;}ctx{&trace};
 for(auto value:trace.words)assert(value==0);
 G4_MARK(ctx,Entry);assert(trace.words[p::Entry]==101);
 auto begin=G4_CLOCK(ctx);G4_ADD(ctx,MetadataTicks,begin);assert(trace.words[p::MetadataTicks]==1);
 G4_COUNT(ctx,MetadataReads,2);G4_COUNT(ctx,MetadataReads,3);assert(trace.words[p::MetadataReads]==5);
 G4_READY(ctx,true);auto first=trace.words[p::FirstMemberReady];G4_READY(ctx,true);
 assert(first && trace.words[p::FirstMemberReady]==first && trace.words[p::LastMemberReady]>first);
 G4_READY(ctx,false);assert(trace.words[p::FirstFinalReady] && trace.words[p::FirstFinalReady]==trace.words[p::LastFinalReady]);
 alignas(512)std::array<uint8_t,576>ub,gm;ub.fill(0xA5);gm.fill(0xC5);
 for(unsigned i=0;i<64;++i)trace.words[i]=0x1234567800000000ULL+i;
 trace.Export(gm.data()+32,{ub.data()+32});
 assert(copies==1 && syncs==2 && !pending);
 assert(std::memcmp(gm.data()+32,trace.words,512)==0);
 for(unsigned i=0;i<32;++i)assert(ub[i]==0xA5 && ub[544+i]==0xA5 && gm[i]==0xC5 && gm[544+i]==0xC5);
 // Export fully drains its 512-byte source before stack/UB reuse.
 std::memset(ub.data()+32,0xEF,512);assert(std::memcmp(gm.data()+32,trace.words,512)==0);
#else
 // Plain macros must not access ctx/trace or perform clocks/copies/syncs.
 G4_MARK(no_such_ctx,Entry);G4_COUNT(no_such_ctx,MetadataReads,999);G4_READY(no_such_ctx,true);
 assert(G4_CLOCK(no_such_ctx)==0);
 unsigned used=0;G4_ADD(no_such_ctx,MetadataTicks,++used);assert(used==1);
 assert(copies==0 && clocks==0 && syncs==0 && !pending);
#endif
 // Actual entry formula: each generation/core gets one disjoint 512B record.
 for(unsigned gen=0;gen<128;++gen)for(unsigned core=0;core<56;++core){
  auto offset=(uint64_t(gen&63)*56+core)*512;
  assert(offset%512==0 && offset+512<=64ULL*56*64*8);
  if(core<55)assert(offset+512==(uint64_t(gen&63)*56+core+1)*512);
 }
}
''')
    cmd=[compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)]
    if enabled:cmd.insert(1,'-DDEEPEP_UBX_EP16_GROUP4_FAST_PROFILE=1')
    subprocess.run(cmd,check=True)
    subprocess.run([str(exe)],check=True)
