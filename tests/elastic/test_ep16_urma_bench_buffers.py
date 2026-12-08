"""Execute untimed benchmark preparation/checking with a host memory backend."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_actual_buffer_prepare_payload_and_guards(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    src=tmp_path/'buffers.cpp'
    src.write_text(r'''
#include <cassert>
#include <cstring>
#include <vector>
#include "kernels/ep/urma_bench_validation.hpp"
using namespace deep_ep::ubx_ep16_urma_bench;
int main(){
 std::vector<uint8_t> memory(Workspace::kTotalBytes,0);
 auto write=[&](uint64_t offset,const uint8_t* data,size_t n){assert(offset+n<=memory.size());std::memcpy(memory.data()+offset,data,n);};
 auto fill=[&](uint64_t offset,uint64_t n,uint8_t v){assert(offset+n<=memory.size());std::memset(memory.data()+offset,v,n);};
 auto read=[&](uint64_t offset,uint8_t* data,size_t n){assert(offset+n<=memory.size());std::memcpy(data,memory.data()+offset,n);};
 const uint32_t seed=19,rank=0;
 PrepareBuffers(rank,seed,write,fill);
 assert(memory[Workspace::kSrcPool+100]==PatternByte(seed,rank,100));
 assert(memory[Workspace::kEpochSrcBase]==0 && memory[Workspace::kFmDstBase]==kReceivePoison);
 auto copy_pattern=[&](uint64_t base,uint32_t bytes,uint32_t sender){for(uint32_t i=0;i<bytes;++i)memory[base+i]=PatternByte(seed,sender,i);};
 for(auto mode:{BenchMode::FmSingle,BenchMode::FmAll3,BenchMode::Clos4,BenchMode::Combine4x4,BenchMode::Combine8x2,BenchMode::AllToAll4,BenchMode::AllToAll8,BenchMode::AllToAll12,BenchMode::AllToAll16}){
  fill(Workspace::kFmDstBase,Workspace::kHop1SigBase-Workspace::kFmDstBase,kReceivePoison);
  const auto p=PrimaryPeers(mode,rank),h=Hop2Peers(mode,rank);
  const bool fm=mode==BenchMode::FmSingle || mode==BenchMode::FmAll3 || mode==BenchMode::Combine4x4 || mode==BenchMode::Combine8x2;
  uint64_t expected=0;
  for(uint32_t i=0;i<p.count;++i){const auto peer=p.peers[i];const auto n=PrimaryLinkBytes(mode,32,peer,rank,96);copy_pattern(fm?Workspace::FmDst(rank,peer,0):Workspace::ClosDst(peer,0),n,peer);expected+=n;}
  for(uint32_t i=0;i<h.count;++i){const auto peer=h.peers[i];const auto n=Hop2LinkBytes(mode,32,96);copy_pattern(Workspace::ClosDst(peer,0),n,peer);expected+=n;}
  auto good=CheckBuffers(mode,rank,32,96,seed,read);
  assert(good.checked_bytes==expected && good.mismatched_bytes==0 && good.guard_mismatches==0);
  const auto base=fm?Workspace::FmDst(rank,p.peers[0],0):Workspace::ClosDst(p.peers[0],0);
  memory[base+17]^=1;
  auto bad=CheckBuffers(mode,rank,32,96,seed,read);assert(bad.mismatched_bytes==1 && !bad.guard_mismatches);
  memory[base+17]^=1;memory[base+96]=0;
  bad=CheckBuffers(mode,rank,32,96,seed,read);assert(!bad.mismatched_bytes && bad.guard_mismatches==1);
 }
 // Directional fanout: rank0 sends only; each selected target receives exactly
 // one sender0 stream. Unselected ranks must retain poisoned buffers.
 for(auto mode:{BenchMode::Fanout1,BenchMode::Fanout2,BenchMode::Fanout3,BenchMode::Fanout4})
  for(unsigned receiver:{0U,1U,4U,5U,6U,7U,8U,12U,15U}){
   fill(Workspace::kFmDstBase,Workspace::kHop1SigBase-Workspace::kFmDstBase,kReceivePoison);
   const auto incoming=IncomingPeers(mode,receiver);
   if(incoming.count)copy_pattern(Workspace::FanoutDst(0),8*kRowBytes,0);
   auto checked=CheckBuffers(mode,receiver,8,0,seed,read);
   assert(checked.checked_bytes==incoming.count*8*kRowBytes && !checked.mismatched_bytes && !checked.guard_mismatches);
  }
 //512tokens*16KiB=8MiB exceeds the old4MiB Clos slot: the fanout
 // region must accept and verify every byte, with the following guard intact.
 fill(Workspace::kFmDstBase,Workspace::kHop1SigBase-Workspace::kFmDstBase,kReceivePoison);
 copy_pattern(Workspace::FanoutDst(0),8U*1024U*1024U,0);
 auto large=CheckBuffers(BenchMode::Fanout4,4,512,8U*1024U*1024U,seed,read);
 assert(large.checked_bytes==8U*1024U*1024U && !large.mismatched_bytes && !large.guard_mismatches);
 // All inactive rank slots remain poisoned and no payload is expected.
 fill(Workspace::kFmDstBase,Workspace::kHop1SigBase-Workspace::kFmDstBase,kReceivePoison);
 auto inactive=CheckBuffers(BenchMode::Clos4,1,512,0,seed,read);
 assert(inactive.checked_bytes==0 && !inactive.mismatched_bytes && !inactive.guard_mismatches);
}
''')
    exe=tmp_path/'buffers'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'csrc'),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
