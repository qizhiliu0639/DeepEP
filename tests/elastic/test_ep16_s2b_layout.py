"""Compile exact compact wire/address layout and topology contract."""
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[2]


def test_compact_layout_and_descriptor_limits(tmp_path):
    source = tmp_path / 'layout.cpp'
    source.write_text(r'''
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <cassert>
#include <cstdint>
#include <initializer_list>
namespace u=deep_ep::ubx_ep16;
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned bank:{0U,1U}){
  const u::CompactBankLayout m(bs,bank);
  assert(m.recv==uint64_t(bank)*(4ULL<<30)+32768);
  assert(m.mirror==m.recv+uint64_t(24)*16*m.capacity*4096);
  assert(m.counts==m.mirror+uint64_t(bs)*4096);
  assert(m.staging==m.counts+2048&&m.bitmap==m.staging+2048);
  assert(m.totals==m.bitmap+64&&m.prefix==m.totals+1536);
  assert(m.prefixReady==m.prefix+1536&&m.end==m.prefixReady+768);
  assert(m.end<uint64_t(bank+1)*(4ULL<<30));
  assert(m.localRoutes==0&&m.plan==0&&m.descriptor==0);
  for(unsigned s=0;s<16;++s){unsigned two=0;
   for(unsigned d=0;d<16;++d){two+=u::compact::TwoHop(s,d);
    if(u::compact::TwoHop(s,d))assert(!u::compact::TwoHop(s^2,d));}
   assert(two==6);
   for(unsigned e=0;e<24;++e)for(unsigned q=0;q<m.capacity;++q){
    unsigned desc=u::compact::Descriptor(bs,15,e,s,q);
    unsigned slot=desc>>4;
    assert((desc&15)==15&&slot==(e*16+s)*m.capacity+q);
    assert(m.recv+uint64_t(slot+1)*4096<=m.mirror);
   }
  }
 }
 static_assert(u::LocalPayloadOffset(3744)==3968);
 static_assert(u::LocalPayloadOffset(3840)==4096);
}
'''.replace('static_assert(u::LocalPayloadOffset(3744)==3968);','assert(u::LocalPayloadOffset(3744)==3968);').replace('static_assert(u::LocalPayloadOffset(3840)==4096);','assert(u::LocalPayloadOffset(3840)==4096);'))
    binary = tmp_path / 'layout'
    subprocess.run(['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', '-I',
                    str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
