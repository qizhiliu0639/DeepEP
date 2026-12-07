from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]
def test_pair2_actual_layout_control_and_member_bounds(tmp_path):
 c=shutil.which('c++')
 if not c:pytest.skip('C++17 required')
 src=tmp_path/'layout.cpp';exe=tmp_path/'layout'
 src.write_text(r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_pair2_strict.hpp>
#include <cassert>
#include <set>
namespace p=deep_ep::ubx_combine_ep16::pair2_strict;
int main(){for(unsigned rank=0;rank<16;++rank)for(unsigned gen=1;gen<5;++gen){p::Bank b(gen,rank);std::set<uint64_t>a,c;for(unsigned i=0;i<6;++i){auto s=p::plan::TaskSource(i,rank);for(unsigned t=0;t<128;++t){for(unsigned k=0;k<8;++k){auto x=b.Member(s,t,k);assert(x>=b.member&&x+p::kPacketBytes<=b.control);assert(a.insert(x).second);}auto ctl=b.Control(s,t);assert(ctl>=b.control&&ctl+512<=b.credit);if(t%8==0)assert(c.insert(ctl).second);}}assert(a.size()==6*128*8&&c.size()==96);assert(b.Raw(127,7)+7680==b.member);assert(b.BankReady(15)+32<deep_ep::ubx::kWindowBytes*2);}
assert(p::kTaskSlots==28);assert(p::kControlSample>=p::kControlFrame+512);assert(p::kUbBytes<=192*1024);}
''')
 subprocess.run([c,'-std=c++17','-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True)
