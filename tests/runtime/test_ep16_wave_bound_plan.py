"""Host address binding preserves row indices and materializes both inbox banks."""
from pathlib import Path
import subprocess


def test_bound_bank_addresses_and_immutable_original(tmp_path):
    root=Path(__file__).resolve().parents[2]
    source=tmp_path/'bind.cpp'
    source.write_text(r'''
#include <cassert>
#include "runtime/ep16_wave_bound_plan.hpp"
using namespace deepep::wave_host;
int main() {
 const w::Layout l(w::Topology::Reduce8,128);
 const uint64_t base=0x1000000000ULL,peer=0x2000000000ULL;
 Plan p;p.config.abi=w::kAbi;
 p.sends={{l.direct+2*w::kRowBytes,5,1,0,0,0},
          {l.returned+3*w::kRowBytes,l.stage+w::kRowBytes,2,1,0,0}};
 w::Task partial{};partial.count=2;partial.peer=2;partial.remote=1;
 partial.inputs[0]={5,.5f,1};partial.inputs[1]={l.direct+6*w::kRowBytes,.25f,0};
 partial.destination=l.returned+3*w::kRowBytes;
 w::Task final{};final.count=1;final.inputs[0]={l.returned+3*w::kRowBytes,1.f,0};final.destination=7;
 p.tasks={partial,final};p.taskRanges.resize(32);
 p.taskRanges[0]={0,1};for(unsigned i=1;i<16;++i)p.taskRanges[i]={1,0};
 p.taskRanges[16]={1,1};for(unsigned i=17;i<32;++i)p.taskRanges[i]={2,0};
 std::array<uint64_t,16> peers{};peers[2]=peer;
 const auto bound=BindBanks(p,l,base,peers);
 assert(bound.config.abi==4 && bound.config.sendCount==2 && bound.config.taskCount==2);
 assert(bound.sends.size()==4 && bound.tasks.size()==4);
 for(unsigned bank=0;bank<2;++bank) {
  const uint64_t rawBytes=128ULL*8*7168,oneBytes=128ULL*7168;
  const auto& s0=bound.sends[bank*2];const auto& s1=bound.sends[bank*2+1];
  assert(s0.source==5 && s0.destination==l.direct+2*7168+bank*rawBytes);
  assert(s1.source==base+l.stage+7168+bank*oneBytes);
  assert(s1.destination==l.returned+3*7168+bank*oneBytes);
  const auto& t0=bound.tasks[bank*2];const auto& t1=bound.tasks[bank*2+1];
  assert(t0.inputs[0].address==5 && t0.inputs[0].local==1 && t0.inputs[0].weight==.5f);
  assert(t0.inputs[1].address==base+l.direct+6*7168+bank*rawBytes);
  assert(t0.destination==peer+l.returned+3*7168+bank*oneBytes);
  assert(t1.inputs[0].address==base+l.returned+3*7168+bank*oneBytes && t1.destination==7);
 }
 assert(p.sends[1].source==l.stage+7168 && p.tasks[0].destination==partial.destination);
 assert(p.config.sendCount==0 && p.config.taskCount==0);
 bool rejected=false;try{BindBanks(p,l,base,{});}catch(const std::invalid_argument&){rejected=true;}
 assert(rejected);
}
''')
    binary=tmp_path/'bind'
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-I'+str(root/'csrc'),'-I'+str(root/'deep_ep/include'),str(source),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
