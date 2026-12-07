"""Opt-in cyclic Final owner coverage and actual delayed-DMA Final-only receiver."""
import ast
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_final56_actual_layout_cyclic_coverage_and_host(tmp_path):
    c=shutil.which('c++')
    if not c:pytest.skip('requires C++17')
    host=(ROOT/'csrc/kernels/ep/combine_ep16_group4_fast.hpp').read_text()
    a=host.index('static inline uint32_t combine_ep16_group4_fast_final56()')
    parser=host[a:host.index('static void launch_combine',a)]
    src=tmp_path/'contract.cpp';exe=tmp_path/'contract'
    src.write_text(r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_group4_fast.hpp>
#include <cassert>
#include <array>
#include <cstdlib>
#include <string>
#include <stdexcept>
'''+parser+r'''
namespace p=deep_ep::ubx_combine_ep16::group4_fast;
int main(){for(unsigned bs:{32U,64U,128U}){std::array<unsigned,128>seen{};for(unsigned core=0;core<56;++core)for(unsigned k=0;k<p::FinalCount(bs,core);++k){unsigned t=core+56*k;assert(t<bs);++seen[t];}for(unsigned t=0;t<bs;++t)assert(seen[t]==1);}
unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_FINAL56");assert(combine_ep16_group4_fast_final56()==0);
for(const char* v:{"0","1"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_FINAL56",v,1);assert(combine_ep16_group4_fast_final56()==unsigned(v[0]-'0'));}
for(const char*v:{"","-1","2","01"," 1","true"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_FINAL56",v,1);bool error=false;try{combine_ep16_group4_fast_final56();}catch(const std::invalid_argument&){error=true;}assert(error);}}
''')
    subprocess.run([c,'-std=c++17','-O2','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)

@pytest.mark.parametrize('slots',[4,6])
def test_final_only_actual_delayed_receiver_mixed_bs_and_weights(tmp_path,slots):
    c=shutil.which('c++')
    if not c:pytest.skip('requires C++17')
    tree=ast.parse((ROOT/'tests/elastic/test_ep16_group4_fast_receiver.py').read_text())
    stub=next(n.value for n in ast.walk(tree)if isinstance(n,ast.Constant)and isinstance(n.value,str)and '#pragma once'in n.value)
    stub=stub.replace('constexpr bool kFinal56=false;','constexpr bool kFinal56=true;')
    stub=stub.replace('inline unsigned contiguousReads=0,stores=0;','inline unsigned contiguousReads=0,stores=0;inline std::map<uint64_t,unsigned>outWrites;')
    stub=stub.replace('++stores;std::vector<uint8_t>before', '++stores;++outWrites[a];std::vector<uint8_t>before')
    io=tmp_path/'deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp';io.parent.mkdir(parents=True);io.write_text(stub)
    code=r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_recv.hpp>
using namespace deep_ep::ubx_combine_ep16::group4_fast;
int main(){
 std::vector<uint8_t>gm(110ULL<<20),ub(RecvLayout::bytes+64,0xA5),out(128*7168,0xA5);
 std::array<uint64_t,16>bases{};bases.fill(uint64_t(gm.data()));Bank bank;
 std::array<uint32_t,128>plans{};std::array<float,128*8>weights{};
 for(unsigned generation=1;generation<=6;++generation){
  unsigned bs=generation%3==1?32:generation%3==2?128:64;
  std::fill(out.begin(),out.end(),0xA5);outWrites.clear();
  auto fill=[&](unsigned t,unsigned k,float f){for(unsigned j=0;j<3584;++j){auto v=bf(f);std::memcpy(gm.data()+bank.Raw(t,k)+(j*2/480)*512+j*2%480,&v,2);}for(unsigned block=0;block<15;++block)for(unsigned w=0;w<8;++w){float one=1;std::memcpy(gm.data()+bank.Raw(t,k)+block*512+480+w*4,&one,4);}};
  for(unsigned t=0;t<bs;++t){
   plans[t]=t%5?((1U<<1)|(1U<<6)|((1U<<1)<<8)):0U;
   weights[t*8+1]=99;weights[t*8+6]=-2;
   if(plans[t]){fill(t,1,float(generation));fill(t,6,0.5f);}
  }
  for(unsigned core=0;core<56;++core){
   std::fill(ub.begin()+32,ub.end()-32,0xA5);
   Context ctx{bases.data(),nullptr,nullptr,nullptr,reinterpret_cast<uint8_t*>(plans.data()),reinterpret_cast<uint8_t*>(weights.data()),nullptr,out.data(),0,bs,0,core,21,generation,0};
   Receiver r(ctx,bank,{ub.data()+32});r.InitFinalOnly();
   // No partial flags or BF16 padding should be initialized by Final-only role.
   vec.drain(vec.issued);
   for(unsigned i=0;i<32;++i)assert(ub[32+RecvLayout::bf16+7168+i]==0xA5);
   for(unsigned slot=0;slot<kOutputSlots;++slot)for(unsigned i=0;i<32;++i)assert(ub[32+RecvLayout::output+slot*7680+480+i]==0xA5);
   r.FinalStage(999,1);r.Finish(); // cyclic ownership uses ctx.core, not ordinal
  }
  for(unsigned t=0;t<bs;++t){
   assert(outWrites[uint64_t(out.data())+t*7168]==1);
   for(unsigned j=0;j<3584;++j){bfloat16_t v;std::memcpy(&v,out.data()+t*7168+j*2,2);assert(v.bits==bf(plans[t]?float(generation)-1:0).bits);}
   for(unsigned k=0;k<8;++k)for(unsigned f=0;f<15;++f)for(unsigned j=0;j<32;++j)assert(gm[bank.Raw(t,k)+f*512+480+j]==0);
  }
  for(unsigned t=bs;t<128;++t)for(unsigned j=0;j<7168;++j)assert(out[t*7168+j]==0xA5);
  assert(m2.tasks.empty()&&m3.tasks.empty()&&vec.tasks.empty());
  for(unsigned e=0;e<10;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
 }
}
'''
    src=tmp_path/'final.cpp';src.write_text(code);exe=tmp_path/'final'
    flags=['-DDEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK=0','-DDEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE=1','-DDEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS='+str(slots)]
    subprocess.run([c,'-std=c++17','-O2','-Wall','-Wextra','-Werror',*flags,'-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
