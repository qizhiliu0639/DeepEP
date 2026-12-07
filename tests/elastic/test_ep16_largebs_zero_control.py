"""Actual large-BS control publisher and sideband-before-count DMA contract."""
from pathlib import Path
import runpy
import subprocess
ROOT=Path(__file__).resolve().parents[2]
MODEL=runpy.run_path(str(Path(__file__).with_name('test_ep16_zero_polish_bitmap.py')))
EXTRACT=runpy.run_path(str(Path(__file__).with_name('test_ep16_s2b_zero_control.py')))['extract']


def test_actual_large_control_sideband_and_all_token_blocks(tmp_path):
    text=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_control.hpp').read_text()
    actual=EXTRACT(text,'ProduceZeroCountsWithCombineMeta')
    src=tmp_path/'control.cpp';exe=tmp_path/'control'
    src.write_text(MODEL['bitmap_model']().replace('ix.v[i]<DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS/32','ix.v[i]<DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS')+r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#include <deep_ep/impls/ep/ubx_ep16/zero_combine_meta.h>
#include <array>
#include <vector>
#include <map>
#include <cstring>
#include <cassert>
namespace u=deep_ep::ubx_ep16;
namespace model{
struct Copy{uint64_t dst;uint8_t*src;unsigned n;std::vector<uint8_t>snapshot;};
std::vector<Copy>pending;std::map<uint64_t,std::vector<uint8_t>>memory;
uint64_t count=0,sideband=0;unsigned pairedPublications=0;
void flush(){for(auto&c:pending){assert(std::memcmp(c.src,c.snapshot.data(),c.n)==0);memory[c.dst]=c.snapshot;}pending.clear();}
}
namespace AscendC{
enum class HardEvent{S_V,V_S,V_MTE3,MTE3_S};
template<class T>void Duplicate(LocalTensor<T>w,T x,unsigned n){for(unsigned i=0;i<n;++i)w.SetValue(i,x);}
}
namespace deep_ep::ubx_ep16{
template<AscendC::HardEvent E>void Sync(){if constexpr(E==AscendC::HardEvent::MTE3_S)model::flush();}
struct VectorEpoch{unsigned value;void Copy(AscendC::LocalTensor<unsigned>w,unsigned n){for(unsigned i=0;i<n;++i)w.SetValue(i,value);}};
}
using Bytes=AscendC::LocalTensor<uint8_t>;
struct View{unsigned rank;void*peer_ptr(unsigned r){return reinterpret_cast<void*>(uint64_t(r+1)<<56);}};
struct DispatchContext{View view;void*expert_ids;uint8_t*ubx_source_plan,*ubx_group4_source_plan;};
void ReadGm(uint64_t addr,Bytes w,unsigned n){std::memcpy(w.p,reinterpret_cast<void*>(addr),n);}
void CopyOutGm(uint64_t addr,Bytes w,unsigned n){
 if(addr==model::count){assert(model::memory.count(model::sideband));++model::pairedPublications;}
 model::pending.push_back({addr,w.p,n,std::vector<uint8_t>(w.p,w.p+n)});
}
void WriteGm(uint64_t addr,Bytes w,unsigned n){CopyOutGm(addr,w,n);model::flush();}
void CountZeroDestination(Bytes routes,unsigned bs,unsigned target,Bytes frame){
 const auto r=routes.ReinterpretCast<unsigned>(),f=frame.ReinterpretCast<unsigned>();
 for(unsigned i=0;i<24;++i)f.SetValue(i,0);
 for(unsigned i=0;i<bs*8;++i){unsigned e=r.GetValue(i);if(e<384&&e/24==target)f.SetValue(e%24,f.GetValue(e%24)+1);}
}
'''+MODEL['bitmap_production']().replace(' constexpr unsigned kExpertsPerRank=24;','')+actual+r'''
unsigned sourceWord(unsigned rank,const unsigned*routes){
 unsigned expected=0,partial=0;
 for(unsigned group=0;group<4;++group){unsigned bits=0,first=8,n=0;
  for(unsigned k=0;k<8;++k)if(routes[k]<384&&routes[k]/96==group){bits|=1U<<k;if(first==8)first=k;++n;}
  if(group!=rank/4&&n>=2){expected|=1U<<first;partial|=1U<<first;}else expected|=bits;
 }return expected|(partial<<8);
}
int main(){
 for(unsigned bs:{32U,128U,256U,512U})for(unsigned rank=0;rank<16;++rank)for(unsigned bank:{0U,1U}){
  u::ZeroBankLayout mem(bs,bank);assert(mem.PairMask(rank)==mem.countRelay+3072+rank*512);
  assert(mem.end==mem.countRelay+3072+8192);
  std::vector<unsigned>routes(bs*8);
  for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k)routes[t*8+k]=t%17==0?UINT32_MAX:((rank+t*3+k*7)%384);
  const uint64_t sourceBase=(1ULL<<54)+rank*65536,groupBase=sourceBase+8192;
  model::memory.clear();model::pairedPublications=0;
  for(unsigned target=0;target<16;++target){
   std::array<uint8_t,65536>ub{};DispatchContext ctx{{rank},routes.data(),reinterpret_cast<uint8_t*>(sourceBase),reinterpret_cast<uint8_t*>(groupBase)};
   model::count=(uint64_t((rank^2)+1)<<56)+mem.countRecv+rank*512;
   model::sideband=(uint64_t((rank^2)+1)<<56)+mem.PairMask(rank);
   u::VectorEpoch epoch{bank+3};ProduceZeroCountsWithCombineMeta(ctx,24+target,mem,{ub.data()},epoch);
   assert(model::pending.empty());assert(std::memcmp(ub.data(),routes.data(),bs*32)==0);
  }
  assert(model::pairedPublications==1);
  const auto& masks=model::memory.at(model::sideband);assert(masks.size()==512);
  const auto& source=model::memory.at(sourceBase);assert(source.size()==bs*4);
  for(unsigned t=0;t<512;++t){
   unsigned valid=0,pair=0;
   if(t<bs)for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k];if(e>=384)continue;
    valid|=1U<<k;unsigned d=e/24;if(d==(rank^2)||u::zero::TwoHop(rank,d))pair|=1U<<k;
   }
   assert(masks[t]==pair);
   if(t<bs){unsigned got;std::memcpy(&got,source.data()+t*4,4);assert(got==(valid|(pair<<8)));
    unsigned block=t/8*8;const auto&group=model::memory.at(groupBase+block*4);
    std::memcpy(&got,group.data()+t%8*4,4);assert(got==sourceWord(rank,routes.data()+t*8));
   }
  }
  const auto&frame=model::memory.at(model::count);assert(frame.size()==512);
  for(unsigned word=0;word<16;++word){unsigned got;std::memcpy(&got,frame.data()+96+word*4,4);unsigned ref=0;
   for(unsigned bit=0;bit<32;++bit){unsigned t=word*32+bit;if(t>=bs)continue;
    for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k];if(e<384&&u::zero::TwoHop(rank,e/24)){ref|=1U<<bit;break;}}
   }assert(got==ref);
  }
  for(unsigned word=120;word<128;++word){unsigned got;std::memcpy(&got,frame.data()+word*4,4);assert(got==bank+3);}
 }
}
''')
    subprocess.run(['c++','-std=c++17','-O2','-fno-strict-aliasing','-Wall','-Wextra','-Werror',
                    '-DDEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS=512','-DDEEPEP_UBX_EP16_GROUP4_FAST_META=1',
                    '-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
