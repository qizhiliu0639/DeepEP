"""Compile actual group plan/layout and compare to an independent occurrence oracle."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_group4_occurrence_plan_and_bank_contract(tmp_path):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    code=r'''
#include <deep_ep/layout/ep/ubx_combine_ep16_group4.hpp>
#include <array>
#include <vector>
#include <random>
#include <set>
#include <cassert>
using namespace deep_ep::ubx_combine_ep16;
int main(){
 std::mt19937 random(1);
 for(unsigned source=0;source<16;++source)for(unsigned token=0;token<1000;++token){
  uint32_t experts[8];std::set<unsigned> used;
  for(unsigned k=0;k<8;++k){
   if(random()%7==0){experts[k]=UINT32_MAX;continue;}
   unsigned e;do{e=random()%384;}while(!used.insert(e).second);experts[k]=e;
  }
  auto p=group4::plan::Build(experts);unsigned unionMask=0,anchors=0;
  for(unsigned g=0;g<4;++g){
   std::vector<unsigned> ks;unsigned golden=0;
   for(unsigned k=0;k<8;++k)if(experts[k]<384 && experts[k]/96==g){ks.push_back(k);golden|=1U<<k;}
   unsigned mask=group4::plan::Mask(p,g);assert(mask==golden && !(unionMask&mask));unionMask|=mask;
   assert(group4::plan::Count(mask)==ks.size());
   assert(group4::plan::First(mask)==(ks.empty()?8:ks[0]));
   if(!ks.empty())assert(group4::plan::Lane(p,g)==(experts[ks[0]]/24)%4);
   bool reduce=!ks.empty() && g!=source/4 && ks.size()>=2;
   assert(group4::plan::Reduce(source,g,mask)==reduce);
   unsigned writers=0;
   for(auto k:ks)if(reduce && k==ks[0]){++writers;++anchors;assert(experts[k]/24==g*4+group4::plan::Lane(p,g));}
   assert(writers==(reduce?1U:0U));
  }
  assert(anchors<=3);
  const auto task=group4::plan::BuildSource(experts,source);
  unsigned raw=0,partials=0;
  for(unsigned g=0;g<4;++g){
   unsigned mask=0,count=0;for(unsigned k=0;k<8;++k)if(experts[k]<384 && experts[k]/96==g){mask|=1U<<k;++count;}
   if(g!=source/4 && count>=2)partials|=1U<<g;else raw|=mask;
  }
  assert(task.raw==raw&&task.partials==partials&&task.valid==unionMask&&task.masks==p.masks);
  assert(task.expected==group4::plan::Count(raw)+group4::plan::Count(partials));
  for(unsigned k=0;k<8;++k)assert(bool(unionMask&(1U<<k))==(experts[k]<384));
 }
 assert(group4::plan::First(0)==8 && group4::plan::Count(255)==8);
 for(unsigned generation=1;generation<8;++generation){
  group4::Bank b(generation);std::set<uint64_t> starts;
  for(unsigned s=0;s<16;++s)for(unsigned t=0;t<128;++t)for(unsigned k=0;k<8;++k){
   auto a=b.Inbox(s,t,k);assert(starts.insert(a).second);assert(a%32==0);
   assert(a>=b.window+group4::kInboxBase && a+kRawWireBytes<=b.window+group4::kPartialBase);
  }
  for(unsigned t=0;t<128;++t)for(unsigned g=0;g<4;++g){
   auto a=b.Partial(t,g);assert(starts.insert(a).second);assert(a+kRawWireBytes<=b.Credit(0));
  }
  assert(b.Credit(15)+32<b.window+deep_ep::ubx::kWindowBytes);
  assert(group4::Bank(generation+2).Inbox(15,127,7)==b.Inbox(15,127,7));
  assert(group4::Bank(generation+1).Inbox(0,0,0)!=b.Inbox(0,0,0));
 }
}
'''
    src=tmp_path/'group.cpp';src.write_text(code);exe=tmp_path/'group'
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)

def test_group4_production_packet_pipe_header_and_dma_lifetimes(tmp_path):
    import ast
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    tree=ast.parse((ROOT/'tests/elastic/test_ep16_ubx_combine_direct_sender.py').read_text())
    stub=next(n.args[0].value for n in ast.walk(tree) if isinstance(n,ast.Call)
              and isinstance(n.func,ast.Attribute) and n.func.attr=='write_text'
              and n.args and isinstance(n.args[0],ast.Constant) and isinstance(n.args[0].value,str))
    stub=stub.replace('#pragma once','').replace('V_MTE3,MTE3_S};','V_MTE3,MTE3_S,S_MTE3};').replace('flags[5][8]','flags[6][8]').replace('allocated[5][8]','allocated[6][8]')
    source=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_group4.hpp').read_text()
    packet=source[source.index('class PacketPipe {'):source.index('__aicore__ inline void SendRows(')]
    code=stub+r'''
namespace deep_ep::ubx_combine_ep16::group4 {
using direct::Load;using direct::Store;
namespace sync=deep_ep::ubx_combine_ep16::direct::sync;
constexpr unsigned kRawDataBytes=7168,kRawWireBytes=7680,kRawHeaderPhysical=7616;
struct L{static constexpr unsigned input=0,wire=16384;};
struct WireHeader{uint32_t version,source,token,covered_mask,kind,weight_bits,reserved0,reserved1;};
inline void WriteWireHeader(AscendC::LocalTensor<uint8_t>d,const WireHeader& h){
 auto w=d.ReinterpretCast<uint32_t>();
 w.SetValue(0,h.version);w.SetValue(1,h.source);w.SetValue(2,h.token);w.SetValue(3,h.covered_mask);
 w.SetValue(4,h.kind);w.SetValue(5,h.weight_bits);w.SetValue(6,h.reserved0);w.SetValue(7,h.reserved1);
}
'''+packet+r'''
}
int main(){
 using namespace deep_ep::ubx_combine_ep16;
 for(unsigned lanes:{2U,6U})for(unsigned count:{1U,2U,3U,7U,19U,128U}){
  direct::packets.clear();direct::destinations.clear();
  std::vector<uint8_t> ub(131072,0xAA),data(7168);
  group4::PacketPipe pipe({ub.data()},lanes,lanes==6?32768:group4::L::input,lanes==6?77824:group4::L::wire);pipe.Init();
  std::vector<std::vector<uint8_t>> originals;
  for(unsigned i=0;i<count;++i){
   for(unsigned j=0;j<7168;++j)data[j]=uint8_t(i*7+j);
   originals.push_back(data);
   group4::WireHeader h{1,3,i,1U<<(i%8),i%2?3U:1U,0x3f800000U+i,7,2};
   if(i%2)pipe.Partial({data.data()},uint64_t(i)*7680+1,h);
   else pipe.Queue(uint64_t(data.data()),uint64_t(i)*7680+1,h);
   std::fill(data.begin(),data.end(),0xFE);
  }
  pipe.Finish();assert(direct::packets.size()==count);
  for(unsigned i=0;i<count;++i){
   const auto& p=direct::packets.at(uint64_t(i)*7680+1);
   for(unsigned f=0;f<15;++f){
    for(unsigned j=0;j<480;++j){unsigned x=f*480+j;if(x<7168)assert(p[f*512+j]==originals[i][x]);}
    for(unsigned j=0;j<8;++j){float v;std::memcpy(&v,p.data()+f*512+480+4*j,4);assert(v==1.0f);}
   }
   uint32_t h[8];std::memcpy(h,p.data()+7616,32);
   assert(h[0]==1&&h[1]==3&&h[2]==i&&h[3]==1U<<(i%8));
   assert(h[4]==(i%2?3U:1U)&&h[5]==0x3f800000U+i&&h[6]==7&&h[7]==2);
  }
  for(unsigned e=0;e<6;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
  assert(AscendC::loads.empty()&&AscendC::stores.empty()&&AscendC::vectors.empty());
 }
}
'''
    src=tmp_path/'packet.cpp';src.write_text(code);exe=tmp_path/'packet'
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
