"""Actual Smooth routing helpers against original token/k-order identities.

This is a CPU plan/layout contract, not a device transport or quantization test.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_smooth_plan_headers_and_banks(tmp_path):
    source = tmp_path / 'plan.cpp'
    source.write_text(r'''
#include <deep_ep/impls/ep/ubx_ep16/smooth_plan.h>
#include <array>
#include <vector>
#include <set>
#include <cassert>
#include <algorithm>
namespace u=deep_ep::ubx_ep16;
namespace s=u::smooth;
struct Words{unsigned* p;unsigned GetValue(unsigned i)const{return p[i];}
 void SetValue(unsigned i,unsigned v)const{p[i]=v;}};
bool Cross(unsigned source,unsigned destination){
 // Independent physical-group/AB-lane expression.
 return destination/4!=source/4 && (destination%4)/2!=(source%4)/2;
}
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned mode=0;mode<6;++mode){
  std::vector<unsigned> routes(bs*8,~0U);std::array<unsigned,384> expectedCounts{};
  std::vector<std::array<unsigned,8>> expected(bs);
  std::set<unsigned> allDescriptors;
  for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
   unsigned e=~0U;
   if(mode==1)e=(t*8+k)%384; // Complete expert/rank range over BS64/128.
   if(mode==2){
    // Enumerate groups other than source without using production mapping.
    unsigned targetGroup=(rank/4+1+(k/2)%3)%4;
    e=(targetGroup*4+((rank^2)&2)+(k&1))*24+k;}
   if(mode==3)e=rank*24+k; // All direct, every q reaches BS-1.
   if(mode==4)e=k%3==0?384U+k:(t*17+k*43)%384;
   if(mode==5)e=k==7?383U:~0U; // Sparse last-k and maximum slot expert/source/q.
   routes[t*8+k]=e;
   if(e<384){unsigned q=expectedCounts[e]++;
    unsigned slot=((e%24)*16+rank)*bs+q;
    expected[t][k]=(slot<<4)|(e/24);assert(allDescriptors.insert(expected[t][k]).second);}
  }
  // Independent seeds for every one of the real 24 sender segments. Source
  // planning must be identical even when workers begin with a nonzero prefix.
  std::vector<unsigned> sharedTasks,expertTasks;
  for(unsigned worker=0;worker<24;++worker){
   auto segment=u::Ep16TokenSegment(bs,worker);
   unsigned first=segment.first,end=first+segment.count;
   std::array<unsigned,384> seen{};
   for(unsigned i=0;i<first*8;++i)if(routes[i]<384)++seen[routes[i]];
   for(unsigned t=first;t<end;++t){
    s::TokenPlan plan;plan.validMask=plan.relayMask=255;
    assert(s::PlanToken(Words{routes.data()},Words{seen.data()},bs,rank,t,plan));
    unsigned valid=0,relay=0;std::vector<unsigned> relayExpected;
    for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k];
     if(e>=384){assert(plan.expert[k]==0&&plan.descriptor[k]==0);continue;}
     valid|=1U<<k;assert(plan.expert[k]==e&&plan.descriptor[k]==expected[t][k]);
     sharedTasks.push_back(plan.descriptor[k]);
     if(Cross(rank,e/24)){relay|=1U<<k;relayExpected.push_back(expected[t][k]);}
    }
    assert(plan.validMask==valid&&plan.relayMask==relay);
    if(mode==2)assert(relay==255);
    std::array<unsigned,11> h;h.fill(0xa5a5a5a5);
    s::MakeHeader(plan,true,0,h.data()+1);
    assert(h.front()==0xa5a5a5a5&&h.back()==0xa5a5a5a5);
    assert(h[1]==relayExpected.size());
    for(unsigned i=0;i<8;++i)assert(h[i+2]==(i<relayExpected.size()?relayExpected[i]:0));
    std::vector<unsigned> expertRelay;
    for(unsigned k=0;k<8;++k){
     h.fill(0xa5a5a5a5);s::MakeHeader(plan,false,k,h.data()+1);
     assert(h.front()==0xa5a5a5a5&&h.back()==0xa5a5a5a5);
     bool cross=relay&(1U<<k);assert(h[1]==unsigned(cross));
     assert(h[2]==(cross?expected[t][k]:0));for(unsigned i=3;i<10;++i)assert(h[i]==0);
     if(cross)expertRelay.push_back(h[2]);
     if(valid&(1U<<k))expertTasks.push_back(plan.descriptor[k]);
     assert(s::MirrorIndex(true,t,k)==t&&s::MirrorIndex(false,t,k)==t*8+k);
    }
    assert(expertRelay==relayExpected); // Equal coefficients preserve expanded route identities.
   }
   for(unsigned e=0;e<384;++e){unsigned count=0;for(unsigned i=0;i<end*8;++i)count+=routes[i]==e;assert(seen[e]==count);}
  }
  assert(sharedTasks==expertTasks);
  for(bool shared:{true,false}){
   u::SmoothBankLayout a(bs,0,shared),b(bs,1,shared);
   assert(a.mirror==a.recv+uint64_t(24)*16*bs*4096);
   assert(a.countRecv==a.mirror+uint64_t(bs)*(shared?1:8)*4096);
   assert(a.countRelay==a.countRecv+16*512&&a.end==a.countRelay+6*512);
   assert(b.recv-a.recv==(4ULL<<30)&&a.end<=b.recv&&b.end<(8ULL<<30));
   std::set<uint64_t> mirrors;
   for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<(shared?1U:8U);++k){
    uint64_t address=a.mirror+uint64_t(s::MirrorIndex(shared,t,k))*4096;
    assert(address>=a.mirror&&address+4096<=a.countRecv);assert(mirrors.insert(address).second);
   }
  }
 }
 // Reject a repeated valid expert and a full q range before publishing output.
 for(unsigned bs:{32U,64U,128U}){
  std::array<unsigned,8> routes;routes.fill(~0U);routes[0]=routes[7]=383;
  std::array<unsigned,384> seen{};s::TokenPlan plan;
  assert(!s::PlanToken(Words{routes.data()},Words{seen.data()},bs,15,0,plan));
  routes[7]=~0U;seen.fill(0);seen[383]=bs;
  assert(!s::PlanToken(Words{routes.data()},Words{seen.data()},bs,15,0,plan));
 }
}
''')
    binary = tmp_path / 'plan'
    subprocess.run(['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
