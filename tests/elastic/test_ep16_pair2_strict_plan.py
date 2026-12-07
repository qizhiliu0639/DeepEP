"""Actual pair2 helper compared with independent enumeration and writer oracle."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_actual_pair2_masks_sourceplan_and_fixed_pair_writers(tmp_path):
    cc=shutil.which('c++')
    if not cc: pytest.skip('requires C++17')
    src=tmp_path/'pair.cpp';exe=tmp_path/'pair'
    src.write_text(r'''
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_plan.h>
#include <array>
#include <cassert>
#include <set>
namespace p=deep_ep::ubx_ep16::pair2_strict;
void Check(unsigned s,const uint32_t* e){
 auto got=p::BuildTokenPlan(s,e);unsigned valid=0,expected=0,partial=0,covered=0;
 std::array<unsigned,8>writers{};
 for(unsigned k=0;k<8;++k)if(e[k]<384){valid|=1U<<k;if(e[k]/96==s/4){expected|=1U<<k;++writers[k];}}
 for(unsigned r=0;r<16;++r)if(r/4!=s/4 && !((r^s)&2)){
  unsigned mask=0,fm=0,local=0,first=8,n=0;
  for(unsigned k=0;k<8;++k)if(e[k]<384){unsigned d=e[k]/24;if(d==r || d==(r^2)){mask|=1U<<k;if(first==8)first=k;++n;if(d==r)local|=1U<<k;else fm|=1U<<k;}}
  unsigned index=p::EgressIndex(r,s);assert(index<6);const auto& pair=got.pairs[index];
  assert(pair.mask==mask && pair.fm_mask==fm && pair.LocalMask()==local);
  assert(pair.Merge()==bool(fm&&n>=2) && pair.ForwardRaw()==bool(fm&&n==1) && pair.AnchorSlot()==first);
  assert(pair.Word()==(mask|fm<<8));
  if(fm&&n>=2){expected|=1U<<first;partial|=1U<<first;++writers[first];}
  else {expected|=mask;for(unsigned k=0;k<8;++k)if(mask&(1U<<k))++writers[k];}
  assert(!(covered&mask));covered|=mask;
 }
 assert(got.valid_mask==valid && got.expected_mask==expected && got.partial_mask==partial);
 assert(p::SourceWord(got)==(expected|partial<<8));assert(__builtin_popcount(partial)<=4);
 for(unsigned k=0;k<8;++k)assert(writers[k]==unsigned(bool(expected&(1U<<k))));
 for(unsigned d=0;d<16;++d){unsigned ref=0;if(d/4!=s/4){unsigned r=((d^s)&2)?d^2:d;for(unsigned k=0;k<8;++k)if(e[k]<384){unsigned rank=e[k]/24;if(rank==r || rank==(r^2))ref|=1U<<k|unsigned(rank==(r^2))<<(k+8);}}assert(p::RowWord(s,d,got)==ref);}
}
int main(){
 for(unsigned s=0;s<16;++s){
  std::set<unsigned> rs;
  for(unsigned i=0;i<6;++i){unsigned r=p::EgressRank(i,s);assert(p::ValidEgress(s,r));assert(p::EgressIndex(r,s)==i);assert(rs.insert(r).second);unsigned j=p::SourceIndex(s,r);assert(j<6 && p::TaskSource(j,r)==s);}
  // Every occurrence mask, every expert rank, and both members of every pair.
  for(unsigned d=0;d<16;++d)for(unsigned mask=0;mask<256;++mask){uint32_t e[8];for(unsigned k=0;k<8;++k)e[k]=(mask&(1U<<k))?d*24+k:UINT32_MAX;Check(s,e);}
  for(unsigned r:rs)for(unsigned mask=0;mask<256;++mask){uint32_t e[8];for(unsigned k=0;k<8;++k)e[k]=((mask&(1U<<k))?r:r^2)*24+k;Check(s,e);}
  uint32_t e[8];for(unsigned k=0;k<8;++k){unsigned r=p::EgressRank(k/2,s);e[k]=(k%2?r^2:r)*24+k;}Check(s,e);assert(__builtin_popcount(p::BuildTokenPlan(s,e).partial_mask)==4);
 }
 for(unsigned i=0;i<6;++i)for(unsigned t=0;t<128;++t){auto a=p::ControlLayout::Frame(i,t);assert(a%512==0 && a+512<=49152);assert(p::ControlLayout::Mask(t)<64);assert(p::ControlLayout::Weight(t)+32<=320);}
 for(unsigned bs:{32U,64U,128U}){std::array<unsigned,28>n{};for(unsigned task=0;task<6*bs;++task){unsigned slot=task/28;assert(slot<28);++n[task%28];}for(auto count:n)assert(count<=28);}
}
''')
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True,timeout=30)
