"""Production stable buckets vs an independent expert/token-order oracle."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_stable_expert_buckets_and_single_route_read(tmp_path):
    source = tmp_path / 'buckets.cpp'
    source.write_text(r'''
#include <deep_ep/impls/ep/ubx_ep16/smooth_expert_buckets.h>
#include <array>
#include <vector>
#include <cassert>
namespace s=deep_ep::ubx_ep16::smooth;
namespace z=deep_ep::ubx_ep16::zero;
struct Words {
 unsigned* p;unsigned n;unsigned* reads=nullptr;
 unsigned GetValue(unsigned i)const{assert(i<n);if(reads)++*reads;return p[i];}
 void SetValue(unsigned i,unsigned v)const{assert(i<n);p[i]=v;}
};
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned mode=0;mode<5;++mode){
  std::vector<unsigned> routes(bs*8,~0U);std::vector<unsigned> direct;
  for(unsigned d=0;d<16;++d)if(!z::TwoHop(rank,d))direct.push_back(d);
  for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
   if(mode==0 || (mode==1 && k>0))continue;
   unsigned target=mode==2?direct[k%8]:mode==3?z::TwoHopTargetRank(rank,k%6):(t*3+k+rank)%16;
   unsigned local=mode==2?7:(t+k)%24;
   routes[t*8+k]=target*24+local;
  }
  for(unsigned owner=0;owner<24;++owner){
   std::array<unsigned,1056> flat,group;flat.fill(0xa5a5a5a5);group.fill(0x5a5a5a5a);
   std::array<unsigned,33> offsets;offsets.fill(0xcccccccc);
   std::array<unsigned,32> cursors;cursors.fill(0xdddddddd);
   unsigned reads=0,n=0;
   assert(s::CollectDirectTasks(Words{routes.data(),unsigned(routes.size()),&reads},bs,rank,owner,
    Words{flat.data()+16,1024},1024,n));
   assert(reads==bs*8); // the production selector never rereads the full route table per expert
   s::BucketExpertTasks(Words{flat.data()+16,1024},n,Words{group.data()+16,1024},
    Words{offsets.data()+8,17},Words{cursors.data()+8,16});
   unsigned cursor=0;
   for(unsigned d=0;d<16;++d){
    assert(offsets[8+d]==cursor);
    for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
     unsigned e=routes[t*8+k];if(e!=d*24+owner || z::TwoHop(rank,d))continue;
     assert(group[16+cursor++]==t*384+e);
    }
   }
   assert(n==cursor&&offsets[8+16]==n);
   if(mode==2&&owner==7)assert(n==bs*8);
   for(unsigned i=0;i<16;++i){assert(flat[i]==0xa5a5a5a5&&flat[flat.size()-16+i]==0xa5a5a5a5);
    assert(group[i]==0x5a5a5a5a&&group[group.size()-16+i]==0x5a5a5a5a);}
   for(unsigned i=0;i<8;++i){assert(offsets[i]==0xcccccccc&&offsets[25+i]==0xcccccccc);
    assert(cursors[i]==0xdddddddd&&cursors[24+i]==0xdddddddd);}
   // Same grouping primitive is used for the token-major relay directory.
   n=0;
   for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k];
    if(e<384 && e%24==owner && z::TwoHop(rank,e/24))flat[16+n++]=t*384+e;}
   s::BucketExpertTasks(Words{flat.data()+16,1024},n,Words{group.data()+16,1024},
    Words{offsets.data()+8,17},Words{cursors.data()+8,16});
   cursor=0;
   for(unsigned d=0;d<16;++d){assert(offsets[8+d]==cursor);
    for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k];
     if(e==d*24+owner && z::TwoHop(rank,d))assert(group[16+cursor++]==t*384+e);}
   }
   assert(cursor==n&&offsets[24]==n);
  }
 }
 // A full owner bucket must reject insufficient capacity before writing past it.
 unsigned routes[8]{0,24,48,72,96,120,144,168},out[4]{0xdeadbeef,0,0,0xcafebabe},n=0;
 assert(!s::CollectDirectTasks(Words{routes,8},1,0,0,Words{out+1,2},2,n));
 assert(n==2&&out[0]==0xdeadbeef&&out[3]==0xcafebabe);
}
''')
    binary = tmp_path / 'buckets'
    subprocess.run(['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
