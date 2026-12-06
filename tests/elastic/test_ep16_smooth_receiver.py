"""Execute actual Smooth 4B scale output with production prefix/task mapping.

CPU byte-copy model only; no CANN DMA or hardware tail-guard claim.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_smooth_output_and_stable_dense_mapping(tmp_path):
    fixture = (ROOT / 'tests/elastic/fixtures/ep16_zero_cpu.hpp').read_text()
    fixture = fixture.replace('uint8_t* p;uint8_t* GetPhyAddr()const{return p;}', '''uint8_t* p;uint8_t* GetPhyAddr()const{return p;}
 LocalTensor<T> operator[](unsigned i)const{return {p+i*sizeof(T)};}''')
    (tmp_path / 'cpu.hpp').write_text(fixture)
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_smooth_recv.hpp').read_text()
    output = header[header.index('struct SmoothReceiverIo'):header.index('\ntemplate<', header.index('struct SmoothReceiverIo'))]
    source = tmp_path / 'receiver.cpp'
    source.write_text(r'''
#include "cpu.hpp"
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
struct Context{uint8_t *expand_x,*dynamic_scales;};
struct ReceiverDeviceIo{AscendC::LocalTensor<uint8_t> workspace;Context* ctx;};
void CopyOutGm(uint64_t address,AscendC::LocalTensor<uint8_t> src,unsigned n){
 assert(n==3584||n==4);std::memcpy(reinterpret_cast<void*>(address),src.p,n);
}
''' + output + r'''
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned mode=0;mode<4;++mode){
  std::array<unsigned,2048> count{};
  for(unsigned s=0;s<16;++s)for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
   if(mode==0||(mode==1&&k))continue;
   unsigned expert=mode==1?23:mode==2?k:(t+k)%24;
   ++count[s*128+expert];
  }
  std::array<unsigned,384> prefix{};
  auto bytes=[](auto& v){return AscendC::LocalTensor<uint8_t>{reinterpret_cast<uint8_t*>(v.data())};};
  AscendC::MicroAPI::readStart=count.data();AscendC::MicroAPI::readWords=2048;
  u::SmallCountPrefix384(bytes(count),bytes(prefix));
  unsigned total=prefix[383],row=0;std::vector<unsigned> expected;
  for(unsigned e=0;e<24;++e)for(unsigned s=0;s<16;++s)
   for(unsigned q=0;q<count[s*128+e];++q)expected.push_back((e*16+s)*bs+q);
  assert(expected.size()==total);
  std::vector<uint8_t> hidden(total*3584+64,0xa5),scale(total*4+64,0x5a);
  std::array<uint8_t,8*4096> ub{};
  Context ctx{hidden.data()+32,scale.data()+32};SmoothReceiverIo io{{{ub.data()},&ctx}};
  for(unsigned core=0;core<32;++core){
   u::ZeroReceiverRange range(total,core);std::array<unsigned,512> tasks{};
   AscendC::MicroAPI::readStart=prefix.data();AscendC::MicroAPI::readWords=384;
   u::SmallReceiveTasks384(bytes(prefix),bytes(tasks),range.begin,range.tasks,bs);
   for(unsigned t=0;t<range.tasks;++t){unsigned slot=t%8,task=tasks[t];
    assert(row==range.begin+t&&task==expected[row]);
    auto* payload=ub.data()+slot*4096;
    for(unsigned b=0;b<3584;++b)payload[b]=uint8_t((task*7+b*3)%251);
    float d=float(task+1)*0.00390625f;std::memcpy(payload+3584,&d,4);
    // Nonzero bytes following the scale detect an accidentally wider copy.
    std::memset(payload+3588,0xcf,252);
    io.OutputDense(0,slot*4096,1,&row);++row;
   }
  }
  assert(row==total);
  for(unsigned r=0;r<total;++r){
   for(unsigned b=0;b<3584;++b)assert(hidden[32+r*3584+b]==uint8_t((expected[r]*7+b*3)%251));
   float d=float(expected[r]+1)*0.00390625f;assert(std::memcmp(scale.data()+32+r*4,&d,4)==0);
  }
  for(unsigned b=0;b<32;++b){assert(hidden[b]==0xa5&&hidden[hidden.size()-32+b]==0xa5);
   assert(scale[b]==0x5a&&scale[scale.size()-32+b]==0x5a);}
 }
}
''')
    binary = tmp_path / 'receiver'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing', '-Wall', '-Wextra', '-Werror',
                    '-I', str(tmp_path), '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
