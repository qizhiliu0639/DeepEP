"""Private large-BS Dispatch receiver contracts; actual arithmetic, no SDK proof."""
from pathlib import Path
import ast
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def compile_run(tmp_path,code,maximum):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    source=tmp_path/'receiver.cpp';binary=tmp_path/'receiver'
    source.write_text(code)
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-fno-strict-aliasing',
        f'-DDEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS={maximum}',
        '-I',str(ROOT/'tests/elastic/fixtures'),'-I',str(ROOT/'deep_ep/include'),str(source),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True,timeout=30)


@pytest.mark.parametrize('maximum',[128,512])
def test_actual_large_layout_prefix_task_and_payload_loop(tmp_path,maximum):
    compile_run(tmp_path,r'''
#include "ep16_zero_cpu.hpp"
using L=u::ZeroReceiverUbLayout;
int main(){
 static_assert(L::prefix==32768 && L::taskSlots==34304);
 static_assert(L::maxTasks==4*DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS);
 static_assert(L::rowMeta+L::maxTasks*32==L::ownerSnapshot);
 static_assert(L::ownerSnapshot+256<=L::bytes && L::bytes<=192*1024);
 if constexpr(L::maxBs==128){assert(L::pending==36352&&L::nextPending==38400&&L::flags==40448&&L::mask==42496&&L::flagWords==42560&&L::flagMask==42816&&L::control==43520&&L::totals==44544&&L::rowMeta==45056&&L::ownerSnapshot==61440&&L::bytes==65536);}
 else {assert(L::maxBs==512&&L::maxTasks==2048&&L::rowMeta==63488&&L::ownerSnapshot==129024&&L::bytes==131072);}
 for(unsigned bs:{32U,64U,128U,256U,512U}){
  if(bs>L::maxBs)continue;
  for(unsigned mode=0;mode<3;++mode){
   std::array<unsigned,2048> snapshot{};std::vector<unsigned> expected;
   for(unsigned e=0;e<24;++e)for(unsigned s=0;s<16;++s){
    unsigned n=mode==0?0:mode==1?(e<8?bs:0):((e*17+s*7)%41);
    if(n>bs)n=bs;
    snapshot[s*128+e]=n;
    for(unsigned q=0;q<n;++q)expected.push_back((e*16+s)*bs+q);
   }
   std::array<unsigned,400>prefix;prefix.fill(0xa5a5a5a5);
   auto tensor=[](auto*p){return AscendC::LocalTensor<uint8_t>{reinterpret_cast<uint8_t*>(p)};};
   AscendC::MicroAPI::readStart=snapshot.data();AscendC::MicroAPI::readWords=snapshot.size();
   u::SmallCountPrefix384(tensor(snapshot.data()),tensor(prefix.data()));
   unsigned total=0;for(unsigned e=0;e<24;++e)for(unsigned s=0;s<16;++s){total+=snapshot[s*128+e];assert(prefix[e*16+s]==total);}
   assert(total==expected.size());for(unsigned i=384;i<400;++i)assert(prefix[i]==0xa5a5a5a5);
   unsigned coverage=0;
   for(unsigned core=0;core<32;++core){
    u::ZeroReceiverRange range(total,core);assert(range.begin==coverage&&range.tasks<=L::maxTasks);coverage+=range.tasks;
    std::vector<unsigned>tasks(L::maxTasks+32,0xdeadbeef);
    AscendC::MicroAPI::readStart=prefix.data();AscendC::MicroAPI::readWords=384;
    u::SmallReceiveTasks384(tensor(prefix.data()),tensor(tasks.data()+16),range.begin,range.tasks,bs);
    for(unsigned i=0;i<range.tasks;++i)assert(tasks[16+i]==expected[range.begin+i]);
    for(unsigned i=0;i<16;++i)assert(tasks[i]==0xdeadbeef);
    for(unsigned i=16+range.tasks;i<tasks.size();++i)assert(tasks[i]==0xdeadbeef);
    Payload io(tasks.data()+16,range.tasks,range.begin);u::CopyZeroReceiverPayloads(io,range.begin,range.tasks);io.Finish();
    assert(io.loads==range.tasks&&io.records==range.tasks);
    for(unsigned i=0;i<range.tasks;++i)assert(io.out[i+32]==expected[range.begin+i]);
   }
   assert(coverage==total);
  }
 }
}
''',maximum)


def test_actual_large_pair_sideband_read_keeps_count_snapshot_and_guards(tmp_path):
    text=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_recv.hpp').read_text()
    start=text.index('            const uint32_t paired=',text.index('    if(core==24U)'))
    fragment=text[start:text.index('\n        }',start)]
    compile_run(tmp_path,r'''
#include "ep16_zero_cpu.hpp"
namespace deep_ep::ubx_ep16 {constexpr unsigned kRelayPairedRankBit=2;}
namespace AscendC {template<class T>struct ByteTensor{
 uint8_t*p;ByteTensor operator[](unsigned i)const{return {p+i};}
};}
unsigned reads=0,writes=0;
void ReadGm(uint64_t a,AscendC::ByteTensor<uint8_t>d,unsigned n){++reads;std::memcpy(d.p,reinterpret_cast<void*>(a),n);}
void WriteGm(uint64_t a,AscendC::ByteTensor<uint8_t>s,unsigned n){++writes;std::memcpy(reinterpret_cast<void*>(a),s.p,n);}
void Copy(unsigned rank,unsigned bs,uint8_t*gm,uint8_t*ub,uint8_t*out){
 using L=u::ZeroReceiverUbLayout;
 struct Mem{unsigned bs;uint64_t PairMask(unsigned s)const{return 32768+s*512;}}mem{bs};
 struct View{unsigned rank;uint8_t*base;uint8_t*local_ptr()const{return base;}};
 struct {View view;uint8_t*ubx_pair_plan;}ctx{{rank,gm},out};
 AscendC::ByteTensor<uint8_t>w{ub};
''' +fragment+r'''
}
int main(){
 for(unsigned bs:{32U,64U,128U,256U,512U})for(unsigned rank=0;rank<16;++rank){
  std::vector<uint8_t>gm(32768+16*512),ub(u::ZeroReceiverUbLayout::bytes,0xa5),out(bs+64,0xc5);
  for(unsigned source=0;source<16;++source)for(unsigned t=0;t<512;++t)gm[32768+source*512+t]=uint8_t(source*17+t*13);
  Copy(rank,bs,gm.data(),ub.data(),out.data()+32);
  for(unsigned t=0;t<bs;++t)assert(out[32+t]==uint8_t((rank^2)*17+t*13));
  for(unsigned t=0;t<32;++t)assert(out[t]==0xc5&&out[32+bs+t]==0xc5);
  // The16 Count frames and prefix remain unchanged; only deadcontrol scratchisused.
  for(unsigned t=0;t<u::ZeroReceiverUbLayout::bytes;++t)if(t<u::ZeroReceiverUbLayout::control||t>=u::ZeroReceiverUbLayout::control+bs)assert(ub[t]==0xa5);
 }
 assert(reads==80&&writes==80);
}
''',512)


def test_actual_decode_large_tokens_and_last_owned_metadata_rows(tmp_path):
    # Reuse the maintained actual-method/delayed-owner-DMA fixture, widening
    # only its workload and compile target. Production methods/layout are read
    # afresh; no copied implementation is used as an oracle.
    fixture=ROOT/'tests/elastic/test_ep16_group4_fast_metadata.py'
    source=fixture.read_text()
    source=source.replace('captured(128*32,0xA5)','captured(2048*32,0xA5)')
    source=source.replace('localRank,bs=128,beginRow=0','localRank,bs=512,beginRow=0')
    source=source.replace('63U,64U,127U','63U,64U,127U,255U,256U,511U')
    source=source.replace('slot=k%8,row=k','slot=k%8,row=2040+k')
    source=source.replace('local,128,0,captured.data()','local,512,0,captured.data()')
    source=source.replace('le*16+source)*128','le*16+source)*512')
    source=source.replace("cmd=[compiler,", "cmd=[compiler,'-DDEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS=512',")
    namespace={'__file__':str(fixture)}
    exec(compile(source,str(fixture),'exec'),namespace)
    namespace['test_actual_receiver_decode_owner_weights_before_slot_reuse'](tmp_path,1)
