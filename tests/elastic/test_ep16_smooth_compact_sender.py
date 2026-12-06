"""Actual compact BF16 sender/relay; common copy/seed use CPU value models.

No CANN or hardware visibility claim. Delayed output checks UB ownership.
"""
import ast
import pytest
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
EP = ROOT / 'deep_ep/include/deep_ep/impls/ep'


def compile_run(tmp_path, name, source, profile_enabled=False):
    path = tmp_path / (name + '.cpp')
    path.write_text(source)
    binary = tmp_path / name
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing',
                    *(['-DDEEPEP_LL_REFERENCE_PROFILE=1'] if profile_enabled else []),
                    '-I', str(ROOT / 'deep_ep/include'), '-I', str(ROOT / 'tests/elastic/fixtures'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=90)


@pytest.mark.parametrize('profile_enabled', [False, True])
def test_actual_compact_bf16_sender(tmp_path, profile_enabled):
    # Reuse the deferred-copy/event fixture, execute the new production scheduler.
    tree = ast.parse((ROOT / 'tests/elastic/test_ep16_smooth_sender.py').read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == 'write_text')
    harness = call.args[0].left.left.value
    harness = '#include <set>\n' + harness
    harness += r'''namespace profile_model {uint64_t clocks=0,flushes=0,barriers=0;}
namespace AscendC {
inline uint64_t GetSystemCycle(){return ++profile_model::clocks;}
enum class MemDsbT {DDR};
template<MemDsbT>void DataSyncBarrier(){++profile_model::barriers;}
}
inline void dcci_cachelines(uint8_t*,unsigned last){assert(last==1023);++profile_model::flushes;}
'''
    harness += '\n#include <deep_ep/impls/ep/ubx_ep16/sender_profile.h>\n#include <deep_ep/impls/ep/ubx_ep16/smooth_stage_profile.h>\n'
    harness = harness.replace('unsigned quant=0,', 'unsigned slotUses[8]{},wraps=0;\nunsigned quant=0,')
    harness = harness.replace('if constexpr(E==HardEvent::MTE3_S)++model::records;', 'if constexpr(E==HardEvent::MTE3_S){++model::records;++model::slotUses[id];}')
    harness = harness.replace('allocated[int(E)][i]=false;', 'allocated[int(E)][i]=false;if constexpr(E==HardEvent::MTE3_S){model::wraps+=model::slotUses[i]>1;model::slotUses[i]=0;}')
    harness = harness.replace('ubx_ep16/smooth_plan.h', 'ubx_ep16/smooth_compact_layout.h')
    harness = harness.replace('unsigned quant=0,', 'std::map<uint64_t,unsigned> writeCounts;\nunsigned quant=0,')
    harness = harness.replace('for(auto c:output)gm[c.address]=std::vector<uint8_t>(c.p,c.p+c.n);',
                              'for(auto c:output){++writeCounts[c.address];gm[c.address]=std::vector<uint8_t>(c.p,c.p+c.n);}')
    # MTE2 events fence the prefix submitted at SetFlag, not future loads.
    harness = harness.replace('unsigned quant=0,', r'''
unsigned completed=0,loadFence[8]{},overlapped=0,initialized=0;
bool initReady=false,headerReady=false;
std::map<uint8_t*,unsigned> pendingLoads;
void Ready(uint8_t* p,unsigned n){for(auto entry:pendingLoads)assert(p+n<=entry.first||p>=entry.first+entry.second);}
void LoadTo(unsigned fence){if(fence<=completed)return;assert(fence<=completed+input.size());
 unsigned n=fence-completed;for(unsigned i=0;i<n;++i)input[i]();
 input.erase(input.begin(),input.begin()+n);completed=fence;
}
unsigned quant=0,''')
    harness = harness.replace('void Load(){for(auto& f:input)f();input.clear();}',
                              'void Load(){LoadTo(completed+input.size());}')
    harness = harness.replace('pipe.set[int(E)][id]=true;',
        'pipe.set[int(E)][id]=true;if constexpr(E==HardEvent::MTE2_MTE3)model::loadFence[id]=model::completed+model::input.size();')
    harness = harness.replace('if constexpr(E==HardEvent::MTE2_MTE3)model::Load();',
        'if constexpr(E==HardEvent::MTE2_MTE3)model::LoadTo(model::loadFence[id]);')
    harness = harness.replace('template<AscendC::HardEvent E>void Sync(){',
        'template<AscendC::HardEvent E>void Sync(){\n if constexpr(E==AscendC::HardEvent::V_MTE3)model::initReady=true;\n if constexpr(E==AscendC::HardEvent::S_MTE3)model::headerReady=true;')
    harness = harness.replace('model::input.push_back([=]{auto& b=model::gm.at(a);',
        'assert(!model::pendingLoads.count(w.p));model::pendingLoads[w.p]=n;model::input.push_back([=]{model::pendingLoads.erase(w.p);auto& b=model::gm.at(a);')
    harness = harness.replace('assert(model::input.empty());model::output.push_back',
        'model::Ready(w.p,n);assert(model::initReady&&model::headerReady);model::overlapped+=!model::input.empty();model::output.push_back')
    new = (EP / 'ubx_dispatch_ep16_smooth_compact_send.hpp').read_text()
    production = new[new.index('struct Bf16CompactSenderUb'):new.rfind('\n}')]
    compile_run(tmp_path, 'sender', harness + '\nnamespace deep_ep::ubx_dispatch_ep16 {\n' + r'''
void InitializeBf16Slots(Bytes w,unsigned slots,u::VectorEpoch& epoch){
 model::initialized=slots;model::initReady=false;
 for(unsigned s=0;s<slots;++s){auto packet=w[s*8192];AscendC::Duplicate(packet.ReinterpretCast<unsigned>(),0U,2048);
  for(unsigned f=0;f<16;++f)epoch.Copy(packet[f*512+480].ReinterpretCast<unsigned>(),8);}}
void StoreBf16Header(Bytes packet,const unsigned* h){model::headerReady=false;for(unsigned j=0;j<9;++j)packet[7680].ReinterpretCast<unsigned>().SetValue(j,h[j]);}
void ReadBf16Packet(const u::LocalSenderLaunchArgs&,unsigned token,Bytes packet){
 u::Sync<AscendC::HardEvent::S_MTE2>();unsigned rank=model::source;
 assert(!model::pendingLoads.count(packet.p));model::pendingLoads[packet.p]=8192;
 model::input.push_back([=]{model::pendingLoads.erase(packet.p);for(unsigned b=0;b<7168;++b)packet[b/480*512+b%480].SetValue(0,model::Value(rank,token,0,b));
  for(unsigned b=0;b<32;++b)packet[7616+b].SetValue(0,model::Value(rank,token,1,b));});}
''' + production + r'''
}
using namespace deep_ep::ubx_dispatch_ep16;
bool Cross(unsigned s,unsigned d){return s/4!=d/4 && (s%4)/2!=(d%4)/2;}
int main(){
for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned mode=0;mode<4;++mode)for(unsigned round=0;round<3;++round){
 model::gm.clear();model::writeCounts.clear();model::wraps=0;model::overlapped=0;unsigned epoch=round+1;
 u::smooth::CompactBf16BankLayout mem(bs,round%2);
 assert(mem.mirror==mem.recv+uint64_t(384)*bs*8192);
 assert(mem.countRecv==mem.mirror+uint64_t(bs)*8192);
 assert(mem.countRelay==mem.countRecv+8192&&mem.end==mem.countRelay+3072);
 assert(mem.end<uint64_t(round%2+1)*(4ULL<<30));
 assert(mem.Task(384*bs-1)+8192==mem.mirror);
 std::array<uint64_t,16>bases;for(unsigned r=0;r<16;++r)bases[r]=uint64_t(r+1)<<44;
 std::vector<unsigned> routes(bs*8,~0U),relayMask(4,0);
 std::map<uint64_t,std::vector<uint8_t>> expected;
 std::set<uint64_t> sourceFinal;
 for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
  if(mode==0 || (mode==1&&(k%3==0||t%3==1)))continue;
  routes[t*8+k]=mode==2?((rank+5)%16)*24+k:(t*17+k*43)%384;
 }
 // Two source ranks execute. The second also relays the first source, forcing
 // source+relay >8 slots at BS128. Only its own not-yet-forwarded mirrors remain.
 for(unsigned side=0;side<2;++side){unsigned source=rank^(side*2);std::array<unsigned,384> seen{};
  for(unsigned t=0;t<bs;++t){std::array<unsigned,9> h{};bool relay=false;
   for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k];if(e>=384)continue;
    unsigned q=seen[e]++,slot=((e%24)*16+source)*bs+q;
    h[++h[0]]=(slot<<4)|(e/24);relay|=Cross(source,e/24);
   }
   std::vector<uint8_t> packet(8192,0);
   for(unsigned b=0;b<7168;++b)packet[b/480*512+b%480]=model::Value(source,t,0,b);
   for(unsigned b=0;b<32;++b)packet[7616+b]=model::Value(source,t,1,b);
   for(unsigned j=0;j<9;++j)std::memcpy(packet.data()+7680+j*4,&h[j],4);
   for(unsigned f=0;f<16;++f)for(unsigned j=0;j<8;++j)std::memcpy(packet.data()+f*512+480+j*4,&epoch,4);
   for(unsigned k=1;k<=h[0];++k){unsigned d=h[k]&15,slot=h[k]>>4;
    uint64_t address=bases[d]+mem.recv+uint64_t(slot)*8192;
    if(side==0||!Cross(source,d)){assert(expected.emplace(address,packet).second);if(side==0)sourceFinal.insert(address);}
   }
   if(relay){assert(expected.emplace(bases[source^2]+mem.mirror+uint64_t(t)*8192,packet).second);
    if(side==0)relayMask[t/32]|=1U<<(t%32);}
  }
 }
 auto& rb=model::gm[1];rb.resize(bs*32);std::memcpy(rb.data(),routes.data(),bs*32);
 auto setup=[&](unsigned target,unsigned source,const std::vector<unsigned>& mask){
  uint64_t f=bases[target]+mem.countRecv+source*512;model::gm[f]=std::vector<uint8_t>(512);
  for(unsigned j=0;j<8;++j)std::memcpy(model::gm[f].data()+480+j*4,&epoch,4);
  model::gm[f+96]=std::vector<uint8_t>(32);std::memcpy(model::gm[f+96].data(),mask.data(),16);
 };
 setup(rank,rank^2,std::vector<unsigned>(4,0));
 auto run=[&](unsigned r){model::source=r;for(unsigned c=0;c<24;++c){
  model::vectorReuse=model::mteReuse=true;std::vector<uint8_t> ub(Bf16CompactSenderUb::bytes+64,0xa5);
  u::LocalSenderLaunchArgs a{};a.bs=bs;a.rank=r;a.recvBases=uint64_t(bases.data());a.expertIds=1;
  u::VectorEpoch ev{epoch};
  std::vector<uint64_t> records((c+1U)*640U+8U,0xa5a5a5a5a5a5a5a5ULL);
  u::smooth::StageProfile trace;trace.Init(reinterpret_cast<uint8_t*>(records.data()),r,c,bs);
  RunCompactBf16Sender(a,c,mem,{ub.data()},ev,&trace);trace.Finish();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
  auto* rec=records.data()+c*640U;assert(rec[127]==trace.kTag&&rec[96]==r&&rec[97]==c&&rec[100]==bs&&rec[106]==0);
  unsigned sources=0,direct=0,firsthop=0,relays=0,relayCalls=0;
  const auto segment=u::Ep16TokenSegment(bs,c);
  for(unsigned t=segment.first;t<segment.first+segment.count;++t){bool any=false,hop=false,relay=false;
   for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k];if(e>=384)continue;any=true;
    if(Cross(r,e/24))hop=true;else ++direct;
    if(r!=rank&&Cross(rank,e/24)){relay=true;++relayCalls;}}
   sources+=any;firsthop+=hop;relays+=relay;}
  assert(rec[32+trace.SourceTokens]==sources&&rec[32+trace.DirectCalls]==direct&&rec[32+trace.FirstHopCalls]==firsthop);
  assert(rec[32+trace.RelayTokens]==relays&&rec[32+trace.RelayCalls]==relayCalls);
  assert(rec[32+trace.SourceInputBytes]==sources*7200U&&rec[32+trace.SourceOutputBytes]==(direct+firsthop)*8192U);
  assert(rec[32+trace.RelayOutputBytes]==relayCalls*8192U&&rec[32+trace.InitSlots]==segment.count);
  for(unsigned i=trace.RouteLoaded;i<=trace.SenderDrainEnd;++i)assert(rec[105]&(1ULL<<i));
  for(unsigned i=0;i<c*640U;++i)assert(records[i]==0xa5a5a5a5a5a5a5a5ULL);
  for(unsigned i=c*640U+128U;i<records.size();++i)assert(records[i]==0xa5a5a5a5a5a5a5a5ULL);
#else
  for(auto word:records)assert(word==0xa5a5a5a5a5a5a5a5ULL);
  assert(profile_model::clocks==0&&profile_model::flushes==0&&profile_model::barriers==0);
#endif
  assert(model::output.empty()&&model::input.empty()&&model::pendingLoads.empty());
  assert(model::initialized==u::Ep16TokenSegment(bs,c).count);
  for(unsigned i=Bf16CompactSenderUb::bytes;i<ub.size();++i)assert(ub[i]==0xa5);
  for(auto& d:AscendC::pipe.allocated)for(bool x:d)assert(!x);
 }};
 run(rank);setup(rank^2,rank,relayMask);run(rank^2);
 // All 8192 bytes, including every epoch word and every untouched padding byte.
 assert(model::writeCounts.size()==expected.size());
 for(auto& item:expected){assert(model::gm.at(item.first)==item.second);assert(model::writeCounts.at(item.first)==1);}
 if(mode==2)assert(sourceFinal.size()==bs*8); // Same-rank experts occupy distinct q slots.
 if(mode==0)assert(expected.empty());
 if(bs==128&&mode==3)assert(model::wraps>0);
 if(bs>=64&&mode>=2)assert(model::overlapped>0);
}
}

''', profile_enabled=profile_enabled)
