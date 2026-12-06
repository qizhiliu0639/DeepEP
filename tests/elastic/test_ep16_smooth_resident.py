"""Actual route-1 scheduler and mapping under bounded CPU DMA models, not CANN proof."""
import ast
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
EP = ROOT / 'deep_ep/include/deep_ep/impls/ep'


def compile_run(tmp_path, name, source):
    fixture = (ROOT / 'tests/elastic/fixtures/ep16_zero_cpu.hpp').read_text()
    fixture = fixture.replace('uint8_t* GetPhyAddr()const{return p;}', r'''uint8_t* GetPhyAddr()const{return p;}
  LocalTensor operator[](unsigned i)const{return {p+i*sizeof(T)};}
  template<class U>LocalTensor<U> ReinterpretCast()const{return {p};}
  T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}
  void SetValue(unsigned i,T v)const{std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
''')
    (tmp_path / 'ep16_zero_cpu.hpp').write_text(fixture)
    path = tmp_path / (name + '.cpp')
    path.write_text(source)
    binary = tmp_path / name
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing',
                    '-I', str(ROOT / 'deep_ep/include'), '-I', str(ROOT / 'tests/elastic/fixtures'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=90)


def test_actual_dedup_sender(tmp_path):
    # Reuse the deferred-copy/event fixture, execute the new production scheduler.
    tree = ast.parse((ROOT / 'tests/elastic/test_ep16_smooth_sender.py').read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == 'write_text')
    harness = call.args[0].left.left.value
    harness = harness.replace('ubx_ep16/smooth_plan.h', 'ubx_ep16/smooth_bf16_wire.h')
    harness = harness.replace('unsigned quant=0,', 'std::map<uint64_t,unsigned> writeCounts;\nunsigned quant=0,')
    harness = harness.replace('for(auto c:output)gm[c.address]=std::vector<uint8_t>(c.p,c.p+c.n);',
                              'for(auto c:output){++writeCounts[c.address];gm[c.address]=std::vector<uint8_t>(c.p,c.p+c.n);}')
    old = (EP / 'ubx_dispatch_ep16_smooth_send.hpp').read_text()
    io = old[old.index('struct SmoothSenderIo'):old.index('// 896 quantized')]
    new = (EP / 'ubx_dispatch_ep16_smooth_dedup_send.hpp').read_text()
    production = new[new.index('struct Bf16DedupSenderUb'):new.rfind('\n}')]
    compile_run(tmp_path, 'sender', harness + '\nnamespace deep_ep::ubx_dispatch_ep16 {\n' + io + r'''
void InitializeBf16Slots(Bytes w,unsigned slots,u::VectorEpoch& epoch){
 for(unsigned s=0;s<slots;++s){auto packet=w[s*8192];AscendC::Duplicate(packet.ReinterpretCast<unsigned>(),0U,2048);
  for(unsigned f=0;f<16;++f)epoch.Copy(packet[f*512+480].ReinterpretCast<unsigned>(),8);}}
void StoreBf16Header(Bytes packet,const unsigned* h){for(unsigned j=0;j<9;++j)packet[7680].ReinterpretCast<unsigned>().SetValue(j,h[j]);}
void ReadBf16Packet(const u::LocalSenderLaunchArgs&,unsigned token,Bytes packet){
 u::Sync<AscendC::HardEvent::S_MTE2>();unsigned rank=model::source;
 model::input.push_back([=]{for(unsigned b=0;b<7168;++b)packet[b/480*512+b%480].SetValue(0,model::Value(rank,token,0,b));
  for(unsigned b=0;b<32;++b)packet[7616+b].SetValue(0,model::Value(rank,token,1,b));});}
''' + production + r'''
}
using namespace deep_ep::ubx_dispatch_ep16;
int main(){
for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned mode=0;mode<4;++mode)for(unsigned round=0;round<3;++round){
 model::gm.clear();model::writeCounts.clear();model::source=rank;unsigned epoch=round+1;u::smooth::Bf16BankLayout mem(bs,round%2,true);
 std::array<uint64_t,16>bases;for(unsigned r=0;r<16;++r)bases[r]=uint64_t(r+1)<<44;
 std::vector<unsigned> routes(bs*8,~0U);std::map<uint64_t,std::pair<unsigned,unsigned>> expected;
 std::vector<unsigned> relayMask(4,0);std::array<unsigned,384> seen{};
 std::map<unsigned,std::array<unsigned,9>> headers;
 for(unsigned t=0;t<bs;++t){unsigned n=0;std::array<unsigned,9> h{};
  for(unsigned k=0;k<8;++k){if(mode==0 || (mode==1&&k%3==0))continue;
   unsigned e=mode==2?((rank+5)%16)*24+k:(t*17+k*43)%384;routes[t*8+k]=e;
   h[++n]=u::zero::Descriptor(bs,e/24,e%24,rank,seen[e]++);
   expected[bases[e/24]+mem.TokenSlot(rank,t)]={t,e/24};
   if(u::zero::TwoHop(rank,e/24))relayMask[t/32]|=1U<<(t%32);
  }h[0]=n;headers[t]=h;
 }
 auto& rb=model::gm[1];rb.resize(bs*32);std::memcpy(rb.data(),routes.data(),bs*32);
 auto setup=[&](unsigned target,unsigned source,const std::vector<unsigned>& mask){
  uint64_t f=bases[target]+mem.countRecv+source*512;model::gm[f]=std::vector<uint8_t>(512);
  for(unsigned j=0;j<8;++j)std::memcpy(model::gm[f].data()+480+j*4,&epoch,4);
  model::gm[f+96]=std::vector<uint8_t>(32);std::memcpy(model::gm[f+96].data(),mask.data(),16);
 };
 setup(rank,rank^2,std::vector<unsigned>(4,0));
 auto run=[&](unsigned r){for(unsigned c=0;c<24;++c){
  model::vectorReuse=model::mteReuse=true;std::vector<uint8_t> ub(Bf16DedupSenderUb::bytes+32,0xa5);
  u::LocalSenderLaunchArgs a{};a.bs=bs;a.rank=r;a.recvBases=uint64_t(bases.data());a.expertIds=1;
  u::VectorEpoch ev{epoch};RunBf16DedupSender(a,c,mem,{ub.data()},ev);
  assert(model::output.empty()&&model::input.empty());for(unsigned i=Bf16DedupSenderUb::bytes;i<ub.size();++i)assert(ub[i]==0xa5);
  for(auto& d:AscendC::pipe.allocated)for(bool x:d)assert(!x);
 }};
 run(rank);setup(rank^2,rank,relayMask);run(rank^2); // local source plus incoming relay wraps 8 slots
 for(auto& item:expected){auto& p=model::gm.at(item.first);unsigned t=item.second.first;assert(p.size()==8192);assert(model::writeCounts[item.first]==1);
  for(unsigned b=0;b<7168;++b)assert(p[b/480*512+b%480]==model::Value(rank,t,0,b));
  for(unsigned b=0;b<32;++b)assert(p[7616+b]==model::Value(rank,t,1,b));
  for(unsigned j=0;j<9;++j){unsigned v;std::memcpy(&v,p.data()+7680+j*4,4);assert(v==headers[t][j]);}
  for(unsigned f=0;f<16;++f)for(unsigned j=0;j<8;++j){unsigned v;std::memcpy(&v,p.data()+f*512+480+j*4,4);assert(v==epoch);}
 }
}
}
''')


def test_actual_resident_mapping_and_vector_tasks(tmp_path):
    compile_run(tmp_path, 'mapping', r'''
#include "ep16_zero_cpu.hpp"
#include <deep_ep/impls/ep/ubx_ep16/smooth_resident_plan.h>
int main(){
for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned mode=0;mode<4;++mode){
 std::array<unsigned,2048> snapshot{};std::array<std::array<unsigned,9>,2048> headers{};
 std::vector<unsigned> oracle;std::array<unsigned,384> counts{};
 for(unsigned s=0;s<16;++s)for(unsigned t=0;t<bs;++t){auto& h=headers[s*bs+t];
  for(unsigned k=0;k<8;++k){if(mode==0||(mode==1&&k%3==0))continue;
   unsigned e=mode==3?k:(t*7+k)%24,index=e*16+s;
   h[++h[0]]=u::zero::Descriptor(bs,rank,e,s,counts[index]++);++snapshot[s*128+e];
  }
 }
 auto tensor=[](auto& a){return AscendC::LocalTensor<uint8_t>{reinterpret_cast<uint8_t*>(a.data())};};
 std::array<unsigned,384> prefix{};
 AscendC::MicroAPI::readStart=snapshot.data();AscendC::MicroAPI::readWords=snapshot.size();
 u::SmallCountPrefix384(tensor(snapshot),tensor(prefix));
 for(unsigned e=0;e<24;++e)for(unsigned s=0;s<16;++s)for(unsigned t=0;t<bs;++t){auto& h=headers[s*bs+t];
  for(unsigned k=0;k<h[0];++k)if((h[k+1]>>4)/bs==e*16+s)oracle.push_back(s*bs+t);}
 assert(prefix[383]==oracle.size());unsigned smoothLoads=0;
 for(unsigned receiver=0;receiver<32;++receiver){
  u::ZeroReceiverRange range(oracle.size(),receiver);std::array<unsigned,528> mapped; mapped.fill(~0U);
  std::array<unsigned,528> tasks;tasks.fill(0xfeedface);
  AscendC::MicroAPI::readStart=prefix.data();AscendC::MicroAPI::readWords=prefix.size();
  u::SmallReceiveTasks384(tensor(prefix),tensor(tasks),range.begin,range.tasks,bs);
  auto p=tensor(prefix).ReinterpretCast<unsigned>(),m=tensor(mapped).ReinterpretCast<unsigned>();
  for(unsigned s=0;s<16;++s)for(unsigned t=0;t<bs;++t){auto& h=headers[s*bs+t];if(!h[0])continue;
   assert(u::smooth::MapResidentHeader(p,m,tensor(h).ReinterpretCast<unsigned>(),bs,rank,s,t,range.begin,range.tasks));}
  unsigned resident=~0U;
  for(unsigned i=0;i<range.tasks;++i){assert(mapped[i]==oracle[range.begin+i]);unsigned e=tasks[i]/(bs*16);
   if(e!=resident){++smoothLoads;resident=e;}}
  for(unsigned i=range.tasks;i<528;++i)assert(mapped[i]==~0U&&tasks[i]==0xfeedface);
  if(range.tasks){unsigned identity=mapped[0];auto h=headers[identity];
   assert(!u::smooth::MapResidentHeader(p,m,tensor(h).ReinterpretCast<unsigned>(),bs,rank,identity/bs,identity%bs,range.begin,range.tasks));
   h[0]=9;assert(!u::smooth::MapResidentHeader(p,m,tensor(h).ReinterpretCast<unsigned>(),bs,rank,identity/bs,identity%bs,range.begin,range.tasks));}
 }
 assert(smoothLoads<=55);
}
}
''')


def test_actual_resident_receiver_content_and_guards(tmp_path):
    production = (EP / 'ubx_dispatch_ep16_smooth_resident_recv.hpp').read_text()
    production = production[production.index('namespace deep_ep::ubx_dispatch_ep16 {'):]
    # Wrappers set the bounds checker for the actual vector arithmetic helper.
    production = production.replace('u::SmallCountPrefix384(', 'ModelPrefix(').replace('u::SmallReceiveTasks384(', 'ModelTasks(')
    compile_run(tmp_path, 'receiver', r'''
#include "ep16_zero_cpu.hpp"
#include <deep_ep/impls/ep/ubx_ep16/smooth_resident_plan.h>
#include <map>
#include <stdexcept>
#define EP_DEVICE_ASSERT(x) do{if(!(x))throw std::runtime_error("device assertion");}while(0)
namespace model {
std::map<uint64_t,std::vector<uint8_t>> gm;
struct Copy{uint64_t a;uint8_t* p;unsigned n;};std::vector<Copy> writes;
unsigned source,token,expert,loads=0,released=0,epoch=1;
uint8_t* Address(uint64_t a,unsigned n){auto it=gm.upper_bound(a);assert(it!=gm.begin());--it;assert(a-it->first+n<=it->second.size());return it->second.data()+(a-it->first);}
void Flush(){for(auto c:writes)std::memcpy(Address(c.a,c.n),c.p,c.n);writes.clear();}
uint8_t Value(unsigned s,unsigned t,unsigned e,unsigned b){return (s*13+t*7+e*3+b)%251;}
}
namespace AscendC {enum class HardEvent {V_S,V_MTE2,MTE2_V,V_MTE3,S_MTE3,MTE3_S,S_V};}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch{void ReleaseInput(){++model::released;}};
template<AscendC::HardEvent E>void Sync(){if constexpr(E==AscendC::HardEvent::MTE3_S)model::Flush();}
namespace smooth {
void PrepareToken(AscendC::LocalTensor<uint8_t> raw,AscendC::LocalTensor<uint8_t>,unsigned n){assert(n==3584);auto h=raw.ReinterpretCast<unsigned>();model::source=h.GetValue(0);model::token=h.GetValue(1);}
float Quantize(AscendC::LocalTensor<uint8_t> out,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t> coeff,
 AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,unsigned n){
 assert(model::writes.empty());model::expert=coeff.ReinterpretCast<unsigned>().GetValue(0);
 for(unsigned b=0;b<n;++b)out.SetValue(b,model::Value(model::source,model::token,model::expert,b));
 return float(1+model::source*10000+model::token*400+model::expert);
}
}}
namespace deep_ep::ubx_dispatch_ep16 {
using Bytes=AscendC::LocalTensor<uint8_t>;
struct View{unsigned rank;uint64_t local_ptr(){return 1ULL<<40;}};
struct DispatchContext{View view;uint64_t input_scales,send_counts,expert_token_nums,expand_x,dynamic_scales;};
void ReadGm(uint64_t a,Bytes w,unsigned n){std::memcpy(w.p,model::Address(a,n),n);if(n==14336)++model::loads;}
void CopyOutGm(uint64_t a,Bytes w,unsigned n){model::writes.push_back({a,w.p,n});}
void WriteGm(uint64_t a,Bytes w,unsigned n){CopyOutGm(a,w,n);model::Flush();}
void WaitZeroCounts(uint64_t a,Bytes w,Bytes,u::VectorEpoch&){ReadGm(a,w,8192);}
void WaitLocalRoute(uint64_t a,unsigned n,Bytes,u::VectorEpoch&){assert(n==16);auto p=model::Address(a,8192);
 for(unsigned f=0;f<16;++f)for(unsigned j=0;j<8;++j){unsigned e;std::memcpy(&e,p+f*512+480+j*4,4);EP_DEVICE_ASSERT(e==model::epoch);}}
void ReadBf16Compact(uint64_t a,Bytes w){auto p=model::Address(a,8192);for(unsigned f=0;f<16;++f)std::memcpy(w.p+f*480,p+f*512,480);}
void ModelPrefix(Bytes snapshot,Bytes prefix){AscendC::MicroAPI::readStart=reinterpret_cast<unsigned*>(snapshot.p);AscendC::MicroAPI::readWords=2048;u::SmallCountPrefix384(snapshot,prefix);}
void ModelTasks(Bytes prefix,Bytes out,unsigned begin,unsigned tasks,unsigned bs){AscendC::MicroAPI::readStart=reinterpret_cast<unsigned*>(prefix.p);AscendC::MicroAPI::readWords=384;u::SmallReceiveTasks384(prefix,out,begin,tasks,bs);}
}
''' + production + r'''
using namespace deep_ep::ubx_dispatch_ep16;
int main(){
for(unsigned bs:{32U,64U,128U})for(unsigned rank:{0U,7U,15U})for(unsigned mode=0;mode<3;++mode){
 model::gm.clear();model::loads=model::released=0;model::epoch=mode+1;
 u::smooth::Bf16BankLayout mem(bs,mode%2,true);uint64_t local=1ULL<<40;
 auto& counts=model::gm[local+mem.countRecv];counts.assign(8192,0);
 std::array<unsigned,384> seen{};std::vector<std::array<unsigned,3>> oracle;
 auto set=[](uint8_t* p,unsigned i,unsigned v){std::memcpy(p+i*4,&v,4);};
 for(unsigned s=0;s<16;++s)for(unsigned t=0;t<bs;++t){if(!mode)continue;
  auto& packet=model::gm[local+mem.TokenSlot(s,t)];packet.assign(8192,0);
  set(packet.data(),0,s);set(packet.data(),1,t);set(packet.data()+7680,0,8);
  for(unsigned k=0;k<8;++k){unsigned e=mode==1?k:(t*7+k)%24,index=e*16+s,q=seen[index]++;
   set(packet.data()+7680,k+1,u::zero::Descriptor(bs,rank,e,s,q));
   set(counts.data()+s*512,e,seen[index]);}
  unsigned mask;std::memcpy(&mask,counts.data()+s*512+128+t/32*4,4);mask|=1U<<(t%32);set(counts.data()+s*512+128,t/32,mask);
  for(unsigned f=0;f<16;++f)for(unsigned j=0;j<8;++j)set(packet.data()+f*512+480,j,model::epoch);
 }
 for(unsigned e=0;e<24;++e)for(unsigned s=0;s<16;++s)for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<(mode?8U:0U);++k)
  if((mode==1?k:(t*7+k)%24)==e)oracle.push_back({s,t,rank*24+e});
 auto& coeff=model::gm[1000000];coeff.resize(384*14336);for(unsigned e=0;e<384;++e)set(coeff.data()+e*14336,0,e);
 const unsigned total=oracle.size();model::gm[10000000].assign(total*3584+64,0xa5);model::gm[100000000].assign(total*4+64,0xa5);
 model::gm[200000000].assign(1600,0xa5);model::gm[300000000].assign(256,0xa5);
 DispatchContext ctx{{rank},1000000,200000032,300000032,10000032,100000032};
 for(unsigned core=24;core<56;++core){std::vector<uint8_t> ub(SmoothResidentUb::bytes+32,0xa5);u::VectorEpoch epoch;
  RunSmoothResidentReceiver(ctx,core,mem,{ub.data()},epoch);
  assert(model::writes.empty());for(unsigned i=SmoothResidentUb::bytes;i<ub.size();++i)assert(ub[i]==0xa5);
 }
 assert(model::released==32&&model::loads<=55);
 for(unsigned i=0;i<total;++i){auto task=oracle[i];auto p=model::Address(ctx.expand_x+i*3584,3584);
  for(unsigned b=0;b<3584;++b)assert(p[b]==model::Value(task[0],task[1],task[2],b));
  float scale;std::memcpy(&scale,model::Address(ctx.dynamic_scales+i*4,4),4);assert(scale==float(1+task[0]*10000+task[1]*400+task[2]));}
 for(auto key:{10000000ULL,100000000ULL,200000000ULL,300000000ULL}){auto& out=model::gm[key];for(unsigned i=0;i<32;++i)assert(out[i]==0xa5&&out[out.size()-1-i]==0xa5);}
 // A wrong word in any fragment is rejected before quantization/publication.
 if(total){auto& packet=model::gm[local+mem.TokenSlot(0,0)];set(packet.data()+15*512+480,7,0);
  std::vector<uint8_t> ub(SmoothResidentUb::bytes);u::VectorEpoch epoch;bool failed=false;
  try{RunSmoothResidentReceiver(ctx,24,mem,{ub.data()},epoch);}catch(const std::runtime_error&){failed=true;}assert(failed);
  set(packet.data()+15*512+480,7,model::epoch);
  unsigned bits;std::memcpy(&bits,counts.data()+128,4);set(counts.data()+128,0,bits&~1U);
  failed=false;try{RunSmoothResidentReceiver(ctx,24,mem,{ub.data()},epoch);}catch(const std::runtime_error&){failed=true;}assert(failed);
 }
}
}
''')


def test_resident_and_compact_profiler_aliases_do_not_mix(tmp_path):
    import importlib.util
    import pytest
    path = ROOT / 'tests/elastic/test_ep_low_latency.py'
    spec = importlib.util.spec_from_file_location('resident_st', path)
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    csv = tmp_path / 'kernel_details.csv'
    for entry in ('dispatch_smooth_resident_jit', 'dispatch_smooth_compact_jit'):
        csv.write_text(f'Name,Duration(us),Start Time(us)\n{entry},8.5,100\n'
                       f'{entry}_sk0,999,110\n')
        assert st.kernel_durations(tmp_path, st.DISPATCH_LOGICAL_NAME, 1) == [8.5]
        with csv.open('a') as stream:
            stream.write('dispatch_smooth_jit,9,130\n')
        with pytest.raises(ValueError, match='Mixed dispatch profiler entries'):
            st.kernel_durations(tmp_path, st.DISPATCH_LOGICAL_NAME, 2)


def test_actual_compact_jit_entry_rewrite(tmp_path):
    text = (ROOT / 'csrc/kernels/ep/dispatch_smooth.hpp').read_text()
    block = text[text.index('    if (!sharedSmooth) {'):text.index('    deep_jit::ascend::CompilerOptions options;')]
    compile_run(tmp_path, 'jit_selection', '#include <string>\n#include <cassert>\nint main(){\n'
                'for(bool sharedSmooth:{false,true}){\n'
                'std::string source="ubx_dispatch_ep16_smooth.hpp dispatch_smooth_body dispatch_smooth_jit '
                'dispatch_smooth_jit_sk0 dispatch_smooth_jit_sk1 dispatch_smooth_jit_sk2 dispatch_smooth_jit_sk3";\n'
                + block + r'''
 if(sharedSmooth){assert(source.find("compact")==std::string::npos);}
 else {assert(source.find("ubx_dispatch_ep16_smooth_compact.hpp")!=std::string::npos);
  assert(source.find("dispatch_smooth_compact_body")!=std::string::npos);
  assert(source.find("dispatch_smooth_jit")==std::string::npos);
  for(unsigned i=0;i<4;++i)assert(source.find("dispatch_smooth_compact_jit_sk"+std::to_string(i))!=std::string::npos);}
}}
''')
