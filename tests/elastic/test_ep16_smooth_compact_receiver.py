"""Actual compact receiver/probe/output scheduler with receipt-bounded delayed DMA.

CPU arithmetic stubs establish scheduling and storage, not CANN execution.
"""
from pathlib import Path
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('profile_enabled', [False, True])
def test_actual_compact_receiver_delayed_outputs(tmp_path, profile_enabled):
    fixture = (ROOT / 'tests/elastic/fixtures/ep16_zero_cpu.hpp').read_text()
    fixture = fixture.replace('uint8_t* GetPhyAddr()const{return p;}', r'''uint8_t* GetPhyAddr()const{return p;}
  LocalTensor operator[](unsigned i)const{return {p+i*sizeof(T)};}
  template<class U>LocalTensor<U> ReinterpretCast()const{return {p};}
  T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}
  void SetValue(unsigned i,T v)const{model::Safe(p+i*sizeof(T),sizeof(T));std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
''').replace('enum class CMPMODE {LT,GE}', 'enum class CMPMODE {LT,GE,EQ}')
    (tmp_path / 'compact_cpu.hpp').write_text(fixture)
    path = ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_smooth_compact_recv.hpp'
    production = path.read_text().split('namespace deep_ep::ubx_dispatch_ep16 {', 1)[1]
    production = 'namespace deep_ep::ubx_dispatch_ep16 {\n' + production
    production = production.replace('u::SmallCountPrefix384(', 'ModelPrefix(').replace('u::SmallReceiveTasks384(', 'ModelTasks(')
    source = tmp_path / 'receiver.cpp'
    source.write_text(r'''
#include <cstdint>
namespace model {void Safe(uint8_t*,unsigned);}
#include "compact_cpu.hpp"
#include <deep_ep/impls/ep/ubx_ep16/smooth_compact_layout.h>
namespace profile_model {uint64_t clocks=0,flushes=0,barriers=0;}
namespace AscendC {
inline uint64_t GetSystemCycle(){return ++profile_model::clocks;}
enum class MemDsbT {DDR};
template<MemDsbT>void DataSyncBarrier(){++profile_model::barriers;}
}
inline void dcci_cachelines(uint8_t*,unsigned last){assert(last==1023);++profile_model::flushes;}

#include <deep_ep/impls/ep/ubx_ep16/sender_profile.h>
#include <deep_ep/impls/ep/ubx_ep16/smooth_stage_profile.h>
#include <deep_ep/impls/ep/ubx_ep16/compact_receiver_engine.h>
#include <map>
#include <deque>
#include <stdexcept>
#define EP_DEVICE_ASSERT(x) assert(x)
#define __gm__
namespace model {
std::map<uint64_t,std::vector<uint8_t>> gm;
struct Copy{uint64_t seq,address;uint8_t* p;unsigned bytes;};std::deque<Copy> output;
uint64_t sequence=0,finished=0;unsigned source,token,expert,loads=0,released=0,quant=0,maxPending=0;
unsigned epoch=1,delayMode=0;bool queuedAfterReceiptWait=false;
std::map<uint64_t,unsigned> visits,writes;
uint8_t* Address(uint64_t a,unsigned n){auto it=gm.upper_bound(a);assert(it!=gm.begin());--it;assert(a-it->first+n<=it->second.size());return it->second.data()+a-it->first;}
void Safe(uint8_t* p,unsigned n){for(auto c:output)assert(p+n<=c.p || p>=c.p+c.bytes);}
void FlushThrough(uint64_t end){while(!output.empty()&&output.front().seq<=end){auto c=output.front();output.pop_front();std::memcpy(Address(c.address,c.bytes),c.p,c.bytes);++writes[c.address];finished=c.seq;}}
uint8_t Value(unsigned s,unsigned t,unsigned e,unsigned b){return (s*13+t*7+e*3+b)%251;}
void Reset(){assert(output.empty());gm.clear();visits.clear();writes.clear();loads=released=quant=maxPending=0;queuedAfterReceiptWait=false;}
}
namespace AscendC {
enum class HardEvent{V_S,V_MTE2,S_MTE2,MTE2_V,V_MTE3,S_MTE3,MTE3_S,S_V};
enum class RoundMode{CAST_NONE};
struct TPipe{bool allocated[8]{},set[8]{};uint64_t end[8]{};
 template<HardEvent E>int AllocEventID(){static_assert(E==HardEvent::MTE3_S);for(unsigned i=0;i<8;++i)if(!allocated[i]){allocated[i]=true;return i;}assert(false);return -1;}
 template<HardEvent E>void ReleaseEventID(int id){assert(allocated[id]&&!set[id]);allocated[id]=false;}};
TPipe pipe;
template<HardEvent E>void SetFlag(int id){static_assert(E==HardEvent::MTE3_S);assert(pipe.allocated[id]&&!pipe.set[id]);pipe.set[id]=true;pipe.end[id]=model::sequence;
 unsigned n=0;for(bool s:pipe.set)n+=s;model::maxPending=std::max(model::maxPending,n);}
template<HardEvent E>void WaitFlag(int id){static_assert(E==HardEvent::MTE3_S);assert(pipe.allocated[id]&&pipe.set[id]);
 model::FlushThrough(pipe.end[id]);pipe.set[id]=false;if(!model::output.empty())model::queuedAfterReceiptWait=true;}
template<class T>struct GlobalTensor{uint64_t address;unsigned n;
 void SetGlobalBuffer(T* p,unsigned count){address=uint64_t(p);n=count;}};
struct DataCopyExtParams{unsigned blocks,bytes,srcStride,dstStride,reserved;};
template<class T>struct DataCopyPadExtParams{bool enabled;unsigned left,right;T value;};
void DataCopyPad(LocalTensor<uint8_t> dst,GlobalTensor<uint8_t> src,DataCopyExtParams p,DataCopyPadExtParams<uint8_t> pad){
 assert(!pad.enabled && p.blocks==16 && p.bytes==32 && p.srcStride==480 && p.dstStride==0);
 assert((p.blocks-1)*(p.bytes+p.srcStride)+p.bytes<=src.n);
 model::Safe(dst.p,512);for(unsigned f=0;f<16;++f)std::memcpy(dst.p+f*32,model::Address(src.address+f*512,32),32);
 const unsigned visit=++model::visits[src.address];
 if(model::delayMode && visit<=((src.address/8192)%3)){unsigned bad=0;std::memcpy(dst.p+508,&bad,4);}
}
void Cast(LocalTensor<unsigned> dst,LocalTensor<uint8_t> src,RoundMode,unsigned n){for(unsigned i=0;i<n;++i)dst.SetValue(i,src.GetValue(i));}
void Compares(LocalTensor<uint8_t> dst,LocalTensor<unsigned> src,unsigned value,CMPMODE mode,unsigned n){
 assert(mode==CMPMODE::EQ);for(unsigned i=0;i<(n+7)/8;++i){uint8_t bits=0;for(unsigned j=0;j<8&&i*8+j<n;++j)if(src.GetValue(i*8+j)==value)bits|=1U<<j;dst.SetValue(i,bits);}}
}
AscendC::TPipe* GetTPipePtr(){return &AscendC::pipe;}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch{void ReleaseInput(){++model::released;}};
template<AscendC::HardEvent E>void Sync(){static_assert(E!=AscendC::HardEvent::MTE3_S,"No per-token global output drain");}
namespace receiver_plan {void Barrier(){}}
void MatchEpoch(AscendC::LocalTensor<uint8_t> mask,AscendC::LocalTensor<unsigned> flags,unsigned count,unsigned,VectorEpoch*){
 assert(count<=1024&&count%128==0);for(unsigned i=0;i<count/8;++i){uint8_t bits=0;for(unsigned j=0;j<8;++j)if(flags.GetValue(i*8+j)==model::epoch)bits|=1U<<j;mask.SetValue(i,bits);}}
namespace smooth {
void PrepareToken(AscendC::LocalTensor<uint8_t> raw,AscendC::LocalTensor<uint8_t>,unsigned n){assert(n==3584);model::source=raw.ReinterpretCast<unsigned>().GetValue(0);model::token=raw.ReinterpretCast<unsigned>().GetValue(1);}
float Quantize(AscendC::LocalTensor<uint8_t> out,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t> coeff,
 AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t> reduce,unsigned n){
 ++model::quant;model::expert=coeff.ReinterpretCast<unsigned>().GetValue(0);
 // This overwrites reduction scratch while older scale DMA is still pending.
 reduce.ReinterpretCast<float>().SetValue(0,-1234.0f-float(model::quant));
 for(unsigned b=0;b<n;++b)out.SetValue(b,model::Value(model::source,model::token,model::expert,b));
 return float(1+model::source*10000+model::token*400+model::expert);}
}}
namespace deep_ep::ubx_dispatch_ep16 {
using Bytes=AscendC::LocalTensor<uint8_t>;
struct View{unsigned rank;uint64_t local_ptr(){return 1ULL<<40;}};
struct DispatchContext{View view;uint64_t input_scales,send_counts,expert_token_nums,expand_x,dynamic_scales;};
void ReadGm(uint64_t address,Bytes dst,unsigned n){model::Safe(dst.p,n);std::memcpy(dst.p,model::Address(address,n),n);if(n==14336)++model::loads;}
void CopyOutGm(uint64_t address,Bytes src,unsigned n){model::output.push_back({++model::sequence,address,src.p,n});}
void WriteGm(uint64_t address,Bytes src,unsigned n){assert(model::output.empty());CopyOutGm(address,src,n);model::FlushThrough(model::sequence);}
void WaitZeroCounts(uint64_t address,Bytes dst,Bytes,u::VectorEpoch&){ReadGm(address,dst,8192);}
void ReadBf16Compact(uint64_t address,Bytes dst){model::Safe(dst.p,7680);for(unsigned f=0;f<16;++f)std::memcpy(dst.p+f*480,model::Address(address+f*512,480),480);}
void ModelPrefix(Bytes snapshot,Bytes prefix){AscendC::MicroAPI::readStart=reinterpret_cast<unsigned*>(snapshot.p);AscendC::MicroAPI::readWords=2048;u::SmallCountPrefix384(snapshot,prefix);}
void ModelTasks(Bytes prefix,Bytes tasks,unsigned begin,unsigned n,unsigned bs){AscendC::MicroAPI::readStart=reinterpret_cast<unsigned*>(prefix.p);AscendC::MicroAPI::readWords=384;u::SmallReceiveTasks384(prefix,tasks,begin,n,bs);}
}
''' + production + r'''
using namespace deep_ep::ubx_dispatch_ep16;
void Set(uint8_t* p,unsigned word,unsigned value){std::memcpy(p+word*4,&value,4);}
void Packet(uint64_t address,unsigned source,unsigned token){auto& p=model::gm[address];p.assign(8192,0);Set(p.data(),0,source);Set(p.data(),1,token);
 for(unsigned f=0;f<16;++f)for(unsigned j=0;j<8;++j)Set(p.data()+f*512+480,j,model::epoch);}
void Outputs(unsigned n){model::gm[10000000].assign(n*3584+64,0xa5);model::gm[100000000].assign(n*4+64,0xa5);}
void Coeff(){auto& c=model::gm[1000000];c.resize(384*14336);for(unsigned e=0;e<384;++e)Set(c.data()+e*14336,0,e);}
void Guards(){for(auto address:{10000000ULL,100000000ULL}){auto& p=model::gm[address];for(unsigned i=0;i<32;++i)assert(p[i]==0xa5&&p[p.size()-i-1]==0xa5);}}
void Verify(unsigned row,unsigned s,unsigned token,unsigned expert){auto* p=model::Address(10000032+uint64_t(row)*3584,3584);
 for(unsigned b=0;b<3584;++b)assert(p[b]==model::Value(s,token,expert,b));float scale;std::memcpy(&scale,model::Address(100000032+row*4,4),4);
 assert(scale==float(1+s*10000+token*400+expert));assert(model::writes[10000032+uint64_t(row)*3584]==1&&model::writes[100000032+row*4]==1);}
int main(){
 // Actual Check: every one of128 words including final fragment is essential;
 // poisoned short-batch tail must never change an in-range readiness result.
 for(unsigned count=1;count<=8;++count){model::Reset();model::delayMode=0;model::epoch=7;u::smooth::CompactBf16BankLayout mem(32,0);
  std::vector<uint8_t> ub(CompactUb::bytes,0xa5);DispatchContext ctx{{0},0,0,0,0,0};u::VectorEpoch epoch;
  SmoothCompactReceiverIo io{{ub.data()},GetTPipePtr(),ctx,epoch,(1ULL<<40)+mem.recv};unsigned slots[8];
  for(unsigned i=0;i<count;++i){slots[i]=i;Packet(io.recv+uint64_t(i)*8192,0,i);}
  auto ready=io.Check(slots,count);for(unsigned i=0;i<count;++i)assert(ready.Ready(i));
  for(unsigned task=0;task<count;++task)for(unsigned word=0;word<128;++word){auto& p=model::gm[io.recv+uint64_t(task)*8192];
   unsigned off=(word/8)*512+480+(word%8)*4;Set(p.data()+off,0,6);ready=io.Check(slots,count);
   for(unsigned i=0;i<count;++i)assert(ready.Ready(i)==(i!=task));Set(p.data()+off,0,7);}
 }
 // Explicit scheduler sizes, partial ready and exact two-output ownership.
 for(unsigned n:{0U,1U,7U,8U,9U,17U,512U})for(unsigned partial:{0U,1U})for(unsigned bank:{0U,1U}){
  model::Reset();model::delayMode=partial;model::epoch=bank+1;u::smooth::CompactBf16BankLayout mem(128,bank);
  Coeff();Outputs(n+3);DispatchContext ctx{{7},1000000,0,0,10000032,100000032};u::VectorEpoch epoch;
  std::vector<uint8_t> ub(CompactUb::bytes+32,0xa5);auto tasks=AscendC::LocalTensor<uint8_t>{ub.data()+CompactUb::tasks}.ReinterpretCast<unsigned>();
  for(unsigned i=0;i<n;++i){unsigned slot=(i%2?3U:1U)*128+i/2;tasks.SetValue(i,slot);Packet((1ULL<<40)+mem.recv+uint64_t(slot)*8192,slot/128,slot%128);}
  // all task rows in expert0, but source/q order is deliberately non-monotonic
  SmoothCompactReceiverIo io{{ub.data()},GetTPipePtr(),ctx,epoch,(1ULL<<40)+mem.recv};io.Begin();u::smooth::ReceiveCompactExperts(io,3,n,128);io.Finish();
  assert(model::output.empty());for(unsigned i=0;i<n;++i){unsigned slot=tasks.GetValue(i);Verify(3+i,slot/128,slot%128,7*24);}
  assert(model::loads==(n?1U:0U));if(n>=2){assert(model::maxPending==2&&model::queuedAfterReceiptWait);}
  for(unsigned i=CompactUb::bytes;i<ub.size();++i)assert(ub[i]==0xa5);for(bool active:AscendC::pipe.allocated)assert(!active);Guards();
 }
 // Complete actual Run: original vector prefix/task generation, all32 receiver
 // partitions, <=512/core concentrated segments, counts and expert residency.
 for(unsigned bs:{32U,64U,128U})for(unsigned mode=0;mode<3;++mode){
  model::Reset();model::delayMode=1;model::epoch=mode+3;u::smooth::CompactBf16BankLayout mem(bs,mode%2);uint64_t local=1ULL<<40;
  auto& counts=model::gm[local+mem.countRecv];counts.assign(8192,0);std::vector<std::array<unsigned,3>> oracle;
  for(unsigned e=0;e<24;++e)for(unsigned s=0;s<16;++s){unsigned n=mode==0?0:mode==1?(e<8?bs:0):((e+s)%5==0?bs:0);
   Set(counts.data()+s*512,e,n);for(unsigned q=0;q<n;++q){oracle.push_back({s,q,e});Packet(local+mem.recv+uint64_t((e*16+s)*bs+q)*8192,s,q);}}
  Coeff();Outputs(oracle.size());model::gm[200000000].assign(1600,0xa5);model::gm[300000000].assign(256,0xa5);
  DispatchContext ctx{{0},1000000,200000032,300000032,10000032,100000032};
  for(unsigned core=24;core<56;++core){std::vector<uint8_t> ub(CompactUb::bytes+32,0xa5);u::VectorEpoch epoch;
   std::vector<uint64_t> records((core+1U)*640U+8U,0xa5a5a5a5a5a5a5a5ULL);
   u::smooth::StageProfile trace;trace.Init(reinterpret_cast<uint8_t*>(records.data()),ctx.view.rank,core,bs);
   const unsigned priorLoads=model::loads,priorQuant=model::quant;
   RunSmoothCompactReceiver(ctx,core,mem,{ub.data()},epoch,&trace);trace.Finish();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
   auto* rec=records.data()+core*640U;assert(rec[127]==trace.kTag&&rec[96]==0&&rec[97]==core&&rec[100]==bs);
   assert(rec[106]==(core<40?1U:core<46?2U:3U));
   const u::ZeroReceiverRange range(oracle.size(),core-24);
   assert(rec[32+trace.ReadyTasks]==range.tasks&&rec[32+trace.OutputRows]==range.tasks);
   assert(rec[32+trace.ReceiverInputBytes]==range.tasks*7680U&&rec[32+trace.ReceiverOutputBytes]==range.tasks*3588U);
   assert(rec[32+trace.ResidentLoads]==model::loads-priorLoads&&model::quant-priorQuant==range.tasks);
   assert(rec[32+trace.ProbeTasks]>=range.tasks);
   assert(bool(rec[105]&(1ULL<<trace.FirstReady))==bool(range.tasks));
   for(unsigned i=trace.CountsWaitBegin;i<=trace.RecvDrainEnd;++i)if(i!=trace.FirstReady)assert(rec[105]&(1ULL<<i));
   for(unsigned i=0;i<core*640U;++i)assert(records[i]==0xa5a5a5a5a5a5a5a5ULL);
   for(unsigned i=core*640U+128U;i<records.size();++i)assert(records[i]==0xa5a5a5a5a5a5a5a5ULL);
#else
   for(auto word:records)assert(word==0xa5a5a5a5a5a5a5a5ULL);
   assert(profile_model::clocks==0&&profile_model::flushes==0&&profile_model::barriers==0);
#endif
   assert(model::output.empty());for(unsigned i=CompactUb::bytes;i<ub.size();++i)assert(ub[i]==0xa5);}
  assert(model::released==32&&model::loads<=55&&model::quant==oracle.size());
  for(unsigned i=0;i<oracle.size();++i)Verify(i,oracle[i][0],oracle[i][1],oracle[i][2]);
  unsigned prefix=0;for(unsigned e=0;e<24;++e){unsigned total=0;for(unsigned s=0;s<16;++s){unsigned n;std::memcpy(&n,counts.data()+s*512+e*4,4);prefix+=n;total+=n;
   unsigned got;std::memcpy(&got,model::Address(ctx.send_counts+(e*16+s)*4,4),4);assert(got==prefix);}
   int64_t got;std::memcpy(&got,model::Address(ctx.expert_token_nums+e*8,8),8);assert(got==total);}
  Guards();for(auto address:{200000000ULL,300000000ULL}){auto& p=model::gm[address];for(unsigned i=0;i<32;++i)assert(p[i]==0xa5&&p[p.size()-1-i]==0xa5);}
 }
}
''')
    binary = tmp_path / 'receiver'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing',
                    *(['-DDEEPEP_LL_REFERENCE_PROFILE=1'] if profile_enabled else []), '-I', str(tmp_path),
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=90)
