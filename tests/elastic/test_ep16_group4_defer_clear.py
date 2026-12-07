"""Actual deferred-clear Receiver ordering with delayed independent pipes."""
from pathlib import Path
import shutil,subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]
@pytest.mark.parametrize('tight',[0,1])
@pytest.mark.parametrize('final56',[0,1])
@pytest.mark.parametrize('defer',[0,1])
@pytest.mark.parametrize('slots',[4,6])
def test_actual_m4_final_clear_order_and_reuse(tmp_path,final56,defer,slots,tight):
 c=shutil.which('c++')
 if not c:pytest.skip('C++17 required')
 io=tmp_path/'deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp';io.parent.mkdir(parents=True)
 io.write_text(r'''
#pragma once
#include <array>
#include <algorithm>
#include <vector>
#include <deque>
#include <map>
#include <cstring>
#include <cassert>
#include <cstdint>
#include <functional>
#define __aicore__
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#define EP_DEVICE_ASSERT(x) assert(x)
#define PIPE_V 1
struct bfloat16_t{uint16_t bits;};
inline float fp(bfloat16_t b){uint32_t x=uint32_t(b.bits)<<16;float f;std::memcpy(&f,&x,4);return f;}
inline bfloat16_t bf(float f){uint32_t u;std::memcpy(&u,&f,4);u+=0x7fff+((u>>16)&1);return {uint16_t(u>>16)};}
struct Q{unsigned issued=0,done=0;std::deque<std::pair<unsigned,std::function<void()>>>tasks;
 void add(std::function<void()>f){tasks.push_back({++issued,f});}
 void drain(unsigned n){while(done<n){assert(!tasks.empty());auto t=tasks.front();tasks.pop_front();assert(t.first==done+1);t.second();++done;}}
};
inline Q m2,m3,vec;
namespace AscendC {
enum class HardEvent{V_MTE2,MTE2_V,MTE3_V,V_MTE3,V_S,MTE3_S,S_MTE2,MTE2_S,S_MTE3,MTE3_MTE2};
enum class RoundMode{CAST_NONE,CAST_RINT};
template<class T>struct LocalTensor{uint8_t*p;LocalTensor operator[](unsigned i)const{return {p+i*sizeof(T)};}template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}void SetValue(unsigned i,T x)const{std::memcpy(p+i*sizeof(T),&x,sizeof(T));}};
struct GlobalTensor{uint8_t*p;};
struct DataCopyParams{uint16_t n,len,src,dst;};
inline bool allocated[10][8]{},flags[10][8]{};inline unsigned fence[10][8]{};
template<HardEvent E>void SetFlag(int i){assert(!flags[int(E)][i]);flags[int(E)][i]=true;
 if constexpr(E==HardEvent::V_MTE2||E==HardEvent::V_MTE3||E==HardEvent::V_S)fence[int(E)][i]=vec.issued;
 else if constexpr(E==HardEvent::MTE2_V||E==HardEvent::MTE2_S)fence[int(E)][i]=m2.issued;
 else if constexpr(E==HardEvent::MTE3_V||E==HardEvent::MTE3_S||E==HardEvent::MTE3_MTE2)fence[int(E)][i]=m3.issued;
}
template<HardEvent E>void WaitFlag(int i){assert(flags[int(E)][i]);flags[int(E)][i]=false;
 if constexpr(E==HardEvent::V_MTE2||E==HardEvent::V_MTE3||E==HardEvent::V_S)vec.drain(fence[int(E)][i]);
 else if constexpr(E==HardEvent::MTE2_V||E==HardEvent::MTE2_S)m2.drain(fence[int(E)][i]);
 else if constexpr(E==HardEvent::MTE3_V||E==HardEvent::MTE3_S||E==HardEvent::MTE3_MTE2)m3.drain(fence[int(E)][i]);
}
template<int P>void PipeBarrier(){vec.drain(vec.issued);}
template<class T>void Duplicate(LocalTensor<T>d,T v,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,v);});}
inline std::vector<char> issueOrder;
inline unsigned payloadLoads=0,maxPendingLoads=0,lastProbeCount=0,lastClearCount=0;
inline std::function<void(uint8_t*)> afterFlagRead;
inline void DataCopy(LocalTensor<uint8_t>d,GlobalTensor s,DataCopyParams p){if(p.len==15)++payloadLoads;else if(p.len==1)lastProbeCount=p.n;m2.add([=]{for(unsigned i=0;i<p.n;++i)std::memcpy(d.p+i*(p.len+p.dst)*32,s.p+i*(p.len+p.src)*32,p.len*32);if(p.len==1 && p.src==15 && afterFlagRead)afterFlagRead(s.p);});if(m2.issued-m2.done>maxPendingLoads)maxPendingLoads=m2.issued-m2.done;}
inline void DataCopy(GlobalTensor d,LocalTensor<uint8_t>s,DataCopyParams p){issueOrder.push_back('C');lastClearCount=p.n;m3.add([=]{for(unsigned i=0;i<p.n;++i)std::memcpy(d.p+i*(p.len+p.dst)*32,s.p+i*(p.len+p.src)*32,p.len*32);});}
struct CopyParams{unsigned a,b,d,s;};
inline void Copy(LocalTensor<int32_t>d,LocalTensor<int32_t>s,uint64_t mask,uint8_t repeats,CopyParams p){
 vec.add([=]{for(unsigned r=0;r<repeats;++r)for(unsigned i=0;i<mask;++i)d.SetValue(r*p.d*8+i,s.GetValue(r*p.s*8+i));});
}
template<class T>void Duplicate(LocalTensor<T>d,T value,uint64_t* mask,uint8_t repeat,unsigned,unsigned stride){
 assert(mask[0]==255&&mask[1]==0);vec.add([=]{for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<8;++i)d.SetValue(r*stride*8+i,value);});
}
inline void ReduceSum(LocalTensor<float>d,LocalTensor<float>s,LocalTensor<float>,unsigned mask,unsigned repeat,unsigned stride){assert((mask==64&&repeat==15&&stride==8)||(mask==8&&repeat<=120&&stride==1));vec.add([=]{float v=0;for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<mask;++i)v+=s.GetValue(r*stride*8+i);d.SetValue(0,v);});}
inline void Cast(LocalTensor<float>d,LocalTensor<bfloat16_t>s,RoundMode,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,fp(s.GetValue(i)));});}
inline void Cast(LocalTensor<bfloat16_t>d,LocalTensor<float>s,RoundMode,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,bf(s.GetValue(i)));});}
inline void Muls(LocalTensor<float>d,LocalTensor<float>s,float w,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,s.GetValue(i)*w);});}
inline void Add(LocalTensor<float>d,LocalTensor<float>a,LocalTensor<float>b,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,a.GetValue(i)+b.GetValue(i));});}
}
struct Pipe{template<AscendC::HardEvent E>int AllocEventID(){for(int i=0;i<7;++i)if(!AscendC::allocated[int(E)][i]){AscendC::allocated[int(E)][i]=true;return i;}assert(false);return -1;}template<AscendC::HardEvent E>void ReleaseEventID(int i){assert(AscendC::allocated[int(E)][i]&&!AscendC::flags[int(E)][i]);AscendC::allocated[int(E)][i]=false;}};
inline Pipe*GetTPipePtr(){static Pipe p;return &p;}

namespace deep_ep::ubx_combine_ep16::group4_fast {
constexpr unsigned kPlanMask=DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK;
constexpr unsigned kMaxBs=128,kLanes=6,kTopK=8,kHidden=3584,kRawDataBytes=7168,kInputStride=7424,kPacketBytes=7680,kFlagBlocks=120,kFlagWords=960,kNoRow=UINT32_MAX,kTaskSlots=56,kRecvCores=28,kMetadataBatch=1024;
constexpr bool kDeferClear=DEEPEP_UBX_EP16_GROUP4_FAST_DEFER_CLEAR!=0;
constexpr bool kFinal56=DEEPEP_UBX_EP16_GROUP4_FAST_FINAL56!=0;
inline unsigned FinalCount(unsigned bs,unsigned core){return core<bs?(bs-1-core)/56+1:0;}
constexpr bool kTightProbe=DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE!=0;
constexpr unsigned kOutputSlots=DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS;
struct FlagSpan{unsigned low,count;};
inline FlagSpan TightSpan(unsigned m){m&=255;if(!m)return{0,0};unsigned lo=0,hi=7;while(!(m&(1U<<lo)))++lo;while(!(m&(1U<<hi)))--hi;return{lo,hi-lo+1};}
struct RecvLayout{static constexpr unsigned rows=0,owners=1792,words=2048,metadata=2304,plans=35072,weights=35584,ownerWeights=39680,pending=41472,flags=41728,sum=45568+(kTightProbe?256:0),work=sum+256,zero=work+2048,acc=zero+4096,cast=acc+14336,product=cast+14336,input=product+14336,output=input+6*7424,bf16=output+kOutputSlots*7680,scratch=bf16+7424,bytes=scratch+512;};
struct Context{const uint64_t*peer_bases;uint8_t*expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*owner_weights,*y_out;unsigned rank,bs,capacity_rows,core,member_cores,generation,local_rows;};
struct WorkRange{unsigned begin,count;};
inline WorkRange SplitRange(unsigned n,unsigned c,unsigned p){return {n*c/p,n*(c+1)/p-n*c/p};}
namespace direct{constexpr unsigned kMaxLocalRows=16384;}
namespace plan=deep_ep::ubx_ep16::group4_fast;

inline unsigned SourceRank(unsigned i,unsigned local){return ((i/4<local/4?i/4:i/4+1)*4)|(i&3);}
inline unsigned Popcount8(unsigned x){return __builtin_popcount(x&255);}
struct Bank{
 unsigned rank=6;
 uint64_t Raw(unsigned t,unsigned k)const{return(uint64_t(t)*8+k)*7680;}
 uint64_t Member(unsigned s,unsigned t,unsigned k)const{return (8ULL<<20)+((uint64_t(plan::RemoteIndex(s,rank))*128+t)*8+k)*7680;}
};
inline AscendC::GlobalTensor Input(uint64_t a){return {reinterpret_cast<uint8_t*>(a)};}
inline AscendC::GlobalTensor Output(uint64_t a){return Input(a);}
inline unsigned contiguousReads=0,stores=0;
inline void Load(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){++contiguousReads;m2.add([=]{std::memcpy(d.p,reinterpret_cast<void*>(a),n);});}
inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){m2.add([=]{std::memcpy(d.p,reinterpret_cast<void*>(a),n);});m2.drain(m2.issued);}
inline void Store(uint64_t a,AscendC::LocalTensor<uint8_t>s,unsigned n){AscendC::issueOrder.push_back('O');++stores;std::vector<uint8_t>before(s.p,s.p+n);m3.add([=]{assert(std::memcmp(before.data(),s.p,n)==0);std::memcpy(reinterpret_cast<void*>(a),s.p,n);});}
namespace sync{template<AscendC::HardEvent E>void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}}
}
''')
 code=r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_recv.hpp>
using namespace deep_ep::ubx_combine_ep16::group4_fast;
void order(){auto first=std::find(AscendC::issueOrder.begin(),AscendC::issueOrder.end(),'C');auto last=std::find(AscendC::issueOrder.rbegin(),AscendC::issueOrder.rend(),'O');if(kDeferClear&&first!=AscendC::issueOrder.end()&&last!=AscendC::issueOrder.rend())assert(first>=last.base());}
int main(){
 const unsigned rank=4,bs=128;Bank bank;
 std::vector<uint8_t>gm(110ULL<<20,0),remote(16ULL*8*1024*1024,0),ub(RecvLayout::bytes+64,0xA5),out(128*7168,0xA5),expert(55*7168);
 std::array<uint64_t,16>peers{};for(unsigned s=0;s<16;++s)peers[s]=uint64_t(remote.data())+s*8*1024*1024;peers[rank]=uint64_t(gm.data());
 std::vector<uint32_t>meta(55*8),plans(128,0);std::vector<float>weights(128*8,1),ownerWeights(55*8,1);
 auto fill=[&](uint64_t offset,float val){for(unsigned j=0;j<3584;++j){auto v=bf(val);std::memcpy(gm.data()+offset+(j*2/480)*512+j*2%480,&v,2);}for(unsigned f=0;f<15;++f)for(unsigned j=0;j<8;++j){float one=1;std::memcpy(gm.data()+offset+f*512+480+j*4,&one,4);}};
 for(unsigned slot=0;slot<55;++slot){unsigned task=slot*28,s=SourceRank(task/bs,rank),t=task%bs;meta[slot*8]=s;meta[slot*8+1]=t;meta[slot*8+2]=0;meta[slot*8+5]=9|(rank<<11)|0x8000;fill(bank.Member(s,t,3),2);for(unsigned j=0;j<3584;++j){auto v=bf(1);std::memcpy(expert.data()+slot*7168+j*2,&v,2);}}
 Context ctx{peers.data(),expert.data(),nullptr,reinterpret_cast<uint8_t*>(meta.data()),reinterpret_cast<uint8_t*>(plans.data()),reinterpret_cast<uint8_t*>(weights.data()),reinterpret_cast<uint8_t*>(ownerWeights.data()),out.data(),rank,128,55,28,21,1,55};
 Receiver receiver(ctx,bank,{ub.data()+32});receiver.Init();
 // Deliver one task after its first unsuccessful probe, exercising stable
 // pending removal and record collection in observed completion order.
 unsigned firstSource=SourceRank(0,rank);auto late=gm.data()+bank.Member(firstSource,0,3)+14*512+480+7*4;float z=0,one=1;std::memcpy(late,&z,4);
 bool lateRestored=false;AscendC::afterFlagRead=[&](uint8_t*){if(!lateRestored){std::memcpy(late,&one,4);lateRestored=true;}};
 AscendC::issueOrder.clear();receiver.PartialStage(0);AscendC::afterFlagRead={};order();
 assert(std::count(AscendC::issueOrder.begin(),AscendC::issueOrder.end(),'O')==55);
 assert(std::count(AscendC::issueOrder.begin(),AscendC::issueOrder.end(),'C')==55);
 if(kDeferClear){std::array<bool,55>seen{};auto records=AscendC::LocalTensor<uint32_t>{ub.data()+32+RecvLayout::metadata};for(unsigned i=0;i<55;++i){auto task=records.GetValue(i*2);assert(task%28==0&&task/28<55&&!seen[task/28]);seen[task/28]=true;assert(records.GetValue(i*2+1)==8);}}
 // No stage drain: the final batch of immutable-zero clears is still pending.
 assert(!m3.tasks.empty());receiver.FinalStage(0,kFinal56?56:35);receiver.Finish();
 for(unsigned slot=0;slot<55;++slot){unsigned task=slot*28,s=SourceRank(task/bs,rank),t=task%bs;for(unsigned f=0;f<15;++f)for(unsigned j=0;j<32;++j)assert(gm[bank.Member(s,t,3)+f*512+480+j]==0);}
 // Reducer-local-only partial emits no member clear; then a no-row M4
 // emits neither Store nor clear. The aliased metadata queue starts fresh.
 ctx.local_rows=2;ctx.capacity_rows=55;ctx.core=28;
 meta[0]=firstSource;meta[1]=0;meta[2]=0;meta[5]=9|(rank<<11)|0x8000;
 meta[8]=firstSource;meta[9]=0;meta[10]=3;meta[13]=9|(rank<<11);
 Receiver localOnly(ctx,bank,{ub.data()+32});localOnly.Init();AscendC::issueOrder.clear();localOnly.PartialStage(0);
 assert(std::count(AscendC::issueOrder.begin(),AscendC::issueOrder.end(),'O')==1);
 assert(std::count(AscendC::issueOrder.begin(),AscendC::issueOrder.end(),'C')==0);localOnly.Finish();
 ctx.local_rows=0;Receiver empty(ctx,bank,{ub.data()+32});empty.Init();AscendC::issueOrder.clear();empty.PartialStage(0);assert(AscendC::issueOrder.empty());empty.Finish();
 // Reuse the same UB and bank arena for multiple handle/BS generations.
 for(unsigned gen=2;gen<=4;++gen){ctx.generation=gen;ctx.bs=gen==2?32:gen==3?128:64;ctx.local_rows=0;
  std::fill(out.begin(),out.end(),0xA5);
  for(unsigned t=0;t<ctx.bs;++t){plans[t]=t%5?((1U<<2)|(1U<<6)):0;weights[t*8+2]=1;weights[t*8+6]=-1;if(plans[t]){fill(bank.Raw(t,2),3);fill(bank.Raw(t,6),1);}}
  unsigned cores=kFinal56?56:35;
  for(unsigned c=0;c<cores;++c){ctx.core=c;Receiver final(ctx,bank,{ub.data()+32});final.InitFinalOnly();AscendC::issueOrder.clear();final.FinalStage(c,cores);order();final.Finish();}
  for(unsigned t=0;t<ctx.bs;++t)for(unsigned j=0;j<3584;++j){bfloat16_t v;std::memcpy(&v,out.data()+t*7168+j*2,2);assert(v.bits==bf(plans[t]?2:0).bits);}
  for(unsigned t=ctx.bs;t<128;++t)for(unsigned j=0;j<7168;++j)assert(out[t*7168+j]==0xA5);
 }
 assert(m2.tasks.empty()&&m3.tasks.empty()&&vec.tasks.empty());for(unsigned e=0;e<10;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
}
'''
 src=tmp_path/'defer.cpp';src.write_text(code);exe=tmp_path/'defer'
 flags=['-DDEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK=0','-DDEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE='+str(tight),'-DDEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS='+str(slots),'-DDEEPEP_UBX_EP16_GROUP4_FAST_FINAL56='+str(final56),'-DDEEPEP_UBX_EP16_GROUP4_FAST_DEFER_CLEAR='+str(defer)]
 subprocess.run([c,'-std=c++17','-O2','-Wall','-Wextra','-Werror',*flags,'-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True,timeout=30)


def test_defer_clear_actual_layout_and_strict_host(tmp_path):
 """Compile the real layout/parser; deferred records do not grow UB."""
 c=shutil.which('c++')
 if not c:pytest.skip('C++17 required')
 host=(ROOT/'csrc/kernels/ep/combine_ep16_group4_fast.hpp').read_text()
 start=host.index('static inline uint32_t combine_ep16_group4_fast_defer_clear()')
 parser=host[start:host.index('static void launch_combine',start)]
 code=r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_group4_fast.hpp>
#include <cassert>
#include <cstdlib>
#include <string>
#include <stdexcept>
'''+parser+r'''
namespace p=deep_ep::ubx_combine_ep16::group4_fast;
static_assert(p::RecvLayout::metadata==2304);
static_assert(p::RecvLayout::metadata+p::kTaskSlots*8==2752);
static_assert(p::RecvLayout::bytes==193792);
static_assert(p::kUbBytes==193824);
static_assert(!p::kDeferClear);
int main(){
 unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_DEFER_CLEAR");assert(combine_ep16_group4_fast_defer_clear()==0);
 for(const char*v:{"0","1"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_DEFER_CLEAR",v,1);assert(combine_ep16_group4_fast_defer_clear()==unsigned(v[0]-'0'));}
 for(const char*v:{"","-1","2","01"," 1","true"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_DEFER_CLEAR",v,1);bool rejected=false;try{combine_ep16_group4_fast_defer_clear();}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
}
'''
 src=tmp_path/'layout.cpp';src.write_text(code);exe=tmp_path/'layout'
 subprocess.run([c,'-std=c++17','-O2','-DDEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS=6','-DDEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE=1','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True,timeout=30)
