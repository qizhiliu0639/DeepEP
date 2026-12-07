"""Actual C Receiver with delayed DMA. Vector planner separately qualified by CPU tests."""
from pathlib import Path
import shutil,subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]
def test_pair2_control_discovery_without_local_owner_and_forward(tmp_path):
 c=shutil.which('c++')
 if not c:pytest.skip('C++17 required')
 io=tmp_path/'deep_ep/impls/ep/ubx_combine_ep16_pair2_strict_io.hpp';io.parent.mkdir(parents=True)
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
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_plan.h>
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
enum class HardEvent{V_MTE2,MTE2_V,MTE3_V,V_MTE3,V_S,MTE3_S,S_MTE2,MTE2_S,S_MTE3,MTE3_MTE2,S_V,MTE2_MTE3};
enum class RoundMode{CAST_NONE,CAST_RINT};
template<class T>struct LocalTensor{uint8_t*p;LocalTensor operator[](unsigned i)const{return {p+i*sizeof(T)};}template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}void SetValue(unsigned i,T x)const{std::memcpy(p+i*sizeof(T),&x,sizeof(T));}};
struct GlobalTensor{uint8_t*p;};
struct DataCopyParams{uint16_t n,len,src,dst;};
inline bool allocated[12][8]{},flags[12][8]{};inline unsigned fence[12][8]{};
template<HardEvent E>void SetFlag(int i){assert(!flags[int(E)][i]);flags[int(E)][i]=true;
 if constexpr(E==HardEvent::V_MTE2||E==HardEvent::V_MTE3||E==HardEvent::V_S)fence[int(E)][i]=vec.issued;
 else if constexpr(E==HardEvent::MTE2_V||E==HardEvent::MTE2_S||E==HardEvent::MTE2_MTE3)fence[int(E)][i]=m2.issued;
 else if constexpr(E==HardEvent::MTE3_V||E==HardEvent::MTE3_S||E==HardEvent::MTE3_MTE2)fence[int(E)][i]=m3.issued;
}
template<HardEvent E>void WaitFlag(int i){assert(flags[int(E)][i]);flags[int(E)][i]=false;
 if constexpr(E==HardEvent::V_MTE2||E==HardEvent::V_MTE3||E==HardEvent::V_S)vec.drain(fence[int(E)][i]);
 else if constexpr(E==HardEvent::MTE2_V||E==HardEvent::MTE2_S||E==HardEvent::MTE2_MTE3)m2.drain(fence[int(E)][i]);
 else if constexpr(E==HardEvent::MTE3_V||E==HardEvent::MTE3_S||E==HardEvent::MTE3_MTE2)m3.drain(fence[int(E)][i]);
}
template<int P>void PipeBarrier(){vec.drain(vec.issued);}
template<class T>void Duplicate(LocalTensor<T>d,T v,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,v);});}
inline unsigned payloadLoads=0,maxPendingLoads=0;
inline std::function<void(uint8_t*)> afterFlagRead;
inline void DataCopy(LocalTensor<uint8_t>d,GlobalTensor s,DataCopyParams p){if(p.len==15)++payloadLoads;m2.add([=]{for(unsigned i=0;i<p.n;++i)std::memcpy(d.p+i*(p.len+p.dst)*32,s.p+i*(p.len+p.src)*32,p.len*32);if(p.n==120 && afterFlagRead)afterFlagRead(s.p);});if(m2.issued-m2.done>maxPendingLoads)maxPendingLoads=m2.issued-m2.done;}
inline void DataCopy(GlobalTensor d,LocalTensor<uint8_t>s,DataCopyParams p){m3.add([=]{for(unsigned i=0;i<p.n;++i)std::memcpy(d.p+i*(p.len+p.dst)*32,s.p+i*(p.len+p.src)*32,p.len*32);});}
struct CopyParams{unsigned a,b,d,s;};
inline void Copy(LocalTensor<int32_t>d,LocalTensor<int32_t>s,uint64_t mask,uint8_t repeats,CopyParams p){
 vec.add([=]{for(unsigned r=0;r<repeats;++r)for(unsigned i=0;i<mask;++i)d.SetValue(r*p.d*8+i,s.GetValue(r*p.s*8+i));});
}
template<class T>void Duplicate(LocalTensor<T>d,T value,uint64_t* mask,uint8_t repeat,unsigned,unsigned stride){
 assert(mask[0]==255&&mask[1]==0);vec.add([=]{for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<8;++i)d.SetValue(r*stride*8+i,value);});
}
inline void ReduceSum(LocalTensor<float>d,LocalTensor<float>s,LocalTensor<float>,unsigned mask,unsigned repeat,unsigned stride){assert(mask==8&&repeat<=120&&stride==1);vec.add([=]{float v=0;for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<mask;++i)v+=s.GetValue(r*stride*8+i);d.SetValue(0,v);});}
inline void Cast(LocalTensor<float>d,LocalTensor<bfloat16_t>s,RoundMode,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,fp(s.GetValue(i)));});}
inline void Cast(LocalTensor<bfloat16_t>d,LocalTensor<float>s,RoundMode,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,bf(s.GetValue(i)));});}
inline void Muls(LocalTensor<float>d,LocalTensor<float>s,float w,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,s.GetValue(i)*w);});}
inline void Add(LocalTensor<float>d,LocalTensor<float>a,LocalTensor<float>b,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,a.GetValue(i)+b.GetValue(i));});}
}
struct Pipe{template<AscendC::HardEvent E>int AllocEventID(){for(int i=0;i<7;++i)if(!AscendC::allocated[int(E)][i]){AscendC::allocated[int(E)][i]=true;return i;}assert(false);return -1;}template<AscendC::HardEvent E>void ReleaseEventID(int i){assert(AscendC::allocated[int(E)][i]&&!AscendC::flags[int(E)][i]);AscendC::allocated[int(E)][i]=false;}};
inline Pipe*GetTPipePtr(){static Pipe p;return &p;}


namespace deep_ep::ubx_combine_ep16::pair2_strict {
constexpr unsigned kMaxBs=128,kLanes=6,kTopK=8,kHidden=3584,kRawDataBytes=7168,kInputStride=7424,kPacketBytes=7680,kFlagBlocks=120,kFlagWords=960,kNoRow=UINT32_MAX,kTaskSlots=28,kRecvCores=28,kMetadataBatch=1024;
constexpr unsigned kOutputSlots=4;
struct FlagSpan{unsigned low,count;};
inline FlagSpan TightSpan(unsigned m){m&=255;if(!m)return{0,0};unsigned lo=0,hi=7;while(!(m&(1U<<lo)))++lo;while(!(m&(1U<<hi)))--hi;return{lo,hi-lo+1};}
struct RecvLayout{static constexpr unsigned rows=0,owners=1792,words=2048,metadata=2304,plans=35072,weights=35584,ownerWeights=39680,pending=41472,flags=41728,sum=45824,work=46080,zero=48128,acc=52224,cast=66560,product=80896,input=95232,output=input+6*7424,bf16=output+kOutputSlots*7680,scratch=bf16+7424,bytes=scratch+512;};
constexpr unsigned kControlFrame=RecvLayout::bytes+32,kControlSample=kControlFrame+512,kUbBytes=kControlSample+32;
struct Context{const uint64_t*peer_bases;uint8_t*expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*masks,*y_out;unsigned rank,bs,capacity_rows,core,member_cores,generation,local_rows;};
struct WorkRange{unsigned begin,count;};
inline WorkRange SplitRange(unsigned n,unsigned c,unsigned p){return {n*c/p,n*(c+1)/p-n*c/p};}
namespace direct{constexpr unsigned kMaxLocalRows=16384;}
namespace plan=deep_ep::ubx_ep16::pair2_strict;
struct Bank{
 unsigned localRank;
 explicit Bank(unsigned rank):localRank(rank){}
 uint64_t Raw(unsigned t,unsigned k)const{return(uint64_t(t)*8+k)*7680;}
 uint64_t Member(unsigned s,unsigned t,unsigned k)const{return (8ULL<<20)+((uint64_t(plan::SourceIndex(s,localRank))*128+t)*8+k)*7680;}
 uint64_t Control(unsigned s,unsigned t)const{return(56ULL<<20)+plan::ControlLayout::Frame(plan::SourceIndex(s,localRank),t);}
};
inline AscendC::GlobalTensor Input(uint64_t a){return {reinterpret_cast<uint8_t*>(a)};}
inline AscendC::GlobalTensor Output(uint64_t a){return Input(a);}
inline unsigned contiguousReads=0;
inline void Load(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){++contiguousReads;m2.add([=]{std::memcpy(d.p,reinterpret_cast<void*>(a),n);});}
inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){m2.add([=]{std::memcpy(d.p,reinterpret_cast<void*>(a),n);});m2.drain(m2.issued);}
inline void Store(uint64_t a,AscendC::LocalTensor<uint8_t>s,unsigned n){std::vector<uint8_t>before(s.p,s.p+n);m3.add([=]{assert(std::memcmp(before.data(),s.p,n)==0);std::memcpy(reinterpret_cast<void*>(a),s.p,n);});}
namespace sync{template<AscendC::HardEvent E>void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}}
}
''')
 helper=tmp_path/'deep_ep/impls/ep/ubx_ep16/pair2_strict_receiver_plan.h';helper.parent.mkdir(parents=True)
 helper.write_text(r'''#pragma once
namespace deep_ep::ubx_ep16 {
inline void BuildPair2ReceiverRows(AscendC::LocalTensor<uint8_t>meta,unsigned n,unsigned begin,unsigned bs,unsigned rank,unsigned ordinal,AscendC::LocalTensor<uint8_t>rows,AscendC::LocalTensor<uint8_t>error){
 auto m=meta.ReinterpretCast<uint32_t>(),table=rows.ReinterpretCast<uint32_t>();error.ReinterpretCast<uint32_t>().SetValue(0,0);
 for(unsigned i=0;i<n;++i){auto s=m.GetValue(i*8),t=m.GetValue(i*8+1),k=m.GetValue(i*8+2),word=m.GetValue(i*8+5);if(pair2_strict::ValidEgress(s,rank)&&((word>>8)&255)){auto task=pair2_strict::SourceIndex(s,rank)*bs+t;if(task%28==ordinal)table.SetValue(task/28*8+k,begin+i);}}
}
}
''')
 code=r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_pair2_strict_io.hpp>
#define private public
#include <deep_ep/impls/ep/ubx_combine_ep16_pair2_strict_recv.hpp>
#undef private
using namespace deep_ep::ubx_combine_ep16::pair2_strict;
int main(){
 for(unsigned rank=0;rank<16;++rank)for(unsigned bs:{32U,64U,128U})for(unsigned ordinal=0;ordinal<28;++ordinal){
  std::array<uint32_t,28>slots{};auto pending=AscendC::LocalTensor<uint32_t>{reinterpret_cast<uint8_t*>(slots.data())};
  unsigned n=BuildPending(pending,ordinal,bs,rank),previous=0;std::array<bool,28>seen{};
  for(unsigned i=0;i<n;++i){unsigned slot=slots[i];assert(slot<28&&!seen[slot]);seen[slot]=true;auto key=PendingKey(slot,ordinal,bs,rank);assert(i==0||key>previous);previous=key;}
  assert(n==(6*bs+27-ordinal)/28);
 }
 for(unsigned bs:{32U,128U})for(unsigned index=0;index<6;++index)for(unsigned scenario=0;scenario<3;++scenario){
 const unsigned rank=4,source=plan::TaskSource(index,rank),token=bs-1;
 Bank bank(rank);std::vector<uint8_t>gm(57ULL<<20,0),ub(kUbBytes+64,0xA5),expert(7168),out(bs*7168,0xA5);
 std::array<uint64_t,16>bases{};bases.fill(uint64_t(gm.data()));
 std::vector<uint32_t>plans(bs,0),metadata(8,0);std::vector<float>weights(bs*8,1);
 unsigned mask=scenario==2?128U:5U,fm=scenario==1?4U:mask;
 const unsigned word=mask|(fm<<8);
 for(unsigned sidx=0;sidx<6;++sidx)for(unsigned block=0;block<bs/8;++block){
  unsigned s=plan::TaskSource(sidx,rank);auto *p=gm.data()+bank.Control(s,block*8);auto put=[&](unsigned j,unsigned x){std::memcpy(p+j*4,&x,4);};
  put(0,1);put(1,s);put(2,bs);put(3,block);put(4,2);
  for(unsigned i=0;i<8;++i){put(8+i,sidx==index && block*8+i==token?word:0);for(unsigned k=0;k<8;++k){float w=1;std::memcpy(p+64+i*32+k*4,&w,4);}put(120+i,3);}
 }
 auto fill=[&](uint64_t off,float value){for(unsigned j=0;j<3584;++j){auto v=bf(value);std::memcpy(gm.data()+off+(j*2/480)*512+j*2%480,&v,2);}for(unsigned f=0;f<15;++f)for(unsigned j=0;j<8;++j){float v=1;std::memcpy(gm.data()+off+f*512+480+j*4,&v,4);}};
 if(scenario==2){fill(bank.Member(source,token,7),0.0f);uint16_t payload=0x8000;std::memcpy(gm.data()+bank.Member(source,token,7),&payload,2);}
 else {fill(bank.Member(source,token,2),1.0f/256);if(scenario==0)fill(bank.Member(source,token,0),1);else for(unsigned j=0;j<3584;++j){auto v=bf(1);std::memcpy(expert.data()+j*2,&v,2);}}
 metadata[0]=source;metadata[1]=token;metadata[2]=0;metadata[5]=word;
 Context ctx{bases.data(),scenario==1?expert.data():nullptr,nullptr,reinterpret_cast<uint8_t*>(metadata.data()),reinterpret_cast<uint8_t*>(plans.data()),reinterpret_cast<uint8_t*>(weights.data()),nullptr,out.data(),rank,bs,scenario==1?1U:0U,28,16,3,scenario==1?1U:0U};
 Receiver r(ctx,bank,{ub.data()+32});r.Init();
 auto before=std::vector<uint8_t>(gm.begin()+bank.Member(source,token,7),gm.begin()+bank.Member(source,token,7)+7680);
 // Torn control stamp must not be accepted even with valid body.
 unsigned decoded=0,zero=0,three=3;auto stamp=gm.data()+bank.Control(source,token)+480+7*4;std::memcpy(stamp,&zero,4);assert(!r.Control(source,token,decoded));std::memcpy(stamp,&three,4);
 assert(r.Control(source,token,decoded)&&decoded==word);
 r.PartialStage((index*bs+token)%28);r.Finish();
 if(scenario==2){assert(std::memcmp(before.data(),gm.data()+bank.Raw(token,7),7680)==0);}
 else for(unsigned j=0;j<3584;++j){bfloat16_t v;std::memcpy(&v,gm.data()+bank.Raw(token,0)+(j*2/480)*512+j*2%480,2);assert(v.bits==bf(1).bits);}
 for(unsigned k=0;k<8;++k)for(unsigned f=0;f<15;++f)for(unsigned j=0;j<32;++j)assert(gm[bank.Member(source,token,k)+f*512+480+j]==0);
 assert(m2.tasks.empty()&&m3.tasks.empty()&&vec.tasks.empty());
 for(unsigned e=0;e<12;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::allocated[e][i]&&!AscendC::flags[e][i]);
}}
'''
 src=tmp_path/'recv.cpp';src.write_text(code);exe=tmp_path/'recv'
 subprocess.run([c,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True)
