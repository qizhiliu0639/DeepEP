"""Actual pair2_strict sender scheduling with a queue-recording qualified-pipeline stub.

The Direct pipeline's delayed-DMA/event tests cover its internals separately;
this test verifies pair2_strict role partition, chunks, targets and immutable metadata.
"""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_production_pair2_strict_sender_roles_chunks_and_targets(tmp_path):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    folder=tmp_path/'deep_ep/impls/ep';folder.mkdir(parents=True)
    io=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp').read_text()
    a=io.index('__aicore__ inline void Write(')
    write=io[a:io.index('\n}',a)+2]
    (folder/'ubx_combine_ep16_pair2_strict_io.hpp').write_text(r'''
#pragma once
#include <array>
#include <cassert>
#include <cstdint>
#include <deep_ep/impls/ep/ubx_ep16/pair2_strict_plan.h>
#include <cstring>
#include <map>
#include <vector>
#include <functional>
#define __aicore__
#define EP_DEVICE_ASSERT(x) assert(x)
namespace AscendC{
enum class HardEvent{S_MTE3,MTE3_S,S_MTE2,MTE2_S,V_S};
inline bool pending[5][8]{};
inline std::vector<std::function<void()>>outputQueue,inputQueue,vectorQueue;
inline unsigned loadCalls=0,outputDrains=0;
template<HardEvent E>void SetFlag(int id){assert(!pending[int(E)][id]);pending[int(E)][id]=true;}
template<HardEvent E>void WaitFlag(int id){assert(pending[int(E)][id]);pending[int(E)][id]=false;if constexpr(E==HardEvent::MTE3_S){++outputDrains;for(auto&f:outputQueue)f();outputQueue.clear();}
 if constexpr(E==HardEvent::MTE2_S){for(auto&f:inputQueue)f();inputQueue.clear();}
 if constexpr(E==HardEvent::V_S){for(auto&f:vectorQueue)f();vectorQueue.clear();}}
template<class T>struct LocalTensor{uint8_t*p;LocalTensor operator[](unsigned i)const{return{p+i*sizeof(T)};}template<class U>LocalTensor<U>ReinterpretCast()const{return{p};}T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}void SetValue(unsigned i,T x)const{std::memcpy(p+i*sizeof(T),&x,sizeof(T));}};
}
namespace AscendC {template<class T>void Duplicate(LocalTensor<T>d,T v,unsigned n){vectorQueue.push_back([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,v);});}}
namespace deep_ep::ubx_combine_ep16{
constexpr unsigned kRawDataBytes=7168;
struct WorkRange{unsigned begin,count;};
inline WorkRange SplitRange(unsigned n,unsigned c,unsigned p){return{n*c/p,n*(c+1)/p-n*c/p};}
inline unsigned Popcount8(unsigned x){return __builtin_popcount(x&255);}
namespace direct{
constexpr unsigned kMaxLocalRows=16384,kSendWires=16,kPacketBytes=7680;
struct SendLayout{static constexpr unsigned metadata=0,input=22016,wire=36864,scratch=180000;};
inline unsigned Target(unsigned r,unsigned c,unsigned s){return(r+c+s)&15;}
inline bool open=false;
inline std::vector<std::pair<uint64_t,uint64_t>>queued;
struct SendPipeline{
 explicit SendPipeline(AscendC::LocalTensor<uint8_t>){}
 void Init(){assert(!open);open=true;}
 void Queue(uint64_t a,uint64_t b){assert(open);queued.push_back({a,b});}
 void Flush(){assert(open);}
 void Finish(){assert(open);open=false;}
};
}
namespace pair2_strict{
namespace d=direct;
constexpr unsigned kSendCores=28,kNoRow=UINT32_MAX,kControlFrame=190000;
namespace plan=deep_ep::ubx_ep16::pair2_strict;
struct Context{const uint64_t*peer_bases;uint8_t*expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*masks,*y_out;unsigned rank,bs,capacity_rows,core,member_cores,generation,local_rows;};
struct Bank{
 unsigned rank;explicit Bank(unsigned=1,unsigned r=0):rank(r){}
 uint64_t Control(unsigned s,unsigned t)const{return (1ULL<<27)+plan::ControlLayout::Frame(plan::SourceIndex(s,rank),t);}
 uint64_t Raw(unsigned t,unsigned k)const{return(uint64_t(t)*8+k)*7680;}
 uint64_t Member(unsigned s,unsigned t,unsigned k)const{return(1ULL<<24)+((uint64_t((s&1)|((s>>2)<<1))*128+t)*8+k)*7680;}
};
inline unsigned reads=0,maxMetadataRead=0;
inline std::vector<std::vector<uint8_t>> controls;inline std::vector<uint64_t> controlAddresses;
inline void Store(uint64_t addr,AscendC::LocalTensor<uint8_t>u,unsigned n){
 assert(n==512);std::vector<uint8_t>before(u.p,u.p+n);
 AscendC::outputQueue.push_back([=]{assert(std::memcmp(before.data(),u.p,n)==0);controls.emplace_back(u.p,u.p+n);controlAddresses.push_back(addr);});
}
namespace sync{template<AscendC::HardEvent E>void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}}
WRITE_IMPLEMENTATION
inline uint64_t metaBase=0;inline std::vector<unsigned> metaReads;
inline void Load(uint64_t a,AscendC::LocalTensor<uint8_t>u,unsigned n){++AscendC::loadCalls;AscendC::inputQueue.push_back([=]{std::memcpy(u.p,reinterpret_cast<void*>(a),n);});}
inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>u,unsigned n){if(n!=4&&a>=metaBase&&a+n<=metaBase+metaReads.size()*32){++reads;if(n>maxMetadataRead)maxMetadataRead=n;assert(n<=512*32);assert(a>=metaBase&&(a-metaBase)%32==0);for(unsigned j=0;j<n/32;++j)++metaReads.at((a-metaBase)/32+j);}std::memcpy(u.p,reinterpret_cast<void*>(a),n);}
}
}
'''.replace('WRITE_IMPLEMENTATION',write))
    (folder/'ubx_combine_ep16_direct_send.hpp').write_text('#pragma once\n')
    code=r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_pair2_strict_send.hpp>
using namespace deep_ep::ubx_combine_ep16;
using namespace pair2_strict;
int main(){
 for(unsigned split:{16U})for(unsigned count:{0U,1U,511U,512U,513U,1000U,16384U}){
  std::vector<uint32_t>meta(count*8U,0);std::array<uint32_t,384>counts{};counts[383]=count;
  std::vector<uint8_t>ub(191000,0xA5);std::array<uint64_t,16>peers{};for(unsigned p=0;p<16;++p)peers[p]=(uint64_t(p)+1)<<40;
  const unsigned rank=6;
  std::map<uint64_t,uint64_t>expected;
  for(unsigned i=0;i<count;++i){
   unsigned source=(i/1024)%16,t=(i/8)%128,k=i%8;
   // Alternate reducer-local, member, and ordinary Direct rows.
   unsigned word=count==16384?255U|(rank<<11):(i%3==0?(3U|(rank<<11)):i%3==1?(3U|(7U<<11)):1U);
   meta[i*8]=source;meta[i*8+1]=t;meta[i*8+2]=k;meta[i*8+4]=rank*24+i%24;meta[i*8+5]=word;
   bool reduced=rank/4!=source/4;bool localPlane=((rank^source)&2)==0;

   if(reduced&&localPlane&&((word>>8)&255))continue;
   unsigned dst=reduced&&!localPlane?(rank^2):source;
   auto off=reduced&&!localPlane?Bank{}.Member(source,t,k):Bank{}.Raw(t,k);
   expected[0x10000000ULL+uint64_t(i)*7168]=peers[dst]+off;
  }
  auto original=meta;d::queued.clear();metaBase=uint64_t(meta.data());metaReads.assign(count,0);
  for(unsigned core=0;core<28;++core){
   Context ctx{peers.data(),reinterpret_cast<uint8_t*>(0x10000000ULL),reinterpret_cast<uint8_t*>(counts.data()),reinterpret_cast<uint8_t*>(meta.data()),nullptr,nullptr,nullptr,nullptr,rank,128,count,core,split,5,count};
   auto before=d::queued.size();RunSend(ctx,Bank{}, {ub.data()});assert(!d::open);
   bool sawLocal=false;unsigned previousClos=0;bool firstClos=true;
   for(unsigned j=before;j<d::queued.size();++j){
    auto row=(d::queued[j].first-0x10000000ULL)/7168;unsigned source=meta[row*8];
    bool member=rank/4!=source/4&&((rank^source)&2);
    if(core<split){if(!member)sawLocal=true;else assert(!sawLocal);assert(member||source/4==rank/4);}
    else {
     assert(!member&&source/4!=rank/4);
     unsigned target=unsigned((d::queued[j].second>>40)-1);
     unsigned key=((target/4+4-rank/4-1)&3)*4+((target%4+4-rank%4)&3);
     assert(firstClos||key>=previousClos);previousClos=key;firstClos=false;
    }
   }
  }
  assert(meta==original&&d::queued.size()==expected.size());
  for(auto hits:metaReads)assert(hits==2); // once per row in each role partition, never per phase
  std::map<uint64_t,uint64_t>actual;
  for(auto x:d::queued){assert(!actual.count(x.first));actual[x.first]=x.second;}
  assert(actual==expected);
 }
 assert(maxMetadataRead==512*32);
 // Publishers execute even on empty ranks; validate source/egress coordinate
 // conversion, zero padding and every generation word and weight byte.
 for(unsigned bs:{32U,64U,128U}){
  std::vector<uint32_t>masks(bs*6);std::vector<float>weights(bs*8);std::vector<uint8_t>ub(191000,0xA5);
  for(unsigned i=0;i<masks.size();++i)masks[i]=i*17;
  for(unsigned i=0;i<weights.size();++i)weights[i]=float(i)/64;
  std::array<uint64_t,16>peers{};for(unsigned r=0;r<16;++r)peers[r]=(uint64_t(r)+1)<<40;
  controls.clear();controlAddresses.clear();AscendC::loadCalls=AscendC::outputDrains=0;
  for(unsigned core=0;core<28;++core){
   Context ctx{peers.data(),nullptr,nullptr,nullptr,nullptr,reinterpret_cast<uint8_t*>(weights.data()),reinterpret_cast<uint8_t*>(masks.data()),nullptr,6,bs,0,core,16,3,0};
   PublishControls(ctx,Bank(3,6),{ub.data()});
  }
  assert(controls.size()==6*bs/8&&AscendC::outputQueue.empty());
  assert(AscendC::inputQueue.empty()&&AscendC::vectorQueue.empty());
  assert(AscendC::loadCalls==(kBulkPublish?12U:0U));
  assert(AscendC::outputDrains==(kBulkPublish?6U:6U*bs/8U));
  for(unsigned e=0;e<5;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::pending[e][i]);
  for(unsigned j=0;j<6;++j)for(unsigned block=0;block<bs/8;++block){
   auto&frame=controls[j*(bs/8)+block];auto word=[&](unsigned k){uint32_t v;std::memcpy(&v,frame.data()+k*4,4);return v;};
   assert(word(0)==1&&word(1)==6&&word(2)==bs&&word(3)==block&&word(4)==2);
   auto target=plan::EgressRank(j,6);assert(controlAddresses[j*(bs/8)+block]==peers[target]+Bank(3,target).Control(6,block*8));
   for(unsigned t=0;t<8;++t)assert(word(8+t)==masks[(block*8+t)*6+j]);
   assert(std::memcmp(frame.data()+64,weights.data()+block*64,256)==0);
   for(unsigned i=320;i<480;++i)assert(frame[i]==0);
   for(unsigned i=120;i<128;++i)assert(word(i)==3);
  }
 }

}
'''
    src=tmp_path/'send.cpp';src.write_text(code);exe=tmp_path/'send'
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
