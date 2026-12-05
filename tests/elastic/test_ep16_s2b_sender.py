"""Execute production compact sender planning and source/relay loops with delayed DMA.

Host dependency/value model only; target CANN compilation remains mandatory.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_actual_compact_sender_source_and_relay(tmp_path):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('requires C++17 compiler')
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_compact_send.hpp').read_text()
    production = header[header.index('namespace deep_ep::ubx_dispatch_ep16 {'):]
    source = tmp_path / 'sender.cpp'
    source.write_text(r'''
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_ep16/local_sender_engine.h>
#include <cassert>
#include <cstring>
#include <vector>
#include <array>
#include <map>
#include <algorithm>
#include <functional>
#define __aicore__
#define __gm__
#define PIPE_V 0
#define EP_DEVICE_ASSERT(x) assert(x)
namespace ep=deep_ep::ubx_ep16;
namespace model {
struct Copy{uint64_t dst;const uint8_t* src;unsigned size;};
std::map<uint64_t,std::vector<uint8_t>> gm;
std::vector<Copy> output;
std::vector<std::pair<uint64_t,std::vector<uint8_t>>> writes;
std::vector<std::function<void()>> input;
unsigned readTokens=0,loads=0,waits=0,records=0,scalarJoins=0,reuses=0;
bool scalarReady=true,vectorReady=true,vectorTailDone=true,headerPublished=true;
uint8_t* payloadBegin=nullptr;
void Flush(){for(auto c:output){std::vector<uint8_t> v(c.src,c.src+c.size);gm[c.dst]=v;writes.emplace_back(c.dst,v);}output.clear();}
void Load(){for(auto& f:input)f();input.clear();}
void NoLiveOutput(uint8_t* p,unsigned n){for(auto c:output)assert(p+n<=c.src || p>=c.src+c.size);}
uint8_t Value(unsigned source,unsigned token,unsigned byte){return (source*13+token*7+byte*3)%251;}
}
namespace AscendC {
enum class HardEvent {MTE2_S,V_S,S_MTE3};
template<int>void PipeBarrier(){}
template<class T>struct LocalTensor {
 T* p;
 LocalTensor operator[](unsigned n)const{return {p+n};}
 template<class U>LocalTensor<U>ReinterpretCast()const{return {reinterpret_cast<U*>(p)};}
 T GetValue(unsigned i)const {
  const auto* b=reinterpret_cast<const uint8_t*>(p+i);
  if(model::payloadBegin && b>=model::payloadBegin && b<model::payloadBegin+8*4096)assert(model::scalarReady);
  T v;std::memcpy(&v,p+i,sizeof(T));return v;
 }
 void SetValue(unsigned i,T v)const{
  auto* b=reinterpret_cast<uint8_t*>(p+i);
  if(model::payloadBegin && b>=model::payloadBegin && b<model::payloadBegin+8*4096){
   assert(model::vectorTailDone);model::NoLiveOutput(b,sizeof(T));model::headerPublished=false;
  }
  std::memcpy(p+i,&v,sizeof(T));
 }
};
template<class T>void Duplicate(LocalTensor<T> d,T value,unsigned n){
 model::NoLiveOutput(reinterpret_cast<uint8_t*>(d.p),n*sizeof(T));
 for(unsigned i=0;i<n;++i)d.p[i]=value;
}
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch {
 uint32_t value;
 AscendC::LocalTensor<uint32_t> Values(){return {&value};}
};
template<AscendC::HardEvent E>void Sync(){
 if constexpr(E==AscendC::HardEvent::MTE2_S){model::Load();model::scalarReady=true;++model::scalarJoins;}
 if constexpr(E==AscendC::HardEvent::V_S){model::vectorTailDone=true;model::scalarReady=true;}
 if constexpr(E==AscendC::HardEvent::S_MTE3)model::headerPublished=true;
}
}
namespace deep_ep::ubx_dispatch_ep16 {
namespace u=deep_ep::ubx_ep16;
void ReadGm(uint64_t addr,AscendC::LocalTensor<uint8_t> dst,unsigned n){
 if(model::gm.count(addr)) {auto& v=model::gm.at(addr);assert(v.size()>=n);std::memcpy(dst.p,v.data(),n);}
 else std::memcpy(dst.p,reinterpret_cast<void*>(addr),n);
 model::scalarReady=true;
}
void CopyInGm(uint64_t addr,AscendC::LocalTensor<uint8_t> dst,unsigned n){
 assert(model::gm.count(addr));model::NoLiveOutput(dst.p,n);model::scalarReady=false;
 model::input.push_back([=](){auto& v=model::gm.at(addr);assert(v.size()==n);std::memcpy(dst.p,v.data(),n);});
}
void CopyOutGm(uint64_t addr,AscendC::LocalTensor<uint8_t> src,unsigned n){
 assert(model::input.empty() && model::headerPublished);model::output.push_back({addr,src.p,n});
}
void WaitCompactFrame(uint64_t addr,AscendC::LocalTensor<uint8_t>,u::VectorEpoch& epoch){
 auto& b=model::gm.at(addr-32);assert(b.size()==64);
 for(unsigned i=0;i<8;++i){uint32_t v;std::memcpy(&v,b.data()+32+4*i,4);assert(v==epoch.value);}
}
void WaitLocalRoute(uint64_t addr,unsigned n,AscendC::LocalTensor<uint8_t>,u::VectorEpoch& epoch){
 assert(n==8);auto& b=model::gm.at(addr);assert(b.size()==4096);
 for(unsigned f=0;f<8;++f)for(unsigned i=0;i<8;++i){uint32_t v;std::memcpy(&v,b.data()+f*512+480+i*4,4);assert(v==epoch.value);}
}
struct LocalSenderIo {
 AscendC::LocalTensor<uint8_t> workspace,tokens;const u::BankLayout* mem;u::VectorEpoch* epoch;
 bool pending[8]{},notified[8]{},used[8]{};
 void BeginTokens(){}
 void Acquire(unsigned slot){assert(slot<8 && !notified[slot]);if(pending[slot]){model::Flush();pending[slot]=false;++model::reuses;}}
 void InitializeToken(unsigned off){
  auto* p=workspace.p+off;model::NoLiveOutput(p,4096);model::vectorReady=false;model::vectorTailDone=false;
  std::memset(p,0,4096);
  for(unsigned f=0;f<8;++f)for(unsigned i=0;i<8;++i)std::memcpy(p+f*512+480+i*4,&epoch->value,4);
 }
 void TokenInitReady(unsigned){model::vectorReady=true;}
 void TokenLoaded(unsigned slot){assert(!notified[slot] && !pending[slot]);notified[slot]=true;++model::loads;}
 void WaitLoad(unsigned slot){assert(notified[slot]);notified[slot]=false;model::Load();++model::waits;}
 void Record(unsigned slot){assert(!notified[slot] && !pending[slot]);pending[slot]=true;used[slot]=true;++model::records;}
 void FinishTokenLoads(){model::Load();}
 void FinishTokenWrites(){model::Flush();for(unsigned i=0;i<8;++i){assert(!notified[i]);pending[i]=false;}}
};
}
namespace deep_ep::ubx_ep16 {
void ReadLocalToken(deep_ep::ubx_dispatch_ep16::LocalSenderIo& io,const LocalSenderLaunchArgs& args,
 unsigned token,unsigned offset){
 assert(model::vectorReady);++model::readTokens;auto* p=io.workspace.p+offset;
 model::NoLiveOutput(p,4096);
 model::input.push_back([=](){for(unsigned b=0;b<3744;++b)
  p[LocalPayloadOffset(b)]=(b>=3696 && b<3712)?0:model::Value(args.rank,token,b);});
}
}
''' + production + r'''
using namespace deep_ep::ubx_dispatch_ep16;
struct Trace {template<class... T>void Mark(T...) {}};
struct Expected {uint64_t address;unsigned source,token;};
void Check(const std::vector<uint32_t>& route,unsigned source,unsigned bs,unsigned bank,
 const std::array<uint64_t,16>& bases,std::vector<Expected>& expected,bool relayOnly){
 uint32_t count[384]{};ep::CompactBankLayout mem(bs,bank);
 for(unsigned t=0;t<bs;++t){bool mirror=false;
  for(unsigned k=0;k<8;++k){unsigned e=route[t*8+k];if(e>=384)continue;
   unsigned q=count[e]++,d=e/24;bool relay=ep::compact::TwoHop(source,d);
   if(relay)mirror=true;
   if(relay==relayOnly){uint64_t slot=(uint64_t(e%24)*16+source)*(8*bs)+q;
    expected.push_back({bases[d]+mem.recv+slot*4096,source,t});}
  }
  if(mirror && !relayOnly)expected.push_back({bases[source^2]+mem.mirror+uint64_t(t)*4096,source,t});
 }
}
void InstallBitmap(const std::vector<uint32_t>& route,unsigned source,unsigned bs,unsigned bank,
 const std::array<uint64_t,16>& bases,unsigned epoch){
 ep::CompactBankLayout mem(bs,bank);std::vector<uint8_t> b(64,0);uint32_t words[16]{};
 for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){unsigned e=route[t*8+k];
  if(e<384 && ep::compact::TwoHop(source,e/24))words[t/32]|=1U<<(t%32);}
 words[4]=ep::compact::kVersion;words[5]=source;words[6]=bs;words[7]=ep::compact::Cookie(bs,bank);
 for(unsigned i=8;i<16;++i)words[i]=epoch;
 std::memcpy(b.data(),words,64);model::gm[bases[source^2]+mem.bitmap]=b;
}
void Run(const std::vector<uint32_t>& route,unsigned source,unsigned bs,unsigned bank,
 const std::array<uint64_t,16>& bases,unsigned epoch){
 for(unsigned worker=0;worker<24;++worker){
  std::vector<uint8_t> bytes(ep::kLocalWorkspaceBytes,0xa5);model::payloadBegin=bytes.data()+ep::kLocalTokenOffset;
  model::scalarReady=true;model::vectorReady=true;
  ep::LocalSenderLaunchArgs args{};args.bs=bs;args.rank=source;
  args.expertIds=uint64_t(route.data());args.recvBases=uint64_t(bases.data());
  ep::CompactBankLayout mem(bs,bank);ep::VectorEpoch ev{epoch};Trace trace;
  RunCompactSender(args,worker,mem,{bytes.data()},ev,trace);
  assert(model::output.empty() && model::input.empty());model::payloadBegin=nullptr;
 }
}
int main(){
 std::array<uint64_t,16>bases;for(unsigned s=0;s<16;++s)bases[s]=(uint64_t(s)+1)<<44;
 for(unsigned bs:{32U,64U,128U})for(unsigned source=0;source<16;++source)
 for(unsigned mode=0;mode<5;++mode){
  unsigned bank=mode&1,epoch=mode==3?0xfffffffeU:mode+1;
  model::gm.clear();model::writes.clear();model::readTokens=model::loads=model::waits=model::records=model::scalarJoins=model::reuses=0;
  std::vector<uint32_t> route(bs*8),peer(bs*8),empty(bs*8,UINT32_MAX);
  std::vector<unsigned> direct,relay;
  for(unsigned d=0;d<16;++d)(ep::compact::TwoHop(source,d)?relay:direct).push_back(d);
  for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
   unsigned d=(mode==0?direct[k%direct.size()]:mode==1?relay[k%relay.size()]:(t*3+k)%16);
   route[t*8+k]=mode==3 || (mode==2 && k==7 && t%3==0)?UINT32_MAX:
    mode==4?relay[0]*24:d*24+(mode==1?0:(t+k)%24);
   // Paired source phase stays nonempty so its subsequent relay wraps eight slots at BS128.
   peer[t*8+k]=mode==3?UINT32_MAX:((t+k+source)%16)*24+(t*3+k)%24;
  }
  InstallBitmap(empty,source^2,bs,bank,bases,epoch);
  Run(route,source,bs,bank,bases,epoch);
  InstallBitmap(route,source,bs,bank,bases,epoch);
  Run(peer,source^2,bs,bank,bases,epoch);
  std::vector<Expected> expected;Check(route,source,bs,bank,bases,expected,false);
  Check(peer,source^2,bs,bank,bases,expected,false);Check(route,source,bs,bank,bases,expected,true);
  assert(expected.size()==model::writes.size());
  std::map<uint64_t,std::pair<unsigned,unsigned>> wanted;
  std::map<std::pair<unsigned,unsigned>,bool> mirrorSeen;
  ep::CompactBankLayout checkMem(bs,bank);
  for(auto& output:model::writes){
   const auto* h=reinterpret_cast<const uint32_t*>(output.second.data()+3968);
   unsigned s=h[1],t=h[2];auto identity=std::make_pair(s,t);
   bool mirror=output.first==bases[s^2]+checkMem.mirror+uint64_t(t)*4096;
   if(mirror){assert(!mirrorSeen[identity]);mirrorSeen[identity]=true;}
   else {
    unsigned dest=0;while(dest<16 && !(output.first>=bases[dest] && output.first<bases[dest]+(1ULL<<34)))++dest;
    assert(dest<16);
    if(!ep::compact::TwoHop(s,dest))assert(!mirrorSeen[identity]);
   }
  }
  for(auto e:expected)assert(wanted.emplace(e.address,std::make_pair(e.source,e.token)).second);
  for(auto& output:model::writes){auto it=wanted.find(output.first);assert(it!=wanted.end());
   unsigned s=it->second.first,t=it->second.second;wanted.erase(it);auto& wire=output.second;
   assert(wire.size()==4096);for(unsigned b=0;b<3744;++b)
    assert(wire[ep::LocalPayloadOffset(b)]==((b>=3696 && b<3712)?0:model::Value(s,t,b)));
   auto* header=reinterpret_cast<uint32_t*>(wire.data()+3968);
   assert(header[0]==ep::compact::kVersion && header[1]==s && header[2]==t && header[6]==epoch);
   for(unsigned i=16;i<24;++i)assert(header[i]==0);
   for(unsigned f=0;f<8;++f)for(unsigned i=0;i<8;++i){uint32_t v;std::memcpy(&v,wire.data()+f*512+480+i*4,4);assert(v==epoch);}
   if(header[4]){AscendC::LocalTensor<uint32_t> h{header};assert(ValidateCompactRelayHeader(h,bs,s,t,epoch,bank));
    header[6]^=1;assert(!ValidateCompactRelayHeader(h,bs,s,t,epoch,bank));header[6]^=1;
    header[16]=1;assert(!ValidateCompactRelayHeader(h,bs,s,t,epoch,bank));header[16]=0;
    header[8]=UINT32_MAX;assert(!ValidateCompactRelayHeader(h,bs,s,t,epoch,bank));
   }
  }
  assert(wanted.empty() && model::loads==model::waits && model::records==model::loads);
  assert(model::readTokens==(mode==3?0:2*bs));
  if(bs==128 && (mode==1 || mode==4))assert(model::reuses>0);
 }
}
''')
    binary = tmp_path / 'sender'
    subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
