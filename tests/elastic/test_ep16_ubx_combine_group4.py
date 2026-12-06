"""Compile actual group plan/layout and compare to an independent occurrence oracle."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_group4_occurrence_plan_and_bank_contract(tmp_path):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    code=r'''
#include <deep_ep/layout/ep/ubx_combine_ep16_group4.hpp>
#include <array>
#include <vector>
#include <random>
#include <set>
#include <cassert>
using namespace deep_ep::ubx_combine_ep16;
int main(){
 std::mt19937 random(1);
 for(unsigned source=0;source<16;++source)for(unsigned token=0;token<1000;++token){
  uint32_t experts[8];std::set<unsigned> used;
  for(unsigned k=0;k<8;++k){
   if(random()%7==0){experts[k]=UINT32_MAX;continue;}
   unsigned e;do{e=random()%384;}while(!used.insert(e).second);experts[k]=e;
  }
  auto p=group4::plan::Build(experts);unsigned unionMask=0,anchors=0;
  for(unsigned g=0;g<4;++g){
   std::vector<unsigned> ks;unsigned golden=0;
   for(unsigned k=0;k<8;++k)if(experts[k]<384 && experts[k]/96==g){ks.push_back(k);golden|=1U<<k;}
   unsigned mask=group4::plan::Mask(p,g);assert(mask==golden && !(unionMask&mask));unionMask|=mask;
   assert(group4::plan::Count(mask)==ks.size());
   assert(group4::plan::First(mask)==(ks.empty()?8:ks[0]));
   if(!ks.empty())assert(group4::plan::Lane(p,g)==(experts[ks[0]]/24)%4);
   bool reduce=!ks.empty() && g!=source/4 && ks.size()>=2;
   assert(group4::plan::Reduce(source,g,mask)==reduce);
   unsigned writers=0;
   for(auto k:ks)if(reduce && k==ks[0]){++writers;++anchors;assert(experts[k]/24==g*4+group4::plan::Lane(p,g));}
   assert(writers==(reduce?1U:0U));
  }
  assert(anchors<=3);
  const auto task=group4::plan::BuildSource(experts,source);
  unsigned raw=0,partials=0;
  for(unsigned g=0;g<4;++g){
   unsigned mask=0,count=0;for(unsigned k=0;k<8;++k)if(experts[k]<384 && experts[k]/96==g){mask|=1U<<k;++count;}
   if(g!=source/4 && count>=2)partials|=1U<<g;else raw|=mask;
  }
  assert(task.raw==raw&&task.partials==partials&&task.valid==unionMask&&task.masks==p.masks);
  assert(task.expected==group4::plan::Count(raw)+group4::plan::Count(partials));
  for(unsigned k=0;k<8;++k)assert(bool(unionMask&(1U<<k))==(experts[k]<384));
 }
 assert(group4::plan::First(0)==8 && group4::plan::Count(255)==8);
 // Old reducer0 is delayed while the newly elected reducer1 has released.
 // Owner2 must not overwrite local staging on credit from only reducer1.
 assert(group4::plan::StageReaders(2)==15);
 unsigned released=(1U<<1)|(1U<<2)|(1U<<3);
 assert((released&group4::plan::StageReaders(2))!=group4::plan::StageReaders(2));
 released|=1U<<0;assert((released&group4::plan::StageReaders(2))==group4::plan::StageReaders(2));
 for(unsigned generation=1;generation<8;++generation){
  group4::Bank b(generation);std::set<uint64_t> starts;
  for(unsigned s=0;s<16;++s)for(unsigned t=0;t<128;++t)for(unsigned k=0;k<8;++k){
   auto a=b.Inbox(s,t,k);assert(starts.insert(a).second);assert(a%32==0);
   assert(a>=b.window+group4::kInboxBase && a+kRawWireBytes<=b.window+group4::kPartialBase);
  }
  for(unsigned t=0;t<128;++t)for(unsigned g=0;g<4;++g){
   auto a=b.Partial(t,g);assert(starts.insert(a).second);assert(a+kRawWireBytes<=b.Credit(0));
  }
  assert(b.Credit(15)+32<b.window+group4::kReadyBase);
  for(unsigned s=0;s<16;++s)for(unsigned t=0;t<128;++t)for(unsigned k=0;k<8;++k){
   auto a=b.Ready(s,t,k);assert(starts.insert(a).second);assert(a%32==0);
   assert(a>=b.window+group4::kReadyBase && a+512<b.window+deep_ep::ubx::kWindowBytes);
  }
  assert(group4::Bank(generation+2).Inbox(15,127,7)==b.Inbox(15,127,7));
  assert(group4::Bank(generation+1).Inbox(0,0,0)!=b.Inbox(0,0,0));
 }
}
'''
    src=tmp_path/'group.cpp';src.write_text(code);exe=tmp_path/'group'
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)

def test_group4_production_packet_pipe_header_and_dma_lifetimes(tmp_path):
    import ast
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    tree=ast.parse((ROOT/'tests/elastic/test_ep16_ubx_combine_direct_sender.py').read_text())
    stub=next(n.args[0].value for n in ast.walk(tree) if isinstance(n,ast.Call)
              and isinstance(n.func,ast.Attribute) and n.func.attr=='write_text'
              and n.args and isinstance(n.args[0],ast.Constant) and isinstance(n.args[0].value,str))
    stub=stub.replace('#pragma once','').replace('V_MTE3,MTE3_S};','V_MTE3,MTE3_S,S_MTE3,MTE2_MTE3,S_MTE2,V_S};').replace('flags[5][8]','flags[9][8]').replace('allocated[5][8]','allocated[9][8]')
    stub=stub.replace('if constexpr(E==HardEvent::MTE2_V)drain(loads);','if constexpr(E==HardEvent::MTE2_V||E==HardEvent::MTE2_MTE3)drain(loads);')
    stub=stub.replace('assert(n==7680);storeLoadCounts', 'assert(n==7680||n==7168||n==512);if(n==512){auto i=(a-(uint64_t(2)<<32))/512;assert(packets.count((uint64_t(1)<<32)+i*7680));}storeLoadCounts')
    stub=stub.replace('E==HardEvent::V_MTE3||E==HardEvent::V_MTE2','E==HardEvent::V_MTE3||E==HardEvent::V_MTE2||E==HardEvent::V_S')
    stub=stub.replace('assert(n==7168);++inputLoads;','assert(n==7168||n==512);++inputLoads;')
    stub=stub.replace('assert(p.a==1&&p.b==1&&p.d==16&&p.s==15);','assert(p.a==1&&p.b==1&&((p.d==16&&p.s==15)||(p.d==1&&p.s==16)));')
    # V_MTE3 stalls DMA, not Scalar: retain overlapping initialization until V_S.
    stub=stub.replace('inline unsigned maxLoads=0;', 'inline unsigned maxLoads=0;inline std::vector<std::function<void()>> initZeros;')
    stub=stub.replace('template<HardEvent E>void WaitFlag(int i){', 'template<HardEvent E>void WaitFlag(int i){if constexpr(E==HardEvent::V_S)drain(initZeros);')
    stub=stub.replace('for(unsigned i=0;i<n;++i)u.SetValue(i,v);}', 'if constexpr(std::is_same_v<T,uint32_t>){if(n==120){initZeros.push_back([=]{for(unsigned i=0;i<n;++i)u.SetValue(i,v);});return;}}for(unsigned i=0;i<n;++i)u.SetValue(i,v);}')
    source=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_group4.hpp').read_text()
    packet=source[source.index('class PacketPipe {'):source.index('__aicore__ inline void SendRows(')]
    sender=source[source.index('__aicore__ inline void SendRows('):source.index('__aicore__ inline void ReduceGroups(')]
    helper=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_group4_pull_io.hpp').read_text()
    ready=helper[helper.index('__aicore__ inline bool ReadyStages('):helper.index('} // namespace deep_ep::ubx_combine_ep16::group4')]
    io_source=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_io.hpp').read_text()
    numeric_header_helpers=io_source[io_source.index('__aicore__ inline float BitsToFloat'):io_source.index('__aicore__ inline void WriteWireHeader')]
    numeric_header_helpers+=io_source[io_source.index('__aicore__ inline WireHeader ReadWireHeader'):io_source.index('// Pre-fill all 15 fragment')]
    code=stub+r'''
#define __gm__
#include <type_traits>
using bfloat16_t=uint16_t;
namespace AscendC{
enum class RoundMode{CAST_NONE};
inline void Cast(LocalTensor<float>d,LocalTensor<uint16_t>s,RoundMode,unsigned n){
 vectors.push_back([=]{for(unsigned i=0;i<n;++i){uint32_t bits=uint32_t(s.GetValue(i))<<16;float f;std::memcpy(&f,&bits,4);d.SetValue(i,f);}});
}
inline void Muls(LocalTensor<float>d,LocalTensor<float>s,float weight,unsigned n){
 vectors.push_back([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,s.GetValue(i)*weight);});
}
inline void Add(LocalTensor<float>d,LocalTensor<float>a,LocalTensor<float>b,unsigned n){
 vectors.push_back([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,a.GetValue(i)+b.GetValue(i));});
}
constexpr int PIPE_V=0;
template<int>void PipeBarrier(){drain(vectors);}
template<class T>struct GlobalTensor{T*p;};
struct DataCopyParams{unsigned blocks,length,sourceStride,destStride;};
inline void DataCopy(GlobalTensor<uint8_t>d,LocalTensor<uint8_t>s,DataCopyParams p){
 stores.push_back([=]{for(unsigned i=0;i<p.blocks;++i)std::memcpy(d.p+i*(p.length+p.destStride)*32,s.p+i*(p.length+p.sourceStride)*32,p.length*32);});
}
inline void ReduceSum(LocalTensor<float>d,LocalTensor<float>s,LocalTensor<float>,unsigned mask,unsigned repeat,unsigned stride){
 vectors.push_back([=]{float sum=0;for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<mask;++i)sum+=s.GetValue(r*stride*8+i);d.SetValue(0,sum);});
}
}
constexpr int PIPE_V=0;
namespace deep_ep::ubx_ep16{namespace sync_unused{};using deep_ep::ubx_combine_ep16::direct::sync::Sync;}
namespace deep_ep::ubx_combine_ep16::direct{
inline AscendC::GlobalTensor<uint8_t>Output(uint64_t a){return {reinterpret_cast<uint8_t*>(a)};}
}
'''+r'''
#include <deep_ep/impls/ep/ubx_ep16/group4_plan.h>
namespace deep_ep::ubx_combine_ep16::group4 {
using direct::Load;using direct::Store;using direct::Read;using direct::SplitRange;
namespace sync=deep_ep::ubx_combine_ep16::direct::sync;
constexpr unsigned kRawDataBytes=7168,kRawWireBytes=7680,kRawHeaderPhysical=7616,kWireVersion=1,kKindRawBf16=1,kHidden=3584;
constexpr bool kPullStages=true,kDeepSend=true;
constexpr unsigned kSend=24,kSendInput=32768,kSendWire=77824;
namespace plan=deep_ep::ubx_ep16::group4;
struct Bank{
 uint64_t Inbox(unsigned s,unsigned t,unsigned k)const{return ((uint64_t(s)*128+t)*8+k)*7680;}
 uint64_t Ready(unsigned s,unsigned t,unsigned k)const{return ((uint64_t(s)*128+t)*8+k)*512+0x30000000ULL;}
 uint64_t Raw(unsigned t,unsigned k)const{return (t*8+k)*7680+0x20000000ULL;}
};
struct Context{const uint64_t*bases;uint8_t*expert,*meta;unsigned rank,bs,rows,core,generation;};
inline unsigned creditTargets;
inline void Acquire(const Context&,const Bank&,unsigned targets,AscendC::LocalTensor<uint8_t>){creditTargets=targets;}

struct L{static constexpr unsigned metadata=0,input=92160,wire=107520,flags=122880,sum=129024,work=129536,zero=133632,mask=138240,acc=49152,cast=63488;};
struct WireHeader{uint32_t version,source,token,covered_mask,kind,weight_bits,reserved0,reserved1;};
inline void WriteWireHeader(AscendC::LocalTensor<uint8_t>d,const WireHeader& h){
 assert(AscendC::initZeros.empty());
 auto w=d.ReinterpretCast<uint32_t>();
 w.SetValue(0,h.version);w.SetValue(1,h.source);w.SetValue(2,h.token);w.SetValue(3,h.covered_mask);
 w.SetValue(4,h.kind);w.SetValue(5,h.weight_bits);w.SetValue(6,h.reserved0);w.SetValue(7,h.reserved1);
}
'''+numeric_header_helpers+packet+sender+ready+r'''
}
int main(){
 using namespace deep_ep::ubx_combine_ep16;
 for(unsigned lanes:{2U,6U})for(unsigned count:{1U,2U,3U,7U,19U,128U}){
  direct::packets.clear();direct::destinations.clear();
  std::vector<uint8_t> ub(160000,0xAA),data(7168);
  group4::PacketPipe pipe({ub.data()},lanes,lanes==6?32768:group4::L::input,lanes==6?77824:group4::L::wire);pipe.Init();
  std::vector<std::vector<uint8_t>> originals;
  for(unsigned i=0;i<count;++i){
   for(unsigned j=0;j<7168;++j)data[j]=uint8_t(i*7+j);
   originals.push_back(data);
   group4::WireHeader h{1,3,i,1U<<(i%8),i%2?3U:1U,0x3f800000U+i,7,2};
   if(i%2)pipe.Partial({data.data()},uint64_t(i)*7680+1,h);
   else pipe.Queue(uint64_t(data.data()),uint64_t(i)*7680+1,h);
   std::fill(data.begin(),data.end(),0xFE);
  }
  pipe.Finish();assert(direct::packets.size()==count);
  for(unsigned i=0;i<count;++i){
   const auto& p=direct::packets.at(uint64_t(i)*7680+1);
   for(unsigned f=0;f<15;++f){
    for(unsigned j=0;j<480;++j){unsigned x=f*480+j;if(x<7168)assert(p[f*512+j]==originals[i][x]);}
    for(unsigned j=0;j<8;++j){float v;std::memcpy(&v,p.data()+f*512+480+4*j,4);assert(v==1.0f);}
   }
   uint32_t h[8];std::memcpy(h,p.data()+7616,32);
   assert(h[0]==1&&h[1]==3&&h[2]==i&&h[3]==1U<<(i%8));
   assert(h[4]==(i%2?3U:1U)&&h[5]==0x3f800000U+i&&h[6]==7&&h[7]==2);
  }
  for(unsigned e=0;e<9;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
  assert(AscendC::loads.empty()&&AscendC::stores.empty()&&AscendC::vectors.empty());
 }
 for(unsigned lanes:{2U,6U})for(unsigned count:{1U,2U,5U,6U,7U,13U}){
  direct::packets.clear();direct::destinations.clear();
  std::vector<uint8_t> ub(160000,0xAA),data((count+3)*7168);
  for(unsigned i=0;i<count+3;++i)for(unsigned j=0;j<7168;++j)data[i*7168+j]=uint8_t(i*11+j);
  group4::PacketPipe pipe({ub.data()},lanes,32768,77824);pipe.Init();
  for(unsigned i=0;i<count;++i){
   group4::WireHeader h{1,3,i,1U<<(i%8),1,0x3f000000U+i,7,4};
   pipe.Stage(uint64_t(data.data()+i*7168),(uint64_t(1)<<32)+i*7680,(uint64_t(2)<<32)+i*512,h);
  }
  pipe.FlushStages();
  for(unsigned i=0;i<3;++i)pipe.Queue(uint64_t(data.data()+(count+i)*7168),(uint64_t(3)<<32)+i*7680,group4::WireHeader{1,3,i,1,1,0,7,0});
  pipe.Finish();assert(direct::packets.size()==2*count+3);
  for(unsigned i=0;i<count;++i){
   const auto& body=direct::packets.at((uint64_t(1)<<32)+i*7680);
   assert(body.size()==7168&&std::memcmp(body.data(),data.data()+i*7168,7168)==0);
   const auto& ready=direct::packets.at((uint64_t(2)<<32)+i*512);assert(ready.size()==512);
   uint32_t h[8];std::memcpy(h,ready.data(),32);
   assert(h[0]==1&&h[1]==3&&h[2]==i&&h[3]==1U<<(i%8)&&h[4]==1&&h[5]==0x3f000000U+i&&h[6]==7&&h[7]==4);
   for(unsigned j=32;j<480;++j)assert(ready[j]==0);
   for(unsigned j=0;j<8;++j){float f;std::memcpy(&f,ready.data()+480+j*4,4);assert(f==1.0f);}
  }
  for(unsigned e=0;e<9;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
  assert(AscendC::loads.empty()&&AscendC::stores.empty()&&AscendC::vectors.empty());
 }
 {
  direct::packets.clear();direct::destinations.clear();
  std::vector<uint8_t> ub(160000,0xAA),data(7168,0x21);
  uint32_t meta[8]={8,0,1,0x3f800000,48,3,1,group4::plan::kSignature};
  std::array<uint64_t,16>bases{};group4::Bank bank;
  bases[2]=(uint64_t(1)<<32)-bank.Inbox(8,0,1);
  bases[1]=(uint64_t(2)<<32)-bank.Ready(8,0,1);
  group4::Context c{bases.data(),data.data(),reinterpret_cast<uint8_t*>(meta),2,32,1,23,3};
  group4::SendRows(c,bank,{ub.data()});
  assert(group4::creditTargets==15 && direct::packets.size()==2);
  for(unsigned e=0;e<9;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
 }
 {
  std::vector<uint8_t> ub(160000,0xAA),frames(8*512);
  std::memset(ub.data()+group4::L::zero,0,3840);
  for(unsigned mask:{255U,3U,129U,36U}){
   std::fill(frames.begin(),frames.end(),0);
   for(unsigned k=0;k<8;++k){
    uint32_t header[8]={0x7fc12345,3,k,1U<<k,1,0x3f800000+k,0,4};
    std::memcpy(frames.data()+k*512,header,32);
    if(mask&(1U<<k))for(unsigned j=0;j<8;++j){float one=1;std::memcpy(frames.data()+k*512+480+j*4,&one,4);}
   }
   assert(group4::ReadyStages(uint64_t(frames.data()),mask,{ub.data()}));
   unsigned n=0;for(unsigned k=0;k<8;++k)if(mask&(1U<<k)){
    uint32_t got;std::memcpy(&got,ub.data()+group4::L::flags+n*512+8,4);assert(got==k);++n;
    for(unsigned j=0;j<8;++j){
     float zero=0,one=1;std::memcpy(frames.data()+k*512+480+j*4,&zero,4);
     assert(!group4::ReadyStages(uint64_t(frames.data()),mask,{ub.data()}));
     std::memcpy(frames.data()+k*512+480+j*4,&one,4);
    }
   }
   assert(group4::ReadyStages(uint64_t(frames.data()),mask,{ub.data()}));
   group4::ClearReady(uint64_t(frames.data()),{ub.data()});direct::sync::Sync<AscendC::HardEvent::MTE3_S>();
   assert(!group4::ReadyStages(uint64_t(frames.data()),mask,{ub.data()}));
  }
  for(unsigned e=0;e<9;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
 }
 {
  std::vector<uint8_t> ub(160000,0xAA),frames(8*512);
  std::array<std::vector<uint16_t>,4> bodies;
  std::array<uint64_t,16> bases{};group4::Bank bank;
  for(unsigned r=0;r<4;++r){bodies[r].resize(8*7680/2);bases[r]=uint64_t(bodies[r].data())-bank.Inbox(8,7,0);}
  group4::PullInputs pull({ub.data()},bases.data(),0);pull.Init();
  for(unsigned mask:{255U,3U,129U,36U,255U}){
   std::fill(frames.begin(),frames.end(),0);std::vector<float> expected(3584,0);
   for(unsigned k=0;k<8;++k)if(mask&(1U<<k)){
    const unsigned owner=k==group4::plan::First(mask)?0:k%4;
    float weight=(int(k%5)-2)/16.0f;uint32_t wb;std::memcpy(&wb,&weight,4);
    uint32_t h[8]={1,8,7,1U<<k,1,wb,owner,4};std::memcpy(frames.data()+k*512,h,32);
    for(unsigned j=0;j<8;++j){float one=1;std::memcpy(frames.data()+k*512+480+j*4,&one,4);}
    for(unsigned j=0;j<3584;++j){
     float value=(int((k*7+j)%17)-8)/4.0f;uint32_t bits;std::memcpy(&bits,&value,4);
     bodies[owner][k*7680/2+j]=uint16_t(bits>>16);expected[j]+=value*weight;
    }
   }
   assert(group4::ReadyStages(uint64_t(frames.data()),mask,{ub.data()}));
   pull.Accumulate(bank,8,7,mask);direct::sync::Sync<AscendC::HardEvent::V_S>();
   for(unsigned j=0;j<3584;++j){float actual;std::memcpy(&actual,ub.data()+group4::L::acc+j*4,4);assert(actual==expected[j]);}
  }
  pull.Finish();
  for(unsigned e=0;e<9;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
  assert(AscendC::loads.empty()&&AscendC::stores.empty()&&AscendC::vectors.empty());
 }
}
'''
    src=tmp_path/'packet.cpp';src.write_text(code);exe=tmp_path/'packet'
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
    # Removing only the production V_S edge must expose the header/zero race.
    fence='if constexpr(kPullStages)sync::Sync<AscendC::HardEvent::V_S>();'
    assert code.count(fence)==1
    bad=tmp_path/'packet-without-init-fence.cpp';bad.write_text(code.replace(fence,'',1))
    bad_exe=tmp_path/'packet-without-init-fence'
    subprocess.run([compiler,'-std=c++17','-O2','-I',str(ROOT/'deep_ep/include'),str(bad),'-o',str(bad_exe)],check=True)
    failed=subprocess.run([str(bad_exe)],capture_output=True,text=True)
    assert failed.returncode!=0 and 'initZeros.empty()' in failed.stderr

def test_group4_transport_options_are_parsed_once_and_pinned(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    source=(ROOT/'csrc/kernels/ep/combine_ep16_group4.hpp').read_text()
    parser=source[source.index('static uint32_t combine_ep16_group4_options()'):source.index('static void launch_')]
    source=(ROOT/'csrc/runtime/session.hpp').read_text()
    pin=source[source.index('    uint32_t pin_combine_ep16_options('):source.index('    static bool busy();')]
    code='''#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <cassert>
'''+parser+'''
struct Session{uint32_t combine_ep16_options_=16;void check_context(){}
'''+pin+'''};
int main(){
 unsetenv("DEEPEP_UBX_EP16_GROUP4_OPT_MASK");assert(combine_ep16_group4_options()==0);
 for(unsigned mask=0;mask<8;++mask){
  auto value=std::to_string(mask);setenv("DEEPEP_UBX_EP16_GROUP4_OPT_MASK",value.c_str(),1);
  assert(combine_ep16_group4_options()==mask);Session s;
  assert(s.pin_combine_ep16_options(mask)==mask&&s.pin_combine_ep16_options(mask)==mask);
  bool bad=false;try{s.pin_combine_ep16_options((mask+1)%8);}catch(const std::runtime_error&){bad=true;}assert(bad);
 }
 for(const char* value:{"","8","15","-1"," 5","5 ","x"}){
  setenv("DEEPEP_UBX_EP16_GROUP4_OPT_MASK",value,1);bool bad=false;
  try{combine_ep16_group4_options();}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
}
'''
    src=tmp_path/'options.cpp';src.write_text(code);exe=tmp_path/'options'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
