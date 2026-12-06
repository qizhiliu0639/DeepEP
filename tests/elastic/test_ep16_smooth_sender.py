"""Actual Smooth sender with deferred copies and deterministic expert quantization.

Quantization arithmetic is covered separately; this checks packet/event ownership.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_smooth_source_and_relay(tmp_path):
    text = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_smooth_send.hpp').read_text()
    production = text[text.index('namespace deep_ep::ubx_dispatch_ep16 {'):]
    source = tmp_path / 'sender.cpp'
    source.write_text(r'''
#include <deep_ep/impls/ep/ubx_ep16/smooth_plan.h>
#include <array>
#include <vector>
#include <map>
#include <functional>
#include <cstring>
#include <cassert>
#define __VEC_SCOPE__ if(true)
#define PIPE_V 0
#define EP_DEVICE_ASSERT(x) assert(x)
namespace model {
struct Copy{uint64_t address;uint8_t* p;unsigned n;};
std::vector<Copy> output;std::vector<std::function<void()>> input;
std::map<uint64_t,std::vector<uint8_t>> gm;
unsigned quant=0,prep=0,records=0,source=0,token=0,expert=0;
bool shared=false,vectorReuse=true,mteReuse=true;
std::vector<std::function<void()>> vectorWork;
void Vector(){for(auto& f:vectorWork)f();vectorWork.clear();}
void Flush(){for(auto c:output)gm[c.address]=std::vector<uint8_t>(c.p,c.p+c.n);output.clear();}
void Load(){for(auto& f:input)f();input.clear();}
void Safe(uint8_t* p,unsigned n){for(auto c:output)assert(p+n<=c.p||p>=c.p+c.n);}
uint8_t Value(unsigned s,unsigned t,unsigned e,unsigned b){return (s*13+t*7+e*3+b)%251;}
float Scale(unsigned s,unsigned t,unsigned e){return float(s*10000+t*400+e+1);}
}
namespace AscendC {
enum class CMPMODE{LT};enum class HardEvent{V_MTE3,MTE2_MTE3,MTE3_S,V_S,S_V,V_MTE2,MTE2_V,MTE2_S,S_MTE3,S_MTE2};
struct TPipe{bool allocated[10][8]{},set[10][8]{};
 template<HardEvent E>int AllocEventID(){for(int i=0;i<8;++i)if(!allocated[int(E)][i]){allocated[int(E)][i]=true;return i;}assert(false);return -1;}
 template<HardEvent E>void ReleaseEventID(int i){assert(allocated[int(E)][i]&&!set[int(E)][i]);allocated[int(E)][i]=false;}};
TPipe pipe;
template<HardEvent E>void SetFlag(int id){assert(pipe.allocated[int(E)][id]&&!pipe.set[int(E)][id]);pipe.set[int(E)][id]=true;if constexpr(E==HardEvent::MTE3_S)++model::records;}
template<HardEvent E>void WaitFlag(int id){assert(pipe.set[int(E)][id]);pipe.set[int(E)][id]=false;if constexpr(E==HardEvent::MTE3_S){model::Flush();model::vectorReuse=false;model::mteReuse=false;}if constexpr(E==HardEvent::MTE2_MTE3)model::Load();}
template<int>void PipeBarrier(){model::Vector();}
template<class T>struct LocalTensor{uint8_t* p;uint8_t* GetPhyAddr()const{return p;}
 LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}
 template<class Q>LocalTensor<Q>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}
 void SetValue(unsigned i,T v)const{model::Safe(p+i*sizeof(T),sizeof(T));std::memcpy(p+i*sizeof(T),&v,sizeof(T));}};
template<class T>void Duplicate(LocalTensor<T> p,T v,unsigned n){for(unsigned i=0;i<n;++i)p.SetValue(i,v);}
namespace MicroAPI {
template<class T>struct RegTensor{T v[64]{};};struct MaskReg{bool v[64]{};};
template<class T>MaskReg CreateMask(){MaskReg m;for(auto& x:m.v)x=true;return m;}
template<class T>void Arange(RegTensor<T>& d,int n){for(unsigned i=0;i<64;++i)d.v[i]=i+n;}
template<class T,CMPMODE>void Compares(MaskReg& d,RegTensor<T>& a,T b,MaskReg& m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]&&a.v[i]<b;}
template<class T>void Adds(RegTensor<T>& d,RegTensor<T>& a,T b,MaskReg& m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i]+b;}
void DataCopyGather(RegTensor<uint32_t>& d,const uint32_t* p,RegTensor<uint32_t> ix,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i]){assert(ix.v[i]<896);std::memcpy(&d.v[i],p+ix.v[i],4);}}
void DataCopyScatter(uint32_t* p,RegTensor<uint32_t> d,RegTensor<uint32_t> ix,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i]){assert(model::vectorReuse);assert(model::vectorWork.empty());assert(ix.v[i]<1024);model::Safe(reinterpret_cast<uint8_t*>(p+ix.v[i]),4);std::memcpy(p+ix.v[i],&d.v[i],4);}}
}}
AscendC::TPipe* GetTPipePtr(){return &AscendC::pipe;}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch{unsigned value;void Copy(AscendC::LocalTensor<uint32_t> p,unsigned n){for(unsigned i=0;i<n;++i)p.SetValue(i,value);}};
template<AscendC::HardEvent E>void Sync(){
 if constexpr(E==AscendC::HardEvent::S_V)model::vectorReuse=true;
 if constexpr(E==AscendC::HardEvent::S_MTE2)model::mteReuse=true;
 if constexpr(E==AscendC::HardEvent::MTE2_S||E==AscendC::HardEvent::MTE2_V)model::Load();}
namespace smooth {
void PrepareToken(AscendC::LocalTensor<uint8_t> raw,AscendC::LocalTensor<uint8_t>,unsigned n){assert(n==3584);++model::prep;model::token=raw.ReinterpretCast<unsigned>().GetValue(0);}
float Quantize(AscendC::LocalTensor<uint8_t> out,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t> coeff,
 AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,unsigned n){
 ++model::quant;unsigned e=coeff.ReinterpretCast<unsigned>().GetValue(0);
 unsigned source=model::source,token=model::token;model::vectorWork.push_back([=]{for(unsigned b=0;b<n;++b)out.SetValue(b,model::Value(source,token,e,b));});return model::Scale(model::source,model::token,e);}
}}
namespace deep_ep::ubx_dispatch_ep16 {
namespace u=deep_ep::ubx_ep16;
constexpr unsigned kZeroSenderSeen=4096,kZeroSenderBitmap=6144;
using Bytes=AscendC::LocalTensor<uint8_t>;
void CopyInGm(uint64_t a,Bytes w,unsigned n){assert(model::mteReuse);model::Safe(w.p,n);model::input.push_back([=]{auto& b=model::gm.at(a);assert(b.size()>=n);std::memcpy(w.p,b.data(),n);});}
void ReadGm(uint64_t a,Bytes w,unsigned n){u::Sync<AscendC::HardEvent::S_MTE2>();CopyInGm(a,w,n);model::Load();}
void CopyOutGm(uint64_t a,Bytes w,unsigned n){assert(model::input.empty());model::output.push_back({a,w.p,n});}
void WaitLocalRoute(uint64_t a,unsigned n,Bytes,u::VectorEpoch& epoch){model::Flush();auto& bytes=model::gm.at(a);assert(bytes.size()>=n*512);for(unsigned f=0;f<n;++f)for(unsigned i=0;i<8;++i){unsigned v;std::memcpy(&v,bytes.data()+f*512+480+i*4,4);assert(v==epoch.value);}}
bool ValidZeroRoutes(AscendC::LocalTensor<unsigned> r,unsigned first,unsigned n){for(unsigned t=first;t<first+n;++t)for(unsigned k=0;k<8;++k)if(r.GetValue(t*8+k)<384)for(unsigned j=0;j<k;++j)if(r.GetValue(t*8+j)==r.GetValue(t*8+k))return false;return true;}
void SeedZeroSenderVector(AscendC::LocalTensor<unsigned> r,AscendC::LocalTensor<unsigned> seen,unsigned first){for(unsigned i=0;i<384;++i)seen.SetValue(i,0);for(unsigned i=0;i<first*8;++i)if(r.GetValue(i)<384){unsigned e=r.GetValue(i);seen.SetValue(e,seen.GetValue(e)+1);}}
bool ValidZeroRelayTarget(unsigned d,unsigned bs,unsigned s){return (d>>4)<384*bs&&((d>>4)/bs)%16==s&&u::zero::TwoHop(s,d&15);}
}
''' + production + r'''
using namespace deep_ep::ubx_dispatch_ep16;
void Put(unsigned long long addr,unsigned n,unsigned first){auto& b=model::gm[addr];b.assign(n,0);std::memcpy(b.data(),&first,4);}
int main(){
 for(bool shared:{true,false})for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned mode=0;mode<4;++mode){
  model::gm.clear();model::quant=model::prep=model::records=0;model::source=rank;model::shared=shared;
  unsigned epoch=mode+1,bank=mode%2;u::SmoothBankLayout mem(bs,bank,shared);
  std::array<uint64_t,16> bases;for(unsigned i=0;i<16;++i)bases[i]=uint64_t(i+1)<<44;
  std::vector<unsigned> routes(bs*8,~0U);std::array<unsigned,384> q{};
  struct Expected{uint64_t a;unsigned t,e;};std::vector<Expected> wanted;
  unsigned valid=0,nonempty=0;
  for(unsigned t=0;t<bs;++t){bool any=false;for(unsigned k=0;k<8;++k){
   if(mode==0||(mode==1&&k%3==0))continue;
   unsigned e=mode==3?(((rank/4+1+(k/2)%3)%4)*4+((rank^2)&2)+(k&1))*24+k:(t*17+k*43)%384;routes[t*8+k]=e;++valid;any=true;
   unsigned dest=e/24,slot=((e%24)*16+rank)*bs+q[e]++;
   wanted.push_back({bases[dest]+mem.recv+uint64_t(slot)*4096,t,shared?0:e});
  }nonempty+=any;}
  // Own source produces the packets. No incoming paired tasks in this run.
  auto& routeBytes=model::gm[1];routeBytes.resize(routes.size()*4);std::memcpy(routeBytes.data(),routes.data(),routeBytes.size());
  for(unsigned t=0;t<bs;++t){Put(100000+uint64_t(t)*7168,7168,t);Put(30000000+uint64_t(t)*32,32,t+1000);}
  for(unsigned e=0;e<(shared?1U:384U);++e)Put(10000000+uint64_t(e)*14336,14336,e);
  auto& frame=model::gm[bases[rank]+mem.countRecv+uint64_t(rank^2)*512];frame.assign(512,0);
  for(unsigned i=0;i<8;++i)std::memcpy(frame.data()+480+4*i,&epoch,4);
  model::gm[bases[rank]+mem.countRecv+uint64_t(rank^2)*512+96]=std::vector<uint8_t>(32);
  model::gm[bases[rank]+mem.countRecv+uint64_t(rank^2)*512+128]=std::vector<uint8_t>(bs);
  for(unsigned worker=0;worker<24;++worker){model::vectorReuse=model::mteReuse=true;std::vector<uint8_t> ub(SmoothSenderUb::bytes+32,0xa5);
   u::LocalSenderLaunchArgs args{};args.bs=bs;args.rank=rank;args.recvBases=uint64_t(bases.data());args.expertIds=1;args.hidden=100000;args.scales=10000000;args.weights=30000000;
   u::VectorEpoch ev{epoch};
   if(shared)RunSmoothSender<true>(args,worker,mem,{ub.data()},ev);else RunSmoothSender<false>(args,worker,mem,{ub.data()},ev);
   assert(model::output.empty()&&model::input.empty());for(unsigned i=SmoothSenderUb::bytes;i<ub.size();++i)assert(ub[i]==0xa5);
   for(auto& direction:AscendC::pipe.allocated)for(bool active:direction)assert(!active);
  }
  assert(model::prep==nonempty&&model::quant==(shared?nonempty:valid));
  std::map<uint64_t,std::vector<uint8_t>> expectedPackets;
  for(auto x:wanted){unsigned dest=unsigned(x.a>>44)-1;
   bool relay=u::zero::TwoHop(rank,dest);uint64_t addr=x.a;
   if(relay){unsigned k=0;
    // For expert packets e uniquely identifies original k; shared mirror ignores k.
    if(!shared){for(k=0;k<8&&routes[x.t*8+k]!=x.e;++k){}assert(k<8);}
    addr=bases[rank^2]+mem.mirror+uint64_t(shared?x.t:x.t*8+k)*4096;}
   auto& packet=model::gm.at(addr);assert(packet.size()==4096);expectedPackets[x.a]=packet;
   for(unsigned b=0;b<3584;++b)assert(packet[b/480*512+b%480]==model::Value(rank,x.t,x.e,b));
   float scale;std::memcpy(&scale,packet.data()+3808,4);assert(scale==model::Scale(rank,x.t,x.e));
   for(unsigned b=3812;b<3936;++b)assert(packet[b]==0);
   unsigned weight;std::memcpy(&weight,packet.data()+3936,4);assert(weight==x.t+1000);
   for(unsigned f=0;f<8;++f)for(unsigned i=0;i<8;++i){unsigned v;std::memcpy(&v,packet.data()+f*512+480+4*i,4);assert(v==epoch);}
  }
  // Run the paired rank with empty local routes: consume the actual first-hop
  // packets generated above, through the production relay loop and events.
  unsigned peer=rank^2;uint64_t cf=bases[peer]+mem.countRecv+uint64_t(rank)*512;
  model::gm[cf]=std::vector<uint8_t>(512);
  for(unsigned i=0;i<8;++i)std::memcpy(model::gm[cf].data()+480+4*i,&epoch,4);
  model::gm[cf+96]=std::vector<uint8_t>(32);model::gm[cf+128]=std::vector<uint8_t>(bs);
  for(unsigned t=0;t<bs;++t){unsigned mask=0;for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k];if(e<384&&u::zero::TwoHop(rank,e/24))mask|=1U<<k;}
   if(mask){unsigned bits;std::memcpy(&bits,model::gm[cf+96].data()+t/32*4,4);bits|=1U<<(t%32);std::memcpy(model::gm[cf+96].data()+t/32*4,&bits,4);}
   model::gm[cf+128][t]=mask;
  }
  model::gm[1].assign(bs*32,255);unsigned oldquant=model::quant,oldprep=model::prep;
  for(unsigned worker=0;worker<24;++worker){model::vectorReuse=model::mteReuse=true;std::vector<uint8_t> ub(SmoothSenderUb::bytes+32,0xa5);
   u::LocalSenderLaunchArgs args{};args.bs=bs;args.rank=peer;args.recvBases=uint64_t(bases.data());args.expertIds=1;args.hidden=100000;args.scales=10000000;args.weights=30000000;
   u::VectorEpoch ev{epoch};
   if(shared)RunSmoothSender<true>(args,worker,mem,{ub.data()},ev);else RunSmoothSender<false>(args,worker,mem,{ub.data()},ev);
   assert(model::output.empty()&&model::input.empty());for(unsigned i=SmoothSenderUb::bytes;i<ub.size();++i)assert(ub[i]==0xa5);
   for(auto& direction:AscendC::pipe.allocated)for(bool active:direction)assert(!active);
  }
  assert(model::quant==oldquant&&model::prep==oldprep);
  for(auto& entry:expectedPackets)assert(model::gm.at(entry.first)==entry.second);
 }
}
''')
    binary = tmp_path / 'sender'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing', '-I',
                    str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
