"""Actual Smooth sender with deferred copies and deterministic expert quantization.

Quantization arithmetic is covered separately; this checks packet/event ownership.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_expert_major_source_and_relay(tmp_path):
    text = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_smooth_send.hpp').read_text()
    production = text[text.index('namespace deep_ep::ubx_dispatch_ep16 {'):]
    expert_text = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_smooth_expert_major_send.hpp').read_text()
    expert_production = expert_text[expert_text.index('namespace deep_ep::ubx_dispatch_ep16 {'):]
    source = tmp_path / 'sender.cpp'
    source.write_text(r'''
#include <deep_ep/impls/ep/ubx_ep16/smooth_expert_buckets.h>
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
void PrepareToken(AscendC::LocalTensor<uint8_t> raw,AscendC::LocalTensor<uint8_t>,unsigned n){assert(n==3584);++model::prep;model::token=raw.ReinterpretCast<unsigned>().GetValue(0);model::source=raw.ReinterpretCast<unsigned>().GetValue(1);}
float Quantize(AscendC::LocalTensor<uint8_t> out,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t> coeff,
 AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,unsigned n){
 ++model::quant;unsigned e=coeff.ReinterpretCast<unsigned>().GetValue(0);
 unsigned source=model::source,token=model::token;model::vectorWork.push_back([=]{for(unsigned b=0;b<n;++b)out.SetValue(b,model::Value(source,token,e,b));});return model::Scale(model::source,model::token,e);}
}}
namespace deep_ep::ubx_dispatch_ep16 {
namespace u=deep_ep::ubx_ep16;
constexpr unsigned kZeroSenderSeen=4096,kZeroSenderBitmap=6144;
using Bytes=AscendC::LocalTensor<uint8_t>;
void CopyInGm(uint64_t a,Bytes w,unsigned n){assert(model::mteReuse);model::Safe(w.p,n);model::input.push_back([=]{auto it=model::gm.upper_bound(a);assert(it!=model::gm.begin());--it;auto& b=it->second;unsigned off=a-it->first;assert(b.size()>=off+n);std::memcpy(w.p,b.data()+off,n);});}
void ReadGm(uint64_t a,Bytes w,unsigned n){u::Sync<AscendC::HardEvent::S_MTE2>();CopyInGm(a,w,n);model::Load();}
void CopyOutGm(uint64_t a,Bytes w,unsigned n){assert(model::input.empty());model::output.push_back({a,w.p,n});}
void WaitLocalRoute(uint64_t a,unsigned n,Bytes,u::VectorEpoch& epoch){model::Flush();auto& bytes=model::gm.at(a);assert(bytes.size()>=n*512);for(unsigned f=0;f<n;++f)for(unsigned i=0;i<8;++i){unsigned v;std::memcpy(&v,bytes.data()+f*512+480+i*4,4);assert(v==epoch.value);}}
bool ValidZeroRoutes(AscendC::LocalTensor<unsigned> r,unsigned first,unsigned n){for(unsigned t=first;t<first+n;++t)for(unsigned k=0;k<8;++k)if(r.GetValue(t*8+k)<384)for(unsigned j=0;j<k;++j)if(r.GetValue(t*8+j)==r.GetValue(t*8+k))return false;return true;}
void SeedZeroSenderVector(AscendC::LocalTensor<unsigned> r,AscendC::LocalTensor<unsigned> seen,unsigned first){for(unsigned i=0;i<384;++i)seen.SetValue(i,0);for(unsigned i=0;i<first*8;++i)if(r.GetValue(i)<384){unsigned e=r.GetValue(i);seen.SetValue(e,seen.GetValue(e)+1);}}
bool ValidZeroRelayTarget(unsigned d,unsigned bs,unsigned s){return (d>>4)<384*bs&&((d>>4)/bs)%16==s&&u::zero::TwoHop(s,d&15);}
}
''' + production + r'''
namespace deep_ep::ubx_dispatch_ep16 {
void InitializeBf16Slots(Bytes packets,unsigned slots,u::VectorEpoch& epoch){
 for(unsigned s=0;s<slots;++s){auto p=packets[s*8192];model::Safe(p.p,8192);std::memset(p.p,0,8192);for(unsigned f=0;f<16;++f)epoch.Copy(p[f*512+480].ReinterpretCast<unsigned>(),8);}}
void StoreBf16Header(Bytes p,const unsigned* h){for(unsigned i=0;i<9;++i)p[7680].ReinterpretCast<unsigned>().SetValue(i,h[i]);}
void ReadBf16Packet(const u::LocalSenderLaunchArgs& args,unsigned t,Bytes p){
 u::Sync<AscendC::HardEvent::S_MTE2>();model::Safe(p.p,8192);
 model::input.push_back([=]{auto& raw=model::gm.at(args.hidden+uint64_t(t)*7168);auto& weight=model::gm.at(args.weights+uint64_t(t)*32);
 for(unsigned b=0;b<7168;++b)p.p[b/480*512+b%480]=raw[b];std::memcpy(p.p+7616,weight.data(),32);});}
void ReadBf16Compact(uint64_t addr,Bytes p){
 u::Sync<AscendC::HardEvent::V_MTE2>();u::Sync<AscendC::HardEvent::S_MTE2>();model::Safe(p.p,7680);
 model::input.push_back([=]{auto& raw=model::gm.at(addr);assert(raw.size()==8192);for(unsigned b=0;b<7680;++b)p.p[b]=raw[b/480*512+b%480];});
 u::Sync<AscendC::HardEvent::MTE2_V>();}
}
''' + expert_production + r'''
using namespace deep_ep::ubx_dispatch_ep16;
void Put(unsigned long long addr,unsigned n,unsigned first){auto& b=model::gm[addr];b.assign(n,0);std::memcpy(b.data(),&first,4);}
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned source=0;source<16;++source)for(unsigned mode=0;mode<4;++mode){
  model::gm.clear();model::quant=model::prep=model::records=0;
  unsigned epoch=mode+1,bank=mode%2;u::smooth::Bf16BankLayout mem(bs,bank,false);
  std::array<uint64_t,16> bases;for(unsigned i=0;i<16;++i)bases[i]=uint64_t(i+1)<<44;
  std::array<std::vector<unsigned>,2> routes;
  struct Expected{uint64_t address;unsigned source,t,e;};std::vector<Expected> wanted;
  unsigned validTotal=0;
  for(unsigned side=0;side<2;++side){unsigned rank=source^(side*2);routes[side].assign(bs*8,~0U);std::array<unsigned,384> q{};
   for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
    if(mode==0||(mode==1&&k%3==0))continue;
    unsigned e=mode==3?((t%2)*8+k)*24:(t*17+k*43)%384;
    routes[side][t*8+k]=e;++validTotal;
    unsigned slot=((e%24)*16+rank)*bs+q[e]++;
    wanted.push_back({bases[e/24]+mem.recv+uint64_t(slot)*4096,rank,t,e});
   }
   auto& r=model::gm[100+side];r.resize(bs*32);std::memcpy(r.data(),routes[side].data(),r.size());
   for(unsigned t=0;t<bs;++t){uint64_t x=100000+uint64_t(side)*1000000+uint64_t(t)*7168;
    Put(x,7168,t);std::memcpy(model::gm[x].data()+4,&rank,4);
    Put(30000000+uint64_t(side)*1000000+uint64_t(t)*32,32,t+1000+rank*10000);}
   uint64_t frame=bases[rank^2]+mem.countRecv+uint64_t(rank)*512;
   model::gm[frame]=std::vector<uint8_t>(512);for(unsigned i=0;i<8;++i)std::memcpy(model::gm[frame].data()+480+4*i,&epoch,4);
   model::gm[frame+96]=std::vector<uint8_t>(32);
   for(unsigned t=0;t<bs;++t){bool cross=false;for(unsigned k=0;k<8;++k){unsigned e=routes[side][t*8+k];cross|=e<384&&u::zero::TwoHop(rank,e/24);}
    if(cross){unsigned bits;std::memcpy(&bits,model::gm[frame+96].data()+t/32*4,4);bits|=1U<<(t%32);std::memcpy(model::gm[frame+96].data()+t/32*4,&bits,4);}}
  }
  for(unsigned e=0;e<384;++e)Put(10000000+uint64_t(e)*14336,14336,e);
  auto argsFor=[&](unsigned side){u::LocalSenderLaunchArgs a{};a.bs=bs;a.rank=source^(side*2);a.recvBases=uint64_t(bases.data());a.expertIds=100+side;
   a.hidden=100000+uint64_t(side)*1000000;a.scales=10000000;a.weights=30000000+uint64_t(side)*1000000;return a;};
  // Prime only the paired owner's real FirstHop phase so a serial host schedule
  // can execute a distributed blocking algorithm. No hand-built mirror packets.
  for(unsigned side=0;side<2;++side)for(unsigned worker=0;worker<24;++worker){
   model::vectorReuse=model::mteReuse=true;std::vector<uint8_t> ub(ExpertMajorUb::bytes+32,0xa5);auto args=argsFor(side);u::VectorEpoch ev{epoch};
   ReadGm(args.expertIds,{ub.data()},bs*32);ExpertMajorFirstHop(args,worker,mem,{ub.data()},ev);
   assert(model::output.empty()&&model::input.empty());}
  for(unsigned side=0;side<2;++side)for(unsigned worker=0;worker<24;++worker){
   model::vectorReuse=model::mteReuse=true;std::vector<uint8_t> ub(ExpertMajorUb::bytes+32,0xa5);auto args=argsFor(side);u::VectorEpoch ev{epoch};
   RunExpertMajorSender(args,worker,mem,{ub.data()},ev);
   assert(model::output.empty()&&model::input.empty());
   for(unsigned i=ExpertMajorUb::bytes;i<ub.size();++i)assert(ub[i]==0xa5);
   for(auto& direction:AscendC::pipe.allocated)for(bool active:direction)assert(!active);
  }
  assert(model::quant==validTotal&&model::prep==validTotal);
  for(auto x:wanted){auto& packet=model::gm.at(x.address);assert(packet.size()==4096);
   for(unsigned b=0;b<3584;++b)assert(packet[b/480*512+b%480]==model::Value(x.source,x.t,x.e,b));
   float scale;std::memcpy(&scale,packet.data()+3808,4);assert(scale==model::Scale(x.source,x.t,x.e));
   for(unsigned b=3812;b<3936;++b)assert(packet[b]==0);
   unsigned weight;std::memcpy(&weight,packet.data()+3936,4);assert(weight==x.t+1000+x.source*10000);
   for(unsigned b=3968;b<4064;++b)assert(packet[b]==0);
   for(unsigned f=0;f<8;++f)for(unsigned i=0;i<8;++i){unsigned v;std::memcpy(&v,packet.data()+f*512+480+i*4,4);assert(v==epoch);}
  }
 }
}
''')
    binary = tmp_path / 'sender'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing', '-I',
                    str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_actual_jit_route_selection_preserves_shared(tmp_path):
    host = (ROOT / 'csrc/kernels/ep/dispatch_smooth.hpp').read_text()
    begin = host.index('    if (!sharedSmooth) {')
    end = host.index('    deep_jit::ascend::CompilerOptions options;', begin)
    routing = host[begin:end]
    cache_name = host.split("const auto kernel = jit->compile(", 1)[1].split(", source, options);", 1)[0]
    source = tmp_path / 'jit_identity.cpp'
    source.write_text('#include <string>\n#include <cassert>\nint main(){\n'
        'for(bool sharedSmooth:{true,false}){\n'
        'std::string source="ubx_dispatch_ep16_smooth.hpp dispatch_smooth_body<false,131072> '
        'dispatch_smooth_jit dispatch_smooth_jit_sk0 SK_BIND(dispatch_smooth_jit)";\n'
        'const auto original=source;\n' + routing + '\n'
        'const std::string cacheName=' + cache_name + ';\n'
        'assert(source.find(cacheName+"_jit")!=std::string::npos);\n'
        'if(sharedSmooth)assert(source==original);else {\n'
        'assert(source.find("ubx_dispatch_ep16_smooth_expert_major.hpp")!=std::string::npos);\n'
        'assert(source.find("dispatch_smooth_expert_bucket_body<false,131072>")!=std::string::npos);\n'
        'assert(source.find("dispatch_smooth_expert_bucket_jit_sk0")!=std::string::npos);\n'
        'assert(source.find("dispatch_smooth_jit")==std::string::npos);}\n}}')
    binary = tmp_path / 'jit_identity'
    subprocess.run(['c++', '-std=c++17', str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
