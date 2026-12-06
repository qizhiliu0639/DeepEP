"""Actual Probe + Quant IO and engine under prefix-fenced deferred DMA.

Fused arithmetic is stubbed here; its numeric/CANN validation is separate.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_receiver_quant_pipeline_lifetimes(tmp_path):
    header=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_smooth_quant_pipeline_recv.hpp').read_text()
    actual=header[header.index('struct SmoothQuantPipelineIo'):header.index('__aicore__ inline void RunSmoothProbeQuantReceiver')]
    base=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_smooth_compact_recv.hpp').read_text()
    queue_methods=base[base.index('__aicore__ inline void EnqueueReady'):base.index('__aicore__ inline void SwapPending')]
    path=tmp_path/'pipeline.cpp'
    path.write_text((r'''
#include <deep_ep/impls/ep/ubx_ep16/quant_pipeline_receiver_engine.h>
#include <vector>
#include <map>
#include <array>
#include <cstring>
#include <cassert>
#include <functional>
#include <algorithm>
#define EP_DEVICE_ASSERT(x) assert(x)
namespace model {
struct Out{uint64_t address;uint8_t* p;unsigned n;};
std::vector<std::function<void()>> loads;unsigned loaded=0;
std::vector<Out> outputs;unsigned written=0;
std::map<uint64_t,std::vector<uint8_t>> gm;
unsigned overlaps=0,frontBeforeReuse=0,currentId=0,frontCount=0,coefficient=~0U,boundaryPending=0;
bool finishing=false;uint8_t* frontRaw=nullptr;
std::map<uint8_t*,unsigned> rawState;
void LoadTo(unsigned n){assert(n<=loads.size());while(loaded<n)loads[loaded++]();}
void WriteTo(unsigned n){assert(n<=outputs.size());while(written<n){auto o=outputs[written++];gm[o.address]=std::vector<uint8_t>(o.p,o.p+o.n);}}
void Safe(uint8_t* p,unsigned n){for(unsigned i=written;i<outputs.size();++i){auto o=outputs[i];assert(p+n<=o.p||p>=o.p+o.n);}}
}
namespace AscendC {
enum class HardEvent{MTE2_V,V_MTE2,MTE3_V,MTE2_S,V_S,V_MTE3};
struct TPipe{bool allocated[6][8]{},set[6][8]{};unsigned fence[6][8]{},frontFence[8]{};uint8_t* rawFence[8]{};
 template<HardEvent E>int AllocEventID(){for(int i=0;i<8;++i)if(!allocated[int(E)][i]){allocated[int(E)][i]=true;return i;}assert(false);return -1;}
 template<HardEvent E>void ReleaseEventID(int i){assert(allocated[int(E)][i]&&!set[int(E)][i]);allocated[int(E)][i]=false;}};
TPipe pipe;
template<HardEvent E>void SetFlag(int i){assert(pipe.allocated[int(E)][i]&&!pipe.set[int(E)][i]);pipe.set[int(E)][i]=true;
 if constexpr(E==HardEvent::MTE2_V)pipe.fence[int(E)][i]=model::loads.size();
 if constexpr(E==HardEvent::MTE3_V){pipe.fence[int(E)][i]=model::outputs.size();pipe.frontFence[i]=model::frontCount;}
 if constexpr(E==HardEvent::V_MTE2){assert(model::rawState.at(model::frontRaw)==2);pipe.rawFence[i]=model::frontRaw;}}
template<HardEvent E>void WaitFlag(int i){assert(pipe.set[int(E)][i]);pipe.set[int(E)][i]=false;
 if constexpr(E==HardEvent::MTE2_V)model::LoadTo(pipe.fence[int(E)][i]);
 if constexpr(E==HardEvent::MTE3_V){assert(model::finishing||model::frontCount>pipe.frontFence[i]);model::WriteTo(pipe.fence[int(E)][i]);}
 if constexpr(E==HardEvent::V_MTE2){assert(model::rawState.at(pipe.rawFence[i])==2);model::rawState[pipe.rawFence[i]]=3;}}
template<class T>struct LocalTensor{uint8_t* p;
 LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}
 template<class Q>LocalTensor<Q>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}
 void SetValue(unsigned i,T x)const{model::Safe(p+i*sizeof(T),sizeof(T));std::memcpy(p+i*sizeof(T),&x,sizeof(T));}};
template<class T>void Duplicate(LocalTensor<T> p,T value,unsigned n){for(unsigned i=0;i<n;++i)p.SetValue(i,value);}
template<class T>struct GlobalTensor{uint64_t addr;void SetGlobalBuffer(T* p,unsigned){addr=uint64_t(p);}};
struct DataCopyExtParams{unsigned blocks,bytes,srcGap,dstGap,reserved;};
template<class T>struct DataCopyPadExtParams{bool pad;unsigned left,right,value;};
void DataCopyPad(LocalTensor<uint8_t> dst,GlobalTensor<uint8_t> src,DataCopyExtParams p,DataCopyPadExtParams<uint8_t>){
 assert(p.blocks==16&&p.bytes==480&&p.srcGap==32&&p.dstGap==0);
 model::loads.push_back([=]{assert(!model::rawState.count(dst.p)||model::rawState[dst.p]==3);model::rawState[dst.p]=1;model::Safe(dst.p,7680);auto& packet=model::gm.at(src.addr);for(unsigned i=0;i<16;++i)std::memcpy(dst.p+i*480,packet.data()+i*512,480);});}
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch{};
template<AscendC::HardEvent E>void Sync(){
 if constexpr(E==AscendC::HardEvent::MTE2_S)model::LoadTo(model::loads.size());
}
namespace smooth {
float FusedSmoothMaximum(AscendC::LocalTensor<uint8_t> raw,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t> work,AscendC::LocalTensor<uint8_t>,unsigned h){
 assert(h==3584);assert(model::rawState.at(raw.p)==1);model::rawState[raw.p]=2;model::frontRaw=raw.p;++model::frontCount;model::overlaps+=model::loaded<model::loads.size();model::frontBeforeReuse+=model::written<model::outputs.size();
 assert(raw.ReinterpretCast<unsigned>().GetValue(1)==model::coefficient);model::currentId=raw.ReinterpretCast<unsigned>().GetValue(0);work.ReinterpretCast<unsigned>().SetValue(0,model::currentId);
 return model::currentId%5?float(model::currentId+1):0.0f;
}
void FusedSmoothNarrow(AscendC::LocalTensor<uint8_t> q,AscendC::LocalTensor<uint8_t> work,float alpha,unsigned h){
 unsigned id=work.ReinterpretCast<unsigned>().GetValue(0);assert(alpha==127.0f/float(id+1));
 for(unsigned i=0;i<h;++i)q.SetValue(i,uint8_t(id%127));
}
}}
namespace deep_ep::ubx_dispatch_ep16 {
namespace u=deep_ep::ubx_ep16;
struct CompactUb {static constexpr unsigned readyQueue=22400,raw=24576,fp32=32768,coeff=47104,work=61440,reduceScalar=90112,q=82944,scale=90144;};
struct DispatchContext{uint8_t* expand_x;uint8_t* dynamic_scales;};
struct SmoothCompactReceiverIo {
 AscendC::LocalTensor<uint8_t> w;AscendC::TPipe* pipe;DispatchContext& ctx;u::VectorEpoch& epoch;uint64_t recv;
 std::vector<unsigned> tasks,pending,next,attempts;unsigned resident=~0U,residentCalls=0,bs=32,mode=0,checks=0,firstResidentChecks=0;
 unsigned TaskSlot(unsigned i){return tasks.at(i);}
 void Resident(unsigned e){assert(model::loaded==model::loads.size());model::boundaryPending+=model::written<model::outputs.size();model::coefficient=e;resident=e;if(!residentCalls)firstResidentChecks=checks;++residentCalls;}
 void InitPending(unsigned first,unsigned count){pending.clear();for(unsigned i=0;i<count;++i)pending.push_back(first+i);}
 unsigned Pending(unsigned i){return pending.at(i);}
 void Retain(unsigned i,unsigned task){if(next.size()<=i)next.resize(i+1);next[i]=task;}
 void SwapPending(){pending=next;next.clear();}
 __READY_METHODS__
 u::smooth::CompactReady Check(const unsigned* slots,unsigned count){++checks;u::smooth::CompactReady r{};for(unsigned i=0;i<count;++i){
  auto it=std::find(tasks.begin(),tasks.end(),slots[i]);assert(it!=tasks.end());unsigned id=it-tasks.begin();
  ++attempts[id];if(mode==0 || (mode==1 && (id%3 || attempts[id]>1)) || (mode==2 && attempts[id]>1))r.words[i/4]|=65535ULL<<((i%4)*16);
 }return r;}
};
void CopyOutGm(uint64_t a,AscendC::LocalTensor<uint8_t> p,unsigned n){model::outputs.push_back({a,p.p,n});}
''' + actual + r'''
}
int main(){using namespace deep_ep::ubx_dispatch_ep16;
 for(unsigned bs:{32U,64U,128U})for(unsigned count:{0U,1U,3U,9U,17U,65U,512U})for(unsigned mode=0;mode<3;++mode)for(unsigned bank=0;bank<2;++bank){
  model::gm.clear();model::boundaryPending=0;model::coefficient=~0U;model::rawState.clear();model::frontCount=0;model::finishing=false;model::loads.clear();model::outputs.clear();model::loaded=model::written=0;model::overlaps=model::frontBeforeReuse=0;
  std::vector<uint8_t> ub(96*1024+64,0xa5);DispatchContext ctx{reinterpret_cast<uint8_t*>(0x100000000ULL),reinterpret_cast<uint8_t*>(0x200000000ULL)};u::VectorEpoch epoch;
  SmoothQuantPipelineIo io{{{ub.data()},&AscendC::pipe,ctx,epoch,0x100000+(uint64_t(bank)<<32)}};
  for(unsigned i=0;i<count;++i){unsigned e=count<=3?0:count==17?std::min(i,5U):i*6/count,slot=e*16*bs+i;io.tasks.push_back(slot);
   auto& packet=model::gm[io.recv+uint64_t(slot)*8192];packet.assign(8192,0xcc);std::memcpy(packet.data(),&i,4);std::memcpy(packet.data()+4,&e,4);}
  io.bs=bs;io.mode=mode;io.attempts.resize(count);io.Begin();u::smooth::ReceiveProbeQuantFused(io,17,count,bs);model::finishing=true;io.Finish();
  for(auto entry:model::rawState)assert(entry.second==3);
  assert(model::loaded==model::loads.size()&&model::written==model::outputs.size());
  if(!count)assert(io.residentCalls==0&&io.checks==0);
  else {assert(io.firstResidentChecks>=(count+7)/8);
   if(count<=3)assert(io.residentCalls==1); // cache retained across partial-ready passes
   if(mode==0)assert(io.checks==(count+7)/8);
   if(mode==2)assert(io.checks==2*((count+7)/8));
  }
  for(unsigned i=0;i<count;++i){auto& q=model::gm.at(uint64_t(ctx.expand_x)+uint64_t(17+i)*3584);assert(q.size()==3584);
   for(auto b:q)assert(b==(i%5?i%127:0));float d;auto& scale=model::gm.at(uint64_t(ctx.dynamic_scales)+uint64_t(17+i)*4);assert(scale.size()==4);std::memcpy(&d,scale.data(),4);
   assert(d==(i%5?1.0f/(127.0f/float(i+1)):0.0f));}
  for(unsigned i=96*1024;i<ub.size();++i)assert(ub[i]==0xa5);
  for(auto& pool:AscendC::pipe.allocated)for(bool allocated:pool)assert(!allocated);
  if(count>=65 || (count==17&&mode!=1)){assert(model::overlaps>0);assert(model::frontBeforeReuse>0);}
  if(count>=17)assert(model::boundaryPending>0);
 }
}
''').replace('__READY_METHODS__',queue_methods))
    binary=tmp_path/'pipeline'
    subprocess.run(['c++','-std=c++17','-O2','-I',str(ROOT/'deep_ep/include'),str(path),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
