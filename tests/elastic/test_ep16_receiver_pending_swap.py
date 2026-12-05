"""Actual swap-with-last loop with partial-ready scans and delayed split output copies."""
from pathlib import Path
from tests.elastic.test_ubx_ep16 import run_cpp

ROOT = Path(__file__).resolve().parents[2]


def test_actual_pending_swap_preserves_tasks_and_avoids_waiting_rewrites(tmp_path):
    text = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16/receiver_engine.h').read_text()
    loop = text[text.index('template<bool PrepareIdentity=true,class IO,class Trace,class Output>'):
                text.index('template<class IO,class Trace>\n__aicore__ inline uint32_t RunReceiverWork')]
    run_cpp(tmp_path, r'''
uint8_t* watchedPending=nullptr;uint8_t* watchedEnd=nullptr;unsigned pendingWrites=0;
namespace AscendC {
template<class T>struct LocalTensor{
 uint8_t* p;LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}
 template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{T value;std::memcpy(&value,p+i*sizeof(T),sizeof(T));return value;}
 void SetValue(unsigned i,T value)const{if(watchedPending && p>=watchedPending && p<watchedEnd)++pendingWrites;std::memcpy(p+i*sizeof(T),&value,sizeof(T));}
};
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch{};
struct Trace{template<class...T>void Mark(T...)const{}};
void PrepareReceiverTail(AscendC::LocalTensor<uint8_t>,unsigned,unsigned,unsigned,unsigned){}
struct Dma{uint8_t* dst;uint8_t* src;unsigned bytes;};
struct IO{
 uint8_t* w;uint64_t inputBase;
 unsigned counts[64]{},readyAt[64]{},loaded[64]{};
 bool ready[64]{},busy[8]{},signaled[8]{};
 uint64_t input[8]{};
 std::vector<Dma> output[8]{};
 unsigned loads=0,waits=0,records=0,active=0,overlap=0,acquires=0;
 void CompleteOutput(unsigned slot){for(auto d:output[slot])std::memcpy(d.dst,d.src,d.bytes);output[slot].clear();busy[slot]=false;}
 void Acquire(unsigned slot){assert(!signaled[slot] && !input[slot]);if(busy[slot])CompleteOutput(slot);++acquires;}
 void BeforeTail(){}
 void Load(uint64_t address,unsigned offset,unsigned channel){
   assert(offset==channel*kSlotBytes && !busy[channel] && !signaled[channel] && !input[channel]);
   unsigned physical=(address-inputBase)/kSlotBytes;assert(physical%2==1);
   unsigned task=(physical-1)/2;assert(ready[task] && !loaded[task]);++loaded[task];
   signaled[channel]=true;input[channel]=address;++active;++loads;
 }
 void WaitLoad(unsigned channel){
   assert(signaled[channel] && input[channel]);
   for(unsigned f=0;f<8;++f)std::memcpy(w+channel*kSlotBytes+f*480,reinterpret_cast<void*>(input[channel]+f*512),480);
   signaled[channel]=false;input[channel]=0;--active;++waits;
 }
 void Record(unsigned slot){assert(!busy[slot] && !signaled[slot] && output[slot].size()==2);busy[slot]=true;++records;}
 void Finish(){assert(active==0);for(unsigned slot=0;slot<8;++slot){assert(!signaled[slot] && !input[slot]);CompleteOutput(slot);}}
};
template<class T>uint64_t CheckReceiverTasks(T& io,const ReceiverLaunchArgs&,
 const AscendC::LocalTensor<uint8_t>&,const AscendC::LocalTensor<uint32_t>& pending,
 unsigned count,unsigned,VectorEpoch*,const ReceiverUbLayout&){
 assert(io.active==0);uint64_t flags=0;
 for(unsigned i=0;i<count;++i){unsigned task=pending.GetValue(i);assert(!io.loaded[task]);
   io.ready[task]=++io.counts[task]>=io.readyAt[task];
   flags|=uint64_t(io.ready[task]?255U:127U)<<(8*i);
 }return flags;
}
struct Output{
 IO& io;std::vector<uint8_t>& result;
 unsigned Row(unsigned,unsigned relative)const{return relative;}
 void operator()(unsigned,unsigned offset,unsigned count,const unsigned* rows){
   assert(count==1 && offset%kSlotBytes==0);unsigned slot=offset/kSlotBytes;
   assert(!io.signaled[slot] && !io.busy[slot] && io.output[slot].empty());
   io.overlap+=io.active!=0;
   auto* dst=result.data()+rows[0]*(kHiddenBytes+kScaleBytes);
   io.output[slot].push_back({dst,io.w+offset,kHiddenBytes});
   io.output[slot].push_back({dst+kHiddenBytes,io.w+offset+kHiddenBytes,kScaleBytes});
 }
};
''' + loop + r'''
}
int main(){
 for(unsigned bs:{32U,64U,128U,256U})for(unsigned tasks:{0U,1U,2U,3U,4U,7U,8U,9U,17U,33U})
 for(unsigned mode:{0U,1U,2U})for(uint32_t epoch:{1U,0xfffffff1U})for(bool identity:{false,true}){
   namespace u=ep16;u::ReceiverUbLayout layout(bs,1);
   std::vector<uint8_t> workspace(layout.bytes,0xa5),input((tasks*2+1)*4096,0),result(tasks*3696,0),expected(tasks*3696);
   AscendC::LocalTensor<uint8_t>w{workspace.data()};auto pending=w[layout.pending].ReinterpretCast<uint32_t>();
   auto directory=w[layout.directory].ReinterpretCast<uint32_t>();
   u::IO io{workspace.data(),uint64_t(input.data())};
   for(unsigned task=0;task<tasks;++task){
     pending.SetValue(task,task);directory.SetValue(task*4,task*2+1);directory.SetValue(task*4+1,tasks-1-task);
     directory.SetValue(task*4+2,task);directory.SetValue(task*4+3,task%8);
     io.readyAt[task]=mode==0?1U:mode==1?task%3+1U:(task%8==7?3U:1U);
     for(unsigned byte=0;byte<3840;++byte){uint8_t value=(task*13+byte*7+epoch)%251;
       input[(task*2+1)*4096+byte/480*512+byte%480]=value;
       if(byte<3696)expected[(tasks-1-task)*3696+byte]=value;
     }
     for(unsigned f=0;f<8;++f)for(unsigned k=0;k<8;++k)std::memcpy(input.data()+(task*2+1)*4096+f*512+480+k*4,&epoch,4);
   }
   u::ReceiverLaunchArgs args{};args.bs=bs;args.recvBuffer=uint64_t(input.data());
   watchedPending=workspace.data()+layout.pending;watchedEnd=watchedPending+tasks*4;pendingWrites=0;
   auto untouched=workspace;
   if(identity)u::CopyReceiverPayloads(io,args,w,layout,tasks,u::Trace{},epoch,nullptr,u::Output{io,result});
   else u::CopyReceiverPayloads<false>(io,args,w,layout,tasks,u::Trace{},epoch,nullptr,u::Output{io,result});
   io.Finish();assert(result==expected);
   assert(io.loads==tasks && io.waits==tasks && io.records==tasks && io.acquires==tasks);
   for(unsigned task=0;task<tasks;++task)assert(io.loaded[task]==1);
   assert(io.overlap==0);
   if(!identity){
      assert(pendingWrites<=tasks);
      assert(std::equal(workspace.begin()+layout.nextPending,workspace.begin()+layout.nextPending+tasks*4,untouched.begin()+layout.nextPending));
      if(mode==0)assert(pendingWrites==0);
   }
   watchedPending=watchedEnd=nullptr;
 }
}
''')
