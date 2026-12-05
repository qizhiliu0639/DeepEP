"""Execute production compact planner/scheduler against host IO; no NPU claims."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_compact_receiver_prefix_segments_and_slot_lifetime(tmp_path):
    source = tmp_path / 'receiver.cpp'
    source.write_text(r'''
#include <cassert>
#define __aicore__
#define EP_DEVICE_ASSERT(x) assert(x)
#include <deep_ep/impls/ep/ubx_ep16/compact_receiver_plan.h>
#include <array>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cstdint>
namespace u=deep_ep::ubx_ep16;
struct Shared {
 unsigned counts[16][24]{},totals[24]{},prefix[24][16]{};
 bool totalReady[24]{},prefixReady[24]{},outputs[3]{};
 unsigned long long publishedTotals[24]{};
 std::mutex mutex;std::condition_variable cv;
};
struct Control {
 Shared& s;
 unsigned Count(unsigned source,unsigned e){return s.counts[source][e];}
 unsigned CountBody(unsigned source,unsigned e){return Count(source,e);}
 void PublishTotal(unsigned e,unsigned total){
  std::lock_guard<std::mutex> lock(s.mutex);assert(!s.totalReady[e]);
  s.totals[e]=total;s.totalReady[e]=true;s.cv.notify_all();
 }
 unsigned Total(unsigned e){std::unique_lock<std::mutex> lock(s.mutex);
  s.cv.wait(lock,[&]{return s.totalReady[e];});return s.totals[e];}
 void PublishPrefix(unsigned e,const unsigned* p){std::lock_guard<std::mutex> lock(s.mutex);
  assert(s.totalReady[e]&&!s.prefixReady[e]);std::copy(p,p+16,s.prefix[e]);
  s.prefixReady[e]=true;s.cv.notify_all();}
 void PublishOutputTotals(unsigned first,const unsigned* p){std::lock_guard<std::mutex> lock(s.mutex);
  assert(first%8==0&&!s.outputs[first/8]);s.outputs[first/8]=true;
  for(unsigned i=0;i<8;++i){assert(s.totalReady[first+i]);s.publishedTotals[first+i]=p[i];}}
 void Prefix(unsigned e,unsigned source,unsigned& inclusive,unsigned& previous){
  std::unique_lock<std::mutex> lock(s.mutex);s.cv.wait(lock,[&]{return s.prefixReady[e];});
  inclusive=s.prefix[e][source];previous=source?s.prefix[e][source-1]:0;}
};
struct Payload {
 const u::CompactReceiverSegments& segments;
 std::vector<unsigned> pending,next,visits;
 std::vector<int> output;
 struct Slot{unsigned state=0,e=0,q=0,row=0;};std::array<Slot,8> slots;
 unsigned polls=0,loads=0,records=0,maxPending=0;
 explicit Payload(const u::CompactReceiverSegments& x,unsigned capacity):segments(x),output(capacity+64,-1){}
 void InitPending(unsigned n){pending.resize(n);next.resize(n);visits.resize(n);for(unsigned i=0;i<n;++i)pending[i]=i;}
 unsigned Pending(unsigned i){return pending[i];}
 void Retain(unsigned i,unsigned task){next[i]=task;}
 void SwapPending(){pending.swap(next);}
 uint64_t Check(const unsigned* e,const unsigned* q,unsigned n){
  ++polls;uint64_t flags=0;
  for(unsigned i=0;i<n;++i){unsigned segment=e[i]-segments.firstExpert;
   unsigned task=(segment?segments.ends[segment-1]:0)+q[i];
   if(++visits[task]>=1+task%3)flags|=uint64_t(255)<<(i*8);}
  return flags;
 }
 void Complete(unsigned slot){auto& v=slots[slot];assert(v.state==3);
  assert(v.row+32<output.size()-32 && output[v.row+32]==-1);
  output[v.row+32]=int(v.e*1024+v.q);v.state=0;}
 void Acquire(unsigned slot){if(slots[slot].state==3)Complete(slot);assert(slots[slot].state==0);}
 void LoadTask(unsigned e,unsigned q,unsigned slot){auto& v=slots[slot];assert(v.state==0);v.e=e;v.q=q;v.state=1;++loads;}
 void WaitLoad(unsigned slot){assert(slots[slot].state==1);slots[slot].state=2;}
 void OutputRow(unsigned slot,unsigned row){assert(slots[slot].state==2);slots[slot].row=row;}
 void Record(unsigned slot){assert(slots[slot].state==2);slots[slot].state=3;++records;
  unsigned live=0;for(auto& v:slots)live+=v.state==3;maxPending=std::max(maxPending,live);}
 void Finish(){for(unsigned i=0;i<8;++i)if(slots[i].state==3)Complete(i);}
};
int main(){
 static_assert(u::CompactReceiverUbLayout::bytes==65536);
 for(unsigned bs:{32U,64U,128U})for(unsigned mode=0;mode<4;++mode){
  Shared s;unsigned capacity=16*bs*8;
  for(unsigned source=0;source<16;++source)for(unsigned token=0;token<bs;++token)for(unsigned k=0;k<8;++k){
   if(mode==0)continue;
   unsigned e=mode==1?0:mode==2?23:(source*7+token*3+k)%24;
   ++s.counts[source][e];
  }
  std::vector<std::thread> workers;
  // Reverse launch: earlier-total waits must not prevent later owners publishing T.
  for(int e=23;e>=0;--e)workers.emplace_back([&,e]{Control io{s};u::PrepareCompactExpert(io,e,capacity);});
  for(auto& thread:workers)thread.join();
  unsigned cursor=0;
  for(unsigned e=0;e<24;++e){unsigned total=0;for(unsigned source=0;source<16;++source){
   total+=s.counts[source][e];cursor+=s.counts[source][e];assert(s.prefix[e][source]==cursor);}
   assert(s.publishedTotals[e]==total);
  }
  Control control{s};std::vector<unsigned> covered(capacity);
  for(unsigned source=0;source<16;++source)for(unsigned half=0;half<2;++half){
   auto segments=u::PrepareCompactSegments(control,source,half,capacity,bs*8);
   assert(segments.tasks<=bs*8);Payload io(segments,capacity);
   u::CopyCompactReceiverPayloads(io,segments);io.Finish();
   assert(io.records==segments.tasks&&io.loads==segments.tasks&&io.maxPending<=8);
   if(segments.tasks>=8)assert(io.maxPending==8);
   for(unsigned task=0;task<segments.tasks;++task){unsigned e,q,row;segments.Resolve(task,e,q,row);
    assert(io.output[row+32]==int(e*1024+q));assert(++covered[row]==1);}
   for(unsigned i=0;i<32;++i)assert(io.output[i]==-1&&io.output[capacity+32+i]==-1);
  }
  for(unsigned row=0;row<cursor;++row)assert(covered[row]==1);
 }
}
''')
    binary = tmp_path / 'receiver'
    subprocess.run(['c++', '-std=c++17', '-O2', '-pthread', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
