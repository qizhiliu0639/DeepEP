"""Execute actual S2b control scheduling with sparse, drained host transfers.

The histogram substitute is a CPU oracle; no CANN intrinsic/visibility claim.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def extract(text, name):
    start = text.index('__aicore__ inline void ' + name + '(')
    opening = text.index('{', start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


def test_actual_count_producers_and_forwarders(tmp_path):
    path = ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_compact_control.hpp'
    producer = extract(path.read_text(), 'ProduceCompactCounts')
    code = r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <array>
#include <vector>
#include <map>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <cstring>
#include <cassert>
#include <algorithm>
namespace u=deep_ep::ubx_ep16;
namespace AscendC {
 enum class HardEvent {S_V,V_S};
 template<class T>struct LocalTensor {
  unsigned char* p;
  LocalTensor<T> operator[](unsigned i)const{return {p+i*sizeof(T)};}
  template<class Q>LocalTensor<Q> ReinterpretCast()const{return {p};}
  T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}
  void SetValue(unsigned i,T x)const{std::memcpy(p+i*sizeof(T),&x,sizeof(T));}
 };
}
namespace deep_ep::ubx_ep16 {
 template<AscendC::HardEvent>void Sync(){}
 struct VectorEpoch {
  unsigned epoch;
  void Copy(const AscendC::LocalTensor<unsigned>& w,unsigned n){for(unsigned i=0;i<n;++i)w.SetValue(i,epoch);}
 };
}
using Bytes=AscendC::LocalTensor<unsigned char>;
std::mutex mutex;std::condition_variable cv;
std::map<uint64_t,std::vector<unsigned char>> memory;
struct View {unsigned rank;
 void* peer_ptr(unsigned r){return reinterpret_cast<void*>(uint64_t(r+1)<<56);}
 void* local_ptr(){return peer_ptr(rank);}
};
struct DispatchContext{View view;void* expert_ids;};
void ReadGm(uint64_t address,Bytes target,unsigned n){
 if(address<(1ULL<<56)){std::memcpy(target.p,reinterpret_cast<void*>(address),n);return;}
 std::lock_guard<std::mutex> lock(mutex);assert(memory.count(address));
 assert(memory[address].size()>=n);std::memcpy(target.p,memory[address].data(),n);
}
void PublishCompactFrame(uint64_t address,unsigned n,Bytes body,Bytes ready,u::VectorEpoch& epoch){
 std::lock_guard<std::mutex> lock(mutex);assert(!memory.count(address));
 memory[address]=std::vector<unsigned char>(body.p,body.p+n);
 epoch.Copy(ready.ReinterpretCast<unsigned>(),8);
 memory[address+n]=std::vector<unsigned char>(ready.p,ready.p+32);cv.notify_all();
}
void WaitCompactFrame(uint64_t address,Bytes,u::VectorEpoch& epoch){
 std::unique_lock<std::mutex> lock(mutex);cv.wait(lock,[&]{
  if(!memory.count(address))return false;
  auto& b=memory[address];for(unsigned i=0;i<8;++i){unsigned x;std::memcpy(&x,b.data()+4*i,4);if(x!=epoch.epoch)return false;}
  return true;
 });
}
void CountCompactDestination(Bytes routes,unsigned bs,unsigned target,Bytes body){
 auto input=routes.ReinterpretCast<unsigned>();auto output=body.ReinterpretCast<unsigned>();
 for(unsigned e=0;e<24;++e)output.SetValue(e,0);
 for(unsigned i=0;i<bs*8;++i){unsigned e=input.GetValue(i);if(e>=target*24&&e<(target+1)*24)output.SetValue(e%24,output.GetValue(e%24)+1);}
}
''' + producer + r'''
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned mode=0;mode<3;++mode){
  u::CompactBankLayout mem(bs,1);memory.clear();
  std::array<std::vector<unsigned>,16> routes;
  for(unsigned s=0;s<16;++s){routes[s].resize(bs*8);
   for(unsigned i=0;i<bs*8;++i)routes[s][i]=mode==0?~0U:mode==1?0U:(s*31+i*7)%384;}
  std::vector<std::thread> threads;
  for(int s=15;s>=0;--s)for(int target=15;target>=0;--target)threads.emplace_back([&,s,target]{
   std::array<unsigned char,65536> storage{};Bytes w{storage.data()};u::VectorEpoch epoch{7};
   DispatchContext ctx{{unsigned(s)},routes[s].data()};ProduceCompactCounts(ctx,target+24,mem,w,epoch);
  });
  for(auto& t:threads)t.join();
  for(unsigned d=0;d<16;++d)for(unsigned s=0;s<16;++s){
   uint64_t address=(uint64_t(d+1)<<56)+mem.counts+s*128;
   auto& data=memory.at(address);assert(data.size()==96);
   unsigned expected[24]{};for(unsigned e:routes[s])if(e<384&&e/24==d)++expected[e%24];
   assert(std::memcmp(data.data(),expected,96)==0);
  }
  for(unsigned s=0;s<16;++s){
   auto& data=memory.at((uint64_t((s^2)+1)<<56)+mem.bitmap);assert(data.size()==32);
   unsigned bits[4]{};for(unsigned token=0;token<bs;++token)
    for(unsigned k=0;k<8;++k){unsigned e=routes[s][token*8+k];if(e<384&&u::compact::TwoHop(s,e/24))bits[token/32]|=1U<<(token%32);}
   assert(std::memcmp(data.data(),bits,16)==0);
  }
 }
}
'''
    source, binary = tmp_path / 'counts.cpp', tmp_path / 'counts'
    source.write_text(code)
    subprocess.run(['c++', '-std=c++17', '-O2', '-pthread', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=60)
