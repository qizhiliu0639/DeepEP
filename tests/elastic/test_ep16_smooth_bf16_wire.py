"""Actual BF16 packet copies/compaction and wire bounds under CPU byte model."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_bf16_wire_and_compaction(tmp_path):
    h = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_smooth_bf16_io.hpp').read_text()
    methods = h[h.index('__aicore__ inline void InitializeBf16Slots'):h.index('// Route1 adds')]
    source = tmp_path / 'wire.cpp'
    source.write_text(r'''
#include <deep_ep/impls/ep/ubx_ep16/smooth_bf16_wire.h>
#include <cassert>
#include <array>
#include <cstring>
#define __gm__
#define PIPE_V 0
namespace AscendC {
enum class HardEvent{V_S,S_MTE2,V_MTE2,MTE2_V};
template<int>void PipeBarrier(){}
template<class T>struct LocalTensor{uint8_t* p;
 LocalTensor operator[](unsigned i)const{return {p+i*sizeof(T)};}
 template<class U>LocalTensor<U> ReinterpretCast()const{return {p};}
 void SetValue(unsigned i,T v)const{std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
};
template<class T>struct GlobalTensor{T* p;unsigned n;
 void SetGlobalBuffer(T* q,unsigned count){p=q;n=count;}
 GlobalTensor operator[](unsigned i)const{assert(i<=n);return {p+i,n-i};}
};
struct DataCopyExtParams{unsigned blocks,bytes,srcStride,dstStride,reserved;};
template<class T>struct DataCopyPadExtParams{bool pad;unsigned left,right;T value;};
void DataCopyPad(LocalTensor<uint8_t> dst,GlobalTensor<uint8_t> src,DataCopyExtParams p,DataCopyPadExtParams<uint8_t> pad){
 assert(!pad.pad);
 for(unsigned i=0;i<p.blocks;++i){unsigned from=i*(p.bytes+p.srcStride),to=i*((p.bytes+31)/32*32+p.dstStride*32);
  assert(from+p.bytes<=src.n);std::memcpy(dst.p+to,src.p+from,p.bytes);}
}
template<class T>void Duplicate(LocalTensor<T> dst,T value,unsigned n){for(unsigned i=0;i<n;++i)dst.SetValue(i,value);}
}
namespace u=deep_ep::ubx_ep16;
namespace deep_ep::ubx_ep16 {
struct VectorEpoch{unsigned value;void Copy(AscendC::LocalTensor<uint32_t> dst,unsigned n){for(unsigned i=0;i<n;++i)dst.SetValue(i,value);}};
template<AscendC::HardEvent>void Sync(){}
}
''' + methods + r'''
struct Prefix {const unsigned* p;unsigned GetValue(unsigned i)const{assert(i<384);return p[i];}};
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank){
  std::array<unsigned,384> sums{};unsigned total=0;
  for(unsigned i=0;i<384;++i){total+=(i+3)%(bs/8+1);sums[i]=total;}
  Prefix prefix{sums.data()};
  for(unsigned i=0;i<384;++i){unsigned prior=i?sums[i-1]:0,n=sums[i]-prior,row=0;
   for(unsigned q=0;q<n;++q){unsigned d=u::zero::Descriptor(bs,rank,i/16,i%16,q);
    assert(u::smooth::DescriptorRow(prefix,bs,rank,i%16,d,row)&&row==prior+q);
    assert(!u::smooth::DescriptorRow(prefix,bs,rank^1,i%16,d,row));
    assert(!u::smooth::DescriptorRow(prefix,bs,rank,(i%16)^1,d,row));}
   assert(!u::smooth::DescriptorRow(prefix,bs,rank,i%16,u::zero::Descriptor(bs,rank,i/16,i%16,n),row));
  }
 }
 static_assert(u::smooth::kBf16HeaderPhysical/512==15);
 for(unsigned bs:{32U,64U,128U})for(unsigned bank:{0U,1U})for(bool dedup:{false,true}){
  u::smooth::Bf16BankLayout mem(bs,bank,dedup);
  assert(mem.recv>=uint64_t(bank)*(4ULL<<30)+32768);
  assert(mem.mirror==mem.recv+uint64_t(dedup?16:384)*bs*(dedup?8192:4096));
  assert(mem.countRecv==mem.mirror+uint64_t(bs)*8192&&mem.end<uint64_t(bank+1)*(4ULL<<30));
  assert(mem.TokenSlot(15,bs-1)+8192<=mem.mirror || !dedup);
 }
 for(unsigned epoch:{1U,2U,0xfffffffeU}){
  std::array<uint8_t,7168*2> input{};std::array<uint8_t,64> weights{};
  for(unsigned i=0;i<input.size();++i)input[i]=uint8_t(i*13+7);
  for(unsigned i=0;i<weights.size();++i)weights[i]=uint8_t(17+i*3);
  auto original=input;auto originalWeights=weights;
  std::array<uint8_t,8192*8+64> slots;slots.fill(0xa5);
  u::VectorEpoch ev{epoch};InitializeBf16Slots({slots.data()+32},8,ev);
  for(unsigned s=0;s<8;++s){auto* p=slots.data()+32+s*8192;
   u::LocalSenderLaunchArgs args{};args.hidden=uint64_t(input.data());args.weights=uint64_t(weights.data());
   ReadBf16Packet(args,s%2,{p});
   unsigned header[9]{8,15,27,39,51,63,75,87,99};StoreBf16Header({p},header);
   std::array<uint8_t,7680+64> compact;compact.fill(0x5a);
   ReadBf16Compact(uint64_t(p),{compact.data()+32});
   assert(std::memcmp(compact.data()+32,input.data()+(s%2)*7168,7168)==0);
   assert(std::memcmp(compact.data()+32+7168,weights.data()+(s%2)*32,32)==0);
   assert(std::memcmp(compact.data()+32+7200,header,36)==0);
   for(unsigned f=0;f<16;++f)for(unsigned j=0;j<8;++j){unsigned x;std::memcpy(&x,p+f*512+480+j*4,4);assert(x==epoch);}
   for(unsigned i=0;i<32;++i)assert(compact[i]==0x5a&&compact[compact.size()-32+i]==0x5a);
  }
  for(unsigned i=0;i<32;++i)assert(slots[i]==0xa5&&slots[slots.size()-32+i]==0xa5);
  assert(input==original&&weights==originalWeights);
 }
}
''')
    binary = tmp_path / 'wire'
    subprocess.run(['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
