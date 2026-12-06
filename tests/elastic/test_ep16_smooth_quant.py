"""Execute actual PR74-derived helper in a CPU arithmetic model, not CCE.

The oracle uses explicit FP32 rounding and nearest-even integer rounding.
Nonfinite products/alpha have no portable C++ integer conversion oracle.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_smooth_quant_arithmetic(tmp_path):
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16/smooth_quant.hpp').read_text()
    production = header[header.index('namespace deep_ep::ubx_ep16::smooth {'):]
    source = tmp_path / 'smooth.cpp'
    source.write_text(r'''
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <type_traits>
#define __aicore__
#define __ubuf__
#define __simd_vf__
#define PIPE_V 0
#define PAT_ALL 0
using half=_Float16;
struct bfloat16_t{uint16_t bits;operator float()const{uint32_t b=uint32_t(bits)<<16;float f;std::memcpy(&f,&b,4);return f;}};
struct vector_float{float v[64]{};};
struct Mask{unsigned n;};
Mask asc_create_mask_b32(int){return {64};}
Mask asc_update_mask_b32(uint32_t& n){unsigned count=std::min(n,64U);n-=count;return {count};}
void asc_duplicate_scalar(vector_float& d,float f,Mask m){for(unsigned i=0;i<m.n;++i)d.v[i]=f;}
void asc_loadalign(vector_float& d,const float* p){std::memcpy(d.v,p,256);}
void asc_storealign(float* p,vector_float a,Mask m){std::memcpy(p,a.v,m.n*4);}
void asc_mul(vector_float& d,vector_float a,vector_float b,Mask m){for(unsigned i=0;i<m.n;++i)d.v[i]=a.v[i]*b.v[i];}
void asc_abs(vector_float& d,vector_float a,Mask m){for(unsigned i=0;i<m.n;++i)d.v[i]=std::fabs(a.v[i]);}
void asc_max(vector_float& d,vector_float a,vector_float b,Mask m){for(unsigned i=0;i<m.n;++i)d.v[i]=std::max(a.v[i],b.v[i]);}
void asc_reduce_max(vector_float& d,vector_float a,Mask m){float x=0;for(unsigned i=0;i<m.n;++i)x=std::max(x,a.v[i]);d.v[0]=x;}
namespace model{unsigned vs=0,sv=0;bool scalar=false;std::vector<int> casts;}
namespace AscendC {
enum class HardEvent{V_S,S_V};enum class RoundMode{CAST_NONE,CAST_RINT,CAST_ROUND,CAST_TRUNC};
template<int>void PipeBarrier(){}
template<class T>struct LocalTensor{uint8_t* p;uint8_t* GetPhyAddr()const{return p;}
 template<class Q>LocalTensor<Q>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{assert(model::scalar);T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}};
template<class D,class S>void Cast(LocalTensor<D> d,LocalTensor<S> s,RoundMode mode,unsigned n){
 model::casts.push_back(int(mode));
 // Snapshot ensures in-place FP32->INT32 aliasing is interpreted bytewise.
 std::vector<S> in(n);std::memcpy(in.data(),s.p,n*sizeof(S));
 for(unsigned i=0;i<n;++i){float f=float(in[i]);D out;
  if constexpr(std::is_same_v<D,int32_t>){assert(mode==RoundMode::CAST_RINT);assert(std::isfinite(f));out=int32_t(std::nearbyint(f));}
  else if constexpr(std::is_same_v<D,int8_t>){assert(mode==RoundMode::CAST_TRUNC);assert(f>=-128&&f<=127);out=int8_t(f);}
  else out=D(f);
  std::memcpy(d.p+i*sizeof(D),&out,sizeof(D));
 }}
template<class T>void Duplicate(LocalTensor<T> d,T v,unsigned n){for(unsigned i=0;i<n;++i)std::memcpy(d.p+i*sizeof(T),&v,sizeof(T));}
void Muls(LocalTensor<float> d,LocalTensor<float> s,float alpha,int n){assert(model::sv);for(int i=0;i<n;++i){float x;std::memcpy(&x,s.p+i*4,4);x*=alpha;std::memcpy(d.p+i*4,&x,4);}}
void SetDeqScale(half f){assert(f==half(1));}
}
namespace deep_ep::ubx_ep16{template<AscendC::HardEvent E>void Sync(){
 if constexpr(E==AscendC::HardEvent::V_S){++model::vs;model::scalar=true;}else ++model::sv;
}}
''' + production + r'''
float fp32(double x){volatile float f=float(x);return f;}
int nearestEven(float x){double low=std::floor(double(x)),r=double(x)-low;return int(low+(r>0.5||(r==0.5&&std::fmod(low,2.0)!=0)));}
uint16_t bf(float x){uint32_t b;std::memcpy(&b,&x,4);assert(!(b&65535));return uint16_t(b>>16);}
int main(){
 constexpr unsigned H=3584;using Bytes=AscendC::LocalTensor<uint8_t>;
 for(unsigned n:{0U,1U,63U,64U,65U,H})for(unsigned mode=0;mode<6;++mode){
  // 64-lane input load padding is real UB capacity, not output capacity.
  std::vector<uint8_t> raw((H+64)*2),token((H+64)*4),smooth((H+64)*4),work((H+64)*4),halfbuf((H+64)*2),q(H+64,0xa5),scalar(32,0xa5);
  for(unsigned i=0;i<n;++i){float x=float(int(i%255)-127),s=(i%3==0)?-0.5f:1.25f;
   if(mode==0)x=0;
   if(mode==1){x=1;s=i%4==0?127.0f:i%4==1?0.5f:i%4==2?1.5f:-2.5f;}
   if(mode==2){x=i%2? -1.0f:1.0f;s=0;}
   if(mode==3){uint16_t bits=i%2?0xff7f:0x7f7f;std::memcpy(raw.data()+2*i,&bits,2);s=0.125f;std::memcpy(smooth.data()+4*i,&s,4);continue;}
   if(mode==4){uint16_t bits=i%2?0x8080:0x0080;std::memcpy(raw.data()+2*i,&bits,2);s=0x1p120f;std::memcpy(smooth.data()+4*i,&s,4);continue;}
   if(mode==5){x=i%2?-127.0f:127.0f;s=1;}
   uint16_t bits=bf(x);std::memcpy(raw.data()+i*2,&bits,2);std::memcpy(smooth.data()+4*i,&s,4);
  }
  auto rawBefore=raw,smoothBefore=smooth;model::vs=model::sv=0;model::scalar=false;model::casts.clear();
  deep_ep::ubx_ep16::smooth::PrepareToken(Bytes{raw.data()},Bytes{token.data()},n);
  auto tokenBefore=token;
  float d=deep_ep::ubx_ep16::smooth::Quantize(Bytes{q.data()},Bytes{token.data()},Bytes{smooth.data()},Bytes{work.data()},Bytes{halfbuf.data()},Bytes{scalar.data()},n);
  float maximum=0;std::vector<float> y(n);
  for(unsigned i=0;i<n;++i){uint16_t bits;float s;std::memcpy(&bits,raw.data()+2*i,2);std::memcpy(&s,smooth.data()+4*i,4);
   uint32_t expanded=uint32_t(bits)<<16;float x;std::memcpy(&x,&expanded,4);y[i]=fp32(double(x)*double(s));maximum=std::max(maximum,std::fabs(y[i]));}
  float alpha=maximum>0?fp32(127.0/double(maximum)):0,expected=maximum>0?fp32(1.0/double(alpha)):0;
  assert(std::memcmp(&d,&expected,4)==0);assert(model::vs==1&&model::sv==unsigned(maximum>0));
  for(unsigned i=0;i<n;++i){int value=maximum>0?nearestEven(fp32(double(y[i])*double(alpha))):0;assert(int(int8_t(q[i]))==value);}
  for(unsigned i=n;i<q.size();++i)assert(q[i]==0xa5);
  for(unsigned i=4;i<32;++i)assert(scalar[i]==0xa5);
  assert(raw==rawBefore&&smooth==smoothBefore&&token==tokenBefore);
  std::vector<int> chain=maximum>0?std::vector<int>{0,1,2,3}:std::vector<int>{0,3};assert(model::casts==chain);
 }
}
''')
    binary = tmp_path / 'smooth'
    subprocess.run(['c++', '-std=c++17', '-O2', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror', str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
