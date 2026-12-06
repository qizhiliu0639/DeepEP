"""Actual fused VFs with sparse-lane CPU semantics, not a target CCE proof.

The mock uses target s322floatCastTrait = UNKNOWN/SAT/ZEROING/RINT,
confirmed in dav3510/kernel_operator_vec_binary_continuous_impl.h:26-27.
Sparse layout and arithmetic are modeled; target CCE compilation remains unverified.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_sparse_fused_quant_against_scalar_fp32(tmp_path):
    text=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_ep16/smooth_quant_fused.h').read_text()
    production=text[text.index('namespace deep_ep::ubx_ep16::smooth {'):]
    source=tmp_path/'fused.cpp'
    source.write_text(r'''
#include <array>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cassert>
#include <type_traits>
#include <algorithm>
#define __aicore__
#define __simd_vf__
#define __ubuf__
#define PIPE_V 0
using half=_Float16;
struct bfloat16_t{uint16_t bits;operator float()const{uint32_t b=uint32_t(bits)<<16;float v;std::memcpy(&v,&b,4);return v;}};
namespace model {bool narrow=false,scalarReady=false;unsigned packedStores=0,floatStores=0,workLoads=0,packs=0,unpacks=0;}
namespace AscendC {
enum class RoundMode{CAST_NONE,CAST_RINT,CAST_TRUNC};
enum class HardEvent{V_S};
template<int>void PipeBarrier(){}
template<class T>struct LocalTensor{uint8_t* p;uint8_t* GetPhyAddr()const{return p;}
 template<class Q>LocalTensor<Q>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{assert(model::scalarReady);T value;std::memcpy(&value,p+i*sizeof(T),sizeof(T));return value;}};
namespace MicroAPI {
enum class RegLayout{ZERO,UNKNOWN};enum class SatMode{SAT,NO_SAT};enum class MaskMergeMode{ZEROING};
struct CastTrait{RegLayout layout;SatMode sat;MaskMergeMode merge;RoundMode round;};
enum class LoadDist{DIST_NORM,DIST_UNPACK_B16};enum class StoreDist{DIST_NORM,DIST_PACK_B16};
template<class T>struct RegTensor{T v[256/sizeof(T)]{};};
struct MaskReg{unsigned n;};
template<class T>MaskReg CreateMask(){return {256/sizeof(T)};}
template<class T>MaskReg UpdateMask(uint32_t& n){unsigned k=std::min(n,unsigned(256/sizeof(T)));n-=k;return {k};}
template<class T>void Duplicate(RegTensor<T>& out,T value){for(auto& v:out.v)v=value;}
template<class T,LoadDist D=LoadDist::DIST_NORM>void LoadAlign(RegTensor<T>& out,const T* ptr){
 if constexpr(D==LoadDist::DIST_UNPACK_B16){static_assert(sizeof(T)==2);++model::unpacks;for(unsigned i=0;i<64;++i){out.v[2*i]=ptr[i];out.v[2*i+1]=T{0x7f7f};}}
 else {if(model::narrow)++model::workLoads;std::memcpy(out.v,ptr,256);}}
template<class T,StoreDist D=StoreDist::DIST_NORM>void StoreAlign(T* ptr,const RegTensor<T>& in,MaskReg mask){
 if constexpr(D==StoreDist::DIST_PACK_B16){static_assert(std::is_same_v<T,int8_t>);assert(model::narrow);++model::packedStores;
  for(unsigned i=0;i<mask.n;++i)ptr[i]=in.v[2*i];}
 else {static_assert(std::is_same_v<T,float>,"Narrow must not use dense INT8 or intermediate UB stores");assert(!model::narrow);++model::floatStores;std::memcpy(ptr,in.v,mask.n*sizeof(T));}}
template<class D,class S,const CastTrait& Trait>void Cast(RegTensor<D>& out,const RegTensor<S>& in,MaskReg mask){
 assert(Trait.merge==MaskMergeMode::ZEROING);
 if constexpr(std::is_same_v<D,float>&&std::is_same_v<S,int32_t>)assert(Trait.layout==RegLayout::UNKNOWN&&Trait.sat==SatMode::SAT&&Trait.round==RoundMode::CAST_RINT);
 else {assert(Trait.layout==RegLayout::ZERO);
  if constexpr(!(std::is_same_v<D,half>&&std::is_same_v<S,float>))assert(Trait.sat==SatMode::SAT);}
 // Poison holes deliberately: packing must select useful lanes, never rely
 // on ZEROING incidentally making unused storage zero.
 out=RegTensor<D>{};
 if constexpr(std::is_same_v<D,half>&&std::is_same_v<S,float>)
  for(unsigned i=0;i<64;++i)out.v[2*i+1]=half(19.0f);
 if constexpr(std::is_same_v<D,int8_t>&&std::is_same_v<S,half>)
  for(unsigned i=0;i<128;++i)out.v[2*i+1]=int8_t(0x5a);
 for(unsigned i=0;i<mask.n;++i){
  if constexpr(std::is_same_v<D,float>&&std::is_same_v<S,bfloat16_t>){assert(Trait.round==RoundMode::CAST_NONE);out.v[i]=float(in.v[2*i]);}
  else if constexpr(std::is_same_v<D,int32_t>&&std::is_same_v<S,float>){assert(Trait.round==RoundMode::CAST_RINT);assert(std::isfinite(in.v[i]));out.v[i]=int32_t(std::nearbyint(in.v[i]));}
  else if constexpr(std::is_same_v<D,float>&&std::is_same_v<S,int32_t>)out.v[i]=float(in.v[i]);
  else if constexpr(std::is_same_v<D,half>&&std::is_same_v<S,float>){assert(Trait.round==RoundMode::CAST_RINT&&Trait.sat==SatMode::NO_SAT);out.v[2*i]=half(in.v[i]);}
  else if constexpr(std::is_same_v<D,int8_t>&&std::is_same_v<S,half>){assert(Trait.round==RoundMode::CAST_TRUNC);assert(float(in.v[i])>=-128&&float(in.v[i])<=127);out.v[2*i]=int8_t(in.v[i]);}
  else static_assert(!sizeof(D),"Unexpected Cast route");
 }}
void Pack(RegTensor<uint16_t>& out,const RegTensor<uint32_t>& in){++model::packs;for(unsigned i=0;i<64;++i)out.v[i]=uint16_t(in.v[i]);}
void Mul(RegTensor<float>& out,const RegTensor<float>& a,const RegTensor<float>& b,MaskReg m){for(unsigned i=0;i<m.n;++i)out.v[i]=a.v[i]*b.v[i];}
void Muls(RegTensor<float>& out,const RegTensor<float>& in,float value,MaskReg m){for(unsigned i=0;i<m.n;++i)out.v[i]=in.v[i]*value;}
void Abs(RegTensor<float>& out,const RegTensor<float>& in,MaskReg m){for(unsigned i=0;i<m.n;++i)out.v[i]=std::fabs(in.v[i]);}
void Max(RegTensor<float>& out,const RegTensor<float>& a,const RegTensor<float>& b,MaskReg m){for(unsigned i=0;i<m.n;++i)out.v[i]=std::max(a.v[i],b.v[i]);}
void Select(RegTensor<float>& out,const RegTensor<float>& a,const RegTensor<float>& b,MaskReg m){for(unsigned i=0;i<64;++i)out.v[i]=i<m.n?a.v[i]:b.v[i];}
void ReduceMax(RegTensor<float>& out,const RegTensor<float>& in,MaskReg m){float maximum=0;for(unsigned i=0;i<m.n;++i)maximum=std::max(maximum,in.v[i]);out.v[0]=maximum;}
}
namespace CastParam {
// Exact alias from target dav3510 binary_continuous_impl.h:26-27.
constexpr MicroAPI::CastTrait s322floatCastTrait={MicroAPI::RegLayout::UNKNOWN,MicroAPI::SatMode::SAT,MicroAPI::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
}}
namespace deep_ep::ubx_ep16 {template<AscendC::HardEvent>void Sync(){model::scalarReady=true;}}
''' + production + r'''
float fp32(double value){volatile float rounded=float(value);return rounded;}
int nearestEven(float value){double lo=std::floor(double(value)),fraction=double(value)-lo;return int(lo+(fraction>0.5||(fraction==0.5&&std::fmod(lo,2.0)!=0)));}
uint32_t bits(float x){uint32_t v;std::memcpy(&v,&x,4);return v;}
int main(){
 constexpr unsigned H=3584;using Bytes=AscendC::LocalTensor<uint8_t>;
 for(unsigned n:{0U,1U,63U,64U,65U,H})for(unsigned mode=0;mode<8;++mode)
 for(unsigned expert=0;expert<(mode==7?384U:1U);++expert)for(unsigned seed=0;seed<(mode==7?3U:1U);++seed){
  // Input SIMD loads may read a padded 64-lane UB block; stores must stop at n.
  std::vector<uint8_t> raw((H+64)*2,0),coeff((H+64)*4,0),work((H+64)*4,0xa5),q(H+64,0xa5),scalar(32,0xa5);
  for(unsigned i=0;i<n;++i){uint16_t b=0x3f80;float s=1;
   if(mode==0)b=0;
   if(mode==1){const float ties[]={127,-127,0.5f,-0.5f,1.5f,-1.5f,2.5f,-2.5f};s=ties[i%8];}
   if(mode==2){b=i%2?0xff7f:0x7f7f;s=0.125f;}
   if(mode==3){b=i%2?0x8001:0x0001;s=0x1p120f;}
   if(mode==4){b=i%2?0x8080:0x0080;s=-0x1p120f;}
   if(mode>=5){float x=float(int((i*13+mode*19+seed*23+expert)%255)-127)/4;uint32_t xb=bits(x);assert((xb&65535)==0);b=uint16_t(xb>>16);s=(0.5f+float((i*3+mode*5+expert*5+seed)%17)/16)*(i%7?-1:1);}
   std::memcpy(raw.data()+i*2,&b,2);std::memcpy(coeff.data()+i*4,&s,4);
  }
  auto oldRaw=raw,oldCoeff=coeff;
  model::narrow=false;model::scalarReady=false;model::packedStores=model::floatStores=model::workLoads=model::packs=model::unpacks=0;
  float maximum=deep_ep::ubx_ep16::smooth::FusedSmoothMaximum(Bytes{raw.data()},Bytes{coeff.data()},Bytes{work.data()},Bytes{scalar.data()},n);
  float expectedMax=0;std::vector<float> product(n);
  for(unsigned i=0;i<n;++i){uint16_t b;float s;std::memcpy(&b,raw.data()+i*2,2);std::memcpy(&s,coeff.data()+i*4,4);uint32_t expanded=uint32_t(b)<<16;float x;std::memcpy(&x,&expanded,4);
   product[i]=fp32(double(x)*double(s));expectedMax=std::max(expectedMax,std::fabs(product[i]));float actual;std::memcpy(&actual,work.data()+i*4,4);assert(bits(actual)==bits(product[i]));}
  assert(bits(maximum)==bits(expectedMax));
  float alpha=maximum>0?127.0f/maximum:0,scale=maximum>0?1.0f/alpha:0;
  float expectedAlpha=maximum>0?fp32(127.0/double(expectedMax)):0,expectedScale=maximum>0?fp32(1.0/double(expectedAlpha)):0;
  assert(bits(alpha)==bits(expectedAlpha)&&bits(scale)==bits(expectedScale));assert(std::isfinite(alpha));
  auto workBefore=work;model::narrow=true;
  deep_ep::ubx_ep16::smooth::FusedSmoothNarrow(Bytes{q.data()},Bytes{work.data()},alpha,n);
  for(unsigned i=0;i<n;++i)assert(int(int8_t(q[i]))==nearestEven(fp32(double(product[i])*double(expectedAlpha))));
  for(unsigned i=n;i<q.size();++i)assert(q[i]==0xa5);
  for(unsigned i=n*4;i<work.size();++i)assert(work[i]==0xa5);
  for(unsigned i=4;i<scalar.size();++i)assert(scalar[i]==0xa5);
  assert(raw==oldRaw&&coeff==oldCoeff&&work==workBefore);
  unsigned blocks=(n+63)/64;
  assert(model::floatStores==blocks+1&&model::packedStores==blocks&&model::packs==blocks&&model::unpacks==blocks&&model::workLoads==blocks);
 }
}
''')
    binary=tmp_path/'fused'
    subprocess.run(['c++','-std=c++17','-O2','-fno-strict-aliasing','-ffp-contract=off','-Wall','-Wextra','-Werror',str(source),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
