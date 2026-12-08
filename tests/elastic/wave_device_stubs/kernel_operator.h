// CPU syntax-only signatures, not an Ascend execution simulator.
#pragma once
#include <cstdint>
#include <cstdlib>
#define __aicore__
#define __gm__
#define __ubuf__
#define __simt_vf__
#define __launch_bounds__(x)
inline void trap(){ std::abort(); }
inline struct { unsigned x=0; } threadIdx;
struct dim3 { explicit dim3(unsigned){} };
template<auto F,class... T> void asc_vf_call(dim3,T... args){ F(args...); }
namespace AscendC {
enum class HardEvent { S_MTE2,MTE2_S,S_MTE3,MTE3_S,MTE3_MTE2,MTE2_MTE3,S_V,V_MTE3,MTE2_V,V_MTE2,V_S };
enum class CacheMode {CACHE_MODE_DISABLE}; enum class RoundMode {CAST_NONE,CAST_RINT}; enum class TPosition {VECCALC};
struct bfloat16_t { uint16_t value; }; inline constexpr int PIPE_MTE3=3,PIPE_V=2;
template<class T> struct LocalTensor { uintptr_t p=0; LocalTensor operator[](uint64_t i)const{return {p+i*sizeof(T)};} template<class U> LocalTensor<U> ReinterpretCast()const{return {p};} uintptr_t GetPhyAddr()const{return p;} void SetValue(unsigned i,T v){reinterpret_cast<T*>(p)[i]=v;} T GetValue(unsigned i)const{return reinterpret_cast<T*>(p)[i];} };
template<class T> struct GlobalTensor { void SetGlobalBuffer(T*,uint32_t=0){} void SetL2CacheHint(CacheMode){} };
template<HardEvent> void SetFlag(uint32_t){} template<HardEvent> void WaitFlag(uint32_t){}
struct DataCopyExtParams {uint32_t a,b,c,d,e;}; template<class T> struct DataCopyPadExtParams {bool a; uint32_t b,c;T d;};
template<class T> void DataCopyPad(LocalTensor<T>,GlobalTensor<T>,DataCopyExtParams,DataCopyPadExtParams<T>){}
template<class T> void DataCopy(GlobalTensor<T>,LocalTensor<T>,uint32_t){} template<class T> void DataCopy(LocalTensor<T>,GlobalTensor<T>,uint32_t){}
template<TPosition> struct TBuf {template<class T> LocalTensor<T> Get(){return {};}};
struct TPipe {template<TPosition P> void InitBuffer(TBuf<P>&,uint32_t){}};
inline uint32_t GetBlockIdx(){return 0;}
template<int> void PipeBarrier(){}
template<class T> void Duplicate(LocalTensor<T>,T,uint32_t){}
template<class T,class U> void Cast(LocalTensor<T>,LocalTensor<U>,RoundMode,uint32_t){}
template<class T> void Muls(LocalTensor<T>,LocalTensor<T>,T,uint32_t){}
template<class T> void Add(LocalTensor<T>,LocalTensor<T>,LocalTensor<T>,uint32_t){}
}
