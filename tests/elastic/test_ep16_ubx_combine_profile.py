"""Exercise the actual diagnostic record writer, clocks and ring addressing on CPU."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_profile_records_and_ring(tmp_path):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    (tmp_path/'kernel_operator.h').write_text(r'''
#pragma once
#include <cstdint>
#include <cstring>
#define __aicore__
#define __gm__
namespace AscendC {
inline uint64_t now=1000;
inline uint64_t GetSystemCycle(){now+=10;return now;}
enum class HardEvent{S_MTE3,MTE3_S};
template<class T> struct LocalTensor {
 uint8_t* p;
 template<class U> LocalTensor<U> ReinterpretCast()const{return {p};}
 void SetValue(uint32_t i,T v)const{reinterpret_cast<T*>(p)[i]=v;}
};
template<class T> struct GlobalTensor {
 T* p;
 void SetGlobalBuffer(T* v,uint32_t){p=v;}
};
template<class T> void DataCopy(GlobalTensor<T> g,LocalTensor<T> u,uint32_t n){std::memcpy(g.p,u.p,n*sizeof(T));}
template<HardEvent E> void SetFlag(int){}
template<HardEvent E> void WaitFlag(int){}
}
struct Pipe {
 template<AscendC::HardEvent E> int AllocEventID(){return 0;}
 template<AscendC::HardEvent E> void ReleaseEventID(int){}
};
inline Pipe* GetTPipePtr(){static Pipe p;return &p;}
''')
    code=r'''
#include <cassert>
#include <vector>
#include <deep_ep/impls/ep/ubx_combine_ep16_profile.hpp>
using namespace deep_ep::ubx_combine_ep16;
int main(){
 alignas(32) uint64_t ub[PWords]{};
 std::vector<uint64_t> gm(PRing*56*PWords,0);
 CombineProfile p;
 p.Init({reinterpret_cast<uint8_t*>(ub)},1000);
 p.Set(PGeneration,65);p.Set(PCore,23);
 p.TokenBegin(0,0,3,4);p.TokenReady(0,3,259,true);
 assert(ub[PTokenBase+2]==ub[PTokenBase+3]);
 p.TokenBegin(5,127,3,4);
 p.TokenReady(5,3,1,true);
 assert(ub[PTokenBase+5*8+2]==0);
 p.TokenReady(5,3,2,true);
 assert(ub[PTokenBase+5*8+2]>0 && ub[PTokenBase+5*8+3]==0);
 p.TokenReady(5,3,256,true);
 assert(ub[PTokenBase+5*8+3]>ub[PTokenBase+5*8+2]);
 auto begin=p.Clock();p.Probe(begin,0);
 begin=p.Clock();p.Probe(begin,1);
 p.Raw();p.Partial();p.TokenEnd(5);
 p.Export(reinterpret_cast<uint8_t*>(gm.data()),65,23);
 auto* row=gm.data()+(1*56+23)*PWords;
 assert(row[PSchema]==1 && row[PGeneration]==65 && row[PEntry]==1000);
 assert(row[PProbeCount]==2 && row[PEmptyProbeCount]==1);
 assert(row[PProbeTicks]==20 && row[PEmptyProbeTicks]==10);
 assert(row[PRawCount]==1 && row[PPartialCount]==1);
 assert(row[PTokenBase+5*8]==128);
 assert(gm[(1*56+22)*PWords]==0 && gm[(2*56+23)*PWords]==0);
}
'''
    src=tmp_path/'test.cpp';src.write_text(code)
    exe=tmp_path/'test'
    subprocess.run([compiler,'-std=c++17','-O2','-DDEEPEP_UBX_EP16_COMBINE_PROFILE=1','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
