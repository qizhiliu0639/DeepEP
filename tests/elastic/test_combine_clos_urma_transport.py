"""Compile real Clos adapter against CPU API-shape stubs; not DMA validation."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_clos_urma_transport_shape(tmp_path):
    compiler=shutil.which('g++')
    if compiler is None:pytest.skip('g++ required')
    stubs=tmp_path/'stubs';stubs.mkdir()
    (stubs/'kernel_operator.h').write_text('// CPU syntax-only signatures, not an Ascend execution simulator.\n#pragma once\n#include <cstdint>\n#include <cstdlib>\n#define __aicore__\n#define __gm__\n#define __ubuf__\n#define __simt_vf__\n#define __launch_bounds__(x)\ninline void trap(){ std::abort(); }\ninline struct { unsigned x=0; } threadIdx;\nstruct dim3 { explicit dim3(unsigned){} };\ntemplate<auto F,class... T> void asc_vf_call(dim3,T... args){ F(args...); }\nenum event_t {EVENT_ID0,EVENT_ID1,EVENT_ID2,EVENT_ID3,EVENT_ID4,EVENT_ID5,EVENT_ID6,EVENT_ID7};\nnamespace AscendC {\nenum class HardEvent { S_MTE2,MTE2_S,S_MTE3,MTE3_S,MTE3_MTE2,MTE2_MTE3,S_V,V_MTE3,MTE2_V,V_MTE2,V_S,MTE3_V };\nenum class CacheMode {CACHE_MODE_DISABLE}; enum class RoundMode {CAST_NONE,CAST_RINT}; enum class TPosition {VECCALC};\nstruct bfloat16_t { uint16_t value; }; inline constexpr int PIPE_MTE3=3,PIPE_V=2;\ntemplate<class T> struct LocalTensor { uintptr_t p=0; LocalTensor operator[](uint64_t i)const{return {p+i*sizeof(T)};} template<class U> LocalTensor<U> ReinterpretCast()const{return {p};} uintptr_t GetPhyAddr()const{return p;} void SetValue(unsigned i,T v){reinterpret_cast<T*>(p)[i]=v;} T GetValue(unsigned i)const{return reinterpret_cast<T*>(p)[i];} };\ntemplate<class T> struct GlobalTensor { void SetGlobalBuffer(T*,uint32_t=0){} void SetL2CacheHint(CacheMode){} };\ntemplate<HardEvent> void SetFlag(uint32_t){} template<HardEvent> void WaitFlag(uint32_t){}\ntemplate<class T> void DataCopy(GlobalTensor<T>,LocalTensor<T>,uint32_t){} template<class T> void DataCopy(LocalTensor<T>,GlobalTensor<T>,uint32_t){}\ntemplate<TPosition> struct TBuf {template<class T> LocalTensor<T> Get(){return {};}};\nstruct TPipe {template<TPosition P> void InitBuffer(TBuf<P>&,uint32_t){}};\ninline void Trap(){std::abort();}\ninline uint32_t GetBlockIdx(){return 0;}\ntemplate<int> void PipeBarrier(){}\ntemplate<class T> void Duplicate(LocalTensor<T>,T,uint32_t){}\ntemplate<class T,class U> void Cast(LocalTensor<T>,LocalTensor<U>,RoundMode,uint32_t){}\ntemplate<class T> void Muls(LocalTensor<T>,LocalTensor<T>,T,uint32_t){}\ntemplate<class T> void Add(LocalTensor<T>,LocalTensor<T>,LocalTensor<T>,uint32_t){}\n}\n')
    (stubs/'shmem.h').write_text('#pragma once\n#include <kernel_operator.h>\nconstexpr unsigned ACLSHMEMX_UDMA_ODR_RO=0,ACLSHMEMX_UDMA_ODR_SO=1;\nstruct aclshmemx_udma_op_config_t{unsigned a,b,c,d;};\nstruct aclshmemx_submit_state_t{unsigned pending_count=0,reserved=0;};\nstruct aclshmemx_defer_t{aclshmemx_submit_state_t& s;explicit aclshmemx_defer_t(aclshmemx_submit_state_t& x):s(x){}};\nstruct aclshmemx_submit_t{aclshmemx_submit_state_t& s;explicit aclshmemx_submit_t(aclshmemx_submit_state_t& x):s(x){}};\ntemplate<class T,int P,const aclshmemx_udma_op_config_t& C,class A>void aclshmemx_udma_qp_put_nbi(T*,T*,T*,unsigned,unsigned,unsigned,unsigned,A){}\ninline void aclshmemx_udma_qp_quiet(unsigned,unsigned){}\n')
    ll=stubs/'ubx/kernels/ll_transport.h';ll.parent.mkdir(parents=True)
    ll.write_text('''#pragma once
#include <kernel_operator.h>
using GM_ADDR=uint8_t*;
namespace UbxDispatch {struct CommArgs {int rank=0,rankSize=16;GM_ADDR peerMems[16]{};};}
namespace UbxTransport {template<class T> auto Tensor(T p,bool=false){AscendC::GlobalTensor<uint8_t> t;t.SetGlobalBuffer(reinterpret_cast<uint8_t*>(p));return t;}}
''')
    source=tmp_path/'test.cpp';source.write_text('#include <ubx/kernels/combine_clos_urma_transport.h>\nint main(){return 0;}\n')
    for device in (False,True):
        subprocess.run([compiler,*(['-D__CCE_KT_TEST__'] if device else []),'-std=c++17','-Wall','-Wextra','-Werror','-fsyntax-only','-I'+str(stubs),'-I'+str(ROOT/'csrc'),str(source)],capture_output=True,text=True,check=True)
