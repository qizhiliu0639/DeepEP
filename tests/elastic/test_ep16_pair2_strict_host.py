"""Execute private Pair2 ABI, Session and Python admission contracts."""
import ast
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_actual_abi_and_path4_pin(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'deep_ep/include/deep_ep/impls/ep/dispatch.hpp').read_text()
    begin=text.index('struct DispatchArgs {')
    abi=text[begin:text.index('\ntemplate <',begin)]
    text=(ROOT/'csrc/runtime/session.hpp').read_text()
    begin=text.index('    void pin_combine_ep16_path(')
    pin=text[begin:text.index('    uint32_t pin_combine_ep16_options(',begin)]
    code='''#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <cassert>
#define __gm__
#define EP_STATIC_ASSERT static_assert
'''+abi+'''
struct Session{uint32_t combine_ep16_path_=UINT32_MAX;void check_context(){}
'''+pin+'''};
int main(){
 assert(sizeof(DispatchArgs)==248);
 assert(offsetof(DispatchArgs,ubx_pair2_source_plan_out)==192);
 assert(offsetof(DispatchArgs,ubx_pair2_masks_out)==200);
 Session s;s.pin_combine_ep16_path(4,16);s.pin_combine_ep16_path(4,16);assert(s.combine_ep16_path_==0x310);
 for(unsigned n:{0U,15U,17U,20U,28U}){Session q;bool bad=false;try{q.pin_combine_ep16_path(4,n);}catch(const std::invalid_argument&){bad=true;}assert(bad);}
 for(unsigned path:{0U,1U,2U,3U}){bool bad=false;try{s.pin_combine_ep16_path(path,path==0?0:path==3?21:path==2?20:24);}catch(const std::runtime_error&){bad=true;}assert(bad);}
}
'''
    src=tmp_path/'abi.cpp';src.write_text(code);exe=tmp_path/'abi'
    subprocess.run([cc,'-std=c++17','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)


def test_actual_python_pair2_admission_and_snapshot():
    tree=ast.parse((ROOT/'deep_ep/backends/ubx/elastic.py').read_text())
    combine=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='combine')
    ep16=next(n for n in ast.walk(combine) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='use_ep16_mte')
    checks=[n for n in ep16.body if isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp)
            and isinstance(n.test.values[0],ast.Name) and n.test.values[0].id=='pair2_strict']
    assert len(checks)==2
    code=compile(ast.Module(body=checks,type_ignores=[]),'<actual-pair2-admission>','exec')
    h=SimpleNamespace(ubx_pair2_meta_version=1,ubx_pair2_source_plan=object(),ubx_pair2_masks=object(),ubx_direct_weights=object())
    ns=dict(pair2_strict=True,combine_mode=2,handle=h);exec(code,ns)
    for mode in (0,1):
        ns['combine_mode']=mode
        with pytest.raises(ValueError):exec(code,ns)
    ns['combine_mode']=2
    for field in vars(h):
        old=getattr(h,field);setattr(h,field,None)
        with pytest.raises(ValueError):exec(code,ns)
        setattr(h,field,old)
    class Tensor:
        def __init__(self,values):self.values=list(values)
        def clone(self):return Tensor(self.values)
    tree=ast.parse((ROOT/'deep_ep/backends/mesh_clos/elastic.py').read_text())
    snapshot=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
                  and isinstance(n.test.left,ast.Name) and n.test.left.id=='combine_path' and isinstance(n.test.ops[0],ast.In))
    x=Tensor([1,2,3]);tensors={}
    exec(compile(ast.Module(body=[snapshot],type_ignores=[]),'<actual-snapshot>','exec'),dict(combine_path='pair2_strict',tensors=tensors,topk_weights=x))
    x.values[0]=99
    assert tensors['ubx_direct_weights'].values==[1,2,3]


def test_actual_dispatch_private_bundle_admission(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'csrc/ops/low_latency.cpp').read_text()
    begin=text.index('        const bool has_pair2_plan=')
    admission=text[begin:text.index('        session.workspace();',begin)]
    code='''#include <cstdint>
#include <string>
#include <vector>
#include <stdexcept>
#include <cassert>
struct Session{unsigned pins=0;void pin_combine_ep16_path(unsigned path,unsigned fm){assert(path==4&&fm==16);++pins;}};
void test(unsigned bits,bool emit_combine_meta,bool old){
 Session session;int b=32;
 bool has_plane8_plan=old,has_owner_weights=false,has_group4_plan=false,has_group4_weights=false;
 auto has_tensor=[&](const char* key){return bool(bits&(std::string(key)=="ubx_pair2_source_plan"?1:2));};
 unsigned calls=0;
 auto get=[&](const char* key,std::vector<int> shape,const char* dtype)->void*{
  assert(std::string(dtype)=="int32");
  assert(shape==(std::string(key)=="ubx_pair2_source_plan"?std::vector<int>{b}:std::vector<int>{b,6}));
  return reinterpret_cast<void*>(uintptr_t(++calls*32));
 };
'''+admission+'''
 assert(calls==(bits==3?2U:0U));assert(session.pins==(bits==3?1U:0U));
 (void)ubx_pair2_source_plan_out;(void)ubx_pair2_masks_out;
}
int main(){for(unsigned bits=0;bits<4;++bits)for(bool meta:{false,true})for(bool old:{false,true}){
 bool bad=false;try{test(bits,meta,old);}catch(const std::invalid_argument&){bad=true;}
 assert(bad!=(bits==0 || (bits==3&&meta&&!old)));
}}
'''
    src=tmp_path/'admit.cpp';src.write_text(code);exe=tmp_path/'admit'
    subprocess.run([cc,'-std=c++17','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
