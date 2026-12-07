"""Actual private profile admission and adapter stream-retention snippets."""
import ast
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_actual_profile_admission_and_macro_switch(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'csrc/ops/low_latency.cpp').read_text()
    start=text.index('        void* profile_out = nullptr;',text.index('module.def("combine_ep16_group4_fast_ubx"'))
    fragment=text[start:text.index('        const uint32_t fm_cores=',start)]
    launcher=(ROOT/'csrc/kernels/ep/combine_ep16_group4_fast.hpp').read_text()
    flag=next(l for l in launcher.splitlines() if 'if(profile_out)' in l)
    code='''#include <cstdint>
#include <string>
#include <vector>
#include <stdexcept>
#include <cassert>
struct Item{bool none;bool is_none()const{return none;}};
struct Tensors{bool present,none;bool contains(const char*)const{return present;}Item operator[](const char*)const{return {none};}};
void run(bool present,bool none,uintptr_t ptr){
 Tensors tensors{present,none};int calls=0;
 auto get=[&](const char* name,std::vector<int> shape,const char* dtype)->void*{
  ++calls;assert(std::string(name)=="profile_out"&&shape==std::vector<int>({64,56,64})&&std::string(dtype)=="int64");return reinterpret_cast<void*>(ptr);
 };
'''+fragment+'''
 assert(calls==int(present&&!none));
 struct {std::vector<std::string> extra_bisheng_flags;} options;
'''+flag+'''
 assert(options.extra_bisheng_flags.size()==(present&&!none?1U:0U));
 if(profile_out)assert(options.extra_bisheng_flags[0]=="-DDEEPEP_UBX_EP16_GROUP4_FAST_PROFILE=1");
}
int main(){run(false,false,512);run(true,true,512);run(true,false,512);
 bool rejected=false;try{run(true,false,520);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
}
'''
    src=tmp_path/'host.cpp';src.write_text(code);exe=tmp_path/'host'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)


def test_profile_kept_and_recorded_on_actual_stream():
    tree=ast.parse((ROOT/'deep_ep/backends/ubx/elastic.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='combine')
    block=next(n for n in ast.walk(fn) if isinstance(n,ast.With) and any(
        isinstance(s,ast.If) and isinstance(s.test,ast.Name) and s.test.id=='group4_fast' for s in n.body))
    start=next(i for i,n in enumerate(block.body) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='group4_fast')
    stop=next(i for i,n in enumerate(block.body[start:],start) if isinstance(n,ast.For))
    code=compile(ast.Module(body=block.body[start:stop+1],type_ignores=[]),'<actual-private-profile-retention>','exec')
    class Tensor:
        def __init__(self):self.streams=[]
        def record_stream(self,s):self.streams.append(s)
    stream=object()
    for active in (None,Tensor()):
        h=SimpleNamespace(ubx_group4_source_plan=Tensor(),ubx_group4_owner_weights=Tensor(),_ubx_group4_fast_profile=active)
        ns=dict(group4_fast=True,handle=h,tensors={'ubx_source_plan':Tensor()},biases=(),runtime=SimpleNamespace(stream=stream),torch=SimpleNamespace(Tensor=Tensor))
        exec(code,ns)
        if active is None:assert 'profile_out' not in ns['tensors']
        else:
            assert ns['tensors']['profile_out'] is active
            assert active in ns['retained'] and active.streams==[stream]
            assert ns['runtime'].notify_inflight is ns['retained']
