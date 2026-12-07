"""Capacity parser and Session lifetime prevent mixed symmetric bank layouts."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_native_capacity_parser_and_session(tmp_path):
 cc=shutil.which('c++')
 if not cc:pytest.skip('requires C++17')
 text=(ROOT/'csrc/kernels/ep/dispatch.hpp').read_text()
 parser=text[text.index('inline uint32_t group4_fast_max_bs()'):text.index('inline uint32_t group4_fast_dispatch_mask()')]
 text=(ROOT/'csrc/runtime/session.hpp').read_text()
 method=text[text.index('    void pin_combine_ep16_path('):text.index('    uint32_t pin_combine_ep16_options(')]
 code='#include <cstdint>\n#include <cstdlib>\n#include <string>\n#include <stdexcept>\n#include <cassert>\n'+parser+'struct Session{uint32_t combine_ep16_path_=UINT32_MAX;void check_context(){}\n'+method+'};\n'+r'''
 int main(){
  unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS");assert(group4_fast_max_bs()==128U);
  for(const char* v:{"128","512"}){
   setenv("DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS",v,1);auto cap=group4_fast_max_bs();assert(cap==std::stoul(v));
   Session s;s.pin_combine_ep16_path(3,21,0,cap);s.pin_combine_ep16_path(3,21,0,cap);
   bool bad=false;try{s.pin_combine_ep16_path(3,21,0,cap==512?128:512);}catch(const std::runtime_error&){bad=true;}assert(bad);
  }
  for(const char* v:{"","256","1024","0512"," 512","512x","-1"}){
   setenv("DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS",v,1);bool bad=false;try{group4_fast_max_bs();}catch(const std::invalid_argument&){bad=true;}assert(bad);
  }
  for(uint32_t p:{0U,1U,2U}){Session s;bool bad=false;try{s.pin_combine_ep16_path(p,p==0?0:p==1?24:20,0,512);}catch(const std::invalid_argument&){bad=true;}assert(bad);}
 }
 '''
 src=tmp_path/'test.cpp';src.write_text(code);exe=tmp_path/'test'
 subprocess.run([cc,'-std=c++17','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True)

def test_python_capacity_handle_contract(monkeypatch):
 tree=ast.parse((ROOT/'deep_ep/backends/ubx/elastic.py').read_text())
 names={'_parse_group4_max_bs','_parse_group4_sameplane','_check_group4_sameplane'}
 ns={'os':os};exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'adapter','exec'),ns)
 class Handle:ubx_group4_sameplane=0;ubx_group4_max_bs=512
 monkeypatch.setenv('DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS','512')
 assert ns['_check_group4_sameplane'](Handle())==0
 monkeypatch.setenv('DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS','128')
 with pytest.raises(ValueError):ns['_check_group4_sameplane'](Handle())
 monkeypatch.setenv('DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS','256')
 with pytest.raises(ValueError):ns['_parse_group4_max_bs']()


def test_official_st_largebs_admission_is_opt_in(monkeypatch):
 from types import SimpleNamespace
 tree=ast.parse((ROOT/'tests/elastic/test_ep_low_latency.py').read_text())
 fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_args')
 begin=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='m')
 end=next(i for i,n in enumerate(fn.body[begin:],begin) if isinstance(n,ast.If) and any(isinstance(x,ast.Attribute) and x.attr=='hidden' for x in ast.walk(n.test)))
 code=compile(ast.Module(body=fn.body[begin:end],type_ignores=[]),'real-st-admission','exec')
 args=SimpleNamespace(num_tokens=512,num_max_tokens_per_rank=512,backend='rdma',hidden=3584,num_topk=8,num_experts=384,dtype='fp8')
 ns={'args':args,'world':16,'os':os}
 monkeypatch.setenv('DEEPEP_UBX_EP16_COMBINE_PATH','group4_fast');monkeypatch.setenv('DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS','512');exec(code,ns)
 for b in (128,256,512):args.num_tokens=b;exec(code,ns)
 args.num_tokens=512
 for cap in ('128','256'):
  monkeypatch.setenv('DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS',cap)
  with pytest.raises(ValueError):exec(code,ns)
 monkeypatch.setenv('DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS','512')
 for path in ('pair','direct','plane8'):
  monkeypatch.setenv('DEEPEP_UBX_EP16_COMBINE_PATH',path)
  with pytest.raises(ValueError):exec(code,ns)
