"""Native admission of real token plans and malformed readiness/range contracts."""
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest

ROOT=Path(__file__).resolve().parents[2]
package=types.ModuleType('native_token_package');package.__path__=[str(ROOT/'deep_ep')]
sys.modules[package.__name__]=package
spec=importlib.util.spec_from_file_location('native_token_package.ep16_token_plan',ROOT/'deep_ep/ep16_token_plan.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)


def fixture(bs):
    ranks=[[[((s+t+k*3)%16) for k in range(8)] for t in range(bs)] for s in range(16)]
    weights=[[[0.125]*8 for _ in range(bs)] for _ in range(16)]
    rows=[[] for _ in range(16)]
    for s in range(16):
        for t in range(bs):
            for k,rank in enumerate(ranks[s][t]):rows[rank].append((s,t,k,len(rows[rank])))
    return ranks,weights,rows


class NativeTokenAdmission(unittest.TestCase):
    def test_production_and_corruption(self):
        cpp=r'''#include <fstream>
        #include "runtime/ep16_token_plan_validation.hpp"
        int main(int n,char**v){using namespace deepep::token_host;Plan p;std::ifstream f(v[1],std::ios::binary);f.read((char*)&p.required,8);f.read((char*)&p.config,sizeof(p.config));p.sends.resize(p.config.sendCount);p.tasks.resize(p.config.taskCount);f.read((char*)p.sends.data(),p.sends.size()*sizeof(t::Send));f.read((char*)p.tasks.data(),p.tasks.size()*sizeof(t::Task));f.read((char*)p.ranges.data(),sizeof(p.ranges));try{Validate(p,p.config.rank,p.required);return n==2?0:2;}catch(const std::invalid_argument&){return n==3?0:3;}}'''
        with tempfile.TemporaryDirectory() as td:
         td=Path(td);(td/'test.cpp').write_text(cpp);subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-I'+str(ROOT/'csrc'),'-I'+str(ROOT/'deep_ep/include'),str(td/'test.cpp'),'-o',str(td/'test')],check=True)
         count=0
         for bs in (256,512):
          r,w,rows,*_=fixture(bs)
          for p in m.prepare(r,w,rows):
           sends=[];tasks=[];ranges=[]
           for core in range(56):
            sb=len(sends);tb=len(tasks)
            for s in p.fm_sends:
             if s.owner==core:sends.append(struct.pack('<4Q8I',s.destination,s.source_row,0,s.remote_ready,s.peer,0,s.owner,0,0,0,0,0))
            for s in p.clos_sends:
             if s.owner==core:sends.append(struct.pack('<4Q8I',s.destination,s.source,s.local_ready,s.remote_ready,s.peer,1,s.owner,s.lane,0,0,0,0))
            for t in p.partial_tasks+p.final_tasks:
             if t.owner!=core:continue
             ins=b''.join(struct.pack('<QQfIII',i.address,i.ready or 0,i.weight,int(i.kind=='expert'),0,0) for i in t.inputs)+bytes((8-len(t.inputs))*32)
             tasks.append(ins+struct.pack('<QQ12I',t.destination,t.local_ready or 0,len(t.inputs),t.owner,t.final,t.token,*([0]*8)))
            ranges.append(struct.pack('<8I',sb,len(sends)-sb,tb,len(tasks)-tb,0,0,0,0))
           cfg=struct.pack('<8I8Q',1,p.rank,512,p.bs,len(sends),len(tasks),4*512*8+6*512,0,p.layout.bank_bytes,p.layout.control,*([0]*6))
           data=struct.pack('<Q',p.layout.required_bytes)+cfg+b''.join(sends+tasks+ranges);(td/'plan').write_bytes(data)
           subprocess.run([str(td/'test'),str(td/'plan')],check=True);count+=1
           for off,fmt,value in [(8+12,'<I',255),(8+96+24,'<Q',p.layout.flags+32),(len(data)-56*32+4,'<I',16385)]:
            bad=bytearray(data);struct.pack_into(fmt,bad,off,value);(td/'plan').write_bytes(bad);subprocess.run([str(td/'test'),str(td/'plan'),'bad'],check=True)
         self.assertEqual(count,32)

if __name__=='__main__':unittest.main()
