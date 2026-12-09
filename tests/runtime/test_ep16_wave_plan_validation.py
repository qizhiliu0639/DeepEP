"""Compile native admission and reject damaged production planner descriptors."""
import importlib.util
import pathlib
import struct
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('wave_plan', ROOT/'deep_ep/ep16_wave_plan.py')
import sys
plan = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plan
spec.loader.exec_module(plan)

class NativeAdmission(unittest.TestCase):
    def test_production_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            cpp = tmp/'test.cpp'
            cpp.write_text(r'''
#include <fstream>
#include <iterator>
#include "runtime/ep16_wave_plan_validation.hpp"
int main(int argc,char**argv){
 using namespace deepep::wave_host;
 std::ifstream f(argv[1],std::ios::binary); Plan p;
 f.read(reinterpret_cast<char*>(&p.required),8);
 auto read=[&](){uint64_t n;f.read(reinterpret_cast<char*>(&n),8);std::string s(n,'\0');f.read(s.data(),n);return s;};
 p.config=Decode<w::Config>(read()).at(0);p.sends=Decode<w::Send>(read());p.tasks=Decode<w::Task>(read());
 p.sendRanges=Decode<w::Range>(read());p.taskRanges=Decode<w::Range>(read());p.incoming=Decode<w::Link>(read());p.outgoing=Decode<w::Link>(read());
 try{Validate(p,p.config.rank,p.required);return argc==2?0:3;}catch(const std::invalid_argument&){return argc==3?0:2;}
}
''')
            subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror', '-I'+str(ROOT/'csrc'), '-I'+str(ROOT/'deep_ep/include'),str(cpp),'-o',str(tmp/'test')],check=True)
            ranks = [[[((s+t+k*3)%16) for k in range(8)] for t in range(2)] for s in range(16)]
            weights = [[[0.125]*8 for _ in range(2)] for _ in range(16)]
            rows=[[] for _ in range(16)]
            for s in range(16):
                for t in range(2):
                    for k,r in enumerate(ranks[s][t]):rows[r].append((s,t,k,len(rows[r])))
            def run(p, bad=False, override=None):
                parts=[getattr(p,k) for k in ('config','sends','tasks','send_ranges','task_ranges','incoming','outgoing')]
                if override:parts[override[0]]=override[1]
                data=struct.pack('<Q',p.required_bytes)+b''.join(struct.pack('<Q',len(v))+v for v in parts)
                path=tmp/'plan';path.write_bytes(data)
                subprocess.run([str(tmp/'test'),str(path)]+(['bad'] if bad else []),check=True)
            for topology in ('direct','4x4','reduce8','pairfold'):
                for fm,clos in [('urma','urma'),('mem','mem'),('mem','urma')]:
                    for p in plan.prepare(topology,ranks,weights,rows,fm=fm,clos=clos):run(p)
            for fixed in (True,False):
                for stride in (7168,8192):
                    for p in plan.prepare('4x4',ranks,weights,rows,fm='mem',clos='mem_ub',fixed_owner=fixed,stride=stride,capacity=128):run(p)
            for wave in (128,256):
                for p in plan.prepare('direct',ranks,weights,rows,wave_tokens=wave,clos_owners=8):run(p)
            r=[[[((source+token+k*3)%16) for k in range(8)] for token in range(256)] for source in range(16)]
            w=[[[0.125]*8 for _ in range(256)] for _ in range(16)]
            expanded=[[] for _ in range(16)]
            for source in range(16):
                for token in range(256):
                    for k,rank in enumerate(r[source][token]):
                        expanded[rank].append((source,token,k,len(expanded[rank])))
            for candidate in plan.prepare('4x4',r,w,expanded,wave_tokens=16,clos_owners=6):
                run(candidate)
                cfg=bytearray(candidate.config)
                struct.pack_into('<I',cfg,4*4,512)
                run(candidate,True,(0,cfg))
                cfg=bytearray(candidate.config)
                struct.pack_into('<I',cfg,4,2)
                run(candidate,True,(0,cfg))
            p=plan.prepare('direct',ranks,weights,rows)[0]
            self.assertEqual(struct.unpack_from('<I',p.config)[0],4)
            # ABI v1/v2/v3 lack the new status-summary contract and must fail admission.
            for abi in (1,2,3,999):
                config=bytearray(p.config);struct.pack_into('<I',config,0,abi);run(p,True,(0,config))
            config=bytearray(p.config);struct.pack_into('<I',config,16*4,1);run(p,True,(0,config))
            # A continuous range table that assigns a final task to the reserved
            # coordinator is rejected even though its descriptors are valid.
            cfg=struct.unpack('<24I',p.config);ranges=bytearray(p.task_ranges)
            counts=[struct.unpack_from('<II',ranges,i*8)[1] for i in range(56*32)]
            source=next(i for i,n in enumerate(counts) if n)
            counts[cfg[8]*32+16]=counts[source];counts[source]=0
            begin=0
            for i,n in enumerate(counts):struct.pack_into('<II',ranges,i*8,begin,n);begin+=n
            run(p,True,(4,ranges))
            ranges=bytearray(p.send_ranges);struct.pack_into('<I',ranges,0,1);run(p,True,(3,ranges))
            tasks=bytearray(p.tasks);struct.pack_into('<I',tasks,136,9);run(p,True,(2,tasks))

if __name__=='__main__':unittest.main()
