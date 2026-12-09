"""CPU queue-identity checks. No SDK or device claims."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[2]
class InspectionTest(unittest.TestCase):
 def test_shared_and_aliased_queues(self):
  source=r'''
#include <cassert>
#include "runtime/ep16_wave_inspection.hpp"
using namespace deepep::ep16_wave;
template<class F> void fails(F f) { bool rejected=false; try { f(); } catch(const std::exception&) { rejected=true; } assert(rejected); }
int main() {
 std::array<InspectionRow,128> rows{}; std::array<int,128> owners; owners.fill(-1);
 for(unsigned p=0;p<16;++p) for(unsigned q=0;q<8;++q) {
  auto& r=rows[p*8+q]; r={p,q,0,0,0,0,0,8};
  if(p==0 || (p<4 && q)) continue;
  unsigned owner=p<4?p-1:3+q; uint64_t addr=1000+owner*100;
  r={p,q,addr,addr+10,addr+20,addr+30,128,8};
  owners[p*8+q]=int(owner);
 }
 auto counts=ValidateInspection(rows,0,owners); assert(counts.allocated==11 && counts.active==11);
 auto saved=rows[16]; rows[16]=rows[8]; rows[16][0]=2;
 fails([&]{ValidateInspection(rows,0,owners);}); rows[16]=saved;
 rows[32][7]=32; fails([&]{ValidateInspection(rows,0,owners);}); rows[32][7]=8;
 owners[32]=4; fails([&]{ValidateInspection(rows,0,owners);}); owners[32]=3;
 auto memOwners=owners;
 for(unsigned p=1;p<16;++p)for(unsigned q=0;q<8;++q)
  memOwners[p*8+q]=(p<4 || q>=6)?-1:int(9+q);
 auto memCounts=ValidateInspection(rows,0,memOwners,3);
 assert(memCounts.allocated==11 && memCounts.active==6);
 fails([&]{ValidateInspection(rows,0,memOwners,1);});
 memOwners[32]=10;fails([&]{ValidateInspection(rows,0,memOwners,3);});
 rows[32][2]=999999; fails([&]{ValidateInspection(rows,0,owners);});
}
'''
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); (p/'test.cpp').write_text(source)
   subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-I',str(ROOT/'csrc'),str(p/'test.cpp'),'-o',str(p/'test')],check=True)
   subprocess.run([str(p/'test')],check=True)
if __name__=='__main__': unittest.main()
