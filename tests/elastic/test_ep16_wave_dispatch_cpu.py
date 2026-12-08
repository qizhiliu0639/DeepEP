"""Host compile and exact boundary checks for opt-in wave Dispatch layout."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[2]
class WaveDispatchLayout(unittest.TestCase):
    def test_capacity_and_legacy_abi(self):
        code = r'''
#include <cassert>
#include "deep_ep/layout/ep/dispatch_ep16.hpp"
int main() {
 using namespace deep_ep::ep16_dispatch;
 static_assert(wire::kMirrorBitmapBytes == 64);
 static_assert(ReceiverMemory(3584,512).maxTasks == 2048);
 static_assert(16ULL*512*8 == 65536);
 static_assert(DispatchBank(128,128,3584,8).end == 337652736);
 static_assert(DispatchBank(512,512,3584,8).end == 1344285696);
 for (unsigned capacity : {128U,256U,512U}) for(unsigned bank : {0U,1U}) {
   DispatchBank w(capacity,capacity,3584,8,bank,true);
   assert(w.recv == bank*kWindowBytes + (2ULL<<20));
   assert(w.end-bank*kWindowBytes <= 780ULL*1024*1024);
   assert(w.countRelay+6*512 == w.pairMask);
   assert(w.pairMask+16*512 == w.end);
   assert(w.Fits(bank));
   for(unsigned source=0;source<16;++source) {
     auto address=w.pairMask+source*512;
     assert(address+512<=w.end);
     for(unsigned token=0;token<capacity;++token)
       assert(96+(token/32)*4+4<=160);
   }
 }
}
'''
        with tempfile.TemporaryDirectory() as temp:
            src=Path(temp)/'check.cpp'; src.write_text(code)
            out=Path(temp)/'check'
            subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-include','initializer_list','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(out)],check=True)
            subprocess.run([str(out)],check=True)
if __name__ == '__main__': unittest.main()
