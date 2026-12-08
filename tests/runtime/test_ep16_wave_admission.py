"""CPU-only compile/run test of runtime admission; not an SDK device test."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

class AdmissionTest(unittest.TestCase):
    def test_admission_and_masks(self):
        code = r'''
#include <cassert>
#include "runtime/ep16_wave_admission.hpp"
using namespace deepep::ep16_wave;
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}
int main() {
    assert(!Compact11Mode(nullptr));
    assert(!Compact11Mode("default"));
    assert(Compact11Mode("compact11"));
    rejects([] { Compact11Mode("compact12"); });
    RequireLegacyHt(false);
    rejects([] { RequireLegacyHt(true); });
    ValidateCompact11(true,16,true,false,false,false,false);
    rejects([] { ValidateCompact11(true,8,true,false,false,false,false); });
    rejects([] { ValidateCompact11(true,16,false,false,false,false,false); });
    rejects([] { ValidateCompact11(true,16,true,true,false,false,false); });
    rejects([] { ValidateCompact11(true,16,true,false,true,false,false); });
    rejects([] { ValidateCompact11(true,16,true,false,false,true,false); });
    rejects([] { ValidateCompact11(true,16,true,false,false,false,true); });
    for (unsigned r=0;r<16;++r) {
        unsigned fm=0, clos=0;
        for (unsigned p=0;p<16;++p) {
            auto m=Compact11PeerMask(r,p);
            assert(m == Compact11PeerMask(p,r));
            if(r==p) assert(m==0);
            else if(r/4==p/4) { assert(m==1); ++fm; }
            else { assert(m==255); ++clos; }
        }
        assert(fm==3 && clos==12);
    }
}
'''
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/'test.cpp').write_text(code)
            subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror',
                            '-I',str(ROOT/'csrc'),str(p/'test.cpp'),'-o',str(p/'test')],check=True)
            subprocess.run([str(p/'test')],check=True)

if __name__ == '__main__':
    unittest.main()
