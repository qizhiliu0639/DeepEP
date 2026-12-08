"""Registered source bounds and storage-lease lifetime (no NPU)."""
from pathlib import Path
import subprocess


def test_bounds_and_alias_lease(tmp_path):
    root=Path(__file__).resolve().parents[2]
    source=tmp_path/'view.cpp'
    source.write_text(r'''
#include <cassert>
#include "runtime/ep16_wave_expert_view.hpp"
using namespace deepep::wave_host;
int main() {
 const uint64_t gib=1ULL<<30, required=gib+58*(1ULL<<20);
 assert(ExpertViewBytes(65536,required,8*gib)==65536ULL*7168);
 assert(ExpertViewBytes(0,required,required)==0);
 for(auto rows:{65537ULL,~0ULL}) {bool failed=false;
 try{ExpertViewBytes(rows,required,8*gib);}catch(const std::invalid_argument&){failed=true;}
 assert(failed);}
 bool failed=false;try{ExpertViewBytes(1,required,required);}catch(const std::invalid_argument&){failed=true;}assert(failed);
 failed=false;try{ExpertViewBytes(1,4*gib,8*gib);}catch(const std::invalid_argument&){failed=true;}assert(failed);
 auto count=std::make_shared<std::atomic<uint32_t>>(0);
 auto storage=std::make_shared<ExpertViewLease>(count);assert(*count==1);
 auto alias=storage;storage.reset();assert(*count==1);alias.reset();assert(*count==0);
}
''')
    binary=tmp_path/'view'
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-I'+str(root/'csrc'),str(source),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
