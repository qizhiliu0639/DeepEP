"""Run actual C control ablation parser and JIT flag generation."""
from pathlib import Path
import shutil,subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]
def test_control_parser_and_flag(tmp_path):
 cc=shutil.which('c++')
 if not cc:pytest.skip('requires C++17')
 text=(ROOT/'csrc/kernels/ep/combine_ep16_pair2_strict.hpp').read_text()
 parser=text[text.index('static inline uint32_t combine_ep16_pair2_strict_control_mask()'):text.index('static void launch_')]
 flag=next(x for x in text.splitlines() if 'extra_bisheng_flags.push_back' in x and 'CONTROL_MASK=' in x)
 code='#include <cstdint>\n#include <cstdlib>\n#include <string>\n#include <stdexcept>\n#include <vector>\n#include <cassert>\n'+parser
 code+='\nstd::string flags(){struct{std::vector<std::string> extra_bisheng_flags;}options;'+flag+'return options.extra_bisheng_flags.at(0);}'
 code+=r'''
 int main(){
 unsetenv("DEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK");assert(combine_ep16_pair2_strict_control_mask()==0);
 for(const char* value:{"0","1","2","3"}){setenv("DEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK",value,1);assert(combine_ep16_pair2_strict_control_mask()==std::stoul(value));assert(flags()==std::string("-DDEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK=")+value);}
 for(const char* value:{"","-1","4","01"," 1","1x","99999999999999999999"}){setenv("DEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK",value,1);bool bad=false;try{flags();}catch(const std::invalid_argument&){bad=true;}assert(bad);}
 }
'''
 src=tmp_path/'check.cpp';src.write_text(code);exe=tmp_path/'check'
 subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True)
