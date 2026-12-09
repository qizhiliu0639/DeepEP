"""Token device API shape only; these CPU stubs do not model DMA ordering."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('device_pass',[False,True])
def test_token_header_api_shape(tmp_path,device_pass):
    compiler=shutil.which('g++')
    if compiler is None:pytest.skip('g++ required')
    source=tmp_path/'token.cpp'
    source.write_text('#include <deep_ep/impls/ep/ubx_combine_ep16_token_kernel.hpp>\nvoid construct(){deep_ep::ep16_token::Kernel kernel;(void)kernel;}\n')
    subprocess.run([compiler,*(['-D__CCE_KT_TEST__'] if device_pass else []),'-std=c++17','-Wall','-Wextra','-Werror','-fsyntax-only',
                    '-I'+str(ROOT/'tests/elastic/wave_device_stubs'),'-I'+str(ROOT/'deep_ep/include'),str(source)],check=True,capture_output=True,text=True)

def test_token_sdk_actions_cover_payload_epoch_and_reuse(tmp_path):
    """Verify defer/submit byte counts, explicit QP and batch-state reuse."""
    compiler=shutil.which('g++')
    if compiler is None:pytest.skip('g++ required')
    stubs=ROOT/'tests/elastic/wave_device_stubs'
    source=tmp_path/'so.cpp'
    source.write_text('''
#include <cassert>
#include <deep_ep/impls/ep/ubx_combine_ep16_token_transport.hpp>
using namespace deep_ep::ep16_token_transport;
int main(){
 alignas(64) uint8_t scratch[kUrmaScratch]{};
 UrmaBatch u;u.Init(0x100000,0,21,3,{reinterpret_cast<uintptr_t>(scratch)},Layout(Topology::Group4));
 u.EnqueuePut(4,0,0x200000,kRowBytes);u.PublishWave(4,128,1,{});u.QuietAll();
 assert(wave_stub::so==1 && wave_stub::quiets==1);
 assert(token_stub::deferred==1 && token_stub::submitted==1);
 assert(token_stub::payload_bytes==7168 && token_stub::marker_bytes==32 && token_stub::last_qp==3);
 u.EnqueuePut(4,0,0x200000,kRowBytes);u.PublishWave(4,128,2,{});u.QuietAll();
 assert(token_stub::deferred==2 && token_stub::submitted==2);
}
''')
    binary=tmp_path/'so'
    subprocess.run([compiler,'-D__CCE_KT_TEST__','-std=c++17','-Wall','-Wextra','-Werror','-I'+str(stubs),'-I'+str(ROOT/'deep_ep/include'),str(source),'-o',str(binary)],check=True,capture_output=True,text=True)
    subprocess.run([str(binary)],check=True,capture_output=True,text=True)
