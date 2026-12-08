"""CPU C++ syntax/API-shape check. This is NOT a CANN build or device validation."""
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[2]

def test_wave_headers_cpu_api_shape(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for CPU signature check")
    source = tmp_path / "wave.cpp"
    source.write_text('#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>\n')
    subprocess.run([compiler, "-D__CCE_KT_TEST__", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    "-I" + str(Path(__file__).parent / "wave_device_stubs"),
                    "-I" + str(ROOT / "deep_ep/include"), str(source)], check=True,
                   capture_output=True, text=True)


def test_quiet_covers_ro_tail_once_per_shared_queue(tmp_path):
    """Execute actual UrmaBatch control flow against a counting SDK stub."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required")
    source = tmp_path / "quiet.cpp"
    source.write_text(r'''
#include <cassert>
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_transport.hpp>
using namespace deep_ep::ep16_wave;
int main() {
    alignas(64) uint8_t scratch[kUrmaScratch]{};
    UrmaBatch u;
    u.Init(0x100000,0,3,0,{reinterpret_cast<uintptr_t>(scratch)},Layout(Topology::Direct));
    // Different endpoints alias one physical SQ: exactly one tail SO.
    u.EnqueuePut(4,0,0x200000,kRowBytes);
    u.EnqueuePut(5,0,0x200000,kRowBytes);
    u.QuietAll(); assert(wave_stub::so==1 && wave_stub::quiets==1);
    u.QuietAll(); assert(wave_stub::so==1);
    // A Wave SO through an alias already covers all prior shared-SQ RO.
    u.EnqueuePut(4,0,0x200000,kRowBytes);
    u.PublishWave(5,128,1,{});
    u.QuietAll(); assert(wave_stub::so==2);
    // Re-dirty that same SQ after the Wave and add an independent SQ.
    u.EnqueuePut(5,0,0x200000,kRowBytes);
    u.EnqueuePut(8,0,0x200000,kRowBytes);
    u.QuietAll(); assert(wave_stub::so==4);
    // Wrap the SQ and exercise the credit SO while accumulating RO only.
    for(unsigned n=0;n<1100;++n) u.EnqueuePut(4,0,0x200000,kRowBytes);
    u.QuietAll(); assert(wave_stub::so>=6);
}
''')
    binary = tmp_path / "quiet"
    subprocess.run([compiler, "-D__CCE_KT_TEST__", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I" + str(Path(__file__).parent / "wave_device_stubs"),
                    "-I" + str(ROOT / "deep_ep/include"), str(source), "-o", str(binary)],
                   check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)


def test_wave_header_host_pass_hides_sdk_device_types(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required")
    source = tmp_path / "host.cpp"
    source.write_text('#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>\n')
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    "-I" + str(Path(__file__).parent / "wave_device_stubs"),
                    "-I" + str(ROOT / "deep_ep/include"), str(source)], check=True,
                   capture_output=True, text=True)


def test_batched_ready_checks_use_only_required_epoch_slots(tmp_path):
    """Run actual ready predicates with memory-backed DMA; no pipeline emulation."""
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ required')
    stubs=tmp_path/'stubs'
    shutil.copytree(Path(__file__).parent/'wave_device_stubs',stubs)
    header=stubs/'kernel_operator.h'
    text=header.read_text().replace('#include <cstdlib>', '#include <cstdlib>\n#include <cstring>\ninline unsigned dma_reads=0;')
    text=text.replace('void SetGlobalBuffer(T*,uint32_t=0){}', 'T* p=nullptr; void SetGlobalBuffer(T* q,uint32_t=0){p=q;}')
    text=text.replace('void DataCopy(LocalTensor<T>,GlobalTensor<T>,uint32_t){}',
                      'void DataCopy(LocalTensor<T> dst,GlobalTensor<T> src,uint32_t n){++dma_reads;std::memcpy(reinterpret_cast<void*>(dst.p),src.p,n*sizeof(T));}')
    header.write_text(text)
    source=tmp_path/'ready.cpp'
    source.write_text(r'''
#include <cassert>
#define private public
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>
#undef private
using namespace deep_ep::ep16_wave;
int main() {
    alignas(128) static uint8_t memory[2*1024*1024]{};
    alignas(128) uint64_t snapshot[56*128/8]{};
    Config config{}; config.sendCores=9; config.incomingCount[1]=2;
    Link incoming[2]={{4,1,3,1},{15,0,8,1}};
    Kernel k; k.c_=&config; k.incoming_=incoming; k.base_=reinterpret_cast<uint64_t>(memory);
    k.l_.control=0; k.status_={reinterpret_cast<uintptr_t>(snapshot)}; k.epoch_=7; k.bank_=1;
    auto set=[&](uint64_t address,uint64_t value){*reinterpret_cast<uint64_t*>(memory+address)=value;};
    // Ignore unrelated peers/lanes; reject an epoch-2 slot even when another
    // required slot is already newer. One immutable snapshot per predicate.
    set(k.l_.Wave(1,1,4,1,15),8);set(k.l_.Wave(1,1,15,0,15),5);
    assert(!k.IncomingReady(1,15) && dma_reads==1);
    set(k.l_.Wave(1,1,15,0,15),7);
    assert(k.IncomingReady(1,15) && dma_reads==2);
    assert(k.IncomingReady(0,15) && dma_reads==2);
    // Sender slots are unused and stay zero; every reducer slot is required.
    for(unsigned core=9;core<56;++core)set(k.l_.PartialDone(1,core,15),7);
    assert(k.PartialReady(15) && dma_reads==3);
    set(k.l_.PartialDone(1,55,15),6);
    assert(!k.PartialReady(15) && dma_reads==4);
    for(unsigned core=9;core<56;++core)set(k.l_.ConsumerDone(1,core),7);
    assert(k.ReducersReady(k.base_+k.l_.ConsumerDone(1,0)) && dma_reads==5);
    set(k.l_.ConsumerDone(1,9),5);
    assert(!k.ReducersReady(k.base_+k.l_.ConsumerDone(1,0)) && dma_reads==6);
}
''')
    binary=tmp_path/'ready'
    subprocess.run([compiler,'-D__CCE_KT_TEST__','-std=c++17','-Wall','-Wextra','-Werror',
                    '-I'+str(stubs),'-I'+str(ROOT/'deep_ep/include'),str(source),'-o',str(binary)],
                   check=True,capture_output=True,text=True)
    subprocess.run([str(binary)],check=True,capture_output=True,text=True)
