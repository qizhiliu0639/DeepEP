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
