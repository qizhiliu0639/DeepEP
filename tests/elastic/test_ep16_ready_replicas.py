"""Compile the actual optional Ready implementations; not hardware validation."""
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('replicas,fence', [(1, 1), (8, 0), (16, 0)])
def test_ready_variants_compile_with_reserved_control_bounds(tmp_path, replicas, fence):
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ required')
    source = tmp_path / 'ready.cpp'
    source.write_text('''#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>
using namespace deep_ep::ep16_wave;
static_assert(kReadyReplicaOffset >= kMiB+204*1024);
static_assert(kReadyReplicaOffset+2*kStages*kMaxWaves*kReadyReplicas*kLine <= 1536*1024);
''')
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-fsyntax-only',
                    '-D__CCE_KT_TEST__', f'-DDEEPEP_WAVE_READY_REPLICAS={replicas}',
                    f'-DDEEPEP_WAVE_READY_PUBLISH_FENCE={fence}',
                    '-I'+str(Path(__file__).parent/'wave_device_stubs'),
                    '-I'+str(ROOT/'deep_ep/include'), str(source)], check=True, capture_output=True, text=True)
