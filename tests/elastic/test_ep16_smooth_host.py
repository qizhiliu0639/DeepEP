"""Actual Python LL routing/lifetime and host layouts, without NPU execution."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from tests.ubx.test_v2 import setup

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def smooth_setup(setup):
    s = setup
    torch = sys.modules['torch']
    for name in ('int8', 'int32', 'int64', 'float32', 'float8_e4m3fn'):
        setattr(torch, name, 'torch.' + name)
    s.Tensor.ndim = property(lambda self: len(self.shape))
    s.Tensor.to = lambda self, dtype: s.Tensor(self.shape, dtype, self.device)
    s.runtime.world_size, s.runtime.rank, s.runtime.capacity = 16, 0, 8 << 30
    s.buffer.hidden, s.buffer.num_topk, s.buffer.num_max_tokens_per_rank = 3584, 8, 256
    s.layouts, s.launches = [], []
    def layout(*args):
        s.layouts.append(args)
        return {'capacity_rows': 16 * args[1] * 8}
    s.native.low_latency_layout = layout
    s.native.dispatch_low_latency = lambda session, tensors, *args: s.launches.append((tensors, args))
    s.input = s.Tensor((32, 3584))
    s.indices = s.Tensor((32, 8), torch.int64)
    s.weights = s.Tensor((32, 8), torch.float32)
    return s


def run_dispatch(s, **kwargs):
    return s.buffer.dispatch(s.input, s.indices, s.weights, num_experts=384,
                             do_cpu_sync=False, do_handle_copy=False, **kwargs)


@pytest.mark.parametrize('table_rows', [1, 384])
def test_actual_dispatch_smooth_output_and_retention(smooth_setup, table_rows):
    s = smooth_setup
    table = s.Tensor((table_rows, 3584), 'torch.float32')
    output, _, _, handle, event = run_dispatch(s, smooth=table)
    assert s.layouts == [(16, 256, 3584, 8, 384, 'bfloat16', True)]
    assert len(s.launches) == 1
    tensors, args = s.launches[0]
    assert tensors['smooth'] is table and tensors['input'] is s.input
    assert tensors['scales'] is None and args[-2] == 'bfloat16'
    assert output[0].dtype == 'torch.int8' and output[0].shape == (32768, 3584)
    assert output[1].dtype == 'torch.float32' and output[1].shape == (32768, 1)
    assert any(value is table for value in event._retained_objects)
    assert any(entry[0] == 'use' and entry[1] is table for entry in s.log)
    assert handle.is_low_latency and s.runtime.notify_inflight is None


@pytest.mark.parametrize('bad', ['shape', 'dtype', 'device', 'contiguous', 'fp8', 'cached', 'world', 'backend', 'option', 'tokens'])
def test_smooth_rejected_before_native_launch_or_ht(smooth_setup, bad):
    s = smooth_setup
    table = s.Tensor((1, 3584), 'torch.float32')
    kwargs = {}
    if bad == 'shape': table.shape = (2, 3584)
    if bad == 'dtype': table.dtype = 'torch.bfloat16'
    if bad == 'device': table.device = SimpleNamespace(type='npu', index=1)
    if bad == 'contiguous': table.is_contiguous = lambda: False
    if bad == 'fp8': s.input.dtype = 'torch.float8_e4m3fn'
    if bad == 'cached': kwargs['handle'] = object()
    if bad == 'world': s.runtime.world_size = 32
    if bad == 'backend': s.runtime.ll_backend = 'mte'
    if bad == 'option': kwargs['num_qps'] = 1
    if bad == 'tokens': s.input.shape = (16, 3584)
    with pytest.raises(ValueError):
        run_dispatch(s, smooth=table, **kwargs)
    assert not s.launches and not s.runtime.notify_failed


def test_fp8_keeps_six_argument_layout_and_original_tensor_contract(smooth_setup):
    s = smooth_setup
    s.input.dtype = 'torch.float8_e4m3fn'
    scale = s.Tensor((32, 28), 'torch.int32')
    s.input = (s.input, scale)
    output, *_ = run_dispatch(s)
    assert s.layouts == [(16, 256, 3584, 8, 384, 'float8_e4m3fn')]
    tensors, _ = s.launches[0]
    assert 'smooth' not in tensors
    assert output[0].dtype == 'torch.float8_e4m3fn'
    assert output[1].shape == (32768, 28) and output[1].dtype == 'torch.int32'


def test_actual_host_size_modes(tmp_path):
    header = (ROOT / 'csrc/kernels/ep/dispatch.hpp').read_text()
    method = header[header.index('inline EpMemoryServerDedupLayout get_dispatch_buffer_size'):header.index('static std::vector<std::string> dispatch_flags')]
    source = tmp_path / 'layout.cpp'
    source.write_text('''#include <cassert>
#include <algorithm>
#include <deep_ep/layout/ep/token.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#define EP_HOST_ASSERT(x) assert(x)
namespace deep_ep {
''' + method + '''}
int main(){using namespace deep_ep;
 static_assert(int(EpServerDedupInputMode::SmoothInt8)==1);
 for(unsigned capacity:{32U,64U,128U,256U}){
  auto s=get_dispatch_buffer_size(16,capacity,3584,8,384,EpServerDedupInputMode::SmoothInt8,56);
  auto f=get_dispatch_buffer_size(16,capacity,3584,8,384,EpServerDedupInputMode::PrequantizedFp8Packs,56);
  auto b=get_dispatch_buffer_size(16,capacity,3584,8,384,EpServerDedupInputMode::Plain16,56);
  assert(s.data.scaleBytes==4 && s.xBytes==capacity*3584ULL*2 && !s.inputScalesBytes);
  assert(s.expandXBytes==s.capacityRows*3584 && s.dynamicScalesBytes==s.capacityRows*4);
  assert(f.data.scaleBytes==112 && f.xBytes==capacity*3584ULL && f.inputScalesBytes==capacity*112ULL);
  assert(b.data.scaleBytes==0 && b.expandXBytes==b.capacityRows*3584*2);
 }
}
''')
    binary = tmp_path / 'layout'
    subprocess.run(['c++', '-std=c++17', '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_smooth_reference_capture_rejected_before_launch(smooth_setup, monkeypatch):
    from deep_ep.utils import ll_reference_profile
    s = smooth_setup
    monkeypatch.setattr(ll_reference_profile._state, 'active', {id(s.buffer): object()}, raising=False)
    with pytest.raises(ValueError, match='reference profiling'):
        run_dispatch(s, smooth=s.Tensor((1, 3584), 'torch.float32'))
    assert not s.layouts and not s.launches and not s.runtime.notify_failed
