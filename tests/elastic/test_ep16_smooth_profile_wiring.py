"""Actual public LL dispatch/capture wiring, with CPU native/stream stand-ins."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from tests.ubx.test_v2 import setup
from tests.elastic.test_ep16_smooth_host import smooth_setup, run_dispatch

ROOT = Path(__file__).resolve().parents[2]


def prepare_profile(s, monkeypatch, enabled=True):
    from deep_ep import _native
    from deep_ep.utils import ll_reference_profile as profile
    torch = sys.modules['torch']
    s.native.low_latency_reference_profile_enabled = enabled
    s.native.low_latency_reference_profile_layout = lambda: dict(
        schema=profile.SCHEMA, slots=profile.SLOTS, fields=profile.FIELDS, words=list(profile.WORDS))
    s.native.low_latency_core_config = lambda: dict(active_aiv=56, runtime_device_queried=True, device=0)
    monkeypatch.setattr(_native, 'require_native', lambda _: s.native)
    s.Tensor.data_ptr = lambda self: 0x100000
    s.Tensor.narrow = lambda self, dim, offset, count: s.Tensor((count,), self.dtype, self.device)
    s.Tensor.view = lambda self, *shape: s.Tensor(shape, self.dtype, self.device)
    torch.zeros = lambda count, dtype, device: s.Tensor((count,), dtype, s.input.device)
    monkeypatch.setattr(profile._state, 'active', {}, raising=False)
    return profile


def test_public_expert_capture_attaches_actual_profile_before_native_and_retains(smooth_setup, monkeypatch):
    s = smooth_setup
    profile = prepare_profile(s, monkeypatch)
    table = s.Tensor((384, 3584), 'torch.float32')
    def launch(session, tensors, *args):
        assert session is s.runtime.native and args[-1] == s.runtime.stream.npu_stream
        assert tensors['ll_reference_profile'] is trace.tensor and trace.launches == 1
        assert any(v is trace.tensor for v in s.runtime.notify_inflight)
        assert any(v is table for v in s.runtime.notify_inflight)
        assert any(e[0] == 'use' and e[1] is trace.tensor and e[2] is s.runtime.stream for e in s.log)
        s.launches.append((tensors, args))
    s.native.dispatch_low_latency = launch
    with profile.capture(s.buffer, defer_complete=True) as trace:
        output = run_dispatch(s, smooth=table)
    assert len(s.launches) == 1 and trace.tensor.shape == (56, 80, 8)
    assert any(v is trace.tensor for v in output[-1]._retained_objects)
    assert id(s.buffer) not in profile._state.active


def test_off_wheel_rejects_capture_before_dispatch(smooth_setup, monkeypatch):
    s = smooth_setup
    profile = prepare_profile(s, monkeypatch, enabled=False)
    with pytest.raises(RuntimeError, match='REFERENCE_PROFILE=ON'):
        with profile.capture(s.buffer, defer_complete=True):
            run_dispatch(s, smooth=s.Tensor((384, 3584), 'torch.float32'))
    assert not s.launches and not s.runtime.notify_failed


def test_on_shared_capture_rejects_before_attach_or_launch(smooth_setup, monkeypatch):
    s = smooth_setup
    profile = prepare_profile(s, monkeypatch)
    trace = profile.ReferenceTrace(s.buffer)
    with pytest.raises(ValueError, match='Shared Smooth.*reference profiling'):
        with profile.capture(s.buffer, prepared=trace, defer_complete=True):
            run_dispatch(s, smooth=s.Tensor((1, 3584), 'torch.float32'))
    assert trace.launches == 0 and not s.launches and not s.runtime.notify_failed


def test_failed_native_launch_retains_profile_on_communication_stream(smooth_setup, monkeypatch):
    s = smooth_setup
    profile = prepare_profile(s, monkeypatch)
    def fail(*_):
        raise RuntimeError('native launch failed')
    s.native.dispatch_low_latency = fail
    with pytest.raises(RuntimeError, match='native launch failed'):
        with profile.capture(s.buffer, defer_complete=True) as trace:
            run_dispatch(s, smooth=s.Tensor((384, 3584), 'torch.float32'))
    assert trace.launches == 1 and s.runtime.notify_failed
    assert any(v is trace.tensor for v in s.runtime.notify_inflight)
    assert any(e[0] == 'use' and e[1] is trace.tensor for e in s.log)


def test_native_actual_reference_validation_and_shared_gate(tmp_path):
    source = (ROOT / 'csrc/ops/low_latency.cpp').read_text()
    helper = source[source.index('uint8_t* reference_profile('):source.index('deep_ep::EpMemoryServerDedupLayout layout(')]
    guard = source[source.index('        if (shared_smooth && tensors.contains("ll_reference_profile")'):source.index('        void* rdma_remote_base =', source.index('        if (shared_smooth &&'))]
    cpp = tmp_path / 'native.cpp'
    cpp.write_text(r'''
#include <cassert>
#include <string>
#include <map>
#include <vector>
#include <stdexcept>
#include <cstdint>
using Shape=std::vector<int64_t>;
namespace profile {constexpr unsigned kSlots=80,kFields=8;}
struct State{bool enabled=true,none=false,contiguous=true;std::string device="npu",dtype="int64";bool same=true;Shape shape{56,80,8};uintptr_t address=1024;} state;
namespace py {
struct object{std::string key;bool is_none()const{return state.none;}
 object attr(const char* name)const{return {name};}
 template<class T>T cast()const{if constexpr(std::is_same_v<T,std::string>)return state.device;else return state.same;}
 object operator()(object)const{return {"equal"};}
};
using handle=object;
template<class T>object reinterpret_borrow(object value){return value;}
struct dict{bool present=true;bool contains(const char*)const{return present;}object operator[](const char*)const{return {};}};
}
uint32_t deepep_ll_reference_profile_enabled(){return state.enabled;}
uint8_t* tensor(py::object,Shape shape,const char* dtype){
 if(state.shape!=shape || state.dtype!=dtype || !state.contiguous)throw std::invalid_argument("tensor contract");
 return reinterpret_cast<uint8_t*>(state.address);}
''' + helper + '\nvoid Gate(py::dict tensors,bool shared_smooth){unsigned cores=56;\n' + guard + r'''
 assert(profile_out==reinterpret_cast<void*>(state.address) || profile_out==nullptr);
}
bool Rejected(bool shared){try{Gate({},shared);return false;}catch(const std::invalid_argument&){return true;}}
int main(){assert(!Rejected(false));assert(Rejected(true));
 state.enabled=false;assert(Rejected(false));state=State{};
 state.device="cpu";assert(Rejected(false));state=State{};
 state.same=false;assert(Rejected(false));state=State{};
 state.shape={55,80,8};assert(Rejected(false));state=State{};
 state.dtype="float32";assert(Rejected(false));state=State{};
 state.contiguous=false;assert(Rejected(false));state=State{};
 state.address=1032;assert(Rejected(false));state=State{};
 state.enabled=false;state.none=true;assert(!Rejected(false));
}
''')
    binary = tmp_path / 'native'
    subprocess.run(['c++', '-std=c++17', str(cpp), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_st_persists_raw_before_failed_parse(tmp_path, monkeypatch):
    path = ROOT / 'tests/elastic/test_ep_low_latency.py'
    spec = importlib.util.spec_from_file_location('smooth_profile_st', path)
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    from deep_ep import _native
    from deep_ep.utils import ll_reference_profile
    monkeypatch.setattr(_native, 'require_native', lambda _: object())
    monkeypatch.setattr(st, 'control_world', lambda _: 16)
    monkeypatch.setattr(st, 'compiled_group', lambda *_: 8)
    monkeypatch.setattr(st, 'completion_boundary', lambda *_: None)
    monkeypatch.setattr(st, 'enqueue_exp_prefix', lambda *_: None)
    monkeypatch.setattr(st, 'agree_check', lambda fn, *_: fn())
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(distributed=object()))
    monkeypatch.setitem(sys.modules, 'torch.distributed', SimpleNamespace())
    events = []
    class Trace:
        def complete(self, *, raw_path):
            events.append('complete')
            assert raw_path.is_absolute()
            raw_path.parent.mkdir(parents=True)
            raw_path.write_text('{"raw": [1]}')
            raise ValueError('malformed device tag')
    @contextmanager
    def capture(*_, **kwargs):
        events.append('capture')
        yield kwargs['prepared']
    monkeypatch.setattr(ll_reference_profile, 'capture', capture)
    args = SimpleNamespace(ll_reference_profile=True, run_directory=str(tmp_path), case_id=0,
                           ll_timer_frequency_hz=None)
    with pytest.raises(ValueError, match='malformed device tag'):
        st.diagnostic_calls(object(), lambda: (SimpleNamespace(current_stream_wait=lambda: None),),
                            lambda _: pytest.fail('must not check after failed parse'), args,
                            'dispatch', 0, 32, 'normal', prepared=[Trace()], prelude_buffers=(None, None))
    assert events == ['capture', 'complete']
    assert list(tmp_path.rglob('sample_0000.raw.json'))
