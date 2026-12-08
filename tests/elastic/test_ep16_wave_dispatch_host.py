"""Public host admission checks without importing Torch/NPU."""
import sys
from types import SimpleNamespace
import pytest
from deep_ep.backends.mesh_clos import elastic

class Tensor:
    def __init__(self, shape, dtype):
        self.shape, self.dtype, self.ndim = shape, dtype, len(shape)
    def is_contiguous(self):
        return True

@pytest.mark.parametrize('compact,capacity,accepted', [(False,256,True),(False,512,False),(True,512,True),(True,513,False)])
def test_capacity_admission(monkeypatch, compact, capacity, accepted):
    fake = SimpleNamespace(Tensor=Tensor, bfloat16='bf16', float8_e4m3fn='fp8', int64='i64', int32='i32', float32='f32')
    monkeypatch.setitem(sys.modules, 'torch', fake)
    runtime=SimpleNamespace(world_size=16,ll_backend='mte',native=SimpleNamespace(compact11=compact))
    monkeypatch.setattr(elastic,'runtime_of',lambda _: runtime)
    monkeypatch.setattr(elastic,'require_native',lambda _: SimpleNamespace(low_latency_layout=lambda *args: {'capacity': args[1]}))
    buffer=elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    buffer.hidden,buffer.num_topk=3584,8
    result=buffer._low_latency_plan((Tensor((32,3584),'fp8'),Tensor((32,28),'f32')),Tensor((32,8),'i64'),Tensor((32,8),'f32'),384,capacity)
    assert (result is not None) == accepted

def test_wave_handle_cannot_enter_legacy_combine(monkeypatch):
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace())
    monkeypatch.setattr(elastic,'runtime_of',lambda _: SimpleNamespace(ensure_alive=lambda:None))
    buffer=elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    with pytest.raises(ValueError,match='topology-specific'):
        buffer._combine_low_latency(None,SimpleNamespace(ep16_wave_handle_version=1),None,None,0,0,None,None,False,False)


def test_native_wave_admission_is_in_dispatch_scope(tmp_path):
    """Check actual binding scopes and compile the extracted admission guard.

    This is a CPU scope/guard check, not a full native extension build.
    """
    from pathlib import Path
    import shutil
    import subprocess
    root = Path(__file__).resolve().parents[2]
    text = (root / 'csrc/ops/low_latency.cpp').read_text(encoding='utf-8-sig')
    layout = text.split('module.def("low_latency_layout",', 1)[1].split('module.def(', 1)[0]
    assert 'session.' not in layout and 'tensors' not in layout and 'wave_dispatch' not in layout
    dispatch = text.split('module.def("dispatch_low_latency",', 1)[1].split('module.def(', 1)[0]
    declaration = dispatch.index('const bool wave_dispatch =')
    assert 'wave_dispatch' not in dispatch[:declaration]
    assert declaration < dispatch.index('const bool dedup =')
    guard = dispatch[declaration:dispatch.index('check_dispatch_dtype(dtype);')]
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ required for extracted native guard compile')
    source = tmp_path / 'guard.cpp'
    source.write_text(r'''
#include <stdexcept>
#include <cassert>
struct Value { bool v; template<class T> T cast(){return T(v);} };
struct Dict { bool present,value; bool contains(const char*){return present;} Value operator[](const char*){return {value};} };
namespace deep_ep { constexpr unsigned long long kEpServerDedupPeerBytes=8ULL<<30; }
struct Session { bool compact; unsigned long long bytes=8ULL<<30; bool compact11(){return compact;} unsigned long long capacity(){return bytes;} };
bool admission(Session session,Dict tensors) {
''' + guard + r'''
return wave_dispatch;
}
int main() {
assert(!admission({false},{false,false}));
assert(admission({true},{true,true}));
bool small=false;try{admission({true,1ULL<<30},{true,true});}catch(const std::invalid_argument&){small=true;}assert(small);
for (auto pair : {0,1}) {
  bool rejected=false;
  try { admission({pair==0},{true,pair!=0}); }
  catch(const std::invalid_argument&) { rejected=true; }
  assert(rejected);
}
}
''')
    binary = tmp_path / 'guard'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', str(source), '-o', str(binary)],
                   check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True)
