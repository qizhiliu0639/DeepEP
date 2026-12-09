"""CPU lifecycle and independent-tree checks for the hardware test fixture."""
import importlib.util
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from contextlib import nullcontext
import pytest

spec = importlib.util.spec_from_file_location('wave_fixture', Path(__file__).parents[1] / 'ubx/wave_combine_fixture.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def test_tree_terms_matches_independent_scalar_oracle(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from ep16_largebs_tree_checks import oracle
    from ep16_largebs_sim_common import bf16, f32
    rng = random.Random(701)
    for topology in ('direct', '4x4', 'reduce8', 'pairfold'):
        for source in range(16):
            for _ in range(30):
                ranks = [rng.randrange(-1,16) for _ in range(8)]
                values = [bf16(rng.uniform(-2,2)) for _ in ranks]
                weights = [f32(rng.uniform(-1,1)) for _ in ranks]
                def accum(pairs):
                    acc = None
                    for value, weight in pairs:
                        p = f32(value*weight)
                        acc = p if acc is None else f32(acc+p)
                    return 0 if acc is None else acc
                terms = []
                for group in fixture._tree_terms(topology, source, ranks):
                    if len(group) == 1:
                        k = group[0]; terms.append((values[k], weights[k]))
                    else:
                        terms.append((bf16(accum((values[k],weights[k]) for k in group)),1.))
                assert bf16(accum(terms)) == oracle(topology,source,ranks,values,weights)


@pytest.mark.parametrize('fm,wave_tokens',[('urma',32),('mem',32),('urma',64),('mem',64)])
@pytest.mark.parametrize('topology,owners',[('4x4',3),('4x4',6),('direct',6),('direct',8),('reduce8',6),('pairfold',6),('pairfold',8)])
def test_prepare_copies_only_real_rows_and_close_drops_pins(monkeypatch, topology, owners, fm, wave_tokens):
    from deep_ep import ep16_wave, _runtime, _native
    calls = []
    stream = SimpleNamespace(npu_stream=99,synchronize=lambda:calls.append('sync'))
    class Tensor:
        dtype='bf16'; device='npu'; shape=(65536,3584)
        def __getitem__(self,key):
            calls.append(('slice',key.stop)); return ('valid',key.stop)
    class View:
        def copy_(self,value): calls.append(('copy',value))
    class Wave:
        _prepared=object()
        def allocate_registered_expert_view(self, rows):
            calls.append(('allocate',rows)); return View()
        def __call__(self, expert, output): calls.append('invoke'); return output
    wave=Wave()
    def from_dispatch(native, session, used_stream, selected, handle, gather, **options):
        assert selected==topology and used_stream is stream
        assert options == dict(capacity=512,wave_tokens=wave_tokens,clos_owners=owners,fm=fm,clos='urma',fm_owners_per_peer=1)
        assert gather({'rank':0}) == ['gathered']
        return wave
    monkeypatch.setattr(ep16_wave.WaveCombine,'from_dispatch',from_dispatch)
    monkeypatch.setattr(_runtime,'runtime_of',lambda _: SimpleNamespace(native='runtime',stream=stream))
    monkeypatch.setattr(_native,'require_native',lambda _: 'native')
    torch=SimpleNamespace(bfloat16='bf16',empty=lambda *a,**k:'output',
        npu=SimpleNamespace(synchronize=lambda:calls.append('device_sync'),stream=lambda _:nullcontext()))
    monkeypatch.setitem(sys.modules,'torch',torch)
    counts=SimpleNamespace()
    counts.detach=lambda:counts; counts.cpu=lambda:counts; counts.sum=lambda:counts; counts.item=lambda:7
    handle=SimpleNamespace(rank=0,num_tokens=128,expert_recv_counts=counts)
    reference=SimpleNamespace(host_gather=lambda args,snapshot,label:['gathered'])
    adapter=fixture.prepare_wave(None,handle,Tensor(),128,topology,reference,[[[]]*128]*16,SimpleNamespace(wave_fm=fm,wave_tokens=wave_tokens,wave_clos_owners=owners,wave_fm_owners_per_peer=1),0)
    assert ('allocate',7) in calls and ('slice',7) in calls
    assert adapter.invoke()==('output',None,None)
    adapter.close(); adapter.close()
    assert adapter.expert is None and adapter.wave is None and wave._prepared is None
    with pytest.raises(RuntimeError,match='closed'): adapter.invoke()
