"""Public prepare/launch plumbing without a device import."""
import importlib.util
from pathlib import Path
import sys
import types
from test_ep16_largebs_prepare_cpu import fixture, m


def load_api(monkeypatch):
    root=Path(__file__).resolve().parents[2]/'deep_ep'
    package=types.ModuleType('wave_api_test'); package.__path__=[str(root)]
    monkeypatch.setitem(sys.modules,'wave_api_test',package)
    monkeypatch.setitem(sys.modules,'wave_api_test.ep16_wave_plan',m)
    spec=importlib.util.spec_from_file_location('wave_api_test.ep16_wave',root/'ep16_wave.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_rank_selection_retention_and_launch(monkeypatch):
    api=load_api(monkeypatch)
    r,w,rows,_,_=fixture(2)
    calls=[]
    class Prepared:
        def launch(self,*args): calls.append(args)
        def allocate_registered_expert_view(self,rows): return ("registered",rows)
    class Native:
        def prepare_ep16_wave(self,session,plan,stream):
            assert session.rank==7 and stream==123
            assert plan.config[8:12]==(7).to_bytes(4,'little')
            return Prepared()
    stream=types.SimpleNamespace(npu_stream=123)
    session=types.SimpleNamespace(rank=7)
    wave=api.WaveCombine.from_metadata(Native(),session,stream,'direct',r,w,rows,capacity=128)
    x,y=object(),object()
    assert wave(x,y) is y and calls==[(x,y,123)]
    assert wave.session is session and wave.stream is stream
    assert wave.allocate_registered_expert_view(65536)==("registered",65536)


def test_real_snapshot_key_mapping(monkeypatch):
    api=load_api(monkeypatch)
    extraction=types.ModuleType('wave_api_test.ep16_wave_dispatch')
    extraction.extract_local=lambda handle:handle
    monkeypatch.setitem(sys.modules,extraction.__name__,extraction)
    r,w,rows,_,_=fixture(1)
    snapshots=[dict(rank=i,expert_ranks=r[i],original_weights=w[i],expanded_rows=rows[i]) for i in range(16)]
    captured=[]
    monkeypatch.setattr(api.WaveCombine,'from_metadata',classmethod(lambda cls,*a,**kw:captured.append((a,kw))))
    api.WaveCombine.from_dispatch(None,None,types.SimpleNamespace(synchronize=lambda:None),'reduce8',snapshots[0],lambda s:snapshots)
    assert captured[0][0][4:]==(r,w,rows)
