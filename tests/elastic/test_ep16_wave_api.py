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


def test_mem_owner_partition_preserves_payloads_and_tasks():
    import struct
    import pytest
    from collections import Counter
    r,w,rows,_,_=fixture(35)
    for topology in ('direct','4x4','reduce8','pairfold'):
        reference=m.prepare(topology,r,w,rows,fm='mem',clos_owners=6)
        for n in (1,2,3,4):
            plans=m.prepare(topology,r,w,rows,fm='mem',clos_owners=6,fm_owners_per_peer=n)
            for rank,(base,p) in enumerate(zip(reference,plans)):
                cfg=struct.unpack('<24I',p.config)
                assert cfg[0]==5 and cfg[8]==3*n+6 and cfg[18]==n
                assert p.required_bytes==base.required_bytes
                def sends(plan):
                    return Counter(struct.unpack_from('<QQII',plan.sends,i) for i in range(0,len(plan.sends),32))
                assert sends(p)==sends(base)
                assert Counter(p.tasks[i:i+160] for i in range(0,len(p.tasks),160))==Counter(base.tasks[i:i+160] for i in range(0,len(base.tasks),160))
                for i in range(0,len(p.outgoing),16):
                    peer,lane,owner,transport=struct.unpack_from('<4I',p.outgoing,i)
                    if owner<cfg[8] and peer//4==rank//4:
                        assert lane<n and owner==((peer^rank)-1)*n+lane and transport==0
                    elif owner<cfg[8]: assert owner>=3*n
    for invalid in (0,5,True,1.5):
        with pytest.raises(ValueError):m.prepare('4x4',r,w,rows,fm='mem',fm_owners_per_peer=invalid)
    with pytest.raises(ValueError):m.prepare('4x4',r,w,rows,fm='urma',fm_owners_per_peer=2)
