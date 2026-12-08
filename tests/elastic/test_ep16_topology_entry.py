"""Fixed topology branch entry and explicit opt-in contract."""
import importlib.util
from pathlib import Path
import sys
import types
import pytest

ROOT=Path(__file__).resolve().parents[2]

def load(monkeypatch):
    package=types.ModuleType('branch_test'); package.__path__=[str(ROOT/'deep_ep')]
    monkeypatch.setitem(sys.modules,'branch_test',package)
    common=types.ModuleType('branch_test.ep16_wave')
    class Wave:
        @staticmethod
        def from_metadata(*args,**kwargs): return args,kwargs
        @staticmethod
        def from_dispatch(*args,**kwargs): return args,kwargs
    common.WaveCombine=Wave
    monkeypatch.setitem(sys.modules,common.__name__,common)
    spec=importlib.util.spec_from_file_location('branch_test.ep16_topology_wave',ROOT/'deep_ep/ep16_topology_wave.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_explicit_enable_and_environment(monkeypatch):
    module=load(monkeypatch)
    with pytest.raises(ValueError): module.options_from_env({})
    options=module.options_from_env({module.ENABLE:'1','WAVE_TOKENS':'64','WAVE_STRIDE':'8192'})
    assert module.TOPOLOGY=='pairfold'
    assert options['wave_tokens']==64 and options['stride']==8192
    assert options['clos_owners']==6


@pytest.mark.parametrize('entry',['prepare_metadata','prepare_dispatch'])
def test_fixed_topology_forwarding(monkeypatch,entry):
    module=load(monkeypatch)
    monkeypatch.setenv(module.ENABLE,'1')
    args,options=getattr(module,entry)(*[None]* (6 if entry=='prepare_metadata' else 5),wave_tokens=64)
    assert args[3]=='pairfold' and options['wave_tokens']==64
