"""Reject late starts, excessive skew and invalid clock evidence using actual helpers."""
import importlib.util
from pathlib import Path
import pytest

HERE=Path(__file__).resolve().parent

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

CLOCK=load(HERE/'ep16_urma_clock.py','urma_clock_test')
CM=load(HERE.parents[1]/'deep_ep/utils/ll_clock_model.py','actual_clock_model')


def fixture():
    models=[]
    for rank in range(16):
        windows=[dict(window=i,rank=rank,l=1_000_000_000+i*5_000_000_000,
                      r=1_000_000_000+i*5_000_000_000+rank*100,
                      error_cycles=2,round_trip_cycles=4,sequence=0,
                      valid_samples=64,rejected_samples=0) for i in range(3)]
        models.append(CM.fit_model(windows,rank))
    targets=[12_000_000_000,12_002_000_000]
    table=[CM.local_deadline(models[0],t) for t in targets]
    records=[[[t-1000,t+1,1,c]+[-1]*12 for c in range(56)] for t in table]
    starts=[[CM.local_deadline(m,t)+100 for t in targets] for m in models]
    return models,targets,table,records,starts


def test_alignment_uses_repo_model_and_rejects_late_skew_and_tags():
    models,targets,table,records,starts=fixture()
    result=CLOCK.validate_alignment(models[0],models,targets,table,records,starts,
                                    [True]*12+[False]*4,5000,10000)
    assert result['actual_core0_start_skew_ns_max']==0
    assert result['pair_error_bound_ns_max']<5000
    records[1][7][0]=table[1]
    with pytest.raises(RuntimeError,match='deadline'):
        CLOCK.validate_alignment(models[0],models,targets,table,records,starts,[True]*16,5000,10000)
    records[1][7][0]=table[1]-1000
    records[0][1][3]=0
    with pytest.raises(RuntimeError,match='record'):
        CLOCK.validate_alignment(models[0],models,targets,table,records,starts,[True]*16,5000,10000)
    records[0][1][3]=1
    starts[3][0]+=20000
    with pytest.raises(RuntimeError,match='start skew'):
        CLOCK.validate_alignment(models[0],models,targets,table,records,starts,[True]*16,5000,10000)


def test_alltoall_is_not_clos_only_and_has_exact_peer_bytes():
    runner=load(HERE/'run_ep16_urma_topology_bench.py','alltoall_runner')
    for n in (4,8,12,16):
        mode=f'alltoall_{n}'
        counts=[runner.expected_owner_count(mode,r,1) for r in range(16)]
        assert counts==[n-1]*n+[0]*(16-n)
        traffic=runner.mode_bytes_per_rank(mode,128)
        assert traffic['total_bytes']==(n-1)*458752
        assert traffic['fm_bytes']==3*458752
        assert traffic['clos_bytes']==(n-4)*458752
