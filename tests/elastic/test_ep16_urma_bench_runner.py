"""CPU checks for actual runner admission, private ownership and checkpointing."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC=importlib.util.spec_from_file_location('urma_runner',Path(__file__).with_name('run_ep16_urma_topology_bench.py'))
RUNNER=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def args(**changes):
    values=dict(modes='',suite='all',bs='32,64,128,256,512',qps='1',transports='urma,mte',
                chunk_tokens=32,warmup=10,iters=50,workspace_mib=256,bytes_override=0)
    values.update(changes)
    return SimpleNamespace(**values)


def test_original_matrix_and_cli_bounds():
    valid=RUNNER.validate_args(args())
    assert len(valid.mode_list)==12 and valid.bs_list==[32,64,128,256,512]
    assert valid.transport_list==['urma','mte'] and valid.qps_list==[1]
    for changes in [dict(bs='513'),dict(bs=''),dict(qps='0'),dict(transports='bad'),dict(modes='bad'),
                    dict(chunk_tokens=0),dict(warmup=-1),dict(iters=0),dict(workspace_mib=131),
                    dict(bytes_override=-1),dict(modes='combine_4x4',bytes_override=4*1024*1024+1),
                    dict(modes='combine_8x2',bytes_override=8*1024*1024)]:
        with pytest.raises(ValueError):RUNNER.validate_args(args(**changes))
    RUNNER.validate_args(args(modes='fm_single,fm_all3',bytes_override=16*1024*1024))
    RUNNER.validate_args(args(modes='combine_4x4',bytes_override=4*1024*1024))


def metadata():
    return [[[0]*8 for _ in range(16)] for _ in range(56)]


def row(core,peer,base):
    return [1,peer,core,base,base+1,base+2,base+3,0]


def test_actual_ownership_aliases_private_and_inactive_rows():
    data=metadata()
    data[0][1]=row(0,1,1000)
    data[1][2]=row(1,2,2000)
    assert RUNNER.inspect_ownership(data)==dict(passed=True,enabled=2,owners=2,invalid=0,aliases=0)
    # Same physical owner can rotate peers over one SQ in staggered mode.
    data[0][3]=row(0,3,1000)
    assert RUNNER.inspect_ownership(data)['passed']
    for field in range(3,7):
        modified=metadata()
        modified[0][1]=row(0,1,1000)
        modified[1][2]=row(1,2,2000)
        modified[1][2][field]=modified[0][1][field]
        result=RUNNER.inspect_ownership(modified)
        assert not result['passed'] and result['aliases']==1
        assert '1000' not in json.dumps(result)
    for field,value in [(0,2),(1,9),(2,7),(3,0),(4,0),(5,0),(6,0),(7,1)]:
        modified=metadata();modified[0][1]=row(0,1,1000);modified[0][1][field]=value
        assert not RUNNER.inspect_ownership(modified)['passed']
    assert RUNNER.inspect_ownership(metadata())['passed']
    assert not RUNNER.inspect_ownership([])['passed']


def test_mode_activity_counts_and_statistics():
    for mode in RUNNER.MODE_SPECS:
        counts=[RUNNER.expected_owner_count(mode,r,2) for r in range(16)]
        assert max(counts)<=30
        if mode=='clos_4':assert sum(x>0 for x in counts)==4
        elif mode.startswith('clos_8'):assert sum(x>0 for x in counts)==8
        elif mode.startswith('alltoall_'):assert sum(x>0 for x in counts)==int(mode.rsplit('_',1)[1])
        elif mode.startswith('fanout_'):assert sum(x>0 for x in counts)==1
        elif mode=='clos_12':assert sum(x>0 for x in counts)==12
        else:assert all(x>0 for x in counts)
    samples=[[float(r+1)]*50 for r in range(16)]
    stats=RUNNER.summarize_ranks(samples,dict(total_bytes=16000,fm_bytes=8000,clos_bytes=8000))
    assert stats['active_ranks']==16 and stats['median_mean_us']==8.5
    assert stats['slowest_mean_us']==16 and stats['slowest_p99_us']==16
    assert stats['effective_total_gbps']==1


def test_checkpoint_keeps_completed_cases_on_failure(tmp_path):
    target=tmp_path/'nested/report.json'
    report=dict(status='RUNNING',results=[dict(mode='fm_single',status='PASS')])
    RUNNER.checkpoint(str(target),report)
    report.update(status='FAILED',failed_case=dict(mode='combine_4x4'))
    RUNNER.checkpoint(str(target),report)
    saved=json.loads(target.read_text())
    assert saved['status']=='FAILED' and saved['results'][0]['status']=='PASS'
    assert not target.with_name('report.json.tmp').exists()


def test_actual_main_untimed_gate_before_events_and_failure_checkpoint(tmp_path, monkeypatch):
    import sys
    import types
    calls=[]

    class Tensor:
        device='npu:0'
        def __init__(self,data):self.data=data
        def cpu(self):return self
        def tolist(self):return self.data

    class Event:
        def __init__(self,**kwargs):pass
        def record(self,stream):calls.append('event')
        def elapsed_time(self,other):return .002

    class Runtime:
        def __init__(self,*args):calls.append('runtime')
        def barrier(self):calls.append('barrier')
        def close(self):calls.append('close')

    class Native:
        low_latency_clock_cycles_per_second=1_000_000_000
        fail_after=False
        checks=0
        def init_jit(self,path):calls.append('jit')
        def prepare_ep16_urma_bench_buffers(self,runtime,seed):calls.append('prepare')
        def inspect_ep16_urma_bench_qps(self,runtime,tensor,mode,qps,stream):
            calls.append('inspect')
            tensor.data[0][2]=row(0,2,123456789)
        def run_ep16_urma_bench(self,runtime,tensor,*args):
            calls.append('run')
            tensor.data=[10,20,1010,1]
        def check_ep16_urma_bench_buffers(self,*args):
            calls.append('check')
            self.checks+=1
            return dict(checked_bytes=32,mismatched_bytes=int(self.fail_after and self.checks==2),guard_mismatches=0,active=1)

    Native.Runtime=Runtime
    native=Native()
    torch=types.ModuleType('torch')
    torch.int64=object()
    torch.zeros=lambda shape,**kw:Tensor([0]*4 if shape==(4,) else metadata())
    torch.npu=SimpleNamespace(set_device=lambda _:None,synchronize=lambda:None,
                              current_stream=lambda:SimpleNamespace(npu_stream=123),Event=Event)
    dist=types.ModuleType('torch.distributed')
    dist.init_process_group=lambda **kw:None
    dist.destroy_process_group=lambda:None
    dist.all_gather_object=lambda out,value:out.__setitem__(slice(None),[value]*16)
    torch.distributed=dist
    deep_ep=types.ModuleType('deep_ep');deep_ep.__file__=str(tmp_path/'deep_ep/__init__.py')
    native_module=types.ModuleType('deep_ep._native');native_module.require_native=lambda _:native
    for name,module in {'torch':torch,'torch.distributed':dist,'torch_npu':types.ModuleType('torch_npu'),
                        'deep_ep':deep_ep,'deep_ep._native':native_module}.items():
        monkeypatch.setitem(sys.modules,name,module)
    for key,value in dict(RANK='0',WORLD_SIZE='16',LOCAL_RANK='0',DEEPEP_SHMEM_DENSE_QPS='1').items():
        monkeypatch.setenv(key,value)
    output=tmp_path/'report.json'
    monkeypatch.setattr(sys,'argv',['bench','--modes','fm_single','--bs','32','--warmup','0','--iters','1','--transports','urma','--output',str(output)])
    RUNNER.main()
    assert calls.index('run')<calls.index('check')<calls.index('event')
    assert calls.count('run')==2 and calls.count('check')==2
    report=json.loads(output.read_text())
    assert report['status']=='PASS' and report['cycles_per_us']==1000
    assert report['results'][0]['cycle_metrics']['slowest_mean_us']==1
    assert report['results'][0]['per_rank_raw_cycles']==[[[10,20,1010,1]]]*16
    assert '123456789' not in output.read_text()
    native.fail_after=True;native.checks=0
    with pytest.raises(RuntimeError,match='Payload validation failed'):
        RUNNER.main()
    failed=json.loads(output.read_text())
    assert failed['status']=='FAILED' and failed['validation_failure']['failed_ranks']==16


def test_shmem_endpoint_has_explicit_tcp_scheme():
    assert RUNNER.normalize_endpoint("", "127.0.0.1") == "tcp://127.0.0.1:29600"
    assert RUNNER.normalize_endpoint("127.0.0.1:32002", "ignored") == "tcp://127.0.0.1:32002"
    assert RUNNER.normalize_endpoint("tcp://127.0.0.1:32002", "ignored") == "tcp://127.0.0.1:32002"
    with pytest.raises(ValueError):
        RUNNER.normalize_endpoint("udp://127.0.0.1:32002", "ignored")
