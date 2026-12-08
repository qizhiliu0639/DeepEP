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


def test_directional_fanout_activity_packet_counts_and_completion_envelope():
    runner=load(HERE/'run_ep16_urma_topology_bench.py','fanout_runner')
    for lanes in (1,2,3,4):
        mode=f'fanout_{lanes}'
        assert runner.expected_owner_count(mode,0,1)==3*lanes
        targets=[r for r in range(1,16) if runner.expected_rank_active(mode,r,1)]
        assert targets==[4*g+l for g in (1,2,3) for l in range(lanes)]
        assert not runner.expects_payload(mode,0,1)
        assert all(runner.expects_payload(mode,r,1) for r in targets)
        assert all(runner.expected_owner_count(mode,r,1)==0 for r in targets)
        for tokens in (8,16,32,64,128,256,512):
            for packet in (4096,8192,16384):
                count=runner.choose_chunks(mode,tokens,32,packet)
                assert 1<=count<=1024
                assert (count-1)*packet<tokens*7168<=count*packet
    assert runner.choose_chunks('fanout_4',512,32,4096)==896
    models,targets,table,records,starts=fixture()
    cycles=[[] for _ in range(16)];raw=[[[0,0,0,0]]*2 for _ in range(16)]
    for rank,duration in ((0,1000),(4,2000),(8,3000),(12,4000)):
        cycles[rank]=[duration/1000]*2
        raw[rank]=[[start,start+duration,start+duration,1] for start in starts[rank]]
    info=runner.mode_bytes_per_rank('fanout_1',8)
    result=CLOCK.fanout_metrics(cycles,raw,[dict(model=m) for m in models],info,8*7168)
    assert result['sender_metrics']['slowest_mean_us']==1
    assert result['receiver_metrics']['slowest_mean_us']==4
    assert result['end_to_end_samples_us']==[4,4]
    assert result['receiver_ranks']==[4,8,12]


def test_correct_token_size_mode_keeps_packet_count_equal_to_tokens():
    from types import SimpleNamespace
    runner=load(HERE/'run_ep16_urma_topology_bench.py','token_size_runner')
    for token_bytes in (4096,8192,16384):
        args=SimpleNamespace(modes='',suite='fanout',bs='8,16,32,64,128,256,512',
            qps='1',transports='urma,mte',chunk_tokens=32,warmup=10,iters=50,
            workspace_mib=256,bytes_override=0,packet_bytes=0,token_bytes=token_bytes,
            clock_align=True,clock_align_lead_us=1000000,clock_align_interval_us=20000,
            clock_align_max_pair_error_ns=5000,clock_align_max_start_skew_ns=10000)
        runner.validate_args(args)
        assert args.packet_bytes==token_bytes
        for tokens in (8,16,32,64,128,256,512):
            per_peer=tokens*token_bytes
            assert runner.choose_chunks('fanout_4',tokens,32,args.packet_bytes,per_peer)==tokens
            assert runner.mode_bytes_per_rank('fanout_4',tokens,per_peer)['total_bytes']==per_peer*12
    assert 512*16384==8*1024*1024
