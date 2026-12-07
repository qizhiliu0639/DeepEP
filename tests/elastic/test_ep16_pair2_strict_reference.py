import math
import random
import pytest
from tests.elastic.pair2_strict_reference import BankProtocol, bf16, combine, token_plan


@pytest.mark.parametrize('count',range(9))
def test_no_local_row_and_no_fm_bypass(count):
    fm_experts=[6*24+k for k in range(count)]+[-1]*(8-count)
    p=token_plan(0,fm_experts)['pairs'][4]
    assert p['local']==[] and p['fm']==list(range(count))
    assert p['merge']==(count>=2) and p['forward']==(count==1)
    direct=[4*24+k for k in range(count)]+[-1]*(8-count)
    q=token_plan(0,direct)['pairs'][4]
    assert not q['merge'] and not q['forward'] and q['local']==list(range(count))
    assert token_plan(0,direct)['expected']==list(range(count))


def test_four_partials_and_samegroup_stays_direct():
    p=token_plan(0,[96,144,120,168,192,240,216,264])
    assert p['partial_mask']==0x55 and p['expected']==[0,2,4,6]
    assert token_plan(0,[k*24 for k in range(4)]+[-1]*4)['partial_mask']==0


def test_no_local_forward_has_no_extra_cast_and_partial_rounding_is_observable():
    rows=[[1.0],[1/256],[-1.0]]+[[math.nan]]*5
    r=combine(0,[144,145,0]+[-1]*5,rows,[1]*8)
    assert r['output']==[0] and r['fp32_golden']==[1/256]
    assert r['plan']['pairs'][4]['local']==[] and r['model_accuracy_status']=='UNASSESSED'
    singleton=combine(0,[144]+[-1]*7,[[1/256]]+[[math.nan]]*7,[1]+[math.nan]*7)
    assert singleton['partials']=={} and singleton['output']==[bf16(1/256)]
    direct=combine(0,[96,97,0]+[-1]*5,rows,[1]*8)
    assert direct['output']==[1/256] and direct['partials']=={}
    assert combine(0,[-1]*8,[[math.nan]]*8,[math.nan]*8,width=4)['output']==[0]*4


def test_signed_weights_order_and_independent_scalar_numerical_check():
    rng=random.Random(17)
    for source in range(16):
        experts=[((source*3+k*5)%16)*24+k for k in range(8)]
        rows=[[rng.choice([-2,-1,0,1,2])/256] for _ in range(8)]
        weights=[rng.choice([-2,-1,0,1,2]) for _ in range(8)]
        r=combine(source,experts,rows,weights)
        # Binary exact values: all products/sums are exact in BF16/FP32 here.
        assert r['output']==[sum(x[0]*w for x,w in zip(rows,weights))]


def test_control_generation_zero_masks_torn_flags_identity_and_old_bank_readers():
    protocol=BankProtocol();zero=[0]*8;weights=[[float(k) for k in range(8)] for _ in range(8)]
    for rank in range(16):protocol.enter(rank,1)
    with pytest.raises(RuntimeError):protocol.publish(0,4,0,128,1,zero,weights,False)
    protocol.publish(0,4,0,128,1,zero,weights,True)
    frame=protocol.read(0,4,0,128,1);assert frame['masks']==tuple(zero)
    frame['flags'][7]=0
    with pytest.raises(RuntimeError):protocol.read(0,4,0,128,1)
    frame['flags'][7]=1;frame['source']=1
    with pytest.raises(ValueError):protocol.read(0,4,0,128,1)
    frame['source']=0
    with pytest.raises(RuntimeError):protocol.publish(0,4,0,128,1,zero,weights,True)
    with pytest.raises(RuntimeError):protocol.finish(15,1,False)
    for rank in range(15):protocol.finish(rank,1,True);protocol.enter(rank,2)
    protocol.finish(0,2,True);protocol.enter(0,3)
    with pytest.raises(RuntimeError):protocol.acquire(3)
    protocol.finish(15,1,True);protocol.enter(15,2)
    protocol.acquire(3)
    protocol.credits[1][15][7]=0
    with pytest.raises(RuntimeError):protocol.acquire(3)
    protocol.credits[1][15][7]=1
    for rank in range(1,16):protocol.finish(rank,2,True);protocol.enter(rank,3)
    for generation in range(3,9):
        bs=(128,32,64)[generation%3]
        protocol.publish(0,4,0,bs,generation,zero,weights,True)
        assert protocol.read(0,4,0,bs,generation)['bs']==bs
        with pytest.raises(RuntimeError):protocol.read(0,4,0,bs,generation-2)
        for rank in range(16):protocol.finish(rank,generation,True);protocol.enter(rank,generation+1)
    with pytest.raises(ValueError):protocol.enter(0,2**32)
