"""Execute production ranges and owner links under randomized progress."""
import random
import struct
import unittest
from test_ep16_largebs_prepare_cpu import fixture, m
from ep16_largebs_sim_common import bf16, f32
from ep16_largebs_tree_checks import oracle


def schedule(plans,expert,seed=0,memory=None,epoch=1):
    rng=random.Random(seed)
    memory=[{} for _ in range(16)] if memory is None else memory
    configs=[struct.unpack('<24I',p.config) for p in plans]
    waves=(configs[0][4]+configs[0][6]-1)//configs[0][6]
    signals=set(); partial_done=set(); final_done=set(); sent=set(); published=set()
    raw_writers=set(); outputs={}
    ready_cursor=[[0,0] for _ in range(16)]; partial_cursor=[0]*16
    def summary(rank,kind,stage,wave):
        if kind=='incoming' and not links(rank,stage,False):return True
        return memory[rank].get((((epoch-1)&1),kind,stage,wave),0)>=epoch
    def mark_summary(rank,kind,stage,wave):
        memory[rank][(((epoch-1)&1),kind,stage,wave)]=epoch
    def entries(rank,core,stage,wave,kind):
        p=plans[rank]
        data,ranges,size=(p.sends,p.send_ranges,32) if kind=='send' else (p.tasks,p.task_ranges,160)
        begin,count=struct.unpack_from('<II',ranges,8*((core*2+stage)*16+wave))
        return [data[i*size:(i+1)*size] for i in range(begin,begin+count)]
    def links(rank,stage,out):
        p=plans[rank]; cfg=configs[rank]; ix=14 if out else 12
        start=0 if stage==0 else cfg[ix]
        data=p.outgoing if out else p.incoming
        return [struct.unpack_from('<4I',data,16*(start+i)) for i in range(cfg[ix+stage])]
    def ready(rank,stage,wave):
        return all((rank,peer,lane,owner,stage,wave) in signals
                   for peer,lane,owner,transport in links(rank,stage,False))
    def partial_join(rank,wave):
        return all((rank,c,wave) in partial_done for c in range(configs[rank][8]+1,56))
    def publish(rank,core,stage,wave):
        for peer,lane,owner,transport in links(rank,stage,True):
            if owner==core:
                signals.add((peer,rank,lane,owner,stage,wave))
    def write(rank,address,value):
        key=(rank,address)
        if key in raw_writers: raise AssertionError(('multiple writers',key))
        raw_writers.add(key)
        memory[rank][((epoch-1)&1,address)]=(epoch,value)
    def read(rank,address):
        version,value=memory[rank][((epoch-1)&1,address)]
        if version!=epoch: raise AssertionError('stale bank data')
        return value
    def task(rank,data,final):
        dest,count,peer,remote,token,_,_=struct.unpack_from('<QIIIIII',data,128)
        acc=None
        for i in range(count):
            address,weight,local=struct.unpack_from('<QfI',data,16*i)
            value=expert[rank][address] if local else read(rank,address)
            product=f32(value*weight)
            acc=product if acc is None else f32(acc+product)
        value=bf16(0 if acc is None else acc)
        if final: outputs[rank,dest]=value
        else: write(peer if remote else rank,dest,value)
    # Each actor is polled without blocking. Seeds vary rank/core progression.
    actors=[(r,c,w) for r in range(16) for c in range(56) for w in range(waves)]
    remaining=True
    rounds=0
    while remaining:
        progress=False
        rng.shuffle(actors)
        for rank,core,wave in actors:
            nsend=configs[rank][8]
            if core<nsend:
                for stage in (1,0):
                    key=(rank,core,stage,wave)
                    has_second=any(owner==core for _,_,owner,_ in links(rank,1,True))
                    if key in sent or (stage==1 and has_second and not summary(rank,'partial',0,wave)):
                        continue
                    for data in entries(rank,core,stage,wave,'send'):
                        dest,src,peer,isstage,lane,_=struct.unpack('<QQIIII',data)
                        write(peer,dest,read(rank,src) if isstage else expert[rank][src])
                    publish(rank,core,stage,wave)
                    sent.add(key); progress=True
            else:
                if core==nsend:
                    # The coordinator owns no Tasks. It progresses summaries
                    # and MEM publication independently from all compute cores.
                    for stage in (0,1):
                        cursor=ready_cursor[rank][stage]
                        if cursor<waves and not links(rank,stage,False):
                            ready_cursor[rank][stage]=waves;progress=True
                        elif cursor<waves and ready(rank,stage,cursor):
                            mark_summary(rank,'incoming',stage,cursor)
                            ready_cursor[rank][stage]+=1;progress=True
                    cursor=partial_cursor[rank]
                    if configs[rank][1]!=0 and cursor<waves and partial_join(rank,cursor):
                        mark_summary(rank,'partial',0,cursor)
                        partial_cursor[rank]+=1;progress=True
                    if (rank,wave) not in published and summary(rank,'partial',0,wave):
                        publish(rank,core,1,wave)
                        published.add((rank,wave));progress=True
                    assert not entries(rank,core,0,wave,'task') and not entries(rank,core,1,wave,'task')
                    continue
                key=(rank,core,wave)
                if key not in partial_done and summary(rank,'incoming',0,wave):
                    for data in entries(rank,core,0,wave,'task'): task(rank,data,False)
                    partial_done.add(key); progress=True
                if key not in final_done and key in partial_done and summary(rank,'incoming',1,wave):
                    for data in entries(rank,core,1,wave,'task'): task(rank,data,True)
                    final_done.add(key); progress=True
        rounds+=1
        expected_final=sum((55-cfg[8])*waves for cfg in configs)
        expected_send=sum(cfg[8]*2*waves for cfg in configs)
        remaining=(len(final_done)!=expected_final or len(sent)!=expected_send or len(partial_done)!=expected_final
                   or any(cfg[1]!=0 and partial_cursor[r]!=waves for r,cfg in enumerate(configs)))
        if remaining and not progress: raise AssertionError('production-plan deadlock')
        if rounds>100: raise AssertionError('unbounded progress')
    for rank in range(16):
        for stage in (0,1):
            for peer,lane,owner,_ in links(rank,stage,True):
                for wave in range(waves):
                    assert (peer,rank,lane,owner,stage,wave) in signals
    return outputs,memory,rounds


class ScheduleTests(unittest.TestCase):
    def test_production_random_progress(self):
        for topology in ('direct','4x4','reduce8','pairfold'):
            for fm,clos in (('urma','urma'),('mem','mem'),('mem','urma')):
                memory=None
                # capacity remains512 while actualBS changes; old data retained
                # and tagged, making stale reads detectable after sparse replay.
                for epoch,bs in enumerate((128,256,512,128,256,512,128,256,512,128),1):
                    r,w,rows,expert,values=fixture(bs,seed=epoch)
                    # Entire wave has no remote work; its owner signals still publish.
                    for source in range(16):
                        for token in range(32):
                            r[source][token]=[-1]*8
                    rows=[[] for _ in range(16)]; expert=[{} for _ in range(16)]
                    for (s,t),vs in values.items():
                        for k,rank in enumerate(r[s][t]):
                            if rank>=0:
                                idx=len(rows[rank]);rows[rank].append((s,t,k,idx));expert[rank][idx]=vs[k]
                    owners=6 if topology=='4x4' else 8
                    plans=m.prepare(topology,r,w,rows,capacity=512,wave_tokens=32 if epoch%2 else 64,
                                    fm=fm,clos=clos,clos_owners=owners)
                    outputs,memory,rounds=schedule(plans,expert,epoch,memory,epoch)
                    for (s,t),vs in values.items():
                        self.assertEqual(outputs[s,t],oracle(topology,s,r[s][t],vs,w[s][t]))

    def test_direct_large_waves_and_stale_summary_replay(self):
        for wave_tokens in (128,256):
            memory=None
            for epoch in range(1,5):
                r,w,rows,expert,values=fixture(257,seed=100+epoch)
                plans=m.prepare('direct',r,w,rows,capacity=512,wave_tokens=wave_tokens,clos_owners=8)
                outputs,memory,_=schedule(plans,expert,epoch,memory,epoch)
                for (source,token),vs in values.items():
                    self.assertEqual(outputs[source,token],oracle('direct',source,r[source][token],vs,w[source][token]))
        with self.assertRaises(ValueError):
            m.prepare('4x4',r,w,rows,wave_tokens=128)

    def test_multi_mem_owners_dual_bank_numerics(self):
        for topology in ('direct','4x4','reduce8','pairfold'):
            for owners in (2,3,4):
                memory=None
                for epoch in (1,2,3):
                    r,w,rows,expert,values=fixture(35,seed=epoch+owners)
                    plans=m.prepare(topology,r,w,rows,capacity=128,fm='mem',
                                    fm_owners_per_peer=owners,clos_owners=6)
                    outputs,memory,_=schedule(plans,expert,seed=epoch,memory=memory,epoch=epoch)
                    for (source,token),vs in values.items():
                        self.assertEqual(outputs[source,token],oracle(topology,source,r[source][token],vs,w[source][token]))

    def test_memub_any_owner(self):
        r,w,rows,expert,values=fixture(128,seed=21)
        for fixed in (False,True):
            plans=m.prepare('4x4',r,w,rows,clos='mem_ub',fixed_owner=fixed)
            outputs,_,_=schedule(plans,expert,5)
            for (s,t),vs in values.items(): self.assertEqual(outputs[s,t],oracle('4x4',s,r[s][t],vs,w[s][t]))


if __name__=='__main__': unittest.main()
