"""Execute the packed native ABI without importing the deep_ep package."""
import importlib.util
from pathlib import Path
import random
import struct
import sys
import unittest
from ep16_largebs_tree_checks import oracle
from ep16_largebs_sim_common import bf16, f32

path=Path(__file__).resolve().parents[2]/'deep_ep/ep16_wave_plan.py'
spec=importlib.util.spec_from_file_location('ep16_wave_plan',path)
m=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=m
spec.loader.exec_module(m)


def fixture(bs, seed=4, hotspot=False):
    rng=random.Random(seed)
    ranks=[[[0 if hotspot else rng.randrange(-1,16) for _ in range(8)] for _ in range(bs)] for _ in range(16)]
    weights=[[[f32(rng.uniform(-1,1)) for _ in range(8)] for _ in range(bs)] for _ in range(16)]
    rows=[[] for _ in range(16)]
    expert=[{} for _ in range(16)]
    values={}
    for s in range(16):
        for t in range(bs):
            values[s,t]=[bf16(rng.uniform(-2,2)) for _ in range(8)]
            for k,r in enumerate(ranks[s][t]):
                if r>=0:
                    idx=len(rows[r]); rows[r].append((s,t,k,idx)); expert[r][idx]=values[s,t][k]
    return ranks,weights,rows,expert,values


def execute(plans, expert):
    memory=[{} for _ in range(16)]
    outputs={}
    def descriptors(plan,stage,kind):
        data,ranges,size=(plan.sends,plan.send_ranges,32) if kind=='send' else (plan.tasks,plan.task_ranges,160)
        for core in range(56):
            for wave in range(16):
                begin,count=struct.unpack_from('<II',ranges,8*((core*2+stage)*16+wave))
                for i in range(begin,begin+count):
                    yield data[i*size:(i+1)*size]
    for rank,p in enumerate(plans):
        for data in descriptors(p,0,'send'):
            dest,src,peer,isstage,lane,_=struct.unpack('<QQIIII',data)
            assert isstage==0
            if dest in memory[peer]: raise AssertionError('multiple raw writers')
            memory[peer][dest]=expert[rank][src]
    for stage in (0,1):
        for rank,p in enumerate(plans):
            for data in descriptors(p,stage,'task'):
                dest,count,peer,remote,token,_,_=struct.unpack_from('<QIIIIII',data,128)
                acc=None
                for i in range(count):
                    address,weight,local=struct.unpack_from('<QfI',data,i*16)
                    x=(expert[rank] if local else memory[rank])[address]
                    prod=f32(x*weight)
                    acc=prod if acc is None else f32(acc+prod)
                value=bf16(acc if acc is not None else 0)
                if stage==1: outputs[rank,dest]=value
                else: memory[peer if remote else rank][dest]=value
        if stage==0:
            for rank,p in enumerate(plans):
                for data in descriptors(p,1,'send'):
                    dest,src,peer,isstage,lane,_=struct.unpack('<QQIIII',data)
                    assert isstage==1
                    memory[peer][dest]=memory[rank][src]
    return outputs


class PrepareTests(unittest.TestCase):
    def test_packed_plans_all_trees_transports(self):
        r,w,rows,expert,values=fixture(8)
        for topology in ('direct','4x4','reduce8','pairfold'):
            choices=[('urma','urma'),('mem','mem'),('mem','urma')]
            if topology=='4x4': choices.append(('urma','mem_ub'))
            for fm,clos in choices:
                for fixed in (True,False) if topology=='4x4' else (True,):
                    owners=6 if topology!='4x4' else 3
                    plans=m.prepare(topology,r,w,rows,capacity=128,clos_owners=owners,fm=fm,clos=clos,fixed_owner=fixed)
                    actual=execute(plans,expert)
                    for key,x in values.items():
                        self.assertEqual(actual[key],oracle(topology,key[0],r[key[0]][key[1]],x,w[key[0]][key[1]]))
                    self.assertTrue(all(len(p.config)==96 and len(p.tasks)%160==0 for p in plans))

    def test_split_owners_links_match_and_publish_each_lane(self):
        r,w,rows,expert,values=fixture(16,seed=7)
        for topology,owners in (('4x4',6),('pairfold',8),('direct',8)):
            plans=m.prepare(topology,r,w,rows,capacity=128,clos_owners=owners)
            actual=execute(plans,expert)
            for key,x in values.items():
                self.assertEqual(actual[key],oracle(topology,key[0],r[key[0]][key[1]],x,w[key[0]][key[1]]))
            saw_split=False
            for rank,p in enumerate(plans):
                cfg=struct.unpack('<24I',p.config)
                for stage in range(2):
                    offset=0 if stage==0 else cfg[14]*16
                    count=cfg[14+stage]
                    for n in range(count):
                        peer,lane,owner,trans=struct.unpack_from('<4I',p.outgoing,offset+n*16)
                        saw_split |= lane==1
                        incoming_cfg=struct.unpack('<24I',plans[peer].config)
                        incoming_offset=0 if stage==0 else incoming_cfg[12]*16
                        incoming_count=incoming_cfg[12+stage]
                        incoming=[struct.unpack_from('<4I',plans[peer].incoming,incoming_offset+i*16) for i in range(incoming_count)]
                        self.assertIn((rank,lane,owner,trans),incoming)
            if topology!='direct': self.assertTrue(saw_split)

    def test_duplicate_missing_misroute(self):
        r,w,rows,_,_=fixture(1,hotspot=True)
        for changed in ([rows[0]+[rows[0][0]]]+rows[1:], [rows[0][1:]]+rows[1:]):
            with self.assertRaises(ValueError): m.prepare('direct',r,w,changed,capacity=128)
        bad=[list(x) for x in rows]; bad[1].append(bad[0].pop())
        with self.assertRaises(ValueError): m.prepare('direct',r,w,bad,capacity=128)

    def test_complete_65536_row_domain(self):
        r,w,rows,_,_=fixture(512,hotspot=True)
        self.assertEqual(len(rows[0]),65536)
        plans=m.prepare('direct',r,w,rows)
        self.assertEqual(sum(len(p.sends)//32 for p in plans),15*512*8)
        self.assertEqual(sum(len(p.tasks)//160 for p in plans),16*512)
        self.assertEqual(plans[0].required_bytes,(1024+58)*(1<<20))


if __name__=='__main__': unittest.main()
