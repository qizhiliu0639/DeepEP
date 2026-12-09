"""Token-ready routing, exact tree retention and unique stage producers."""
import importlib.util
from pathlib import Path
import struct
import random
import sys
import types
import unittest
from test_ep16_largebs_prepare_cpu import fixture
from ep16_largebs_sim_common import bf16, f32
from ep16_largebs_tree_checks import oracle

ROOT=Path(__file__).resolve().parents[2]
package=types.ModuleType('token_plan_package');package.__path__=[str(ROOT/'deep_ep')]
sys.modules[package.__name__]=package
spec=importlib.util.spec_from_file_location('token_plan_package.ep16_token_plan',ROOT/'deep_ep/ep16_token_plan.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

class TokenPlanTests(unittest.TestCase):
    def test_routing_and_stage_single_producer(self):
        for bs in (256,512):
            ranks,weights,rows,_,_=fixture(bs,seed=81)
            plans=m.prepare(ranks,weights,rows)
            self.assertEqual(plans,m.prepare(ranks,weights,rows))
            for plan in plans:
                producers={t.destination:t for t in plan.partial_tasks}
                self.assertEqual(len(producers),len(plan.partial_tasks))
                self.assertEqual(len(plan.final_tasks),bs)
                self.assertEqual({t.token for t in plan.final_tasks},set(range(bs)))
                for send in plan.clos_sends:
                    task=producers[send.source]
                    self.assertEqual(task.local_ready,send.local_ready)
                    self.assertGreaterEqual(task.owner,27)
                    self.assertLessEqual(task.owner,55)
                    self.assertTrue(21<=send.owner<=26)
                    self.assertNotEqual(send.peer//4,plan.rank//4)
                    self.assertEqual(send.peer%4,plan.rank%4)
                    target=plans[send.peer]
                    matches=[i for t in target.final_tasks for i in t.inputs if i.kind=='clos' and i.address==send.destination]
                    self.assertEqual(len(matches),1)
                    self.assertEqual(matches[0].ready,send.remote_ready)
                for send in plan.fm_sends:
                    self.assertTrue(0<=send.owner<=20)
                    self.assertEqual(send.peer//4,plan.rank//4)
                    self.assertNotEqual(send.peer,plan.rank)
                    matches=[i for t in plans[send.peer].partial_tasks+plans[send.peer].final_tasks for i in t.inputs if i.kind=='fm' and i.address==send.destination]
                    self.assertEqual(len(matches),1)
                    self.assertEqual(matches[0].ready,send.remote_ready)
                for t in plan.partial_tasks+plan.final_tasks:
                    self.assertTrue(27<=t.owner<=55)
                    for i in t.inputs:
                        self.assertEqual(i.ready is None,i.kind=='expert')

    def test_seed_tree_and_raw_passthrough(self):
        ranks,weights,rows,_,_=fixture(256,seed=92)
        plans=m.prepare(ranks,weights,rows)
        seeds=m.wave.prepare('4x4',ranks,weights,rows,fm='mem',clos='urma',clos_owners=6)
        single=0
        for seed,plan in zip(seeds,plans):
            expected=[]
            for offset in range(0,len(seed.tasks),160):
                _,count,_,_,token,_,_=struct.unpack_from('<QIIIIII',seed.tasks,offset+128)
                weights_bits=tuple(seed.tasks[offset+i*16+8:offset+i*16+12] for i in range(count))
                expected.append((token,count,weights_bits))
            actual=[]
            for task in plan.partial_tasks+plan.final_tasks:
                actual.append((task.token,len(task.inputs),tuple(struct.pack('<f',i.weight) for i in task.inputs)))
                if not task.final and len(task.inputs)==1:
                    single+=1;self.assertEqual(task.inputs[0].weight,1.0)
            self.assertCountEqual(actual,expected)
        self.assertGreater(single,0)

    def test_random_token_ready_numerics(self):
        memory=[{} for _ in range(16)]
        flags=[{} for _ in range(16)]
        for epoch in range(1,4):
            ranks,weights,rows,expert,values=fixture(256,seed=400+epoch)
            plans=m.prepare(ranks,weights,rows)
            pending=[];outputs={};bank=(epoch-1)%2
            for rank,p in enumerate(plans):
                pending.extend((rank,'fm',x) for x in p.fm_sends)
                pending.extend((rank,'partial',x) for x in p.partial_tasks)
                pending.extend((rank,'clos',x) for x in p.clos_sends)
                pending.extend((rank,'final',x) for x in p.final_tasks)
            rng=random.Random(epoch)
            def publish(rank,address,ready,value):
                memory[rank][bank,address]=(epoch,value)
                flags[rank][bank,ready]=epoch
            def read(rank,address):
                version,value=memory[rank][bank,address]
                self.assertEqual(version,epoch)
                return value
            while pending:
                rng.shuffle(pending);remaining=[];progress=0
                for rank,kind,entry in pending:
                    if kind=='fm':
                        publish(entry.peer,entry.destination,entry.remote_ready,expert[rank][entry.source_row])
                    elif kind=='clos':
                        if flags[rank].get((bank,entry.local_ready),0)<epoch:
                            remaining.append((rank,kind,entry));continue
                        publish(entry.peer,entry.destination,entry.remote_ready,read(rank,entry.source))
                    else:
                        if any(i.ready is not None and flags[rank].get((bank,i.ready),0)<epoch for i in entry.inputs):
                            remaining.append((rank,kind,entry));continue
                        source=[expert[rank][i.address] if i.kind=='expert' else read(rank,i.address) for i in entry.inputs]
                        if not entry.final and len(source)==1:
                            value=source[0]
                        else:
                            acc=None
                            for value,i in zip(source,entry.inputs):
                                product=f32(value*i.weight);acc=product if acc is None else f32(acc+product)
                            value=bf16(0.0 if acc is None else acc)
                        if entry.final:outputs[rank,entry.token]=value
                        else:publish(rank,entry.destination,entry.local_ready,value)
                    progress+=1
                self.assertGreater(progress,0,'token-ready dependency deadlock')
                pending=remaining
            for (rank,token),vs in values.items():
                self.assertEqual(outputs[rank,token],oracle('4x4',rank,ranks[rank][token],vs,weights[rank][token]))

    def test_rank_skew_bank_credit_and_source_retirement(self):
        # Each rank executes independently. The fabric may deliver a packet long
        # before retiring its source read, and consumers can lag other ranks.
        rng=random.Random(713)
        current=[1]*16
        states={}
        credits={}
        payload={}
        fabric=[]
        blocked_reuse=0
        held_source_checks=0
        for tick in range(20000):
            actors=list(range(16));rng.shuffle(actors)
            # A NIC completion and a destination read are separate events.
            if fabric:
                rng.shuffle(fabric)
                for packet in fabric[:8]:
                    source,dest,epoch=packet
                    state=states[source,epoch]
                    bank=(epoch-1)%2
                    key=(dest,source,bank)
                    if dest not in state['delivered']:
                        old=payload.get(key)
                        if old is not None:
                            self.assertIn(source,states[dest,old]['read'],
                                          'overwrite before old destination read')
                        payload[key]=epoch
                        state['delivered'].add(dest)
                    # Hold an already-delivered source through consumer reads.
                    if source==0 and epoch==1 and tick<120:
                        held_source_checks+=1
                        self.assertNotIn(dest,state['retired'])
                        continue
                    if rng.random()<0.55:
                        state['retired'].add(dest);fabric.remove(packet)
            for rank in actors:
                epoch=current[rank]
                if epoch>5:continue
                key=(rank,epoch)
                if key not in states:
                    states[key]=dict(sent=set(),delivered=set(),retired=set(),read=set(),done=set(),exit=False)
                state=states[key];bank=(epoch-1)%2
                peers=[p for p in range(16) if p!=rank and (epoch%2 or (rank!=15 and p!=15))]
                # Even epochs have no tasks involving delayed rank 15; this
                # lets peers reach same-bank reuse without a hidden all-to-all
                # dependency acting as an accidental barrier.
                # A bank Credit gates the remote writer, not local rank entry.
                for peer in peers:
                    if peer in state['sent']:continue
                    if epoch>2 and credits.get((rank,peer,bank),0)<epoch-2:
                        blocked_reuse+=1;continue
                    state['sent'].add(peer);fabric.append((rank,peer,epoch))
                # Delaying one consumer rank keeps its old bank live while
                # peers can start their next epoch on the other bank.
                if not (rank==15 and epoch==1 and tick<240):
                    for peer in peers:
                        if payload.get((rank,peer,bank))==epoch:
                            state['read'].add(peer)
                for core in range(56):
                    source_peers=[p for p in peers if p%27==core]
                    read_peers=[p for p in peers if 27+p%29==core]
                    if all(p in state['retired'] for p in source_peers) and all(p in state['read'] for p in read_peers):
                        state['done'].add(core)
                if rank==0 and epoch==1 and tick<120:
                    self.assertNotEqual(len(state['done']),56,
                                        'source still in NIC use must delay exit')
                if len(state['done'])==56:
                    self.assertEqual(state['retired'],set(peers))
                    self.assertEqual(state['read'],set(peers))
                    state['exit']=True
                    for peer in peers:credits[peer,rank,bank]=epoch
                    current[rank]+=1
            if all(epoch==6 for epoch in current):break
        self.assertEqual(current,[6]*16)
        self.assertGreater(blocked_reuse,0)
        self.assertGreater(held_source_checks,0)
        self.assertFalse(fabric)
        self.assertTrue(all(s['exit'] for s in states.values()))

    def test_bounds_and_empty_tokens(self):
        ranks=[[[-1]*8 for _ in range(256)] for _ in range(16)]
        weights=[[[0.0]*8 for _ in range(256)] for _ in range(16)]
        plans=m.prepare(ranks,weights,[[] for _ in range(16)])
        for p in plans:
            self.assertFalse(p.fm_sends or p.partial_tasks or p.clos_sends)
            self.assertEqual(len(p.final_tasks),256)
            self.assertTrue(all(not t.inputs for t in p.final_tasks))
            self.assertEqual(p.layout.bind(0,1),p.layout.bank_bytes)
        with self.assertRaises(ValueError):m.prepare(ranks,weights,[[] for _ in range(16)],capacity=256)
