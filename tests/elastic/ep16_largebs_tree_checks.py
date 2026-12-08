import random
import unittest
from ep16_largebs_sim_common import bf16, plan, reference, same_group, same_plane, weighted_sum


class TreeChecks(unittest.TestCase):
    topology = 'direct'

    def test_all_sources_hotspots_and_unique_writers(self):
        for source in range(16):
            for hot in range(16):
                ranks = [hot]*8
                for token in (0, 127, 255, 511):
                    routes = plan(self.topology, source, token, ranks)
                    addresses = [(r.destination, r.region, r.slot) for r in routes]
                    self.assertEqual(len(addresses), len(set(addresses)))
                    for row in routes:
                        if row.sender != row.destination and not same_group(row.sender, row.destination) and self.topology != 'direct':
                            self.assertTrue(same_plane(row.sender, row.destination))
                values = [bf16((k-3)/8) for k in range(8)]
                weights = [(-1)**k/2 for k in range(8)]
                # One rank holds all rows: one partial or raw direct, both share k order.
                self.assertEqual(reference(self.topology, source, ranks, values, weights),
                                 bf16(weighted_sum(values, weights, range(8))))

    def test_empty_and_single_weight(self):
        self.assertEqual(reference(self.topology, 0, [-1]*8, [0]*8, [1]*8), 0)
        for rank in range(16):
            self.assertEqual(reference(self.topology, 0, [rank]+[-1]*7, [2]*8, [-.25]*8), -.5)

    def test_partial_rounding_is_explicit(self):
        ranks = [4, 4, 0]+[-1]*5
        vals = [1, 1/256, -1]+[0]*5
        expected = 0 if self.topology == '4x4' else 1/256
        self.assertEqual(reference(self.topology, 0, ranks, vals, [1]*8), expected)

    def test_seeded_routes(self):
        rng = random.Random(73)
        for _ in range(300):
            source = rng.randrange(16)
            ranks = [rng.randrange(16) for _ in range(8)]
            routes = plan(self.topology, source, 511, ranks)
            self.assertEqual({r.k for r in routes}, set(range(8)))
            self.assertEqual(len({(r.destination,r.region,r.slot) for r in routes}), 8)


    def test_end_to_end_ten_bank_replays(self):
        from ep16_largebs_sim_common import simulate, BankModel
        rng = random.Random(901)
        banks = [BankModel(('fold','relay','final')) for _ in range(16)]
        for epoch in range(1,11):
            bs = (128,256,512)[(epoch-1)%3]
            wave = (32,64)[epoch%2]
            for bank in banks:
                bank.acquire(epoch)
            tokens = {}
            # Every physical rank, full BS; alternate all-local, all-one-remote,
            # empty, zero-local-row relay and mixed weighted contributions.
            for source in range(16):
                for token in range(bs):
                    mode = token%5
                    ranks = ([source]*8 if mode==0 else [(source+6)%16]*8 if mode==1
                             else [-1]*8 if mode==2 else [(source^2)^4]*8 if mode==3
                             else [rng.randrange(16) for _ in range(8)])
                    vals = [bf16(rng.uniform(-2,2)) for _ in range(8)]
                    weights = [f32_weight(rng.uniform(-1,1)) for _ in range(8)]
                    tokens[source,token] = ranks,vals,weights
            result = simulate(self.topology,tokens,wave,epoch)
            for key,args in tokens.items():
                self.assertEqual(result[key],oracle(self.topology,key[0],*args))
            for bank in banks:
                bank.consume(epoch,'fold')
                bank.consume(epoch,'relay')
                with self.assertRaises(RuntimeError):
                    bank.acquire(epoch+2)
                bank.consume(epoch,'final')


def oracle(topology, source, ranks, values, weights):
    # Independent grouping oracle: no production plan/groups/reference calls.
    ordinary, deferred, folded = [], [], []
    relay = []
    for group in range(4):
        entries = [(k,values[k],weights[k]) for k in range(8) if 0 <= ranks[k] < 16 and ranks[k]//4==group]
        if not entries:
            continue
        if topology == 'direct' or group == source//4:
            ordinary.extend(entries)
        elif topology == '4x4':
            deferred.append(entries)
        else:
            pair = [4*group+(source&2),4*group+(source&2)+1]
            hit = all(any(ranks[k]==r for k,_,_ in entries) for r in pair)
            if topology == 'pairfold' and hit:
                folded.append(entries)
            else:
                for e in entries:
                    (ordinary if (ranks[e[0]]&2)==(source&2) else relay).append(e)
    from ep16_largebs_sim_common import f32
    def aggregate(es):
        acc = None
        for _,x,w in sorted(es):
            prod = f32(x*w)
            acc = prod if acc is None else f32(acc+prod)
        return bf16(acc if acc is not None else 0)
    def packet(es):
        return es[0] if len(es)==1 else (min(e[0] for e in es),aggregate(es),1.0)
    ordinary += [packet(es) for es in folded]
    sequence = sorted(ordinary)
    sequence += [packet(es) for es in deferred]
    if relay:
        sequence.append(packet(sorted(relay)))
    acc = None
    for _,x,w in sequence:
        prod = f32(x*w)
        acc = prod if acc is None else f32(acc+prod)
    return bf16(acc if acc is not None else 0)




def f32_weight(x):
    from ep16_largebs_sim_common import f32
    return f32(x)
