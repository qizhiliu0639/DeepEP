"""CPU protocol model; does not substitute for SDK ordering or device validation."""
from dataclasses import dataclass
import random
import struct


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def bf16(x):
    b = struct.unpack('<I', struct.pack('<f', x))[0]
    if b & 0x7f800000 == 0x7f800000:
        return x
    b = (b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', b))[0]


def weighted_sum(values, weights, slots):
    products = [f32(values[k] * weights[k]) for k in slots]
    if not products:
        return 0.0
    result = products[0]
    for value in products[1:]:
        result = f32(result + value)
    return result


def same_group(a, b):
    return a // 4 == b // 4


def same_plane(a, b):
    return ((a ^ b) & 2) == 0


def groups(topology, source, ranks):
    valid = [k for k, r in enumerate(ranks) if 0 <= r < 16]
    partials = []
    if topology == '4x4':
        partials = [[k for k in valid if ranks[k] // 4 == g]
                    for g in range(4) if g != source // 4]
    elif topology in ('reduce8', 'pairfold'):
        folded = set()
        if topology == 'pairfold':
            for g in range(4):
                members = [k for k in valid if ranks[k] // 4 == g]
                pair = {4*g + (source & 2), 4*g + (source & 2) + 1}
                if g != source // 4 and pair <= {ranks[k] for k in members}:
                    partials.append(members)
                    folded.update(members)
        relay = [k for k in valid if k not in folded
                 and not same_group(ranks[k], source) and not same_plane(ranks[k], source)]
        partials.append(relay)
    elif topology != 'direct':
        raise ValueError(topology)
    return valid, partials


def reference(topology, source, ranks, values, weights):
    """Scalar coordinate of the specified BF16 tree, with separate FP32 mul/add."""
    valid, partials = groups(topology, source, ranks)
    terms = {}
    consumed = set()
    tail = []
    for index, ks in enumerate(partials):
        if not ks:
            continue
        consumed.update(ks)
        value = (values[ks[0]], weights[ks[0]]) if len(ks) == 1 else (bf16(weighted_sum(values, weights, ks)), 1.0)
        if topology == 'pairfold' and index < len(partials)-1:
            terms[min(ks)] = value
        else:
            tail.append(value)
    terms.update({k: (values[k], weights[k]) for k in valid if k not in consumed})
    ordered = [terms[k] for k in sorted(terms)] + tail
    return bf16(weighted_sum([x for x, _ in ordered], [w for _, w in ordered], range(len(ordered))))


@dataclass(frozen=True)
class RowRoute:
    k: int
    sender: int
    destination: int
    region: str
    slot: tuple


def plan(topology, source, token, ranks, fixed_owner=True):
    valid, partials = groups(topology, source, ranks)
    routes = []
    folded = {k: ks for ks in partials[:-1] for k in ks} if topology == 'pairfold' else {}
    for k in valid:
        sender = ranks[k]
        dest, region, slot = source, 'direct', (token, k)
        if topology == '4x4':
            members = [i for i in valid if ranks[i] // 4 == sender // 4]
            dest = 4*(sender//4) + source%4 if fixed_owner else (source if same_group(sender, source) else ranks[min(members)])
            region, slot = 'fm', (source, token, k)
        elif k in folded:
            dest, region, slot = 4*(sender//4)+source%4, 'fold', (source, token, k)
        elif topology in ('reduce8', 'pairfold') and not same_group(sender, source) and not same_plane(sender, source):
            dest, region = source ^ 2, 'relay'
        routes.append(RowRoute(k, sender, dest, region, slot))
    return routes


class QueueModel:
    """One physical SQ. RO delivery may reorder; SO waits all earlier writes."""
    def __init__(self, depth=8, seed=0):
        self.depth, self.head, self.tail = depth, 0, 0
        self.pending, self.memory, self.delivered = [], {}, set()
        self.random = random.Random(seed)
        self.credit_so = 0
        self.wraps = 0

    def put(self, key, value, so=False):
        if self.head-self.tail >= self.depth-1:
            # Reserved slot is used only for a private credit marker.
            self._append(('credit', self.credit_so), self.head, True)
            self.credit_so += 1
            self.quiet()
        self._append(key, value, so)

    def _append(self, key, value, so):
        if self.head and self.head % self.depth == 0:
            self.wraps += 1
        self.pending.append((self.head, key, value, so))
        self.head += 1

    def step(self):
        eligible = []
        for item in self.pending:
            seq, _, _, so = item
            if so and any(other[0] < seq for other in self.pending):
                continue
            # No later write can pass an earlier SO fence.
            if any(other[0] < seq and other[3] for other in self.pending):
                continue
            eligible.append(item)
        if not eligible:
            return False
        item = self.random.choice(eligible)
        self.pending.remove(item)
        seq, key, value, so = item
        self.memory[key] = value
        self.delivered.add(seq)
        if so:
            self.tail = seq+1
        return True

    def quiet(self):
        while self.step():
            pass
        self.tail = self.head


class BankModel:
    def __init__(self, consumers):
        self.consumers = frozenset(consumers)
        self.credit = [0, 0]
        self.active = {}

    def acquire(self, epoch):
        bank = (epoch-1) & 1
        if epoch < 1 or self.credit[bank] < max(0, epoch-2) or bank in self.active:
            raise RuntimeError('bank still owned by consumers')
        self.active[bank] = (epoch, set())
        return bank

    def consume(self, epoch, owner):
        bank = (epoch-1) & 1
        current, done = self.active[bank]
        if current != epoch or owner not in self.consumers or owner in done:
            raise RuntimeError('invalid consumer completion')
        done.add(owner)
        if done == self.consumers:
            self.credit[bank] = epoch
            del self.active[bank]


def wave_ready(signals, owners, epoch):
    return all(signals.get(owner, 0) >= epoch for owner in owners)


@dataclass
class Task:
    name: tuple
    dependencies: frozenset
    action: object
    priority: int = 0


def run_tasks(tasks, seed=0):
    """Fair nonblocking task scheduler; missing/cyclic dependencies are errors.

    Actions can drive QueueModel writes and consumption. The CPU scheduler does
    not model an NPU's instruction-level execution or prove hardware liveness.
    """
    rng = random.Random(seed)
    pending = {task.name: task for task in tasks}
    if len(pending) != len(tasks):
        raise ValueError('duplicate task owner')
    done, trace = set(), []
    while pending:
        ready = [task for task in pending.values() if task.dependencies <= done]
        if not ready:
            raise RuntimeError('dependency cycle or missing producer')
        priority = min(task.priority for task in ready)
        task = rng.choice([task for task in ready if task.priority == priority])
        task.action()
        done.add(task.name)
        trace.append(task.name)
        del pending[task.name]
    return trace


def simulate(topology, tokens, wave_tokens=32, seed=0, fixed_owner=True):
    """Deliver real scalar-coordinate payloads through both hops.

    tokens: mapping (source, token) -> (ranks[8], bf16_values[8], weights[8]).
    All sixteen ranks execute, including zero-local-row intermediates. SQ order
    and wave fences are modeled; this is not an instruction timing simulator.
    """
    inbox, queues, local, partials, outputs = {}, {}, {}, {}, {}
    rng = random.Random(seed)

    def queue(sender, dest):
        # Serialized owner per physical domain; Clos peers share sender SQ.
        domain = dest if same_group(sender, dest) else 16
        return queues.setdefault((sender, domain), QueueModel(16, seed+sender*17+domain))

    def put(sender, dest, key, value):
        if sender == dest:
            if key in inbox:
                raise RuntimeError('multiple writers')
            inbox[key] = value
        else:
            queue(sender, dest).put(key, value)

    def drain(wave, stage):
        for owner, q in queues.items():
            q.put(('epoch', stage, wave, owner), 1, True)
        active = list(queues.values())
        while active:
            q = rng.choice(active)
            if not q.step():
                active.remove(q)
        for q in queues.values():
            for key, value in q.memory.items():
                if key[0] != 'credit' and key[0] != 'epoch':
                    inbox[key] = value
            q.memory.clear()
            q.quiet()

    for (source, token), (ranks, values, weights) in tokens.items():
        for row in plan(topology, source, token, ranks, fixed_owner):
            key = ('raw', row.destination, row.region, source, token, row.k)
            if row.sender == row.destination:
                local[key] = values[row.k]
            else:
                put(row.sender, row.destination, key, values[row.k])
    # A wave is marked only after its raw data; arbitrary RO ordering is allowed.
    drain(0, 0)
    inbox.update(local)
    max_token = max((t for _, t in tokens), default=-1)
    for first in range(0, max_token+1, wave_tokens):
        work = [(s,t) for s,t in tokens if first <= t < first+wave_tokens]
        rng.shuffle(work)
        for source, token in work:
            ranks, _, weights = tokens[source, token]
            routes = plan(topology, source, token, ranks, fixed_owner)
            route_by_k = {r.k:r for r in routes}
            valid, sets = groups(topology, source, ranks)
            consumed = set()
            for index, ks in enumerate(sets):
                if not ks:
                    continue
                owner = route_by_k[ks[0]].destination
                vals = [0.0]*8
                for k in ks:
                    row = route_by_k[k]
                    assert row.destination == owner
                    vals[k] = inbox['raw',owner,row.region,source,token,k]
                # Explicit packet tag preserves single-original-k versus weighted partial.
                packet = (vals[ks[0]], ks[0]) if len(ks)==1 else (bf16(weighted_sum(vals,weights,ks)), None)
                target = ('partial',source,token,index)
                put(owner,source,target,packet)
                partials[source,token,index] = tuple(ks)
                consumed.update(ks)
            # No Final blocking: all producers of this wave are executed first.
        drain(first//wave_tokens, 1)
        for source, token in work:
            ranks, _, weights = tokens[source,token]
            valid, sets = groups(topology,source,ranks)
            terms, tail, consumed = {}, [], set()
            for index, ks in enumerate(sets):
                if not ks:
                    continue
                consumed.update(ks)
                value, original_k = inbox['partial',source,token,index]
                term = (value,1.0 if original_k is None else weights[original_k])
                if topology == 'pairfold' and index < len(sets)-1:
                    terms[min(ks)] = term
                else:
                    tail.append(term)
            for row in plan(topology,source,token,ranks,fixed_owner):
                if row.k not in consumed:
                    terms[row.k] = (inbox['raw',row.destination,row.region,source,token,row.k],weights[row.k])
            sequence = [terms[k] for k in sorted(terms)] + tail
            acc = None
            for value, weight in sequence:
                product = f32(value*weight)
                acc = product if acc is None else f32(acc+product)
            outputs[source,token] = bf16(0.0 if acc is None else acc)
    return outputs
