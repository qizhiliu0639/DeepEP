"""Independent pair2_strict route/numerical/control contract; not a device model."""
from .group4_fast_reference import bf16, fp32, error_metrics


def token_plan(source, experts):
    if not 0 <= source < 16 or len(experts) != 8:
        raise ValueError('requires EP16 source and eight slots')
    valid = [k for k, e in enumerate(experts) if 0 <= e < 384]
    pairs = {}
    for reducer in range(16):
        if reducer // 4 == source // 4 or (reducer ^ source) & 2:
            continue
        local = [k for k in valid if experts[k] // 24 == reducer]
        fm = [k for k in valid if experts[k] // 24 == (reducer ^ 2)]
        keys = sorted([*local, *fm])
        pairs[reducer] = dict(local=local, fm=fm, keys=keys,
            merge=bool(fm and len(keys) >= 2), forward=bool(fm and len(keys) == 1),
            anchor=keys[0] if keys else 8)
    merged = {k for p in pairs.values() if p['merge'] for k in p['keys']}
    partials = {p['anchor'] for p in pairs.values() if p['merge']}
    expected = [k for k in valid if k not in merged or k in partials]
    return dict(valid=valid, pairs=pairs, expected=expected,
        source_word=sum(1 << k for k in expected) | sum(1 << k for k in partials) << 8,
        partial_mask=sum(1 << k for k in partials))


def weighted_sum(rows, weights, keys, width):
    acc = [0.0] * width
    for i, k in enumerate(keys):
        term = [fp32(bf16(v) * fp32(weights[k])) for v in rows[k]]
        acc = term if i == 0 else [fp32(a + b) for a, b in zip(acc, term)]
    return acc


def combine(source, experts, rows, weights, width=None):
    plan = token_plan(source, experts)
    if len(rows) < 8 or len(weights) < 8:
        raise ValueError('requires eight slots')
    if width is None:
        if not plan['valid']:
            raise ValueError('empty token requires width')
        width = len(rows[plan['valid'][0]])
    if any(len(rows[k]) != width for k in plan['valid']):
        raise ValueError('valid widths differ')
    partials = {p['anchor']: [bf16(v) for v in weighted_sum(rows, weights, p['keys'], width)]
                for p in plan['pairs'].values() if p['merge']}
    acc = [0.0] * width
    for i, k in enumerate(plan['expected']):
        term = partials[k] if k in partials else [fp32(bf16(v) * fp32(weights[k])) for v in rows[k]]
        acc = list(term) if i == 0 else [fp32(a + b) for a, b in zip(acc, term)]
    golden = weighted_sum(rows, weights, plan['valid'], width)
    return dict(output=[bf16(v) for v in acc], fp32_golden=golden,
        bf16_golden=[bf16(v) for v in golden], partials=partials, plan=plan,
        model_accuracy_status='UNASSESSED')


class BankProtocol:
    """Abstract causal contract, excluding DMA/cache visibility and scheduling.

    Release of g is published at entry g+1 only after the previous local kernel
    (all local roles and all outstanding reads/writes/clears) completed.
    Complete generation words are explicit, so torn words cannot authorize reuse.
    """
    def __init__(self):
        self.last = [0] * 16
        self.done = [False] * 16
        self.credits = [[[0] * 8 for _ in range(16)] for _ in range(2)]
        self.frames = {}
        self.writing = set()

    def enter(self, rank, generation):
        if not 0 <= rank < 16 or generation != self.last[rank] + 1 or generation >= 2**32:
            raise ValueError('nonconsecutive or wrapped generation')
        previous = self.last[rank]
        if previous and not self.done[rank]:
            raise RuntimeError('prior local roles or DMA are not complete')
        if previous:
            self.credits[previous & 1][rank] = [previous] * 8
        self.last[rank] = generation
        self.done[rank] = False

    def acquire(self, generation):
        if generation < 1 or generation >= 2**32:
            raise ValueError('invalid generation')
        if generation > 2 and any(w < generation - 2
                                  for peer in self.credits[generation & 1] for w in peer):
            raise RuntimeError('old reader still owns bank')

    def publish(self, source, reducer, block, bs, generation, masks, weights, body_drained):
        if not (0 <= source < 16 and 0 <= reducer < 16 and source // 4 != reducer // 4
                and not ((source ^ reducer) & 2)):
            raise ValueError('control must follow same-plane cross-group edge')
        if bs not in (32, 64, 128) or not 0 <= block < bs // 8:
            raise ValueError('invalid block')
        if self.last[source] != generation:
            raise RuntimeError('publisher did not enter generation')
        self.acquire(generation)
        if not body_drained:
            raise RuntimeError('ready cannot precede body completion')
        if len(masks) != 8 or len(weights) != 8 or any(len(w) != 8 for w in weights):
            raise ValueError('requires eight token records')
        if any(m & ~0xffff or ((m >> 8) & ~(m & 255)) for m in masks):
            raise ValueError('F must be subset of M')
        key = (generation & 1, source, reducer, block)
        writer = (generation, source, reducer, block)
        if writer in self.writing:
            raise RuntimeError('duplicate control writer')
        self.writing.add(writer)
        self.frames[key] = dict(version=1, source=source, reducer=reducer, block=block, bs=bs,
            masks=tuple(masks), weights=tuple(tuple(w) for w in weights), flags=[generation] * 8)

    def read(self, source, reducer, block, bs, generation):
        frame = self.frames.get((generation & 1, source, reducer, block))
        if frame is None or frame['flags'] != [generation] * 8:
            raise RuntimeError('control stale, incomplete or torn')
        if (frame['version'], frame['source'], frame['reducer'], frame['block'], frame['bs']) != (1, source, reducer, block, bs):
            raise ValueError('control identity mismatch')
        return frame

    def finish(self, rank, generation, all_local_roles_drained):
        if self.last[rank] != generation or not all_local_roles_drained:
            raise RuntimeError('generation has outstanding local work')
        self.done[rank] = True
