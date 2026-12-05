"""Executable S2b protocol specification. No production kernel or NPU emulation.

Visibility states model required ordering, not hardware atomicity or latency.
"""
from bisect import bisect_right
from dataclasses import dataclass
import random
import struct

RANKS, EXPERTS, TOPK = 16, 24, 8
VERSION, INVALID = 0x53324201, 0xFFFFFFFF
BANK_BYTES = 1 << 32


def two_hop(source, target):
    return bool((source ^ target) & 2) and source // 4 != target // 4


def cookie(bs, bank):
    if bs not in (32, 64, 128) or bank not in (0, 1):
        raise ValueError('unsupported BS/bank')
    return 0x01000000 | bank << 16 | bs


@dataclass(frozen=True)
class Layout:
    bs: int

    def __post_init__(self):
        cookie(self.bs, 0)

    @property
    def capacity(self):
        return self.bs * TOPK

    @property
    def regions(self):
        sizes = [('recv', EXPERTS * RANKS * self.capacity * 4096),
                 ('mirror', self.bs * 4096), ('counts', 2048),
                 ('staging', 2048), ('bitmap', 64), ('totals', 1536),
                 ('prefix', 1536), ('prefix_ready', 768)]
        offset, regions = 32768, {}
        for name, size in sizes:
            regions[name] = (offset, size)
            offset += size
        assert offset < BANK_BYTES
        return regions

    def slot(self, expert, source, ordinal):
        if not (0 <= expert < 24 and 0 <= source < 16 and
                0 <= ordinal < self.capacity):
            raise ValueError('slot out of bounds')
        return (expert * 16 + source) * self.capacity + ordinal

    def descriptor(self, target, expert, source, ordinal):
        if not 0 <= target < 16:
            raise ValueError('target out of bounds')
        return self.slot(expert, source, ordinal) << 4 | target

    def decode(self, descriptor):
        if not 0 <= descriptor < 24 * 16 * self.capacity * 16:
            raise ValueError('descriptor out of bounds')
        slot, target = descriptor >> 4, descriptor & 15
        region, ordinal = divmod(slot, self.capacity)
        expert, source = divmod(region, 16)
        return target, expert, source, ordinal

    def address(self, peer_base, bank, slot):
        cookie(self.bs, bank)
        if not 0 <= slot < 24 * 16 * self.capacity:
            raise ValueError('address outside recv')
        return peer_base + bank * BANK_BYTES + 32768 + slot * 4096


def source_plan(routes, source):
    """Segment-local prefix seeding, independent of segment execution order."""
    bs, layout = len(routes), Layout(len(routes))
    if not 0 <= source < 16 or any(len(row) != 8 for row in routes):
        raise ValueError('invalid source/routes')
    flat = [e for row in routes for e in row]
    counts = [[0] * 24 for _ in range(16)]
    descriptors = [[INVALID] * 8 for _ in range(bs)]
    for segment in range(24):
        first, end = segment * bs // 24, (segment + 1) * bs // 24
        seeds = [0] * 384
        for e in flat[:first * 8]:
            if 0 <= e < 384:
                seeds[e] += 1
        for token in range(first, end):
            for k, e in enumerate(routes[token]):
                if 0 <= e < 384:
                    target, expert = divmod(e, 24)
                    descriptors[token][k] = layout.descriptor(target, expert, source, seeds[e])
                    seeds[e] += 1
                    counts[target][expert] += 1
    bitmap = sum(1 << t for t, row in enumerate(routes)
                 if any(0 <= e < 384 and two_hop(source, e // 24) for e in row))
    return counts, descriptors, bitmap


def packet(payload, descriptors, source, token, epoch, bs, bank):
    """payload contains unchanged hidden/scales/pad/weights (3744 bytes)."""
    if len(payload) != 3744 or payload[3696:3712] != bytes(16):
        raise ValueError('payload or scale padding')
    if (not 0 < epoch < (1 << 32) or not 0 <= source < 16 or
            not 0 <= token < bs or len(descriptors) != 8):
        raise ValueError('packet identity')
    layout = Layout(bs)
    valid = relay = 0
    for k, desc in enumerate(descriptors):
        if desc == INVALID:
            continue
        target, _, src, _ = layout.decode(desc)
        if src != source:
            raise ValueError('descriptor source')
        valid |= 1 << k
        relay |= int(two_hop(source, target)) << k
    header = struct.pack('<8I', VERSION, source, token, valid, relay,
                         valid.bit_count(), epoch, cookie(bs, bank))
    logical = payload + header + struct.pack('<8I', *descriptors) + bytes(32)
    flags = struct.pack('<8I', *([epoch] * 8))
    return b''.join(logical[i:i + 480] + flags for i in range(0, 3840, 480))


def parse_packet(wire, source, token, epoch, bs, bank):
    if len(wire) != 4096:
        raise ValueError('wire length')
    parts = []
    for i in range(0, 4096, 512):
        if struct.unpack('<8I', wire[i + 480:i + 512]) != (epoch,) * 8:
            raise ValueError('stale/partial payload flags')
        parts.append(wire[i:i + 480])
    logical = b''.join(parts)
    header = struct.unpack('<8I', logical[3744:3776])
    version, src, tok, valid, relay, count, ep, ck = header
    if (version, src, tok, ep, ck) != (VERSION, source, token, epoch, cookie(bs, bank)):
        raise ValueError('header identity')
    descriptors = struct.unpack('<8I', logical[3776:3808])
    if logical[3808:] != bytes(32) or logical[3696:3712] != bytes(16):
        raise ValueError('reserved/padding corrupted')
    expected = packet(logical[:3744], descriptors, source, token, epoch, bs, bank)
    if expected != wire or valid.bit_count() != count or relay & ~valid:
        raise ValueError('mask/header mismatch')
    active = [d for d in descriptors if d != INVALID]
    if len(active) != len(set(active)):
        raise ValueError('duplicate slot')
    return logical[:3744], descriptors


class Frame:
    """Explicit body completion before ready; owner is a model provenance key."""
    def __init__(self, owner, bank):
        self.owner, self.bank = owner, bank
        self.body = None
        self.body_done = False
        self.ready = (0,) * 8

    def write_body(self, owner, bank, body):
        if (owner, bank) != (self.owner, self.bank) or self.body is not None:
            raise ValueError('wrong owner/bank or duplicate publication')
        self.body = tuple(body)

    def complete_body(self):
        if self.body is None:
            raise ValueError('missing body')
        self.body_done = True

    def publish_ready(self, epoch):
        if not self.body_done or not 0 < epoch < (1 << 32):
            raise ValueError('ready before completed body / invalid epoch')
        self.ready = (epoch,) * 8

    def acquire(self, epoch, bank):
        if bank != self.bank or self.ready != (epoch,) * 8 or not self.body_done or epoch == 0:
            raise ValueError('not acquired')
        return self.body


def exchange_counts(plans, epoch=1, bank=1, seed=0):
    """256 producer state machines: publish own frame before paired wait."""
    final, staging, states = {}, {}, {(s, d): 0 for s in range(16) for d in range(16)}
    rng = random.Random(seed)

    def publish(table, key, owner, body):
        if key in table:
            raise ValueError('multiple frame writers')
        f = Frame(owner, bank)
        f.write_body(owner, bank, body)
        f.complete_body()
        f.publish_ready(epoch)
        table[key] = f

    while states:
        progress = False
        work = list(states)
        rng.shuffle(work)
        for s, d in work:
            if states[s, d] == 0:
                if two_hop(s, d):
                    publish(staging, (s ^ 2, d), ('source', s, d), plans[s][0][d])
                else:
                    publish(final, (d, s), ('source', s, d), plans[s][0][d])
                states[s, d] = 1
                progress = True
            elif not two_hop(s ^ 2, d):
                del states[s, d]
                progress = True
            elif (s, d) in staging:
                body = staging[s, d].acquire(epoch, bank)
                publish(final, (d, s ^ 2), ('relay', s, d), body)
                del states[s, d]
                progress = True
        if not progress:
            raise AssertionError('count dependency deadlock')
    assert len(final) == 256 and len(staging) == 96
    return {key: f.acquire(epoch, bank) for key, f in final.items()}


def prefixes(final, target):
    counts = [[final[target, s][e] for s in range(16)] for e in range(24)]
    totals = [sum(row) for row in counts]  # all totals published before prefix waits
    base, result = 0, []
    for e in range(24):
        row, running = [], base
        for value in counts[e]:
            running += value
            row.append(running)
        result.append(row)
        base += totals[e]
    return result, totals


def receiver_tasks(final, target, source, half):
    prefix, _ = prefixes(final, target)
    experts = range(half * 12, half * 12 + 12)
    boundaries, total = [], 0
    for e in experts:
        total += final[target, source][e]
        boundaries.append(total)
    for task in range(total):
        index = bisect_right(boundaries, task)
        e = half * 12 + index
        q = task - (boundaries[index - 1] if index else 0)
        row = prefix[e][source] - final[target, source][e] + q
        yield e, q, row


class RoundLifecycle:
    """Counts are mandatory even for empty ranks. No model global barrier."""
    def __init__(self):
        self.entered, self.completed = [0] * 16, [0] * 16

    def enter(self, rank, round_number):
        if self.completed[rank] != round_number - 1 or self.entered[rank] != round_number - 1:
            raise ValueError('out of order / concurrent launch')
        if round_number >= 3 and min(self.completed) < round_number - 2:
            raise AssertionError('unsafe bank reuse')
        self.entered[rank] = round_number

    def complete(self, rank, round_number, seen_sources, payload_drained=True):
        if (self.entered[rank] != round_number or self.completed[rank] != round_number - 1 or
                set(seen_sources) != set(range(16)) or min(self.entered) < round_number or
                not payload_drained):
            raise ValueError('incomplete count participation or payload')
        self.completed[rank] = round_number


class Slot:
    """Required event dependencies, not a hardware event implementation."""
    def __init__(self):
        self.state, self.scalar_ready = 'free', False

    def load(self):
        if self.state != 'free':
            raise ValueError('overwrite before MTE3 completion')
        self.state, self.scalar_ready = 'loaded', False

    def scalar_acquire(self):
        if self.state not in ('loaded', 'waited'):
            raise ValueError('no MTE2 load')
        self.scalar_ready = True

    def parse_header(self):
        if not self.scalar_ready:
            raise ValueError('missing MTE2_S')

    def wait_load(self):
        if self.state != 'loaded':
            raise ValueError('WaitLoad consumed twice or missing load')
        self.state = 'waited'

    def record(self):
        if self.state != 'waited':
            raise ValueError('output before WaitLoad')
        self.state = 'pending'

    def complete_mte3(self):
        if self.state != 'pending':
            raise ValueError('missing Record')
        self.state = 'free'


def bitmap_body(mask, source, bs, bank):
    if not 0 <= source < 16 or mask < 0 or mask >> bs:
        raise ValueError('bitmap bounds')
    return mask.to_bytes(16, 'little') + struct.pack('<4I', VERSION, source, bs, cookie(bs, bank))


def parse_bitmap(body, source, bs, bank):
    if len(body) != 32 or body[16:] != struct.pack('<4I', VERSION, source, bs, cookie(bs, bank)):
        raise ValueError('bitmap identity')
    mask = int.from_bytes(body[:16], 'little')
    if mask >> bs:
        raise ValueError('bitmap above BS')
    return [token for token in range(bs) if mask >> token & 1]


def scheduled_prefixes(final, target, seed=0):
    """24 owners first publish T, then wait only for earlier published T."""
    rng, pending, totals, output = random.Random(seed), {e: 0 for e in range(24)}, {}, {}
    while pending:
        progress = False
        order = list(pending)
        rng.shuffle(order)
        for e in order:
            if pending[e] == 0:
                totals[e] = sum(final[target, s][e] for s in range(16))
                pending[e] = 1
                progress = True
            elif all(f in totals for f in range(e)):
                running, row = sum(totals[f] for f in range(e)), []
                for s in range(16):
                    running += final[target, s][e]
                    row.append(running)
                output[e] = row
                del pending[e]
                progress = True
        if not progress:
            raise AssertionError('prefix deadlock')
    # Three 64-byte public int64 blocks, no shared 32-byte writer blocks.
    total_blocks = {24 + first: struct.pack('<8q', *(totals[e] for e in range(first, first + 8)))
                    for first in (0, 8, 16)}
    return [output[e] for e in range(24)], total_blocks


def match_task(descriptors, layout, target, expert, source, ordinal):
    expected = layout.descriptor(target, expert, source, ordinal)
    matches = [k for k, desc in enumerate(descriptors) if desc == expected]
    if len(matches) != 1:
        raise ValueError('task/descriptor mismatch')
    return matches[0]


def next_epoch(epoch):
    if not 0 <= epoch < 0xFFFFFFFF:
        raise ValueError('epoch exhausted: retire session and initialize fresh storage')
    return epoch + 1
