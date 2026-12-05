"""CPU specification tests; these do not execute production Ascend C helpers."""
import random
import struct
import pytest
from tests.elastic.ep16_s2b_model import (Layout, Frame, Slot, RoundLifecycle, INVALID, VERSION,
                            two_hop, source_plan, packet, parse_packet,
                            exchange_counts, prefixes, receiver_tasks)


@pytest.mark.parametrize('source', range(16))
def test_topology(source):
    assert sum(two_hop(source, d) for d in range(16)) == 6
    assert not two_hop(source, source ^ 2)
    assert all(not two_hop(source ^ 2, d) for d in range(16) if two_hop(source, d))


@pytest.mark.parametrize('bs', [32, 64, 128])
def test_layout(bs):
    layout = Layout(bs)
    end = 32768
    for offset, size in layout.regions.values():
        assert offset == end and offset % 32 == size % 32 == 0
        end += size
    assert end < 2**32
    if bs == 128:
        assert end == 1611177792
    desc = layout.descriptor(15, 23, 15, bs * 8 - 1)
    assert layout.decode(desc) == (15, 23, 15, bs * 8 - 1)
    assert layout.address(2**44, 1, desc >> 4) > 2**44 + 2**32
    with pytest.raises(ValueError):
        layout.decode(INVALID)


def routes_for(bs, mode, source):
    rng = random.Random(bs + source)
    relay = next(d for d in range(16) if two_hop(source, d))
    if mode == 'empty':
        return [[-1] * 8 for _ in range(bs)]
    if mode == 'hot':
        return [[relay * 24] * 8 for _ in range(bs)]
    if mode == 'direct':
        return [[source * 24 + k for k in range(8)] for _ in range(bs)]
    return [[rng.choice([-1, 384] + list(range(384))) for _ in range(8)] for _ in range(bs)]


@pytest.mark.parametrize('bs', [32, 64, 128])
@pytest.mark.parametrize('mode', ['empty', 'hot', 'direct', 'mixed'])
def test_end_to_end_values(bs, mode):
    routes = [routes_for(bs, mode, s) for s in range(16)]
    plans = [source_plan(routes[s], s) for s in range(16)]
    final = exchange_counts(plans, seed=bs)
    # Independent stable reference buckets, not production ordinal algorithm.
    buckets = [[[] for _ in range(24)] for _ in range(16)]
    slots = {}
    for s in range(16):
        expected_bitmap = 0
        for t, row in enumerate(routes[s]):
            for k, expert in enumerate(row):
                desc = plans[s][1][t][k]
                if not 0 <= expert < 384:
                    assert desc == INVALID
                    continue
                d, e = divmod(expert, 24)
                q = sum(1 for old in buckets[d][e] if old[0] == s)
                assert Layout(bs).decode(desc) == (d, e, s, q)
                assert (d, desc >> 4) not in slots
                slots[d, desc >> 4] = (s, t, k)
                buckets[d][e].append((s, t, k))
                if two_hop(s, d):
                    expected_bitmap |= 1 << t
        assert plans[s][2] == expected_bitmap
        assert plans[s][2] >> bs == 0
    for d in range(16):
        prefix, totals = prefixes(final, d)
        oracle = [item for bucket in buckets[d] for item in bucket]
        assert totals == [len(bucket) for bucket in buckets[d]]
        assert prefix[-1][-1] == len(oracle)
        rows = {}
        for s in range(16):
            for half in range(2):
                tasks = list(receiver_tasks(final, d, s, half))
                assert len(tasks) <= bs * 8
                for e, q, output_row in tasks:
                    slot = Layout(bs).slot(e, s, q)
                    assert output_row not in rows
                    rows[output_row] = slots[d, slot]
        assert [rows[i] for i in range(len(rows))] == oracle
    if mode == 'hot':
        assert max(Layout(bs).decode(desc)[3] for plan in plans
                   for row in plan[1] for desc in row) == bs * 8 - 1


@pytest.mark.parametrize('bs', [32, 64, 128])
@pytest.mark.parametrize('bank,epoch', [(1, 1), (0, 2), (1, 3), (0, 2**32 - 1)])
def test_wire(bs, bank, epoch):
    source = 0
    routes = routes_for(bs, 'hot', source)
    _, descriptors, bitmap = source_plan(routes, source)
    assert bitmap.bit_count() == bs
    payload = bytes((i % 251 for i in range(3696))) + bytes(16) + struct.pack('<8f', *range(8))
    wire = packet(payload, descriptors[-1], source, bs - 1, epoch, bs, bank)
    assert len(wire) == 4096
    assert wire[3968:3972] == struct.pack('<I', VERSION)
    assert wire[4064:] == struct.pack('<8I', *([epoch] * 8))
    actual, desc = parse_packet(wire, source, bs - 1, epoch, bs, bank)
    assert actual == payload and list(desc) == descriptors[-1]
    for index in (480, 4064, 3968, 4032):
        broken = bytearray(wire)
        broken[index] ^= 1
        with pytest.raises(ValueError):
            parse_packet(bytes(broken), source, bs - 1, epoch, bs, bank)
    # An in-range descriptor corruption is not a CRC error: the protocol
    # needs the independent route oracle to detect a wrong valid target.
    with pytest.raises(ValueError):
        parse_packet(wire, source, bs - 1, epoch, bs, bank ^ 1)


@pytest.mark.parametrize('bank', [0, 1])
def test_frame_visibility(bank):
    f = Frame(('source', 0, 1), bank)
    with pytest.raises(ValueError):
        f.publish_ready(1)
    with pytest.raises(ValueError):
        f.write_body(('source', 1, 1), bank, [0] * 24)
    f.write_body(f.owner, bank, [0] * 24)
    with pytest.raises(ValueError):
        f.publish_ready(1)
    f.complete_body()
    f.publish_ready(1)
    assert f.acquire(1, bank) == (0,) * 24
    for epoch, wrong_bank in [(2, bank), (1, bank ^ 1), (0, bank)]:
        with pytest.raises(ValueError):
            f.acquire(epoch, wrong_bank)
    f.ready = (1,) * 7 + (0,)
    with pytest.raises(ValueError):
        f.acquire(1, bank)


def test_packet_rejects_wrap_and_duplicate_slot():
    payload = bytes(3744)
    desc = Layout(32).descriptor(0, 0, 0, 0)
    with pytest.raises(ValueError):
        packet(payload, [desc] + [INVALID] * 7, 0, 0, 0, 32, 1)
    wire = packet(payload, [desc, desc] + [INVALID] * 6, 0, 0, 1, 32, 1)
    with pytest.raises(ValueError):
        parse_packet(wire, 0, 0, 1, 32, 1)


def test_rounds_empty_rank_cannot_skip_count_gate():
    life = RoundLifecycle()
    for n in range(1, 7):
        for s in range(15):
            life.enter(s, n)
        with pytest.raises(ValueError):
            life.complete(0, n, range(16))
        life.enter(15, n)
        with pytest.raises(ValueError):
            life.complete(0, n, range(15))
        with pytest.raises(ValueError):
            life.complete(0, n, range(16), payload_drained=False)
        for s in range(16):
            life.complete(s, n, range(16))
        assert min(life.completed) == n


def test_slot_wrap_and_scalar_visibility():
    slots = [Slot() for _ in range(8)]
    for token in range(17):
        slot = slots[token % 8]
        if token >= 8:
            with pytest.raises(ValueError):
                slot.load()
            slot.complete_mte3()
        slot.load()
        with pytest.raises(ValueError):
            slot.parse_header()
        slot.scalar_acquire()
        slot.parse_header()
        slot.wait_load()
        with pytest.raises(ValueError):
            slot.wait_load()
        slot.record()


@pytest.mark.parametrize('bs', [32, 64, 128])
def test_bitmap_and_zero_publication(bs):
    from tests.elastic.ep16_s2b_model import bitmap_body, parse_bitmap
    for bank in (0, 1):
        for mask in (0, 1, 1 << (bs - 1), (1 << bs) - 1):
            body = bitmap_body(mask, 15, bs, bank)
            frame = Frame(('bitmap', 15), bank)
            frame.write_body(frame.owner, bank, body)
            frame.complete_body()
            frame.publish_ready(3)
            received = bytes(frame.acquire(3, bank))
            tokens = parse_bitmap(received, 15, bs, bank)
            assert tokens == [t for t in range(bs) if mask >> t & 1]
            with pytest.raises(ValueError):
                parse_bitmap(received, 13, bs, bank)
        with pytest.raises(ValueError):
            bitmap_body(1 << bs, 15, bs, bank)


@pytest.mark.parametrize('seed', range(5))
def test_async_prefix_and_round_reuse(seed):
    from tests.elastic.ep16_s2b_model import scheduled_prefixes
    plans = [source_plan(routes_for(32, 'mixed', s), s) for s in range(16)]
    final = exchange_counts(plans, seed=seed)
    for d in range(16):
        expected, totals = prefixes(final, d)
        actual, blocks = scheduled_prefixes(final, d, seed)
        assert actual == expected
        assert set(blocks) == {24, 32, 40}
        assert b''.join(blocks[c] for c in (24, 32, 40)) == struct.pack('<24q', *totals)
    life, rng = RoundLifecycle(), random.Random(seed)
    steps = 0
    while min(life.completed) < 6:
        choices = []
        for s in range(16):
            if life.entered[s] == life.completed[s] and life.completed[s] < 6:
                choices.append(('enter', s, life.completed[s] + 1))
            elif life.entered[s] == life.completed[s] + 1 and min(life.entered) >= life.entered[s]:
                choices.append(('complete', s, life.entered[s]))
        assert choices
        op, s, n = rng.choice(choices)
        if op == 'enter':
            life.enter(s, n)
        else:
            life.complete(s, n, range(16))
        steps += 1
        assert steps <= 16 * 6 * 2


def test_payload_outputs_guards_and_task_match():
    from tests.elastic.ep16_s2b_model import match_task, next_epoch
    bs, source, target = 32, 0, 6
    routes = [[target * 24] * 8] + [[-1] * 8 for _ in range(bs - 1)]
    plan = source_plan(routes, source)
    payload = bytes((i % 251 for i in range(3696))) + bytes(16) + struct.pack('<8f', *range(8))
    wire = packet(payload, plan[1][0], source, 0, 1, bs, 1)
    received, descriptors = parse_packet(wire, source, 0, 1, bs, 1)
    hidden, scales = bytearray([0xA5] * (8 * 3584 + 64)), bytearray([0x5A] * (8 * 112 + 64))
    for q in reversed(range(8)):
        assert match_task(descriptors, Layout(bs), target, 0, source, q) == q
        hidden[32 + q * 3584:32 + (q + 1) * 3584] = received[:3584]
        scales[32 + q * 112:32 + (q + 1) * 112] = received[3584:3696]
        assert struct.unpack('<8f', received[3712:3744])[q] == q
    assert hidden[:32] == hidden[-32:] == bytes([0xA5]) * 32
    assert scales[:32] == scales[-32:] == bytes([0x5A]) * 32
    assert hidden[32:-32] == payload[:3584] * 8
    assert scales[32:-32] == payload[3584:3696] * 8
    with pytest.raises(ValueError):
        match_task(descriptors, Layout(bs), target ^ 1, 0, source, 0)
    assert next_epoch(0) == 1 and next_epoch(0xFFFFFFFE) == 0xFFFFFFFF
    with pytest.raises(ValueError):
        next_epoch(0xFFFFFFFF)
