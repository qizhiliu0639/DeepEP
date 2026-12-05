"""档2独立模式/tag：只解释本核Scalar包络，不解释为DMA busy。
Parse receiver envelopes with unchanged tier1 counters/stages and no cross-core subtraction.
"""
from .ep16_receiver_counts_parse import _parse_receiver_counter_records

FORMAT = 'ep16-receiver-envelopes-v2'
COUNTS_TAG = 0x45503136524332
TIMED_TAG = 0x45503136525432
FIELDS = (
    'pre_flag_batches', 'pre_flag_sampled', 'post_flag_batches', 'post_flag_sampled',
    'pre_flag_ticks', 'post_flag_ticks',
    'acquire_calls', 'acquire_pending_calls', 'acquire_empty_calls',
    'acquire_ticks', 'acquire_pending_ticks', 'acquire_empty_ticks',
    'wait_load_calls', 'wait_load_ticks', 'output_submit_calls', 'output_submit_ticks',
)
TICK_FIELDS = tuple(name for name in FIELDS if name.endswith('_ticks'))


def is_receiver_envelope_capture(raw):
    return any(len(core) > 7 and len(core[7]) > 7 and core[7][7] in (COUNTS_TAG, TIMED_TAG)
               for core in raw)


def _parse_receiver_envelope_records(raw, frequency_hz, counts_tag, timed_tag, *, self_source_direct=False, fused_early=False):
    tags = [core[7][7] for core in raw if len(core) > 7 and len(core[7]) > 7]
    if len(tags) != 56 or len(set(tags)) != 1 or tags[0] not in (counts_tag, timed_tag):
        raise ValueError('Missing/mixed receiver envelope mode tags')
    timed = tags[0] == timed_tag
    result = _parse_receiver_counter_records(raw, frequency_hz, tags[0], self_source_direct=self_source_direct, fused_early=fused_early)
    for core, slots in zip(result['cores'], raw):
        words = [v for row in slots for v in row]
        values = dict(zip(FIELDS, words[24:40]))
        c = core['receiver_counters']
        tasks = c['tasks']
        core['receiver_envelopes'] = values
        if core['role'] == 'sender' or not tasks:
            if any(values.values()):
                raise ValueError('Envelope observations on sender/empty receiver')
            core['envelopes_per_task'] = None
            continue
        if not timed and any(values[k] for k in TICK_FIELDS):
            raise ValueError('Counter-only mode must have zero envelope clocks')
        if values['pre_flag_batches'] + values['post_flag_batches'] != c['scan_batches']:
            raise ValueError('Flag batch split differs from tier1')
        if values['pre_flag_sampled'] + values['post_flag_sampled'] != c['sampled_tasks']:
            raise ValueError('Flag sampled split differs from tier1')
        for period in ('pre', 'post'):
            batches, sampled = values[period+'_flag_batches'], values[period+'_flag_sampled']
            if not batches <= sampled <= 8*batches:
                raise ValueError('Flag period batch size outside1..8')
        if not values['pre_flag_batches']:
            raise ValueError('Nonempty receiver must observe pre-first-ready scan')
        if any(values[k] != tasks for k in ('acquire_calls', 'wait_load_calls', 'output_submit_calls')):
            raise ValueError('Actual receiver call counts differ from tasks')
        if (values['acquire_pending_calls'] != max(tasks-8, 0)
                or values['acquire_empty_calls'] != min(tasks, 8)):
            raise ValueError('Unexpected eight-slot pending reuse observations')
        if values['acquire_ticks'] != values['acquire_pending_ticks'] + values['acquire_empty_ticks']:
            raise ValueError('Acquire envelope partition mismatch')
        if not values['acquire_pending_calls'] and values['acquire_pending_ticks']:
            raise ValueError('Pending ticks without pending Acquire')
        if not values['post_flag_batches'] and values['post_flag_ticks']:
            raise ValueError('Post-ready ticks without post-ready scan')
        core['envelopes_per_task'] = {k: v/tasks for k, v in values.items()}
    result.update(format=FORMAT, schema=2, counter_tag=tags[0],
                  envelope_mode='timed' if timed else 'counts',
                  envelope_first_word=24, envelope_fields=list(FIELDS))
    result['interpretation'] = result['interpretation'].replace(
        'Tier1 adds Scalar counter updates, no per-token clocks.', 'Tier1 counters retained.'
    ).replace('No per-slot waiting costs or DMA busy time are measured.',
              'No DMA busy time is measured.')
    result['interpretation'] += (' Tier2 timed mode adds two Scalar Clock calls per observed call; '
        'counter-only mode adds no envelope Clock calls. Envelopes include Scalar issue overhead, '
        'not DMA busy time. Pending Acquire means the existing WaitFlag branch was taken, '
        'not proof of a stall; empty Acquire is a separate call envelope. '
        'Pre-ready includes the flag scan that first finds a ready task. '
        'Times and sums are instrumented, nested/overlapped and not uninstrumented costs.')
    return result


def parse_receiver_envelope_records(raw, frequency_hz=None):
    """Legacy P2a modes only; source-first records require their independent parser."""
    return _parse_receiver_envelope_records(raw, frequency_hz, COUNTS_TAG, TIMED_TAG)
