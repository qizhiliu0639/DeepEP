"""586 source-first诊断：独立v3身份与本核发送顺序验证。
Parse source-before-relay stages without reinterpreting P2a envelope records.
"""
from .ep16_receiver_envelopes_parse import _parse_receiver_envelope_records

FORMAT = 'ep16-source-first-envelopes-v3'
COUNTS_TAG = 0x45503136524333
TIMED_TAG = 0x45503136525433
PRODUCTION_PARENT = '586caf8b9489ecf016ad2ac47fca6abad120d7a4'
SCHEDULE_POINTS = ('source_issue_begin', 'source_issue_end',
                   'relay_compute_begin', 'relay_compute_end')


def is_source_first_capture(raw):
    return any(len(core) > 7 and len(core[7]) > 7 and core[7][7] in (COUNTS_TAG, TIMED_TAG)
               for core in raw)


def parse_source_first_records(raw, frequency_hz=None):
    result = _parse_receiver_envelope_records(raw, frequency_hz, COUNTS_TAG, TIMED_TAG, self_source_direct=True)
    for core, slots in zip(result['cores'], raw):
        words = [v for row in slots for v in row]
        extra = dict(zip(SCHEDULE_POINTS, words[40:44]))
        p = core['points']
        p.update(extra)
        if core['role'] != 'sender':
            if any(extra.values()):
                raise ValueError('Sender schedule points on receiver')
            continue
        order = ('run_begin', 'source_plan_begin', 'source_plan_end',
                 'source_issue_begin', 'first_hop_begin', 'first_hop_end',
                 'direct_begin', 'direct_end', 'source_issue_end', 'relay_plan_begin',
                 'route_read_begin', 'route_flag_wait_begin', 'route_flag_wait_end',
                 'route_read_end', 'relay_compute_begin', 'relay_compute_end',
                 'relay_plan_end', 'relay_begin', 'relay_end', 'send_drain_begin',
                 'send_drain_end', 'epoch_join_begin', 'epoch_join_end', 'run_end')
        values = [p[k] for k in order]
        if not all(values) or values != sorted(values):
            raise ValueError('Invalid source-first sender schedule')
        for stage, first, last in (
            ('source_issue', 'source_issue_begin', 'source_issue_end'),
            ('relay_plan_compute', 'relay_compute_begin', 'relay_compute_end'),
        ):
            ticks = p[last]-p[first]
            row = dict(core=core['core'], role='sender', stage=stage,
                       first_tick=p[first], last_tick=p[last], total_ticks=ticks)
            if frequency_hz is not None:
                row['assumed_us'] = ticks*1e6/frequency_hz
            result['records'].append(row)
    result.update(format=FORMAT, schema=3, production_parent=PRODUCTION_PARENT,
                  schedule_first_word=40, schedule_points=list(SCHEDULE_POINTS),
                  sender_schedule='source_plan -> source_issue -> relay_wait/plan -> relay_issue')
    result['interpretation'] += (
        ' Production586 retains packet reuse and direct MTE2_MTE3 payload notifications. '
        'WaitLoad issues a wait consumed on MTE3; Acquire issues MTE3_MTE2 consumed on MTE2. '
        'Dense output has no V_MTE3 BeginOutput. Scalar Clock envelopes do not measure '
        'these pipelines\' actual stalls or DMA completion; small ticks cannot exclude long downstream waits. '
        'Source issue includes FirstHop and Direct after BeginTokens; relay compute excludes '
        'the route wait/read but includes BuildEp16SegmentTasks. No additional business synchronization.')
    return result
