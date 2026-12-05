"""EP16接收档1计数解析；独立tag/schema，共享旧阶段的严格边界验证。
Parse receiver counter v1 records, retaining same-core stages without reinterpreting legacy fields.
"""
from .ep16_stage_profile_parse import _parse_stage_records

FORMAT = 'ep16-receiver-counts-v1'
TAG = 0x45503136524331
FIRST_WORD = 8
COUNTERS = (
    'tasks', 'issued', 'scan_batches', 'sampled_tasks', 'ready_hits',
    'pending_passes', 'pending_rescans', 'ready_chunks', 'output_calls',
    'output_rows', 'output_count1', 'output_count2', 'output_count3',
    'output_count4', 'output_count_other', 'payload_loads',
)


def is_receiver_counter_capture(raw):
    return any(len(core) > 7 and len(core[7]) > 7 and core[7][7] == TAG for core in raw)


def _parse_receiver_counter_records(raw, frequency_hz, expected_tag, *, self_source_direct=False, fused_early=False):
    # The common validator reads only the unchanged stage/header/traffic fields.
    # It requires the new tag on every core; public legacy parsing rejects it.
    result = _parse_stage_records(raw, frequency_hz, expected_tag, self_source_direct=self_source_direct, fused_early=fused_early)
    for core, slots in zip(result['cores'], raw):
        words = [value for row in slots for value in row]
        counts = dict(zip(COUNTERS, words[FIRST_WORD:FIRST_WORD+len(COUNTERS)]))
        core['receiver_counters'] = counts
        if core['role'] == 'sender':
            if any(counts.values()):
                raise ValueError('Receiver counters appeared on sender')
            core['per_task'] = None
            core['stage_ticks_per_task'] = None
            continue
        tasks = counts['tasks']
        if any(counts[name] != tasks for name in (
            'issued', 'ready_hits', 'payload_loads', 'output_rows', 'output_calls', 'output_count1',
        )):
            raise ValueError('Receiver tasks/issued/loads/ready/output count1 mismatch')
        if any(counts[name] for name in ('output_count2', 'output_count3', 'output_count4', 'output_count_other')):
            raise ValueError('EP16 must output one row per OutputDense call')
        if tasks:
            if not core['points']['first_data_ready']:
                raise ValueError('Nonempty receiver missing first-ready point')
            if not counts['pending_passes'] or counts['pending_rescans'] != counts['pending_passes']-1:
                raise ValueError('Invalid pending pass/rescan counters')
            if not counts['scan_batches'] or not counts['ready_chunks'] or counts['sampled_tasks'] < tasks:
                raise ValueError('Missing receiver scan/chunk counters')
            if not counts['ready_chunks'] <= tasks <= 4*counts['ready_chunks']:
                raise ValueError('Issue chunk size outside1..4')
            if not counts['scan_batches'] <= counts['sampled_tasks'] <= 8*counts['scan_batches']:
                raise ValueError('Flag sampling batch size outside1..8')
        elif any(counts.values()) or core['points']['first_data_ready']:
            raise ValueError('Empty receiver must retain zero counters')
        # Empty outputs have no per-task denominator; never substitute zero time.
        core['per_task'] = ({name: value/tasks for name, value in counts.items()}
                            if tasks else None)
        core['stage_ticks_per_task'] = ({r['stage']: r['total_ticks']/tasks
                                        for r in result['records'] if r['core'] == core['core']}
                                       if tasks else None)
    result.update(format=FORMAT, schema=1, counter_tag=expected_tag, counter_first_word=FIRST_WORD,
                  counter_names=list(COUNTERS), production_parent='481dfd1d0e2b96e64200019bb415567a7356b52b')
    result['interpretation'] += (' Tier1 adds Scalar counter updates, no per-token clocks. '
                                'Counters are exported once after business completion. '
                                'ready_chunks are <=4 issue chunks, not sampled readyCount batches. '
                                'No per-slot waiting costs or DMA busy time are measured.')
    return result


def parse_receiver_counter_records(raw, frequency_hz=None):
    """Tier1 public parser rejects all tier2 modes."""
    return _parse_receiver_counter_records(raw, frequency_hz, TAG)
