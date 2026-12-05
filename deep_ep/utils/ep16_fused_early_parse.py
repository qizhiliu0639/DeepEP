"""3bcc counts diagnostic: fused Direct-first source issue and early relay preparation."""
from .ep16_receiver_envelopes_parse import _parse_receiver_envelope_records

FORMAT = 'ep16-fused-early-counts-v4'
COUNTS_TAG = 0x45503136524334
PRODUCTION_PARENT = '3bcc45d9a1601d7e46a472120f4a5128f084d2b8'
SCHEDULE_POINTS = ('source_issue_begin', 'source_issue_end', 'relay_compute_begin',
                   'relay_compute_end', 'relay_probe_begin', 'relay_probe_end')


def is_fused_early_capture(raw):
    return any(len(core) > 7 and len(core[7]) > 7 and core[7][7] == COUNTS_TAG for core in raw)


def parse_fused_early_records(raw, frequency_hz=None):
    result = _parse_receiver_envelope_records(raw, frequency_hz, COUNTS_TAG, None,
                                             self_source_direct=True, fused_early=True)
    def fail(core, message):
        raise ValueError(f'rank={result["rank"]} core={core["core"]}: {message}')
    def interval(core, stage, first, last):
        p = core['points']
        ticks = p[last]-p[first]
        row = dict(core=core['core'], role=core['role'], stage=stage,
                   first_tick=p[first], last_tick=p[last], total_ticks=ticks)
        if frequency_hz is not None:
            row['assumed_us'] = ticks*1e6/frequency_hz
        result['records'].append(row)
    for core, slots in zip(result['cores'], raw):
        words = [v for row in slots for v in row]
        p = core['points']
        p.update(zip(SCHEDULE_POINTS, words[40:46]))
        probe = words[46]
        core['relay_probe_result'] = probe
        if core['role'] != 'sender':
            if any(words[40:47]):
                fail(core, 'sender schedule points on receiver')
            if p['first_data_ready']:
                if not p['receive_begin'] <= p['first_data_ready'] <= p['payloads_issued']:
                    fail(core, 'invalid first_data_ready / payloads_issued order')
                interval(core, 'first_ready_to_payloads_issued', 'first_data_ready', 'payloads_issued')
            continue
        if any(p[k] for k in ('first_hop_begin','first_hop_end','direct_begin','direct_end')):
            fail(core, 'fused source must not fabricate separate first_hop/direct points')
        if probe not in (0, 1, 2):
            fail(core, 'invalid relay_probe_result')
        probe_order = ('relay_probe_begin', 'relay_probe_end') if probe else ()
        if not probe and any(p[k] for k in ('relay_probe_begin','relay_probe_end')):
            fail(core, 'relay_probe_begin/end without probe result')
        source = ('run_begin', 'source_plan_begin', 'source_plan_end', 'source_issue_begin')
        compute = ('relay_compute_begin', 'relay_compute_end', 'relay_plan_end')
        if probe == 2:
            if p['route_flag_wait_begin'] or p['route_flag_wait_end']:
                fail(core, 'early hit must not have route_flag_wait points')
            middle = (*probe_order, 'route_read_begin', 'route_read_end', 'relay_plan_begin',
                      *compute, 'source_issue_end')
        else:
            middle = (*probe_order, 'source_issue_end', 'relay_plan_begin', 'route_read_begin',
                      'route_flag_wait_begin', 'route_flag_wait_end', 'route_read_end', *compute)
        order = (*source, *middle, 'relay_begin', 'relay_end', 'send_drain_begin',
                 'send_drain_end', 'epoch_join_begin', 'epoch_join_end', 'run_end')
        previous = 0
        for point in order:
            value = p[point]
            if not value:
                fail(core, 'missing point ' + point)
            if not p['kernel_entry'] <= value <= p['before_finalize'] or value < previous:
                fail(core, 'invalid same-core order at point ' + point)
            previous = value
        core['relay_prepare_path'] = ('no_source_fallback', 'probe_miss_fallback', 'early_hit')[probe]
        interval(core, 'source_fused_issue_including_early_prepare', 'source_issue_begin', 'source_issue_end')
        interval(core, 'relay_plan_compute', 'relay_compute_begin', 'relay_compute_end')
        if probe:
            interval(core, 'one_shot_relay_probe', 'relay_probe_begin', 'relay_probe_end')
    for row in result['records']:
        if row['stage'] == 'relay_planning_including_route':
            row['stage'] = 'relay_plan_envelope_route_included_only_on_fallback'
    for core in result['cores']:
        p = core['points']
        run_ticks = p['run_end'] - p['run_begin']
        drain = 'send_drain_end' if core['role'] == 'sender' else 'receive_drain_end'
        if not p['run_begin'] <= p[drain] <= p['epoch_join_begin'] <= p['run_end']:
            fail(core, 'invalid business drain / epoch_join_begin order')
        core['business_end_point'] = drain
        core['business_elapsed_ticks'] = p[drain] - p['run_begin']
        if core['role'] == 'sender':
            continue
        order = ('run_begin', 'route_read_begin', 'route_read_end', 'receiver_plan_begin',
                 'receiver_plan_end', 'receive_begin', 'payloads_issued',
                 'receive_drain_begin', 'receive_drain_end', 'epoch_join_begin',
                 'epoch_join_end', 'run_end')
        if [p[k] for k in order] != sorted(p[k] for k in order):
            fail(core, 'invalid receiver route_read / planning / receive / drain order')
        wait = p['route_flag_wait_end'] - p['route_flag_wait_begin']
        if wait and not (p['route_read_begin'] <= p['route_flag_wait_begin'] <=
                         p['route_flag_wait_end'] <= p['route_read_end']):
            fail(core, 'route_flag_wait lies outside route_read')
        phases = dict(
            route_flag_wait=wait,
            route_read_ex_wait=p['route_read_end']-p['route_read_begin']-wait,
            receiver_planning=p['receiver_plan_end']-p['receiver_plan_begin'],
            pre_first_ready=(p['first_data_ready']-p['receive_begin']) if p['first_data_ready'] else None,
            post_first_ready=(p['payloads_issued']-p['first_data_ready']) if p['first_data_ready'] else None,
            empty_receive=(p['payloads_issued']-p['receive_begin']) if not p['first_data_ready'] else 0,
            receiver_drain=p['receive_drain_end']-p['receive_drain_begin'],
            epoch_join_publish=p['epoch_join_end']-p['epoch_join_begin'])
        phases['other_run'] = run_ticks - sum(v for v in phases.values() if v is not None)
        if phases['other_run'] < 0:
            fail(core, 'overlapping receiver accounting phases')
        core['receiver_partition'] = dict(denominator='run_end-run_begin', denominator_ticks=run_ticks,
            ticks=phases, fractions={k: v/run_ticks if v is not None and run_ticks else None
                                    for k,v in phases.items()},
            route_wait_inside_planning=False)
    result['global_last_finish'] = None
    result['global_last_finish_missing_reason'] = 'No calibrated cross-core clock domain evidence'
    result['longest_local_business_duration'] = {
        role: max((dict(core=c['core'], ticks=c['business_elapsed_ticks'], end_point=c['business_end_point'])
                   for c in result['cores'] if c['role'] == role), key=lambda c: c['ticks'])
        for role in ('sender', 'receiver_lower', 'receiver_upper')}
    result.update(format=FORMAT, schema=4, production_parent=PRODUCTION_PARENT,
                  schedule_first_word=40, schedule_points=list(SCHEDULE_POINTS), probe_result_word=46,
                  sender_schedule='Direct-first fused source with one early relay probe; fallback after source')
    result['interpretation'] += (
        ' Production3bcc: source issue includes the one-shot probe and, on hit, route read/relay plan. '
        'No separate FirstHop/Direct intervals exist. Stages nest and must not be added. '
        'Only phase boundaries read Clock; envelope tick counters remain zero. '
        'Output endpoints are submissions, not DMA completion. Longest same-core duration '
        'is not global last-finish or a calibrated cross-core critical path.')
    return result
