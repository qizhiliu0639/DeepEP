"""Parse diagnostic EP16 stage boundaries; never compare clocks across cores."""
import math

FORMAT = 'ep16-p0-stage-cycles-v1'
TAG = 0x455031365030
POINTS = (
    'run_begin', 'epoch_load_submitted', 'route_publish_begin', 'route_publish_end',
    'route_read_begin', 'route_read_end', 'source_plan_begin', 'source_plan_end',
    'relay_plan_begin', 'relay_plan_end', 'send_drain_begin', 'send_drain_end',
    'receiver_plan_begin', 'receiver_plan_end', 'll_counts_begin', 'll_counts_end',
    'receive_begin', 'first_data_ready', 'payloads_issued', 'receive_drain_begin',
    'receive_drain_end', 'epoch_join_begin', 'epoch_join_end', 'run_end',
    'route_flag_wait_begin', 'route_flag_wait_end', 'first_hop_begin', 'first_hop_end',
    'direct_begin', 'direct_end', 'relay_begin', 'relay_end',
)
STAGES = {
    'kernel_envelope': ('kernel_entry', 'before_finalize'),
    'magic_rotate_envelope': ('config_ready', 'magic_end'),
    'entry_to_run': ('kernel_entry', 'run_begin'),
    'epoch_load_submit': ('run_begin', 'epoch_load_submitted'),
    'route_publish': ('route_publish_begin', 'route_publish_end'),
    'route_read_including_wait': ('route_read_begin', 'route_read_end'),
    'route_flag_wait': ('route_flag_wait_begin', 'route_flag_wait_end'),
    'source_planning': ('source_plan_begin', 'source_plan_end'),
    'relay_planning_including_route': ('relay_plan_begin', 'relay_plan_end'),
    'first_hop_issue': ('first_hop_begin', 'first_hop_end'),
    'direct_issue': ('direct_begin', 'direct_end'),
    'relay_issue': ('relay_begin', 'relay_end'),
    'sender_drain': ('send_drain_begin', 'send_drain_end'),
    'receiver_planning_including_LL': ('receiver_plan_begin', 'receiver_plan_end'),
    'LL_counts_conversion_and_writeback': ('ll_counts_begin', 'll_counts_end'),
    'receive_poll_load_output': ('receive_begin', 'payloads_issued'),
    'receive_to_first_ready': ('receive_begin', 'first_data_ready'),
    'receiver_drain': ('receive_drain_begin', 'receive_drain_end'),
    'epoch_join_and_publish': ('epoch_join_begin', 'epoch_join_end'),
    'run': ('run_begin', 'run_end'),
}


def is_stage_capture(raw):
    return any(len(core) > 7 and len(core[7]) > 7 and core[7][7] == TAG for core in raw)


def _parse_stage_records(raw, frequency_hz, expected_tag, *, self_source_direct=False, fused_early=False):
    if frequency_hz is not None and (
        isinstance(frequency_hz, bool) or not isinstance(frequency_hz, (int, float))
        or not math.isfinite(frequency_hz) or frequency_hz <= 0
    ):
        raise ValueError('Invalid counter frequency')
    if len(raw) != 56:
        raise ValueError('EP16 stages require the actual 56-core launch')
    records, cores, identity = [], [], None
    for core, slots in enumerate(raw):
        if len(slots) != 80 or any(len(row) != 8 for row in slots):
            raise ValueError('Stage record must retain the [56,80,8] reference ABI')
        words = [v for row in slots for v in row]
        if any(type(v) is not int or not 0 <= v < 2**64 for v in words):
            raise ValueError('Invalid uint64 stage word')
        if words[63] != expected_tag or words[51:54] != [core, 16, 56]:
            raise ValueError('Stage tag or core/world identity mismatch')
        if words[55:57] != [4, 1] or words[59:62] != [0x4C4C4350, 1, 1]:
            raise ValueError('Incomplete diagnostic header')
        current = (words[50], words[54])
        if not 0 <= current[0] < 16 or not 1 <= current[1] <= 128:
            raise ValueError('Invalid rank/BS')
        if identity is not None and current != identity:
            raise ValueError('Mixed rank/BS across cores')
        identity = current
        points = dict(zip(POINTS, words[96:128]))
        points.update(kernel_entry=words[0], config_ready=words[1],
                      magic_end=words[2], before_finalize=words[57])
        required = ['kernel_entry', 'config_ready', 'magic_end', 'before_finalize',
                    'run_begin', 'epoch_load_submitted', 'run_end', 'epoch_join_begin',
                    'epoch_join_end', 'route_read_begin', 'route_read_end']
        waits = ('route_flag_wait_begin', 'route_flag_wait_end')
        # Opt-in v3 contract: source=(core-24)%16, read directly for source==rank.
        # Legacy P0/v1/v2 keep their unconditional wait requirement.
        direct_self = self_source_direct and core in (24+words[50], 40+words[50])
        if direct_self:
            unexpected = [name for name in waits if points[name]]
            if unexpected:
                raise ValueError(f'Unexpected selfsource wait rank={words[50]} core={core}: '
                                 + ', '.join(unexpected))
        elif not (fused_early and core < 24):
            required += waits
        sender = core < 24
        required += (['source_plan_begin', 'source_plan_end', 'relay_plan_begin',
                      'relay_plan_end', 'first_hop_begin', 'first_hop_end', 'direct_begin',
                      'direct_end', 'relay_begin', 'relay_end', 'send_drain_begin',
                      'send_drain_end'] if sender else
                     ['receiver_plan_begin', 'receiver_plan_end', 'receive_begin',
                      'payloads_issued', 'receive_drain_begin', 'receive_drain_end'])
        if fused_early and sender:
            required = [p for p in required if p not in (
                "first_hop_begin", "first_hop_end", "direct_begin", "direct_end")]
        publisher = 24 + (words[50] ^ 2)
        if core == publisher:
            required += ['route_publish_begin', 'route_publish_end']
        elif points['route_publish_begin'] or points['route_publish_end']:
            raise ValueError('Route publication appeared outside its owning core')
        if core == 40:
            required += ['ll_counts_begin', 'll_counts_end']
        elif points['ll_counts_begin'] or points['ll_counts_end']:
            raise ValueError('LL count conversion appeared outside core40')
        missing = [name for name in required if not points[name]]
        if missing:
            raise ValueError(f'Missing required EP16 stage point rank={words[50]} core={core}: '
                             + ', '.join(missing))
        if not points['kernel_entry'] <= points['run_begin'] <= points['run_end'] <= points['before_finalize']:
            raise ValueError('Invalid core interval')
        if any(v and not points['kernel_entry'] <= v <= points['before_finalize'] for v in points.values()):
            raise ValueError('Stage clock outside its own core interval')
        role = 'sender' if sender else 'receiver_upper' if core >= 40 else 'receiver_lower'
        for name, (first, last) in STAGES.items():
            begin, end = points[first], points[last]
            # First-data-ready can be absent for a receiver with no payload tasks.
            if name == 'receive_to_first_ready' and not end:
                continue
            if bool(begin) != bool(end):
                raise ValueError(f'Incomplete stage pair rank={words[50]} core={core}: {first}, {last}')
            if not begin:
                continue
            if end < begin:
                raise ValueError('Negative same-core stage: ' + name)
            record = dict(core=core, role=role, stage=name, first_tick=begin,
                          last_tick=end, total_ticks=end-begin)
            if frequency_hz is not None:
                record['assumed_us'] = (end-begin)*1e6/frequency_hz
            records.append(record)
        traffic = dict(mte2_submissions=words[4], mte2_requested_bytes=words[5],
                       mte3_submissions=words[6], mte3_requested_bytes=words[7])
        if any(bool(words[i]) != bool(words[i+1]) for i in (4, 6)):
            raise ValueError('Incomplete MTE submission/byte counters')
        cores.append(dict(core=core, role=role, points=points, traffic=traffic))
    return dict(format=FORMAT, schema=1, native_header_schema=4, rank=identity[0],
                world_size=16, num_tokens=identity[1], active_aiv=56,
                frequency_hz=frequency_hz, records=records, cores=cores,
                interpretation='Diagnostic build; same-core integer differences only. '
                'Nested phases cannot be added. Issue endpoints are Scalar submission, '
                'not DMA execution intervals; core40 LL stage includes reads, conversion '
                'and drained output writes. Traffic counts DataCopy submissions and logical GM bytes '
                '(blocks times block length), excluding strides, UB padding, generic magic '
                'and diagnostic publication; includes flag polling and epoch IO. Clock units '
                'are raw cycles; microseconds '
                'use the supplied frequency assumption.')


def parse_stage_records(raw, frequency_hz=None):
    """Parse only the legacy P0 tag; receiver-count records use their own parser."""
    return _parse_stage_records(raw, frequency_hz, TAG)
