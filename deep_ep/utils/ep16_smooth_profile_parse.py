"""Strict CPU parser for EP16SM1; clocks are comparable only within a core."""
import math

FORMAT = 'ep16-smooth-stage-profile-v1'
TAG = 0x45503136534D31
SCHEMA = 1
POINTS = ('Entry EpochReady RoleBegin RouteLoaded SourceSeeded SlotsInitialized SourceBegin SourceEnd '
          'RelayCountBegin RelayCountEnd RelayBegin RelayEnd SenderDrainEnd ControlBegin ControlEnd '
          'CountsWaitBegin CountsWaitEnd PrefixEnd TasksEnd RecvBegin FirstReady RecvEnd RecvDrainEnd '
          'RoleEnd EpochJoinBegin EpochJoinEnd BusinessEnd').split()
STATS = ('SourceStageTicks SourceLoadWaitTicks SourceIssueTicks SourceReuseTicks RelayMirrorWaitTicks '
         'RelayLoadTicks RelayIssueTicks SenderDrainTicks ProbeTicks PrepareTicks QuantTicks OutputIssueTicks '
         'ReceiverReuseTicks ReceiverLoadTicks ResidentTicks SourceTokens DirectCalls FirstHopCalls RelayTokens '
         'RelayCalls ProbeCalls ProbeTasks ReadyTasks ResidentLoads OutputRows SourceInputBytes SourceOutputBytes '
         'RelayOutputBytes ReceiverInputBytes ReceiverOutputBytes InitSlots Reserved').split()
ROLES = ('sender', 'receiver_producer', 'receiver_relay', 'receiver_only')


def is_smooth(raw):
    """Any matching tag selects strict Smooth parsing, including mixed captures."""
    try:
        return any([value for slot in core for value in slot][127] == TAG for core in raw)
    except (TypeError, IndexError):
        return False


def parse_records(raw, operation='dispatch', frequency_hz=1_000_000_000):
    if operation != 'dispatch':
        raise ValueError('Smooth profile supports dispatch only')
    if frequency_hz is not None and (not math.isfinite(frequency_hz) or frequency_hz <= 0):
        raise ValueError('Counter frequency must be finite and positive')
    if not isinstance(raw, (list, tuple)) or len(raw) != 56:
        raise ValueError('Smooth profile requires shape [56,80,8], stride 640')
    records = []
    identity = None
    for core, tensor in enumerate(raw):
        if not isinstance(tensor, (list, tuple)) or len(tensor) != 80 or any(not isinstance(slot, (list, tuple)) or len(slot) != 8 for slot in tensor):
            raise ValueError(f'core={core}: Smooth profile requires 80x8, stride 640')
        w = [value for slot in tensor for value in slot]
        rank = w[96]
        def require(condition, message):
            if not condition:
                raise ValueError(f'rank={rank} core={core}: {message}')
        require(all(type(x) is int and 0 <= x < 2**63 for x in w), 'words must be nonnegative int64')
        role = 0 if core < 24 else 1 if core < 40 else 2 if core < 46 else 3
        require(w[127] == TAG, 'EP16SM1 tag mismatch')
        require(w[101] == SCHEMA and w[102] == 1 and w[104] == 1, 'schema/mode/complete mismatch')
        require(0 <= rank < 16 and w[97] == core and w[98] == 16 and w[99] == 56, 'rank/world/core metadata mismatch')
        require(w[100] in (32, 64, 128) and w[106] == role, 'BS/role mismatch')
        current = (rank, w[98], w[99], w[100])
        require(identity is None or current == identity, 'capture metadata differs between cores')
        identity = current
        require(w[105] >> 27 == 0, 'unknown point valid-mask bits')
        used = set(range(27)) | set(range(32, 64)) | set(range(96, 103)) | {104, 105, 106, 127}
        require(all(w[i] == 0 for i in range(640) if i not in used), 'reserved/padding words must be zero')
        require(w[63] == 0, 'Reserved statistic must be zero')
        points = {name: w[i] if w[105] & (1 << i) else None for i, name in enumerate(POINTS)}
        require(all(w[i] == 0 for i in range(27) if not (w[105] & (1 << i))), 'absent point has nonzero timestamp')
        stats = dict(zip(STATS, w[32:64]))
        if role == 0:
            chain = list(range(13)) + [23, 24, 25, 26]
            forbidden = list(range(13, 23))
            require(all(w[32+i] == 0 for i in list(range(8, 15))+list(range(20, 25))+[28, 29]), 'receiver statistic on sender')
            segment = w[100] // 24 + (core < w[100] % 24)
            require(stats['SourceTokens'] <= segment and stats['RelayTokens'] <= segment, 'token count exceeds source segment')
            require(stats['InitSlots'] == min(segment, 8), 'InitSlots differs from source segment')
            require(stats['FirstHopCalls'] <= stats['SourceTokens'] and stats['SourceTokens'] <= stats['DirectCalls']+stats['FirstHopCalls'] <= 8*stats['SourceTokens'], 'source calls exceed token bound')
            require(stats['RelayTokens'] <= stats['RelayCalls'] <= 8*stats['RelayTokens'], 'relay calls/token inconsistency')
            require(stats['SourceInputBytes'] == stats['SourceTokens']*7200, 'SourceInputBytes inconsistent')
            require(stats['SourceOutputBytes'] == (stats['DirectCalls']+stats['FirstHopCalls'])*8192, 'SourceOutputBytes inconsistent')
            require(stats['RelayOutputBytes'] == stats['RelayCalls']*8192, 'RelayOutputBytes inconsistent')
        else:
            chain = [0, 1, 2] + ([13, 14] if role != 3 else []) + list(range(15, 20))
            rows = stats['OutputRows']
            require(rows <= 512 and stats['ReadyTasks'] == rows, 'ReadyTasks/OutputRows inconsistent')
            require(stats['ProbeCalls'] <= stats['ProbeTasks'] <= stats['ProbeCalls']*8 and stats['ProbeTasks'] >= rows, 'probe calls/tasks inconsistent')
            require((1 <= stats['ResidentLoads'] <= min(rows, 24)) if rows else stats['ResidentLoads'] == 0, 'ResidentLoads inconsistent')
            require(stats['ReceiverInputBytes'] == rows*7680 and stats['ReceiverOutputBytes'] == rows*3588, 'receiver row/byte inconsistency')
            require(all(w[32+i] == 0 for i in list(range(8))+list(range(15, 20))+[25, 26, 27, 30]), 'sender statistic on receiver')
            if rows:
                chain += [20]
            else:
                require(points['FirstReady'] is None and stats['ProbeCalls'] == 0, 'empty receiver must have no FirstReady/probes')
            chain += [21, 22, 23, 24, 25, 26]
            forbidden = list(range(3, 13)) + ([13, 14] if role == 3 else [])
        for i in chain:
            require(points[POINTS[i]] is not None, f'missing point {i} {POINTS[i]}')
        for i in forbidden:
            require(points[POINTS[i]] is None, f'point {i} {POINTS[i]} forbidden for role')
        for a, b in zip(chain, chain[1:]):
            require(w[a] <= w[b], f'nonmonotonic points {a} {POINTS[a]} -> {b} {POINTS[b]}')
        def span(a, b):
            return None if points[a] is None or points[b] is None else points[b]-points[a]
        spans = {'local_duration': span('Entry', 'BusinessEnd'), 'epoch_setup': span('Entry', 'EpochReady'),
                 'role': span('RoleBegin', 'RoleEnd'), 'epoch_join': span('EpochJoinBegin', 'EpochJoinEnd')}
        boundaries = (('source', 'SourceBegin', 'SourceEnd'), ('relay_count_wait', 'RelayCountBegin', 'RelayCountEnd'),
                      ('relay', 'RelayBegin', 'RelayEnd'), ('sender_drain', 'RelayEnd', 'SenderDrainEnd'),
                      ('control', 'ControlBegin', 'ControlEnd'), ('counts_wait', 'CountsWaitBegin', 'CountsWaitEnd'),
                      ('prefix', 'CountsWaitEnd', 'PrefixEnd'), ('tasks', 'PrefixEnd', 'TasksEnd'),
                      ('before_first_ready', 'RecvBegin', 'FirstReady'), ('after_first_ready', 'FirstReady', 'RecvEnd'),
                      ('receive', 'RecvBegin', 'RecvEnd'), ('receiver_drain', 'RecvEnd', 'RecvDrainEnd'))
        spans.update({name: span(a, b) for name, a, b in boundaries})
        records.append(dict(rank=rank, core=core, role=ROLES[role], bs=w[100], points=points, stats=stats,
                            durations_ticks=spans, durations_us={k: None if v is None or frequency_hz is None else v*1e6/frequency_hz for k, v in spans.items()}))
    roles = {}
    for role in ROLES:
        group = [r for r in records if r['role'] == role]
        roles[role] = dict(cores=[r['core'] for r in group],
                          stats_sum={name: sum(r['stats'][name] for r in group) for name in STATS},
                          max_local_duration_ticks=max(r['durations_ticks']['local_duration'] for r in group))
    longest = max(records, key=lambda r: r['durations_ticks']['local_duration'])
    return dict(format=FORMAT, schema=SCHEMA, rank=identity[0], world=16, cores=56, bs=identity[3],
                records=records, roles=roles, longest_local_core=longest['core'],
                longest_local_duration_ticks=longest['durations_ticks']['local_duration'],
                global_last_finish=None, frequency_hz=frequency_hz,
                interpretation='Within-core durations only; frequency is assumed, not calibrated. Accumulated spans may overlap; issue spans are not DMA busy time.')
