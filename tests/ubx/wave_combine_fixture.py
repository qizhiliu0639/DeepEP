"""Untimed real-Dispatch setup and independent numerical oracle for wave tests."""
import gc


class WaveAdapter:
    def __init__(self, wave, expert, output, stream):
        self.wave, self.expert, self.output, self.stream = wave, expert, output, stream

    def invoke(self):
        if self.wave is None:
            raise RuntimeError('wave adapter is closed')
        self.wave(self.expert, self.output)
        return self.output, None, None

    def close(self):
        # Caller must first release captured graphs and any expert-view aliases.
        # Prepared holds a second registeredExpert_ reference; drop both owners.
        if self.wave is None:
            return
        self.stream.synchronize()
        wave = self.wave
        self.expert = None
        self.output = None
        self.wave = None
        wave._prepared = None
        del wave
        gc.collect()
        self.stream = None


def prepare_wave(buffer, handle, expert, output_bs, topology, reference, routes, args, rank):
    import torch
    from deep_ep._runtime import runtime_of
    from deep_ep._native import require_native
    from deep_ep.ep16_wave import WaveCombine

    runtime = runtime_of(buffer)
    if rank != handle.rank or output_bs != handle.num_tokens or expert.dtype != torch.bfloat16:
        raise ValueError('wave fixture rank/BS/BF16 mismatch')
    if len(routes) != 16 or len(routes[rank]) != output_bs:
        raise ValueError('wave fixture requires sixteen ranks of real routes')
    native = require_native('wave_combine_fixture')
    wave = WaveCombine.from_dispatch(
        native, runtime.native, runtime.stream, topology, handle,
        lambda snapshot: reference.host_gather(args, snapshot, 'wave.metadata'),
        capacity=512, wave_tokens=args.wave_tokens, clos_owners=args.wave_clos_owners,
        fm=args.wave_fm, clos='urma')
    try:
        # from_dispatch synchronized metadata. This is a prepare-only readback.
        valid_rows = int(handle.expert_recv_counts.detach().cpu().sum().item())
        if not 0 <= valid_rows <= min(65536, expert.shape[0]):
            raise ValueError('invalid actual expert row count')
        registered = wave.allocate_registered_expert_view(valid_rows)
        output = torch.empty((output_bs, 3584), dtype=torch.bfloat16, device=expert.device)
        # Both input production and this copy must finish before graph timing.
        torch.npu.synchronize()
        with torch.npu.stream(runtime.stream):
            registered.copy_(expert[:valid_rows])
        runtime.stream.synchronize()
        return WaveAdapter(wave, registered, output, runtime.stream)
    except Exception:
        # No adapter escapes with a hidden Session pin on setup failure.
        runtime.stream.synchronize()
        registered = None
        wave._prepared = None
        del wave
        gc.collect()
        raise


def _tree_terms(topology, source, ranks):
    """Lists of k slots: singleton raw or explicitly rounded intermediate packet."""
    if topology not in ('direct', '4x4', 'reduce8', 'pairfold', 'pair8'):
        raise ValueError('unknown wave topology')
    if topology == 'pair8':
        ordinary = [[k] for k, rank in enumerate(ranks) if rank >= 0 and rank // 8 == source // 8]
        relay = [k for k, rank in enumerate(ranks) if rank >= 0 and rank // 8 != source // 8]
        return ordinary + ([relay] if relay else [])
    ordinary, folded, deferred, relay = [], [], [], []
    for group in range(4):
        members = [k for k, rank in enumerate(ranks) if rank >= 0 and rank // 4 == group]
        if not members:
            continue
        if topology == 'direct' or group == source // 4:
            ordinary.extend([k] for k in members)
        elif topology == '4x4':
            deferred.append(members)
        else:
            pair = (4 * group + (source & 2), 4 * group + (source & 2) + 1)
            if topology == 'pairfold' and all(peer in [ranks[k] for k in members] for peer in pair):
                folded.append(members)
            else:
                for k in members:
                    if (ranks[k] & 2) == (source & 2):
                        ordinary.append([k])
                    else:
                        relay.append(k)
    return sorted(ordinary + folded, key=min) + deferred + ([sorted(relay)] if relay else [])


def expected_wave(torch, reference, choices, rank, hidden, experts, weights, topology):
    """Independent ordered BF16 tree plus unrounded-intermediate FP32 golden.

    choices is the source rank's [BS,8] expert-ID list. Unit-scale FP8 input
    uses reference.payload's exactly representable integer values, matching the
    benchmark's prepare_experts transform. All arithmetic is eager CPU FP32;
    multiplication and addition are separate operations (never an addcmul/FMA).
    """
    if experts != 384 or hidden != 3584 or any(len(row) != 8 for row in choices):
        raise ValueError('wave reference requires E384/H3584/K8')
    batch = len(choices)
    cpu_weights = weights.detach().cpu().float()
    if tuple(cpu_weights.shape) != (batch, 8):
        raise ValueError('reference weights must be [BS,8]')
    x = reference.payload([rank] * batch, list(range(batch)), hidden, torch.bfloat16).to(torch.float8_e4m3fn).float()
    expected, golden = [], []
    for token, selected in enumerate(choices):
        values = {}
        for k, expert in enumerate(selected):
            if expert >= 0:
                values[k] = (x[token] * ((expert % 4 + 1) / 4)
                             + (expert % 3 - 1) / 8).to(torch.bfloat16).float()

        def total(terms):
            acc = None
            for value, weight in terms:
                product = value * weight
                acc = product if acc is None else acc + product
            return torch.zeros(hidden, dtype=torch.float32) if acc is None else acc

        golden.append(total((values[k], cpu_weights[token, k]) for k in sorted(values)))
        ranks = [-1 if expert < 0 else expert // 24 for expert in selected]
        packets = []
        for members in _tree_terms(topology, rank, ranks):
            if len(members) == 1:
                k = members[0]
                packets.append((values[k], cpu_weights[token, k]))
            else:
                partial = total((values[k], cpu_weights[token, k]) for k in members)
                packets.append((partial.to(torch.bfloat16).float(), 1.0))
        expected.append(total(packets).to(torch.bfloat16))
    return torch.stack(expected), torch.stack(golden)
