"""Prepare-time snapshot of a real raw EP16 Dispatch handle.

This module deliberately does not launch kernels, gather ranks, or participate in
Graph replay. Call after Dispatch on a stream that waits for its completion.
The returned Python lists own their data; subsequent graph launches need only
consume the immutable plan built from sixteen such snapshots.
"""
import math


def _shape(value, expected, name):
    if value is None or tuple(value.shape) != expected:
        raise ValueError(f'{name} must have shape {expected}')


def _cpu(value):
    return value.detach().cpu().tolist()


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def extract_local(handle):
    """Return rank, expert_ranks, original_weights and expanded_rows for gather.

    Each expanded row is (source, token, topk_slot, expert_output_row_idx).
    ``expert_recv_counts`` bounds the contiguous initialized prefix. Capacity or
    allocated output size must never substitute for this count. No metadata
    beyond that prefix is transferred to CPU, including for an empty receiver.
    """
    if getattr(handle, 'ep16_wave_handle_version', None) != 1:
        raise ValueError('raw EP16 wave handle v1 required')
    rank = getattr(handle, 'rank', None)
    bs = getattr(handle, 'num_tokens', None)
    capacity = getattr(handle, 'num_max_tokens_per_rank', None)
    if (not _integer(rank) or not 0 <= rank < 16 or
            getattr(handle, 'world_size', None) != 16 or
            getattr(handle, 'num_experts', None) != 384 or
            getattr(handle, 'num_topk', None) != 8 or
            getattr(handle, 'expert_alignment', None) != 1 or
            not _integer(bs) or not _integer(capacity) or not 0 < bs <= capacity <= 512):
        raise ValueError('invalid EP16 wave handle dimensions or alignment')
    indices = getattr(handle, 'original_topk_indices', None)
    weights = getattr(handle, 'original_topk_weights', None)
    counts = getattr(handle, 'expert_recv_counts', None)
    _shape(indices, (bs, 8), 'original_topk_indices')
    _shape(weights, (bs, 8), 'original_topk_weights')
    _shape(counts, (24,), 'expert_recv_counts')
    count_values = _cpu(counts)
    if any(not _integer(n) or n < 0 for n in count_values):
        raise ValueError('invalid expert receive counts')
    rows = sum(count_values)
    if rows > min(65536, 16 * bs * 8):
        raise ValueError('expanded row count exceeds full EP16 domain')
    types = getattr(handle, 'token_type', None)
    destinations = getattr(handle, 'destination_index', None)
    if (types is None or len(types.shape) != 1 or types.shape[0] < rows or
            destinations is None or len(destinations.shape) != 2 or
            destinations.shape[1] != 3 or destinations.shape[0] < rows):
        raise ValueError('metadata storage smaller than valid row count')
    original_indices, original_weights = _cpu(indices), _cpu(weights)
    routes = []
    for ids, values in zip(original_indices, original_weights):
        if len(ids) != 8 or len(values) != 8:
            raise ValueError('invalid TopK row')
        if any(not _integer(e) or not -1 <= e < 384 for e in ids):
            raise ValueError('expert index outside [-1,384)')
        valid = [e for e in ids if e >= 0]
        if len(set(valid)) != len(valid):
            raise ValueError('duplicate expert within a token is unsupported by raw Dispatch')
        if any(not isinstance(w, (int, float)) or not math.isfinite(w) for w in values):
            raise ValueError('weights must be finite FP32 values')
        routes.append([-1 if e == -1 else e // 24 for e in ids])
    expanded, seen = [], set()
    # narrow happens on device before cpu(): never inspect uninitialized tails.
    if rows:
        kinds = _cpu(types.narrow(0, 0, rows))
        triples = _cpu(destinations.narrow(0, 0, rows))
        for row, (kind, triple) in enumerate(zip(kinds, triples)):
            if kind != 1 or len(triple) != 3 or any(not _integer(x) for x in triple):
                raise ValueError('wave Dispatch requires raw type1 (source,token,k) rows')
            source, token, k = triple
            if not (0 <= source < 16 and 0 <= token < bs and 0 <= k < 8):
                raise ValueError('destination_index outside source/token/TopK domain')
            key = (source, token, k)
            if key in seen:
                raise ValueError('duplicate source/token/TopK row')
            if source == rank and routes[token][k] != rank:
                raise ValueError('local source row routed to wrong expert rank')
            seen.add(key)
            expanded.append((*key, row))
    return {'rank': rank, 'expert_ranks': routes, 'original_weights': original_weights,
            'expanded_rows': expanded}
