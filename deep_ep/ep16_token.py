"""Explicit token-ready EP16 preparation outside ACL Graph capture."""
from .ep16_token_plan import prepare


class TokenCombine:
    """A fixed BS/capacity/stream plan with native-owned replay state."""
    def __init__(self, native, session, plan, stream):
        self.plan = plan
        self.session = session
        self.stream = stream
        self._prepared = native.prepare_ep16_token(session, plan, int(stream.npu_stream))

    def allocate_registered_expert_view(self, rows):
        return self._prepared.allocate_registered_expert_view(rows)

    def __call__(self, expert_out, output):
        self._prepared.launch(expert_out, output, int(self.stream.npu_stream))
        return output

    @classmethod
    def from_metadata(cls, native, session, stream, expert_ranks,
                      original_weights, expanded_rows, **options):
        plans = prepare(expert_ranks, original_weights, expanded_rows, **options)
        return cls(native, session, plans[int(session.rank)], stream)

    @classmethod
    def from_dispatch(cls, native, session, stream, handle, gather, **options):
        from .ep16_wave_dispatch import extract_local
        stream.synchronize()
        snapshots = gather(extract_local(handle))
        if len(snapshots) != 16 or [s['rank'] for s in snapshots] != list(range(16)):
            raise ValueError('gather must return sixteen snapshots in rank order')
        return cls.from_metadata(native, session, stream,
                                 [s['expert_ranks'] for s in snapshots],
                                 [s['original_weights'] for s in snapshots],
                                 [s['expanded_rows'] for s in snapshots], **options)
