"""Explicit EP16 wave preparation; existing ElasticBuffer.combine is unchanged.

Preparation synchronizes metadata and queue inspection and must run outside
capture. Launch reuses immutable addresses and performs no host readback.
"""
from .ep16_wave_plan import prepare


class WaveCombine:
    """A fixed-capacity, fixed-stream plan retained for graph replay.

    ``native`` is deep_ep's loaded native extension; ``session`` is its Runtime.
    URMA expert output must reside in the registered workspace after the plan's
    reserved region, exposed by allocate_registered_expert_view(). Arbitrary
    torch allocations require separate SDK/device validation and are not admitted by this experimental interface.
    """
    def __init__(self, native, session, plan, stream):
        self.plan = plan
        self.session = session
        self.stream = stream
        self._prepared = native.prepare_ep16_wave(session, plan, int(stream.npu_stream))

    def allocate_registered_expert_view(self, rows):
        """Return a BF16 workspace view for GEMM output; call outside capture.

        Plans in one Session share this source area and must execute serially.
        Release this object, all views, and aliases before collective close.
        """
        return self._prepared.allocate_registered_expert_view(rows)

    def __call__(self, expert_out, output):
        self._prepared.launch(expert_out, output, int(self.stream.npu_stream))
        return output

    @classmethod
    def from_metadata(cls, native, session, stream, topology, expert_ranks,
                      original_weights, expanded_rows, **options):
        """Collectively prepare from original, globally gathered Dispatch rows."""
        plans = prepare(topology, expert_ranks, original_weights, expanded_rows, **options)
        rank = int(session.rank)
        return cls(native, session, plans[rank], stream)

    @classmethod
    def from_dispatch(cls, native, session, stream, topology, handle, gather, **options):
        """Gather original metadata once, outside capture, through caller's collective.

        ``gather(snapshot)`` must return all sixteen rank snapshots in rank order.
        All ranks must prepare the same topology/options before any launch.
        """
        from .ep16_wave_dispatch import extract_local
        stream.synchronize()  # Prepare only: Dispatch metadata must be complete.
        snapshots = gather(extract_local(handle))
        if len(snapshots) != 16 or [s['rank'] for s in snapshots] != list(range(16)):
            raise ValueError('gather must return sixteen snapshots in rank order')
        return cls.from_metadata(native, session, stream, topology,
                                 [s['expert_ranks'] for s in snapshots],
                                 [s['original_weights'] for s in snapshots],
                                 [s['expanded_rows'] for s in snapshots], **options)
