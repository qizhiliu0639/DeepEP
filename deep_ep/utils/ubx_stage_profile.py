"""Decode UBX P7 records after the owning stream has completed."""
PHASES = (
    "wait_reusable", "prepare_route", "publish_counts", "build_prefix", "wait_prefix",
    "remote_send", "local_send", "relay", "receive_inclusive", "core_done",
    "finish_join", "finish_ack", "run_inclusive", "route_publication_inclusive",
    "rdma_quiet", "receive_payload",
)


def decode_stage_profile(records, *, frequency_hz=None):
    """Accept nested lists [core][phase][count, cycles, first, last].

    Receive includes count/Prefix children. Never sum phases or subtract clocks
    across cores. Missing phases have count=0, not a measured zero duration.
    """
    if frequency_hz is not None and frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    rows = []
    for core, stages in enumerate(records):
        if len(stages) != len(PHASES):
            raise ValueError("UBX profile requires 16 stages per core")
        for phase, record in zip(PHASES, stages):
            if len(record) != 4:
                raise ValueError("UBX profile requires four fields per stage")
            count, cycles, first, last = map(int, record)
            if min(count, cycles, first, last) < 0 or (count and last < first):
                raise ValueError("Invalid UBX cycle record")
            item = dict(core=core, phase=phase, valid=count > 0, count=count,
                        cycles=cycles if count else None,
                        first=first if count else None, last=last if count else None)
            if frequency_hz is not None:
                item["microseconds"] = cycles * 1e6 / frequency_hz if count else None
            rows.append(item)
    return rows
