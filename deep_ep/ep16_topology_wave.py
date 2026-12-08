"""Explicit pairfold branch entry; prepare is a sixteen-rank collective."""
import os
from .ep16_wave import WaveCombine

TOPOLOGY = 'pairfold'
ENABLE = "DEEPEP_UBX_EP16_PAIRFOLD_WAVE"


def options_from_env(environ=None):
    env = os.environ if environ is None else environ
    if env.get(ENABLE) != "1":
        raise ValueError(ENABLE + "=1 is required")
    fm = env.get("FM_TRANS", "urma")
    # reduce8's MEM_FROM_UB relay is selected by the MEM FM backend.
    if TOPOLOGY == "reduce8" and fm == "mem_ub":
        fm = "mem"
    return dict(capacity=int(env.get("DEEPEP_UBX_EP16_LARGEBS_MAX_BS", "512")),
                wave_tokens=int(env.get("WAVE_TOKENS", "32")),
                fm=fm, clos=env.get("CLOS_TRANS", "urma"),
                clos_owners=int(env.get("CLOS_JETTYS", "6")),
                stride=int(env.get("WAVE_STRIDE", "7168")),
                fixed_owner=True)


def prepare_metadata(native, session, stream, expert_ranks, original_weights,
                     expanded_rows, **options):
    config = options_from_env()
    config.update(options)
    return WaveCombine.from_metadata(native, session, stream, TOPOLOGY,
                                     expert_ranks, original_weights, expanded_rows, **config)


def prepare_dispatch(native, session, stream, handle, gather, **options):
    config = options_from_env()
    config.update(options)
    return WaveCombine.from_dispatch(native, session, stream, TOPOLOGY, handle, gather, **config)
