"""Real EP16 Dispatch -> expert surrogate -> Combine, explicitly opt-in.

Run with an installed wheel and its matching checkout. Set
DEEPEP_SHMEM_ENDPOINT=tcp://<IPv4>:<unused-port> before launching:
  torchrun --standalone --nproc-per-node=16 -m pytest --import-mode=importlib -q \
    tests/elastic/test_ep16_ubx_combine_device.py --run-device \
    --device-capabilities=elastic-expanded,elastic-fp8,elastic-combine

Use an external launch timeout/watchdog. A failed communication kernel requires
job termination; do not try to destroy/reuse its Session after an exception.
"""
import os
import random
from pathlib import Path

import pytest


@pytest.mark.device
@pytest.mark.parametrize("spec", [{"world_size": 16, "expanded": True, "dtype": "float8_e4m3fn", "operation": "combine"}])
def test_ep16_dispatch_combine_real_device(spec):
    import torch
    import torch_npu  # noqa: F401
    import deep_ep
    from deep_ep import ElasticBuffer
    from deep_ep._store import StoreGroup

    if os.environ.get("DEEPEP_TEST_PACKAGE_ROOT"):
        assert Path(deep_ep.__file__).resolve().parent == Path(os.environ["DEEPEP_TEST_PACKAGE_ROOT"]).resolve()
    assert int(os.environ["WORLD_SIZE"]) == spec["world_size"]
    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    os.environ["DEEPEP_LL_BACKEND"] = "rdma"
    os.environ["DEEPEP_UBX_EP16_COMBINE_META"] = "1"
    group = StoreGroup.from_env(namespace="ep16-combine-e2e")
    buffer = ElasticBuffer(group=group, num_bytes=8 << 30, num_max_tokens_per_rank=128,
                           hidden=0, num_topk=0, explicitly_destroy=True, use_1g_huge_pages=False)
    # Dyadic, exactly representable values isolate communication from FP8 error
    # and make both FP32 summation trees exact (no tolerance relaxation).
    lanes = torch.arange(3584, dtype=torch.int32) % 8
    saved = None
    with torch.no_grad():
        for bs in (32, 64, 128):
            for seed in range(4):
                rng = random.Random(seed + bs)
                routes = [[[e for e in rng.sample(range(384), 8)] for _ in range(bs)] for _ in range(16)]
                if seed == 0:
                    routes = [[[-1] * 8 for _ in range(bs)] for _ in range(16)]
                elif seed == 1:
                    routes = [[[k for k in range(8)] for _ in range(bs)] for _ in range(16)]
                inputs = [((lanes[None, :] + torch.arange(bs)[:, None] + s) % 16 - 8).float() / 8 for s in range(16)]
                weights = torch.tensor([1, -2, 0, 4, -1, 2, -4, 1], dtype=torch.float32).repeat(bs, 1) / 8
                # Golden uses original routes and original input, never RowMeta.
                golden = torch.zeros((bs, 3584), dtype=torch.float32)
                for t in range(bs):
                    for k, expert in enumerate(routes[rank][t]):
                        if expert >= 0:
                            y = (inputs[rank][t] + (expert % 7 - 3) / 8).to(torch.bfloat16).float()
                            golden[t] += y * weights[t, k]
                golden = golden.to(torch.bfloat16)
                recv, _, _, handle, event = buffer.dispatch(
                    (inputs[rank].to(torch.float8_e4m3fn).npu(), torch.ones((bs, 28)).npu()),
                    topk_idx=torch.tensor(routes[rank], dtype=torch.int64).npu(),
                    topk_weights=weights.npu(), num_experts=384, num_max_tokens_per_rank=128,
                    do_expand=True, do_cpu_sync=True)
                event.current_stream_wait()
                rows = [(e, s, t) for e in range(rank * 24, (rank + 1) * 24)
                        for s in range(16) for t in range(bs) for route in routes[s][t] if route == e]
                expected_hidden = torch.stack([inputs[s][t] for _, s, t in rows]) if rows else torch.empty((0, 3584))
                actual_hidden = recv[0].float() * recv[1].float().repeat_interleave(128, dim=1)
                assert torch.equal(actual_hidden.cpu(), expected_hidden)
                offsets = torch.tensor([(e % 7 - 3) / 8 for e, _, _ in rows], dtype=torch.float32).npu()
                expert_out = (actual_hidden + offsets[:, None]).to(torch.bfloat16).contiguous()
                for mode in ("v0", "v1"):
                    os.environ["DEEPEP_UBX_EP16_COMBINE_MODE"] = mode
                    # Repeat the same handle with different expert output.
                    for factor in (1, -1):
                        output, _, done = buffer.combine(expert_out * factor, handle)
                        # Default Combine already orders output on the caller stream.
                        assert torch.equal(output.cpu(), golden * factor)
                if saved is not None:
                    old_handle, old_input, old_golden = saved
                    output, _, done = buffer.combine(old_input, old_handle)
                    assert torch.equal(output.cpu(), old_golden)
                saved = handle, expert_out, golden
    torch.npu.synchronize()
    group.barrier("correctness complete")
    buffer.destroy()
    group.close()
