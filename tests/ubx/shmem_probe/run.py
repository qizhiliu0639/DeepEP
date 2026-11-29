"""Two-server, one-card-per-server SHMEM contract probe; run with torchrun."""
import argparse
import ctypes
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import socket
import struct

MODES = {"raw": 0, "product": 1, "packet": 2, "aggregate": 3}
READ_BYTES = 32768


def pattern(rank, epoch, size):
    data = bytearray(((rank + 1) * 37 + epoch * 19 + i % 251) & 255 for i in range(size))
    # Product wire: each fragment has 480 data bytes and eight epoch words.
    for offset in range(480, size, 512):
        struct.pack_into("<8I", data, offset, *([epoch] * 8))
    return bytes(data)


def expected_destination(rank, epoch, size):
    expected = bytearray(READ_BYTES)
    start = rank * 1024
    expected[start:start + size] = pattern(1 - rank, epoch, size)
    return bytes(expected)


def main():
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--mode", choices=MODES, default="raw")
    parser.add_argument("--bytes", type=int, choices=(512, 4096, 8192), default=512)
    parser.add_argument("--rounds", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # Use the established device/NIC selection in the launcher, never TileXR's.
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    context_owner = torch.empty(1, device="npu")
    torch.npu.synchronize()
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 2:
        raise ValueError("This probe requires exactly two ranks, one per server")
    identities = [None] * world
    library = args.library.resolve()
    identity = {"host": socket.gethostname(), "binary": hashlib.sha256(library.read_bytes()).hexdigest(),
                "mode": args.mode, "bytes": args.bytes, "rounds": args.rounds, "endpoint": args.endpoint}
    dist.all_gather_object(identities, identity)
    if identities[0]["host"] == identities[1]["host"]:
        raise ValueError("Use one rank on each of two servers")
    for key in ("binary", "mode", "bytes", "rounds", "endpoint"):
        if identities[0][key] != identities[1][key]:
            raise ValueError(f"Ranks disagree on {key}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_file = args.output_dir / f"rank_{rank}.jsonl"

    def record(**fields):
        line = json.dumps({"rank": rank, **fields})
        with report_file.open("a") as output:
            output.write(line + "\n")
        print(line, flush=True)

    def check(code, phase):
        record(phase=phase, status=code)
        if code:
            raise RuntimeError(f"{phase} failed: {code}")

    lib = ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
    lib.probe_init.argtypes = [ctypes.c_uint32, ctypes.c_char_p]
    lib.probe_prepare.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.probe_run.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.probe_read.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.probe_close.argtypes = []
    for name in ("probe_init", "probe_prepare", "probe_run", "probe_read", "probe_close"):
        getattr(lib, name).restype = ctypes.c_int
    record(phase="identity", **identity)
    check(lib.probe_init(rank, args.endpoint.encode()), "init")
    size = 16384 if args.mode == "aggregate" else args.bytes
    for epoch in range(1, args.rounds + 1):
        source = ctypes.create_string_buffer(pattern(rank, epoch, size))
        check(lib.probe_prepare(source, size), "prepare")
        dist.barrier()  # All destinations cleared before either sender starts.
        record(phase="transfer_enter", epoch=epoch)
        check(lib.probe_run(args.bytes, MODES[args.mode]), "transfer_complete")
        dist.barrier()  # Both explicit Quiets completed; no device Ready polling.
        result = ctypes.create_string_buffer(READ_BYTES)
        check(lib.probe_read(result, READ_BYTES), "copyback")
        actual, expected = result.raw, expected_destination(rank, epoch, size)
        mismatch = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
        local = {"epoch": epoch, "passed": mismatch is None, "first_mismatch": mismatch,
                 "actual": actual[mismatch] if mismatch is not None else None,
                 "expected": expected[mismatch] if mismatch is not None else None,
                 "bytes": size, "submitted_put_calls": 3 if args.mode == "aggregate" else 1}
        record(phase="validation", **local)
        outcomes = [None] * world
        dist.all_gather_object(outcomes, local)
        if not all(row["passed"] for row in outcomes):
            raise AssertionError(f"Host byte/epoch/guard validation failed: {outcomes}")
        dist.barrier()  # Consumers completed before next round reuses buffers.
    check(lib.probe_close(), "close")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
