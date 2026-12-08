#!/usr/bin/env python3
"""16-rank EP16 URMA (UDMA) vs MTE topology microbenchmark runner.

Covers:
  - T0: Fullmesh single link (xor2) and 3-link parallel (xor1+2+3) baseline
  - T1: Pure Clos 4 / 8 (same-plane & cross-plane) / 12 / 16 (same-plane,
        cross-plane, all-12 concurrent incast, all-12 staggered 1-to-1)
  - T2: 4x4 Combine 2-hop chunk-pipelined traffic model (FM 3-link -> Clos 12)
  - T3: 8x2 A/B-plane Combine 2-hop chunk-pipelined traffic model (FM xor2 -> Clos 6)

Usage (on a 16-NPU Ascend 950 host, e.g. .81):
  DEEPEP_SHMEM_DENSE_QPS=1 torchrun --standalone --nproc-per-node=16 \
      tests/elastic/run_ep16_urma_topology_bench.py \
      --suite all --bs 32,64,128,256,512 --transports urma,mte \
      --qps 1 --chunk-tokens 32 --warmup 10 --iters 50 \
      --output results/ep16-urma-topology.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import time

ROW_BYTES = 3584 * 2  # BF16 H=3584 (7168 B; URMA requires no per-512B flag)

MODE_SPECS = {
    "fm_single": (0, "T0a", "FM xor2 single link"),
    "fm_all3": (1, "T0b", "FM xor1+2+3 parallel"),
    "clos_4": (2, "T1a", "Clos 4-card {0,4,8,12} (3 same-plane peers, no shared port)"),
    "clos_8_sameplane": (3, "T1b", "Clos 8-card Plane A (6 same-plane peers, shared {0,1} port)"),
    "clos_8_crossplane": (4, "T1c", "Clos 8-card {0..7} (4 peers: 2 same + 2 cross)"),
    "clos_12": (5, "T1d", "Clos 12-card {0..11} (8 peers: 4 same + 4 cross)"),
    "clos_16_sameplane": (6, "T1e", "Clos 16-card same-plane (6 peers)"),
    "clos_16_crossplane": (7, "T1f", "Clos 16-card cross-plane (6 peers)"),
    "clos_16_concurrent": (8, "T1g", "Clos 16-card all-12 concurrent (12-to-1 incast)"),
    "clos_16_staggered": (9, "T1h", "Clos 16-card all-12 staggered (1-to-1 waves)"),
    "combine_4x4": (10, "T2", "Combine 4x4 2-hop chunk-pipelined (FM 3-link -> Clos 12)"),
    "combine_8x2": (11, "T3", "Combine 8x2 A/B-plane 2-hop chunk-pipelined (FM xor2 -> Clos 6)"),
    "alltoall_4": (12, "A2A4", "Ranks0..3, all3 peers including FM"),
    "alltoall_8": (13, "A2A8", "Ranks0..7, all7 peers including FM+Clos"),
    "alltoall_12": (14, "A2A12", "Ranks0..11, all11 peers including FM+Clos"),
    "alltoall_16": (15, "A2A16", "Ranks0..15, all15 peers including FM+Clos"),
    "fanout_1": (16, "Fanout1", "Rank0 to4,8,12"),
    "fanout_2": (17, "Fanout2", "Rank0 to4,5,8,9,12,13"),
    "fanout_3": (18, "Fanout3", "Rank0 to4,5,6,8,9,10,12,13,14"),
    "fanout_4": (19, "Fanout4", "Rank0 to4..15"),
}

SUITES = {
    "fanout": ["fanout_1", "fanout_2", "fanout_3", "fanout_4"],
    "alltoall": ["alltoall_4", "alltoall_8", "alltoall_12", "alltoall_16"],
    "t0": ["fm_single", "fm_all3"],
    "t1": [
        "clos_4",
        "clos_8_sameplane",
        "clos_8_crossplane",
        "clos_12",
        "clos_16_sameplane",
        "clos_16_crossplane",
        "clos_16_concurrent",
        "clos_16_staggered",
    ],
    "t2": ["combine_4x4"],
    "t3": ["combine_8x2"],
    "all": [
        "fm_single",
        "fm_all3",
        "clos_4",
        "clos_8_sameplane",
        "clos_8_crossplane",
        "clos_12",
        "clos_16_sameplane",
        "clos_16_crossplane",
        "clos_16_concurrent",
        "clos_16_staggered",
        "combine_4x4",
        "combine_8x2",
    ],
}

TRANSPORT_IDS = {"urma": 0, "mte": 1}


def align32(n: int) -> int:
    return (n + 31) & ~31


def mode_bytes_per_rank(mode_name: str, bs: int, bytes_override: int = 0) -> dict[str, int]:
    """Return per-active-rank TX bytes (fm_bytes, clos_bytes, total_bytes, bottleneck_fm_bytes)."""
    if mode_name.startswith("fanout_"):
        total = (align32(bytes_override) if bytes_override else bs*ROW_BYTES)*3*int(mode_name[-1])
        return {"fm_bytes":0,"clos_bytes":total,"total_bytes":total,"bottleneck_fm_bytes":0}
    if mode_name == "fm_single":
        link = align32(bytes_override) if bytes_override else align32((bs * 8 * ROW_BYTES) // 5)
        return {"fm_bytes": link, "clos_bytes": 0, "total_bytes": link, "bottleneck_fm_bytes": link}
    if mode_name == "fm_all3":
        link = align32(bytes_override) if bytes_override else align32((bs * 8 * ROW_BYTES) // 5)
        return {"fm_bytes": 3 * link, "clos_bytes": 0, "total_bytes": 3 * link, "bottleneck_fm_bytes": link}
    if mode_name == "combine_4x4":
        fm_link = align32(bytes_override) if bytes_override else align32((bs * 8 * ROW_BYTES) // 5)
        clos_link = align32(bytes_override) if bytes_override else align32((bs * 9 * ROW_BYTES) // 40)
        return {
            "fm_bytes": 3 * fm_link,
            "clos_bytes": 12 * clos_link,
            "total_bytes": 3 * fm_link + 12 * clos_link,
            "bottleneck_fm_bytes": fm_link,
        }
    if mode_name == "combine_8x2":
        xor2 = align32(bytes_override) if bytes_override else align32((bs * 7 * ROW_BYTES) // 2)
        other = align32(bytes_override) if bytes_override else align32((bs * ROW_BYTES) // 2)
        clos_link = align32(bytes_override) if bytes_override else align32((bs * 197 * ROW_BYTES) // 300)
        return {
            "fm_bytes": xor2 + 2 * other,
            "clos_bytes": 6 * clos_link,
            "total_bytes": xor2 + 2 * other + 6 * clos_link,
            "bottleneck_fm_bytes": xor2,
        }
    if mode_name.startswith("alltoall_"):
        n = int(mode_name.rsplit("_", 1)[1])
        link = align32(bytes_override) if bytes_override else align32((bs * ROW_BYTES) // 2)
        return {"fm_bytes": 3 * link, "clos_bytes": (n - 4) * link,
                "total_bytes": (n - 1) * link, "bottleneck_fm_bytes": link}
    peer_counts = {
        "clos_4": 3,
        "clos_8_sameplane": 6,
        "clos_8_crossplane": 4,
        "clos_12": 8,
        "clos_16_sameplane": 6,
        "clos_16_crossplane": 6,
        "clos_16_concurrent": 12,
        "clos_16_staggered": 12,
    }
    peers = peer_counts[mode_name]
    link = align32(bytes_override) if bytes_override else align32((bs * ROW_BYTES) // 2)
    return {"fm_bytes": 0, "clos_bytes": peers * link, "total_bytes": peers * link, "bottleneck_fm_bytes": 0}


def choose_chunks(mode_name: str, bs: int, chunk_tokens: int, packet_bytes: int = 0, bytes_override: int = 0) -> int:
    if mode_name.startswith("fanout_"):
        return math.ceil((bytes_override or bs*ROW_BYTES)/packet_bytes)
    if mode_name in ("combine_4x4", "combine_8x2"):
        return max(1, min(16, math.ceil(bs / max(1, chunk_tokens))))
    return 1


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def summarize_ranks(per_rank_samples_us: list[list[float]], byte_info: dict[str, int]) -> dict:
    active_means = []
    active_p99s = []
    for samples in per_rank_samples_us:
        if not samples:
            continue
        active_means.append(statistics.fmean(samples))
        active_p99s.append(percentile(samples, 99.0))
    slowest_mean = max(active_means)
    median_mean = statistics.median(active_means)
    fastest_mean = min(active_means)
    slowest_p99 = max(active_p99s)
    total_gbps = (byte_info["total_bytes"] / 1e9) / (slowest_mean / 1e6) if slowest_mean > 0 else 0.0
    clos_gbps = (byte_info["clos_bytes"] / 1e9) / (slowest_mean / 1e6) if slowest_mean > 0 else 0.0
    fm_gbps = (byte_info["fm_bytes"] / 1e9) / (slowest_mean / 1e6) if slowest_mean > 0 else 0.0
    return {
        "active_ranks": len(active_means),
        "slowest_mean_us": round(slowest_mean, 3),
        "median_mean_us": round(median_mean, 3),
        "fastest_mean_us": round(fastest_mean, 3),
        "spread_us": round(slowest_mean - fastest_mean, 3),
        "slowest_p99_us": round(slowest_p99, 3),
        "total_tx_bytes": byte_info["total_bytes"],
        "fm_tx_bytes": byte_info["fm_bytes"],
        "clos_tx_bytes": byte_info["clos_bytes"],
        "effective_total_gbps": round(total_gbps, 2),
        "effective_clos_gbps": round(clos_gbps, 2),
        "effective_fm_gbps": round(fm_gbps, 2),
    }


def expected_rank_active(mode_name: str, rank: int, qps: int) -> bool:
    if mode_name.startswith("fanout_"):
        return rank == 0 or (rank >= 4 and rank % 4 < int(mode_name[-1]))
    return expected_owner_count(mode_name,rank,qps) > 0


def expects_payload(mode_name: str, rank: int, qps: int) -> bool:
    return expected_rank_active(mode_name,rank,qps) and not (mode_name.startswith("fanout_") and rank == 0)


def expected_owner_count(mode_name: str, rank: int, qps: int) -> int:
    if mode_name.startswith("fanout_"):
        return 3*int(mode_name[-1])*qps if rank == 0 else 0
    if mode_name.startswith("alltoall_"):
        n = int(mode_name.rsplit("_", 1)[1])
        return (n - 1) * qps if rank < n else 0
    if mode_name == "clos_4" and rank % 4 != 0:
        return 0
    if mode_name == "clos_8_sameplane" and rank & 2:
        return 0
    if mode_name == "clos_8_crossplane" and rank >= 8:
        return 0
    if mode_name == "clos_12" and rank >= 12:
        return 0
    links = {"fm_single": 1, "fm_all3": 3, "clos_4": 3,
             "clos_8_sameplane": 6, "clos_8_crossplane": 4, "clos_12": 8,
             "clos_16_sameplane": 6, "clos_16_crossplane": 6,
             "clos_16_concurrent": 12, "clos_16_staggered": 12,
             "combine_4x4": 15, "combine_8x2": 9}
    return links[mode_name] * qps


def inspect_ownership(rows: list) -> dict:
    """Return counts only. Raw queue/state addresses must stay process-private."""
    seen = [dict() for _ in range(4)]
    enabled = invalid = aliases = 0
    owners = set()
    if len(rows) != 56 or any(len(peers) != 16 for peers in rows):
        return {"passed": False, "enabled": 0, "owners": 0, "invalid": 1, "aliases": 0}
    for core, peers in enumerate(rows):
        for peer, item in enumerate(peers):
            if len(item) != 8:
                invalid += 1
                continue
            active, target, physical, *rest = item
            if active == 0:
                continue
            enabled += 1
            owners.add(core)
            if active != 1 or target != peer or physical != core or rest[4] != 0:
                invalid += 1
            for column, address in enumerate(rest[:4]):
                if address == 0:
                    invalid += 1
                    continue
                previous = seen[column].get(address)
                if previous is not None and previous != core:
                    aliases += 1
                seen[column][address] = core
    return {"passed": invalid == 0 and aliases == 0, "enabled": enabled,
            "owners": len(owners), "invalid": invalid, "aliases": aliases}


def normalize_endpoint(value: str, master: str) -> str:
    value = value or f"tcp://{master}:29600"
    if "://" not in value:
        value = "tcp://" + value
    if not value.startswith("tcp://"):
        raise ValueError("SHMEM topology benchmark requires a tcp:// bootstrap endpoint")
    return value


def validate_args(args: argparse.Namespace) -> argparse.Namespace:
    args.mode_list = [x.strip() for x in args.modes.split(",") if x.strip()] if args.modes else list(SUITES[args.suite])
    try:
        args.bs_list = [int(x) for x in args.bs.split(",") if x.strip()]
        args.qps_list = [int(x) for x in args.qps.split(",") if x.strip()]
    except ValueError as exc:
        raise ValueError("BS and QP lists must contain integers") from exc
    args.transport_list = [x.strip().lower() for x in args.transports.split(",") if x.strip()]
    if not args.mode_list or any(x not in MODE_SPECS for x in args.mode_list):
        raise ValueError("Unknown or empty mode list")
    if not args.bs_list or any(x not in (8,16,32,64,128,256,512) for x in args.bs_list):
        raise ValueError("BS must be8,16,32,64,128,256 or512")
    if not args.qps_list or any(x not in (1, 2) for x in args.qps_list):
        raise ValueError("QP split lanes must be 1 or 2")
    if not args.transport_list or any(x not in TRANSPORT_IDS for x in args.transport_list):
        raise ValueError("Unknown or empty transport list")
    if not 1 <= args.chunk_tokens <= 512 or args.warmup < 0 or args.iters < 1:
        raise ValueError("Invalid chunk_tokens, warmup or iters")
    if not 132 <= args.workspace_mib <= 8192:
        raise ValueError("Workspace must be 132..8192 MiB")
    token_bytes=getattr(args,"token_bytes",0)
    if token_bytes:
        if token_bytes not in (4096,8192,16384) or not all(m.startswith("fanout_") for m in args.mode_list):
            raise ValueError("token-bytes requires fanout and4/8/16KiB per token")
        if args.bytes_override or getattr(args,"packet_bytes",0) not in (0,token_bytes):
            raise ValueError("Token-size mode sends one packet per token; no separate byte override/chunk size")
        args.packet_bytes=token_bytes
    limit = (16 if all(m in ("fm_single", "fm_all3") or m.startswith("fanout_") for m in args.mode_list) else 4) << 20
    if args.bytes_override < 0 or align32(args.bytes_override) > limit:
        raise ValueError("bytes_override exceeds a selected mode's receive slot")
    if any(m.startswith("fanout_") for m in args.mode_list):
        if not getattr(args,"clock_align",False) or getattr(args,"packet_bytes",0) not in (4096,8192,16384) or args.qps_list != [1]:
            raise ValueError("Fanout requires clock-align, QP1 and4/8/16KiB packets")
    if getattr(args,"clock_align",False) and (
            args.clock_align_lead_us < 100000 or args.clock_align_interval_us < 100 or
            args.clock_align_max_pair_error_ns <= 0 or args.clock_align_max_start_skew_ns <= 0):
        raise ValueError("Invalid clock alignment lead/interval/error limit")
    return args


def checkpoint(path: str, payload: dict) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EP16 URMA vs MTE topology benchmark")
    p.add_argument("--suite", default="all", choices=sorted(SUITES.keys()))
    p.add_argument("--modes", default="", help="Comma-separated explicit mode names (overrides --suite)")
    p.add_argument("--bs", default="32,64,128,256,512", help="Comma-separated BS values")
    p.add_argument("--transports", default="urma,mte", help="Comma-separated transports: urma,mte")
    p.add_argument("--qps", default="1", help="Comma-separated qps_per_peer values: 1,2")
    p.add_argument("--chunk-tokens", type=int, default=32, help="Tokens per pipeline chunk for T2/T3")
    p.add_argument("--token-bytes",type=int,default=0,help="Fanout bytes per token; one token per PUT:4096/8192/16384")
    p.add_argument("--packet-bytes",type=int,default=0,help="Fanout transfer chunk size:4096/8192/16384B")
    p.add_argument("--bytes-override", type=int, default=0, help="Optional fixed bytes/peer override (0=Combine model)")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--workspace-mib", type=int, default=256)
    p.add_argument("--use-1g-huge-pages", action="store_true")
    p.add_argument("--clock-align", action="store_true", help="Reuse repository clock model and graph wait table")
    p.add_argument("--clock-align-lead-us", type=int, default=2000000)
    p.add_argument("--clock-align-interval-us", type=int, default=2000)
    p.add_argument("--clock-align-max-pair-error-ns", type=int, default=5000)
    p.add_argument("--clock-align-max-start-skew-ns", type=int, default=10000)
    p.add_argument("--endpoint", default="", help="SHMEM bootstrap tcp://ip:port (defaults to tcp://MASTER_ADDR:29600)")
    p.add_argument("--output", default="", help="Optional JSON output path (rank 0)")
    return validate_args(p.parse_args())


def main() -> None:
    args = parse_args()  # Complete CLI admission before importing runtime/device modules.
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    import deep_ep
    from deep_ep._native import require_native

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if world != 16:
        raise RuntimeError("EP16 URMA topology bench requires WORLD_SIZE=16")
    os.environ["DEEPEP_LL_BACKEND"] = "mte"
    if os.environ.get("DEEPEP_SHMEM_DENSE_QPS") != "1":
        raise RuntimeError("This benchmark requires DEEPEP_SHMEM_DENSE_QPS=1")
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world)
    native = require_native("run_ep16_urma_bench")
    native.init_jit(str(Path(deep_ep.__file__).resolve().parent))
    frequency = float(native.low_latency_clock_cycles_per_second)
    if not math.isfinite(frequency) or frequency <= 0:
        raise RuntimeError("Invalid native system counter frequency")
    cycles_per_us = frequency / 1e6
    endpoint = normalize_endpoint(args.endpoint, os.environ.get("MASTER_ADDR", "127.0.0.1"))
    runtime = None
    current_case = None
    report = {
        "status": "RUNNING", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "world": world, "use_1g_huge_pages": args.use_1g_huge_pages,
        "workspace_mib": args.workspace_mib, "chunk_tokens": args.chunk_tokens,
        "warmup": args.warmup, "iters": args.iters, "cycles_per_us": cycles_per_us,
        "cycle_frequency_source": "native.low_latency_clock_cycles_per_second",
        "timing_scope": "traffic_dependency_model_not_numeric_combine",
        "alignment_protocol": "repository-clock-model-graph-wait" if getattr(args,"clock_align",False) else "host_barrier_only",
        "event_scope": "diagnostic_launch_envelope_not_isolated_kernel",
        "results": [],
    }

    def save():
        if rank == 0:
            checkpoint(args.output, report)

    def gather(value):
        values = [None] * world
        dist.all_gather_object(values, value)
        return values

    def checked_payload(phase):
        # No SDK control API runs concurrently with device submissions or HCCL.
        torch.npu.synchronize()
        runtime.barrier()
        local = native.check_ep16_urma_bench_buffers(
            runtime, mode_id, bs, case_bytes, case_seed)
        sanitized = {key: int(local[key]) for key in
                     ("checked_bytes", "mismatched_bytes", "guard_mismatches", "active")}
        results = gather(sanitized)
        bad = sum(v["mismatched_bytes"] != 0 or v["guard_mismatches"] != 0 or
                  v["active"] != int(expected_rank_active(mode_name,r,qps)) or
                  v["checked_bytes"] < int(expects_payload(mode_name,r,qps))
                  for r, v in enumerate(results))
        if bad:
            if rank == 0:
                report["validation_failure"] = {"phase": phase, "failed_ranks": bad, "ranks": results}
                save()
            raise RuntimeError(f"Payload validation failed on {bad} ranks during {phase}")
        return results

    try:
        save()
        runtime = native.Runtime(rank, world, args.workspace_mib << 20, endpoint,
                                 120, True, args.use_1g_huge_pages)
        stream = torch.npu.Stream() if getattr(args,"clock_align",False) else torch.npu.current_stream()
        timing = torch.zeros((4,), dtype=torch.int64, device=f"npu:{local_rank}")
        ev_s, ev_e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        case_number = 0
        for mode_name in args.mode_list:
            mode_id, group_tag, description = MODE_SPECS[mode_name]
            for bs in args.bs_list:
                token_bytes=getattr(args,"token_bytes",0)
                case_bytes=bs*token_bytes if token_bytes else args.bytes_override
                num_chunks = choose_chunks(mode_name,bs,args.chunk_tokens,getattr(args,"packet_bytes",0),case_bytes)
                byte_info = mode_bytes_per_rank(mode_name,bs,case_bytes)
                for qps in args.qps_list:
                    for transport in args.transport_list:
                        case_number += 1
                        case_seed = 1009 + case_number
                        tid = TRANSPORT_IDS[transport]
                        current_case = dict(mode=mode_name,bs=bs,qps_per_peer=qps,transport=transport,packet_bytes=getattr(args,"packet_bytes",0),token_bytes=token_bytes,payload_semantics="one_packet_per_token" if token_bytes else "legacy_fixed_payload_chunking")
                        report["current_case"] = current_case
                        save()
                        torch.npu.synchronize()
                        runtime.barrier()
                        native.prepare_ep16_urma_bench_buffers(runtime, case_seed)
                        runtime.barrier()
                        # Metadata stays private. Only alias/pass counts leave the process.
                        inspection = torch.zeros((56, 16, 8), dtype=torch.int64, device=timing.device)
                        native.inspect_ep16_urma_bench_qps(runtime, inspection, mode_id, qps, stream.npu_stream)
                        torch.npu.synchronize()
                        private_rows = inspection.cpu().tolist()
                        local_ownership = inspect_ownership(private_rows)
                        expected_owners = expected_owner_count(mode_name, rank, qps)
                        local_ownership["expected_enabled"] = expected_owners
                        local_ownership["passed"] &= local_ownership["enabled"] == expected_owners
                        local_ownership["passed"] &= local_ownership["owners"] == (qps if mode_name == "clos_16_staggered" else expected_owners)
                        ownership = gather(local_ownership)
                        del private_rows, inspection
                        if any(not v["passed"] for v in ownership):
                            report["ownership_failure"] = ownership
                            raise RuntimeError("QP ownership inspection failed; private queue addresses withheld")
                        epoch = 1

                        def run():
                            nonlocal epoch
                            extra = [args.packet_bytes] if getattr(args,"packet_bytes",0) else []
                            native.run_ep16_urma_bench(runtime,timing,mode_id,tid,bs,num_chunks,
                                qps,case_bytes,epoch,stream.npu_stream,*extra)
                            epoch += 1

                        # Compile and payload-check before any timing, even with --warmup=0.
                        run()
                        torch.npu.synchronize()
                        first_validation = checked_payload("before_samples")
                        for _ in range(args.warmup):
                            runtime.barrier()
                            run()
                            torch.npu.synchronize()
                        samples, envelopes, raw_cycles, active_flags = [], [], [], []
                        alignment = None
                        if getattr(args, "clock_align", False):
                            from ep16_urma_clock import sample_aligned
                            raw_cycles, alignment, epoch = sample_aligned(native,runtime,stream,
                                mode_id,tid,bs,num_chunks,qps,case_bytes,epoch,args,rank,gather)
                            all_alignment = gather(alignment)
                            if any(alignment["errors"]):
                                if rank == 0:
                                    report["alignment_failure"] = dict(case=current_case,ranks=all_alignment)
                                    save()
                                raise RuntimeError("Clock alignment failed; inspect saved per-rank evidence")
                            for vals in raw_cycles:
                                active_flags.append(vals[3])
                                if vals[3] == 1:
                                    samples.append((vals[2]-vals[0])/cycles_per_us)
                        else:
                            for _ in range(args.iters):
                                runtime.barrier()
                                ev_s.record(stream)
                                run()
                                ev_e.record(stream)
                                torch.npu.synchronize()
                                vals = [int(v) for v in timing.cpu().tolist()]
                                raw_cycles.append(vals)
                                active_flags.append(vals[3])
                                if vals[3] == 1:
                                    samples.append((vals[2] - vals[0]) / cycles_per_us)
                                    envelopes.append(ev_s.elapsed_time(ev_e) * 1000.0)
                        last_validation = checked_payload("after_samples")
                        all_cycles, all_events = gather(samples), gather(envelopes)
                        all_raw, all_active = gather(raw_cycles), gather(active_flags)
                        bad_timing = sum(
                            len(flags) != args.iters or
                            any(v != int(expected_rank_active(mode_name,r,qps)) for v in flags) or
                            len(cyc) != (args.iters if expected_rank_active(mode_name,r,qps) else 0) or
                            any(not math.isfinite(x) or x <= 0 for x in cyc)
                            for r, (cyc, flags) in enumerate(zip(all_cycles, all_active)))
                        if bad_timing:
                            raise RuntimeError("Incomplete or invalid benchmark timing samples")
                        if rank == 0:
                            row = dict(current_case, group=group_tag, description=description,
                                status="PASS", seed=case_seed, num_chunks=num_chunks,
                                bytes_override=case_bytes,
                                timing_scope=report["timing_scope"], event_scope=report["event_scope"],
                                cycle_metrics=summarize_ranks(all_cycles, byte_info),
                                event_metrics=None if alignment is not None else summarize_ranks(all_events, byte_info),
                                clock_alignment_ranks=all_alignment if alignment is not None else None,
                                per_rank_cycles_us=all_cycles, per_rank_event_us=all_events,
                                per_rank_raw_cycles=all_raw, per_rank_active=all_active,
                                ownership_ranks=ownership, first_validation_ranks=first_validation,
                                final_validation_ranks=last_validation)
                            if mode_name.startswith("fanout_"):
                                from ep16_urma_clock import fanout_metrics
                                row.update(fanout_metrics(all_cycles,all_raw,all_alignment,byte_info,
                                    case_bytes or bs*ROW_BYTES))
                            report["results"].append(row)
                            save()
                            print(f"{mode_name} {transport} BS{bs} qp{qps}: "
                                  f"{row['cycle_metrics']['slowest_mean_us']:.3f} us", flush=True)
        report["status"] = "PASS"
        report.pop("current_case", None)
        save()
    except Exception:
        report["status"] = "FAILED"
        report["failed_case"] = current_case
        # Avoid persisting exception strings that may embed private QP addresses.
        save()
        raise
    finally:
        try:
            if runtime is not None:
                runtime.close()
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
