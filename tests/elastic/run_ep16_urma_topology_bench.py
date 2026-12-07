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
}

SUITES = {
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


def choose_chunks(mode_name: str, bs: int, chunk_tokens: int) -> int:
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EP16 URMA vs MTE topology benchmark")
    p.add_argument("--suite", default="all", choices=sorted(SUITES.keys()))
    p.add_argument("--modes", default="", help="Comma-separated explicit mode names (overrides --suite)")
    p.add_argument("--bs", default="32,64,128,256,512", help="Comma-separated BS values")
    p.add_argument("--transports", default="urma,mte", help="Comma-separated transports: urma,mte")
    p.add_argument("--qps", default="1", help="Comma-separated qps_per_peer values: 1,2")
    p.add_argument("--chunk-tokens", type=int, default=32, help="Tokens per pipeline chunk for T2/T3")
    p.add_argument("--bytes-override", type=int, default=0, help="Optional fixed bytes/peer override (0=Combine model)")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--workspace-mib", type=int, default=256)
    p.add_argument("--use-1g-huge-pages", action="store_true")
    p.add_argument("--endpoint", default="", help="SHMEM bootstrap ip:port (defaults to MASTER_ADDR:29600)")
    p.add_argument("--output", default="", help="Optional JSON output path (rank 0)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    import deep_ep
    from deep_ep._native import require_native

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if world != 16:
        raise RuntimeError(f"EP16 URMA topology bench requires WORLD_SIZE=16, got {world}")

    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world)

    native = require_native("run_ep16_urma_bench")
    native.init_jit(str(Path(deep_ep.__file__).resolve().parent))

    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    endpoint = args.endpoint or f"{master_addr}:29600"
    ws_bytes = args.workspace_mib * 1024 * 1024
    if os.environ.get("DEEPEP_SHMEM_DENSE_QPS", "0") != "1" and rank == 0:
        print("[WARN] Recommend setting DEEPEP_SHMEM_DENSE_QPS=1 so all (peer, qp) pairs are enabled.", flush=True)

    runtime = native.Runtime(rank, world, ws_bytes, endpoint, 120, True, args.use_1g_huge_pages)
    stream = torch.npu.current_stream()
    timing = torch.zeros((4,), dtype=torch.int64, device=f"npu:{local_rank}")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else SUITES[args.suite]
    bs_list = [int(x) for x in args.bs.split(",") if x.strip()]
    transports = [t.strip().lower() for t in args.transports.split(",") if t.strip()]
    qps_list = [int(x) for x in args.qps.split(",") if x.strip()]

    results = []
    epoch = 1

    try:
        # Calibrate GetSystemCycle -> microseconds using a single warmup kernel + npu.Event.
        native.reset_ep16_urma_bench_signals(runtime)
        runtime.barrier()
        ev_s = torch.npu.Event(enable_timing=True)
        ev_e = torch.npu.Event(enable_timing=True)
        torch.npu.synchronize()
        ev_s.record(stream)
        native.run_ep16_urma_bench(runtime, timing, 1, 0, 512, 1, 1, 0, epoch, stream.npu_stream)
        ev_e.record(stream)
        torch.npu.synchronize()
        epoch += 1
        t_host = timing.cpu().tolist()
        cyc = max(1, t_host[2] - t_host[0])
        ev_us = max(1e-3, ev_s.elapsed_time(ev_e) * 1000.0)
        cycles_per_us = cyc / ev_us
        # Use median cycles_per_us across ranks for stability (Ascend 950 counter is typically ~50 MHz).
        all_cpu = [None] * world
        dist.all_gather_object(all_cpu, cycles_per_us)
        cycles_per_us = statistics.median(all_cpu)
        if rank == 0:
            print(f"# Calibrated system clock: {cycles_per_us:.3f} cycles/us (raw ev={ev_us:.2f} us)", flush=True)

        for mode_name in modes:
            mode_id, group_tag, desc = MODE_SPECS[mode_name]
            for bs in bs_list:
                num_chunks = choose_chunks(mode_name, bs, args.chunk_tokens)
                byte_info = mode_bytes_per_rank(mode_name, bs, args.bytes_override)
                for qps in qps_list:
                    for transport in transports:
                        tid = TRANSPORT_IDS[transport]
                        native.reset_ep16_urma_bench_signals(runtime)
                        runtime.barrier()
                        epoch = 1
                        # Warmup (compile JIT + establish QP paths + populate pages)
                        for _ in range(args.warmup):
                            native.run_ep16_urma_bench(
                                runtime, timing, mode_id, tid, bs, num_chunks, qps,
                                args.bytes_override, epoch, stream.npu_stream,
                            )
                            torch.npu.synchronize()
                            runtime.barrier()
                            epoch += 1

                        samples_us: list[float] = []
                        event_us_list: list[float] = []
                        for _ in range(args.iters):
                            runtime.barrier()
                            ev_s.record(stream)
                            native.run_ep16_urma_bench(
                                runtime, timing, mode_id, tid, bs, num_chunks, qps,
                                args.bytes_override, epoch, stream.npu_stream,
                            )
                            ev_e.record(stream)
                            torch.npu.synchronize()
                            epoch += 1
                            vals = timing.cpu().tolist()
                            if vals[3] == 1:
                                samples_us.append((vals[2] - vals[0]) / cycles_per_us)
                                event_us_list.append(ev_s.elapsed_time(ev_e) * 1000.0)

                        gathered_cyc = [None] * world
                        gathered_ev = [None] * world
                        dist.all_gather_object(gathered_cyc, samples_us)
                        dist.all_gather_object(gathered_ev, event_us_list)

                        if rank == 0:
                            cyc_stats = summarize_ranks(gathered_cyc, byte_info)
                            ev_stats = summarize_ranks(gathered_ev, byte_info)
                            row = {
                                "group": group_tag,
                                "mode": mode_name,
                                "description": desc,
                                "transport": transport,
                                "bs": bs,
                                "qps_per_peer": qps,
                                "num_chunks": num_chunks,
                                "bytes_override": args.bytes_override,
                                "cycle_metrics": cyc_stats,
                                "event_metrics": ev_stats,
                            }
                            results.append(row)
                            print(
                                f"[{group_tag}] {mode_name:18s} | {transport:4s} | BS={bs:3d} | qp={qps} | "
                                f"chk={num_chunks:2d} | Mean={cyc_stats['slowest_mean_us']:7.2f} us "
                                f"(med={cyc_stats['median_mean_us']:7.2f}, P99={cyc_stats['slowest_p99_us']:7.2f}) | "
                                f"BW={cyc_stats['effective_total_gbps']:6.2f} GB/s "
                                f"(Clos={cyc_stats['effective_clos_gbps']:6.2f}, FM={cyc_stats['effective_fm_gbps']:6.2f})",
                                flush=True,
                            )
    finally:
        runtime.close()
        dist.destroy_process_group()

    if rank == 0 and args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "world": world,
            "use_1g_huge_pages": args.use_1g_huge_pages,
            "chunk_tokens": args.chunk_tokens,
            "warmup": args.warmup,
            "iters": args.iters,
            "cycles_per_us": cycles_per_us,
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
