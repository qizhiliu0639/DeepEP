"""Test-only checks on the actual Scales allocation passed to LL native dispatch."""
import hashlib
import json
import os
import re
from pathlib import Path

NATIVE_REVISION = "92a2ad824c3b2b6e08cd44f595cf5f13b1ab31db"
ROW_BYTES, GUARD_BYTES = 112, 16
POISONS = (0xA5, 0x5A)


def inspect_tail(raw, capacity_rows, prefixes, poison):
    """Use actual native inclusive source/expert prefixes, not an assumed shape."""
    if poison not in POISONS or capacity_rows < 0:
        raise ValueError("Unsupported guard configuration")
    if len(prefixes) != 384 or any(type(v) is not int or v < 0 for v in prefixes):
        raise ValueError("Expected 384 nonnegative native prefix counts")
    if any(a > b for a, b in zip(prefixes, prefixes[1:])):
        raise ValueError("Native output prefixes are not monotonic")
    total = prefixes[-1]
    capacity_bytes = capacity_rows * ROW_BYTES
    offset = total * ROW_BYTES
    if total > capacity_rows or len(raw) < capacity_bytes + GUARD_BYTES:
        raise ValueError("Guard is not inside the actual backing allocation")
    if offset + GUARD_BYTES > len(raw):
        raise ValueError("Tail guard is inaccessible")
    expected = bytes([poison]) * GUARD_BYTES
    after = raw[offset:offset + GUARD_BYTES]
    if after != expected:
        raise AssertionError(f"Scales tail changed at byte {offset}: {after.hex()} != {expected.hex()}")
    # The valid LL layout is dense [0,total). Also catch writes farther into its
    # unused capacity and the extra accessible allocation tail.
    suffix = raw[offset:]
    if suffix.count(poison) != len(suffix):
        raise AssertionError("Scales unused capacity or allocation tail changed")
    ends = prefixes[15::16]
    counts = [end - begin for begin, end in zip([0] + ends[:-1], ends)]
    return dict(actual_rows=total, actual_counts=counts, capacity_rows=capacity_rows,
                capacity_bytes=capacity_bytes, allocation_bytes=len(raw),
                guard_offset=offset, guard_before_hex=expected.hex(),
                guard_after_hex=after.hex(),
                empty_output=(total == 0),
                scope="empty allocation untouched" if total == 0 else "last valid row plus unused tail")


def padding_evidence(deep_ep):
    """Pin unchanged installed sender/relay/receiver code establishing zero UB pad."""
    relative = ["deep_ep/impls/ep/ubx_ep16/sender_plan.h",
                "deep_ep/impls/ep/ubx_ep16/local_sender_engine.h",
                "deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp",
                "deep_ep/impls/ep/ubx_dispatch_ep16_send.hpp",
                "deep_ep/impls/ep/ubx_ep16/receiver_engine.h",
                "deep_ep/impls/ep/ubx_ep16/receiver_plan.h"]
    installed = Path(deep_ep.__file__).parent / "include"
    source = Path(__file__).resolve().parents[2] / "deep_ep/include"
    hashes = {}
    for name in relative:
        data = (installed / name).read_bytes()
        if data != (source / name).read_bytes():
            raise AssertionError("Installed sender/padding source differs from the pinned guard parent")
        hashes[name] = hashlib.sha256(data).hexdigest()
    plan = (installed / relative[0]).read_text()
    sender = (installed / relative[1]).read_text()
    io = (installed / relative[2]).read_text()
    if not ("kScalePaddingBytes=16U" in plan and
            "kScaleBytes, 0U, kScalePaddingBytes" in sender and
            "rightPadding != 0U, 0U, rightPadding, 0U" in io):
        raise AssertionError("Cannot establish explicit 16-byte zero source padding")
    return dict(native_revision=NATIVE_REVISION, installed_header_sha256=hashes,
                source_pad_offset=3696, source_pad_bytes=16, source_pad_value=0,
                proof="ReadLocalToken explicitly zero-pads scales; direct/first-hop/relay copy the entire 4096-byte packet; receiver compacts payload while preserving these 16 bytes; identity starts at3744",
                limitation="Source padding is established from the fixed installed production source path, not a runtime UB dump")


class NativeGuard:
    """Retain replacement storage until synchronization; intercept only this test."""
    def __init__(self, native, torch, poison, evidence=None, publish=lambda: None):
        self.native, self.torch, self.poison = native, torch, poison
        self.backing = self.visible = None
        self.calls = 0
        self.evidence, self.publish = ({} if evidence is None else evidence), publish

    def __enter__(self):
        self.original = self.native.dispatch_low_latency
        self.native.dispatch_low_latency = self.forward
        return self

    def __exit__(self, *exc):
        self.native.dispatch_low_latency = self.original

    def forward(self, native_buffer, tensors, *launch_args):
        torch = self.torch
        self.calls += 1
        if self.calls != 1:
            raise AssertionError("Each guard context must intercept exactly one dispatch")
        target = tensors["output_scales"]
        if target is None or target.dtype != torch.int32 or target.ndim != 2 or target.shape[1] != 28:
            raise AssertionError("Guard requires the actual contiguous int32 Scales output")
        if not target.is_contiguous():
            raise AssertionError("Scales output is not contiguous")
        self.capacity_rows = int(target.shape[0])
        size = self.capacity_rows * ROW_BYTES + GUARD_BYTES
        host = torch.full((size,), self.poison, dtype=torch.uint8)
        self.backing = host.to(device=target.device)
        self.visible = self.backing[:size - GUARD_BYTES].view(torch.int32).view(target.shape)
        stream = torch.npu.current_stream()
        self.backing.record_stream(stream)
        self.visible.record_stream(stream)
        before = self.backing.cpu().numpy().tobytes()
        if before.count(self.poison) != size:
            raise AssertionError("Whole-allocation H2D poison verification failed")
        tensors["output_scales"] = self.visible
        self.pointers = dict(backing_ptr=int(self.backing.data_ptr()),
                             native_output_scales_ptr=int(tensors["output_scales"].data_ptr()))
        if self.pointers["backing_ptr"] != self.pointers["native_output_scales_ptr"]:
            raise AssertionError("Native Scales pointer does not address guarded backing")
        self.evidence.update(self.pointers, capacity_rows=self.capacity_rows,
                             capacity_bytes=size - GUARD_BYTES, allocation_bytes=size,
                             whole_allocation_poison_verified=True)
        self.publish()
        # This exact tensor dictionary is forwarded to the actual native entry.
        return self.original(native_buffer, tensors, *launch_args)

    def check(self, recv_scales, handle):
        if self.calls != 1 or recv_scales.data_ptr() != self.pointers["native_output_scales_ptr"]:
            raise AssertionError("Returned Scales is not the actual native destination")
        self.torch.npu.synchronize()
        raw = self.backing.cpu().numpy().tobytes()
        prefixes = [int(v) for v in handle.send_counts.cpu().tolist()]
        offset = prefixes[-1] * ROW_BYTES if prefixes else 0
        self.evidence.update(native_prefixes=prefixes,
                             actual_rows=prefixes[-1] if prefixes else None,
                             returned_scales_ptr=int(recv_scales.data_ptr()), guard_offset=offset,
                             guard_before_hex=(bytes([self.poison]) * GUARD_BYTES).hex(),
                             guard_after_hex=raw[offset:offset + GUARD_BYTES].hex())
        self.publish()
        result = inspect_tail(raw, self.capacity_rows, prefixes, self.poison)
        return dict(**result, **self.pointers, returned_scales_ptr=int(recv_scales.data_ptr()),
                    poison=self.poison, native_calls=self.calls, native_prefixes=prefixes)


def run_guard_case(buffer, args, rank, world, m, mode, helpers):
    import torch
    import deep_ep
    from deep_ep._native import require_native

    native = require_native("Scales tail guard")
    agree = helpers["agree_check"]
    directory = Path(args.run_directory) / f"case_{args.case_id:05d}" / mode / "scales_tail_guard"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rank_{rank:03d}.json"
    report = dict(schema="ep16-scales-tail-guard-v1", status="PREPARING", rank=rank,
                  native_revision=NATIVE_REVISION,
                  test_revision=os.environ.get("DEEPEP_LL_TEST_REVISION"),
                  installed_package=str(Path(deep_ep.__file__).resolve()),
                  test_only=True, perf_enabled=False, calls=[])
    def save():
        path.write_text(json.dumps(report, indent=2) + "\n")
    save()
    def prepare():
        if not re.fullmatch(r"[0-9a-f]{40}", report["test_revision"] or ""):
            raise ValueError("Set DEEPEP_LL_TEST_REVISION to the fixed guard commit")
        report["source_padding"] = padding_evidence(deep_ep)
    agree(prepare, args, rank)
    x = (helpers["payload"]([rank] * args.num_tokens, range(args.num_tokens), args.hidden,
                            torch.bfloat16).to(torch.float8_e4m3fn).npu(),
         helpers["fp8_scales"]([rank] * args.num_tokens, range(args.num_tokens), args.hidden,
                               args.fp8_scale_dtype).npu())
    host_weights = (torch.arange(1, 9, dtype=torch.float32) / 32).repeat(args.num_tokens, 1).contiguous()
    weights = host_weights.npu()
    agree(lambda: torch.testing.assert_close(weights.cpu(), host_weights, rtol=0, atol=0), args, rank)
    for poison in POISONS:
        # Same Buffer, no resets: changed routes and both bank parities. Empty
        # output is checked separately and never counted as nonempty tail proof.
        for seed in [args.seed, args.seed + 1, args.seed + 2, None]:
            prepared = {}
            def prepare_round():
                routes = ([[[-1] * 8 for _ in range(args.num_tokens)] for _ in range(world)] if seed is None
                          else helpers["make_routes"](world, args.num_tokens, 8, args.num_experts, seed, mode))
                entries = helpers["expert_entries"](routes, args.num_experts, world, rank)
                if seed is not None and not any(entries):
                    raise AssertionError("Declared nonempty guard case has no output on this rank")
                prepared.update(routes=routes, entries=entries,
                                indices=torch.tensor(routes[rank], dtype=torch.int64, device="npu"))
            # All ranks finish route checks and allocation before any dispatch.
            agree(prepare_round, args, rank)
            routes, entries, indices = (prepared[key] for key in ("routes", "entries", "indices"))
            attempt = dict(sequence=len(report["calls"]), poison=poison, seed=seed,
                           route_sha256=hashlib.sha256(json.dumps(routes, separators=(",", ":")).encode()).hexdigest(),
                           expected_rows=sum(map(len, entries)), status="RUNNING")
            report["calls"].append(attempt)
            report["status"] = "RUNNING"
            save()
            def invoke_and_check():
                with NativeGuard(native, torch, poison, attempt, save) as guard:
                    recv, public_idx, public_weights, handle, event = buffer.dispatch(
                        x, topk_idx=indices, topk_weights=weights, num_experts=args.num_experts,
                        num_max_tokens_per_rank=m, do_expand=True, do_cpu_sync=False,
                        do_handle_copy=False, num_compute_units=0, num_qps=0)
                    event.current_stream_wait()
                    torch.npu.synchronize()
                    if not handle.is_low_latency or public_idx is not None or public_weights is not None:
                        raise AssertionError("Guard did not use the LL dispatch contract")
                    # Save post-dispatch pointers/prefixes/guard bytes before any
                    # payload assertion can fail and hide the evidence.
                    evidence = guard.check(recv[1], handle)
                    if evidence["actual_counts"] != list(map(len, entries)):
                        raise AssertionError("Actual output prefixes differ from expert layout")
                    helpers["verify_dispatch"](recv, handle, entries, args, world, m)
                    attempt.update(evidence, status="PASS", content_correctness="passed")
            def checked():
                try:
                    invoke_and_check()
                except Exception as exc:
                    attempt.update(status="FAIL", error=str(exc))
                    report["status"] = "FAIL"
                    save()
                    raise
            agree(checked, args, rank)
            save()
    report["status"] = "PASS"
    save()
    return dict(case_id=args.case_id, route=mode, correctness="passed", backend="ll",
                config=helpers["case_config"](args, m), tested_operations=["dispatch"],
                guard=dict(status="passed", calls=8, nonempty_calls=6, empty_calls=2,
                           poisons=list(POISONS), raw_evidence=str(path), perf_enabled=False))
