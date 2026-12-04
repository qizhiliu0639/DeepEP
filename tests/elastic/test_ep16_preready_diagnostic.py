"""DIAGNOSTIC ONLY: two warmups then three independently prepared EP16 dispatches.

Uses the standard test's launch/bootstrap/verification, never its graph or perf loop.
"""
import argparse
from contextlib import nullcontext
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import time

EXPECTED_SHA = '53c4d760eeed2dcb56bbc94748707b0907dd353539cf262bc428dabc82460de9'
BASE = Path(__file__).with_name('test_ep_low_latency.py')
WARMUP_ROUNDS = 2


def dispatch_window(context, dispatch, synchronize, host_barrier, args, key):
    # Finish profiler setup before agreeing to launch; this is not device clock alignment.
    with context as profiler:
        synchronize()
        entered = time.monotonic()
        host_barrier(args, key)
        released = time.monotonic()
        output = dispatch()
        output[-1].current_stream_wait()
        synchronize()
        if profiler is not None:
            profiler.step()
    return output, dict(ready_gate_enter_monotonic=entered,
        ready_gate_release_monotonic=released,
        profiler_active_at_ready_gate=profiler is not None)



def measure_prepared_round(buffer, dispatch, args, directory, helpers):
    """Use the original ST clock-aligned measure path for exactly one armed epoch."""
    measured = copy(args)
    measured.warmup = 0  # The outer runner already prepared two independent warmup epochs.
    measured.num_iters = 1
    measured.perf_tail = 1
    outputs = []
    def invoke():
        if outputs:
            raise RuntimeError('Cannot dispatch a prepared epoch more than once')
        output = dispatch()
        outputs.append(output)
        output[-1].current_stream_wait()
        return output
    summary = helpers['measure'](buffer, invoke, measured, 'dispatch', directory)
    if len(outputs) != 1 or 'clock_alignment' not in summary:
        raise RuntimeError('Expected one dispatch measured by the original ST clock alignment')
    return outputs[0], dict(sampling_path='test_ep_low_latency.measure',
        clock_align_mode='stream', clock_alignment=summary['clock_alignment'])


def run_preready_case(buffer, args, rank, world, m, mode, helpers):
    import torch
    import torch_npu  # Register the original ST profiler/runtime integration.
    from deep_ep._native import require_native
    from deep_ep._runtime import runtime_of
    import deep_ep
    from preready.logical_inputs import verify

    native = require_native('EP16 preready diagnostic')
    runtime = runtime_of(buffer)
    build = json.loads(Path(deep_ep.__file__).with_name('_build_info.json').read_text())
    if not getattr(native, 'ep16_preready_diagnostic', False) or not build.get('ep16_preready_diagnostic'):
        raise RuntimeError('Requires an isolated DEEPEP_EP16_PREREADY_DIAGNOSTIC=ON wheel')
    if (world, args.num_tokens, args.hidden, args.num_topk, args.num_experts, args.dtype,
        args.fp8_scale_dtype, mode) != (16, 32, 3584, 8, 384, 'fp8', 'int32', 'normal'):
        raise ValueError('Preready diagnostic is restricted to the fixed EP16 BS32 FP8 fixture')
    manifest = verify(args.preready_manifest)
    if manifest['logical_sha256'] != EXPECTED_SHA:
        raise ValueError('Preready manifest differs from the agreed logical input fixture')
    shapes = {'indices': (16, 32, 8), 'input': (16, 32, 3584),
              'scales': (16, 32, 112), 'weights': (16, 32, 32)}
    global_data = {}
    for name, shape in shapes.items():
        raw = (Path(args.preready_manifest) / (name + '.bin')).read_bytes()
        dtype = torch.int32 if name == 'indices' else torch.uint8
        global_data[name] = torch.frombuffer(bytearray(raw), dtype=dtype).clone().reshape(shape)
    x = global_data['input'][rank].view(torch.float8_e4m3fn).npu()
    scales = global_data['scales'][rank].view(torch.int32).npu()
    weights = global_data['weights'][rank].view(torch.float32).npu()
    indices = global_data['indices'][rank].to(torch.int64).npu()
    torch.npu.synchronize()
    for name, value in (('input', x), ('scales', scales), ('weights', weights)):
        if not torch.equal(value.cpu().contiguous().view(torch.uint8), global_data[name][rank]):
            raise AssertionError('NPU input bytes differ from manifest: ' + name)
    if not torch.equal(indices.cpu().to(torch.int32), global_data['indices'][rank]):
        raise AssertionError('NPU route IDs differ from manifest')
    routes = global_data['indices'].tolist()
    entries = helpers['expert_entries'](routes, 384, 16, rank)
    expected_coverage = bytearray(24 * 16 * 32 // 8)
    for source, tokens in enumerate(routes):
        for token, experts in enumerate(tokens):
            for expert in experts:
                if expert >= 0 and expert // 24 == rank:
                    slot = ((expert % 24) * 16 + source) * 32 + token
                    expected_coverage[slot // 8] |= 1 << (slot % 8)
    records = []
    warmup_records = []
    for iteration in range(WARMUP_ROUNDS + 3):
        sampled = iteration >= WARMUP_ROUNDS
        torch.npu.synchronize()
        helpers['host_barrier'](args, f'preready.{iteration}.completed_previous')
        admitted = []
        def prefill():
            start = time.monotonic()
            meta = dict(native.ep16_preready_prefill(runtime.native, global_data, args.preready_mode == 'pre-ready'))
            meta['prefill_host_seconds'] = time.monotonic() - start
            coverage = bytes(meta.pop('coverage'))
            meta['coverage_sha256'] = hashlib.sha256(coverage).hexdigest()
            if coverage != expected_coverage or sum(byte.bit_count() for byte in coverage) != meta['slots']:
                raise AssertionError('Preready slot coverage differs from native summary')
            meta['logical_sha256'] = manifest['logical_sha256']
            admitted.append(meta)
        helpers['agree_check'](prefill, args, rank)
        admissions = helpers['host_gather'](args, admitted[0], f'preready.{iteration}.admission')
        if len({(row['bank'], row['epoch'], row['logical_sha256'], row['mode']) for row in admissions}) != 1:
            raise AssertionError('Ranks disagree on target bank, epoch, mode or input fixture')
        directory = Path(args.run_directory) / args.preready_mode / (f'round_{iteration - WARMUP_ROUNDS}' if sampled else f'warmup_{iteration}') / f'rank_{rank:03d}'
        directory.mkdir(parents=True, exist_ok=True)
        def dispatch():
            return buffer.dispatch((x, scales), topk_idx=indices, topk_weights=weights,
                num_experts=384, num_max_tokens_per_rank=m, do_expand=True,
                do_cpu_sync=False, do_handle_copy=False,
                num_compute_units=args.num_sms, num_qps=args.num_qps)
        if sampled:
            output, launch = measure_prepared_round(buffer, dispatch, args, directory, helpers)
        else:
            output, launch = dispatch_window(nullcontext(), dispatch, torch.npu.synchronize,
                helpers['host_barrier'], args, f'preready.{iteration}.warmup_ready')
        observed = []
        def check():
            recv, public_indices, public_weights, handle, _ = output
            if not handle.is_low_latency or public_indices is not None or public_weights is not None:
                raise AssertionError('Diagnostic did not execute the LL backend')
            helpers['verify_dispatch'](recv, handle, entries, args, world, m)
            state = dict(native.ep16_preready_state(runtime.native))
            if (state['bank'], state['epoch']) != (admitted[0]['bank'], admitted[0]['epoch']):
                raise AssertionError('Kernel did not advance all 56 core states to the admitted epoch/bank')
            durations = helpers['kernel_durations'](directory, 'dispatch_server_dedup_kernel', 1) if sampled else []
            observed.append(dict(state=state, kernel_us=durations[0] if sampled else None, launch=launch))
        helpers['agree_check'](check, args, rank)
        results = helpers['host_gather'](args, observed[0], f'preready.{iteration}.verified')
        row = dict(round=iteration, sampled=sampled, mode=args.preready_mode, diagnostic='ep16-payload-preready/v3', admissions=admissions, ranks=results)
        (records if sampled else warmup_records).append(row)
        (directory / 'diagnostic.json').write_text(json.dumps(row, indent=2) + '\n')
    result = dict(diagnostic='ep16-payload-preready/v3', product_performance=False, mode=args.preready_mode,
        correctness='passed', backend='ll', route=mode, config=helpers['case_config'](args, m),
        tested_operations=['dispatch'], rounds=records, warmup_rounds=warmup_records,
        logical_sha256=manifest['logical_sha256'], installed_build=build,
        caveats=['Pre-ready has Host prefill/full packet D2H; normal does neither: cache warmth is not matched',
                 'All 56 cores launch: normal retains sender work; pre-ready retains sender epoch begin/join/publication',
                 'Receiver route publication, planning, flag polling, loads and outputs remain',
                 'Two unprofiled same-mode warmups precede three sampled rounds',
                 'Reuses original ST stream clock alignment; no new clock implementation',
                 'Stream mode is not the formal graph protocol; wait release is not dispatch start',
                 'Physical recv boundary guards are not instrumented',
                 'Per-round host gates replace graph/perf sampling; no normal-performance claim'])
    return result


def diagnostic_comparison(args, world, m):
    return dict(diagnostic='ep16-payload-preready/v3', comparison_schema=3,
        mode=args.preready_mode, product_performance=False, perf_enabled=False,
        sampling_protocol='two-warmups-three-single-call-ST-clock-measurements/v3',
        host_coordination=args.group_backend, per_iteration_host_collective=True,
        per_iteration_all_reduce=False, per_iteration_exp=0, exp_prefix_repeats=0,
        per_iteration_rank_alignment='original-ST-stream-clock', per_iteration_device_alignment='original-ST-stream-clock',
        clock_align=True, clock_align_mode='stream', sampling_path='test_ep_low_latency.measure',
        measured_calls_per_prepared_epoch=1,
        warmup=WARMUP_ROUNDS, num_iters=3, independent_rounds=3, perf_tail=0, world_size=world,
        bs=32, capacity=m, logical_sha256=EXPECTED_SHA, cache_warmth_matched=False,
        runtime_identity=getattr(args, 'runtime_identity', None))


def install_worker_overrides(helpers):
    def case(buffer, case_args, rank, world, m, mode):
        return run_preready_case(buffer, case_args, rank, world, m, mode, helpers)
    original = helpers['worker']
    original.__globals__['run_case'] = case
    original.__globals__['comparison_metadata'] = diagnostic_comparison
    original_reports = helpers['write_reports']
    def diagnostic_reports(directory, report):
        report['diagnostic'] = 'ep16-payload-preready/v3'
        report['product_performance'] = False
        report['measurement'] = 'One diagnostic Dispatch kernel per independently prepared round; mode selects sender execution'
        report['alignment'] = 'Two same-mode warmups; original ST measure with --clock-align --clock-align-mode stream, one call per epoch'
        report['mode'] = report['config']['preready_mode']
        report['config'].update(warmup=WARMUP_ROUNDS, num_iters=3, perf_tail=0, delay_exp_before=0, delay_exp_after=0)
        original_reports(directory, report)
    original.__globals__['write_reports'] = diagnostic_reports
    return original


def worker(local_rank, args):
    install_worker_overrides(runpy.run_path(str(BASE)))(local_rank, args)


def main():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument('--preready-manifest', required=True)
    own.add_argument('--mode', choices=('normal', 'pre-ready'), required=True)
    extra, remaining = own.parse_known_args()
    helpers = runpy.run_path(str(BASE))
    args = helpers['parse_args'](remaining)
    if not args.clock_align or args.clock_align_mode != 'stream':
        raise ValueError('Preready requires --clock-align --clock-align-mode stream; graph replay is incompatible with one prefill per dispatch')
    if args.skip_check or not args.dispatch_only or args.ll_reference_profile:
        raise ValueError('Preready requires dispatch-only, correctness enabled, reference OFF')
    if len(list(helpers['matrix_cases'](args))) != 1:
        raise ValueError('Preready diagnostic accepts exactly one fixed BS32 case')
    args.preready_manifest = str(Path(extra.preready_manifest).resolve())
    args.preready_mode = extra.mode
    args.do_cpu_sync = 0
    args.do_handle_copy = 0
    world, _, local = helpers['launch_config'](args, os.environ)
    helpers['validate_args'](args, world)
    helpers['configure_endpoints'](args, os.environ)
    if local is not None:
        worker(local, args)
    else:
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args,), nprocs=args.num_processes, join=True)


if __name__ == '__main__':
    main()
