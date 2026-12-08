"""Graph sampling with the repository's clock calibration/model/wait implementation."""
import importlib.util
from pathlib import Path
import time
import json
import statistics


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_alignment(model, all_models, targets, deadlines, waits, starts, active,
                       pair_limit, skew_limit):
    root = Path(__file__).resolve().parents[2]
    cm = load_module(root / 'deep_ep/utils/ll_clock_model.py', 'bench_clock_model')
    st = load_module(Path(__file__).with_name('test_ep_low_latency.py'), 'bench_clock_contract')
    cm.validate_models(all_models, 16)
    local = st.validate_wait_records(waits, iterations=len(targets), cores=56,
        words=4, stride_words=16, batch_tag=1, table=deadlines,
        rank=model['rank'], label='URMA topology graph')
    budgets = [[cm.error_budget(m, cm.local_deadline(m, target))['total_ns']
                for target in targets] for m in all_models]
    pair_bound = max(sum(sorted(column, reverse=True)[:2]) for column in zip(*budgets))
    corrected = [[cm.forward_reference(m, value) for value in values] if enabled else []
                 for m, values, enabled in zip(all_models, starts, active)]
    columns = list(zip(*(v for v in corrected if v)))
    start_skews = [max(v) - min(v) for v in columns]
    if max(local["core_skew"]) > skew_limit:
        raise RuntimeError(f'Local56-core release skew {max(local["core_skew"])}ns exceeds {skew_limit}ns')
    if pair_bound > pair_limit:
        raise RuntimeError(f'Clock pair error bound {pair_bound}ns exceeds {pair_limit}ns')
    if max(start_skews) > skew_limit:
        raise RuntimeError(f'Actual core0 start skew {max(start_skews)}ns exceeds {skew_limit}ns')
    return dict(local_wait=local, pair_error_bound_ns_max=pair_bound,
                actual_core0_start_skew_ns=start_skews,
                actual_core0_start_skew_ns_max=max(start_skews),
                corrected_core0_starts=corrected,
                scope='model-domain alignment; includes calibration uncertainty')


def sample_aligned(native, runtime, stream, mode, transport, bs, chunks, qps,
                   override, epoch, args, rank, gather):
    import torch
    root = Path(__file__).resolve().parents[2]
    cm = load_module(root / 'deep_ep/utils/ll_clock_model.py', 'bench_clock_model')
    n = args.iters
    directory = Path(args.output).parent / 'clock' / f'mode{mode}-bs{bs}-t{transport}-qp{qps}-packet{getattr(args,"packet_bytes",0)}'
    directory.mkdir(parents=True, exist_ok=True)
    saved = dict(rank=rank,phase="capture")
    def save(**values):
        saved.update(values)
        (directory / f'rank_{rank:03d}.json').write_text(json.dumps(saved),encoding='utf-8')
    save()
    deadlines = torch.zeros((n,), dtype=torch.int64, device=f'npu:{rank}')
    records = torch.full((n,56,16),-1,dtype=torch.int64,device=f'npu:{rank}')
    timings = [torch.zeros((4,),dtype=torch.int64,device=f'npu:{rank}') for _ in range(n)]
    # Compile both kernels before capture/calibration; never compile at a deadline.
    native.ep16_urma_bench_clock_wait(runtime,deadlines,n,0,records,1,stream.npu_stream)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    extra = [args.packet_bytes] if getattr(args,"packet_bytes",0) else []
    with torch.npu.graph(graph,stream=stream):
        for i in range(n):
            native.ep16_urma_bench_clock_wait(runtime,deadlines,n,i,records,1,stream.npu_stream)
            native.run_ep16_urma_bench(runtime,timings[i],mode,transport,bs,chunks,
                qps,override,epoch+i,stream.npu_stream,*extra)
    torch.npu.synchronize()
    comm = torch.tensor(list(native.ep16_urma_bench_clock_args(runtime)),
                        dtype=torch.uint8,device=f'npu:{rank}')
    windows, raw_windows = [], []
    # Same three-window rate fit + independent holdout as the existing LL runner.
    for window in range(3):
        samples = torch.empty((64,8),dtype=torch.int64,device=f'npu:{rank}')
        runtime.barrier()
        native.ep16_urma_bench_clock_sync(runtime,comm,samples,64,8,
            0xC10C000000000000 | (mode << 20) | (transport << 19) | (qps << 17) | (bs << 4) | (window+1),10_000_000_000,stream.npu_stream)
        torch.npu.synchronize()
        rows = samples.cpu().tolist()
        try:
            anchor = cm.window_from_rows(rows,rank,window)
            packet = dict(anchor=anchor,error=None)
        except (RuntimeError,ValueError) as exc:
            packet = dict(anchor=None,error=str(exc))
        packets = gather(packet)
        save(phase="calibration",window=window,rows=raw_windows+[rows],admission=packets)
        if any(p["error"] for p in packets):
            raise RuntimeError("Clock calibration sample admission failed")
        windows.append(packet["anchor"]);raw_windows.append(rows)
        if window < 2:time.sleep(5)
    try:
        model = cm.fit_model(windows,rank)
        packet = dict(model=model,error=None)
    except (RuntimeError,ValueError) as exc:
        packet = dict(model=None,error=str(exc))
    packets = gather(packet)
    save(phase="model",models=packets)
    if any(p["error"] for p in packets):
        raise RuntimeError("Clock model fitting rejected a calibration window")
    models = [p["model"] for p in packets]
    model = models[rank]
    cm.validate_models(models,16)
    base = max(cm.reference_now(m) for m in models) + args.clock_align_lead_us*1000
    targets = [base+i*args.clock_align_interval_us*1000 for i in range(n)]
    table = [cm.local_deadline(model,target) for target in targets]
    save(phase="deadline_admission",targets=targets,table=table)
    # Reject inadequate calibration before submitting the measured graph.
    peak = max(sum(sorted([cm.error_budget(m,cm.local_deadline(m,t))['total_ns']
                           for m in models],reverse=True)[:2]) for t in targets)
    if peak > args.clock_align_max_pair_error_ns:
        raise RuntimeError(f'Clock pair error bound {peak}ns exceeds configured limit')
    records.fill_(-1)
    deadlines.copy_(torch.tensor(table,dtype=torch.int64,device=f'npu:{rank}'))
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        graph.replay()
    torch.npu.synchronize()
    raw = [t.cpu().tolist() for t in timings]
    wait_rows = records.cpu().tolist()
    save(phase="record_validation",raw_cycles=raw,wait_records=wait_rows)
    # Gather before validation so one rank's rejection cannot strand peers in a collective.
    all_starts = gather([v[0] for v in raw])
    all_active = gather(bool(raw[0][3]))
    failure = None
    try:
        evidence = validate_alignment(model,models,targets,table,wait_rows,all_starts,
            all_active,args.clock_align_max_pair_error_ns,args.clock_align_max_start_skew_ns)
    except (RuntimeError,ValueError) as exc:
        evidence = {};failure = str(exc)
    errors = gather(failure)
    result = dict(model=model, calibration_rows=raw_windows, reference_targets=targets,
                  deadlines=table, wait_records=wait_rows, evidence=evidence, errors=errors)
    save(phase="complete" if not any(errors) else "failed",errors=errors,evidence=evidence)
    return raw, result, epoch+n


def fanout_metrics(cycles, raw, alignment, byte_info, peer_bytes):
    root=Path(__file__).resolve().parents[2]
    cm=load_module(root/'deep_ep/utils/ll_clock_model.py','fanout_clock_model')
    runner=load_module(Path(__file__).with_name('run_ep16_urma_topology_bench.py'),'fanout_metrics_runner')
    receiver_ranks=[rank for rank in range(1,16) if cycles[rank]]
    end_to_end=[]
    for index in range(len(raw[0])):
        start=cm.forward_reference(alignment[0]['model'],raw[0][index][0])
        finish=max(cm.forward_reference(alignment[r]['model'],raw[r][index][2])
                   for r in [0]+receiver_ranks)
        if finish<=start:raise RuntimeError('Invalid calibrated fanout completion envelope')
        end_to_end.append((finish-start)/1000.0)
    sender=runner.summarize_ranks([cycles[0]],byte_info)
    sender['p50_us']=statistics.median(cycles[0])
    completion=runner.summarize_ranks([end_to_end],byte_info)
    completion['p50_us']=statistics.median(end_to_end)
    return dict(sender_metrics=sender,
                receiver_metrics=runner.summarize_ranks([cycles[r] for r in receiver_ranks],
                    dict(total_bytes=peer_bytes,fm_bytes=0,clos_bytes=peer_bytes,bottleneck_fm_bytes=0)),
                end_to_end_metrics=completion,
                end_to_end_samples_us=end_to_end,receiver_ranks=receiver_ranks,
                sender_rank=0,peer_payload_bytes=peer_bytes)
