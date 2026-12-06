"""Real ST parser, dispatch closure, verification routing and profiler contracts."""
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

PATH = Path(__file__).with_name('test_ep_low_latency.py')
spec = importlib.util.spec_from_file_location('smooth_st', PATH)
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def args_for(mode='shared', **changes):
    args = st.make_parser().parse_args(['--smooth', mode, '--dtype', 'bf16', '--num-tokens', '32',
                                      '--hidden', '3584', '--num-topk', '8', '--num-experts', '384',
                                      '--backend', 'rdma', '--dispatch-only'])
    for key, value in changes.items():
        setattr(args, key, value)
    return args


@pytest.mark.parametrize('mode', ['shared', 'expert'])
@pytest.mark.parametrize('tokens', [32, 64, 128])
def test_real_smooth_parser_and_native_preflight(mode, tokens):
    args = args_for(mode, num_tokens=tokens)
    assert st.validate_args(args, 16) == tokens
    calls = []
    native = SimpleNamespace(low_latency_layout=lambda *a: calls.append(a) or {'capacity_rows': 16384},
                             low_latency_combine_tiling=lambda *a: pytest.fail('Smooth queried Combine'))
    st.validate_native_cases(native, [args], 16)
    assert calls == [(16, tokens, 3584, 8, 384, 'bfloat16', True)]
    assert st.case_config(args, tokens)['smooth'] == mode


@pytest.mark.parametrize('changes,world', [
    ({}, 32), ({'dtype': 'fp8'}, 16), ({'num_tokens': 16}, 16),
    ({'hidden': 4096}, 16), ({'num_topk': 4}, 16), ({'num_experts': 192}, 16),
    ({'backend': 'mte'}, 16), ({'dispatch_only': False}, 16),
    ({'ll_reference_profile': True}, 16), ({'num_max_tokens_per_rank': 257}, 16),
    ({'num_sms': 56}, 16), ({'num_qps': 56}, 16),
])
def test_real_smooth_parser_rejects_incompatible_modes(changes, world):
    with pytest.raises(ValueError):
        st.validate_args(args_for(**changes), world)


@pytest.mark.parametrize('mode', ['shared', 'expert'])
def test_actual_run_case_dispatch_closure_passes_table(mode):
    # Compile the actual nested callable; no replacement routing implementation.
    module = ast.parse(PATH.read_text())
    run = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == 'run_case')
    dispatch = next(node for node in run.body if isinstance(node, ast.FunctionDef) and node.name == 'dispatch')
    calls, table = [], object()
    args = args_for(mode)
    scope = dict(buffer=SimpleNamespace(dispatch=lambda *a, **kw: calls.append((a, kw)) or 'sent'),
                 args=args, x=object(), indices=object(), weights=object(), m=128,
                 smooth_options={'smooth': table})
    exec(compile(ast.Module(body=[dispatch], type_ignores=[]), str(PATH), 'exec'), scope)
    assert scope['dispatch']() == 'sent'
    positional, kwargs = calls[0]
    assert positional == (scope['x'],) and kwargs['smooth'] is table
    assert kwargs['num_experts'] == 384 and kwargs['num_max_tokens_per_rank'] == 128
    assert kwargs['topk_idx'] is scope['indices'] and kwargs['topk_weights'] is scope['weights']
    # The same table is retained in the closure across replay invocations.
    scope['dispatch']()
    assert calls[1][1]['smooth'] is table


def test_actual_verify_dispatch_delegates_before_hidden_identity_sort(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'ep16_smooth_reference', SimpleNamespace(
        verify_smooth_dispatch=lambda *a: calls.append(a)))
    args = args_for(do_cpu_sync=0, without_buffer_group=True)
    rows = 16 * 32 * 8
    class Values:
        shape = (rows, 3584)
        def __getitem__(self, key):
            pytest.fail('Smooth fell through to hidden identity slicing/sorting')
    recv = (Values(), object())
    handle = SimpleNamespace(num_expanded_tokens=rows, expert_recv_counts=None,
                             num_unaligned_recv_tokens_per_expert=None,
                             psum_num_recv_tokens_per_expert=None,
                             send_counts=[SimpleNamespace(item=lambda: 1)],
                             num_recv_tokens=16 * 32, num_recv_tokens_per_expert_list=[])
    entries = [[(0, 0)]] + [[] for _ in range(23)]
    st.verify_dispatch(recv, handle, entries, args, 16, 32)
    assert len(calls) == 1 and calls[0][0] is recv and calls[0][-1] is st.payload


def test_smooth_profiler_entry_keeps_identity_and_rejects_mixed_entries(tmp_path):
    path = tmp_path / 'kernel_details.csv'
    path.write_text('Name,Duration(us),Start Time(us)\ndispatch_smooth_jit,8.5,100\n'
                    'dispatch_smooth_jit_sk0,999,110\ndispatch_jit_extra,999,120\n')
    assert st.kernel_durations(tmp_path, st.DISPATCH_LOGICAL_NAME, 1) == [8.5]
    records = st.profiler_kernel_records(tmp_path, st.DISPATCH_PROFILER_ENTRIES)
    assert records[0]['entry'] == records[0]['name'] == 'dispatch_smooth_jit'
    with path.open('a') as stream:
        stream.write('dispatch_jit,9,130\n')
    with pytest.raises(ValueError, match='Mixed dispatch profiler entries'):
        st.kernel_durations(tmp_path, st.DISPATCH_LOGICAL_NAME, 2)


def test_per_expert_reference_profile_admission_keeps_clock_conflicts():
    args = args_for(mode='expert', ll_reference_profile=True)
    assert st.validate_args(args, 16) == 32
    for mode in ('stream', 'graph'):
        args.clock_align, args.clock_align_mode = True, mode
        args.do_cpu_sync = 0
        with pytest.raises(ValueError, match='[Cc]lock|[Gg]raph'):
            st.validate_args(args, 16)
    args.clock_align = False
    args.skip_check = True
    with pytest.raises(ValueError, match='correctness'):
        st.validate_args(args, 16)
