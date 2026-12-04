import runpy
from pathlib import Path
import pytest

inspect_tail = runpy.run_path(str(Path(__file__).with_name('ep16_scales_tail_guard.py')))['inspect_tail']


def prefixes(count):
    return [count] * 384


@pytest.mark.parametrize('poison', [0xA5, 0x5A])
def test_tail_uses_actual_native_count_and_allocated_capacity(poison):
    raw = bytes([7]) * 112 + bytes([poison]) * (3 * 112 + 16)
    result = inspect_tail(raw, 4, prefixes(1), poison)
    assert result['guard_offset'] == 112 and result['actual_rows'] == 1
    assert result['allocation_bytes'] == 4 * 112 + 16
    assert result['actual_counts'] == [1] + [0] * 23
    # A bad 128-byte GM store would copy the production zero UB padding.
    damaged = raw[:112] + bytes(16) + raw[128:]
    with pytest.raises(AssertionError, match='tail changed'):
        inspect_tail(damaged, 4, prefixes(1), poison)


def test_empty_output_is_separate_and_any_write_is_rejected():
    raw = bytes([0xA5]) * (112 + 16)
    assert inspect_tail(raw, 1, prefixes(0), 0xA5)['empty_output'] is True
    with pytest.raises(AssertionError):
        inspect_tail(raw[:25] + b'\0' + raw[26:], 1, prefixes(0), 0xA5)


def test_guard_rejects_missing_backing_and_inconsistent_native_prefixes():
    with pytest.raises(ValueError):
        inspect_tail(bytes(112), 1, prefixes(1), 0xA5)
    with pytest.raises(ValueError):
        inspect_tail(bytes(240), 2, [1, 0] + [1] * 382, 0xA5)
    with pytest.raises(ValueError):
        inspect_tail(bytes(128), 1, prefixes(2), 0xA5)


def test_native_destination_binding_and_lifetime_are_checked():
    from types import SimpleNamespace
    NativeGuard = runpy.run_path(str(Path(__file__).with_name('ep16_scales_tail_guard.py')))['NativeGuard']
    recorded, forwarded = [], []

    class Tensor:
        def __init__(self, shape, dtype, backing=None, offset=0):
            self.shape, self.dtype, self.device = shape, dtype, 'npu:0'
            self.offset = offset
            self.backing = backing if backing is not None else bytearray(self.size())
        @property
        def ndim(self): return len(self.shape)
        def size(self):
            import math
            return math.prod(self.shape) * (4 if self.dtype == 'int32' else 1)
        def is_contiguous(self): return True
        def to(self, device): return self
        def __getitem__(self, index):
            return Tensor((index.stop - (index.start or 0),), self.dtype, self.backing, index.start or 0)
        def view(self, value):
            shape = value if isinstance(value, tuple) else (self.size() // 4,)
            dtype = self.dtype if isinstance(value, tuple) else value
            return Tensor(shape, dtype, self.backing, self.offset)
        def record_stream(self, stream): recorded.append(self)
        def cpu(self): return self
        def numpy(self): return self
        def tobytes(self): return bytes(self.backing[self.offset:self.offset + self.size()])
        def data_ptr(self): return id(self.backing) + self.offset

    torch = SimpleNamespace(int32='int32', uint8='uint8',
                            npu=SimpleNamespace(current_stream=lambda: 1, synchronize=lambda: None),
                            full=lambda shape, value, dtype: Tensor(shape, dtype, bytearray([value]) * shape[0]))
    def native_call(buffer, tensors, *args):
        actual = tensors['output_scales']
        forwarded.append(actual)
        actual.backing[:112] = bytes([7]) * 112
    native = SimpleNamespace(dispatch_low_latency=native_call)
    handle = SimpleNamespace(send_counts=SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: prefixes(1))))
    tensors = {'output_scales': Tensor((4,28), 'int32')}
    old = tensors['output_scales']
    with NativeGuard(native, torch, 0xA5) as guard:
        native.dispatch_low_latency(None, tensors)
        assert forwarded == [guard.visible] and tensors['output_scales'] is guard.visible
        assert guard.visible is not old and guard.visible in recorded and guard.backing in recorded
        assert guard.check(guard.visible, handle)['guard_offset'] == 112
        with pytest.raises(AssertionError, match='actual native destination'):
            guard.check(old, handle)
    assert native.dispatch_low_latency is native_call


@pytest.mark.parametrize('route,rejected', [('normal',False),('hotspot',True)])
def test_guard_rejects_routes_that_can_leave_some_ranks_empty(route,rejected):
    st = runpy.run_path(str(Path(__file__).with_name('test_ep_low_latency.py')))
    args = st['parse_args'](['--num-processes','16','--num-tokens','32',
        '--num-max-tokens-per-rank','256','--hidden','3584','--num-topk','8',
        '--num-experts','384','--dtype','fp8','--fp8-scale-dtype','int32',
        '--do-cpu-sync','0','--dispatch-only','--skip-perf-test','--scales-tail-guard','--route',route])
    if rejected:
        with pytest.raises(ValueError, match='normal'):
            st['validate_args'](args, 16)
    else:
        assert st['validate_args'](args, 16) == 256


@pytest.fixture
def guard_workflow(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace, ModuleType
    module = runpy.run_path(str(Path(__file__).with_name('ep16_scales_tail_guard.py')))
    invoke = module['run_guard_case']
    events, agrees, calls = [], [], []
    control = SimpleNamespace(rank=0, empty=False, reject_peer=False)

    class Tensor:
        def to(self, *args, **kwargs): return self
        def npu(self): return self
        def cpu(self): return self
        def repeat(self, *args): return self
        def contiguous(self): return self
        def __truediv__(self, other): return self
    torch = ModuleType('torch')
    torch.bfloat16, torch.float8_e4m3fn, torch.float32, torch.int64 = range(4)
    torch.arange = torch.tensor = lambda *args, **kwargs: Tensor()
    torch.testing = SimpleNamespace(assert_close=lambda *args, **kwargs: None)
    torch.npu = SimpleNamespace(synchronize=lambda: events.append('sync'))
    deep_ep = ModuleType('deep_ep');deep_ep.__file__ = str(tmp_path/'deep_ep/__init__.py')
    native_module = ModuleType('deep_ep._native');native_module.require_native = lambda *args: object()
    for key, value in [('torch',torch),('deep_ep',deep_ep),('deep_ep._native',native_module)]:
        monkeypatch.setitem(sys.modules, key, value)
    monkeypatch.setenv('DEEPEP_LL_TEST_REVISION', 'a'*40)
    monkeypatch.setitem(invoke.__globals__, 'padding_evidence', lambda *args: {})

    class Guard:
        def __init__(self, native, torch, poison, evidence, publish):
            self.evidence, self.publish = evidence, publish
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def check(self, scales, handle):
            events.append('guard')
            self.evidence.update(native_prefixes=[1]*384, guard_offset=112,
                                 guard_after_hex='a5'*16)
            self.publish()
            return {'actual_counts':[1]+[0]*23}
    monkeypatch.setitem(invoke.__globals__, 'NativeGuard', Guard)
    def agree(action, args, rank):
        agrees.append(action.__name__)
        action()
        if action.__name__ == 'prepare_round' and control.reject_peer:
            raise AssertionError('peer failed pre-dispatch agreement')
    def dispatch(*args, **kwargs):
        calls.append('dispatch')
        return (Tensor(),Tensor()), None, None, SimpleNamespace(is_low_latency=True), SimpleNamespace(current_stream_wait=lambda: None)
    def verify(*args):
        events.append('verify')
        raise AssertionError('injected content mismatch')
    helpers = {'agree_check':agree,'payload':lambda *args: Tensor(),
               'fp8_scales':lambda *args: Tensor(),'make_routes':lambda *args: [[[1]]]*16,
               'expert_entries':lambda *args: [[] for _ in range(24)] if control.empty else [[(0,0)]]+[[] for _ in range(23)],
               'verify_dispatch':verify,'case_config':lambda *args: {}}
    args = SimpleNamespace(run_directory=str(tmp_path),case_id=0,num_tokens=32,hidden=3584,
                           fp8_scale_dtype='int32',seed=0,num_experts=384)
    def run(rank=0):
        return invoke(SimpleNamespace(dispatch=dispatch),args,rank,16,256,'normal',helpers)
    def report(rank=0):
        return json.loads((tmp_path/f'case_00000/normal/scales_tail_guard/rank_{rank:03d}.json').read_text())
    return SimpleNamespace(run=run,report=report,events=events,agrees=agrees,calls=calls,control=control)


def test_peer_precheck_failure_prevents_local_dispatch(guard_workflow):
    s=guard_workflow;s.control.reject_peer=True
    with pytest.raises(AssertionError,match='pre-dispatch agreement'):
        s.run()
    assert s.calls == [] and s.agrees[-1] == 'prepare_round'


def test_empty_rank_precheck_happens_inside_separate_agreement(guard_workflow):
    s=guard_workflow;s.control.empty=True
    with pytest.raises(AssertionError,match='no output'):
        s.run(rank=2)
    assert s.calls == [] and s.agrees[-1] == 'prepare_round'


def test_content_error_still_saves_post_dispatch_guard_evidence(guard_workflow):
    s=guard_workflow
    with pytest.raises(AssertionError,match='content mismatch'):
        s.run()
    attempt=s.report()['calls'][0]
    assert attempt['status']=='FAIL'
    assert attempt['native_prefixes']==[1]*384
    assert attempt['guard_offset']==112 and attempt['guard_after_hex']=='a5'*16
    assert s.events.index('guard') < s.events.index('verify')
