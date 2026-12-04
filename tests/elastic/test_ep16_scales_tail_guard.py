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
