# Copyright (c) 2026, Lu Lu
"""CPU arithmetic evidence; this does not validate device timestamp placement."""
import pathlib
import shutil
import subprocess
import pytest


def test_dma_midpoints_can_invalidate_clock_sample(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")
    root = pathlib.Path(__file__).resolve().parents[2]
    source = tmp_path / "clock.cpp"
    source.write_text(r'''
#include "csrc/kernels/runtime/clock_timing.hpp"
#include <cassert>
int main() {
    using deepep::clock_alignment::CalculateClockSample;
    uint64_t rtt=0; int64_t offset=0;
    // DMA publication [100,200] is visible at110; server read [105,115]
    // matches it. Response is published at125 within[120,220]; client read
    // [200,210] sees it after the request DMA completes. Midpoints give
    // t0=150,t1=110,t2=170,t3=205 (RTT55 < server duration60).
    assert(!CalculateClockSample(150,110,170,205,&rtt,&offset));
    // Causal markers: pre-publication sends and completed matched reads.
    assert(CalculateClockSample(100,115,120,210,&rtt,&offset));
    assert(rtt==105 && offset==-37);
    // A peer clock with a large offset still has the same network RTT.
    assert(CalculateClockSample(100,10115,10120,210,&rtt,&offset));
    assert(rtt==105 && offset==9962);
    assert(!CalculateClockSample(100,200,199,300,&rtt,&offset));
    assert(!CalculateClockSample(100,200,400,150,&rtt,&offset));
}
''')
    binary = tmp_path / "clock"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(root),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_failed_window_reports_device_status_without_weakening_threshold():
    from deep_ep.utils.ll_clock_model import window_from_rows
    rows = [[0, 0, 0, 0, 0, 0, (2 << 32) | i, 0] for i in range(64)]
    with pytest.raises(RuntimeError, match=r"0/64 valid samples; require 48; rejected_statuses=\{2: 64\}"):
        window_from_rows(rows, rank=1)


def test_failed_clock_window_preserves_all_raw_rows(tmp_path, monkeypatch):
    import contextlib
    import importlib.util
    import json
    import sys
    from types import SimpleNamespace
    root = pathlib.Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("clock_failure_st", root / "tests/elastic/test_ep_low_latency.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    rows = [[0, 0, 0, 0, 0, 0, (2 << 32) | i, 0] for i in range(64)]
    samples = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: rows))
    torch = SimpleNamespace(zeros=lambda *a, **k: samples, int64="int64",
                            npu=SimpleNamespace(stream=lambda _: contextlib.nullcontext()))
    monkeypatch.setitem(sys.modules, "torch", torch)
    stream = SimpleNamespace(npu_stream=1, synchronize=lambda: None)
    state = dict(runtime=SimpleNamespace(rank=1, device=0, native=None,
                 low_latency_comm_args=None, stream=stream),
                 native=SimpleNamespace(low_latency_clock_sync=lambda *a: None))
    args = SimpleNamespace(case_id=0, clock_align_samples=64, clock_align_warmup_samples=0,
                           clock_align_timeout_secs=1, run_directory=str(tmp_path))
    with pytest.raises(RuntimeError, match="0/64 valid samples; require 48"):
        st.clock_window(state, args, "dispatch", 0)
    artifact, = (tmp_path / "clock_failures").glob("*.json")
    evidence = json.loads(artifact.read_text())
    assert evidence["samples"] == rows
    assert evidence["rank"] == 1 and evidence["window"] == 0


@pytest.mark.parametrize("timeout", [True, False])
def test_clock_window_clears_recycled_samples_on_launch_stream(tmp_path, monkeypatch, timeout):
    import contextlib
    import importlib.util
    import json
    import sys
    from types import SimpleNamespace
    from deep_ep.utils.ll_clock_model import window_from_rows

    root = pathlib.Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("clock_recycled_st", root / "tests/elastic/test_ep_low_latency.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    old_rows = [[1000+i*100, 1010+i*100, 1020+i*100, 1030+i*100, 20, 0, i, 0] for i in range(64)]
    # Real reducer demonstrates the failure mode: one timeout plus old rows
    # passes the unchanged gate without buffer initialization.
    stale = [row[:] for row in old_rows]
    stale[0] = [0, 0, 0, 0, 0, 0, 2 << 32, 0]
    assert window_from_rows(stale, rank=1)["valid_samples"] == 63
    rows = [row[:] for row in old_rows]
    samples = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: rows))
    active = False
    stream = SimpleNamespace(npu_stream=123, synchronize=lambda: None)

    @contextlib.contextmanager
    def stream_context(selected):
        nonlocal active
        assert selected is stream
        active = True
        try:
            yield
        finally:
            active = False

    def zeros(shape, **kwargs):
        assert active, "initialization must be ordered on the launch stream"
        assert shape == (64, 8)
        rows[:] = [[0]*8 for _ in range(64)]
        return samples

    def native_sync(*args):
        assert active and args[2] is samples and args[-1] == 123
        assert rows == [[0]*8 for _ in range(64)]
        if timeout:
            # Actual warmup-timeout behavior: only index zero is written.
            rows[0] = [0, 0, 0, 0, 0, 0, 2 << 32, 0]
        else:
            rows[:] = [row[:] for row in old_rows]

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        zeros=zeros, int64="int64", npu=SimpleNamespace(stream=stream_context)))
    state = dict(runtime=SimpleNamespace(rank=1, device=0, native=None,
                 low_latency_comm_args=None, stream=stream),
                 native=SimpleNamespace(low_latency_clock_sync=native_sync))
    args = SimpleNamespace(case_id=0, clock_align_samples=64, clock_align_warmup_samples=4,
                           clock_align_timeout_secs=1, run_directory=str(tmp_path))
    if timeout:
        with pytest.raises(RuntimeError, match="0/64 valid samples; require 48"):
            st.clock_window(state, args, "dispatch", 0)
        artifact, = (tmp_path / "clock_failures").glob("*.json")
        assert json.loads(artifact.read_text())["samples"] == rows
        assert rows[1:] == [[0]*8 for _ in range(63)]
    else:
        anchor = st.clock_window(state, args, "dispatch", 0)
        assert anchor["valid_samples"] == 64
        assert not (tmp_path / "clock_failures").exists()


def test_timeout_encoder_preserves_snapshot_and_failing_stage(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")
    root = pathlib.Path(__file__).resolve().parents[2]
    source = tmp_path / "timeout.cpp"
    source.write_text(r'''
#include "csrc/kernels/runtime/clock_timing.hpp"
#include <cassert>
int main() {
    // Exercise the actual device helper for all five expected protocol states.
    for (uint32_t state=1;state<=5;++state) {
        uint64_t words[8]{};
        deepep::clock_alignment::FillTimeoutWords(words,0,999,0xC10C000000000001ULL,
            3,4,111,0xfffffffffffffff1ULL,state,7);
        assert(words[0]==999 && words[1]==0xC10C000000000001ULL);
        assert(words[2]==3 && words[3]==4 && words[4]==111);
        assert(words[5]==0xfffffffffffffff1ULL); // preserve all bits, no signed conversion
        assert(words[6]==(uint64_t(2)<<32));
        assert(words[7]==((uint64_t(state)<<32)|7));
    }
    uint64_t words[8]{};
    deepep::clock_alignment::FillTimeoutWords(words,12,999,0,0,0,0,0,2,16);
    assert((words[6]&0xffffffffULL)==12 && (words[6]>>32)==2);
}
''')
    binary = tmp_path / "timeout"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(root),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
    from deep_ep.utils.ll_clock_model import parse_sample
    row = [999, 0xC10C000000000001, 3, 4, 111, -15, 2 << 32, (2 << 32) | 7]
    assert parse_sample(row, 0) is None  # diagnostic values never enter a fit
