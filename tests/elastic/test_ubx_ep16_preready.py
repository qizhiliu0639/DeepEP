"""CPU contract for the diagnostic-only packet builder; no device dependencies."""
from tests.elastic.test_ubx_ep16 import run_cpp


def test_preready_packet_bank_epoch_and_coverage(tmp_path):
    run_cpp(tmp_path, r'''
#include <deep_ep/layout/ep/ubx_ep16_preready.hpp>
namespace f=deep_ep::ubx_ep16::preready;
int main() {
    f::Controls controls{};
    assert(f::NextState(controls).bank==1 && f::NextState(controls).epoch==1);
    for(auto& core:controls) {core[0]=1;for(unsigned w=8;w<16;++w)core[w]=UINT32_MAX;}
    assert(f::NextState(controls).bank==0 && f::NextState(controls).epoch==1);
    controls[55][8]=17;
    bool rejected=false;try {f::NextState(controls);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);controls[55][8]=UINT32_MAX;
    controls[31][0]=0;rejected=false;
    try {f::NextState(controls);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);controls[31][0]=1;
    std::array<uint8_t,3584> hidden;std::array<uint8_t,112> scales;std::array<uint8_t,32> weights;
    for(unsigned i=0;i<hidden.size();++i)hidden[i]=i%251;
    for(unsigned i=0;i<scales.size();++i)scales[i]=i+7;
    for(unsigned i=0;i<weights.size();++i)weights[i]=i+53;
    for(unsigned epoch:{1U,UINT32_MAX,17U}) {
        auto packet=f::MakePacket(hidden.data(),scales.data(),weights.data(),epoch);
        std::array<uint8_t,3840> unpacked{};
        auto ready=[&](uint32_t expected) {
            for(unsigned frag=0;frag<8;++frag)for(unsigned w=0;w<8;++w) {
                uint32_t actual;std::memcpy(&actual,packet.data()+frag*512+480+w*4,4);
                if(actual!=expected)return false;
            }
            return true;
        };
        assert(ready(epoch) && !ready(epoch^1U)); // stale fixture must not become ready
        for(unsigned frag=0;frag<8;++frag)std::memcpy(unpacked.data()+frag*480,packet.data()+frag*512,480);
        assert(std::equal(hidden.begin(),hidden.end(),unpacked.begin()));
        assert(std::equal(scales.begin(),scales.end(),unpacked.begin()+3584));
        assert(std::equal(weights.begin(),weights.end(),unpacked.begin()+3712));
        for(unsigned i=3696;i<3712;++i)assert(unpacked[i]==0);
        for(unsigned i=3744;i<3840;++i)assert(unpacked[i]==0);
        packet[7*512+480+7*4]^=1;assert(!ready(epoch));
    }
    std::vector<int32_t> indices(16*32*8,-1);
    indices[(3*32+7)*8]=5*24+11;indices[(3*32+7)*8+1]=5*24+11;
    indices[(15*32+31)*8]=5*24+23;
    const auto plan=f::Plan(5,controls,indices.data());
    assert(plan.slots.size()==2 && plan.duplicates==1);
    ep16::BankLayout mem(32,0);
    assert(plan.slots[0].offset==mem.recv+ep16::LocalSlotOffset(11,3,7,32));
    assert(plan.slots[1].offset==mem.recv+ep16::LocalSlotOffset(23,15,31,32));
    unsigned bits=0;for(auto byte:plan.coverage)for(unsigned i=0;i<8;++i)bits+=(byte>>i)&1;
    assert(bits==2 && f::Plan(4,controls,indices.data()).slots.empty());
    indices[0]=384;rejected=false;
    try {f::Plan(5,controls,indices.data());}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
}
''')


def test_real_worker_case_and_summary_receive_diagnostic_comparison(tmp_path):
    """Execute the worker's actual overwrite/save statements with its patched globals."""
    import ast
    import json
    import runpy
    from types import SimpleNamespace
    from tests.elastic import test_ep16_preready_diagnostic as diagnostic

    tree = ast.parse(diagnostic.BASE.read_text())
    worker = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'worker')
    comparison = next(node for node in ast.walk(worker)
                      if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                      and isinstance(node.value.func, ast.Name) and node.value.func.id == 'comparison_metadata')
    save_case = next(node for node in ast.walk(worker)
                     if isinstance(node, ast.FunctionDef) and node.name == 'save_case')
    report_write = next(node for node in ast.walk(worker)
                        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name) and node.value.func.id == 'write_reports')
    for mode in ('normal', 'pre-ready'):
        helpers = runpy.run_path(str(diagnostic.BASE))
        actual = diagnostic.install_worker_overrides(helpers)
        directory = tmp_path / mode
        directory.mkdir()
        args = SimpleNamespace(preready_mode=mode, group_backend='tcpstore', runtime_identity={'branch': 'fixture'},
                               run_directory=str(directory), warmup=10, num_iters=100, perf_tail=50)
        result = {'comparison': {'per_iteration_host_collective': False}, 'mode': mode}
        scope = dict(actual.__globals__, args=args, case=args, world=16, case_m=256,
                     rank=0, case_id=0, mode='normal', result=result)
        # This is the production worker's unconditional overwrite, followed by its case JSON function.
        exec(compile(ast.Module(body=[comparison, save_case], type_ignores=[]), str(diagnostic.BASE), 'exec'), scope)
        scope['save_case']()
        report = {'results': [result], 'config': {'preready_mode': mode}}
        scope['report'] = report
        exec(compile(ast.Module(body=[report_write], type_ignores=[]), str(diagnostic.BASE), 'exec'), scope)
        case = json.loads((directory / 'case_00000/normal/result.json').read_text())
        summary = json.loads((directory / 'summary.json').read_text())
        expected = diagnostic.diagnostic_comparison(args, 16, 256)
        assert case['comparison'] == summary['results'][0]['comparison'] == expected
        assert expected['per_iteration_host_collective'] is True
        assert (expected['warmup'], expected['num_iters'], expected['perf_tail'], expected['exp_prefix_repeats']) == (2, 3, 0, 0)
        assert expected['mode'] == summary['mode'] == mode
        assert expected['product_performance'] is summary['product_performance'] is False
        assert expected['perf_enabled'] is False
        assert (summary['config']['warmup'], summary['config']['num_iters'], summary['config']['perf_tail']) == (2, 3, 0)


def test_session_owned_preready_state_lifecycle(tmp_path):
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    run_cpp(tmp_path, r'''
#include "runtime/preready_state.hpp"
#include <new>
int main() {
    using deepep::PrereadyState;
    auto rejected=[](auto action) {
        bool failed=false;try {action();}catch(const std::runtime_error&) {failed=true;}assert(failed);
    };
    PrereadyState first,second;
    assert(!first.has() && !second.has());
    rejected([&] {first.consume();});
    first.arm(false);assert(first.has() && !second.has());
    rejected([&] {first.arm(true);});
    assert(!first.consume() && !first.has());
    rejected([&] {first.consume();});
    first.arm(true);first.reset();assert(!first.has()); // Session::close uses this reset.
    rejected([&] {first.consume();});
    first.arm(true);assert(first.consume() && !first.has());
    // Recreate an owner at exactly the same address after abandoning an armed round.
    alignas(PrereadyState) unsigned char storage[sizeof(PrereadyState)];
    auto* old=new(storage) PrereadyState;old->arm(true);old->~PrereadyState();
    auto* fresh=new(storage) PrereadyState;
    assert(!fresh->has());rejected([&] {fresh->consume();});
    fresh->arm(false);assert(!fresh->consume());fresh->~PrereadyState();
}
''', compiler_flags=('-I', str(root / 'csrc')))


def test_dispatch_window_waits_for_profiler_and_all_rank_readiness():
    from contextlib import nullcontext
    from tests.elastic import test_ep16_preready_diagnostic as diagnostic
    for sampled in (False, True):
        events = []
        class Profiler:
            def __enter__(self):
                events.append('profiler_enter')
                return self
            def step(self):
                events.append('step')
            def __exit__(self, *unused):
                events.append('profiler_exit')
        class Event:
            def current_stream_wait(self):
                events.append('wait')
        def barrier(args, key):
            assert key == 'ready'
            events.append('all_rank_ready')
        def dispatch():
            events.append('dispatch')
            return (Event(),)
        output, meta = diagnostic.dispatch_window(
            Profiler() if sampled else nullcontext(), dispatch,
            lambda: events.append('sync'), barrier, None, 'ready')
        expected = ['sync', 'all_rank_ready', 'dispatch', 'wait', 'sync']
        assert events == (['profiler_enter'] + expected + ['step', 'profiler_exit'] if sampled else expected)
        assert meta['profiler_active_at_ready_gate'] is sampled
        assert meta['ready_gate_release_monotonic'] >= meta['ready_gate_enter_monotonic']


def test_failed_profiler_ready_gate_never_dispatches():
    from contextlib import nullcontext
    import pytest
    from tests.elastic import test_ep16_preready_diagnostic as diagnostic
    def fail(*unused):
        raise RuntimeError('peer not ready')
    def dispatch():
        pytest.fail('dispatch before all-rank readiness')
    with pytest.raises(RuntimeError, match='peer not ready'):
        diagnostic.dispatch_window(nullcontext(), dispatch, lambda: None, fail, None, 'ready')


def test_single_epoch_uses_actual_standard_measure_clock_path(tmp_path, monkeypatch):
    import runpy
    import sys
    from types import SimpleNamespace
    from tests.elastic import test_ep16_preready_diagnostic as diagnostic
    helpers = runpy.run_path(str(diagnostic.BASE))
    measure = helpers['measure']
    events = []
    class Profiler:
        def __enter__(self):
            events.append('profiler_enter')
            return self
        def step(self):
            events.append('step')
        def __exit__(self, *unused):
            events.append('profiler_exit')
    class Event:
        def current_stream_wait(self):
            events.append('output_wait')
    distributed = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(distributed=distributed,
        npu=SimpleNamespace(synchronize=lambda: events.append('sync'))))
    monkeypatch.setitem(sys.modules, 'torch.distributed', distributed)
    fake_profiler = SimpleNamespace(profile=lambda **kw: Profiler(), schedule=lambda **kw: None,
        tensorboard_trace_handler=lambda directory: None, _ExperimentalConfig=lambda **kw: None,
        AiCMetrics=SimpleNamespace(PipeUtilization=0), ProfilerLevel=SimpleNamespace(Level1=0),
        ExportType=SimpleNamespace(Text=0))
    monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace(profiler=fake_profiler))
    def prepare(buffer, args, operation):
        assert args.warmup == 0 and args.num_iters == 1
        events.append('original_prepare_clock')
        return 'state'
    def enqueue(state, args, iteration):
        assert state == 'state' and iteration == 0
        events.append('original_enqueue_clock')
    def finish(state, args, operation, directory):
        events.append('original_finish_clock')
        return {'accuracy_status': 'reported_only'}
    replacements = dict(completion_boundary=lambda args: None, initial_alignment=lambda *a: None,
        prepare_clock_alignment=prepare, enqueue_clock_alignment=enqueue, finish_clock_alignment=finish,
        host_barrier=lambda *a: events.append('submitted'), agree_check=lambda action, *a: action(),
        kernel_durations=lambda *a: [30.0], host_gather=lambda args, samples, *a: [samples],
        summarize_kernel=lambda *a: {'mean_us': 30.0})
    for name, value in replacements.items():
        monkeypatch.setitem(measure.__globals__, name, value)
    args = SimpleNamespace(clock_align=True, clock_align_mode='stream', warmup=10, num_iters=100,
        perf_tail=50, group_backend='tcpstore', control_group=SimpleNamespace(rank=lambda: 0))
    def dispatch():
        events.append('dispatch')
        return (Event(),)
    output, metadata = diagnostic.measure_prepared_round(None, dispatch, args, tmp_path, helpers)
    assert events.count('dispatch') == 1
    assert events.index('original_prepare_clock') < events.index('original_enqueue_clock') < events.index('dispatch')
    assert events.index('profiler_exit') < events.index('original_finish_clock')
    assert metadata['sampling_path'] == 'test_ep_low_latency.measure'
    assert metadata['clock_alignment']['accuracy_status'] == 'reported_only'
    assert (args.warmup, args.num_iters, args.perf_tail) == (10, 100, 50)


def test_measure_adapter_rejects_second_dispatch_before_consuming_another_epoch():
    import pytest
    from types import SimpleNamespace
    from tests.elastic import test_ep16_preready_diagnostic as diagnostic
    events = []
    class Event:
        def current_stream_wait(self):
            pass
    def dispatch():
        events.append('dispatch')
        return (Event(),)
    def invalid_measure(buffer, invoke, *unused):
        invoke()
        invoke()
    with pytest.raises(RuntimeError, match='more than once'):
        diagnostic.measure_prepared_round(None, dispatch, SimpleNamespace(), None, {'measure': invalid_measure})
    assert events == ['dispatch']
