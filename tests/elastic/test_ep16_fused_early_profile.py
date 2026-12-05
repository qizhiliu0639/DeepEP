"""Counts-only 3bcc records and raw persistence; host models do not prove device timing."""
import importlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = runpy.run_path(str(ROOT / 'tests/elastic/test_ep16_source_first_profile.py'))
PARSER = importlib.import_module(BASE['BASE']['namespace'].__name__ + '.ep16_fused_early_parse')
PROFILE = importlib.import_module(BASE['BASE']['namespace'].__name__ + '.ll_reference_profile')
POINTS = BASE['BASE']['BASE']['LEGACY']['PARSER']['POINTS']


def capture(path=2, rank=0):
    raw = BASE['capture'](rank=rank)
    for core, slots in enumerate(raw):
        slots[7][7] = PARSER.COUNTS_TAG
        if core >= 24:
            continue
        points = dict(first_hop_begin=0, first_hop_end=0, direct_begin=0, direct_end=0)
        if path == 2:
            points.update(route_read_begin=1140, route_read_end=1150, relay_plan_begin=1160,
                          relay_plan_end=1190, route_flag_wait_begin=0, route_flag_wait_end=0)
            schedule = [1105, 1200, 1170, 1180, 1120, 1130, 2]
        else:
            schedule = [1105, 1165, 1220, 1230, 1120 if path else 0, 1130 if path else 0, path]
        for name, value in points.items():
            w = 96 + POINTS.index(name)
            slots[w//8][w%8] = value
        slots[5][:7] = schedule
    return raw


@pytest.mark.parametrize('rank', range(16))
@pytest.mark.parametrize('path', [0, 1, 2])
def test_v4_paths_self_source_and_counts(rank, path):
    result = PARSER.parse_fused_early_records(capture(path, rank), 1e9)
    assert result['format'] == PARSER.FORMAT
    assert result['production_parent'] == PARSER.PRODUCTION_PARENT
    assert result['envelope_mode'] == 'counts'
    assert all(c['relay_probe_result'] == path for c in result['cores'][:24])
    for c in result['cores'][24:]:
        assert c['points']['route_flag_wait_begin'] == (0 if c['core'] in (24+rank,40+rank) else 1030)
    assert not any(r['stage'] in ('first_hop_issue', 'direct_issue') for r in result['records'])
    with pytest.raises(ValueError):
        BASE['PARSER'].parse_source_first_records(capture(path, rank))


@pytest.mark.parametrize('path,word,value', [(2,40,0),(2,42,1135),(2,44,0),(2,46,0),
    (2,120,1141),(1,120,0),(0,44,1120),(1,46,3),(2,122,1110),(2,24,1)])
def test_missing_and_illegal_schedule(path, word, value):
    raw = capture(path)
    raw[0][word//8][word%8] = value
    with pytest.raises(ValueError):
        PARSER.parse_fused_early_records(raw)


def test_missing_point_identifies_rank_core_and_point():
    raw = capture(rank=9)
    raw[3][5][0] = 0
    with pytest.raises(ValueError, match='rank=9 core=3: missing point source_issue_begin'):
        PARSER.parse_fused_early_records(raw)
    raw = capture(rank=9)
    raw[30][15][0] = 0
    with pytest.raises(ValueError, match='rank=9 core=30.*route_flag_wait_begin'):
        PARSER.parse_fused_early_records(raw)


def make_trace(raw):
    class Tensor:
        def cpu(self): return self
        def tolist(self): return raw
    trace = PROFILE.ReferenceTrace.__new__(PROFILE.ReferenceTrace)
    trace.launches, trace.tensor, trace.frequency_hz, trace.operation = 1, Tensor(), 1e9, 'dispatch'
    trace.raw = trace.report = None
    return trace


def test_raw_persisted_before_failure_and_legacy_complete_save(tmp_path):
    broken = capture()
    broken[0][5][0] = 0
    trace = make_trace(broken)
    path = tmp_path / 'failed.raw.json'
    with pytest.raises(ValueError, match='source_issue_begin'):
        trace.complete(raw_path=path, metadata={'round': 2})
    saved = json.loads(path.read_text())
    assert saved['raw'] == broken and saved['metadata'] == {'round': 2}
    assert trace.report is None
    # Preserve one capture's raw if a caller accidentally reuses its output path.
    with pytest.raises(FileExistsError):
        trace.save_raw(path)
    trace = make_trace(capture())
    trace.complete(raw_path=tmp_path / 'valid.raw.json')
    trace.save(tmp_path / 'valid.report.json')
    assert json.loads((tmp_path / 'valid.report.json').read_text())['format'] == PARSER.FORMAT
    for legacy in (BASE['capture'](), BASE['BASE']['raw_capture'](False)):
        trace = make_trace(legacy)
        trace.complete()  # Previous complete()/save() signatures remain valid.
        assert trace.report['schema'] in (2,3)


def test_real_stage_recorder_counts_have_no_per_call_clock_and_finish_bound(tmp_path):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('Requires C++17 compiler')
    stub = tmp_path / 'deep_ep/common/compiled.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text('''#pragma once
#include <cstdint>
#include <cassert>
#define __aicore__
#define __gm__
namespace AscendC {
 enum class MemDsbT{DDR};inline unsigned GetBlockIdx(){return 0;}
 inline unsigned GetBlockNum(){return 56;}inline uint64_t clock=100;
 inline uint64_t GetSystemCycle(){return ++clock;}
 template<MemDsbT>void DataSyncBarrier(){}
}
inline unsigned lastByte=0;
inline void dcci_cachelines(uint8_t*,unsigned last){lastByte=last;}
''')
    source = tmp_path / 'schedule.cpp'
    source.write_text('''#define DEEPEP_LL_REFERENCE_PROFILE
#include <deep_ep/impls/ep/ubx_ep16/stage_profile.hpp>
int main(){
 namespace u=deep_ep::ubx_ep16;
 uint64_t words[640],ticks[32]{},traffic[4]{},schedule[7]{};
 for(auto& w:words)w=0xabc;
 profile::DeviceProfile sink;sink.Init(reinterpret_cast<uint8_t*>(words));
 u::ReceiverCounters counts;u::ReceiverEnvelopes env;
 u::StageTrace trace{&sink,ticks,traffic,true,&counts,&env,schedule};
 const auto before=AscendC::clock;
 trace.Mark(u::profile::FusedSourceIssueBegin);trace.Mark(u::profile::FusedSourceIssueEnd);
 trace.Mark(u::profile::FusedRelayComputeBegin);trace.Mark(u::profile::FusedRelayComputeEnd);
 trace.Mark(u::profile::RelayProbeBegin);trace.Mark(u::profile::RelayProbeEnd);
 trace.Mark(u::profile::RelayProbeHit);
 assert(AscendC::clock==before+6 && schedule[6]==2);
 for(unsigned i=0;i<6;++i)assert(schedule[i]==before+i+1);
 trace.Export();sink.Finish(0,16,32);
 for(unsigned i=0;i<7;++i)assert(words[40+i]==schedule[i]);
 assert(words[63]==0x45503136524334ULL);
 assert(lastByte==1023 && words[128]==0xabc && words[639]==0xabc);
 trace.sender=false;auto calls=AscendC::clock;
 for(unsigned i=0;i<100;++i){
   trace.ReceiverAcquire(i>=8,0);trace.ReceiverWaitLoad(0);trace.ReceiverSubmit(0);
   trace.ReceiverFlag(8,0);trace.ReceiverLoad();trace.ReceiverOutput(1);
   trace.Mark(u::profile::P0ReceiverScan,8,3);trace.Mark(u::profile::P0ReceiverPass);
 }
 assert(AscendC::clock==calls && env.values[u::ReAcquireCalls]==100);
 for(unsigned i:{u::RePreFlagTicks,u::RePostFlagTicks,u::ReAcquireTicks,
     u::ReAcquirePendingTicks,u::ReAcquireEmptyTicks,u::ReWaitLoadTicks,u::ReOutputTicks})
     assert(env.values[i]==0);
}
'''.replace('#include <deep_ep/impls', '#include <initializer_list>\n#include <deep_ep/impls'))
    binary = tmp_path / 'schedule'
    command = [compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(tmp_path),
               '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)]
    subprocess.run(command, check=True)
    subprocess.run([str(binary)], check=True)
    rejected = subprocess.run(command + ['-DDEEPEP_EP16_RECEIVER_TIMED=1'], capture_output=True, text=True)
    assert rejected.returncode and 'counts only' in rejected.stderr


def test_receiver_partition_is_nonoverlapping_and_pre_join():
    raw = capture()
    result = PARSER.parse_fused_early_records(raw)
    core = result['cores'][25]
    part = core['receiver_partition']
    assert part['route_wait_inside_planning'] is False
    assert part['ticks']['route_flag_wait'] == 20
    assert part['ticks']['receiver_planning'] == 299
    assert part['ticks']['pre_first_ready'] == 19
    assert part['ticks']['post_first_ready'] == 280
    assert sum(part['ticks'].values()) == part['denominator_ticks'] == 900
    assert core['business_elapsed_ticks'] == 750 and core['business_end_point'] == 'receive_drain_end'
    assert result['global_last_finish'] is None
    # Empty receiver: first-ready absent, never invented as zero-duration work.
    slots = raw[25]
    slots[113//8][113%8] = 0
    for word in range(8,40): slots[word//8][word%8] = 0
    empty = PARSER.parse_fused_early_records(raw)['cores'][25]['receiver_partition']
    assert empty['ticks']['pre_first_ready'] is None and empty['ticks']['post_first_ready'] is None
    assert empty['ticks']['empty_receive'] == 299
    # Reject a wait wrongly moved into planning instead of silently subtracting it.
    raw = capture()
    raw[25][120//8][120%8], raw[25][121//8][121%8] = 1150,1160
    with pytest.raises(ValueError, match='rank=0 core=25: route_flag_wait'):
        PARSER.parse_fused_early_records(raw)
