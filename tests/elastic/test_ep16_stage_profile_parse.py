"""CPU contracts for the diagnostic EP16 record and actual boundary recorder."""
from pathlib import Path
import runpy
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
PARSER = runpy.run_path(str(ROOT / 'deep_ep/utils/ep16_stage_profile_parse.py'))


def capture():
    raw = []
    for core in range(56):
        w = [0] * 640
        w[0:3] = [900, 910, 920]
        w[4:8] = [2, 64, 3, 128]
        w[50:57] = [0, core, 16, 56, 32, 4, 1]
        w[57] = 2000
        w[59:64] = [0x4C4C4350, 1, 1, 0, PARSER['TAG']]
        t = [0] * 32
        for i, value in {0:1000, 1:1010, 4:1020, 5:1100, 21:1800,
                         22:1850, 23:1900, 24:1030, 25:1050}.items():
            t[i] = value
        if core < 24:
            for i, value in {6:1101, 7:1111, 8:1112, 9:1190, 10:1301, 11:1350,
                             26:1200, 27:1220, 28:1230, 29:1250, 30:1260, 31:1300}.items():
                t[i] = value
        else:
            for i, value in {12:1101, 13:1400, 16:1401, 17:1420, 18:1700,
                             19:1701, 20:1750}.items():
                t[i] = value
        if core == 26:
            t[2:4] = [1011, 1019]
        if core == 40:
            t[14:16] = [1200, 1300]
        w[96:128] = t
        raw.append([w[i:i+8] for i in range(0, 640, 8)])
    return raw


def test_real_ep16_roles_and_same_core_conversion():
    raw = capture()
    result = PARSER['parse_stage_records'](raw, 1_000_000_000)
    assert PARSER['is_stage_capture'](raw)
    assert len(PARSER['POINTS']) == 32
    assert [c['role'] for c in result['cores']].count('sender') == 24
    ll = [r for r in result['records'] if r['stage'] == 'LL_counts_conversion_and_writeback']
    assert len(ll) == 1 and ll[0]['core'] == 40 and ll[0]['total_ticks'] == 100
    assert ll[0]['assumed_us'] == .1
    assert result['cores'][40]['traffic']['mte2_requested_bytes'] == 64


@pytest.mark.parametrize('word,value', [(63,0), (111,0), (111,1199), (51,39)])
def test_reject_incomplete_or_wrong_core_record(word, value):
    raw = capture()
    raw[40][word // 8][word % 8] = value
    with pytest.raises(ValueError):
        PARSER['parse_stage_records'](raw)


def test_boundary_recorder_exports_only_at_finish_and_shares_state(tmp_path):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('Requires a C++17 compiler')
    stub = tmp_path / 'deep_ep/comm/device_profile.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text('''#pragma once
namespace profile { struct DeviceProfile {
 bool enabled=true; unsigned calls=0,writes=0; uint64_t words[128]{};
 bool Enabled() const { return enabled; }
 uint64_t Clock() { return ++calls; }
 void Detail(unsigned i,uint64_t value) { assert(i<128);words[i]=value;++writes; }
}; }
''')
    source = tmp_path / 'trace.cpp'
    source.write_text('''#include <cstdint>
#include <cassert>
#define __aicore__
#define DEEPEP_LL_REFERENCE_PROFILE
#include <deep_ep/impls/ep/ubx_ep16/stage_profile.hpp>
int main() {
 namespace u=deep_ep::ubx_ep16;
 profile::DeviceProfile sink;uint64_t ticks[32]{},traffic[4]{};
 u::StageTrace trace{&sink,ticks,traffic,false};
 trace.Mark(u::profile::P0RunBegin);
 auto copy=trace;copy.Mark(u::profile::P0LlCountsBegin);
 copy.Mark(u::profile::P0LlCountsEnd);
 trace.Mark(u::profile::ReceiverFirstDataReady);
 trace.Mark(u::profile::ReceiverFirstDataReady);
 auto calls=sink.calls;
 for(unsigned i=0;i<100;++i) trace.Mark(u::profile::LocalIssueBegin,i);
 assert(sink.calls==calls && sink.writes==0 && ticks[14] && ticks[15]>ticks[14]);
 trace.Traffic(0U,480U);copy.Traffic(0U,32U);trace.Traffic(1U,4096U);
 trace.Export();assert(sink.words[4]==2 && sink.words[5]==512 && sink.words[6]==1 && sink.words[7]==4096);
 assert(sink.writes==53 && sink.words[63]==u::kReceiverCountersTag);
 assert(sink.words[110]==ticks[14] && sink.words[127]==ticks[31]);
 sink.enabled=false;trace.Mark(u::profile::P0RunEnd);trace.Export();
 assert(sink.calls==calls && sink.writes==53);
}
''')
    binary = tmp_path / 'trace'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-I', str(tmp_path), '-I', str(ROOT / 'deep_ep/include'),
                    str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize('core,missing', [(26,True),(0,False)])
def test_route_publication_must_match_owning_core(core, missing):
    raw = capture()
    for word, value in [(98,0 if missing else 1011), (99,0 if missing else 1019)]:
        raw[core][word // 8][word % 8] = value
    with pytest.raises(ValueError):
        PARSER['parse_stage_records'](raw)
