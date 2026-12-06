"""Synthetic wire-format and actual ReferenceTrace dispatch/save contracts."""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = '_smooth_profile_cpu_utils'
package = ModuleType(PACKAGE)
package.__path__ = [str(ROOT / 'deep_ep/utils')]
sys.modules[PACKAGE] = package

def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + '.' + name, ROOT / 'deep_ep/utils' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

parser = load('ep16_smooth_profile_parse')
trace_module = load('ll_reference_profile')


def fixture(bs=32):
    raw = []
    for core in range(56):
        role = 0 if core < 24 else 1 if core < 40 else 2 if core < 46 else 3
        w = [0]*640
        w[96:103] = [3, core, 16, 56, bs, 1, 1]
        w[104], w[106], w[127] = 1, role, parser.TAG
        if not role:
            chain = list(range(13))+[23,24,25,26]
            segment = bs//24+(core<bs%24)
            stats = {15:1,16:2,17:1,18:1,19:2,25:7200,26:3*8192,27:2*8192,30:segment}
        else:
            chain = [0,1,2]+([13,14] if role != 3 else [])+list(range(15,27))
            stats = {20:2,21:9,22:3,23:1,24:3,28:3*7680,29:3*3588}
        for position, point in enumerate(chain):
            # Deliberately unrelated per-core clock origins: longest LOCAL span
            # belongs to core55, not the numerically largest end timestamp(core0).
            w[point] = (56-core)*100000+position*(core+1)
            w[105] |= 1<<point
        for stat,value in stats.items(): w[32+stat] = value
        raw.append([w[i:i+8] for i in range(0,640,8)])
    return raw


def setword(raw, core, index, value):
    raw[core][index//8][index%8] = value


def test_complete_all_roles_and_local_only_summary():
    report = parser.parse_records(fixture())
    assert report['format'] == parser.FORMAT
    assert [len(report['roles'][r]['cores']) for r in parser.ROLES] == [24,16,6,10]
    assert report['longest_local_core'] == 55
    assert report['global_last_finish'] is None
    row = report['records'][24]
    assert row['durations_ticks']['receive'] == row['durations_ticks']['before_first_ready']+row['durations_ticks']['after_first_ready']
    assert row['durations_us']['receive'] == row['durations_ticks']['receive']/1000
    assert parser.parse_records(fixture(), frequency_hz=None)['records'][0]['durations_us']['local_duration'] is None


def test_empty_first_ready_missing_and_executed_zero():
    raw = fixture(128)
    for core in range(24,56):
        mask = raw[core][105//8][105%8]
        setword(raw,core,105,mask & ~(1<<20));setword(raw,core,20,0)
        for i in range(20,25):setword(raw,core,32+i,0)
        setword(raw,core,60,0);setword(raw,core,61,0)
    setword(raw,0,0,0)
    report = parser.parse_records(raw)
    assert report['records'][0]['points']['Entry'] == 0
    assert report['records'][24]['points']['FirstReady'] is None
    assert report['records'][24]['durations_ticks']['before_first_ready'] is None


@pytest.mark.parametrize('word,value,match', [(127,0,'tag'),(101,4,'schema'),(98,32,'metadata'),(97,2,'metadata'),
    (106,3,'role'),(100,256,'BS'),(104,0,'complete'),(103,1,'reserved'),(639,1,'padding'),
    (63,1,'Reserved'),(105,1<<30,'valid-mask'),(57,0,'SourceInputBytes'),(58,0,'SourceOutputBytes'),
    (59,0,'RelayOutputBytes'),(62,8,'InitSlots'),(48,9,'source calls'),(0,-1,'int64')])
def test_sender_corruptions_reject(word,value,match):
    raw=fixture();setword(raw,0,word,value)
    with pytest.raises(ValueError,match=match):parser.parse_records(raw)


@pytest.mark.parametrize('word,value,match', [(54,2,'ReadyTasks'),(60,0,'row/byte'),(61,0,'row/byte'),
    (52,0,'probe'),(53,17,'probe'),(55,0,'ResidentLoads'),(47,1,'sender statistic')])
def test_receiver_corruptions_reject(word,value,match):
    raw=fixture();setword(raw,24,word,value)
    with pytest.raises(ValueError,match=match):parser.parse_records(raw)


def test_missing_and_reversed_point_identifies_rank_core_point():
    raw=fixture();mask=raw[24][105//8][105%8]
    setword(raw,24,105,mask & ~(1<<20));setword(raw,24,20,0)
    with pytest.raises(ValueError,match='rank=3 core=24: missing point 20 FirstReady'):parser.parse_records(raw)
    raw=fixture();setword(raw,0,7,0)
    with pytest.raises(ValueError,match='nonmonotonic points 6 SourceBegin -> 7 SourceEnd'):parser.parse_records(raw)


@pytest.mark.parametrize('raw', [[],[[0]*640]*56,[[[0]*8]*79]*56])
def test_shape_rejected(raw):
    with pytest.raises(ValueError,match='shape|stride'):parser.parse_records(raw)


def trace(raw):
    result=trace_module.ReferenceTrace.__new__(trace_module.ReferenceTrace)
    result.tensor=SimpleNamespace(cpu=lambda:SimpleNamespace(tolist=lambda:raw))
    result.launches=1;result.operation='dispatch';result.frequency_hz=1_000_000_000
    result.raw=result.report=None
    return result


def test_actual_complete_save_and_failure_raw_before_parse(tmp_path):
    raw=fixture();capture=trace(raw)
    capture.complete(raw_path=tmp_path/'raw.json');capture.save(tmp_path/'report.json', {'case':'cpu'})
    saved=json.loads((tmp_path/'report.json').read_text())
    assert saved['format']==parser.FORMAT and saved['raw']==raw and saved['metadata']=={'case':'cpu'}
    assert json.loads((tmp_path/'raw.json').read_text())['raw']==raw
    setword(raw,25,127,0);capture=trace(raw)
    with pytest.raises(ValueError,match='tag'):capture.complete(raw_path=tmp_path/'bad_raw.json')
    assert capture.raw==raw and capture.report is None
    assert json.loads((tmp_path/'bad_raw.json').read_text())['raw']==raw
    with pytest.raises(RuntimeError):capture.save(tmp_path/'bad_report.json')


def test_legacy_parser_dispatch_and_save_are_unchanged(tmp_path,monkeypatch):
    raw=[[[0]*8 for _ in range(80)] for _ in range(56)]
    calls=[]
    def legacy(value,operation,frequency):
        calls.append((value,operation,frequency));return {'legacy':True}
    monkeypatch.setattr(trace_module,'parse_records',legacy)
    capture=trace(raw);capture.complete();capture.save(tmp_path/'legacy.json')
    assert calls==[(raw,'dispatch',1_000_000_000)]
    saved=json.loads((tmp_path/'legacy.json').read_text())
    assert saved['format']==trace_module.FORMAT and saved['legacy'] and saved['raw']==raw
