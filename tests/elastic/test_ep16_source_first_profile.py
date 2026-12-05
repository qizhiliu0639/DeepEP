"""Source-first诊断CPU契约；不代表CCE或设备验证。
Validate v3 identity, sender ordering, receiver compatibility and publication capacity.
"""
import importlib
from pathlib import Path
import runpy
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = runpy.run_path(str(ROOT / 'tests/elastic/test_ep16_receiver_envelopes.py'))
PARSER = importlib.import_module(BASE['namespace'].__name__ + '.ep16_source_first_parse')


def capture(timed=False, rank=0):
    raw = BASE['raw_capture'](timed)
    for core, slots in enumerate(raw):
        slots[7][7] = PARSER.TIMED_TAG if timed else PARSER.COUNTS_TAG
        slots[50//8][50%8] = rank
        for word in (98,99): slots[word//8][word%8] = 0
        if core == 24+(rank^2):
            slots[98//8][98%8],slots[99//8][99%8] = 1011,1019
        if core in (24+rank,40+rank):
            slots[120//8][120%8] = slots[121//8][121%8] = 0
        if core >= 24:
            continue
        points = dict(source_plan_begin=1020, source_plan_end=1100,
                      first_hop_begin=1110, first_hop_end=1130, direct_begin=1140,
                      direct_end=1160, relay_plan_begin=1170, route_read_begin=1180,
                      route_flag_wait_begin=1190, route_flag_wait_end=1200,
                      route_read_end=1210, relay_plan_end=1240, relay_begin=1250,
                      relay_end=1290, send_drain_begin=1300, send_drain_end=1350)
        names = BASE['BASE']['LEGACY']['PARSER']['POINTS']
        for name, value in points.items():
            w = 96 + names.index(name)
            slots[w//8][w%8] = value
        slots[5][:4] = [1105, 1165, 1220, 1230]
    return raw


@pytest.mark.parametrize('timed', [False, True])
def test_v3_reference_roundtrip_and_legacy_rejection(tmp_path, timed):
    raw = capture(timed)
    result = PARSER.parse_source_first_records(raw, 1e9)
    assert result['production_parent'] == PARSER.PRODUCTION_PARENT
    assert result['schema'] == 3 and result['schedule_first_word'] == 40
    assert [r['total_ticks'] for r in result['records'] if r['stage'] == 'source_issue'] == [60]*24
    assert result['cores'][24]['receiver_counters']['tasks'] == 10
    for parser in (BASE['PARSER'].parse_receiver_envelope_records,
                   BASE['BASE']['PARSER'].parse_receiver_counter_records,
                   BASE['BASE']['LEGACY']['PARSER']['parse_stage_records']):
        with pytest.raises(ValueError):
            parser(raw)
    module = importlib.import_module(BASE['namespace'].__name__ + '.ll_reference_profile')
    class Tensor:
        def cpu(self): return self
        def tolist(self): return raw
    trace = module.ReferenceTrace.__new__(module.ReferenceTrace)
    trace.launches, trace.tensor, trace.frequency_hz, trace.operation = 1, Tensor(), 1e9, 'dispatch'
    trace.complete()
    trace.save(tmp_path / 'profile.json')
    import json
    saved = json.loads((tmp_path / 'profile.json').read_text())
    assert saved['format'] == PARSER.FORMAT and saved['raw'] == raw
    assert saved['production_parent'] == PARSER.PRODUCTION_PARENT


@pytest.mark.parametrize('core,word,value', [(0,40,0), (0,41,1180), (0,42,1190),
    (0,43,1250), (24,40,1), (1,63,PARSER.TIMED_TAG), (0,104,1100)])
def test_reject_missing_mixed_or_old_sender_order(core, word, value):
    raw = capture()
    raw[core][word//8][word%8] = value
    with pytest.raises(ValueError):
        PARSER.parse_source_first_records(raw)


@pytest.mark.parametrize('rank', range(16))
@pytest.mark.parametrize('timed', [False, True])
def test_v3_selfsource_direct_raw_all_ranks(rank, timed):
    result = PARSER.parse_source_first_records(capture(timed, rank))
    for core in (24+rank,40+rank):
        points = result['cores'][core]['points']
        assert points['route_flag_wait_begin'] == points['route_flag_wait_end'] == 0
        assert not any(row['core'] == core and row['stage'] == 'route_flag_wait'
                       for row in result['records'])


@pytest.mark.parametrize('core', [24,40])
@pytest.mark.parametrize('words', [(120,), (121,), (120,121)])
def test_v3_selfsource_rejects_invented_wait(core, words):
    raw = capture()
    for word in words: raw[core][word//8][word%8] = 1030 if word == 120 else 1050
    with pytest.raises(ValueError, match=f'Unexpected selfsource wait rank=0 core={core}: route_flag_wait'):
        PARSER.parse_source_first_records(raw)


def test_v3_all_other_cores_still_require_each_wait_point():
    for core in range(56):
        if core in (24,40): continue
        for words in ((120,), (121,), (120,121)):
            raw = capture()
            for word in words: raw[core][word//8][word%8] = 0
            with pytest.raises(ValueError) as error:
                PARSER.parse_source_first_records(raw)
            text = str(error.value)
            assert f'rank=0 core={core}' in text
            assert all('route_flag_wait_'+('begin' if word == 120 else 'end') in text for word in words)


@pytest.mark.parametrize('version', ['P0','v1','v2_counts','v2_timed'])
def test_legacy_selfsource_wait_contract_remains_strict(version):
    if version == 'P0':
        raw = BASE['BASE']['LEGACY']['capture']()
        parser = BASE['BASE']['LEGACY']['PARSER']['parse_stage_records']
    elif version == 'v1':
        raw = BASE['BASE']['capture']()
        parser = BASE['BASE']['PARSER'].parse_receiver_counter_records
    else:
        raw = BASE['raw_capture'](version == 'v2_timed')
        parser = BASE['PARSER'].parse_receiver_envelope_records
    # This was legal absence only in production586/v3, not the historical P2a protocols.
    for core in (24,40):
        raw[core][120//8][120%8] = raw[core][121//8][121%8] = 0
    with pytest.raises(ValueError, match='Missing required EP16 stage point rank=0 core=24: route_flag_wait_begin, route_flag_wait_end'):
        parser(raw)
