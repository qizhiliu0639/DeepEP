"""Offline capture aggregation revalidates the actual raw wire parser."""
import csv
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('smooth_summary_cli', HERE/'summarize_ep16_smooth_profile.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
fixture = runpy.run_path(str(HERE/'test_ep16_smooth_profile_parse.py'))['fixture']


def sample(root, rank=3, iteration=0, bs=32, subdir=None):
    raw=fixture(bs)
    for core in raw: core[96//8][96%8]=rank
    report=cli.parser.parse_records(raw)
    report.update(raw=raw, frequency_hz=1_000_000_000, operation='dispatch',
                  metadata=dict(rank=rank, iteration=iteration, run_id='cpu', case_id=0, route='normal'))
    path=root/(subdir or f'rank_{rank:03d}')/f'sample_{iteration:04d}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report))
    return path


def test_cli_outputs_partial_capture_coverage_and_reparsed_values(tmp_path):
    root=tmp_path/'captures';path=sample(root);sample(root,4,0);sample(root,3,1)
    saved=json.loads(path.read_text());saved['records'][0]['stats']['SourceTokens']=999999
    path.write_text(json.dumps(saved)) # Stored report is never trusted over raw.
    (path.parent/'sample_0000.raw.json').write_text(json.dumps(saved))
    (root/'other.json').write_text(json.dumps({'format':'ll-reference-cycles-v1'}))
    output=tmp_path/'result'
    subprocess.run([sys.executable,str(HERE/'summarize_ep16_smooth_profile.py'),
                    '--root',str(root),'--output-dir',str(output)],check=True)
    result=json.loads((output/'summary.json').read_text())
    assert result['capture_count']==3 and result['core_observations']==168
    assert result['observed_ranks']==[3,4] and result['observed_samples']==[0,1]
    assert result['samples_per_rank']=={'3':[0,1],'4':[0]}
    assert len(result['missing_ranks'])==14
    assert result['roles']['sender']['counters_total']['SourceTokens']==72
    assert result['roles']['receiver_only']['ratios']['QuantTicks_per_output_row']==0
    assert result['longest_local_core_distribution']=={'55':3}
    assert 'global_last_finish' not in json.dumps(result)
    with (output/'cores.csv').open() as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==168 and 'QuantTicks' in rows[0] and 'receive_ticks' in rows[0]
    assert 'SourceReuseTicks covers all sender Acquire' in (output/'summary.md').read_text()
    with pytest.raises(FileExistsError):cli.summarize(root,output)


@pytest.mark.parametrize('failure', ['duplicate','bs','rank','point','sample','missing_raw','run'])
def test_invalid_capture_sets_fail_before_output(tmp_path,failure):
    root=tmp_path/'captures';path=sample(root)
    if failure=='duplicate':sample(root,subdir='copy')
    elif failure=='bs':sample(root,4,bs=64)
    else:
        value=json.loads(path.read_text())
        if failure=='rank':value['metadata']['rank']=5
        if failure=='sample':value['metadata']['iteration']=7
        if failure=='point':value['raw'][0][7//8][7%8]=0
        if failure=='missing_raw':del value['raw']
        if failure=='run':
            path=sample(root,4);value=json.loads(path.read_text());value['metadata']['run_id']='other'
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):cli.summarize(root,tmp_path/'result')
    assert not (tmp_path/'result').exists()


def test_no_frequency_keeps_ticks_and_no_microseconds(tmp_path):
    root=tmp_path/'captures';path=sample(root)
    value=json.loads(path.read_text());value['frequency_hz']=None;path.write_text(json.dumps(value))
    report=cli.summarize(root,tmp_path/'result')
    sender=report['roles']['sender']['spans']
    assert sender['local_duration_ticks']['observations']==24
    assert sender['local_duration_us']=={'observations':0,'mean':None,'max':None}
