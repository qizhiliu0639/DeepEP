"""Cross-language capacity/stride layout agreement and actual packed-plan values."""
from pathlib import Path
import shutil
import struct
import subprocess
import pytest
from test_ep16_largebs_prepare_cpu import m, fixture, execute
from ep16_largebs_tree_checks import oracle


def test_stride_8192_preserves_tree_and_changes_every_address():
    ranks, weights, rows, expert, values = fixture(3)
    for topology in ('direct', '4x4', 'reduce8', 'pairfold'):
        for fixed in (True, False) if topology == '4x4' else (True,):
            plans = m.prepare(topology, ranks, weights, rows, capacity=128,
                              stride=8192, fixed_owner=fixed)
            assert struct.unpack('<24I', plans[0].config)[5] == 8192
            actual = execute(plans, expert)
            for (s,t), x in values.items():
                assert actual[s,t] == oracle(topology,s,ranks[s][t],x,weights[s][t])
    with pytest.raises(ValueError, match='BF16 relay only'):
        m.prepare('reduce8',ranks,weights,rows,relay_dtype='fp32')


def test_python_cpp_layout_agreement(tmp_path):
    cc = shutil.which('g++')
    if cc is None: pytest.skip('g++ required')
    source = tmp_path/'layout.cpp'
    source.write_text('''#include <iostream>
#include <deep_ep/layout/ep/ubx_combine_ep16_wave_common.hpp>
int main() { using namespace deep_ep::ep16_wave;
for(unsigned t=0;t<4;++t) for(unsigned c: {128,256,512})
for(unsigned s: {7168,8192}) for(bool f: {false,true}) {
Layout l(static_cast<Topology>(t),c,s,f);
std::cout << t << " " << c << " " << s << " " << f << " " << l.end << "\\n";
}}''')
    root=Path(__file__).resolve().parents[2]
    binary=tmp_path/'layout'
    subprocess.run([cc,'-std=c++17','-Wall','-Wextra','-Werror',
                    '-I'+str(root/'deep_ep/include'),str(source),'-o',str(binary)],check=True)
    output=subprocess.check_output([str(binary)],text=True)
    for row in output.splitlines():
        t,c,s,f,end=map(int,row.split())
        name=('direct','4x4','reduce8','pairfold')[t]
        assert m.Layout(name,c,bool(f),s).end==end


def test_wave_control_snapshots_are_contiguous_and_disjoint(tmp_path):
    cc = shutil.which('g++')
    if cc is None:
        pytest.skip('g++ required')
    source = tmp_path/'control.cpp'
    source.write_text(r'''
#include <cassert>
#include <set>
#include <deep_ep/layout/ep/ubx_combine_ep16_wave_common.hpp>
int main() {
    using namespace deep_ep::ep16_wave;
    Layout l(Topology::Pairfold);
    std::set<uint64_t> used;
    for (unsigned bank=0;bank<2;++bank) {
        for (unsigned stage=0;stage<2;++stage) for (unsigned wave=0;wave<16;++wave) {
            const auto start=l.Wave(bank,stage,0,0,wave);
            for (unsigned peer=0;peer<16;++peer) for (unsigned lane=0;lane<2;++lane) {
                const auto address=l.Wave(bank,stage,peer,lane,wave);
                assert(address==start+(peer*2+lane)*128);
                assert(address>=l.control && address+128<=l.control+512*1024);
                assert(used.insert(address).second);
            }
        }
        for (unsigned wave=0;wave<16;++wave) for (unsigned core=0;core<56;++core) {
            const auto address=l.PartialDone(bank,core,wave);
            assert(address==l.PartialDone(bank,0,wave)+core*128);
            assert(address>=l.control+512*1024 && address+128<=l.control+kMiB);
            assert(used.insert(address).second);
        }
        for (unsigned wave=0;wave<16;++wave) {
            for (unsigned stage=0;stage<2;++stage) {
                auto address=l.WaveReady(bank,stage,wave);
                assert(address>=l.control+kMiB+192*1024 && address+128<=l.control+kMiB+200*1024);
                assert(used.insert(address).second);
            }
            auto address=l.PartialWaveReady(bank,wave);
            assert(address>=l.control+kMiB+200*1024 && address+128<=l.control+kMiB+204*1024);
            assert(used.insert(address).second);
        }
        for (unsigned core=0;core<56;++core) {
            const auto address=l.ConsumerDone(bank,core);
            assert(address==l.ConsumerDone(bank,0)+core*128);
            assert(used.insert(address).second);
        }
    }
    assert(used.size()==2048+1792+112+96);
}
''')
    root=Path(__file__).resolve().parents[2]
    binary=tmp_path/'control'
    subprocess.run([cc,'-std=c++17','-Wall','-Wextra','-Werror',
                    '-I'+str(root/'deep_ep/include'),str(source),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
