"""Execute the candidate's role/partition policy; no device scheduling claim."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_compact_core_split(tmp_path):
    source = tmp_path / 'split.cpp'
    source.write_text(r'''
#include <cassert>
#include <array>
#include <algorithm>
#define __aicore__
#include <deep_ep/impls/ep/ubx_ep16/smooth_core_split.h>
using Split=deep_ep::ubx_ep16::smooth::CompactCoreSplit;
int main() {
    static_assert(Split::senders==16 && Split::receivers==40 && Split::cores==56);
    assert(Split::metadataCore==16);
    std::array<unsigned,16> producers{};
    std::array<unsigned,6> relays{};
    unsigned senderCount=0,receiverCount=0,metadataCount=0;
    for(unsigned c=0;c<56;++c) {
        senderCount+=Split::IsSender(c);receiverCount+=!Split::IsSender(c);
        metadataCount+=c==Split::metadataCore;
        assert(!(Split::ProducesCounts(c)&&Split::RelaysCounts(c)));
        if(Split::ProducesCounts(c)) {
            assert(!Split::IsSender(c));
            unsigned role=Split::CountRole(c);assert(role>=24 && role<40);
            ++producers[role-24];
        }
        if(Split::RelaysCounts(c)) {
            assert(!Split::IsSender(c));
            unsigned role=Split::CountRole(c);assert(role>=40 && role<46);
            ++relays[role-40];
        }
        assert(Split::ProducesCounts(c)==(c>=16&&c<32));
        assert(Split::RelaysCounts(c)==(c>=32&&c<38));
    }
    assert(senderCount==16&&receiverCount==40&&metadataCount==1);
    for(auto n:producers)assert(n==1);
    for(auto n:relays)assert(n==1);
    for(unsigned bs:{32U,64U,128U}) {
        std::array<unsigned,128> tokens{};unsigned end=0;
        for(unsigned c=0;c<16;++c) {
            auto s=Split::TokenSegment(bs,c);assert(s.first==end&&s.count==bs/16);
            assert(s.count<=8);end=s.first+s.count;
            for(unsigned t=s.first;t<end;++t){assert(t<bs);++tokens[t];}
        }
        assert(end==bs);for(unsigned t=0;t<bs;++t)assert(tokens[t]==1);
    }
    // Includes no rows, short/partial core occupancy, and the BS128 full
    // 16*128*8 hotspot. Contiguous intervals prove exact coverage without
    // depending on any expert distribution or metadata contents.
    for(unsigned total=0;total<=16384;++total) {
        unsigned next=0,minTasks=16384,maxTasks=0,nonempty=0;
        for(unsigned c=16;c<56;++c) {
            auto r=Split::ReceiverRange(total,c);
            assert(r.begin==next&&r.begin+r.tasks<=total&&r.tasks<=512);
            next+=r.tasks;minTasks=std::min(minTasks,r.tasks);
            maxTasks=std::max(maxTasks,r.tasks);nonempty+=r.tasks!=0;
        }
        assert(next==total&&maxTasks-minTasks<=1);
        assert(nonempty==std::min(total,40U));
        if(total==16384)assert(minTasks==409&&maxTasks==410);
    }
}
''')
    binary = tmp_path / 'split'
    subprocess.run(['c++', '-std=c++17', '-O2', '-I', str(ROOT / 'deep_ep/include'),
                    str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
