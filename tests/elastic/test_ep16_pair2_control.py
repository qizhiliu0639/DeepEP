"""Actual C publishers/receiver under both control optimizations and delayed DMA.

Extends the qualified fixture's SDK model; cannot establish CANN visibility.
"""
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('mask',range(4))
def test_bulk_control_actual_sender_all_bs_empty_rows(tmp_path,mask):
    source=(ROOT/'tests/elastic/test_ep16_pair2_kernel_sender.py').read_text()
    source=source.replace("[compiler,'-std=c++17'", "[compiler,'-DDEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK="+str(mask)+"','-std=c++17'")
    namespace={'__file__':str(ROOT/'tests/elastic/test_ep16_pair2_kernel_sender.py')}
    exec(compile(source,'bulk_control_fixture','exec'),namespace)
    namespace['test_production_pair2_strict_sender_roles_chunks_and_targets'](tmp_path)

@pytest.mark.parametrize('mask',range(4))
def test_cached_control_while_member_late_and_no_owner(tmp_path,mask):
    source=(ROOT/'tests/elastic/test_ep16_pair2_kernel_receiver.py').read_text()
    source=source.replace('inline unsigned contiguousReads=0;','inline unsigned contiguousReads=0,bodyReads=0,weightReads=0;inline uint64_t weightAddress=0;')
    source=source.replace('inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){', 'inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){if(n==480)++bodyReads;if(a==weightAddress&&n==32)++weightReads;')
    source=source.replace('if(p.n==120 && afterFlagRead)', 'if(p.len==1 && p.src==15 && afterFlagRead)')
    source=source.replace(' r.PartialStage((index*bs+token)%28);r.Finish();', r'''
 // One member flag is late. First sample snapshots zero, then delivery occurs;
 // a second probe is necessary, and the cached ready control must not reload.
 const unsigned lateK=scenario==2?7U:2U;
 float empty=0,full=1;
 auto late=gm.data()+bank.Member(source,token,lateK)+14*512+480+7*4;
 std::memcpy(late,&empty,4);
 unsigned flagProbes=0;
 AscendC::afterFlagRead=[&](uint8_t*){++flagProbes;std::memcpy(late,&full,4);};
 bodyReads=weightReads=0;
 weightAddress=uint64_t(gm.data())+bank.Control(source,token)+plan::ControlLayout::Weight(token);
 auto ordinal=(index*bs+token)%28;
 r.PartialStage(ordinal);r.Finish();AscendC::afterFlagRead={};
 assert(flagProbes>=2);
 unsigned taskCount=(6*bs+27-ordinal)/28;
 assert(kCacheControl?bodyReads==taskCount:bodyReads>taskCount);
 assert(weightReads==(kCacheControl||scenario==2?0U:1U));
''')
    source=source.replace("[c,'-std=c++17'", "[c,'-DDEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK="+str(mask)+"','-std=c++17'")
    namespace={'__file__':str(ROOT/'tests/elastic/test_ep16_pair2_kernel_receiver.py')}
    exec(compile(source,'cached_control_fixture','exec'),namespace)
    namespace['test_pair2_control_discovery_without_local_owner_and_forward'](tmp_path)

@pytest.mark.parametrize('role',['sender','receiver'])
def test_profile_on_optimized_control_mask3(tmp_path,role):
    source=(ROOT/'tests/elastic/test_ep16_pair2_strict_profile.py').read_text()
    source=source.replace("'-DDEEPEP_UBX_EP16_PAIR2_STRICT_PROFILE=1','-std=c++17'", "'-DDEEPEP_UBX_EP16_PAIR2_STRICT_PROFILE=1','-DDEEPEP_UBX_EP16_PAIR2_STRICT_CONTROL_MASK=3','-std=c++17'")
    namespace={'__file__':str(ROOT/'tests/elastic/test_ep16_pair2_strict_profile.py')}
    exec(compile(source,'optimized_profile_fixture','exec'),namespace)
    name='test_actual_profiled_sender_and_zero_row_control_publishers' if role=='sender' else 'test_actual_profiled_receiver_matches_plain_fixture'
    namespace[name](tmp_path)
