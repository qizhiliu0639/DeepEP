"""Compile the real PUT1 and Clos layouts and verify disjoint bank reservations."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]

class ClosUrmaLayout(unittest.TestCase):
    def test_production_bounds_and_slot_uniqueness(self):
        source=r'''
#include <set>
#include "ubx/kernels/combine_clos_urma_layout.h"
#include "deep_ep/layout/ep/token.hpp"
namespace c=UbxCombine::ClosUrma;
static_assert(c::Slot(15,511,7)==65535);
static_assert(c::kPacketBytes==15*512&&c::kPayloadWriteBytes==7648);
static_assert(c::kEnd<(4ULL<<30)-(4ULL<<20));
static_assert(c::Epoch(0)==c::Epoch(0));
int main(){
 for(auto mode:{deep_ep::EpServerDedupInputMode::Plain16,deep_ep::EpServerDedupInputMode::SmoothInt8,deep_ep::EpServerDedupInputMode::PrequantizedFp8Packs})
  for(unsigned bs:{128,256,512}){
   const auto d=deep_ep::DispatchServerDedupDataLayout(bs,3584,8,384,mode);
   const uint64_t combineEnd=(2ULL<<20)+17ULL*bs*8*7680;
   if(!c::FitsLegacy(d.requiredBytes,combineEnd))return 1;
   if(mode==deep_ep::EpServerDedupInputMode::Plain16&&bs==512&&d.requiredBytes!=1808ULL*c::kMiB)return 2;
  }
 if(c::FitsLegacy(c::kStageBegin+1,0)||c::FitsLegacy(0,c::kStageBegin+1))return 3;
 std::set<uint32_t> slots;
 for(unsigned peer=0;peer<16;++peer)for(unsigned token=0;token<512;++token)for(unsigned k=0;k<8;++k){
  auto slot=c::Slot(peer,token,k);if(!slots.insert(slot).second)return 4;
  for(unsigned bank=0;bank<2;++bank){
   auto s=c::Stage(bank,slot),d=c::DescriptorOffset(bank,slot),w=c::Window(bank);
   if(s<w+c::kStageBegin||s+c::kPacketBytes>w+c::kDescriptorBegin||d+32>w+c::kQueueBegin)return 5;
  }
 }
 if(slots.size()!=65536||c::ValidSlot(16,0,0)||c::ValidSlot(0,512,0)||c::ValidSlot(0,0,8))return 6;
 for(unsigned bank=0;bank<2;++bank)for(unsigned core=0;core<56;++core){
  if(c::Queue(bank,core,65535)+4>c::Window(bank)+c::kControlBegin)return 7;
  if(c::Count(bank,core)%128||c::ProducerDone(bank,core)%128||c::ConsumerDone(bank,core)%128)return 8;
 }
 if(c::ReuseThreshold(1)||c::ReuseThreshold(2)||c::ReuseThreshold(7)!=5)return 9;
 if(c::Credit(15,1)+32>c::kEnd||c::Epoch(55)+32>c::kEpochSourceBegin)return 10;
 return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);(tmp/'test.cpp').write_text(source)
            subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-I'+str(ROOT/'csrc'),'-I'+str(ROOT/'deep_ep/include'),str(tmp/'test.cpp'),'-o',str(tmp/'test')],check=True)
            subprocess.run([str(tmp/'test')],check=True)

if __name__=='__main__':unittest.main()
