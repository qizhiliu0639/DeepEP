"""Compile real role/partition helpers; preserve baseline and opt-in coverage."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ClosUrmaRoles(unittest.TestCase):
    def test_owner_compute_partition_and_ub_budget(self):
        source = r'''
#include <cassert>
#include <set>
#include "ubx/kernels/combine_return_schedule.h"
#include "ubx/kernels/ep_memory_server_dedup_combine_config.h"
int main() {
 using namespace UbxCombine;
 static_assert(CombineFmCores(28)==21);
 static_assert(EpCombineRecvCoreCount(56)==28);
 std::set<unsigned> baseline,experiment;
 unsigned ownerCount=0;
 for(unsigned core=0;core<56;++core) {
  if(core>=21)baseline.insert(CombineLocalFinalIndex(core,28,28));
  if(CombineClosUrmaOwner(core)) {
   ++ownerCount;
   if(core<21||core>=27)return 1;
  } else if(core>=27)experiment.insert(CombineClosUrmaFinalIndex(core));
 }
 if(ownerCount!=6||baseline.size()!=35||*baseline.begin()!=0||*baseline.rbegin()!=34)return 2;
 if(experiment.size()!=29||*experiment.begin()!=0||*experiment.rbegin()!=28)return 3;
 // Both participant counts must own every token exactly once. The production
 // contiguous sender-slice helper is also the M5 begin/count partition rule.
 for(unsigned bs:{256U,512U})for(unsigned participants:{29U,35U}) {
  std::set<unsigned> tokens;
  for(unsigned index=0;index<participants;++index) {
   const auto span=EpCombineSenderRows(bs,index,participants);
   if(span.count>EpCombineM5TokenCount(bs,28))return 4;
   for(unsigned token=span.start;token<span.start+span.count;++token)
    if(token>=bs||!tokens.insert(token).second)return 5;
  }
  if(tokens.size()!=bs)return 6;
 }
 // FM remains 21-way, and the sole new DIRECT producer must cover a whole
 // arbitrary selected list, including empty and non-divisible lists.
 for(unsigned rows=0;rows<5000;++rows) {
  unsigned covered=0;
  for(unsigned core=0;core<21;++core) {
   const auto span=EpCombineSenderRows(rows,core,21);
   if(span.start!=covered)return 7;
   covered+=span.count;
  }
  if(covered!=rows)return 8;
  const auto direct=EpCombineSenderRows(rows,0,1);
  if(direct.start||direct.count!=rows)return 9;
 }
 // Reserving persistent transport scratch must leave a real admitted M4/M5
 // layout for the admitted BS512 metadata and 4096-row case.
 for(unsigned rows:{0U,256U,4096U})for(unsigned bs:{256U,512U}) {
  const auto plan=PlanKernelRows<true,true,240*1024-512>(rows,bs,3584,8,28);
  if((rows&&!plan.rows)||!plan.lanes||!plan.receive.inputLanes||!plan.receive.outputLanes||
     plan.receive.totalBytes>240*1024-512)return 10;
 }
 // WholeTable never admits the theoretical 65536-row route, even in the
 // original baseline. Keep that unsupported bound a visible rejection.
 const auto rejected=PlanKernelRows<true,true,240*1024-512>(65536,512,3584,8,28);
 const auto baselineRejected=PlanKernelRows<true,true,240*1024>(65536,512,3584,8,28);
 if(rejected.rows||baselineRejected.rows)return 11;
 return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'roles.cpp').write_text(source)
            subprocess.run([
                'c++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                '-I' + str(ROOT / 'csrc'), '-I' + str(ROOT / 'deep_ep/include'),
                str(tmp / 'roles.cpp'), '-o', str(tmp / 'roles'),
            ], check=True)
            subprocess.run([str(tmp / 'roles')], check=True)


if __name__ == '__main__':
    unittest.main()
