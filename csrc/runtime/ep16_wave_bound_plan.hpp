#pragma once
#include <array>
#include "ep16_wave_plan_validation.hpp"

namespace deepep::wave_host {
struct BoundBanks {
 w::Config config;
 std::vector<w::Send> sends;
 std::vector<w::Task> tasks;
};
// Called after Validate; offsets are in exactly one immutable bank-0 region.
inline uint64_t BankOffset(const w::Layout& l,uint64_t offset,uint32_t bank) {
 const uint64_t regions[]={l.direct,l.relay,l.fold,l.returned,l.stage};
 const uint64_t sizes[]={l.directBank,l.relayBank,l.foldBank,l.returnBank,l.stageBank};
 for(unsigned i=0;i<5;++i)
  if(sizes[i]&&offset>=regions[i]&&offset-regions[i]<sizes[i])return offset+bank*sizes[i];
 throw std::invalid_argument("Bound descriptor offset is outside payload banks");
}
inline BoundBanks BindBanks(const Plan& p,const w::Layout& layout,uint64_t base,
                            const std::array<uint64_t,w::kRanks>& peers) {
 BoundBanks result{p.config,{}, {}};
 result.config.sendCount=static_cast<uint32_t>(p.sends.size());
 result.config.taskCount=static_cast<uint32_t>(p.tasks.size());
 result.sends.reserve(2*p.sends.size());result.tasks.reserve(2*p.tasks.size());
 for(uint32_t bank=0;bank<2;++bank) {
  for(auto s:p.sends) {
   s.destination=BankOffset(layout,s.destination,bank);
   if(s.sourceIsStage)s.source=base+BankOffset(layout,s.source,bank);
   result.sends.push_back(s);
  }
  const auto first=result.tasks.size();
  result.tasks.insert(result.tasks.end(),p.tasks.begin(),p.tasks.end());
  for(size_t i=0;i<p.taskRanges.size();++i) {
   const bool final=(i/w::kMaxWaves)%2;
   const auto& range=p.taskRanges[i];
   for(uint32_t j=0;j<range.count;++j) {
    auto& task=result.tasks[first+range.begin+j];
    for(uint32_t k=0;k<task.count;++k)
     if(!task.inputs[k].local)task.inputs[k].address=base+BankOffset(layout,task.inputs[k].address,bank);
    if(!final) {
     const auto offset=BankOffset(layout,task.destination,bank);
     if(task.remote&&!peers[task.peer])throw std::invalid_argument("Missing mapped peer for bound partial output");
     task.destination=(task.remote?peers[task.peer]:base)+offset;
    }
   }
  }
 }
 return result;
}
} // namespace deepep::wave_host
