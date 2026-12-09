#pragma once
#include <vector>
#include <string>
#include <set>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include "deep_ep/layout/ep/ubx_combine_ep16_wave_common.hpp"
namespace deepep::wave_host {
namespace w=deep_ep::ep16_wave;
struct Plan {
 w::Config config{};
 std::vector<w::Send> sends;
 std::vector<w::Task> tasks;
 std::vector<w::Range> sendRanges,taskRanges;
 std::vector<w::Link> incoming,outgoing;
 uint64_t required=0,maxRow=0;
 bool hasRows=false,urmaExpert=false;
};
template<class T> std::vector<T> Decode(const std::string& bytes) {
 if(bytes.size()%sizeof(T)) throw std::invalid_argument("Wave descriptor ABI size mismatch");
 std::vector<T> result(bytes.size()/sizeof(T));
 if(!bytes.empty()) std::memcpy(result.data(),bytes.data(),bytes.size());
 return result;
}
inline void Validate(Plan& p,uint32_t rank,uint64_t capacity) {
 const auto& c=p.config;
 auto require=[](bool ok,const char* message){if(!ok)throw std::invalid_argument(message);};
 require(c.abi==w::kAbi && c.topology<=3 && c.rank==rank,"Wave ABI/topology/rank mismatch");
 require((c.capacity==128||c.capacity==256||c.capacity==512)&&c.bs>0&&c.bs<=c.capacity,"Wave capacity/BS invalid");
 require((c.stride==7168||c.stride==8192)&&(c.waveTokens==32||c.waveTokens==64||(c.topology==0&&(c.waveTokens==128||c.waveTokens==256)))&&c.fixedOwner<=1,"Unsupported wave stride/options");
 require(c.fmTransport<=1&&c.closTransport<=2,"Invalid wave transport");
 require(c.closTransport!=2||c.topology==1,"MEM UB requires group4");
 require(c.fmOwnersPerPeer>=1&&c.fmOwnersPerPeer<=4&&(!c.fmTransport||c.fmOwnersPerPeer==1),"Wave FM owner count invalid");
 const uint32_t fmCores=3*c.fmOwnersPerPeer;
 require(c.sendCores==fmCores+c.closOwners && ((c.closTransport==2&&c.closOwners==0)||
  (c.topology==1?(c.closOwners==3||c.closOwners==6):(c.closOwners==6||c.closOwners==8))),"Wave owner count invalid");
 require(c.sendCount==0&&c.taskCount==0,"Original plan must not contain bound descriptor counts");
 for(auto x:c.reserved)require(x==0,"Reserved config words nonzero");
 const w::Layout layout(static_cast<w::Topology>(c.topology),c.capacity,c.stride,c.fixedOwner);
 require(p.required==layout.end&&p.required<=capacity,"Wave workspace capacity mismatch");
 auto address=[&](uint64_t x) {
  const uint64_t starts[]={layout.direct,layout.relay,layout.fold,layout.returned,layout.stage};
  const uint64_t sizes[]={layout.directBank,layout.relayBank,layout.foldBank,layout.returnBank,layout.stageBank};
  for(unsigned i=0;i<5;++i) if(sizes[i]&&x>=starts[i]&&x-starts[i]<=sizes[i]-w::kRowBytes&&((x-starts[i])%c.stride)==0)return true;
  return false;
 };
 auto row=[&](uint64_t x){require(x<65536,"Wave local row exceeds Dispatch domain");p.hasRows=true;p.maxRow=std::max(p.maxRow,x);};
 require(uint64_t(c.incomingCount[0])+c.incomingCount[1]==p.incoming.size()&&uint64_t(c.outgoingCount[0])+c.outgoingCount[1]==p.outgoing.size(),"Wave link counts mismatch");
 for(const auto* links:{&p.incoming,&p.outgoing})for(const auto& l:*links)
  require(l.peer<16&&l.peer!=rank&&l.lane<w::kOwnerLanes&&l.owner<56&&l.transport<=1,"Wave link out of range");
 for(const auto* links:{&p.incoming,&p.outgoing}) {
  size_t first=0;
  for(unsigned stage=0;stage<2;++stage){
   std::set<std::pair<uint32_t,uint32_t>> slots;
   const size_t last=first+(links==&p.incoming?c.incomingCount[stage]:c.outgoingCount[stage]);
   for(size_t n=first;n<last;++n)require(slots.emplace((*links)[n].peer,(*links)[n].lane).second,"Duplicate wave signal writer");
   first=last;
  }
 }
 for(const auto& l:p.incoming) {
  const bool fm=l.peer/4==rank/4;
  require(l.transport==(fm?c.fmTransport:uint32_t(c.closTransport==1)),"Wave incoming transport mismatch");
  if(l.owner<c.sendCores)require(fm?(l.lane<c.fmOwnersPerPeer&&l.owner==((l.peer^rank)-1)*c.fmOwnersPerPeer+l.lane):(l.owner>=fmCores&&l.lane<2),"Wave incoming sender owner invalid");
  else require(l.owner==c.sendCores&&l.transport==0&&l.lane==0,"Wave incoming MEM publisher owner invalid");
 }
 for(auto& l:p.outgoing) {
  const bool fm=l.peer/4==rank/4;
  require(l.transport==(fm?c.fmTransport:uint32_t(c.closTransport==1)),"Wave outgoing transport mismatch");
  if(l.owner<c.sendCores)require(fm?(l.lane<c.fmOwnersPerPeer&&l.owner==((l.peer^rank)-1)*c.fmOwnersPerPeer+l.lane):(l.owner>=fmCores&&l.lane<2),"Wave sender owner invalid");
  else require(l.owner==c.sendCores && l.transport==0 && l.lane==0,"Wave MEM publisher owner invalid");
 }

 auto ranges=[&](const std::vector<w::Range>& rs,size_t count,bool sends) {
  require(rs.size()==56*2*16,"Wave ranges ABI size mismatch");
  uint64_t next=0;
  for(size_t i=0;i<rs.size();++i){const auto& r=rs[i];const uint32_t core=i/32,stage=(i/16)%2,wave=i%16;
   require(r.begin==next&&uint64_t(r.begin)+r.count<=count,"Wave range overlap or overflow");next+=r.count;
   require(!r.count||(wave<(c.bs+c.waveTokens-1)/c.waveTokens&&(sends?core<c.sendCores:core>c.sendCores)),"Wave range core/wave invalid");
   for(uint32_t j=0;j<r.count;++j)if(sends){const auto& s=p.sends[r.begin+j];
    require(s.peer<16&&s.peer!=rank&&s.sourceIsStage==stage&&s.ownerLane<w::kOwnerLanes&&s.reserved==0&&address(s.destination),"Wave send descriptor invalid");
    if(stage)require(layout.stageBank&&s.source>=layout.stage&&s.source-layout.stage<=layout.stageBank-w::kRowBytes&&address(s.source),"Wave staged source invalid");else row(s.source);
    bool found=false;size_t first=stage?c.outgoingCount[0]:0,last=first+c.outgoingCount[stage];
    for(size_t n=first;n<last;++n){const auto& l=p.outgoing[n];if(l.peer==s.peer&&l.owner==core&&l.lane==s.ownerLane){found=true;if(!stage&&l.transport==1)p.urmaExpert=true;}}
    require(found,"Wave send has no owned outgoing link");
   }else{const auto& t=p.tasks[r.begin+j];
    require(t.count<=8&&t.peer<16&&t.remote<=1&&t.sourceToken<c.bs&&t.sourceToken/c.waveTokens==wave&&t.reserved[0]==0&&t.reserved[1]==0,"Wave task invalid");
    require(stage?(t.remote==0&&t.destination<c.bs):address(t.destination),"Wave task destination invalid");
    for(unsigned k=0;k<t.count;++k){const auto& in=t.inputs[k];require(in.local<=1&&std::isfinite(in.weight),"Wave task input invalid");if(in.local)row(in.address);else require(address(in.address),"Wave task input address invalid");}
   }
  } require(next==count,"Wave unused descriptors");
 };
 ranges(p.sendRanges,p.sends.size(),true);ranges(p.taskRanges,p.tasks.size(),false);
}
}
