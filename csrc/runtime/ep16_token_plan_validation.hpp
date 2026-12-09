#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>
#include "deep_ep/layout/ep/ubx_combine_ep16_token_common.hpp"
namespace deepep::token_host {
namespace t=deep_ep::ep16_token;
constexpr uint64_t kBase=1ULL<<30,kControlBytes=2ULL<<20;
struct Plan {
 t::Config config{};
 std::vector<t::Send> sends;
 std::vector<t::Task> tasks;
 std::array<t::Range,t::kCores> ranges{};
 uint64_t required=0,maxRow=0;bool hasRows=false;
};
inline void Validate(Plan& p,uint32_t rank,uint64_t capacity) {
 auto need=[](bool ok,const char* message){if(!ok)throw std::invalid_argument(message);};
 const auto& c=p.config;
 const uint64_t foldSlots=4ULL*512*8,stage=kBase+foldSlots*t::kRowBytes,clos=stage+3ULL*512*t::kRowBytes;
 const uint64_t flags=clos+3ULL*512*t::kRowBytes,flagsEnd=flags+(foldSlots+6ULL*512)*32;
 const uint64_t bank=(flagsEnd-kBase+127)/128*128;
 need(c.abi==t::kAbi&&c.rank==rank&&rank<16&&c.capacity==512&&(c.bs==256||c.bs==512),"Invalid token config");
 need(c.bankBytes==bank&&c.controlOffset==kBase+2*bank&&p.required==c.controlOffset+kControlBytes&&p.required<=capacity,"Invalid token workspace layout");
 need(c.sendCount==p.sends.size()&&c.taskCount==p.tasks.size()&&c.flagsCount==foldSlots+6*512&&c.reserved==0,"Invalid token descriptor counts");
 for(auto x:c.reserved64)need(x==0,"Reserved token config words");
 auto payload=[&](uint64_t a,uint64_t lo,uint64_t hi){return a>=lo&&a<hi&&(a-lo)%t::kRowBytes==0;};
 auto flag=[&](uint64_t a){return a>=flags&&a<flagsEnd&&(a-flags)%32==0;};
 auto payloadFlag=[&](uint64_t a){return a<stage ? flags+(a-kBase)/t::kRowBytes*32 : flags+(foldSlots+3*512+(a-clos)/t::kRowBytes)*32;};
 auto stageFlag=[&](uint64_t a){return flags+(foldSlots+(a-stage)/t::kRowBytes)*32;};
 auto row=[&](uint64_t a){need(a<65536,"Expert row invalid");p.hasRows=true;p.maxRow=std::max(p.maxRow,a);};
 uint32_t sendEnd=0,taskEnd=0;std::set<uint64_t> partialDest,partialReady,finalDest,sendReady,sendDest;
 for(uint32_t core=0;core<t::kCores;++core){
  const auto& r=p.ranges[core];for(auto word:r.reserved)need(word==0,"Reserved token range words");need(r.sendBegin==sendEnd&&r.taskBegin==taskEnd,"Discontinuous token ranges");
  need(r.sendCount<=p.sends.size()-sendEnd&&r.taskCount<=p.tasks.size()-taskEnd,"Token range overflow");
  need((!r.sendCount||core<27)&&(!r.taskCount||core>=27)&&r.taskCount<=t::kMaxTasksPerCore&&r.sendCount<=t::kMaxSendsPerCore,"Invalid token core work");
  for(uint32_t i=0;i<r.sendCount;++i){const auto& s=p.sends[sendEnd+i];
   need(s.owner==core&&s.peer<16&&s.peer!=rank&&s.sourceIsStage<=1&&flag(s.remoteReady),"Invalid token send");
   for(auto x:s.reserved)need(x==0,"Reserved token send words");
   need(sendDest.insert((uint64_t(s.peer)<<48)|s.destination).second,"Duplicate token remote writer");
   if(core<21){need(s.peer/4==rank/4&&s.sourceIsStage==0&&s.localReady==0&&s.lane==0&&payload(s.destination,kBase,stage)&&s.remoteReady==payloadFlag(s.destination),"Invalid FM send");row(s.source);}
   else {const uint32_t peerIndex=(core-21)/2,lane=(core-21)%2;uint32_t peers[3],n=0;for(uint32_t g=0;g<4;++g)if(g!=rank/4)peers[n++]=4*g+rank%4;
    need(s.peer==peers[peerIndex]&&s.lane==lane&&s.sourceIsStage==1&&payload(s.source,stage,clos)&&payload(s.destination,clos,flags)&&s.localReady==stageFlag(s.source)&&s.remoteReady==payloadFlag(s.destination),"Invalid Clos send");
    need(sendReady.insert(s.localReady).second,"Duplicate Clos readiness consumer");
   }
  }
  for(uint32_t i=0;i<r.taskCount;++i){const auto& x=p.tasks[taskEnd+i];need(x.owner==core&&x.count<=8&&x.final<=1&&x.token<c.bs,"Invalid token task");
   for(auto v:x.reserved)need(v==0,"Reserved token task words");
   need(x.final||x.count!=1||x.inputs[0].weight==1.0f,"Raw BF16 partial must have unit weight");
   for(uint32_t k=0;k<8;++k){const auto& in=x.inputs[k];need(in.reserved[0]==0&&in.reserved[1]==0,"Reserved token input words");
    if(k>=x.count){need(in.address==0&&in.ready==0&&in.weight==0&&in.local==0,"Nonzero unused token input");continue;}
    need(std::isfinite(in.weight)&&in.local<=1,"Invalid token weight/input");
    if(in.local){need(in.ready==0,"Local input has remote readiness");row(in.address);}
    else need((payload(in.address,kBase,stage)||payload(in.address,clos,flags))&&in.ready==payloadFlag(in.address),"Invalid remote token input");
   }
   if(x.final)need(x.destination==x.token&&x.localReady==0&&finalDest.insert(x.destination).second,"Invalid or duplicate final output");
   else need(payload(x.destination,stage,clos)&&x.localReady==stageFlag(x.destination)&&partialDest.insert(x.destination).second&&partialReady.insert(x.localReady).second,"Invalid or duplicate partial output");
  }
  sendEnd+=r.sendCount;taskEnd+=r.taskCount;
 }
 need(sendEnd==p.sends.size()&&taskEnd==p.tasks.size()&&finalDest.size()==c.bs,"Incomplete token work");
 need(partialReady==sendReady,"Partial stage producer/consumer mismatch");
 for(const auto& s:p.sends)if(s.sourceIsStage)need(partialDest.count(s.source)==1,"Clos source has no partial producer");
}
} // namespace deepep::token_host
