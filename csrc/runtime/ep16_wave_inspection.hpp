#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
namespace deepep::ep16_wave {
using InspectionRow = std::array<uint64_t,8>;
struct InspectionCounts { uint32_t allocated, active; };
inline InspectionCounts ValidateInspection(const std::array<InspectionRow,128>& rows,
                                           uint32_t rank, const std::array<int,128>& owners, uint32_t fmOwnersPerPeer=1)
{
    if(fmOwnersPerPeer<1 || fmOwnersPerPeer>4) throw std::invalid_argument("Invalid FM owner count");
    if(rank>=16) throw std::invalid_argument("Invalid inspection rank");
    std::set<uint64_t> allocated,active;
    std::array<std::map<uint64_t,int>,4> writer;
    std::map<uint64_t, std::array<uint64_t,3>> identity;
    for(uint32_t i=0;i<128;++i) {
        const auto& r=rows[i];
        if(r[0]!=i/8 || r[1]!=i%8 || r[7]!=8)
            throw std::runtime_error("Inspection ABI/QP count mismatch");
        if(r[2]) {
            if(!r[3] || !r[4] || !r[5] || !r[6])
                throw std::runtime_error("Incomplete physical queue identity");
            allocated.insert(r[2]);
            const std::array<uint64_t,3> key{r[3],r[4],r[5]};
            auto previous=identity.emplace(r[2],key);
            if(!previous.second && previous.first->second!=key)
                throw std::runtime_error("Shared SQ state has inconsistent buffers/CQ");
        } else if(r[3] || r[4] || r[5]) {
            throw std::runtime_error("Partial queue context");
        }
        const int owner=owners[i];
        if(owner<0) continue;
        const uint32_t peer=i/8, qp=i%8;
        const bool fm=peer/4==rank/4;
        const int expected=fm ? int((peer^rank)-1) : int(3*fmOwnersPerPeer+qp);
        if(peer==rank || owner!=expected || (fm && (qp!=0 || fmOwnersPerPeer!=1)) || !r[2])
            throw std::runtime_error("Invalid or unallocated active queue owner");
        active.insert(r[2]);
        for(unsigned j=0;j<4;++j) {
            auto previous=writer[j].emplace(r[2+j],owner);
            if(!previous.second && previous.first->second!=owner)
                throw std::runtime_error("Physical SQ/CQ aliased by distinct owners");
        }
    }
    if(allocated.size()>11) throw std::runtime_error("compact11 physical queue budget exceeded");
    return {uint32_t(allocated.size()),uint32_t(active.size())};
}
}
