// Untimed benchmark buffer preparation and payload/guard verification only.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include <deep_ep/layout/ep/ubx_ep16_urma_bench.hpp>

namespace deep_ep::ubx_ep16_urma_bench {
constexpr uint8_t kReceivePoison=0xA5U;
struct BufferCheck {
    uint64_t checked_bytes=0U, mismatched_bytes=0U, guard_mismatches=0U;
};
// Callbacks address only the Runtime-owned benchmark allocation, never QP state.
template<class Write,class Fill>
inline void PrepareBuffers(uint32_t rank,uint32_t seed,Write write,Fill fill) {
    std::vector<uint8_t> source(Workspace::kFmDstBase);
    for(uint32_t i=0U;i<source.size();++i)source[i]=PatternByte(seed,rank,i);
    write(Workspace::kSrcPool,source.data(),source.size());
    fill(Workspace::kFmDstBase,Workspace::kHop1SigBase-Workspace::kFmDstBase,kReceivePoison);
    fill(Workspace::kHop1SigBase,Workspace::kTotalBytes-Workspace::kHop1SigBase,uint8_t(0U));
}
template<class Read>
inline BufferCheck CheckBuffers(BenchMode mode,uint32_t rank,uint32_t bs,uint32_t bytes_override,
                                uint32_t seed,Read read) {
    BufferCheck result;
    auto payload=[&](uint64_t base,uint32_t bytes,uint32_t sender) {
        // Bound host scratch independently of transfer size; validate every byte.
        std::vector<uint8_t> data(std::min<uint32_t>(bytes,64U*1024U));
        for(uint32_t begin=0U;begin<bytes;begin+=uint32_t(data.size())) {
            const uint32_t count=std::min<uint32_t>(uint32_t(data.size()),bytes-begin);
            read(base+begin,data.data(),count);
            for(uint32_t i=0U;i<count;++i)
                result.mismatched_bytes+=uint64_t(data[i]!=PatternByte(seed,sender,begin+i));
            result.checked_bytes+=count;
        }
    };
    auto guard=[&](uint64_t base) {
        uint8_t data[32];read(base,data,sizeof(data));
        for(auto value:data)result.guard_mismatches+=uint64_t(value!=kReceivePoison);
    };
    uint32_t fm_lengths[3]{},fm_senders[3]{},clos_lengths[16]{};
    const bool fm=mode==BenchMode::FmSingle || mode==BenchMode::FmAll3 ||
                  mode==BenchMode::Combine4x4 || mode==BenchMode::Combine8x2;
    const auto primary=IncomingPeers(mode,rank);
    if(IsFanout(mode)) {
        if(primary.count) {
            fm_senders[0]=0U;
            fm_lengths[0]=PrimaryLinkBytes(mode,bs,0U,rank,bytes_override);
        }
    } else if(fm) {
        for(uint32_t i=0U;i<primary.count;++i) {
            const uint32_t sender=primary.peers[i],slot=Workspace::FmSlotIndex(rank,sender);
            fm_senders[slot]=sender;
            fm_lengths[slot]=PrimaryLinkBytes(mode,bs,sender,rank,bytes_override);
        }
    } else {
        for(uint32_t i=0U;i<primary.count;++i)
            clos_lengths[primary.peers[i]]=PrimaryLinkBytes(mode,bs,primary.peers[i],rank,bytes_override);
    }
    const auto hop2=Hop2Peers(mode,rank);
    for(uint32_t i=0U;i<hop2.count;++i)clos_lengths[hop2.peers[i]]=Hop2LinkBytes(mode,bs,bytes_override);
    for(uint32_t slot=0U;slot<3U;++slot) {
        const uint64_t base=Workspace::kFmDstBase+uint64_t(slot)*Workspace::kMaxFmLinkBytes;
        if(fm_lengths[slot])payload(base,fm_lengths[slot],fm_senders[slot]);
        if(fm_lengths[slot]<Workspace::kMaxFmLinkBytes)guard(base+fm_lengths[slot]);
        if(fm_lengths[slot]+32U<Workspace::kMaxFmLinkBytes)guard(base+Workspace::kMaxFmLinkBytes-32U);
    }
    for(uint32_t sender=0U;sender<16U;++sender) {
        const uint64_t base=Workspace::ClosDst(sender,0U);
        if(clos_lengths[sender])payload(base,clos_lengths[sender],sender);
        if(clos_lengths[sender]<Workspace::kMaxClosLinkBytes)guard(base+clos_lengths[sender]);
        if(clos_lengths[sender]+32U<Workspace::kMaxClosLinkBytes)guard(base+Workspace::kMaxClosLinkBytes-32U);
    }
    return result;
}
} // namespace deep_ep::ubx_ep16_urma_bench
