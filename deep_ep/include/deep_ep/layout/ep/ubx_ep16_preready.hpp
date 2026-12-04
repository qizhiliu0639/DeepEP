// Diagnostic host fixture only: never included by the device payload path.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace deep_ep::ubx_ep16::preready {
constexpr uint32_t kBs=32U;
using Control=std::array<uint32_t,16>; // magic[32 B], epoch[32 B]
using Controls=std::array<Control,kCores>;
struct Next {uint32_t bank,epoch;};
inline Next NextState(const Controls& controls) {
    const uint32_t magic=controls[0][0],oldEpoch=controls[0][8];
    if(magic>1U) throw std::invalid_argument("Diagnostic magic is not a bank bit");
    for(const auto& core:controls) {
        if(core[0]!=magic) throw std::invalid_argument("Diagnostic core banks disagree");
        for(unsigned word=8;word<16;++word)
            if(core[word]!=oldEpoch) throw std::invalid_argument("Diagnostic core epochs disagree");
    }
    uint32_t epoch=oldEpoch+1U;
    return {magic?0U:1U,epoch?epoch:1U};
}
using Packet=std::array<uint8_t,kLocalSlotBytes>;
inline Packet MakePacket(const uint8_t* hidden,const uint8_t* scales,const uint8_t* weights,uint32_t epoch) {
    if(!epoch) throw std::invalid_argument("Diagnostic epoch must be nonzero");
    std::array<uint8_t,8U*480U> payload{};
    std::memcpy(payload.data(),hidden,3584U);
    std::memcpy(payload.data()+3584U,scales,112U);
    std::memcpy(payload.data()+3712U,weights,32U);
    Packet packet{};
    for(unsigned fragment=0;fragment<8;++fragment) {
        std::memcpy(packet.data()+fragment*512U,payload.data()+fragment*480U,480U);
        for(unsigned word=0;word<8;++word)
            std::memcpy(packet.data()+fragment*512U+480U+word*4U,&epoch,4U);
    }
    return packet;
}
struct Slot {uint64_t offset;uint32_t source,token;};
struct Fixture {
    Next state;
    std::vector<Slot> slots;
    std::vector<uint8_t> coverage;
    uint32_t duplicates=0;
};
inline Fixture Plan(uint32_t rank,const Controls& controls,const int32_t* indices) {
    if(rank>=16U) throw std::invalid_argument("Diagnostic rank outside EP16");
    Fixture result{NextState(controls),{},std::vector<uint8_t>(24U*16U*kBs/8U),0U};
    const BankLayout mem(kBs,result.state.bank);
    for(unsigned source=0;source<16;++source) for(unsigned token=0;token<kBs;++token)
        for(unsigned k=0;k<8;++k) {
            const int32_t expert=indices[(source*kBs+token)*8U+k];
            if(expert==-1) continue;
            if(expert<0 || expert>=384) throw std::invalid_argument("Diagnostic expert outside EP16");
            if(uint32_t(expert)/24U!=rank) continue;
            const uint64_t relative=LocalSlotOffset(uint32_t(expert)%24U,source,token,kBs);
            const unsigned slot=unsigned(relative/kLocalSlotBytes);
            auto& bits=result.coverage.at(slot/8U);
            if(bits&(1U<<(slot%8U))) {++result.duplicates;continue;}
            bits|=uint8_t(1U<<(slot%8U));
            result.slots.push_back({mem.recv+relative,source,token});
        }
    return result;
}
} // namespace deep_ep::ubx_ep16::preready
