"""CPU contract for the diagnostic-only packet builder; no device dependencies."""
from tests.elastic.test_ubx_ep16 import run_cpp


def test_preready_packet_bank_epoch_and_coverage(tmp_path):
    run_cpp(tmp_path, r'''
#include <deep_ep/layout/ep/ubx_ep16_preready.hpp>
namespace f=deep_ep::ubx_ep16::preready;
int main() {
    f::Controls controls{};
    assert(f::NextState(controls).bank==1 && f::NextState(controls).epoch==1);
    for(auto& core:controls) {core[0]=1;for(unsigned w=8;w<16;++w)core[w]=UINT32_MAX;}
    assert(f::NextState(controls).bank==0 && f::NextState(controls).epoch==1);
    controls[55][8]=17;
    bool rejected=false;try {f::NextState(controls);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);controls[55][8]=UINT32_MAX;
    controls[31][0]=0;rejected=false;
    try {f::NextState(controls);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);controls[31][0]=1;
    std::array<uint8_t,3584> hidden;std::array<uint8_t,112> scales;std::array<uint8_t,32> weights;
    for(unsigned i=0;i<hidden.size();++i)hidden[i]=i%251;
    for(unsigned i=0;i<scales.size();++i)scales[i]=i+7;
    for(unsigned i=0;i<weights.size();++i)weights[i]=i+53;
    for(unsigned epoch:{1U,UINT32_MAX,17U}) {
        auto packet=f::MakePacket(hidden.data(),scales.data(),weights.data(),epoch);
        std::array<uint8_t,3840> unpacked{};
        auto ready=[&](uint32_t expected) {
            for(unsigned frag=0;frag<8;++frag)for(unsigned w=0;w<8;++w) {
                uint32_t actual;std::memcpy(&actual,packet.data()+frag*512+480+w*4,4);
                if(actual!=expected)return false;
            }
            return true;
        };
        assert(ready(epoch) && !ready(epoch^1U)); // stale fixture must not become ready
        for(unsigned frag=0;frag<8;++frag)std::memcpy(unpacked.data()+frag*480,packet.data()+frag*512,480);
        assert(std::equal(hidden.begin(),hidden.end(),unpacked.begin()));
        assert(std::equal(scales.begin(),scales.end(),unpacked.begin()+3584));
        assert(std::equal(weights.begin(),weights.end(),unpacked.begin()+3712));
        for(unsigned i=3696;i<3712;++i)assert(unpacked[i]==0);
        for(unsigned i=3744;i<3840;++i)assert(unpacked[i]==0);
        packet[7*512+480+7*4]^=1;assert(!ready(epoch));
    }
    std::vector<int32_t> indices(16*32*8,-1);
    indices[(3*32+7)*8]=5*24+11;indices[(3*32+7)*8+1]=5*24+11;
    indices[(15*32+31)*8]=5*24+23;
    const auto plan=f::Plan(5,controls,indices.data());
    assert(plan.slots.size()==2 && plan.duplicates==1);
    ep16::BankLayout mem(32,0);
    assert(plan.slots[0].offset==mem.recv+ep16::LocalSlotOffset(11,3,7,32));
    assert(plan.slots[1].offset==mem.recv+ep16::LocalSlotOffset(23,15,31,32));
    unsigned bits=0;for(auto byte:plan.coverage)for(unsigned i=0;i<8;++i)bits+=(byte>>i)&1;
    assert(bits==2 && f::Plan(4,controls,indices.data()).slots.empty());
    indices[0]=384;rejected=false;
    try {f::Plan(5,controls,indices.data());}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
}
''')
