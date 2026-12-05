"""Run the real ready-first relay scheduler with delayed DMA and eight-slot ownership."""
from pathlib import Path
from tests.elastic.test_ubx_ep16 import run_cpp

ROOT = Path(__file__).resolve().parents[2]


def test_actual_relay_pipeline_ready_priority_and_slot_wrap(tmp_path):
    send = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_send.hpp').read_text()
    address = send[send.index('__aicore__ inline uint64_t Ep16RecvAddress'):
                   send.index('enum class Ep16MemPhase')]
    pipeline = send[send.index('template<class Trace>\n__aicore__ inline void IssueEp16RelayPipeline'):
                    send.index('struct Ep16SendPlan {')]
    layout = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16/ep16_send_plan.h').read_text()
    constants = layout[layout.index('constexpr uint32_t kEp16SegmentTokens='):
                       layout.index('template<bool Relay>')]
    run_cpp(tmp_path, r'''
#include <map>
#define __gm__
namespace AscendC {
template<class T>struct LocalTensor{
 T* p;T GetValue(unsigned n)const{return p[n];}LocalTensor operator[](unsigned n)const{return {p+n};}
};
}
namespace deep_ep::ubx_ep16 {struct VectorEpoch{};
''' + constants + r'''
}
namespace u=ep16;
struct Ep16RouteArgs{uint64_t relayRoute,mirrorTarget,mirrorLocal;};
using Packet=std::array<uint8_t,4096>;
std::map<uint64_t,Packet> input,output;
std::map<uint64_t,unsigned> writes;
std::vector<unsigned> outputTokens;
std::array<bool,256> allowed{};
uint8_t* packetBase=nullptr;
uint64_t mirrorBase=0;
unsigned probes=0,delayToken=UINT32_MAX,delayUntil=0,outstanding=0,maxOutstanding=0;
unsigned loads=0,waits=0,records=0,reuseWaits=0;
bool busy[8]{},signal[8]{};
uint64_t copySource[8]{};
bool TryLocalRoute(uint64_t address,unsigned fragments,AscendC::LocalTensor<uint8_t>,u::VectorEpoch&){
    assert(fragments==8 && outstanding==0);++probes;
    unsigned token=unsigned((address-mirrorBase)/4096);
    bool ready=token!=delayToken || probes>=delayUntil;
    if(ready)allowed[token]=true;
    return ready;
}
void CopyInGm(uint64_t address,AscendC::LocalTensor<uint8_t> packet,unsigned bytes){
    unsigned slot=unsigned(packet.p-packetBase)/4096;
    unsigned token=unsigned((address-mirrorBase)/4096);
    assert(bytes==4096 && allowed[token] && input.count(address));
    assert(!busy[slot] && !signal[slot] && !copySource[slot]);
    copySource[slot]=address;++loads;
}
void CopyOutGm(uint64_t address,AscendC::LocalTensor<uint8_t> packet,unsigned bytes){
    const unsigned slot=unsigned(packet.p-packetBase)/4096;assert(bytes==4096);
    assert(!signal[slot] && !copySource[slot] && !busy[slot]);
    Packet value;std::memcpy(value.data(),packet.p,4096);output[address]=value;++writes[address];
    outputTokens.push_back(value[0]);
}
struct LocalSenderIo{
    const u::BankLayout* mem;
    void Acquire(unsigned slot){assert(!signal[slot] && !copySource[slot]);if(busy[slot]){busy[slot]=false;++reuseWaits;}}
    void TokenLoaded(unsigned slot){assert(copySource[slot] && !signal[slot]);signal[slot]=true;++outstanding;maxOutstanding=std::max(maxOutstanding,outstanding);}
    void WaitLoad(unsigned slot){assert(signal[slot] && copySource[slot]);
        std::memcpy(packetBase+slot*4096,input.at(copySource[slot]).data(),4096);
        copySource[slot]=0;signal[slot]=false;--outstanding;++waits;}
    void Record(unsigned slot){assert(!busy[slot] && !signal[slot] && !copySource[slot]);busy[slot]=true;++records;}
};
struct Trace{template<class...T>void Mark(T...) {}};
''' + address + pipeline + r'''
int main(){
    uint64_t bases[16];for(unsigned i=0;i<16;++i)bases[i]=(uint64_t(i)+1)<<40;
    for(unsigned bs:{32U,64U,128U,256U})for(unsigned source=0;source<16;++source)
    for(unsigned worker=0;worker<24;++worker)for(unsigned mode=0;mode<4;++mode){
        auto segment=u::Ep16TokenSegment(bs,worker);const u::BankLayout mem(bs,1);
        std::vector<uint8_t> workspace(u::kLocalWorkspaceBytes,0xa5);auto before=workspace;
        AscendC::LocalTensor<uint8_t>w{workspace.data()};packetBase=workspace.data()+u::kLocalTokenOffset;
        input.clear();output.clear();writes.clear();outputTokens.clear();allowed.fill(false);
        std::fill(busy,busy+8,true);std::fill(signal,signal+8,false);std::fill(copySource,copySource+8,0);
        loads=waits=records=probes=reuseWaits=outstanding=maxOutstanding=0;
        mirrorBase=(uint64_t(source^2)+30)<<40;
        Ep16RouteArgs routes{0,0,mirrorBase};u::LocalSenderLaunchArgs args{};args.bs=bs;args.rank=source^2;args.recvBases=uint64_t(bases);
        std::vector<uint32_t> tasks,targets(segment.count*8,UINT32_MAX);
        std::map<uint64_t,Packet> expected;unsigned tokenCount=0;
        for(unsigned t=0;t<segment.count;++t){
            const unsigned token=segment.first+t;
            Packet packet;for(unsigned b=0;b<4096;++b)packet[b]=(source*11+token*37+b*13)%251;packet[0]=token;
            input[mirrorBase+uint64_t(token)*4096]=packet;
            if(mode==3 || (mode==2 && t%2))continue;
            ++tokenCount;
            for(unsigned k=0;k<(mode==2?1U:8U);++k){
                unsigned e=((source^2)^4)*24+k;
                tasks.push_back(t*8+k);
                const uint64_t offset=u::LocalSlotOffset(e%24,source,token,bs);
                targets[t*8+k]=uint32_t(offset/4096)*16+e/24;
                expected[bases[e/24]+mem.recv+offset]=packet;
            }
        }
        delayToken=mode==1?segment.first:UINT32_MAX;delayUntil=segment.count*3+1;
        LocalSenderIo io{&mem};u::VectorEpoch epoch;Trace trace;
        unsigned slot=7;
        IssueEp16RelayPipeline(args,routes,segment.first,tasks.size(),{targets.data()},{tasks.data()},w,epoch,io,slot,trace);
        assert(output==expected && writes.size()==expected.size());for(auto entry:writes)assert(entry.second==1);
        assert(loads==tokenCount && waits==loads && records==loads && slot==7+tokenCount && outstanding==0);
        assert(maxOutstanding<=8 && maxOutstanding<=tokenCount);
        if(mode==0)assert(maxOutstanding==std::min(tokenCount,8U));
        if(mode==1 && segment.count>1)assert(outputTokens.front()!=segment.first);
        if(tasks.empty())assert(probes==0 && maxOutstanding==0);
        assert(std::equal(workspace.begin(),workspace.begin()+u::kLocalTokenOffset,before.begin()));
        for(unsigned i=0;i<8;++i)assert(!signal[i] && !copySource[i]);
    }
}
''')
