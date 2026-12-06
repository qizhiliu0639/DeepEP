"""Execute the 16/40 entry and receiver wrapper with CPU helper stubs.

The sender and receiver engine tests cover data/events separately. Here the
contract is physical epoch ownership, logical count roles and exact output rows.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
EP = ROOT / 'deep_ep/include/deep_ep/impls/ep'


def test_actual_core_split_entry_and_receiver(tmp_path):
    entry = (EP / 'ubx_dispatch_ep16_smooth_compact.hpp').read_text()
    entry = entry[entry.index('template<bool Shared,uint32_t UbBytes>'):entry.index('\n}\nnamespace deep_ep {')]
    receiver = (EP / 'ubx_dispatch_ep16_smooth_quant_pipeline_recv.hpp').read_text()
    receiver = receiver[receiver.index('__aicore__ inline void RunSmoothProbeQuantReceiver'):receiver.rfind('\n}')]
    source = tmp_path / 'split_entry.cpp'
    source.write_text(r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#define __aicore__
#define EP_DEVICE_ASSERT(x) assert(x)
#include <deep_ep/impls/ep/ubx_ep16/smooth_core_split.h>
namespace model {
alignas(64) uint8_t ub[100000];
unsigned core,bs,total,sourceCalls,receiverCalls,producerCalls,relayCalls,releases;
unsigned begin,tasks,metadataWrites,joins,joinedReleases,epochWrites;
uint64_t epochAddress;
}
namespace AscendC {
template<class T>struct LocalTensor {
    uint8_t* p;
    LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}
    template<class U>LocalTensor<U> ReinterpretCast()const{return {p};}
    T GetValue(unsigned n)const{T v;std::memcpy(&v,p+n*sizeof(T),sizeof(T));return v;}
    void SetValue(unsigned n,T v)const{std::memcpy(p+n*sizeof(T),&v,sizeof(T));}
};
enum class HardEvent {V_S,V_MTE3,S_MTE3,MTE3_S};
enum class QuePosition {VECCALC};
struct TPipe {template<class T>void InitBuffer(T&,unsigned n){assert(n<=sizeof(model::ub));}};
template<QuePosition>struct TBuf {template<class T>LocalTensor<T> Get(){return {model::ub};}};
}
AscendC::TPipe* GetTPipePtr(){static AscendC::TPipe p;return &p;}
namespace deep_ep {
namespace ubx {constexpr uint64_t kWindowBytes=1ULL<<32;constexpr unsigned kEpochOffset=64;}
namespace ubx_ep16 {
constexpr unsigned kVectorEpochBytes=288;
template<AscendC::HardEvent>void Sync(){}
struct VectorEpoch {
    AscendC::LocalTensor<uint8_t> w;
    explicit VectorEpoch(AscendC::LocalTensor<uint8_t> v):w(v){}
    void Begin(uint64_t a){model::epochAddress=a;w.ReinterpretCast<unsigned>().SetValue(0,1);}
    void Prepare(){} void ReleaseInput(){++model::releases;}
    void Join(){++model::joins;} void ReleaseJoin(){++model::joinedReleases;}
    AscendC::LocalTensor<uint32_t> Values(){return w.ReinterpretCast<uint32_t>();}
};
struct LocalSenderLaunchArgs {uint64_t routes,x,scales,smooth,bases;unsigned rank,bs;};
namespace smooth {
struct CompactBf16BankLayout {
    unsigned bs;uint64_t end=1000000,recv=32768,countRecv=900000;
    CompactBf16BankLayout(unsigned n,unsigned):bs(n){}
};
template<class IO>void ReceiveProbeQuantFused(IO&,unsigned begin,unsigned tasks,unsigned bs){
    assert(bs==model::bs);model::begin=begin;model::tasks=tasks;
}
}
void SmallCountPrefix384(AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t> p){
    auto v=p.ReinterpretCast<uint32_t>();
    for(unsigned i=0;i<384;++i)v.SetValue(i,model::total*(i+1)/384);
}
void SmallReceiveTasks384(AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,unsigned b,unsigned n,unsigned bs){
    assert(bs==model::bs && b+n<=model::total && n<=512);
}
}
struct DispatchContext {
    struct View {unsigned rank;uint64_t peer_mem_bytes=2000000,peer_words=0;
        uint8_t* local_ptr()const{return reinterpret_cast<uint8_t*>(0x100000000ULL);}} view;
    struct Core{unsigned index;}core;
    unsigned num_tokens;uint64_t window_offset=0,expert_ids=1,x=2,input_scales=3,expert_scales=4;
    uint64_t send_counts=0x200000000ULL,expert_token_nums=0x200001000ULL;
};
namespace ubx_dispatch_ep16 {
namespace u=deep_ep::ubx_ep16;
struct Bf16CompactSenderUb{static constexpr unsigned bytes=98304;};
struct SmoothCompactReceiverUb{
    static constexpr unsigned bytes=98304,control=20640,prefix=8192,totals=22208,tasks=9728;
};
struct BaseIo{AscendC::LocalTensor<uint8_t>w;AscendC::TPipe*pipe;DispatchContext&ctx;u::VectorEpoch&epoch;uint64_t recv;};
struct SmoothQuantPipelineIo:BaseIo{void Begin(){}void Finish(){}};
void CopyOutGm(uint64_t a,AscendC::LocalTensor<uint8_t> w,unsigned n){
    if(n==32){assert(a==model::epochAddress);++model::epochWrites;}
    else if(n==1536){assert(a==0x200000000ULL && model::core==16);++model::metadataWrites;}
    else {assert(n==192 && a==0x200001000ULL && model::core==16);++model::metadataWrites;
        auto v=w.ReinterpretCast<int64_t>();int64_t sum=0;for(unsigned e=0;e<24;++e)sum+=v.GetValue(e);assert(sum==model::total);}
}
void WaitZeroCounts(uint64_t,AscendC::LocalTensor<uint8_t>,AscendC::LocalTensor<uint8_t>,u::VectorEpoch&){}
''' + receiver + r'''
void RunCompactBf16Sender(const u::LocalSenderLaunchArgs& a,unsigned c,const u::smooth::CompactBf16BankLayout&,AscendC::LocalTensor<uint8_t>,u::VectorEpoch&){
    assert(c==model::core && c<16 && a.bs==model::bs);++model::sourceCalls;
}
template<bool>void ProduceZeroCounts(DispatchContext&ctx,unsigned logical,const u::smooth::CompactBf16BankLayout&,AscendC::LocalTensor<uint8_t>,u::VectorEpoch&){
    assert(ctx.core.index==model::core && logical==model::core+8 && logical>=24 && logical<40);++model::producerCalls;
}
void RelayZeroCounts(DispatchContext&ctx,unsigned logical,const u::smooth::CompactBf16BankLayout&,AscendC::LocalTensor<uint8_t>,u::VectorEpoch&){
    assert(ctx.core.index==model::core && logical==model::core+8 && logical>=40 && logical<46);++model::relayCalls;
}
''' + entry + r'''
}}
int main(){
    using namespace deep_ep;
    for(unsigned bs:{32U,64U,128U})for(unsigned total:{0U,1U,7U,39U,40U,41U,512U,4096U,16384U}){
        if(total>16*bs*8)continue;
        for(unsigned rank=0;rank<16;++rank)for(unsigned bank=0;bank<2;++bank){
            model::bs=bs;model::total=total;model::sourceCalls=model::producerCalls=model::relayCalls=0;
            model::releases=model::metadataWrites=model::joins=model::joinedReleases=model::epochWrites=0;
            unsigned next=0;
            for(unsigned c=0;c<56;++c){
                model::core=c;DispatchContext ctx;ctx.view.rank=rank;ctx.core.index=c;ctx.num_tokens=bs;ctx.window_offset=uint64_t(bank)*ubx::kWindowBytes;
                ubx_dispatch_ep16::RunSmoothCompact<false,192*1024>(ctx);
                assert(model::epochAddress==0x100000000ULL+c*512U+ubx::kEpochOffset);
                if(c>=16){assert(model::begin==next);next+=model::tasks;}
            }
            assert(next==total && model::sourceCalls==16 && model::producerCalls==16 && model::relayCalls==6);
            assert(model::metadataWrites==2 && model::releases==56 && model::joins==56 && model::joinedReleases==56 && model::epochWrites==56);
        }
    }
}
''')
    binary = tmp_path / 'split_entry'
    subprocess.run(['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
