"""Execute actual packed-target planning with a masked register model and scalar oracle."""
from pathlib import Path
from tests.elastic.test_ubx_ep16 import run_cpp

ROOT = Path(__file__).resolve().parents[2]


def test_actual_packed_target_planner_and_address_carry(tmp_path):
    directory = ROOT / 'deep_ep/include/deep_ep/impls/ep'
    plan = (directory / 'ubx_ep16/ep16_send_plan.h').read_text()
    helper = plan[plan.index('// Replace expert IDs'):plan.rfind('\n}')]
    vector = (directory / 'ubx_ep16/vector_send_addresses.h').read_text()
    quotient = vector[vector.index('__simd_callee__ inline void RelayExpertRank'):
                      vector.index('// recv偏移')]
    send = (directory / 'ubx_dispatch_ep16_send.hpp').read_text()
    address = send[send.index('__aicore__ inline uint64_t Ep16RecvAddress'):
                   send.index('enum class Ep16MemPhase')]
    run_cpp(tmp_path, r'''
#define __ubuf__
#define __gm__
#define __VEC_SCOPE__ if(true)
#define __simd_callee__
#define PIPE_V 0
namespace AscendC {
enum class HardEvent {V_S};enum class CMPMODE {LT};
template<int>void PipeBarrier(){}
template<class T>struct LocalTensor{T* p;T* GetPhyAddr()const{return p;}};
namespace MicroAPI {
template<class T>struct RegTensor{T v[64]{};};
struct MaskReg{bool v[64]{};};
template<class T>MaskReg CreateMask(){MaskReg m;for(auto& v:m.v)v=true;return m;}
template<class T>void Arange(RegTensor<T>& d,int n){for(unsigned i=0;i<64;++i)d.v[i]=n+i;}
template<class T,class U>void Duplicate(RegTensor<T>& d,U n){for(auto& v:d.v)v=n;}
#define SCALAR(NAME,OP) \
template<class T,class U>void NAME(RegTensor<T>& d,RegTensor<T> a,U b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b;}
SCALAR(Adds,+) SCALAR(Muls,*) SCALAR(ShiftRights,>>) SCALAR(ShiftLefts,<<)
#undef SCALAR
#define BINARY(NAME,OP) \
template<class T>void NAME(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b.v[i];}
BINARY(Add,+) BINARY(Sub,-) BINARY(Or,|)
#undef BINARY
template<class T,CMPMODE C,class U>void Compares(MaskReg& d,RegTensor<T> a,U b,MaskReg m){
 for(unsigned i=0;i<64;++i)d.v[i]=m.v[i] && a.v[i]<T(b);
}
template<class T>void Select(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){
 for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]?a.v[i]:b.v[i];
}
template<class T>void DataCopy(RegTensor<T>& d,const T* p){for(unsigned i=0;i<64;++i)d.v[i]=p[i];}
template<class T>void DataCopyScatter(T* p,RegTensor<T> a,RegTensor<uint32_t> ix,MaskReg m){
 for(unsigned i=0;i<64;++i)if(m.v[i])p[ix.v[i]]=a.v[i];
}
}
}
namespace deep_ep::ubx_ep16 {
template<AscendC::HardEvent>void Sync(){}
''' + quotient + helper + r'''
}
namespace u=ep16;
''' + address + r'''
int main(){
    uint64_t peers[16];for(unsigned rank=0;rank<16;++rank)peers[rank]=(uint64_t(rank+3)<<40)+0xfffff000ULL;
    for(unsigned bs:{32U,64U,128U,256U})for(unsigned source=0;source<16;++source)
    for(unsigned worker=0;worker<24;++worker)for(unsigned sweep=0;sweep<6;++sweep){
        auto segment=u::Ep16TokenSegment(bs,worker);
        const unsigned count=segment.count*8;
        std::array<uint32_t,256> guarded;guarded.fill(0xa5a5a5a5U);
        uint32_t* routes=guarded.data()+32;
        std::vector<uint32_t> original;
        for(unsigned i=0;i<count;++i){
            // Every expert across sweeps; invalid lanes include negative int32 and 384.
            unsigned e=(i+sweep*67+worker*13)%384;
            if((i+sweep)%17==0)e=UINT32_MAX;
            if((i+sweep)%19==0)e=384;
            routes[i]=e;original.push_back(e);
        }
        const auto before=guarded;
        u::PackEp16SendTargets({routes},segment,source,bs);
        for(unsigned i=0;i<count;++i){
            unsigned e=original[i];
            if(e>=384){assert(routes[i]==UINT32_MAX);continue;}
            const uint64_t offset=u::LocalSlotOffset(e%24,source,segment.first+i/8,bs);
            assert(routes[i]==((offset/4096)<<4 | (e/24)));
            for(unsigned bank:{0U,1U}){
                const u::BankLayout mem(bs,bank);
                assert(Ep16RecvAddress(peers,routes[i],mem.recv)==peers[e/24]+mem.recv+offset);
            }
        }
        for(unsigned i=0;i<guarded.size();++i)if(i<32 || i>=32+count)assert(guarded[i]==before[i]);
    }
    std::array<uint32_t,128> empty;empty.fill(0x5a5a5a5aU);auto before=empty;
    u::PackEp16SendTargets({empty.data()},{0,0},0,32);assert(empty==before);
}
''', compiler_flags=('-fno-strict-aliasing',))
