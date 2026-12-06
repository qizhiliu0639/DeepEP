"""Execute the production completion loop with atomic CPU transfers, not SDK emulation."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_production_completion_with_slow_rank_and_bank_reuse(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17 compiler")
    header = (ROOT / "deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_io.hpp").read_text()
    begin = header.index("__aicore__ inline void RankCompletionBarrier(")
    body = header[begin:header.rindex("}  // namespace deep_ep::ubx_combine_ep16")]
    source = r'''
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>
#include <array>
#include <cassert>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <chrono>
#define EP_DEVICE_ASSERT(x) assert(x)
#define PIPE_V 0
namespace AscendC {
enum class HardEvent {V_MTE3,MTE3_S,V_MTE2,MTE2_V,V_S};
template<int> void PipeBarrier() {}
template<class T> struct LocalTensor {
    uint8_t* p;
    template<class U> LocalTensor<U> ReinterpretCast() const {return {p};}
    T GetValue(unsigned i) const {T v; std::memcpy(&v,p+i*sizeof(T),sizeof(T)); return v;}
};
template<class T> struct GlobalTensor {
    uint64_t address;
    void SetGlobalBuffer(T* p,unsigned) {address=reinterpret_cast<uint64_t>(p);}
};
struct DataCopyExtParams {uint16_t count; unsigned bytes,stride,dstStride,reserved;};
template<class T> struct DataCopyPadExtParams {bool pad; unsigned left,right; T value;};
}
namespace deep_ep::ubx_combine_ep16 {
std::mutex lock;
std::map<uint64_t,std::array<uint8_t,32>> memory;
struct CombineContext {const uint64_t* peer_bases;unsigned rank,core;};
namespace u16 {
template<AscendC::HardEvent> void Sync() {}
struct VectorEpoch {
    std::array<uint32_t,64> values;
    explicit VectorEpoch(unsigned gen) {values.fill(gen);}
    AscendC::LocalTensor<uint32_t> Values() {return {reinterpret_cast<uint8_t*>(values.data())};}
    void Match(AscendC::LocalTensor<uint8_t> out,AscendC::LocalTensor<uint32_t> flags,unsigned n) {
        std::memset(out.p,0,64);
        for(unsigned i=0;i<n;++i) if(flags.GetValue(i)==values[0]) out.p[i/8]|=1U<<(i%8);
    }
};
}
void ReadGmSync(uint64_t addr,AscendC::LocalTensor<uint8_t> dst,unsigned bytes) {
    assert(bytes==32);std::lock_guard<std::mutex> guard(lock);
    std::memcpy(dst.p,memory[addr].data(),bytes);
}
void CopyOutGm(uint64_t addr,AscendC::LocalTensor<uint8_t> src,unsigned bytes) {
    assert(bytes==32);std::lock_guard<std::mutex> guard(lock);
    std::memcpy(memory[addr].data(),src.p,bytes);
}
}
namespace AscendC {
void DataCopyPad(LocalTensor<uint8_t> dst,GlobalTensor<uint8_t> src,DataCopyExtParams p,DataCopyPadExtParams<uint8_t>) {
    assert(p.bytes==32 && p.dstStride==0);
    for(unsigned i=0;i<p.count;++i)
        deep_ep::ubx_combine_ep16::ReadGmSync(src.address+i*(p.bytes+p.stride),{dst.p+i*32},32);
}
}
namespace deep_ep::ubx_combine_ep16 {
''' + body + r'''
}
int main() {
    namespace c=deep_ep::ubx_combine_ep16;
    std::array<uint64_t,16> bases{};
    for(unsigned rank=0;rank<16;++rank) bases[rank]=(uint64_t(rank)+1)<<36;
    std::array<std::thread,16> threads;
    for(unsigned rank=0;rank<16;++rank) threads[rank]=std::thread([&,rank] {
        for(unsigned gen=1;gen<=8;++gen) {
            c::u16::VectorEpoch epoch(gen);
            // Slow core and slow rank must not allow completion to pass early.
            for(unsigned core=0;core<56;++core) {
                if(rank==7 && core==55) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                c::CopyOutGm(bases[rank]+c::CoreStateOffset(core),epoch.Values().ReinterpretCast<uint8_t>(),32);
            }
            std::array<uint8_t,1024> sample{};
            std::array<uint8_t,64> mask{};
            c::RankCompletionBarrier({bases.data(),rank,0},c::CombineBankLayout(gen&1),{sample.data()},{mask.data()},epoch);
            // Every peer published at least this round before this rank exits.
            std::lock_guard<std::mutex> guard(c::lock);
            for(unsigned peer=0;peer<16;++peer) {
                uint32_t got;
                std::memcpy(&got,c::memory[bases[rank]+c::CombineBankLayout(gen&1).DoneFlagOffset(peer)].data(),4);
                assert(got==gen);
            }
        }
    });
    for(auto& thread:threads) thread.join();
}
'''
    src, exe = tmp_path / "completion.cpp", tmp_path / "completion"
    src.write_text(source)
    subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "deep_ep/include"), str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=30)


def test_production_wire_publishes_body_before_any_flag(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17 compiler")
    header = (ROOT / "deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_io.hpp").read_text()
    begin = header.index("__aicore__ inline void PublishWirePacket(")
    body = header[begin:header.index("__aicore__ inline float BitsToFloat", begin)]
    source = r'''
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>
#include <cassert>
#include <cstring>
#include <vector>
#define EP_DEVICE_ASSERT(x) assert(x)
namespace AscendC {
enum class HardEvent {S_MTE3,V_MTE3,MTE2_MTE3,MTE3_S};
template<class T> struct LocalTensor {
    uint8_t* p;
    LocalTensor operator[](unsigned offset) const {return {p+offset};}
};
}
namespace deep_ep::ubx_combine_ep16 {
struct Write {uint64_t addr; const uint8_t* src; unsigned bytes;};
std::vector<Write> queued;
uint64_t base;
unsigned wireBytes,bodyCount;
std::vector<uint8_t> remote;
void CopyOutGm(uint64_t addr,AscendC::LocalTensor<uint8_t> src,unsigned bytes) {
    const unsigned off=unsigned(addr-base);
    assert(off+bytes<=wireBytes);
    if(bytes==kFragmentPayloadBytes) {assert(off%512==0);++bodyCount;}
    else {
        assert(bytes==32 && off%512==480);
        assert(bodyCount==wireBytes/512);
        for(unsigned f=0;f<wireBytes/512;++f) assert(remote[f*512]==uint8_t(f+1));
    }
    queued.push_back({addr,src.p,bytes});
}
namespace u16 {
template<AscendC::HardEvent E> void Sync() {
    if constexpr(E==AscendC::HardEvent::MTE3_S) {
        for(const auto& w:queued) std::memcpy(remote.data()+w.addr-base,w.src,w.bytes);
        queued.clear();
    }
}
}
''' + body + r'''
}
int main() {
    namespace c=deep_ep::ubx_combine_ep16;
    for(unsigned bytes:{c::kRawWireBytes,c::kPartialFp32WireBytes}) {
        c::base=0x100000000ULL;c::wireBytes=bytes;c::bodyCount=0;
        c::remote.assign(bytes,0);
        std::vector<uint8_t> wire(bytes,0);
        for(unsigned f=0;f<bytes/512;++f) {
            std::memset(wire.data()+f*512,f+1,480);
            std::memset(wire.data()+f*512+480,42,32);
        }
        c::PublishWirePacket(c::base,{wire.data()},bytes);
        assert(c::queued.empty() && c::remote==wire);
    }
}
'''
    src, exe = tmp_path / "publication.cpp", tmp_path / "publication"
    src.write_text(source)
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "deep_ep/include"), str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=10)
