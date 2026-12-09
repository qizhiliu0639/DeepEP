"""CPU C++ syntax/API-shape check. This is NOT a CANN build or device validation."""
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[2]

def test_wave_headers_cpu_api_shape(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for CPU signature check")
    source = tmp_path / "wave.cpp"
    source.write_text('#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>\n')
    subprocess.run([compiler, "-D__CCE_KT_TEST__", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    "-I" + str(Path(__file__).parent / "wave_device_stubs"),
                    "-I" + str(ROOT / "deep_ep/include"), str(source)], check=True,
                   capture_output=True, text=True)


def test_quiet_covers_ro_tail_once_per_shared_queue(tmp_path):
    """Execute actual UrmaBatch control flow against a counting SDK stub."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required")
    source = tmp_path / "quiet.cpp"
    source.write_text(r'''
#include <cassert>
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_transport.hpp>
using namespace deep_ep::ep16_wave;
int main() {
    alignas(64) uint8_t scratch[kUrmaScratch]{};
    UrmaBatch u;
    u.Init(0x100000,0,3,0,{reinterpret_cast<uintptr_t>(scratch)},Layout(Topology::Direct));
    // Different endpoints alias one physical SQ: exactly one tail SO.
    u.EnqueuePut(4,0,0x200000,kRowBytes);
    u.EnqueuePut(5,0,0x200000,kRowBytes);
    u.QuietAll(); assert(wave_stub::so==1 && wave_stub::quiets==1);
    u.QuietAll(); assert(wave_stub::so==1);
    // A Wave SO through an alias already covers all prior shared-SQ RO.
    u.ExpectWaves(5,1);
    u.EnqueuePut(4,0,0x200000,kRowBytes);
    u.PublishWave(5,128,1,{});
    u.QuietAll(); assert(wave_stub::so==2);
    // Re-dirty that same SQ after the Wave and add an independent SQ.
    u.EnqueuePut(5,0,0x200000,kRowBytes);
    u.EnqueuePut(8,0,0x200000,kRowBytes);
    u.QuietAll(); assert(wave_stub::so==4);
    // Wrap the SQ and exercise the credit SO while accumulating RO only.
    for(unsigned n=0;n<1100;++n) u.EnqueuePut(4,0,0x200000,kRowBytes);
    u.QuietAll(); assert(wave_stub::so>=6);
}
''')
    binary = tmp_path / "quiet"
    subprocess.run([compiler, "-D__CCE_KT_TEST__", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I" + str(Path(__file__).parent / "wave_device_stubs"),
                    "-I" + str(ROOT / "deep_ep/include"), str(source), "-o", str(binary)],
                   check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)


def test_wave_header_host_pass_hides_sdk_device_types(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required")
    source = tmp_path / "host.cpp"
    source.write_text('#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>\n')
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    "-I" + str(Path(__file__).parent / "wave_device_stubs"),
                    "-I" + str(ROOT / "deep_ep/include"), str(source)], check=True,
                   capture_output=True, text=True)


def test_batched_ready_checks_use_only_required_epoch_slots(tmp_path):
    """Run actual ready predicates with memory-backed DMA; no pipeline emulation."""
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ required')
    stubs=tmp_path/'stubs'
    shutil.copytree(Path(__file__).parent/'wave_device_stubs',stubs)
    header=stubs/'kernel_operator.h'
    text=header.read_text().replace('#include <cstdlib>', '#include <cstdlib>\n#include <cstring>\ninline unsigned dma_reads=0, wide_reads=0;')
    text=text.replace('void SetGlobalBuffer(T*,uint32_t=0){}', 'T* p=nullptr; void SetGlobalBuffer(T* q,uint32_t=0){p=q;}')
    text=text.replace('void DataCopy(LocalTensor<T>,GlobalTensor<T>,uint32_t){}',
                      'void DataCopy(LocalTensor<T> dst,GlobalTensor<T> src,uint32_t n){++dma_reads;wide_reads+=n*sizeof(T)>32;std::memcpy(reinterpret_cast<void*>(dst.p),src.p,n*sizeof(T));}')
    text=text.replace('void DataCopy(GlobalTensor<T>,LocalTensor<T>,uint32_t){}',
                      'void DataCopy(GlobalTensor<T> dst,LocalTensor<T> src,uint32_t n){std::memcpy(dst.p,reinterpret_cast<void*>(src.p),n*sizeof(T));}')
    header.write_text(text)
    source=tmp_path/'ready.cpp'
    source.write_text(r'''
#include <cassert>
#define private public
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>
#undef private
using namespace deep_ep::ep16_wave;
int main() {
    alignas(128) static uint8_t memory[2*1024*1024]{};
    alignas(128) uint64_t snapshot[56*128/8]{};
    Config config{}; config.sendCores=9; config.incomingCount[1]=2;
    Link incoming[2]={{4,1,3,1},{15,0,8,1}};
    Kernel k; k.c_=&config; k.incoming_=incoming; k.base_=reinterpret_cast<uint64_t>(memory);
    k.l_.control=0; k.status_={reinterpret_cast<uintptr_t>(snapshot)}; k.epoch_=7; k.bank_=1;
    auto set=[&](uint64_t address,uint64_t value){*reinterpret_cast<uint64_t*>(memory+address)=value;};
    // Ignore unrelated peers/lanes; reject an epoch-2 slot even when another
    // required slot is already newer. One immutable snapshot per predicate.
    set(k.l_.Wave(1,1,4,1,15),8);set(k.l_.Wave(1,1,15,0,15),5);
    assert(!k.ScanIncoming(1,15) && dma_reads==1);
    set(k.l_.Wave(1,1,15,0,15),7);
    assert(k.ScanIncoming(1,15) && dma_reads==2);
    assert(k.ScanIncoming(0,15) && dma_reads==2);
    // Sender slots are unused and stay zero; every reducer slot is required.
    for(unsigned core=10;core<56;++core)set(k.l_.PartialDone(1,core,15),7);
    assert(k.CoresReady(k.base_+k.l_.PartialDone(1,0,15),10) && dma_reads==3);
    set(k.l_.PartialDone(1,55,15),6);
    assert(!k.CoresReady(k.base_+k.l_.PartialDone(1,0,15),10) && dma_reads==4);
    for(unsigned core=9;core<56;++core)set(k.l_.ConsumerDone(1,core),7);
    assert(k.CoresReady(k.base_+k.l_.ConsumerDone(1,0),9) && dma_reads==5);
    set(k.l_.ConsumerDone(1,9),5);
    assert(!k.CoresReady(k.base_+k.l_.ConsumerDone(1,0),9) && dma_reads==6);
    alignas(32) uint64_t marker[4]{};
    k.marker_={reinterpret_cast<uintptr_t>(marker)}; k.epochMarker_={reinterpret_cast<uintptr_t>(marker)};
    for(unsigned i=0;i<4;++i)marker[i]=7;
    k.core_=9;k.waves_=1;
    config.topology=uint32_t(Topology::Group4);
    set(k.l_.Wave(1,1,4,1,0),7);set(k.l_.Wave(1,1,15,0,0),7);
    for(unsigned core=11;core<56;++core)set(k.l_.PartialDone(1,core,0),7);
    // The coordinator has no partial slot. Only actual compute writers join;
    // stale summaries do not authorize another replay.
    set(k.l_.PartialWaveReady(1,0),5);
    k.ProgressReady();
    assert(k.IncomingReady(0,0) && k.IncomingReady(1,0) && !k.PartialReady(0));
    set(k.l_.PartialDone(1,10,0),7);k.ProgressReady();assert(k.PartialReady(0));
    unsigned wide=wide_reads; k.core_=3;
    assert(k.IncomingReady(0,0) && k.IncomingReady(1,0) && k.PartialReady(0));
    assert(wide_reads==wide);  // followers use 32B reads, never 4/7KiB snapshots
    k.epoch_=9;
    assert(!k.IncomingReady(1,0) && !k.PartialReady(0));
    // Single-Link stages retain the coordinator ordering path.
    config.incomingCount[1]=1;config.topology=uint32_t(Topology::Direct);
    set(k.l_.WaveReady(1,1,0),7);
    set(k.l_.Wave(1,1,4,1,0),9);
    wide=wide_reads;assert(!k.IncomingReady(1,0));
    assert(wide_reads==wide);
    for(unsigned i=0;i<4;++i) k.epochMarker_.SetValue(i,9);
    k.core_=9;k.readyWaves_[1]=0;k.ProgressReady();
    assert(k.readyWaves_[1]==1 && wide_reads>wide);
    k.core_=3;assert(k.IncomingReady(1,0));
}
''')
    binary=tmp_path/'ready'
    subprocess.run([compiler,'-D__CCE_KT_TEST__','-std=c++17','-Wall','-Wextra','-Werror',
                    '-I'+str(stubs),'-I'+str(ROOT/'deep_ep/include'),'-I'+str(ROOT/'csrc'),str(source),'-o',str(binary)],
                   check=True,capture_output=True,text=True)
    subprocess.run([str(binary)],check=True,capture_output=True,text=True)


def test_compute_pipeline_reuses_slots_across_ranges_and_drains_before_publish(tmp_path):
    """Execute production ComputeRange; defer GM stores until their completion token."""
    compiler=shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ required')
    stubs=tmp_path/'pipeline-stubs'
    shutil.copytree(Path(__file__).parent/'wave_device_stubs',stubs)
    header=stubs/'kernel_operator.h'
    text=header.read_text().replace('#include <cstdlib>', r'''#include <cstdlib>
#include <cassert>
#include <cstring>
#include <vector>
struct PendingWrite {void* dst;const void* src;size_t bytes;};
inline std::vector<PendingWrite> stores;
inline size_t flushed=0, targets[32][8]{};
inline bool tokens[32][8]{};
inline unsigned metadata_reads=0, remote_reads=0;
inline void complete(size_t n) {
    for(;flushed<n;++flushed)std::memcpy(stores[flushed].dst,stores[flushed].src,stores[flushed].bytes);
}
''')
    text=text.replace('void SetGlobalBuffer(T*,uint32_t=0){} void SetL2CacheHint(CacheMode){}',
                      'T* p=nullptr;bool bypass=false;void SetGlobalBuffer(T* q,uint32_t=0){p=q;}void SetL2CacheHint(CacheMode){bypass=true;}')
    text=text.replace('template<HardEvent> void SetFlag(event_t){} template<HardEvent> void WaitFlag(event_t){}',r'''
template<HardEvent E> void SetFlag(event_t id){assert(!tokens[int(E)][id]);tokens[int(E)][id]=true;targets[int(E)][id]=stores.size();}
template<HardEvent E> void WaitFlag(event_t id){assert(tokens[int(E)][id]);if constexpr(E==HardEvent::MTE3_S || E==HardEvent::MTE3_V || E==HardEvent::MTE3_MTE2)complete(targets[int(E)][id]);tokens[int(E)][id]=false;}
''')
    text=text.replace('void DataCopy(GlobalTensor<T>,LocalTensor<T>,uint32_t){}',
                      'void DataCopy(GlobalTensor<T> dst,LocalTensor<T> src,uint32_t n){stores.push_back({dst.p,reinterpret_cast<void*>(src.p),n*sizeof(T)});}')
    text=text.replace('void DataCopy(LocalTensor<T>,GlobalTensor<T>,uint32_t){}',r'''void DataCopy(LocalTensor<T> dst,GlobalTensor<T> src,uint32_t n){
    if(n*sizeof(T)==(64*1024/160)*160 || n*sizeof(T)==3*160){++metadata_reads;assert(!src.bypass);}
    else {assert(n*sizeof(T)==7168);remote_reads+=src.bypass;}
    std::memcpy(reinterpret_cast<void*>(dst.p),src.p,n*sizeof(T));}''')
    text=text.replace('void Duplicate(LocalTensor<T>,T,uint32_t){}',
                      'void Duplicate(LocalTensor<T> dst,T x,uint32_t n){for(unsigned i=0;i<n;++i)dst.SetValue(i,x);}')
    text=text.replace('void Muls(LocalTensor<T>,LocalTensor<T>,T,uint32_t){}',
                      'void Muls(LocalTensor<T> dst,LocalTensor<T> src,T x,uint32_t n){for(unsigned i=0;i<n;++i)dst.SetValue(i,src.GetValue(i)*x);}')
    text=text.replace('void Add(LocalTensor<T>,LocalTensor<T>,LocalTensor<T>,uint32_t){}',
                      'void Add(LocalTensor<T> dst,LocalTensor<T> a,LocalTensor<T> b,uint32_t n){for(unsigned i=0;i<n;++i)dst.SetValue(i,a.GetValue(i)+b.GetValue(i));}')
    text+=r'''
namespace AscendC {
inline float widen(uint16_t x){uint32_t bits=uint32_t(x)<<16;float f;std::memcpy(&f,&bits,4);return f;}
inline uint16_t narrow(float x){uint32_t bits;std::memcpy(&bits,&x,4);return uint16_t((bits+0x7fff+((bits>>16)&1))>>16);}
inline void Cast(LocalTensor<float> dst,LocalTensor<bfloat16_t> src,RoundMode,uint32_t n){for(unsigned i=0;i<n;++i)dst.SetValue(i,widen(src.GetValue(i).value));}
inline void Cast(LocalTensor<bfloat16_t> dst,LocalTensor<float> src,RoundMode,uint32_t n){for(unsigned i=0;i<n;++i)dst.SetValue(i,{narrow(src.GetValue(i))});}
}
'''
    header.write_text(text)
    source=tmp_path/'pipeline.cpp'
    source.write_text(r'''
#include <cassert>
#include <cstring>
#include <vector>
#include "runtime/ep16_wave_bound_plan.hpp"
#define private public
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>
#undef private
using namespace deep_ep::ep16_wave;
int main() {
    alignas(128) static uint8_t ub[kKernelUbBytes]{},memory[8*1024*1024]{};
    const unsigned nTasks=kTaskBatch+3;
    std::vector<bfloat16_t> expert(8*kHidden),output(nTasks*kHidden);
    std::vector<Task> tasks(nTasks);
    Kernel k;k.ub_={reinterpret_cast<uintptr_t>(ub)};k.taskDescriptor_=k.ub_[kTaskUb];
    k.base_=reinterpret_cast<uint64_t>(memory);k.expert_=reinterpret_cast<uint64_t>(expert.data());
    k.output_=reinterpret_cast<uint64_t>(output.data());k.bank_=1;
    k.l_.direct=128;k.l_.directBank=8*kRowBytes;k.l_.relayBank=0;k.l_.foldBank=0;k.l_.returnBank=0;
    k.l_.stage=128+2*k.l_.directBank;k.l_.stageBank=nTasks*kRowBytes;
    auto fill=[&](){
        for(unsigned r=0;r<8;++r)for(unsigned j=0;j<kHidden;++j)
            expert[r*kHidden+j]={narrow((int(j%13)-6)*.25f+r*.125f)};
        std::memcpy(memory+k.l_.direct+k.l_.directBank,expert.data(),8*kRowBytes);
    };
    auto clean=[](){assert(flushed==stores.size());for(auto& row:tokens)for(bool token:row)assert(!token);};
    Range range{0,nTasks};fill();
    deepep::wave_host::BoundBanks bound;
    auto bind=[&](bool final){
        deepep::wave_host::Plan plan;plan.tasks=tasks;plan.taskRanges.resize(32);
        for(unsigned i=0;i<32;++i)plan.taskRanges[i]={unsigned(i<(final?16:0)?0:nTasks),0};
        if(final)for(unsigned i=0;i<16;++i)plan.taskRanges[i]={0,0};
        plan.taskRanges[final?16:0]={0,nTasks};
        bound=deepep::wave_host::BindBanks(plan,k.l_,k.base_,{});
        k.tasks_=bound.tasks.data()+nTasks;
    };
    // Raw tasks cross the bounded descriptor-cache tail and repeatedly reuse both
    // pending output slots. Preserve all BF16 bits, including zero and NaN.
    for(unsigned r=0;r<8;++r){expert[r*kHidden]={0x8000};expert[r*kHidden+1]={uint16_t(0x7fc1+r)};}
    std::memcpy(memory+k.l_.direct+k.l_.directBank,expert.data(),8*kRowBytes);
    for(unsigned i=0;i<nTasks;++i){auto& t=tasks[i];t.count=1;t.inputs[0]={i%2?k.l_.direct+(i%8)*kRowBytes:i%8,1.f,unsigned(!(i%2))};t.destination=k.l_.stage+i*kRowBytes;}
    bind(false);k.InitOutputs();k.ComputeRange(&range,false);k.FinishOutputs();clean();
    for(unsigned i=0;i<nTasks;++i)assert(!std::memcmp(memory+k.l_.stage+k.l_.stageBank+i*kRowBytes,expert.data()+(i%8)*kHidden,kRowBytes));
    // Exact ordered FP32 mul/add, count zero, all ring tails and refill paths.
    fill();const unsigned counts[10]={0,1,3,4,5,8,1,8,3,5};
    for(unsigned i=0;i<nTasks;++i){auto& t=tasks[i];t.count=counts[i%10];t.destination=i;
        for(unsigned n=0;n<t.count;++n)t.inputs[n]={n%2?k.l_.direct+n*kRowBytes:n,float(n+1)/32.f,unsigned(!(n%2))};}
    bind(true);k.InitOutputs();k.ComputeRange(&range,true);k.FinishOutputs();clean();
    for(unsigned i=0;i<nTasks;++i)for(unsigned j=0;j<kHidden;++j){float sum=0;
        for(unsigned n=0;n<counts[i%10];++n){const float product=widen(expert[n*kHidden+j].value)*float(n+1)/32.f;sum=n?sum+product:product;}
        assert(output[i*kHidden+j].value==narrow(sum));}
    assert(metadata_reads==4 && remote_reads>0);
    Range empty{0,0};k.InitOutputs();k.ComputeRange(&empty,true);k.FinishOutputs();clean();assert(metadata_reads==4);
    // A partial range can alternate raw BF16 passthrough and weighted rows.
    // Reusing an output slot changes its writer from MTE2 to Vector and back.
    for(unsigned i=0;i<nTasks;++i){auto& t=tasks[i];t.count=(i%3==0 ? 1 : 3);t.destination=k.l_.stage+i*kRowBytes;
        for(unsigned n=0;n<t.count;++n)t.inputs[n]={n%2?k.l_.direct+n*kRowBytes:n,t.count==1?1.f:float(n+1)/32.f,unsigned(!(n%2))};}
    bind(false);k.InitOutputs();k.ComputeRange(&range,false);k.FinishOutputs();clean();
    for(unsigned i=0;i<nTasks;++i)for(unsigned j=0;j<kHidden;++j){float sum=0;
        for(unsigned n=0;n<tasks[i].count;++n){float product=widen(expert[n*kHidden+j].value)*tasks[i].inputs[n].weight;sum=n?sum+product:product;}
        assert(reinterpret_cast<bfloat16_t*>(memory+k.l_.stage+k.l_.stageBank+i*kRowBytes)[j].value==narrow(sum));}
    assert(metadata_reads==6);
    // Restore three final tasks before exercising the immutable whole cache.
    for(unsigned i=0;i<3;++i){auto& t=tasks[i];t.count=counts[i];t.destination=i;
        for(unsigned n=0;n<t.count;++n)t.inputs[n]={n%2?k.l_.direct+n*kRowBytes:n,float(n+1)/32.f,unsigned(!(n%2))};}
    // A fitting whole-core descriptor set is normalized once, then reused
    // across ranges without another GM read or another bank translation.
    Config config{};config.sendCores=9;k.c_=&config;k.core_=10;
    Range ranges[32]{};
    for(unsigned i=17;i<32;++i)ranges[i]={3,0};
    ranges[16]={0,3};k.ranges_=ranges;
    deepep::wave_host::Plan small;small.tasks.assign(tasks.begin(),tasks.begin()+3);
    small.taskRanges.assign(ranges,ranges+32);
    auto smallBound=deepep::wave_host::BindBanks(small,k.l_,k.base_,{});
    config.taskCount=3;config.sendCount=0;
    Send dummy{};k.sends_=&dummy;k.tasks_=smallBound.tasks.data();k.SelectBankDescriptors();
    assert(k.tasks_==smallBound.tasks.data()+3);k.CacheDescriptors();
    assert(k.descriptorsCached_ && metadata_reads==7);
    k.InitOutputs();
    for(unsigned repeat=0;repeat<2;++repeat)k.ComputeRange(ranges+16,true);
    k.FinishOutputs();clean();
    assert(metadata_reads==7);
    for(unsigned i=0;i<3;++i)for(unsigned j=0;j<kHidden;++j){float sum=0;
        for(unsigned n=0;n<counts[i];++n){float product=widen(expert[n*kHidden+j].value)*float(n+1)/32.f;sum=n?sum+product:product;}
        assert(output[i*kHidden+j].value==narrow(sum));}

}
''')
    binary=tmp_path/'pipeline'
    subprocess.run([compiler,'-D__CCE_KT_TEST__','-std=c++17','-Wall','-Wextra','-Werror','-ffp-contract=off',
                    '-I'+str(stubs),'-I'+str(ROOT/'deep_ep/include'),'-I'+str(ROOT/'csrc'),str(source),'-o',str(binary)],
                   check=True,capture_output=True,text=True)
    subprocess.run([str(binary)],check=True,capture_output=True,text=True)


def test_async_epoch_marker_is_immutable_until_coordinator_drain(tmp_path):
    """Execute PublishEpoch while Ready overwrites separate scratch; defer DMA."""
    compiler=shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ required')
    stubs=tmp_path/'epoch-stubs';shutil.copytree(Path(__file__).parent/'wave_device_stubs',stubs)
    header=stubs/'kernel_operator.h';text=header.read_text()
    text=text.replace('#include <cstdlib>',r'''#include <cstdlib>
#include <cstring>
#include <vector>
struct Pending {void* dst;const void* src;size_t bytes;};
inline std::vector<Pending> pending;inline unsigned drains=0;
''')
    text=text.replace('void SetGlobalBuffer(T*,uint32_t=0){}','T* p=nullptr;void SetGlobalBuffer(T* q,uint32_t=0){p=q;}')
    text=text.replace('template<HardEvent> void SetFlag(event_t){} template<HardEvent> void WaitFlag(event_t){}',r'''
template<HardEvent> void SetFlag(event_t){}
template<HardEvent E> void WaitFlag(event_t){if constexpr(E==HardEvent::MTE3_S){++drains;for(auto p:pending)std::memcpy(p.dst,p.src,p.bytes);pending.clear();}}
''')
    text=text.replace('void DataCopy(GlobalTensor<T>,LocalTensor<T>,uint32_t){}',
                      'void DataCopy(GlobalTensor<T> dst,LocalTensor<T> src,uint32_t n){pending.push_back({dst.p,reinterpret_cast<void*>(src.p),n*sizeof(T)});}')
    text=text.replace('void DataCopy(LocalTensor<T>,GlobalTensor<T>,uint32_t){}',
                      'void DataCopy(LocalTensor<T> dst,GlobalTensor<T> src,uint32_t n){std::memcpy(reinterpret_cast<void*>(dst.p),src.p,n*sizeof(T));}')
    header.write_text(text)
    source=tmp_path/'epoch.cpp';source.write_text(r'''
#include <cassert>
#define private public
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_kernel.hpp>
#undef private
using namespace deep_ep::ep16_wave;
int main(){
 alignas(32) uint64_t stable[4]={13,13,13,13},scratch[4]{},first[4]{},second[4]{},old[4]={7,7,7,7};
 Kernel k;k.epochMarker_={reinterpret_cast<uintptr_t>(stable)};k.marker_={reinterpret_cast<uintptr_t>(scratch)};
 k.PublishEpoch(reinterpret_cast<uint64_t>(first));assert(!first[0] && drains==0);
 assert(!Ready(k.marker_,reinterpret_cast<uint64_t>(old),13));
 k.PublishEpoch(reinterpret_cast<uint64_t>(second));
 for(unsigned i=0;i<4;++i)scratch[i]=99;
 assert(!second[0] && drains==0);
 Fence<HardEvent::MTE3_S>();assert(drains==1 && pending.empty());
 for(unsigned i=0;i<4;++i)assert(first[i]==13 && second[i]==13);
}
''')
    binary=tmp_path/'epoch'
    subprocess.run([compiler,'-D__CCE_KT_TEST__','-std=c++17','-Wall','-Wextra','-Werror','-I'+str(stubs),'-I'+str(ROOT/'deep_ep/include'),str(source),'-o',str(binary)],check=True,capture_output=True,text=True)
    subprocess.run([str(binary)],check=True,capture_output=True,text=True)


def test_wave_batches_cover_aliases_last_cqe_and_counter_wrap(tmp_path):
    """Execute production WQE builder/ring control, not network ordering semantics."""
    source = tmp_path / 'batch.cpp'
    source.write_text(r'''
#include <cassert>
#include <cstdint>
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_transport.hpp>
using namespace deep_ep::ep16_wave;
int main() {
    alignas(64) uint8_t scratch[kUrmaScratch]{};
    wave_vf_observer=[](){if(!wave_stub::in_flight.empty())++wave_stub::overlapped_builds;};
    UrmaBatch u;
    u.Init(0x100000,0,3,0,{reinterpret_cast<uintptr_t>(scratch)},Layout(Topology::Direct));
    // Multiple logical Links/stages alias one physical SQ. Only the last
    // marker across all of them requests a CQE.
    u.ExpectWaves(4,2);u.ExpectWaves(5,1);
    for(unsigned i=0;i<31;++i)u.EnqueuePut(4,128+i*32,0x200000+i*32,kRowBytes);
    u.PublishWave(4,4096,1,{});
    assert(wave_stub::doorbells==1 && wave_stub::unsignaled_so==1 && wave_stub::so==0);
    for(unsigned i=0;i<63;++i)u.EnqueuePut(5,8192+i*32,0x300000+i*32,kRowBytes);
    u.PublishWave(5,16384,1,{});
    assert(wave_stub::doorbells==3 && wave_stub::unsignaled_so==2 && wave_stub::so==0);
    assert(wave_stub::queue(4).cqe_cnt==0);
    // Every request, including lanes 32..63, was built and copied.
    for(unsigned i=0;i<63;++i) {
        assert(wave_stub::posted_destinations[32+i]==8192+i*32);
        assert(wave_stub::posted_sizes[32+i]==kRowBytes);
        assert(wave_stub::posted_headers[32+i]==0);
    }
    assert(wave_stub::posted_sizes[95]==8 && wave_stub::posted_destinations[95]==16384);
    u.PublishWave(4,32768,1,{});
    assert(wave_stub::so==1 && wave_stub::queue(4).cqe_cnt==1);
    u.QuietAll();assert(wave_stub::so==1);
    assert(wave_stub::queue(4).sq_tail==wave_stub::queue(4).sq_head);
    // A full 32-RO batch rings immediately, before any later enqueue or marker.
    u.ExpectWaves(8,1);
    const unsigned bells=wave_stub::doorbells;
    for(unsigned i=0;i<32;++i)u.EnqueuePut(8,65536+i*32,0x400000+i*32,kRowBytes);
    assert(wave_stub::doorbells==bells+1 && wave_stub::in_flight.empty());
    assert(wave_stub::so==1);
    u.PublishWave(8,131072,1,{});u.QuietAll();assert(wave_stub::so==2);
    // Ring-storage and unsigned producer/CQE counter wrap in the same batch.
    auto& q=wave_stub::queue(4);
    q.sq_head=q.sq_tail=UINT32_MAX-20;
    q.cqe_cnt=q.cq_tail=UINT32_MAX;
    wave_stub::accounted[1]=UINT32_MAX;wave_stub::covered[1]=q.sq_head;
    u.ExpectWaves(4,1);const unsigned before=wave_stub::copies;
    for(unsigned i=0;i<63;++i)u.EnqueuePut(4,262144+i*32,0x500000+i*32,kRowBytes);
    u.PublishWave(4,524288,1,{});u.QuietAll();
    assert(wave_stub::copies==before+3 && q.sq_head==43 && q.sq_tail==43);
    assert(q.cqe_cnt==0 && q.cq_tail==0);
    // RO-only pressure still reserves a same-SQ signaled completion, drains,
    // and can continue posting without overwriting live WQEs.
    const unsigned signals=wave_stub::so;
    for(unsigned i=0;i<2200;++i)u.EnqueuePut(4,i*32,0x600000,kRowBytes);
    u.QuietAll();assert(wave_stub::so>=signals+3);
    assert(q.sq_head==q.sq_tail);
    assert(wave_stub::overlapped_builds==0);
    assert(wave_stub::max_pending_copies==1); // each wrapped segment completes before the next
    assert(wave_stub::in_flight.empty());
    for(auto e:wave_stub::copy_events)assert(e==EVENT_ID5);
}
''')
    binary = tmp_path / 'batch'
    subprocess.run(['g++', '-D__CCE_KT_TEST__', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-I'+str(Path(__file__).parent/'wave_device_stubs'),
                    '-I'+str(ROOT/'deep_ep/include'),str(source),'-o',str(binary)],
                   check=True,capture_output=True,text=True)
    subprocess.run([str(binary)],check=True,capture_output=True,text=True)
