"""档2实际IO方法包络、独立模式和严格解析；CPU证据不是CCE/设备结果。
Test actual receiver methods with deterministic event endpoints and counter/timing modes.
"""
import importlib
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = runpy.run_path(str(ROOT / 'tests/elastic/test_ep16_receiver_counts.py'))
namespace = types.ModuleType('_ep16_envelope_cpu')
namespace.__path__ = [str(ROOT / 'deep_ep/utils')]
sys.modules[namespace.__name__] = namespace
PARSER = importlib.import_module(namespace.__name__ + '.ep16_receiver_envelopes_parse')


def raw_capture(timed):
    raw = BASE['capture']()
    for core, slots in enumerate(raw):
        slots[7][7] = PARSER.TIMED_TAG if timed else PARSER.COUNTS_TAG
        values = [0] * 16 if core < 24 else [1, 8, 2, 10, 13, 17, 10, 2, 8, 24, 12, 12, 10, 50, 10, 70]
        for i, name in enumerate(PARSER.FIELDS):
            if not timed and name in PARSER.TICK_FIELDS:
                values[i] = 0
        for i, value in enumerate(values, 24):
            slots[i // 8][i % 8] = value
    return raw


@pytest.mark.parametrize('timed', [False, True])
def test_modes_validate_and_cannot_be_misparsed_by_v1(timed):
    raw = raw_capture(timed)
    result = PARSER.parse_receiver_envelope_records(raw, 1e9)
    assert result['envelope_mode'] == ('timed' if timed else 'counts')
    assert result['cores'][24]['receiver_envelopes']['acquire_empty_calls'] == 8
    assert result['cores'][24]['envelopes_per_task']['post_flag_sampled'] == 1
    with pytest.raises(ValueError):
        BASE['PARSER'].parse_receiver_counter_records(raw)
    module = importlib.import_module(namespace.__name__ + '.ll_reference_profile')
    class Tensor:
        def cpu(self):
            return self
        def tolist(self):
            return raw
    trace = module.ReferenceTrace.__new__(module.ReferenceTrace)
    trace.launches, trace.tensor, trace.frequency_hz = 1, Tensor(), 1e9
    trace.complete()
    assert trace.report['format'] == PARSER.FORMAT


@pytest.mark.parametrize('name,value', [('pre_flag_batches', 0), ('post_flag_sampled', 11),
    ('acquire_calls', 9), ('acquire_pending_calls', 3), ('acquire_ticks', 25),
    ('wait_load_calls', 9), ('output_submit_calls', 9)])
def test_reject_corrupt_envelopes(name, value):
    raw = raw_capture(True)
    word = 24 + PARSER.FIELDS.index(name)
    raw[24][word // 8][word % 8] = value
    with pytest.raises(ValueError):
        PARSER.parse_receiver_envelope_records(raw)


def test_reject_mixed_tags_and_counts_with_clocks():
    raw = raw_capture(False)
    raw[0][7][7] = PARSER.TIMED_TAG
    with pytest.raises(ValueError):
        PARSER.parse_receiver_envelope_records(raw)
    raw = raw_capture(False)
    raw[24][28 // 8][28 % 8] = 1
    with pytest.raises(ValueError):
        PARSER.parse_receiver_envelope_records(raw)


def extract_method(header, signature):
    start = header.index(signature)
    brace = header.index('{', start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (header[end] == '{') - (header[end] == '}')
        end += 1
    return header[start:end]


@pytest.mark.parametrize('timed', [0])
def test_actual_io_methods_and_flag_loop_keep_calls_and_no_live_gm_export(tmp_path, timed):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('Requires C++17 compiler')
    stub = tmp_path / 'deep_ep/comm/device_profile.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text('''#pragma once
namespace profile {struct DeviceProfile {
 bool enabled=true;unsigned calls=0,writes=0;uint64_t now=100,words[128]{};
 bool Enabled()const{return enabled;}
 uint64_t Clock(){++calls;return ++now;}
 void Detail(unsigned i,uint64_t v){assert(i<128);words[i]=v;++writes;}
};}
''')
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp').read_text().split('struct ReceiverDeviceIo {', 1)[1]
    methods = '\n'.join(extract_method(header, sig) for sig in [
        '__aicore__ inline void Acquire(', '__aicore__ inline void WaitLoad(',
        '__aicore__ inline void BeginOutput(', '__aicore__ inline void OutputDense(',
        '__aicore__ inline void Record(',
    ])
    loop = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16/receiver_engine.h').read_text()
    body = loop[loop.index('template<bool PrepareIdentity=true,class IO,class Trace,class Output>\n'):]
    body = body[:body.index('template<class IO,class Trace>\n')]
    source = tmp_path / 'io.cpp'
    source.write_text(r'''
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#define __aicore__
#define DEEPEP_LL_REFERENCE_PROFILE
#include <deep_ep/impls/ep/ubx_ep16/stage_profile.hpp>
#include "receiver_diagnostic_mode.hpp"
namespace u=deep_ep::ubx_ep16;
profile::DeviceProfile* active;
namespace AscendC {
 enum class HardEvent {MTE3_MTE2,MTE2_MTE3,V_MTE3,MTE3_V};
 bool signals[4][8]{};unsigned waits[4]{};
 template<HardEvent E>void SetFlag(int id){assert(!signals[int(E)][id]);signals[int(E)][id]=true;}
 template<HardEvent E>void WaitFlag(int id){assert(signals[int(E)][id]);signals[int(E)][id]=false;++waits[int(E)];active->now+=7;}
 template<class T>struct LocalTensor {
  T* p;LocalTensor operator[](unsigned i)const{return {p+i};}
  template<class U>LocalTensor<U>ReinterpretCast()const{return {reinterpret_cast<U*>(p)};}
  T GetValue(unsigned i)const{return p[i];}void SetValue(unsigned i,T v)const{p[i]=v;}
 };
}
namespace deep_ep::ubx_ep16 {
constexpr unsigned kReceiverSlotsPerGroup=1,kReceiverSlots=8,kReceiverGroups=8,kReceiverLoadChannels=8;
constexpr unsigned kSlotBytes=4096,kHiddenBytes=3584,kScaleBytes=112,kReceiverRecordWords=4;
constexpr unsigned kRanks=16,kExpertsPerRank=24,kReceiverSampleCopies=8,kReceiverBatchRows=4;
struct ReceiverLaunchArgs {uint64_t recvBuffer=1;unsigned bs=32,rank=0;};
struct ReceiverUbLayout {unsigned directory=32768,ready=34000,pending=35000,nextPending=36000;};
struct VectorEpoch {};
template<class T>void PrepareReceiverTail(T,unsigned,unsigned,unsigned,unsigned){}
}
struct DispatchContext {uint8_t* expand_x;uint8_t* dynamic_scales;};
unsigned copies=0;
void CopyOutGm(uint64_t dst,AscendC::LocalTensor<uint8_t> src,unsigned n,const u::StageTrace*){
 std::memcpy(reinterpret_cast<void*>(dst),src.p,n);++copies;active->now+=3;
}
struct IO {
 u::StageTrace* stageTrace;AscendC::LocalTensor<uint8_t> workspace;DispatchContext* ctx;
 unsigned pending=0;int ids[8]{},loadReady[8]{},tailReady[8]{};unsigned loadOwner[8]{};
 int tailConsumed=0;bool tailPending=false;
 const u::StageTrace* TrafficTrace()const{return stageTrace;}
 void BeforeTail(){}
 void Load(uint64_t address,unsigned offset,unsigned channel){
  // Deterministic payload bytes; notification retains production586 MTE2_MTE3.
  std::memset(workspace.p+offset,int(address%251),4096);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[channel]);stageTrace->ReceiverLoad();
 }
''' + methods + r'''
};
namespace deep_ep::ubx_ep16 {
template<class I>uint64_t CheckReceiverTasks(I& io,const ReceiverLaunchArgs&,AscendC::LocalTensor<uint8_t>,
 AscendC::LocalTensor<uint32_t> pending,unsigned count,unsigned,VectorEpoch*,const ReceiverUbLayout&){
 uint64_t flags=0;active->now+=11;
 for(unsigned i=0;i<count;++i)if(pending.GetValue(i)%3==0 || io.stageTrace->receiver->values[RcPendingPasses]>1)
  flags|=uint64_t(255)<<(8*i);
 return flags;
}
struct Output {
 IO* io;unsigned Row(unsigned,unsigned row)const{return row;}
 void operator()(unsigned,unsigned offset,unsigned count,const unsigned* rows)const{io->OutputDense(0,offset,count,rows);}
};
''' + body + r'''
}
int main(){
 assert(std::string(deep_ep::receiver_diagnostic_flag(nullptr))=="-DDEEPEP_EP16_RECEIVER_TIMED=0");
 assert(std::string(deep_ep::receiver_diagnostic_flag("counts"))=="-DDEEPEP_EP16_RECEIVER_TIMED=0");
 bool timedRejected=false;try{deep_ep::receiver_diagnostic_flag("timed");}catch(const std::invalid_argument&){timedRejected=true;}assert(timedRejected);
 bool rejected=false;try{deep_ep::receiver_diagnostic_flag("typo");}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 for(unsigned tasks:{0U,1U,7U,8U,9U,17U}){
  std::memset(AscendC::signals,0,sizeof(AscendC::signals));copies=0;
  profile::DeviceProfile sink;active=&sink;uint64_t ticks[32]{},traffic[4]{};
  u::ReceiverCounters counters;u::ReceiverEnvelopes env;
  u::StageTrace trace{&sink,ticks,traffic,false,&counters,&env};
  std::vector<uint8_t>wmem(40000),hidden(tasks*3584),scales(tasks*112);
  DispatchContext ctx{hidden.data(),scales.data()};IO io{&trace,{wmem.data()},&ctx};
  for(unsigned i=0;i<8;++i)io.ids[i]=io.loadReady[i]=io.tailReady[i]=int(i);
  u::ReceiverUbLayout layout;auto w=io.workspace;auto pending=w[layout.pending].ReinterpretCast<uint32_t>();
  auto dir=w[layout.directory].ReinterpretCast<uint32_t>();
  for(unsigned t=0;t<tasks;++t){pending.SetValue(t,t);dir.SetValue(t*4,t);dir.SetValue(t*4+1,t);dir.SetValue(t*4+2,0);dir.SetValue(t*4+3,0);}
  trace.Mark(u::profile::PlanEnd,tasks,tasks);
  u::CopyReceiverPayloads<false>(io,u::ReceiverLaunchArgs{},w,layout,tasks,trace,0,nullptr,u::Output{&io});
  assert(counters.values[u::RcIssued]==tasks && counters.values[u::RcPayloadLoads]==tasks);
  assert(env.values[u::ReAcquireCalls]==tasks && env.values[u::ReWaitLoadCalls]==tasks && env.values[u::ReOutputCalls]==tasks);
  assert(env.values[u::ReAcquirePendingCalls]==(tasks>8?tasks-8:0));
  assert(env.values[u::ReAcquireEmptyCalls]==(tasks<8?tasks:8));
  assert(env.values[u::RePreFlagBatches]+env.values[u::RePostFlagBatches]==counters.values[u::RcScanBatches]);
  assert(env.values[u::RePreFlagSampled]+env.values[u::RePostFlagSampled]==counters.values[u::RcSampledTasks]);
  unsigned scanCalls=unsigned(counters.values[u::RcScanBatches]);
  // Original points: PlanEnd,WatchBegin,WatchEnd plus first-ready if nonempty.
  assert(sink.calls==3U+(tasks?1U:0U)+(u::kReceiverTimed?2U*(3U*tasks+scanCalls):0U));
  assert(copies==2*tasks && sink.writes==0);
  for(unsigned t=0;t<tasks;++t){
   const uint8_t expected=uint8_t((1ULL+uint64_t(t)*4096ULL)%251ULL);
   for(unsigned b=0;b<3584;++b)assert(hidden[t*3584+b]==expected);
   for(unsigned b=0;b<112;++b)assert(scales[t*112+b]==expected);
  }
  if(u::kReceiverTimed && tasks){assert(env.values[u::ReWaitLoadTicks]>=7*tasks && env.values[u::ReOutputTicks]>=6*tasks);}
  if(!u::kReceiverTimed)for(unsigned i:{u::RePreFlagTicks,u::RePostFlagTicks,u::ReAcquireTicks,u::ReAcquirePendingTicks,u::ReAcquireEmptyTicks,u::ReWaitLoadTicks,u::ReOutputTicks})assert(env.values[i]==0);
  trace.Export();assert(sink.words[63]==(u::kReceiverTimed?u::kReceiverEnvelopeTimedTag:u::kReceiverEnvelopeCountsTag));
  for(unsigned i=0;i<16;++i)assert(sink.words[24+i]==env.values[i]);
  // Consume residual notifications only in the mock cleanup, not in the tested loop.
  for(unsigned i=0;i<8;++i)if(io.pending&(1U<<i))AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(io.ids[i]);
 }
}
''')
    binary = tmp_path / 'io'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-DDEEPEP_EP16_RECEIVER_TIMED=' + str(timed), '-I', str(tmp_path),
                    '-I', str(ROOT / 'deep_ep/include'), '-I', str(ROOT / 'csrc/kernels/ep'),
                    str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize('timed', [0])
def test_actual_finish_publishes_new_fields_without_extending_record(tmp_path, timed):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('Requires a C++17 compiler')
    stub = tmp_path / 'deep_ep/common/compiled.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text('''#pragma once
#include <cstdint>
#include <cassert>
#define __aicore__
#define __gm__
namespace AscendC {
 enum class MemDsbT{DDR};inline unsigned GetBlockIdx(){return 24;}
 inline unsigned GetBlockNum(){return 56;}inline uint64_t GetSystemCycle(){return 100;}
 template<MemDsbT>void DataSyncBarrier(){}
}
inline unsigned lastByte=0;
inline void dcci_cachelines(uint8_t*,unsigned length){lastByte=length;}
''')
    source = tmp_path / 'finish.cpp'
    source.write_text('''#define DEEPEP_LL_REFERENCE_PROFILE
#include <vector>
#include <deep_ep/impls/ep/ubx_ep16/stage_profile.hpp>
int main(){
 namespace u=deep_ep::ubx_ep16;
 std::vector<uint64_t> words(56U*640U,0xabc);
 profile::DeviceProfile sink;sink.Init(reinterpret_cast<uint8_t*>(words.data()));
 uint64_t ticks[32]{},traffic[4]{};u::ReceiverCounters counts;u::ReceiverEnvelopes env;
 for(unsigned i=0;i<16;++i)env.values[i]=i+100U;
 u::StageTrace trace{&sink,ticks,traffic,false,&counts,&env};trace.Export();sink.Finish(0,16,32);
 const auto* w=words.data()+24U*640U;
 for(unsigned i=0;i<16;++i)assert(w[24+i]==100U+i);
 assert(w[63]==(u::kReceiverTimed?u::kReceiverEnvelopeTimedTag:u::kReceiverEnvelopeCountsTag));
 assert(lastByte==1023 && w[128]==0xabc && w[639]==0xabc && w[-1]==0xabc);
}
''')
    binary = tmp_path / 'finish'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-DDEEPEP_EP16_RECEIVER_TIMED=' + str(timed), '-I', str(tmp_path),
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
