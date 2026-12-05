"""接收档1的CPU模型、解析及真实record发布范围；不宣称CCE或设备通过。
CPU contracts for counter schema, partial-ready rescans and reference-record flush.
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
LEGACY = runpy.run_path(str(ROOT / 'tests/elastic/test_ep16_stage_profile_parse.py'))
namespace = types.ModuleType('_ep16_receiver_cpu')
namespace.__path__ = [str(ROOT / 'deep_ep/utils')]
sys.modules[namespace.__name__] = namespace
PARSER = importlib.import_module(namespace.__name__ + '.ep16_receiver_counts_parse')


def capture():
    raw = LEGACY['capture']()
    for core, slots in enumerate(raw):
        slots[7][7] = PARSER.TAG
        values = [0] * 16 if core < 24 else [10, 10, 3, 18, 10, 2, 1, 3, 10, 10, 10, 0, 0, 0, 0, 10]
        for i, value in enumerate(values, 8):
            slots[i // 8][i % 8] = value
    return raw


def test_new_tag_preserves_stages_and_rejects_legacy_interpretation():
    raw = capture()
    result = PARSER.parse_receiver_counter_records(raw, 1e9)
    assert result['format'] == 'ep16-receiver-counts-v1'
    assert not LEGACY['PARSER']['is_stage_capture'](raw)
    with pytest.raises(ValueError):
        LEGACY['PARSER']['parse_stage_records'](raw)
    with pytest.raises(ValueError):
        PARSER.parse_receiver_counter_records(LEGACY['capture']())
    assert result['cores'][24]['per_task']['sampled_tasks'] == 1.8
    assert result['cores'][24]['stage_ticks_per_task']['receive_poll_load_output'] == 29.9
    assert result['cores'][0]['per_task'] is None
    assert len(result['records']) == len(LEGACY['PARSER']['parse_stage_records'](LEGACY['capture']())['records'])


@pytest.mark.parametrize('counter,value', [('issued', 9), ('payload_loads', 11),
    ('output_calls', 9), ('output_count1', 9), ('output_count2', 1),
    ('ready_hits', 9), ('sampled_tasks', 9), ('pending_rescans', 0), ('ready_chunks', 2)])
def test_reject_inconsistent_observations(counter, value):
    raw = capture()
    word = 8 + PARSER.COUNTERS.index(counter)
    raw[24][word // 8][word % 8] = value
    with pytest.raises(ValueError):
        PARSER.parse_receiver_counter_records(raw)


def test_empty_receiver_has_no_per_task_time_and_sender_counters_are_rejected():
    raw = capture()
    for word in range(8, 24):
        raw[24][word // 8][word % 8] = 0
    raw[24][113 // 8][113 % 8] = 0  # no first_data_ready on empty receiver
    result = PARSER.parse_receiver_counter_records(raw)
    assert result['cores'][24]['per_task'] is None
    assert result['cores'][24]['stage_ticks_per_task'] is None
    raw[0][1][0] = 1
    with pytest.raises(ValueError):
        PARSER.parse_receiver_counter_records(raw)


def test_actual_device_profile_finish_keeps_counts_inside_published_header(tmp_path):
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
 enum class MemDsbT { DDR };
 inline unsigned GetBlockIdx(){return 0;}
 inline unsigned GetBlockNum(){return 56;}
 inline uint64_t clocks=0;
 inline uint64_t GetSystemCycle(){return ++clocks;}
 template<MemDsbT> inline void DataSyncBarrier(){}
}
inline unsigned flushed=0;
inline void dcci_cachelines(uint8_t*,unsigned last){flushed=last;}
''')
    source = tmp_path / 'counts.cpp'
    source.write_text('''#define DEEPEP_LL_REFERENCE_PROFILE
#include <deep_ep/impls/ep/ubx_ep16/stage_profile.hpp>
int main(){
 namespace u=deep_ep::ubx_ep16;
 uint64_t words[640]{}, ticks[32]{}, traffic[4]{};
 profile::DeviceProfile sink;sink.Init(reinterpret_cast<uint8_t*>(words));
 u::ReceiverCounters counts;u::StageTrace trace{&sink,ticks,traffic,false,&counts};
 auto copy=trace;auto before=AscendC::clocks;
 trace.Mark(u::profile::PlanEnd,10,10);auto afterPlan=AscendC::clocks;
 trace.Mark(u::profile::P0ReceiverPass);
 trace.Mark(u::profile::P0ReceiverScan,8,3);
 trace.Mark(u::profile::P0ReceiverScan,2,0);
 trace.Mark(u::profile::LocalIssueBegin,0,3);
 trace.Mark(u::profile::P0ReceiverPass);
 trace.Mark(u::profile::P0ReceiverScan,7,7);
 trace.Mark(u::profile::LocalIssueBegin,3,4);trace.Mark(u::profile::LocalIssueBegin,7,3);
 for(unsigned i=0;i<10;++i){copy.ReceiverLoad();trace.ReceiverOutput(1);}
 trace.Mark(u::profile::ReceiverPayloadsIssued,10);
 assert(afterPlan==before+1 && AscendC::clocks==afterPlan); // no per-token clocks
 assert(words[63]==0 && words[8]==0); // no live-loop GM export
 uint64_t expected[]={10,10,3,17,10,2,1,3,10,10,10,0,0,0,0,10};
 trace.Export();sink.Finish(0,16,32);
 assert(words[63]==u::kReceiverCountersTag);
 for(unsigned i=0;i<16;++i)assert(words[8+i]==expected[i]);
 assert(words[96+13]==ticks[13] && words[96+31]==ticks[31]);
 assert(flushed==128*8-1 && words[128]==0 && words[639]==0);
 sink.Init(nullptr);copy.ReceiverLoad();trace.ReceiverOutput(4);trace.Mark(u::profile::P0ReceiverPass);
 for(unsigned i=0;i<16;++i)assert(counts.values[i]==expected[i]);
 u::ReceiverCounters histogram;for(unsigned n=0;n<6;++n)histogram.Output(n);
 assert(histogram.values[u::RcOutputCalls]==6 && histogram.values[u::RcOutputCountOther]==2);
}
''')
    binary = tmp_path / 'counts'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(tmp_path),
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_actual_receiver_loop_partial_ready_rescans_and_slot_wrap(tmp_path):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('Requires a C++17 compiler')
    # Compile the actual template body; only CANN storage and DMA endpoints are mocked.
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16/receiver_engine.h').read_text()
    begin = header.index('template<bool PrepareIdentity=true,class IO,class Trace,class Output>\n')
    end = header.index('template<class IO,class Trace>\n', begin)
    body = header[begin:end]
    source = tmp_path / 'receiver_loop.cpp'
    source.write_text(r'''
#include <cassert>
#include <cstdint>
#include <vector>
#include <algorithm>
#define __aicore__
#include <deep_ep/impls/ep/ubx_ep16/receiver_counters.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sender_profile.h>
namespace AscendC {
 template<class T> struct LocalTensor {
  T* ptr;LocalTensor operator[](unsigned i)const{return {ptr+i};}
  template<class U>LocalTensor<U> ReinterpretCast()const{return {reinterpret_cast<U*>(ptr)};}
  T GetValue(unsigned i)const{return ptr[i];}void SetValue(unsigned i,T v)const{ptr[i]=v;}
 };
}
namespace deep_ep::ubx_ep16 {
constexpr unsigned kReceiverRecordWords=4,kReceiverSampleCopies=8,kReceiverBatchRows=4;
constexpr unsigned kReceiverGroups=8,kReceiverSlotsPerGroup=1,kReceiverLoadChannels=8;
constexpr unsigned kSlotBytes=4096,kRanks=16,kExpertsPerRank=24;
struct ReceiverLaunchArgs {uint64_t recvBuffer=1;unsigned bs=32,rank=0;};
struct ReceiverUbLayout {unsigned directory=32768,ready=34000,pending=35000,nextPending=36000;};
struct VectorEpoch {};
template<class T>void PrepareReceiverTail(T,unsigned,unsigned,unsigned,unsigned){}
struct TestTrace {
 ReceiverCounters* c;
 template<class E>void Mark(E e,unsigned a=0,unsigned b=0,unsigned=0)const{
  switch(unsigned(e)){
   case profile::P0ReceiverPass:c->Pass();break;
   case profile::P0ReceiverScan:c->Scan(a,b);break;
   case profile::ReceiverPayloadsIssued:c->values[RcIssued]+=a;break;
   case profile::LocalIssueBegin:++c->values[RcReadyChunks];break;
  }
 }
};
struct IO {
 ReceiverCounters* c;unsigned loads=0,acquires=0,records=0;
 void Acquire(unsigned slot){assert(slot==loads%8);++acquires;}
 void BeforeTail(){}
 void Load(uint64_t,unsigned offset,unsigned channel){assert(offset==4096*(loads%8) && channel==loads%8);++loads;++c->values[RcPayloadLoads];}
 void WaitLoad(unsigned channel){assert(channel==(loads-1)%8);}
 void Record(unsigned slot){assert(slot==(loads-1)%8);++records;}
};
template<class I>uint64_t CheckReceiverTasks(I& io,const ReceiverLaunchArgs&,AscendC::LocalTensor<uint8_t>,
 AscendC::LocalTensor<uint32_t> pending,unsigned count,unsigned,VectorEpoch*,const ReceiverUbLayout&){
 uint64_t flags=0;
 for(unsigned i=0;i<count;++i){unsigned task=pending.GetValue(i);if(task%3==0 || io.c->values[RcPendingPasses]>1)flags|=uint64_t(255)<<(8*i);}
 return flags;
}
struct Output {
 ReceiverCounters* c;
 unsigned Row(unsigned,unsigned row)const{return row;}
 void operator()(unsigned,unsigned,unsigned count,const unsigned*)const{assert(count==1);c->Output(count);}
};
''' + body + r'''
}
int main(){
 namespace u=deep_ep::ubx_ep16;
 for(unsigned tasks:{0U,10U}){
  std::vector<uint8_t> data(40000);AscendC::LocalTensor<uint8_t> w{data.data()};u::ReceiverUbLayout l;
  auto pending=w[l.pending].ReinterpretCast<uint32_t>();auto dir=w[l.directory].ReinterpretCast<uint32_t>();
  for(unsigned t=0;t<tasks;++t){pending.SetValue(t,t);
   dir.SetValue(t*4,t);dir.SetValue(t*4+1,t);dir.SetValue(t*4+2,0);dir.SetValue(t*4+3,0);
  }
  u::ReceiverCounters counts;counts.values[u::RcTasks]=tasks;u::IO io{&counts};
  u::CopyReceiverPayloads(io,u::ReceiverLaunchArgs{},w,l,tasks,u::TestTrace{&counts},0,nullptr,u::Output{&counts});
  assert(counts.values[u::RcIssued]==tasks && counts.values[u::RcPayloadLoads]==tasks);
  assert(counts.values[u::RcOutputCalls]==tasks && counts.values[u::RcOutputCount1]==tasks);
  assert(io.acquires==tasks && io.records==tasks);
  if(tasks){assert(counts.values[u::RcPendingPasses]==2 && counts.values[u::RcPendingRescans]==1);
   assert(counts.values[u::RcScanBatches]==3 && counts.values[u::RcSampledTasks]==16);
   assert(counts.values[u::RcReadyHits]==10 && counts.values[u::RcReadyChunks]==4);
  }else for(auto value:counts.values)assert(value==0);
 }
}
''')
    binary = tmp_path / 'receiver_loop'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_reference_complete_and_save_dispatches_new_legacy_and_generic_records(tmp_path, monkeypatch):
    module = importlib.import_module(namespace.__name__ + '.ll_reference_profile')
    class Tensor:
        def __init__(self, raw):
            self.raw = raw
        def cpu(self):
            return self
        def tolist(self):
            return self.raw
    for name, raw, expected in [
        ('receiver', capture(), PARSER.FORMAT),
        ('legacy', LEGACY['capture'](), LEGACY['PARSER']['FORMAT']),
    ]:
        trace = module.ReferenceTrace.__new__(module.ReferenceTrace)
        trace.launches, trace.tensor, trace.frequency_hz = 1, Tensor(raw), 1e9
        trace.operation = 'dispatch'
        trace.complete()
        assert trace.report['format'] == expected
        trace.save(tmp_path / (name + '.json'))
    called = []
    def generic(raw, operation, frequency):
        called.append((raw, operation, frequency))
        return {'format': 'generic-reference'}
    monkeypatch.setattr(module, 'parse_records', generic)
    trace.tensor = Tensor([[[0] * 8 for _ in range(80)] for _ in range(56)])
    trace.complete()
    assert len(called) == 1 and trace.report['format'] == 'generic-reference'
