// Diagnostic intervals are scalar-observed wall time, not pipe busy cycles.
#pragma once
#include <kernel_operator.h>
namespace deep_ep::ubx_combine_ep16::direct {
enum ProfileField : uint32_t {
 Schema, Generation, Rank, Core, Bs, SendCores, Entry, Prepared, SendBegin, SendEnd,
 HelpBegin, HelpEnd, RecvBegin, RecvEnd, StateEnd, ExportBegin,
 CreditTicks, CreditCalls, MetadataTicks, FlushTicks, FlushCalls, SendDrainTicks,
 ProbeTicks, EmptyProbeTicks, ProbeCalls, EmptyProbeCalls, ReduceTicks, ReduceCalls,
 ClearTicks, RequestTicks, ResponseTicks, HelpWaitTicks, ReceiverInitTicks,
 FirstReady, FirstSend, LastSend, QueueTicks, WireWaitTicks, SenderInitTicks, InputWaitTicks, FirstFlagObserved, LastRawReady, RowCountTicks, EntryReadTicks, CreditPrefetchTicks, Fields=64, Ring=64
};
class DirectProfile {
public:
 __aicore__ static inline uint64_t Clock(){
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
  return AscendC::GetSystemCycle();
#else
  return 0;
#endif
 }
 __aicore__ inline void Init(AscendC::LocalTensor<uint8_t> bytes,uint64_t entry){
 (void)bytes;(void)entry;
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
  data_=bytes.ReinterpretCast<uint64_t>();
  for(uint32_t j=0;j<Fields;++j)data_.SetValue(j,0);
  Set(Schema,1);Set(Entry,entry);
#endif
 }
 __aicore__ inline void Set(uint32_t field,uint64_t value){
 (void)field;(void)value;
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
  data_.SetValue(field,value);
#endif
 }
 __aicore__ inline void Mark(uint32_t field){Set(field,Clock());}
 __aicore__ inline void Add(uint32_t field,uint64_t value){
 (void)field;(void)value;
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
  data_.SetValue(field,data_.GetValue(field)+value);
#endif
 }
 __aicore__ inline void Probe(uint64_t begin,bool ready,bool any=false){
 (void)begin;(void)ready;(void)any;
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
  const uint64_t now=Clock(),ticks=now-begin;
  Add(ProbeTicks,ticks);Add(ProbeCalls,1);
  if(any && !data_.GetValue(FirstFlagObserved))Set(FirstFlagObserved,now);
  if(ready)Set(LastRawReady,now);
  if(!ready){Add(EmptyProbeTicks,ticks);Add(EmptyProbeCalls,1);}
  else if(data_.GetValue(FirstReady)==0)Set(FirstReady,now);
#endif
 }
 __aicore__ inline void SendIssue(){
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
  const auto now=Clock();
  if(!data_.GetValue(FirstSend))Set(FirstSend,now);
  Set(LastSend,now);
#endif
 }
private:
#ifdef DEEPEP_UBX_EP16_DIRECT_PROFILE
 AscendC::LocalTensor<uint64_t> data_;
#endif
};
} // namespace deep_ep::ubx_combine_ep16::direct
