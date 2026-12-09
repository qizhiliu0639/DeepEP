#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_token_transport.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16_token_common.hpp>
namespace deep_ep::ep16_token {
using namespace AscendC;
using ep16_token_transport::Gm;using ep16_token_transport::Fence;using ep16_token_transport::Read;using ep16_token_transport::Store;
using ep16_token_transport::Marker;using ep16_token_transport::Ready;using ep16_token_transport::Remote;
// Correctness-first token scheduler. Scalar completion observations are explicit;
// no wave coordinator or group-wide readiness condition is present.
static_assert(110*1024+kMaxSendsPerCore*sizeof(uint32_t)<=kUbBytes);
class Kernel {
public:
 __aicore__ void Run(uint64_t base,uint64_t expert,uint64_t output,
                     __gm__ const Config* config,__gm__ const Send* sends,
                     __gm__ const Task* tasks,__gm__ const Range* ranges) {
  base_=base;expert_=expert;output_=output;core_=GetBlockIdx();
  pipe_.InitBuffer(buffer_,kUbBytes);ub_=buffer_.Get<uint8_t>();
  marker_=ub_[100*1024].ReinterpretCast<uint64_t>();
  Read(ub_[101*1024],reinterpret_cast<uint64_t>(config),sizeof(Config),false);
  c_=reinterpret_cast<__ubuf__ const Config*>(ub_[101*1024].GetPhyAddr());
  if(c_->abi!=kAbi||c_->rank>=16||c_->capacity!=512||(c_->bs!=256&&c_->bs!=512)||core_>=56){trap();return;}
  layout_=ep16_wave::Layout(ep16_wave::Topology::Group4,c_->capacity,kRowBytes,true);
  layout_.control=c_->controlOffset;
  Read(marker_,base_+layout_.Epoch(core_),32);epoch_=marker_.GetValue(0)+1;
  if(!epoch_){trap();return;}bank_=uint32_t((epoch_-1)&1);
  Marker(marker_,base_+layout_.Epoch(core_),epoch_);
  Marker(marker_,base_+layout_.EpochSource(core_),epoch_);
  // Consumer reuse protection is bank-wide and independent of token scheduling.
  if(epoch_>2)for(uint32_t peer=0;peer<16;++peer)if(peer!=c_->rank)
   while(!Ready(marker_,base_+layout_.Credit(peer,bank_),epoch_-2)){}
  Read(ub_[102*1024],reinterpret_cast<uint64_t>(ranges+core_),sizeof(Range),false);
  const auto* range=reinterpret_cast<__ubuf__ const Range*>(ub_[102*1024].GetPhyAddr());
  if(core_<kComputeFirst)SendTokens(sends,*range);else ComputeTokens(tasks,*range);
  Fence<HardEvent::MTE3_S>();
  Marker(marker_,base_+layout_.ConsumerDone(bank_,core_),epoch_);
  if(core_==0){
   for(uint32_t core=0;core<56;++core)
    while(!Ready(marker_,base_+layout_.ConsumerDone(bank_,core),epoch_)){}
   for(uint32_t peer=0;peer<16;++peer)if(peer!=c_->rank)
    Marker(marker_,Remote(base_,peer,layout_.Credit(c_->rank,bank_)),epoch_);
  }
 }
private:
 __aicore__ uint64_t Address(uint64_t offset)const{return base_+offset+uint64_t(bank_)*c_->bankBytes;}
 __aicore__ bool TaskReady(__ubuf__ const Task* task){
  for(uint32_t k=0;k<task->count;++k)if(!task->inputs[k].local)
   if(!Ready(marker_,Address(task->inputs[k].ready),epoch_))return false;
  return true;
 }
 __aicore__ void SendTokens(__gm__ const Send* sends,__ubuf__ const Range& range){
  if(range.sendCount>kMaxSendsPerCore){trap();return;}
  auto pending=ub_[110*1024].ReinterpretCast<uint32_t>();
  for(uint32_t i=0;i<range.sendCount;++i)pending.SetValue(i,i);
  ep16_token_transport::UrmaBatch urma;ep16_token_transport::MemStream mem;
  if(core_>=kFmCores)urma.Init(base_,c_->rank,core_,core_-kFmCores,ub_,layout_);
  else mem.Init(base_,ub_);
  uint32_t remaining=range.sendCount,scan=0;
  while(remaining){
   const auto index=pending.GetValue(scan);
   Read(ub_[103*1024],reinterpret_cast<uint64_t>(sends+range.sendBegin+index),sizeof(Send),false);
   const auto* send=reinterpret_cast<__ubuf__ const Send*>(ub_[103*1024].GetPhyAddr());
   if(send->owner!=core_||send->peer>=16){trap();return;}
   if(send->sourceIsStage&&!Ready(marker_,Address(send->localReady),epoch_)){
    if(++scan==remaining)scan=0;
    continue;
   }
   const auto source=send->sourceIsStage?Address(send->source):expert_+send->source*kRowBytes;
   const auto destination=send->destination+uint64_t(bank_)*c_->bankBytes;
   const auto ready=send->remoteReady+uint64_t(bank_)*c_->bankBytes;
   if(core_>=kFmCores){
    urma.EnqueuePut(send->peer,destination,source,kRowBytes);
    urma.PublishWave(send->peer,ready,epoch_,marker_);
   }else{
    mem.EnqueuePut(send->peer,destination,source,kRowBytes,!send->sourceIsStage);
    mem.PublishWave(send->peer,ready,epoch_,marker_);
   }
   pending.SetValue(scan,pending.GetValue(--remaining));if(scan==remaining)scan=0;
  }
  if(core_>=kFmCores)urma.QuietAll();else mem.QuietAll();
 }
 __aicore__ void Compute(__ubuf__ const Task* task){
  auto input=ub_.ReinterpretCast<bfloat16_t>();
  auto cast=ub_[16*1024].ReinterpretCast<float>();
  auto product=ub_[32*1024].ReinterpretCast<float>();
  auto sum=ub_[48*1024].ReinterpretCast<float>();
  auto out=ub_[64*1024].ReinterpretCast<bfloat16_t>();
  const bool raw=!task->final&&task->count==1;
  for(uint32_t k=0;k<task->count;++k){
   const __ubuf__ Input* in=task->inputs+k;
   const uint32_t local=in->local;
   const uint64_t address=in->address;
   const float weight=in->weight;
   const auto source=local?expert_+address*kRowBytes:Address(address);
   DataCopy(input,Gm<bfloat16_t>(source,!local),kHidden);
   Fence<HardEvent::MTE2_V>();
   if(raw){
    Fence<HardEvent::MTE2_MTE3>();
    Store(input.ReinterpretCast<uint8_t>(),Address(task->destination),kRowBytes);
    Fence<HardEvent::MTE3_S>();
   }else{
    Cast(cast,input,RoundMode::CAST_NONE,kHidden);PipeBarrier<PIPE_V>();
    if(k==0)Muls(sum,cast,weight,kHidden);
    else{Muls(product,cast,weight,kHidden);PipeBarrier<PIPE_V>();Add(sum,sum,product,kHidden);}
    Fence<HardEvent::V_MTE2>();
   }
  }
  if(!raw){
   if(!task->count){Duplicate(sum,0.0f,kHidden);PipeBarrier<PIPE_V>();}
   PipeBarrier<PIPE_V>();
   Cast(out,sum,RoundMode::CAST_RINT,kHidden);Fence<HardEvent::V_MTE3>();
   Store(out.ReinterpretCast<uint8_t>(),task->final?output_+task->destination*kRowBytes:Address(task->destination),kRowBytes);
   Fence<HardEvent::MTE3_S>();
  }
  if(!task->final)Marker(marker_,Address(task->localReady),epoch_);
 }
 __aicore__ void ComputeTokens(__gm__ const Task* tasks,__ubuf__ const Range& range){
  if(range.taskCount>kMaxTasksPerCore){trap();return;}
  auto pending=ub_[104*1024].ReinterpretCast<uint32_t>();
  for(uint32_t i=0;i<range.taskCount;++i)pending.SetValue(i,i);
  uint32_t remaining=range.taskCount,scan=0;
  while(remaining){
   const auto index=pending.GetValue(scan);
   Read(ub_[106*1024],reinterpret_cast<uint64_t>(tasks+range.taskBegin+index),sizeof(Task),false);
   const auto* task=reinterpret_cast<__ubuf__ const Task*>(ub_[106*1024].GetPhyAddr());
   if(task->owner!=core_||task->count>8){trap();return;}
   if(!TaskReady(task)){if(++scan==remaining)scan=0;continue;}
   Compute(task);pending.SetValue(scan,pending.GetValue(--remaining));if(scan==remaining)scan=0;
  }
 }
 TPipe pipe_;TBuf<TPosition::VECCALC> buffer_;
 LocalTensor<uint8_t> ub_;LocalTensor<uint64_t> marker_;
 __ubuf__ const Config* c_;ep16_wave::Layout layout_{ep16_wave::Topology::Group4};
 uint64_t base_,expert_,output_,epoch_;uint32_t core_,bank_;
};
} // namespace deep_ep::ep16_token
