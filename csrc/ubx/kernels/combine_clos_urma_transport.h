// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
#include <ubx/kernels/ll_transport.h>
#include <ubx/kernels/combine_clos_urma_layout.h>
namespace UbxCombine {
using namespace AscendC;
// Scratch is retained outside M4/M5's reused arena. All queue publication DMAs
// are 32B aligned, including the partially filled final eight-slot block.
class ClosUrmaContext {
public:
 __aicore__ void Init(const __gm__ UbxDispatch::CommArgs* args,uint64_t window,
                     uint32_t bs,uint32_t packetBytes,LocalTensor<uint8_t> scratch) {
  args_=args;scratch_=scratch;core_=GetBlockIdx();rank_=uint32_t(args->rank);
  bank_=ClosUrma::BankFromWindow(window);bs_=bs;
  if(args->rankSize!=16||core_>=56||bank_>1||window!=ClosUrma::Window(bank_)||
     (bs!=256&&bs!=512)||packetBytes!=ClosUrma::kPacketBytes){Trap();return;}
  base_=args->peerMems[rank_];
  Load(ClosUrma::Epoch(core_));epoch_=Meta().GetValue(0)+1;
  if(!epoch_){Trap();return;}
  MarkLocal(ClosUrma::Epoch(core_),epoch_);MarkLocal(ClosUrma::EpochSource(core_),epoch_);
  const uint64_t required=ClosUrma::ReuseThreshold(epoch_);
  if(required)for(uint32_t peer=0;peer<16;++peer)if(peer!=rank_)
   while(!AtLeast(ClosUrma::Credit(peer,bank_),required)){}
  if(!Owner())PublishCount();
 }
 __aicore__ void Stage(uint32_t peer,uint64_t offset,LocalTensor<uint8_t> packet,uint32_t bytes) {
  if(Owner()||peer>=16||peer/4==rank_/4||bytes!=ClosUrma::kPacketBytes||
     offset<ClosUrma::Window(bank_)+2*ClosUrma::kMiB){Trap();return;}
  const uint64_t row=(offset-ClosUrma::Window(bank_)-2*ClosUrma::kMiB)/bytes;
  if(row>=uint64_t(bs_)*8 || offset!=ClosUrma::Window(bank_)+2*ClosUrma::kMiB+row*bytes||count_>=ClosUrma::kProducerQueueCapacity){Trap();return;}
  const uint32_t slot=peer*512*8+uint32_t(row);
  DataCopy(UbxTransport::Tensor(base_+ClosUrma::Stage(bank_,slot),false),packet,bytes);
  Sync<HardEvent::MTE3_S>();
  auto meta=Meta();meta.SetValue(0,offset);meta.SetValue(1,epoch_);
  auto words=meta.ReinterpretCast<uint32_t>();words.SetValue(4,bytes);words.SetValue(5,peer);words.SetValue(6,core_);words.SetValue(7,0);
  PutLocal(ClosUrma::DescriptorOffset(bank_,slot),meta.ReinterpretCast<uint8_t>());
  auto queue=scratch_[128].ReinterpretCast<uint32_t>();
  if(count_%8==0)for(uint32_t i=0;i<8;++i)queue.SetValue(i,0);
  queue.SetValue(count_%8,slot);
  PutLocal(ClosUrma::Queue(bank_,core_,count_&~7U),queue.ReinterpretCast<uint8_t>());
  ++count_;PublishCount();
 }
 __aicore__ void ProducersDone(){
  if(!Owner())MarkLocal(ClosUrma::ProducerDone(bank_,core_),epoch_);
 }
 __aicore__ void RunOwner(){
#if defined(__CCE_AICORE__) || defined(__CCE_IS_AICORE__) || defined(__CCE_KT_TEST__)
  if(!Owner()){Trap();return;}
  const uint32_t owner=core_-21,qp=owner;
  uint32_t head[56]{};bool used[16]{};
  bool complete=false;
  while(!complete){
   complete=true;
   for(uint32_t producer=0;producer<56;++producer){
    if(producer>=21&&producer<=26)continue;
    // Done must be sampled before Count: observing Done then the newer Count
    // prevents exit on a stale pre-final count.
    const bool done=AtLeast(ClosUrma::ProducerDone(bank_,producer),epoch_);
    Load(ClosUrma::Count(bank_,producer));
    const auto record=Meta();const uint64_t published=record.GetValue(0)==epoch_?record.GetValue(1):0;
    if(published>ClosUrma::kProducerQueueCapacity){Trap();return;}
    while(head[producer]<published){
     const uint32_t index=head[producer]++;
     Load(ClosUrma::Queue(bank_,producer,index&~7U));
     const uint32_t slot=Meta().ReinterpretCast<uint32_t>().GetValue(index%8);
     if(slot>=ClosUrma::kSlotCapacity){Trap();return;}
     const uint32_t peer=slot/(512*8),group=peer/4;
     if(group==rank_/4){Trap();return;}
     const uint32_t groupIndex=group<rank_/4?group:group-1;
     // Split by token, since a Partial representative may always use topk 0.
     if(2*groupIndex+((slot/ClosUrma::kTopK)&1U)!=owner)continue;
     Load(ClosUrma::DescriptorOffset(bank_,slot));auto descriptor=Meta();auto words=descriptor.ReinterpretCast<uint32_t>();
     const uint64_t destination=descriptor.GetValue(0);
     if(descriptor.GetValue(1)!=epoch_||words.GetValue(4)!=ClosUrma::kPacketBytes||words.GetValue(5)!=peer||words.GetValue(6)!=producer){Trap();return;}
     aclshmemx_submit_state_t state{};
     auto* work=reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr()+256);
     aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_MTE3,kRo>(
      reinterpret_cast<__gm__ uint8_t*>(base_-rank_*1024ULL+peer*1024ULL+destination),reinterpret_cast<__gm__ uint8_t*>(base_+ClosUrma::Stage(bank_,slot)),
      work,ClosUrma::kPayloadWriteBytes,peer,qp,kEvent,aclshmemx_defer_t(state));
     aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_MTE3,kSo>(
      reinterpret_cast<__gm__ uint8_t*>(base_-rank_*1024ULL+peer*1024ULL+destination+ClosUrma::kPayloadWriteBytes),
      reinterpret_cast<__gm__ uint8_t*>(base_+ClosUrma::Stage(bank_,slot)+ClosUrma::kPayloadWriteBytes),
      work,32,peer,qp,kEvent,aclshmemx_submit_t(state));
     used[peer]=true;
    }
    complete&=done;
   }
  }
  for(uint32_t peer=0;peer<16;++peer)if(used[peer])aclshmemx_udma_qp_quiet(peer,qp);
#endif
 }
 __aicore__ void Finish(){
  Sync<HardEvent::MTE3_S>();MarkLocal(ClosUrma::ConsumerDone(bank_,core_),epoch_);
  if(core_==0){
   for(uint32_t core=0;core<56;++core)while(!AtLeast(ClosUrma::ConsumerDone(bank_,core),epoch_)){}
   for(uint32_t peer=0;peer<16;++peer)if(peer!=rank_){
    auto values=Meta();for(uint32_t i=0;i<4;++i)values.SetValue(i,epoch_);
    Sync<HardEvent::S_MTE3>();GlobalTensor<uint64_t> target;target.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args_->peerMems[peer]+ClosUrma::Credit(rank_,bank_)));DataCopy(target,values,4);Sync<HardEvent::MTE3_S>();
   }
  }
 }
private:
 static constexpr uint32_t kEvent=6;
#if defined(__CCE_AICORE__) || defined(__CCE_IS_AICORE__) || defined(__CCE_KT_TEST__)
 inline static constexpr aclshmemx_udma_op_config_t kRo{0U,0U,0U,ACLSHMEMX_UDMA_ODR_RO};
 inline static constexpr aclshmemx_udma_op_config_t kSo{1U,0U,0U,ACLSHMEMX_UDMA_ODR_SO};
#endif
 template<HardEvent E> __aicore__ void Sync(){SetFlag<E>(kEvent);WaitFlag<E>(kEvent);}
 __aicore__ bool Owner()const{return core_>=21&&core_<=26;}
 __aicore__ LocalTensor<uint64_t> Meta(){return scratch_.ReinterpretCast<uint64_t>();}
 __aicore__ void Load(uint64_t offset){
  GlobalTensor<uint64_t> source;source.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(base_+offset));source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
  Sync<HardEvent::S_MTE2>();DataCopy(Meta(),source,4);Sync<HardEvent::MTE2_S>();
 }
 __aicore__ bool AtLeast(uint64_t offset,uint64_t expected){Load(offset);return Meta().GetValue(0)>=expected;}
 __aicore__ void PutLocal(uint64_t offset,LocalTensor<uint8_t> value){Sync<HardEvent::S_MTE3>();DataCopy(UbxTransport::Tensor(base_+offset,false),value,32);Sync<HardEvent::MTE3_S>();}
 __aicore__ void MarkLocal(uint64_t offset,uint64_t value){auto meta=Meta();for(uint32_t i=0;i<4;++i)meta.SetValue(i,value);PutLocal(offset,meta.ReinterpretCast<uint8_t>());}
 __aicore__ void PublishCount(){auto meta=Meta();meta.SetValue(0,epoch_);meta.SetValue(1,count_);meta.SetValue(2,0);meta.SetValue(3,0);PutLocal(ClosUrma::Count(bank_,core_),meta.ReinterpretCast<uint8_t>());}
 const __gm__ UbxDispatch::CommArgs* args_=nullptr;
 GM_ADDR base_=nullptr;LocalTensor<uint8_t> scratch_;
 uint64_t epoch_=0;uint32_t core_=0,rank_=0,bank_=0,bs_=0,count_=0;
};
} // namespace UbxCombine
