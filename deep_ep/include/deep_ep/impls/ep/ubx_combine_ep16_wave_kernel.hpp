// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_transport.hpp>

namespace deep_ep::ep16_wave {
constexpr uint32_t kKernelUbBytes=112*1024, kInputSlots=4, kOutputSlots=2, kTaskBatch=8;
constexpr uint32_t kCastUb=kInputSlots*kRowBytes, kProductUb=kCastUb+kHidden*sizeof(float),
                   kSumUb=kProductUb+kHidden*sizeof(float), kOutputUb=kSumUb+kHidden*sizeof(float),
                   kStatusUb=kOutputUb+kOutputSlots*kRowBytes, kTaskUb=92*1024;
static_assert(kStatusUb+kCores*kLine<=kTaskUb && kTaskUb+kTaskBatch*sizeof(Task)<=108*1024);
// Bank-0 offsets in a plan are translated against immutable capacity-based
// regions. The control plane rejects offsets outside these payload regions.
__aicore__ inline uint64_t BankOffset(const Layout& l,uint64_t off,uint32_t bank) {
    const uint64_t regions[5]={l.direct,l.relay,l.fold,l.returned,l.stage};
    const uint64_t sizes[5]={l.directBank,l.relayBank,l.foldBank,l.returnBank,l.stageBank};
    for (uint32_t i=0;i<5;++i)
        if (sizes[i] && off>=regions[i] && off<regions[i]+sizes[i]) return off+bank*sizes[i];
    trap(); return 0;
}

class Kernel {
public:
    __aicore__ void Run(uint64_t base,uint64_t expert,uint64_t output,
                        __gm__ const Config* config,__gm__ const Send* sends,
                        __gm__ const Task* tasks,__gm__ const Range* sendRanges,
                        __gm__ const Range* taskRanges,__gm__ const Link* incoming,
                        __gm__ const Link* outgoing) {
        c_=config; base_=base; expert_=expert; output_=output;
        sends_=sends; tasks_=tasks; sendRanges_=sendRanges; taskRanges_=taskRanges;
        incoming_=incoming; outgoing_=outgoing; core_=GetBlockIdx();
        l_=Layout(static_cast<Topology>(c_->topology),c_->capacity,c_->stride,c_->fixedOwner!=0);
        if (c_->abi!=kAbi || core_>=56 || c_->bs>c_->capacity) { trap(); return; }
        pipe_.InitBuffer(buffer_,kKernelUbBytes);
        ub_=buffer_.Get<uint8_t>(); marker_=ub_[108*1024].ReinterpretCast<uint64_t>();
        descriptor_=ub_[109*1024];
        // Per-core status and Task cache are separate from all pipeline slots.
        status_=ub_[kStatusUb].ReinterpretCast<uint64_t>();
        taskDescriptor_=ub_[kTaskUb];
        Read(marker_,base_+l_.Epoch(core_),32);
        epoch_=marker_.GetValue(0)+1;
        if (!epoch_) { trap(); return; }
        bank_=Bank(epoch_); waves_=(c_->bs+c_->waveTokens-1)/c_->waveTokens;
        Marker(marker_,base_+l_.Epoch(core_),epoch_);
        Marker(marker_,base_+l_.EpochSource(core_),epoch_);
        if (core_<c_->sendCores) SendLoop(); else ReduceLoop();
        if (core_==0) {
            while (!ReducersReady(base_+l_.ConsumerDone(bank_,0))) {}
            // The only credit publisher. All Fold/Relay/Final input readers and
            // all incoming wave markers have completed before reuse is granted.
            for (uint32_t i=0;i<4;++i) marker_.SetValue(i,epoch_);
            Fence<HardEvent::S_MTE3>();
            for (uint32_t p=0;p<kRanks;++p) if (p!=c_->rank)
                DataCopy(Gm<uint64_t>(Remote(base_,p,l_.Credit(c_->rank,bank_))),marker_,4);
            // All stores read the same immutable marker; release it only after
            // every peer's credit has reached GM.
            Fence<HardEvent::MTE3_S>();
        }
    }
private:
    __aicore__ bool IncomingReady(uint32_t stage,uint32_t wave) {
        if (!c_->incomingCount[stage]) return true;
        Read(status_,base_+l_.Wave(bank_,stage,0,0,wave),kRanks*kOwnerLanes*kLine);
        const uint32_t begin=stage ? c_->incomingCount[0] : 0;
        for (uint32_t i=0;i<c_->incomingCount[stage];++i) {
            const auto* p=incoming_+begin+i;
            if (status_.GetValue((p->peer*kOwnerLanes+p->lane)*kLine/sizeof(uint64_t))<epoch_) return false;
        }
        return true;
    }
    __aicore__ bool ReducersReady(uint64_t address) {
        Read(status_,address,kCores*kLine);
        for (uint32_t r=c_->sendCores;r<kCores;++r)
            if (status_.GetValue(r*kLine/sizeof(uint64_t))<epoch_) return false;
        return true;
    }
    __aicore__ bool PartialReady(uint32_t wave) {
        return ReducersReady(base_+l_.PartialDone(bank_,0,wave));
    }
    __aicore__ void Acquire(uint32_t peer) {
        const auto required=CreditThreshold(epoch_);
        if (required) while (!Ready(marker_,base_+l_.Credit(peer,bank_),required)) {}
    }
    __aicore__ void SendWave(uint32_t stage,uint32_t wave,bool urma,
                           UrmaBatch& u,MemStream& m) {
        const auto* range=sendRanges_+RangeIndex(core_,stage,wave);
        // The 1KiB descriptor cache is separate from payload/WQE buffers and
        // marker scratch. Each Send is 32B, including the final short batch.
        constexpr uint32_t batchSize=32;
        static_assert(batchSize*sizeof(Send)==1024);
        auto* cached=reinterpret_cast<__ubuf__ Send*>(descriptor_.GetPhyAddr());
        for (uint32_t first=0;first<range->count;first+=batchSize) {
            const uint32_t remaining=range->count-first;
            const uint32_t count=remaining<batchSize ? remaining : batchSize;
            Read(descriptor_,reinterpret_cast<uint64_t>(sends_+range->begin+first),count*sizeof(Send));
            for (uint32_t i=0;i<count;++i) {
                const auto* s=cached+i;
                const auto source=s->sourceIsStage ? base_+BankOffset(l_,s->source,bank_) : expert_+s->source*kRowBytes;
                const auto destination=BankOffset(l_,s->destination,bank_);
                if (urma) u.EnqueuePut(s->peer,destination,source,kRowBytes);
                else m.EnqueuePut(s->peer,destination,source,kRowBytes);
            }
        }
        const uint32_t begin=stage ? c_->outgoingCount[0] : 0;
        for (uint32_t i=0;i<c_->outgoingCount[stage];++i) {
            const auto* p=outgoing_+begin+i;
            if (p->owner!=core_) continue;
            const uint64_t off=l_.Wave(bank_,stage,c_->rank,p->lane,wave);
            if (urma) u.PublishWave(p->peer,off,epoch_,marker_);
            else m.PublishWave(p->peer,off,epoch_,marker_);
        }
    }
    __aicore__ void SendLoop() {
        bool urma=(core_<3 ? c_->fmTransport : c_->closTransport)==uint32_t(Transport::Urma);
        UrmaBatch u; MemStream m;
        if (urma) u.Init(base_,c_->rank,core_,core_<3 ? 0 : core_-3,ub_,l_);
        else m.Init(base_,ub_);
        for (uint32_t i=0;i<c_->outgoingCount[0]+c_->outgoingCount[1];++i)
            if (outgoing_[i].owner==core_) Acquire(outgoing_[i].peer);
        uint32_t first=0,second=0;
        bool hasSecond=false;
        for (uint32_t i=c_->outgoingCount[0];i<c_->outgoingCount[0]+c_->outgoingCount[1];++i)
            hasSecond|=outgoing_[i].owner==core_;
        if (!hasSecond) second=waves_;
        while (first<waves_ || second<waves_) {
            if (second<waves_ && PartialReady(second)) { SendWave(1,second++,urma,u,m); continue; }
            if (first<waves_) { SendWave(0,first++,urma,u,m); continue; }
            // Remaining S1 waits never prevent this core's S0 progress.
        }
        if (urma) u.QuietAll(); else m.QuietAll();
    }
    __aicore__ void CopyInput(LocalTensor<bfloat16_t> buffer,__ubuf__ const Input* in) {
        const uint64_t source=in->local ? expert_+in->address*kRowBytes :
            base_+BankOffset(l_,in->address,bank_);
        // Remote DMA can bypass L2. Only local, immutable expert rows use the
        // normal policy; the epoch-protected inbox must stay uncached.
        DataCopy(buffer,Gm<bfloat16_t>(source,!in->local),kHidden);
    }
    __aicore__ void Prefetch(__ubuf__ const Task* task,uint32_t k) {
        const auto lane=static_cast<event_t>(k%kInputSlots);
        CopyInput(ub_[uint32_t(lane)*kRowBytes].ReinterpretCast<bfloat16_t>(),task->inputs+k);
        SetFlag<HardEvent::MTE2_V>(lane);
    }
    __aicore__ void Compute(__ubuf__ const Task* t,bool final,uint32_t ordinal) {
        // Tokens 2/3 are distinct from Marker/Read's scalar completion token 0.
        const auto completion=static_cast<event_t>(2+ordinal%kOutputSlots);
        WaitFlag<HardEvent::MTE3_S>(completion);
        auto cast=ub_[kCastUb].ReinterpretCast<float>();
        auto product=ub_[kProductUb].ReinterpretCast<float>();
        auto sum=ub_[kSumUb].ReinterpretCast<float>();
        auto out=ub_[kOutputUb+(ordinal%kOutputSlots)*kRowBytes].ReinterpretCast<bfloat16_t>();
        const bool raw=!final && t->count==1;
        if (raw) {
            // Direct GM->output-slot copy preserves signed zero and NaN bits.
            CopyInput(out,t->inputs);
            Fence<HardEvent::MTE2_MTE3>();
        } else {
            const uint32_t ahead=t->count<kInputSlots ? t->count : kInputSlots;
            for (uint32_t k=0;k<ahead;++k) Prefetch(t,k);
            if (!t->count) { Duplicate(sum,0.0f,kHidden); Fence<HardEvent::V_S>(); }
            for (uint32_t k=0;k<t->count;++k) {
                const auto lane=static_cast<event_t>(k%kInputSlots);
                auto input=ub_[uint32_t(lane)*kRowBytes].ReinterpretCast<bfloat16_t>();
                WaitFlag<HardEvent::MTE2_V>(lane);
                Cast(cast,input,RoundMode::CAST_NONE,kHidden); PipeBarrier<PIPE_V>();
                // Keep the scalar local and the separate multiply/add tree.
                const float weight=t->inputs[k].weight;
                if (k==0) Muls(sum,cast,weight,kHidden);
                else { Muls(product,cast,weight,kHidden); PipeBarrier<PIPE_V>(); Add(sum,sum,product,kHidden); }
                Fence<HardEvent::V_MTE2>(lane);
                if (k+kInputSlots<t->count) Prefetch(t,k+kInputSlots);
            }
            PipeBarrier<PIPE_V>(); Cast(out,sum,RoundMode::CAST_RINT,kHidden);
            Fence<HardEvent::V_MTE3>();
        }
        uint64_t destination;
        if (final) destination=output_+t->destination*kRowBytes;
        else {
            const uint64_t off=BankOffset(l_,t->destination,bank_);
            destination=t->remote ? Remote(base_,t->peer,off) : base_+off;
        }
        Store(out.template ReinterpretCast<uint8_t>(),destination,kRowBytes);
        SetFlag<HardEvent::MTE3_S>(completion);
    }
    __aicore__ void ComputeRange(__gm__ const Range* range,bool final) {
        if (!range->count) return;
        for (uint32_t slot=0;slot<kOutputSlots;++slot)
            SetFlag<HardEvent::MTE3_S>(static_cast<event_t>(2+slot));
        auto* cached=reinterpret_cast<__ubuf__ Task*>(taskDescriptor_.GetPhyAddr());
        for (uint32_t first=0;first<range->count;first+=kTaskBatch) {
            const uint32_t remaining=range->count-first;
            const uint32_t count=remaining<kTaskBatch ? remaining : kTaskBatch;
            Read(taskDescriptor_,reinterpret_cast<uint64_t>(tasks_+range->begin+first),count*sizeof(Task),false);
            for (uint32_t i=0;i<count;++i) Compute(cached+i,final,first+i);
        }
        // PartialDone/ConsumerDone may not precede any pending payload store.
        for (uint32_t slot=0;slot<kOutputSlots;++slot)
            WaitFlag<HardEvent::MTE3_S>(static_cast<event_t>(2+slot));
    }
    __aicore__ void PublishMemPartial(uint32_t wave) {
        for (uint32_t i=c_->outgoingCount[0];i<c_->outgoingCount[0]+c_->outgoingCount[1];++i) {
            const auto* p=outgoing_+i;
            if (p->owner==core_) Marker(marker_,Remote(base_,p->peer,l_.Wave(bank_,1,c_->rank,p->lane,wave)),epoch_);
        }
    }
    __aicore__ void ReduceLoop() {
        // Only direct-from-UB writers need remote output credits. A sender
        // owns this dependency for every link whose owner is a send core.
        bool directPartial=false;
        const uint32_t begin=c_->outgoingCount[0];
        for (uint32_t i=0;i<c_->outgoingCount[1];++i) {
            const auto* p=outgoing_+begin+i;
            if (p->owner==c_->sendCores) { Acquire(p->peer); directPartial=true; }
        }
        uint32_t partial=0,final=0,published=0;
        const bool publisher=core_==c_->sendCores && directPartial;
        while (partial<waves_ || final<waves_ || (publisher && published<waves_)) {
            if (partial<waves_ && IncomingReady(0,partial)) {
                const auto* range=taskRanges_+RangeIndex(core_,0,partial);
                ComputeRange(range,false);
                if (c_->topology!=uint32_t(Topology::Direct))
                    Marker(marker_,base_+l_.PartialDone(bank_,core_,partial),epoch_);
                ++partial;
            }
            if (publisher && published<waves_ && PartialReady(published)) PublishMemPartial(published++);
            // partial already observed S0 for every wave below its cursor.
            if (final<partial && IncomingReady(1,final)) {
                const auto* range=taskRanges_+RangeIndex(core_,1,final);
                ComputeRange(range,true);
                ++final;
            }
        }
        Marker(marker_,base_+l_.ConsumerDone(bank_,core_),epoch_);
    }
    __gm__ const Config* c_; __gm__ const Send* sends_; __gm__ const Task* tasks_;
    __gm__ const Range *sendRanges_,*taskRanges_; __gm__ const Link *incoming_,*outgoing_;
    uint64_t base_,expert_,output_,epoch_; uint32_t core_,bank_,waves_;
    Layout l_{Topology::Direct}; TPipe pipe_; TBuf<TPosition::VECCALC> buffer_;
    LocalTensor<uint8_t> ub_,descriptor_,taskDescriptor_; LocalTensor<uint64_t> marker_,status_;
};

__aicore__ inline void Reset(uint64_t base,uint64_t control) {
    TPipe p; TBuf<TPosition::VECCALC> b; p.InitBuffer(b,32);
    auto zero=b.Get<uint64_t>(); for (uint32_t i=0;i<4;++i) zero.SetValue(i,0);
    Fence<HardEvent::S_MTE3>();
    for (uint64_t off=GetBlockIdx()*32;off<2*kMiB;off+=kCores*32)
        DataCopy(Gm<uint64_t>(base+control+off),zero,4);
    Fence<HardEvent::MTE3_S>();
}
} // namespace deep_ep::ep16_wave
