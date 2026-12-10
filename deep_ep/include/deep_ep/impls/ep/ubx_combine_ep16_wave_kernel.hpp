// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_wave_transport.hpp>

namespace deep_ep::ep16_wave {
// Ready fanout: sixteen independent slots; the publish-completion fence stays disabled.
#ifndef DEEPEP_WAVE_READY_REPLICAS
#define DEEPEP_WAVE_READY_REPLICAS 16
#endif
#ifndef DEEPEP_WAVE_READY_PUBLISH_FENCE
#define DEEPEP_WAVE_READY_PUBLISH_FENCE 0
#endif
constexpr uint32_t kReadyReplicas=DEEPEP_WAVE_READY_REPLICAS;
static_assert(kReadyReplicas>=1 && kReadyReplicas<=16 && (kReadyReplicas&(kReadyReplicas-1))==0);
constexpr uint64_t kReadyReplicaOffset=kMiB+208*1024;
static_assert(kReadyReplicaOffset+2*kStages*kMaxWaves*kReadyReplicas*kLine<=1536*1024);
// Phase-2 Relay-First Stage-0 split control slots (inside unused 1536..2048 KiB of control).
constexpr uint64_t kWaveRelayOffset=1536*1024;
constexpr uint64_t kWaveRelayReadyOffset=1664*1024;
static_assert(kWaveRelayReadyOffset+2*kMaxWaves*kReadyReplicas*kLine<=2*kMiB);
constexpr uint32_t kKernelUbBytes=192*1024, kInputSlots=4, kOutputSlots=2;
constexpr uint32_t kCastUb=kInputSlots*kRowBytes, kProductUb=kCastUb+kHidden*sizeof(float),
                   kSumUb=kProductUb+kHidden*sizeof(float), kOutputUb=kSumUb+kHidden*sizeof(float),
                   kStatusUb=kOutputUb+kOutputSlots*kRowBytes, kTaskUb=128*1024,
                   kDescriptorBytes=kKernelUbBytes-kTaskUb, kTaskBatch=kDescriptorBytes/sizeof(Task),
                   kSendBatch=kDescriptorBytes/sizeof(Send), kConfigUb=112*1024,
                   kIncomingUb=113*1024, kOutgoingUb=114*1024, kRangesUb=115*1024;
static_assert(kStatusUb+kCores*kLine<=108*1024);
static_assert(kConfigUb+sizeof(Config)<=kIncomingUb && kOutgoingUb+64*sizeof(Link)<=kRangesUb);
static_assert(kRangesUb+2*kMaxWaves*sizeof(Range)<=kTaskUb);
class Kernel {
public:
    __aicore__ void Run(uint64_t base,uint64_t expert,uint64_t output,
                        __gm__ const Config* config,__gm__ const Send* sends,
                        __gm__ const Task* tasks,__gm__ const Range* sendRanges,
                        __gm__ const Range* taskRanges,__gm__ const Link* incoming,
                        __gm__ const Link* outgoing) {
        base_=base; expert_=expert; output_=output;
        sends_=sends; tasks_=tasks; core_=GetBlockIdx();
        pipe_.InitBuffer(buffer_,kKernelUbBytes);
        ub_=buffer_.Get<uint8_t>(); marker_=ub_[108*1024].ReinterpretCast<uint64_t>();
        status_=ub_[kStatusUb].ReinterpretCast<uint64_t>();
        epochMarker_=ub_[111*1024].ReinterpretCast<uint64_t>();
        descriptor_=ub_[kTaskUb]; taskDescriptor_=descriptor_;
        Read(ub_[kConfigUb],reinterpret_cast<uint64_t>(config),sizeof(Config),false);
        c_=reinterpret_cast<__ubuf__ const Config*>(ub_[kConfigUb].GetPhyAddr());
        l_=Layout(static_cast<Topology>(c_->topology),c_->capacity,c_->stride,c_->fixedOwner!=0);
        if (c_->abi!=kAbi || core_>=kCores || c_->bs>c_->capacity) { trap(); return; }
        incoming_=CacheLinks(incoming,c_->incomingCount[0]+c_->incomingCount[1],kIncomingUb);
        outgoing_=CacheLinks(outgoing,c_->outgoingCount[0]+c_->outgoingCount[1],kOutgoingUb);
        const auto* ranges=(core_<c_->sendCores ? sendRanges : taskRanges)+RangeIndex(core_,0,0);
        Read(ub_[kRangesUb],reinterpret_cast<uint64_t>(ranges),2*kMaxWaves*sizeof(Range),false);
        ranges_=reinterpret_cast<__ubuf__ const Range*>(ub_[kRangesUb].GetPhyAddr());
        Read(marker_,base_+l_.Epoch(core_),32);
        epoch_=marker_.GetValue(0)+1;
        if (!epoch_) { trap(); return; }
        bank_=Bank(epoch_); waves_=(c_->bs+c_->waveTokens-1)/c_->waveTokens;
        Marker(marker_,base_+l_.Epoch(core_),epoch_);
        Marker(marker_,base_+l_.EpochSource(core_),epoch_);
        SelectBankDescriptors();
        CacheDescriptors();
        if (core_<c_->sendCores) SendLoop();
        else if (core_==c_->sendCores) CoordinateLoop();
        else ReduceLoop();
        if (core_==0) {
            while (!CoresReady(base_+l_.ConsumerDone(bank_,0),c_->sendCores)) {}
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
    __aicore__ bool UseRelaySplit() const {
        return c_->topology==uint32_t(Topology::Reduce8);
    }
    __aicore__ bool IsRelayDest(uint64_t dst) const {
        return l_.relayBank && dst>=l_.relay && dst<l_.relay+2*l_.relayBank;
    }
    __aicore__ uint64_t WaveRelayOffset(uint32_t bank,uint32_t sender,uint32_t lane,uint32_t wave) const {
        return l_.control+kWaveRelayOffset+(((uint64_t(bank)*kMaxWaves+wave)*kRanks+sender)*kOwnerLanes+lane)*kLine;
    }
    __aicore__ uint64_t WaveRelayReadyAddress(uint32_t wave,uint32_t reader) const {
        const uint64_t slot=(uint64_t(bank_)*kMaxWaves+wave)*kReadyReplicas+reader%kReadyReplicas;
        return base_+l_.control+kWaveRelayReadyOffset+slot*kLine;
    }
    __aicore__ bool ScanIncomingRelay(uint32_t wave) {
        if (!c_->incomingCount[0]) return true;
        Read(status_,base_+WaveRelayOffset(bank_,0,0,wave),kRanks*kOwnerLanes*kLine);
        for (uint32_t i=0;i<c_->incomingCount[0];++i) {
            const auto* p=incoming_+i;
            if (status_.GetValue((p->peer*kOwnerLanes+p->lane)*kLine/sizeof(uint64_t))<epoch_) return false;
        }
        return true;
    }
    __aicore__ void PublishWaveRelayReady(uint32_t wave) {
        for(uint32_t replica=0;replica<kReadyReplicas;++replica)
            PublishEpoch(WaveRelayReadyAddress(wave,replica));
    }
    __aicore__ bool RelayReady(uint32_t wave) {
        if (!c_->incomingCount[0]) return true;
        if (core_==c_->sendCores) return wave<readyRelayWaves_;
        return Ready(marker_,WaveRelayReadyAddress(wave,core_),epoch_);
    }
    __aicore__ bool ScanIncoming(uint32_t stage,uint32_t wave) {
        if (!c_->incomingCount[stage]) return true;
        Read(status_,base_+l_.Wave(bank_,stage,0,0,wave),kRanks*kOwnerLanes*kLine);
        const uint32_t begin=stage ? c_->incomingCount[0] : 0;
        for (uint32_t i=0;i<c_->incomingCount[stage];++i) {
            const auto* p=incoming_+begin+i;
            if (status_.GetValue((p->peer*kOwnerLanes+p->lane)*kLine/sizeof(uint64_t))<epoch_) return false;
        }
        return true;
    }
    __aicore__ bool CoresReady(uint64_t address,uint32_t first) {
        Read(status_,address,kCores*kLine);
        for (uint32_t r=first;r<kCores;++r)
            if (status_.GetValue(r*kLine/sizeof(uint64_t))<epoch_) return false;
        return true;
    }
    // The coordinator never computes. It owns an immutable epoch marker,
    // distinct from Ready scratch, so asynchronous publications may share it.
    __aicore__ void PublishEpoch(uint64_t address) {
        DataCopy(Gm<uint64_t>(address),epochMarker_,4);
    }
    __aicore__ uint64_t WaveReadyAddress(uint32_t stage,uint32_t wave,uint32_t reader) const {
        if constexpr (kReadyReplicas==1) return base_+l_.WaveReady(bank_,stage,wave);
        const uint64_t slot=((uint64_t(bank_)*kStages+stage)*kMaxWaves+wave)*kReadyReplicas+reader%kReadyReplicas;
        return base_+l_.control+kReadyReplicaOffset+slot*kLine;
    }
    __aicore__ void PublishWaveReady(uint32_t stage,uint32_t wave) {
        for(uint32_t replica=0;replica<kReadyReplicas;++replica)
            PublishEpoch(WaveReadyAddress(stage,wave,replica));
#if DEEPEP_WAVE_READY_PUBLISH_FENCE
        Fence<HardEvent::MTE3_S>();
#endif
    }
    __aicore__ void ProgressReady() {
        if (UseRelaySplit() && readyRelayWaves_<waves_ && ScanIncomingRelay(readyRelayWaves_)) {
            PublishWaveRelayReady(readyRelayWaves_);
            ++readyRelayWaves_;
        }
        for (uint32_t stage=0;stage<kStages;++stage) {
            auto& wave=readyWaves_[stage];
            if (!c_->incomingCount[stage]) { wave=waves_; continue; }
            if (wave<waves_ && ScanIncoming(stage,wave)) {
                PublishWaveReady(stage,wave);
                ++wave;
            }
        }
        if (c_->topology!=uint32_t(Topology::Direct) && partialWaves_<waves_ &&
            CoresReady(base_+l_.PartialDone(bank_,0,partialWaves_),c_->sendCores+1)) {
            PublishEpoch(base_+l_.PartialWaveReady(bank_,partialWaves_));
            ++partialWaves_;
        }
    }
    __aicore__ bool IncomingReady(uint32_t stage,uint32_t wave) {
        if (!c_->incomingCount[stage]) return true;
        if (core_==c_->sendCores) return wave<readyWaves_[stage];
        return Ready(marker_,WaveReadyAddress(stage,wave,core_),epoch_);
    }
    __aicore__ bool PartialReady(uint32_t wave) {
        if (core_==c_->sendCores) return wave<partialWaves_;
        return Ready(marker_,base_+l_.PartialWaveReady(bank_,wave),epoch_);
    }
    __aicore__ __ubuf__ const Link* CacheLinks(__gm__ const Link* source,uint32_t count,uint32_t offset) {
        auto buffer=ub_[offset];
        // Link is 16B; DataCopy requires 32B units. Read a possible final Link
        // with four scalar loads once at startup, without reading past GM.
        if (count>=2) Read(buffer,reinterpret_cast<uint64_t>(source),(count/2)*32,false);
        if (count&1) {
            auto tail=buffer[(count-1)*sizeof(Link)].ReinterpretCast<uint32_t>();
            tail.SetValue(0,source[count-1].peer); tail.SetValue(1,source[count-1].lane);
            tail.SetValue(2,source[count-1].owner); tail.SetValue(3,source[count-1].transport);
        }
        return reinterpret_cast<__ubuf__ const Link*>(buffer.GetPhyAddr());
    }
    __aicore__ void SelectBankDescriptors() {
        sends_+=uint64_t(bank_)*c_->sendCount;
        tasks_+=uint64_t(bank_)*c_->taskCount;
    }
    __aicore__ void CacheDescriptors() {
        descriptorBegin_=ranges_[0].begin;
        const auto& last=ranges_[2*kMaxWaves-1];
        const uint32_t count=last.begin+last.count-descriptorBegin_;
        const bool sender=core_<c_->sendCores;
        descriptorsCached_=count<=(sender ? kSendBatch : kTaskBatch);
        if (!count || !descriptorsCached_) return;
        if (sender) {
            Read(descriptor_,reinterpret_cast<uint64_t>(sends_+descriptorBegin_),count*sizeof(Send),false);
        } else {
            Read(taskDescriptor_,reinterpret_cast<uint64_t>(tasks_+descriptorBegin_),count*sizeof(Task),false);
        }
    }
    __aicore__ void Acquire(uint32_t peer) {
        const auto required=CreditThreshold(epoch_);
        if (required) while (!Ready(marker_,base_+l_.Credit(peer,bank_),required)) {}
    }
    __aicore__ void PublishRelayWave(uint32_t wave,bool urma,UrmaBatch& u,MemStream& m) {
        for (uint32_t i=0;i<c_->outgoingCount[0];++i) {
            const auto* p=outgoing_+i;
            if (p->owner!=core_) continue;
            const uint64_t off=WaveRelayOffset(bank_,c_->rank,p->lane,wave);
            if (urma) u.PublishWave(p->peer,off,epoch_,marker_);
            else m.PublishWave(p->peer,off,epoch_,marker_);
        }
    }
    __aicore__ void SendWave(uint32_t stage,uint32_t wave,bool urma,
                           UrmaBatch& u,MemStream& m) {
        const auto* range=ranges_+stage*kMaxWaves+wave;
        auto* cached=reinterpret_cast<__ubuf__ Send*>(descriptor_.GetPhyAddr());
        const bool split=(stage==0 && UseRelaySplit());
        bool relayPublished=!split;
        for (uint32_t first=0;first<range->count;first+=kSendBatch) {
            const uint32_t remaining=range->count-first;
            const uint32_t count=remaining<kSendBatch ? remaining : kSendBatch;
            auto* entries=cached+(descriptorsCached_ ? range->begin+first-descriptorBegin_ : 0);
            if (!descriptorsCached_) {
                Read(descriptor_,reinterpret_cast<uint64_t>(sends_+range->begin+first),count*sizeof(Send),false);
            }
            for (uint32_t i=0;i<count;++i) {
                const auto* s=entries+i;
                if (!relayPublished && !IsRelayDest(s->destination)) {
                    PublishRelayWave(wave,urma,u,m);
                    relayPublished=true;
                }
                const uint64_t source=s->sourceIsStage ? s->source : expert_+s->source*kRowBytes;
                if (urma) u.EnqueuePut(s->peer,s->destination,source,kRowBytes);
                else m.EnqueuePut(s->peer,s->destination,source,kRowBytes,!s->sourceIsStage);
            }
        }
        if (!relayPublished) PublishRelayWave(wave,urma,u,m);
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
        const uint64_t source=in->local ? expert_+in->address*kRowBytes : in->address;
        // Remote DMA can bypass L2. Only local, immutable expert rows use the
        // normal policy; the epoch-protected inbox must stay uncached.
        DataCopy(buffer,Gm<bfloat16_t>(source,!in->local),kHidden);
    }
    __aicore__ void Prefetch(__ubuf__ const Task* task,uint32_t k) {
        const auto lane=static_cast<event_t>(k%kInputSlots);
        if (k>=kInputSlots) WaitFlag<HardEvent::V_MTE2>(lane);
        CopyInput(ub_[uint32_t(lane)*kRowBytes].ReinterpretCast<bfloat16_t>(),task->inputs+k);
        SetFlag<HardEvent::MTE2_V>(lane);
    }
    __aicore__ void Compute(__ubuf__ const Task* t,bool final,uint32_t ordinal) {
        // Both consumers wait on the previous store: Vector may overwrite a
        // weighted output, while MTE2 may overwrite a raw passthrough output.
        // These waits do not block Scalar while it prepares other metadata.
        const auto completion=static_cast<event_t>(2+ordinal%kOutputSlots);
        WaitFlag<HardEvent::MTE3_V>(completion);
        WaitFlag<HardEvent::MTE3_MTE2>(completion);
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
                // Cast is the last reader of this input slot. Its refill need
                // not wait for the subsequent FP32 multiply/add operations.
                SetFlag<HardEvent::V_MTE2>(lane);
                // Keep the scalar local and the separate multiply/add tree.
                const float weight=t->inputs[k].weight;
                if (k==0) Muls(sum,cast,weight,kHidden);
                else { Muls(product,cast,weight,kHidden); PipeBarrier<PIPE_V>(); Add(sum,sum,product,kHidden); }
                if (k+kInputSlots<t->count) Prefetch(t,k+kInputSlots);
            }
            for (uint32_t lane=0;lane<ahead;++lane)
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(lane));
            PipeBarrier<PIPE_V>(); Cast(out,sum,RoundMode::CAST_RINT,kHidden);
            Fence<HardEvent::V_MTE3>();
        }
        Store(out.template ReinterpretCast<uint8_t>(),final ? output_+t->destination*kRowBytes : t->destination,kRowBytes);
        SetFlag<HardEvent::MTE3_V>(completion);
        SetFlag<HardEvent::MTE3_MTE2>(completion);
    }
    __aicore__ void ComputeRange(__ubuf__ const Range* range,bool final) {
        if (!range->count) return;
        auto* cached=reinterpret_cast<__ubuf__ Task*>(taskDescriptor_.GetPhyAddr());
        for (uint32_t first=0;first<range->count;first+=kTaskBatch) {
            const uint32_t remaining=range->count-first;
            const uint32_t count=remaining<kTaskBatch ? remaining : kTaskBatch;
            auto* entries=cached+(descriptorsCached_ ? range->begin+first-descriptorBegin_ : 0);
            if (!descriptorsCached_) {
                Read(taskDescriptor_,reinterpret_cast<uint64_t>(tasks_+range->begin+first),count*sizeof(Task),false);
            }
            for (uint32_t i=0;i<count;++i) Compute(entries+i,final,outputOrdinal_++);
        }
        // Output tokens remain live across ranges/waves. Marker publication
        // is on the same MTE3 queue and drains it before announcing readiness.
    }
    __aicore__ void InitOutputs() {
        outputOrdinal_=0;
        for (uint32_t slot=0;slot<kOutputSlots;++slot) {
            SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(2+slot));
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(2+slot));
        }
    }
    __aicore__ void FinishOutputs() {
        for (uint32_t slot=0;slot<kOutputSlots;++slot) {
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(2+slot));
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(2+slot));
        }
        Fence<HardEvent::MTE3_S>();
    }
    __aicore__ void PublishMemPartial(uint32_t wave) {
        for (uint32_t i=c_->outgoingCount[0];i<c_->outgoingCount[0]+c_->outgoingCount[1];++i) {
            const auto* p=outgoing_+i;
            if (p->owner==core_) PublishEpoch(Remote(base_,p->peer,l_.Wave(bank_,1,c_->rank,p->lane,wave)));
        }
    }
    __aicore__ bool AcquirePartialPeers() {
        bool publisher=false;
        for (uint32_t i=c_->outgoingCount[0];i<c_->outgoingCount[0]+c_->outgoingCount[1];++i) {
            const auto* p=outgoing_+i;
            if (p->owner==c_->sendCores) { Acquire(p->peer); publisher=true; }
        }
        return publisher;
    }
    __aicore__ void CoordinateLoop() {
        const bool publisher=AcquirePartialPeers();
        for (uint32_t i=0;i<4;++i) epochMarker_.SetValue(i,epoch_);
        Fence<HardEvent::S_MTE3>();
        uint32_t published=publisher ? 0 : waves_;
        while (readyWaves_[0]<waves_ || readyWaves_[1]<waves_ ||
               (UseRelaySplit() && readyRelayWaves_<waves_) ||
               (c_->topology!=uint32_t(Topology::Direct) && partialWaves_<waves_) || published<waves_) {
            ProgressReady();
            if (published<waves_ && PartialReady(published)) PublishMemPartial(published++);
        }
        // All summary/MEM publications read epochMarker_. Drain them before
        // releasing this core's ConsumerDone and before the next replay.
        Fence<HardEvent::MTE3_S>();
        Marker(marker_,base_+l_.ConsumerDone(bank_,core_),epoch_);
    }
    __aicore__ void ReduceLoop() {
        InitOutputs();
        // Every direct-UB payload writer still waits for remote reuse credits;
        // a coordinator's credit wait cannot authorize the other cores.
        AcquirePartialPeers();
        uint32_t partial=0,final=0;
        while (partial<waves_ || final<waves_) {
            if (partial<waves_ && (UseRelaySplit() ? RelayReady(partial) : IncomingReady(0,partial))) {
                const auto* range=ranges_+partial;
                ComputeRange(range,false);
                if (c_->topology!=uint32_t(Topology::Direct))
                    Marker(marker_,base_+l_.PartialDone(bank_,core_,partial),epoch_);
                ++partial;
            }
            if (final<waves_ && (UseRelaySplit() ? (IncomingReady(0,final) && IncomingReady(1,final))
                                                 : (final<partial && IncomingReady(1,final)))) {
                const auto* range=ranges_+kMaxWaves+final;
                ComputeRange(range,true);
                ++final;
            }
        }
        FinishOutputs();
        Marker(marker_,base_+l_.ConsumerDone(bank_,core_),epoch_);
    }
    __ubuf__ const Config* c_; __gm__ const Send* sends_; __gm__ const Task* tasks_;
    __ubuf__ const Range* ranges_; __ubuf__ const Link *incoming_,*outgoing_;
    uint32_t readyWaves_[kStages]{},readyRelayWaves_=0,partialWaves_=0,descriptorBegin_=0,outputOrdinal_=0;
    bool descriptorsCached_=false;
    uint64_t base_,expert_,output_,epoch_; uint32_t core_,bank_,waves_;
    Layout l_{Topology::Direct}; TPipe pipe_; TBuf<TPosition::VECCALC> buffer_;
    LocalTensor<uint8_t> ub_,descriptor_,taskDescriptor_; LocalTensor<uint64_t> marker_,status_,epochMarker_;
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
