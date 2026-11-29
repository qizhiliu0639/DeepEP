// Copyright (c) 2026, Lu Lu
// Independent UBX dispatch: sparse source/token landing, local fanout, relay,
// dense receive copyout and bank/epoch completion. Uses only product transport.
#pragma once
#include <deep_ep/impls/ep/ubx/device_io.hpp>
#include <deep_ep/impls/ep/ubx/local_sender.hpp>
#include <deep_ep/impls/ep/ubx/relay.hpp>
#include <deep_ep/impls/ep/ubx/receiver.hpp>
#include <deep_ep/impls/ep/ubx/planning/receiver_ready.hpp>
#include <deep_ep/impls/ep/ubx/route_sync.hpp>
#include <deep_ep/impls/ep/ubx/planning/tasks.hpp>
#include <deep_ep/impls/ep/ubx/planning/vector_plan.hpp>
#include <deep_ep/impls/ep/ubx/planning/packet_shape.hpp>

#include <deep_ep/impls/ep/ubx/stage_profile.hpp>
namespace deep_ep::ubx {
template<class T> struct DeviceDispatch {
    StageProfile timing;
    comm::TransportView view;
    UBXTransportAdapter transport;
    __ubuf__ uint8_t *routes, *work, *slots, *sdk;
    __gm__ uint8_t *x, *ids, *weights, *scales;
    __gm__ uint8_t *output, *outputScales, *expertCounts, *sendCounts;
    __gm__ uint8_t *types, *identity, *relayIndex, *sourceMask, *sourceWeights;
    __gm__ uint8_t *dispatchRoutes, *rowWeights, *rowExperts;
    uint32_t rank, bs, epoch, core;
    uint64_t bank;
    static constexpr auto layout = T::workspace;
    static constexpr auto token = T::token;
    bool live[8]{};
    __aicore__ inline __ubuf__ uint8_t* Raw() { return work + T::PlanBytes; }
    __aicore__ inline __ubuf__ uint32_t* Pending() { return reinterpret_cast<__ubuf__ uint32_t*>(work); }
    __aicore__ inline __ubuf__ uint32_t* Next() { return Pending()+T::MaxBS; }
    __aicore__ inline __ubuf__ uint32_t* Indices() { return Next()+T::MaxBS; }
    __aicore__ inline __ubuf__ uint32_t* Prefix() { return reinterpret_cast<__ubuf__ uint32_t*>(work+Align(uint64_t(T::MaxBS)*12,32)); }
    __aicore__ inline __ubuf__ uint8_t* Slot(uint32_t i) { return slots + uint64_t(i)*token.localTokenStride; }
    __aicore__ inline uint32_t ReadWord(uint64_t offset) {
        ReadBytes(Raw(),view.local_ptr()+offset,32); ReadFence();
        return reinterpret_cast<__ubuf__ uint32_t*>(Raw())[0];
    }
    __aicore__ inline void WriteWord(uint64_t offset,uint32_t value) {
        ClearPacket(Raw(),32); reinterpret_cast<__ubuf__ uint32_t*>(Raw())[0]=value;
        ScalarPublish(); WriteBytes(view.local_ptr()+offset,Raw(),32); WriteFence();
    }
    __aicore__ inline void Progress() {}
    __aicore__ inline void FlushRemote() { StageProfile::Scope timed(timing,14); transport.FlushRemote(); }
    __aicore__ inline void Drain() { WriteFence(); FlushRemote(); }
    __aicore__ inline uint32_t ReadConsumed(uint32_t peer) { return ReadWord(bank+layout.ConsumedOffset(peer)); }
    __aicore__ inline void PublishCoreDone(uint32_t c,uint32_t e) { WriteWord(bank+layout.CoreDoneOffset(c),e); }
    __aicore__ inline uint32_t ReadCoreDone(uint32_t c) { return ReadWord(bank+layout.CoreDoneOffset(c)); }
    __aicore__ inline void PublishConsumed(uint32_t source,uint32_t consumer,uint32_t e) {
        ClearPacket(Slot(0),512); SetEpoch(Slot(0),512,e); ScalarPublish();
        // Ack epoch lives in the first word as well as its fragment flag.
        reinterpret_cast<__ubuf__ uint32_t*>(Slot(0))[0]=e; ScalarPublish();
        Send(source,bank+layout.ConsumedOffset(consumer),Slot(0),512);
    }
    __aicore__ inline void Send(uint32_t peer,uint64_t offset,__ubuf__ uint8_t* data,uint32_t bytes) {
        ScalarPublish();
        if (comm::RemoteWrite(view,peer)) transport.SendRemoteAsync(peer,offset,data,bytes);
        else transport.SendLocal(peer,offset,data,bytes);
    }
    __aicore__ inline bool ReadyAt(uint64_t offset,uint32_t bytes,uint32_t e) {
        for(uint32_t f=480;f<bytes;f+=512) {
            ReadBytes(Raw(),view.local_ptr()+offset+f,32);ReadFence();
            auto flag=reinterpret_cast<__ubuf__ uint32_t*>(Raw());
            for(uint32_t j=0;j<8;++j) if(flag[j]!=e) return false;
        }
        return true;
    }
    __aicore__ inline __ubuf__ uint32_t* Route(uint32_t) {
        return reinterpret_cast<__ubuf__ uint32_t*>(routes+32);
    }
    __aicore__ inline uint32_t SourceBS(uint32_t) {
        return reinterpret_cast<__ubuf__ uint32_t*>(routes)[0];
    }
    __aicore__ inline void PrepareOwnRoute() {
        StageProfile::Scope timed(timing,1);
        auto raw=routes;
        ClearPacket(raw,T::RouteRawStride);
        ReadBytes(raw+32,ids,bs*T::TopK*4);ReadFence();
        reinterpret_cast<__ubuf__ uint32_t*>(raw)[0]=bs;
        for(uint32_t b=0;b<bs;++b) {
            uint32_t mask=0;
            for(uint32_t k=0;k<T::TopK;++k) {
                const auto id=Route(rank)[b*T::TopK+k];
                if(id==UINT32_MAX) continue;
                if(id>=T::NumExperts) trap();
                for(uint32_t j=0;j<k;++j) if(Route(rank)[b*T::TopK+j]==id) trap();
                mask|=uint32_t(1)<<k;
            }
            // Only core 0 owns per-source metadata (capacity-sized outputs).
            if(core==0) {
                ClearPacket(Raw(),32);reinterpret_cast<__ubuf__ uint32_t*>(Raw())[0]=mask;
                ScalarPublish();WriteBytes(sourceMask+uint64_t(b)*4,Raw(),4);WriteFence();
                ReadBytes(Raw(),weights+uint64_t(b)*T::TopK*4,T::TopK*4);ReadFence();
                WriteBytes(sourceWeights+uint64_t(b)*T::TopK*4,Raw(),T::TopK*4);WriteFence();
            }
        }
        if(core==0) for(uint32_t b=bs;b<T::MaxBS;++b) {
            ClearPacket(Raw(),T::TopK*4>32?Align(T::TopK*4,32):32);ScalarPublish();
            WriteBytes(sourceMask+uint64_t(b)*4,Raw(),4);
            WriteBytes(sourceWeights+uint64_t(b)*T::TopK*4,Raw(),T::TopK*4);WriteFence();
        }
    }
    __aicore__ inline void PublishRoute(uint32_t peer,uint32_t source,uint32_t,uint32_t e) {
        Encode(Raw(),routes,T::RouteRawStride,T::RouteWireStride,e);
        Send(peer,bank+layout.RouteOffset(source),Raw(),T::RouteWireStride);
    }
    __aicore__ inline void AcquireSource(uint32_t source) {
            const auto offset=bank+layout.RouteOffset(source);
            while(!ReadyAt(offset,T::RouteWireStride,epoch)) Progress();
            ReadBytes(Raw(),view.local_ptr()+offset,T::RouteWireStride);ReadFence();
            Decode(routes,Raw(),T::RouteRawStride);
            if(SourceBS(source)>T::MaxBS) trap();
    }
    // Four dedicated relay workers exchange one route replica per route group,
    // then forward each landed source within their four-rank local group.
    __aicore__ inline void PublishLocalRoutes() {
        StageProfile::Scope timed(timing,13);
        for(uint32_t lane=core;lane<T::RanksPerServer;lane+=T::RemoteSendCores)
            PublishRoute(rank/T::RanksPerServer*T::RanksPerServer+lane,rank,bs,epoch);
    }
    __aicore__ inline void ReplicateRoutes(uint32_t worker) {
        StageProfile::Scope timed(timing,13);
        if(worker>=T::NumRouteGroups)return;
        PrepareOwnRoute();
        Encode(Raw(),routes,T::RouteRawStride,T::RouteWireStride,epoch);
        const uint32_t peer=(1-rank/T::RanksPerServer)*T::RanksPerServer+
            worker*T::RouteGroupSize+(rank%T::RanksPerServer)%T::RouteGroupSize;
        const uint32_t sourceSlot=(rank%T::RanksPerServer)/T::RouteGroupSize;
        Send(peer,bank+layout.RouteLandingOffset(sourceSlot),Raw(),T::RouteWireStride);
        // Every source publishes before waiting for the corresponding inbound
        // replica; local fanout never needs another worker's QP or SDK scratch.
        const uint32_t source=(1-rank/T::RanksPerServer)*T::RanksPerServer+
            worker*T::RouteGroupSize+(rank%T::RanksPerServer)%T::RouteGroupSize;
        const uint64_t incoming=bank+layout.RouteLandingOffset(worker);
        while(!ReadyAt(incoming,T::RouteWireStride,epoch))Progress();
        ReadBytes(Raw(),view.local_ptr()+incoming,T::RouteWireStride);ReadFence();
        const uint32_t localGroup=(rank%T::RanksPerServer)/T::RouteGroupSize;
        for(uint32_t lane=0;lane<T::RouteGroupSize;++lane) {
            const uint32_t localPeer=rank/T::RanksPerServer*T::RanksPerServer+localGroup*T::RouteGroupSize+lane;
            Send(localPeer,bank+layout.RouteOffset(source),Raw(),T::RouteWireStride);
        }
        FlushRemote();
    }
    __aicore__ inline void PackToken(uint32_t sourceToken,uint32_t slot) {
        ClearPacket(Raw(),token.payloadBytes);
        ReadBytes(Raw(),x+uint64_t(sourceToken)*token.hiddenBytes,token.hiddenBytes);ReadFence();
        if constexpr(T::Prequantized) {
            ReadBytes(Raw()+token.scaleOffset,scales+uint64_t(sourceToken)*token.scaleBytes,token.scaleBytes);ReadFence();
        }
        // Weight offset need not be 32B aligned; stage via a separate aligned area.
        ReadBytes(Raw()+Align(token.payloadBytes,32),weights+uint64_t(sourceToken)*T::TopK*4,T::TopK*4);ReadFence();
        for(uint32_t k=0;k<T::TopK;++k)
            reinterpret_cast<__ubuf__ uint32_t*>(Raw()+token.weightOffset)[k]=
                reinterpret_cast<__ubuf__ uint32_t*>(Raw()+Align(token.payloadBytes,32))[k];
        Encode(Slot(slot),Raw(),token.payloadBytes,token.localTokenStride,epoch);
    }
    __aicore__ inline __ubuf__ uint32_t* ShapeFirst() {return Pending()+T::PacketCapacity;}
    __aicore__ inline __ubuf__ uint32_t* ShapeLength() {return Pending()+2*T::PacketCapacity;}
    __aicore__ inline __ubuf__ uint32_t* ShapeTail() {return Pending()+3*T::PacketCapacity;}
    __aicore__ inline uint32_t ShapePackets(uint32_t source,uint32_t group,uint32_t batch) {
        auto flags=reinterpret_cast<__ubuf__ uint32_t*>(Raw());
        const uint32_t first=(rank/T::RanksPerServer*T::RanksPerServer+group*T::PayloadGroupSize)*T::ExpertsPerRank;
        planning::RouteHits(flags,Route(source),batch*T::TopK,first,first+T::PayloadGroupSize*T::ExpertsPerRank);
        for(uint32_t b=0;b<batch;++b) {
            uint32_t hit=T::FullSend;
            for(uint32_t k=0;k<T::TopK;++k)hit|=flags[b*T::TopK+k];
            Pending()[b]=hit;
        }
        return planning::BuildPacketShapes<T::MaxTokens>(Pending(),batch,ShapeFirst(),ShapeLength(),ShapeTail());
    }
    __aicore__ inline void RemoteSend() {
        StageProfile::Scope timed(timing,5);
        const uint32_t group=core/T::RemoteSendCoresPerGroup;
        auto flags=reinterpret_cast<__ubuf__ uint32_t*>(Raw());
        const uint32_t first=((1-rank/T::RanksPerServer)*T::RanksPerServer+group*T::PayloadGroupSize)*T::ExpertsPerRank;
        planning::RouteHits(flags,Route(rank),bs*T::TopK,first,first+T::PayloadGroupSize*T::ExpertsPerRank);
        for(uint32_t b=0;b<bs;++b) {
            uint32_t hit=T::FullSend;
            for(uint32_t k=0;k<T::TopK;++k)hit|=flags[b*T::TopK+k];
            Pending()[b]=hit;
        }
        const uint32_t count=planning::BuildPacketShapes<T::MaxTokens>(Pending(),bs,ShapeFirst(),ShapeLength(),ShapeTail());
        const auto owned=planning::OwnedTasks(count,core%T::RemoteSendCoresPerGroup,T::RemoteSendCoresPerGroup);
        const uint32_t peer=(1-rank/T::RanksPerServer)*T::RanksPerServer+
            rank%T::PayloadGroupSize+group*T::PayloadGroupSize;
        const uint32_t capacity=transport.RemoteBatchCapacity();
        for(uint32_t i=owned.first;i<owned.first+owned.count;++i) {
            if((i-owned.first)%capacity==0) {
                const uint32_t remaining=owned.first+owned.count-i;
                transport.BeginRemoteBatch(peer,remaining<capacity?remaining:capacity);
            }
            const uint32_t start=ShapeFirst()[i],n=ShapeLength()[i];
            for(uint32_t j=0;j<n;++j)PackToken(start+j,j);
            Send(peer,bank+layout.RelayOffset(rank,start),Slot(0),n*token.remoteTokenStride);
        }
    }
    // A local core owns a contiguous source-token range; each token is loaded
    // once and fans out to all same-server experts selected in its true route.
    struct LocalIO {
        DeviceDispatch& d;uint32_t begin,count;
        __aicore__ inline LocalSendTask Task(uint32_t i) {
            const uint32_t b=begin+i/T::TopK,k=i%T::TopK,id=d.Route(d.rank)[b*T::TopK+k];
            const bool valid=id!=UINT32_MAX && id/T::ExpertsPerRank/T::RanksPerServer==d.rank/T::RanksPerServer;
            return {b,valid?id/T::ExpertsPerRank:UINT32_MAX,
                valid?d.bank+layout.RecvOffset(id%T::ExpertsPerRank,d.rank,b):0};
        }
        __aicore__ inline void Acquire(uint32_t s) {d.AcquireSlot(s);}
        __aicore__ inline void LoadToken(uint32_t b,uint32_t s) {d.PackToken(b,s);}
        __aicore__ inline void WaitLoad(uint32_t) {}
        __aicore__ inline void IssueLocal(uint32_t p,uint64_t o,uint32_t s) {if(p!=UINT32_MAX)d.LocalWrite(p,o,s);}
        __aicore__ inline void Record(uint32_t s) {d.RecordSlot(s);}
        __aicore__ inline void Finish() {d.FinishSlots();}
    };
    __aicore__ inline void AcquireSlot(uint32_t s) {
        if(live[s]) {asc_sync_wait(PIPE_MTE3,PIPE_MTE2,event_t(s));live[s]=false;}
    }
    __aicore__ inline void RecordSlot(uint32_t s) {
        asc_sync_notify(PIPE_MTE3,PIPE_MTE2,event_t(s));live[s]=true;
    }
    __aicore__ inline void FinishSlots() {
        for(uint32_t s=0;s<8;++s) AcquireSlot(s);
        WriteFence();
    }
    __aicore__ inline void LocalWrite(uint32_t peer,uint64_t offset,uint32_t slot) {
        comm::Check(view,peer,offset,token.localTokenStride);ScalarPublish();
        WriteBytes(view.peer_ptr(peer)+offset,Slot(slot),token.localTokenStride);
    }
    struct RelayIO {
        DeviceDispatch& d;uint32_t source,begin;
        __aicore__ inline RelayTask Task(uint32_t i) {
            return {source,begin+i,0,T::TopK};
        }
        __aicore__ inline bool Ready(const RelayTask& t,uint32_t e) {
            bool needed=false;
            for(uint32_t k=0;k<T::TopK;++k) {
                const uint32_t id=d.Route(source)[t.sourceToken*T::TopK+k];
                needed|=id!=UINT32_MAX && id/T::ExpertsPerRank/T::PayloadGroupSize==d.rank/T::PayloadGroupSize;
            }
            if(!needed)return true;
            const uint32_t tail=d.ShapeTail()[t.sourceToken];
            return tail!=UINT32_MAX &&
                d.ReadyAt(d.bank+layout.RelayOffset(source,tail),token.remoteTokenStride,e) &&
                d.ReadyAt(d.bank+layout.RelayOffset(source,t.sourceToken),token.remoteTokenStride,e);
        }
        __aicore__ inline void Acquire(uint32_t s) {d.AcquireSlot(s);}
        __aicore__ inline void LoadRemote(const RelayTask& t,uint32_t s) {
            // Tokens with no local hit have zero effective deliveries; avoid an
            // unnecessary read of their unsent sparse landing slot.
            bool hit=false;
            for(uint32_t k=0;k<T::TopK;++k) if(Delivery(t,k).peer!=UINT32_MAX) hit=true;
            if(hit) ReadBytes(d.Slot(s),d.view.local_ptr()+d.bank+layout.RelayOffset(source,t.sourceToken),token.remoteTokenStride);
        }
        __aicore__ inline void WaitLoad(uint32_t) {ReadFence();}
        __aicore__ inline LocalSendTask Delivery(const RelayTask& t,uint32_t k) {
            const uint32_t id=d.Route(source)[t.sourceToken*T::TopK+k];
            const bool hit=id!=UINT32_MAX && id/T::ExpertsPerRank/T::PayloadGroupSize==d.rank/T::PayloadGroupSize;
            return {t.sourceToken,hit?id/T::ExpertsPerRank:UINT32_MAX,
                hit?d.bank+layout.RecvOffset(id%T::ExpertsPerRank,source,t.sourceToken):0};
        }
        __aicore__ inline void IssueLocal(uint32_t p,uint64_t o,uint32_t s) {if(p!=UINT32_MAX)d.LocalWrite(p,o,s);}
        __aicore__ inline void Record(uint32_t s) {d.RecordSlot(s);}
        __aicore__ inline void Finish() {d.FinishSlots();}
    };
    // Each source has one receiver owner, independent of physical core count.
    // Publish counts and retained routes before any worker waits for Prefix.
    __aicore__ inline void PublishSourceCounts(uint32_t worker) {
        StageProfile::Scope timed(timing,2);
        const auto owned=planning::OwnedSources(T::EP,worker,T::RecvWorkers);
        for(uint32_t source=owned.first;source<owned.first+owned.count;++source) {
            AcquireSource(source);
            ScalarPublish();WriteBytes(dispatchRoutes+uint64_t(source)*T::MaxBS*T::TopK*4,
                routes+32,T::MaxBS*T::TopK*4);WriteFence();
            ClearPacket(Raw(),layout.countStride);
            planning::SourceCounts(reinterpret_cast<__ubuf__ uint32_t*>(Raw()),Route(source),
                SourceBS(source)*T::TopK,rank*T::ExpertsPerRank,T::ExpertsPerRank);
            ScalarPublish();WriteBytes(view.local_ptr()+bank+layout.CountOffset(source),Raw(),layout.countStride);
            WriteFence();WriteWord(bank+layout.CountReadyOffset(source),epoch);
        }
    }
    __aicore__ inline void BuildPrefix() {
        StageProfile::Scope timed(timing,3);
        // Only the small EP x ExpertsPerRank count table is serialized here.
        for(uint32_t source=0;source<T::EP;++source) {
            while(ReadWord(bank+layout.CountReadyOffset(source))!=epoch) Progress();
            ReadBytes(Raw(),view.local_ptr()+bank+layout.CountOffset(source),layout.countStride);ReadFence();
            for(uint32_t expert=0;expert<T::ExpertsPerRank;++expert)
                Prefix()[expert*T::EP+source]=reinterpret_cast<__ubuf__ uint32_t*>(Raw())[expert];
        }
        planning::InclusivePrefix32(Prefix(),T::ExpertsPerRank);
        uint32_t row=0;
        for(uint32_t expert=0;expert<T::ExpertsPerRank;++expert) {
            const uint32_t start=row;
            row=Prefix()[(expert+1)*T::EP-1];
            ClearPacket(Raw(),32);reinterpret_cast<__ubuf__ uint64_t*>(Raw())[0]=row-start;
            ScalarPublish();WriteBytes(expertCounts+expert*8,Raw(),8);WriteFence();
        }
        ScalarPublish();WriteBytes(sendCounts,reinterpret_cast<__ubuf__ uint8_t*>(Prefix()),T::NumExperts*4);
        WriteBytes(view.local_ptr()+bank+layout.planningBase,reinterpret_cast<__ubuf__ uint8_t*>(Prefix()),T::NumExperts*4);
        WriteFence();WriteWord(bank+layout.EpochOffset(0)+32,epoch);
    }
    struct ReceiveIO {
        DeviceDispatch& d;uint32_t expert,source,start,directoryBegin;
        __aicore__ inline planning::ReceiveTask Task(uint32_t i) {
            const uint32_t v=d.Directory()[directoryBegin+i];
            return {expert,source,v/T::TopK,v%T::TopK,uint64_t(start)+i};
        }
        static constexpr uint32_t FlagBytes=planning::ReceiverSampleTasks*(token.localTokenStride/512U)*32U;
        static_assert(FlagBytes+4U*256U<=T::WorkBytes-T::PlanBytes, "receiver sample workspace exceeds Raw");
        // Four padded register buffers after the samples; Raw has at least
        // payloadBytes+4096 bytes, and eight flag samples use <= payload+512.
        __aicore__ inline __ubuf__ uint32_t* SampleIndices() {return reinterpret_cast<__ubuf__ uint32_t*>(d.Raw()+FlagBytes);}
        __aicore__ inline __ubuf__ uint32_t* ReadyIndices() {return SampleIndices()+64;}
        __aicore__ inline __ubuf__ uint32_t* WaitingIndices() {return SampleIndices()+128;}
        __aicore__ inline uint32_t ReadyIndex(uint32_t i) {return ReadyIndices()[i];}
        __aicore__ inline uint32_t WaitingIndex(uint32_t i) {return WaitingIndices()[i];}
        template<class P> __aicore__ inline uint32_t CheckReady(P indices,uint32_t n,uint32_t e) {
            constexpr uint32_t fragments=token.localTokenStride/512U;
            for(uint32_t i=0;i<n;++i) {
                SampleIndices()[i]=indices[i];
                const auto task=Task(indices[i]);
                ReadTokenFlags(d.Raw()+i*fragments*32U,
                    d.view.local_ptr()+d.bank+layout.RecvOffset(expert,source,task.sourceToken),fragments);
            }
            ReadFence();
            return planning::CompactReceiverReady(reinterpret_cast<__ubuf__ uint32_t*>(d.Raw()),
                fragments*8U,n,e,SampleIndices(),ReadyIndices(),WaitingIndices(),SampleIndices()+192);
        }
        __aicore__ inline void AcquireGroup(uint32_t g) {d.AcquireSlot(g%8);}
        __aicore__ inline void Load(const planning::ReceiveTask& t,uint32_t s) {
            ReadTokenPayload(d.Slot(s),d.view.local_ptr()+d.bank+layout.RecvOffset(expert,source,t.sourceToken),token.localTokenStride/512U);
        }
        __aicore__ inline void WaitLoad(uint32_t) {ReadFence();}
        __aicore__ inline void CopyoutBatch(const uint32_t* indices,uint32_t base,uint32_t n) {
            for(uint32_t i=0;i<n;++i) d.Copyout(Task(indices[i]),base+i);
        }
        __aicore__ inline void RecordGroup(uint32_t g) {d.RecordSlot(g%8);}
        __aicore__ inline void Finish() {d.FinishSlots();}
    };
    __aicore__ inline void Copyout(const planning::ReceiveTask& t,uint32_t slot) {
        // Dedicated per-slot metadata stays live until its group's MTE3 event.
        // Never mutate the incoming wire or one shared scratch while DMA reads it.
        auto aux=slots+T::WireTokensBytes+uint64_t(slot)*T::OutputAuxStride;
        constexpr uint32_t weightOffset=Align(token.scaleBytes,32);
        constexpr uint32_t identityOffset=weightOffset+Align(T::TopK*4,32);
        constexpr uint32_t zeroOffset=identityOffset+32;
        constexpr uint32_t expertOffset=zeroOffset+Align(T::TopK*8,32);
        ClearPacket(aux,T::OutputAuxStride);
        auto input=reinterpret_cast<__ubuf__ uint32_t*>(Slot(slot));
        for(uint32_t i=0;i<token.scaleBytes/4;++i)
            reinterpret_cast<__ubuf__ uint32_t*>(aux)[i]=input[token.scaleOffset/4+i];
        for(uint32_t k=0;k<T::TopK;++k)
            reinterpret_cast<__ubuf__ uint32_t*>(aux+weightOffset)[k]=input[token.weightOffset/4+k];
        auto row=reinterpret_cast<__ubuf__ uint32_t*>(aux+identityOffset);
        row[0]=t.sourceRank;row[1]=t.sourceToken;row[2]=t.topkIndex;
        reinterpret_cast<__ubuf__ uint32_t*>(aux+expertOffset)[0]=rank*T::ExpertsPerRank+t.localExpert;
        ScalarPublish();
        WriteBytes(output+t.outputRow*token.hiddenBytes,Slot(slot),token.hiddenBytes);
        if constexpr(T::Prequantized)
            WriteBytes(outputScales+t.outputRow*token.scaleBytes,aux,token.scaleBytes);
        WriteBytes(rowWeights+t.outputRow*T::TopK*4,aux+weightOffset,T::TopK*4);
        WriteBytes(identity+t.outputRow*12,aux+identityOffset,12);
        WriteBytes(rowExperts+t.outputRow*4,aux+expertOffset,4);
        WriteBytes(types+t.outputRow*4,aux+zeroOffset,4);
        WriteBytes(relayIndex+t.outputRow*T::TopK*8,aux+zeroOffset,T::TopK*8);
    }
    // Separate from Raw/Prefix/receiver queues: survives Prefix polling and payload DMA.
    __aicore__ inline __ubuf__ uint32_t* Directory() {
        return reinterpret_cast<__ubuf__ uint32_t*>(work+T::DirectoryOffset);
    }
    __aicore__ inline __ubuf__ uint32_t* DirectoryOffsets() {
        return reinterpret_cast<__ubuf__ uint32_t*>(work+T::DirectoryOffset+Align(uint64_t(T::MaxBS)*T::TopK*4U,32));
    }
    __aicore__ inline void PlanReceiveSource(uint32_t source) {
        uint32_t end=0;
        DirectoryOffsets()[0]=0;
        for(uint32_t expert=0;expert<T::ExpertsPerRank;++expert) {
            auto flags=reinterpret_cast<__ubuf__ uint32_t*>(Raw());
            const uint32_t id=rank*T::ExpertsPerRank+expert;
            planning::RouteHits(flags,Route(source),SourceBS(source)*T::TopK,id,id+1);
            for(uint32_t i=0;i<SourceBS(source)*T::TopK;++i)
                if(flags[i]) Directory()[end++]=i;
            DirectoryOffsets()[expert+1]=end;
        }
    }
    __aicore__ inline void Receive(uint32_t worker) {
        StageProfile::Scope timed(timing,8);
        PublishSourceCounts(worker);
        const auto owned=planning::OwnedSources(T::EP,worker,T::RecvWorkers);
        if(owned.count) {
            // Publish every owned Count first: another worker may already wait for it.
            // A single-source worker retains this route from PublishSourceCounts.
            if(owned.count>1) AcquireSource(owned.first);
            PlanReceiveSource(owned.first);
        }
        if(worker==0) BuildPrefix();
        { StageProfile::Scope timed(timing,4); while(ReadWord(bank+layout.EpochOffset(0)+32)!=epoch) Progress(); }
        ReadBytes(reinterpret_cast<__ubuf__ uint8_t*>(Prefix()),view.local_ptr()+bank+layout.planningBase,T::NumExperts*4);ReadFence();
        StageProfile::Scope payloadTiming(timing,15);
        for(uint32_t source=owned.first;source<owned.first+owned.count;++source) {
            if(source!=owned.first) {AcquireSource(source);PlanReceiveSource(source);}
            for(uint32_t expert=0;expert<T::ExpertsPerRank;++expert) {
                const uint32_t begin=DirectoryOffsets()[expert];
                const uint32_t count=DirectoryOffsets()[expert+1]-begin;
                const uint32_t record=expert*T::EP+source;
                ReceiveIO io{*this,expert,source,record?Prefix()[record-1]:0,begin};
                RunReceiver<T::RecvSlots,T::CopyoutBatch>(io,count,epoch,Pending(),Next());
            }
        }
    }
    __aicore__ inline void Run() {
        StageProfile::Scope timed(timing,12);
        epoch=ReadWord(layout.EpochOffset(core))+1;
        if(!epoch) trap();
        bank=uint64_t(BankEpoch::Bank(epoch))*kEpServerDedupWindowBytes;
        // Every role waits for all consumers before touching the bank; no role
        // can race a previous remote writer while resetting its core controls.
        { StageProfile::Scope timed(timing,0); BankEpoch::WaitReusable<T::EP>(*this,epoch,0,1); }
        WriteWord(layout.EpochOffset(core),epoch);
        transport.Init(view,T::MaxPacketBytes,sdk);
        if(core<T::RemoteSendCores) {
            PrepareOwnRoute();
            PublishLocalRoutes();
            RemoteSend();
            if constexpr(!T::RemoteSendReuseRecv) FlushRemote();
            if constexpr(T::RemoteSendReuseRecv) {
                Receive(T::RecvCores+core);
            }
            FlushRemote();
        } else if(core<T::RemoteSendCores+T::LocalSendCores) {
            PrepareOwnRoute();
            const uint32_t worker=core-T::RemoteSendCores;
            const auto owned=planning::OwnedTasks(bs,worker,T::LocalSendCores);
            LocalIO io{*this,owned.first,owned.count};{ StageProfile::Scope timed(timing,6); RunLocalSender<8>(io,owned.count*T::TopK); }
            if constexpr(T::LocalSendReuseRelay) {
                RunRelayWorker(T::RelayCores+worker);
            }
        } else if(core<T::RemoteSendCores+T::LocalSendCores+T::RelayCores) {
            ReplicateRoutes(core-T::RemoteSendCores-T::LocalSendCores);
            RunRelayWorker(core-T::RemoteSendCores-T::LocalSendCores);
        } else {
            const uint32_t worker=core-T::RemoteSendCores-T::LocalSendCores-T::RelayCores;
            Receive(worker);
        }
        { StageProfile::Scope timed(timing,9); BankEpoch::CoreDone(*this,core,epoch); }
        if(core==0) {
            { StageProfile::Scope timed(timing,10);
              for(uint32_t c=0;c<T::TotalCores;++c) while(ReadCoreDone(c)!=epoch) Progress(); }
            { StageProfile::Scope timed(timing,11);
              for(uint32_t source=0;source<T::EP;++source) PublishConsumed(source,rank,epoch);
              Drain(); }
        }
    }
    __aicore__ inline void RunRelayWorker(uint32_t worker) {
        StageProfile::Scope timed(timing,7);
        for(uint32_t group=0;group<T::NumPayloadGroups;++group) {
            const uint32_t source=(1-rank/T::RanksPerServer)*T::RanksPerServer+
                group*T::PayloadGroupSize+rank%T::PayloadGroupSize;
            AcquireSource(source);
            ShapePackets(source,(rank%T::RanksPerServer)/T::PayloadGroupSize,SourceBS(source));
            const auto owned=planning::OwnedTasks(SourceBS(source),worker,T::RelayWorkers);
            RelayIO io{*this,source,owned.first};
            RunRelay<T::RelaySlots>(io,owned.count,epoch,Pending(),Next());
        }
    }
};

template<class T>
__aicore__ inline void dispatch_body(
    __gm__ uint8_t* x,__gm__ uint8_t* ids,__gm__ uint8_t* weights,
    __gm__ uint8_t* output,__gm__ uint8_t* outputScales,__gm__ uint8_t* expertCounts,
    __gm__ uint8_t* sendCounts,__gm__ uint8_t* types,__gm__ uint8_t* identity,
    __gm__ uint8_t* relayIndex,__gm__ uint8_t* sourceMask,__gm__ uint8_t* sourceWeights,
    __gm__ uint8_t* scales,__gm__ uint8_t* peer_ptrs,__gm__ uint8_t* rdma_remote_base,
    __gm__ uint8_t* rdma_stage_base,__gm__ uint8_t* profile,
    __gm__ uint8_t* dispatchRoutes,__gm__ uint8_t* rowWeights,__gm__ uint8_t* rowExperts,
    int32_t rank,int32_t bs,int32_t ranksPerHost,int32_t backend,int32_t stageBlocks,
    int64_t peerBytes,int64_t ffts) {
    (void)profile;util_set_ffts_config(uint64_t(ffts));
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,T::UbBytes);auto ub=buffer.template Get<uint8_t>();
    auto base=reinterpret_cast<__ubuf__ uint8_t*>(ub.GetPhyAddr());
    comm::TransportView view{};
    view.peer_words=reinterpret_cast<__gm__ uint64_t*>(peer_ptrs);
    view.rdma_remote_base=rdma_remote_base;view.rdma_stage_base=rdma_stage_base;
    view.rank=rank;view.num_ranks=T::EP;view.ranks_per_host=ranksPerHost;
    view.stage_block_num=stageBlocks;view.backend=backend;view.peer_mem_bytes=peerBytes;
    DeviceDispatch<T> d{};
    d.view=view;d.routes=base;d.work=base+T::RoutesBytes;
    d.slots=d.work+T::WorkBytes;d.sdk=d.slots+T::TokensBytes;
    d.x=x;d.ids=ids;d.weights=weights;d.scales=scales;
    d.output=output;d.outputScales=outputScales;d.expertCounts=expertCounts;d.sendCounts=sendCounts;
    d.types=types;d.identity=identity;d.relayIndex=relayIndex;d.sourceMask=sourceMask;d.sourceWeights=sourceWeights;
    d.dispatchRoutes=dispatchRoutes;d.rowWeights=rowWeights;d.rowExperts=rowExperts;
    d.rank=rank;d.bs=bs;d.core=asc_get_block_idx();d.Run();d.timing.Save(profile,d.core);
}
} // namespace deep_ep::ubx
