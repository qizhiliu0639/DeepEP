// Copyright (c) 2026, Lu Lu
// Native TileXR transport experiment. Retains fragmented product packets in
// registered staging; publishes one SQ batch/doorbell and retires its tail CQE.
#pragma once
#include <deep_ep/comm/transport.hpp>
#include <deep_ep/comm/tilexr/tilexr_rdma_write.h>
namespace deep_ep::ubx {
class UBXTransportAdapter {
    comm::TransportView view_{};
    const __gm__ TileXRRDMADeviceView* views_=nullptr;
    __gm__ uint8_t* stage_=nullptr;
    AscendC::LocalTensor<uint8_t> work_,contextStorage_;
    uint32_t packet_=0,capacity_=0,pending_=0,remaining_=0,peer_=0,qp_=0;
    bool posted_=false;
    uint64_t offsets_[64]{};
    uint32_t lengths_[64]{};
    __aicore__ inline const __gm__ TileXRRDMADeviceView* NativeView() const {return views_+peer_*16U+qp_;}
    __aicore__ inline void Submit() {
        using namespace TileXR;
        using namespace TileXR::RdmaWire;
        RDMAWriteContext context(contextStorage_);
        const auto snapshot=RdmaDeviceDetail::LoadView(NativeView());
        if(snapshot.queue.pendingCapacity>4096U || !snapshot.queue.pendingCapacity ||
           ValidatePipelineView(snapshot)) {trap();return;}
        if(context.RestoreView(snapshot,NativeView())) {trap();return;}
        const auto& v=context.View(); const auto& q=v.queue;
        RdmaDeviceDetail::ContextIO io(context,work_);
        auto s=io.LoadState();
        // This source runtime deliberately rejects physical SQ/CQ wraparound.
        if(s.error || (s.reserved[0] && s.reserved[0]!=kPipelineStateTag) ||
           q.pendingCapacity>4096U || !q.pendingCapacity || pending_>q.maxSendWr ||
           s.producer+pending_>=q.sqDepth || s.cqConsumer+1U>=q.cqDepth || s.reserved[3]) {
            trap();return;
        }
        const auto first=s.producer,wr=s.reserved[1];
        s.reserved[0]=kPipelineStateTag;
        io.StorePending(q.pendingBatches+(s.reserved[2]%q.pendingCapacity)*8U,
                        PendingBatch(first+pending_,wr+pending_-1U,pending_));
        ++s.reserved[2];s.reserved[3]+=pending_;s.producer+=pending_;s.reserved[1]+=pending_;
        io.StoreState(s);
        EncodeStop(io,s.producer,q.sqDepth);
        io.Publish(q.sq+s.producer*kEntryBytes,kStopOffset,kEntryBytes);
        for(uint32_t i=0;i<pending_;++i)
            EncodePipelineWrite(io,i,v,first+i,wr+i,
                uint64_t(stage_)-v.localAddress+uint64_t(i)*packet_,offsets_[i],lengths_[i],i+1U==pending_);
        if(pending_>1U)io.Publish(q.sq+(first+1U)*kEntryBytes,kPipelineWqeOffset+kEntryBytes,(pending_-1U)*kEntryBytes);
        io.Publish(q.sq+first*kEntryBytes,kPipelineWqeOffset,kEntryBytes);
        if(q.dbMode==TILEXR_RDMA_DB_SOFT){StoreBe(io,kRecordOffset,uint32_t(s.producer),4U);io.Publish(q.sqDbr,kRecordOffset,4U);}
        io.Ring(SqDbAddress(q,s.producer),SqDbValue(q.sqDbValue,s.producer));
        if(context.Save()){trap();return;}
        posted_=true;
    }
public:
    __aicore__ inline void Init(const comm::TransportView& view,uint32_t packetBytes,
        const AscendC::LocalTensor<uint8_t>& scratch,const __gm__ TileXRRDMADeviceView* views,uint32_t qpIndex) {
        view_=view;views_=views;qp_=qpIndex;packet_=packetBytes;
        if(!views || qpIndex>=16U || !packetBytes || packetBytes%512U || packetBytes>rdma::kCoreBytes){trap();return;}
        capacity_=rdma::kCoreBytes/packetBytes;if(capacity_>64U)capacity_=64U;
        stage_=comm::Stage(view_,capacity_*packet_);
        work_=scratch;contextStorage_=scratch[4608U];
    }
    __aicore__ inline uint32_t RemoteBatchCapacity() const{return capacity_;}
    __aicore__ inline void BeginRemoteBatch(uint32_t peer,uint32_t count){
        FlushRemote();if(!count || count>capacity_ || peer>=32U){trap();return;}
        peer_=peer;remaining_=count;
    }
    __aicore__ inline void SendRemoteAsync(uint32_t peer,uint64_t offset,__ubuf__ uint8_t* packet,uint32_t bytes){
        if(posted_)FlushRemote();
        if(!bytes || bytes%512U || bytes>packet_ || peer>=32U || (remaining_ && peer!=peer_)){trap();return;}
        comm::Check(view_,peer,offset,bytes);peer_=peer;
        asc_copy_ub2gm_align(stage_+uint64_t(pending_)*packet_,packet,1U,bytes,asc_store_l2_cache_mode::NOTALLOC_CLEAN,bytes,bytes);
        asc_sync_notify(PIPE_MTE3,PIPE_S,EVENT_ID7);asc_sync_wait(PIPE_MTE3,PIPE_S,EVENT_ID7);
        // Views register the original allocation; product peer pointers include a global-rank bias.
        offsets_[pending_]=uint64_t(peer)*1024U+offset;lengths_[pending_++]=bytes;
        if(!remaining_ || --remaining_==0U)Submit();
    }
    __aicore__ inline void FlushRemote(){
        if(remaining_){trap();return;}if(!posted_)return;
        TileXR::RDMAWriteContext context(contextStorage_);
        if(context.Restore(NativeView())){trap();return;}
        const auto status=TileXR::RDMAWait(NativeView(),work_,context);
        const auto saved=context.Save();
        if(status || saved){trap();return;}
        posted_=false;pending_=0;
    }
    __aicore__ inline void SendLocal(uint32_t peer,uint64_t offset,__ubuf__ uint8_t* packet,uint32_t bytes){
        if(!bytes || bytes%32U || !comm::SameHost(view_,peer)){trap();return;}
        comm::Check(view_,peer,offset,bytes);
        asc_copy_ub2gm_align(view_.peer_ptr(peer)+offset,packet,1U,bytes,asc_store_l2_cache_mode::NOTALLOC_CLEAN,bytes,bytes);
        asc_sync_notify(PIPE_MTE3,PIPE_S,EVENT_ID7);asc_sync_wait(PIPE_MTE3,PIPE_S,EVENT_ID7);
    }
};
}
