// Copyright (c) 2026, Lu Lu
// In-process peers replace SHMEM address translation, never production transport.
#pragma once
#include <kernel_operator.h>
#include <cassert>
#include <atomic>
#include <vector>
namespace deep_ep {
constexpr uint64_t kEpServerDedupWindowBytes=32ULL*1024*1024;
namespace rdma{constexpr unsigned kCoreBytes=128*1024;}
namespace comm{
inline uint64_t payloadBegin=0,payloadEnd=0;
inline std::atomic<unsigned> payloadWrites{0};
struct TransportView{
    const uint64_t* peer_words=nullptr;
    uint8_t* rdma_remote_base=nullptr;uint8_t* rdma_stage_base=nullptr;
    unsigned rank=0,num_ranks=0,ranks_per_host=16,stage_block_num=0,backend=1;
    uint64_t peer_mem_bytes=0;
    uint8_t* peer_ptr(unsigned p)const{return reinterpret_cast<uint8_t*>(peer_words[p]);}
    uint8_t* local_ptr()const{return peer_ptr(rank);}
};
inline bool SameHost(const TransportView& v,unsigned p){return v.rank/16==p/16;}
inline bool RemoteWrite(const TransportView& v,unsigned p){return !SameHost(v,p);}
inline void Check(const TransportView& v,unsigned p,uint64_t o,uint64_t n){assert(p<32&&o+n<=v.peer_mem_bytes);}
inline uint8_t* RemoteAddress(const TransportView& v,unsigned p,uint64_t o){return v.peer_ptr(p)+o;}
inline uint8_t* Stage(const TransportView& v,unsigned n){assert(n<=rdma::kCoreBytes);return v.rdma_stage_base+testCore*rdma::kCoreBytes;}
inline void Put(const TransportView& v,unsigned peer,uint8_t* d,uint8_t* s,unsigned n,uint8_t*){
    const uint64_t offset=d-v.peer_ptr(peer);
    if(offset%kEpServerDedupWindowBytes>=payloadBegin && offset%kEpServerDedupWindowBytes<payloadEnd)++payloadWrites;
    std::lock_guard<std::mutex> g(dmaMutex);std::memcpy(d,s,n);
}
struct PutBatchState {
    struct Request {unsigned peer;uint8_t* dst;uint8_t* src;unsigned bytes;};
    std::vector<Request> requests;
};
inline void PutBatch(const TransportView& view,unsigned peer,uint8_t* dst,uint8_t* src,unsigned bytes,
                     uint8_t* scratch,PutBatchState& state,bool submit,uint32_t=7) {
    state.requests.push_back({peer,dst,src,bytes});
    if(submit) {
        for(const auto& r:state.requests)Put(view,r.peer,r.dst,r.src,r.bytes,scratch);
        state.requests.clear();
    }
}
inline void Quiet(unsigned,uint8_t*){}
}}
