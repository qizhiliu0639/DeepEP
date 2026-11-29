// Copyright (c) 2026, Lu Lu
// CPU memory-backed AscendC buffer double for actual UBX kernel control flow.
#pragma once
#define DEEPEP_UBX_CPU_DOUBLE 1
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <deque>
#include <cassert>
#define __aicore__
#define __ubuf__
#define __gm__
inline thread_local unsigned testRank=0,testCore=0;
inline unsigned asc_get_block_idx(){return testCore;}
inline unsigned asc_get_block_num(){return 4;}
using event_t=unsigned;
constexpr int PIPE_MTE2=0,PIPE_MTE3=1,PIPE_S=2,EVENT_ID7=7,EVENT_ID6=6;
inline void trap(){throw std::runtime_error("device trap");}
struct DeferredStore {
    uint8_t* dst;uint8_t* src;std::vector<uint8_t> bytes;uint64_t sequence;
};
inline std::mutex dmaMutex;
inline thread_local std::deque<DeferredStore> pendingWrites;
inline thread_local uint64_t issuedWrites=0,writeEvents[8]{};
inline void retireStores(uint64_t sequence) {
    std::lock_guard<std::mutex> g(dmaMutex);
    while(!pendingWrites.empty() && pendingWrites.front().sequence<=sequence) {
        const auto& store=pendingWrites.front();
        // Delay UB consumption until completion: producer may not overwrite it.
        assert(std::memcmp(store.src,store.bytes.data(),store.bytes.size())==0);
        std::memcpy(store.dst,store.src,store.bytes.size());pendingWrites.pop_front();
    }
}
inline void asc_sync_notify(int from,int to,event_t event){
    if(from==PIPE_MTE3 && to==PIPE_MTE2){assert(event<8);writeEvents[event]=issuedWrites;}
}
inline void asc_sync_wait(int from,int to,event_t event){
    if(from==PIPE_MTE3 && to==PIPE_MTE2){assert(event<8);retireStores(writeEvents[event]);}
    if(from==PIPE_MTE3 && to==PIPE_S)retireStores(issuedWrites);
}
enum class asc_load_l2_cache_mode{NOTALLOC_CLEAN};
enum class asc_store_l2_cache_mode{NOTALLOC_CLEAN};
inline void asc_copy_gm2ub_align(uint8_t* d,uint8_t* s,unsigned blocks,unsigned n,
    unsigned,unsigned,bool,asc_load_l2_cache_mode,unsigned srcStride,unsigned dstStride){
    std::lock_guard<std::mutex> g(dmaMutex);
    for(unsigned i=0;i<blocks;++i)std::memcpy(d+i*dstStride,s+i*srcStride,n);
}
inline void asc_copy_ub2gm_align(uint8_t* d,uint8_t* s,unsigned,unsigned n,
    asc_store_l2_cache_mode,unsigned,unsigned){
    pendingWrites.push_back({d,s,std::vector<uint8_t>(s,s+n),++issuedWrites});
}
namespace AscendC {
enum class QuePosition{VECCALC};
template<class T> struct LocalTensor{
    uint8_t* p;uint64_t GetPhyAddr(){return reinterpret_cast<uint64_t>(p);}
};
template<QuePosition> struct TBuf{
    std::vector<uint8_t> storage;
    template<class T> LocalTensor<T> Get(){return {storage.data()};}
};
struct TPipe{
    template<QuePosition P> void InitBuffer(TBuf<P>& b,uint64_t n){b.storage.resize(n);}
};
}

inline void util_set_ffts_config(uint64_t){}

// SIMD instruction doubles exercise the device codec's masked tails. They do
// not validate the installed compiler's intrinsic ABI or vector scheduling.
#define __simd_vf__
constexpr int PIPE_V=3,PAT_ALL=0;
struct vector_uint32_t{uint32_t lanes[64];};
struct vector_int32_t{int32_t lanes[64];};
struct test_mask{bool lanes[64];};
inline test_mask asc_create_mask_b32(int){test_mask m{};for(auto& b:m.lanes)b=true;return m;}
inline test_mask asc_update_mask_b32(uint32_t& n){test_mask m{};for(unsigned i=0;i<64;++i)m.lanes[i]=i<n;n=n>64?n-64:0;return m;}
inline void asc_duplicate_scalar(vector_uint32_t& v,uint32_t x,test_mask m){for(unsigned i=0;i<64;++i)if(m.lanes[i])v.lanes[i]=x;}
inline void asc_duplicate_scalar_merge(vector_uint32_t& v,uint32_t x,test_mask m){asc_duplicate_scalar(v,x,m);}
inline void asc_loadalign(vector_uint32_t& v,uint32_t* p){std::memcpy(v.lanes,p,256);}
inline void asc_loadalign(vector_int32_t& v,int32_t* p){std::memcpy(v.lanes,p,256);}
inline void asc_storealign(uint32_t* p,vector_uint32_t v,test_mask m){for(unsigned i=0;i<64;++i)if(m.lanes[i])p[i]=v.lanes[i];}
inline test_mask asc_ge_scalar(vector_int32_t v,int32_t x,test_mask m){for(unsigned i=0;i<64;++i)m.lanes[i]=m.lanes[i]&&v.lanes[i]>=x;return m;}
