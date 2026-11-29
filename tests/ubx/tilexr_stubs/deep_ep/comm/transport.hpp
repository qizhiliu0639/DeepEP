#pragma once
#include "kernel_operator.h"
#include <stdexcept>
#define __ubuf__
constexpr int PIPE_S=1, EVENT_ID7=7;
enum class asc_store_l2_cache_mode {NOTALLOC_CLEAN};
inline void trap(){throw std::runtime_error("device trap");}
inline void asc_sync_notify(int,int,int){}
inline void asc_sync_wait(int,int,int){}
inline void asc_copy_ub2gm_align(uint8_t* dst,uint8_t* src,unsigned,unsigned n,asc_store_l2_cache_mode,unsigned,unsigned){std::memcpy(dst,src,n);}
namespace deep_ep {
namespace rdma {constexpr unsigned kCoreBytes=128*1024;}
namespace comm {
struct TransportView {uint8_t* stage;uint8_t* local;uint8_t* peer_ptr(unsigned)const{return local;}};
inline uint8_t* Stage(const TransportView& v,unsigned){return v.stage;}
inline void Check(const TransportView&,unsigned p,uint64_t o,unsigned n){if(p>=32||o+n>128*1024)trap();}
inline bool SameHost(const TransportView&,unsigned p){return p<16;}
}}
