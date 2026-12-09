// Signatures pinned to SHMEM-ubx-rdma shmem_device_udma.hpp. No device semantics.
#pragma once
#include "kernel_operator.h"
#include <cassert>
#include <cstring>
#include <vector>
inline uint8_t* aclshmem_ptr(uint8_t* p,uint32_t){return p;}
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
struct aclshmemx_udma_op_config_t {uint32_t cqe,se,fence,odr;};
inline constexpr uint32_t ACLSHMEMX_UDMA_ODR_RO=0,ACLSHMEMX_UDMA_ODR_SO=1,ACLSHMEM_UDMA_AGGREGATE_CREDIT_GUARD=10;
namespace shm {inline constexpr uint32_t UDMA_SQ_BASKBLK_CNT=1024;}
struct aclshmemi_udma_wq_ctx_t {uint64_t state_addr,buf_addr;uint32_t wqe_size,depth;};
struct aclshmemi_udma_queue_state_t {uint32_t sq_head,sq_tail,cqe_cnt,cq_tail;};
struct aclshmemi_aiv_udma_info_t {uint32_t qp_num;};
struct aclshmemi_ubmem_info_t {uint64_t addr;};
struct aclshmemi_udma_addr_ctx_t {uint64_t heap_base,remote_mr_base;};
struct aclshmemi_sqe_ctx_t {uint64_t w[6];};
enum class aclshmemi_udma_opcode_t {UDMA_OP_WRITE};
struct state_t {void* heap_base;};
namespace wave_stub {
inline aclshmemi_udma_queue_state_t queues[4]{};
inline aclshmemi_udma_wq_ctx_t contexts[16]{};
inline aclshmemi_aiv_udma_info_t info{8};
inline aclshmemi_ubmem_info_t memory{};
inline state_t state{};
alignas(64) inline uint8_t rings[4][1024*64]{};
inline unsigned so=0,unsignaled_so=0,quiets=0,covered[4]{},accounted[4]{},doorbells=0,copies=0;
inline std::vector<uint64_t> posted_headers,posted_sizes,posted_destinations;
struct Copy {uint8_t* dst;const uint8_t* src;std::vector<uint8_t> snapshot;uint32_t event;};
inline std::vector<Copy> in_flight;
inline unsigned overlapped_builds=0,max_pending_copies=0;
inline std::vector<uint32_t> copy_events;
inline unsigned queue_index(unsigned peer){return peer/4;}
inline aclshmemi_udma_queue_state_t& queue(unsigned peer){return queues[queue_index(peer)];}
}
inline state_t* aclshmemi_get_state(){return &wave_stub::state;}
inline aclshmemi_aiv_udma_info_t* aclshmemi_udma_qp_info_fetch(){return &wave_stub::info;}
inline uint32_t aclshmemi_udma_compute_slot(uint32_t p,uint32_t){return p;}
inline aclshmemi_udma_wq_ctx_t* aclshmemi_udma_get_qp_ctx(aclshmemi_aiv_udma_info_t*,uint32_t p,uint32_t){
    auto& c=wave_stub::contexts[p]; c={reinterpret_cast<uint64_t>(&wave_stub::queue(p)),reinterpret_cast<uint64_t>(wave_stub::rings[wave_stub::queue_index(p)]),64,1024};return &c;
}
inline aclshmemi_ubmem_info_t* aclshmemi_udma_get_mem_info(aclshmemi_aiv_udma_info_t*,uint32_t,uint32_t){return &wave_stub::memory;}
inline void aclshmemx_udma_qp_quiet(uint32_t peer,uint32_t){
    auto& q=wave_stub::queue(peer);
    if(wave_stub::covered[wave_stub::queue_index(peer)]!=q.sq_head) trap();
    q.sq_tail=q.sq_head;q.cq_tail=q.cqe_cnt;++wave_stub::quiets;
}
template<class T,int P,const aclshmemx_udma_op_config_t& C> void aclshmemx_udma_qp_put_nbi(T*,T*,T*,uint32_t,int peer,uint32_t,uint32_t=0){
    static_assert(C.cqe==1); auto& q=wave_stub::queue(peer);++q.sq_head;++q.cqe_cnt;
    wave_stub::covered[wave_stub::queue_index(peer)]=q.sq_head;++wave_stub::accounted[wave_stub::queue_index(peer)];++wave_stub::so;
}
template<class T,aclshmemi_udma_opcode_t O,class S,const aclshmemx_udma_op_config_t& C> void aclshmemi_udma_fill_sqe_base_ctx(S dst,uint8_t*,aclshmemi_ubmem_info_t*,uint32_t,const aclshmemi_udma_addr_ctx_t&){for(auto& w:dst->w)w=0;dst->w[0]=C.cqe|(C.odr<<8);}
inline void aclshmemi_udma_copy_wqe_from_ub_async(uint8_t* dst,AscendC::LocalTensor<uint8_t>& src,uint32_t bytes,uint32_t event){
    auto* p=reinterpret_cast<const uint8_t*>(src.p);
    wave_stub::in_flight.push_back({dst,p,std::vector<uint8_t>(p,p+bytes),event});
    if(wave_stub::in_flight.size()>wave_stub::max_pending_copies)wave_stub::max_pending_copies=wave_stub::in_flight.size();
    wave_stub::copy_events.push_back(event);++wave_stub::copies;
}
inline void aclshmemi_udma_wait_wqe_copy_from_ub(uint32_t event){
    assert(!wave_stub::in_flight.empty());
    for(const auto& c:wave_stub::in_flight){
        assert(c.event==event);
        assert(std::memcmp(c.src,c.snapshot.data(),c.snapshot.size())==0);
        std::memcpy(c.dst,c.src,c.snapshot.size());
    }
    wave_stub::in_flight.clear();
}
inline void aclshmemi_udma_post_send_update_info(uint32_t h,aclshmemi_udma_wq_ctx_t* ctx,aclshmemi_udma_queue_state_t* q){
    assert(wave_stub::in_flight.empty());
    uint32_t cqes=0;
    for(uint32_t i=q->sq_head;i!=h;++i){
        auto* w=reinterpret_cast<uint64_t*>(ctx->buf_addr+(i%ctx->depth)*64);
        wave_stub::posted_headers.push_back(w[0]);wave_stub::posted_sizes.push_back(w[6]);wave_stub::posted_destinations.push_back(w[5]);
        if(w[0]&1){++cqes;++wave_stub::so;wave_stub::covered[q-wave_stub::queues]=i+1;}
        else if(w[0]>>8)++wave_stub::unsignaled_so;
    }
    auto& accounted=wave_stub::accounted[q-wave_stub::queues];accounted+=cqes;
    assert(q->cqe_cnt==accounted);
    q->sq_head=h;++wave_stub::doorbells;
}

#endif
