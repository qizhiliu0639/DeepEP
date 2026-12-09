// Signatures pinned to SHMEM-ubx-rdma shmem_device_udma.hpp. No device semantics.
#pragma once
#include "kernel_operator.h"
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
inline unsigned so=0,quiets=0,covered[4]{};
inline unsigned queue_index(unsigned peer){return peer/4;}
inline aclshmemi_udma_queue_state_t& queue(unsigned peer){return queues[queue_index(peer)];}
}
inline state_t* aclshmemi_get_state(){return &wave_stub::state;}
inline aclshmemi_aiv_udma_info_t* aclshmemi_udma_qp_info_fetch(){return &wave_stub::info;}
inline uint32_t aclshmemi_udma_compute_slot(uint32_t p,uint32_t){return p;}
inline aclshmemi_udma_wq_ctx_t* aclshmemi_udma_get_qp_ctx(aclshmemi_aiv_udma_info_t*,uint32_t p,uint32_t){
    auto& c=wave_stub::contexts[p]; c={reinterpret_cast<uint64_t>(&wave_stub::queue(p)),4096,64,1024};return &c;
}
inline aclshmemi_ubmem_info_t* aclshmemi_udma_get_mem_info(aclshmemi_aiv_udma_info_t*,uint32_t,uint32_t){return &wave_stub::memory;}
inline void aclshmemx_udma_qp_quiet(uint32_t peer,uint32_t){
    auto& q=wave_stub::queue(peer);
    if(wave_stub::covered[wave_stub::queue_index(peer)]!=q.sq_head) trap();
    q.sq_tail=q.sq_head;q.cq_tail=q.cqe_cnt;++wave_stub::quiets;
}
template<class T,int P,const aclshmemx_udma_op_config_t& C> void aclshmemx_udma_qp_put_nbi(T*,T*,T*,uint32_t,int peer,uint32_t,uint32_t=0){
    static_assert(C.cqe==1); auto& q=wave_stub::queue(peer);++q.sq_head;++q.cqe_cnt;
    wave_stub::covered[wave_stub::queue_index(peer)]=q.sq_head;++wave_stub::so;
}
// Action overload shape pinned to the active SDK; state/coverage only, no DMA.
struct aclshmemx_submit_state_t {uint32_t pending_count=0,reserved=0;};
struct aclshmemx_defer_t {aclshmemx_submit_state_t& state;explicit aclshmemx_defer_t(aclshmemx_submit_state_t& s):state(s){}};
struct aclshmemx_submit_t {aclshmemx_submit_state_t& state;explicit aclshmemx_submit_t(aclshmemx_submit_state_t& s):state(s){}};
namespace token_stub {inline unsigned deferred=0,submitted=0,marker_bytes=0,payload_bytes=0,last_qp=0;}
template<class T,int P,const aclshmemx_udma_op_config_t& C>
void aclshmemx_udma_qp_put_nbi(T*,T*,T*,uint32_t count,int peer,uint32_t qp,uint32_t,aclshmemx_defer_t action){
 static_assert(C.cqe==0 && C.odr==ACLSHMEMX_UDMA_ODR_RO);
 ++action.state.pending_count;++wave_stub::queue(peer).sq_head;
 ++token_stub::deferred;token_stub::payload_bytes=count*sizeof(T);token_stub::last_qp=qp;
}
template<class T,int P,const aclshmemx_udma_op_config_t& C>
void aclshmemx_udma_qp_put_nbi(T*,T*,T*,uint32_t count,int peer,uint32_t qp,uint32_t,aclshmemx_submit_t action){
 static_assert(C.cqe==1 && C.odr==ACLSHMEMX_UDMA_ODR_SO);
 if(action.state.pending_count!=1 || qp!=token_stub::last_qp)trap();
 auto& q=wave_stub::queue(peer);++q.sq_head;++q.cqe_cnt;
 wave_stub::covered[wave_stub::queue_index(peer)]=q.sq_head;
 action.state.pending_count=0;++wave_stub::so;++token_stub::submitted;
 token_stub::marker_bytes=count*sizeof(T);
}
template<class T,aclshmemi_udma_opcode_t O,class S,const aclshmemx_udma_op_config_t& C> void aclshmemi_udma_fill_sqe_base_ctx(S dst,uint8_t*,aclshmemi_ubmem_info_t*,uint32_t,const aclshmemi_udma_addr_ctx_t&){for(auto& w:dst->w)w=0;}
inline void aclshmemi_udma_copy_wqe_from_ub_async(uint8_t*,AscendC::LocalTensor<uint8_t>&,uint32_t,uint32_t){}
inline void aclshmemi_udma_wait_wqe_copy_from_ub(uint32_t){}
inline void aclshmemi_udma_post_send_update_info(uint32_t h,aclshmemi_udma_wq_ctx_t*,aclshmemi_udma_queue_state_t* q){q->sq_head=h;}

#endif
