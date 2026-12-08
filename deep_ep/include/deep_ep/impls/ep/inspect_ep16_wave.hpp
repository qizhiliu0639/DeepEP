#pragma once
#include "kernel_operator.h"
#include "shmem.h"
namespace deep_ep {
// Untimed, read-only queue inspection. Each row is eight uint64 words:
// peer, qp, SQ state, SQ buffer, CQ state, CQ buffer, SQ depth, qp_num.
__aicore__ inline void inspect_ep16_wave_body(__gm__ uint64_t* output, uint32_t rank)
{
    using namespace AscendC;
    TBuf<TPosition::VECCALC> buffer;
    TPipe pipe;
    pipe.InitBuffer(buffer, 64);
    auto row = buffer.Get<uint64_t>();
    auto* info = aclshmemi_udma_qp_info_fetch();
    auto* table = aclshmemi_udma_active_table(info);
    for (uint32_t peer=0; peer<16; ++peer) {
        for (uint32_t qp=0; qp<8; ++qp) {
            for (uint32_t i=0;i<8;++i) row.SetValue(i, 0);
            row.SetValue(0,peer); row.SetValue(1,qp); row.SetValue(7,info->qp_num);
            if (peer != rank && info->qp_num == 8 && table->sq_ptr && table->scq_ptr) {
                const auto slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
                auto* sq = aclshmemi_udma_get_qp_ctx(info,slot,qp);
                auto* cq = reinterpret_cast<__gm__ aclshmemi_udma_cq_ctx_t*>(
                    table->scq_ptr + (uint64_t(slot)*info->qp_num+qp)*sizeof(aclshmemi_udma_cq_ctx_t));
                row.SetValue(2,sq->state_addr); row.SetValue(3,sq->buf_addr);
                row.SetValue(4,cq->state_addr); row.SetValue(5,cq->buf_addr);
                row.SetValue(6,sq->depth);
            }
            GlobalTensor<uint64_t> target;
            target.SetGlobalBuffer(output+(peer*8+qp)*8);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopy(target,row,8);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0); WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}
}
