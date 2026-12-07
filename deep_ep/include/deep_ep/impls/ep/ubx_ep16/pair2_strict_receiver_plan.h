#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16 {
// Each metadata row is eight u32 words. The caller owns the input/output UB
// ranges, publishes Scalar table initialization with S_V, then acquires V_S and
// asserts error[0]==0. Error requires 32B; only its first word is written.
// Output rows[28][8] must already be initialized. Valid
// Dispatch metadata gives each (source,token,k) a unique row, hence scatters do
// not collide. This helper owns no event IDs and performs no GM operation.
__aicore__ inline void BuildPair2ReceiverRows(
    const AscendC::LocalTensor<uint8_t>& metadata,uint32_t count,uint32_t begin,
    uint32_t bs,uint32_t rank,uint32_t ordinal,
    const AscendC::LocalTensor<uint8_t>& rows,const AscendC::LocalTensor<uint8_t>& error) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(metadata.GetPhyAddr());
    auto* rowTable=reinterpret_cast<__ubuf__ uint32_t*>(rows.GetPhyAddr());
    auto* errorWord=reinterpret_cast<__ubuf__ uint32_t*>(error.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;R::Arange(lane,0);
        R::RegTensor<uint32_t> index,source,token,key,word,group,compressed,task,slot,remainder;
        R::RegTensor<uint32_t> mask,prior,plane,row,tableIndex,zero,one,constant,bad,total,badTotal;
        R::MaskReg active,valid,bounds,afterLocal,selected,gate,first;
        R::Duplicate(zero,0U);R::Duplicate(one,1U);R::Duplicate(badTotal,0U);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(first,lane,1,all);
        for(uint16_t batch=0U;batch<(count+63U)/64U;++batch){
            const uint32_t left=count-uint32_t(batch)*64U,n=left<64U?left:64U;
            R::Compares<int32_t,AscendC::CMPMODE::LT>(active,lane,int32_t(n),all);
            R::Muls(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),8U,all);
            R::Adds(index,index,uint32_t(batch)*512U,all);
            R::DataCopyGather(source,input,index,active);
            R::Adds(index,index,1U,all);R::DataCopyGather(token,input,index,active);
            R::Adds(index,index,1U,all);R::DataCopyGather(key,input,index,active);
            R::Adds(index,index,3U,all);R::DataCopyGather(word,input,index,active);
            // Validate every logical row, even rows not assigned to this core.
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(bounds,source,16U,active);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(valid,token,bs,bounds);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(bounds,key,8U,valid);
            R::Select(bad,zero,one,bounds);R::ReduceSum(total,bad,active);
            R::Duplicate(bad,total,all);R::Add(badTotal,badTotal,bad,all);
            R::ShiftRights(group,source,int16_t(2),all);
            R::Compares<uint32_t,AscendC::CMPMODE::GE>(afterLocal,group,(rank>>2U)+1U,all);
            R::Adds(prior,group,UINT32_MAX,all);R::Select(compressed,prior,group,afterLocal);
            R::ShiftLefts(compressed,compressed,int16_t(1),all);
            R::Duplicate(constant,1U);R::And(prior,source,constant,all);
            R::Add(compressed,compressed,prior,all);R::Muls(task,compressed,bs,all);R::Add(task,task,token,all);
            // floor(task/28)==(task*2341)>>16 for all admitted task 0..767.
            R::Muls(slot,task,2341U,all);R::ShiftRights(slot,slot,int16_t(16),all);
            R::Muls(remainder,slot,28U,all);R::Sub(remainder,task,remainder,all);
            R::ShiftRights(mask,word,int16_t(8),all);
            R::Duplicate(constant,255U);R::And(mask,mask,constant,all);
            R::Duplicate(constant,2U);R::And(plane,source,constant,all);
            R::Compares<uint32_t,AscendC::CMPMODE::NE>(selected,group,rank>>2U,bounds);
            R::Compares<uint32_t,AscendC::CMPMODE::NE>(gate,mask,0U,selected);
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,plane,rank&2U,gate);
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(gate,remainder,ordinal,selected);
            R::Adds(row,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),begin+uint32_t(batch)*64U,all);
            R::Muls(tableIndex,slot,8U,all);R::Add(tableIndex,tableIndex,key,all);
            R::DataCopyScatter(rowTable,row,tableIndex,gate);

        }
        R::DataCopyScatter(errorWord,badTotal,zero,first);
    }
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace deep_ep::ubx_ep16
