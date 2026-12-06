#pragma once
#include <deep_ep/impls/ep/ubx_ep16/smooth_bf16_wire.h>
namespace deep_ep::ubx_ep16::smooth {
// Insert only this receiver's rows; malformed descriptors and duplicate rows fail.
template<class Prefix,class Map,class Header>
__aicore__ inline bool MapResidentHeader(const Prefix& prefix,const Map& map,const Header& header,
    uint32_t bs,uint32_t rank,uint32_t source,uint32_t token,uint32_t begin,uint32_t tasks) {
    const uint32_t count=header.GetValue(0U);
    if(!count || count>8U || token>=bs)return false;
    for(uint32_t k=0U;k<count;++k) {
        const uint32_t d=header.GetValue(k+1U),index=(d>>4U)/bs;
        if(index>=384U || index%16U!=source)return false;
        for(uint32_t j=0U;j<k;++j)if(header.GetValue(j+1U)==d)return false;
        if((d&15U)!=rank)continue;
        uint32_t row;
        if(!DescriptorRow(prefix,bs,rank,source,d,row))return false;
        if(row<begin || row>=begin+tasks)continue;
        if(map.GetValue(row-begin)!=UINT32_MAX)return false;
        map.SetValue(row-begin,source*bs+token);
    }
    return true;
}
}
