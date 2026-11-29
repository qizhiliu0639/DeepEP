// Copyright (c) 2026, Lu Lu
// Shared packet shape regression: register carries, holes, tails and BS256.
#include <deep_ep/impls/ep/ubx/planning/packet_shape.hpp>
#include <cassert>
#include <cstdint>
#include <random>
using namespace deep_ep::ubx::planning;
template<uint32_t MaxTokens> void Check(uint32_t* hits,uint32_t bs) {
    uint32_t first[256]{},length[256]{},tail[256]{};
    const auto count=BuildPacketShapes<MaxTokens>(hits,bs,first,length,tail);
    uint32_t task=0;
    for(uint32_t token=0;token<bs;) {
        if(!hits[token]) {assert(tail[token]==UINT32_MAX);++token;continue;}
        const uint32_t n=MaxTokens==2 && token+1<bs && hits[token+1]?2:1;
        assert(task<count && first[task]==token && length[task]==n);
        for(uint32_t t=token;t<token+n;++t)assert(tail[t]==token+n-1);
        ++task;token+=n;
    }
    assert(task==count);
}
int main() {
    uint32_t hits[256]{};
    std::mt19937 random(373);
    for(uint32_t bs=0;bs<=256;++bs) {
        for(auto& h:hits)h=0;
        Check<1>(hits,bs);Check<2>(hits,bs);
        for(auto& h:hits)h=1;
        Check<1>(hits,bs);Check<2>(hits,bs);
        for(uint32_t repeat=0;repeat<30;++repeat) {
            for(auto& h:hits)h=random()%2;
            Check<1>(hits,bs);Check<2>(hits,bs);
        }
    }
    // Run starts on lane63 and pairs across the next register boundary.
    for(auto& h:hits)h=0;
    hits[63]=hits[64]=hits[65]=hits[127]=hits[128]=hits[191]=hits[192]=1;
    Check<2>(hits,256);
    uint32_t a[64];for(auto& v:a)v=1;
    register_scan::Reference<true>(a,64);
    for(uint32_t i=0;i<64;++i)assert(a[i]==i+1);
}
