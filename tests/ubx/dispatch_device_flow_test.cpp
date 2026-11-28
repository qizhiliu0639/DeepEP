// Copyright (c) 2026, Lu Lu
// Run the actual kernel body on CPU peer-memory doubles, checking 4 rounds and
// both reuse strategies. This validates control flow, not asynchronous hardware.
#include <deep_ep/impls/ep/ubx/dispatch.hpp>
#include <array>
#include <iostream>
using namespace deep_ep;
#ifndef TEST_HIDDEN
#define TEST_HIDDEN 128
#endif
#ifndef TEST_SPLIT
#define TEST_SPLIT 1
#endif
#ifndef TEST_FP8
#define TEST_FP8 1
#endif
constexpr bool FP8=TEST_FP8;
#ifndef TEST_CAPACITY
#define TEST_CAPACITY 3
#endif
constexpr unsigned M=TEST_CAPACITY,H=TEST_HIDDEN,XB=H*(FP8?1:2),K=2,E=64,S=(H+127)/128*4;
struct Rank {
    std::vector<uint8_t> gm,stage,x,scales,out,outScales;
    std::vector<uint32_t> ids,weights,send,types,dest,relay,mask,sourceWeights;
    std::vector<int64_t> counts;
    Rank():gm(2*kEpServerDedupWindowBytes),stage(8*rdma::kCoreBytes),x(M*XB),scales(M*S),
        out(32*M*2*XB),outScales(32*M*2*S),ids(M*K),weights(M*K),send(E),
        types(32*M*2),dest(32*M*2*3),relay(32*M*2*K*2),mask(M),sourceWeights(M*K),counts(2){}
};
template<bool LocalReuse,bool RemoteReuse,bool Full,unsigned MaxTokens=2>
void check(){
    using T=ubx::UBXDispatchTraits<32,16,M,E,K,H,TEST_SPLIT,1,TEST_SPLIT,TEST_SPLIT,MaxTokens,LocalReuse,RemoteReuse,2,3,2,FP8,Full>;
    std::array<Rank,32> ranks;
    comm::payloadBegin=T::workspace.relayBase;comm::payloadEnd=T::workspace.recvBase;
    comm::payloadWrites=0;unsigned expectedWrites=0;
    uint64_t peers[32];for(unsigned r=0;r<32;++r)peers[r]=reinterpret_cast<uint64_t>(ranks[r].gm.data());
    for(unsigned round=0;round<4;++round){
        const unsigned baseBS=round%2+1;
        for(unsigned r=0;r<32;++r){
            auto& a=ranks[r];
            const unsigned bs=(baseBS+r)%M+1;
            if(Full || !(round==3 && r%5==0))expectedWrites+=(bs+MaxTokens-1)/MaxTokens;
            for(unsigned b=0;b<bs;++b){
                a.ids[b*K]=(r*2+b%2)%E;
                a.ids[b*K+1]=round==3 && r%5==0?UINT32_MAX:((r+16)%32)*2+(b+1)%2;
                a.weights[b*K]=0x3f000000;a.weights[b*K+1]=0x3f800000;
                for(unsigned h=0;h<XB;++h)a.x[b*XB+h]=uint8_t(r*7+b*3+h+round);
                for(unsigned s=0;s<S;++s)a.scales[b*S+s]=uint8_t(r+b+s+round);
            }
        }
        std::vector<std::thread> threads;
        for(unsigned r=0;r<32;++r)for(unsigned c=0;c<T::TotalCores;++c)threads.emplace_back([&,r,c]{
            testRank=r;testCore=c;auto& a=ranks[r];const unsigned bs=(baseBS+r)%M+1;
            ubx::dispatch_body<T>(a.x.data(),reinterpret_cast<uint8_t*>(a.ids.data()),reinterpret_cast<uint8_t*>(a.weights.data()),
                a.out.data(),a.outScales.data(),reinterpret_cast<uint8_t*>(a.counts.data()),reinterpret_cast<uint8_t*>(a.send.data()),
                reinterpret_cast<uint8_t*>(a.types.data()),reinterpret_cast<uint8_t*>(a.dest.data()),reinterpret_cast<uint8_t*>(a.relay.data()),
                reinterpret_cast<uint8_t*>(a.mask.data()),reinterpret_cast<uint8_t*>(a.sourceWeights.data()),FP8?a.scales.data():nullptr,
                reinterpret_cast<uint8_t*>(peers),a.gm.data(),a.stage.data(),nullptr,r,bs,16,1,T::TotalCores,a.gm.size(),0);
        });
        for(auto& t:threads)t.join();
        for(unsigned r=0;r<32;++r){
            auto& a=ranks[r];unsigned row=0;const unsigned bs=(baseBS+r)%M+1;
            for(unsigned e=0;e<2;++e){const unsigned begin=row;
                for(unsigned s=0;s<32;++s){
                    for(unsigned b=0;b<(baseBS+s)%M+1;++b)for(unsigned k=0;k<K;++k)if(ranks[s].ids[b*K+k]==r*2+e){
                        assert(a.dest[row*3]==s&&a.dest[row*3+1]==b&&a.dest[row*3+2]==k);
                        assert(std::memcmp(a.out.data()+row*XB,ranks[s].x.data()+b*XB,XB)==0);
                        if(FP8)assert(std::memcmp(a.outScales.data()+row*S,ranks[s].scales.data()+b*S,S)==0);
                        assert(a.types[row]==0);++row;
                    }
                    assert(a.send[e*32+s]==row);
                }
                assert(a.counts[e]==row-begin);
            }
            for(unsigned b=0;b<bs;++b){assert(a.mask[b]==(a.ids[b*K+1]==UINT32_MAX?1U:3U));assert(a.sourceWeights[b*K]==ranks[r].weights[b*K]);}
            for(unsigned b=bs;b<M;++b)assert(a.mask[b]==0);
        }
    }
    assert(comm::payloadWrites==expectedWrites);
}
int main(){check<true,true,false,1>();check<true,true,false>();check<false,false,false>();check<true,false,true>();}
