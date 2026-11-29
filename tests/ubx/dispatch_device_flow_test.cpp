// Copyright (c) 2026, Lu Lu
// Run the actual kernel body on CPU peer-memory doubles, checking 4 rounds and
// both reuse strategies. This validates control flow, not asynchronous hardware.
#include <deep_ep/impls/ep/ubx/dispatch.hpp>
#include <array>
#include <iostream>
#include <sys/mman.h>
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
struct LazyMemory {
    uint8_t* ptr;size_t bytes;
    explicit LazyMemory(size_t n):bytes(n) {
        ptr=static_cast<uint8_t*>(mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        assert(ptr!=MAP_FAILED);
    }
    ~LazyMemory(){munmap(ptr,bytes);}
    uint8_t* data(){return ptr;}
    size_t size(){return bytes;}
};
struct Rank {
    LazyMemory gm;
    std::vector<uint8_t> stage,x,scales,out,outScales;
    std::vector<uint32_t> ids,weights,send,types,dest,relay,mask,sourceWeights;
    std::vector<int64_t> counts;
    std::vector<uint32_t> allRoutes,rowWeights,rowExperts;
    Rank():gm(2*kEpServerDedupWindowBytes),stage(12*rdma::kCoreBytes),x(M*XB),scales(M*S),
        out(32*M*2*XB),outScales(32*M*2*S),ids(M*K),weights(M*K),send(E),
        types(32*M*2),dest(32*M*2*3),relay(32*M*2*K*2),mask(M),sourceWeights(M*K),counts(2),allRoutes(32*M*K),rowWeights(32*M*2*K),rowExperts(32*M*2){}
};
template<bool LocalReuse,bool RemoteReuse,bool Full,unsigned MaxTokens=2>
void check(){
    using T=ubx::UBXDispatchTraits<32,16,M,E,K,H,2*TEST_SPLIT,1,4,TEST_SPLIT,MaxTokens,LocalReuse,RemoteReuse,2,3,2,FP8,Full>;
    std::array<Rank,32> ranks;
    comm::payloadBegin=T::workspace.relayBase;comm::payloadEnd=T::workspace.recvBase;
    comm::payloadWrites=0;unsigned expectedWrites=0;
    uint64_t peers[32];for(unsigned r=0;r<32;++r)peers[r]=reinterpret_cast<uint64_t>(ranks[r].gm.data());
    for(unsigned round=0;round<4;++round){
        const unsigned baseBS=round%2+1;
        for(unsigned r=0;r<32;++r){
            auto& a=ranks[r];
            const unsigned bs=M>=256?M-r%2:(baseBS+r)%M+1;
            for(unsigned b=0;b<bs;++b){
                a.ids[b*K]=round==2?((r/16==0?16:0)+(r%16+8)%16)*2+b%2:(r*2+b%2)%E;
                a.ids[b*K+1]=round==3 && r%5==0?UINT32_MAX:((r+16)%32)*2+(b+1)%2;
                a.weights[b*K]=0x3f000000;a.weights[b*K+1]=0x3f800000;
                for(unsigned h=0;h<XB;++h)a.x[b*XB+h]=uint8_t(r*7+b*3+h+round);
                for(unsigned s=0;s<S;++s)a.scales[b*S+s]=uint8_t(r+b+s+round);
            }
        }
        for(unsigned r=0;r<32;++r)for(unsigned g=0;g<2;++g) {
            const unsigned bs=M>=256?M-r%2:(baseBS+r)%M+1;unsigned length=0;
            for(unsigned b=0;b<bs;++b) {
                bool hit=Full;
                for(unsigned k=0;k<K;++k) {
                    const unsigned id=ranks[r].ids[b*K+k];
                    hit|=id!=UINT32_MAX && id/2/8==(1-r/16)*2+g;
                }
                if(hit) {if(length==0)++expectedWrites;if(++length==MaxTokens)length=0;}
                else length=0;
            }
        }
        std::vector<std::thread> threads;
        for(unsigned r=0;r<32;++r)for(unsigned c=0;c<T::TotalCores;++c)threads.emplace_back([&,r,c]{
            testRank=r;testCore=c;auto& a=ranks[r];const unsigned bs=M>=256?M-r%2:(baseBS+r)%M+1;
            ubx::dispatch_body<T>(a.x.data(),reinterpret_cast<uint8_t*>(a.ids.data()),reinterpret_cast<uint8_t*>(a.weights.data()),
                a.out.data(),a.outScales.data(),reinterpret_cast<uint8_t*>(a.counts.data()),reinterpret_cast<uint8_t*>(a.send.data()),
                reinterpret_cast<uint8_t*>(a.types.data()),reinterpret_cast<uint8_t*>(a.dest.data()),reinterpret_cast<uint8_t*>(a.relay.data()),
                reinterpret_cast<uint8_t*>(a.mask.data()),reinterpret_cast<uint8_t*>(a.sourceWeights.data()),FP8?a.scales.data():nullptr,
                reinterpret_cast<uint8_t*>(peers),a.gm.data(),a.stage.data(),nullptr,reinterpret_cast<uint8_t*>(a.allRoutes.data()),
                reinterpret_cast<uint8_t*>(a.rowWeights.data()),reinterpret_cast<uint8_t*>(a.rowExperts.data()),r,bs,16,1,T::TotalCores,a.gm.size(),0);
            assert(pendingWrites.empty());
        });
        for(auto& t:threads)t.join();
        for(unsigned r=0;r<32;++r){
            auto& a=ranks[r];unsigned row=0;const unsigned bs=M>=256?M-r%2:(baseBS+r)%M+1;
            for(unsigned e=0;e<2;++e){const unsigned begin=row;
                for(unsigned s=0;s<32;++s){
                    for(unsigned b=0;b<(M>=256?M-s%2:(baseBS+s)%M+1);++b)for(unsigned k=0;k<K;++k)if(ranks[s].ids[b*K+k]==r*2+e){
                        assert(a.dest[row*3]==s&&a.dest[row*3+1]==b&&a.dest[row*3+2]==k);
                        assert(std::memcmp(a.out.data()+row*XB,ranks[s].x.data()+b*XB,XB)==0);
                        if(FP8)assert(std::memcmp(a.outScales.data()+row*S,ranks[s].scales.data()+b*S,S)==0);
                        assert(a.types[row]==0);
                        assert(a.rowExperts[row]==r*2+e);
                        assert(a.rowWeights[row*K+k]==ranks[s].weights[b*K+k]);
                        assert(a.allRoutes[(s*M+b)*K+k]==ranks[s].ids[b*K+k]);++row;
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
// A single stale flag word must reject a token, including the last fragment.
// Compacted task indices retain their input order for both ready and pending.
void check_flag_compaction() {
    for(uint32_t fragments : {1U,8U,16U,31U}) {
        const uint32_t words=fragments*8;
        for(uint32_t tasks=1;tasks<=8;++tasks) {
            std::vector<uint32_t> flags(8*words+64,17U);
            uint32_t ids[64]{},ready[64]{},waiting[64]{},count[8]{};
            for(uint32_t i=0;i<tasks;++i)ids[i]=71-i*3;
            for(uint32_t bad=0;bad<words;++bad) {
                for(uint32_t t=0;t<tasks;++t)
                    if(t%2==0)flags[t*words+bad]=16;
                const auto nr=ubx::planning::CompactReceiverReady(flags.data(),words,tasks,17,
                    ids,ready,waiting,count);
                assert(nr==tasks/2 && count[0]==nr);
                for(uint32_t i=0;i<nr;++i)assert(ready[i]==ids[2*i+1]);
                for(uint32_t i=0;i<tasks-nr;++i)assert(waiting[i]==ids[2*i]);
                for(uint32_t t=0;t<tasks;++t)flags[t*words+bad]=17;
            }
            assert(ubx::planning::CompactReceiverReady(flags.data(),words,tasks,17,
                ids,ready,waiting,count)==tasks);
        }
    }
}
int main(){check_flag_compaction();if constexpr(M>=256){check<true,true,false>();return 0;}check<true,true,false,1>();check<true,true,false>();check<false,false,false>();check<true,false,true>();}
