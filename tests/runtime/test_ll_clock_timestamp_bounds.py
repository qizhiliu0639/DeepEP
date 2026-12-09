"""Execute the real Publish/Poll bodies against causal transfer intervals."""
from pathlib import Path
import runpy
import subprocess


def test_timestamp_exchange_bound_includes_publication_and_observation(tmp_path):
    root=Path(__file__).resolve().parents[2]
    code=(root/'csrc/kernels/runtime/clock_alignment.cpp').read_text()
    bodies=code[code.index('__aicore__ inline uint64_t Publish('):code.index('__aicore__ inline bool ValidArgs(')]
    prefix=r'''
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#define __aicore__
#define __ubuf__
#define __gm__
static uint64_t now=0,copyEnd=0,putEnd=0,quietEnd=0;
uint64_t Clock(){return now;}
struct Protocol {uint64_t magic,sequence,state,t1,t2,reserved0,reserved1,reserved2;};
enum class ClockState:uint64_t {Request=2,Response=3};
constexpr int PIPE_MTE3=3,PIPE_MTE2=2,PIPE_S=0,EVENT_ID0=0;
enum class asc_store_l2_cache_mode {NOTALLOC_CLEAN};
enum class asc_load_l2_cache_mode {NOTALLOC_CLEAN};
void asc_sync_notify(int,int,int){} void asc_sync_wait(int,int,int){}
template<class... A> void asc_copy_ub2gm_align(uint8_t* dst,uint8_t* src,unsigned,unsigned bytes,A...){std::memcpy(dst,src,bytes);now=copyEnd;}
template<class... A> void asc_copy_gm2ub_align(uint8_t* dst,uint8_t* src,unsigned,unsigned bytes,A...){std::memcpy(dst,src,bytes);now=copyEnd;}
namespace math {template<class T> T align(T x,T a){return (x+a-1)/a*a;}}
namespace comm {
struct TransportView {bool remote=false;uint8_t* buffer;uint8_t* rdma_stage_base;
 bool remote_write(uint32_t)const{return remote;}uint8_t* local_ptr()const{return buffer;}};
void Check(const TransportView&,uint32_t,uint64_t,uint32_t){}
uint64_t Address(const TransportView& a,uint32_t,uint64_t off){return reinterpret_cast<uint64_t>(a.buffer)+off;}
uint64_t RemoteAddress(const TransportView&,uint32_t,uint64_t){return 0;}
void Put(const TransportView&,uint32_t,uint64_t,uint8_t*,uint32_t,uint8_t*,unsigned){now=putEnd;}
void Quiet(uint32_t,uint8_t*,unsigned){now=quietEnd;}
}
'''
    main=r'''
int main(){
 alignas(32) Protocol memory{},snapshot{},payload{1,2,3,0,0,0,0,0};
 alignas(32) uint8_t scratch[64]{},stage[64]{};
 comm::TransportView view{false,reinterpret_cast<uint8_t*>(&memory),stage};
 // Both clocks are identical. The remote peer can observe a write before
 // its sender's completion fence returns. Reads complete inside these
 // intervals; each separate call models one side of that concurrent trace.
 now=1000;copyEnd=4000;const auto t0=Publish(view,1,0,&payload,scratch);
 memory=payload;now=1200;copyEnd=1400;uint64_t t1=0;
 assert(Poll(view,0,1,2,ClockState::Response,10000,&snapshot,&t1));
 now=1500;copyEnd=3900;const auto t2=Publish(view,1,0,&payload,scratch);
 memory=payload;now=4000;copyEnd=4200;uint64_t t3=0;
 assert(Poll(view,0,1,2,ClockState::Response,10000,&snapshot,&t3));
 const auto rtt=(t3-t0)-(t2-t1);
 const int64_t offset=(int64_t(t1)-int64_t(t0)+int64_t(t2)-int64_t(t3))/2;
 assert(t3>=t0 && t2>=t1 && t3-t0>=t2-t1);
 assert(uint64_t(offset<0?-offset:offset)<=(rtt+1)/2);
 std::cout<<t0<<' '<<t1<<' '<<t2<<' '<<t3<<' '<<rtt<<' '<<offset<<" 0 0\n";
 // On the staged URMA path, timestamp before Put, not the midpoint
 // of submission or after Quiet. Quiet can include arbitrary completion lag.
 view.remote=true;now=1000;copyEnd=1200;putEnd=3800;quietEnd=4500;
 const auto submitted=Publish(view,1,0,&payload,scratch);
 assert(submitted<=1200);
}
'''
    source=tmp_path/'exchange.cpp';source.write_text(prefix+bodies+main)
    binary=tmp_path/'exchange'
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror',str(source),'-o',str(binary)],check=True,capture_output=True,text=True)
    raw=subprocess.check_output([str(binary)],text=True)
    sample=runpy.run_path(str(root/'deep_ep/utils/ll_clock_model.py'))['parse_sample']([int(x) for x in raw.split()],0)
    assert sample is not None
    assert abs(sample['reference_cycle']-sample['local_cycle'])<=sample['error_cycles']
