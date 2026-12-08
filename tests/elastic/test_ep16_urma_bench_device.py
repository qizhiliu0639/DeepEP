"""Actual benchmark functions under a bounded CPU SDK model, not hardware proof."""
import ast
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def compile_run(tmp_path,code):
 c=shutil.which('c++')
 if not c:pytest.skip('C++17 required')
 src=tmp_path/'contract.cpp';src.write_text(code);exe=tmp_path/'contract'
 subprocess.run([c,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True,timeout=30)


def sdk_stubs(tmp_path):
 literals=[n.value for n in ast.walk(ast.parse((ROOT/'tests/elastic/test_ep16_urma_bench_host.py').read_text())) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
 kernel=next(t for t in literals if '#define EVENT_ID0' in t)
 kernel=kernel.replace('#include <cassert>','#include <cassert>\n#include <cstring>\n#include <vector>\n#include <functional>')
 kernel=kernel.replace('inline uint32_t GetBlockIdx() { return 0; }','inline uint32_t testCore=0;inline uint64_t cycles=0;inline std::function<void(uint8_t*)> beforeRead;inline std::vector<uint64_t> stores;\ninline uint32_t GetBlockIdx() { return testCore; }').replace('inline int64_t GetSystemCycle() { return 100; }','inline int64_t GetSystemCycle() { return ++cycles; }')
 kernel=kernel.replace('void SetValue(uint32_t, T) const {}','void SetValue(uint32_t i,T v) const {std::memcpy(p+i*sizeof(T),&v,sizeof(T));}').replace('T GetValue(uint32_t) const { return T(1); }','T GetValue(uint32_t i) const {T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}')
 kernel=kernel.replace('void SetGlobalBuffer(T*) {}','T* p=nullptr;void SetGlobalBuffer(T* address) {p=address;}')
 kernel=kernel.replace('template <class T> inline void DataCopy(LocalTensor<T>, GlobalTensor<T>, uint32_t) {}','template<class T>inline void DataCopy(LocalTensor<T>d,GlobalTensor<T>s,uint32_t n){if(beforeRead)beforeRead(reinterpret_cast<uint8_t*>(s.p));std::memcpy(d.p,s.p,n*sizeof(T));}').replace('template <class T> inline void DataCopy(GlobalTensor<T>, LocalTensor<T>, uint32_t) {}','template<class T>inline void DataCopy(GlobalTensor<T>d,LocalTensor<T>s,uint32_t n){stores.push_back(uint64_t(d.p));std::memcpy(d.p,s.p,n*sizeof(T));}')
 (tmp_path/'kernel_operator.h').write_text(kernel)
 (tmp_path/'shmem.h').write_text(r'''
#pragma once
#include <cstdint>
#include <array>
#include <vector>
#include <cassert>
#define ACLSHMEMX_UDMA_ODR_RO 0U
#define ACLSHMEMX_UDMA_ODR_SO 1U
struct aclshmemx_udma_op_config_t{uint32_t cqe,se,fence,odr;};
inline void*aclshmem_ptr(void*p,int){return p;}
struct Call{unsigned peer,qp,kind;uint32_t bytes=0;uint64_t dst=0,src=0;};inline std::vector<Call>calls;
struct aclshmemx_submit_state_t{uint32_t pending_count=0,reserved=0;};
struct aclshmemx_defer_t{aclshmemx_submit_state_t&state;};struct aclshmemx_submit_t{aclshmemx_submit_state_t&state;};
struct Aggregate{aclshmemx_submit_state_t*state=nullptr;uint8_t*base=nullptr;unsigned peer=0,qp=0;int sync=0;};
inline Aggregate aggregate;inline unsigned submits=0,resets=0,zeroPayloadSubmits=0;
template<class T,int Pipe,const aclshmemx_udma_op_config_t&Cfg>inline void aclshmemx_udma_qp_put_nbi(T*,T*,T*,uint32_t,unsigned peer,unsigned qp,int32_t){static_assert(Cfg.cqe==1,"Immediate NBI requires CQE");calls.push_back({peer,qp,Cfg.odr});}
template<class T,int Pipe,const aclshmemx_udma_op_config_t&Cfg>inline void aclshmemx_udma_qp_put_nbi(T*dst,T*src,T*buf,uint32_t count,unsigned peer,unsigned qp,int32_t sync,aclshmemx_defer_t a){
 static_assert(Pipe==PIPE_MTE3&&Cfg.cqe==0,"Defer requires MTE3/noCQE");
 assert(!aggregate.state&&a.state.pending_count==0&&a.state.reserved==0);
 aggregate={&a.state,reinterpret_cast<uint8_t*>(buf),peer,qp,sync};++a.state.pending_count;calls.push_back({peer,qp,Cfg.odr,count*uint32_t(sizeof(T)),uint64_t(dst),uint64_t(src)});
}
template<class T,int Pipe,const aclshmemx_udma_op_config_t&Cfg>inline void aclshmemx_udma_qp_put_nbi(T*dst,T*src,T*buf,uint32_t count,unsigned peer,unsigned qp,int32_t sync,aclshmemx_submit_t a){
 static_assert(Pipe==PIPE_MTE3&&Cfg.cqe==1,"Submit requires MTE3/CQE");
 if(a.state.pending_count){assert(a.state.pending_count==1&&aggregate.state==&a.state&&aggregate.base==reinterpret_cast<uint8_t*>(buf)&&aggregate.peer==peer&&aggregate.qp==qp&&aggregate.sync==sync);}
 else {assert(!aggregate.state);++zeroPayloadSubmits;}
 calls.push_back({peer,qp,Cfg.odr,count*uint32_t(sizeof(T)),uint64_t(dst),uint64_t(src)});++submits;a.state.pending_count=0;++resets;aggregate={};
}
inline std::vector<unsigned>quiet;
inline void aclshmemx_udma_qp_quiet(unsigned,unsigned qp){quiet.push_back(qp);}
struct aclshmemi_udma_wq_ctx_t{uint64_t state_addr,buf_addr;};
struct aclshmemi_udma_cq_ctx_t{uint64_t state_addr,buf_addr;};
struct Info{unsigned qp_num=32;};struct Table{uint64_t sq_ptr,scq_ptr;};
inline Info info;inline std::array<aclshmemi_udma_wq_ctx_t,16*32>sq;
inline std::array<aclshmemi_udma_cq_ctx_t,16*32>cq;
inline Table table{uint64_t(sq.data()),uint64_t(cq.data())};
inline Info*aclshmemi_udma_qp_info_fetch(){return &info;}
inline Table*aclshmemi_udma_active_table(Info*){return &table;}
inline unsigned slotCalls=0,ctxCalls=0;
inline unsigned aclshmemi_udma_compute_slot(unsigned peer,unsigned selector){assert(selector==UINT32_MAX);++slotCalls;return(peer+3)%16;}
inline aclshmemi_udma_wq_ctx_t*aclshmemi_udma_get_qp_ctx(Info*i,unsigned slot,unsigned physical){assert(physical<i->qp_num&&slot<16);++ctxCalls;return &sq[slot*i->qp_num+physical];}
''')


def test_actual_inspector_slot_mapping_status_and_no_traffic(tmp_path):
 sdk_stubs(tmp_path)
 compile_run(tmp_path,r'''
#define __CCE_AICORE__ 1
#include <deep_ep/impls/ep/ubx_ep16_urma_bench.hpp>
using namespace deep_ep::ubx_ep16_urma_bench;
template<BenchMode Mode>void Check(){
 std::array<uint64_t,56*16*8>out;
 for(unsigned rank=0;rank<16;++rank)for(unsigned qps:{1U,2U}){
  out.fill(UINT64_MAX);
  for(unsigned core=0;core<56;++core){AscendC::testCore=core;RunEp16UrmaInspect<Mode,192*1024>(out.data(),rank,qps);auto a=AssignCore(Mode,rank,core,qps);
   unsigned count=0;for(unsigned peer=0;peer<16;++peer){auto*r=out.data()+(core*16+peer)*8;bool enabled=a.role==CoreRole::StaggeredSend?!SameGroup(rank,peer):a.role!=CoreRole::Idle&&a.peer==peer;
    if(!enabled){for(unsigned j=0;j<8;++j)assert(r[j]==0);continue;}
    ++count;assert(r[0]==1&&r[1]==peer&&r[2]==core&&r[7]==0);assert(core<32);
    unsigned index=((peer+3)%16)*32+core;assert(r[3]==sq[index].state_addr&&r[4]==cq[index].state_addr&&r[5]==sq[index].buf_addr&&r[6]==cq[index].buf_addr);
   }assert(count==(a.role==CoreRole::Idle?0U:a.role==CoreRole::StaggeredSend?12U:1U));
  }
 }
}
int main(){
 for(unsigned slot=0;slot<16;++slot)for(unsigned q=0;q<32;++q){unsigned index=slot*32+q;sq[index]={0x100000U+q*128,0x300000U+q*128};cq[index]={0x200000U+q*128,0x400000U+q*128};}
 Check<BenchMode::FmSingle>();Check<BenchMode::Clos4>();Check<BenchMode::Clos16AllConcurrent>();Check<BenchMode::Clos16AllStaggered>();Check<BenchMode::Combine4x4>();Check<BenchMode::Combine8x2>();
 std::array<uint64_t,56*128>out{};AscendC::testCore=29;info.qp_num=16;auto previous=ctxCalls;
 RunEp16UrmaInspect<BenchMode::Combine4x4,192*1024>(out.data(),0,2);auto a=AssignCore(BenchMode::Combine4x4,0,29,2);assert(out[(29*16+a.peer)*8+7]==1&&ctxCalls==previous);
 info.qp_num=32;AscendC::testCore=0;unsigned index=((2+3)%16)*32;sq[index].state_addr=0;
 RunEp16UrmaInspect<BenchMode::FmSingle,192*1024>(out.data(),0,1);assert(out[2*8+7]!=0);
 assert(slotCalls&&calls.empty()&&quiet.empty());
}
''')


def test_actual_owner_qp_and_completion_join_before_timing(tmp_path):
 sdk_stubs(tmp_path)
 compile_run(tmp_path,r'''
#define __CCE_AICORE__ 1
#include <deep_ep/impls/ep/ubx_ep16_urma_bench.hpp>
using namespace deep_ep::ubx_ep16_urma_bench;
int main(){
 std::vector<uint8_t>sym(Workspace::kTotalBytes);uint64_t timing[4]{};uint64_t epoch=1;
 // Incoming traffic already arrived. Two non-core0 owners still need Quiet;
 // a read hook completes them only when core0 actually waits CoreDone.
 for(unsigned s=0;s<16;++s)for(unsigned q=0;q<2;++q){std::memcpy(sym.data()+Workspace::Hop1Sig(s,0,q),&epoch,8);std::memcpy(sym.data()+Workspace::Hop2Sig(s,0,q),&epoch,8);}
 unsigned observed=0;AscendC::beforeRead=[&](uint8_t*p){uint64_t off=p-sym.data();for(unsigned c=1;c<3;++c)if(off==Workspace::CoreDone(c)){assert(!quiet.empty()&&quiet[0]==0);++observed;AscendC::cycles+=100;std::memcpy(p,&epoch,8);}};
 AscendC::testCore=0;RunEp16UrmaBench<BenchMode::FmAll3,BenchTransport::Urma,192*1024>(sym.data(),timing,0,32,1,1,32,epoch);
 assert(observed==2&&timing[2]>=200&&timing[3]==1);for(auto c:calls)assert(c.qp==0);assert(*reinterpret_cast<uint64_t*>(sym.data()+Workspace::CoreDone(0))==epoch);
 // Physical core28 differs from logical lane0; every payload, SO and Quiet
 // must use28. Idle55 must not write epoch or CoreDone at all.
 AscendC::beforeRead={};calls.clear();quiet.clear();AscendC::testCore=28;
 RunEp16UrmaBench<BenchMode::Combine4x4,BenchTransport::Urma,192*1024>(sym.data(),timing,0,32,1,2,32,epoch);
 assert(!calls.empty()&&quiet.size()==1&&quiet[0]==28);for(auto c:calls)assert(c.qp==28);
 auto before=AscendC::stores.size();AscendC::testCore=55;
 RunEp16UrmaBench<BenchMode::Combine4x4,BenchTransport::Urma,192*1024>(sym.data(),timing,0,32,1,2,32,epoch);assert(AscendC::stores.size()==before);
}
''')


def test_actual_host_override_bounds_and_pattern(tmp_path):
 host=(ROOT/'csrc/kernels/ep/urma_bench_ep16.hpp').read_text()
 begin=host.index('inline void launch_ep16_urma_bench(')
 admission=host[begin:host.index('    const std::string source',begin)]
 admission=admission.replace('launch_ep16_urma_bench(','Check(')+'''    (void)timing_out;(void)epoch;(void)ub_bytes;\n}\n'''
 # Expected bytes computed independently with explicit32-bit arithmetic.
 def byte(seed,sender,offset):
  x=(offset ^ ((seed*0x9e3779b9)&0xffffffff) ^ (((sender+1)*0x85ebca6b)&0xffffffff))&0xffffffff
  x^=x>>16;x=(x*0x7feb352d)&0xffffffff;x^=x>>15;x=(x*0x846ca68b)&0xffffffff;x^=x>>16
  return x&255
 asserts='\n'.join(f'assert(PatternByte({seed}U,{sender}U,{offset}U)=={byte(seed,sender,offset)}U);' for seed in (0,1,71,0xffffffff) for sender in (0,7,15) for offset in (0,1,31,32,4095,65536,16777215))
 compile_run(tmp_path,r'''
#include <deep_ep/layout/ep/ubx_ep16_urma_bench.hpp>
#include <stdexcept>
#include <cassert>
namespace deep_ep {
'''+admission+r'''
}
using namespace deep_ep::ubx_ep16_urma_bench;
int main(){for(unsigned mode=0;mode<12;++mode){
 bool fm=mode<2;unsigned bound=fm?16U<<20:4U<<20;
 deep_ep::Check(reinterpret_cast<void*>(1),nullptr,mode,0,0,512,16,2,bound,1,56,192*1024,reinterpret_cast<void*>(1));
 bool rejected=false;try{deep_ep::Check(reinterpret_cast<void*>(1),nullptr,mode,0,0,512,16,2,bound+1,1,56,192*1024,reinterpret_cast<void*>(1));}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
}
 deep_ep::Check(reinterpret_cast<void*>(1),nullptr,19,0,0,512,512,1,8U<<20,1,56,192*1024,reinterpret_cast<void*>(1),16384);
 bool bad=false;try{deep_ep::Check(reinterpret_cast<void*>(1),nullptr,19,0,0,512,511,1,8U<<20,1,56,192*1024,reinterpret_cast<void*>(1),16384);}catch(const std::invalid_argument&){bad=true;}assert(bad);
'''+asserts+r'''
}
''')


def test_actual_chunk_aggregate_one_publish_and_empty_payload(tmp_path):
 sdk_stubs(tmp_path)
 compile_run(tmp_path,r'''
#define __CCE_AICORE__ 1
#include <deep_ep/impls/ep/ubx_ep16_urma_bench.hpp>
using namespace deep_ep::ubx_ep16_urma_bench;
int main(){
 std::array<uint8_t,4096>sym{};std::array<uint8_t,256>wqe{};std::array<uint8_t,128*1024>stage{};std::array<uint64_t,4>signal{};
 for(unsigned owner:{0U,1U,17U,29U})for(unsigned size:{32U,0U,64U,0U,128U}){
  unsigned callBegin=calls.size(),before=submits,emptyBefore=zeroPayloadSubmits;
  IssueChunkAndSignal<BenchTransport::Urma>(sym.data(),256,0,size,1024,2048,7,12,PhysicalQp(owner),wqe.data(),{stage.data()},{reinterpret_cast<uint8_t*>(signal.data())});
  assert(!aggregate.state&&submits==before+1&&resets==submits);
  assert(zeroPayloadSubmits==emptyBefore+(size==0));
  assert(calls.size()==callBegin+(size?2U:1U));
  for(unsigned i=callBegin;i<calls.size();++i)assert(calls[i].peer==12&&calls[i].qp==owner);
  if(size)assert(calls[callBegin].kind==ACLSHMEMX_UDMA_ODR_RO);
  assert(calls.back().kind==ACLSHMEMX_UDMA_ODR_SO);
 }
 assert(submits==20&&zeroPayloadSubmits==8&&quiet.empty());
}
''')


def test_actual_fanout_packet_sizes_tail_signals_and_receive_only(tmp_path):
 sdk_stubs(tmp_path)
 compile_run(tmp_path,r'''
#define __CCE_AICORE__ 1
#include <deep_ep/impls/ep/ubx_ep16_urma_bench.hpp>
using namespace deep_ep::ubx_ep16_urma_bench;
int main(){
 std::vector<uint8_t>sym(Workspace::kTotalBytes);uint64_t timing[4]{};
 for(unsigned bs:{8U,512U})for(unsigned packet:{4096U,8192U,16384U}){
  calls.clear();quiet.clear();AscendC::testCore=11;
  unsigned total=bs*kRowBytes,chunks=(total+packet-1)/packet;
  RunEp16UrmaBench<BenchMode::Fanout4,BenchTransport::Urma,192*1024>(sym.data(),timing,0,bs,chunks,1,0,1,packet);
  assert(calls.size()==chunks*2U && quiet.size()==1 && quiet[0]==11);
  unsigned covered=0;
  for(unsigned c=0;c<chunks;++c){auto data=calls[c*2],signal=calls[c*2+1];
   unsigned n=total-covered<packet?total-covered:packet;
   assert(data.peer==15 && data.qp==11 && data.bytes==n);
   assert(data.src==uint64_t(sym.data())+covered && data.dst==uint64_t(sym.data())+Workspace::FanoutDst(covered));
   assert(signal.bytes==8 && signal.dst==uint64_t(sym.data())+Workspace::FanoutSig(c,0));covered+=n;
  }assert(covered==total);
 }
 calls.clear();quiet.clear();AscendC::testCore=11;
 RunEp16UrmaBench<BenchMode::Fanout4,BenchTransport::Urma,192*1024>(sym.data(),timing,0,512,512,1,8U<<20,1,16384);
 assert(calls.size()==1024 && quiet.size()==1);
 for(unsigned i=0;i<512;++i)assert(calls[2*i].bytes==16384 && calls[2*i].dst==uint64_t(sym.data())+Workspace::FanoutDst(i*16384));
 calls.clear();quiet.clear();AscendC::testCore=0;uint64_t epoch=3;
 std::memcpy(sym.data()+Workspace::FanoutSig(13,0),&epoch,8);
 RunEp16UrmaBench<BenchMode::Fanout1,BenchTransport::Urma,192*1024>(sym.data(),timing,4,8,14,1,0,epoch,4096);
 assert(calls.empty() && quiet.empty() && timing[3]==1);
 RunEp16UrmaBench<BenchMode::Fanout1,BenchTransport::Urma,192*1024>(sym.data(),timing,5,8,14,1,0,epoch,4096);
 assert(timing[3]==0);
}
''')
