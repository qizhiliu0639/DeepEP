"""Native large capacity production functions; CPU does not prove CANN/device DMA."""
import ast
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[2]


def text_literals(name):
    tree=ast.parse((ROOT/'tests/elastic'/name).read_text())
    return [n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)]


def compile_run(tmp_path,code,bs,extra=()):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    src=tmp_path/'large.cpp';src.write_text(code);exe=tmp_path/'large'
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror',
        '-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16',f'-DDEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS={bs}',
        '-DDEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE=1','-DDEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS=6',
        *extra,'-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True,timeout=60)


@pytest.mark.parametrize('capacity',[128,512])
def test_actual_layout_and_pending_bounds(tmp_path,capacity):
    compile_run(tmp_path,r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_group4_fast.hpp>
#include <cassert>
#include <array>
namespace p=deep_ep::ubx_combine_ep16::group4_fast;
struct Table{std::array<unsigned,p::kTaskSlots> a;unsigned GetValue(unsigned i)const{assert(i<a.size());return a[i];}void SetValue(unsigned i,unsigned v)const{assert(i<a.size());const_cast<Table*>(this)->a[i]=v;}};
int main(){
 static_assert(p::kUbBytes<=192*1024);static_assert(p::kTaskSlots>=12*p::kMaxBs/28);
 if constexpr(p::kMaxBs==128){assert(p::RecvLayout::metadata==2304&&p::RecvLayout::plans==35072&&p::kSendShift==0);assert(p::kStateBase==(720ULL<<20));}
 else {assert(p::kStateBase==(1280ULL<<20)&&p::kDataBase==(1536ULL<<20));assert(p::kMaxLocalRows==16*p::kMaxBs*8);}
 for(unsigned rank=0;rank<16;++rank)for(unsigned gen=1;gen<7;++gen){p::Bank bank(gen,rank);
  assert(bank.credit+512<(uint64_t(gen&1)*p::ubx::kWindowBytes+p::ubx::kWindowBytes));
  assert(bank.Member(p::SourceRank(11,rank),p::kMaxBs-1,7)+p::kPacketBytes==bank.credit);
  for(unsigned ordinal=0;ordinal<28;++ordinal){Table owners,pending;owners.a.fill(UINT32_MAX);pending.a.fill(UINT32_MAX);
   unsigned count=0;for(unsigned task=ordinal;task<12*p::kMaxBs;task+=28){owners.a[task/28]=task;++count;}
   assert(p::plan::BuildPending(owners,pending,ordinal,p::kMaxBs,rank)==count);
   unsigned last=0;for(unsigned i=0;i<count;++i){unsigned task=ordinal+pending.a[i]*28,source=p::SourceRank(task/p::kMaxBs,rank);unsigned key=p::plan::PendingKey(source,task%p::kMaxBs,rank);assert(i==0||key>last);last=key;}
  }
 }
}
'''.replace('p::ubx::','deep_ep::ubx::'),capacity)


@pytest.mark.parametrize('capacity',[512])
def test_actual_sender_large_records_hotspot_and_latin(tmp_path,capacity):
    texts=text_literals('test_ep16_group4_fast_sender.py')
    stub=next(x for x in texts if '#pragma once' in x)
    stub=stub.replace('kMaxBs=128,kMaxLocalRows=16384,kSendShift=0,kSendRecordBytes=12',
        'kMaxBs=DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS,kMaxLocalRows=16*kMaxBs*8,kSendShift=((12*kMaxBs*8+31)/32*32)-22016,kSendRecordBytes=8')
    folder=tmp_path/'deep_ep/impls/ep';folder.mkdir(parents=True)
    (folder/'ubx_combine_ep16_group4_fast_io.hpp').write_text(stub)
    (folder/'ubx_combine_ep16_direct_send.hpp').write_text('#pragma once\n')
    code=r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_send.hpp>
using namespace deep_ep::ubx_combine_ep16;using namespace group4_fast;
int main(){
 const unsigned rank=6;
 for(const unsigned bs:{256U,512U}){
 std::array<uint64_t,16>peers{};for(unsigned s=0;s<16;++s)peers[s]=(uint64_t(s)+1)<<40;
 for(unsigned mode=0;mode<4;++mode)for(unsigned split:{20U,21U,22U}){
  // Full hotspot exercises65536th row/16-bit boundary. Singleton case
  // covers every remote source/token, including255/256/511, exactly once.
  unsigned count=mode==0?0:mode==1?16*bs*8:mode==2?12*bs:4*bs*8;
  std::vector<uint32_t>meta(count*8);std::vector<uint8_t>ub(196608+64,0xA5);std::array<uint32_t,384>counts{};counts[383]=count;
  std::map<uint64_t,uint64_t>expected;
  for(unsigned i=0;i<count;++i){unsigned source,token,k,word;
   if(mode==1){source=i/(bs*8);token=i/8%bs;k=i%8;word=255|(7U<<11);}
   else if(mode==2){unsigned sourceIndex=i/bs;source=sourceIndex<4?sourceIndex:sourceIndex+4;token=i%bs;k=7;word=128;}
   else {source=4+i/(bs*8);token=i/8%bs;k=i%8;word=255|(rank<<11);}
   meta[i*8]=source;meta[i*8+1]=token;meta[i*8+2]=k;meta[i*8+4]=rank*24+k;meta[i*8+5]=word;
   auto route=ClassifySend(rank,source,word);if(route.kind!=SendKind::Skip)expected[0x10000000ULL+uint64_t(i)*7168]=peers[route.target]+(route.kind==SendKind::Member?Bank{}.Member(source,token,k):Bank{}.Raw(token,k));
  }
  auto original=meta;metaBase=uint64_t(meta.data());metaReads.assign(count,0);d::queued.clear();
  for(unsigned core=0;core<28;++core){Context ctx{peers.data(),reinterpret_cast<uint8_t*>(0x10000000ULL),reinterpret_cast<uint8_t*>(counts.data()),reinterpret_cast<uint8_t*>(meta.data()),nullptr,nullptr,nullptr,nullptr,rank,bs,count,core,split,7,count};
   auto before=d::queued.size();RunSend(ctx,Bank{}, {ub.data()+32});assert(!d::open);bool local=false;unsigned last=0;
   for(unsigned q=before;q<d::queued.size();++q){unsigned row=(d::queued[q].first-0x10000000ULL)/7168;auto route=ClassifySend(rank,meta[row*8],meta[row*8+5]);
    if(core<split){if(route.kind==SendKind::LocalDirect)local=true;else assert(!local&&route.kind==SendKind::Member);}
    else {assert(route.kind==SendKind::ClosDirect);unsigned key=(((route.target/4+4-rank/4-1)&3)*4+((route.target+16-rank)&3));assert(q==before||key>=last);last=key;}
   }
   for(unsigned j=0;j<32;++j)assert(ub[j]==0xA5&&ub[ub.size()-1-j]==0xA5);
  }
  assert(original==meta);for(auto n:metaReads)assert(n==2);
  std::map<uint64_t,uint64_t>actual;for(auto q:d::queued){assert(actual.emplace(q).second);}assert(actual==expected);
 }
 // The complete compact Clos bound (6144 at512) and row65535 roundtrip;
 // next-record sentinel must not truncate the9-bit token or k/kind.
 std::vector<uint8_t>storage(12*bs*8);AscendC::LocalTensor<uint32_t>records{storage.data()};
 for(unsigned i=0;i<12*bs;++i){records.SetValue(i*2,65535U|(65535U<<16));records.SetValue(i*2+1,3U|(5U<<4)|((i%bs)<<8)|(7U<<17)|(3U<<20));if(i)RecordLink(records,i-1,i);}
 for(unsigned i=0;i<12*bs;++i){assert(RecordRow(records,i)==65535);assert(RecordNext(records,i)==(i+1==12*bs?UINT32_MAX:i+1));assert(((RecordRoute(records,i)>>8)&511)==i%bs);}
 }
}
'''
    compile_run(tmp_path,code,capacity)


def test_actual_large_vector_scatter_and_quotient(tmp_path):
    # Reuse the bounded value-model SDK, then execute the production VF helper.
    import importlib.util
    spec=importlib.util.spec_from_file_location('group4_vector_fixture',ROOT/'tests/elastic/test_ep16_group4_fast_receiver_plan.py')
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    texts=text_literals('test_ep16_group4_fast_receiver_plan.py')
    code=next(x for x in texts if '#include <deep_ep/impls/ep/ubx_ep16/group4_fast_receiver_plan.h>' in x)
    code=code.replace('56','224').replace('task<1536','task<6144').replace('assert(((task*2341)>>16)==task/28);','assert(((task*9363)>>18)==task/28);')
    code=code.replace('rank<16','rank<3').replace('for(unsigned bs:{32U,64U,128U})','for(unsigned bs:{32U,128U,256U,512U})').replace('begin+=1024','begin+=128').replace('std::min(1024U','std::min(128U')
    compile_run(tmp_path,fixture.micro_model()+code,512,['-fno-strict-aliasing'])


def test_actual_delayed_large_receiver_mixed_bs_banks(tmp_path):
    stub=next(x for x in text_literals('test_ep16_group4_fast_receiver.py') if '#pragma once' in x)
    start=stub.index('namespace deep_ep::ubx_combine_ep16::group4_fast {')
    context=stub.index('struct Context',start)
    stub=stub[:start]+'#include <deep_ep/layout/ep/ubx_combine_ep16_group4_fast.hpp>\n'+stub[start:context].split('{',1)[0]+'{\n'+stub[context:]
    stub=stub.replace('namespace direct{constexpr unsigned kMaxLocalRows=16384;}','')
    start=stub.index('inline unsigned SourceRank(');end=stub.index('inline unsigned Popcount8(',start);stub=stub[:start]+stub[end:]
    start=stub.index('struct Bank{');end=stub.index('inline AscendC::GlobalTensor Input',start);stub=stub[:start]+stub[end:]
    stub=stub.replace('if(p.n==120 && afterFlagRead)','if(p.len==1 && p.src==15 && afterFlagRead)')
    folder=tmp_path/'deep_ep/impls/ep';folder.mkdir(parents=True)
    (folder/'ubx_combine_ep16_group4_fast_io.hpp').write_text(stub)
    compile_run(tmp_path,r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_recv.hpp>
#include <sys/mman.h>
using namespace deep_ep::ubx_combine_ep16::group4_fast;
int main(){
 constexpr uint64_t bytes=8ULL<<30;std::array<uint64_t,16>peers{};
 for(auto& p:peers){void* arena=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);assert(arena!=MAP_FAILED);p=uint64_t(arena);}
 std::vector<uint8_t>ub(RecvLayout::bytes+64,0xA5),out(512*7168,0xA5);
 std::vector<uint32_t>meta(12*512*2*8),plans(512);std::vector<float>weights(512*8),ownerWeights(12*512*2*8,1);
 std::vector<uint8_t>expert(12*512*2*7168); // unused capacity tail stayszero
 const unsigned rank=6;
 auto fill=[&](uint64_t addr,float v){for(unsigned j=0;j<3584;++j){auto value=bf(v);std::memcpy(reinterpret_cast<void*>(addr+(j*2/480)*512+j*2%480),&value,2);}for(unsigned f=0;f<15;++f)for(unsigned j=0;j<8;++j){float one=1;std::memcpy(reinterpret_cast<void*>(addr+f*512+480+j*4),&one,4);}};
 for(unsigned generation=1;generation<=6;++generation){
  const unsigned bs=generation==1?512:generation==2?32:generation==3?256:generation==4?128:512;Bank bank(generation,rank);
  unsigned rows=0;for(unsigned si=0;si<12;++si)for(unsigned t=0;t<bs;++t){unsigned source=SourceRank(si,rank);
   for(unsigned k:{0U,1U}){unsigned r=rows++;meta[r*8]=source;meta[r*8+1]=t;meta[r*8+2]=k;meta[r*8+5]=131U|(rank<<11)|(k==0?0x8000U:0U);
    for(unsigned j=0;j<3584;++j){auto v=bf(k==0?2:1);std::memcpy(expert.data()+r*7168+j*2,&v,2);}ownerWeights[r*8]=1;ownerWeights[r*8+1]=-1;ownerWeights[r*8+7]=0.5;
   }
  }
  std::fill(plans.begin(),plans.end(),0);
  for(unsigned ordinal:{0U,27U}){
   for(unsigned task=ordinal;task<12*bs;task+=28)fill(peers[rank]+bank.Member(SourceRank(task/bs,rank),task%bs,7),4);
   Context ctx{peers.data(),expert.data(),nullptr,reinterpret_cast<uint8_t*>(meta.data()),reinterpret_cast<uint8_t*>(plans.data()),reinterpret_cast<uint8_t*>(weights.data()),reinterpret_cast<uint8_t*>(ownerWeights.data()),out.data(),rank,bs,unsigned(expert.size()/7168),28+ordinal,21,generation,rows};
   unsigned first=ordinal;uint64_t lastFlag=peers[rank]+bank.Member(SourceRank(first/bs,rank),first%bs,7)+14*512+480+7*4;
   float zero=0,one=1;std::memcpy(reinterpret_cast<void*>(lastFlag),&zero,4);bool arrived=false;
   AscendC::afterFlagRead=[&](uint8_t*){if(!arrived){std::memcpy(reinterpret_cast<void*>(lastFlag),&one,4);arrived=true;}};
   Receiver receiver(ctx,bank,{ub.data()+32});receiver.Init();receiver.PartialStage(ordinal);AscendC::afterFlagRead={};receiver.Finish();assert(arrived);
   for(unsigned task=ordinal;task<12*bs;task+=28){unsigned source=SourceRank(task/bs,rank),token=task%bs;
    bfloat16_t value;std::memcpy(&value,reinterpret_cast<void*>(peers[source]+bank.Raw(token,0)),2);assert(value.bits==bf(3).bits);
    for(unsigned f=0;f<15;++f)for(unsigned j=0;j<32;++j)assert(*reinterpret_cast<uint8_t*>(peers[rank]+bank.Member(source,token,7)+f*512+480+j)==0);
   }
  }
  std::fill(out.begin(),out.end(),0xA5);
  for(unsigned t=0;t<bs;++t){plans[t]=generation==6?0:(t%5?255:0);for(unsigned k=0;k<8;++k){weights[t*8+k]=k%2?-1:1;if(plans[t])fill(peers[rank]+bank.Raw(t,k),float(k+1));}}
  for(unsigned ordinal=0;ordinal<35;++ordinal){Context ctx{peers.data(),expert.data(),nullptr,reinterpret_cast<uint8_t*>(meta.data()),reinterpret_cast<uint8_t*>(plans.data()),reinterpret_cast<uint8_t*>(weights.data()),reinterpret_cast<uint8_t*>(ownerWeights.data()),out.data(),rank,bs,0,28+ordinal,21,generation,0};
   Receiver receiver(ctx,bank,{ub.data()+32});receiver.Init();receiver.FinalStage(ordinal,35);receiver.Finish();
  }
  for(unsigned t=0;t<bs;++t)for(unsigned j=0;j<3584;++j){bfloat16_t v;std::memcpy(&v,out.data()+t*7168+j*2,2);assert(v.bits==bf(plans[t]?-4:0).bits);}
  for(unsigned t=bs;t<512;++t)for(unsigned j=0;j<7168;++j)assert(out[t*7168+j]==0xA5);
  // Fresh empty M4 must not reuse any previous owner/pending entry.
  Context empty{peers.data(),expert.data(),nullptr,reinterpret_cast<uint8_t*>(meta.data()),reinterpret_cast<uint8_t*>(plans.data()),reinterpret_cast<uint8_t*>(weights.data()),reinterpret_cast<uint8_t*>(ownerWeights.data()),out.data(),rank,bs,0,28,21,generation,0};
  unsigned before=stores;Receiver noRows(empty,bank,{ub.data()+32});noRows.Init();noRows.PartialStage(0);noRows.Finish();assert(stores==before);
  for(unsigned j=0;j<32;++j)assert(ub[j]==0xA5&&ub[ub.size()-1-j]==0xA5);
  assert(m2.tasks.empty()&&m3.tasks.empty()&&vec.tasks.empty());for(unsigned e=0;e<10;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::allocated[e][i]&&!AscendC::flags[e][i]);
 }
 for(auto p:peers)assert(munmap(reinterpret_cast<void*>(p),bytes)==0);
}
''',512,['-DDEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK=1'])
