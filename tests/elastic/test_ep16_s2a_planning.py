"""Exercise S2a's actual matched-route and plan publication/read methods."""
from pathlib import Path
from tests.elastic.test_ubx_ep16 import run_cpp

ROOT = Path(__file__).resolve().parents[2]
EP = ROOT / 'deep_ep/include/deep_ep/impls/ep'


def test_actual_matches_only_keeps_directory_inputs_and_count_scratch(tmp_path):
    vector = (EP / 'ubx_ep16/vector_receiver_plan.h').read_text()
    method = vector[vector.index('__aicore__ inline void CollectSourceMatches'):
                    vector.index('// Squeeze稳定')]
    constants = vector[vector.index('constexpr uint32_t kEncodedRouteShift='):
                       vector.index('template<bool CollectMatches')]
    dense = (EP / 'ubx_ep16/dense_receiver_plan.h').read_text()
    bounds = dense[dense.index('constexpr uint32_t kDenseUbCounts='):dense.index('template<class IO>')]
    run_cpp(tmp_path, r'''
#define __ubuf__
#define __VEC_SCOPE__ if(true)
namespace AscendC {
enum class CMPMODE{GE,LT};enum class SpecialPurposeReg{AR};
template<class T>struct LocalTensor{uint8_t* p;LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}uint8_t* GetPhyAddr()const{return p;}};
namespace MicroAPI {
template<class T>struct RegTensor{T v[64]{};unsigned count=64;};
struct MaskReg{bool v[64]{};};struct UnalignRegForStore{};
enum class GatherMaskMode{STORE_REG};
template<class T>MaskReg CreateMask(){MaskReg m;for(auto& v:m.v)v=true;return m;}
template<class T>void Arange(RegTensor<T>& d,int n){for(unsigned i=0;i<64;++i)d.v[i]=n+i;}
template<SpecialPurposeReg>void ClearSpr(){}
template<class T>void DataCopy(RegTensor<T>& d,const T* src){for(unsigned i=0;i<64;++i)d.v[i]=src[i];}
template<class T,CMPMODE C,class U>void Compares(MaskReg& d,RegTensor<T> a,U b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i] && (C==CMPMODE::LT?a.v[i]<T(b):a.v[i]>=T(b));}
void And(MaskReg& d,MaskReg a,MaskReg b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i] && a.v[i] && b.v[i];}
template<class T,class U>void Adds(RegTensor<T>& d,RegTensor<T> a,U b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i]+b;}
template<class T>void Add(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i]+b.v[i];}
template<class T>void ShiftLefts(RegTensor<T>& d,RegTensor<T> a,int n,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i]<<n;}
template<class T,GatherMaskMode>void Squeeze(RegTensor<T>& d,RegTensor<T> a,MaskReg m){d.count=0;for(unsigned i=0;i<64;++i)if(m.v[i])d.v[d.count++]=a.v[i];}
template<class T>void StoreUnAlign(T*& dst,RegTensor<T> a,UnalignRegForStore&){for(unsigned i=0;i<a.count;++i)*dst++=a.v[i];}
template<class T>void StoreUnAlignPost(T*&,UnalignRegForStore&){}
}
}
namespace deep_ep::ubx_ep16::receiver_plan {
constexpr unsigned kChannels=kExpertsPerRank,kStatsStride=ActiveTopology::prefixWidth,kRoutes=0;
void Barrier(){}
''' + constants + bounds + method + r'''
}
int main(){
 namespace u=ep16;namespace r=u::receiver_plan;
 for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned mode=0;mode<4;++mode){
   std::vector<uint8_t> memory(u::kLocalWorkspaceBytes,0xa5);auto* routes=reinterpret_cast<uint32_t*>(memory.data());
   std::vector<uint32_t> expected;unsigned counts[24]{};
   for(unsigned i=0;i<bs*8;++i){
     unsigned e=mode==0?UINT32_MAX:mode==1?rank*24+(i%24):mode==2?(i*31+7)%384:((i%9)?UINT32_MAX:rank*24+23);
     routes[i]=e;
     if(e>=rank*24 && e<(rank+1)*24){expected.push_back((e-rank*24)*(u::kReceiverMaxBs*8)+i);++counts[e-rank*24];}
   }
   auto before=memory;
   r::CollectSourceMatches({memory.data()},bs,rank,r::kDenseUbMatches);
   auto* actual=reinterpret_cast<uint32_t*>(memory.data()+r::kDenseUbMatches);
   assert(std::equal(expected.begin(),expected.end(),actual));
   assert(std::equal(memory.begin(),memory.begin()+r::kDenseUbMatches,before.begin()));
   unsigned total=0;for(unsigned n:counts)total+=n;assert(total==expected.size());
   // A lower receiver's matches are identical to the upper histogram's token positions.
   for(unsigned expert=0;expert<24;++expert){unsigned hits=0;for(auto encoded:expected)hits+=(encoded/(u::kReceiverMaxBs*8))==expert;assert(hits==counts[expert]);}
 }
}
''', compiler_flags=('-fno-strict-aliasing',))


def test_actual_plan_parts_drain_before_ready_and_pair_reads(tmp_path):
    dense = (EP / 'ubx_ep16/dense_receiver_plan.h').read_text()
    def between(first, last):
        return dense[dense.index(first):dense.index(last)]
    bounds = between('constexpr uint32_t kDenseUbCounts=', 'template<class IO>')
    group = between('template<class IO,class Trace>\n__aicore__ inline void PublishDenseGroup',
                    'template<class IO,class Trace>\n__aicore__ inline void PublishDenseOutput')
    output = between('template<class IO,class Trace>\n__aicore__ inline void PublishDenseOutput',
                     'template<class IO>\n__aicore__ inline bool ReadDensePlan')
    read = dense[dense.index('template<class IO>\n__aicore__ inline bool ReadDensePlan'):dense.rfind('\n}\n}')]
    header = (EP / 'ubx_dispatch_ep16_io.hpp').read_text().split('struct ReceiverDeviceIo {',1)[1]
    def method(name):
        start=header.index('    __aicore__ inline void '+name+'(')
        begin=header.index('{',start);end=begin+1;depth=1
        while depth:
            depth+=(header[end]=='{')-(header[end]=='}');end+=1
        return header[start:end]
    methods='\n'.join(method(n) for n in ('ReadPlanPair','WritePlanPart','FinishPlanWrites'))
    run_cpp(tmp_path, r'''
#define __gm__
namespace AscendC {
enum class HardEvent{S_MTE2,MTE2_S,S_MTE3,MTE3_S};
template<class T>struct LocalTensor{
 uint8_t* p;LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}
 template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}
 T GetValue(unsigned n)const{T v;std::memcpy(&v,p+n*sizeof(T),sizeof(T));return v;}
 void SetValue(unsigned n,T v)const{std::memcpy(p+n*sizeof(T),&v,sizeof(T));}
};
template<class T>void Duplicate(LocalTensor<T> dst,T value,unsigned count){for(unsigned i=0;i<count;++i)dst.SetValue(i,value);}
}
struct Dma{uint8_t* dst;uint8_t* src;unsigned bytes;};
std::vector<Dma> inputs,outputs;unsigned inDrains=0,outDrains=0,inStarts=0,outStarts=0;
namespace deep_ep::ubx_ep16 {
template<AscendC::HardEvent E>void Sync(){
 if constexpr(E==AscendC::HardEvent::S_MTE2)++inStarts;
 if constexpr(E==AscendC::HardEvent::S_MTE3)++outStarts;
 if constexpr(E==AscendC::HardEvent::MTE2_S){for(auto d:inputs)std::memcpy(d.dst,d.src,d.bytes);inputs.clear();++inDrains;}
 if constexpr(E==AscendC::HardEvent::MTE3_S){for(auto d:outputs)std::memcpy(d.dst,d.src,d.bytes);outputs.clear();++outDrains;}
}
struct VectorEpoch{unsigned value=7;};
namespace receiver_plan {
constexpr unsigned kStatsStride=ActiveTopology::prefixWidth;
''' + bounds + r'''
}
}
namespace u=ep16;namespace r=u::receiver_plan;
void CopyInGm(uint64_t address,AscendC::LocalTensor<uint8_t> dst,unsigned bytes){inputs.push_back({dst.p,reinterpret_cast<uint8_t*>(address),bytes});}
void CopyOutGm(uint64_t address,AscendC::LocalTensor<uint8_t> src,unsigned bytes){outputs.push_back({reinterpret_cast<uint8_t*>(address),src.p,bytes});}
struct IO{
 AscendC::LocalTensor<uint8_t> workspace;
 unsigned readyWrites=0,conversions=0,waits=0;bool descriptorPending=false;
 uint64_t plan=0,descriptor=0;
 void VectorToScalar(){}
 void VectorToMte3(){}
 void ReadVector(uint64_t address,unsigned offset,unsigned bytes){std::memcpy(workspace.p+offset,reinterpret_cast<void*>(address),bytes);}
 void Write(uint64_t address,unsigned offset,unsigned bytes){
   if(address==descriptor){descriptorPending=true;return;}
   assert(address==plan+u::kDenseGlobalReady && bytes==32 && outputs.empty());
   auto* prefix=reinterpret_cast<uint32_t*>(plan+32+u::kDensePrefixes);
   auto* bases=reinterpret_cast<uint32_t*>(plan+u::kDenseGroupBases);
   assert(prefix[1]==workspace[u::receiver_plan::kDenseUbPrefixes].ReinterpretCast<uint32_t>().GetValue(1));
   assert(bases[1]==workspace[r::kDenseUbBases].ReinterpretCast<uint32_t>().GetValue(1));
   std::memcpy(reinterpret_cast<void*>(address),workspace.p+offset,bytes);++readyWrites;
   if(descriptorPending){++conversions;descriptorPending=false;}
 }
''' + methods + r'''
};
struct Trace{template<class...T>void Mark(T...)const{}};
namespace deep_ep::ubx_ep16::receiver_plan {
void Barrier(){}
template<class IO>void WaitDenseReady(IO& io,uint64_t address,unsigned bytes,const AscendC::LocalTensor<uint8_t>&,VectorEpoch& epoch){
 assert(outputs.empty());auto* words=reinterpret_cast<uint32_t*>(address);
 for(unsigned i=0;i<bytes/4;++i){assert(words[i]==epoch.value);}
 ++io.waits;
}
void BuildDensePrefixes(const AscendC::LocalTensor<uint8_t>& w,unsigned){
 auto* c=reinterpret_cast<uint32_t*>(w.p+kDenseUbCounts);auto* p=reinterpret_cast<uint32_t*>(w.p+kDenseUbPrefixes);auto* totals=reinterpret_cast<uint32_t*>(w.p+kDenseUbTotals);
 for(unsigned e=0;e<24;++e){unsigned sum=0;for(unsigned source=0;source<16;++source){p[source*kStatsStride+e]=sum;sum+=c[source*kStatsStride+e];}totals[e]=sum;}
}
template<class IO>void PublishDenseReady(IO& io,uint64_t address,const AscendC::LocalTensor<uint8_t>& w,VectorEpoch& epoch){
 for(unsigned i=0;i<8;++i)w[kDenseUbFlags].ReinterpretCast<uint32_t>().SetValue(i,epoch.value);
 io.VectorToMte3();io.Write(address,kDenseUbFlags,32);
}
uint64_t DenseGroupPlan(const ReceiverLaunchArgs& a,unsigned){return ReceiverEpochAddress(a)+32;}
''' + group + output + read + r'''
}
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned mode=0;mode<3;++mode){
   std::vector<uint8_t> workspace(u::kLocalWorkspaceBytes,0xa5),gm(u::kDispatchPlanBytes+sizeof(u::DispatchOutputSegment)+64,0);
   AscendC::LocalTensor<uint8_t>w{workspace.data()};u::ReceiverLaunchArgs args{};
   args.planWorkspace=uint64_t(gm.data());args.bs=bs;args.output=0x123456789ULL;args.outputSegments=args.planWorkspace+u::kDispatchPlanBytes;args.capacityRows=mode==2?0U:100000U;
   auto* counts=reinterpret_cast<uint32_t*>(gm.data()+32);auto* ready=reinterpret_cast<uint32_t*>(gm.data()+32+u::kDenseCountReady);
   unsigned expected[16][24]{},sum=0;
   for(unsigned e=0;e<24;++e){unsigned prefix=0;for(unsigned source=0;source<16;++source){unsigned n=mode==0?0U:(e*3+source*7)%11;counts[source*r::kStatsStride+e]=n;expected[source][e]=sum+prefix;prefix+=n;}sum+=prefix;}
   for(unsigned i=0;i<u::kDenseCountReadyBytes/4;++i)ready[i]=7;
   IO io{w,0,0,0,false,args.planWorkspace,args.outputSegments};u::VectorEpoch epoch;Trace trace;
   inputs.clear();outputs.clear();inStarts=outStarts=inDrains=outDrains=0;
   r::PublishDenseGroup(io,args,w,0,epoch,trace);
   assert(outputs.size()==1 && outDrains==0 && io.readyWrites==0);
   r::PublishDenseOutput(io,args,w,epoch,trace);
   assert(outputs.empty() && outDrains==1 && outStarts==2 && io.readyWrites==1);
   assert(io.conversions==(sum<=args.capacityRows?1U:0U));
   for(unsigned source=0;source<16;++source){
     uint32_t rows[24];std::fill(rows,rows+24,0xdeadbeefU);auto before=std::vector<uint8_t>(workspace);
     unsigned d=inDrains,starts=inStarts;
     bool fits=r::ReadDensePlan(io,w,source,rows,epoch,args);
     assert(inDrains==d+1 && inStarts==starts+1 && inputs.empty());
     assert(fits==(sum<=args.capacityRows));
     for(unsigned e=0;e<24;++e)assert(rows[e]==(fits?expected[source][e]:0xdeadbeefU));
     for(unsigned i=0;i<workspace.size();++i){bool changed=(i>=r::kDenseUbBases && i<r::kDenseUbBases+u::kDenseGroupBasesBytes)||(i>=r::kDenseUbPrefixes && i<r::kDenseUbPrefixes+u::kDenseStatsStride*4);if(!changed)assert(workspace[i]==before[i]);}
   }
 }
}
''')


def test_actual_lower_reuses_upper_counts_and_builds_same_directory(tmp_path):
    dense = (EP / 'ubx_ep16/dense_receiver_plan.h').read_text()
    bounds = dense[dense.index('constexpr uint32_t kDenseUbCounts='):dense.index('template<class IO>')]
    prepare = dense[dense.index('template<bool PublishCount,class IO,class Trace>'):
                    dense.index('// 对16个源rank')]
    vector = (EP / 'ubx_ep16/vector_receiver_plan.h').read_text()
    build_start = vector.index('template<class IO,class Trace>\n__aicore__ inline uint32_t BuildDenseDirectory')
    build = vector[build_start:vector.index('template<class IO,class Trace=NoSenderProfile>', build_start)]
    run_cpp(tmp_path, r'''
namespace AscendC {
template<class T>struct LocalTensor{
 uint8_t* p;LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}
 template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}
 void SetValue(unsigned i,T v)const{std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
};
void CreateVecIndex(LocalTensor<int32_t> dst,int32_t start,unsigned n){for(unsigned i=0;i<n;++i)dst.SetValue(i,start+i);}
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch{uint32_t value;};
namespace receiver_plan {
constexpr unsigned kStatsStride=kDenseStatsStride,kChannels=kExpertsPerRank;
''' + bounds + r'''
unsigned histograms=0,matchesOnly=0;
void MakeMatches(const AscendC::LocalTensor<uint8_t>& w,unsigned bs,unsigned rank,unsigned offset){
 auto* input=reinterpret_cast<uint32_t*>(w.p);auto out=w[offset].ReinterpretCast<uint32_t>();unsigned n=0;
 for(unsigned i=0;i<bs*8;++i)if(input[i]>=rank*24 && input[i]<(rank+1)*24)out.SetValue(n++,((input[i]%24)*kReceiverMaxBs*8)+i);
}
template<bool Matches>void CountSource(const AscendC::LocalTensor<uint8_t>& w,unsigned bs,unsigned rank,unsigned,unsigned,const ReceiverUbLayout& l,unsigned off){
 static_assert(Matches);++histograms;MakeMatches(w,bs,rank,off);
 unsigned counts[32]{};auto* in=reinterpret_cast<uint32_t*>(w.p);
 for(unsigned i=0;i<bs*8;++i)if(in[i]>=rank*24 && in[i]<(rank+1)*24)++counts[in[i]%24];
 std::memcpy(w.p+l.work,counts,sizeof(counts));
}
void CollectSourceMatches(const AscendC::LocalTensor<uint8_t>& w,unsigned bs,unsigned rank,unsigned off){++matchesOnly;MakeMatches(w,bs,rank,off);}
uint64_t DenseGroupPlan(const ReceiverLaunchArgs& a,unsigned){return ReceiverEpochAddress(a)+32;}
template<class IO>void WaitDenseReady(IO& io,uint64_t address,unsigned bytes,const AscendC::LocalTensor<uint8_t>&,VectorEpoch& e){assert(bytes==32);auto* flag=reinterpret_cast<uint32_t*>(address);for(unsigned i=0;i<8;++i)assert(flag[i]==e.value);++io.waits;}
template<class IO>void PublishDenseReady(IO& io,uint64_t address,const AscendC::LocalTensor<uint8_t>& w,VectorEpoch& e){for(unsigned i=0;i<8;++i)w[kDenseUbFlags].ReinterpretCast<uint32_t>().SetValue(i,e.value);io.Write(address,kDenseUbFlags,32);}
void CompactDenseExpert(const AscendC::LocalTensor<uint8_t>& w,unsigned hits,unsigned e,unsigned off,const ReceiverUbLayout& l){
 auto in=w[off].ReinterpretCast<uint32_t>(),out=w[l.slots].ReinterpretCast<uint32_t>();unsigned n=0;
 for(unsigned i=0;i<hits;++i){unsigned value=in.GetValue(i);if(value/(kReceiverMaxBs*8)==e)out.SetValue(n++,value%(kReceiverMaxBs*8));}
}
void StoreDirectory(const AscendC::LocalTensor<uint8_t>& w,unsigned task,unsigned count,unsigned row,unsigned e,unsigned source,unsigned bs,const ReceiverUbLayout& l){
 auto in=w[l.slots].ReinterpretCast<uint32_t>(),out=w[l.directory].ReinterpretCast<uint32_t>();
 for(unsigned i=0;i<count;++i){unsigned pos=in.GetValue(i);out.SetValue(4*(task+i),(e*16+source)*bs+pos/8);out.SetValue(4*(task+i)+1,row+i);out.SetValue(4*(task+i)+2,source*bs+pos/8);out.SetValue(4*(task+i)+3,pos%8);}
}
''' + prepare + r'''
}
''' + build + r'''
}
namespace u=ep16;namespace r=u::receiver_plan;
struct IO{
 AscendC::LocalTensor<uint8_t> w;unsigned reads=0,writes=0,waits=0;
 void VectorToMte3(){}void VectorToScalar(){}
 void Write(uint64_t address,unsigned off,unsigned bytes){std::memcpy(reinterpret_cast<void*>(address),w.p+off,bytes);++writes;}
 void ReadVector(uint64_t address,unsigned off,unsigned bytes){assert(waits==1);std::memcpy(w.p+off,reinterpret_cast<void*>(address),bytes);++reads;}
};
struct Trace{template<class...T>void Mark(T...)const{}};
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned source:{0U,7U,15U})for(unsigned mode=0;mode<4;++mode)for(unsigned epoch:{1U,0xfffffff1U}){
   u::ReceiverUbLayout layout(bs,1);std::vector<uint8_t> upper(layout.bytes,0xa5),lower(layout.bytes,0x5a),gm(u::kDispatchPlanBytes,0);
   auto* route=reinterpret_cast<uint32_t*>(upper.data());std::vector<uint32_t> expected;
   for(unsigned i=0;i<bs*8;++i){unsigned e=mode==0?UINT32_MAX:mode==1?rank*24+i%24:mode==2?(i*31+7)%384:((i%9)?UINT32_MAX:rank*24+23);route[i]=e;}
   std::memcpy(lower.data(),upper.data(),bs*32);
   u::ReceiverLaunchArgs a{};a.bs=bs;a.rank=rank;a.planWorkspace=uint64_t(gm.data());
   u::VectorEpoch generation{epoch};Trace trace;IO hi{{upper.data()}},lo{{lower.data()}};r::histograms=r::matchesOnly=0;
   r::PrepareDenseCount<true>(hi,a,{upper.data()},layout,source,generation,trace);
   assert(r::histograms==1 && r::matchesOnly==0 && hi.writes==2);
   r::PrepareDenseCount<false>(lo,a,{lower.data()},layout,source,generation,trace);
   assert(r::histograms==1 && r::matchesOnly==1 && lo.writes==0 && lo.reads==1 && lo.waits==1);
   assert(std::memcmp(lower.data()+layout.work,upper.data()+layout.work,128)==0);
   const unsigned tasks=u::BuildDenseDirectory(lo,a,source,{lower.data()},layout,r::kDenseUbMatches,trace,0,12);
   for(unsigned e=0;e<12;++e){unsigned relative=0;for(unsigned pos=0;pos<bs*8;++pos)if(route[pos]==rank*24+e){expected.push_back((e*16+source)*bs+pos/8);expected.push_back(relative++);expected.push_back(source*bs+pos/8);expected.push_back(pos%8);}}
   assert(tasks*4==expected.size());
   assert(std::memcmp(lower.data()+layout.directory,expected.data(),expected.size()*4)==0);
 }
}
''')


def test_actual_run_routes_have_exactly_one_lower_writer_per_destination(tmp_path):
    entry=(EP/'ubx_dispatch_ep16.hpp').read_text()
    block=entry[entry.index('        // Each lower publisher'):entry.index('        const uint64_t owner=')]
    run_cpp(tmp_path, r'''
namespace u=ep16;
struct View{uint64_t bases[16];uint8_t* peer_ptr(unsigned rank)const{return reinterpret_cast<uint8_t*>(bases[rank]);}};
struct Context{View view;uint8_t* expert_ids;};
struct Tensor{unsigned core;};struct Epoch{};struct Trace{};
struct Record{uint64_t input,target;unsigned bs,core;};std::vector<Record> writes;
void PublishLocalRoute(uint64_t input,uint64_t target,unsigned bs,Tensor w,Epoch&,Trace){writes.push_back({input,target,bs,w.core});}
void RunBlock(Context& ctx,unsigned rank,unsigned core,uint64_t local,const u::BankLayout& mem,Tensor w,Epoch& epoch,Trace trace){
''' + block + r'''
}
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned bank=0;bank<2;++bank)for(unsigned rank=0;rank<16;++rank){
   Context ctx{};for(unsigned peer=0;peer<16;++peer)ctx.view.bases[peer]=(uint64_t(peer)+1)<<40;
   uint8_t input=0;ctx.expert_ids=&input;u::BankLayout mem(bs,bank);Epoch epoch;Trace trace;writes.clear();
   for(unsigned core=0;core<56;++core)RunBlock(ctx,rank,core,ctx.view.bases[rank],mem,Tensor{core},epoch,trace);
   assert(writes.size()==2);unsigned local=0,paired=0;
   for(auto record:writes){assert(record.input==uint64_t(&input) && record.bs==bs && record.core>=24 && record.core<40);
     if(record.target==ctx.view.bases[rank]+mem.LocalRoute(rank)){++local;assert(record.core==24+rank);}
     else{++paired;assert(record.target==ctx.view.bases[rank^2]+mem.LocalRoute(rank) && record.core==24+(rank^2));}
   }assert(local==1 && paired==1);
 }
}
''')
