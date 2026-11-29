# Compile the real Session against transport doubles to check ownership boundaries.
from pathlib import Path
import shutil
import subprocess


def test_tilexr_session_lifecycle(tmp_path):
    root = Path(__file__).resolve().parents[2]
    shutil.copytree(root / 'tests/runtime/stubs', tmp_path / 'stubs')
    acl = tmp_path / 'stubs/acl/acl.h'
    acl.write_text(acl.read_text() + '''
constexpr int ACL_MEM_MALLOC_HUGE_FIRST=0, ACL_MEM_MALLOC_HUGE_ONLY=2, ACL_MEMCPY_HOST_TO_DEVICE=1;
int aclrtMalloc(void**,size_t,int); int aclrtFree(void*);
int aclrtMemcpy(void*,size_t,const void*,size_t,int); int aclrtSynchronizeDevice();
''')
    init = tmp_path / 'stubs/host/init/shmem_host_init.h'
    init.write_text(init.read_text() + '\nconstexpr int ACLSHMEM_DATA_OP_ROCE=16;\n')
    (tmp_path / 'stubs/runtime').mkdir()
    (tmp_path / 'stubs/runtime/ll_core_config.hpp').write_text('''
#pragma once
namespace deepep {struct LlPlatformCores {unsigned active=56;};
inline LlPlatformCores query_ll_core_config(){return {};}}
''')
    base = (root / 'tests/runtime/session_test.cpp').read_text()
    base = base.replace('int storage = 0, context_token = 0, another_context = 0;',
                        'alignas(512) int storage = 0; int context_token = 0, another_context = 0;')
    base = base.replace('assert(attr->n_pes == expected_world && attr->local_mem_size == expected_bytes);', 'assert(attr->n_pes == expected_world && attr->local_mem_size == expected_bytes); assert(attr->my_pe>=0 && attr->my_pe<16);')
    base = base.replace('int main(', 'int original_main(')
    pos = base.rfind('}')
    base = base[:pos] + 'return 0;\n' + base[pos:]
    base = base.replace('int aclshmemx_init_attr_with_buffers(', 'int unused_init_attr_with_buffers(')
    source = tmp_path / 'native.cpp'
    source.write_text(base + r'''
#include "rdma/tilexr_rdma_transport.h"
#include <cstring>
int registrations=0,shutdowns=0,view_frees=0, config_failure=0,owner_frees=0;
size_t registered_bytes=0;
int aclrtMalloc(void** p,size_t bytes,int policy){
 if(policy==ACL_MEM_MALLOC_HUGE_ONLY){assert(bytes==expected_bytes);*p=source_address;}
 else {*p=std::malloc(bytes);}return 0;}
int aclshmemx_init_attr_with_buffers(int,aclshmemx_init_attr_t* attr,const aclshmemx_buffer_desc_t* d,size_t n){
 assert(n==1 && d->addr==source_address && d->size==expected_bytes && !d->optional_attr);
 assert(attr->n_pes==16 && attr->local_mem_size==0 && attr->option_attr.data_op_engine_type==ACLSHMEM_DATA_OP_MTE);
 initialized=2;huge_registered=true;return 0;
}
int aclrtFree(void* p){
 if(p==source_address){assert(finalized && initialized==0);++owner_frees;}
 else{assert(shutdowns);++view_frees;std::free(p);}return 0;}
int aclrtMemcpy(void* p,size_t,const void* q,size_t n,int){std::memcpy(p,q,n);return 0;}
int aclrtSynchronizeDevice(){return 0;}
namespace TileXR {
int LoadRdmaConfig(RdmaConfig& c,std::string&){c.aivDirect=true;c.indepUb=true;return config_failure;}
std::unique_ptr<RdmaProvider> MakeRdmaVerbsProvider(){return {};}
TileXRRDMATransport::TileXRRDMATransport(std::unique_ptr<RdmaProvider> p):provider_(std::move(p)){}
TileXRRDMATransport::~TileXRRDMATransport()=default;
int TileXRRDMATransport::Init(const RdmaOptions& o){options_=o;return 0;}
int TileXRRDMATransport::ConfigureQps(uint32_t n){assert(n==16);return 0;}
int TileXRRDMATransport::Register(void* p,size_t n,TileXRRDMAMemHandle* h){assert(p==source_address && p!=symmetric_address);registered_bytes=n;++registrations;*h=1;return 0;}
int TileXRRDMATransport::DeviceViews(TileXRRDMAMemHandle,int,TileXRRDMADeviceView* v,uint32_t n){
 for(unsigned i=0;i<n;++i){v[i].version=TILEXR_RDMA_DEVICE_VERSION;v[i].queue.pendingCapacity=4096;}return 0;}
int TileXRRDMATransport::Shutdown(){assert(frees==0);++shutdowns;return 0;}
}
int main(int argc,char** argv){
 assert(argc==2);std::string mode=argv[1];
 setenv("DEEPEP_LL_BACKEND","rdma",1);setenv("DEEPEP_LL_DISPATCH_IMPL","ubx",1);
 setenv("DEEPEP_UBX_TRANSPORT","tilexr",1);
 expected_world=16;expected_bytes=(8ULL<<30)+(2ULL<<20)+(8ULL<<20);
 const int global_rank=mode=="server1"?17:0;
 deepep::Session session(global_rank,32,8ULL<<30,"127.0.0.1:9999",30);
 assert(session.rank()==global_rank && session.world()==32);
 assert(session.shmem_peer_rank(global_rank)==global_rank%16);
 fails([&]{session.shmem_peer_rank(global_rank<16?16:0);});
 assert(session.workspace()==symmetric_address);
 assert(session.ll_rdma_stage()==static_cast<char*>(source_address)+(8ULL<<30)+(2ULL<<20));
 assert(qp_count==0); // SHMEM init double also asserts MTE-only.
 auto gather=[&](const void* p,size_t n,void* output){
   for(int i=0;i<32;++i)std::memcpy(static_cast<char*>(output)+i*n,p,n);
   if(mode=="remote-invalid")static_cast<int*>(output)[7]=-1;
   return 0;
 };
 if(mode=="invalid")config_failure=-1;
 if(mode=="invalid" || mode=="remote-invalid"){
   fails([&]{session.init_tilexr_rdma(gather,16);});assert(registrations==0);
 }else{
   session.init_tilexr_rdma(gather,16);assert(session.ubx_tilexr_views());
   assert(registered_bytes==expected_bytes && registrations==1);
 }
 session.close(true);assert(frees==0 && finalized==1 && owner_frees==1);
 assert(view_frees==((mode=="normal" || mode=="server1")?1:0));
}
''')
    binary = tmp_path / 'native'
    subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-DDEEPEP_LL_RDMA=1', '-DDEEPEP_BUILD_TILEXR_RDMA=1',
                    '-I'+str(tmp_path/'stubs'), '-I'+str(root/'csrc'),
                    '-I'+str(root/'deep_ep/include'), '-I'+str(root/'third-party/tilexr-rdma'),
                    '-I'+str(root/'deep_ep/include/deep_ep/comm/tilexr'),
                    str(root/'csrc/runtime/session.cpp'), str(source), '-o', str(binary)], check=True)
    for case in ('normal', 'server1', 'invalid', 'remote-invalid'):
        subprocess.run([str(binary), case], check=True)
