#!/usr/bin/env python3
"""只编译固定roce分支原Host拒绝块；不初始化NPU或修改kernel。
Compile the unchanged RDMA admission block against its production Supported header.
This is a CPU admission probe, not an installed native invocation or device result.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BASE = '2cc9e6f9269a38a510eec3a398047d87522ea140'
LOGICAL_SHA256 = '53c4d760eeed2dcb56bbc94748707b0907dd353539cf262bc428dabc82460de9'
SPECS = {'indices': ('torch.int32', [32, 8], 4),
         'input': ('torch.float8_e4m3fn', [32, 3584], 1),
         'scales': ('torch.int32', [32, 28], 4),
         'weights': ('torch.float32', [32, 8], 4)}


def verify_dataset(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['schema'] != 'ep16-deepep-native-inputs/v1' or (manifest['ep_size'], manifest['bs'], manifest['hidden'], manifest['topk'], manifest['experts'], manifest['seed']) != (16, 32, 3584, 8, 384, 0):
        raise ValueError('Captured manifest contract mismatch')
    blobs = {}
    for name in SPECS:
        raw = (directory / (name + '.bin')).read_bytes()
        item = manifest['files'][name]
        if item['path'] != name + '.bin' or len(raw) != item['bytes'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('Captured global file hash mismatch: ' + name)
        blobs[name] = raw
    digest = hashlib.sha256()
    for rank in range(16):
        for name in sorted(SPECS):
            dtype, shape, width = SPECS[name]
            raw = (directory / f'rank_{rank:03d}' / (name + '.bin')).read_bytes()
            if len(raw) != shape[0] * shape[1] * width:
                raise ValueError('Captured input size mismatch: ' + name)
            meta = json.dumps(dict(rank=rank, tensor=name, shape=shape, dtype=dtype,
                                   byte_order='little'), sort_keys=True, separators=(',', ':')).encode()
            digest.update(len(meta).to_bytes(8, 'little') + meta + len(raw).to_bytes(8, 'little') + raw)
            aggregate = blobs[name]
            if len(aggregate) != 16*len(raw) or aggregate[rank*len(raw):(rank+1)*len(raw)] != raw:
                raise ValueError('Captured rank/global bytes mismatch: ' + name)
    if digest.hexdigest() != LOGICAL_SHA256 or manifest['logical_sha256'] != LOGICAL_SHA256:
        raise ValueError('Captured logical hash differs from the authorized fixture')
    return digest.hexdigest()


def probe(directory=None):
    source = ROOT / 'csrc/ops/low_latency.cpp'
    header = ROOT / 'deep_ep/include/deep_ep/layout/ep/ubx_dispatch.hpp'
    text = source.read_text(encoding='utf-8-sig')
    # Compile the original branch's exact admission code, not a Python reimplementation.
    start = text.index('        if (session.ll_rdma() && !deep_ep::ubx::Supported(')
    end = text.index('        const auto mode =', start)
    guard = text[start:end]
    compiler = shutil.which('c++')
    if not compiler:
        raise RuntimeError('CPU admission probe requires a C++17 compiler')
    program = '''#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <iostream>
#include <stdexcept>
struct Session {unsigned size;bool ll_rdma()const{return true;}unsigned world()const{return size;}};
int main(){
 const uint32_t cores=56,b=32,h=3584,k=8,e=384;const bool fp8=true;
 Session session{16};bool rejected=false;
 try {
''' + guard + '''
 }catch(const std::invalid_argument& error){rejected=true;std::cout<<error.what()<<"\\n";}
 if(!rejected)return 2;
 session.size=32;
''' + guard + '''
 return 0;
}
'''
    with tempfile.TemporaryDirectory(prefix='deepep-roce-admission-') as work:
        work = Path(work)
        cpp, binary = work / 'probe.cpp', work / 'probe'
        cpp.write_text(program)
        subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', str(ROOT / 'deep_ep/include'), str(cpp), '-o', str(binary)], check=True)
        result = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    logical = verify_dataset(directory) if directory else None
    return dict(status='EP16_RDMA_UNSUPPORTED_HOST_ADMISSION', baseline_revision=BASE,
                requested=dict(world=16, B=32, M=256, H=3584, K=8, E=384,
                               dtype='fp8', scale_dtype='int32', cores=56, backend='rdma'),
                error_type='std::invalid_argument', error=result.stdout.strip(),
                ep32_admission_control='passed', logical_sha256=logical,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                supported_header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(),
                admission_block_sha256=hashlib.sha256(guard.encode()).hexdigest(),
                device_launch=False, native_binding_invoked=False,
                performance=None, correctness='not run: EP16 RDMA admission rejects requested topology',
                limits='CPU execution of exact source admission block and production Supported header; '
                       'not an installed-wheel native invocation; no generic MTE substitution or EP16 patch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path)
    args = parser.parse_args()
    print(json.dumps(probe(args.dataset), separators=(',', ':')))


if __name__ == '__main__':
    main()
