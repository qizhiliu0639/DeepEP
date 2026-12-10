"""Immutable host preparation for EP16 wave ABI v4 (no torch dependency)."""
from dataclasses import dataclass
import math
import struct

_NAMES = {'direct': 0, '4x4': 1, 'reduce8': 2, 'pairfold': 3, 'pair8': 2}
_ABI = 4
_MIB = 1 << 20
_BASE = 1024 * _MIB


@dataclass(frozen=True)
class Plan:
    config: bytes
    sends: bytes
    tasks: bytes
    send_ranges: bytes
    task_ranges: bytes
    incoming: bytes
    outgoing: bytes
    required_bytes: int


class Layout:
    def __init__(self, topology, capacity, fixed, stride=7168):
        self.capacity = capacity
        self.stride = stride
        raw, one, cursor = capacity*8*stride, capacity*stride, _BASE
        self.regions = {}
        def add(name, size):
            nonlocal cursor
            self.regions[name] = (cursor, size)
            cursor += 2*size
        if topology == '4x4':
            add('fold', (4 if fixed else 16)*raw)
            add('direct', 3*one)
            add('stage', (3 if fixed else 12)*one)
        else:
            add('direct', raw)
            if topology != 'direct':
                add('relay', raw)
                if topology == 'pairfold':
                    add('fold', 3*raw)
                add('returned', one)
                add('stage', (4 if topology == 'pairfold' else 1)*one)
        self.end = ((cursor+_MIB-1)//_MIB+2)*_MIB

    def raw(self, region, token, k, source_index=0):
        return self.regions[region][0] + ((source_index*self.capacity+token)*8+k)*self.stride

    def packet(self, region, token, index=0):
        return self.regions[region][0]+(index*self.capacity+token)*self.stride


def _remote_group(group, own):
    return group if group < own else group-1


def prepare(topology, expert_ranks, original_weights, expanded_rows, *, capacity=512,
            wave_tokens=32, fm='urma', clos='urma', clos_owners=6, fixed_owner=True,
            stride=7168, relay_dtype='bf16'):
    """Validate real Dispatch rows and pack sixteen plans for the native ABI.

    Invalid TopK entries use -1; weights are the original, uncompressed FP32
    weights. Each rank's row_idx refers to that rank's expert-output buffer.
    """
    if stride not in (7168,8192) or relay_dtype != 'bf16':
        raise ValueError('supported layout: stride 7168/8192, BF16 relay only')
    supported_waves = (32,64,128,256) if topology=='direct' else (32,64)
    if topology=='4x4':
        supported_waves = (16,32,64)
    if topology not in _NAMES or capacity not in (128,256,512) or wave_tokens not in supported_waves:
        raise ValueError('unsupported topology/capacity/wave')
    if fm not in ('urma','mem') or clos not in ('urma','mem','mem_ub'):
        raise ValueError('unsupported transport')
    if clos == 'mem_ub' and topology != '4x4':
        raise ValueError('mem_ub Clos is only available for 4x4')
    if len(expert_ranks) != 16 or len(original_weights) != 16 or len(expanded_rows) != 16:
        raise ValueError('exactly sixteen ranks required')
    bs = len(expert_ranks[0])
    if not 0 < bs <= capacity or any(len(rows) != bs for rows in expert_ranks):
        raise ValueError('invalid batch shape')
    if (bs+wave_tokens-1)//wave_tokens > 16 or (wave_tokens==16 and bs!=256):
        raise ValueError('w16 is a BS256-only experiment; at most sixteen waves')
    if any(len(rows) != bs for rows in original_weights):
        raise ValueError('weight batch shape mismatch')
    for s in range(16):
        for t in range(bs):
            if len(expert_ranks[s][t]) != 8 or len(original_weights[s][t]) != 8:
                raise ValueError('K must equal eight')
            for r,w in zip(expert_ranks[s][t], original_weights[s][t]):
                if not isinstance(r,int) or not -1 <= r < 16 or not math.isfinite(w):
                    raise ValueError('invalid rank or nonfinite weight')
                try:
                    struct.pack('<f',w)
                except (OverflowError,struct.error) as exc:
                    raise ValueError('weight not FP32 representable') from exc
    if topology == '4x4':
        if clos_owners not in (3,6):
            raise ValueError('4x4 requires 3 or 6 Clos owners')
    elif clos_owners not in (6,8):
        raise ValueError('requires 6 or 8 Clos owners')
    nclos = 0 if clos == 'mem_ub' else clos_owners
    nsend = 3+nclos
    layout = Layout(topology,capacity,fixed_owner,stride)
    rows = {}
    for rank, entries in enumerate(expanded_rows):
        indices = set()
        for entry in entries:
            if len(entry) != 4 or any(not isinstance(x,int) for x in entry):
                raise ValueError('expanded row must be four integers')
            s,t,k,index = entry
            if not (0 <= s < 16 and 0 <= t < bs and 0 <= k < 8 and 0 <= index < 65536):
                raise ValueError('expanded row out of domain')
            if expert_ranks[s][t][k] != rank or (s,t,k) in rows or index in indices:
                raise ValueError('duplicate or misrouted Dispatch row')
            rows[s,t,k] = index
            indices.add(index)
    expected = {(s,t,k) for s in range(16) for t in range(bs) for k in range(8)
                if expert_ranks[s][t][k] >= 0}
    if set(rows) != expected:
        raise ValueError('missing Dispatch expanded rows')
    sends = [{} for _ in range(16)]
    tasks = [{} for _ in range(16)]
    outgoing = [[set(),set()] for _ in range(16)]
    incoming = [[set(),set()] for _ in range(16)]
    task_serial = [[0,0] for _ in range(16)]

    def trans(sender, peer):
        return fm if sender//4 == peer//4 else clos

    def owner(sender,peer,token):
        if sender//4 == peer//4:
            return (sender ^ peer)-1,0
        if not nclos:
            raise ValueError('unexpected Clos stage0 in mem_ub mode')
        if topology == 'pair8':
            if sender//8 == peer//8:
                return 3+(peer%4),0
            if peer == (sender ^ 8):
                return 7,0
            raise ValueError('unexpected peer in pair8')
        if topology == '4x4' and fixed_owner:
            peers = [g*4+sender%4 for g in range(4) if g != sender//4]
        elif topology in ('reduce8','pairfold'):
            peers = [p for p in range(16) if p//4 != sender//4 and (p&2)==(sender&2)]
        else:
            peers = [p for p in range(16) if p//4 != sender//4]
        index = peers.index(peer)
        if topology == '4x4' and fixed_owner and nclos == 6:
            lane = token%2
            return 3+2*index+lane,lane
        if topology == 'pairfold' and nclos == 8:
            heavy = [p for p in peers if p%4 == sender%4][:2]
            if peer in heavy and token%2:
                return 9+heavy.index(peer),1
        return 3+index%nclos,0

    def link(sender,peer,stage,core,lane,transport):
        record = (peer,lane,core,transport)
        outgoing[sender][stage].add(record)
        incoming[peer][stage].add((sender,lane,core,transport))

    def send(sender,peer,token,dest,source,stage):
        core,lane = owner(sender,peer,token)
        transport = int(trans(sender,peer)=='urma')
        sends[sender].setdefault((core,stage,token//wave_tokens),[]).append(
            struct.pack('<QQIIII',dest,source,peer,stage,lane,0))
        link(sender,peer,stage,core,lane,transport)

    def task(rank,token,inputs,destination,stage,peer=0,remote=0):
        core = nsend+1 + task_serial[rank][stage]%(55-nsend)
        task_serial[rank][stage] += 1
        packed = b''.join(struct.pack('<QfI',*item) for item in inputs)
        packed += bytes(16*(8-len(inputs)))
        packed += struct.pack('<QIIIIII',destination,len(inputs),peer,remote,token,0,0)
        tasks[rank].setdefault((core,stage,token//wave_tokens),[]).append(packed)

    for s in range(16):
        for t in range(bs):
            ranks, weights = expert_ranks[s][t],original_weights[s][t]
            valid = [k for k in range(8) if ranks[k]>=0]
            groups = []
            if topology == '4x4':
                for g in range(4):
                    if g != s//4:
                        members = [k for k in valid if ranks[k]//4==g]
                        if members:
                            reducer = 4*g+s%4 if fixed_owner else ranks[min(members)]
                            groups.append((members,reducer,'group',g))
            elif topology == 'pair8':
                relay = [k for k in valid if ranks[k]//8 != s//8]
                if relay:
                    groups.append((relay,s^8,'relay',0))
            elif topology in ('reduce8','pairfold'):
                used = set()
                if topology == 'pairfold':
                    for g in range(4):
                        members = [k for k in valid if ranks[k]//4==g]
                        pair = {4*g+(s&2),4*g+(s&2)+1}
                        if g != s//4 and pair <= {ranks[k] for k in members}:
                            groups.append((members,4*g+s%4,'fold',g))
                            used.update(members)
                relay = [k for k in valid if k not in used and ranks[k]//4 != s//4 and (ranks[k]&2)!=(s&2)]
                if relay:
                    groups.append((relay,s^2,'relay',0))
            merged = {k for members,_,_,_ in groups for k in members}
            final = {}
            tail = []

            def raw(k,dest,region,srcidx=0):
                rank = ranks[k]
                if rank == dest:
                    return (rows[s,t,k],weights[k],1)
                offset = layout.raw(region,t,k,srcidx)
                send(rank,dest,t,offset,rows[s,t,k],0)
                return (offset,weights[k],0)

            # Emit relay/group Stage-0 sends BEFORE direct Stage-0 sends so
            # Relay-First kernels can publish WaveRelay immediately before Direct.
            for members,reducer,kind,g in groups:
                if kind=='group':
                    srcidx = s//4 if fixed_owner else s
                    region='fold'
                    result = layout.packet('direct',t,_remote_group(g,s//4))
                    targets = [p for p in range(16) if p//4 != reducer//4 and (not fixed_owner or p%4==reducer%4)]
                    stageidx = targets.index(s)
                elif kind=='fold':
                    srcidx = _remote_group(s//4,reducer//4)
                    region='fold'
                    result = layout.raw('direct',t,min(members))
                    stageidx = _remote_group(s//4,reducer//4)
                else:
                    srcidx,region=0,'relay'
                    result = layout.packet('returned',t)
                    stageidx = 3 if topology=='pairfold' else 0
                inputs = [raw(k,reducer,region,srcidx) for k in members]
                if len(inputs)==1:
                    inputs[0] = (inputs[0][0],1.0,inputs[0][2])
                direct_ub = (kind=='relay' and topology != 'pair8' and fm=='mem') or (kind in ('group','fold') and clos=='mem_ub')
                if direct_ub:
                    task(reducer,t,inputs,result,0,s,1)
                    link(reducer,s,1,nsend,0,0)
                else:
                    staging = layout.packet('stage',t,stageidx)
                    task(reducer,t,inputs,staging,0)
                    send(reducer,s,t,result,staging,1)
                term=(result,weights[members[0]] if len(members)==1 else 1.0,0)
                if kind=='fold':
                    final[min(members)] = term
                else:
                    tail.append(term)
            for k in valid:
                if k not in merged:
                    region,srcidx = ('fold',s//4 if fixed_owner else s) if topology=='4x4' else ('direct',0)
                    final[k] = raw(k,s,region,srcidx)
            task(s,t,[final[k] for k in sorted(final)]+tail,t,1)

    relay_region = layout.regions.get('relay')
    if relay_region:
        r_start, r_size = relay_region
        r_end = r_start + r_size
        for rank in range(16):
            for key, entries in sends[rank].items():
                if key[1] == 0:
                    entries.sort(key=lambda b: 0 if r_start <= struct.unpack_from('<Q', b, 0)[0] < r_end else 1)

    def pack_ranges(table):
        data, ranges, count = [], [], 0
        for core in range(56):
            for stage in range(2):
                for wave in range(16):
                    entries=table.get((core,stage,wave),[])
                    ranges.append(struct.pack('<II',count,len(entries)))
                    data.extend(entries)
                    count+=len(entries)
        return b''.join(data), b''.join(ranges)

    result=[]
    for rank in range(16):
        send_data,send_ranges=pack_ranges(sends[rank])
        task_data,task_ranges=pack_ranges(tasks[rank])
        ins=[sorted(x) for x in incoming[rank]]
        outs=[sorted(x) for x in outgoing[rank]]
        config=struct.pack('<24I',_ABI,_NAMES[topology],rank,capacity,bs,stride,wave_tokens,int(fixed_owner),
                           nsend,int(fm=='urma'),{'mem':0,'urma':1,'mem_ub':2}[clos],nclos,
                           len(ins[0]),len(ins[1]),len(outs[0]),len(outs[1]),*([0]*8))
        result.append(Plan(config,send_data,task_data,send_ranges,task_ranges,
                           b''.join(struct.pack('<4I',*x) for stage in ins for x in stage),
                           b''.join(struct.pack('<4I',*x) for stage in outs for x in stage),layout.end))
    return tuple(result)
