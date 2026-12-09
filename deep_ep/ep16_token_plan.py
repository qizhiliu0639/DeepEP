"""Immutable 4x4 token-ready plan. Addresses are bank-zero workspace offsets.

This is a host representation, not a serialized device ABI. FM and Clos rows
contain bare BF16 payload plus separate epoch slots. The Wave planner supplies
only the deterministic tree.
"""
from dataclasses import dataclass
import struct
from . import ep16_wave_plan as wave

PAYLOAD_BYTES = 7168
FM_PACKET_BYTES = PAYLOAD_BYTES
COMPUTE_FIRST = 27
COMPUTE_CORES = 29


@dataclass(frozen=True)
class Layout:
    capacity: int = 512

    @property
    def fold_slots(self):
        return 4*self.capacity*8

    @property
    def fold(self):
        return 1 << 30

    @property
    def stage(self):
        return self.fold+self.fold_slots*FM_PACKET_BYTES

    @property
    def clos(self):
        return self.stage+3*self.capacity*PAYLOAD_BYTES

    @property
    def flags(self):
        return self.clos+3*self.capacity*PAYLOAD_BYTES

    @property
    def bank_bytes(self):
        # FM readiness plus three local-ready and three Clos-ready arrays.
        end=self.flags+(self.fold_slots+6*self.capacity)*32
        return (end-self.fold+127)//128*128

    @property
    def control(self):
        return self.fold+2*self.bank_bytes

    @property
    def required_bytes(self):
        return self.control+2*(1 << 20)

    def bind(self, offset, bank):
        if bank not in (0,1):
            raise ValueError('bank must be zero or one')
        return offset+bank*self.bank_bytes


@dataclass(frozen=True)
class Input:
    address: int
    weight: float
    kind: str  # expert row index or bare FM/Clos packet
    ready: int | None


@dataclass(frozen=True)
class FmSend:
    source_row: int
    peer: int
    destination: int
    owner: int
    token: int
    remote_ready: int


@dataclass(frozen=True)
class ComputeTask:
    token: int
    inputs: tuple
    destination: int  # stage address for partial, output row index for final
    local_ready: int | None
    owner: int
    final: bool


@dataclass(frozen=True)
class ClosSend:
    peer: int
    source: int
    destination: int
    local_ready: int
    remote_ready: int
    owner: int
    lane: int
    token: int


@dataclass(frozen=True)
class Plan:
    rank: int
    bs: int
    layout: Layout
    fm_sends: tuple
    partial_tasks: tuple
    final_tasks: tuple
    clos_sends: tuple


def prepare(expert_ranks, original_weights, expanded_rows, *, capacity=512):
    if capacity!=512 or len(expert_ranks)!=16 or len(expert_ranks[0]) not in (256,512):
        raise ValueError('token experiment requires EP16 BS256/512 capacity512')
    seed=wave.prepare('4x4',expert_ranks,original_weights,expanded_rows,
                      capacity=capacity,fm='mem',clos='urma',clos_owners=6)
    old=wave.Layout('4x4',capacity,True)
    layout=Layout(capacity)
    bs=len(expert_ranks[0])
    fold_start=old.regions['fold'][0]
    stage_start=old.regions['stage'][0]
    clos_start=old.regions['direct'][0]

    def slot(address, base):
        return (address-base)//PAYLOAD_BYTES

    def stage_address(index):
        return layout.stage+index*PAYLOAD_BYTES

    def local_ready(index):
        return layout.flags+(layout.fold_slots+index)*32

    def remote_ready(index):
        return layout.flags+(layout.fold_slots+3*capacity+index)*32

    plans=[]
    for rank,p in enumerate(seed):
        fm=[];clos=[];partial=[];final=[]
        for offset in range(0,len(p.sends),32):
            dest,source,peer,stage,lane,_=struct.unpack_from('<QQIIII',p.sends,offset)
            if not stage:
                index=slot(dest,fold_start);token=(index//8)%capacity
                # Seven independent MTE owners for each of three group peers.
                peer_index=[q for q in range((rank//4)*4,(rank//4)*4+4) if q!=rank].index(peer)
                fm.append(FmSend(source,peer,layout.fold+index*FM_PACKET_BYTES,
                                 peer_index*7+(index%8+token*8)%7,token,layout.flags+index*32))
            else:
                srcidx=slot(source,stage_start);dstidx=slot(dest,clos_start)
                token=srcidx%capacity
                peer_index=[g*4+rank%4 for g in range(4) if g!=rank//4].index(peer)
                clos.append(ClosSend(peer,stage_address(srcidx),layout.clos+dstidx*PAYLOAD_BYTES,
                                     local_ready(srcidx),remote_ready(dstidx),21+peer_index*2+lane,lane,token))
        for offset in range(0,len(p.tasks),160):
            dest,count,peer,remote,token,_,_=struct.unpack_from('<QIIIIII',p.tasks,offset+128)
            assert not remote and peer==0
            is_final=dest<capacity
            inputs=[]
            for i in range(count):
                address,weight,expert=struct.unpack_from('<QfI',p.tasks,offset+i*16)
                if expert:inputs.append(Input(address,weight,'expert',None))
                elif fold_start<=address<fold_start+old.regions['fold'][1]:
                    index=slot(address,fold_start)
                    inputs.append(Input(layout.fold+index*FM_PACKET_BYTES,weight,'fm',layout.flags+index*32))
                else:
                    index=slot(address,clos_start)
                    inputs.append(Input(layout.clos+index*PAYLOAD_BYTES,weight,'clos',remote_ready(index)))
            if is_final:
                final.append(ComputeTask(token,tuple(inputs),dest,None,COMPUTE_FIRST+token%COMPUTE_CORES,True))
            else:
                index=slot(dest,stage_start)
                partial.append(ComputeTask(token,tuple(inputs),stage_address(index),local_ready(index),
                                           COMPUTE_FIRST+index%COMPUTE_CORES,False))
        # Canonical ordering makes native tables independent of Wave core/range order.
        fm.sort(key=lambda x:(x.owner,x.destination))
        partial.sort(key=lambda x:(x.owner,x.destination))
        final.sort(key=lambda x:(x.owner,x.token))
        clos.sort(key=lambda x:(x.owner,x.token))
        plans.append(Plan(rank,bs,layout,tuple(fm),tuple(partial),tuple(final),tuple(clos)))
    return tuple(plans)
