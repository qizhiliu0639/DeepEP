# SHMEM RDMA data-plane migration

## Approved scope

Use route B: preserve DeepEP Session and SHMEM bootstrap, QPs, MRs, symmetric
heap and completion ownership. Migrate TileXR's performance-critical device
capabilities into SHMEM. Multi-SGE direct send is required, not an optional
post-Dispatch optimization. Keep the native TileXR runtime branch as a reference;
do not resume its integration. Qualify RDMA independently before expanding the
complete Dispatch migration.

## P0 evidence from the pinned source

Inspected SHMEM commit `b41a8fa560b03ddfd9001052cd6002c6a28de809` in the local
submodule. The complete device source is available. A branch label such as
release/v1.8.0 does not replace this immutable implementation identity.

| Capability | Evidence | Decision |
| --- | --- | --- |
| Contiguous variable-length Put and selected QP Quiet | `include/device/gm2gm/engine/shmem_device_rdma.h` | Reuse; qualify lengths and completion independently. |
| Aggregate defer/submit | Same header's `roce_qp_aggregate_contract`; one producer per peer/QP, stable UB, at most 1023 operations, `64+128*n` scratch | Already exists. Extend its implementation rather than create another queue owner. |
| HNS batch doorbell | `src/device/gm2gm/engine/rdma_backends/rdma_device_backend_hns_1825.hpp`, aggregate commit and cached doorbell functions | Reuse where compatible; count actual commits during qualification. |
| Single-WR multi-SGE | HNS WRITE encoder emits one 16-byte data segment and marks it last; public Put takes one source | Missing in this path. Internal `num_sge/sg_list` fields alone are not an implementation. |
| Queue/MR context | `src/device/gm2gm/engine/shmemi_device_rdma.h` has SQ/CQ addresses, depths, head/tail, doorbells, MR addresses and keys | Sufficient internal starting point, not an existing public leased QueueView contract. Keep mutable context inside SHMEM. |
| Variable-sized WQEs | HNS encoder uses fixed 64-byte WRITE/READ WQE; submission assumes one SQ WQEBB and one CQE per WQE | Extend reservation, publication, wrap and completion accounting together; do not increment producer by task count blindly. |
| External source registration | Internal Host transport managers have RegisterMemoryRegion; V2 rejects registration changes after channels connect | Not proof of arbitrary Tensor registration. Trace active backend and expose a validated ownership/lifetime contract before direct Tensor send. |

TileXR references must come from the dispatch release's actual device headers,
including its local CQ changes and SOURCE.md runtime pin `0797410`. Do not replace
them with unrelated root-directory HEAD headers or copy the no-physical-wrap
pipeline into a long-lived Session.

## Ownership and interface boundary

The following is proposed behavior, not an existing SDK API:

- A batch selects one peer and QP. SHMEM owns its producer, completion and CQ
  counters; only one device producer may operate that QP at a time.
- Submit consumes tasks and registered source ranges (address, length and a
  validated MR capability). The caller cannot manufacture a valid lkey merely
  by filling an SGE struct.
- Commit publishes all complete WQEs and rings the doorbell. It does not release
  source memory. Wait establishes the documented completion boundary; Finish
  releases temporary context only after outstanding work is retired.
- Preserve ordinary Put/Quiet compatibility across sequential batches; no
  independent TileXR Restore/Save may overwrite SHMEM's counters.
- Generic multi-SGE and Dispatch task-table encoders share reservation,
  publication and completion code. The specialized Register encoder may consume
  firstSourceToken/tokenCount directly to avoid a second scalar task expansion.
- Capacity checks use WQEBBs and CQ entries separately. Test queue wrap, owner
  bits, tail completions, backpressure and mixed ordinary/batch calls.

## Source-memory gate

First qualify multiple disjoint source ranges already in the SHMEM registered
heap. This establishes the multi-SGE encoder without adding a second MR owner.
It is not acceptance of direct PyTorch Tensor send.

Separately qualify registration of the actual x/scales/weights allocations under
SHMEM ownership: correct device, complete range, key lookup, registration timing,
allocation reuse, retained Tensor lifetime, and unregister after all users finish.
If dynamic registration is unavailable, evaluate an explicit registered-input
allocation contract. A copy into registered memory remains a measured fallback,
not evidence of zero-copy performance. Do not silently alter the public input
contract or hide copies from the benchmark.

## Execution and acceptance

1. Continue the two-rank minimal completion probe in `tests/ubx/shmem_probe`.
   Raw Put -> product wrapper -> 4096/8192-byte writes -> product staging ->
   mixed-length aggregate submission. Stop at the first failure. Host barriers
   and byte checks isolate completion from device Ready polling and clock sync.
2. Implement and validate multi-SGE scalar encoding, then multi-SGE aggregate
   commit, then Register Vector encoding. Ordinary Put remains a control.
3. Add explicit registered-source validation and test 1/4/8 SGE, pack 1/2,
   BS16/32/64/128/256, 1/2/4/8 QPs and 1/2 peers incrementally. Verify physical
   SQ/CQ wrap and many rounds before long-lived Session acceptance.
4. Benchmark RDMA-V0 original Put, V1 continuous staging/packing, V2 multi-SGE,
   V3 multi-SGE plus batching, V4 Register encoding plus batching. V5 is the
   standalone TileXR reference, not its failed DeepEP runtime integration.
5. Integrate the qualified transport with Dual Landing Dispatch, then validate
   EP32 output identity/count/prefix/payload/scales and end-to-end latency.

All variants must use identical logical payload, task list and completion scope.
Report wire bytes and padding separately. Include payload preparation and any
copy costs in total latency; also report encoder, submit, wait, actual WR and
Doorbell counts. Label planned/submitted counts separately from observed hardware
counts. A successful Quiet plus Host copyback does not prove safe concurrent
consumption on seeing a packet-tail flag. Add a bounded receiver-visibility test
before accepting that protocol. One-way cross-rank timing requires a qualified
clock relation; use local elapsed/round-trip measures until it exists.

## Current evidence

`87ef22b` minimal probe passed target compilation, binary SHA256
`e4f0fdbb3afaa6f70af7e13972be8153348d090ebd842a9ceef4808d91fecb5a`.
The raw512 first round failed on rank0 with 507035; rank1 completed its Kernel
and then lost the Host barrier peer. Runtime symbolization maps the fault to
`shmem_transport_probe+0x4574`, a trap in Quiet's HNS CQ poll. Both the 60-second
CQ timeout and error-CQE branches share that trap; existing logs do not distinguish
them. Neither rank reached copyback, and later cases were not run. Preserve this
binary; the opt-in diagnostic build is a separate result, not a retry of an
unchanged artifact.

The new implementation starts from clean DeepEP `433ecd2`, retaining the pinned
SHMEM `b41a8fa`. The initial patch implements internal multi-SGE wire encoding
and WR-to-WQEBB completion ledger primitives with CPU checks. It is not yet a
callable putv send path; Host state, publication, CQ integration and actual device
validation remain required. No multi-SGE performance acceptance is claimed.
