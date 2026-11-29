# UBX V2 and repeated clock calibration failure

## Scope and evidence

User requests an incremental migration to TileXR
`UBX-dispatch-rdma-dual-landing` and investigation of repeated 0/64 accepted
clock samples after BS32 Dispatch correctness. Preserve the 48/64 minimum,
original Dispatch/Combine, DeepEP Session/SHMEM/DeepJIT and EP32-only scope.
Work remains on personal/l00826879 in qizhiliu0639/DeepEP.

Pinned algorithm source: `f8ef0e5fa7850c74fa206a7a3e531d1451743a0c`.
Target SDK source: dependencies.lock.json SHMEM revision
`b41a8fa560b03ddfd9001052cd6002c6a28de809`, CANN9.2/Ascend950.
The SDK submodule was retrieved for source inspection, not built or installed.

The user cited HAPI session b62d45ee-064f-4028-a400-c89df48a7829. Its record
establishes that c93fc3b failed calibration twice, while baseline433ecd2 passed
six shapes in the same83+86 environment. Raw failing rows have not yet been
received; no original root cause or hardware resolution is asserted.

## Work and ownership

1. Clock investigation: trace actual timestamp endpoints and sample rejection;
   fix demonstrated causality defect with shared CPU/device arithmetic and
   rejection diagnostics. Keep device-failure attribution separate.
2. Shared contract: group8 payload andgroup4 route axes,20-axis JIT/cache and
   Session signature, two-source relay regions, four route-landing slots,
   packet scan storage and streamed one-source route cache.
3. Algorithms: port six-stage register scan and shared packet shapes across
   64-lane boundaries; group sends pack before worker partition. Relay uses
   identical shapes, group-limited fanout and isolated sources.
4. Replicate4: first four dedicated relay workers post one remote route replica
   per routegroup; incoming sources forward only within their local routegroup.
5. Output lifetime: persist complete received routes, row weights and expert ID
   on each dispatch-only Handle alongside existing payload/scales/prefix/identity.
6. Transport: use confirmed public SDK defer/submit for one-QP batch, preserving
   source/staging/scratch through Quiet. Never add private WQE management.
7. Verify CPU contracts and actual kernel control flow with transport doubles,
   then target compilation and EP32 validation through the existing environment.

## SDK capability decision (source evidence)

`include/device/gm2gm/engine/shmem_device_rdma.h` documents contiguous variable
length Put and explicit QP aggregate defer/submit. Aggregate contract is one
operation kind/peer/QP/state/workspace/sync ID, at most1023 operations, workspace
at least64+128*n bytes, retained until Quiet. HNS1825 backend submits the batch
with one doorbell; normal Put rings per request. This is available through
public APIs and does not require TileXR runtime or private SQ/CQ code.

No public multi-SGE Put or remote payload-before-tail visibility guarantee was
established. Keep the existing 512B fragments (480B data+32B epoch), shared
packet tail reconstruction and per-fragment checks. Default token stride4096,
not3776. The extra staging/bytes remain a measured performance cost, not an
assumed win. Aggregate submission reduces doorbells, whereas grouping adjacent
Tokens into one Put independently reduces WRs.

## Acceptance and remaining evidence

CPU checks must cover group0/group1/both/neither, isolated dual-source landing,
full_send, packet boundaries63/64,127/128,191/192, B different from M,
streamed metadata lifetime, core split and reuse, and truthful Put/submit counts.

CANN compile, asynchronous event/NIC ordering, repeated EP32, actual failing
clock rows, legal shape/core matrix and V0–V5 performance remain mandatory.
Never equate synchronous transport or SIMD doubles with device validation.

## CPU verification checkpoint

76 focused CPU checks passed after the final scale-padding, aggregate and
Copyout changes. The actual device-body control-flow test covers32ranks,
8/11cores, four changed-route rounds, both Payload Groups and source slots,
FP8/BF16, hidden128/3584/4096/7168 and capacities3/64/256. BS255/256 executes
with M256. Software Put counts match group-specific packed task counts.
MTE3 doubles delay UB reads until recorded completion and assert byte stability.
SDK adapter tests establish deferred actions followed by one submit, not actual
NIC performance. MicroAPI PacketShape compiles only in the target compiler;
CPU tests exercise its shared reference scan and exhaustive masks through256.

Clock-only candidate d7bce8f was pushed separately, and the cited session built
its wheel with the original identified SDK. The hardware result is pending.
A later V2 commit must not be used to attribute the earlier calibration failure.

A separate followup zero-initializes calibration samples on the same stream.
A demonstrated timeout writing only row0 previously accepted63 old rows; the
new regression rejects0/64 while a fully written64/64 window still passes.
This is independent of the original failure attribution. Five clock CPU tests
and48 existing ST contract checks pass after this followup.
