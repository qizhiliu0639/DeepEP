# O1 + O5 RDMA context and completion optimization

Approved scope: start at O1 807f934; implement O5 as one candidate and compare
against O1 on CANN 9.3.0, EP32 B32/M32, fixed normal route seed 20261128.
Do not mix O2/O3/O4/O7 changes. Preserve four-SGE packets, two-WR batches,
queue ownership, completion validation and O1 receiver readiness ordering.

## Implementation

1. Prepare the borrowed QP context before route/payload preparation.
2. Cache application-owned Pending metadata by 64-byte cache line within a
   QueueContext. Flush dirty metadata on a line transition and checkpoint;
   invalidate a newly selected line before accessing it. The NIC never reads it.
3. Poll CQE owner/opcode before moving a full ready CQE into UB. Keep the
   producer/consumer visibility checks and MTE2-to-Scalar synchronization.
4. Drain completion boundaries in Quiet and publish the proven SQ/CQ tail once
   at the end, including progress before timeout/error. Nonblocking poll keeps
   its immediate publication contract.
5. Keep state in the payload context through its local receive overlap; save
   it at Quiet/error boundaries instead of every two-WR batch. Flush cached
   Pending before saving persistent state. No changes to the persistent ABI.

## Verification

Use existing CPU NIC model for mixed WRs, wrap, backpressure, malformed/error
CQEs, empty Quiet and state restart; add checks for consolidated publication and
proven progress on timeout/error. Exercise actual device header using host API
stubs for cache line transitions and unready/ready CQE loading. Run existing
native UBX tests. CANN build and real two-node correctness are required before
claiming performance improvement; CPU checks do not establish NIC visibility.

## Hardware handoff

Commit and publish the candidate on a dedicated branch; current Bridge session
ad75e2a2 owns green dispatch. Build native/runtime from the exact commit with the
verified new CANN 9.3 SDK. Compare O1 and O1+O5 with fresh Sessions/JIT caches,
explicit actual GID1 mapping, worker FD65536, warmup10/100 iterations/tail50.
Check idle every300s before launch; finish a launched run despite new foreign
occupancy and mark such results contended. Preserve actual-fault/timeouts and
nonce/PID/startticks-owned cleanup. Report kernel statistics, correctness,
loaded artifacts, exit status and cleanup; do not claim QP-register inspection.
