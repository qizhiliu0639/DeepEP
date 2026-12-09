# P3 Wave SDK WQE experiment

Base b9eaad1; only the WQE submission engine changes. Wave32 scheduling,
BF16 trees, payload/ready layout, core ownership, compact11 and bank Credits
remain the P3 control. The Token implementation is not used in this experiment.

All URMA payload and SO marker posts call aclshmemx_udma_qp_put_nbi.
Payload batches retain at most32 operations. Hold the last payload descriptor
until a flush, defer preceding payloads, then submit that last payload using
RO/CQE1. This closes short batches without an extra dummy WQE. A PE switch
flushes the previous batch because the SDK action contract requires one PE.
The Wave marker remains an immediate SO/CQE1 post of one uint64, as in P3.
At exit, Quiet every used peer/QP; payload-only batches now carry a completion
checkpoint and require no manually constructed tail WQE.

UB scratch is2048 bytes for32WQEs. The held descriptor references immutable
expert/stage GM, not a transient UB payload. State is reset by successful SDK
submit; no manual SQ copy, WQE build or Doorbell is retained.

Validation: CPU API-shape, 65-payload batch partition, short batches, PE switch,
empty-wave SO publication, tail completion; real CANN compile then same-host
BS256/512 Reduce8 MEM and4x4 URMA, closOwners6,wave32,5warmup20samples.
Every measured case requires16-rank exact correctness and strict clock alignment.
Performance must be compared against P3, not the slower Token correctness-first
implementation. SDK timing claims require measurement on the target machine.
