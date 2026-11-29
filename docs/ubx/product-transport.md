# UBX Dispatch with the product transport

This branch adds an independent Dual Landing Dispatch to the RoCE product
baseline `433ecd2a25a34c82fd4f77668c4f722dace03cfe`. Select it with
`DEEPEP_LL_DISPATCH_IMPL=ubx`; the default remains the product Dispatch.
UBX handles retain routes and row identities but cannot be passed to Combine.

The Session, SHMEM allocation, memory registration, QPs, MTE mappings, RDMA
transport and clock implementation remain those of the baseline. No TileXR
Host runtime or SHMEM extension is required. Algorithm code is carried forward
from the previous UBX adaptation at `7f2f7c6`, with its experimental aggregate
submission dependency removed.

## Communication contract

- Two eight-rank payload groups per server; independent packet planning for
  each group. Full-BS packet formation precedes worker assignment.
- Four four-rank route groups, as specified in the approved V2 topology.
- Hidden, scales and weights are assembled by the operator. Every 480 payload
  bytes have 32 bytes of epoch flags, making each wire fragment 512 bytes.
- For FP8 H3584/K8, each token occupies 4096 wire bytes. Two consecutive tokens
  to the same landing address produce one 8192-byte `comm::Put`. Other shapes
  derive their stride from `TokenLayout`.
- Each AIV uses the product's registered 128KiB staging region. Every in-flight
  packet owns distinct staging and SDK scratch until `comm::Quiet` completes.
- WQE construction, doorbells, CQ processing and queue state belong to SHMEM.
  A planning batch is not an aggregate doorbell API. There is no multi-SGE or
  zero-copy claim.
- Relay checks all fragments of the token it reads, as well as the planned
  packet tail. It does not infer full payload visibility from a tail alone.
- MTE accesses stay within the server. Cross-server transfers use product RDMA.

## Validation order

Use the same SDK, NIC configuration and hardware as the unchanged baseline.
First run product Dispatch correctness. Then compile the UBX candidate and run
Dispatch-only correctness with both core-reuse options disabled, followed by
changing-route multi-round tests and each reuse option separately.

For the existing two-server EP32 launcher, add:

```sh
export DEEPEP_LL_BACKEND=rdma
export DEEPEP_LL_DISPATCH_IMPL=ubx
export DEEPEP_UBX_MAX_TOKENS=1
export DEEPEP_UBX_LOCAL_SEND_REUSE_RELAY=0
export DEEPEP_UBX_REMOTE_SEND_REUSE_RECV=0
# tests/elastic/test_ep_low_latency.py arguments:
# --dispatch-only --skip-perf-test --num-tokens 32 \
# --num-max-tokens-per-rank 128 --num-experts 384 --num-topk 8 \
# --hidden 3584 --dtype fp8 --do-cpu-sync 0
```

Repeat with maxTokens=2, then enable reuse individually. Keep the original
clock/performance path for the eventual same-method performance comparison;
correctness acceptance does not require clock calibration. CPU transport
models validate routing, bytes, prefixes and staging lifetime, but do not prove
NPU synchronization or RDMA visibility. Device compilation and EP32 execution
must be reported separately. Previous ReceiverReady failures remain unresolved
until the new candidate passes hardware checks.

## Current evidence

The unchanged 433ecd2 EP32 BS32/M128 FP8 Sync0 Dispatch-only baseline passed on
both servers (exit 0, no clock/performance run). This establishes a working
product path; it does not validate the UBX candidate.

Local checks of this candidate: the layout and `tests/ubx` suite produced
65 passes, 7 skips (torch unavailable), and 3 failures. All three failures
(`test_benchmark` Combine name, `test_v2` POD event, `test_v2_layout` ABI)
reproduced individually in a clean 433ecd2 archive. The Dispatch selection and
existing low-latency test contract suites passed 56 tests. The actual UBX body
was exercised by CPU transport doubles across four rounds, changed routes,
1/2-token packets, reuse variants, payload sizes and capacity 256. These are
CPU-model results, not device correctness or performance measurements.
