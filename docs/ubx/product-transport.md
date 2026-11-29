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
must be reported separately. Hardware evidence below is tied to exact candidate revisions.

## Initial integration evidence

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

## P1: distributed Count and Prefix

The fa10cd2 Python / 09d9943a native candidate subsequently passed the complete
EP32 output oracle, including every Prefix value, row identity, expert count,
Hidden and Scale. Its measured BS32 Kernel duration was 1419.54 us mean and
1428.58 us P95, versus 39.80 / 51.43 us for product 433ecd2. These are the
pre-P1 comparison values, not results for the changes below.

P1 moves source counting from SEND core 0 to the receiver worker that owns each
source. It adapts Choasp CountSource's register histogram to runtime route
lengths and accumulates each block into 32-bit counts. A receiver coordinator
reads the small source count records and computes the product's inclusive
expert/source Prefix with a register scan. Route retention is distributed to
the same owners. Source ownership continues to follow the configured receiver
worker count, including SEND-to-RECV reuse.

Count records have separate, banked ready epochs. Each owner completes its
count write before publishing readiness, and every worker publishes all its
counts before waiting for Prefix. Payload SEND and Relay do not wait for
Prefix; receiver payload loading and Copyout still do. Receiver prefetch and
Copyout pipeline changes belong to the next stage.

The extra count records change the workspace layout. Start a fresh Session and
use a fresh JIT cache for this candidate. The communication protocol, SHMEM
runtime, staging and product transport calls are unchanged.

Local P1 validation: 72 focused layout, actual-body CPU transport model,
planning, pipeline, transport and Python contract tests passed. CPU doubles
execute scalar histogram/scan references; they cannot validate CANN register
instructions. Device compilation and EP32 BS32 full-oracle/performance checks
are pending. A non-64-multiple route count must also exercise the histogram
tail mask on hardware before accepting the stage.

## P2: batched receiver sampling and contiguous copyout

P2 is developed separately from the P1 device candidate. It retains the same
bank layout, source ownership, Prefix wait and product fragment-epoch protocol.
It adapts Choasp's receiver sampling/compaction pattern to configurable Hidden
and the product's separate output tensors:

- Sample up to eight pending tasks, reading every token's flags with one
  strided MTE2 command. A register scan verifies all eight epoch words in every
  fragment; Vector Squeeze produces stable ready and waiting lists.
- Read each ready token with 480-byte payload blocks and 512-byte source stride.
  This strips the flags during MTE2 transfer, leaving contiguous payload in UB.
  Both strided commands use the original product Dispatch's transfer pattern.
- Issue a whole group's payload loads before one MTE2 completion wait. Keep
  the existing rotating slot groups and their MTE3 completion ownership.
- Write Hidden with one DMA per row. Preserve Scale, weights and all row
  metadata bit-for-bit, using logical offsets in the contiguous payload.

This stage does not overlap payload prefetch with the Prefix wait. It does not
change SHMEM, RDMA staging, Local SEND or Relay. Receiver slots keep the original
capacity; sampling uses bounded Raw scratch verified by a static assertion.

Local validation: the 72-test focused suite passed; after adding stale-word and
partial-batch checks, the affected ten device-body/engine tests passed again.
The CPU DMA double now models source/destination strides. The new tests reject
a token when any single epoch word is stale, preserve both compact-list orders,
and cover task batches 1..8 and fragment counts 1/8/16/31. CPU tests still use a
scalar compaction reference, so Reg instructions and EP32 BS32 performance
require separate device validation after P1 results are available.
