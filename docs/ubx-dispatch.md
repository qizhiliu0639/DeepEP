# UBX Dual Landing Dispatch V2 (experimental)

UBX is an independent EP32 Dispatch implementation in the DeepEP LL path. It
uses DeepEP Session memory, SHMEM RDMA, peer MTE mappings and DeepJIT. Combine
rejects UBX handles in both Python and native entry points. The original
Dispatch remains the default.

This is an initial implementation, **not device-qualified or performance
qualified**. It needs CANN compilation and a two-server, sixteen-ranks-per-server
run before it can be used as a performance baseline.

## Select and run

Use the existing two-server launch configuration and product test entry
`tests/elastic/test_ep_low_latency.py`. Export these on every rank:

```bash
export DEEPEP_LL_BACKEND=rdma
export DEEPEP_LL_DISPATCH_IMPL=ubx
```

Append the initial shape to the existing launcher:

```text
--dispatch-only --num-tokens 32 --num-max-tokens-per-rank 128
--num-experts 384 --num-topk 8 --hidden 3584 --dtype fp8 --do-cpu-sync 0
```

Use `DEEPEP_LL_DISPATCH_IMPL=default` for the original kernel. Recreate the
Session when changing implementation, shape capacity, dtype or UBX strategy;
the Session pins its static specialization. Actual batch size may change.

## Configuration

| Environment variable | Default |
| --- | --- |
| `DEEPEP_UBX_REMOTE_SEND_CORES` | 16 |
| `DEEPEP_UBX_LOCAL_SEND_CORES` | 8 |
| `DEEPEP_UBX_RELAY_CORES` | 16 |
| `DEEPEP_UBX_RECV_CORES` | 16 |
| `DEEPEP_UBX_LOCAL_SEND_REUSE_RELAY` | 1 |
| `DEEPEP_UBX_REMOTE_SEND_REUSE_RECV` | 1 |
| `DEEPEP_UBX_MAX_TOKENS` | 2 |
| `DEEPEP_UBX_PAYLOAD_GROUP_SIZE` | 8 |
| `DEEPEP_UBX_ROUTE_GROUP_SIZE` | 4 |
| `DEEPEP_UBX_RELAY_SLOTS` | 8 |
| `DEEPEP_UBX_RECV_SLOTS` | 16 |
| `DEEPEP_UBX_COPYOUT_BATCH` | 4 |
| `DEEPEP_UBX_SEND_MODE` | `routed` |

Boolean values are strictly 0/1. V2 aggregation supports 1–2 contiguous source
Tokens with the same peer and consecutive destination slots. `full_send` sends
all actual input Tokens to both remote Payload Groups but still derives valid output rows and
expert counts from the real routes. Every static axis participates in the JIT
source and Session signature.

The Host checks EP32/2x16, shape, total AIVs, QPs, staging, bank capacity and UB
capacity. It rejects resource overflow instead of silently shrinking slots.
Routes stream through a single Source cache, so increasing M does not reserve
32 complete route tables in UB. Default M256 passes CPU admission; actual shapes
still undergo the same GM, UB, staging, event and core checks. Larger Hidden or
TopK can require explicitly fewer slots or a smaller capacity. No NPU validation
has established the supported parameter matrix yet.

## Implementation and current limits

- Each source sends independently to two eight-rank Payload Groups. The peer
  lane is sourceLane%8+targetGroup*8. Each landing isolates sourceLane/8 in one
  of two M-token regions. All addresses use M, independently of actual B.
- Sender and Relay share a six-stage register scan and packet shape, carrying
  runs across 64-lane boundaries. Each Group packs the complete hit stream
  before assigning packet records to SEND workers. Relay forwards only within
  its own Payload Group.
- Four dedicated Relay workers implement Replicate4 RouteSync with four-rank
  Route Groups. These are independent of the eight-rank Payload Groups.
- Local Tokens write directly to destination Expert slots. Relay loads a remote
  Token once and forwards it to its same-server expert destinations.
- Receiver Source tasks are independent of physical RECV core count. Outputs
  use expert/source/token/topk order and cumulative expert/source Prefix.
- All token and route fragments carry an exact Epoch alongside each 480B
  payload. Bank reuse waits for previous consumers, and the leader acknowledges
  completion only after every local role drains.
- Payload/route comparisons use the product asc SIMD API. Dense planning still
  has scalar compaction/reduction. Copyout retains per-slot auxiliary buffers
  until Group Events retire, allowing multiple rows in flight without per-row
  global MTE3 waits.
  Packet-record compaction still uses Scalar after the Register scan. Removing
  remaining compaction and control-path costs is performance work.
- Kernel event profiling recognizes `dispatch_ubx_jit`. Per-role Route Ready,
  Quiet, Relay/Recv timestamps and hardware WR counters are not implemented;
  the optional reference tracing mode is explicitly rejected for UBX.
- Public SDK defer/submit groups multiple contiguous Put WRs under one
  Doorbell. Each aggregate uses one peer/QP/state/workspace, at most 1023 WRs;
  staging and SDK workspace remain retained until Quiet. This is independent
  of combining two Tokens into one WR. No public multi-SGE capability or
  payload-before-tail guarantee has been established for this SDK.
- Original TopK weights/masks and output identities are retained. UBX Handles
  additionally own `dispatch_routes[EP,M,K]`, `row_weights[C,K]` and
  `row_experts[C]`, so Bank reuse does not erase the received routing/weights. Token type and
  reverse relay metadata are zero-initialized; they are not Combine metadata.

## Evidence

CPU tests compile the actual kernel body with peer transport and SIMD
instruction doubles. MTE3 source reads are deferred until completion events,
and checks reject overwriting an in-flight UB source. They cover 32 ranks, 8/11 cores, changing and unequal B with
M=3/64/256, masked routes, four bank-reuse rounds, FP8/BF16, Hidden128/3584/4096/7168,
aggregation on/off, core reuse on/off, full_send and exact software Put counts.
The separate transport regression checks defer/submit counts and retained
workspace through Quiet. Packet-shape regression spans BS0–256 and every
64-lane boundary.

These checks do not validate CANN intrinsic signatures, actual pipeline events,
RDMA ordering or target performance. Required next evidence is DeepJIT device
compilation, EP32 dispatch-only correctness with CPU sync off/on, then the
requested multi-round parameter/core matrix and V0–V6 measurements.

Source provenance and V2 execution plan: [Dual Landing plan](plans/2026-11-29-ubx-dual-landing.md).

## Clock calibration failure

The reported c93fc3b runs failed twice at 0/64 samples, while the old baseline
passed in the same environment. Those runs did not retain raw sample rows, so
the device status and actual cause are still unknown.

A demonstrated midpoint causality defect is fixed in the isolated clock commit
`d7bce8f`: send timestamps precede publication, receive timestamps follow
completed reads. The 48/64 admission threshold is unchanged. Failures now retain
all raw rows under `run_directory/clock_failures/` and report rejection statuses.
The cited validation session has been asked to test this exact clock-only
commit independently of V2. Hardware resolution is not yet established.

Samples are also zero-initialized on the calibration stream before each
exchange. This prevents an early timeout from accepting unchanged rows left
by a previous window; it does not establish the cause of the reported failure.
