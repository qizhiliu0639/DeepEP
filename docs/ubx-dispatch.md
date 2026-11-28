# UBX Dispatch (experimental)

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
| `DEEPEP_UBX_RELAY_SLOTS` | 8 |
| `DEEPEP_UBX_RECV_SLOTS` | 16 |
| `DEEPEP_UBX_COPYOUT_BATCH` | 4 |
| `DEEPEP_UBX_SEND_MODE` | `routed` |

Boolean values are strictly 0/1. Aggregation supports 1–4 contiguous source
Tokens with the same peer and consecutive destination slots. `full_send` sends
all actual input Tokens across servers but still derives valid output rows and
expert counts from the real routes. Every static axis participates in the JIT
source and Session signature.

The Host checks EP32/2x16, shape, total AIVs, QPs, staging, bank capacity and UB
capacity. It rejects resource overflow instead of silently shrinking slots.
With the current full route cache, default M256 exceeds 248 KiB UB even though
M128 fits. Larger Hidden or TopK can require explicitly fewer slots or a smaller
capacity. No NPU validation has established the supported parameter matrix yet.

## Implementation and current limits

- Each source uses a deterministic mirror Rank on the other server. Source and
  Token addresses use capacity M, independently of actual B.
- Local Tokens write directly to destination Expert slots. Relay loads a remote
  Token once and forwards it to its same-server expert destinations.
- Receiver Source tasks are independent of physical RECV core count. Outputs
  use expert/source/token/topk order and cumulative expert/source Prefix.
- All token and route fragments carry an exact Epoch alongside each 480B
  payload. Bank reuse waits for previous consumers, and the leader acknowledges
  completion only after every local role drains.
- Payload/route comparisons use the product asc SIMD API. Dense planning still
  has scalar compaction/reduction, and Copyout currently synchronizes per row.
  The TileXR replicated group landing and full optimized Vector planning are
  not yet reproduced. These are material remaining performance work.
- Kernel event profiling recognizes `dispatch_ubx_jit`. Per-role Route Ready,
  Quiet, Relay/Recv timestamps and hardware WR counters are not implemented;
  the optional reference tracing mode is explicitly rejected for UBX.
- Original TopK weights/masks and output identities are retained. Token type and
  reverse relay metadata are zero-initialized; they are not Combine metadata.

## Evidence

CPU tests compile the actual kernel body with synchronous transport and SIMD
instruction doubles. They cover 32 ranks, 4/7 cores, changing and unequal B with
M=3/64, masked routes, four bank-reuse rounds, FP8/BF16, Hidden128/3584/4096/7168,
aggregation on/off, core reuse on/off, full_send and exact software Put counts.

These checks do not validate CANN intrinsic signatures, actual pipeline events,
RDMA ordering or target performance. Required next evidence is DeepJIT device
compilation, EP32 dispatch-only correctness with CPU sync off/on, then the
requested multi-round parameter/core matrix and V0–V6 measurements.

Source provenance and execution plan: [UBX migration plan](plans/2026-11-28-ubx-dispatch.md).
