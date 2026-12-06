# Native UBX Dispatch: EP16 and EP32

Select `DEEPEP_LL_BACKEND=rdma` with an RDMA-enabled wheel. This retains the
existing API selection; the kernel selects its implementation by EP size:

| EP size | Transport and scheduling | Experts per rank |
|---|---|---:|
| 16 | Single-host 2×8P MTE; 24 senders and 32 receivers, with paired-rank relay | 24 |
| 32 | Two-host O1+O3; native four-SGE RDMA, two-WR batches and existing receiver scheduling | 12 |

Both paths admit 56 AIV, FP8, H3584, TopK8, E384, and uniform BS32/64/128.
Hidden, scale and weight tensors remain separate; output tensors and per-expert
counts retain the DeepEP LL API. EP16 adds a development MTE Combine path (BF16
expert output, FP32 accumulation, 24 Endpoint + 32 Transit AIVs, requiring
`do_cpu_sync=True` and exact valid rows,
with `DEEPEP_UBX_EP16_COMBINE_META=0` preserving the D0 Dispatch-only baseline
and `DEEPEP_UBX_EP16_COMBINE_MODE=v0|v1|v2` selecting raw relay vs. paired
reduction); EP32 remains Dispatch-only and still rejects native RDMA Combine.
Other shapes remain rejected. EP16 requires all 16 ranks to have local MTE
peer access; splitting EP16 across hosts is not supported.

EP16 does not create ROCE QPs or require `DEEPEP_UBX_RDMA_GID_INDEX`. EP32 still
requires the actual source GID index, matching provider configuration and MTU.
No process-global EP-size build macro changes the EP32 topology.

## Validation

Host checks passed: 52 pytest cases, with two Torch-dependent checks skipped,
in the focused regression set. They exercise both bank layouts, EP16 sender/receiver partitioning,
separate-tensor payload reads, dense count conversion, O1 readiness ordering,
and production direct/first-hop/relay issue loops with in-memory DMA. These do not prove device ordering,
CANN compilation, or performance. This change has not yet been compiled or
executed on an Ascend950: the development host has no CANN toolkit or NPU.

Build with the repository's [build procedure](build.md), selecting a matching
CANN 9.3/SHMEM SDK and `DEEPEP_LL_RDMA=ON`. Install that exact wheel and use a
fresh JIT cache for each topology. A minimal EP16 correctness run is:

```bash
python tests/elastic/test_ep_low_latency.py \
  --backend rdma --num-processes 16 --num-nodes 1 --node-rank 0 \
  --master-addr 127.0.0.1 --master-port 29628 \
  --shmem-ip-port tcp://127.0.0.1:29629 --group-backend tcpstore \
  --num-tokens 32 --hidden 3584 --num-topk 8 --num-experts 384 \
  --dtype fp8 --fp8-scale-dtype int32 --do-cpu-sync 0 \
  --seed 20261128 --route normal --dispatch-only \
  --correctness-repeats 1 --skip-perf-test
```

Repeat with BS64 and BS128. For performance, remove `--skip-perf-test`, use
`--warmup 10 --num-iters 100 --perf-tail 50`, and retain all 16 rank outputs.
For EP32 regression, run the same test on two hosts with `--num-nodes 2`, their
respective `--node-rank 0/1`, the same reachable master and SHMEM endpoint, and
correct per-host GID settings. Require all output/count checks and complete
profiler records; reject contended performance samples. Compare EP32 against
O1+O3 using identical shape, input, clock settings and hardware.

The current acceptance target is fixed shape/routes and Dispatch outputs/counts;
The historical measurements below do not validate Combine metadata or arbitrary route changes. The
inherited EP32 compact packet-tail limitation is described in the
[native SGL notes](plans/native-sgl-dispatch.md).

## Source and adaptation

Base: DeepEP O1+O3 `c75ae855dbb2673572a739ca61ee65b5e24d6bbb`.
EP16 planner/engine reference: LingquLab/TileXR branch
`UBX-dispatch-ep16-2x8p`, commit
`42b69e3020c0c44031280b47a6faaf44417b6a3b`, under
`dispatch/dispatch-release/include/ubx/` and `kernel/dispatch.cpp`.

EP16 lives in its own `ubx_ep16` namespace and `ubx_dispatch_ep16` adapter.
The 2×8P regions are on one host and selected by rank bit 1 (mask `2`),
not contiguous ranks 0–7 versus 8–15 and not two hosts of eight ranks.
Senders own contiguous token segments. A destination across both AB regions
and 4P groups uses one first-hop copy per token to `rank ^ 2`, followed by
expert-specific relay writes. Other destinations use direct MTE. Receivers
use eight independent output slots. DeepEP publishes epoch-protected route
copies into local and paired symmetric memory because its input route tensor
is not an IPC allocation. Readers select the source owner in their AB region.

Only local planner/receiver dependencies are imported; TileXR RDMA queue code
is not used. The DeepEP adapter reads separate payload tensors, offsets local
SHMEM peer mappings into the selected bank, publishes LL counts after
GlobalReady, and uses stream-ordered launches with drained per-core epochs.
It does not import the reference standalone host launcher/round barrier.
The existing EP32 planner, IO adapter and bank offsets are retained.
The O3 encoder now explicitly qualifies `AscendC::CMPMODE`; its host wire
regression remains byte-equivalent to the scalar encoder.

## EP16 Combine development branch

The EP16 MTE Combine implementation defaults to V0 raw return (24 Endpoint and
32 Transit AIVs). It requires an exact-row, CPU-synchronized Dispatch handle,
BF16 expert output and default stream options; bias and explicit QPs are rejected.
Set `DEEPEP_UBX_EP16_COMBINE_META=0` to retain Dispatch-only behavior.
`DEEPEP_UBX_EP16_COMBINE_MODE=v1` selects experimental FP32 pair partials; `v2`
selects experimental BF16 partials. All ranks must select the same mode and call
sequence. Metadata survives later Dispatch calls and handle reuse.

Each core drains and publishes its epoch before core 0 acquires all local stamps
and exchanges rank completion in alternating banks. Poll exhaustion traps and
requires job restart; use an external watchdog, with no in-session recovery.

Packet publication drains payload-only writes before issuing epoch flags; the
extra synchronization cost is part of the V0 baseline. CPU checks cover
metadata/layout arithmetic, a scheduler model, and the production completion
and publication functions with simulated transfers. They
do not establish device API compatibility or remote payload/flag visibility.
Target CANN compilation and hardware validation are still required; run
`test_ep16_ubx_combine_device.py` with its documented 16-rank command. No latency
or hardware correctness claim is made for this development branch.

### Host81 device evidence (2026-12-06)

Production `79daabf033849b4ca06510b3cda36d8f2ccd51ec`, E2E fixture
`fc18925cb62a58836a569fe28f895f94942a6a34`, CPython 3.11,
Torch 2.11.0+cpu / TorchNPU 2.11.0.post2, host81 installed CANN 9.3 and
read-only frozen A SHMEM SDK: wheel build and CPU binding import passed.
Wheel SHA256: `0354186eea85fc6cced1e2bbd921e2d5399e5d44a7fedae718d6458f6e61c8df`.

The real 16-rank E2E command exited zero: 16 pytest pass summaries, no failed or
skipped summaries, and all 16 devices idle afterward. The test checks V0/V1,
BS32/64/128, four route seeds including empty/concentrated routes, independent
BF16 golden output, repeated handles with different input and older live handles.
The original runner incorrectly marked this run failed because interleaved rank
output defeated a word-boundary regex. Saved-output audit retained the original
record and verified all 16 summaries without repeating the device command.
Log SHA256: `79d3700c6364973f749815aa10e5d9adb275f0747d756db9aecc650a7c543d41`.

This run reported 16 ignored destructor exceptions at Python shutdown after
explicit buffer destruction. The closed-buffer finalizer now returns before
accessing a cleared module helper; CPU tests cover this and preserve live-buffer
warnings. This later Python fix is separate from the production revision tested
above. No performance result, V2 device qualification, or EP32 regression is
claimed by this E2E evidence.
