# EP16 Combine comparison: 15 cases

Use `tests/ubx/test_combine.py` for all five runtime modes: `baseline`, `direct`, `4x4`, `reduce8`, `pairfold`. The benchmark adapter keeps preparation outside measured graphs and chooses the appropriate independent ordered BF16 reference. Wave original expert rows are copied into a registered view before graph capture; this setup copy is excluded from Combine-only timing.

| Host | BS | Modes |
|---|---|---|
| .81 | 128 | all five |
| .79 | 256 | all five |
| .188 | 512 | all five |

Each host runs modes serially; hosts may run concurrently. A BS comparison is within one host. Cross-BS comparisons also change host/CANN and must not be attributed solely to token count. Baseline production source is upstream `a58af67`; Wave production code is the shared four-tree implementation of this branch. The same blue-authored test harness is supplied to both installed packages.

Fixed settings: EP16, H3584, K8, E384, BF16 Combine, FP8 Dispatch, capacity512, seed1, normal routes, warmup10, measured50, tail50, clock lead2,000,000us, interval10,000us. `--require-clock-alignment` is mandatory. Wave uses FM/Clos URMA, W32, fixed-owner4x4 and 3 Clos owners (other trees:6).

```bash
torchrun --standalone --nproc-per-node=16 tests/ubx/test_combine.py \
  --combine-version direct --tokens 128 --capacity 512 \
  --hidden 3584 --topk 8 --experts 384 --seed 1 \
  --warmup 10 --iters 50 --perf-tail 50 \
  --clock-lead-us 2000000 --clock-interval-us 10000 \
  --require-clock-alignment --output results/direct-bs128
```

The runner assigns isolated SHMEM/HCCL ports and runtime environments, checks all16 devices before each process launch, and stops that host's sequence on an error or an unrecognized occupancy state. Busy machines wait up to120 seconds per admission attempt; do not launch without idle confirmation and never signal occupying processes. Saved receipts determine which work remains before continuation.

Required evidence: real Dispatch metadata check, eager output plus signed-value graph replays, exact matching to each tree's BF16 reference, clock-alignment admission and per-rank samples. Report the original script's per-iteration16-rank mean and additionally slowest-rank mean, median rank mean and worst-rankP99. Retain per-case model error to unrounded FP32 golden for Wave. No performance success is claimed merely from process exit0.

## Control layout ABI v3

Wave and PartialDone status slots are grouped by wave for contiguous uncached
reads. Payload offsets and total workspace size are unchanged. Rebuild the
native extension and deploy its matching Python planner and JIT headers on all
ranks; v1/v2 prepared plans are rejected. Do not mix revisions within a collective.

The first reducer alone scans incoming Wave and PartialDone tables and publishes
32B epoch summaries in unused control space (+192/200 KiB after the first MiB).
It interleaves scans with its own computation; no blocking join waits for its own
partial output. Followers poll only those uncached 32B summaries. Two-bank epoch
checks and ConsumerDone credits still protect reuse.

Status snapshots use UB [84,91) KiB, separate from payload, output, descriptors and
transport scratch. The kernel allocates 192 KiB. Config, links and per-core ranges
are cached in [112,116) KiB. Immutable descriptors use [128,192) KiB: an entire
core's Send/Task slice when it fits, otherwise bounded chunks. Bank/address
translation runs once at descriptor load, not inside the input/send hot loop.
Extreme skew still supports chunking; no assumption limits supported route size. ConsumerDone joins use the same snapshot; credit publication
shares one immutable marker across peers and drains MTE3 before releasing it.
Reducer output credits remain required for links written directly from UB.
CPU contract tests do not establish hardware DMA ordering or performance.

## Compute pipeline and transport comparison

The reducer uses four 7KiB input slots plus two 7KiB output slots. Output slots
retain MTE3_V/MTE3_MTE2 completion tokens across ranges; both Vector and raw
MTE2 writes respect the previous store. PartialDone marker publication shares the
MTE3 queue with payload stores and drains it before declaring readiness;
ConsumerDone additionally follows an explicit final token drain. Input refill
waits on the event emitted immediately after Cast releases the BF16 slot. Raw one-input partials preserve BF16 bits;
weighted paths retain separate FP32 multiply/add and BF16 rounding. Task metadata
and local expert rows use normal L2 policy; remote inbox/status reads stay uncached.

`tests/ubx/test_combine.py` accepts `--wave-fm urma|mem` and
`--wave-tokens 32|64|128|256` (128/256 only for Direct), and
`--wave-clos-owners 3|6|8` (4x4: 3/6; other trees: 6/8). Defaults remain URMA/32
and 3 owners for 4x4, 6 otherwise; Clos remains URMA. Results record all options.
MEM senders cache mapped peer bases; immutable local expert rows use default L2,
while staged payloads remain uncached. Compare each setting independently at BS256 with the same routes,
capacity, clocks, exact tree check and Graph sign-flip replay. CPU DMA/token tests
do not simulate target pipeline timing or prove a device speedup.

## BS256 P2 validation order

First build CANN kernel/reset and the native ABI3 extension without launching
NPUs. Then admit one idle 16-device host and run baseline plus Direct URMA/32,
4x4 URMA/32 and Reduce8 MEM/32 at original owner counts. These isolate the P2
implementation from owner/wave parameter changes. Once exact eager/Graph checks
and aligned timing pass, compare Direct URMA/128 and /256 with 8 owners,
4x4 URMA/32 with 6 owners and Pairfold URMA/32 with 8 owners. Do not attribute an
owner or wave change to the kernel alone. Collect new BS256 stage timing on the
three original-parameter cases; old 772ff7d BS128 timers do not describe P2.

The failed P1 Pairfold URMA/64 case reached an AICPU exception during the initial
HCCL all_reduce, before SHMEM/Wave initialization. It has no P1 Combine result.
Preserve its logs and the 12 passing P1 results; do not relaunch its old matrix.
