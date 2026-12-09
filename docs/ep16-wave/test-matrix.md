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

## Control layout ABI v2

Wave and PartialDone status slots are grouped by wave for contiguous uncached
reads. Payload offsets and total workspace size are unchanged. Rebuild the
native extension and deploy its matching Python planner and JIT headers on all
ranks; v1 prepared plans are rejected. Do not mix revisions within a collective.

Status snapshots use UB [84,91) KiB, separate from payload, output, descriptor and
transport scratch. ConsumerDone joins use the same snapshot; credit publication
shares one immutable marker across peers and drains MTE3 before releasing it.
Reducer output credits remain required for links written directly from UB.
CPU contract tests do not establish hardware DMA ordering or performance.

## Compute pipeline and transport comparison

The reducer batches eight immutable Task descriptors and uses four 7KiB input
slots plus two 7KiB output slots. Output completion tokens are drained before
PartialDone/ConsumerDone publication. Raw one-input partials preserve BF16 bits;
weighted paths retain separate FP32 multiply/add and BF16 rounding. Task metadata
and local expert rows use normal L2 policy; remote inbox/status reads stay uncached.

`tests/ubx/test_combine.py` accepts `--wave-fm urma|mem` and
`--wave-tokens 32|64`; defaults remain URMA/32 and Clos remains URMA. Results record
both options. Compare each setting independently at BS256 with the same routes,
capacity, clocks, exact tree check and Graph sign-flip replay. CPU DMA/token tests
do not simulate target pipeline timing or prove a device speedup.
